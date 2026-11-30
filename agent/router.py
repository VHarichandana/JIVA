"""
JIVA Intelligent Router.
Determines which analysis modules should execute based on user request and validated inputs.
Coordinates with Laya Decision Engine for typed decisions, confidence gating,
and abstention / review routing, while enforcing strict Python input validation
and a deterministic fallback path.
"""

import logging
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional, Set

from agent.schemas import ValidatedInput, InputModality, ExecutionPlan
from agent.module_registry import ModuleRegistry, default_registry
from agent.laya_engine import LayaDecisionEngine, default_laya_engine, LayaDecisionOutput

logger = logging.getLogger("jiva.agent.router")

# Explicit system-wide allowlist of approved analysis modules
ALLOWED_MODULES: Set[str] = {"voc", "audio", "xray", "video"}


class IntelligentRouter:
    """
    Formulates a validated execution plan from user intent and analyzed inputs.
    Coordinates with Laya System 1 decision engine while enforcing strict
    Python input validation:
    Final Execution Plan = (Laya Selection) ∩ (Supported Modules) ∩ (Valid Inputs).
    """

    def __init__(
        self,
        registry: Optional[ModuleRegistry] = None,
        allowlist: Optional[Set[str]] = None,
        laya_engine: Optional[LayaDecisionEngine] = None,
        use_laya: bool = True
    ):
        self.registry = registry or default_registry
        self.allowlist = allowlist or ALLOWED_MODULES
        self.laya_engine = laya_engine or default_laya_engine
        self.use_laya = use_laya

    def route(
        self,
        validated_inputs: List[ValidatedInput],
        user_request: Optional[str] = None,
        min_confidence: Optional[float] = None
    ) -> ExecutionPlan:
        """
        Builds an execution plan for the provided inputs and user request.
        Uses Laya typed decision engine when available, with automatic
        deterministic fallback if Laya is unavailable, uncertain, or disabled.
        """
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Handle empty inputs upfront
        if not validated_inputs:
            return ExecutionPlan(
                plan_id=plan_id,
                created_at=created_at,
                selected_modules=[],
                input_mappings={},
                justifications={},
                is_validated=True,
                warnings=["No inputs provided. Execution plan is empty."],
                routing_engine="deterministic"
            )

        # 1. Attempt Laya routing if enabled
        if self.use_laya:
            try:
                laya_output: LayaDecisionOutput = self.laya_engine.decide(
                    user_request=user_request,
                    validated_inputs=validated_inputs,
                    supported_modules=self.allowlist,
                    min_confidence=min_confidence
                )

                if not laya_output.is_fallback:
                    return self._build_plan_from_laya(
                        plan_id=plan_id,
                        created_at=created_at,
                        validated_inputs=validated_inputs,
                        laya_output=laya_output
                    )
                else:
                    logger.info("Laya engine reported fallback. Proceeding with deterministic route.")
            except Exception as e:
                logger.warning(
                    "Laya decision routing failed (%s: %s). Falling back to deterministic routing.",
                    type(e).__name__, str(e)
                )

        # 2. Deterministic fallback routing
        return self._build_deterministic_plan(
            plan_id=plan_id,
            created_at=created_at,
            validated_inputs=validated_inputs,
            fallback_reason="Laya engine disabled or unavailable." if self.use_laya else None
        )

    def _build_plan_from_laya(
        self,
        plan_id: str,
        created_at: str,
        validated_inputs: List[ValidatedInput],
        laya_output: LayaDecisionOutput
    ) -> ExecutionPlan:
        """
        Constructs an ExecutionPlan using Laya's decisions, validating
        every selection against available inputs and the module registry.
        """
        selected_modules: List[str] = []
        input_mappings: Dict[str, str] = {}
        justifications: Dict[str, str] = {}
        warnings: List[str] = []

        # Map valid inputs by modality
        valid_inputs_by_modality: Dict[str, ValidatedInput] = {}
        for inp in validated_inputs:
            if inp.is_valid and inp.modality != InputModality.UNKNOWN:
                mod_key = inp.modality.value
                if mod_key not in valid_inputs_by_modality:
                    valid_inputs_by_modality[mod_key] = inp
                else:
                    warnings.append(
                        f"Multiple inputs detected for modality '{mod_key}'. "
                        f"Active: '{valid_inputs_by_modality[mod_key].source_name}'. "
                        f"Additional input '{inp.source_name}' ignored."
                    )
            elif not inp.is_valid:
                warnings.append(
                    f"Skipping rejected input '{inp.source_name}': {inp.validation_message}"
                )

        # Add warnings from Laya review routing or validation rejections
        if laya_output.needs_review:
            warnings.append(
                "Laya decision flagged for clinical review: " + "; ".join(laya_output.review_reasons)
            )

        for rej in laya_output.validation_rejections:
            warnings.append(f"Input Validation Gate: {rej}")

        # Process each module selected by Laya
        for module_name in laya_output.selected_modules:
            # 1. Allowlist check
            if module_name not in self.allowlist:
                warnings.append(
                    f"Module '{module_name}' is not in approved allowlist ({self.allowlist}). Denying execution."
                )
                continue

            # 2. Registry check
            adapter = self.registry.get(module_name)
            if not adapter:
                warnings.append(
                    f"No registered module adapter found for '{module_name}'. Denying execution."
                )
                continue

            # 3. Model availability check
            if not adapter.is_available():
                warnings.append(
                    f"Module '{module_name}' is registered but currently unavailable (weights or models missing)."
                )
                continue

            # 4. Strict input presence check
            inp = valid_inputs_by_modality.get(module_name)
            if not inp:
                warnings.append(
                    f"Module '{module_name}' selected by Laya has no valid input file. Denying execution."
                )
                continue

            # Add to execution plan
            selected_modules.append(module_name)
            input_mappings[module_name] = inp.source_name
            conf = laya_output.confidence_scores.get(f"run_{module_name}", 1.0)
            justifications[module_name] = (
                f"Selected via Laya typed decision (routing confidence: {conf}) based on user request "
                f"and verified {inp.modality.value.upper()} input: {inp.source_name}"
            )

        # Sort by execution priority
        order_priority = {"voc": 1, "audio": 2, "xray": 3, "video": 4}
        selected_modules.sort(key=lambda m: order_priority.get(m, 99))

        return ExecutionPlan(
            plan_id=plan_id,
            created_at=created_at,
            selected_modules=selected_modules,
            input_mappings=input_mappings,
            justifications=justifications,
            is_validated=True,
            warnings=warnings,
            routing_engine="laya",
            laya_decisions=laya_output.to_dict(),
            needs_review=laya_output.needs_review,
            review_reasons=laya_output.review_reasons,
            confidence_scores=laya_output.confidence_scores
        )

    def _build_deterministic_plan(
        self,
        plan_id: str,
        created_at: str,
        validated_inputs: List[ValidatedInput],
        fallback_reason: Optional[str] = None
    ) -> ExecutionPlan:
        """
        Builds a deterministic execution plan directly from validated inputs.
        Used as the primary routing path or safe fallback when Laya is unavailable.
        """
        selected_modules: List[str] = []
        input_mappings: Dict[str, str] = {}
        justifications: Dict[str, str] = {}
        warnings: List[str] = []

        if fallback_reason:
            warnings.append(f"Deterministic Fallback: {fallback_reason}")

        for inp in validated_inputs:
            if not inp.is_valid:
                warnings.append(
                    f"Skipping rejected input '{inp.source_name}': {inp.validation_message}"
                )
                continue

            adapter = self.registry.get_for_modality(inp.modality)
            if not adapter:
                warnings.append(
                    f"No registered module handles modality '{inp.modality.value}' for input '{inp.source_name}'."
                )
                continue

            module_name = adapter.name

            if module_name not in self.allowlist:
                warnings.append(
                    f"Module '{module_name}' is not in the approved allowlist ({self.allowlist}). Denying execution."
                )
                continue

            if not adapter.is_available():
                warnings.append(
                    f"Module '{module_name}' is registered but currently unavailable (weights or models missing)."
                )
                continue

            if module_name not in selected_modules:
                selected_modules.append(module_name)
                input_mappings[module_name] = inp.source_name
                justifications[module_name] = (
                    f"Selected based on verified {inp.modality.value.upper()} input: {inp.source_name} "
                    f"({inp.validation_message})"
                )
            else:
                warnings.append(
                    f"Multiple inputs detected for modality '{inp.modality.value}'. "
                    f"Active: '{input_mappings[module_name]}'. Additional input '{inp.source_name}' ignored."
                )

        order_priority = {"voc": 1, "audio": 2, "xray": 3, "video": 4}
        selected_modules.sort(key=lambda m: order_priority.get(m, 99))

        return ExecutionPlan(
            plan_id=plan_id,
            created_at=created_at,
            selected_modules=selected_modules,
            input_mappings=input_mappings,
            justifications=justifications,
            is_validated=True,
            warnings=warnings,
            routing_engine="deterministic_fallback" if fallback_reason else "deterministic"
        )

    def evaluate_typed_decision(
        self,
        validated_inputs: List[ValidatedInput],
        user_request: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Produces a typed decision object adhering to Laya's decision contract:
        Returns categorical choice, routing confidence, and execution plan.
        """
        plan = self.route(validated_inputs, user_request=user_request)

        valid_count = sum(1 for inp in validated_inputs if inp.is_valid)
        total_count = len(validated_inputs) if validated_inputs else 1
        confidence = round(valid_count / total_count, 2)

        return {
            "type": "choice",
            "choice": "+".join(plan.selected_modules) if plan.selected_modules else "none",
            "confidence": confidence,
            "selected_modules": plan.selected_modules,
            "routing_engine": plan.routing_engine,
            "needs_review": plan.needs_review,
            "review_reasons": plan.review_reasons,
            "is_actionable": len(plan.selected_modules) > 0 and not plan.needs_review,
            "warnings": plan.warnings
        }
