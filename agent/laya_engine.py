"""
JIVA Laya Decision Engine Integration.
Integrates Laya (non-autoregressive System 1 decision engine) as the
intelligent typed decision-making layer inside the JIVA Agent Router.

Enforces strict input validation intersection:
Final execution plan = (Laya Decisions) ∩ (Supported Modules) ∩ (Valid Inputs).
Handles confidence gating, abstention, review routing, and deterministic fallback.
"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Set, Union
from pydantic import BaseModel, Field

import laya
import laya.structured as structured
from laya.structured import DecisionResult

from agent.schemas import ValidatedInput, InputModality

logger = logging.getLogger("jiva.agent.laya")

# Mapping between Laya typed decision fields and JIVA analysis module names
FIELD_TO_MODULE: Dict[str, str] = {
    "run_voc": "voc",
    "run_video": "video",
    "run_audio": "audio",
    "run_xray": "xray",
}

MODULE_TO_FIELD: Dict[str, str] = {v: k for k, v in FIELD_TO_MODULE.items()}


class JivaModuleRoutingSchema(BaseModel):
    """
    Structured Pydantic schema for Laya typed decisions.
    Each module decision is an independent typed boolean (noul) decision,
    enabling multiple modules to be evaluated and selected simultaneously.
    """
    run_voc: bool = Field(
        default=False,
        description="Whether to execute VOC biomarker analysis for volatile organic compounds"
    )
    run_video: bool = Field(
        default=False,
        description="Whether to execute facial video rPPG analysis for heart rate and vital sign screening"
    )
    run_audio: bool = Field(
        default=False,
        description="Whether to execute cardiopulmonary acoustic analysis for lung and heart sounds"
    )
    run_xray: bool = Field(
        default=False,
        description="Whether to execute chest X-ray vision analysis for pulmonary and thoracic pathology"
    )


@dataclass
class LayaDecisionOutput:
    """
    Standardized typed decision output from the Laya Decision Engine.
    Carries full decision metadata, routing dispatch confidence, and review routing flags.
    """
    selected_modules: List[str]                  # Modalities approved for execution
    field_decisions: Dict[str, Optional[bool]]   # Raw decision per field (None if abstained)
    confidence_scores: Dict[str, float]          # Field-level routing dispatch confidence (not clinical disease probability)
    answer_confidences: Dict[str, Optional[float]] # Decision score on reported answer
    probabilities: Dict[str, Dict[str, float]]   # Routing decision score distribution
    needs_review: bool                           # True if any decision requires human/clinical review
    review_reasons: List[str]                    # Explanations for abstention or review routing
    validation_rejections: List[str]             # Modules selected by Laya but rejected by Python validation
    raw_decision: Dict[str, Any]                 # Serialized raw output from Laya
    routing_metadata: Dict[str, Any]             # Model info, usage, inference latency
    is_fallback: bool = False                    # True if deterministic fallback was triggered
    engine_available: bool = True                # True if Laya model was accessible

    def to_dict(self) -> Dict[str, Any]:
        """Serializes decision output for logging and API responses."""
        return {
            "selected_modules": self.selected_modules,
            "field_decisions": self.field_decisions,
            "confidence_scores": self.confidence_scores,
            "answer_confidences": self.answer_confidences,
            "probabilities": self.probabilities,
            "needs_review": self.needs_review,
            "review_reasons": self.review_reasons,
            "validation_rejections": self.validation_rejections,
            "is_fallback": self.is_fallback,
            "engine_available": self.engine_available,
            "routing_metadata": self.routing_metadata,
        }


class MockLayaRunner:
    """
    High-fidelity Mock Runner adhering to Laya's Agent.predict protocol.
    Used for unit testing, offline environments, and environments without
    GPU / pre-downloaded HuggingFace model checkpoints.
    """

    def __init__(
        self,
        force_decisions: Optional[Dict[str, bool]] = None,
        force_confidences: Optional[Dict[str, float]] = None,
        force_needs_review: bool = False,
        force_review_reason: str = "Decision uncertainty flagged by model review hook.",
        force_error: Optional[Exception] = None
    ):
        self.force_decisions = force_decisions
        self.force_confidences = force_confidences
        self.force_needs_review = force_needs_review
        self.force_review_reason = force_review_reason
        self.force_error = force_error

    def predict(self, state: Union[str, dict, list], questions: Dict[str, Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Simulates single-forward-pass typed decisions over state text."""
        if self.force_error:
            raise self.force_error

        state_str = str(state).lower()
        answers: Dict[str, Any] = {}
        routing_route = "review" if self.force_needs_review else "auto"

        for field_name, question in questions.items():
            mod = FIELD_TO_MODULE.get(field_name, field_name)

            # 1. Determine decision
            if self.force_decisions is not None:
                decision_val = self.force_decisions.get(field_name, False)
            else:
                # Semantic check: is this modality available in the prompt state?
                has_valid_modality = f"valid modality: {mod}" in state_str or f"modality: {mod}" in state_str
                # Check user intent: general screening OR specific modality mentioned
                user_wants_all = "comprehensive" in state_str or "full screening" in state_str or "all modalities" in state_str or "general" in state_str
                user_wants_mod = mod in state_str or (mod == "xray" and "x-ray" in state_str) or (mod == "voc" and "biomarker" in state_str)

                decision_val = has_valid_modality and (user_wants_all or user_wants_mod or "user request: none" in state_str)

            # 2. Determine confidence
            if self.force_confidences is not None:
                conf = self.force_confidences.get(field_name, 0.90)
            else:
                conf = 0.92 if decision_val else 0.88

            # Calculate true/false probability
            p_true = conf if decision_val else (1.0 - conf)
            p_false = 1.0 - p_true

            answers[field_name] = {
                "type": "noul",
                "noul": round(p_true, 4),
                "confidence": round(conf, 4),
                "probabilities": {"true": round(p_true, 4), "false": round(p_false, 4)},
            }

        return {
            "answers": answers,
            "routing": {
                "route": routing_route,
                "needs_review": self.force_needs_review,
                "reason": self.force_review_reason if self.force_needs_review else "Routing decision pass"
            },
            "usage": {"forward_passes": 1, "backend": "mock_laya"}
        }


class LayaDecisionEngine:
    """
    Core Laya Decision Engine for JIVA.
    Manages safe model initialization, typed schema evaluation, routing confidence
    thresholding, and strict input validation gating.
    """

    _global_agent = None  # Singleton cache for expensive model weights

    def __init__(
        self,
        runner: Optional[Any] = None,
        model_id: Optional[str] = None,
        lazy_load: bool = True,
        offline_fallback: bool = True
    ):
        self.model_id = model_id
        self.offline_fallback = offline_fallback
        self._custom_runner = runner
        self._init_error: Optional[str] = None

        if runner is not None:
            self._agent = runner
        elif not lazy_load:
            self._agent = self._get_or_load_agent()
        else:
            self._agent = None

    def _get_or_load_agent(self) -> Optional[Any]:
        """Safely loads or retrieves the cached Laya agent instance."""
        if self._custom_runner is not None:
            return self._custom_runner

        if LayaDecisionEngine._global_agent is not None:
            return LayaDecisionEngine._global_agent

        try:
            logger.info("Initializing Laya Agent with model '%s'...", self.model_id or "default")
            # Safe initialization
            if self.model_id:
                agent = laya.Agent(model_id_or_path=self.model_id)
            else:
                agent = laya.Agent()
            LayaDecisionEngine._global_agent = agent
            self._init_error = None
            return agent
        except Exception as e:
            self._init_error = f"Laya initialization failed: {type(e).__name__} - {str(e)}"
            logger.warning(self._init_error)
            return None

    def is_available(self) -> bool:
        """Returns True if a valid Laya runner or loaded agent is available."""
        if self._custom_runner is not None:
            return True
        agent = self._get_or_load_agent()
        return agent is not None

    def get_initialization_error(self) -> Optional[str]:
        """Returns the reason if Laya initialization failed."""
        return self._init_error

    def build_prompt_state(
        self,
        user_request: Optional[str],
        validated_inputs: List[ValidatedInput],
        supported_modules: Set[str]
    ) -> str:
        """
        Constructs the text state evaluated in Laya's forward pass.
        Explicitly conveys user intent, verified input modalities, and rejected files.
        Never transmits raw file binaries or protected patient data.
        """
        request_text = user_request.strip() if user_request and user_request.strip() else "Comprehensive health-risk screening across all provided valid modalities."

        valid_items: List[str] = []
        rejected_items: List[str] = []

        mod_descriptions = {
            "voc": "breath VOC biomarkers",
            "video": "facial video rPPG vital signs",
            "audio": "cardiopulmonary acoustic recordings",
            "xray": "chest radiograph X-ray imaging"
        }

        for inp in validated_inputs:
            if inp.is_valid:
                m_desc = mod_descriptions.get(inp.modality.value, inp.modality.value)
                valid_items.append(
                    f"Valid Modality: {inp.modality.value} ({m_desc}, source: '{inp.source_name}')"
                )
            else:
                rejected_items.append(
                    f"Invalid Input: '{inp.source_name}' - {inp.validation_message}"
                )

        valid_section = "\n".join(valid_items) if valid_items else "None"
        rejected_section = "\n".join(rejected_items) if rejected_items else "None"
        supported_str = ", ".join(sorted(supported_modules))

        prompt = (
            f"CLINICAL SCREENING DISPATCH REQUEST:\n"
            f"User Request: {request_text}\n\n"
            f"AVAILABLE VALIDATED INPUTS:\n{valid_section}\n\n"
            f"REJECTED / INVALID INPUTS:\n{rejected_section}\n\n"
            f"SUPPORTED APPLICATION MODULES: {supported_str}\n\n"
            f"DISPATCH RULES:\n"
            f"1. Only decide true for a module if its input modality is present under AVAILABLE VALIDATED INPUTS.\n"
            f"2. If an input modality is absent or listed under REJECTED, decide false for that module.\n"
            f"3. Select modules that match the clinical screening intent of the user request.\n"
            f"4. If the user request is comprehensive or does not exclude modalities, decide true for each available valid modality.\n"
        )
        return prompt

    def decide(
        self,
        user_request: Optional[str],
        validated_inputs: List[ValidatedInput],
        supported_modules: Set[str],
        min_confidence: Optional[float] = None
    ) -> LayaDecisionOutput:
        """
        Executes typed module selection decisions using Laya.
        Enforces strict Python input validation:
        Final selection = (Laya Decisions) ∩ (Supported Modules) ∩ (Valid Inputs).
        Respects abstention and review routing.
        """
        start_time = time.time()

        # 1. Identify valid available modalities from Python input analyzer
        valid_modalities_map: Dict[str, ValidatedInput] = {
            inp.modality.value: inp for inp in validated_inputs if inp.is_valid and inp.modality != InputModality.UNKNOWN
        }
        valid_modalities_set: Set[str] = set(valid_modalities_map.keys())

        # 2. Check engine availability
        runner = self._agent or self._get_or_load_agent()
        if runner is None:
            # Deterministic fallback when Laya engine cannot be loaded
            logger.info("Laya engine unavailable. Executing deterministic fallback routing.")
            return self._deterministic_fallback(
                validated_inputs=validated_inputs,
                supported_modules=supported_modules,
                reason=self._init_error or "Laya model checkpoint not loaded."
            )

        # 3. Construct prompt state
        state_text = self.build_prompt_state(user_request, validated_inputs, supported_modules)

        # 4. Execute Laya typed decision
        try:
            decision_result: DecisionResult = structured.decide(
                runner=runner,
                state=state_text,
                schema=JivaModuleRoutingSchema,
                return_details=True,
                min_confidence=min_confidence
            )
        except Exception as e:
            logger.error("Error during Laya inference: %s", str(e), exc_info=True)
            if self.offline_fallback:
                return self._deterministic_fallback(
                    validated_inputs=validated_inputs,
                    supported_modules=supported_modules,
                    reason=f"Inference exception: {type(e).__name__} - {str(e)}"
                )
            raise

        elapsed = time.time() - start_time

        # 5. Extract decision details
        values = decision_result.values or {}
        confidence_scores = decision_result.confidence or {}
        answer_confidences = decision_result.answer_confidence or {}
        probabilities = decision_result.probabilities or {}
        answers = decision_result.answers or {}
        routing_info = decision_result.routing or {}

        # 6. Check review routing and abstention
        needs_review = bool(routing_info.get("needs_review", False))
        if routing_info.get("route") == "review":
            needs_review = True

        review_reasons: List[str] = []
        if needs_review:
            review_reasons.append(
                routing_info.get("reason", "Laya routing flagged for clinical review due to decision uncertainty.")
            )

        # Check field-level abstention flags
        for field_name, ans in answers.items():
            if isinstance(ans, dict):
                if ans.get("abstention") == "abstained" or ans.get("low_confidence"):
                    needs_review = True
                    threshold = ans.get("abstention_threshold", "default")
                    review_reasons.append(
                        f"Field '{field_name}' abstained (routing confidence below dispatch threshold {threshold})."
                    )

        # 7. Apply strict Python input validation & 3-way intersection:
        # Final = (Laya Selection) ∩ (Supported Modules) ∩ (Valid Inputs)
        selected_modules: List[str] = []
        validation_rejections: List[str] = []

        for field_name, decision_val in values.items():
            mod = FIELD_TO_MODULE.get(field_name)
            if not mod:
                continue

            # If Laya abstained or requires review on this specific field, do not automatically execute
            field_abstained = False
            field_ans = answers.get(field_name)
            if isinstance(field_ans, dict) and (field_ans.get("abstention") == "abstained" or field_ans.get("low_confidence")):
                field_abstained = True

            if decision_val is True and not field_abstained:
                # Criterion 1: Must be supported by application
                if mod not in supported_modules:
                    validation_rejections.append(
                        f"Module '{mod}' selected by Laya is not in application supported modules ({supported_modules}). Rejected."
                    )
                    continue

                # Criterion 2: Required input must be valid and present
                if mod not in valid_modalities_set:
                    validation_rejections.append(
                        f"Module '{mod}' was selected by Laya, but required input modality is missing or invalid. "
                        f"Rejected per strict Python validation."
                    )
                    continue

                selected_modules.append(mod)

        # Execution order prioritizing fastest to heaviest
        order_priority = {"voc": 1, "audio": 2, "xray": 3, "video": 4}
        selected_modules.sort(key=lambda m: order_priority.get(m, 99))

        return LayaDecisionOutput(
            selected_modules=selected_modules,
            field_decisions=values,
            confidence_scores=confidence_scores,
            answer_confidences=answer_confidences,
            probabilities=probabilities,
            needs_review=needs_review,
            review_reasons=review_reasons,
            validation_rejections=validation_rejections,
            raw_decision={
                "values": values,
                "answers": answers,
                "routing": routing_info,
                "usage": decision_result.usage or {}
            },
            routing_metadata={
                "engine": "laya",
                "model_id": self.model_id,
                "latency_sec": round(elapsed, 4),
                "review_route": routing_info.get("route", "auto")
            },
            is_fallback=False,
            engine_available=True
        )

    def _deterministic_fallback(
        self,
        validated_inputs: List[ValidatedInput],
        supported_modules: Set[str],
        reason: str
    ) -> LayaDecisionOutput:
        """
        Deterministic Python fallback when Laya is unavailable or encounters an error.
        Ensures 100% platform uptime and reliable execution based strictly on verified inputs.
        """
        valid_mods = [
            inp.modality.value for inp in validated_inputs
            if inp.is_valid and inp.modality.value in supported_modules and inp.modality != InputModality.UNKNOWN
        ]

        # Deduplicate while preserving order
        selected: List[str] = []
        for m in valid_mods:
            if m not in selected:
                selected.append(m)

        order_priority = {"voc": 1, "audio": 2, "xray": 3, "video": 4}
        selected.sort(key=lambda m: order_priority.get(m, 99))

        field_decisions: Dict[str, Optional[bool]] = {}
        confidence_scores: Dict[str, float] = {}
        probabilities: Dict[str, Dict[str, float]] = {}

        for field_name, mod in FIELD_TO_MODULE.items():
            is_active = mod in selected
            field_decisions[field_name] = is_active
            confidence_scores[field_name] = 1.0 if is_active else 0.0
            probabilities[field_name] = {
                "true": 1.0 if is_active else 0.0,
                "false": 0.0 if is_active else 1.0
            }

        return LayaDecisionOutput(
            selected_modules=selected,
            field_decisions=field_decisions,
            confidence_scores=confidence_scores,
            answer_confidences=confidence_scores,
            probabilities=probabilities,
            needs_review=False,
            review_reasons=[],
            validation_rejections=[],
            raw_decision={"fallback_reason": reason},
            routing_metadata={
                "engine": "deterministic_fallback",
                "reason": reason,
                "latency_sec": 0.0
            },
            is_fallback=True,
            engine_available=False
        )


# Global default engine instance
default_laya_engine = LayaDecisionEngine()
