"""
JIVA Agent Orchestrator.
Central execution controller for multimodal analysis.
Executes selected modules sequentially, handles individual failures gracefully,
tracks progress, and returns consolidated execution results.
"""

import time
import uuid
from typing import List, Dict, Any, Optional, Callable

from agent.schemas import ValidatedInput, ExecutionPlan, ModuleOutput, ModuleStatus, AggregatedResult
from agent.module_registry import ModuleRegistry, default_registry
from agent.result_aggregator import ResultAggregator
from agent.summary_generator import SummaryGenerator


class Orchestrator:
    """Central controller coordinating multimodal execution and result aggregation."""

    def __init__(
        self,
        registry: Optional[ModuleRegistry] = None,
        aggregator: Optional[ResultAggregator] = None,
        summary_generator: Optional[SummaryGenerator] = None
    ):
        self.registry = registry or default_registry
        self.aggregator = aggregator or ResultAggregator()
        self.summary_generator = summary_generator or SummaryGenerator()

    def execute_plan(
        self,
        execution_plan: ExecutionPlan,
        validated_inputs: List[ValidatedInput],
        patient_info: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        evaluation_mode: str = "USER"
    ) -> AggregatedResult:
        """
        Executes modules designated in the execution plan sequentially and safely.
        Fault-tolerant: individual module failures do not crash the pipeline.
        """
        session_id = f"sess_{uuid.uuid4().hex[:10]}"
        selected = execution_plan.selected_modules
        total_steps = len(selected)

        if progress_callback:
            progress_callback(0.05, f"Initiating execution of {total_steps} selected modules...")

        # Map modality input objects for fast lookup
        input_by_modality = {inp.modality: inp for inp in validated_inputs if inp.is_valid}
        input_by_name = {inp.source_name: inp for inp in validated_inputs}

        module_results: Dict[str, ModuleOutput] = {}

        for idx, module_name in enumerate(selected):
            pct = 0.1 + (idx / max(total_steps, 1)) * 0.75
            if progress_callback:
                progress_callback(pct, f"Executing module: {module_name.upper()}...")

            # 1. Fetch adapter
            try:
                adapter = self.registry.get(module_name)
            except Exception as e:
                module_results[module_name] = ModuleOutput(
                    module=module_name,
                    status=ModuleStatus.FAILED,
                    error=f"Registry lookup failed: {str(e)}"
                )
                continue

            # 2. Check availability
            if not adapter.is_available():
                module_results[module_name] = ModuleOutput(
                    module=module_name,
                    status=ModuleStatus.UNAVAILABLE,
                    error=f"Module '{module_name}' is currently unavailable (model weights missing)."
                )
                continue

            # 3. Locate matching input
            matched_input = None
            source_file = execution_plan.input_mappings.get(module_name)
            if source_file and source_file in input_by_name:
                matched_input = input_by_name[source_file]
            elif adapter.supported_modality in input_by_modality:
                matched_input = input_by_modality[adapter.supported_modality]

            if not matched_input:
                module_results[module_name] = ModuleOutput(
                    module=module_name,
                    status=ModuleStatus.SKIPPED,
                    error=f"No valid input available for modality '{adapter.supported_modality.value}'."
                )
                continue

            # 4. Execute with safety boundary
            start_t = time.time()
            try:
                out = adapter.execute(matched_input)
                module_results[module_name] = out
            except Exception as exc:
                # Catch any unhandled exception inside adapter to preserve overall pipeline
                module_results[module_name] = ModuleOutput(
                    module=module_name,
                    status=ModuleStatus.FAILED,
                    error=f"Unhandled module exception: {str(exc)}",
                    execution_time_sec=time.time() - start_t
                )

        if progress_callback:
            progress_callback(0.88, "Aggregating module outputs and detecting cross-modal findings...")

        # 5. Aggregate results
        aggregated = self.aggregator.aggregate(
            session_id=session_id,
            execution_plan=execution_plan,
            validated_inputs=validated_inputs,
            module_results=module_results,
            patient_info=patient_info,
            evaluation_mode=evaluation_mode
        )

        if progress_callback:
            progress_callback(0.95, "Generating consolidated clinical screening summary...")

        # 6. Generate final synthesized summary
        aggregated = self.summary_generator.generate_summary(aggregated)

        if progress_callback:
            progress_callback(1.0, "Analysis complete!")

        return aggregated
