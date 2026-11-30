"""
JIVA Intelligent Agent Package.
Central coordinator of multimodal health-risk screening analysis modules.
"""

from typing import List, Dict, Any, Union, Optional, Callable

from agent.schemas import (
    InputModality,
    ModuleStatus,
    ValidatedInput,
    ExecutionPlan,
    ModuleOutput,
    AggregatedResult
)
from agent.exceptions import (
    JivaAgentError,
    InputValidationError,
    RoutingError,
    ModuleExecutionError,
    AggregationError,
    ReportGenerationError
)
from agent.module_registry import ModuleRegistry, default_registry
from agent.input_analyzer import InputAnalyzer
from agent.laya_engine import (
    LayaDecisionEngine,
    LayaDecisionOutput,
    default_laya_engine,
    MockLayaRunner
)
from agent.router import IntelligentRouter
from agent.orchestrator import Orchestrator
from agent.result_aggregator import ResultAggregator
from agent.summary_generator import SummaryGenerator
from agent.report_generator import ReportGenerator


class JivaAgent:
    """
    Main Intelligent Agent orchestrator for JIVA multimodal health-risk screening.
    Coordinates input analysis, routing, execution, aggregation, and report generation.
    """

    def __init__(
        self,
        registry: Optional[ModuleRegistry] = None,
        input_analyzer: Optional[InputAnalyzer] = None,
        router: Optional[IntelligentRouter] = None,
        orchestrator: Optional[Orchestrator] = None,
        report_generator: Optional[ReportGenerator] = None
    ):
        self.registry = registry or default_registry
        self.input_analyzer = input_analyzer or InputAnalyzer()
        self.router = router or IntelligentRouter(registry=self.registry)
        self.aggregator = ResultAggregator()
        self.summary_generator = SummaryGenerator()
        self.orchestrator = orchestrator or Orchestrator(
            registry=self.registry,
            aggregator=self.aggregator,
            summary_generator=self.summary_generator
        )
        self.report_generator = report_generator or ReportGenerator()

    def analyze_inputs(self, inputs: List[Any]) -> List[ValidatedInput]:
        """Validates and classifies uploaded files or data."""
        return self.input_analyzer.analyze_batch(inputs)

    def create_execution_plan(
        self,
        validated_inputs: List[ValidatedInput],
        user_request: Optional[str] = None
    ) -> ExecutionPlan:
        """Formulates an execution plan for validated inputs, optionally directed by user intent."""
        return self.router.route(validated_inputs, user_request=user_request)

    def execute_plan(
        self,
        plan: ExecutionPlan,
        validated_inputs: List[ValidatedInput],
        patient_info: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        evaluation_mode: str = "USER"
    ) -> AggregatedResult:
        """Executes modules in the plan and aggregates the findings."""
        return self.orchestrator.execute_plan(
            execution_plan=plan,
            validated_inputs=validated_inputs,
            patient_info=patient_info,
            progress_callback=progress_callback,
            evaluation_mode=evaluation_mode
        )

    def run(
        self,
        inputs: List[Any],
        patient_info: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        user_request: Optional[str] = None,
        evaluation_mode: str = "USER"
    ) -> AggregatedResult:
        """
        Executes full end-to-end multimodal screening pipeline:
        1. Analyzes inputs
        2. Routes to applicable modules via Laya typed decisions
        3. Executes modules fault-tolerantly
        4. Aggregates results & detects cross-modal correlations/discrepancies
        5. Generates overall clinical summary
        """
        validated_inputs = self.analyze_inputs(inputs)
        plan = self.create_execution_plan(validated_inputs, user_request=user_request)
        return self.execute_plan(
            plan=plan,
            validated_inputs=validated_inputs,
            patient_info=patient_info,
            progress_callback=progress_callback,
            evaluation_mode=evaluation_mode
        )

    def export_report(self, result: AggregatedResult, format: str = "pdf") -> Union[bytes, str]:
        """
        Exports the aggregated screening result into the desired format:
        'pdf', 'docx', 'json', or 'html'.
        """
        fmt = format.lower().strip()
        if fmt == "pdf":
            return self.report_generator.generate_pdf(result)
        elif fmt == "docx":
            return self.report_generator.generate_docx(result)
        elif fmt == "json":
            return self.report_generator.generate_json(result)
        elif fmt == "html":
            return self.report_generator.generate_html(result)
        else:
            raise ValueError(f"Unsupported report format: '{format}'. Supported: pdf, docx, json, html.")


__all__ = [
    "JivaAgent",
    "InputModality",
    "ModuleStatus",
    "ValidatedInput",
    "ExecutionPlan",
    "ModuleOutput",
    "AggregatedResult",
    "ModuleRegistry",
    "InputAnalyzer",
    "IntelligentRouter",
    "LayaDecisionEngine",
    "LayaDecisionOutput",
    "default_laya_engine",
    "MockLayaRunner",
    "Orchestrator",
    "ResultAggregator",
    "SummaryGenerator",
    "ReportGenerator",
    "JivaAgentError",
    "InputValidationError",
    "RoutingError",
    "ModuleExecutionError",
    "AggregationError",
    "ReportGenerationError"
]
