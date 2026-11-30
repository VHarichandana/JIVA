"""
JIVA Agent Standard Contracts and Data Schemas.
Defines typing contracts for input analysis, routing, module output,
result aggregation, and reporting.
"""

from enum import Enum
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


class InputModality(str, Enum):
    """Supported input modalities in the JIVA platform."""
    VOC = "voc"
    AUDIO = "audio"
    XRAY = "xray"
    VIDEO = "video"
    UNKNOWN = "unknown"


class ModuleStatus(str, Enum):
    """Standardized module execution status."""
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


@dataclass
class ValidatedInput:
    """Represents a validated input item ready for module routing."""
    modality: InputModality
    source_name: str
    file_bytes: Optional[bytes] = None
    file_path: Optional[str] = None
    mime_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_valid: bool = True
    validation_message: str = "Input validated successfully."


@dataclass
class ExecutionPlan:
    """Deterministic, structured execution plan formulated by the Router."""
    plan_id: str
    created_at: str
    selected_modules: List[str]
    input_mappings: Dict[str, str]  # module_name -> source_name
    justifications: Dict[str, str]  # module_name -> reasoning
    is_validated: bool = True
    warnings: List[str] = field(default_factory=list)
    routing_engine: str = "deterministic"
    laya_decisions: Dict[str, Any] = field(default_factory=dict)
    needs_review: bool = False
    review_reasons: List[str] = field(default_factory=list)
    confidence_scores: Dict[str, float] = field(default_factory=dict)  # Routing dispatch confidence scores (not clinical disease probability)


@dataclass
class ModuleOutput:
    """
    Standard Module Output Contract across all JIVA analysis modules.
    Never fabricates missing values.
    """
    module: str
    status: ModuleStatus
    data: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Converts module output to serializable dictionary."""
        return {
            "module": self.module,
            "status": self.status.value if isinstance(self.status, ModuleStatus) else str(self.status),
            "data": self.data,
            "summary": self.summary,
            "metadata": self.metadata,
            "error": self.error,
            "execution_time_sec": round(self.execution_time_sec, 3)
        }


@dataclass
class AggregatedResult:
    """
    Consolidated single-source-of-truth object combining all executed modalities.
    Used directly by summary generators and report exporters.
    """
    session_id: str
    timestamp: str
    patient_info: Dict[str, Any] = field(default_factory=dict)
    inputs_detected: List[Dict[str, Any]] = field(default_factory=list)
    execution_plan: List[str] = field(default_factory=list)
    module_results: Dict[str, ModuleOutput] = field(default_factory=dict)
    successful_modules: List[str] = field(default_factory=list)
    failed_modules: List[str] = field(default_factory=list)
    skipped_modules: List[str] = field(default_factory=list)
    unavailable_modules: List[str] = field(default_factory=list)

    # Provenance tracking (DEMO vs USER)
    evaluation_mode: str = "USER"  # "DEMO" or "USER"
    data_source_type: str = "User-Uploaded Patient Files"  # or "Demonstration Benchmark Assets"
    files_evaluated: List[Dict[str, Any]] = field(default_factory=list)

    # Cross-modality clinical observations
    cross_modal_correlations: List[str] = field(default_factory=list)
    discrepancies: List[str] = field(default_factory=list)

    # Synthesized risk & summaries
    overall_summary: str = ""
    clinical_impression: str = ""
    recommended_actions: List[str] = field(default_factory=list)
    disclaimer: str = (
        "JIVA is an AI-assisted multimodal health-screening research prototype. "
        "Outputs are for investigational and research screening purposes only and do NOT "
        "constitute definitive medical diagnoses or treatment plans. All findings must be "
        "independently validated by qualified healthcare professionals."
    )

    def to_dict(self) -> Dict[str, Any]:
        """Converts entire aggregated result into a clean, serializable dictionary."""
        return {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "patient_info": self.patient_info,
            "inputs_detected": self.inputs_detected,
            "execution_plan": self.execution_plan,
            "module_results": {k: v.to_dict() for k, v in self.module_results.items()},
            "provenance": {
                "evaluation_mode": self.evaluation_mode,
                "data_source_type": self.data_source_type,
                "execution_timestamp": self.timestamp,
                "requested_modalities": self.execution_plan,
                "successful_modalities": self.successful_modules,
                "failed_or_skipped_modalities": [
                    {
                        "modality": m,
                        "status": self.module_results[m].status.value if m in self.module_results else "skipped",
                        "reason": self.module_results[m].error if m in self.module_results and self.module_results[m].error else "Not executed"
                    }
                    for m in (self.failed_modules + self.skipped_modules + self.unavailable_modules)
                ],
                "files_evaluated": self.files_evaluated
            },
            "coverage": {
                "total_selected": len(self.execution_plan),
                "successful": self.successful_modules,
                "failed": self.failed_modules,
                "skipped": self.skipped_modules,
                "unavailable": self.unavailable_modules
            },
            "cross_modal_correlations": self.cross_modal_correlations,
            "discrepancies": self.discrepancies,
            "overall_summary": self.overall_summary,
            "clinical_impression": self.clinical_impression,
            "recommended_actions": self.recommended_actions,
            "disclaimer": self.disclaimer
        }
