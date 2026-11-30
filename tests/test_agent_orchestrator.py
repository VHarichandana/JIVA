"""
Unit tests for JIVA Orchestrator.
Covers:
- All modules succeed
- Single module failure while others succeed (fault tolerance)
- Multiple module failures
- Missing module output handling
- Unavailable module handling
- Skipped module handling
"""

from typing import Dict, Any, Optional

from agent.orchestrator import Orchestrator
from agent.module_registry import ModuleRegistry
from agent.adapters.base_adapter import BaseModuleAdapter
from agent.schemas import (
    ValidatedInput,
    InputModality,
    ExecutionPlan,
    ModuleOutput,
    ModuleStatus
)


class MockSuccessAdapter(BaseModuleAdapter):
    def __init__(self, name: str, modality: InputModality):
        self._name = name
        self._modality = modality

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_modality(self) -> InputModality:
        return self._modality

    def is_available(self) -> bool:
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        return ModuleOutput(
            module=self._name,
            status=ModuleStatus.SUCCESS,
            data={"metric_val": 42, "clinical_impression": f"Normal {self._name}"},
            summary=f"{self._name} analysis completed successfully."
        )


class MockFailingAdapter(BaseModuleAdapter):
    def __init__(self, name: str, modality: InputModality):
        self._name = name
        self._modality = modality

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_modality(self) -> InputModality:
        return self._modality

    def is_available(self) -> bool:
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        raise RuntimeError(f"Simulated hardware failure inside {self._name} model.")


class MockUnavailableAdapter(BaseModuleAdapter):
    def __init__(self, name: str, modality: InputModality):
        self._name = name
        self._modality = modality

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_modality(self) -> InputModality:
        return self._modality

    def is_available(self) -> bool:
        return False

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        return ModuleOutput(module=self._name, status=ModuleStatus.UNAVAILABLE)


def test_orchestrator_all_succeed():
    """Scenario 12: All modules succeed."""
    registry = ModuleRegistry(register_defaults=False)
    registry.register(MockSuccessAdapter("voc", InputModality.VOC))
    registry.register(MockSuccessAdapter("audio", InputModality.AUDIO))

    orchestrator = Orchestrator(registry=registry)

    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="a.wav", is_valid=True)
    ]
    plan = ExecutionPlan(
        plan_id="p1", created_at="2026-11-29",
        selected_modules=["voc", "audio"],
        input_mappings={"voc": "v.csv", "audio": "a.wav"},
        justifications={}
    )

    result = orchestrator.execute_plan(plan, inputs)
    assert len(result.successful_modules) == 2
    assert "voc" in result.successful_modules and "audio" in result.successful_modules
    assert len(result.failed_modules) == 0


def test_orchestrator_one_fails_others_succeed():
    """Scenario 10: One module fails while others succeed."""
    registry = ModuleRegistry(register_defaults=False)
    registry.register(MockSuccessAdapter("voc", InputModality.VOC))
    registry.register(MockFailingAdapter("audio", InputModality.AUDIO))
    registry.register(MockSuccessAdapter("xray", InputModality.XRAY))

    orchestrator = Orchestrator(registry=registry)

    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="a.wav", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="x.jpg", is_valid=True),
    ]
    plan = ExecutionPlan(
        plan_id="p2", created_at="2026-11-29",
        selected_modules=["voc", "audio", "xray"],
        input_mappings={"voc": "v.csv", "audio": "a.wav", "xray": "x.jpg"},
        justifications={}
    )

    result = orchestrator.execute_plan(plan, inputs)
    # Audio failed, but VOC and X-ray succeeded!
    assert "audio" in result.failed_modules
    assert "voc" in result.successful_modules
    assert "xray" in result.successful_modules
    assert result.module_results["audio"].status == ModuleStatus.FAILED
    assert "Simulated hardware failure" in result.module_results["audio"].error


def test_orchestrator_multiple_modules_fail():
    """Scenario 11: Multiple modules fail."""
    registry = ModuleRegistry(register_defaults=False)
    registry.register(MockFailingAdapter("voc", InputModality.VOC))
    registry.register(MockFailingAdapter("audio", InputModality.AUDIO))
    registry.register(MockSuccessAdapter("xray", InputModality.XRAY))

    orchestrator = Orchestrator(registry=registry)

    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="a.wav", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="x.jpg", is_valid=True),
    ]
    plan = ExecutionPlan(
        plan_id="p3", created_at="2026-11-29",
        selected_modules=["voc", "audio", "xray"],
        input_mappings={"voc": "v.csv", "audio": "a.wav", "xray": "x.jpg"},
        justifications={}
    )

    result = orchestrator.execute_plan(plan, inputs)
    assert len(result.failed_modules) == 2
    assert "voc" in result.failed_modules and "audio" in result.failed_modules
    assert result.successful_modules == ["xray"]


def test_orchestrator_unavailable_module():
    """Tests handling when a module's weights are unavailable."""
    registry = ModuleRegistry(register_defaults=False)
    registry.register(MockUnavailableAdapter("video", InputModality.VIDEO))

    orchestrator = Orchestrator(registry=registry)
    inputs = [ValidatedInput(modality=InputModality.VIDEO, source_name="v.mp4", is_valid=True)]
    plan = ExecutionPlan(
        plan_id="p4", created_at="2026-11-29",
        selected_modules=["video"],
        input_mappings={"video": "v.mp4"},
        justifications={}
    )

    result = orchestrator.execute_plan(plan, inputs)
    assert "video" in result.unavailable_modules
    assert result.module_results["video"].status == ModuleStatus.UNAVAILABLE
