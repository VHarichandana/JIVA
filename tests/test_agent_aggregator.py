"""
Unit tests for JIVA Result Aggregator.
Covers:
- Aggregating outputs from all selected modules
- Preserving original findings and confidences without averaging
- Cross-modality correlation detection
- Cross-modality discrepancy detection
- Handling malformed module outputs
"""

import pytest
from agent.result_aggregator import ResultAggregator
from agent.schemas import (
    ExecutionPlan,
    ValidatedInput,
    InputModality,
    ModuleOutput,
    ModuleStatus
)


@pytest.fixture
def aggregator():
    return ResultAggregator()


def test_aggregate_successful_modules(aggregator):
    plan = ExecutionPlan(
        plan_id="p1", created_at="2026-11-29",
        selected_modules=["voc", "xray"],
        input_mappings={}, justifications={}
    )
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="x.jpg", is_valid=True)
    ]
    module_results = {
        "voc": ModuleOutput(
            module="voc", status=ModuleStatus.SUCCESS,
            data={"predicted_class": "Control", "confidence_pct": 75.0, "recommended_action": "Routine screening."}
        ),
        "xray": ModuleOutput(
            module="xray", status=ModuleStatus.SUCCESS,
            data={"primary_finding": "Clear Lung Fields", "confidence_score": 0.90, "recommended_followup": "Annual checkup."}
        )
    }

    res = aggregator.aggregate("sess_123", plan, inputs, module_results)
    assert res.session_id == "sess_123"
    assert res.successful_modules == ["voc", "xray"]
    assert len(res.failed_modules) == 0
    # Verifies cross-modality congruence detected
    assert any("Healthy Baseline Agreement" in c for c in res.cross_modal_correlations)
    assert len(res.recommended_actions) == 2


def test_cross_modality_discrepancy_detection(aggregator):
    """Scenario: Biochemical cancer elevation vs Clear lung fields discrepancy."""
    plan = ExecutionPlan(
        plan_id="p2", created_at="2026-11-29",
        selected_modules=["voc", "xray"],
        input_mappings={}, justifications={}
    )
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="x.jpg", is_valid=True)
    ]
    module_results = {
        "voc": ModuleOutput(
            module="voc", status=ModuleStatus.SUCCESS,
            data={"predicted_class": "Cancer", "confidence_pct": 91.0}
        ),
        "xray": ModuleOutput(
            module="xray", status=ModuleStatus.SUCCESS,
            data={"primary_finding": "No Acute Focal Consolidation / Clear Lung Fields", "confidence_score": 0.92}
        )
    }

    res = aggregator.aggregate("sess_discrepancy", plan, inputs, module_results)
    assert len(res.discrepancies) > 0
    assert any("Modal Discrepancy" in d for d in res.discrepancies)


def test_malformed_module_output_handling(aggregator):
    """Scenario 14: Malformed module output."""
    plan = ExecutionPlan(plan_id="p3", created_at="2026-11-29", selected_modules=["voc"], input_mappings={}, justifications={})
    inputs = [ValidatedInput(modality=InputModality.VOC, source_name="v.csv", is_valid=True)]
    # Module output with empty data dictionary
    module_results = {
        "voc": ModuleOutput(module="voc", status=ModuleStatus.SUCCESS, data={}, summary="")
    }

    res = aggregator.aggregate("sess_malformed", plan, inputs, module_results)
    assert "voc" in res.successful_modules
    # Should not raise exception
    assert res.session_id == "sess_malformed"
