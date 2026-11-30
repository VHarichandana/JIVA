"""
Unit tests for JIVA Summary Generator.
Covers:
- Summary generation with complete results
- Summary generation with partial results (Scenario 15)
- Safety notice for missing/failed modules (not treated as negative findings)
- Grounding in actual results without fabricated diagnoses
"""

import pytest
from agent.summary_generator import SummaryGenerator
from agent.schemas import AggregatedResult, ModuleOutput, ModuleStatus


@pytest.fixture
def generator():
    return SummaryGenerator()


def test_summary_with_complete_results(generator):
    """Tests summary synthesis across all four modalities."""
    result = AggregatedResult(
        session_id="sess_full",
        timestamp="2026-11-29 17:00:00",
        execution_plan=["voc", "audio", "xray", "video"],
        successful_modules=["voc", "audio", "xray", "video"],
        module_results={
            "voc": ModuleOutput(
                module="voc", status=ModuleStatus.SUCCESS,
                data={"predicted_class": "Cancer", "confidence_pct": 92.5, "evaluated_biomarkers_count": 27}
            ),
            "audio": ModuleOutput(
                module="audio", status=ModuleStatus.SUCCESS,
                data={"sound_type": "Wheeze", "anomaly_status": "Abnormal", "confidence_pct": 90.0, "severity_level": "Moderate"}
            ),
            "xray": ModuleOutput(
                module="xray", status=ModuleStatus.SUCCESS,
                data={"primary_finding": "Focal Pulmonary Infiltrate", "risk_assessment": "Moderate Suspicion", "confidence_pct": 89.0}
            ),
            "video": ModuleOutput(
                module="video", status=ModuleStatus.SUCCESS,
                data={"heart_rate": 74.0, "status_classification": "Normal Resting Heart Rate", "signal_quality": "Good"}
            )
        }
    )

    res = generator.generate_summary(result)
    assert "92.5%" in res.overall_summary
    assert "CANCER" in res.overall_summary
    assert "Wheeze" in res.overall_summary
    assert "Focal Pulmonary Infiltrate" in res.overall_summary
    assert "74.0 BPM" in res.overall_summary
    assert len(res.clinical_impression) > 20


def test_summary_with_partial_and_failed_results(generator):
    """Scenario 15: Summary generation with partial results."""
    result = AggregatedResult(
        session_id="sess_partial",
        timestamp="2026-11-29 17:00:00",
        execution_plan=["voc", "audio"],
        successful_modules=["voc"],
        failed_modules=["audio"],
        module_results={
            "voc": ModuleOutput(
                module="voc", status=ModuleStatus.SUCCESS,
                data={"predicted_class": "Control", "confidence_pct": 88.0, "evaluated_biomarkers_count": 27}
            ),
            "audio": ModuleOutput(
                module="audio", status=ModuleStatus.FAILED,
                error="Audio corrupted"
            )
        }
    )

    res = generator.generate_summary(result)
    assert "CONTROL" in res.overall_summary
    # Crucial safety check: Failed module must be documented and NOT treated as normal
    assert "AUDIO" in res.overall_summary
    assert "must NOT be interpreted as negative or normal medical findings" in res.overall_summary
