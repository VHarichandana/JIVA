"""
Unit tests for JIVA Consolidated Report Generation.
Covers:
- PDF generation (Scenario 16)
- DOCX generation (Scenario 17)
- JSON generation (Scenario 18)
- HTML generation (Scenario 19)
- Reports with missing/failed modules
"""

import json
import pytest
from agent.report_generator import ReportGenerator
from agent.schemas import AggregatedResult, ModuleOutput, ModuleStatus


@pytest.fixture
def sample_result():
    return AggregatedResult(
        session_id="sess_report_test",
        timestamp="2026-11-29 17:30:00",
        patient_info={"patient_id": "PT-1002", "age": 58},
        execution_plan=["voc", "audio"],
        successful_modules=["voc"],
        failed_modules=["audio"],
        module_results={
            "voc": ModuleOutput(
                module="voc", status=ModuleStatus.SUCCESS,
                data={"predicted_class": "Benign", "confidence_pct": 81.5, "recommended_action": "Outpatient follow-up."},
                summary="VOC classified as Benign Neoplasm."
            ),
            "audio": ModuleOutput(
                module="audio", status=ModuleStatus.FAILED,
                error="Auscultation file corrupted",
                summary="Audio execution failed."
            )
        },
        cross_modal_correlations=["Correlation check observation"],
        discrepancies=[],
        overall_summary="VOC classified as Benign (81.5%). Cardiopulmonary Audio failed.",
        clinical_impression="Consistent with benign pulmonary alterations.",
        recommended_actions=["[VOC] Outpatient follow-up."]
    )


@pytest.fixture
def reporter():
    return ReportGenerator()


def test_json_export(reporter, sample_result):
    """Scenario 18: JSON generation."""
    json_str = reporter.generate_json(sample_result)
    assert isinstance(json_str, str)
    data = json.loads(json_str)
    assert data["session_id"] == "sess_report_test"
    assert data["coverage"]["successful"] == ["voc"]
    assert data["coverage"]["failed"] == ["audio"]
    assert "voc" in data["module_results"]


def test_html_export(reporter, sample_result):
    """Scenario 19: HTML generation."""
    html_str = reporter.generate_html(sample_result)
    assert isinstance(html_str, str)
    assert "<!DOCTYPE html>" in html_str
    assert "sess_report_test" in html_str
    assert "Benign" in html_str
    assert "FAILED" in html_str
    assert "Healthcare Disclaimer:" in html_str


def test_docx_export(reporter, sample_result):
    """Scenario 17: DOCX generation."""
    docx_bytes = reporter.generate_docx(sample_result)
    assert isinstance(docx_bytes, bytes)
    assert len(docx_bytes) > 1000
    # DOCX is a zip file starting with PK\x03\x04
    assert docx_bytes[:4] == b"PK\x03\x04"


def test_pdf_export(reporter, sample_result):
    """Scenario 16: PDF generation."""
    pdf_bytes = reporter.generate_pdf(sample_result)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    # PDF starts with %PDF
    assert pdf_bytes.startswith(b"%PDF")
