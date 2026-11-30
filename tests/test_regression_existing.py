"""
Regression tests for existing JIVA functionality.
Scenario 20: Ensures existing model loaders, analysis functions, and utility
modules remain completely operational and unaffected by Agent development.
"""

from pathlib import Path

import pandas as pd
from PIL import Image

from pages.audio_analysis import run_audio_analysis
from pages.xray_analysis import run_xray_analysis
from utils.model_loader import (
    load_classifier,
    load_label_encoder,
    load_preprocessing_pipeline,
    load_selected_features,
)
from utils.pdf_report import (
    generate_audio_report,
    generate_voc_report,
)
from utils.video_processor import process_face_video

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_existing_voc_model_loader():
    """Verifies that existing model loader functions work without error."""
    clf = load_classifier()
    le = load_label_encoder()
    feats = load_selected_features()
    prep = load_preprocessing_pipeline()

    assert clf is not None
    assert le is not None
    assert len(feats) == 27
    assert prep is not None


def test_existing_audio_analysis_function():
    """Verifies existing audio analysis function in pages/audio_analysis.py."""
    audio_path = REPO_ROOT / "audio_cough.wav"
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    model_dict = {"processor": None, "model": None, "mode": "fallback", "available": True}
    findings = run_audio_analysis(model_dict, audio_bytes, "audio_cough.wav", "Check audio")

    assert "diagnostic_classification" in findings
    assert "acoustic_features" in findings
    assert findings["diagnostic_classification"]["confidence_score"] > 0.5


def test_existing_xray_analysis_function():
    """Verifies existing X-ray analysis function in pages/xray_analysis.py."""
    img_path = REPO_ROOT / "sample_x_ray.jpeg"
    img = Image.open(img_path)
    model_dict = {"processor": None, "model": None, "mode": "fallback", "available": True}
    findings = run_xray_analysis(model_dict, img, "sample_x_ray.jpeg", "Check xray")

    assert "primary_diagnostic_finding" in findings
    assert "radiological_metrics" in findings
    assert findings["classification"]["confidence_score"] > 0.5


def test_existing_video_processor():
    """Verifies existing video processor function in utils/video_processor.py."""
    vid_path = REPO_ROOT / "scratch" / "test_face_video.mp4"
    res = process_face_video(str(vid_path))
    assert res["status"] == "success"
    assert res["heart_rate"] > 40
    assert res["signal_quality"] in ["High", "Good", "Moderate", "Low / Noisy"]


def test_existing_individual_pdf_generators():
    """Verifies existing individual PDF generators in utils/pdf_report.py."""
    df = pd.DataFrame({f: [0.1] for f in load_selected_features()})
    voc_pdf = generate_voc_report(df, "Cancer", 90.0, [0.05, 0.90, 0.05], ["Benign", "Cancer", "Control"])
    assert voc_pdf is not None and len(voc_pdf) > 500

    audio_findings = {
        "diagnostic_classification": {"sound_type": "Wheeze", "anomaly_status": "Abnormal", "confidence_score": 0.9, "severity_level": "Mild"},
        "acoustic_features": {"estimated_frequency_hz": 300, "relative_rms_amplitude": 120, "estimated_duration_sec": 3.0}
    }
    audio_pdf = generate_audio_report(audio_findings)
    assert audio_pdf is not None and len(audio_pdf) > 500
