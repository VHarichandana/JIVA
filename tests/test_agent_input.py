"""
Unit tests for JIVA Input Analyzer.
Covers:
- No input provided
- Valid VOC CSV with 27 required biomarkers
- Invalid VOC CSV (missing columns, non-numeric values, arbitrary CSV)
- Cardiopulmonary Audio validation
- Chest X-ray image validation
- Facial Video validation
- Unsupported file types
- Corrupted and 0-byte inputs
"""

import io
import pytest
import pandas as pd
from PIL import Image

from agent.input_analyzer import InputAnalyzer, VOC_REQUIRED_FEATURES
from agent.schemas import InputModality


@pytest.fixture
def analyzer():
    return InputAnalyzer()


@pytest.fixture
def valid_voc_df():
    data = {feat: [0.25] for feat in VOC_REQUIRED_FEATURES}
    return pd.DataFrame(data)


@pytest.fixture
def valid_voc_csv_bytes(valid_voc_df):
    buf = io.StringIO()
    valid_voc_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_no_input_provided(analyzer):
    """Scenario 1: No input provided."""
    results = analyzer.analyze_batch([])
    assert len(results) == 0

    res = analyzer.analyze_single(None, default_name="none_test")
    assert not res.is_valid
    assert res.modality == InputModality.UNKNOWN


def test_valid_voc_csv(analyzer, valid_voc_csv_bytes):
    """Scenario 4: Valid VOC CSV with 27 required biomarkers."""
    res = analyzer.analyze_single(valid_voc_csv_bytes, default_name="patient_voc.csv")
    assert res.is_valid
    assert res.modality == InputModality.VOC
    assert "dataframe" in res.metadata
    assert len(res.metadata["dataframe"].columns) == 27


def test_invalid_voc_csv_missing_columns(analyzer):
    """Scenario 5: Invalid VOC CSV with missing biomarker columns."""
    # CSV with only 3 columns instead of 27
    df = pd.DataFrame({"CH2O": [0.1], "C2H4O": [0.2], "ArbitraryCol": [10.0]})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode("utf-8")

    res = analyzer.analyze_single(csv_bytes, default_name="incomplete.csv")
    assert not res.is_valid
    assert res.modality == InputModality.VOC
    assert "Missing" in res.validation_message


def test_arbitrary_csv_not_classified_as_valid_voc(analyzer):
    """Ensure arbitrary non-medical CSV files are rejected."""
    df = pd.DataFrame({"Customer": ["Alice", "Bob"], "Revenue": [100, 200]})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode("utf-8")

    res = analyzer.analyze_single(csv_bytes, default_name="sales.csv")
    assert not res.is_valid
    assert res.modality == InputModality.VOC
    assert "Missing" in res.validation_message


def test_valid_audio_input(analyzer):
    """Scenario 3: Audio input validation."""
    # Synthetic RIFF WAV bytes
    dummy_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00" + b"\x00" * 200
    res = analyzer.analyze_single(dummy_wav, default_name="cough.wav")
    assert res.is_valid
    assert res.modality == InputModality.AUDIO


def test_valid_xray_image(analyzer):
    """Scenario 6: X-ray image input validation."""
    img = Image.new("L", (128, 128), color=120)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    res = analyzer.analyze_single(img_bytes, default_name="chest.jpeg")
    assert res.is_valid
    assert res.modality == InputModality.XRAY
    assert res.metadata["width"] == 128


def test_valid_video_container(analyzer):
    """Scenario 2: Video input validation."""
    dummy_mp4 = b"\x00\x00\x00\x20ftypmp42\x00\x00\x00\x00" + b"\x00" * 2000
    res = analyzer.analyze_single(dummy_mp4, default_name="face.mp4")
    assert res.is_valid
    assert res.modality == InputModality.VIDEO


def test_unsupported_file_type(analyzer):
    """Scenario 8: Unsupported file type."""
    bin_data = b"MZ\x90\x00\x03\x00\x00\x00" + b"\x00" * 100
    res = analyzer.analyze_single(bin_data, default_name="binary.exe")
    assert not res.is_valid
    assert res.modality == InputModality.UNKNOWN
    assert "Unsupported file format" in res.validation_message


def test_corrupted_input(analyzer):
    """Scenario 9: Corrupted input."""
    # Corrupted image file
    corrupt_bytes = b"\xff\xd8\xffCORRUPTED_BYTES_NOT_VALID_IMAGE"
    res = analyzer.analyze_single(corrupt_bytes, default_name="bad_image.jpg")
    assert not res.is_valid
    assert "Corrupted or invalid image" in res.validation_message

    # 0-byte file
    empty_res = analyzer.analyze_single(b"", default_name="empty.wav")
    assert not empty_res.is_valid
    assert "empty" in empty_res.validation_message.lower()


def test_multiple_inputs(analyzer, valid_voc_csv_bytes):
    """Scenario 7: Multiple modalities analyzed simultaneously."""
    dummy_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00" + b"\x00" * 200
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    batch = [valid_voc_csv_bytes, dummy_wav, img_bytes]
    results = analyzer.analyze_batch(batch)
    assert len(results) == 3
    assert results[0].modality == InputModality.VOC and results[0].is_valid
    assert results[1].modality == InputModality.AUDIO and results[1].is_valid
    assert results[2].modality == InputModality.XRAY and results[2].is_valid
