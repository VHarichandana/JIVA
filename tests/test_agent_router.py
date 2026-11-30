"""
Unit tests for JIVA Intelligent Router.
Covers:
- Single-modality routing (video-only, audio-only, VOC-only, X-ray-only)
- Multi-modality routing
- Allowlist validation
- Fallback routing & Laya-aligned typed decision outputs
"""

import pytest
from agent.router import IntelligentRouter
from agent.schemas import ValidatedInput, InputModality


@pytest.fixture
def router():
    return IntelligentRouter()


def test_router_empty_inputs(router):
    plan = router.route([])
    assert len(plan.selected_modules) == 0
    assert plan.is_validated
    assert len(plan.warnings) > 0


def test_router_video_only(router):
    """Scenario 2: Video-only input."""
    inp = ValidatedInput(modality=InputModality.VIDEO, source_name="face.mp4", is_valid=True)
    plan = router.route([inp])
    assert plan.selected_modules == ["video"]
    assert "video" in plan.input_mappings


def test_router_audio_only(router):
    """Scenario 3: Audio-only input."""
    inp = ValidatedInput(modality=InputModality.AUDIO, source_name="cough.wav", is_valid=True)
    plan = router.route([inp])
    assert plan.selected_modules == ["audio"]


def test_router_voc_only(router):
    """Scenario 4: VOC-only input."""
    inp = ValidatedInput(modality=InputModality.VOC, source_name="breath.csv", is_valid=True)
    plan = router.route([inp])
    assert plan.selected_modules == ["voc"]


def test_router_xray_only(router):
    """Scenario 6: X-ray-only input."""
    inp = ValidatedInput(modality=InputModality.XRAY, source_name="chest.png", is_valid=True)
    plan = router.route([inp])
    assert plan.selected_modules == ["xray"]


def test_router_multiple_modalities(router):
    """Scenario 7: Multiple valid modalities simultaneously."""
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="voc.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="audio.wav", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="xray.jpg", is_valid=True),
        ValidatedInput(modality=InputModality.VIDEO, source_name="video.mp4", is_valid=True),
    ]
    plan = router.route(inputs)
    assert set(plan.selected_modules) == {"voc", "audio", "xray", "video"}
    assert len(plan.input_mappings) == 4


def test_router_ignores_invalid_inputs(router):
    """Ensures invalid or rejected inputs are never scheduled."""
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="bad.csv", is_valid=False, validation_message="Missing cols"),
        ValidatedInput(modality=InputModality.AUDIO, source_name="valid.wav", is_valid=True)
    ]
    plan = router.route(inputs)
    assert plan.selected_modules == ["audio"]
    assert "voc" not in plan.selected_modules


def test_router_allowlist_enforcement():
    """Ensures modules not in the allowlist are denied execution."""
    restricted_router = IntelligentRouter(allowlist={"voc", "audio"})
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="voc.csv", is_valid=True),
        ValidatedInput(modality=InputModality.XRAY, source_name="xray.jpg", is_valid=True)
    ]
    plan = restricted_router.route(inputs)
    assert plan.selected_modules == ["voc"]
    assert "xray" not in plan.selected_modules


def test_router_typed_decision_laya(router):
    """Tests Laya-compatible typed decision contract evaluation."""
    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="voc.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="audio.wav", is_valid=True)
    ]
    decision = router.evaluate_typed_decision(inputs)
    assert decision["type"] == "choice"
    assert "voc+audio" in decision["choice"]
    assert decision["confidence"] == 1.0
    assert decision["is_actionable"] is True
