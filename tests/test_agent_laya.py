"""
Tests for Laya Decision Engine Integration into JIVA Agent Router.
Covers:
1. Successful initialization and fallback handling.
2. Successful single-module selection (video, voc, audio, xray).
3. Multiple simultaneous module selections (all 4 modalities, dual modalities).
4. Strict input validation gating: Laya never runs unvalidated or missing inputs.
5. User intent filtering (matching user requests to modules).
6. Laya abstention and review routing (needs_review=True).
7. Confidence gating with min_confidence.
8. Ambiguous and out-of-scope user prompts.
9. Inference exceptions and automatic deterministic fallback.
10. End-to-end JivaAgent execution with Laya routing.
"""

from pathlib import Path
import pytest

from agent.schemas import ValidatedInput, InputModality, ModuleStatus, ModuleOutput
from agent.laya_engine import (
    LayaDecisionEngine,
    MockLayaRunner
)
from agent.router import IntelligentRouter
from agent.module_registry import ModuleRegistry
from agent.adapters.base_adapter import BaseModuleAdapter
from agent import JivaAgent

REPO_ROOT = Path(__file__).resolve().parent.parent


class MockAdapter(BaseModuleAdapter):
    def __init__(self, name: str, modality: InputModality, is_avail: bool = True):
        self._name = name
        self._modality = modality
        self._is_avail = is_avail

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_modality(self) -> InputModality:
        return self._modality

    def is_available(self) -> bool:
        return self._is_avail

    def execute(self, validated_input: ValidatedInput, context=None):
        return ModuleOutput(
            module=self._name,
            status=ModuleStatus.SUCCESS,
            data={"result": f"{self._name} success", "score": 0.95},
            summary=f"{self._name} executed cleanly."
        )


@pytest.fixture
def test_registry():
    """Provides a controlled mock registry with all 4 modalities."""
    reg = ModuleRegistry()
    reg.register(MockAdapter("voc", InputModality.VOC))
    reg.register(MockAdapter("audio", InputModality.AUDIO))
    reg.register(MockAdapter("xray", InputModality.XRAY))
    reg.register(MockAdapter("video", InputModality.VIDEO))
    return reg


@pytest.fixture
def sample_valid_inputs():
    """Sample valid inputs for all 4 modalities."""
    return [
        ValidatedInput(
            modality=InputModality.VOC,
            source_name="patient_voc.csv",
            mime_type="text/csv",
            is_valid=True
        ),
        ValidatedInput(
            modality=InputModality.AUDIO,
            source_name="cough_sound.wav",
            mime_type="audio/wav",
            is_valid=True
        ),
        ValidatedInput(
            modality=InputModality.XRAY,
            source_name="chest_radiograph.jpeg",
            mime_type="image/jpeg",
            is_valid=True
        ),
        ValidatedInput(
            modality=InputModality.VIDEO,
            source_name="facial_rppg.mp4",
            mime_type="video/mp4",
            is_valid=True
        ),
    ]


# -------------------------------------------------------------------------
# 1. Initialization Tests
# -------------------------------------------------------------------------

def test_laya_engine_initialization():
    """Test 1: Verifies engine initializes and exposes availability cleanly."""
    engine = LayaDecisionEngine()
    assert engine is not None
    # Availability is boolean; should not raise uncaught exception
    avail = engine.is_available()
    assert isinstance(avail, bool)


def test_laya_mock_runner_direct():
    """Test 1b: Verifies MockLayaRunner produces valid Laya typed prediction format."""
    runner = MockLayaRunner()
    questions = {
        "run_voc": {"type": "noul", "instructions": "Run VOC?"},
        "run_video": {"type": "noul", "instructions": "Run Video?"}
    }
    state = "CLINICAL DISPATCH: Valid Modality: voc\nUser Request: Check VOC"
    out = runner.predict(state, questions)

    assert "answers" in out
    assert "routing" in out
    assert out["answers"]["run_voc"]["type"] == "noul"
    assert out["answers"]["run_voc"]["confidence"] > 0.5


# -------------------------------------------------------------------------
# 2. Single Modality Selections
# -------------------------------------------------------------------------

def test_laya_single_module_selection_video(test_registry):
    """Test 2: Video-only input with matching user intent."""
    runner = MockLayaRunner(force_decisions={"run_video": True, "run_voc": False, "run_audio": False, "run_xray": False})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.VIDEO, source_name="face.mp4", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Extract heart rate from face video")

    assert plan.routing_engine == "laya"
    assert plan.selected_modules == ["video"]
    assert "video" in plan.input_mappings
    assert plan.input_mappings["video"] == "face.mp4"
    assert not plan.needs_review


def test_laya_single_module_selection_voc(test_registry):
    """Test 3: VOC-only input with matching user intent."""
    runner = MockLayaRunner(force_decisions={"run_voc": True, "run_video": False, "run_audio": False, "run_xray": False})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="breath.csv", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Analyze VOC biomarker breath metabolites")

    assert plan.routing_engine == "laya"
    assert plan.selected_modules == ["voc"]
    assert plan.input_mappings["voc"] == "breath.csv"


def test_laya_single_module_selection_audio(test_registry):
    """Test 4: Audio-only input with matching user intent."""
    runner = MockLayaRunner(force_decisions={"run_audio": True, "run_voc": False, "run_video": False, "run_xray": False})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.AUDIO, source_name="lung_sound.wav", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Auscultate lung cough acoustic patterns")

    assert plan.routing_engine == "laya"
    assert plan.selected_modules == ["audio"]
    assert plan.input_mappings["audio"] == "lung_sound.wav"


def test_laya_single_module_selection_xray(test_registry):
    """Test 5: X-ray only input with matching user intent."""
    runner = MockLayaRunner(force_decisions={"run_xray": True, "run_voc": False, "run_audio": False, "run_video": False})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.XRAY, source_name="chest_xray.png", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Screen chest radiograph for pneumonia and opacity")

    assert plan.routing_engine == "laya"
    assert plan.selected_modules == ["xray"]
    assert plan.input_mappings["xray"] == "chest_xray.png"


# -------------------------------------------------------------------------
# 3. Multiple Simultaneous Module Selections
# -------------------------------------------------------------------------

def test_laya_multiple_simultaneous_all_modalities(test_registry, sample_valid_inputs):
    """Test 6: All 4 modalities provided and selected simultaneously."""
    runner = MockLayaRunner(force_decisions={
        "run_voc": True,
        "run_audio": True,
        "run_xray": True,
        "run_video": True
    })
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    plan = router.route(sample_valid_inputs, user_request="Full comprehensive screening on all available tests")

    assert plan.routing_engine == "laya"
    # Verifies execution order prioritizing lightest (voc) to heaviest (video)
    assert plan.selected_modules == ["voc", "audio", "xray", "video"]
    assert len(plan.input_mappings) == 4
    assert plan.is_validated is True


def test_laya_dual_modalities_voc_audio(test_registry):
    """Test 7: Dual modalities (VOC + Audio) provided together."""
    runner = MockLayaRunner(force_decisions={
        "run_voc": True,
        "run_audio": True,
        "run_xray": False,
        "run_video": False
    })
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.VOC, source_name="voc.csv", is_valid=True),
        ValidatedInput(modality=InputModality.AUDIO, source_name="cough.wav", is_valid=True),
    ]
    plan = router.route(inputs, user_request="Check breath and lung acoustics")

    assert plan.selected_modules == ["voc", "audio"]
    assert "voc" in plan.input_mappings
    assert "audio" in plan.input_mappings


# -------------------------------------------------------------------------
# 4. Strict Input Validation Gating (Intersection Rule)
# -------------------------------------------------------------------------

def test_laya_never_selects_invalid_inputs(test_registry):
    """
    Test 8: Laya attempts to select a module, but its input was rejected by Python.
    Strict Python validation MUST drop the module.
    """
    # Laya model wants to run video and voc
    runner = MockLayaRunner(force_decisions={"run_video": True, "run_voc": True})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        # VOC is valid
        ValidatedInput(modality=InputModality.VOC, source_name="good_voc.csv", is_valid=True),
        # Video is corrupted/invalid
        ValidatedInput(
            modality=InputModality.VIDEO,
            source_name="corrupt.mp4",
            is_valid=False,
            validation_message="Corrupted MP4 container: missing moov atom."
        )
    ]
    plan = router.route(inputs, user_request="Analyze VOC and video")

    # Only VOC should be scheduled; Video must be rejected by the validation gate
    assert "voc" in plan.selected_modules
    assert "video" not in plan.selected_modules
    # Warning must explain the rejection
    assert any("Input Validation Gate" in w or "missing or invalid" in w for w in plan.warnings)


def test_laya_missing_input_when_user_requests_it(test_registry):
    """
    Test 9: User requests X-ray and Laya chooses X-ray, but only Audio was uploaded.
    Python validation MUST reject X-ray due to missing input.
    """
    runner = MockLayaRunner(force_decisions={"run_xray": True, "run_audio": True})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.AUDIO, source_name="audio.wav", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Check chest X-ray for pneumonia and listen to lung sounds")

    # Only audio has a valid input
    assert plan.selected_modules == ["audio"]
    assert "xray" not in plan.selected_modules
    assert any("missing or invalid" in w or "Input Validation Gate" in w for w in plan.warnings)


# -------------------------------------------------------------------------
# 5. Abstention and Review Routing
# -------------------------------------------------------------------------

def test_laya_abstention_and_review_routing(test_registry, sample_valid_inputs):
    """
    Test 10: Laya flags needs_review=True due to model uncertainty.
    Execution plan must flag needs_review=True and record review reasons.
    """
    runner = MockLayaRunner(
        force_decisions={"run_voc": True, "run_audio": True},
        force_needs_review=True,
        force_review_reason="Ambiguous patient symptoms; clinical review requested."
    )
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    plan = router.route(sample_valid_inputs, user_request="General checkup with conflicting notes")

    assert plan.needs_review is True
    assert len(plan.review_reasons) > 0
    assert any("clinical review" in r or "Ambiguous" in r for r in plan.review_reasons)


def test_laya_confidence_gating(test_registry):
    """
    Test 11: Decisions below min_confidence are abstained.
    """
    # Video confidence is 0.40 (below min_confidence 0.70)
    runner = MockLayaRunner(
        force_decisions={"run_video": True},
        force_confidences={"run_video": 0.40}
    )
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    inputs = [
        ValidatedInput(modality=InputModality.VIDEO, source_name="face.mp4", is_valid=True)
    ]
    plan = router.route(inputs, user_request="Check video", min_confidence=0.70)

    # Low-confidence video decision must be abstained
    assert "video" not in plan.selected_modules
    assert plan.needs_review is True


# -------------------------------------------------------------------------
# 6. Ambiguous / Out-of-Scope User Prompts
# -------------------------------------------------------------------------

def test_laya_out_of_scope_user_prompt(test_registry, sample_valid_inputs):
    """
    Test 12: User submits an entirely irrelevant query (e.g. general trivia).
    Laya does not select clinical modules.
    """
    runner = MockLayaRunner(force_decisions={
        "run_voc": False,
        "run_video": False,
        "run_audio": False,
        "run_xray": False
    })
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    plan = router.route(sample_valid_inputs, user_request="What is the stock price of Apple?")

    assert plan.selected_modules == []


# -------------------------------------------------------------------------
# 7. Robustness & Fallback Handling
# -------------------------------------------------------------------------

def test_laya_inference_crash_fallback_to_deterministic(test_registry, sample_valid_inputs):
    """
    Test 13: Laya runner raises an unexpected inference exception (e.g. CUDA error).
    Router MUST NOT crash; it automatically triggers deterministic fallback.
    """
    runner = MockLayaRunner(force_error=RuntimeError("CUDA out of memory simulated error"))
    engine = LayaDecisionEngine(runner=runner, offline_fallback=True)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)

    # Should gracefully catch the exception and fall back to deterministic
    plan = router.route(sample_valid_inputs, user_request="Perform full checkup")

    assert plan.routing_engine == "deterministic_fallback"
    # All 4 valid inputs are still scheduled deterministically
    assert len(plan.selected_modules) == 4
    assert any("Deterministic Fallback" in w or "Inference exception" in w for w in plan.warnings)


def test_laya_disabled_routing(test_registry, sample_valid_inputs):
    """
    Test 14: Router with use_laya=False uses pure deterministic routing directly.
    """
    router = IntelligentRouter(registry=test_registry, use_laya=False)
    plan = router.route(sample_valid_inputs)

    assert plan.routing_engine == "deterministic"
    assert len(plan.selected_modules) == 4


# -------------------------------------------------------------------------
# 8. End-to-End JivaAgent Execution with Laya
# -------------------------------------------------------------------------

def test_jiva_agent_end_to_end_with_laya(test_registry):
    """
    Test 15: Full pipeline test with JivaAgent facade and Laya decision engine.
    Input Analysis -> Laya Typed Decision -> Orchestration -> Aggregation -> Report.
    """
    runner = MockLayaRunner(force_decisions={"run_voc": True, "run_audio": True})
    engine = LayaDecisionEngine(runner=runner)
    router = IntelligentRouter(registry=test_registry, laya_engine=engine)
    agent = JivaAgent(registry=test_registry, router=router)

    # Ingest VOC and Audio files
    voc_csv_path = str(REPO_ROOT / "data" / "lung_cancer.csv")
    audio_path = str(REPO_ROOT / "audio_cough.wav")

    result = agent.run(
        inputs=[voc_csv_path, audio_path],
        user_request="Analyze volatile organic breath compounds and cough audio"
    )

    assert result is not None
    assert result.session_id is not None
    assert len(result.successful_modules) == 2
    assert "voc" in result.successful_modules
    assert "audio" in result.successful_modules
    assert len(result.overall_summary) > 20
    assert len(result.clinical_impression) > 10

    # PDF export test
    pdf_bytes = agent.export_report(result, format="pdf")
    assert pdf_bytes.startswith(b"%PDF")
