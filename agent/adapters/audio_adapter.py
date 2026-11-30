"""
Cardiopulmonary Audio Analysis Adapter.
Executes acoustic signal processing heuristics (RMS energy and spectral estimation)
for respiratory sound assessment.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from pages.audio_analysis import run_audio_analysis


class AudioAdapter(BaseModuleAdapter):
    """Adapter for Cardiopulmonary Auscultation Audio Analysis via Signal-Processing Heuristics."""

    @property
    def name(self) -> str:
        return "audio"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.AUDIO

    def is_available(self) -> bool:
        """Cardiopulmonary audio engine uses acoustic signal-processing heuristics (RMS energy / frequency rules)."""
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        start_time = time.time()

        try:
            # 1. Retrieve audio bytes
            audio_bytes = None
            if validated_input.file_bytes:
                audio_bytes = validated_input.file_bytes
            elif validated_input.file_path and Path(validated_input.file_path).exists():
                with open(validated_input.file_path, "rb") as f:
                    audio_bytes = f.read()

            if not audio_bytes or len(audio_bytes) == 0:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="Audio input is empty or inaccessible.",
                    execution_time_sec=time.time() - start_time
                )

            # 2. Fallback model configuration for robust environment execution
            model_dict = {
                "processor": None,
                "model": None,
                "mode": "acoustic_analysis",
                "available": True
            }

            prompt_text = "Identify clinically relevant abnormalities in this cardiopulmonary recording."

            # 3. Execute analysis
            findings = run_audio_analysis(
                model_dict=model_dict,
                audio_bytes=audio_bytes,
                filename=validated_input.source_name,
                prompt_text=prompt_text
            )

            diag = findings.get("diagnostic_classification", {})
            acoustic = findings.get("acoustic_features", {})

            sound_type = diag.get("sound_type", "Unknown")
            anomaly = diag.get("anomaly_status", "Not evaluated")
            confidence = float(diag.get("confidence_score", 0.0))
            severity = diag.get("severity_level", "Unknown")
            source_filename = Path(validated_input.source_name).name

            summary = (
                f"Cardiopulmonary audio processed via experimental acoustic signal heuristics "
                f"(RMS energy: {acoustic.get('rms_value', 0.0):.1f}, Freq est: {acoustic.get('frequency_estimate_hz', 0.0):.1f} Hz). "
                f"Acoustic feature pattern: {sound_type} (Heuristic score: {confidence * 100:.1f}%, unvalidated metric). "
                f"Requires professional clinical auscultation by a physician."
            )

            data = {
                "sound_type": sound_type,
                "anomaly_status": anomaly,
                "confidence_score": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "heuristic_score": confidence,
                "score_type": "Experimental Acoustic Heuristic Metric (Non-Probabilistic)",
                "is_clinical_confidence": False,
                "severity_level": severity,
                "acoustic_features": acoustic,
                "clinical_impression": (
                    "Experimental acoustic signal processing detected energy and frequency patterns. "
                    "Findings require clinical auscultation by a qualified physician."
                ),
                "recommended_action": (
                    "Experimental acoustic heuristic only. Formal clinical auscultation by a qualified "
                    "physician is required; heuristic acoustic metrics do not support diagnostic orders, "
                    "treatment, or spirometry."
                ),
                "audio_file": source_filename,
                "analysis_method": "signal_processing_heuristics"
            }

            metadata = {
                "source_file": source_filename,
                "duration_seconds": acoustic.get("estimated_duration_sec", 0.0),
                "modality": "Cardiopulmonary Audio (Signal-Processing Heuristics)",
                "analysis_method": (
                    "Acoustic signal processing heuristics (RMS energy and frequency estimation rules; "
                    "non-deep-learning, unvalidated)"
                ),
                "is_validated_clinical_model": False
            }

            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.SUCCESS,
                data=data,
                summary=summary,
                metadata=metadata,
                execution_time_sec=time.time() - start_time
            )

        except Exception as e:
            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.FAILED,
                error=f"Audio analysis failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
