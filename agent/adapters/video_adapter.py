"""
PhysFormer Video rPPG Vital Signs Adapter.
Executes face tracking, temporal ViT cross-attention, and heart-rate estimation.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from utils.video_processor import process_face_video, PHYSFORMER_MODEL_PATH


class VideoAdapter(BaseModuleAdapter):
    """Adapter for Facial Video Remote Photoplethysmography (rPPG)."""

    @property
    def name(self) -> str:
        return "video"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.VIDEO

    def is_available(self) -> bool:
        """Verifies checkpoint existence for PhysFormer Spatio-Temporal ViT."""
        candidates = [
            PHYSFORMER_MODEL_PATH,
            Path(__file__).resolve().parent.parent.parent / "models" / "Physformer_VIPL_fold1.pkl",
            "models/Physformer_VIPL_fold1.pkl"
        ]
        return any(Path(c).exists() for c in candidates)

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        start_time = time.time()

        if not self.is_available():
            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.UNAVAILABLE,
                error="PhysFormer model checkpoint ('Physformer_VIPL_fold1.pkl') is not found.",
                execution_time_sec=time.time() - start_time
            )

        try:
            # 1. Determine video source
            video_source = None
            if validated_input.file_path and Path(validated_input.file_path).exists():
                video_source = validated_input.file_path
            elif validated_input.file_bytes:
                video_source = validated_input.file_bytes

            if not video_source:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="Video input stream or file is missing.",
                    execution_time_sec=time.time() - start_time
                )

            is_pre_cropped = False
            if context and context.get("is_pre_cropped"):
                is_pre_cropped = True

            # 2. Execute PhysFormer inference pipeline
            findings = process_face_video(
                video_source=video_source,
                is_pre_cropped=is_pre_cropped
            )

            bpm = float(findings.get("heart_rate", 0.0))
            classification = findings.get("status_classification", "Normal")
            confidence = float(findings.get("confidence_score", 0.0))
            quality = findings.get("signal_quality", "Unknown")
            snr = float(findings.get("snr_db", 0.0))

            summary = (
                f"Estimated Heart Rate: {bpm:.1f} BPM ({classification}). "
                f"Signal quality: {quality} (SNR: {snr:.1f} dB, Confidence: {confidence * 100:.1f}%)."
            )

            data = {
                "heart_rate": bpm,
                "unit": findings.get("unit", "BPM"),
                "status_classification": classification,
                "confidence_score": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "signal_quality": quality,
                "snr_db": snr,
                "fps": findings.get("fps", 30.0),
                "frames_analyzed": findings.get("frames_analyzed", 160),
                "duration_analyzed_sec": findings.get("duration_analyzed_sec", 5.33),
                "face_detected": findings.get("face_detected", False),
                "clinical_impression": findings.get("clinical_impression", ""),
                "recommended_action": findings.get("recommended_action", ""),
                "rppg_dominant_freq_hz": findings.get("dominant_freq_hz", 0.0)
            }

            metadata = {
                "source_file": Path(validated_input.source_name).name,
                "total_frames": findings.get("total_frames", 160),
                "device": findings.get("device", "cpu"),
                "modality": "Facial Video rPPG"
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
                error=f"Video rPPG processing failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
