"""
Chest X-ray Analysis Adapter.
Executes radiological radiograph inspection and feature classification.
"""

import io
import time
from pathlib import Path
from PIL import Image
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter
from pages.xray_analysis import run_xray_analysis


class XrayAdapter(BaseModuleAdapter):
    """Adapter for Chest Radiograph (X-ray) Inspection."""

    @property
    def name(self) -> str:
        return "xray"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.XRAY

    def is_available(self) -> bool:
        """X-ray engine runs pixel-domain radiological reasoning with native fallback."""
        return True

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        start_time = time.time()

        try:
            # 1. Retrieve PIL Image
            pil_img = None
            if "pil_image" in validated_input.metadata and isinstance(validated_input.metadata["pil_image"], Image.Image):
                pil_img = validated_input.metadata["pil_image"]
            elif validated_input.file_bytes:
                pil_img = Image.open(io.BytesIO(validated_input.file_bytes))
            elif validated_input.file_path and Path(validated_input.file_path).exists():
                pil_img = Image.open(validated_input.file_path)

            if pil_img is None:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="X-ray image could not be loaded or is corrupt.",
                    execution_time_sec=time.time() - start_time
                )

            # 2. Fallback model configuration for robust standalone execution
            model_dict = {
                "processor": None,
                "model": None,
                "mode": "radiological_analysis",
                "available": True
            }

            prompt_text = "Analyze this chest radiograph for lung abnormalities, infiltrates, or consolidation."

            # 3. Execute analysis
            findings = run_xray_analysis(
                model_dict=model_dict,
                pil_image=pil_img,
                filename=validated_input.source_name,
                prompt_text=prompt_text
            )

            cls_info = findings.get("classification", {})
            metrics = findings.get("radiological_metrics", {})
            primary_finding = findings.get("primary_diagnostic_finding", "Unremarkable")
            risk_level = cls_info.get("risk_assessment", "Unspecified")
            confidence = float(cls_info.get("confidence_score", 0.0))

            summary = (
                f"X-ray evaluation: {primary_finding}. "
                f"Risk category: {risk_level} ({confidence * 100:.1f}% confidence)."
            )

            data = {
                "primary_finding": primary_finding,
                "risk_assessment": risk_level,
                "confidence_score": confidence,
                "confidence_pct": round(confidence * 100, 2),
                "detailed_observations": findings.get("detailed_observations", []),
                "clinical_impression": findings.get("clinical_impression", ""),
                "recommended_followup": findings.get("recommended_followup", ""),
                "radiological_metrics": metrics,
                "resolution": findings.get("resolution", f"{pil_img.width} x {pil_img.height} px")
            }

            metadata = {
                "source_file": Path(validated_input.source_name).name,
                "width": pil_img.width,
                "height": pil_img.height,
                "mode": pil_img.mode,
                "modality": "Chest X-ray"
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
                error=f"X-ray analysis failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
