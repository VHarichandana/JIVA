"""
JIVA Summary Generator.
Generates an evidence-grounded, multi-modal screening narrative from AggregatedResult.
Follows strict healthcare safety principles:
- Distinguishes measurements, predictions, and interpretations.
- Explicitly addresses missing/failed modules without treating them as normal findings.
- Documents cross-modality correlations and discrepancies.
- Strictly avoids fabricating clinical findings or definitive diagnoses.
"""

from agent.schemas import AggregatedResult, ModuleStatus


class SummaryGenerator:
    """Synthesizes multimodal analysis outputs into a comprehensive screening narrative."""

    def generate_summary(self, result: AggregatedResult) -> AggregatedResult:
        """
        Populates overall_summary and clinical_impression on the AggregatedResult.
        Uses deterministic, evidence-grounded rules.
        """
        lines = []
        impressions = []

        # 1. Modality Coverage Overview
        total_planned = len(result.execution_plan)
        successful_count = len(result.successful_modules)

        if total_planned == 0:
            result.overall_summary = "No modules were executed as no valid input modalities were provided."
            result.clinical_impression = "Inconclusive screening: No diagnostic data available."
            return result

        lines.append(f"Multimodal screening evaluated {successful_count} of {total_planned} requested modalities.")

        # 2. Individual Module Findings
        # A. VOC Breath Biomarkers
        if "voc" in result.module_results and result.module_results["voc"].status == ModuleStatus.SUCCESS:
            voc_data = result.module_results["voc"].data
            pred_cls = voc_data.get("predicted_class", "Unknown")
            conf = voc_data.get("confidence_pct", 0.0)
            compounds = voc_data.get("evaluated_biomarkers_count", 27)

            lines.append(
                f"• VOC Breath Biomarkers: Exhaled breath metabolic profile classified as {pred_cls.upper()} "
                f"({conf:.1f}% model confidence) across {compounds} evaluated volatile organic metabolites."
            )
            if pred_cls == "Cancer":
                impressions.append("Breath VOC profile exhibits significant volatile biomarker elevations indicative of pulmonary malignancy risk.")
            elif pred_cls == "Benign":
                impressions.append("Breath VOC alterations consistent with benign non-malignant pulmonary processes.")
            else:
                impressions.append("Breath VOC biomarker concentrations lie within typical healthy physiological baseline ranges.")

        # B. Cardiopulmonary Audio
        if "audio" in result.module_results and result.module_results["audio"].status == ModuleStatus.SUCCESS:
            audio_data = result.module_results["audio"].data
            sound = audio_data.get("sound_type", "Not specified")
            status = audio_data.get("anomaly_status", "Not evaluated")
            conf = audio_data.get("confidence_pct", 0.0)
            sev = audio_data.get("severity_level", "Unknown")

            lines.append(
                f"• Cardiopulmonary Audio (Acoustic Signal Heuristics): {status} ({sound}) with {conf:.1f}% heuristic score. "
                f"Severity level: {sev} (Experimental signal metric; unvalidated clinical classifier)."
            )
            if "Abnormal" in status:
                impressions.append(
                    f"Acoustic signal heuristics flagged frequency/energy irregularity ({sound}); "
                    "requires formal clinical auscultation by a healthcare provider."
                )

        # C. Chest X-ray
        if "xray" in result.module_results and result.module_results["xray"].status == ModuleStatus.SUCCESS:
            xray_data = result.module_results["xray"].data
            finding = xray_data.get("primary_finding", "Not specified")
            risk = xray_data.get("risk_assessment", "Not specified")
            conf = xray_data.get("confidence_pct", 0.0)

            lines.append(
                f"• Chest Radiograph (X-ray): {finding}. Risk stratification: {risk} ({conf:.1f}% confidence)."
            )
            if "Infiltrate" in finding or "Opacity" in finding:
                impressions.append(f"Radiological screening identifies focal structural opacity ({finding}).")

        # D. Video rPPG Vital Signs
        if "video" in result.module_results and result.module_results["video"].status == ModuleStatus.SUCCESS:
            vid_data = result.module_results["video"].data
            hr = vid_data.get("heart_rate", 0.0)
            status = vid_data.get("status_classification", "Normal")
            quality = vid_data.get("signal_quality", "Unknown")

            lines.append(
                f"• Video rPPG Hemodynamics: Estimated resting heart rate of {hr:.1f} BPM ({status}). "
                f"Recovered facial pulse waveform signal quality: {quality}."
            )
            if hr > 100 or hr < 60:
                impressions.append(f"Remote photoplethysmography detects non-baseline resting heart rate ({hr:.1f} BPM, {status}).")

        # 3. Cross-Modal Correlations and Discrepancies
        if result.cross_modal_correlations:
            lines.append("\nCombined Multimodal Correlations:")
            for corr in result.cross_modal_correlations:
                lines.append(f"  - {corr}")

        if result.discrepancies:
            lines.append("\nCross-Modality Discrepancies:")
            for disc in result.discrepancies:
                lines.append(f"  - {disc}")

        # 4. Incomplete, Failed, or Unrequested Modality Notice (Critical Safety Requirement)
        incomplete = result.failed_modules + result.skipped_modules + result.unavailable_modules
        all_supported = ["voc", "video", "audio", "xray"]
        unrequested = [m for m in all_supported if m not in result.execution_plan]

        if incomplete or unrequested:
            parts = []
            if incomplete:
                parts.append(f"Modalities not executed/failed: {', '.join(incomplete).upper()}")
            if unrequested:
                parts.append(f"Modalities not requested: {', '.join(unrequested).upper()}")

            lines.append(
                f"\nNotice on Partial Coverage: {'; '.join(parts)}. "
                "Unexecuted, failed, or unrequested modalities must NOT be interpreted as negative or normal medical findings."
            )

        # 5. Compile Overall Clinical Impression
        if not impressions:
            if successful_count > 0:
                clinical_impression = (
                    f"Within evaluated parameters for executed modalities ({', '.join(result.successful_modules).upper()}), "
                    "no acute abnormal observations were identified by the respective screening models. "
                    "This does NOT imply complete health or normal status for unexecuted or unrequested modalities. "
                    "All findings require correlation with clinical history and physical examination by a qualified physician."
                )
            else:
                clinical_impression = "Inconclusive screening: No diagnostic data could be evaluated."
        else:
            clinical_impression = " ".join(impressions) + " Observations are research-prototype outputs and require qualified clinical correlation."

        result.overall_summary = "\n".join(lines)
        result.clinical_impression = clinical_impression

        return result
