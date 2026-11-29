"""
JIVA Result Aggregator.
Consolidates outputs from all executed modules into a single source of truth.
Normalizes findings, preserves confidence values without averaging them,
and detects cross-modality correlations and discrepancies.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

from agent.schemas import ExecutionPlan, ValidatedInput, ModuleOutput, ModuleStatus, AggregatedResult


class ResultAggregator:
    """Normalizes and aggregates module findings across multiple modalities."""

    def aggregate(
        self,
        session_id: str,
        execution_plan: ExecutionPlan,
        validated_inputs: List[ValidatedInput],
        module_results: Dict[str, ModuleOutput],
        patient_info: Optional[Dict[str, Any]] = None,
        evaluation_mode: str = "USER"
    ) -> AggregatedResult:
        """
        Consolidates execution outputs into an AggregatedResult object with full provenance tracking.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        successful_modules: List[str] = []
        failed_modules: List[str] = []
        skipped_modules: List[str] = []
        unavailable_modules: List[str] = []

        for name, out in module_results.items():
            if out.status == ModuleStatus.SUCCESS:
                successful_modules.append(name)
            elif out.status == ModuleStatus.FAILED:
                failed_modules.append(name)
            elif out.status == ModuleStatus.SKIPPED:
                skipped_modules.append(name)
            elif out.status == ModuleStatus.UNAVAILABLE:
                unavailable_modules.append(name)

        # Detect correlations and discrepancies across successful modules
        correlations, discrepancies = self._analyze_cross_modality_relations(module_results)

        # Collect recommended actions from successful modules
        # Audio signal heuristics must NOT generate clinical procedural recommendations (e.g. spirometry)
        recommended_actions = []
        for name in successful_modules:
            if name == "audio":
                continue
            data = module_results[name].data
            act = data.get("recommended_action") or data.get("recommended_followup")
            if act and act not in recommended_actions:
                recommended_actions.append(f"[{name.upper()}] {act}")

        if "audio" in successful_modules:
            recommended_actions.append(
                "[AUDIO] Clinical auscultation by a qualified physician is recommended to correlate experimental acoustic findings."
            )

        # Safe inputs summary and files evaluated - basenames only to prevent sensitive path exposure
        inputs_summary = []
        files_evaluated = []
        source_type_label = "DEMONSTRATION ASSET" if evaluation_mode == "DEMO" else "USER UPLOAD"

        for inp in validated_inputs:
            clean_name = Path(inp.source_name).name if inp.source_name else "unnamed_input"
            mod_key = inp.modality.value

            # Determine status of this input
            mod_status = "unmapped"
            err_msg = None
            if mod_key in module_results:
                mod_status = module_results[mod_key].status.value
                err_msg = module_results[mod_key].error
            elif not inp.is_valid:
                mod_status = "rejected_by_validation"
                err_msg = inp.validation_message

            inputs_summary.append({
                "source_name": clean_name,
                "modality": mod_key,
                "is_valid": inp.is_valid,
                "message": inp.validation_message
            })

            files_evaluated.append({
                "filename": clean_name,
                "modality": mod_key,
                "is_valid": inp.is_valid,
                "status": mod_status,
                "source_type": source_type_label,
                "error": err_msg
            })

        data_source_type = (
            "Demonstration Benchmark Assets (Pre-configured Research Samples)"
            if evaluation_mode == "DEMO"
            else "User-Uploaded Patient Files"
        )

        return AggregatedResult(
            session_id=session_id,
            timestamp=timestamp,
            patient_info=patient_info or {},
            inputs_detected=inputs_summary,
            execution_plan=execution_plan.selected_modules,
            module_results=module_results,
            successful_modules=successful_modules,
            failed_modules=failed_modules,
            skipped_modules=skipped_modules,
            unavailable_modules=unavailable_modules,
            evaluation_mode=evaluation_mode,
            data_source_type=data_source_type,
            files_evaluated=files_evaluated,
            cross_modal_correlations=correlations,
            discrepancies=discrepancies,
            recommended_actions=recommended_actions
        )

    def _analyze_cross_modality_relations(
        self,
        results: Dict[str, ModuleOutput]
    ) -> tuple[List[str], List[str]]:
        """
        Identifies biological and observational relationships across executed modalities.
        Never averages confidence values into an arbitrary combined score.
        Describes cross-modal agreement as observational synergy, not proof of clinical correlation.
        """
        correlations: List[str] = []
        discrepancies: List[str] = []

        has_voc = "voc" in results and results["voc"].status == ModuleStatus.SUCCESS
        has_audio = "audio" in results and results["audio"].status == ModuleStatus.SUCCESS
        has_xray = "xray" in results and results["xray"].status == ModuleStatus.SUCCESS
        has_video = "video" in results and results["video"].status == ModuleStatus.SUCCESS

        voc_pred = results["voc"].data.get("predicted_class") if has_voc else None
        audio_sound = results["audio"].data.get("sound_type", "") if has_audio else ""
        audio_anomaly = results["audio"].data.get("anomaly_status", "") if has_audio else ""
        xray_finding = results["xray"].data.get("primary_finding", "") if has_xray else ""
        video_hr = results["video"].data.get("heart_rate") if has_video else None

        # 1. VOC & X-ray Cross-Correlation
        if has_voc and has_xray:
            if voc_pred == "Cancer" and "Infiltrate" in xray_finding:
                correlations.append(
                    "Independent Multimodal Alignment: Both modalities independently identified potential pulmonary abnormalities. "
                    "Exhaled VOC breath classification predicted a malignant biomarker profile, and chest radiograph analysis "
                    "reported focal opacity/infiltrate. Independent findings are congruent in flagging potential abnormalities; "
                    "this observation requires comprehensive clinical evaluation by a physician."
                )
            elif voc_pred == "Control" and "Clear Lung Fields" in xray_finding:
                correlations.append(
                    "Healthy Baseline Agreement: VOC biomarker concentrations fall within normal physiological limits, "
                    "congruent with unremarkable clear lung fields on chest radiograph. Both independent screening observations "
                    "are non-acute; findings require routine clinical correlation."
                )
            elif voc_pred == "Cancer" and "Clear Lung Fields" in xray_finding:
                discrepancies.append(
                    "Modal Discrepancy: Discordant observations detected between breath VOC and chest radiograph analysis. "
                    "The breath VOC classifier predicted elevated cancer biomarkers, whereas chest radiograph image analysis "
                    "reported clear lung fields. These results represent independent, unvalidated screening modalities evaluating "
                    "different physiological targets (biochemical vs. structural). Discordant findings require qualified clinical "
                    "interpretation and correlation with patient medical history; no specific diagnostic procedure or etiology is inferred."
                )
            elif voc_pred == "Control" and "Infiltrate" in xray_finding:
                discrepancies.append(
                    "Modal Discrepancy: Discordant observations detected between breath VOC and chest radiograph analysis. "
                    "Chest radiograph analysis reported focal pulmonary opacity/infiltrate, while the breath VOC classifier "
                    "reported biomarker concentrations within healthy control parameters. Findings are discordant and require "
                    "qualified clinical evaluation to determine clinical significance."
                )

        # 2. Audio & X-ray Cross-Correlation (Observational, non-clinical wheeze claim)
        if has_audio and has_xray:
            if "Crackles" in audio_sound and "Infiltrate" in xray_finding:
                correlations.append(
                    "Cardiopulmonary-Radiological Alignment: Cardiopulmonary acoustic signal heuristics noted discontinuous acoustic patterns "
                    f"({audio_sound}), concurrent with focal parenchymal opacity reported on chest radiograph ({xray_finding}). "
                    "These represent independent observational screening findings (experimental acoustic heuristics vs. structural imaging) "
                    "and do NOT constitute clinical proof of disease correlation; formal clinical auscultation and physician evaluation are required."
                )
            elif "Wheeze" in audio_sound and "Clear Lung Fields" in xray_finding:
                correlations.append(
                    "Cardiopulmonary Observation: Acoustic signal-processing heuristics indicated continuous frequency patterns "
                    f"categorized as ({audio_sound}), without gross focal opacity on chest radiograph. "
                    "This is an unvalidated acoustic signal heuristic, not confirmed clinical wheezing. Clinical physical examination by a physician is required."
                )

        # 3. Video (rPPG Heart Rate) & Audio / Hemodynamics
        if has_video and has_audio:
            if video_hr and video_hr > 100 and "Abnormal" in audio_anomaly:
                correlations.append(
                    "Cardiopulmonary-Hemodynamic Observation: Remote photoplethysmography estimated an elevated resting heart rate "
                    f"({video_hr:.1f} BPM) concurrently with experimental acoustic signal irregularities ({audio_sound}). "
                    "Observations represent screening alerts and warrant professional medical examination and clinical vital sign verification."
                )

        return correlations, discrepancies

        return correlations, discrepancies
