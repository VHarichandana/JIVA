"""
VOC (Volatile Organic Compounds) Analysis Adapter.
Executes the trained JIVA 27-biomarker breath classification pipeline.
"""

import io
import time
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional

from agent.schemas import ValidatedInput, ModuleOutput, ModuleStatus, InputModality
from agent.adapters.base_adapter import BaseModuleAdapter


class VocAdapter(BaseModuleAdapter):
    """Adapter for Exhaled Breath VOC Biomarker Analysis."""

    def __init__(self, models_dir: Optional[str] = None):
        if models_dir:
            self.models_dir = Path(models_dir)
        else:
            self.models_dir = Path(__file__).resolve().parent.parent.parent / "models"

        self._classifier = None
        self._label_encoder = None
        self._selected_features = None
        self._preprocessing_pipeline = None
        self._classifier_metadata = None

    @property
    def name(self) -> str:
        return "voc"

    @property
    def supported_modality(self) -> InputModality:
        return InputModality.VOC

    def _load_artifacts(self) -> bool:
        """Loads cached models and metadata safely."""
        try:
            if self._classifier is None:
                clf_path = self.models_dir / "best_classifier.pkl"
                if not clf_path.exists():
                    return False
                with open(clf_path, "rb") as f:
                    self._classifier = pickle.load(f)

            if self._label_encoder is None:
                le_path = self.models_dir / "label_encoder.pkl"
                if not le_path.exists():
                    return False
                with open(le_path, "rb") as f:
                    self._label_encoder = pickle.load(f)

            if self._selected_features is None:
                feat_path = self.models_dir / "selected_features.pkl"
                if not feat_path.exists():
                    return False
                with open(feat_path, "rb") as f:
                    self._selected_features = pickle.load(f)

            if self._classifier_metadata is None:
                meta_path = self.models_dir / "classifier_metadata.pkl"
                if meta_path.exists():
                    with open(meta_path, "rb") as f:
                        self._classifier_metadata = pickle.load(f)
                else:
                    self._classifier_metadata = {}

            if self._preprocessing_pipeline is None:
                prep_path = self.models_dir / "preprocessing_pipeline.pkl"
                if prep_path.exists():
                    with open(prep_path, "rb") as f:
                        self._preprocessing_pipeline = pickle.load(f)

            return True
        except Exception:
            return False

    def is_available(self) -> bool:
        """Checks if all necessary model artifacts are present and readable."""
        return self._load_artifacts()

    def execute(self, validated_input: ValidatedInput, context: Optional[Dict[str, Any]] = None) -> ModuleOutput:
        """
        Executes VOC classification on the input DataFrame or CSV bytes.
        """
        start_time = time.time()

        if not self.is_available():
            return ModuleOutput(
                module=self.name,
                status=ModuleStatus.UNAVAILABLE,
                error="VOC model artifacts are missing or unreadable.",
                execution_time_sec=time.time() - start_time
            )

        try:
            # 1. Parse input data into DataFrame
            df = None
            if "dataframe" in validated_input.metadata and isinstance(validated_input.metadata["dataframe"], pd.DataFrame):
                df = validated_input.metadata["dataframe"]
            elif validated_input.file_bytes:
                df = pd.read_csv(io.BytesIO(validated_input.file_bytes))
            elif validated_input.file_path and Path(validated_input.file_path).exists():
                df = pd.read_csv(validated_input.file_path)
            else:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error="No readable CSV data or DataFrame found in input.",
                    execution_time_sec=time.time() - start_time
                )

            # Strip column whitespace
            df.columns = [str(c).strip() for c in df.columns]

            # 2. Validate required features
            missing_cols = [c for c in self._selected_features if c not in df.columns]
            if missing_cols:
                return ModuleOutput(
                    module=self.name,
                    status=ModuleStatus.FAILED,
                    error=f"Input CSV is missing {len(missing_cols)} required VOC biomarker columns: {missing_cols[:5]}...",
                    metadata={"missing_columns": missing_cols},
                    execution_time_sec=time.time() - start_time
                )

            # Select first sample row if multiple rows present
            input_features_df = df[self._selected_features].iloc[0:1]

            # 3. Predict class probabilities
            is_full_pipeline = hasattr(self._classifier, "steps") or type(self._classifier).__name__ == "Pipeline"

            if is_full_pipeline:
                probabilities = self._classifier.predict_proba(input_features_df)[0]
            else:
                if self._preprocessing_pipeline is not None:
                    transformed = self._preprocessing_pipeline.transform(input_features_df)
                    probabilities = self._classifier.predict_proba(transformed)[0]
                else:
                    probabilities = self._classifier.predict_proba(input_features_df)[0]

            predicted_idx = int(np.argmax(probabilities))
            classes = self._label_encoder.classes_.tolist()
            predicted_class = str(classes[predicted_idx])
            confidence_pct = float(probabilities[predicted_idx] * 100)

            # Build probability map
            prob_dict = {str(c): round(float(p), 4) for c, p in zip(classes, probabilities)}

            # Clinical interpretation
            if predicted_class == "Cancer":
                impression = (
                    "Patient breath profile exhibits significant volatile biomarker characteristics "
                    "associated with malignant pulmonary neoplasms. High-sensitivity ensemble screening warrants prompt clinical follow-up."
                )
                action = "Recommend urgent comprehensive pulmonary consultation and Low-Dose CT (LDCT)."
            elif predicted_class == "Benign":
                impression = (
                    "Biomarker pattern is consistent with benign pulmonary alterations. "
                    "Regular monitoring and clinical correlation advised."
                )
                action = "Recommend routine outpatient pulmonary follow-up and symptom monitoring."
            else:
                impression = (
                    "Breath VOC concentrations fall within expected healthy control physiological baseline limits."
                )
                action = "Routine annual health screening recommended."

            summary = (
                f"VOC profile classified as {predicted_class.upper()} with {confidence_pct:.2f}% confidence. "
                f"Evaluated {len(self._selected_features)} volatile biomarkers."
            )

            data = {
                "predicted_class": predicted_class,
                "confidence_pct": round(confidence_pct, 2),
                "probabilities": prob_dict,
                "classes": classes,
                "evaluated_biomarkers_count": len(self._selected_features),
                "biomarker_concentrations": {
                    col: round(float(input_features_df[col].iloc[0]), 4)
                    for col in self._selected_features[:10]  # Store top 10 in data payload for brevity
                },
                "all_biomarkers": {
                    col: float(input_features_df[col].iloc[0])
                    for col in self._selected_features
                },
                "clinical_impression": impression,
                "recommended_action": action,
                "model_name": self._classifier_metadata.get("model_name", "Bagging Ensemble Classifier"),
                "benchmark_accuracy": self._classifier_metadata.get("accuracy", 0.8023),
                "malignant_recall": self._classifier_metadata.get("cancer_recall", 0.9062)
            }

            metadata = {
                "source_file": Path(validated_input.source_name).name,
                "rows_in_file": len(df),
                "modality": "Exhaled Breath VOC"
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
                error=f"VOC analysis computation failed: {str(e)}",
                execution_time_sec=time.time() - start_time
            )
