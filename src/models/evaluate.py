"""Evaluation engine, cross-validation runner, plotting and artifact persistence for AquaGuard AI."""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend for headless plot generation
import matplotlib.pyplot as plt
import joblib

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root
from src.models.preprocessing_pipeline import (
    FloodFeaturePipeline,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    CLASS_NAMES,
)
from src.models.classifiers import get_model_instances
from src.models.spatial_cv import SpatialBlockCrossValidator, NaiveRandomCrossValidator
from src.models.metrics import compute_multiclass_metrics

logger = setup_logger("models.evaluate")


class ModelEvaluator:
    """Orchestrates model training, spatial vs naive validation, visualization, and persistence."""

    def __init__(self, data_path: Optional[Path] = None):
        self.root = get_project_root()
        self.data_path = (
            data_path
            or self.root / "data" / "processed" / "bhubaneswar_multimodal_dataset.csv"
        )
        self.models_dir = self.root / "artifacts" / "models"
        self.plots_dir = self.root / "artifacts" / "plots"
        self.research_dir = self.root / "research"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self) -> pd.DataFrame:
        """Load multimodal processed dataset."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed dataset not found: {self.data_path}")
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded dataset: {df.shape} from {self.data_path.name}")
        return df

    def evaluate_cv(
        self,
        df: pd.DataFrame,
        validator_type: str = "spatial",
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Run 4-fold Cross-Validation (Spatial Block or Naive Random) across all 5 models.
        """
        if validator_type == "spatial":
            cv = SpatialBlockCrossValidator()
            splits = list(cv.split(df))
            split_label = "Spatial_Block_Holdout_4Fold"
        else:
            cv = NaiveRandomCrossValidator(n_splits=4, random_state=random_state)
            splits = list(cv.split(df, target_col=TARGET_COLUMN))
            split_label = "Naive_Random_Stratified_4Fold"

        models = get_model_instances(random_state=random_state)
        results: Dict[str, Any] = {
            "validator": split_label,
            "models": {},
        }

        # Structure storage for out-of-fold predictions
        n_samples = len(df)
        oof_predictions = {
            m_name: np.zeros(n_samples, dtype=int) for m_name in models.keys()
        }
        oof_probabilities = {
            m_name: np.zeros((n_samples, 4), dtype=float) for m_name in models.keys()
        }

        logger.info(f"--- Starting {split_label} ---")

        for m_name, model_fn in models.items():
            logger.info(f"Evaluating model: {m_name}...")
            fold_metrics_list = []

            for fold_idx, (train_idx, test_idx, fold_name) in enumerate(splits, 1):
                df_train = df.iloc[train_idx]
                df_test = df.iloc[test_idx]

                # Fit pipeline strictly on train fold
                pipe = FloodFeaturePipeline(FEATURE_COLUMNS)
                X_train = pipe.fit_transform(df_train)
                y_train = df_train[TARGET_COLUMN].values

                X_test = pipe.transform(df_test)
                y_test = df_test[TARGET_COLUMN].values

                # Train fresh model instance
                clf = get_model_instances(random_state=random_state)[m_name]
                clf.fit(X_train, y_train)

                # Predict
                preds = clf.predict(X_test)
                oof_predictions[m_name][test_idx] = preds

                probs = None
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(X_test)
                    oof_probabilities[m_name][test_idx] = probs

                # Compute fold metrics
                fold_m = compute_multiclass_metrics(y_test, preds, probs, n_classes=4)
                fold_m["fold_name"] = fold_name
                fold_metrics_list.append(fold_m)

            # Compute overall Out-Of-Fold (OOF) metrics
            y_all = df[TARGET_COLUMN].values
            oof_m = compute_multiclass_metrics(
                y_all,
                oof_predictions[m_name],
                oof_probabilities[m_name],
                n_classes=4,
            )

            # Aggregate fold means and standard deviations
            mean_acc = float(np.mean([f["accuracy"] for f in fold_metrics_list]))
            std_acc = float(np.std([f["accuracy"] for f in fold_metrics_list]))
            mean_f1_macro = float(np.mean([f["f1_macro"] for f in fold_metrics_list]))
            std_f1_macro = float(np.std([f["f1_macro"] for f in fold_metrics_list]))

            results["models"][m_name] = {
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "mean_f1_macro": mean_f1_macro,
                "std_f1_macro": std_f1_macro,
                "oof_metrics": oof_m,
                "fold_breakdowns": fold_metrics_list,
            }

            logger.info(
                f"  [{m_name}] Mean Acc: {mean_acc:.4f} (+/- {std_acc:.4f}) | "
                f"Mean Macro-F1: {mean_f1_macro:.4f} (+/- {std_f1_macro:.4f}) | "
                f"OOF ROC-AUC: {oof_m.get('roc_auc_macro', 0.0):.4f}"
            )

        return results

    def fit_and_save_production_models(self, df: pd.DataFrame) -> Dict[str, Path]:
        """
        Fit final model instances on the entire dataset and persist them to artifacts/models/.
        """
        logger.info("Fitting final production models on full 10,000 spatial samples...")
        pipe = FloodFeaturePipeline(FEATURE_COLUMNS)
        X_full = pipe.fit_transform(df)
        y_full = df[TARGET_COLUMN].values

        pipe_path = self.models_dir / "scaler_pipeline.joblib"
        pipe.save(pipe_path)

        models = get_model_instances(random_state=42)
        saved_paths: Dict[str, Path] = {"scaler": pipe_path}

        for m_name, clf in models.items():
            clf.fit(X_full, y_full)
            m_path = self.models_dir / f"{m_name.lower()}.joblib"
            joblib.dump(clf, m_path)
            saved_paths[m_name] = m_path
            logger.info(f"Saved production model checkpoint: {m_path.name}")

        return saved_paths

    def generate_research_plots(
        self,
        spatial_results: Dict[str, Any],
        naive_results: Dict[str, Any],
        df: pd.DataFrame,
    ) -> List[Path]:
        """
        Generate high-resolution publication-quality PNG visualisations:
        1. Spatial Data Leakage Comparison (Spatial CV vs Naive Random Split)
        2. Model Performance Benchmark Comparison
        3. Normalized Confusion Matrices across models
        4. Top Feature Importances (Tree-based models)
        """
        generated_plots: List[Path] = []
        model_names = list(spatial_results["models"].keys())

        # -------------------------------------------------------------
        # 1. Spatial Leakage Comparison Plot
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
        x = np.arange(len(model_names))
        width = 0.35

        spatial_accs = [spatial_results["models"][m]["mean_accuracy"] for m in model_names]
        naive_accs = [naive_results["models"][m]["mean_accuracy"] for m in model_names]

        rects1 = ax.bar(x - width / 2, naive_accs, width, label="Naive Random 4-Fold CV (With Leakage)", color="#e41a1c", alpha=0.85)
        rects2 = ax.bar(x + width / 2, spatial_accs, width, label="Spatial Block Holdout 4-Fold CV (Leakage-Free)", color="#377eb8", alpha=0.85)

        ax.set_ylabel("Accuracy Score", fontsize=12, fontweight="bold")
        ax.set_title("Experimental Proof of Spatial Data Leakage in Flood Susceptibility\n(Naive Random Split vs. Spatial Block Holdout)", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in model_names], fontsize=10)
        ax.set_ylim(0.0, 1.05)
        ax.legend(frameon=True, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        # Add values on top of bars
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        plt.tight_layout()
        p1 = self.plots_dir / "spatial_leakage_comparison.png"
        fig.savefig(p1)
        plt.close(fig)
        generated_plots.append(p1)

        # -------------------------------------------------------------
        # 2. Complete Model Metrics Benchmark Comparison
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)
        metrics_df = pd.DataFrame([
            {
                "Model": m.replace("_", " "),
                "Accuracy": spatial_results["models"][m]["mean_accuracy"],
                "Macro F1": spatial_results["models"][m]["mean_f1_macro"],
                "Weighted F1": spatial_results["models"][m]["oof_metrics"]["f1_weighted"],
                "ROC-AUC": spatial_results["models"][m]["oof_metrics"].get("roc_auc_macro", 0.0),
            }
            for m in model_names
        ])

        metrics_plot = metrics_df.set_index("Model")
        metrics_plot.plot(kind="bar", ax=ax, colormap="viridis", width=0.75, edgecolor="black", linewidth=0.5)
        ax.set_ylabel("Metric Value (0.0 - 1.0)", fontsize=11, fontweight="bold")
        ax.set_title("AquaGuard AI - Spatial Block Holdout Benchmark Across 5 Models", fontsize=13, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.xticks(rotation=15, ha="right", fontsize=10)
        ax.legend(loc="lower right", frameon=True)
        plt.tight_layout()
        p2 = self.plots_dir / "model_metrics_comparison.png"
        fig.savefig(p2)
        plt.close(fig)
        generated_plots.append(p2)

        # -------------------------------------------------------------
        # 3. Normalized Confusion Matrices (5 Subplots)
        # -------------------------------------------------------------
        fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), dpi=200)
        for idx, (m_name, ax) in enumerate(zip(model_names, axes)):
            cm = np.array(spatial_results["models"][m_name]["oof_metrics"]["confusion_matrix"])
            cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1e-6)
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)

            # Annotate numbers in each cell
            for r in range(len(CLASS_NAMES)):
                for c in range(len(CLASS_NAMES)):
                    val = cm_norm[r, c]
                    color = "white" if val > 0.5 else "black"
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")

            ax.set_xticks(range(len(CLASS_NAMES)))
            ax.set_xticklabels(CLASS_NAMES, fontsize=9)
            if idx == 0:
                ax.set_yticks(range(len(CLASS_NAMES)))
                ax.set_yticklabels(CLASS_NAMES, fontsize=9)
                ax.set_ylabel("True Susceptibility", fontsize=10, fontweight="bold")
            else:
                ax.set_yticks([])

            ax.set_title(m_name.replace("_", "\n"), fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted Class", fontsize=10)

        plt.suptitle("Normalized Confusion Matrices (Spatial Block Holdout Evaluation)", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        p3 = self.plots_dir / "confusion_matrices.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        generated_plots.append(p3)

        # -------------------------------------------------------------
        # 4. Feature Importance Ranking Plot (RF, XGB, LGBM)
        # -------------------------------------------------------------
        tree_models = ["Random_Forest", "XGBoost", "LightGBM"]
        clf_dict = get_model_instances(random_state=42)
        pipe = FloodFeaturePipeline(FEATURE_COLUMNS)
        X_all = pipe.fit_transform(df)
        y_all = df[TARGET_COLUMN].values

        importances = {}
        for tm in tree_models:
            clf = clf_dict[tm]
            clf.fit(X_all, y_all)
            importances[tm.replace("_", " ")] = clf.feature_importances_

        imp_df = pd.DataFrame(importances, index=FEATURE_COLUMNS)
        imp_df["Mean Importance"] = imp_df.mean(axis=1)
        imp_df = imp_df.sort_values(by="Mean Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
        imp_df[list(importances.keys())].plot(kind="barh", ax=ax, width=0.75, colormap="Spectral")
        ax.set_xlabel("Relative Feature Importance (Gini / Gain / Split)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Hydrological & Terrain Feature", fontsize=11, fontweight="bold")
        ax.set_title("Hydrological Feature Importance Ranking in Urban Flood Susceptibility", fontsize=13, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.legend(frameon=True)
        plt.tight_layout()
        p4 = self.plots_dir / "feature_importance_ranking.png"
        fig.savefig(p4)
        plt.close(fig)
        generated_plots.append(p4)

        logger.info(f"Generated {len(generated_plots)} research evaluation charts in {self.plots_dir}")
        return generated_plots

    def log_and_save_experiment(
        self,
        spatial_results: Dict[str, Any],
        naive_results: Dict[str, Any],
        saved_models: Dict[str, Path],
    ) -> Path:
        """Save results JSON and append structured entries to research/experiment_log.csv."""
        # 1. Save detailed JSON
        results_summary = {
            "spatial_block_cv": spatial_results,
            "naive_random_cv": naive_results,
            "saved_checkpoints": {k: str(v) for k, v in saved_models.items()},
        }
        json_path = self.models_dir / "evaluation_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=2)
        logger.info(f"Saved evaluation JSON to {json_path}")

        # 2. Append to research/experiment_log.csv
        exp_log_path = self.research_dir / "experiment_log.csv"
        rows = []
        for split_name, res in [
            ("Spatial_Block_Holdout_4Fold", spatial_results),
            ("Naive_Random_Stratified_4Fold", naive_results),
        ]:
            for m_name, m_data in res["models"].items():
                rows.append({
                    "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "experiment_id": f"PHASE4_{split_name}_{m_name}",
                    "split_strategy": split_name,
                    "model_name": m_name,
                    "features_used": ";".join(FEATURE_COLUMNS),
                    "mean_accuracy": round(m_data["mean_accuracy"], 4),
                    "std_accuracy": round(m_data["std_accuracy"], 4),
                    "mean_f1_macro": round(m_data["mean_f1_macro"], 4),
                    "std_f1_macro": round(m_data["std_f1_macro"], 4),
                    "oof_f1_weighted": round(m_data["oof_metrics"]["f1_weighted"], 4),
                    "oof_roc_auc_macro": round(m_data["oof_metrics"].get("roc_auc_macro") or 0.0, 4),
                    "random_seed": 42,
                })

        new_df = pd.DataFrame(rows)
        if exp_log_path.exists() and exp_log_path.stat().st_size > 0:
            existing_df = pd.read_csv(exp_log_path)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined_df = new_df

        combined_df.to_csv(exp_log_path, index=False)
        logger.info(f"Logged {len(rows)} experiment rows to {exp_log_path}")
        return json_path
