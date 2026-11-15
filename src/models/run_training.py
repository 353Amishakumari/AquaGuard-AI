"""Master runner for Phase 4: Machine Learning Models & Spatial Block Validation."""

import time
import pandas as pd
from src.utils.logger import setup_logger
from src.models.evaluate import ModelEvaluator

logger = setup_logger("run_training")


def print_comparison_table(spatial_res: dict, naive_res: dict):
    """Print clean, formatted comparison tables in terminal."""
    print("\n" + "=" * 90)
    print("AQUAGUARD AI: EXPERIMENTAL RESULTS SUMMARY (PHASE 4 MACHINE LEARNING)")
    print("=" * 90)

    rows = []
    for m in spatial_res["models"].keys():
        s_m = spatial_res["models"][m]
        n_m = naive_res["models"][m]

        s_acc = f"{s_m['mean_accuracy']:.4f} ± {s_m['std_accuracy']:.4f}"
        s_f1 = f"{s_m['mean_f1_macro']:.4f} ± {s_m['std_f1_macro']:.4f}"
        s_auc = f"{s_m['oof_metrics'].get('roc_auc_macro', 0.0):.4f}"

        n_acc = f"{n_m['mean_accuracy']:.4f} ± {n_m['std_accuracy']:.4f}"
        n_f1 = f"{n_m['mean_f1_macro']:.4f} ± {n_m['std_f1_macro']:.4f}"
        n_auc = f"{n_m['oof_metrics'].get('roc_auc_macro', 0.0):.4f}"

        # Quantify leakage delta (Naive Acc - Spatial Acc)
        leakage = n_m['mean_accuracy'] - s_m['mean_accuracy']

        rows.append({
            "Model": m.replace("_", " "),
            "Spatial Block Acc": s_acc,
            "Spatial Macro-F1": s_f1,
            "Spatial ROC-AUC": s_auc,
            "Naive Random Acc": n_acc,
            "Leakage Delta": f"+{leakage * 100:.2f}%" if leakage >= 0 else f"{leakage * 100:.2f}%",
        })

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))
    print("=" * 90)
    print("Note: Positive 'Leakage Delta' proves spatial autocorrelation leakage in naive splitting.")
    print("=" * 90 + "\n")


def main():
    start_time = time.time()
    logger.info("=================================================================")
    logger.info("STARTING PHASE 4: MACHINE LEARNING & SPATIAL VALIDATION")
    logger.info("Models: Logistic Regression, Random Forest, XGBoost, LightGBM, Ensemble")
    logger.info("Validation: 4-Fold Spatial Block Holdout vs 4-Fold Naive Random Split")
    logger.info("=================================================================")

    evaluator = ModelEvaluator()
    df = evaluator.load_data()

    # 1. Run 4-Fold Spatial Block Cross-Validation
    logger.info("Phase 4.1: Executing 4-Fold Spatial Block Cross-Validation...")
    spatial_results = evaluator.evaluate_cv(df, validator_type="spatial", random_state=42)

    # 2. Run 4-Fold Naive Random Cross-Validation
    logger.info("Phase 4.2: Executing 4-Fold Naive Random Cross-Validation (Baseline)...")
    naive_results = evaluator.evaluate_cv(df, validator_type="naive", random_state=42)

    # 3. Fit and Save Production Models
    logger.info("Phase 4.3: Fitting and persisting production model artifacts...")
    saved_models = evaluator.fit_and_save_production_models(df)

    # 4. Generate Research Plots
    logger.info("Phase 4.4: Generating research charts and evaluation plots...")
    generated_plots = evaluator.generate_research_plots(spatial_results, naive_results, df)

    # 5. Log Experiment
    logger.info("Phase 4.5: Logging experiment results...")
    evaluator.log_and_save_experiment(spatial_results, naive_results, saved_models)

    # 6. Print Summary Table
    print_comparison_table(spatial_results, naive_results)

    elapsed = time.time() - start_time
    logger.info("=================================================================")
    logger.info(f"PHASE 4 COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS")
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
