"""Model definitions and factory functions for AquaGuard AI classifiers."""

from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.utils.logger import setup_logger

logger = setup_logger("models.classifiers")


def get_model_instances(random_state: int = 42) -> Dict[str, Any]:
    """
    Instantiate and return the 5 required models configured for 4-class flood susceptibility.
    All models use fixed random seeds for strict scientific reproducibility.
    """
    # 1. Linear Baseline: Logistic Regression
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
    )

    # 2. Bagging Ensemble: Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )

    # 3. Gradient Boosting: XGBoost
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=random_state,
    )

    # 4. Fast Histogram Gradient Boosting: LightGBM
    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )

    # 5. Stacking / Soft-voting Ensemble
    # Uses weighted average of predicted class probabilities from RF, XGBoost and LightGBM
    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("xgb", xgb),
            ("lgbm", lgbm),
        ],
        voting="soft",
        n_jobs=-1,
    )

    models = {
        "Logistic_Regression": lr,
        "Random_Forest": rf,
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "Ensemble_SoftVoting": ensemble,
    }

    logger.info(f"Initialized {len(models)} model instances: {list(models.keys())}")
    return models
