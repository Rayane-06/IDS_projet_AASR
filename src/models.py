"""Définition des modèles et des stratégies de gestion du déséquilibre.

Toutes les étapes de rééchantillonnage sont placées DANS le pipeline imblearn :
elles ne s'appliquent qu'aux plis d'apprentissage de la validation croisée et jamais
aux données de validation/test (sinon fuite de données et scores surévalués).
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .preprocess import Log1p

UNDER_CAP = 50_000   # plafond par classe (Benign, DoS, Infiltration...)
SMOTE_MIN = 5_000    # plancher par classe minoritaire (WebAttack)


def _under(y):
    counts = np.bincount(y)
    return {k: min(int(c), UNDER_CAP) for k, c in enumerate(counts)}


def _over(y):
    counts = np.bincount(y)
    return {k: max(int(c), SMOTE_MIN) for k, c in enumerate(counts)}


class CappedUnder(RandomUnderSampler):
    def __init__(self, random_state=None):
        super().__init__(sampling_strategy=_under, random_state=random_state)


class FloorSMOTE(SMOTE):
    def __init__(self, random_state=None, k_neighbors=5):
        super().__init__(sampling_strategy=_over, random_state=random_state, k_neighbors=k_neighbors)


def estimator(name, balanced=True):
    cw = "balanced" if balanced else None
    if name == "LogReg":
        return LogisticRegression(max_iter=2000, C=1.0, class_weight=cw)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=1, n_jobs=-1,
                                      class_weight="balanced_subsample" if balanced else None,
                                      random_state=SEED)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              # max_delta_step borne la sortie des feuilles : sans lui,
                              # l'apprentissage multiclasses diverge sur certains plis
                              # (F1-macro 0,35 au lieu de 0,88 observé).
                              max_delta_step=2.0,
                              class_weight=cw, random_state=SEED, n_jobs=-1, verbose=-1)
    if name == "MLP":  # pas de class_weight dans sklearn : compensé par SMOTE
        return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=512,
                             learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                             n_iter_no_change=5, random_state=SEED)
    raise ValueError(name)


def make_pipeline(name, strategy="under+smote+cw"):
    """strategy ∈ {none, cw, under+cw, under+smote+cw}."""
    steps = []
    if name in ("LogReg", "MLP"):
        steps += [("log", Log1p()), ("scale", StandardScaler())]
    if "under" in strategy:
        steps.append(("under", CappedUnder(random_state=SEED)))
    if "smote" in strategy:
        if not any(s[0] == "scale" for s in steps):  # SMOTE repose sur des distances
            steps += [("log", Log1p()), ("scale", StandardScaler())]
        steps.append(("smote", FloorSMOTE(random_state=SEED)))
    steps.append(("clf", estimator(name, balanced="cw" in strategy)))
    return Pipeline(steps)
