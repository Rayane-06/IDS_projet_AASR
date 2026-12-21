"""Étape 4 — Gestion du déséquilibre et comparaison d'algorithmes par validation croisée.

(a) Stratégies de déséquilibre comparées sur LightGBM (CV stratifiée 3 plis) ;
(b) 4 algorithmes comparés avec la stratégie retenue (CV stratifiée 5 plis).
"""
import json
import time

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import RES_DIR, SEED
from .features import load_split, selected_features
from .metrics import SCORERS
from .models import make_pipeline

MODELS = ["LogReg", "RandomForest", "LightGBM", "MLP"]
STRATEGIES = ["none", "cw", "under+cw", "under+smote+cw"]


def run_cv(name, strategy, X, y, folds):
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    t = time.time()
    r = cross_validate(make_pipeline(name, strategy), X, y, cv=cv, scoring=SCORERS, n_jobs=1)
    row = {"model": name, "strategy": strategy, "folds": folds, "wall_s": time.time() - t,
           "fit_time_s": r["fit_time"].mean(), "score_time_s": r["score_time"].mean()}
    for k in SCORERS:
        v = r[f"test_{k}"]
        if k == "fpr":
            v = -v
        row[f"{k}_mean"], row[f"{k}_std"] = v.mean(), v.std()
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main():
    tr, _ = load_split()
    feats = selected_features()
    X, y = tr[feats], tr["y"].values

    rows = [run_cv("LightGBM", s, X, y, 3) for s in STRATEGIES]
    imb = pd.DataFrame(rows)
    imb.to_csv(RES_DIR / "cv_imbalance.csv", index=False)
    # Critère : F1-macro, départagé par le taux de faux positifs
    best = imb.sort_values(["f1_macro_mean", "fpr_mean"], ascending=[False, True]).iloc[0]["strategy"]
    print("stratégie retenue :", best)

    rows = [run_cv(m, best, X, y, 5) for m in MODELS]
    pd.DataFrame(rows).to_csv(RES_DIR / "cv_models.csv", index=False)
    json.dump({"strategy": best}, open(RES_DIR / "cv_choice.json", "w"))


if __name__ == "__main__":
    main()
