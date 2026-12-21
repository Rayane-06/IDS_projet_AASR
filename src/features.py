"""Étape 3 — Préparation (découpage) et sélection de variables.

1. Déduplication globale + suppression des vecteurs aux étiquettes contradictoires.
2. Découpage stratifié 80/20 : le jeu de test n'est plus touché jusqu'à l'évaluation finale.
3. Sur l'apprentissage seulement : retrait des variables constantes puis des variables
   redondantes (|ρ Spearman| > 0,95).
4. Classement par importance (gain LightGBM) et choix de K par validation croisée.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .config import CLASSES, FIG_DIR, PROC_DIR, RES_DIR, SEED
from .models import make_pipeline
from .preprocess import drop_constant_and_correlated, feature_cols, global_dedup, load_sample, split


def prepare():
    df, _ = global_dedup(load_sample())
    df["y"] = df["Family"].map({c: i for i, c in enumerate(CLASSES)})
    tr, te = split(df)
    tr.to_parquet(PROC_DIR / "train.parquet", index=False)
    te.to_parquet(PROC_DIR / "test.parquet", index=False)
    return tr, te


def load_split():
    return pd.read_parquet(PROC_DIR / "train.parquet"), pd.read_parquet(PROC_DIR / "test.parquet")


def selected_features():
    return json.load(open(RES_DIR / "features.json"))["selected"]


def main():
    tr, te = prepare()
    print("train", tr.shape, "test", te.shape)
    feats = feature_cols(tr)
    const, corr = drop_constant_and_correlated(tr[feats])
    kept = [f for f in feats if f not in const and f not in corr]
    print(f"{len(feats)} variables -> {len(const)} constantes, {len(corr)} redondantes -> {len(kept)}")

    # Importance (gain) d'un LightGBM ajusté sur l'apprentissage
    pipe = make_pipeline("LightGBM", "under+cw").fit(tr[kept], tr["y"])
    clf = pipe.named_steps["clf"]
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=kept).sort_values(ascending=False)
    imp = imp / imp.sum()
    imp.to_csv(RES_DIR / "feature_importance.csv")

    # Courbe macro-F1 = f(K) en validation croisée 3 plis
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    ks = [5, 10, 15, 20, 25, 30, len(kept)]
    curve = {}
    for k in ks:
        cols = list(imp.index[:k])
        s = cross_val_score(make_pipeline("LightGBM", "under+cw"), tr[cols], tr["y"],
                            cv=cv, scoring="f1_macro", n_jobs=1)
        curve[k] = (float(s.mean()), float(s.std()))
        print(f"K={k:3d}  F1-macro={s.mean():.4f} ± {s.std():.4f}", flush=True)
    best = max(v[0] for v in curve.values())
    # plus petit K à moins de 0,002 du meilleur score (parcimonie)
    k_star = min(k for k, v in curve.items() if v[0] >= best - 0.002)
    sel = list(imp.index[:k_star])

    json.dump({"all": feats, "constant": const, "correlated": corr, "filtered": kept,
               "k_curve": curve, "k_star": k_star, "selected": sel},
              open(RES_DIR / "features.json", "w"), indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    imp.head(25)[::-1].plot.barh(ax=axes[0], color=["#c44e52" if f in sel else "#8c8c8c"
                                                   for f in imp.head(25).index[::-1]])
    axes[0].set_title("Importance (gain LightGBM, normalisée) — top 25\nen rouge : variables retenues")
    axes[0].tick_params(labelsize=7)
    m = np.array([curve[k][0] for k in ks]); s = np.array([curve[k][1] for k in ks])
    axes[1].errorbar(ks, m, yerr=s, marker="o", capsize=3)
    axes[1].axvline(k_star, ls="--", c="grey"); axes[1].set_xlabel("K (nombre de variables)")
    axes[1].set_ylabel("F1-macro (CV 3 plis)"); axes[1].set_title(f"Choix de K (K* = {k_star})")
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_selection_variables.png", dpi=150); plt.close(fig)
    print("K* =", k_star, sel)


if __name__ == "__main__":
    main()
