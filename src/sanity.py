"""Étape 6 — Contrôles de fuite et analyse critique des scores (quasi) parfaits.

1. Recouvrement exact train/test (doit être nul après déduplication).
2. Test de permutation : étiquettes mélangées -> le score doit chuter au niveau du hasard.
3. Ablations de variables « raccourcis » (port de destination, fenêtres TCP initiales).
4. Généralisation temporelle : apprentissage sur certains jours, test sur des jours jamais vus.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from .config import CLASSES, FIG_DIR, RES_DIR, SEED
from .features import load_split, selected_features
from .metrics import fpr_benign
from .models import make_pipeline
from .preprocess import feature_cols, global_dedup, load_sample

NAME = "LightGBM"


def fit_eval(Xtr, ytr, Xte, yte, strategy):
    m = make_pipeline(NAME, strategy).fit(Xtr, ytr)
    p = m.predict(Xte)
    rec = recall_score(yte, p, labels=range(len(CLASSES)), average=None, zero_division=0)
    return {"f1_macro": f1_score(yte, p, average="macro"), "fpr": fpr_benign(yte, p),
            **{f"recall_{c}": r for c, r in zip(CLASSES, rec)}}


def main():
    tr, te = load_split()
    sel = selected_features()
    strategy = json.load(open(RES_DIR / "cv_choice.json"))["strategy"]
    allf = feature_cols(tr, exclude=[])
    out = {}

    # 1. recouvrement
    h_tr = set(pd.util.hash_pandas_object(tr[allf], index=False))
    h_te = pd.util.hash_pandas_object(te[allf], index=False)
    out["overlap_train_test"] = int(h_te.isin(h_tr).sum())

    # 2. permutation
    rng = np.random.RandomState(SEED)
    r = fit_eval(tr[sel], rng.permutation(tr["y"].values), te[sel], te["y"].values, strategy)
    out["permutation_f1_macro"] = r["f1_macro"]

    # 3. ablations
    top1 = sel[0]
    win = [f for f in ("Init Fwd Win Byts", "Init Bwd Win Byts") if f in sel]
    configs = {
        "Référence (K* variables)": sel,
        "+ Dst Port": sel + ["Dst Port"],
        "Dst Port seul": ["Dst Port"],
        f"{top1} seul": [top1],
        "sans fenêtres TCP initiales": [f for f in sel if f not in win],
    }
    rows = []
    for k, cols in configs.items():
        r = fit_eval(tr[cols], tr["y"].values, te[cols], te["y"].values, strategy)
        rows.append({"config": k, "n_features": len(cols), **r}); print(rows[-1], flush=True)
    abl = pd.DataFrame(rows); abl.to_csv(RES_DIR / "ablations.csv", index=False)

    # 4. généralisation inter-jours
    df, _ = global_dedup(load_sample())
    df["y"] = df["Family"].map({c: i for i, c in enumerate(CLASSES)})
    held = ["Friday-23-02-2018", "Thursday-01-03-2018"]
    a, b = df[~df["Day"].isin(held)], df[df["Day"].isin(held)]
    r_day = fit_eval(a[sel], a["y"].values, b[sel], b["y"].values, strategy)
    # même classes mais découpage aléatoire (référence) : restreint aux classes du test
    r_rand = fit_eval(tr[sel], tr["y"].values, te[sel], te["y"].values, strategy)
    present = sorted(b["Family"].unique(), key=CLASSES.index)
    cmp = pd.DataFrame({
        "Découpage aléatoire": [r_rand[f"recall_{c}"] for c in present] + [r_rand["fpr"]],
        "Jours jamais vus": [r_day[f"recall_{c}"] for c in present] + [r_day["fpr"]],
    }, index=[f"Rappel {c}" for c in present] + ["FPR (Benign)"])
    cmp.to_csv(RES_DIR / "cross_day.csv")

    # 5. Variante opérationnelle sans la classe Infiltration (étiquetage bruité, cf. rapport)
    m_tr, m_te = tr["Family"] != "Infiltration", te["Family"] != "Infiltration"
    r_noinf = fit_eval(tr.loc[m_tr, sel], tr.loc[m_tr, "y"].values,
                       te.loc[m_te, sel], te.loc[m_te, "y"].values, strategy)
    out["sans_infiltration"] = {k: float(v) for k, v in r_noinf.items()}
    out["cross_day_train_days"] = sorted(a["Day"].unique().tolist())
    out["cross_day_test_days"] = held
    out["cross_day_test_counts"] = b["Family"].value_counts().to_dict()
    json.dump(out, open(RES_DIR / "sanity.json", "w"), indent=2, ensure_ascii=False)
    print(out); print(cmp)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    abl.set_index("config")[["f1_macro"]].plot.barh(ax=axes[0], legend=False, color="#4c72b0")
    axes[0].axvline(out["permutation_f1_macro"], c="red", ls="--", label="étiquettes permutées")
    axes[0].set_xlim(0, 1); axes[0].set_xlabel("F1-macro (test)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Ablations de variables (LightGBM)"); axes[0].set_ylabel("")
    cmp.plot.bar(ax=axes[1], rot=20)
    axes[1].set_title("Généralisation : découpage aléatoire vs jours jamais vus")
    axes[1].set_ylim(0, 1.05); axes[1].tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_controles.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
