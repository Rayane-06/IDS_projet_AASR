"""Étape 5 — Évaluation finale sur le jeu de test (jamais vu), orientée sécurité."""
import json
import pathlib

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import label_binarize

from .config import CLASSES, FIG_DIR, MODEL_DIR, RES_DIR
from .cv import MODELS
from .features import load_split, selected_features
from .metrics import inference_time, pr_auc_per_class, summarize
from .models import make_pipeline


def plot_best(best, yte=None, pc=None):
    n = len(CLASSES)
    if yte is None:
        yte = np.load(RES_DIR / "y_test.npy")
        pc = pd.read_csv(RES_DIR / "test_per_class.csv")
    proba = np.load(RES_DIR / f"proba_{best}.npy")
    Y = label_binarize(yte, classes=range(n))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for k, c in enumerate(CLASSES):
        pr, rc, _ = precision_recall_curve(Y[:, k], proba[:, k])
        ax.plot(rc, pr, label=f"{c} (AP={pc.query('model==@best and `class`==@c').pr_auc.item():.3f})")
    ax.set_xlabel("Rappel"); ax.set_ylabel("Précision"); ax.set_ylim(0, 1.02)
    ax.set_title(f"Courbes précision-rappel (un-contre-tous) — {best}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_pr_curves.png", dpi=150); plt.close(fig)

    # Courbe seuil d'alerte : FPR / taux de détection en fonction du seuil sur 1-P(Benign)
    score = 1 - proba[:, 0]; att = yte != 0
    th = np.linspace(0.01, 0.99, 99)
    noinf = att & (yte != CLASSES.index("Infiltration"))
    fpr = [(score[~att] >= t).mean() for t in th]; dr = [(score[att] >= t).mean() for t in th]
    dr2 = [(score[noinf] >= t).mean() for t in th]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(th, dr, label="Taux de détection (toutes attaques)")
    ax.plot(th, dr2, label="Taux de détection (hors Infiltration)", ls="--")
    ax.plot(th, fpr, label="Taux de faux positifs")
    ax.set_yscale("log"); ax.set_xlabel("Seuil d'alerte sur 1 − P(Benign)"); ax.legend()
    ax.set_title(f"Compromis détection / fausses alertes — {best}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_seuil.png", dpi=150); plt.close(fig)
    pd.DataFrame({"threshold": th, "detection_rate": dr, "detection_rate_hors_infiltration": dr2, "fpr": fpr}).to_csv(
        RES_DIR / "threshold_curve.csv", index=False)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    tr, te = load_split()
    feats = selected_features()
    strategy = json.load(open(RES_DIR / "cv_choice.json"))["strategy"]
    Xtr, ytr, Xte, yte = tr[feats], tr["y"].values, te[feats], te["y"].values
    n = len(CLASSES)
    summary, per_class = [], []
    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(13, 11))
    for name, ax in zip(MODELS, axes_cm.ravel()):
        model = make_pipeline(name, strategy).fit(Xtr, ytr)
        p = model.predict(Xte); proba = model.predict_proba(Xte)
        s = summarize(yte, p, proba, n)
        s["batch_us_per_flow"], s["single_flow_latency_us"] = inference_time(model, Xte)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib", compress=3)
        s["model_size_kb"] = pathlib.Path(MODEL_DIR / f"{name}.joblib").stat().st_size / 1024
        s["model"] = name
        summary.append(s)
        rep = classification_report(yte, p, labels=range(n), target_names=CLASSES,
                                    output_dict=True, zero_division=0)
        aps = pr_auc_per_class(yte, proba, n)
        for k, c in enumerate(CLASSES):
            per_class.append({"model": name, "class": c, **{m: rep[c][m] for m in
                              ("precision", "recall", "f1-score", "support")}, "pr_auc": aps[k]})
        cm = confusion_matrix(yte, p, labels=range(n))
        cmn = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", ax=ax, xticklabels=CLASSES,
                    yticklabels=CLASSES, cbar=False, annot_kws={"size": 7}, vmin=0, vmax=1)
        ax.set_title(f"{name} — F1-macro {s['f1_macro']:.3f}, FPR {s['fpr']:.4f}")
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.tick_params(labelsize=7)
        np.save(RES_DIR / f"proba_{name}.npy", proba)
        print(name, {k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()}, flush=True)
    fig_cm.suptitle("Matrices de confusion sur le jeu de test (couleur = rappel par ligne)")
    fig_cm.tight_layout(); fig_cm.savefig(FIG_DIR / "09_confusion.png", dpi=150); plt.close(fig_cm)
    np.save(RES_DIR / "y_test.npy", yte)

    pd.DataFrame(summary).set_index("model").to_csv(RES_DIR / "test_summary.csv")
    pc = pd.DataFrame(per_class); pc.to_csv(RES_DIR / "test_per_class.csv", index=False)

    # Règle de choix : parmi les modèles à moins de 0,005 du meilleur F1-macro, le FPR le plus bas
    top = max(x["f1_macro"] for x in summary)
    best = min((x for x in summary if x["f1_macro"] >= top - 0.005), key=lambda x: x["fpr"])["model"]
    plot_best(best, yte, pc)
    json.dump({"best": best}, open(RES_DIR / "best_model.json", "w"))


if __name__ == "__main__":
    main()
