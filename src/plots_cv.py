"""Figure 08 — résultats de validation croisée (déséquilibre et algorithmes)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIG_DIR, RES_DIR


def bars(ax, df, label_col, metrics, title):
    x = np.arange(len(df)); w = 0.8 / len(metrics)
    for i, (m, lab) in enumerate(metrics):
        ax.bar(x + i * w, df[f"{m}_mean"], w, yerr=df[f"{m}_std"], capsize=2, label=lab)
    ax.set_xticks(x + w * (len(metrics) - 1) / 2); ax.set_xticklabels(df[label_col], fontsize=8)
    ax.set_ylim(0.5, 1.0); ax.set_title(title); ax.legend(fontsize=7, loc="lower right")


def main():
    imb = pd.read_csv(RES_DIR / "cv_imbalance.csv")
    mod = pd.read_csv(RES_DIR / "cv_models.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1.2, .8]})
    met = [("f1_macro", "F1-macro"), ("recall_macro", "Rappel macro"),
           ("precision_macro", "Précision macro"), ("detection_rate", "Taux de détection")]
    bars(axes[0], imb, "strategy", met, "Stratégies de déséquilibre (LightGBM, CV 3 plis)")
    bars(axes[1], mod, "model", met, f"Algorithmes (CV 5 plis, stratégie « {mod.strategy[0]} »)")
    axes[2].bar(mod["model"], mod["fpr_mean"] * 100, yerr=mod["fpr_std"] * 100, color="#c44e52",
                capsize=3)
    axes[2].set_title("Taux de faux positifs (%) — CV"); axes[2].tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_cv.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
