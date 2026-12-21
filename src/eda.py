"""Étape 2 — Exploration des données et visualisations."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, FAMILY, FIG_DIR, RES_DIR, SEED
from .preprocess import Log1p, feature_cols, global_dedup, load_sample

sns.set_theme(style="whitegrid", context="paper")
PAL = dict(zip(CLASSES, sns.color_palette("tab10", len(CLASSES))))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RES_DIR / "raw_stats.csv")
    raw["Family"] = raw["label"].map(FAMILY)

    # 1. Distribution des classes dans le dataset complet (échelle log)
    by_lab = raw.groupby("label")[["raw", "nan_inf", "duplicates", "clean"]].sum()
    by_lab = by_lab.sort_values("raw", ascending=False)
    by_lab.to_csv(RES_DIR / "label_stats.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    by_lab["raw"].plot.barh(ax=ax, color="#4c72b0", log=True)
    ax.invert_yaxis(); ax.set_xlabel("Nombre de flux (échelle log)"); ax.set_ylabel("")
    ax.set_title("Distribution des étiquettes — CSE-CIC-IDS2018 (9 jours, brut)")
    for i, v in enumerate(by_lab["raw"]):
        ax.text(v * 1.1, i, f"{v:,}".replace(",", " "), va="center", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_distribution_labels.png", dpi=150); plt.close(fig)

    # 2. Taux de doublons par étiquette
    rate = (by_lab["duplicates"] / (by_lab["raw"] - by_lab["nan_inf"])).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rate.mul(100).plot.barh(ax=ax, color="#dd8452")
    ax.set_xlabel("% de flux en double exact (au sein d'un même jour)"); ax.set_ylabel("")
    ax.set_title("Doublons par étiquette")
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_doublons.png", dpi=150); plt.close(fig)

    # 3. Échantillon après déduplication globale
    df = load_sample()
    df, rep = global_dedup(df)
    json.dump(rep, open(RES_DIR / "dedup_report.json", "w"), indent=2, ensure_ascii=False)
    cnt = df["Family"].value_counts().reindex(CLASSES)
    cnt.to_csv(RES_DIR / "family_counts.csv")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cnt.plot.bar(ax=ax, color=[PAL[c] for c in CLASSES], log=True)
    ax.set_ylabel("Flux (log)"); ax.set_xlabel("")
    ax.set_title("Échantillon de travail après nettoyage (par famille)")
    for i, v in enumerate(cnt):
        ax.text(i, v * 1.1, f"{v:,}".replace(",", " "), ha="center", fontsize=7)
    plt.xticks(rotation=20); fig.tight_layout()
    fig.savefig(FIG_DIR / "03_familles_echantillon.png", dpi=150); plt.close(fig)

    feats = feature_cols(df, exclude=[])
    # 4. Statistiques descriptives / variables constantes
    desc = df[feats].describe().T
    desc["n_unique"] = df[feats].nunique()
    desc.to_csv(RES_DIR / "describe.csv")

    # 5. Matrice de corrélation (Spearman)
    sub = df.sample(30_000, random_state=SEED)
    var = [c for c in feats if sub[c].nunique() > 1]
    corr = sub[var].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9.5))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": .6})
    ax.tick_params(labelsize=5)
    ax.set_title("Corrélations de Spearman entre variables (échantillon de 30 000 flux)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_correlations.png", dpi=150); plt.close(fig)

    # 6. Distributions de quelques variables clés par famille
    keys = ["Flow Duration", "Tot Fwd Pkts", "Flow Byts/s", "Fwd Pkt Len Max",
            "Init Fwd Win Byts", "Dst Port"]
    sub2 = pd.concat([g.sample(min(len(g), 3000), random_state=SEED)
                      for _, g in df.groupby("Family")])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, k in zip(axes.ravel(), keys):
        sns.boxplot(data=sub2.assign(v=np.log1p(sub2[k].clip(lower=0))), x="Family", y="v",
                    order=CLASSES, palette=PAL, ax=ax, fliersize=0.5, hue="Family", legend=False)
        ax.set_title(f"log(1+{k})", fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=35, labelsize=7)
    fig.suptitle("Distribution de variables clés par famille")
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_boxplots.png", dpi=150); plt.close(fig)

    # 7. Projection ACP 2D
    X = StandardScaler().fit_transform(Log1p().transform(sub2[var]))
    P = PCA(2, random_state=SEED).fit(X)
    Z = P.transform(X)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for c in CLASSES:
        m = (sub2["Family"] == c).values
        ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=.4, label=c, color=PAL[c])
    ax.legend(markerscale=4, fontsize=8)
    ax.set_xlabel(f"CP1 ({P.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"CP2 ({P.explained_variance_ratio_[1]:.0%})")
    ax.set_title("ACP (log + standardisation) — 3 000 flux max par famille")
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_acp.png", dpi=150); plt.close(fig)

    # 8. Ports de destination dominants par famille (raccourci potentiel)
    top = (df.groupby("Family")["Dst Port"].agg(lambda s: s.value_counts(normalize=True).head(3)
                                                 .round(3).to_dict()))
    top.to_csv(RES_DIR / "top_ports.csv")
    print(rep); print(cnt); print(top)


if __name__ == "__main__":
    main()
