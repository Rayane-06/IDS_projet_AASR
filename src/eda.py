"""Étape 2 — Exploration des données et visualisations."""
# Module pour écrire des fichiers JSON
import json

# Bibliothèque de graphiques
import matplotlib
# Mode « Agg » : dessine dans des fichiers image sans ouvrir de fenêtre (pas d'écran nécessaire)
matplotlib.use("Agg")
# Interface de tracé de matplotlib
import matplotlib.pyplot as plt
# NumPy : calcul numérique
import numpy as np
# pandas : manipulation de tableaux de données
import pandas as pd
# seaborn : graphiques statistiques (boîtes à moustaches, cartes de chaleur)
import seaborn as sns
# Analyse en composantes principales (réduction à 2 dimensions)
from sklearn.decomposition import PCA
# Standardisation : centre chaque variable et la ramène à un écart-type de 1
from sklearn.preprocessing import StandardScaler

# Import des paramètres du projet
from .config import CLASSES, FAMILY, FIG_DIR, RES_DIR, SEED
# Import des fonctions de prétraitement
from .preprocess import Log1p, feature_cols, global_dedup, load_sample

# Style graphique : fond blanc avec grille, tailles adaptées à un document
sns.set_theme(style="whitegrid", context="paper")
# Palette : une couleur fixe par classe, pour garder les mêmes couleurs sur toutes les figures
PAL = dict(zip(CLASSES, sns.color_palette("tab10", len(CLASSES))))


# Fonction principale : produit toutes les figures d'exploration
def main():
    # Création du dossier des figures s'il n'existe pas
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Lecture des statistiques de nettoyage produites à l'étape 1
    raw = pd.read_csv(RES_DIR / "raw_stats.csv")
    # Ajout de la famille correspondant à chaque étiquette
    raw["Family"] = raw["label"].map(FAMILY)

    # 1. Distribution des classes dans le dataset complet (échelle log)
    # Somme des compteurs sur tous les jours, par étiquette
    by_lab = raw.groupby("label")[["raw", "nan_inf", "duplicates", "clean"]].sum()
    # Tri des étiquettes de la plus fréquente à la plus rare
    by_lab = by_lab.sort_values("raw", ascending=False)
    # Sauvegarde du tableau (repris dans le rapport)
    by_lab.to_csv(RES_DIR / "label_stats.csv")
    # Création d'une figure de 8 × 4,5 pouces
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # Diagramme en barres horizontales, axe des x en échelle logarithmique
    by_lab["raw"].plot.barh(ax=ax, color="#4c72b0", log=True)
    # Plus fréquente en haut ; titres des axes
    ax.invert_yaxis(); ax.set_xlabel("Nombre de flux (échelle log)"); ax.set_ylabel("")
    # Titre de la figure
    ax.set_title("Distribution des étiquettes — CSE-CIC-IDS2018 (9 jours, brut)")
    # Pour chaque barre (position i, valeur v)
    for i, v in enumerate(by_lab["raw"]):
        # Écriture du nombre exact à droite de la barre (séparateur de milliers = espace)
        ax.text(v * 1.1, i, f"{v:,}".replace(",", " "), va="center", fontsize=7)
    # Ajustement des marges, enregistrement en PNG puis fermeture de la figure
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_distribution_labels.png", dpi=150); plt.close(fig)

    # 2. Taux de doublons par étiquette
    # Proportion de doublons parmi les flux valides (bruts moins NaN/inf), triée
    rate = (by_lab["duplicates"] / (by_lab["raw"] - by_lab["nan_inf"])).sort_values()
    # Nouvelle figure
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # Barres horizontales des pourcentages
    rate.mul(100).plot.barh(ax=ax, color="#dd8452")
    # Titres des axes
    ax.set_xlabel("% de flux en double exact (au sein d'un même jour)"); ax.set_ylabel("")
    # Titre de la figure
    ax.set_title("Doublons par étiquette")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_doublons.png", dpi=150); plt.close(fig)

    # 3. Échantillon après déduplication globale
    # Chargement de l'échantillon
    df = load_sample()
    # Suppression des doublons entre jours et des étiquettes contradictoires
    df, rep = global_dedup(df)
    # Sauvegarde du rapport de déduplication en JSON (accents conservés)
    json.dump(rep, open(RES_DIR / "dedup_report.json", "w"), indent=2, ensure_ascii=False)
    # Nombre de flux par famille, dans l'ordre de CLASSES
    cnt = df["Family"].value_counts().reindex(CLASSES)
    # Sauvegarde de ces effectifs
    cnt.to_csv(RES_DIR / "family_counts.csv")
    # Nouvelle figure
    fig, ax = plt.subplots(figsize=(7, 3.8))
    # Barres verticales, une couleur par famille, échelle logarithmique
    cnt.plot.bar(ax=ax, color=[PAL[c] for c in CLASSES], log=True)
    # Titres des axes
    ax.set_ylabel("Flux (log)"); ax.set_xlabel("")
    # Titre de la figure
    ax.set_title("Échantillon de travail après nettoyage (par famille)")
    # Pour chaque barre
    for i, v in enumerate(cnt):
        # Écriture de l'effectif au-dessus de la barre
        ax.text(i, v * 1.1, f"{v:,}".replace(",", " "), ha="center", fontsize=7)
    # Inclinaison des noms de familles puis ajustement des marges
    plt.xticks(rotation=20); fig.tight_layout()
    # Enregistrement et fermeture
    fig.savefig(FIG_DIR / "03_familles_echantillon.png", dpi=150); plt.close(fig)

    # Liste de toutes les variables, y compris Dst Port (exclude=[] : rien n'est exclu)
    feats = feature_cols(df, exclude=[])
    # 4. Statistiques descriptives / variables constantes
    # Moyenne, écart-type, min, quartiles, max de chaque variable (une ligne par variable)
    desc = df[feats].describe().T
    # Ajout du nombre de valeurs distinctes (1 = variable constante)
    desc["n_unique"] = df[feats].nunique()
    # Sauvegarde du tableau
    desc.to_csv(RES_DIR / "describe.csv")

    # 5. Matrice de corrélation (Spearman)
    # Tirage de 30 000 flux pour accélérer le calcul
    sub = df.sample(30_000, random_state=SEED)
    # Variables non constantes (une corrélation n'a pas de sens pour une constante)
    var = [c for c in feats if sub[c].nunique() > 1]
    # Corrélations de Spearman (basées sur les rangs, robustes aux valeurs extrêmes)
    corr = sub[var].corr(method="spearman")
    # Grande figure pour lire les noms des variables
    fig, ax = plt.subplots(figsize=(11, 9.5))
    # Carte de chaleur : rouge = corrélation positive, bleu = négative
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                xticklabels=True, yticklabels=True, cbar_kws={"shrink": .6})
    # Petite police pour les noms des variables
    ax.tick_params(labelsize=5)
    # Titre de la figure
    ax.set_title("Corrélations de Spearman entre variables (échantillon de 30 000 flux)")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_correlations.png", dpi=150); plt.close(fig)

    # 6. Distributions de quelques variables clés par famille
    # Les six variables à représenter
    keys = ["Flow Duration", "Tot Fwd Pkts", "Flow Byts/s", "Fwd Pkt Len Max",
            "Init Fwd Win Byts", "Dst Port"]
    # Sous-échantillon : au plus 3 000 flux par famille pour des graphiques équilibrés
    sub2 = pd.concat([g.sample(min(len(g), 3000), random_state=SEED)
                      for _, g in df.groupby("Family")])
    # Grille de 2 lignes × 3 colonnes de graphiques
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    # Pour chaque case de la grille et chaque variable
    for ax, k in zip(axes.ravel(), keys):
        # Boîte à moustaches de log(1 + variable) pour chaque famille
        sns.boxplot(data=sub2.assign(v=np.log1p(sub2[k].clip(lower=0))), x="Family", y="v",
                    order=CLASSES, palette=PAL, ax=ax, fliersize=0.5, hue="Family", legend=False)
        # Titre du graphique et suppression des titres d'axes
        ax.set_title(f"log(1+{k})", fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
        # Noms des familles inclinés et en petite police
        ax.tick_params(axis="x", rotation=35, labelsize=7)
    # Titre général de la figure
    fig.suptitle("Distribution de variables clés par famille")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_boxplots.png", dpi=150); plt.close(fig)

    # 7. Projection ACP 2D
    # Transformation log puis standardisation des variables du sous-échantillon
    X = StandardScaler().fit_transform(Log1p().transform(sub2[var]))
    # Calcul des 2 premières composantes principales
    P = PCA(2, random_state=SEED).fit(X)
    # Coordonnées de chaque flux dans ce plan à 2 dimensions
    Z = P.transform(X)
    # Nouvelle figure
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    # Pour chaque famille
    for c in CLASSES:
        # Masque booléen : True pour les flux de cette famille
        m = (sub2["Family"] == c).values
        # Nuage de points de cette famille dans sa couleur
        ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=.4, label=c, color=PAL[c])
    # Légende avec des points agrandis
    ax.legend(markerscale=4, fontsize=8)
    # Axe x : part de variance expliquée par la 1re composante
    ax.set_xlabel(f"CP1 ({P.explained_variance_ratio_[0]:.0%})")
    # Axe y : part de variance expliquée par la 2e composante
    ax.set_ylabel(f"CP2 ({P.explained_variance_ratio_[1]:.0%})")
    # Titre de la figure
    ax.set_title("ACP (log + standardisation) — 3 000 flux max par famille")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_acp.png", dpi=150); plt.close(fig)

    # 8. Ports de destination dominants par famille (raccourci potentiel)
    # Pour chaque famille : les 3 ports les plus fréquents et leur proportion
    top = (df.groupby("Family")["Dst Port"].agg(lambda s: s.value_counts(normalize=True).head(3)
                                                 .round(3).to_dict()))
    # Sauvegarde du résultat
    top.to_csv(RES_DIR / "top_ports.csv")
    # Affichage des résultats principaux dans la console
    print(rep); print(cnt); print(top)


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement de l'exploration
    main()
