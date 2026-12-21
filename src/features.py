"""Étape 3 — Préparation (découpage) et sélection de variables.

1. Déduplication globale + suppression des vecteurs aux étiquettes contradictoires.
2. Découpage stratifié 80/20 : le jeu de test n'est plus touché jusqu'à l'évaluation finale.
3. Sur l'apprentissage seulement : retrait des variables constantes puis des variables
   redondantes (|ρ Spearman| > 0,95).
4. Classement par importance (gain LightGBM) et choix de K par validation croisée.
"""
# Module pour lire et écrire des fichiers JSON
import json

# Bibliothèque de graphiques
import matplotlib
# Mode « Agg » : dessine dans des fichiers sans ouvrir de fenêtre
matplotlib.use("Agg")
# Interface de tracé
import matplotlib.pyplot as plt
# NumPy : calcul numérique
import numpy as np
# pandas : manipulation de tableaux de données
import pandas as pd
# Validation croisée stratifiée et calcul des scores par pli
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Paramètres du projet
from .config import CLASSES, FIG_DIR, PROC_DIR, RES_DIR, SEED
# Fabrication des pipelines de modèles
from .models import make_pipeline
# Fonctions de prétraitement
from .preprocess import drop_constant_and_correlated, feature_cols, global_dedup, load_sample, split


# Prépare les jeux d'apprentissage et de test
def prepare():
    # Chargement de l'échantillon puis déduplication globale (le rapport est ignoré ici)
    df, _ = global_dedup(load_sample())
    # Ajout de la classe codée en nombre : Benign = 0, DoS = 1, etc.
    df["y"] = df["Family"].map({c: i for i, c in enumerate(CLASSES)})
    # Découpage 80 % apprentissage / 20 % test
    tr, te = split(df)
    # Sauvegarde du jeu d'apprentissage
    tr.to_parquet(PROC_DIR / "train.parquet", index=False)
    # Sauvegarde du jeu de test
    te.to_parquet(PROC_DIR / "test.parquet", index=False)
    # Renvoi des deux jeux
    return tr, te


# Recharge les jeux d'apprentissage et de test déjà sauvegardés
def load_split():
    # Lecture des deux fichiers parquet
    return pd.read_parquet(PROC_DIR / "train.parquet"), pd.read_parquet(PROC_DIR / "test.parquet")


# Renvoie la liste des variables retenues par la sélection
def selected_features():
    # Lecture du fichier JSON produit par main() et extraction de la clé « selected »
    return json.load(open(RES_DIR / "features.json"))["selected"]


# Fonction principale : découpage puis sélection de variables
def main():
    # Création et sauvegarde des jeux d'apprentissage et de test
    tr, te = prepare()
    # Affichage de leurs dimensions
    print("train", tr.shape, "test", te.shape)
    # Toutes les variables candidates (hors métadonnées et Dst Port)
    feats = feature_cols(tr)
    # Recherche des variables constantes et redondantes, sur l'apprentissage seulement
    const, corr = drop_constant_and_correlated(tr[feats])
    # Variables restantes après ce filtrage
    kept = [f for f in feats if f not in const and f not in corr]
    # Affichage du bilan du filtrage
    print(f"{len(feats)} variables -> {len(const)} constantes, {len(corr)} redondantes -> {len(kept)}")

    # Importance (gain) d'un LightGBM ajusté sur l'apprentissage
    # Entraînement d'un LightGBM sur les variables restantes
    pipe = make_pipeline("LightGBM", "under+cw").fit(tr[kept], tr["y"])
    # Récupération du classifieur (dernière étape du pipeline)
    clf = pipe.named_steps["clf"]
    # Importance de chaque variable (gain total apporté par ses coupures), triée par ordre décroissant
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=kept).sort_values(ascending=False)
    # Normalisation : les importances somment à 1
    imp = imp / imp.sum()
    # Sauvegarde des importances
    imp.to_csv(RES_DIR / "feature_importance.csv")

    # Courbe macro-F1 = f(K) en validation croisée 3 plis
    # Découpage en 3 plis stratifiés, mélangés de façon reproductible
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    # Nombres de variables K à tester
    ks = [5, 10, 15, 20, 25, 30, len(kept)]
    # Dictionnaire K -> (moyenne, écart-type) du F1-macro
    curve = {}
    # Pour chaque valeur de K
    for k in ks:
        # Les K variables les plus importantes
        cols = list(imp.index[:k])
        # F1-macro obtenu sur chacun des 3 plis avec ces variables
        s = cross_val_score(make_pipeline("LightGBM", "under+cw"), tr[cols], tr["y"],
                            cv=cv, scoring="f1_macro", n_jobs=1)
        # Enregistrement de la moyenne et de l'écart-type
        curve[k] = (float(s.mean()), float(s.std()))
        # Affichage de la progression
        print(f"K={k:3d}  F1-macro={s.mean():.4f} ± {s.std():.4f}", flush=True)
    # Meilleur F1-macro moyen obtenu
    best = max(v[0] for v in curve.values())
    # plus petit K à moins de 0,002 du meilleur score (parcimonie)
    k_star = min(k for k, v in curve.items() if v[0] >= best - 0.002)
    # Liste définitive des variables retenues
    sel = list(imp.index[:k_star])

    # Sauvegarde de toutes les étapes de la sélection en JSON
    json.dump({"all": feats, "constant": const, "correlated": corr, "filtered": kept,
               "k_curve": curve, "k_star": k_star, "selected": sel},
              open(RES_DIR / "features.json", "w"), indent=2, ensure_ascii=False)

    # Figure à deux panneaux, celui de gauche 1,3 fois plus large
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    # Gauche : barres des 25 variables les plus importantes (rouge = retenue, gris = écartée)
    imp.head(25)[::-1].plot.barh(ax=axes[0], color=["#c44e52" if f in sel else "#8c8c8c"
                                                   for f in imp.head(25).index[::-1]])
    # Titre du panneau de gauche
    axes[0].set_title("Importance (gain LightGBM, normalisée) — top 25\nen rouge : variables retenues")
    # Petite police pour les noms des variables
    axes[0].tick_params(labelsize=7)
    # Moyennes (m) et écarts-types (s) du F1-macro pour chaque K
    m = np.array([curve[k][0] for k in ks]); s = np.array([curve[k][1] for k in ks])
    # Droite : courbe du F1-macro en fonction de K, avec barres d'erreur
    axes[1].errorbar(ks, m, yerr=s, marker="o", capsize=3)
    # Ligne verticale pointillée au K choisi ; titre de l'axe x
    axes[1].axvline(k_star, ls="--", c="grey"); axes[1].set_xlabel("K (nombre de variables)")
    # Titre de l'axe y et du panneau de droite
    axes[1].set_ylabel("F1-macro (CV 3 plis)"); axes[1].set_title(f"Choix de K (K* = {k_star})")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_selection_variables.png", dpi=150); plt.close(fig)
    # Affichage du K choisi et des variables retenues
    print("K* =", k_star, sel)


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement de la sélection de variables
    main()
