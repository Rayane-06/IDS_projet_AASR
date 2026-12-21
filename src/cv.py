"""Étape 4 — Gestion du déséquilibre et comparaison d'algorithmes par validation croisée.

(a) Stratégies de déséquilibre comparées sur LightGBM (CV stratifiée 3 plis) ;
(b) 4 algorithmes comparés avec la stratégie retenue (CV stratifiée 5 plis).
"""
# Module pour écrire des fichiers JSON
import json
# Module pour mesurer le temps écoulé
import time

# pandas : manipulation de tableaux de données
import pandas as pd
# Validation croisée stratifiée et calcul de plusieurs métriques à la fois
from sklearn.model_selection import StratifiedKFold, cross_validate

# Paramètres du projet
from .config import RES_DIR, SEED
# Chargement des jeux de données et des variables retenues
from .features import load_split, selected_features
# Dictionnaire des métriques à calculer
from .metrics import SCORERS
# Fabrication des pipelines de modèles
from .models import make_pipeline

# Les 4 algorithmes comparés
MODELS = ["LogReg", "RandomForest", "LightGBM", "MLP"]
# Les 4 stratégies de gestion du déséquilibre comparées
STRATEGIES = ["none", "cw", "under+cw", "under+smote+cw"]


# Exécute une validation croisée pour un modèle et une stratégie donnés
def run_cv(name, strategy, X, y, folds):
    # Découpage en « folds » plis stratifiés, mélangés de façon reproductible
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    # Démarrage du chronomètre
    t = time.time()
    # Entraînement et évaluation sur chaque pli, avec toutes les métriques de SCORERS
    r = cross_validate(make_pipeline(name, strategy), X, y, cv=cv, scoring=SCORERS, n_jobs=1)
    # Ligne de résultats : identification, durée totale, temps moyen d'apprentissage et de prédiction
    row = {"model": name, "strategy": strategy, "folds": folds, "wall_s": time.time() - t,
           "fit_time_s": r["fit_time"].mean(), "score_time_s": r["score_time"].mean()}
    # Pour chaque métrique
    for k in SCORERS:
        # Valeurs obtenues sur les différents plis
        v = r[f"test_{k}"]
        # scikit-learn renvoie le FPR en négatif (« plus petit est meilleur ») : on remet le signe
        if k == "fpr":
            # Inversion du signe
            v = -v
        # Moyenne et écart-type sur les plis
        row[f"{k}_mean"], row[f"{k}_std"] = v.mean(), v.std()
    # Affichage des résultats arrondis à 4 décimales
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    # Renvoi de la ligne de résultats
    return row


# Fonction principale : les deux comparaisons
def main():
    # Chargement du jeu d'apprentissage (le test n'est pas utilisé ici)
    tr, _ = load_split()
    # Liste des variables retenues
    feats = selected_features()
    # X = variables d'entrée, y = classes codées
    X, y = tr[feats], tr["y"].values

    # (a) Validation croisée 3 plis de LightGBM pour chaque stratégie de déséquilibre
    rows = [run_cv("LightGBM", s, X, y, 3) for s in STRATEGIES]
    # Mise en tableau des résultats
    imb = pd.DataFrame(rows)
    # Sauvegarde
    imb.to_csv(RES_DIR / "cv_imbalance.csv", index=False)
    # Critère : F1-macro, départagé par le taux de faux positifs
    best = imb.sort_values(["f1_macro_mean", "fpr_mean"], ascending=[False, True]).iloc[0]["strategy"]
    # Affichage de la stratégie choisie
    print("stratégie retenue :", best)

    # (b) Validation croisée 5 plis des 4 algorithmes avec la stratégie retenue
    rows = [run_cv(m, best, X, y, 5) for m in MODELS]
    # Sauvegarde des résultats
    pd.DataFrame(rows).to_csv(RES_DIR / "cv_models.csv", index=False)
    # Sauvegarde de la stratégie choisie (relue par evaluate.py et sanity.py)
    json.dump({"strategy": best}, open(RES_DIR / "cv_choice.json", "w"))


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement des validations croisées
    main()
