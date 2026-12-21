"""Étape 6 — Contrôles de fuite et analyse critique des scores (quasi) parfaits.

1. Recouvrement exact train/test (doit être nul après déduplication).
2. Test de permutation : étiquettes mélangées -> le score doit chuter au niveau du hasard.
3. Ablations de variables « raccourcis » (port de destination, fenêtres TCP initiales).
4. Généralisation temporelle : apprentissage sur certains jours, test sur des jours jamais vus.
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
# Métriques F1 et rappel
from sklearn.metrics import f1_score, recall_score

# Paramètres du projet
from .config import CLASSES, FIG_DIR, RES_DIR, SEED
# Chargement des jeux de données et des variables retenues
from .features import load_split, selected_features
# Taux de faux positifs
from .metrics import fpr_benign
# Fabrication des pipelines de modèles
from .models import make_pipeline
# Fonctions de prétraitement
from .preprocess import feature_cols, global_dedup, load_sample

# Modèle utilisé pour tous les contrôles
NAME = "LightGBM"


# Entraîne le modèle sur (Xtr, ytr) puis l'évalue sur (Xte, yte)
def fit_eval(Xtr, ytr, Xte, yte, strategy):
    # Création et entraînement du pipeline
    m = make_pipeline(NAME, strategy).fit(Xtr, ytr)
    # Prédiction sur le jeu d'évaluation
    p = m.predict(Xte)
    # Rappel de chaque classe (average=None : une valeur par classe)
    rec = recall_score(yte, p, labels=range(len(CLASSES)), average=None, zero_division=0)
    # Renvoi du F1-macro, du FPR et du rappel de chaque classe
    return {"f1_macro": f1_score(yte, p, average="macro"), "fpr": fpr_benign(yte, p),
            **{f"recall_{c}": r for c, r in zip(CLASSES, rec)}}


# Fonction principale : exécute tous les contrôles
def main():
    # Chargement des jeux d'apprentissage et de test
    tr, te = load_split()
    # Variables retenues
    sel = selected_features()
    # Stratégie de déséquilibre choisie lors de la validation croisée
    strategy = json.load(open(RES_DIR / "cv_choice.json"))["strategy"]
    # Toutes les variables, Dst Port compris
    allf = feature_cols(tr, exclude=[])
    # Dictionnaire qui recevra les résultats des contrôles
    out = {}

    # 1. recouvrement
    # Ensemble des empreintes (hash) des flux d'apprentissage
    h_tr = set(pd.util.hash_pandas_object(tr[allf], index=False))
    # Empreintes des flux de test
    h_te = pd.util.hash_pandas_object(te[allf], index=False)
    # Nombre de flux de test strictement identiques à un flux d'apprentissage (doit être 0)
    out["overlap_train_test"] = int(h_te.isin(h_tr).sum())

    # 2. permutation
    # Générateur aléatoire reproductible
    rng = np.random.RandomState(SEED)
    # Entraînement avec des étiquettes mélangées au hasard, évaluation sur les vraies étiquettes
    r = fit_eval(tr[sel], rng.permutation(tr["y"].values), te[sel], te["y"].values, strategy)
    # F1-macro obtenu : doit être au niveau du hasard
    out["permutation_f1_macro"] = r["f1_macro"]

    # 3. ablations
    # La variable la plus importante
    top1 = sel[0]
    # Variables de fenêtre TCP initiale présentes parmi les variables retenues
    win = [f for f in ("Init Fwd Win Byts", "Init Bwd Win Byts") if f in sel]
    # Configurations testées : nom -> liste de variables utilisées
    configs = {
        # Modèle de référence
        "Référence (K* variables)": sel,
        # Référence + port de destination
        "+ Dst Port": sel + ["Dst Port"],
        # Port de destination uniquement
        "Dst Port seul": ["Dst Port"],
        # Variable la plus importante uniquement
        f"{top1} seul": [top1],
        # Référence sans les fenêtres TCP initiales
        "sans fenêtres TCP initiales": [f for f in sel if f not in win],
    }
    # Liste des résultats des ablations
    rows = []
    # Pour chaque configuration
    for k, cols in configs.items():
        # Entraînement et évaluation avec ces variables
        r = fit_eval(tr[cols], tr["y"].values, te[cols], te["y"].values, strategy)
        # Enregistrement du résultat puis affichage
        rows.append({"config": k, "n_features": len(cols), **r}); print(rows[-1], flush=True)
    # Mise en tableau et sauvegarde
    abl = pd.DataFrame(rows); abl.to_csv(RES_DIR / "ablations.csv", index=False)

    # 4. généralisation inter-jours
    # Rechargement de l'échantillon complet dédupliqué (avec la colonne du jour)
    df, _ = global_dedup(load_sample())
    # Ajout de la classe codée
    df["y"] = df["Family"].map({c: i for i, c in enumerate(CLASSES)})
    # Les deux journées réservées au test
    held = ["Friday-23-02-2018", "Thursday-01-03-2018"]
    # a = flux des autres jours (apprentissage), b = flux des jours réservés (test)
    a, b = df[~df["Day"].isin(held)], df[df["Day"].isin(held)]
    # Évaluation sur des journées jamais vues
    r_day = fit_eval(a[sel], a["y"].values, b[sel], b["y"].values, strategy)
    # même classes mais découpage aléatoire (référence) : restreint aux classes du test
    r_rand = fit_eval(tr[sel], tr["y"].values, te[sel], te["y"].values, strategy)
    # Familles présentes dans les journées de test, dans l'ordre de CLASSES
    present = sorted(b["Family"].unique(), key=CLASSES.index)
    # Tableau comparatif : rappels et FPR dans les deux scénarios
    cmp = pd.DataFrame({
        # Colonne du découpage aléatoire
        "Découpage aléatoire": [r_rand[f"recall_{c}"] for c in present] + [r_rand["fpr"]],
        # Colonne des jours jamais vus
        "Jours jamais vus": [r_day[f"recall_{c}"] for c in present] + [r_day["fpr"]],
    }, index=[f"Rappel {c}" for c in present] + ["FPR (Benign)"])
    # Sauvegarde du tableau
    cmp.to_csv(RES_DIR / "cross_day.csv")

    # 5. Variante opérationnelle sans la classe Infiltration (étiquetage bruité, cf. rapport)
    # Masques des flux qui ne sont pas de l'Infiltration, dans chaque jeu
    m_tr, m_te = tr["Family"] != "Infiltration", te["Family"] != "Infiltration"
    # Entraînement et évaluation sans cette classe
    r_noinf = fit_eval(tr.loc[m_tr, sel], tr.loc[m_tr, "y"].values,
                       te.loc[m_te, sel], te.loc[m_te, "y"].values, strategy)
    # Enregistrement des résultats (convertis en nombres simples pour le JSON)
    out["sans_infiltration"] = {k: float(v) for k, v in r_noinf.items()}
    # Jours utilisés pour l'apprentissage du test inter-jours
    out["cross_day_train_days"] = sorted(a["Day"].unique().tolist())
    # Jours utilisés pour le test
    out["cross_day_test_days"] = held
    # Effectifs par famille dans ces jours de test
    out["cross_day_test_counts"] = b["Family"].value_counts().to_dict()
    # Sauvegarde de tous les résultats en JSON
    json.dump(out, open(RES_DIR / "sanity.json", "w"), indent=2, ensure_ascii=False)
    # Affichage des résultats
    print(out); print(cmp)

    # Figure à deux panneaux
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    # Gauche : F1-macro de chaque configuration d'ablation
    abl.set_index("config")[["f1_macro"]].plot.barh(ax=axes[0], legend=False, color="#4c72b0")
    # Ligne rouge pointillée : score obtenu avec des étiquettes permutées (niveau du hasard)
    axes[0].axvline(out["permutation_f1_macro"], c="red", ls="--", label="étiquettes permutées")
    # Axe x de 0 à 1, titre de l'axe et légende
    axes[0].set_xlim(0, 1); axes[0].set_xlabel("F1-macro (test)"); axes[0].legend(fontsize=8)
    # Titre du panneau
    axes[0].set_title("Ablations de variables (LightGBM)"); axes[0].set_ylabel("")
    # Droite : barres comparant découpage aléatoire et jours jamais vus
    cmp.plot.bar(ax=axes[1], rot=20)
    # Titre du panneau
    axes[1].set_title("Généralisation : découpage aléatoire vs jours jamais vus")
    # Limites de l'axe y et petite police
    axes[1].set_ylim(0, 1.05); axes[1].tick_params(labelsize=8)
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_controles.png", dpi=150); plt.close(fig)


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement des contrôles
    main()
