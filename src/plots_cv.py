"""Figure 08 — résultats de validation croisée (déséquilibre et algorithmes)."""
# Bibliothèque de graphiques
import matplotlib
# Mode « Agg » : dessine dans des fichiers sans ouvrir de fenêtre
matplotlib.use("Agg")
# Interface de tracé
import matplotlib.pyplot as plt
# NumPy : calcul numérique
import numpy as np
# pandas : lecture des fichiers CSV
import pandas as pd

# Dossiers des figures et des résultats
from .config import FIG_DIR, RES_DIR


# Dessine un diagramme en barres groupées (une barre par métrique, un groupe par ligne de df)
def bars(ax, df, label_col, metrics, title):
    # Position de chaque groupe sur l'axe x ; largeur d'une barre
    x = np.arange(len(df)); w = 0.8 / len(metrics)
    # Pour chaque métrique (nom de colonne m, libellé lab)
    for i, (m, lab) in enumerate(metrics):
        # Barres de la moyenne, décalées de i largeurs, avec l'écart-type en barre d'erreur
        ax.bar(x + i * w, df[f"{m}_mean"], w, yerr=df[f"{m}_std"], capsize=2, label=lab)
    # Étiquettes de l'axe x centrées sous chaque groupe
    ax.set_xticks(x + w * (len(metrics) - 1) / 2); ax.set_xticklabels(df[label_col], fontsize=8)
    # Axe y de 0,5 à 1 ; titre ; légende en bas à droite
    ax.set_ylim(0.5, 1.0); ax.set_title(title); ax.legend(fontsize=7, loc="lower right")


# Fonction principale : crée la figure 08
def main():
    # Résultats de la comparaison des stratégies de déséquilibre
    imb = pd.read_csv(RES_DIR / "cv_imbalance.csv")
    # Résultats de la comparaison des algorithmes
    mod = pd.read_csv(RES_DIR / "cv_models.csv")
    # Figure à trois panneaux de largeurs différentes
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1.2, .8]})
    # Métriques à afficher : (colonne, libellé)
    met = [("f1_macro", "F1-macro"), ("recall_macro", "Rappel macro"),
           ("precision_macro", "Précision macro"), ("detection_rate", "Taux de détection")]
    # Panneau 1 : stratégies de déséquilibre
    bars(axes[0], imb, "strategy", met, "Stratégies de déséquilibre (LightGBM, CV 3 plis)")
    # Panneau 2 : algorithmes
    bars(axes[1], mod, "model", met, f"Algorithmes (CV 5 plis, stratégie « {mod.strategy[0]} »)")
    # Panneau 3 : taux de faux positifs de chaque algorithme, en pourcentage
    axes[2].bar(mod["model"], mod["fpr_mean"] * 100, yerr=mod["fpr_std"] * 100, color="#c44e52",
                capsize=3)
    # Titre du panneau 3 et petite police
    axes[2].set_title("Taux de faux positifs (%) — CV"); axes[2].tick_params(labelsize=8)
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_cv.png", dpi=150); plt.close(fig)


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Création de la figure
    main()
