"""Étape 5 — Évaluation finale sur le jeu de test (jamais vu), orientée sécurité."""
# Module pour lire et écrire des fichiers JSON
import json
# Module pour manipuler les chemins de fichiers
import pathlib

# joblib : sauvegarde des modèles entraînés sur disque
import joblib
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
# seaborn : cartes de chaleur pour les matrices de confusion
import seaborn as sns
# Rapport par classe, matrice de confusion et courbe précision-rappel
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
# Transforme les étiquettes en matrice 0/1 (une colonne par classe)
from sklearn.preprocessing import label_binarize

# Paramètres du projet
from .config import CLASSES, FIG_DIR, MODEL_DIR, RES_DIR
# Liste des 4 algorithmes
from .cv import MODELS
# Chargement des jeux de données et des variables retenues
from .features import load_split, selected_features
# Fonctions de mesure de performance
from .metrics import inference_time, pr_auc_per_class, summarize
# Fabrication des pipelines de modèles
from .models import make_pipeline


# Trace les courbes précision-rappel et la courbe de seuil pour le modèle « best »
def plot_best(best, yte=None, pc=None):
    # Nombre de classes
    n = len(CLASSES)
    # Si les données ne sont pas fournies, on les relit depuis les fichiers
    if yte is None:
        # Vraies classes du jeu de test
        yte = np.load(RES_DIR / "y_test.npy")
        # Résultats par classe (pour afficher la PR-AUC dans la légende)
        pc = pd.read_csv(RES_DIR / "test_per_class.csv")
    # Probabilités prédites par le modèle sur le test (une colonne par classe)
    proba = np.load(RES_DIR / f"proba_{best}.npy")
    # Vraies classes au format 0/1
    Y = label_binarize(yte, classes=range(n))
    # Nouvelle figure
    fig, ax = plt.subplots(figsize=(7, 5.5))
    # Pour chaque classe (indice k, nom c)
    for k, c in enumerate(CLASSES):
        # Points de la courbe précision-rappel « classe k contre toutes les autres »
        pr, rc, _ = precision_recall_curve(Y[:, k], proba[:, k])
        # Tracé de la courbe, avec la PR-AUC de la classe dans la légende
        ax.plot(rc, pr, label=f"{c} (AP={pc.query('model==@best and `class`==@c').pr_auc.item():.3f})")
    # Titres des axes et limites de l'axe y
    ax.set_xlabel("Rappel"); ax.set_ylabel("Précision"); ax.set_ylim(0, 1.02)
    # Titre de la figure et légende
    ax.set_title(f"Courbes précision-rappel (un-contre-tous) — {best}"); ax.legend(fontsize=8)
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_pr_curves.png", dpi=150); plt.close(fig)

    # Courbe seuil d'alerte : FPR / taux de détection en fonction du seuil sur 1-P(Benign)
    # Score d'alerte = probabilité de ne pas être bénin ; att = masque des vraies attaques
    score = 1 - proba[:, 0]; att = yte != 0
    # 99 seuils régulièrement espacés entre 0,01 et 0,99
    th = np.linspace(0.01, 0.99, 99)
    # Masque des attaques autres que l'Infiltration
    noinf = att & (yte != CLASSES.index("Infiltration"))
    # Pour chaque seuil : part des bénins qui déclenchent une alerte (FPR) et part des attaques détectées
    fpr = [(score[~att] >= t).mean() for t in th]; dr = [(score[att] >= t).mean() for t in th]
    # Même taux de détection, mais sans l'Infiltration
    dr2 = [(score[noinf] >= t).mean() for t in th]
    # Nouvelle figure
    fig, ax = plt.subplots(figsize=(7, 4.5))
    # Courbe du taux de détection (toutes attaques)
    ax.plot(th, dr, label="Taux de détection (toutes attaques)")
    # Courbe du taux de détection hors Infiltration (pointillés)
    ax.plot(th, dr2, label="Taux de détection (hors Infiltration)", ls="--")
    # Courbe du taux de faux positifs
    ax.plot(th, fpr, label="Taux de faux positifs")
    # Axe y en échelle logarithmique ; titre de l'axe x ; légende
    ax.set_yscale("log"); ax.set_xlabel("Seuil d'alerte sur 1 − P(Benign)"); ax.legend()
    # Titre de la figure
    ax.set_title(f"Compromis détection / fausses alertes — {best}")
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_seuil.png", dpi=150); plt.close(fig)
    # Sauvegarde des valeurs de la courbe en CSV
    pd.DataFrame({"threshold": th, "detection_rate": dr, "detection_rate_hors_infiltration": dr2, "fpr": fpr}).to_csv(
        RES_DIR / "threshold_curve.csv", index=False)


# Fonction principale : entraînement final et évaluation sur le test
def main():
    # Création du dossier des modèles s'il n'existe pas
    MODEL_DIR.mkdir(exist_ok=True)
    # Chargement des jeux d'apprentissage et de test
    tr, te = load_split()
    # Liste des variables retenues
    feats = selected_features()
    # Stratégie de déséquilibre choisie lors de la validation croisée
    strategy = json.load(open(RES_DIR / "cv_choice.json"))["strategy"]
    # Variables et classes des deux jeux
    Xtr, ytr, Xte, yte = tr[feats], tr["y"].values, te[feats], te["y"].values
    # Nombre de classes
    n = len(CLASSES)
    # summary : résultats globaux ; per_class : résultats par classe
    summary, per_class = [], []
    # Figure 2 × 2 pour les quatre matrices de confusion
    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(13, 11))
    # Pour chaque modèle, associé à une case de la figure
    for name, ax in zip(MODELS, axes_cm.ravel()):
        # Entraînement sur tout le jeu d'apprentissage
        model = make_pipeline(name, strategy).fit(Xtr, ytr)
        # Classes prédites et probabilités prédites sur le test
        p = model.predict(Xte); proba = model.predict_proba(Xte)
        # Calcul de toutes les métriques globales
        s = summarize(yte, p, proba, n)
        # Mesure de la vitesse de prédiction (par lot et flux isolé)
        s["batch_us_per_flow"], s["single_flow_latency_us"] = inference_time(model, Xte)
        # Sauvegarde du modèle entraîné (compressé)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib", compress=3)
        # Taille du fichier du modèle, en kilo-octets
        s["model_size_kb"] = pathlib.Path(MODEL_DIR / f"{name}.joblib").stat().st_size / 1024
        # Nom du modèle
        s["model"] = name
        # Ajout aux résultats globaux
        summary.append(s)
        # Précision, rappel, F1 et effectif pour chaque classe
        rep = classification_report(yte, p, labels=range(n), target_names=CLASSES,
                                    output_dict=True, zero_division=0)
        # PR-AUC de chaque classe
        aps = pr_auc_per_class(yte, proba, n)
        # Pour chaque classe
        for k, c in enumerate(CLASSES):
            # Enregistrement de ses métriques
            per_class.append({"model": name, "class": c, **{m: rep[c][m] for m in
                              ("precision", "recall", "f1-score", "support")}, "pr_auc": aps[k]})
        # Matrice de confusion : ligne = vraie classe, colonne = classe prédite
        cm = confusion_matrix(yte, p, labels=range(n))
        # Version normalisée : chaque ligne divisée par son total (= rappel par classe)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        # Carte de chaleur : couleur = proportion, nombres affichés = effectifs
        sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", ax=ax, xticklabels=CLASSES,
                    yticklabels=CLASSES, cbar=False, annot_kws={"size": 7}, vmin=0, vmax=1)
        # Titre de la case : nom du modèle, F1-macro et FPR
        ax.set_title(f"{name} — F1-macro {s['f1_macro']:.3f}, FPR {s['fpr']:.4f}")
        # Titres des axes et petite police
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.tick_params(labelsize=7)
        # Sauvegarde des probabilités prédites (réutilisées par plot_best)
        np.save(RES_DIR / f"proba_{name}.npy", proba)
        # Affichage des résultats du modèle
        print(name, {k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()}, flush=True)
    # Titre général de la figure des matrices de confusion
    fig_cm.suptitle("Matrices de confusion sur le jeu de test (couleur = rappel par ligne)")
    # Enregistrement et fermeture
    fig_cm.tight_layout(); fig_cm.savefig(FIG_DIR / "09_confusion.png", dpi=150); plt.close(fig_cm)
    # Sauvegarde des vraies classes du test
    np.save(RES_DIR / "y_test.npy", yte)

    # Sauvegarde des résultats globaux (une ligne par modèle)
    pd.DataFrame(summary).set_index("model").to_csv(RES_DIR / "test_summary.csv")
    # Mise en tableau et sauvegarde des résultats par classe
    pc = pd.DataFrame(per_class); pc.to_csv(RES_DIR / "test_per_class.csv", index=False)

    # Règle de choix : parmi les modèles à moins de 0,005 du meilleur F1-macro, le FPR le plus bas
    # Meilleur F1-macro obtenu
    top = max(x["f1_macro"] for x in summary)
    # Modèle retenu : FPR minimal parmi ceux proches du meilleur F1-macro
    best = min((x for x in summary if x["f1_macro"] >= top - 0.005), key=lambda x: x["fpr"])["model"]
    # Tracé des courbes pour ce modèle
    plot_best(best, yte, pc)
    # Sauvegarde du nom du modèle retenu
    json.dump({"best": best}, open(RES_DIR / "best_model.json", "w"))


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement de l'évaluation
    main()
