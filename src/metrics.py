"""Métriques orientées sécurité."""
# Module pour mesurer le temps écoulé
import time

# NumPy : calcul numérique
import numpy as np
# Fonctions de mesure de performance de scikit-learn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, make_scorer)
# Transforme les étiquettes en matrice 0/1 (une colonne par classe)
from sklearn.preprocessing import label_binarize

# Code numérique de la classe Benign
BENIGN = 0  # indice de la classe Benign (CLASSES[0])


# Taux de faux positifs : y = vraies classes, p = classes prédites
def fpr_benign(y, p):
    """Taux de faux positifs : part des flux bénins signalés comme attaque (toute famille)."""
    # Masque des flux réellement bénins
    b = y == BENIGN
    # Proportion de ces flux prédits comme une attaque (n'importe laquelle)
    return float((p[b] != BENIGN).mean())


# Taux de faux négatifs : attaques que le modèle laisse passer
def fnr_attack(y, p):
    """Taux de faux négatifs : part des attaques classées bénignes (attaques manquées)."""
    # Masque des flux réellement malveillants
    a = y != BENIGN
    # Proportion de ces attaques prédites comme bénignes
    return float((p[a] == BENIGN).mean())


# Taux de détection : part des attaques signalées (quelle que soit la famille prédite)
def detection_rate(y, p):
    # C'est le complément du taux de faux négatifs
    return 1 - fnr_attack(y, p)


# PR-AUC (précision moyenne) de chaque classe en mode « un contre tous »
def pr_auc_per_class(y, proba, n_classes):
    # Matrice 0/1 : Y[i, k] = 1 si le flux i appartient à la classe k
    Y = label_binarize(y, classes=range(n_classes))
    # Pour chaque classe, aire sous la courbe précision-rappel (NaN si la classe est absente)
    return [float(average_precision_score(Y[:, k], proba[:, k])) if Y[:, k].any() else np.nan
            for k in range(n_classes)]


# PR-AUC du problème simplifié « attaque ou non »
def binary_pr_auc(y, proba):
    """PR-AUC du problème « attaque vs bénin » avec score = 1 - P(Benign)."""
    # Vérité = « est une attaque » ; score = probabilité de ne pas être bénin
    return float(average_precision_score(y != BENIGN, 1 - proba[:, BENIGN]))


# Métriques calculées pendant la validation croisée
SCORERS = {
    # F1 moyen sur les classes (chaque classe compte autant)
    "f1_macro": "f1_macro",
    # Rappel moyen sur les classes
    "recall_macro": "recall_macro",
    # Précision moyenne sur les classes
    "precision_macro": "precision_macro",
    # F1 moyen pondéré par l'effectif des classes
    "f1_weighted": "f1_weighted",
    # Taux de faux positifs (« plus petit est meilleur », d'où greater_is_better=False)
    "fpr": make_scorer(fpr_benign, greater_is_better=False),
    # Taux de détection des attaques
    "detection_rate": make_scorer(detection_rate),
}


# Calcule toutes les métriques sur un jeu évalué (p = prédictions, proba = probabilités)
def summarize(y, p, proba, n_classes):
    # Dictionnaire nom de la métrique -> valeur
    return {
        # Exactitude : part de flux bien classés
        "accuracy": float((y == p).mean()),
        # Précision macro (zero_division=0 évite une erreur si une classe n'est jamais prédite)
        "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
        # Rappel macro
        "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
        # F1 macro
        "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
        # F1 pondéré
        "f1_weighted": float(f1_score(y, p, average="weighted", zero_division=0)),
        # Moyenne des PR-AUC par classe (en ignorant les NaN)
        "pr_auc_macro": float(np.nanmean(pr_auc_per_class(y, proba, n_classes))),
        # PR-AUC attaque / bénin
        "pr_auc_binary": binary_pr_auc(y, proba),
        # Taux de faux positifs
        "fpr": fpr_benign(y, p),
        # Taux de faux négatifs
        "fnr": fnr_attack(y, p),
    }


# Mesure la vitesse de prédiction du modèle
def inference_time(model, X, repeats=3, single=200):
    """Temps moyen par flux en traitement par lots, et latence d'un flux isolé (µs)."""
    # Meilleur temps observé, initialisé à l'infini
    best = np.inf
    # Plusieurs répétitions pour garder la mesure la plus stable
    for _ in range(repeats):
        # Chronométrage de la prédiction sur tout le jeu ; on garde le temps minimal
        t = time.perf_counter(); model.predict(X); best = min(best, time.perf_counter() - t)
    # Temps moyen par flux, en microsecondes
    batch_us = best / len(X) * 1e6
    # Sélection des « single » premiers flux (DataFrame ou tableau)
    rows = X.iloc[:single] if hasattr(X, "iloc") else X[:single]
    # Démarrage du chronomètre
    t = time.perf_counter()
    # Prédiction des flux un par un, comme s'ils arrivaient isolément
    for i in range(len(rows)):
        # Prédiction d'un seul flux (on garde la forme 2D attendue par le modèle)
        model.predict(rows.iloc[[i]] if hasattr(rows, "iloc") else rows[i:i + 1])
    # Latence moyenne pour un flux isolé, en microsecondes
    single_us = (time.perf_counter() - t) / len(rows) * 1e6
    # Renvoi des deux mesures
    return batch_us, single_us
