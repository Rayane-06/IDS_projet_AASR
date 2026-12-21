"""Métriques orientées sécurité."""
import time

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, make_scorer)
from sklearn.preprocessing import label_binarize

BENIGN = 0  # indice de la classe Benign (CLASSES[0])


def fpr_benign(y, p):
    """Taux de faux positifs : part des flux bénins signalés comme attaque (toute famille)."""
    b = y == BENIGN
    return float((p[b] != BENIGN).mean())


def fnr_attack(y, p):
    """Taux de faux négatifs : part des attaques classées bénignes (attaques manquées)."""
    a = y != BENIGN
    return float((p[a] == BENIGN).mean())


def detection_rate(y, p):
    return 1 - fnr_attack(y, p)


def pr_auc_per_class(y, proba, n_classes):
    Y = label_binarize(y, classes=range(n_classes))
    return [float(average_precision_score(Y[:, k], proba[:, k])) if Y[:, k].any() else np.nan
            for k in range(n_classes)]


def binary_pr_auc(y, proba):
    """PR-AUC du problème « attaque vs bénin » avec score = 1 - P(Benign)."""
    return float(average_precision_score(y != BENIGN, 1 - proba[:, BENIGN]))


SCORERS = {
    "f1_macro": "f1_macro",
    "recall_macro": "recall_macro",
    "precision_macro": "precision_macro",
    "f1_weighted": "f1_weighted",
    "fpr": make_scorer(fpr_benign, greater_is_better=False),
    "detection_rate": make_scorer(detection_rate),
}


def summarize(y, p, proba, n_classes):
    return {
        "accuracy": float((y == p).mean()),
        "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, p, average="weighted", zero_division=0)),
        "pr_auc_macro": float(np.nanmean(pr_auc_per_class(y, proba, n_classes))),
        "pr_auc_binary": binary_pr_auc(y, proba),
        "fpr": fpr_benign(y, p),
        "fnr": fnr_attack(y, p),
    }


def inference_time(model, X, repeats=3, single=200):
    """Temps moyen par flux en traitement par lots, et latence d'un flux isolé (µs)."""
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter(); model.predict(X); best = min(best, time.perf_counter() - t)
    batch_us = best / len(X) * 1e6
    rows = X.iloc[:single] if hasattr(X, "iloc") else X[:single]
    t = time.perf_counter()
    for i in range(len(rows)):
        model.predict(rows.iloc[[i]] if hasattr(rows, "iloc") else rows[i:i + 1])
    single_us = (time.perf_counter() - t) / len(rows) * 1e6
    return batch_us, single_us
