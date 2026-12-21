"""Définition des modèles et des stratégies de gestion du déséquilibre.

Toutes les étapes de rééchantillonnage sont placées DANS le pipeline imblearn :
elles ne s'appliquent qu'aux plis d'apprentissage de la validation croisée et jamais
aux données de validation/test (sinon fuite de données et scores surévalués).
"""
# NumPy : calcul numérique
import numpy as np
# SMOTE : crée des exemples synthétiques pour les classes rares
from imblearn.over_sampling import SMOTE
# Pipeline d'imblearn : enchaîne des étapes et accepte le rééchantillonnage
from imblearn.pipeline import Pipeline
# Sous-échantillonnage aléatoire : retire des exemples des classes trop nombreuses
from imblearn.under_sampling import RandomUnderSampler
# Classifieur LightGBM (boosting de gradient sur arbres)
from lightgbm import LGBMClassifier
# Forêt aléatoire
from sklearn.ensemble import RandomForestClassifier
# Régression logistique
from sklearn.linear_model import LogisticRegression
# Réseau de neurones (perceptron multicouche)
from sklearn.neural_network import MLPClassifier
# Standardisation des variables
from sklearn.preprocessing import StandardScaler

# Graine aléatoire du projet
from .config import SEED
# Transformation logarithmique définie dans preprocess.py
from .preprocess import Log1p

# Nombre maximum d'exemples gardés par classe lors du sous-échantillonnage
UNDER_CAP = 50_000   # plafond par classe (Benign, DoS, Infiltration...)
# Nombre minimum d'exemples visé par classe lors du sur-échantillonnage SMOTE
SMOTE_MIN = 5_000    # plancher par classe minoritaire (WebAttack)


# Calcule, pour chaque classe, combien d'exemples garder après sous-échantillonnage
def _under(y):
    # Nombre d'exemples de chaque classe (y contient des codes 0, 1, 2…)
    counts = np.bincount(y)
    # Chaque classe est ramenée à au plus UNDER_CAP exemples
    return {k: min(int(c), UNDER_CAP) for k, c in enumerate(counts)}


# Calcule, pour chaque classe, combien d'exemples viser après SMOTE
def _over(y):
    # Nombre d'exemples de chaque classe
    counts = np.bincount(y)
    # Chaque classe est portée à au moins SMOTE_MIN exemples
    return {k: max(int(c), SMOTE_MIN) for k, c in enumerate(counts)}


# Sous-échantillonneur qui applique automatiquement le plafond défini par _under
class CappedUnder(RandomUnderSampler):
    # Constructeur : seule la graine aléatoire est paramétrable
    def __init__(self, random_state=None):
        # Appel du constructeur parent avec la stratégie _under
        super().__init__(sampling_strategy=_under, random_state=random_state)


# Version de SMOTE qui applique automatiquement le plancher défini par _over
class FloorSMOTE(SMOTE):
    # Constructeur : graine aléatoire et nombre de voisins utilisés par SMOTE
    def __init__(self, random_state=None, k_neighbors=5):
        # Appel du constructeur parent avec la stratégie _over
        super().__init__(sampling_strategy=_over, random_state=random_state, k_neighbors=k_neighbors)


# Crée le classifieur demandé par son nom ; balanced active la pondération des classes
def estimator(name, balanced=True):
    # « balanced » : chaque classe pèse autant au total, quel que soit son effectif
    cw = "balanced" if balanced else None
    # Cas de la régression logistique
    if name == "LogReg":
        # Jusqu'à 2 000 itérations pour converger ; C = force de la régularisation
        return LogisticRegression(max_iter=2000, C=1.0, class_weight=cw)
    # Cas de la forêt aléatoire
    if name == "RandomForest":
        # 150 arbres, entraînés en parallèle sur tous les cœurs (n_jobs=-1)
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=1, n_jobs=-1,
                                      class_weight="balanced_subsample" if balanced else None,
                                      random_state=SEED)
    # Cas de LightGBM
    if name == "LightGBM":
        # 400 arbres, pas d'apprentissage 0,05, 63 feuilles max par arbre, 80 % des lignes et colonnes par arbre
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              # max_delta_step borne la sortie des feuilles : sans lui,
                              # l'apprentissage multiclasses diverge sur certains plis
                              # (F1-macro 0,35 au lieu de 0,88 observé).
                              max_delta_step=2.0,
                              class_weight=cw, random_state=SEED, n_jobs=-1, verbose=-1)
    # Cas du réseau de neurones
    if name == "MLP":  # pas de class_weight dans sklearn : compensé par SMOTE
        # 2 couches cachées (128 puis 64 neurones), arrêt anticipé si plus de progrès pendant 5 époques
        return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=512,
                             learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                             n_iter_no_change=5, random_state=SEED)
    # Nom inconnu : on lève une erreur
    raise ValueError(name)


# Construit la chaîne complète (prétraitement + rééchantillonnage + classifieur)
def make_pipeline(name, strategy="under+smote+cw"):
    """strategy ∈ {none, cw, under+cw, under+smote+cw}."""
    # Liste des étapes du pipeline, sous forme (nom, objet)
    steps = []
    # Les modèles sensibles aux échelles reçoivent d'abord log + standardisation
    if name in ("LogReg", "MLP"):
        # Ajout des deux étapes de mise à l'échelle
        steps += [("log", Log1p()), ("scale", StandardScaler())]
    # Si la stratégie comprend un sous-échantillonnage
    if "under" in strategy:
        # Ajout de l'étape de sous-échantillonnage
        steps.append(("under", CappedUnder(random_state=SEED)))
    # Si la stratégie comprend SMOTE
    if "smote" in strategy:
        # SMOTE utilise des distances : il faut des variables à la même échelle
        if not any(s[0] == "scale" for s in steps):  # SMOTE repose sur des distances
            # Ajout de log + standardisation s'ils ne sont pas déjà présents
            steps += [("log", Log1p()), ("scale", StandardScaler())]
        # Ajout de l'étape SMOTE
        steps.append(("smote", FloorSMOTE(random_state=SEED)))
    # Dernière étape : le classifieur, pondéré si la stratégie contient « cw »
    steps.append(("clf", estimator(name, balanced="cw" in strategy)))
    # Création et renvoi du pipeline
    return Pipeline(steps)
