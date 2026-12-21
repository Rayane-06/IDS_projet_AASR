"""Prétraitement commun : nettoyage global, découpage, filtrage de variables."""
# NumPy : calcul numérique
import numpy as np
# pandas : manipulation de tableaux de données
import pandas as pd
# Classes de base pour créer un transformateur compatible avec scikit-learn
from sklearn.base import BaseEstimator, TransformerMixin
# Fonction de découpage en jeu d'apprentissage et jeu de test
from sklearn.model_selection import train_test_split

# Import des paramètres du projet
from .config import META_COLS, PROC_DIR, SEED

# Variables exclues du modèle principal (voir rapport §3.3) :
#  - Dst Port : raccourci lié à la topologie du banc d'essai (FTP=21, SSH=22...)
#    -> testé à part dans les contrôles de fuite.
EXCLUDED = ["Dst Port"]


# Charge l'échantillon nettoyé produit par build_dataset.py
def load_sample():
    # Lecture du fichier parquet et renvoi du DataFrame
    return pd.read_parquet(PROC_DIR / "sample.parquet")


# Renvoie la liste des colonnes utilisables comme variables d'entrée du modèle
def feature_cols(df, exclude=EXCLUDED):
    # On garde les colonnes qui ne sont ni des métadonnées ni des variables exclues
    return [c for c in df.columns if c not in META_COLS and c not in exclude]


# Déduplication sur l'ensemble des jours réunis
def global_dedup(df):
    """Supprime les doublons inter-jours et les vecteurs aux étiquettes contradictoires.

    Retourne (df_propre, rapport) ; le rapport sert au §3 du rapport écrit.
    """
    # Colonnes de variables (toutes sauf les métadonnées)
    feats = [c for c in df.columns if c not in META_COLS]
    # Nombre de lignes avant traitement
    n0 = len(df)
    # Suppression des lignes identiques (mêmes variables et même famille) venant de jours différents
    df = df.drop_duplicates(subset=feats + ["Family"])
    # Nombre de lignes après cette suppression
    n1 = len(df)
    # Calcul d'une empreinte (hash) par ligne à partir des seules variables
    key = pd.util.hash_pandas_object(df[feats], index=False)
    # Pour chaque ligne : nombre de familles différentes partageant la même empreinte
    nfam = df.groupby(key)["Family"].transform("nunique")
    # Lignes contradictoires : mêmes variables mais familles différentes
    conflict = df[nfam.values > 1]
    # Comptage des lignes contradictoires par étiquette d'origine, du plus grand au plus petit
    conf_tab = conflict.groupby("Label").size().sort_values(ascending=False)
    # On ne garde que les lignes non contradictoires
    df = df[nfam.values == 1]
    # Rapport chiffré de la déduplication (utilisé dans le rapport écrit)
    rep = {"avant": n0, "doublons_inter_jours": n0 - n1,
           "lignes_contradictoires": int(len(conflict)), "apres": len(df),
           "contradictions_par_label": conf_tab.to_dict()}
    # Renvoi du tableau propre (index renuméroté) et du rapport
    return df.reset_index(drop=True), rep


# Découpe les données en apprentissage (80 %) et test (20 %)
def split(df, test_size=0.2):
    # stratify : chaque famille garde la même proportion dans les deux jeux
    return train_test_split(df, test_size=test_size, stratify=df["Family"], random_state=SEED)


# Transformateur qui applique un logarithme signé aux variables
class Log1p(BaseEstimator, TransformerMixin):
    """log(1+|x|)·signe(x) : compresse les distributions à queue lourde (octets/s, durées)."""

    # Il n'y a rien à apprendre : fit renvoie simplement l'objet lui-même
    def fit(self, X, y=None):
        # Renvoi de l'objet (convention scikit-learn)
        return self

    # Applique la transformation aux données
    def transform(self, X):
        # Conversion en tableau NumPy de réels
        X = np.asarray(X, dtype=np.float64)
        # signe(x) * log(1 + |x|) : réduit l'écart entre petites et très grandes valeurs
        return np.sign(X) * np.log1p(np.abs(X))


# Identifie les variables constantes et les variables redondantes
def drop_constant_and_correlated(X, thr=0.95):
    """Filtre non supervisé, ajusté sur l'apprentissage uniquement."""
    # Variables constantes : une seule valeur distincte
    const = [c for c in X.columns if X[c].nunique() <= 1]
    # Tableau sans les variables constantes
    Xr = X.drop(columns=const)
    # Matrice des corrélations de Spearman en valeur absolue
    corr = Xr.corr(method="spearman").abs()
    # On ne garde que le triangle supérieur pour ne pas compter chaque paire deux fois
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    # Variables très corrélées (> seuil) à une variable précédente : jugées redondantes
    correlated = [c for c in upper.columns if (upper[c] > thr).any()]
    # Renvoi des deux listes de variables à supprimer
    return const, correlated
