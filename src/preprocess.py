"""Prétraitement commun : nettoyage global, découpage, filtrage de variables."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from .config import META_COLS, PROC_DIR, SEED

# Variables exclues du modèle principal (voir rapport §3.3) :
#  - Dst Port : raccourci lié à la topologie du banc d'essai (FTP=21, SSH=22...)
#    -> testé à part dans les contrôles de fuite.
EXCLUDED = ["Dst Port"]


def load_sample():
    return pd.read_parquet(PROC_DIR / "sample.parquet")


def feature_cols(df, exclude=EXCLUDED):
    return [c for c in df.columns if c not in META_COLS and c not in exclude]


def global_dedup(df):
    """Supprime les doublons inter-jours et les vecteurs aux étiquettes contradictoires.

    Retourne (df_propre, rapport) ; le rapport sert au §3 du rapport écrit.
    """
    feats = [c for c in df.columns if c not in META_COLS]
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ["Family"])
    n1 = len(df)
    key = pd.util.hash_pandas_object(df[feats], index=False)
    nfam = df.groupby(key)["Family"].transform("nunique")
    conflict = df[nfam.values > 1]
    conf_tab = conflict.groupby("Label").size().sort_values(ascending=False)
    df = df[nfam.values == 1]
    rep = {"avant": n0, "doublons_inter_jours": n0 - n1,
           "lignes_contradictoires": int(len(conflict)), "apres": len(df),
           "contradictions_par_label": conf_tab.to_dict()}
    return df.reset_index(drop=True), rep


def split(df, test_size=0.2):
    return train_test_split(df, test_size=test_size, stratify=df["Family"], random_state=SEED)


class Log1p(BaseEstimator, TransformerMixin):
    """log(1+|x|)·signe(x) : compresse les distributions à queue lourde (octets/s, durées)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))


def drop_constant_and_correlated(X, thr=0.95):
    """Filtre non supervisé, ajusté sur l'apprentissage uniquement."""
    const = [c for c in X.columns if X[c].nunique() <= 1]
    Xr = X.drop(columns=const)
    corr = Xr.corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    correlated = [c for c in upper.columns if (upper[c] > thr).any()]
    return const, correlated
