"""Étape 1 — Construction d'un échantillon propre de CSE-CIC-IDS2018.

Pour chaque fichier journalier :
  1. lecture, suppression des lignes d'en-tête répétées présentes dans certains CSV ;
  2. conversion numérique, remplacement de ±inf par NaN puis suppression des NaN ;
  3. comptage puis suppression des doublons exacts (sur les variables, hors Timestamp) ;
  4. échantillonnage stratifié plafonné (Benign par jour, chaque attaque par étiquette).
Les statistiques brutes (avant/après nettoyage) sont sauvegardées pour le rapport.
"""
import json

import numpy as np
import pandas as pd

from .config import ATTACK_PER_LABEL, BENIGN_PER_DAY, FAMILY, PROC_DIR, RAW_DIR, RES_DIR, SEED


def load_day(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Label"] != "Label"]  # en-têtes répétés au milieu du fichier
    feat = [c for c in df.columns if c not in ("Timestamp", "Label")]
    df[feat] = df[feat].apply(pd.to_numeric, errors="coerce").astype("float64")
    return df, feat


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)
    parts, stats = [], []
    for path in sorted(RAW_DIR.glob("*.csv")):
        day = path.name.split("_")[0]
        df, feat = load_day(path)
        n_raw = df.groupby("Label").size()
        df = df.replace([np.inf, -np.inf], np.nan)
        n_nan = df[feat].isna().any(axis=1).groupby(df["Label"]).sum()
        df = df.dropna(subset=feat)
        n_dup = df.duplicated(subset=feat + ["Label"]).groupby(df["Label"]).sum()
        df = df.drop_duplicates(subset=feat + ["Label"])
        n_clean = df.groupby("Label").size()
        for lab in n_raw.index:
            stats.append(dict(day=day, label=lab, raw=int(n_raw[lab]),
                              nan_inf=int(n_nan.get(lab, 0)), duplicates=int(n_dup.get(lab, 0)),
                              clean=int(n_clean.get(lab, 0))))
        keep = []
        for lab, g in df.groupby("Label"):
            cap = BENIGN_PER_DAY if lab == "Benign" else ATTACK_PER_LABEL
            keep.append(g.sample(n=min(cap, len(g)), random_state=rng))
        s = pd.concat(keep)
        s["Day"] = day
        parts.append(s)
        print(f"{day}: {len(df):,} lignes propres -> {len(s):,} échantillonnées", flush=True)
        del df
    data = pd.concat(parts, ignore_index=True)
    data["Family"] = data["Label"].map(FAMILY)
    assert data["Family"].notna().all(), data.loc[data["Family"].isna(), "Label"].unique()
    data.to_parquet(PROC_DIR / "sample.parquet", index=False)
    pd.DataFrame(stats).to_csv(RES_DIR / "raw_stats.csv", index=False)
    print(data["Family"].value_counts())
    json.dump({"rows": len(data), "cols": data.shape[1]}, open(RES_DIR / "sample_shape.json", "w"))


if __name__ == "__main__":
    main()
