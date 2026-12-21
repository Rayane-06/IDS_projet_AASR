"""Étape 1 — Construction d'un échantillon propre de CSE-CIC-IDS2018.

Pour chaque fichier journalier :
  1. lecture, suppression des lignes d'en-tête répétées présentes dans certains CSV ;
  2. conversion numérique, remplacement de ±inf par NaN puis suppression des NaN ;
  3. comptage puis suppression des doublons exacts (sur les variables, hors Timestamp) ;
  4. échantillonnage stratifié plafonné (Benign par jour, chaque attaque par étiquette).
Les statistiques brutes (avant/après nettoyage) sont sauvegardées pour le rapport.
"""
# Module pour écrire des fichiers JSON
import json

# NumPy : calcul numérique (tableaux, infini, générateur aléatoire)
import numpy as np
# pandas : manipulation de tableaux de données (DataFrame)
import pandas as pd

# Import des paramètres du projet définis dans config.py
from .config import ATTACK_PER_LABEL, BENIGN_PER_DAY, FAMILY, PROC_DIR, RAW_DIR, RES_DIR, SEED


# Fonction qui lit un fichier CSV journalier et le rend exploitable
def load_day(path):
    # Lecture du CSV entier ; low_memory=False évite les types de colonnes incohérents
    df = pd.read_csv(path, low_memory=False)
    # Suppression des espaces éventuels autour des noms de colonnes
    df.columns = [c.strip() for c in df.columns]
    # On retire les lignes dont l'étiquette vaut « Label » : ce sont des en-têtes répétés
    df = df[df["Label"] != "Label"]  # en-têtes répétés au milieu du fichier
    # Liste des colonnes numériques : toutes sauf l'horodatage et l'étiquette
    feat = [c for c in df.columns if c not in ("Timestamp", "Label")]
    # Conversion de ces colonnes en nombres réels ; une valeur non numérique devient NaN
    df[feat] = df[feat].apply(pd.to_numeric, errors="coerce").astype("float64")
    # On renvoie le tableau et la liste des colonnes numériques
    return df, feat


# Fonction principale : construit l'échantillon à partir de tous les jours
def main():
    # Création du dossier des données traitées s'il n'existe pas
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    # Création du dossier des résultats s'il n'existe pas
    RES_DIR.mkdir(parents=True, exist_ok=True)
    # Générateur aléatoire initialisé avec la graine pour un tirage reproductible
    rng = np.random.RandomState(SEED)
    # parts : échantillons de chaque jour ; stats : statistiques de nettoyage
    parts, stats = [], []
    # Boucle sur chaque fichier CSV du dossier brut, dans l'ordre alphabétique
    for path in sorted(RAW_DIR.glob("*.csv")):
        # Le nom du jour est la partie du nom de fichier avant le premier « _ »
        day = path.name.split("_")[0]
        # Chargement du fichier du jour
        df, feat = load_day(path)
        # Nombre de flux bruts pour chaque étiquette
        n_raw = df.groupby("Label").size()
        # Remplacement des valeurs infinies (+inf et -inf) par NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        # Nombre de lignes contenant au moins un NaN, compté par étiquette
        n_nan = df[feat].isna().any(axis=1).groupby(df["Label"]).sum()
        # Suppression des lignes contenant des NaN
        df = df.dropna(subset=feat)
        # Nombre de lignes qui sont des copies exactes d'une autre, compté par étiquette
        n_dup = df.duplicated(subset=feat + ["Label"]).groupby(df["Label"]).sum()
        # Suppression des copies exactes (on garde un seul exemplaire)
        df = df.drop_duplicates(subset=feat + ["Label"])
        # Nombre de flux restants après nettoyage, par étiquette
        n_clean = df.groupby("Label").size()
        # Pour chaque étiquette présente ce jour-là
        for lab in n_raw.index:
            # Enregistrement de ses statistiques (bruts, NaN/inf, doublons, propres)
            stats.append(dict(day=day, label=lab, raw=int(n_raw[lab]),
                              nan_inf=int(n_nan.get(lab, 0)), duplicates=int(n_dup.get(lab, 0)),
                              clean=int(n_clean.get(lab, 0))))
        # Liste des sous-échantillons retenus pour ce jour
        keep = []
        # Pour chaque étiquette, on récupère le groupe de lignes correspondant
        for lab, g in df.groupby("Label"):
            # Plafond à appliquer : celui du bénin ou celui des attaques
            cap = BENIGN_PER_DAY if lab == "Benign" else ATTACK_PER_LABEL
            # Tirage aléatoire d'au plus « cap » lignes (toutes si le groupe est plus petit)
            keep.append(g.sample(n=min(cap, len(g)), random_state=rng))
        # Concaténation des sous-échantillons du jour
        s = pd.concat(keep)
        # Ajout d'une colonne indiquant le jour d'origine
        s["Day"] = day
        # Ajout de l'échantillon du jour à la liste globale
        parts.append(s)
        # Affichage de la progression
        print(f"{day}: {len(df):,} lignes propres -> {len(s):,} échantillonnées", flush=True)
        # Libération de la mémoire occupée par le fichier complet du jour
        del df
    # Concaténation des échantillons de tous les jours en un seul tableau
    data = pd.concat(parts, ignore_index=True)
    # Ajout de la famille d'attaque correspondant à chaque étiquette
    data["Family"] = data["Label"].map(FAMILY)
    # Vérification qu'aucune étiquette n'est restée sans famille (sinon arrêt avec la liste fautive)
    assert data["Family"].notna().all(), data.loc[data["Family"].isna(), "Label"].unique()
    # Sauvegarde de l'échantillon au format parquet (compact et rapide)
    data.to_parquet(PROC_DIR / "sample.parquet", index=False)
    # Sauvegarde des statistiques de nettoyage en CSV
    pd.DataFrame(stats).to_csv(RES_DIR / "raw_stats.csv", index=False)
    # Affichage du nombre de flux par famille
    print(data["Family"].value_counts())
    # Sauvegarde des dimensions de l'échantillon (lignes, colonnes) en JSON
    json.dump({"rows": len(data), "cols": data.shape[1]}, open(RES_DIR / "sample_shape.json", "w"))


# Exécute main() uniquement si le fichier est lancé directement (pas importé)
if __name__ == "__main__":
    # Lancement de la construction de l'échantillon
    main()
