"""Télécharge les CSV « Processed Traffic Data for ML Algorithms » de CSE-CIC-IDS2018
depuis le bucket S3 public officiel (AWS Open Data Registry).

Source : Sharafaldin, Lashkari, Ghorbani, « Toward Generating a New Intrusion Detection
Dataset and Intrusion Traffic Characterization », ICISSP 2018.
https://registry.opendata.aws/cse-cic-ids2018/
"""
# Lecture des options passées en ligne de commande
import argparse
# Manipulation des chemins de fichiers
import pathlib
# Encodage des caractères spéciaux (espaces) dans les URL
import urllib.parse
# Téléchargement de fichiers par HTTP
import urllib.request

# Adresse du bucket S3 public qui héberge le dataset
BUCKET = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
# Sous-dossier du bucket contenant les CSV prêts pour l'apprentissage automatique
PREFIX = "Processed Traffic Data for ML Algorithms/"

# Le fichier du mardi 20/02 (DDoS LOIC-HTTP) pèse 4 Go et possède 4 colonnes
# supplémentaires (Flow ID, IPs, ports source) : il est exclu par défaut.
# Liste des fichiers à télécharger (un par journée de capture)
FILES = [
    # 14/02 : force brute FTP et SSH
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",   # FTP/SSH brute force
    # 15/02 : DoS GoldenEye et Slowloris
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",    # DoS GoldenEye / Slowloris
    # 16/02 : DoS SlowHTTPTest et Hulk
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",      # DoS SlowHTTPTest / Hulk
    # 21/02 : DDoS LOIC-UDP et HOIC
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",   # DDoS LOIC-UDP / HOIC
    # 22/02 : attaques web
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",    # Web : BF, XSS, SQLi
    # 23/02 : attaques web
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",      # Web : BF, XSS, SQLi
    # 28/02 : infiltration
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",   # Infiltration
    # 01/03 : infiltration
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",    # Infiltration
    # 02/03 : botnet
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",      # Botnet (Ares)
]


# Fonction principale : télécharge tous les fichiers
def main():
    # Création du lecteur d'options de ligne de commande
    ap = argparse.ArgumentParser()
    # Option --out : dossier de destination (data/raw par défaut)
    ap.add_argument("--out", default="data/raw")
    # Lecture des options fournies
    args = ap.parse_args()
    # Conversion du dossier de destination en objet chemin
    out = pathlib.Path(args.out)
    # Création du dossier s'il n'existe pas
    out.mkdir(parents=True, exist_ok=True)
    # Pour chaque fichier de la liste
    for f in FILES:
        # Chemin complet du fichier sur le disque
        dest = out / f
        # Si le fichier est déjà téléchargé et non vide
        if dest.exists() and dest.stat().st_size > 0:
            # On le signale
            print("déjà présent :", f)
            # Et on passe au fichier suivant
            continue
        # Construction de l'URL (les espaces du nom sont encodés)
        url = BUCKET + urllib.parse.quote(PREFIX + f)
        # Affichage de la progression
        print("téléchargement :", f, flush=True)
        # Fichier temporaire « .part » : évite de garder un fichier incomplet si le téléchargement échoue
        tmp = dest.with_suffix(".part")
        # Téléchargement vers le fichier temporaire
        urllib.request.urlretrieve(url, tmp)
        # Renommage en nom définitif une fois le téléchargement terminé
        tmp.rename(dest)
    # Message de fin
    print("terminé")


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Lancement du téléchargement
    main()
