"""Paramètres globaux du projet."""
# Module de la bibliothèque standard pour manipuler les chemins de fichiers
import pathlib

# Dossier racine du projet : le parent du dossier src/ qui contient ce fichier
ROOT = pathlib.Path(__file__).resolve().parents[1]
# Dossier où sont téléchargés les CSV bruts du dataset
RAW_DIR = ROOT / "data" / "raw"
# Dossier où sont stockées les données nettoyées (fichiers parquet)
PROC_DIR = ROOT / "data" / "processed"
# Dossier où sont enregistrées les figures (PNG) du rapport
FIG_DIR = ROOT / "reports" / "figures"
# Dossier où sont enregistrés les résultats chiffrés (CSV, JSON)
RES_DIR = ROOT / "reports" / "results"
# Dossier où sont sauvegardés les modèles entraînés
MODEL_DIR = ROOT / "models"

# Graine aléatoire fixe pour que tous les résultats soient reproductibles
SEED = 42

# Plafonds d'échantillonnage (après suppression des doublons, par fichier/jour)
# Nombre maximum de flux bénins conservés pour chaque journée
BENIGN_PER_DAY = 40_000
# Nombre maximum de flux conservés pour chaque type d'attaque dans une journée
ATTACK_PER_LABEL = 40_000

# Regroupement des étiquettes fines du dataset en familles d'attaques
# Dictionnaire : étiquette d'origine du dataset -> famille utilisée comme classe
FAMILY = {
    # Le trafic normal reste « Benign »
    "Benign": "Benign",
    # Les quatre attaques de déni de service -> famille DoS
    "DoS attacks-GoldenEye": "DoS",
    "DoS attacks-Slowloris": "DoS",
    "DoS attacks-SlowHTTPTest": "DoS",
    "DoS attacks-Hulk": "DoS",
    # Les attaques de déni de service distribué -> famille DDoS
    "DDoS attacks-LOIC-HTTP": "DDoS",
    "DDOS attack-LOIC-UDP": "DDoS",
    "DDOS attack-HOIC": "DDoS",
    # Les attaques par force brute sur FTP et SSH -> famille BruteForce
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    # Les attaques contre les applications web -> famille WebAttack
    "Brute Force -Web": "WebAttack",
    "Brute Force -XSS": "WebAttack",
    "SQL Injection": "WebAttack",
    # L'infiltration (orthographe d'origine du dataset : « Infilteration »)
    "Infilteration": "Infiltration",
    # Le trafic du botnet
    "Bot": "Bot",
}
# Liste ordonnée des 7 classes : l'indice dans cette liste sert de code numérique (Benign = 0)
CLASSES = ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "Bot", "Infiltration"]

# Colonnes non utilisées comme variables (métadonnées / identifiants)
# Timestamp = horodatage, Label = étiquette d'origine, Family = classe, Day = jour, y = classe codée
META_COLS = ["Timestamp", "Label", "Family", "Day", "y"]
