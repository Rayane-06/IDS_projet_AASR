"""Paramètres globaux du projet."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "models"

SEED = 42

# Plafonds d'échantillonnage (après suppression des doublons, par fichier/jour)
BENIGN_PER_DAY = 40_000
ATTACK_PER_LABEL = 40_000

# Regroupement des étiquettes fines du dataset en familles d'attaques
FAMILY = {
    "Benign": "Benign",
    "DoS attacks-GoldenEye": "DoS",
    "DoS attacks-Slowloris": "DoS",
    "DoS attacks-SlowHTTPTest": "DoS",
    "DoS attacks-Hulk": "DoS",
    "DDoS attacks-LOIC-HTTP": "DDoS",
    "DDOS attack-LOIC-UDP": "DDoS",
    "DDOS attack-HOIC": "DDoS",
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "Brute Force -Web": "WebAttack",
    "Brute Force -XSS": "WebAttack",
    "SQL Injection": "WebAttack",
    "Infilteration": "Infiltration",
    "Bot": "Bot",
}
CLASSES = ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "Bot", "Infiltration"]

# Colonnes non utilisées comme variables (métadonnées / identifiants)
META_COLS = ["Timestamp", "Label", "Family", "Day", "y"]
