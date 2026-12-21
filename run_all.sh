#!/usr/bin/env bash
# Reproduit l'intégralité des résultats (≈ 1 h 30 sur 4 cœurs / 16 Go de RAM).
# Options de sécurité : arrêt à la première erreur, variable non définie interdite, erreur dans un tube détectée
set -euo pipefail
# Se placer dans le dossier qui contient ce script (racine du projet)
cd "$(dirname "$0")"
# Étape 0 : téléchargement des données brutes
python3 scripts/download_data.py          # ~2,9 Go depuis le bucket S3 public
# Étape 1 : nettoyage, déduplication et échantillonnage
python3 -m src.build_dataset              # nettoyage + échantillonnage -> data/processed/sample.parquet
# Étape 2 : exploration des données et figures
python3 -m src.eda                        # figures 01-06
# Étape 3 : découpage apprentissage/test et sélection de variables
python3 -m src.features                   # découpage, sélection de variables (figure 07)
# Étape 4 : validations croisées (-W ignore masque les avertissements)
python3 -W ignore -m src.cv               # déséquilibre + comparaison de 4 algorithmes (CV)
# Étape 5 : évaluation finale sur le jeu de test
python3 -W ignore -m src.evaluate         # évaluation finale sur le test (figures 09-11)
# Étape 6 : contrôles de fuite et de généralisation
python3 -W ignore -m src.sanity           # contrôles de fuite / généralisation (figure 12)
# Figure récapitulative de la validation croisée
python3 -m src.plots_cv                   # figure 08
# Schéma de l'architecture de déploiement
python3 scripts/architecture.py             # figure 13
