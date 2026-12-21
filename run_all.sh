#!/usr/bin/env bash
# Reproduit l'intégralité des résultats (≈ 1 h 30 sur 4 cœurs / 16 Go de RAM).
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/download_data.py          # ~2,9 Go depuis le bucket S3 public
python3 -m src.build_dataset              # nettoyage + échantillonnage -> data/processed/sample.parquet
python3 -m src.eda                        # figures 01-06
python3 -m src.features                   # découpage, sélection de variables (figure 07)
python3 -W ignore -m src.cv               # déséquilibre + comparaison de 4 algorithmes (CV)
python3 -W ignore -m src.evaluate         # évaluation finale sur le test (figures 09-11)
python3 -W ignore -m src.sanity           # contrôles de fuite / généralisation (figure 12)
python3 -m src.plots_cv                   # figure 08
python3 scripts/architecture.py             # figure 13
