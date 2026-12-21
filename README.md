# IDS multi-classes par apprentissage automatique — CSE-CIC-IDS2018

Projet de TP *Machine Learning pour la sécurité des réseaux* — **Sujet 1 : système de détection d'intrusions (IDS)**.

Classification de flux réseau en 7 classes : `Benign`, `DoS`, `DDoS`, `BruteForce`, `WebAttack`, `Bot`, `Infiltration`. Le projet met l'accent sur la **vérification des scores** (doublons, fuites, raccourcis) et sur l'**évaluation opérationnelle** (faux positifs, seuil, latence).

## Livrables

| Livrable | Fichier |
|---|---|
| Rapport (14 pages, Word) | [`report/rapport.docx`](report/rapport.docx) — version PDF : [`report/rapport.pdf`](report/rapport.pdf) (source : `report/rapport.md`) |
| Support de soutenance | [`report/soutenance.pptx`](report/soutenance.pptx) / [`report/soutenance.pdf`](report/soutenance.pdf) |
| Code | `src/`, `scripts/`, `run_all.sh` |
| Figures et résultats bruts | `reports/figures/`, `reports/results/` |

## Résultats principaux (jeu de test, 128 904 flux)

| Modèle | F1-macro | PR-AUC macro | FPR | FNR | µs/flux (lot) |
|---|---|---|---|---|---|
| Régression logistique | 0,801 | 0,832 | 2,60 % | 22,3 % | 0,4 |
| Forêt aléatoire | 0,888 | 0,914 | 7,81 % | 16,0 % | 8,4 |
| **LightGBM** (retenu) | **0,888** | **0,934** | 3,58 % | 17,0 % | 86,7 |
| MLP | 0,840 | 0,890 | 1,48 % | 21,2 % | 1,1 |

* Avec un seuil d'alerte de 0,9 sur 1 − P(Benign), LightGBM obtient **0,03 % de FPR** pour **99,8 %** de détection des attaques hors Infiltration.
* DoS, DDoS, BruteForce et Bot sont détectés à plus de 99,9 %. Les contrôles (recouvrement nul, test de permutation, ablations) montrent que ce n'est pas une fuite, mais une séparabilité artificielle du banc d'essai : une seule variable (fenêtre TCP initiale) suffit à reconnaître 100 % de la force brute.
* La classe Infiltration (F1 = 0,47) est mal étiquetée (étiquetage par adresse IP) et cause 98,6 % des faux positifs.
* Tester sur des journées jamais vues triple le FPR (3,6 % → 11,1 %).

## Structure

```
scripts/download_data.py   téléchargement des CSV depuis le bucket S3 public (AWS Open Data)
src/config.py              chemins, graine, regroupement des étiquettes en familles
src/build_dataset.py       nettoyage, déduplication, échantillonnage stratifié par jour
src/eda.py                 exploration et figures 01-06
src/preprocess.py          déduplication globale, découpage, transformation log
src/features.py            découpage 80/20 + sélection de variables (figure 07)
src/models.py              pipelines (LogReg, RandomForest, LightGBM, MLP) et stratégies de déséquilibre
src/metrics.py             métriques orientées sécurité (FPR, FNR, PR-AUC, temps d'inférence)
src/cv.py                  validation croisée : déséquilibre puis algorithmes
src/evaluate.py            évaluation finale sur le test (figures 09-11)
src/sanity.py              contrôles de fuite, ablations, généralisation inter-jours (figure 12)
src/plots_cv.py            figure 08
scripts/architecture.py    figure 13 (architecture de déploiement)
```

## Reproduire

Prérequis : Python ≥ 3.10, environ 16 Go de RAM et 4 Go de disque.

```bash
pip install -r requirements.txt
./run_all.sh                       # ≈ 1 h 30 sur 4 cœurs
```

La graine est fixée à 42. Les données brutes (`data/`) et les modèles entraînés (`models/`) ne sont pas versionnés : ils sont régénérés par `run_all.sh`.

## Sources et outils

* Données : I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018 — https://registry.opendata.aws/cse-cic-ids2018/
* Bibliothèques : scikit-learn, imbalanced-learn, LightGBM, pandas, matplotlib/seaborn, python-pptx.
* Analyse critique du jeu : Engelen et al. (2021) ; Liu et al. (2022) ; Arp et al. (2022). Les références complètes sont dans le rapport.
