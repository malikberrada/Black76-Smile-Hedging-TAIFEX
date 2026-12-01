# Black76-Smile-Hedging-TAIFEX

Moteur C++17/CUDA de valorisation et de couverture des options sur l’indice taïwanais (TXO), avec Black 76 comme référence. Le modèle autorise un choc de prix et un changement de volatilité. La règle V3 ajuste la couverture en futures TX à partir du smile et des observations disponibles à la clôture.

Sur les deux mois réservés à son évaluation, **la V3 réduit la RMSE de couverture face à Black 76 en juin 2025 et en octobre 2026**. Les 1 266 erreurs de couverture sont mesurées d’une clôture à la suivante, en points d’indice, avant frais.

| Mois réservé | Couvertures | Black 76 | V2 | V3 |
|---|---:|---:|---:|---:|
| Juin 2025 | 241 | 23,5442 | 27,4176 | **23,0366** |
| Octobre 2026 | 1 025 | 112,0835 | **100,0949** | 105,6025 |
| Ensemble | 1 266 | 101,3743 | **90,8562** | 95,5511 |

La V2 conserve la plus faible erreur agrégée. La V3 remplit le critère fixé pour chacun des deux mois. En valorisation, sur 3 532 observations de strikes tenus à l’écart de la calibration, la RMSE passe de 45,1770 à 11,8455 points. La référence CUDA provient de l’exécution sur RTX 3090. Le fichier donne les valeurs de pleine précision. [Résultat CUDA](reference/reserved_rtx3090.json) · [Règle et mois réservés](reference/hedge_freeze_v3.json)

## Reproduire le résultat depuis TAIFEX sous Windows

Prérequis : Git, Python 3.12, CMake ≥ 3.22 et les outils C++ x64 de Visual Studio. Pour CUDA, installer également le CUDA Toolkit avec NVCC et son intégration Visual Studio. La RTX 3090 utilise l’architecture 86. Le lanceur compile le moteur. Le traitement Python utilise uniquement la bibliothèque standard.

Depuis PowerShell, cloner le dépôt puis télécharger les **13 sources officielles** des deux mois réservés. Le téléchargement fonctionne sans GPU ni clé API.

```powershell
git clone https://github.com/malikberrada/Black76-Smile-Hedging-TAIFEX.git
cd Black76-Smile-Hedging-TAIFEX
py -3.12 -m tests.verify_lock
py -3.12 -m scripts.fetch_taifex --sample reserved --cache .\cache\taifex
```

Lancer ensuite le calcul sur les fichiers qui viennent d’être téléchargés et comparer sa sortie au résultat RTX 3090 archivé.

```powershell
py -3.12 .\run.py run --backend cuda --arch 86 --sample reserved --source taifex --offline --cache .\cache\taifex --out .\runs\reserved_cuda
py -3.12 -m tests.verify_results --sample reserved --run .\runs\reserved_cuda
```

Le contrôle attend **3 532 prix, 1 266 couvertures et 2 mois gagnés sur 2**. Il vérifie aussi les effectifs et les RMSE mensuelles et agrégées des modèles, avec une tolérance absolue de 0,0001 point. Pour rejouer indépendamment chaque position et son erreur réalisée à partir des cotations :

```powershell
py -3.12 -m tests.replay_hedge_v3 --run .\runs\reserved_cuda --quotes .\cache\taifex
```

Le terminal affiche les sept étapes, leurs barres de progression, le temps écoulé et l’ETA dès qu’elle est estimable. Pour suivre le même calcul dans un second PowerShell ouvert à la racine du dépôt :

```powershell
py -3.12 .\run.py status --out .\runs\reserved_cuda --watch
```

Chaque calcul requiert un nouveau dossier de sortie. Pour répéter le test, choisir un nouveau nom après `--out` et le reporter après `--run`, ou omettre `--out` et utiliser le chemin horodaté affiché au démarrage. Les fichiers `status.json` et `progress.log` conservent l’avancement et la chronologie.

## Télécharger les données de chaque expérience

`scripts.fetch_taifex` télécharge les CSV d’options TXO, les CSV de futures TX et les calendriers de règlement utilisés par le moteur. Il vérifie le SHA-256 du CSV brut pour les cours et celui des couples série/date pour les calendriers HTML. Il reconstruit ensuite les CSV de la séance régulière et des échéances et vérifie leurs empreintes contre les données de l’expérience. Une divergence interrompt la reproduction. Un second lancement réutilise les fichiers valides du cache. [Sources et attribution](data/NOTICE.md)

| Valeur de `--sample` | Échantillon | Fichiers distincts | URL et empreintes |
|---|---|---:|---|
| `reserved` | Juin 2025 et octobre 2026, réservés à V3 | 13 | [Manifeste](reference/hedge_reserved_sources.json) |
| `reference` | 4–29 nov. 2024, avril 2025, 2–27 nov. 2026 | 16 | [Manifeste](reference/sources.json) |
| `confirmation` | Mai 2025 et septembre 2026, contrôles antérieurs | 13 | [Manifeste](reference/hedge_confirmation_sources.json) |
| `all` | Ensemble des sept fenêtres ci-dessus | 42 | Les trois manifestes précédents |
| `training-v3` | 26 mois d’estimation, jusqu’au 31 octobre 2024 | 180 | [Manifeste](reference/hedge_training_v3_sources.json) |
| `training-v2` | 9 mois d’estimation de V2 | 63 | [Manifeste](reference/hedge_training_sources.json) |
| `everything` | Tous les téléchargements après dédoublonnage | 222 | Union des cinq manifestes |

Ces commandes affichent les liens datés, téléchargent l’ensemble de l’historique, puis en contrôlent une copie locale hors ligne.

```powershell
py -3.12 -m scripts.fetch_taifex --sample reserved --list
py -3.12 -m scripts.fetch_taifex --sample everything --cache .\cache\taifex
py -3.12 -m scripts.fetch_taifex --sample everything --cache .\cache\taifex --offline
```

### Réestimer la couverture et évaluer les sept fenêtres

Une fois le cache `everything` constitué, les deux commandes utilisent exclusivement les données téléchargées. La seconde emploie le profil produit par la première.

```powershell
py -3.12 .\run.py train-hedge --backend cuda --arch 86 --hedge-version 3 --source taifex --offline --cache .\cache\taifex --out .\runs\train_v3
py -3.12 .\run.py run --backend cuda --arch 86 --sample all --source taifex --offline --cache .\cache\taifex --hedge-profile .\runs\train_v3\hedge_profile.json --out .\runs\all_cuda
py -3.12 -m tests.verify_results --sample all --run .\runs\all_cuda
```

Sur les sept fenêtres, le contrôle attend 10 499 prix et 3 295 couvertures. Les trois périodes de référence et les deux anciens contrôles étaient connus pendant la conception de V3. Les deux autres mois ont été réservés avant l’évaluation historique de la règle. [Résultat des sept fenêtres](reference/all_months_summary.json) · [Présélection](reference/hedge_preselection_v3.json)

### Rejeu hors ligne sur CPU sous Linux

Sur Linux, utiliser Python 3.12, un compilateur C++17 et CMake ≥ 3.22. Les archives compactes incluses contiennent les champs et les dates lus par le moteur. Cette voie permet de reproduire l’expérience même si la bourse révise ses exports. Pour utiliser sa propre copie des téléchargements sous Linux, les commandes PowerShell précédentes se transposent avec `python3` et des séparateurs `/`.

```bash
python3 -m tests.verify_lock
python3 run.py check --backend cpu
python3 run.py run --backend cpu --sample reserved --source bundled --offline --out runs/reserved_cpu
python3 -m tests.verify_results --sample reserved --run runs/reserved_cpu
python3 -m tests.replay_hedge_v3 --run runs/reserved_cpu --quotes cache/bundled-hedge_reserved
```

## Méthode et sorties

Les identifiants d’échéance et de strike déterminent la séparation entre apprentissage et test. Les strikes de test sont écartés avant l’estimation du forward et la calibration de chaque coupe. Les positions utilisent les marques de clôture des options et du future de même échéance. Le taux annuel de référence est fixé à 2 %. Les marques quotidiennes ne garantissent pas la simultanéité des cotations ni une exécution au milieu de la fourchette. [Spécification du modèle](METHODE.md)

| Fichier créé dans le dossier du calcul | Contenu |
|---|---|
| `sources.json` | Fichiers utilisés, URL et empreintes |
| `panel.tsv`, `predictions.csv` | Cotations, groupes de calibration/test et valorisations |
| `hedge_profile.json`, `hedge_positions.csv` | Coefficients utilisés et positions formées à chaque clôture |
| `hedges.csv`, `hedging_by_day.csv` | Erreurs réalisées sur les positions évaluables et regroupement par date |
| `summary.json` | Effectifs, RMSE par modèle et par période, audit numérique et backend |
