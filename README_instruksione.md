# FIFA World Cup 2026 — Data Mining Analytics System

**Projekti Final i Data Mining — SEEU 2025/2026**

---

## Struktura e projektit

```
world-cup-data-mining/
│
├── data/
│   ├── results.csv              ← shkarko nga Kaggle (kërkohet)
│   ├── goalscorers.csv          ← shkarko nga Kaggle (kërkohet)
│   └── player_stats.csv         ← krijohet automatikisht nga ETL
│
├── outputs/
│   ├── models/
│   │   ├── classifier.pkl
│   │   └── regressor.pkl
│   ├── data_warehouse/
│   │   ├── fact_matches.csv
│   │   ├── dim_teams.csv
│   │   ├── dim_dates.csv
│   │   ├── dim_tournaments.csv
│   │   └── wc_analytics.db      ← SQLite për OLAP queries
│   ├── 01_eda.png
│   ├── 02_elo.png
│   ├── 03_clustering.png
│   ├── 04_classifier.png
│   ├── 05_golden_boot.png
│   ├── 06_monte_carlo.png
│   ├── 07_upsets.png
│   ├── 08_group_predictions.png
│   ├── 09_data_warehouse.png
│   └── 10_association.png
│
├── config.py                    ← grupet zyrtare WC 2026, konstantet
├── elo.py                       ← sistemi ELO
├── main.py                      ← EKZEKUTO KËTË
├── module0_eda.py               ← EDA
├── module1_clustering.py        ← K-Means + PCA
├── module2_classifier.py        ← Match Outcome Classifier
├── module_prep_players.py       ← ETL: goalscorers → player_stats.csv
├── module3_golden_boot.py       ← Golden Boot Prediction
├── module4_monte_carlo.py       ← Monte Carlo Tournament Simulation
├── module5_upsets.py            ← Giant Killer / Upset Detector
├── module6_predictions.py       ← Parashikimet e ndeshjave & Route-t
├── module7_association.py       ← Association Rules (Apriori)
├── module_data_warehouse.py     ← Data Warehouse (Star Schema + OLAP)
│
├── requirements.txt
├── README_instruksione.md
└── WC2026_Prezantimi.pptx
```

---

## Hapi 1 — Shkarko dataset-et (FALAS nga Kaggle)

Shko te: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017

Kliko **Download** → shpakoset ZIP → merr dy skedarë dhe vendosi në `data/`:

| Skedari            | Kërkohet | Përdoret në                             |
| ------------------ | -------- | --------------------------------------- |
| `results.csv`      | ✅ Po    | ELO, Clustering, Classifier, DW, Upsets |
| `goalscorers.csv`  | ✅ Po    | ETL → Golden Boot, Association Rules    |
| `shootouts.csv`    | ❌ Jo    | —                                       |
| `former_names.csv` | ❌ Jo    | —                                       |

---

## Hapi 2 — Instalo bibliotekat

```bash
pip install -r requirements.txt
```

---

## Hapi 3 — Ekzekuto

```bash
python main.py
```

**Koha e pritshme: ~10-12 minuta** (Monte Carlo + Route tracking + Association Rules)

---

## Modulet dhe teknikat DM

| Moduli | Skedari                    | Teknika                              | Output                     |
| ------ | -------------------------- | ------------------------------------ | -------------------------- |
| EDA    | `module0_eda.py`           | Statistika, vizualizim               | `01_eda.png`               |
| ELO    | `elo.py`                   | Rating sistem dinamik                | `02_elo.png`               |
| 1      | `module1_clustering.py`    | K-Means + PCA                        | `03_clustering.png`        |
| 2      | `module2_classifier.py`    | Random Forest / LR / GB              | `04_classifier.png`        |
| ETL    | `module_prep_players.py`   | Data pipeline                        | `player_stats.csv`         |
| 3      | `module3_golden_boot.py`   | RF Regressor + heuristikë            | `05_golden_boot.png`       |
| 4      | `module4_monte_carlo.py`   | Monte Carlo (bracket real FIFA)      | `06_monte_carlo.png`       |
| 5      | `module5_upsets.py`        | Outlier / Anomali                    | `07_upsets.png`            |
| 6      | `module6_predictions.py`   | Klasifikim aplikuar + Route tracking | `08_group_predictions.png` |
| DW     | `module_data_warehouse.py` | Star Schema + ETL + OLAP             | `09_data_warehouse.png`    |
| 7      | `module7_association.py`   | Association Rules — Apriori          | `10_association.png`       |

---

## Konfigurimi i shpejtësisë

Ndrysho `N_SIMULATIONS` në `config.py`:

```python
N_SIMULATIONS = 2_000   # ~3 min  — demo/prezantim
N_SIMULATIONS = 5_000   # ~7 min  — raport
N_SIMULATIONS = 10_000  # ~15 min — eksperiment final
```

---

## Rezultatet kryesore

Pas ekzekutimit do të shikosh:

- **ELO top 3:** Argentina (2057), Spain (2049), France (1996)
- **Monte Carlo:** Spain ~16%, Argentina ~15%, France ~11%
- **Golden Boot:** Messi (Argentina), Morata (Spain), Mbappé (France)
- **Grup me risk upset:** C — Brazil, Morocco, Haiti, Scotland (17.3% upset rate historike)
- **72 parashikime** ndeshjesh grupore me probabilitete Win/Draw/Loss
- **Route statistikor** i top 5 ekipeve nëpër bracket
- **Data Warehouse:** 49,400 ndeshje, Star Schema, SQLite + OLAP queries
- **110 Association Rules:** Lift max 3.4 (ELO_high + favorite → home_win)

---

## Pyetje të shpeshta gjatë prezantimit

**"Pse ELO dhe jo FIFA ranking?"**
ELO merr parasysh forcën e kundërshtarit — fitore ndaj Brazilit jep shumë më tepër pikë se ndaj Maltës. Llogaritet dinamikisht nga 1872 deri sot.

**"Pse 61.3% accuracy për klasifikuesin?"**
Futbolli është i paparashikueshëm — state-of-art në industri është ~70%. 61% pa data shtesë (forma live, lëndimet, statistika taktike) është rezultat i respektueshëm.

**"Pse Messi i pari në Golden Boot me 37 vjeç?"**
Argjentina ka ~15% shans ta fitojë turneun → Messi luan ~6-7 ndeshje mesatarisht. Modeli kombinon gola historike × advancement factor nga Monte Carlo × formë klubi.

**"Data leakage në ELO?"**
E pranojmë hapur — ELO aktuale (2026) vlerëson ndeshje historike. Fix i plotë kërkon snapshot ELO pas çdo ndeshjeje (kompleksitet O(n²)). Deklarohet si kufizim metodologjik në kod.

**"Çfarë tregojnë Association Rules?"**
Rregulla si ELO_high + favorite → home_win me Lift=3.4 tregojnë se ekipet me ELO të lartë dhe diferencë të madhe ELO fitojnë shtëpi 3.4× më shumë se rastësia. Konfidenca 88% për disa rregulla.

**"Çfarë është Star Schema?"**
Modeli i Data Warehouse me 1 Fact Table (fact_matches) dhe 3 Dimension Tables (dim_teams, dim_dates, dim_tournaments). Mundëson OLAP queries si drill-down sipas dekadës dhe slice vetëm për World Cup.

---

_Projekti Final i Data Mining — SEEU Computer Science Department — 2025/2026_
