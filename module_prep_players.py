"""
module_prep_players.py — ETL: goalscorers.csv → player_stats.csv
=================================================================
Pipeline i të dhënave për Golden Boot (Hapi 1 nga 2).

  INPUT  : data/goalscorers.csv  (Kaggle — i njëjti ZIP me results.csv)
           data/results.csv      (për tournament info)
  OUTPUT : data/player_stats.csv (feature-ready për module3)

Kolonat e goalscorers.csv:
  date | home_team | away_team | team | scorer | minute | own_goal | penalty

Features që nxirren automatikisht:
  intl_goals      — gola totale ndërkombëtare (jo own goals)
  recent_goals_2y — gola në 2 vitet e fundit (2022+)
  wc_qual_goals   — gola specifikisht në kualifikime WC
  intl_apps_est   — ndeshje të vlerësuara (lower bound × 2.5)
  goals_per_cap   — intl_goals / intl_apps_est

Supplementary (manual, burim publik: Transfermarkt/FIFA):
  age         — mosha aktuale
  club_goals  — gola në sezonin e fundit të klubit
  Deklarohet hapur si "domain knowledge" — nuk ekziston në dataset.

SHËNIM METODOLOGJIK:
  intl_apps_est është vlerë e approximuar. Goalscorers.csv nuk
  përmban presentime — vetëm golat. Metodë: ndeshje kur lojtari
  shënoi × 2.5 (heuristikë bazuar mbi statistikën se sulmuesit
  shënojnë ~gol çdo 2.5 ndeshje mesatarisht).
"""
import os
import sys
import pandas as pd
import numpy as np
from config import WC_TEAMS, DATA_PATH, resolve, OUTPUT_DIR

GOALSCORERS_PATH = 'data/goalscorers.csv'
PLAYER_STATS_PATH = 'data/player_stats.csv'
MIN_GOALS        = 3    # minimum gola për t'u konsideruar kandidat
RECENT_CUTOFF    = '2022-01-01'
APPS_MULTIPLIER  = 2.5  # lower bound → estimated apps

# ── Supplementary: stats që nuk ekzistojnë në asnjë dataset falas ─
# Burimi: Transfermarkt + FIFA (të dhëna publike)
# Vetëm top kandidatët — të tjerët marrin vlera default
SUPPLEMENTARY = {
    'Erling Haaland':    {'age': 25, 'club_goals': 27},
    'Kylian Mbappé':     {'age': 27, 'club_goals': 25},
    'Lautaro Martínez':  {'age': 27, 'club_goals': 20},
    'Harry Kane':        {'age': 32, 'club_goals': 22},
    'Vinicius Jr':       {'age': 24, 'club_goals': 24},
    'Goncalo Ramos':     {'age': 23, 'club_goals': 19},
    'Phil Foden':        {'age': 26, 'club_goals': 22},
    'Julian Alvarez':    {'age': 24, 'club_goals': 21},
    'Memphis Depay':     {'age': 30, 'club_goals': 15},
    'Niclas Fullkrug':   {'age': 32, 'club_goals': 14},
    'Bukayo Saka':       {'age': 23, 'club_goals': 18},
    'Marcus Rashford':   {'age': 28, 'club_goals': 16},
    'Richarlison':       {'age': 27, 'club_goals': 12},
    'Antoine Griezmann': {'age': 33, 'club_goals': 14},
    'Achraf Hakimi':     {'age': 26, 'club_goals':  8},
    'Kaoru Mitoma':      {'age': 27, 'club_goals': 14},
    'Robert Lewandowski':{'age': 36, 'club_goals': 18},
    'Romelu Lukaku':     {'age': 31, 'club_goals': 14},
    'Ivan Toney':        {'age': 29, 'club_goals': 15},
    'Álvaro Morata':     {'age': 32, 'club_goals': 12},
    'Olivier Giroud':    {'age': 38, 'club_goals':  8},
    'Andre Silva':       {'age': 29, 'club_goals': 16},
}


def run():
    """
    Ekzekuton pipeline-in ETL dhe ruan player_stats.csv.
    Kthen DataFrame me statistikat e lojtarëve.
    """
    # ── EXTRACT ───────────────────────────────────────
    if not os.path.exists(GOALSCORERS_PATH):
        print(f"  ❌ '{GOALSCORERS_PATH}' nuk u gjet!")
        print("     Shkarko nga i njëjti ZIP i Kaggle-it:")
        print("     https://www.kaggle.com/datasets/martj42/"
              "international-football-results-from-1872-to-2017")
        print("     ↳ Vendose goalscorers.csv në data/")
        sys.exit(1)

    print(f"  Ngarkimi i {GOALSCORERS_PATH}...")
    gs = pd.read_csv(GOALSCORERS_PATH)
    gs['date'] = pd.to_datetime(gs['date'])
    print(f"  Rreshta raw: {len(gs):,}  |  Kollonat: {list(gs.columns)}")

    # Ngarko results.csv për tournament info (JOIN)
    df_results = pd.read_csv(DATA_PATH, parse_dates=['date'])

    # ── TRANSFORM 1: Pastrimi ─────────────────────────
    # Hiq own goals (nuk janë gola të lojtarit)
    gs_clean = gs[gs['own_goal'] == False].copy()
    print(f"  Pas filtrimit own_goal: {len(gs_clean):,} gola të vlefshme")

    # JOIN me results.csv për të marrë tournament
    gs_clean = gs_clean.merge(
        df_results[['date', 'home_team', 'away_team', 'tournament']],
        on=['date', 'home_team', 'away_team'],
        how='left'
    )

    # ── TRANSFORM 2: Features për çdo lojtarë ─────────
    # Gola totale
    agg = gs_clean.groupby(['scorer', 'team']).agg(
        intl_goals      = ('scorer', 'count'),
        first_goal_year = ('date', lambda x: x.min().year),
        last_goal_year  = ('date', lambda x: x.max().year),
    ).reset_index().rename(columns={'scorer': 'player'})

    # Gola në 2 vitet e fundit (2022+)
    recent = (gs_clean[gs_clean['date'] >= RECENT_CUTOFF]
              .groupby('scorer').size()
              .reset_index(name='recent_goals_2y')
              .rename(columns={'scorer': 'player'}))

    # Gola në kualifikime WC
    wc_qual_mask = (
        gs_clean['tournament'].fillna('').str.contains('qualif', case=False) &
        gs_clean['tournament'].fillna('').str.contains('World Cup', case=False)
    )
    wc_qual = (gs_clean[wc_qual_mask]
               .groupby('scorer').size()
               .reset_index(name='wc_qual_goals')
               .rename(columns={'scorer': 'player'}))

    # Ndeshje ku ka shënuar (lower bound për intl_apps)
    apps_lb = (gs_clean.groupby('scorer')['date'].nunique()
               .reset_index(name='matches_scored')
               .rename(columns={'scorer': 'player'}))

    # ── TRANSFORM 3: Merge i gjithë features ──────────
    df = agg.copy()
    df = df.merge(recent,   on='player', how='left')
    df = df.merge(wc_qual,  on='player', how='left')
    df = df.merge(apps_lb,  on='player', how='left')
    df = df.fillna(0)

    # Llogarit features të derivuara
    df['intl_apps_est'] = (df['matches_scored'] * APPS_MULTIPLIER).round().astype(int).clip(lower=1)
    df['goals_per_cap'] = (df['intl_goals'] / df['intl_apps_est']).round(3)

    # ── TRANSFORM 4: Filtrime ─────────────────────────
    # Vetëm lojtarët aktivë (gol pas 2018)
    df = df[df['last_goal_year'] >= 2018].copy()

    # Vetëm ekipet e WC 2026
    wc_team_variants = set(WC_TEAMS)
    for t in WC_TEAMS:
        wc_team_variants.add(resolve(t))

    df = df[df['team'].isin(wc_team_variants)].copy()

    # Minimum gola për t'u konsideruar
    df = df[df['intl_goals'] >= MIN_GOALS].copy()

    # ── TRANSFORM 5: Shtim supplementary data ─────────
    df['age']        = df['player'].map(
        lambda p: SUPPLEMENTARY.get(p, {}).get('age', 27))    # default 27 = moshë mesatare
    df['club_goals'] = df['player'].map(
        lambda p: SUPPLEMENTARY.get(p, {}).get('club_goals', 11))  # default 11 = mesatare Serie A

    # ── LOAD: Ruaj CSV ────────────────────────────────
    output_cols = [
        'player', 'team', 'age',
        'intl_goals', 'intl_apps_est', 'goals_per_cap',
        'recent_goals_2y', 'wc_qual_goals', 'club_goals'
    ]
    df_out = df[output_cols].sort_values('intl_goals', ascending=False).reset_index(drop=True)
    df_out.to_csv(PLAYER_STATS_PATH, index=False)

    # ── Raportim ──────────────────────────────────────
    print(f"\n  Pipeline ETL u kompletua:")
    print(f"    Input:  {len(gs):,} rreshta goalscorers.csv")
    print(f"    Output: {len(df_out)} lojtarë → {PLAYER_STATS_PATH}")
    print(f"\n  Top 10 kandidatë (sipas golave ndërkombëtare):")
    print(f"  {'Lojtari':<22} {'Ekipi':<18} {'Gola':>5} {'Kual.':>6} {'G/Cap':>6}")
    print(f"  {'-'*60}")
    for _, r in df_out.head(10).iterrows():
        print(f"  {r['player']:<22} {r['team']:<18} "
              f"{int(r['intl_goals']):>5} "
              f"{int(r['wc_qual_goals']):>6} "
              f"{r['goals_per_cap']:>6.3f}")

    return df_out


if __name__ == '__main__':
    run()
