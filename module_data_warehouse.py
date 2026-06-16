"""
module_data_warehouse.py — Data Warehouse (Star Schema)
========================================================
Transformon results.csv ne nje Data Warehouse me strukture
Star Schema:

        dim_dates
            |
dim_teams --+-- fact_matches --+-- dim_tournaments
            |

Fact Table:
  fact_matches — nje rresht per cdo ndeshje nderkombetare

Dimension Tables:
  dim_teams       — informacion per cdo ekip (ELO, confederation)
  dim_dates       — hierarkia kohore (date, muaj, vit, dekade)
  dim_tournaments — klasifikimi i turneut (WC, Continental, Friendly...)

Output:
  outputs/data_warehouse/fact_matches.csv
  outputs/data_warehouse/dim_teams.csv
  outputs/data_warehouse/dim_dates.csv
  outputs/data_warehouse/dim_tournaments.csv
  outputs/data_warehouse/wc_analytics.db   (SQLite per query OLAP)
  outputs/09_data_warehouse.png

Konceptet e Data Warehousing te demonstruara:
  - ETL (Extract-Transform-Load)
  - Star Schema (1 fact + 3 dimensions)
  - Surrogate Keys
  - Slowly Changing Dimensions (ELO si SCD Type 1)
  - OLAP queries (slice/dice/drill-down)
"""
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import C, OUTPUT_DIR

DW_DIR = os.path.join(OUTPUT_DIR, 'data_warehouse')


# ── EXTRACT ───────────────────────────────────────────
def extract(df_raw):
    """Pastron dhe pergatit te dhenat per transformim."""
    df = df_raw.copy()
    df['date']        = pd.to_datetime(df['date'])
    df['home_score']  = pd.to_numeric(df['home_score'], errors='coerce')
    df['away_score']  = pd.to_numeric(df['away_score'], errors='coerce')
    df = df.dropna(subset=['home_score', 'away_score']).reset_index(drop=True)
    df['neutral']     = df['neutral'].fillna(False).astype(bool)
    print(f"  Extract: {len(df_raw):,} → {len(df):,} rreshta (hequr {len(df_raw)-len(df)} null scores)")
    return df


# ── TRANSFORM ─────────────────────────────────────────
def build_dim_dates(df):
    """Dimensioni kohor me hierarki date → muaj → vit → dekade."""
    dates = df[['date']].drop_duplicates().copy()
    dates['date_id']  = range(1, len(dates) + 1)
    dates['year']     = dates['date'].dt.year
    dates['month']    = dates['date'].dt.month
    dates['quarter']  = dates['date'].dt.quarter
    dates['decade']   = (dates['year'] // 10) * 10
    dates['is_wc_year'] = dates['year'].isin(
        [1930,1934,1938,1950,1954,1958,1962,1966,1970,1974,
         1978,1982,1986,1990,1994,1998,2002,2006,2010,2014,2018,2022,2026]
    )
    return dates.set_index('date').to_dict(orient='index'), dates


def build_dim_teams(df, elo_dict=None):
    """Dimensioni i ekipeve me ELO dhe confederation (SCD Type 1)."""
    all_teams = pd.concat([
        df['home_team'].rename('team'),
        df['away_team'].rename('team')
    ]).drop_duplicates().reset_index(drop=True)

    teams_df = pd.DataFrame({'team_name': all_teams})
    teams_df['team_id'] = range(1, len(teams_df) + 1)

    # ELO si Slowly Changing Dimension Type 1 (vlera aktuale)
    if elo_dict:
        teams_df['elo_current'] = teams_df['team_name'].map(
            lambda t: round(elo_dict.get(t, 1500), 1)
        )
    else:
        teams_df['elo_current'] = 1500.0

    # Confederation (approximate from history)
    uefa   = {'France','Germany','Spain','England','Italy','Netherlands','Portugal',
               'Belgium','Croatia','Switzerland','Austria','Sweden','Norway','Denmark',
               'Poland','Czech Republic','Romania','Ukraine','Scotland','Ireland',
               'Greece','Hungary','Serbia','Bosnia-Herzegovina','Slovakia','Turkey'}
    conmebol = {'Brazil','Argentina','Colombia','Uruguay','Chile','Ecuador',
                 'Paraguay','Venezuela','Peru','Bolivia'}
    concacaf = {'United States','Mexico','Canada','Costa Rica','Honduras',
                 'Jamaica','Panama','El Salvador','Trinidad and Tobago'}
    afc      = {'Japan','South Korea','Iran','Australia','Saudi Arabia',
                 'Qatar','Iraq','Jordan','Uzbekistan','China'}
    caf      = {'Morocco','Senegal','Egypt','Nigeria','Ghana','Cameroon',
                 'Ivory Coast','Algeria','Tunisia','South Africa','DR Congo'}

    def get_conf(t):
        if t in uefa:     return 'UEFA'
        if t in conmebol: return 'CONMEBOL'
        if t in concacaf: return 'CONCACAF'
        if t in afc:      return 'AFC'
        if t in caf:      return 'CAF'
        return 'Other'

    teams_df['confederation'] = teams_df['team_name'].apply(get_conf)

    return teams_df.set_index('team_name').to_dict(orient='index'), teams_df


def build_dim_tournaments(df):
    """Dimensioni i turneut me klasifikim hierarkik."""
    tournaments = df['tournament'].fillna('Unknown').drop_duplicates().reset_index(drop=True)
    t_df = pd.DataFrame({'tournament_name': tournaments})
    t_df['tournament_id'] = range(1, len(t_df) + 1)

    def classify(t):
        tl = t.lower()
        if 'fifa world cup' in tl and 'qualif' not in tl: return 'World Cup'
        if 'qualif' in tl and 'world cup' in tl:          return 'WC Qualification'
        if 'friendly' in tl:                              return 'Friendly'
        if any(x in tl for x in ['euro','copa','afcon','asian','gold cup','nations']): return 'Continental'
        return 'Other'

    t_df['tournament_type']   = t_df['tournament_name'].apply(classify)
    t_df['is_world_cup']      = t_df['tournament_type'] == 'World Cup'
    t_df['is_qualification']  = t_df['tournament_type'] == 'WC Qualification'

    return t_df.set_index('tournament_name').to_dict(orient='index'), t_df


def build_fact_matches(df, date_map, team_map, tourn_map):
    """Fact table me surrogate keys dhe metrika te llogaritura."""
    records = []
    for _, row in df.iterrows():
        hs = float(row['home_score'])
        as_ = float(row['away_score'])

        result = 'H' if hs > as_ else ('A' if as_ > hs else 'D')

        records.append({
            'match_id':         len(records) + 1,
            'date_id':          date_map.get(row['date'], {}).get('date_id', -1),
            'home_team_id':     team_map.get(row['home_team'], {}).get('team_id', -1),
            'away_team_id':     team_map.get(row['away_team'], {}).get('team_id', -1),
            'tournament_id':    tourn_map.get(str(row.get('tournament','')), {}).get('tournament_id', -1),
            'home_score':       int(hs),
            'away_score':       int(as_),
            'total_goals':      int(hs + as_),
            'goal_diff':        int(hs - as_),
            'result':           result,
            'is_neutral':       bool(row.get('neutral', False)),
        })
    return pd.DataFrame(records)


# ── LOAD ──────────────────────────────────────────────
def load_to_sqlite(fact, dim_dates, dim_teams, dim_tournaments):
    """Ngarkon te gjitha tabelat ne SQLite — per OLAP queries."""
    db_path = os.path.join(DW_DIR, 'wc_analytics.db')
    conn    = sqlite3.connect(db_path)

    fact.to_sql('fact_matches',      conn, if_exists='replace', index=False)
    dim_dates.to_sql('dim_dates',    conn, if_exists='replace', index=False)
    dim_teams.to_sql('dim_teams',    conn, if_exists='replace', index=False)
    dim_tournaments.to_sql('dim_tournaments', conn, if_exists='replace', index=False)

    conn.close()
    return db_path


def run_olap_queries(db_path):
    """
    OLAP queries mbi Data Warehouse:
    - Drill-down: gola per vit → per dekade
    - Slice: vetem ndeshjat WC
    - Dice: ekipet e forta ne WC (win rate)
    """
    conn = sqlite3.connect(db_path)

    # Query 1: Gola mesatare per dekade (Drill-down)
    q1 = """
    SELECT d.decade,
           COUNT(*)              AS matches,
           ROUND(AVG(f.total_goals), 2) AS avg_goals,
           ROUND(AVG(CASE WHEN f.result='H' THEN 1.0 ELSE 0 END)*100, 1) AS home_win_pct
    FROM fact_matches f
    JOIN dim_dates d ON f.date_id = d.date_id
    GROUP BY d.decade
    ORDER BY d.decade
    """
    df_decade = pd.read_sql(q1, conn)

    # Query 2: Win rate per confederation ne WC (Slice + Dice)
    q2 = """
    SELECT t.confederation,
           COUNT(*)                                                     AS wc_matches,
           ROUND(SUM(CASE WHEN f.result='H' THEN 1.0 ELSE 0 END)
                 / COUNT(*) * 100, 1)                                  AS home_win_pct,
           ROUND(AVG(f.total_goals), 2)                                AS avg_goals
    FROM fact_matches f
    JOIN dim_teams t       ON f.home_team_id = t.team_id
    JOIN dim_tournaments tr ON f.tournament_id = tr.tournament_id
    WHERE tr.is_world_cup = 1
    GROUP BY t.confederation
    ORDER BY wc_matches DESC
    """
    df_conf = pd.read_sql(q2, conn)

    conn.close()
    return df_decade, df_conf


# ── VIZUALIZIM ────────────────────────────────────────
def plot_dw(df_decade, df_conf):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Data Warehouse — OLAP Queries mbi Star Schema',
                 fontsize=13, fontweight='bold')

    # Drill-down: gola per dekade
    axes[0].bar(df_decade['decade'].astype(str), df_decade['avg_goals'],
                color=C[0], alpha=0.85, edgecolor='white')
    axes[0].set_title('Gola mesatare/ndeshje sipas dekadës\n(Drill-down: Year → Decade)',
                      fontweight='bold')
    axes[0].set_xlabel('Dekada'); axes[0].set_ylabel('Gola mesatare')
    for i, row in df_decade.iterrows():
        axes[0].text(i, row['avg_goals'] + 0.03, f"{row['avg_goals']:.2f}",
                     ha='center', fontsize=8)

    # Slice: confederation ne WC
    confs = df_conf[df_conf['wc_matches'] > 10]
    axes[1].barh(confs['confederation'], confs['home_win_pct'],
                 color=C[1], alpha=0.85, edgecolor='white')
    axes[1].set_title('Win rate (%) per Confederation ne WC\n(Slice: vetem World Cup matches)',
                      fontweight='bold')
    axes[1].set_xlabel('% Home Win')
    for i, row in confs.reset_index().iterrows():
        axes[1].text(row['home_win_pct'] + 0.3, i,
                     f"{row['home_win_pct']}% ({row['wc_matches']} matches)",
                     va='center', fontsize=8.5)

    plt.tight_layout()
    os.makedirs(DW_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '09_data_warehouse.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ruajtur: {path}")


# ── MAIN ──────────────────────────────────────────────
def run(df_raw, elo_dict=None):
    """
    ETL i plote: Extract → Transform → Load → OLAP Query → Visualize
    """
    os.makedirs(DW_DIR, exist_ok=True)

    print("  [E] Extract...")
    df = extract(df_raw)

    print("  [T] Transform — Star Schema...")
    date_map,  dim_dates    = build_dim_dates(df)
    team_map,  dim_teams    = build_dim_teams(df, elo_dict)
    tourn_map, dim_tourn    = build_dim_tournaments(df)
    fact                    = build_fact_matches(df, date_map, team_map, tourn_map)

    print(f"      fact_matches:      {len(fact):>7,} rreshta")
    print(f"      dim_teams:         {len(dim_teams):>7,} rreshta")
    print(f"      dim_dates:         {len(dim_dates):>7,} rreshta")
    print(f"      dim_tournaments:   {len(dim_tourn):>7,} rreshta")

    print("  [L] Load — CSV + SQLite...")
    fact.to_csv(os.path.join(DW_DIR, 'fact_matches.csv'),      index=False)
    dim_teams.reset_index().to_csv(os.path.join(DW_DIR, 'dim_teams.csv'),  index=False)
    dim_dates.reset_index().to_csv(os.path.join(DW_DIR, 'dim_dates.csv'),  index=False)
    dim_tourn.reset_index().to_csv(os.path.join(DW_DIR, 'dim_tournaments.csv'), index=False)
    db_path = load_to_sqlite(fact, dim_dates.reset_index(),
                              dim_teams.reset_index(), dim_tourn.reset_index())
    print(f"      SQLite: {db_path}")

    print("  [Q] OLAP Queries...")
    df_decade, df_conf = run_olap_queries(db_path)
    print(f"      Drill-down (dekada): {len(df_decade)} rreshta")
    print(f"      Slice WC conf:       {len(df_conf)} rreshta")

    plot_dw(df_decade, df_conf)

    print(f"  Star Schema ruajtur ne: {DW_DIR}/")
    return fact, dim_teams, db_path
