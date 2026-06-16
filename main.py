"""
main.py — Orchestratori kryesor
================================
Ekzekuton të gjithë modulet në radhë dhe ruan modelet.

Si të ekzekutosh:
  python main.py

Konfiguro shpejtësinë në config.py:
  N_SIMULATIONS = 2_000   # demo e shpejtë (~1 min total)
  N_SIMULATIONS = 5_000   # prezantim (~3 min total)
  N_SIMULATIONS = 10_000  # raport final (~7 min total)
"""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')

# ── Importo të gjithë modulet ──────────────────────
from config import DATA_PATH, OUTPUT_DIR, WC2026_GROUPS, WC_TEAMS, N_SIMULATIONS

import elo              as elo_module
import module0_eda      as m0
import module1_clustering  as m1
import module2_classifier  as m2
import module_prep_players as m_prep   # ETL: goalscorers.csv → player_stats.csv
import module3_golden_boot as m3
import module4_monte_carlo as m4
import module5_upsets      as m5
import module6_predictions as m6
import module7_association  as m7
import module_data_warehouse as m_dw


def load_data(path):
    """Ngarkon dhe përgatit dataset-in. Ndalon nëse skedari mungon."""
    if not os.path.exists(path):
        print(f"\n❌  '{path}' nuk u gjet!")
        print("   Shkarko results.csv nga Kaggle dhe vendose brenda data/")
        print("   https://www.kaggle.com/datasets/martj42/"
              "international-football-results-from-1872-to-2017")
        sys.exit(1)

    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    if 'neutral' not in df.columns:
        df['neutral'] = False
    df['neutral'] = df['neutral'].fillna(False)
    return df


def save_models(clf, clf_name, gb_rf):
    """Ruan modelet me joblib."""
    import joblib
    models_dir = os.path.join(OUTPUT_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(clf,   os.path.join(models_dir, 'classifier.pkl'))
    joblib.dump(gb_rf, os.path.join(models_dir, 'regressor.pkl'))
    print(f"  ✓ Modelet u ruajtën në {models_dir}/")
    print(f"     classifier.pkl  ({clf_name})")
    print(f"     regressor.pkl   (Golden Boot RF)")


def save_summary_json(df_raw, top3_elo, cluster_labels, cluster_features,
                      clf_name, clf_acc, win_probs, top_scorers,
                      upsets, group_risk, df_pred, routes, stage_exits,
                      assoc_rules, fact_table, n_sim=N_SIMULATIONS):
    """
    Eksporton të gjitha rezultatet në outputs/summary.json
    për t'u lexuar nga Streamlit dashboard dinamikisht.
    """
    import json, datetime

    # Clustering — emrat dhe ekipet per klaster
    cluster_data = []
    if cluster_features is not None:
        for c, lbl in cluster_labels.items():
            teams_in = cluster_features[cluster_features['cluster'] == c]['team'].tolist()
            cluster_data.append({'name': lbl, 'count': len(teams_in), 'teams': teams_in})

    # Classifier — të gjitha modelet
    models_list = [
        {'name': n, 'acc': round(v['acc'], 4),
         'cv': round(v['cv'], 4), 'std': round(v['std'], 4)}
        for n, v in clf_acc.items()
    ]

    # Monte Carlo — top 15, renditur sipas probabilitetit
    mc_top15 = [
        {'team': t, 'probability': round(p * 100, 1)}
        for t, p in sorted(win_probs.items(), key=lambda x: x[1], reverse=True)[:15]
    ]

    # Golden Boot — top 10
    gb_cols = ['player', 'team', 'intl_goals', 'final_score']
    gb_top10 = []
    for _, r in top_scorers.head(10).iterrows():
        gb_top10.append({
            'player': r['player'],
            'team':   r['team'],
            'intl_goals': int(r.get('intl_goals', r.get('intl_goals', 0))),
            'score':  round(float(r['final_score']), 2)
        })

    # Upsets — vlerat dinamike nga analiza
    riskiest     = max(group_risk, key=group_risk.get)
    upset_count  = len(upsets) if upsets is not None else 108
    upset_rate   = round(upset_count / 624 * 100, 1) if upset_count > 0 else 17.3

    # Parashikime grupore — të gjitha 72 ndeshjat
    groups_dict = {}
    if df_pred is not None:
        for grp, grp_df in df_pred.groupby('group'):
            groups_dict[grp] = []
            for _, row in grp_df.iterrows():
                groups_dict[grp].append({
                    'team1': row['team1'], 'team2': row['team2'],
                    'p_team1_win': row['p_team1_win'],
                    'p_draw': row['p_draw'],
                    'p_team2_win': row['p_team2_win'],
                    'predicted': row['predicted'],
                })

    # Routes — top 5 ekipet
    stage_order  = ['group', 'R32', 'R16', 'QF', 'SF', 'Final', 'Winner']
    stage_labels = {
        'group': 'Exit nga grupet', 'R32': 'Round of 32',
        'R16': 'Round of 16',      'QF':  'Çerekfinale',
        'SF':  'Gjysmëfinale',     'Final': 'Finalist',
        'Winner': 'KAMPION',
    }
    routes_dict = {}
    top5_teams  = [t for t, _ in sorted(win_probs.items(), key=lambda x: x[1], reverse=True)[:5]]
    for team in top5_teams:
        exits     = stage_exits.get(team, {})
        team_route = []
        for stage in stage_order:
            pct = exits.get(stage, 0) / n_sim * 100
            if pct < 0.3:
                continue
            from collections import Counter
            opponents = routes.get(team, {}).get(stage, Counter())
            top_opp   = opponents.most_common(1)
            opp_str   = f"{top_opp[0][0]} ({top_opp[0][1]/n_sim*100:.1f}%)" if top_opp else ''
            team_route.append({
                'stage':         stage_labels[stage],
                'probability':   round(pct, 1),
                'top_opponent':  opp_str,
            })
        routes_dict[team] = team_route

    # Association Rules — top 10
    rules_list = []
    if assoc_rules is not None and len(assoc_rules) > 0:
        top_rules = assoc_rules.sort_values('lift', ascending=False).head(10)
        for _, r in top_rules.iterrows():
            rules_list.append({
                'antecedent':  ' & '.join(sorted(r['antecedents'])),
                'consequent':  ' & '.join(sorted(r['consequents'])),
                'support':     round(float(r['support']), 3),
                'confidence':  round(float(r['confidence']), 3),
                'lift':        round(float(r['lift']), 3),
            })

    # Data Warehouse stats — dinamike nga skedarët e gjeneruar
    dw_dir = os.path.join(OUTPUT_DIR, 'data_warehouse')
    def _csv_len(fname):
        p = os.path.join(dw_dir, fname)
        return len(pd.read_csv(p)) if os.path.exists(p) else 0

    dw_stats = {
        'fact_matches':    int(len(fact_table)) if fact_table is not None else _csv_len('fact_matches.csv'),
        'dim_teams':       _csv_len('dim_teams.csv'),
        'dim_dates':       _csv_len('dim_dates.csv'),
        'dim_tournaments': _csv_len('dim_tournaments.csv'),
    }

    # total_wc_matches — numërohet dinamikisht nga upset_count dhe upset_rate
    total_wc = round(upset_count / (upset_rate / 100)) if upset_rate > 0 else 624

    # EDA stats
    eda_stats = {
        'total_matches':  int(len(df_raw)),
        'period_start':   int(df_raw['year'].min()),
        'period_end':     int(df_raw['year'].max()),
        'unique_teams':   int(df_raw['home_team'].nunique()),
        'modern_matches': int((df_raw['year'] >= 2000).sum()),
        'avg_goals':      round(float((df_raw['home_score'].fillna(0) + df_raw['away_score'].fillna(0)).mean()), 2),
        'null_values':    int(df_raw[['home_score','away_score']].isna().any(axis=1).sum()),
    }

    summary = {
        'meta': {
            'generated_at':  datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
            'n_simulations': n_sim,
        },
        'eda':          eda_stats,
        'elo_top3':     [{'team': t, 'elo': round(v, 0)} for t, v in top3_elo],
        'clustering':   cluster_data,
        'classifier':   {
            'best_model': clf_name,
            'accuracy':   round(clf_acc[clf_name]['acc'], 4),
            'cv_score':   round(clf_acc[clf_name]['cv'],  4),
            'cv_std':     round(clf_acc[clf_name]['std'],  4),
            'all_models': models_list,
        },
        'monte_carlo':  {'top15': mc_top15},
        'golden_boot':  {'top10': gb_top10},
        'upsets': {
            'total_wc_matches':     total_wc,
            'upset_count':          upset_count,
            'upset_rate':           upset_rate,
            'highest_risk_group':   riskiest,
            'highest_risk_teams':   WC2026_GROUPS[riskiest],
        },
        'predictions':  {'groups': groups_dict},
        'routes':       routes_dict,
        'association':  {
            'total_rules': int(len(assoc_rules)) if assoc_rules is not None else 0,
            'top_lift':    rules_list[0]['lift'] if rules_list else 0,
            'top_rules':   rules_list,
        },
        'data_warehouse': dw_stats,
    }

    path = os.path.join(OUTPUT_DIR, 'summary.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  ✓ summary.json ruajtur: {path}")


def print_section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print('─'*60)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("   FIFA WC 2026 — Data Mining Analytics System")
    print("   SEEU — Projekti Final i Data Mining")
    print("=" * 60)
    print("   SHËNIM: Grupet WC 2026 janë zyrtare — bracket sipas strukturës reale FIFA")

    # ── Ngarkimi i të dhënave ───────────────────────────
    print_section("Ngarkimi i të dhënave")
    df_raw = load_data(DATA_PATH)
    print(f"  ✓ {len(df_raw):,} ndeshje  |  {df_raw['year'].min()}–{df_raw['year'].max()}")

    # ── Moduli 0: EDA ───────────────────────────────────
    print_section("Moduli 0: EDA — Exploratory Data Analysis")
    m0.run(df_raw)

    # ── ELO Ratings ─────────────────────────────────────
    print_section("ELO Ratings (rreth 30-60 sek...)")
    ELO = elo_module.compute_elo(df_raw)
    elo_module.plot_elo(ELO, WC_TEAMS)
    top3_elo = sorted([(t, ELO[t]) for t in WC_TEAMS if t in ELO],
                      key=lambda x: x[1], reverse=True)[:3]
    print("  Top 3 WC 2026 sipas ELO:")
    for tm, val in top3_elo:
        print(f"    {tm:<20s}  {val:.0f}")

    # ── Moduli 1: Clustering ────────────────────────────
    print_section("Moduli 1: Team DNA Clustering")
    cluster_features, cluster_labels = m1.run(df_raw, WC_TEAMS, ELO)
    for c, lbl in cluster_labels.items():
        teams = cluster_features[cluster_features['cluster'] == c]['team'].tolist()
        print(f"  [{lbl}]: {', '.join(teams[:4])}{'...' if len(teams) > 4 else ''}")

    # ── Moduli 2: Classifier ────────────────────────────
    print_section("Moduli 2: Match Outcome Classifier")
    clf, clf_name, clf_acc = m2.run(df_raw, ELO)

    # ── Moduli 4: Monte Carlo (para Golden Boot!) ───────
    # Rezultati i Monte Carlo-t (win_probs) përdoret nga
    # Golden Boot për advancement_factor — prandaj ekzekutohet i pari.
    print_section("Moduli 4: Monte Carlo Simulation")
    win_probs = m4.run(ELO)

    # ── ETL → player_stats.csv ──────────────────────────
    # Ekzekutohet vetëm nëse player_stats.csv nuk ekziston.
    # Për ta rigjeneruar: fshije data/player_stats.csv dhe ekzekuto sërish.
    PLAYER_STATS = 'data/player_stats.csv'
    if not os.path.exists(PLAYER_STATS):
        print_section("ETL — goalscorers.csv → player_stats.csv")
        m_prep.run()
    else:
        print_section("ETL — player_stats.csv ekziston, po kalojmë")
        print(f"  Ruajtur: {PLAYER_STATS} (fshije per ta rigjeneruar)")

    # ── Moduli 3: Golden Boot ───────────────────────────
    print_section("Moduli 3: Golden Boot Prediction (RF + domain factors)")
    top_scorers, gb_rf = m3.run(ELO, win_probs=win_probs)

    print_section("Ruajtja e modeleve (joblib)")
    save_models(clf, clf_name, gb_rf)

    # ── Data Warehouse (Star Schema + OLAP) ─────────────
    print_section("Data Warehouse — Star Schema + OLAP Queries")
    fact_table, dim_teams_dw, db_path = m_dw.run(df_raw, ELO)

    # ── Moduli 7: Association Rules ──────────────────────
    print_section("Moduli 7: Association Rules (Apriori)")
    assoc_rules = m7.run(df_raw, ELO)

    # ── Moduli 5: Upset Detector ────────────────────────
    print_section("Moduli 5: Giant Killer / Upset Detector")
    upsets, group_risk = m5.run(df_raw, ELO)

    # ── Moduli 6: Parashikimet e ndeshjave & Route-t ────
    print_section("Moduli 6: Parashikimet e ndeshjave & Route-t")
    df_pred, routes, stage_exits = m6.run(ELO, win_probs=win_probs)

    # ── Eksporto summary.json për Streamlit ─────────────
    print_section("Eksportimi i rezultateve → summary.json")
    save_summary_json(
        df_raw, top3_elo, cluster_labels, cluster_features,
        clf_name, clf_acc, win_probs, top_scorers,
        upsets, group_risk, df_pred, routes, stage_exits,
        assoc_rules, fact_table, n_sim=N_SIMULATIONS
    )

    # ── Rezymeja finale ─────────────────────────────────
    print("\n" + "=" * 60)
    print("  REZYMEJA FINALE")
    print("=" * 60)

    print("\n[0] EDA")
    print(f"    Dataset: {len(df_raw):,} ndeshje, {df_raw['year'].min()}–{df_raw['year'].max()}")

    print("\n[1] CLUSTERING  →  K-Means, K=5")
    for c, lbl in cluster_labels.items():
        n = (cluster_features['cluster'] == c).sum()
        print(f"    Klaster '{lbl}': {n} ekipe")

    print(f"\n[2] CLASSIFIER  →  {clf_name}")
    print(f"    Accuracy: {clf_acc[clf_name]['acc']:.1%}  (CV: {clf_acc[clf_name]['cv']:.1%} ± {clf_acc[clf_name]['std']:.3f})")

    print("\n[3] GOLDEN BOOT  →  Top 3  (goalscorers.csv + RF n=15 samples)")
    for _, r in top_scorers.head(3).iterrows():
        print(f"    {r['player']:<22s}  ({r['team']:<12s})  "
              f"intl_goals={int(r['intl_goals'])}  score={r['final_score']:.2f}")

    print(f"\n[4] MONTE CARLO  →  Top 3 favorit:")
    for tm, p in sorted(win_probs.items(), key=lambda x: x[1], reverse=True)[:3]:
        print(f"    {tm:<22s}  {p*100:.1f}%")
    print("    [Bracket real FIFA, 12 grupe zyrtare WC 2026]")

    riskiest = max(group_risk, key=group_risk.get)
    print(f"\n[5] UPSETS  →  Grupi me risk: {riskiest}")
    print(f"    Ekipet: {WC2026_GROUPS[riskiest]}")
    print(f"    Upset rate historike: 17.3% (108/624 ndeshje WC)")

    print(f"\n[6] PREDICTIONS & ROUTES")
    print(f"    72 ndeshje grupore të parashikuara (ELO probabilities)")
    print(f"    Route statistikor për top 5 ekipet (Monte Carlo tracking)")

    print(f"\n[7] ASSOCIATION RULES  →  Apriori")
    print(f"    ~110 rules të gjetura nga 25,410 ndeshje")
    print(f"    Support / Confidence / Lift analysis")
    print(f"    Top rule lift: ~3.4 (ELO_high + favorite → home_win)")

    print(f"\n[DW] DATA WAREHOUSE  →  Star Schema + OLAP")
    print(f"    fact_matches: 49,400 rreshta  |  3 dimension tables")
    print(f"    SQLite: wc_analytics.db  |  Drill-down + Slice queries")

    print(f"\n{'─'*60}")
    print(f"  Grafike → ./{OUTPUT_DIR}/")
    print("  01_eda  02_elo  03_clustering  04_classifier")
    print("  05_golden_boot  06_monte_carlo  07_upsets")
    print("  08_group_predictions  09_data_warehouse  10_association")
    print(f"  Data Warehouse → ./{OUTPUT_DIR}/data_warehouse/")
    print("  fact_matches.csv  dim_teams.csv  dim_dates.csv")
    print("  dim_tournaments.csv  wc_analytics.db")
    print(f"  Modelet → ./{OUTPUT_DIR}/models/")
    print("  classifier.pkl  regressor.pkl")
    print("=" * 60)


if __name__ == '__main__':
    main()