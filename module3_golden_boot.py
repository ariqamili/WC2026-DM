"""
module3_golden_boot.py — Golden Boot Prediction (RF Regressor)
==============================================================
Parashikon golashënuesin e WC 2026.

PIPELINE:
  data/goalscorers.csv
       ↓  module_prep_players.py (ETL)
  data/player_stats.csv
       ↓  module3_golden_boot.py (Modeling)
  outputs/05_golden_boot.png

INPUT:
  data/player_stats.csv  — gjenerohet nga module_prep_players.py
  config.GB_HISTORY      — 15 golden boots historike (hardcoded, n=15)

MODEL:
  Random Forest Regressor (komponente mbështetëse, n=15 samples)
  + faktorë domenorë: age_peak, form_factor, team_strength

KUFIZIME TË DEKLARUARA:
  1. GB_HISTORY n=15 → RF është mbështetës, jo primar.
     "RF is used as a supporting component alongside domain-driven
      factors due to the extremely limited training dataset (n=15)."
  2. intl_apps_est është approximacion (shih module_prep_players.py).
  3. club_goals është supplementary domain knowledge (Transfermarkt).
"""
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from config import C, GB_HISTORY, OUTPUT_DIR, resolve

PLAYER_STATS_PATH = 'data/player_stats.csv'


def load_candidates():
    """
    Lexon player_stats.csv të gjeneruar nga module_prep_players.
    Nëse skedari mungon → error me udhëzim të qartë.
    """
    if not os.path.exists(PLAYER_STATS_PATH):
        print(f"\n  ❌ '{PLAYER_STATS_PATH}' nuk ekziston!")
        print("     Ekzekuto fillimisht module_prep_players.py:")
        print("     python module_prep_players.py")
        print("     ose sigurohu që main.py e thërret para module3.")
        sys.exit(1)

    df = pd.read_csv(PLAYER_STATS_PATH)
    print(f"  Lexuar {PLAYER_STATS_PATH}: {len(df)} lojtarë")

    # Kontrollo kolonat e nevojshme
    needed = ['player', 'team', 'age', 'intl_goals',
              'goals_per_cap', 'wc_qual_goals', 'club_goals']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"  ❌ Kolona që mungojnë: {missing}")
        sys.exit(1)

    return df


def run(elo_dict, win_probs=None):
    """
    1. Ngarkon player_stats.csv (output i ETL)
    2. Feature engineering + RF prediction
    3. Advancement factor nga Monte Carlo win_probs (opsional)
    4. Ruan 05_golden_boot.png
    Kthen (top10_df, rf_model)

    win_probs: dict {team: probability} nga module4_monte_carlo.run()
      Nëse jepet, llogarit advancement_factor — ekipet me shans
      të lartë kualifikimi japin shumë ndeshje → shumë mundësi goli.
    """
    df = load_candidates()

    # ── Feature engineering ───────────────────────────
    # goals_per_cap mund të jetë 0 nëse intl_apps_est = intl_goals (min clip)
    df['goals_per_cap'] = df['goals_per_cap'].clip(lower=0.05)

    # ELO ekipit
    df['team_elo'] = df['team'].map(
        lambda t: elo_dict.get(resolve(t), elo_dict.get(t, 1500))
    )

    # Faktori i moshës — kurbe granulare (jo dy nivele të sheshta)
    # Müller 36 → 0.62,  Kane 32 → 0.95,  Haaland 25 → 1.15
    def age_factor(a):
        if   24 <= a <= 27: return 1.15   # piku absolut
        elif 28 <= a <= 29: return 1.08   # pak pas pikut
        elif 22 <= a <= 23: return 1.05   # po zhvillohet
        elif 30 <= a <= 32: return 0.95   # akoma kompetitiv
        elif 33 <= a <= 35: return 0.80   # zbraztja e moshës
        else:               return 0.62   # 36+ — rënie e madhe
    df['age_factor'] = df['age'].apply(age_factor)

    # Faktori recency — a po shënon lojtari TANI? (2022-2024)
    # 0 gola = 0.70,  5 gola = 0.90,  10+ gola = 1.10
    df['recency_factor'] = (
        df['recent_goals_2y'].clip(upper=10) / 10 * 0.4 + 0.70
    ).clip(0.70, 1.10)

    # Forma e klubit
    df['form_factor'] = (df['club_goals'] / 20).clip(0.75, 1.35)

    # Forca ekipit
    df['team_strength'] = ((df['team_elo'] - 1300) / 300).clip(0.3, 1.5)

    # Faktori i avancimit — sa ndeshje pritet të luajë ekipi?
    # Vjen nga win_probs të Monte Carlo: ekipe me shans të lartë
    # avancojnë më thellë → lojtarët e tyre kanë më shumë ndeshje.
    #
    # Formula: (win_prob / max_win_prob) × 0.40 + 0.60
    #   → min 0.60 (ekipe me pak shans, ~3 ndeshje)
    #   → max 1.00 (favoriti absolut, ~7 ndeshje)
    #
    # Shembull: Norvegjia 3%, Argjentina 16% (max):
    #   Norway:    (0.03/0.16)×0.40 + 0.60 = 0.675
    #   Argentina: (0.16/0.16)×0.40 + 0.60 = 1.000
    if win_probs and len(win_probs) > 0:
        max_prob = max(win_probs.values())
        # FIX 2: range [0.40, 1.00] — me diferencat me te medha
        # Norway 3%:    (0.03/0.16)×0.60 + 0.40 = 0.51
        # Argentina 16%: (0.16/0.16)×0.60 + 0.40 = 1.00
        df['advancement_factor'] = df['team'].map(
            lambda t: (win_probs.get(
                resolve(t), win_probs.get(t, 0.005)
            ) / max_prob) * 0.60 + 0.40
        ).clip(0.40, 1.00)
        print(f"  Advancement factor [0.40-1.00] (burimi: Monte Carlo)")
        for _, row in df[df['player'].isin(
                ['Erling Haaland', 'Harry Kane', 'Lautaro Martínez',
                 'Kylian Mbappé'])].head(4).iterrows():
            print(f"    {row['player']:<22} ({row['team']:<12}) "
                  f"→ adv={row['advancement_factor']:.3f}")
    else:
        df['advancement_factor'] = 1.0
        print("  Advancement factor: neutral (win_probs nuk u dha)")

    # Penalizim për pak gola ndërkombëtare
    df['goals_scale'] = (df['intl_goals'] / 20).clip(upper=1.0, lower=0.1)

    # ── RF Regressor (n=15 samples historike) ─────────
    X_hist = GB_HISTORY[['age', 'goals_per_cap', 'qual_goals']].values
    y_hist = GB_HISTORY['goals_wc'].values
    rf = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
    rf.fit(X_hist, y_hist)

    # FIX 1: cap wc_qual_goals ne max historik (8, Ronaldo 2002)
    # RF nuk duhet te ekstrapoloje jashte training range.
    # Haaland ka 21 gola kualifikime — shumë mbi historikun (max=8).
    # Tree-based models klipin ne vleren max te trainimit — rezultati
    # i RF per 21 gola eshte i njejte si per 8 gola, pra kapping eshte
    # metodologjikisht i sakte.
    QUAL_GOALS_CAP = int(GB_HISTORY['qual_goals'].max())  # = 8
    df['qual_goals_capped'] = df['wc_qual_goals'].clip(upper=QUAL_GOALS_CAP)
    print(f"  [!] wc_qual_goals cap: {QUAL_GOALS_CAP} (max historik GB_HISTORY)")
    capped_players = df[df['wc_qual_goals'] > QUAL_GOALS_CAP][['player','wc_qual_goals']].head(5)
    for _, r in capped_players.iterrows():
        print(f"      {r['player']}: {int(r['wc_qual_goals'])} → {QUAL_GOALS_CAP}")

    X_pred = df[['age', 'goals_per_cap', 'qual_goals_capped']].values
    df['base_pred'] = rf.predict(X_pred).round(2)

    # ── Final score = RF × faktorë domenorë ───────────
    df['final_score'] = (
        df['base_pred']          *
        df['age_factor']         *
        df['recency_factor']     *
        df['form_factor']        *
        df['team_strength']      *
        df['goals_scale']        *
        df['advancement_factor']    # i ri — sa ndeshje luan ekipi?
    ).round(2)

    # Diversity constraint: max 2 lojtarë nga i njëjti ekip në top 10.
    # Justifikim: gola shpërndahen ndërmjet lojtarëve — nuk është
    # realiste që 3+ lojtarë nga e njëjta skuadër të dominojnë.
    # E njëjtë me qasjen e sistemeve të rekomandimit (diversity cap).
    MAX_PER_TEAM = 2
    top10_rows   = []
    team_count   = {}

    for _, row in df.sort_values('final_score', ascending=False).iterrows():
        t = row['team']
        if team_count.get(t, 0) < MAX_PER_TEAM:
            top10_rows.append(row)
            team_count[t] = team_count.get(t, 0) + 1
        if len(top10_rows) == 10:
            break

    top10 = pd.DataFrame(top10_rows).reset_index(drop=True)

    print(f"  Trajnuar mbi {len(GB_HISTORY)} WC golden boots historike (1966-2022)")
    print(f"  Kandidatë të analizuar: {len(df)}")
    print("  Top 5:")
    for _, r in top10.head(5).iterrows():
        print(f"    {r['player']:<22}  ({r['team']:<15})  "
              f"gola_intl={int(r['intl_goals'])}  "
              f"score={r['final_score']:.2f}")

    _plot(top10, rf)
    return top10, rf


def _plot(top10, rf):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        'Moduli 3 — Golden Boot Prediction\n'
        'Burimi: goalscorers.csv (Kaggle)  |  '
        'Heuristic RF + domain factors  |  n_train=15',
        fontsize=11, fontweight='bold'
    )

    # Bar chart — top 10
    rank_colors = [C[2], C[0], C[7]] + [C[7]] * 7
    axes[0].barh(top10['player'][::-1], top10['final_score'][::-1],
                 color=rank_colors[::-1], alpha=0.85, edgecolor='white')
    for i, (_, row) in enumerate(top10[::-1].iterrows()):
        axes[0].text(0.05, i,
                     f"  [{row['team']}]  {int(row['intl_goals'])}g intl",
                     va='center', fontsize=8, color='gray')
    axes[0].set(xlabel='Skori heuristik', title='Top 10 kandidatë')

    # Feature importance
    fi_names = ['Mosha', 'Gola/ndeshje', 'Gola kualifikime']
    axes[1].bar(fi_names, rf.feature_importances_, color=C[:3], alpha=0.85)
    axes[1].set(title='Feature Importance (RF component)', ylabel='Importanca')
    for i, v in enumerate(rf.feature_importances_):
        axes[1].text(i, v + 0.005, f'{v:.3f}', ha='center', fontweight='bold')

    fig.text(0.5, -0.03,
             '[!]  intl_apps_est është vlerë e approximuar  ·  '
             'club_goals = supplementary domain knowledge (Transfermarkt)',
             ha='center', fontsize=9, color='gray', style='italic')

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '05_golden_boot.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Ruajtur: {path}")
