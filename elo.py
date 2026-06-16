"""
elo.py — Sistemi ELO i vlerësimit të ekipeve

Ofron compute_elo() dhe plot_elo() si funksione të pavarura.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from config import C, OUTPUT_DIR, resolve


def compute_elo(df_matches, k_base=30, start_elo=1500):
    """
    Llogarit ELO dinamik për çdo ekip kronologjikisht.
    Rreshtat me rezultate null (NaN) kalohen automatikisht.
    """
    elo = defaultdict(lambda: start_elo)

    for _, row in df_matches.sort_values('date').iterrows():

        # FIX: kalo rreshtat me rezultate null (144 rreshta në dataset)
        if pd.isna(row['home_score']) or pd.isna(row['away_score']):
            continue

        h, a     = row['home_team'], row['away_team']
        elo_h    = elo[h]
        elo_a    = elo[a]
        neutral  = bool(row.get('neutral', False))
        home_adv = 0 if neutral else 80

        exp_h = 1 / (1 + 10 ** ((elo_a - elo_h - home_adv) / 400))

        if   row['home_score'] > row['away_score']: act_h = 1.0
        elif row['home_score'] < row['away_score']: act_h = 0.0
        else:                                        act_h = 0.5

        t = str(row.get('tournament', '')).lower()
        if   'fifa world cup' in t and 'qualif' not in t: k = k_base * 1.5
        elif 'qualif' in t:                               k = k_base * 0.8
        elif 'friendly' in t:                             k = k_base * 0.6
        else:                                             k = k_base

        gd     = abs(row['home_score'] - row['away_score'])
        margin = 1 + np.log1p(gd) * 0.1

        elo[h] += k * margin * (act_h - exp_h)
        elo[a] += k * margin * ((1 - act_h) - (1 - exp_h))

    return dict(elo)


def plot_elo(elo_dict, wc_teams, top_n=20):
    """
    Ruan 02_elo.png me top_n ekipet WC 2026 sipas ELO.
    NaN dhe vlera jo-numerike filtrohen automatikisht.
    """
    entries = []
    for t in wc_teams:
        val = elo_dict.get(resolve(t), elo_dict.get(t, 1500))
        # FIX: zëvendëso NaN me 1500 (ELO bazë)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            val = 1500.0
        entries.append((t, float(val)))

    wc_elo = sorted(entries, key=lambda x: x[1], reverse=True)[:top_n]

    teams  = [t for t, _ in wc_elo]
    values = [v for _, v in wc_elo]

    bar_colors = [C[0] if v > 1900 else (C[1] if v > 1750 else C[7])
                  for v in values]

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(teams[::-1], values[::-1],
                   color=bar_colors[::-1], alpha=0.85, edgecolor='white')
    ax.axvline(1500, color='gray', ls='--', lw=1, alpha=0.5)
    ax.set_xlabel('ELO Rating', fontsize=11)
    ax.set_title(f'Top {top_n} Ekipe WC 2026 — ELO Rating',
                 fontsize=13, fontweight='bold')

    for bar, v in zip(bars, values[::-1]):
        ax.text(v + 8, bar.get_y() + bar.get_height() / 2,
                f'{v:.0f}', va='center', fontsize=9)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=C[0], label='Favorit (ELO > 1900)'),
        Patch(color=C[1], label='Kompetitiv (ELO > 1750)'),
        Patch(color=C[7], label='Underdog'),
    ], fontsize=9)

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '02_elo.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Ruajtur: {path}")
