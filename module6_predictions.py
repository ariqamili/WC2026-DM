"""
module6_predictions.py — Parashikimi i ndeshjave & route-it të ekipeve
=======================================================================
Aplikon klasifikuesin e trajnuar (Moduli 2) dhe Monte Carlo (Moduli 4)
për të prodhuar:

  1. Parashikimet e fazës grupore — të gjitha 72 ndeshjat
  2. Route-i më i mundshëm i çdo ekipi (nga Monte Carlo tracking)

Kjo është aplikimi praktik i drejtpërdrejtë i dy moduleve:
  - Match Classifier (Moduli 2) → probabilitete ndeshje individuale
  - Monte Carlo (Moduli 4) → route statistikor per ekip
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict, Counter
from config import C, WC2026_GROUPS, OUTPUT_DIR, N_SIMULATIONS, resolve
from module4_monte_carlo import (
    _sim_group_stage, _assign_third_place_teams, _sim_real_bracket,
    _elo, _elo_probs, _sim_match, BRACKET_R32, BRACKET_R16,
    BRACKET_QF, BRACKET_SF, BRACKET_FINAL
)


def predict_group_matches(elo_dict):
    """
    Parashikon të gjitha 72 ndeshjat e fazës grupore
    duke përdorur ELO probabilities.

    Kthehet: DataFrame me kolonat:
      group, team1, team2, p_team1_win, p_draw, p_team2_win, predicted_winner
    """
    records = []

    for group_name, teams in WC2026_GROUPS.items():
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                t1, t2 = teams[i], teams[j]
                e1 = _elo(t1, elo_dict)
                e2 = _elo(t2, elo_dict)
                probs = _elo_probs(e1, e2, home_adv=0)  # neutral venue

                p_t2_win, p_draw, p_t1_win = probs

                if   p_t1_win > p_t2_win and p_t1_win > p_draw:
                    winner = t1
                elif p_t2_win > p_t1_win and p_t2_win > p_draw:
                    winner = t2
                else:
                    winner = 'Barazim'

                records.append({
                    'group':          f'Grupi {group_name}',
                    'team1':          t1,
                    'team2':          t2,
                    'p_team1_win':    round(p_t1_win * 100, 1),
                    'p_draw':         round(p_draw   * 100, 1),
                    'p_team2_win':    round(p_t2_win * 100, 1),
                    'predicted':      winner,
                    'confidence':     round(max(p_t1_win, p_draw, p_t2_win) * 100, 1),
                })

    return pd.DataFrame(records)


def track_team_routes(elo_dict, team_to_track=None, n_sim=None):
    """
    Gjurmon route-in e çdo ekipi nëpër n_sim simulime.
    Kthehet: dict {team: {round: Counter(opponents)}}

    Nëse team_to_track jepet, kthen vetëm statistikat për atë ekip.
    """
    if n_sim is None:
        n_sim = min(N_SIMULATIONS, 2000)

    # Strukturë: team → stage → Counter(opponents)
    routes = defaultdict(lambda: defaultdict(Counter))
    stage_exits = defaultdict(Counter)  # team → stage where they exit

    stage_names = {
        'group':  'Faza grupore (exit)',
        'R32':    'Round of 32',
        'R16':    'Round of 16',
        'QF':     'Çerekfinale',
        'SF':     'Gjysmëfinale',
        'Final':  'Finale',
        'Winner': 'Kampion',
    }

    for _ in range(n_sim):
        gr       = _sim_group_stage(WC2026_GROUPS, elo_dict)
        third    = _assign_third_place_teams(gr)

        # Luaj bracket dhe gjurmo çdo ndeshje
        winners  = {}

        def play(match_id, t1, t2):
            if t1 and t2:
                w = _sim_match(t1, t2, elo_dict)
                l = t2 if w == t1 else t1
                winners[match_id] = w
                return w, l
            elif t1:
                winners[match_id] = t1
                return t1, None
            elif t2:
                winners[match_id] = t2
                return t2, None
            return None, None

        def get_t(slot):
            if slot.startswith('1'):
                return gr[slot[1]]['1']
            elif slot.startswith('2'):
                return gr[slot[1]]['2']
            return None

        # Ekipet që nuk kalojnë nga grupet
        qualified_set = set()
        for g, res in gr.items():
            qualified_set.add(res['1'])
            qualified_set.add(res['2'])
        for team_info in third.values():
            qualified_set.add(team_info)

        for tm in [t for grp in WC2026_GROUPS.values() for t in grp]:
            if tm not in qualified_set:
                stage_exits[tm]['group'] += 1

        # R32
        r32_losers = set()
        for mid, s1, s2 in BRACKET_R32:
            t1 = get_t(s1) if not s1.startswith('M') else winners.get(s1)
            t2 = third.get(mid) if s2.startswith('3rd') else get_t(s2)
            w, l = play(mid, t1, t2)
            if l:
                r32_losers.add(l)
                stage_exits[l]['R32'] += 1
                # FIX: regjistro kundështarin VETEM per humbësin
                opponent = t1 if l == t2 else t2
                if opponent:
                    routes[l]['R32'][opponent] += 1

        def play_round(bracket, stage_label):
            losers = set()
            for mid, m1, m2 in bracket:
                t1 = winners.get(m1)
                t2 = winners.get(m2)
                w, l = play(mid, t1, t2)
                if l:
                    losers.add(l)
                    stage_exits[l][stage_label] += 1
                    # FIX: regjistro kundështarin VETEM per humbësin
                    opponent = t1 if l == t2 else t2
                    if opponent:
                        routes[l][stage_label][opponent] += 1
            return losers

        play_round(BRACKET_R16, 'R16')
        play_round(BRACKET_QF,  'QF')
        sf_losers = play_round(BRACKET_SF, 'SF')

        # Final
        fid, m1, m2 = BRACKET_FINAL
        t1 = winners.get(m1)
        t2 = winners.get(m2)
        w, l = play(fid, t1, t2)
        if l:
            stage_exits[l]['Final'] += 1
            if t1:
                routes[l]['Final'][t1 if l == t2 else t2] += 1
        if w:
            stage_exits[w]['Winner'] += 1

    return dict(routes), dict(stage_exits), n_sim


def print_team_route(team, routes, stage_exits, n_sim):
    """Shfaq route-in statistikor të një ekipi."""
    stage_order = ['group', 'R32', 'R16', 'QF', 'SF', 'Final', 'Winner']
    stage_labels = {
        'group': 'Exit nga grupet', 'R32': 'Round of 32',
        'R16': 'Round of 16',      'QF':  'Çerekfinale',
        'SF':  'Gjysmëfinale',     'Final': 'Finalist',
        'Winner': 'KAMPION',
    }

    exits = stage_exits.get(team, {})
    print(f"\n  Route statistikor i {team} ({n_sim:,} simulime):")
    print(f"  {'Stage':<20} {'Probabilitet':>12}  Kundërstari më shpesh")
    print(f"  {'-'*60}")

    for stage in stage_order:
        count  = exits.get(stage, 0)
        pct    = count / n_sim * 100
        label  = stage_labels[stage]

        # Kundërstari më i shpeshtë në atë stage
        opponents = routes.get(team, {}).get(stage, Counter())
        top_opp   = opponents.most_common(1)
        opp_str   = f"vs {top_opp[0][0]} ({top_opp[0][1]/n_sim*100:.1f}%)" \
                    if top_opp else ""

        if pct >= 0.5:  # shfaq vetëm nëse ka shans meaningful
            print(f"  {label:<20} {pct:>10.1f}%  {opp_str}")


def plot_group_predictions(df_matches, top_n_groups=4):
    """Vizualizon parashikimet e grupeve të parë."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Moduli 6 — Parashikimet e fazës grupore\n'
                 '(P(fitore) bazuar mbi ELO ratings)',
                 fontsize=12, fontweight='bold')
    axes = axes.flatten()

    groups_to_plot = df_matches['group'].unique()[:4]

    for ax_idx, group_name in enumerate(groups_to_plot):
        ax  = axes[ax_idx]
        grp = df_matches[df_matches['group'] == group_name].reset_index(drop=True)

        y_pos    = range(len(grp))
        bar_w    = 0.28

        # Stacked horizontal bars: p1 | draw | p2
        ax.barh(y_pos, grp['p_team1_win'], bar_w,
                color=C[0], alpha=0.85, label='Fiton Ekipi 1')
        ax.barh(y_pos, grp['p_draw'], bar_w,
                left=grp['p_team1_win'],
                color='#B4B2A9', alpha=0.75, label='Barazim')
        ax.barh(y_pos, grp['p_team2_win'], bar_w,
                left=grp['p_team1_win'] + grp['p_draw'],
                color=C[3], alpha=0.85, label='Fiton Ekipi 2')

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels([f"{r.team1} vs {r.team2}" for _, r in grp.iterrows()],
                           fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_xlabel('%')
        ax.set_title(group_name, fontweight='bold')
        ax.axvline(50, color='gray', ls='--', lw=0.8, alpha=0.5)

        for i, (_, row) in enumerate(grp.iterrows()):
            if row['p_team1_win'] > 5:
                ax.text(row['p_team1_win'] / 2, i,
                        f"{row['p_team1_win']:.0f}%",
                        ha='center', va='center', fontsize=8, color='white')
            if row['p_team2_win'] > 5:
                ax.text(row['p_team1_win'] + row['p_draw'] + row['p_team2_win'] / 2, i,
                        f"{row['p_team2_win']:.0f}%",
                        ha='center', va='center', fontsize=8, color='white')

    handles = [mpatches.Patch(color=C[0], label='Fiton Ekipi 1'),
               mpatches.Patch(color='#B4B2A9', label='Barazim'),
               mpatches.Patch(color=C[3], label='Fiton Ekipi 2')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '08_group_predictions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ruajtur: {path}")


def run(elo_dict, win_probs=None, teams_to_track=None):
    """
    Ekzekuton të gjithë Modulin 6.
    teams_to_track: lista e ekipeve për route detajuar
                    (default: top 5 nga win_probs)
    """
    if teams_to_track is None and win_probs:
        teams_to_track = [t for t, _ in
                          sorted(win_probs.items(), key=lambda x: x[1], reverse=True)[:5]]

    # 1. Parashikimet e grupeve
    print("  Duke parashikuar 72 ndeshjat e fazës grupore...")
    df_pred = predict_group_matches(elo_dict)

    print(f"\n  Shembull — Grupi C (Brazil, Morocco, Haiti, Scotland):")
    grp_c = df_pred[df_pred['group'] == 'Grupi C']
    print(f"  {'Ndeshja':<30} {'P(1)':>6} {'PDraw':>6} {'P(2)':>6}  {'Parashikim'}")
    print(f"  {'-'*65}")
    for _, r in grp_c.iterrows():
        print(f"  {r['team1']+' vs '+r['team2']:<30} "
              f"{r['p_team1_win']:>5.1f}% {r['p_draw']:>5.1f}% "
              f"{r['p_team2_win']:>5.1f}%  → {r['predicted']}")

    plot_group_predictions(df_pred)

    # 2. Route tracking per top ekipet
    print(f"\n  Duke gjurmuar route-t ({N_SIMULATIONS:,} simulime)...")
    routes, stage_exits, n_sim = track_team_routes(elo_dict, n_sim=N_SIMULATIONS)

    if teams_to_track:
        for team in teams_to_track:
            print_team_route(team, routes, stage_exits, n_sim)

    return df_pred, routes, stage_exits
