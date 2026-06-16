"""
module4_monte_carlo.py — Monte Carlo Tournament Simulation

Simulon turnerin WC 2026 duke perdorur bracket-in REAL te FIFA:
  - Faza grupore (12 grupe × 4 ekipe)
  - Round of 32 sipas struktures zyrtare te FIFA
  - Round of 16, Quarter-finals, Semi-finals, Final
  - Trajtohen 3rd-place teams sipas slot-eve te FIFA

Burimi i bracket-it: FIFA World Cup 2026 Official Bracket Structure

KUFIZIMET E DEKLARUARA:
  1. Third-place slot assignment: greedy matching (FIFA perdor tabele
     specifike per cdo kombinim te 8 grupeve kualifikuese).
     Kufizim i deklaruar: "Simplified 3rd-place slot assignment."
  2. Bracket: sekuencial brenda quadrantit (jo FIFA seeding te plote).
  3. Grupet WC2026_GROUPS jane hipotetiket — simulation only.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from config import C, WC2026_GROUPS, OUTPUT_DIR, N_SIMULATIONS, resolve

POISSON_BASE_LAMBDA = 1.25

# ── Bracket i vertetë FIFA WC 2026 ───────────────────────────────────
# Round of 32 → R16 → QF sipas JSON-it zyrtar
BRACKET_R32 = [
    # Quadrant 1
    ('M73', '2A', '2B'),
    ('M74', '1E', '3rd_ABCDF'),
    ('M75', '1F', '2C'),
    ('M76', '1C', '2F'),
    # Quadrant 2
    ('M77', '1I', '3rd_CDFGH'),
    ('M78', '2E', '2I'),
    ('M79', '1A', '3rd_CEFHI'),
    ('M80', '1L', '3rd_EHIJK'),
    # Quadrant 3
    ('M81', '1D', '3rd_BEFIJ'),
    ('M82', '1G', '3rd_AEHIJ'),
    ('M83', '2K', '2L'),
    ('M84', '1H', '2J'),
    # Quadrant 4
    ('M85', '1B', '3rd_EFGIJ'),
    ('M86', '1J', '2H'),
    ('M87', '1K', '3rd_DEIJL'),
    ('M88', '2D', '2G'),
]

BRACKET_R16 = [
    ('M89', 'M73', 'M74'),   # Quadrant 1
    ('M90', 'M75', 'M76'),
    ('M91', 'M77', 'M78'),   # Quadrant 2
    ('M92', 'M79', 'M80'),
    ('M93', 'M81', 'M82'),   # Quadrant 3
    ('M94', 'M83', 'M84'),
    ('M95', 'M85', 'M86'),   # Quadrant 4
    ('M96', 'M87', 'M88'),
]

BRACKET_QF = [
    ('M97',  'M89', 'M90'),   # Quadrant 1
    ('M98',  'M91', 'M92'),   # Quadrant 2
    ('M99',  'M93', 'M94'),   # Quadrant 3
    ('M100', 'M95', 'M96'),   # Quadrant 4
]

BRACKET_SF = [
    ('M101', 'M97',  'M98'),   # Q1 vs Q2
    ('M102', 'M99',  'M100'),  # Q3 vs Q4
]

BRACKET_FINAL = ('M104', 'M101', 'M102')

# Third-place eligible groups per slot
THIRD_SLOTS = [
    ('M74', set('ABCDF')),
    ('M77', set('CDFGH')),
    ('M79', set('CEFHI')),
    ('M80', set('EHIJK')),
    ('M81', set('BEFIJ')),
    ('M82', set('AEHIJ')),
    ('M85', set('EFGIJ')),
    ('M87', set('DEIJL')),
]


# ── Helper funksionet ─────────────────────────────────────────────────

def _elo(team, elo_dict):
    return elo_dict.get(resolve(team), elo_dict.get(team, 1500))


def _elo_probs(elo_h, elo_a, home_adv=0):
    p_h = 1 / (1 + 10 ** ((elo_a - elo_h - home_adv) / 400))
    p_d = max(0.05, min(0.28 * (1 - abs(p_h - 0.5) * 1.5), 0.30))
    p_h *= (1 - p_d)
    p_a  = max(0, 1 - p_h - p_d)
    probs = np.array([p_a, p_d, p_h])
    return probs / probs.sum()


def _sim_match(t1, t2, elo_dict):
    """Simulon ndeshje eliminuese. Barazim → penalte."""
    e1, e2 = _elo(t1, elo_dict), _elo(t2, elo_dict)
    r      = np.random.choice([0, 1, 2], p=_elo_probs(e1, e2))
    if r == 2: return t1
    if r == 0: return t2
    return t1 if np.random.random() < 0.5 + (e1 - e2) / 4000 else t2


def _sim_group_stage(groups, elo_dict):
    """
    Simulon 12 grupe dhe kthen:
      group_results[g] = {'1': team, '2': team, '3': team,
                          'pts': {}, 'gd': {}}
    """
    group_results = {}

    for g, teams in groups.items():
        pts = {t: 0   for t in teams}
        gf  = {t: 0.0 for t in teams}
        ga  = {t: 0.0 for t in teams}

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                t1, t2 = teams[i], teams[j]
                e1, e2 = _elo(t1, elo_dict), _elo(t2, elo_dict)
                r      = np.random.choice([0, 1, 2], p=_elo_probs(e1, e2))

                ratio = (e1 / e2) ** 0.6 if e2 > 0 else 1.0
                g1 = np.random.poisson(POISSON_BASE_LAMBDA * ratio)
                g2 = np.random.poisson(POISSON_BASE_LAMBDA / ratio)

                if   r == 2: g1 = max(g1, g2 + 1); pts[t1] += 3
                elif r == 0: g2 = max(g2, g1 + 1); pts[t2] += 3
                else:
                    avg = (g1 + g2) // 2; g1 = g2 = avg
                    pts[t1] += 1; pts[t2] += 1

                gf[t1] += g1; ga[t1] += g2
                gf[t2] += g2; ga[t2] += g1

        rank = sorted(teams,
                      key=lambda t: (pts[t], gf[t]-ga[t], gf[t]),
                      reverse=True)

        group_results[g] = {
            '1': rank[0], '2': rank[1], '3': rank[2], '4': rank[3],
            'pts': pts,
            'gd':  {t: gf[t] - ga[t] for t in teams},
            'gf':  gf,
        }

    return group_results


def _assign_third_place_teams(group_results):
    """
    Rendit 12 ekipet e treta sipas (pikë, diferenca, golat).
    Mer 8 me te mirat dhe i cakton ne slot-et e FIFA.

    Metoda: greedy matching — cdo ekip shkon ne slot-in e pare
    te cilit grupi i tij eshte ne listen e eligjibilitetit.

    KUFIZIM: FIFA perdor tabele specifike per cdo kombinim;
    kjo eshte thjeshtim i deklaruar.
    """
    thirds = []
    for g, res in group_results.items():
        team = res['3']
        thirds.append({
            'team':  team,
            'group': g,
            'pts':   res['pts'][team],
            'gd':    res['gd'][team],
            'gf':    res['gf'][team],
        })

    # Rendit dhe mer top 8
    thirds.sort(key=lambda x: (x['pts'], x['gd'], x['gf']), reverse=True)
    top8 = thirds[:8]

    pool   = [(t['team'], t['group']) for t in top8]
    result = {}

    for slot_id, eligible_groups in THIRD_SLOTS:
        for i, (team, grp) in enumerate(pool):
            if grp in eligible_groups:
                result[slot_id] = team
                pool.pop(i)
                break

    # Cdo slot mbetur merr ekipin e pare te mbetur (safety net)
    for slot_id, _ in THIRD_SLOTS:
        if slot_id not in result and pool:
            result[slot_id] = pool.pop(0)[0]

    return result


def _sim_real_bracket(group_results, third_slots, elo_dict):
    """
    Simulon bracket-in real te FIFA:
      R32 (16 ndeshje) → R16 (8) → QF (4) → SF (2) → Final
    """
    # Lookup per ekipin nga pozicioni grup
    def get_team(slot):
        if slot.startswith('1'):    # p.sh. '1A'
            return group_results[slot[1]]['1']
        elif slot.startswith('2'):  # p.sh. '2B'
            return group_results[slot[1]]['2']
        elif slot.startswith('3rd'):
            return third_slots.get(slot[:3] + slot[3:], None)
        return None

    winners = {}  # match_id → fitues

    # Round of 32
    for match_id, slot1, slot2 in BRACKET_R32:
        t1 = get_team(slot1) if not slot1.startswith('M') else winners.get(slot1)
        # FIX: slot2 mund te jete '3rd_ABCDF' por third_slots perdor match_id si celes
        if slot2.startswith('3rd'):
            t2 = third_slots.get(match_id)
        else:
            t2 = get_team(slot2)
        if t1 and t2:
            winners[match_id] = _sim_match(t1, t2, elo_dict)
        elif t1:
            winners[match_id] = t1
        elif t2:
            winners[match_id] = t2

    # Round of 16
    for match_id, m1, m2 in BRACKET_R16:
        t1 = winners.get(m1)
        t2 = winners.get(m2)
        if t1 and t2:
            winners[match_id] = _sim_match(t1, t2, elo_dict)
        elif t1: winners[match_id] = t1
        elif t2: winners[match_id] = t2

    # Quarter-finals
    for match_id, m1, m2 in BRACKET_QF:
        t1 = winners.get(m1)
        t2 = winners.get(m2)
        if t1 and t2:
            winners[match_id] = _sim_match(t1, t2, elo_dict)
        elif t1: winners[match_id] = t1
        elif t2: winners[match_id] = t2

    # Semi-finals
    for match_id, m1, m2 in BRACKET_SF:
        t1 = winners.get(m1)
        t2 = winners.get(m2)
        if t1 and t2:
            winners[match_id] = _sim_match(t1, t2, elo_dict)

    # Final
    fid, m1, m2 = BRACKET_FINAL
    t1 = winners.get(m1)
    t2 = winners.get(m2)
    if t1 and t2:
        winners[fid] = _sim_match(t1, t2, elo_dict)

    return winners.get(BRACKET_FINAL[0])


def run(elo_dict, n_sim=None):
    """
    Simulon turnerin n_sim here duke perdorur bracket-in real FIFA.
    Kthen {team: probability}.
    """
    if n_sim is None:
        n_sim = N_SIMULATIONS

    wins = defaultdict(int)
    print(f"  Duke simuluar {n_sim:,} turne (bracket real FIFA)...")

    for i in range(n_sim):
        if (i + 1) % 1000 == 0:
            print(f"    {i+1:,}/{n_sim:,}  ({(i+1)/n_sim*100:.0f}%)")

        group_results = _sim_group_stage(WC2026_GROUPS, elo_dict)
        third_slots   = _assign_third_place_teams(group_results)
        champion      = _sim_real_bracket(group_results, third_slots, elo_dict)

        if champion:
            wins[champion] += 1

    win_prob = {t: wins[t] / n_sim
                for t in sorted(wins, key=wins.get, reverse=True)}
    _plot(win_prob, n_sim)
    return win_prob


def _plot(win_prob, n_sim):
    top15    = list(win_prob.items())[:15]
    teams_mc = [t for t, _ in top15]
    probs_mc = [p * 100 for _, p in top15]
    bc = [C[2] if i == 0 else (C[0] if i < 4 else (C[1] if i < 8 else '#B4B2A9'))
          for i in range(len(teams_mc))]

    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.bar(teams_mc, probs_mc, color=bc, alpha=0.88,
                  edgecolor='white', width=0.65)
    for bar, prob in zip(bars, probs_mc):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f'{prob:.1f}%', ha='center', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(teams_mc)))
    ax.set_xticklabels(teams_mc, rotation=35, ha='right')
    ax.set(ylabel='Probabiliteti i fitores (%)',
           title=(f'Monte Carlo WC 2026 — {n_sim:,} simulime\n'
                  'Bracket real FIFA (R32 → R16 → QF → SF → Final)'))
    ax.legend(handles=[
        mpatches.Patch(color=C[2], label='Favorit absolut'),
        mpatches.Patch(color=C[0], label='Favorit'),
        mpatches.Patch(color=C[1], label='Shans serioz'),
        mpatches.Patch(color='#B4B2A9', label='Outsider'),
    ], loc='upper right')

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '06_monte_carlo.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ruajtur: {path}")
