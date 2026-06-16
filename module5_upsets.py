"""
module5_upsets.py — Giant Killer / Upset Detector

Analizon historikun e upset-eve në WC dhe identifikon
ndeshjat e WC 2026 me potencial surprize.

KUFIZIM METODOLOGJIK — ELO temporal leakage:
  ELO-t aktuale (2024+) përdoren për të vlerësuar ndeshje
  historike (1990-2022). Kjo do të thotë: ELO-ja e Brazilit
  sot vlerëson se sa "i fortë" ishte Brazil-i në 1994.
  Versioni korrekt do ruante snapshot ELO para çdo ndeshjeje.

  Ky kufizim pranohet hapur. Gjatë prezantimit thuaj:
    "ELO ratings represent the current team strength estimates.
     For historical upset analysis, this introduces a known
     temporal bias. A full historical ELO reconstruction would
     require storing ELO snapshots after each match."

  Rezultati praktik: upset-et janë ende relative ndaj njëri-tjetrit,
  por vlerat absolute të upset_magnitude mund të jenë jo-saktë.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from config import C, WC2026_GROUPS, OUTPUT_DIR, resolve


def run(df_raw, elo_dict):
    """
    - Filtron ndeshjet WC historike (1990-2022)
    - Identifikon upset-et
    - Llogarit risk-in e upset-it për çdo grup WC 2026
    - Ruan 07_upsets.png
    """
    wc = df_raw[
        df_raw['tournament'].fillna('').str.contains('FIFA World Cup', na=False) &
        ~df_raw['tournament'].fillna('').str.lower().str.contains('qualif', na=False) &
        (df_raw['year'] >= 1990)
    ].copy().reset_index(drop=True)

    print(f"  Ndeshje WC historike (1990–2022): {len(wc)}")

    # Shto ELO aktuale (temporal leakage — shih docstring)
    wc['elo_h']        = wc['home_team'].map(lambda t: elo_dict.get(t, 1500))
    wc['elo_a']        = wc['away_team'].map(lambda t: elo_dict.get(t, 1500))
    wc['elo_diff_abs'] = (wc['elo_h'] - wc['elo_a']).abs()

    wc['favorite_won'] = wc.apply(
        lambda r: (r['elo_h'] > r['elo_a'] and r['home_score'] > r['away_score']) or
                  (r['elo_a'] > r['elo_h'] and r['away_score'] > r['home_score']),
        axis=1
    )
    wc['is_draw']  = wc['home_score'] == wc['away_score']

    # Upset = favoritët humbasin (jo barazim) me diferencë ELO > 100
    wc['is_upset'] = (~wc['favorite_won'] & ~wc['is_draw'] & (wc['elo_diff_abs'] > 100))

    upset_rate = wc['is_upset'].mean() * 100
    print(f"  Upset-et: {wc['is_upset'].sum()} / {len(wc)} ndeshje ({upset_rate:.1f}%)")

    upsets = wc[wc['is_upset']].sort_values('elo_diff_abs', ascending=False).head(10)

    # Risk i upset-it për çdo grup WC 2026
    group_risk = {}
    for gname, teams in WC2026_GROUPS.items():
        risks = []
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                e1   = elo_dict.get(resolve(teams[i]), elo_dict.get(teams[i], 1500))
                e2   = elo_dict.get(resolve(teams[j]), elo_dict.get(teams[j], 1500))
                diff = abs(e1 - e2)
                # Probabiliteti i underdog
                p_und = 1 / (1 + 10 ** (diff / 400))
                # Risk = produkt i pasigurisë × magnitudë (heuristike)
                risks.append(p_und * (1 - p_und) * diff / 100)
        group_risk[gname] = np.mean(risks)

    riskiest = max(group_risk, key=group_risk.get)
    print(f"  Grupi me risk të lartë: {riskiest} → {WC2026_GROUPS[riskiest]}")

    _plot(wc, group_risk)
    return upsets, group_risk


def _plot(wc, group_risk):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        'Moduli 5 — Giant Killer / Upset Detector\n'
        '[!] ELO temporal leakage: shpjegohet si kufizim metodologjik',
        fontsize=12, fontweight='bold'
    )

    # Risk per grup
    gs        = sorted(group_risk.items(), key=lambda x: x[1], reverse=True)
    gnames    = [f'Gr.{g}' for g, _ in gs]
    grisks    = [r for _, r in gs]
    mean_risk = np.mean(grisks)
    bc        = [C[3] if r > mean_risk*1.2 else (C[2] if r > mean_risk else '#B4B2A9')
                 for r in grisks]

    axes[0].bar(gnames, grisks, color=bc, alpha=0.85, edgecolor='white')
    axes[0].axhline(mean_risk, color='gray', ls='--', lw=1.2,
                    label=f'Mesatare: {mean_risk:.2f}')
    axes[0].set(title='Potenciali Upset sipas Grupit WC 2026\n(bazuar mbi ELO aktuale)',
                ylabel='Indeksi Riskut')
    axes[0].legend()

    # Trendja historike e upset-eve sipas dekadës
    upset_by_decade = wc.groupby(wc['year'] // 10 * 10).apply(
        lambda g: g['is_upset'].mean() * 100
    )
    axes[1].plot(upset_by_decade.index, upset_by_decade.values,
                 'o-', color=C[3], lw=2.5, ms=8)
    axes[1].fill_between(upset_by_decade.index, upset_by_decade.values,
                          alpha=0.12, color=C[3])
    axes[1].set(title='Shkalla historike e upset-eve (%)',
                xlabel='Dekada', ylabel='% ndeshje me upset')

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '07_upsets.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Ruajtur: {path}")
