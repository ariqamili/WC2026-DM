"""
module0_eda.py — Exploratory Data Analysis

Analizon dataset-in e ndeshje ndërkombëtare dhe krijon
vizualizimet bazë para modelimit.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from config import C, OUTPUT_DIR


def run(df_raw):
    """
    Krijon 4 grafike EDA dhe i ruan si 01_eda.png.

    Grafiku 1: Distribucioni i golave/ndeshje
    Grafiku 2: Shpëndarja e rezultateve (W/D/L)
    Grafiku 3: Tendenca e golave mesatare me vite
    Grafiku 4: Top 15 ekipe me gola shënuar (2000+)
    """
    df_modern = df_raw[df_raw['year'] >= 2000].copy()
    df_modern['total_goals'] = df_modern['home_score'] + df_modern['away_score']
    df_modern['result'] = df_modern.apply(
        lambda r: 'Fitore vendase' if r['home_score'] > r['away_score']
        else ('Barazim' if r['home_score'] == r['away_score'] else 'Fitore mysafire'),
        axis=1
    )

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('EDA — Pasqyra e dataset-it ndërkombëtar (2000–2024)',
                 fontsize=14, fontweight='bold', y=1.01)

    # ── Grafiku 1: Distribucioni i golave ─────────────
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.hist(df_modern['total_goals'], bins=range(0, 15),
             color=C[0], alpha=0.85, edgecolor='white', linewidth=0.5)
    mean_g = df_modern['total_goals'].mean()
    ax1.axvline(mean_g, color=C[2], lw=2, ls='--',
                label=f'Mesatare: {mean_g:.2f} gola/ndeshje')
    ax1.set_title('Distribucioni i golave/ndeshje', fontweight='bold')
    ax1.set_xlabel('Gola totale'); ax1.set_ylabel('Frekuenca')
    ax1.legend(fontsize=9)

    # ── Grafiku 2: Rezultatet ─────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    rc   = df_modern['result'].value_counts()
    bars = ax2.bar(rc.index, rc.values, color=[C[1], C[2], C[3]],
                   alpha=0.85, edgecolor='white')
    ax2.set_title('Shpëndarja e rezultateve (2000–2024)', fontweight='bold')
    ax2.set_ylabel('Ndeshje')
    total = rc.sum()
    for bar, v in zip(bars, rc.values):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 50,
                 f'{v:,}\n({v/total*100:.1f}%)',
                 ha='center', fontsize=9)

    # ── Grafiku 3: Tendenca e golave me vite ──────────
    ax3 = fig.add_subplot(2, 2, 3)
    gbt = df_modern.groupby('year')['total_goals'].mean()
    ax3.plot(gbt.index, gbt.values, color=C[0], lw=2.5)
    ax3.fill_between(gbt.index, gbt.values, alpha=0.12, color=C[0])
    ax3.set_title('Gola mesatare/ndeshje sipas vitit', fontweight='bold')
    ax3.set_xlabel('Viti'); ax3.set_ylabel('Gola mesatare')
    # Shëno vitet WC
    for wc_yr in [2002, 2006, 2010, 2014, 2018, 2022]:
        ax3.axvline(wc_yr, color='gray', ls=':', lw=0.8, alpha=0.6)
    ax3.text(2022.1, gbt.max() * 0.97, 'WC vite', fontsize=8, color='gray')

    # ── Grafiku 4: Top 15 ekipe — gola shënuar ────────
    ax4 = fig.add_subplot(2, 2, 4)
    home_g = df_modern.groupby('home_team')['home_score'].sum()
    away_g = df_modern.groupby('away_team')['away_score'].sum()
    total_g = (home_g.add(away_g, fill_value=0)
               .sort_values(ascending=False).head(15))
    ax4.barh(total_g.index[::-1], total_g.values[::-1],
             color=C[4], alpha=0.85, edgecolor='white')
    ax4.set_title('Top 15 ekipe — gola shënuar (2000–2024)', fontweight='bold')
    ax4.set_xlabel('Gola totale shënuar')
    ax4.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '01_eda.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

    # Statistika të shtypura
    print(f"  Ndeshje totale:       {len(df_raw):>7,}")
    print(f"  Periudha:             {df_raw['year'].min()} – {df_raw['year'].max()}")
    print(f"  Ekipe unike:          {pd.concat([df_raw['home_team'], df_raw['away_team']]).nunique():>7,}")
    print(f"  Ndeshje (2000+):      {len(df_modern):>7,}")
    print(f"  Gola mesatare/ndeshje:{mean_g:>7.2f}")
    print(f"  Null vlera:           {df_raw.isnull().sum().sum():>7,}")
    print(f"  ✓ Ruajtur: {path}")

    return df_modern
