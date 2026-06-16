"""
module1_clustering.py — Team DNA Clustering (K-Means + PCA)

SHËNIM: emrat e klastereve caktohen MANUALISHT pas K-Means
bazuar mbi statistikat mesatare — jo output i algoritmit.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from config import C, OUTPUT_DIR, resolve

FEATURE_COLS = [
    'goals_scored_avg', 'goals_conceded_avg', 'goal_diff_avg',
    'win_rate', 'draw_rate', 'scoring_std', 'def_solidity',
]
K_OPTIMAL = 5


def build_features(df_matches, teams, elo_dict, years_back=5):
    cutoff  = df_matches['date'].max() - pd.DateOffset(years=years_back)
    recent  = df_matches[df_matches['date'] >= cutoff]
    records = []

    for tm in teams:
        ds_name = resolve(tm)
        home = recent[recent['home_team'] == ds_name]
        away = recent[recent['away_team'] == ds_name]
        n    = len(home) + len(away)
        if n < 5:
            continue

        gs = list(home['home_score'].dropna()) + list(away['away_score'].dropna())
        gc = list(home['away_score'].dropna()) + list(away['home_score'].dropna())
        if not gs:
            continue

        hw = (home['home_score'] > home['away_score']).sum()
        aw = (away['away_score'] > away['home_score']).sum()
        d  = ((home['home_score'] == home['away_score']).sum() +
              (away['away_score'] == away['home_score']).sum())

        elo_val = elo_dict.get(ds_name, elo_dict.get(tm, 1500))
        if elo_val is None or (isinstance(elo_val, float) and np.isnan(elo_val)):
            elo_val = 1500.0

        records.append({
            'team':               tm,
            'goals_scored_avg':   np.mean(gs),
            'goals_conceded_avg': np.mean(gc),
            'goal_diff_avg':      np.mean(gs) - np.mean(gc),
            'win_rate':           (hw + aw) / n,
            'draw_rate':          d / n,
            'scoring_std':        np.std(gs),
            'def_solidity':       1 / (np.mean(gc) + 0.1),
            'elo':                elo_val,
        })

    return pd.DataFrame(records)


def run(df_matches, teams, elo_dict):
    features = build_features(df_matches, teams, elo_dict)

    scaler = StandardScaler()
    X      = scaler.fit_transform(features[FEATURE_COLS].fillna(0))

    inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_
                for k in range(2, 10)]

    km = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=10)
    features['cluster'] = km.fit_predict(X)

    cluster_labels = _assign_cluster_names(features)
    features['cluster_name'] = features['cluster'].map(cluster_labels)

    pca              = PCA(n_components=2, random_state=42)
    coords           = pca.fit_transform(X)
    features['pca1'] = coords[:, 0]
    features['pca2'] = coords[:, 1]

    _plot(features, inertias, pca, cluster_labels, elo_dict)
    return features, cluster_labels


def _assign_cluster_names(features):
    """
    5 emra unikë sipas renditjes ELO — garanci matematike.
    Ska kushte override që mund të japin emra identikë.
    """
    stats = (features.groupby('cluster')
             .agg(elo=('elo', 'mean'))
             .reset_index()
             .sort_values('elo', ascending=False)
             .reset_index(drop=True))

    names = [
        'Elita — favoritet',
        'Ekuilibruar & kompetitiv',
        'Counter-attacking',
        'Ekipe mesatare',
        'Ekipe ne zhvillim',
    ]

    labels = {int(row['cluster']): names[rank]
              for rank, row in stats.iterrows()}

    # Garanci: te gjithe clusteret kane emer unik
    assert len(set(labels.values())) == len(labels), \
        "BUG: emra te perseritshme ne klastera!"

    return labels


def _plot(features, inertias, pca, cluster_labels, elo_dict):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        'Moduli 1 — Team DNA Clustering (K-Means, K=5)\n'
        'Emrat e klastereve: interpretim manual i statistikave mesatare per klaster',
        fontsize=12, fontweight='bold'
    )

    axes[0].plot(range(2, 10), inertias, 'o-', color=C[0], lw=2.5, ms=7)
    axes[0].axvline(K_OPTIMAL, color=C[2], ls='--', lw=2, label=f'K={K_OPTIMAL}')
    axes[0].set(xlabel='k', ylabel='Inertia (SSE)', title='Elbow Method')
    axes[0].legend()

    for idx, c in enumerate(range(K_OPTIMAL)):
        mask = features['cluster'] == c
        pts  = features[mask]
        axes[1].scatter(pts['pca1'], pts['pca2'],
                        color=C[idx % len(C)],
                        label=cluster_labels.get(c, f'Klaster {c}'),
                        s=90, alpha=0.85, edgecolors='white', lw=0.7)
        for _, row in pts.iterrows():
            elo_v = elo_dict.get(resolve(row['team']), elo_dict.get(row['team'], 0))
            if isinstance(elo_v, float) and not np.isnan(elo_v) and elo_v > 1700:
                axes[1].annotate(row['team'], (row['pca1'], row['pca2']),
                                 xytext=(5, 3), textcoords='offset points',
                                 fontsize=8, alpha=0.9)

    axes[1].set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)",
        title='PCA Projection — Grupet e ekipeve'
    )
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '03_clustering.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ruajtur: {path}")
