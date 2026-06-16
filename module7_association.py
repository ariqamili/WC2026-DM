"""
module7_association.py — Association Rules (Apriori)
====================================================
Gjen rregulla asociacioni midis karakteristikave te ndeshjave
nderkombetare duke perdorur algoritmin Apriori.

Transaksione: cdo ndeshje historike eshte nje transaksion.
Items (binary features):
  - ELO_H_high       : ekipi home ka ELO > 1750
  - ELO_diff_large   : diferenca ELO > 200
  - is_neutral       : fushë neutrale
  - is_WC            : ndeshje e Kupës se Botes
  - home_form_good   : forme e mire (win rate > 60% ne 5 ndeshjet e fundit)
  - high_goals       : ndeshje me 3+ gola
  - home_win         : ekipi home fiton
  - draw             : barazim
  - away_win         : ekipi away fiton

Pyetje qe i pergjigjet:
  "Cilat kombinime karakteristikash lidhen me fitore, barazim ose humbje?"

Shembuj rules te pritura:
  {ELO_H_high, ELO_diff_large} → {home_win}  confidence ~70%
  {is_neutral, ELO_diff_large}  → {home_win}  confidence i ulet (no home adv)
  {is_WC}                       → {low_goals} WC matches jane me defensive

Instalim: pip install mlxtend
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from config import C, OUTPUT_DIR

# Parametrat Apriori
MIN_SUPPORT    = 0.05   # 5% e ndeshjave
MIN_CONFIDENCE = 0.55   # 55% besueshmëri
MIN_LIFT       = 1.1    # pak mbi rastësi


def build_transaction_matrix(df_matches, elo_dict):
    """
    Krijon matricen binare te transaksioneve.
    Secila ndeshje = 1 rresht, secila feature = 1 kolone (0/1).
    """
    team_form = defaultdict(list)
    records   = []

    for _, row in df_matches.sort_values('date').iterrows():
        h, a  = row['home_team'], row['away_team']
        elo_h = elo_dict.get(h, 1500)
        elo_a = elo_dict.get(a, 1500)

        # Forma e fundit (5 ndeshjet)
        form_h = np.mean(team_form[h][-5:]) if team_form[h] else 0.5
        form_a = np.mean(team_form[a][-5:]) if team_form[a] else 0.5

        hs, as_ = float(row['home_score']), float(row['away_score'])
        if np.isnan(hs) or np.isnan(as_):
            continue

        t = str(row.get('tournament', '')).lower()
        is_wc = ('fifa world cup' in t and 'qualif' not in t)

        records.append({
            'ELO_H_high':        int(elo_h > 1750),
            'ELO_A_high':        int(elo_a > 1750),
            'ELO_diff_large':    int(abs(elo_h - elo_a) > 200),
            'ELO_H_favorite':    int(elo_h > elo_a + 100),
            'is_neutral':        int(bool(row.get('neutral', False))),
            'is_WC':             int(is_wc),
            'is_WC_qual':        int('qualif' in t and 'world cup' in t),
            'home_form_good':    int(form_h > 0.60),
            'away_form_good':    int(form_a > 0.60),
            'high_goals':        int(hs + as_ >= 3),
            'home_win':          int(hs > as_),
            'draw':              int(hs == as_),
            'away_win':          int(hs < as_),
        })

        # Perditeso formen
        if   hs > as_: r_h, r_a = 1,   0
        elif hs < as_: r_h, r_a = 0,   1
        else:          r_h, r_a = 0.5, 0.5
        team_form[h].append(r_h)
        team_form[a].append(r_a)

    return pd.DataFrame(records)


def apriori_manual(df_binary, min_support):
    """
    Implementim i thjeshtë Apriori per itemsets frekuente.
    Perdoret nese mlxtend nuk eshte e instaluar.
    """
    n = len(df_binary)
    cols = df_binary.columns.tolist()

    # L1: items frekuente
    freq = {}
    for col in cols:
        sup = df_binary[col].mean()
        if sup >= min_support:
            freq[frozenset([col])] = sup

    # L2: pairs frekuente
    keys = list(freq.keys())
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            itemset = keys[i] | keys[j]
            if len(itemset) == 2:
                cols_list = list(itemset)
                sup = (df_binary[cols_list].all(axis=1)).mean()
                if sup >= min_support:
                    freq[itemset] = sup

    return freq


def generate_rules(freq_itemsets, df_binary, min_confidence, min_lift):
    """Generon rregulla nga itemsets frekuente."""
    rules = []
    n     = len(df_binary)

    for itemset, sup_ab in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for i in range(len(items)):
            # Antecedent = te gjitha vecse items[i], consequent = items[i]
            antecedent  = frozenset(items[:i] + items[i+1:])
            consequent  = frozenset([items[i]])

            sup_a = freq_itemsets.get(antecedent, df_binary[list(antecedent)].all(axis=1).mean())
            if sup_a == 0:
                continue

            confidence = sup_ab / sup_a
            lift       = confidence / (df_binary[items[i]].mean() + 1e-9)

            if confidence >= min_confidence and lift >= min_lift:
                rules.append({
                    'antecedent':  ' & '.join(sorted(antecedent)),
                    'consequent':  items[i],
                    'support':     round(sup_ab,  4),
                    'confidence':  round(confidence, 4),
                    'lift':        round(lift, 4),
                })

    return pd.DataFrame(rules).sort_values('lift', ascending=False) if rules else pd.DataFrame()


def run(df_matches, elo_dict):
    """
    Ekzekuton Apriori mbi ndeshjat historike (2000+).
    Ruan 10_association.png dhe kthen DataFrame me rules.
    """
    df_modern = df_matches[df_matches['year'] >= 2000].copy()
    print(f"  Ndeshje per analizo: {len(df_modern):,}")

    # Krijo matricen e transaksioneve
    df_t = build_transaction_matrix(df_modern, elo_dict)
    print(f"  Matrica transaksionesh: {df_t.shape[0]:,} rreshta × {df_t.shape[1]} items")

    # Apriori — provo mlxtend se pari, pastaj manual
    rules_df = None
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder

        # mlxtend kerkon liste listash
        transactions = []
        for _, row in df_t.iterrows():
            transactions.append([col for col in df_t.columns if row[col] == 1])

        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        df_encoded = pd.DataFrame(te_array, columns=te.columns_)

        freq_items = apriori(df_encoded, min_support=MIN_SUPPORT, use_colnames=True)
        rules_df   = association_rules(freq_items, metric='confidence',
                                        min_threshold=MIN_CONFIDENCE)
        rules_df   = rules_df[rules_df['lift'] >= MIN_LIFT].sort_values('lift', ascending=False)

        # Konverto frozenset → string
        rules_df['antecedents'] = rules_df['antecedents'].apply(lambda x: ' & '.join(sorted(x)))
        rules_df['consequents'] = rules_df['consequents'].apply(lambda x: ' & '.join(sorted(x)))
        print(f"  [mlxtend] Itemsets frekuente: {len(freq_items)}")
        print(f"  [mlxtend] Rules gjetur: {len(rules_df)}")

    except ImportError:
        print("  mlxtend nuk eshte instaluar — duke perdorur Apriori manual...")
        freq_items = apriori_manual(df_t, MIN_SUPPORT)
        rules_df   = generate_rules(freq_items, df_t, MIN_CONFIDENCE, MIN_LIFT)
        print(f"  [manual] Itemsets: {len(freq_items)}, Rules: {len(rules_df)}")

    if rules_df is None or len(rules_df) == 0:
        print("  Nuk u gjet asnje rule — provo me MIN_SUPPORT te ulet")
        return pd.DataFrame()

    # Shfaq top 10 rules me lift me te larte
    print(f"\n  Top 10 rules (sipas Lift):")
    print(f"  {'Antecedent':<35} {'Consequent':<12} {'Sup':>6} {'Conf':>6} {'Lift':>6}")
    print(f"  {'-'*70}")

    col_ant = 'antecedents' if 'antecedents' in rules_df.columns else 'antecedent'
    col_con = 'consequents' if 'consequents' in rules_df.columns else 'consequent'
    col_sup = 'support'
    col_conf = 'confidence'
    col_lift = 'lift'

    for _, r in rules_df.head(10).iterrows():
        print(f"  {str(r[col_ant]):<35} → {str(r[col_con]):<12} "
              f"{r[col_sup]:>6.3f} {r[col_conf]:>6.3f} {r[col_lift]:>6.3f}")

    _plot(rules_df, col_ant, col_con, col_conf, col_lift)
    return rules_df


def _plot(rules_df, col_ant, col_con, col_conf, col_lift):
    top = rules_df.head(15).copy().reset_index(drop=True)
    top['label'] = top[col_ant].str[:28] + ' → ' + top[col_con].str[:10]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Moduli 7 — Association Rules (Apriori)\n'
                 f'min_support={MIN_SUPPORT}, min_confidence={MIN_CONFIDENCE}, min_lift={MIN_LIFT}',
                 fontsize=12, fontweight='bold')

    # Scatter: Support vs Confidence (bubble = Lift)
    sc = axes[0].scatter(
        top[col_conf], top[col_lift],
        s=top[col_conf] * 400, alpha=0.65,
        c=range(len(top)), cmap='viridis', edgecolors='white'
    )
    axes[0].set_xlabel('Confidence')
    axes[0].set_ylabel('Lift')
    axes[0].set_title('Confidence vs Lift (madhesia = Support)')
    axes[0].axhline(1.0, color='gray', ls='--', lw=0.8, alpha=0.5)
    for i, row in top.head(5).iterrows():
        axes[0].annotate(row['label'][:30], (row[col_conf], row[col_lift]),
                         xytext=(5, 3), textcoords='offset points', fontsize=7)

    # Bar chart: Top 10 sipas Lift
    axes[1].barh(top['label'][:10][::-1], top[col_lift][:10][::-1],
                 color=C[0], alpha=0.85, edgecolor='white')
    axes[1].axvline(1.0, color='gray', ls='--', lw=0.8, label='Lift=1 (rastësi)')
    axes[1].set_xlabel('Lift')
    axes[1].set_title('Top 10 rules sipas Lift')
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '10_association.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ruajtur: {path}")
