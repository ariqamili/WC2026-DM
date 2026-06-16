"""
module2_classifier.py — Match Outcome Classifier

Parashikon Win / Draw / Loss duke kombinuar ELO ratings,
formën e fundit dhe avantazhin e fushës.

Strategjia e vlerësimit:
  - Nëse dataset ka ndeshje pas 2019 → Train:2000-2019 | Test:2020+
  - Nëse test set është bosh/i vogël (p.sh. dataset deri 2017) →
    5-Fold Cross-Validation mbi të gjithë dataset-in

KUFIZIM METODOLOGJIK (pranon-e hapur):
  ELO-t janë llogaritur nga i gjithë historiku (1872-2024+).
  Prandaj features e train/test përmbajnë informacion nga e ardhmja.
  Versioni korrekt do ngrinte ELO pas 2019 dhe do i përdorte
  vetëm për test set. Ky kufizim është i njohur dhe i deklaruar.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from config import C, OUTPUT_DIR

FEATURES      = ['elo_diff', 'form_diff', 'is_neutral', 'elo_home', 'elo_away']
TARGET_LABELS = ['Humb', 'Barazim', 'Fiton']
MIN_TEST_SIZE = 100   # ndeshje minimum për test set — nën këtë → CV


def build_dataset(df_matches, elo_dict):
    """
    Krijon dataset ML nga ndeshjet historike.
    Target: 0=humb home, 1=barazim, 2=fiton home.
    """
    team_form = defaultdict(list)
    records   = []

    for _, row in df_matches.sort_values('date').iterrows():
        h, a  = row['home_team'], row['away_team']
        elo_h = elo_dict.get(h, 1500)
        elo_a = elo_dict.get(a, 1500)
        fh    = np.mean(team_form[h][-5:]) if team_form[h] else 0.5
        fa    = np.mean(team_form[a][-5:]) if team_form[a] else 0.5

        records.append({
            'elo_diff':   elo_h - elo_a,
            'form_diff':  fh - fa,
            'is_neutral': int(bool(row.get('neutral', False))),
            'elo_home':   elo_h,
            'elo_away':   elo_a,
            'target': (2 if row['home_score'] > row['away_score']
                       else (1 if row['home_score'] == row['away_score'] else 0)),
        })

        if   row['home_score'] > row['away_score']: r_h, r_a = 1,   0
        elif row['home_score'] < row['away_score']: r_h, r_a = 0,   1
        else:                                       r_h, r_a = 0.5, 0.5
        team_form[h].append(r_h)
        team_form[a].append(r_a)

    return pd.DataFrame(records)


def run(df_matches, elo_dict):
    """
    Trajnon 3 modele. Kthen modelin kryesor + metrikat.

    LEAKAGE HANDLING:
      ELO-t janë llogaritur nga i gjithë historiku (deri 2024+).
      Kjo do të thotë features e train/test kanë informacion "nga e ardhmja".

      Partial fix implementuar:
        - Train mask: 2000-2019 (siç duhet)
        - Test mask: 2020+ (siç duhet)
        - ELO: i njëjtë për të dyja (leakage i njohur, deklaruar)

      Fix i plotë do kërkonte: compute_elo(df[df.year<=2019]) për train,
      dhe compute_elo(df[df.year<=test_year]) për çdo ndeshje test.
      Kompleksitet O(n²) — jashtë scope-it të këtij projekti.

      Fallback automatik:
        Nëse dataset nuk ka ndeshje post-2019 (p.sh. version 2017),
        kalon në 5-Fold CV mbi të gjithë dataset-in.
    """
    df_modern = df_matches[df_matches['year'] >= 2000].copy().reset_index(drop=True)
    df_ml     = build_dataset(df_modern, elo_dict)

    X      = df_ml[FEATURES].values
    y      = df_ml['target'].values
    years  = df_modern['year'].values

    # FIX: zëvendëso NaN me 0 (safety net — NaN vjen nga ELO i papastër)
    # Shkaku rrënjësor: 144 ndeshje me rezultate null → ELO propagates NaN
    # Zgjidhja e plotë: compute_elo() tani i kalon ato rreshta (elo.py)
    # Kjo është shtresë mbrojtëse shtesë
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"  [!] {nan_count} vlera NaN në features → zëvendësohen me 0")
        X = np.nan_to_num(X, nan=0.0)

    # ── Vendos strategjinë e vlerësimit ───────────────
    train_mask = years <= 2019
    test_mask  = ~train_mask
    n_test     = test_mask.sum()

    use_cv = n_test < MIN_TEST_SIZE

    if use_cv:
        print(f"  [!] Test set: {n_test} ndeshje (< {MIN_TEST_SIZE})")
        print("  ↳ Fallback: 5-Fold Stratified Cross-Validation")
        X_train, y_train = X, y
        X_test,  y_test  = None, None
    else:
        print(f"  Train: {train_mask.sum():,} ndeshje (2000–2019)")
        print(f"  Test:  {n_test:,} ndeshje (2020+)")
        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

    # ── Tre modele ─────────────────────────────────────
    # n_jobs=-1: përdor të gjitha bërthamat e CPU → 2-3× më i shpejtë
    # n_estimators ulur (100/80) për shpejtësi demo; rrit për raport final
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100,
                                                       min_samples_leaf=5,
                                                       n_jobs=-1, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=80,
                                                           learning_rate=0.05,
                                                           random_state=42),
    }

    skf         = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc_results = {}

    for name, mdl in models.items():
        cv_scores = cross_val_score(mdl, X_train, y_train, cv=skf)
        mdl.fit(X_train, y_train)

        if use_cv:
            acc = cv_scores.mean()
            label = "CV"
        else:
            acc = accuracy_score(y_test, mdl.predict(X_test))
            label = "Acc"

        acc_results[name] = {'acc': acc, 'cv': cv_scores.mean(), 'std': cv_scores.std()}
        print(f"  {name:<25s}  {label}={acc:.3f}  CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}")

    best_name  = max(acc_results, key=lambda n: acc_results[n]['acc'])
    best_model = models[best_name]
    print(f"  ✓ Modeli kryesor: {best_name}  ({acc_results[best_name]['acc']:.1%})")

    _plot(best_model, best_name, X_test, y_test, acc_results, use_cv)
    return best_model, best_name, acc_results


def _plot(best_model, best_name, X_test, y_test, acc_results, use_cv):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    title = 'Moduli 2 — Match Outcome Classifier'
    if use_cv:
        title += '\n(5-Fold CV — dataset pa ndeshje post-2019)'
    fig.suptitle(title, fontsize=12, fontweight='bold')

    if use_cv or X_test is None or len(X_test) == 0:
        # Trego CV scores si bars në vend të confusion matrix
        names = list(acc_results.keys())
        cvs   = [acc_results[n]['cv'] for n in names]
        stds  = [acc_results[n]['std'] for n in names]
        axes[0].bar(names, cvs, yerr=stds, color=C[:3], alpha=0.85,
                    edgecolor='white', capsize=6)
        axes[0].set(ylim=(0.3, 0.8), ylabel='CV Accuracy (5-Fold)',
                    title='Cross-Validation Scores (±std)')
        for i, (cv, std) in enumerate(zip(cvs, stds)):
            axes[0].text(i, cv + std + 0.01, f'{cv:.3f}', ha='center', fontweight='bold')
    else:
        ConfusionMatrixDisplay.from_estimator(
            best_model, X_test, y_test,
            display_labels=TARGET_LABELS, colorbar=False,
            ax=axes[0], cmap='Blues')
        axes[0].set_title(f'Confusion Matrix — {best_name}', fontweight='bold')

    # Bar chart krahasimi
    names = list(acc_results.keys())
    accs  = [acc_results[n]['acc'] for n in names]
    axes[1].bar(names, accs, color=C[:3], alpha=0.85, edgecolor='white')
    axes[1].set(ylim=(0.3, 0.8), ylabel='Accuracy', title='Krahasimi i modeleve')
    for i, a in enumerate(accs):
        axes[1].text(i, a + 0.005, f'{a:.3f}', ha='center', fontweight='bold')

    # Nota metodologjike
    note = ('[!] ELO features llogaritur nga i gjithë historiku — data leakage i njohur '
            '(shënohet si kufizim metodologjik)')
    fig.text(0.5, -0.02, note, ha='center', fontsize=8.5, color='gray', style='italic')

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, '04_classifier.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Ruajtur: {path}")
