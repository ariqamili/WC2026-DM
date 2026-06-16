"""
config.py — Konstantet dhe të dhënat e WC 2026

WC2026_GROUPS: Grupet ZYRTARE të FIFA World Cup 2026
  Burimi: shortimi zyrtar i FIFA
  Të gjitha 48 ekipet ✓ — validuar me assert më poshtë.

KUFIZIM METODOLOGJIK — ELO leakage:
  ELO-t aktuale (2024+) përdoren si features historike.
  Kjo krijon "future data leakage" kur vlerësojmë ndeshje të
  shkuara. Shënohet hapur si kufizim metodologjik në raport.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Ngjyrat ──────────────────────────────────────────
C = ['#378ADD', '#1D9E75', '#EF9F27', '#D85A30',
     '#7F77DD', '#D4537E', '#0F6E56', '#854F0B']
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.figsize': (13, 7),
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 11,
})

# ── Grupet ZYRTARE WC 2026 ────────────────────────────
# Burimi: FIFA World Cup 2026 Official Draw (Dhjetor 2025)
# 12 grupe × 4 ekipe = 48 ekipe — validuar me assert.
WC2026_GROUPS = {
    'A': ['Mexico',      'South Africa',           'South Korea',  'Czech Republic'],
    'B': ['Canada',      'Bosnia and Herzegovina', 'Qatar',        'Switzerland'],
    'C': ['Brazil',      'Morocco',                'Haiti',        'Scotland'],
    'D': ['United States','Paraguay',              'Turkey',       'Australia'],
    'E': ['Germany',     'Curacao',                'Ivory Coast',  'Ecuador'],
    'F': ['Netherlands', 'Japan',                  'Sweden',       'Tunisia'],
    'G': ['Belgium',     'Egypt',                  'Iran',         'New Zealand'],
    'H': ['Spain',       'Cape Verde',             'Saudi Arabia', 'Uruguay'],
    'I': ['France',      'Senegal',                'Iraq',         'Norway'],
    'J': ['Argentina',   'Algeria',                'Austria',      'Jordan'],
    'K': ['Portugal',    'DR Congo',               'Uzbekistan',   'Colombia'],
    'L': ['England',     'Croatia',                'Ghana',        'Panama'],
}

# ── Validim automatik ─────────────────────────────────
_all = [t for g in WC2026_GROUPS.values() for t in g]
assert len(_all) == 48,        f"Gabim: {len(_all)} ekipe, duhen 48!"
assert len(_all) == len(set(_all)), \
    f"Duplikat: {set(t for t in _all if _all.count(t) > 1)}"

WC_TEAMS = _all

# ── Aliases: emrat në dataset mund të ndryshojnë ─────
# results.csv mund t'i ketë ndryshe nga JSON i FIFA.
# Ky dict i mapëzon emrat FIFA → emrat e dataset-it.
# Përdoret në elo.py dhe module1 për lookup korrekt.
NAME_ALIASES = {
    # Emri në WC2026_GROUPS  : Emri në dataset (results.csv)
    # Vetëm mappings KU EMRAT JANË VËRTET TË NDRYSHËM
    'Bosnia and Herzegovina': 'Bosnia-Herzegovina',
    # Shënim: Turkey, Curacao, Ivory Coast, Cape Verde janë identikë
    # në të dyja — nuk kërkohet mapping.
}

def resolve(team_name):
    """Kthen emrin e ekipit siç është në dataset."""
    return NAME_ALIASES.get(team_name, team_name)


# ── Kandidatët Golden Boot ────────────────────────────
import pandas as pd

CANDIDATES = pd.DataFrame([
    {'player': 'Erling Haaland',    'team': 'Norway',      'age': 25, 'intl_goals': 37, 'intl_caps': 38,  'qual_goals': 16, 'club_goals': 27},
    {'player': 'Kylian Mbappé',     'team': 'France',      'age': 27, 'intl_goals': 55, 'intl_caps': 89,  'qual_goals': 9,  'club_goals': 25},
    {'player': 'Lautaro Martínez',  'team': 'Argentina',   'age': 27, 'intl_goals': 34, 'intl_caps': 67,  'qual_goals': 12, 'club_goals': 20},
    {'player': 'Harry Kane',        'team': 'England',     'age': 32, 'intl_goals': 68, 'intl_caps': 99,  'qual_goals': 9,  'club_goals': 22},
    {'player': 'Vinicius Jr',       'team': 'Brazil',      'age': 24, 'intl_goals': 26, 'intl_caps': 67,  'qual_goals': 8,  'club_goals': 24},
    {'player': 'Goncalo Ramos',     'team': 'Portugal',    'age': 23, 'intl_goals': 18, 'intl_caps': 30,  'qual_goals': 11, 'club_goals': 19},
    {'player': 'Phil Foden',        'team': 'England',     'age': 26, 'intl_goals': 15, 'intl_caps': 47,  'qual_goals': 5,  'club_goals': 22},
    {'player': 'Julian Alvarez',    'team': 'Argentina',   'age': 24, 'intl_goals': 22, 'intl_caps': 52,  'qual_goals': 8,  'club_goals': 21},
    {'player': 'Memphis Depay',     'team': 'Netherlands', 'age': 30, 'intl_goals': 44, 'intl_caps': 102, 'qual_goals': 9,  'club_goals': 15},
    {'player': 'Niclas Fullkrug',   'team': 'Germany',     'age': 32, 'intl_goals': 16, 'intl_caps': 28,  'qual_goals': 7,  'club_goals': 14},
    {'player': 'Bukayo Saka',       'team': 'England',     'age': 23, 'intl_goals': 18, 'intl_caps': 56,  'qual_goals': 6,  'club_goals': 18},
    {'player': 'Marcus Rashford',   'team': 'England',     'age': 28, 'intl_goals': 22, 'intl_caps': 62,  'qual_goals': 7,  'club_goals': 16},
    {'player': 'Richarlison',       'team': 'Brazil',      'age': 27, 'intl_goals': 29, 'intl_caps': 59,  'qual_goals': 7,  'club_goals': 12},
    {'player': 'Antoine Griezmann', 'team': 'France',      'age': 33, 'intl_goals': 48, 'intl_caps': 130, 'qual_goals': 5,  'club_goals': 14},
    {'player': 'Achraf Hakimi',     'team': 'Morocco',     'age': 26, 'intl_goals': 14, 'intl_caps': 75,  'qual_goals': 3,  'club_goals': 8},
    {'player': 'Kaoru Mitoma',      'team': 'Japan',       'age': 27, 'intl_goals': 15, 'intl_caps': 44,  'qual_goals': 5,  'club_goals': 14},
])

# ── Golden Boot historike (n=15, WC 1966-2022) ───────
# KUFIZIM: n=15 → RF është komponent mbështetës.
# Skori final dominohet nga faktorë domenorë (age_peak,
# form_factor, team_strength). Deklarohet hapur në raport:
# "Due to limited historical data (n=15), RF is used as
#  a supporting component alongside domain-driven factors."
GB_HISTORY = pd.DataFrame([
    {'goals_wc': 9,  'age': 24, 'goals_per_cap': 0.51, 'qual_goals': 5},   # Eusebio 1966
    {'goals_wc': 10, 'age': 24, 'goals_per_cap': 0.62, 'qual_goals': 8},   # G.Müller 1970
    {'goals_wc': 7,  'age': 27, 'goals_per_cap': 0.35, 'qual_goals': 5},   # Lato 1974
    {'goals_wc': 6,  'age': 24, 'goals_per_cap': 0.46, 'qual_goals': 6},   # Kempes 1978
    {'goals_wc': 6,  'age': 25, 'goals_per_cap': 0.40, 'qual_goals': 4},   # Rossi 1982
    {'goals_wc': 6,  'age': 25, 'goals_per_cap': 0.50, 'qual_goals': 6},   # Lineker 1986
    {'goals_wc': 6,  'age': 26, 'goals_per_cap': 0.38, 'qual_goals': 3},   # Schillaci 1990
    {'goals_wc': 6,  'age': 28, 'goals_per_cap': 0.38, 'qual_goals': 3},   # Stoichkov 1994
    {'goals_wc': 6,  'age': 29, 'goals_per_cap': 0.41, 'qual_goals': 4},   # Suker 1998
    {'goals_wc': 8,  'age': 25, 'goals_per_cap': 0.57, 'qual_goals': 8},   # Ronaldo 2002
    {'goals_wc': 5,  'age': 28, 'goals_per_cap': 0.52, 'qual_goals': 5},   # Klose 2006
    {'goals_wc': 5,  'age': 20, 'goals_per_cap': 0.33, 'qual_goals': 3},   # T.Müller 2010
    {'goals_wc': 6,  'age': 22, 'goals_per_cap': 0.28, 'qual_goals': 6},   # Rodriguez 2014
    {'goals_wc': 6,  'age': 24, 'goals_per_cap': 0.47, 'qual_goals': 5},   # Kane 2018
    {'goals_wc': 8,  'age': 23, 'goals_per_cap': 0.55, 'qual_goals': 7},   # Mbappe 2022
])

OUTPUT_DIR    = 'outputs'
DATA_PATH     = 'data/results.csv'

# Konfiguro shpejtësinë e Monte Carlo:
#   2_000 → ~1 min  (demo e shpejtë — default)
#   5_000 → ~3 min  (prezantim)
#  10_000 → ~7 min  (raport final)
N_SIMULATIONS = 2_000
