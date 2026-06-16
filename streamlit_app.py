"""
streamlit_app.py — FIFA WC 2026 Data Mining Dashboard
======================================================
Dashboard interaktiv që lexon outputs/summary.json të gjeneruar
nga main.py — 100% dinamik, asnjë vlerë e hardkoduar.

Ekzekuto fillimisht:  python main.py
Pastaj:               streamlit run streamlit_app.py
"""
import streamlit as st
import os, json
import pandas as pd
from PIL import Image

# ── Konfigurimi ──────────────────────────────────────────────
st.set_page_config(
    page_title="FIFA WC 2026 — DM Analytics",
    layout="wide",
    page_icon="⚽"
)

SUMMARY_PATH = "outputs/summary.json"
OUTPUTS_DIR  = "outputs"

# ── Ngarkimi i të dhënave ─────────────────────────────────────
@st.cache_data
def load_summary():
    if not os.path.exists(SUMMARY_PATH):
        return None
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        return json.load(f)

data = load_summary()

# ── Header ───────────────────────────────────────────────────
st.title("⚽ FIFA World Cup 2026 — Data Mining Analytics System")
st.markdown("**Projekti Final i Data Mining — SEEU 2025/2026**")

if data is None:
    st.error("⚠️ `outputs/summary.json` nuk u gjet. Ekzekuto fillimisht `python main.py`.")
    st.stop()

meta = data.get("meta", {})
st.caption(f"Gjeneruar: {meta.get('generated_at','—')}  |  "
           f"Simulime Monte Carlo: {meta.get('n_simulations', 2000):,}")

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("Navigimi")
page = st.sidebar.radio("Zgjidh seksionin:", [
    "📊 Dashboard Kryesor",
    "📈 Vizualizimet",
    "🔮 Parashikime Grupore",
    "🛤️ Route Statistikore",
    "🏆 Golden Boot",
    "🔗 Association Rules",
    "🏗️ Data Warehouse",
    "📋 Rezymeja",
])
st.sidebar.markdown("---")
st.sidebar.subheader("Si ta ekzekutosh")
st.sidebar.code("python main.py", language="bash")
st.sidebar.code("streamlit run streamlit_app.py", language="bash")

# ══════════════════════════════════════════════════════════════
# 1. DASHBOARD KRYESOR
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard Kryesor":
    st.header("📊 Rezultatet Kryesore")

    eda  = data.get("eda", {})
    elo  = data.get("elo_top3", [])
    clf  = data.get("classifier", {})
    mc   = data.get("monte_carlo", {})
    gb   = data.get("golden_boot", {})
    ups  = data.get("upsets", {})

    # Row 1 — KPI metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", f"{eda.get('total_matches', 0):,} ndeshje",
              f"{eda.get('period_start')}–{eda.get('period_end')}")
    c2.metric("Top ELO",
              f"{elo[0]['team'] if elo else '—'} {int(elo[0]['elo']) if elo else ''}",
              "ELO rating sistematik")
    c3.metric("Classifier Accuracy",
              f"{clf.get('accuracy', 0)*100:.1f}%",
              f"CV: {clf.get('cv_score', 0)*100:.1f}% ± {clf.get('cv_std', 0):.3f}")
    mc_top = mc.get('top15', [])
    c4.metric("Favorit MC",
              f"{mc_top[0]['team']} {mc_top[0]['probability']}%" if mc_top else '—',
              f"{meta.get('n_simulations', 2000):,} simulime")

    st.markdown("---")

    # Row 2 — ELO top 3 + Monte Carlo top 5
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("🏅 Top 3 ELO Ratings")
        medals = ["🥇","🥈","🥉"]
        for i, e in enumerate(elo[:3]):
            st.write(f"{medals[i]} **{e['team']}** — {int(e['elo'])}")

    with col_b:
        st.subheader("🎯 Monte Carlo — Top 5 Favorit")
        mc_top5 = mc.get("top15", [])[:5]
        for i, t in enumerate(mc_top5, 1):
            bar = "█" * int(t['probability'] / 2)
            st.write(f"**{i}. {t['team']}** {bar} {t['probability']}%")

    st.markdown("---")

    # Row 3 — Golden Boot + Upset
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("🏆 Golden Boot — Top 3")
        for i, p in enumerate(gb.get("top10", [])[:3], 1):
            st.write(f"**{i}. {p['player']}** ({p['team']}) — score: {p['score']}")

    with col_d:
        st.subheader("⚠️ Grupi me Risk Upset")
        st.error(
            f"**Grupi {ups.get('highest_risk_group','?')}** — "
            f"{', '.join(ups.get('highest_risk_teams', []))}\n\n"
            f"Upset rate historike: **{ups.get('upset_rate', 0)}%** "
            f"({ups.get('upset_count',0)}/{ups.get('total_wc_matches',0)} ndeshje WC)"
        )

    st.markdown("---")

    # Row 4 — Model Comparison
    st.subheader("📊 Krahasimi i Modeleve (Classifier)")
    models = clf.get("all_models", [])
    if models:
        df_models = pd.DataFrame(models)
        df_models.columns = ["Modeli", "Accuracy", "CV Score", "CV Std"]
        df_models["Accuracy"] = df_models["Accuracy"].apply(lambda x: f"{x*100:.1f}%")
        df_models["CV Score"] = df_models["CV Score"].apply(lambda x: f"{x*100:.1f}%")
        df_models["CV Std"]   = df_models["CV Std"].apply(lambda x: f"±{x:.3f}")

        def highlight_best(row):
            if row["Modeli"] == clf.get("best_model"):
                return ["background-color:#1A3A1A; color:#90EE90; font-weight:bold"] * 4
            return [""] * 4

        st.dataframe(df_models.style.apply(highlight_best, axis=1),
                     use_container_width=True, hide_index=True)
        st.caption(f"Modeli i zgjedhur: **{clf.get('best_model')}** — "
                   f"accuracy {clf.get('accuracy',0)*100:.1f}%")

# ══════════════════════════════════════════════════════════════
# 2. VIZUALIZIMET
# ══════════════════════════════════════════════════════════════
elif page == "📈 Vizualizimet":
    st.header("📈 Grafikat e Projektit")

    viz = {
        "EDA — Exploratory Data Analysis":  "01_eda.png",
        "ELO Ratings":                       "02_elo.png",
        "Team DNA Clustering":               "03_clustering.png",
        "Match Outcome Classifier":          "04_classifier.png",
        "Golden Boot Prediction":            "05_golden_boot.png",
        "Monte Carlo Simulation":            "06_monte_carlo.png",
        "Upset / Giant Killer Detector":     "07_upsets.png",
        "Group Stage Predictions":           "08_group_predictions.png",
        "Data Warehouse OLAP":               "09_data_warehouse.png",
        "Association Rules (Apriori)":       "10_association.png",
    }

    choice = st.selectbox("Zgjidh grafikën:", list(viz.keys()))
    path   = os.path.join(OUTPUTS_DIR, viz[choice])

    if os.path.exists(path):
        st.image(Image.open(path), use_container_width=True)
    else:
        st.warning(f"Grafiku nuk u gjet: `{path}`. Ekzekuto `python main.py`.")

# ══════════════════════════════════════════════════════════════
# 3. PARASHIKIME GRUPORE
# ══════════════════════════════════════════════════════════════
elif page == "🔮 Parashikime Grupore":
    st.header("🔮 Parashikimet e Fazës Grupore")
    st.caption("72 ndeshje — probabilitetet P(fitore) nga ELO ratings")

    groups = data.get("predictions", {}).get("groups", {})

    if not groups:
        st.warning("Të dhënat e parashikimeve nuk u gjetën. Ekzekuto `python main.py`.")
    else:
        group_names = sorted(groups.keys())
        col1, col2 = st.columns([1, 3])

        with col1:
            selected = st.selectbox("Grupi:", group_names)

        with col2:
            st.write(f"**{selected}** — {len(groups[selected])} ndeshje")

        matches = groups.get(selected, [])
        if matches:
            df = pd.DataFrame(matches)
            df.columns = ["Ekipi 1", "Ekipi 2", "P(1)%", "Barazim%", "P(2)%", "Parashikim"]

            # Shto ikonë te kolona Parashikim
            def add_icon(row):
                if row["Parashikim"] == row["Ekipi 1"]:
                    return ["background-color:#1A3A1A; color:#90EE90; font-weight:bold"] * 6
                elif row["Parashikim"] == row["Ekipi 2"]:
                    return ["background-color:#3A1A1A; color:#FFB6B6; font-weight:bold"] * 6
                else:
                    return ["background-color:#2A2A1A; color:#FFFAAA; font-weight:bold"] * 6

            st.dataframe(df.style.apply(add_icon, axis=1),
                         use_container_width=True, hide_index=True)

        # Statistika të shpejta
        all_matches = [m for g in groups.values() for m in g]
        total  = len(all_matches)
        pred_h = sum(1 for m in all_matches if m['predicted'] == m['team1'])
        pred_a = sum(1 for m in all_matches if m['predicted'] == m['team2'])
        pred_d = total - pred_h - pred_a

        st.markdown("---")
        st.caption(f"Totali 72 ndeshje: {pred_h} fitore ekipi 1 | {pred_d} barazime | {pred_a} fitore ekipi 2")

# ══════════════════════════════════════════════════════════════
# 4. ROUTE STATISTIKORE
# ══════════════════════════════════════════════════════════════
elif page == "🛤️ Route Statistikore":
    st.header("🛤️ Route Statistikore (Monte Carlo)")
    st.caption(f"Bazuar mbi {meta.get('n_simulations', 2000):,} simulime të bracket-it real FIFA")

    routes = data.get("routes", {})
    mc_top = [t['team'] for t in data.get("monte_carlo", {}).get("top15", [])[:5]]

    if not routes:
        st.warning("Të dhënat e route-ve nuk u gjetën. Ekzekuto `python main.py`.")
    else:
        team = st.selectbox("Zgjidh ekipin:", list(routes.keys()))
        route_data = routes.get(team, [])

        if route_data:
            df = pd.DataFrame(route_data)
            df.columns = ["Faza", "Probabiliteti (%)", "Kundërstari më shpesh"]

            # Bar chart
            chart_data = df[df["Probabiliteti (%)"] > 0].set_index("Faza")["Probabiliteti (%)"]
            st.bar_chart(chart_data)

            st.dataframe(df, use_container_width=True, hide_index=True)

            # Gjasa kampion
            champion_row = [r for r in route_data if r.get('stage') == 'KAMPION']
            if champion_row:
                pct = champion_row[0]['probability']
                if pct >= 10:
                    st.success(f"🏆 {team} ka **{pct}%** shanse të fitojë turneun!")
                elif pct >= 5:
                    st.info(f"🎯 {team} ka **{pct}%** shanse të fitojë turneun.")
                else:
                    st.write(f"📊 {team} ka **{pct}%** shanse të fitojë turneun.")

# ══════════════════════════════════════════════════════════════
# 5. GOLDEN BOOT
# ══════════════════════════════════════════════════════════════
elif page == "🏆 Golden Boot":
    st.header("🏆 Golden Boot Prediction")
    st.caption("RF Regressor + faktorë domenorë + advancement factor nga Monte Carlo")

    gb = data.get("golden_boot", {}).get("top10", [])

    if not gb:
        st.warning("Të dhënat e Golden Boot nuk u gjetën. Ekzekuto `python main.py`.")
    else:
        df = pd.DataFrame(gb)
        df.columns = ["Lojtari", "Skuadra", "Gola Ndërkombëtare", "Score"]

        # Shto kolona medalje
        medals = []
        for i in range(len(df)):
            if   i == 0: medals.append("🥇")
            elif i == 1: medals.append("🥈")
            elif i == 2: medals.append("🥉")
            else:        medals.append(f"{i+1}")
        df.insert(0, "#", medals)

        def highlight_top(row):
            idx = row.name
            if idx == 0:
                return ["background-color:#7D6008; color:white; font-weight:bold"] * 5
            if idx == 1:
                return ["background-color:#4A4A5A; color:white; font-weight:bold"] * 5
            if idx == 2:
                return ["background-color:#6B3A2A; color:white; font-weight:bold"] * 5
            return ["color:white"] * 5

        st.dataframe(df.style.apply(highlight_top, axis=1),
                     use_container_width=True, hide_index=True)

        st.markdown("---")
        st.caption("Formula: `RF(age, goals_per_cap, qual_goals) × age_factor × recency × form × team_strength × goals_scale × advancement_factor`")

# ══════════════════════════════════════════════════════════════
# 6. ASSOCIATION RULES
# ══════════════════════════════════════════════════════════════
elif page == "🔗 Association Rules":
    st.header("🔗 Association Rules — Apriori")

    assoc = data.get("association", {})
    rules = assoc.get("top_rules", [])

    c1, c2 = st.columns(2)
    c1.metric("Rules gjetur", assoc.get("total_rules", "—"))
    c2.metric("Top Lift", assoc.get("top_lift", "—"))

    if rules:
        df = pd.DataFrame(rules)
        df.columns = ["Antecedent", "Consequent", "Support", "Confidence", "Lift"]
        df = df.sort_values("Lift", ascending=False)
        st.dataframe(df.style.background_gradient(subset=["Lift"], cmap="YlGn"),
                     use_container_width=True, hide_index=True)
    else:
        st.warning("Ekzekuto `python main.py` për Association Rules.")

    st.image(os.path.join(OUTPUTS_DIR, "10_association.png"), use_container_width=True)

# ══════════════════════════════════════════════════════════════
# 7. DATA WAREHOUSE
# ══════════════════════════════════════════════════════════════
elif page == "🏗️ Data Warehouse":
    st.header("🏗️ Data Warehouse — Star Schema + OLAP")

    dw = data.get("data_warehouse", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("fact_matches",     f"{dw.get('fact_matches', 0):,}")
    c2.metric("dim_teams",        f"{dw.get('dim_teams', 0):,}")
    c3.metric("dim_dates",        f"{dw.get('dim_dates', 0):,}")
    c4.metric("dim_tournaments",  f"{dw.get('dim_tournaments', 0):,}")

    st.image(os.path.join(OUTPUTS_DIR, "09_data_warehouse.png"), use_container_width=True)

    # Schema diagram
    st.markdown("""
    **Star Schema:**
    ```
           dim_dates
               |
    dim_teams —+— fact_matches —+— dim_tournaments
    ```
    """)

# ══════════════════════════════════════════════════════════════
# 8. REZYMEJA
# ══════════════════════════════════════════════════════════════
elif page == "📋 Rezymeja":
    st.header("📋 Rezymeja Finale")

    eda = data.get("eda", {})
    clf = data.get("classifier", {})
    mc  = data.get("monte_carlo", {})
    gb  = data.get("golden_boot", {})
    ups = data.get("upsets", {})
    ass = data.get("association", {})
    dw  = data.get("data_warehouse", {})

    st.markdown(f"""
| Moduli | Teknika | Rezultati kryesor |
|--------|---------|-------------------|
| **[0] EDA** | Statistika deskriptive | {eda.get('total_matches',0):,} ndeshje, {eda.get('period_start')}–{eda.get('period_end')} |
| **[1] Clustering** | K-Means + PCA | 5 klastere të ekipeve WC 2026 |
| **[2] Classifier** | {clf.get('best_model','LR')} | Accuracy: {clf.get('accuracy',0)*100:.1f}%, CV: {clf.get('cv_score',0)*100:.1f}% |
| **[3] Golden Boot** | RF Regressor + heuristikë | #{1}: {gb['top10'][0]['player'] if gb.get('top10') else '—'} |
| **[4] Monte Carlo** | Simulim turneuri ({meta.get('n_simulations',2000):,}×) | Favorit: {mc['top15'][0]['team'] if mc.get('top15') else '—'} {mc['top15'][0]['probability'] if mc.get('top15') else ''}% |
| **[5] Upsets** | Outlier / Anomali | Grup {ups.get('highest_risk_group','?')} — {ups.get('upset_rate',0)}% upset rate |
| **[6] Predictions** | Klasifikim aplikuar | 72 ndeshje grupore + 5 route |
| **[7] Association** | Apriori (mlxtend) | {ass.get('total_rules','—')} rules, Lift max {ass.get('top_lift','—')} |
| **[DW] Data Warehouse** | Star Schema + OLAP | {dw.get('fact_matches',0):,} ndeshje, SQLite |
    """)

    st.markdown("---")
    st.caption(f"Gjeneruar: {meta.get('generated_at','—')} | Dataset: Kaggle (martj42)")

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.caption("FIFA WC 2026 Data Mining Analytics System — SEEU Computer Science 2025/2026")