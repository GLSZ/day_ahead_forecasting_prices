"""Tableau de bord local des résultats (Streamlit + Plotly).

Lancement, depuis la racine du projet :
    streamlit run app/dashboard.py
Lit les tables Parquet d'une exécution (outputs/<run_id>/) ; par défaut la plus récente (outputs/LATEST).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# Palette catégorielle de référence (ordre fixe, validé pour la vision des couleurs) et encres de texte
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL, TEXT_2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "rgba(37,125,224,0.15)"
SEQ = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]   # rampe séquentielle (une teinte, clair -> foncé)
STATUS = {"PASS": "✅ PASS", "WARN": "⚠️ WARN", "FAIL": "⛔ FAIL", "N/A": "➖ N/A"}
MAX_SERIES = 3

st.set_page_config(page_title="Prix Day-Ahead - résultats", layout="wide")


# --------------------------------------------------------------------------------------------- données
def runs() -> list[str]:
    return sorted([p.name for p in OUT.iterdir() if p.is_dir() and (p / "predictions.parquet").exists()], reverse=True) if OUT.exists() else []


@st.cache_data(show_spinner="Chargement des résultats…")
def load(run_id: str) -> dict[str, pd.DataFrame]:
    d = OUT / run_id
    tables = {p.stem.removeprefix("report_"): pd.read_parquet(p) for p in d.glob("*.parquet")
              if p.stem not in ("clean_hourly",)}
    p = tables["predictions"]
    p["local"] = pd.to_datetime(p["delivery_datetime_local"].str[:19])
    p["date"] = p["local"].dt.normalize()
    p["hour"] = p["local"].dt.hour
    p["error"] = p["predicted_price_eur_mwh"] - p["actual_price_eur_mwh"]
    tables["summary"] = (d / "summary.txt").read_text(encoding="utf-8") if (d / "summary.txt").exists() else ""
    return tables


def layout(fig: go.Figure, title: str, y: str = "EUR/MWh", height: int = 380, x: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0, font=dict(size=15)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
                      font=dict(color=ACTUAL))
    fig.update_yaxes(title=y, gridcolor=GRID, zerolinecolor="#bbbbbb")
    fig.update_xaxes(title=x, gridcolor=GRID, showgrid=False)
    return fig


def color_map(models: list[str]) -> dict[str, str]:
    """La couleur suit le modèle (ordre fixe de la liste complète), jamais son rang dans la sélection."""
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}


# --------------------------------------------------------------------------------------------- interface
available = runs()
if not available:
    st.error("Aucun résultat trouvé dans outputs/. Lancez d'abord : `cd src && python -m dayahead.pipeline`")
    st.stop()
latest = (OUT / "LATEST").read_text().strip() if (OUT / "LATEST").exists() else available[0]
run_id = st.sidebar.selectbox("Exécution", available, index=available.index(latest) if latest in available else 0)
D = load(run_id)
P, M = D["predictions"], D["metrics"]
all_models = list(dict.fromkeys(M.model_name))
COLORS = color_map(all_models)
areas = sorted(P.market_area.unique())
val_mae = M.query("dataset == 'val' and market_area == 'ALL' and segment_type == 'all' and metric == 'mae'").set_index("model_name")["value"]
best = val_mae.idxmin()

st.sidebar.markdown(f"**Modèle retenu (validation)** : `{best}`")
area = st.sidebar.selectbox("Zone", areas)
default_models = [m for m in [best, "persistence_d1", f"{best}_roll" if not best.endswith("_roll") else best.removesuffix("_roll")]
                  if m in all_models][:MAX_SERIES]
models = st.sidebar.multiselect(f"Modèles (max {MAX_SERIES})", all_models, default=list(dict.fromkeys(default_models)),
                                max_selections=MAX_SERIES)
dataset = st.sidebar.radio("Jeu", ["test", "val"], horizontal=True)

tabs = st.tabs(["Synthèse", "Réel vs prévu", "Erreurs et biais", "Intervalles", "Explicabilité", "Fondamentaux et cohérence", "Qualité"])

# --------------------------------------------------------------------------------------------- 1. synthèse
with tabs[0]:
    st.subheader(f"Exécution {run_id}")
    allm = M.query("market_area == 'ALL' and segment_type == 'all'")
    piv = allm.pivot_table(index="model_name", columns=["metric", "dataset"], values="value")
    b = piv.loc[best]
    cov = D["coverage"].query("dataset == 'test' and market_area == 'ALL' and model_name == @best")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE validation", f"{b[('mae', 'val')]:.1f} €/MWh", help=f"Modèle {best}")
    c2.metric("MAE test", f"{b[('mae', 'test')]:.1f} €/MWh",
              delta=f"{b[('mae', 'test')] - piv.loc['persistence_d1', ('mae', 'test')]:+.1f} vs persistance J-1", delta_color="inverse")
    c3.metric("Biais test", f"{b[('bias', 'test')]:+.1f} €/MWh")
    cg = cov.set_index("method")["coverage_p10_p90_pct"]
    c4.metric("Couverture P10-P90 (test)", f"{cg.get('conforme glissant', np.nan):.0f} %", help="Cible 80 % - intervalles conformes glissants")

    tab = piv.reindex(columns=[("mae", "val"), ("mae", "test"), ("rmse", "test"), ("bias", "test"), ("r2", "test"),
                               ("neg_recall", "test"), ("peak_mae", "test")]).round(2)
    tab.columns = ["MAE val", "MAE test", "RMSE test", "biais test", "R² test", "rappel prix négatifs", "MAE pointe"]
    tab = tab.sort_values("MAE val")
    st.dataframe(tab, width="stretch")

    order = tab.index.tolist()
    fig = go.Figure()
    for i, ds in enumerate(["val", "test"]):
        v = piv[("mae", ds)].reindex(order)
        fig.add_bar(x=order, y=v, name=ds, marker_color=SERIES[i], marker_line=dict(color="white", width=2),
                    hovertemplate="%{x}<br>MAE " + ds + " : %{y:.1f} €/MWh<extra></extra>")
    st.plotly_chart(layout(fig, "MAE par modèle, validation et test (toutes zones)", height=360).update_layout(hovermode="closest"),
                    width="stretch")
    with st.expander("Résumé texte de l'exécution"):
        st.code(D["summary"])

# --------------------------------------------------------------------------------------------- 2. réel vs prévu
sel = P[(P.market_area == area) & (P.dataset == dataset)]
with tabs[1]:
    dmin, dmax = sel.date.min().date(), sel.date.max().date()
    start = st.date_input("Début", max(dmin, (pd.Timestamp(dmax) - pd.Timedelta(days=20)).date()), dmin, dmax)
    end = st.date_input("Fin", dmax, dmin, dmax)
    w = sel[(sel.date >= pd.Timestamp(start)) & (sel.date <= pd.Timestamp(end))]
    daily = st.toggle("Moyennes journalières", value=(pd.Timestamp(end) - pd.Timestamp(start)).days > 45)
    fig = go.Figure()
    for i, m in enumerate(models):
        g = w[w.model_name == m].sort_values("local")
        if daily:
            g = g.groupby("date", as_index=False).mean(numeric_only=True).rename(columns={"date": "local"})
        if i == 0:
            fig.add_scatter(x=g.local, y=g.prediction_p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=g.local, y=g.prediction_p10, fill="tonexty", fillcolor=BAND, line=dict(width=0),
                            name=f"P10-P90 {m}", hoverinfo="skip")
        if i == 0:
            fig.add_scatter(x=g.local, y=g.actual_price_eur_mwh, name="Prix réel", line=dict(color=ACTUAL, width=2),
                            hovertemplate="réel %{y:.1f}<extra></extra>")
        fig.add_scatter(x=g.local, y=g.predicted_price_eur_mwh, name=m, line=dict(color=COLORS[m], width=2),
                        hovertemplate=m + " %{y:.1f}<extra></extra>")
    st.plotly_chart(layout(fig, f"{area} - prix réel et prévu ({dataset})", height=460), width="stretch")
    st.caption("Bande : intervalle P10-P90 conforme glissant du premier modèle sélectionné.")

    if models:
        m0 = models[0]
        g = sel[sel.model_name == m0]
        lim = [min(g.actual_price_eur_mwh.min(), g.predicted_price_eur_mwh.min()), max(g.actual_price_eur_mwh.max(), g.predicted_price_eur_mwh.max())]
        fig = go.Figure(go.Scattergl(x=g.actual_price_eur_mwh, y=g.predicted_price_eur_mwh, mode="markers", name=m0,
                                     marker=dict(size=4, color=COLORS[m0], opacity=0.35),
                                     hovertemplate="réel %{x:.1f}<br>prévu %{y:.1f}<extra></extra>"))
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=TEXT_2, dash="dash", width=1), name="prévision parfaite")
        st.plotly_chart(layout(fig, f"{area} - réel vs prévu, {m0} ({dataset})", height=440, x="Prix réel (€/MWh)")
                        .update_layout(hovermode="closest").update_yaxes(title="Prix prévu (€/MWh)"), width="stretch")

# --------------------------------------------------------------------------------------------- 3. erreurs
with tabs[2]:
    e = P[(P.market_area == area) & P.model_name.isin(models)]
    st.markdown("**Biais mensuel** : un biais qui dérive dans le temps signale un changement de régime non capté.")
    mon = e.groupby([e.date.dt.to_period("M").dt.to_timestamp(), "model_name"]).agg(bias=("error", "mean"), mae=("error", lambda s: s.abs().mean())).reset_index()
    for metric, title in [("bias", "Biais mensuel (prévu - réel)"), ("mae", "MAE mensuelle")]:
        fig = go.Figure()
        for m in models:
            g = mon[mon.model_name == m]
            fig.add_scatter(x=g.date, y=g[metric], name=m, mode="lines+markers", line=dict(color=COLORS[m], width=2), marker=dict(size=8))
        if metric == "bias":
            fig.add_hline(y=0, line=dict(color=TEXT_2, width=1))
        split_start = P[P.dataset == "test"].date.min()
        fig.add_vline(x=split_start, line=dict(color=TEXT_2, dash="dot", width=1))
        fig.add_annotation(x=split_start, y=1, yref="paper", text="début du test", showarrow=False, xanchor="left", font=dict(color=TEXT_2))
        st.plotly_chart(layout(fig, f"{area} - {title}"), width="stretch")

    c1, c2 = st.columns(2)
    eh = e[e.dataset == dataset]
    hour = eh.groupby(["hour", "model_name"]).error.apply(lambda s: s.abs().mean()).reset_index()
    fig = go.Figure()
    for m in models:
        g = hour[hour.model_name == m]
        fig.add_scatter(x=g.hour, y=g.error, name=m, mode="lines+markers", line=dict(color=COLORS[m], width=2), marker=dict(size=8))
    c1.plotly_chart(layout(fig, f"MAE par heure locale ({dataset})", x="heure"), width="stretch")

    bins = [-np.inf, 0, 50, 100, 150, 200, np.inf]
    labels = ["< 0", "0-50", "50-100", "100-150", "150-200", "> 200"]
    eh = eh.assign(level=pd.cut(eh.actual_price_eur_mwh, bins, labels=labels))
    lev = eh.groupby(["level", "model_name"], observed=True).error.mean().reset_index()
    fig = go.Figure()
    for m in models:
        g = lev[lev.model_name == m]
        fig.add_bar(x=g.level.astype(str), y=g.error, name=m, marker_color=COLORS[m], marker_line=dict(color="white", width=2))
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1))
    c2.plotly_chart(layout(fig, f"Biais par niveau de prix réel ({dataset})", x="prix réel (€/MWh)").update_layout(hovermode="closest"),
                    width="stretch")
    st.caption("Un biais positif sur les prix bas et négatif sur les prix élevés = prévision qui écrase les extrêmes.")

    seg = M.query("dataset == @dataset and market_area == @area and segment_type == 'price_regime' and metric == 'mae'")
    st.markdown("**MAE par régime de prix (tous les modèles)**")
    st.dataframe(seg.pivot_table(index="model_name", columns="segment_value", values="value").round(1), width="stretch")

# --------------------------------------------------------------------------------------------- 4. intervalles
with tabs[3]:
    cov = D["coverage"]
    st.markdown("Cible : **80 %** des prix réels dans l'intervalle P10-P90. Statique = calibré une fois sur la validation ; "
                "conforme glissant = résidus des 28 derniers jours.")
    t = cov.query("dataset == @dataset and market_area in ['ALL', @area]").pivot_table(
        index="model_name", columns=["market_area", "method"], values=["coverage_p10_p90_pct", "mean_width_eur_mwh"]).round(1)
    st.dataframe(t, width="stretch")
    cm = D["coverage_monthly"]
    if models:
        m0 = st.selectbox("Modèle", models, key="covm")
        g = cm[cm.model_name == m0]
        fig = go.Figure()
        for i, meth in enumerate(["statique", "conforme glissant"]):
            h = g[g.method == meth]
            fig.add_scatter(x=h.delivery_date_local, y=h.coverage_pct, name=meth, mode="lines+markers",
                            line=dict(color=SERIES[i], width=2), marker=dict(size=8))
        fig.add_hline(y=80, line=dict(color=TEXT_2, dash="dash", width=1), annotation_text="cible 80 %", annotation_font_color=TEXT_2)
        st.plotly_chart(layout(fig, f"Couverture mensuelle P10-P90 - {m0} (toutes zones)", y="% des heures"), width="stretch")

# --------------------------------------------------------------------------------------------- 5. explicabilité
with tabs[4]:
    imp, smp = D.get("shap_importance", pd.DataFrame()), D.get("shap_sample", pd.DataFrame())
    if imp.empty:
        st.info("Aucun modèle LightGBM dans cette exécution.")
    else:
        opts = sorted(imp.model_name.unique())
        mname = st.selectbox("Modèle LightGBM", opts)
        zones = sorted(imp[imp.model_name == mname].area.unique())
        z = st.selectbox("Zone du modèle", zones, index=zones.index(area) if area in zones else 0)
        i = imp[(imp.model_name == mname) & (imp.area == z)].nlargest(20, "mean_abs_shap").iloc[::-1]
        fig = go.Figure(go.Bar(x=i.mean_abs_shap, y=i.feature, orientation="h", marker_color=SERIES[0],
                               hovertemplate="%{y}<br>moyenne |SHAP| %{x:.2f} €/MWh<extra></extra>"))
        st.plotly_chart(layout(fig, f"Importance SHAP - {mname} ({z}), 20 premières features", y=None, height=560, x="moyenne |SHAP| (€/MWh)")
                        .update_layout(hovermode="closest"), width="stretch")
        s = smp[(smp.model_name == mname) & (smp.area == z)]
        top = i.feature.tolist()[::-1][:12]
        s = s[s.feature.isin(top)]
        rng = np.random.default_rng(0)
        ypos = s.feature.map({f: k for k, f in enumerate(top[::-1])}) + rng.uniform(-0.3, 0.3, len(s))
        fig = go.Figure(go.Scattergl(x=s.shap, y=ypos, mode="markers",
                                     marker=dict(size=5, color=s.feature_value_norm, colorscale=SEQ, opacity=0.7,
                                                 colorbar=dict(title="valeur<br>(normalisée)", tickvals=[0, 1], ticktext=["basse", "haute"])),
                                     customdata=np.c_[s.feature, s.feature_value],
                                     hovertemplate="%{customdata[0]} = %{customdata[1]:.1f}<br>SHAP %{x:.2f}<extra></extra>"))
        fig.update_yaxes(tickvals=list(range(len(top))), ticktext=top[::-1])
        fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
        st.plotly_chart(layout(fig, "Effet de chaque feature (une ligne du test = un point)", y=None, height=560,
                               x="contribution SHAP à l'écart au prix moyen des 7 derniers jours (€/MWh)").update_layout(hovermode="closest"),
                        width="stretch")
        st.caption("Les modèles LightGBM prédisent l'écart à l'ancre (moyenne des 7 derniers jours) : les contributions expliquent cet écart.")
    coefs = D.get("linear_coefficients", pd.DataFrame())
    if not coefs.empty:
        st.markdown("**Coefficients standardisés des modèles linéaires (12 plus forts par zone)**")
        st.dataframe(coefs[coefs.market_area == area].round(2), width="stretch")

# --------------------------------------------------------------------------------------------- 6. fondamentaux
with tabs[5]:
    F = D.get("features_light", pd.DataFrame())
    if not F.empty:
        f = F[F.market_area == area]
        d = f.groupby("delivery_date_local").agg(price=("day_ahead_price_eur_mwh", "mean"), srmc=("srmc_ccgt_eur_mwh", "first"),
                                                 rl_share=("residual_load_fc_mw", "mean")).reset_index()
        fig = go.Figure()
        fig.add_scatter(x=d.delivery_date_local, y=d.price, name="Prix Day-Ahead moyen journalier", line=dict(color=ACTUAL, width=1.5))
        if d.srmc.notna().any():
            fig.add_scatter(x=d.delivery_date_local, y=d.srmc, name="Coût marginal CCGT (TTF/0,5 + 0,37 x EUA, D-2)",
                            line=dict(color=SERIES[1], width=2))
        st.plotly_chart(layout(fig, f"{area} - prix et coût marginal d'une centrale gaz", height=420), width="stretch")
        st.caption("Le prix suit le coût marginal du gaz quand le gaz est la technologie marginale : c'est la cause principale du biais "
                   "des modèles sans combustibles lors des hausses de prix.")
        h = f.dropna(subset=["residual_load_fc_mw", "day_ahead_price_eur_mwh"]).sample(n=min(8000, len(f)), random_state=0)
        fig = go.Figure(go.Scattergl(x=h.residual_load_fc_mw, y=h.day_ahead_price_eur_mwh, mode="markers",
                                     marker=dict(size=4, color=SERIES[0], opacity=0.3),
                                     hovertemplate="conso. résiduelle %{x:,.0f} MW<br>prix %{y:.1f}<extra></extra>"))
        st.plotly_chart(layout(fig, f"{area} - prix horaire vs consommation résiduelle prévue (échantillon)", x="consommation résiduelle prévue (MW)")
                        .update_layout(hovermode="closest"), width="stretch")

    st.markdown("**Tests de cohérence économique (test)**")
    et = D["economic_tests"].assign(status=lambda x: x.status.map(STATUS))
    only = st.toggle("Afficher seulement les tests non réussis", value=False)
    if only:
        et = et[~et.status.str.contains("PASS")]
    st.dataframe(et[et.market_area.isin([area, "ALL"])], width="stretch", hide_index=True)

# --------------------------------------------------------------------------------------------- 7. qualité
with tabs[6]:
    st.markdown("**Contrôles de qualité par zone (pas natif)**")
    st.dataframe(D["dq_summary"], width="stretch", hide_index=True)
    st.markdown("**Contrôle anti-fuite : disponibilité de chaque feature à la création de la prévision**")
    st.dataframe(D["leakage_report"], width="stretch", hide_index=True)
    st.markdown("**Modèles entraînés**")
    st.dataframe(D["model_info"], width="stretch", hide_index=True)
    st.markdown("**Découpage chronologique**")
    st.dataframe(D["split"], width="stretch", hide_index=True)
