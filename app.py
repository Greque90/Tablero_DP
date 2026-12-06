"""Tablero de diálisis peritoneal: peritonitis y drop out.
Lee PLANILLA_DE_CONTROL_corregida.xlsx (hojas Pacientes, Cateteres, Episodios)
o un archivo subido por la persona usuaria. No muestra nombres: solo ID."""
from datetime import date, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2, poisson

ARCHIVO = "PLANILLA_DE_CONTROL_corregida.xlsx"
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
POSITIVAS = {"Trasplante", "Recuperación de función renal", "Transferencia a otro centro"}

st.set_page_config(page_title="Tablero DP · Peritonitis y drop out", page_icon="🩺", layout="wide")


@st.cache_data(show_spinner=False)
def cargar(fuente):
    f = lambda h: pd.read_excel(fuente, sheet_name=h)
    pac, cat, epi = f("Pacientes"), f("Cateteres"), f("Episodios")
    pac.columns = ["id", "nombre", "ingreso", "egreso", "causa", "detalle", "reingreso", "incluir", "estado", "anios", "obs"]
    cat.columns = ["id_cat", "id", "marca", "forma", "colocacion", "retiro", "motivo", "incluir", "fin"]
    epi = epi.iloc[:, :13]
    epi.columns = ["id_ev", "id", "fecha", "anio", "mes", "tipo", "germen_txt", "germen", "grupo", "id_cat", "antig", "esquema", "desenlace"]
    for d, cols in ((pac, ["ingreso", "egreso", "reingreso"]), (cat, ["colocacion", "retiro"]), (epi, ["fecha"])):
        for c in cols:
            d[c] = pd.to_datetime(d[c], errors="coerce")
    epi = epi.dropna(subset=["fecha", "id"]).copy()
    cat = cat.dropna(subset=["id_cat"]).copy()
    pac = pac.dropna(subset=["id"]).drop(columns=["nombre"])  # el tablero no usa nombres
    return pac, cat, epi


def dias_en_riesgo(cat, ini, fin, corte):
    """Días-paciente de los catéteres incluidos dentro de [ini, fin) con tope en la fecha de corte."""
    c = cat[(cat["incluir"] == "SI") & cat["colocacion"].notna()].copy()
    c["f"] = c["retiro"].fillna(pd.Timestamp(corte))
    a = c["colocacion"].clip(lower=pd.Timestamp(ini))
    b = c["f"].clip(upper=pd.Timestamp(fin))
    return ((b - a).dt.days.clip(lower=0)).sum()


def ic95(x, pa):
    if pa <= 0:
        return np.nan, np.nan
    lo = chi2.ppf(0.025, 2 * x) / 2 / pa if x > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (x + 1)) / 2 / pa
    return lo, hi


# ---------- Fuente de datos ----------
st.sidebar.title("🩺 Tablero DP")
subida = st.sidebar.file_uploader("Cargar planilla (.xlsx)", type="xlsx", help="Si no subís nada, se usa la planilla corregida incluida.")
try:
    pac, cat, epi = cargar(subida if subida else ARCHIVO)
except Exception as e:  # noqa: BLE001
    st.error(f"No pude leer la planilla: {e}")
    st.stop()

anios = sorted(epi["fecha"].dt.year.unique())
anio = st.sidebar.selectbox("Año", anios, index=len(anios) - 1)
ultimo = epi.loc[epi["fecha"].dt.year == anio, "fecha"].max()
corte = st.sidebar.date_input("Fecha de corte", value=date(anio, 11, 30) if anio == 2026 else date(anio, 12, 31),
                              help="Último día con datos cargados; limita los pacientes-año.")
meta = st.sidebar.number_input("Meta (episodios/paciente-año)", value=0.5, step=0.1)
marcas = st.sidebar.multiselect("Marca de catéter", sorted(cat["marca"].dropna().unique()), default=sorted(cat["marca"].dropna().unique()))

ini, fin = pd.Timestamp(anio, 1, 1), pd.Timestamp(min(date(anio, 12, 31), corte)) 
fin_excl = pd.Timestamp(anio + 1, 1, 1)
cat_f = cat[cat["marca"].isin(marcas)]
per = epi[(epi["tipo"] == "Peritonitis") & (epi["fecha"] >= ini) & (epi["fecha"] <= fin) & epi["id_cat"].isin(cat_f["id_cat"])].copy()
dias = dias_en_riesgo(cat_f, ini, fin_excl, corte)
pa = dias / 365
n = len(per)
tasa = n / pa if pa else np.nan
lo, hi = ic95(n, pa)

st.title(f"Diálisis peritoneal · Peritonitis y drop out {anio}")
st.caption(f"Pacientes-año calculados hasta el {corte:%d/%m/%Y}. Los episodios se codificaron desde texto libre: validar con el equipo clínico.")

# ---------- Indicadores ----------
sin_dato = (per["grupo"] == "Sin dato").mean() if n else np.nan
N1 = int(((pac["incluir"] == "SI") & (pac["ingreso"] < ini) & ~(pac["egreso"] < ini)).sum())
N2 = int(((pac["incluir"] == "SI") & (pac["ingreso"] >= ini) & (pac["ingreso"] < fin_excl)).sum() + ((pac["reingreso"] >= ini) & (pac["reingreso"] < fin_excl)).sum())
eg = pac[(pac["incluir"] == "SI") & (pac["egreso"] >= ini) & (pac["egreso"] < fin_excl)]
N3 = len(eg)
ptr = N1 + 0.5 * N2 - 0.5 * N3
drop = N3 / ptr if ptr > 0 else np.nan

c = st.columns(5)
c[0].metric("Tasa de peritonitis", f"{tasa:.2f}" if pa else "—", f"IC95 % {lo:.2f}–{hi:.2f}", delta_color="off")
c[1].metric("Episodios", n, f"{pa:.1f} pacientes-año", delta_color="off")
c[2].metric("Un episodio cada", f"{pa * 12 / n:.0f} meses-paciente" if n else "—")
c[3].metric("Drop out total", f"{drop:.1%}" if ptr > 0 else "—", f"{N3} egresos / {ptr:.0f} en riesgo", delta_color="off")
c[4].metric("Sin germen informado", f"{sin_dato:.0%}" if n else "—", "calidad del registro", delta_color="off")
if pa:
    (st.success if tasa <= meta else st.warning)(
        f"Tasa {tasa:.2f} {'dentro de' if tasa <= meta else 'por encima de'} la meta de {meta:.2f} episodios por paciente-año.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Tendencia y cluster", "Microbiología", "Catéter", "Drop out", "Calidad de datos"])

# ---------- Tendencia ----------
with tab1:
    rows = []
    for m in range(1, 13):
        a, b = pd.Timestamp(anio, m, 1), pd.Timestamp(anio + (m == 12), m % 12 + 1, 1)
        d = dias_en_riesgo(cat_f, a, b, corte)
        k = int(((per["fecha"] >= a) & (per["fecha"] < b)).sum())
        rows.append((MESES[m - 1], k, d, k / (d / 365) if d else np.nan))
    mes = pd.DataFrame(rows, columns=["Mes", "Episodios", "Días-paciente", "Tasa anualizada"])
    media = mes.loc[mes["Días-paciente"] > 0, "Episodios"].mean()
    fig = go.Figure()
    fig.add_bar(x=mes["Mes"], y=mes["Episodios"], name="Episodios",
                marker_color=["#c0392b" if v >= max(3, media * 2.5) else "#2f6fbb" for v in mes["Episodios"]])
    fig.add_scatter(x=mes["Mes"], y=mes["Tasa anualizada"], name="Tasa anualizada", yaxis="y2", mode="lines+markers", line=dict(color="#d98a1c"))
    fig.add_hline(y=media, line_dash="dot", annotation_text=f"media {media:.1f}")
    fig.update_layout(height=380, yaxis=dict(title="Episodios"), yaxis2=dict(title="Episodios/pac.-año", overlaying="y", side="right"),
                      margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width='stretch')
    pico = mes.loc[mes["Episodios"].idxmax()]
    if pico["Episodios"] >= 3 and media > 0:
        p = 1 - poisson.cdf(pico["Episodios"] - 1, media)
        st.info(f"Pico en **{pico['Mes']}**: {int(pico['Episodios'])} episodios. Con la media mensual ({media:.1f}), la probabilidad de ver tantos o más en un mes es ≈ {p:.1%}.")
    # ventana móvil de 14 días con más episodios
    f = per["fecha"].sort_values().reset_index(drop=True)
    if len(f) >= 3:
        mejor = max(((f[(f >= x) & (f < x + timedelta(days=14))].count(), x) for x in f), key=lambda t: t[0])
        lam = n / 365 * 14 * (365 / max(((fin - ini).days + 1), 1)) if n else 0
        pw = 1 - poisson.cdf(mejor[0] - 1, n * 14 / ((fin - ini).days + 1))
        if mejor[0] >= 3:
            st.warning(f"Ventana de 14 días con más episodios: {mejor[0]} a partir del {mejor[1]:%d/%m}. Probabilidad bajo azar (Poisson) ≈ {pw:.2%}. Revisar fuente común: insumos, lote, entrenamiento, turno.")
    st.dataframe(mes.style.format({"Tasa anualizada": "{:.2f}"}), width='stretch', hide_index=True)
    rec = per.groupby("id").size()
    st.markdown(f"**Pacientes con episodios:** {len(rec)} · **con 2 o más:** {int((rec >= 2).sum())}")

# ---------- Microbiología ----------
with tab2:
    a, b = st.columns(2)
    g = per["grupo"].value_counts().reset_index()
    g.columns = ["Grupo", "Episodios"]
    a.plotly_chart(px.bar(g, x="Episodios", y="Grupo", orientation="h", title="Por grupo", height=320).update_layout(yaxis=dict(autorange="reversed")), width='stretch')
    g2 = per["germen"].value_counts().reset_index()
    g2.columns = ["Germen", "Episodios"]
    b.plotly_chart(px.bar(g2, x="Episodios", y="Germen", orientation="h", title="Por germen", height=320).update_layout(yaxis=dict(autorange="reversed")), width='stretch')
    st.caption("Gram − y hongos suelen requerir retiro de catéter y revisión del esquema; validar cada caso con nefrología.")
    st.dataframe(per[["id", "fecha", "germen_txt", "grupo", "esquema", "desenlace"]].sort_values("fecha").rename(columns={
        "id": "ID", "fecha": "Fecha", "germen_txt": "Germen", "grupo": "Grupo", "esquema": "Esquema", "desenlace": "Desenlace"}),
        width='stretch', hide_index=True)

# ---------- Catéter ----------
with tab3:
    a, b = st.columns(2)
    cat_all = cat[cat["colocacion"].notna() & (cat["incluir"] == "SI")]
    rows = []
    for mk, gdf in cat_all.groupby("marca"):
        d = dias_en_riesgo(gdf, ini, fin_excl, corte)
        k = int(per["id_cat"].isin(gdf["id_cat"]).sum())
        l_, h_ = ic95(k, d / 365)
        rows.append((mk, k, d / 365, k / (d / 365) if d else np.nan, l_, h_))
    tm = pd.DataFrame(rows, columns=["Marca", "Episodios", "Pac.-año", "Tasa", "IC95 inf.", "IC95 sup."])
    a.subheader("Por marca")
    a.dataframe(tm.style.format({"Pac.-año": "{:.1f}", "Tasa": "{:.2f}", "IC95 inf.": "{:.2f}", "IC95 sup.": "{:.2f}"}), hide_index=True, width='stretch')
    a.caption("Intervalos amplios: son hipótesis a testear, no conclusiones.")
    th = b.slider("Antigüedad del catéter (días) para separar el riesgo", 15, 365, 30)
    def tiempo_edad(th):
        t_lt = t_ge = 0
        for _, r in cat_all.iterrows():
            s = max(r["colocacion"], ini); f_ = min(r["retiro"] if pd.notna(r["retiro"]) else pd.Timestamp(corte), fin_excl)
            lim = r["colocacion"] + timedelta(days=th)
            if f_ <= s: continue
            if f_ <= lim: t_lt += (f_ - s).days
            elif s >= lim: t_ge += (f_ - s).days
            else: t_lt += (lim - s).days; t_ge += (f_ - lim).days
        return t_lt / 365, t_ge / 365
    p_lt, p_ge = tiempo_edad(th)
    k_lt = int((per["antig"] < th).sum()); k_ge = int((per["antig"] >= th).sum())
    ta = pd.DataFrame({"Tramo": [f"< {th} días", f"≥ {th} días"], "Episodios": [k_lt, k_ge], "Pac.-año": [p_lt, p_ge],
                       "Tasa": [k_lt / p_lt if p_lt else np.nan, k_ge / p_ge if p_ge else np.nan]})
    b.dataframe(ta.style.format({"Pac.-año": "{:.1f}", "Tasa": "{:.2f}"}), hide_index=True, width='stretch')
    st.plotly_chart(px.histogram(per.dropna(subset=["antig"]), x="antig", nbins=15, title="Antigüedad del catéter al episodio (días)", height=300), width='stretch')

# ---------- Drop out ----------
with tab4:
    k = st.columns(4)
    k[0].metric("N1 (al 1/1)", N1); k[1].metric("N2 (ingresos)", N2); k[2].metric("N3 (egresos)", N3); k[3].metric("PtR", f"{ptr:.1f}")
    if N3:
        ce = eg["causa"].value_counts().reset_index(); ce.columns = ["Causa", "Egresos"]
        ce["Tipo"] = np.where(ce["Causa"].isin(POSITIVAS), "Positiva", "Negativa")
        st.plotly_chart(px.bar(ce, x="Egresos", y="Causa", color="Tipo", orientation="h", height=340,
                               color_discrete_map={"Positiva": "#2e8b57", "Negativa": "#c0392b"}).update_layout(yaxis=dict(autorange="reversed")), width='stretch')
        neg = (ce.loc[ce["Tipo"] == "Negativa", "Egresos"].sum()) / ptr if ptr > 0 else np.nan
        st.write(f"Drop out de causa negativa: **{neg:.1%}**.")
        con_per = eg["id"].isin(per["id"]).sum()
        st.write(f"**{con_per} de {N3}** egresos del año corresponden a pacientes con peritonitis ese mismo año.")
        st.dataframe(eg[["id", "egreso", "causa", "detalle"]].sort_values("egreso").rename(columns={"id": "ID", "egreso": "Egreso", "causa": "Causa", "detalle": "Detalle"}),
                     hide_index=True, width='stretch')
    else:
        st.info("Sin egresos en el período.")

# ---------- Calidad ----------
with tab5:
    probs = []
    probs += [("Evento anterior al catéter", r.id, f"{r.fecha:%d/%m/%Y}") for r in epi.merge(cat[["id_cat", "colocacion"]], on="id_cat", how="left").itertuples() if pd.notna(r.colocacion) and r.fecha < r.colocacion]
    probs += [("Sin fecha de catéter", r.id, "") for r in pac.itertuples() if pd.isna(r.ingreso)]
    probs += [("Egreso sin fecha", r.id, r.causa) for r in pac.itertuples() if pd.notna(r.causa) and pd.isna(r.egreso)]
    probs += [("Peritonitis sin germen informado", r.id, f"{r.fecha:%d/%m/%Y}") for r in epi[(epi["tipo"] == "Peritonitis") & (epi["grupo"] == "Sin dato")].itertuples()]
    probs += [("Catéter sin marca", r.id, r.id_cat) for r in cat.itertuples() if r.marca == "Sin dato"]
    q = pd.DataFrame(probs, columns=["Problema", "ID paciente", "Detalle"])
    if len(q):
        r_ = q["Problema"].value_counts().reset_index(); r_.columns = ["Problema", "Casos"]
        st.dataframe(r_, hide_index=True, width='stretch')
        with st.expander("Ver casos"):
            st.dataframe(q, hide_index=True, width='stretch')
    else:
        st.success("Sin problemas detectados.")
st.sidebar.caption("Sin nombres de pacientes. Datos sensibles: no publicar el repositorio con la planilla real.")
