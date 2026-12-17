# -*- coding: utf-8 -*-
"""
ClimaData Colombia · Tablero web (prototipo)
Proyecto Integrador · Minería de Datos · Fundación Universitaria San Mateo

Lee la base limpia (SQLite) y los modelos entrenados en el notebook, y consulta la API de
datos.gov.co en vivo para los últimos días.
Ejecutar:  streamlit run app.py
"""
import datetime as dt
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import os
import streamlit as st

st.set_page_config(page_title="ClimaData Colombia", page_icon="🌦️", layout="wide")
DATOS = Path(__file__).parent / "datos"
if not (DATOS / "estaciones.parquet").exists() and not (DATOS / "climadata_limpia.db").exists():
    DATOS = Path(__file__).parent          # por si los archivos de datos se subieron sueltos, junto a app.py

API = "https://www.datos.gov.co/resource/{}.json"
DATASETS = {"precipitacion": "s54a-sgyg", "temperatura": "sbwg-7ju4", "humedad": "uext-mhny", "presion": "62tk-nxj5"}
SENSOR_PRINCIPAL = {"precipitacion": "0240", "temperatura": "0068", "humedad": "0027", "presion": "0255"}
ESPERADOS = {"0240": 144, "0068": 24, "0027": 24, "0255": 24}
X_DIA = ["lluvia_mm", "lluvia_3d", "humedad", "temp", "rango_temp", "presion", "delta_presion",
         "mes_sin", "mes_cos", "oni", "altitud"]
X_MES = ["anomalia_prev", "oni", "altitud", "latitud", "longitud", "mes_num"]
NOMBRE_CIUDAD = {"bogota": "Bogotá", "medellin": "Medellín", "cali": "Cali", "barranquilla": "Barranquilla",
                 "cartagena": "Cartagena", "bucaramanga": "Bucaramanga", "cucuta": "Cúcuta",
                 "santa marta": "Santa Marta", "pereira": "Pereira", "villavicencio": "Villavicencio",
                 "manizales": "Manizales", "ibague": "Ibagué", "pasto": "Pasto", "monteria": "Montería",
                 "neiva": "Neiva", "riohacha": "Riohacha", "valledupar": "Valledupar"}
NOMBRE_GRUPO = {1: "Monomodal lluvioso (un solo pico en mayo-junio)",
                2: "Andino bimodal (abril y octubre-noviembre)",
                3: "Caribe seco (seco de enero a abril)"}
AZUL, ROJO = "#2C6E9B", "#C8553D"
ESTILO_MAPA = os.environ.get("ESTILO_MAPA", "carto-positron")
COLOR_GRUPO = {NOMBRE_GRUPO[1]: "#2A9D8F", NOMBRE_GRUPO[2]: "#2C6E9B", NOMBRE_GRUPO[3]: "#E76F51"}
AVISO = ("⚠️ Resultados **experimentales y académicos**. No reemplazan los pronósticos ni las alertas "
         "oficiales del [IDEAM](http://www.pronosticosyalertas.gov.co/).")


# ---------------------------------------------------------------- datos y modelos
@st.cache_data(show_spinner="Cargando la base de datos...")
def cargar_base():
    if (DATOS / "climadata_limpia.db").exists():          # en el computador: la base SQLite
        with sqlite3.connect(DATOS / "climadata_limpia.db") as con:
            est = pd.read_sql("SELECT * FROM estaciones", con)
            mensual = pd.read_sql("SELECT * FROM mensual", con, parse_dates=["mes"])
            diaria = pd.read_sql("SELECT codigoestacion, dia, lluvia_mm, temp, temp_min, temp_max, humedad, presion "
                                 "FROM diaria", con, parse_dates=["dia"])
    else:                                                  # en la nube: la misma base en Parquet (más liviana)
        est = pd.read_parquet(DATOS / "estaciones.parquet")
        mensual = pd.read_parquet(DATOS / "mensual.parquet")
        diaria = pd.read_parquet(DATOS / "diaria.parquet")
    grupos = pd.read_csv(DATOS / "grupos_estaciones.csv", dtype={"codigoestacion": str})
    oni = mensual.groupby("mes")[["oni", "fase"]].first().sort_index()
    return est, mensual, diaria, grupos, oni


@st.cache_resource(show_spinner="Cargando los modelos...")
def cargar_modelos():
    from xgboost import XGBClassifier
    modelo_mes = XGBClassifier()
    modelo_mes.load_model(DATOS / "modelo_deficit_mensual.json")   # formato propio de XGBoost: funciona en Windows, Mac y Linux
    return joblib.load(DATOS / "modelo_lluvia_manana.joblib"), modelo_mes


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def oni_noaa():
    """Último ONI publicado por la NOAA (si no hay conexión, se usa el de la base)."""
    try:
        txt = requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", timeout=15).text
        filas = [l.split() for l in txt.strip().splitlines()[1:]]
        seas, anio, _, anom = filas[-1]
        return float(anom), f"{seas} {anio}"
    except Exception:
        return None, None


def fase_de(valor):
    return "El Niño" if valor > 0.5 else ("La Niña" if valor < -0.5 else "Neutro")


est, mensual, diaria, grupos, oni_tabla = cargar_base()
modelo_dia, modelo_mes = cargar_modelos()
oni_vivo, oni_periodo = oni_noaa()
ONI_ACTUAL = oni_vivo if oni_vivo is not None else float(oni_tabla.oni.iloc[-1])
ALT = est.set_index("codigo").altitud


# ---------------------------------------------------------------- API en vivo
def consultar_api(codigos, desde):
    """Datos diarios recientes de las 4 variables para las estaciones dadas (datos.gov.co)."""
    lista = ",".join(f"'{c}'" for c in codigos)
    partes = []
    for variable, ds in DATASETS.items():
        params = {
            "$select": "codigoestacion, date_trunc_ymd(fechaobservacion) AS dia, codigosensor, "
                       "sum(valorobservado) AS suma, avg(valorobservado) AS promedio, "
                       "min(valorobservado) AS minimo, max(valorobservado) AS maximo, count(*) AS n",
            "$where": f"codigoestacion in({lista}) AND fechaobservacion>='{desde}'",
            "$group": "codigoestacion, dia, codigosensor", "$limit": 5000}
        r = requests.get(API.format(ds), params=params, timeout=90)
        r.raise_for_status()
        d = pd.DataFrame(r.json())
        if len(d):
            d["variable"] = variable
            partes.append(d)
    if not partes:
        return pd.DataFrame()
    d = pd.concat(partes, ignore_index=True)
    for c in ["suma", "promedio", "minimo", "maximo", "n"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["dia"] = pd.to_datetime(d["dia"].str[:10])
    return limpiar(d)


def limpiar(d):
    """Mismas reglas de limpieza del notebook, aplicadas a los datos recién consultados."""
    d = d.assign(principal=d.codigosensor == d.variable.map(SENSOR_PRINCIPAL))
    d = d.sort_values("principal", ascending=False).drop_duplicates(["codigoestacion", "variable", "dia"])
    esp = d.codigosensor.map(ESPERADOS).fillna(720)
    lluvia = d.variable == "precipitacion"
    d = d[(d.n >= 0.8 * esp) & (~lluvia | (d.n <= 1.2 * esp))]
    alt = d.codigoestacion.map(ALT)
    t_esp = 28.5 - 0.0062 * alt
    p_esp = 1013.25 * (1 - 2.25577e-5 * alt) ** 5.25588
    malo = ((lluvia & (d.suma > 250))
            | ((d.variable == "temperatura") & ((d.promedio == 0) | ((d.promedio - t_esp).abs() > 10)))
            | ((d.variable == "humedad") & ((d.promedio < 20) | (d.promedio > 100)))
            | ((d.variable == "presion") & ((d.promedio - p_esp).abs() > 40)))
    d = d[~malo]
    d["valor"] = np.where(d.variable == "precipitacion", d.suma, d.promedio)
    ancha = d.pivot_table(index=["codigoestacion", "dia"], columns="variable", values="valor").reset_index()
    tmm = d[d.variable == "temperatura"][["codigoestacion", "dia", "minimo", "maximo"]]
    ancha = ancha.merge(tmm, on=["codigoestacion", "dia"], how="left")
    ancha.columns.name = None
    return ancha.rename(columns={"precipitacion": "lluvia_mm", "temperatura": "temp",
                                 "minimo": "temp_min", "maximo": "temp_max"})


def variables_del_dia(d, codigo):
    """Calcula las variables del modelo diario y devuelve las del último día completo."""
    d = d[d.codigoestacion == codigo].drop_duplicates("dia", keep="last").sort_values("dia").set_index("dia")
    if d.empty:
        return None
    for c in ["lluvia_mm", "temp", "temp_min", "temp_max", "humedad", "presion"]:
        if c not in d:
            d[c] = np.nan
    d = d.asfreq("D")
    d["rango_temp"] = d.temp_max - d.temp_min
    d["delta_presion"] = d.presion.diff()
    d["lluvia_3d"] = d.lluvia_mm.rolling(3, min_periods=3).sum()
    d["mes_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    d["mes_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    mes = d.index.to_period("M").to_timestamp()
    d["oni"] = pd.Series(mes, index=d.index).map(oni_tabla.oni).fillna(ONI_ACTUAL).values
    d["altitud"] = ALT.get(codigo, np.nan)
    completos = d.dropna(subset=X_DIA)
    return None if completos.empty else completos.iloc[-1]


# ---------------------------------------------------------------- barra lateral
st.sidebar.title("🌦️ ClimaData Colombia")
pagina = st.sidebar.radio("Secciones", ["Inicio", "¿Lloverá mañana?", "Riesgo por El Niño", "Zonas climáticas",
                                        "Explorar datos", "Sobre los datos"])
st.sidebar.metric("Índice ONI actual", f"{ONI_ACTUAL:+.2f}", fase_de(ONI_ACTUAL), delta_color="off")
st.sidebar.caption(f"NOAA, trimestre {oni_periodo}" if oni_periodo else "Último valor guardado en la base")
st.sidebar.caption("Proyecto Integrador · Minería de Datos · Fundación Universitaria San Mateo")


# ---------------------------------------------------------------- páginas
if pagina == "Inicio":
    st.title("ClimaData Colombia")
    st.markdown("#### Análisis de lluvias, predicción de lluvia y riesgo de déficit por El Niño con datos abiertos del IDEAM")
    c = st.columns(4)
    c[0].metric("Estaciones", f"{diaria.codigoestacion.nunique()}")
    c[1].metric("Departamentos", f"{est.departamento.nunique()}")
    c[2].metric("Registros diarios limpios", f"{len(diaria):,}".replace(",", "."))
    c[3].metric("Periodo", f"{diaria.dia.dt.year.min()}–{diaria.dia.dt.year.max()}")

    izq, der = st.columns([3, 2])
    with izq:
        fig = px.scatter_map(est, lat="latitud", lon="longitud", color="region", hover_name="nombre",
                             hover_data={"departamento": True, "altitud": True, "latitud": False, "longitud": False},
                             zoom=4.3, center={"lat": 4.6, "lon": -74.2}, height=560, map_style=ESTILO_MAPA)
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="Región")
        st.plotly_chart(fig, use_container_width=True)
    with der:
        st.subheader("¿Qué hace la plataforma?")
        st.markdown("""
- **¿Lloverá mañana?** Probabilidad de lluvia para el día siguiente en 17 ciudades, con datos en vivo de la API.
- **Riesgo por El Niño:** qué departamentos tienen más riesgo de un mes seco según la intensidad de El Niño.
- **Zonas climáticas:** grupos de estaciones con un régimen de lluvia parecido (clustering).
- **Explorar datos:** la lluvia, la temperatura y la humedad de cada estación desde 2003.
""")
        ult = mensual.dropna(subset=["anomalia"]).query("anomalia > -1 and anomalia < 4")
        ult = ult[ult.mes == ult.mes.max()]
        st.subheader(f"Último mes completo: {ult.mes.max():%m/%Y}")
        st.metric("Estaciones con déficit de lluvia", f"{ult.deficit.mean() * 100:.0f} %",
                  help="Meses con menos del 60 % de su lluvia normal")
        st.info(AVISO)

elif pagina == "¿Lloverá mañana?":
    st.title("¿Lloverá mañana?")
    st.caption("Modelo: Random Forest entrenado con 2005-2022 y probado con 2023-2026 (AUC 0,80; detecta el 74 % "
               "de los días con lluvia). Se considera lluvia a partir de 1 mm.")
    ciudades = sorted(est.ciudad.dropna().unique(), key=lambda c: NOMBRE_CIUDAD.get(c, c))
    ciudad = st.selectbox("Ciudad", ciudades, format_func=lambda c: NOMBRE_CIUDAD.get(c, c.title()),
                          index=ciudades.index("bogota"))
    sel = est[est.ciudad == ciudad]
    usar_api = st.toggle("Consultar los datos más recientes en la API de datos.gov.co", value=False,
                         help="Trae los últimos 10 días de las estaciones de la ciudad (tarda unos segundos)")

    datos_ciudad = diaria[diaria.codigoestacion.isin(sel.codigo)]
    fuente = "base de datos del proyecto"
    if usar_api:
        desde = (dt.date.today() - dt.timedelta(days=10)).isoformat()
        try:
            with st.spinner("Consultando datos.gov.co..."):
                vivo = consultar_api(sel.codigo.tolist(), desde)
            if len(vivo):
                datos_ciudad = pd.concat([datos_ciudad, vivo], ignore_index=True)
                fuente = "API de datos.gov.co (en vivo) + base del proyecto"
            else:
                st.warning("La API no devolvió datos recientes para estas estaciones; se usa la base del proyecto.")
        except Exception as e:
            st.warning(f"No se pudo consultar la API ({type(e).__name__}); se usa la base del proyecto.")

    filas = []
    for _, e in sel.iterrows():
        x = variables_del_dia(datos_ciudad, e.codigo)
        if x is not None:
            prob = modelo_dia.predict_proba(pd.DataFrame([x[X_DIA]]).astype(float))[0, 1]
            filas.append({"Estación": e.nombre, "Último día con datos completos": x.name.date(),
                          "Pronóstico para": (x.name + pd.Timedelta(days=1)).date(),
                          "Probabilidad de lluvia": prob, "Lluvia ese día (mm)": x.lluvia_mm,
                          "Humedad (%)": x.humedad, "Temperatura (°C)": x.temp})
    if not filas:
        st.error("No hay días con todas las variables completas para esta ciudad.")
    else:
        res = pd.DataFrame(filas)
        prob = res["Probabilidad de lluvia"].mean()
        c1, c2 = st.columns([1, 2])
        with c1:
            emoji = "🌧️" if prob >= 0.6 else ("🌦️" if prob >= 0.35 else "☀️")
            st.metric(f"{emoji} Probabilidad de lluvia el {res['Pronóstico para'].max():%d/%m/%Y}", f"{prob * 100:.0f} %")
            st.progress(float(prob))
            st.caption(f"Fuente: {fuente}")
            dias_atras = (dt.date.today() - res["Último día con datos completos"].max()).days
            if dias_atras > 3:
                st.warning(f"El último día con datos completos fue hace {dias_atras} días: el pronóstico no es para mañana.")
        with c2:
            st.dataframe(res.assign(**{"Probabilidad de lluvia": (res["Probabilidad de lluvia"] * 100).round(0).astype(int).astype(str) + " %"}),
                         hide_index=True, use_container_width=True)
        hist = datos_ciudad.groupby("dia").lluvia_mm.mean().sort_index()
        hist = hist[hist.index > hist.index.max() - pd.Timedelta(days=60)].reset_index()
        fig = px.bar(hist, x="dia", y="lluvia_mm", labels={"dia": "Día", "lluvia_mm": "Lluvia (mm)"},
                     title="Lluvia de los últimos 60 días con datos", color_discrete_sequence=[AZUL])
        st.plotly_chart(fig, use_container_width=True)
    st.info(AVISO)

elif pagina == "Riesgo por El Niño":
    st.title("Riesgo de un mes seco según El Niño")
    st.caption("Modelo: XGBoost (AUC 0,70). Un mes seco tiene menos del 60 % de su lluvia normal. Para cada estación se "
               "toman sus situaciones de 2015 en adelante y se cambia solo el valor del ONI.")
    oni_sel = st.slider("Intensidad de El Niño (índice ONI)", -2.0, 3.0, 2.0, 0.5,
                        help="Mayor a 0,5: El Niño · menor a −0,5: La Niña · entre ambos: neutro")
    st.write(f"Escenario: **{fase_de(oni_sel)}** (ONI {oni_sel:+.1f}) comparado con un año neutro (ONI 0). "
             f"El ONI actual es {ONI_ACTUAL:+.2f}.")
    if oni_sel > 2:
        st.warning("Con un ONI mayor a 2 hay muy pocos meses para aprender (solo El Niño 2015-16 y 2023-24): "
                   "el resultado es menos confiable.")

    m = mensual.sort_values(["codigoestacion", "mes"]).copy()
    m["anomalia_prev"] = m.groupby("codigoestacion").anomalia.shift(1).clip(-1, 4)
    base = m.dropna(subset=["altitud", "latitud", "longitud"])
    base = base[base.mes.dt.year >= 2015]
    p_sel = modelo_mes.predict_proba(base[X_MES].fillna(-9).assign(oni=oni_sel))[:, 1]
    p_neu = modelo_mes.predict_proba(base[X_MES].fillna(-9).assign(oni=0.0))[:, 1]
    base = base.assign(prob=p_sel * 100, cambio=(p_sel - p_neu) * 100)
    por_est = (base.groupby(["codigoestacion", "departamento", "latitud", "longitud"])[["prob", "cambio"]]
                   .mean().reset_index())
    dep = (por_est.groupby("departamento").agg(prob=("prob", "mean"), cambio=("cambio", "mean"),
                                               estaciones=("prob", "size"))
                  .query("estaciones >= 3").sort_values("cambio", ascending=False).round(1).reset_index())

    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.bar(dep, x="cambio", y="departamento", orientation="h", height=720,
                     color="cambio", color_continuous_scale="YlOrRd",
                     labels={"cambio": "Cambio frente a año neutro (puntos %)", "departamento": ""},
                     hover_data={"prob": ":.1f", "estaciones": True})
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False,
                          title="Cambio en la probabilidad de un mes seco")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter_map(por_est, lat="latitud", lon="longitud", color="cambio",
                             color_continuous_scale="YlOrRd", hover_name="departamento",
                             hover_data={"prob": ":.0f", "cambio": ":.1f", "latitud": False, "longitud": False},
                             zoom=4.2, center={"lat": 4.6, "lon": -74.2}, height=720, map_style=ESTILO_MAPA,
                             labels={"cambio": "Cambio (pts %)", "prob": "Prob. mes seco (%)"})
        fig.update_traces(marker=dict(size=9))
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Por estación")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(dep.rename(columns={"departamento": "Departamento", "prob": "Probabilidad de mes seco (%)",
                                     "cambio": "Cambio vs. neutro (pts)", "estaciones": "Estaciones"}),
                 hide_index=True, use_container_width=True)
    st.info("Solo se muestran departamentos con 3 o más estaciones. " + AVISO)

elif pagina == "Zonas climáticas":
    st.title("Zonas climáticas encontradas con clustering")
    st.caption("K-means (k = 3) con el perfil de lluvia de cada mes, la lluvia anual y la altitud de 121 estaciones. "
               "El algoritmo no conocía la región de cada estación.")
    g = grupos.assign(Grupo=grupos.grupo.map(NOMBRE_GRUPO),
                      Atípica=np.where(grupos.dbscan == -1, "Sí (DBSCAN)", "No"))
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.scatter_map(g, lat="latitud", lon="longitud", color="Grupo", color_discrete_map=COLOR_GRUPO, hover_name="departamento",
                             hover_data={"Atípica": True, "latitud": False, "longitud": False},
                             zoom=4.2, center={"lat": 4.6, "lon": -74.2}, height=600, map_style=ESTILO_MAPA)
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        p = (mensual.dropna(subset=["lluvia_mm"]).merge(grupos[["codigoestacion", "grupo"]], on="codigoestacion")
                    .groupby(["codigoestacion", "grupo", "mes_num"]).lluvia_mm.mean().reset_index())
        p["pct"] = p.lluvia_mm / p.groupby("codigoestacion").lluvia_mm.transform("sum") * 100
        p = p.groupby(["grupo", "mes_num"]).pct.mean().reset_index()
        p["Grupo"] = p.grupo.map(NOMBRE_GRUPO)
        fig = px.line(p, x="mes_num", y="pct", color="Grupo", markers=True, height=420, color_discrete_map=COLOR_GRUPO,
                      labels={"mes_num": "Mes", "pct": "% de la lluvia del año"},
                      title="Perfil de lluvia de cada grupo")
        fig.update_layout(legend=dict(orientation="h", y=-0.3))
        fig.update_xaxes(tickvals=list(range(1, 13)), ticktext=["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        st.plotly_chart(fig, use_container_width=True)
        resumen = g.groupby("Grupo").agg(Estaciones=("grupo", "size"), Atípicas=("dbscan", lambda s: (s == -1).sum()))
        st.dataframe(resumen, use_container_width=True)

elif pagina == "Explorar datos":
    st.title("Explorar los datos de una estación")
    c1, c2 = st.columns(2)
    deps = sorted(est.departamento.unique())
    depto = c1.selectbox("Departamento", deps, index=deps.index("Bogotá") if "Bogotá" in deps else 0)
    ests = est[est.departamento == depto].sort_values("nombre")
    cod = c2.selectbox("Estación", ests.codigo, format_func=lambda c: f"{ests.set_index('codigo').nombre[c]} ({c})")
    info = est.set_index("codigo").loc[cod]
    st.caption(f"{info.municipio} · altitud {info.altitud:.0f} m · región {info.region} · categoría {info.categoria}")
    me = mensual[mensual.codigoestacion == cod].sort_values("mes")
    if me.lluvia_mm.notna().any():
        fig = px.bar(me, x="mes", y="lluvia_mm", color="fase", height=380,
                     color_discrete_map={"El Niño": ROJO, "Neutro": "#9E9E9E", "La Niña": AZUL},
                     labels={"mes": "Mes", "lluvia_mm": "Lluvia (mm)", "fase": "Fase del ONI"},
                     title="Lluvia mensual (meses con al menos 24 días válidos) y fase de El Niño")
        fig.add_scatter(x=me.mes, y=me.normal_mm, mode="lines", name="Lluvia normal", line=dict(color="black", width=1))
        st.plotly_chart(fig, use_container_width=True)
        validos = me.dropna(subset=["deficit"])
        if len(validos):
            k = st.columns(3)
            k[0].metric("Meses analizados", len(validos))
            k[1].metric("Meses con déficit", f"{validos.deficit.mean() * 100:.0f} %")
            nino = validos[validos.fase == "El Niño"]
            if len(nino):
                k[2].metric("Meses con déficit durante El Niño", f"{nino.deficit.mean() * 100:.0f} %")
    else:
        st.info("Esta estación no tiene meses completos de lluvia.")
    di = diaria[diaria.codigoestacion == cod].sort_values("dia")
    variable = st.radio("Variable diaria", ["temp", "humedad", "presion", "lluvia_mm"], horizontal=True,
                        format_func={"temp": "Temperatura (°C)", "humedad": "Humedad (%)", "presion": "Presión (hPa)",
                                     "lluvia_mm": "Lluvia (mm)"}.get)
    if di[variable].notna().any():
        fig = px.line(di, x="dia", y=variable, height=320, labels={"dia": "Día", variable: ""})
        fig.update_traces(line=dict(width=0.8, color=AZUL))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Esta estación no mide esa variable.")

else:
    st.title("Sobre los datos y el proyecto")
    st.markdown(f"""
### Fuentes
- **IDEAM**, red de estaciones automáticas, publicada en **datos.gov.co**: precipitación (`s54a-sgyg`), temperatura (`sbwg-7ju4`), humedad (`uext-mhny`), presión (`62tk-nxj5`) y catálogo de estaciones (`hp9r-jxuu`).
- **NOAA**, Centro de Predicción Climática: índice oceánico de El Niño (ONI).

### Cómo se construyó
1. **Descarga** del histórico 2003-2026 por la API, ya resumido por día, para una muestra de 251 estaciones en los 33 departamentos.
2. **Limpieza:** se eliminaron días incompletos, lluvias imposibles (más de 250 mm al día), sensores "pegados" en cero y valores de temperatura, humedad y presión incoherentes con la altitud. Se quitó cerca del 19 % de los registros.
3. **Almacenamiento** en capas: cruda, limpia (Parquet) y SQLite (la que lee esta plataforma).
4. **Modelos:** Random Forest para la lluvia del día siguiente, XGBoost para el déficit mensual, K-means, jerárquico y DBSCAN para las zonas, y Apriori para las reglas de asociación.

### Limitaciones
- Antes de 2010 hay pocas estaciones; la Orinoquía y la Amazonía están poco representadas.
- La normal de cada estación se calcula con 2005-2022.
- Las estaciones sin datos se muestran como **sin datos**, nunca como "sin lluvia".

### Uso responsable
- Los datos son abiertos y se citan sus fuentes.
- {AVISO}
""")
