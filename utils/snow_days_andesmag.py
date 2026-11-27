# -*- coding: utf-8 -*-
"""
snow_days_andesmag.py

Serie de presencia de nieve por sitio a partir de los mapas de facies ANDESMAG,
con los gráficos de control para revisarla en Spyder. Aplica EXACTAMENTE las
mismas reglas que la celda 9 de forcings_PYDEB.py (D9.2 y D9.5):

  - Muestreo: clases ANDESMAG (0 hielo, 1 nieve, 3 detrito, 8 sombra) dentro de
    un buffer de 50 m alrededor de cada baliza, en cada escena.
  - Escena con nieve si  c1 >= SNOW_C1_MIN   o   c3 <= SNOW_DEBRIS_FRAC * C3_REF
    (C3_REF = mediana de c3 en las escenas de SNOW_REF_MONTHS, sin nieve).
  - Varias escenas el mismo día: nieve si alguna lo indica.
  - Entre escenas se mantiene el último estado observado; antes de la primera
    escena se toma la primera (período de los forzantes).

Las constantes NO se escriben acá: se leen de datasets/aws_interpolation_parameters.csv,
que exporta forcings_PYDEB.py, y la celda 2 verifica que la serie resultante sea
idéntica a la columna snow_presence de datasets/forcings_v2.

Celdas
    0. Configuración y reglas (leídas del CSV de parámetros)
    1. Funciones
    2. Muestreo de facies, serie de referencia y verificación contra forcings_v2
    3. Control: cobertura temporal de escenas por sitio y sensor
    4. Control: fracciones de clase por sitio, con los umbrales y la decisión
    5. Serie de nieve por sitio y días con nieve por temporada
    6. Validación contra los HOBO (4400-DC y 4500-DC)

Salidas (outputs/snow_days_andesmag/): fracciones de clase por escena, serie
diaria con su confianza, días con nieve por temporada, métricas de validación
y las figuras de control (.png).
"""

# %% 0. CONFIGURACIÓN Y REGLAS
import os
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PARAMS_CSV = os.path.join(ROOT, "datasets", "aws_interpolation_parameters.csv")
FORCINGS_DIR = os.path.join(ROOT, "datasets", "forcings_v2")
HOBO_CSV = os.path.join(ROOT, "datasets", "HOBO_HS_ALL.csv")
OUT_DIR = os.path.join(ROOT, "outputs", "snow_days_andesmag")
os.makedirs(OUT_DIR, exist_ok=True)

SITES = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
SITE_COLORS = {"4400_DC": "#8c510a", "4500_DC": "#bf812d", "4500_T": "#dfc27d",
               "4600_T": "#80cdc1", "4500_I": "#2166ac", "4600_I": "#67a9cf"}
FACIES_CLASSES = (0, 1, 3, 8)
ABLATION_MONTHS = (11, 12, 1, 2, 3, 4)       # temporada de ablación (nov-abr)

# Validación con HOBO (sección S8 del suplemento): día con nieve si Tmax <= 0.5 °C y
# amplitud diaria <= 1.0 °C en el sensor de superficie.
HOBO_TMAX = 0.5
HOBO_AMPLITUDE = 1.0
HOBO_INSTALL = {"4400_DC": "2023-02-23", "4500_DC": "2023-02-22"}
HOBO_REVISIT = {"4400_DC": "2024-02-17", "4500_DC": "2024-02-18"}
HOBO_EXTRACT = {"4400_DC": "2025-02-05", "4500_DC": "2025-02-05"}
HOBO_REVISIT_DAYS = 2



def read_rules(path=PARAMS_CSV):
    """Reglas de nieve tal como las fijó forcings_PYDEB.py."""
    p = pd.read_csv(path).set_index("parameter")
    return {
        "facies_dir": os.path.join(ROOT, p.loc["facies_dir", "source"]),
        "buffer_shp": os.path.join(ROOT, p.loc["snow_buffer", "source"]),
        "c1_min": float(p.loc["snow_c1_min", "value"]),
        "debris_frac": float(p.loc["snow_debris_frac", "value"]),
        "ref_months": tuple(int(m) for m in str(p.loc["snow_ref_months", "value"]).split()),
        "c3_ref": {s: float(p.loc[f"c3_ref_{s}", "value"]) for s in SITES},
        "period": (pd.Timestamp(p.loc["period_start", "value"]),
                   pd.Timestamp(p.loc["period_end", "value"])),
    }


RULES = read_rules()
print("Reglas (aws_interpolation_parameters.csv):")
print(f"  nieve si c1 >= {RULES['c1_min']} % o c3 <= {RULES['debris_frac']} x C3_REF")
print(f"  C3_REF (%): { {s: round(v, 2) for s, v in RULES['c3_ref'].items()} }")
print(f"  período: {RULES['period'][0]} a {RULES['period'][1]}")


# %% 1. FUNCIONES
def scene_date_and_sensor(name):
    """Fecha de adquisición (primer grupo de 8 dígitos) y sensor de un raster."""
    date = pd.to_datetime(re.search(r"(?<!\d)(\d{8})(?!\d)", name).group(1), format="%Y%m%d")
    sensor = "Landsat" if re.search(r"L[CE]0\d", name) else "Sentinel-2"
    return date, sensor


def sample_facies(rules):
    """Porcentaje de cada clase en el buffer de cada sitio y escena (igual que forcings_PYDEB)."""
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask

    gdf = gpd.read_file(rules["buffer_shp"])
    gdf = gdf.set_crs(32719) if gdf.crs is None else gdf.to_crs(32719)
    rows = []
    for tif in sorted(os.listdir(rules["facies_dir"])):
        if not tif.endswith(".tif"):
            continue
        date, sensor = scene_date_and_sensor(tif)
        with rasterio.open(os.path.join(rules["facies_dir"], tif)) as src:
            for _, b in gdf.iterrows():
                geom = gpd.GeoSeries([b.geometry], crs=32719).to_crs(src.crs).tolist()
                a, _ = mask(src, geom, crop=True, nodata=-9999, filled=True)
                v = a[0].astype(float).ravel()
                v = v[np.isin(v, FACIES_CLASSES)]
                if len(v) == 0:
                    continue
                row = {"site": b["Site"].replace("-", "_"), "date": date, "sensor": sensor,
                       "raster": tif, "n_pix": len(v)}
                row.update({f"c{c}": 100.0 * np.mean(v == c) for c in FACIES_CLASSES})
                rows.append(row)
    return pd.DataFrame(rows)


def snow_rule(df, c1_min, debris_frac, c3_ref):
    """1 si la escena tiene nieve según la regla uniforme (c3_ref: dict por sitio)."""
    ref = df["site"].map(c3_ref)
    return ((df["c1"] >= c1_min) | (df["c3"] <= debris_frac * ref)).astype(int)


def daily_series(scenes, period):
    """
    Serie diaria a partir de la decisión por escena (columna 'snow'), igual que
    forcings_PYDEB: máximo por día, último estado observado hacia adelante y la
    primera escena hacia atrás. Devuelve un DataFrame día x sitio.
    """
    per_day = scenes.groupby(["site", "date"])["snow"].max().unstack("site")
    days = pd.date_range(period[0].normalize(), period[1].normalize(), freq="D")
    return per_day.reindex(per_day.index.union(days)).ffill().bfill().reindex(days)


def confidence(scene_days, days):
    """
    Confianza de cada día: 'obs' (día con escena), 'same' (entre dos escenas con
    el mismo estado), 'transition' (entre escenas con estado distinto) y 'edge'
    (antes de la primera o después de la última escena).
    """
    s = scene_days.dropna().sort_index()
    out = pd.Series("edge", index=days, dtype=object)
    out[out.index.isin(s.index)] = "obs"
    for (d1, p1), (d2, p2) in zip(s.items(), list(s.items())[1:]):
        inside = (out.index > d1) & (out.index < d2)
        out[inside] = "same" if p1 == p2 else "transition"
    return out


def season_of(ts):
    """Temporada de ablación (nov-abr) etiquetada como 'aaaa-aaaa'."""
    return f"{ts.year}-{ts.year + 1}" if ts.month >= 11 else f"{ts.year - 1}-{ts.year}"


def snow_days_by_season(daily):
    """Días con nieve en cada temporada de ablación (nov-abr), por sitio."""
    d = daily[daily.index.month.isin(ABLATION_MONTHS)]
    return d.groupby([season_of(t) for t in d.index]).sum().astype(int)


def hobo_snow_days():
    """Días con nieve según el sensor de superficie de los HOBO (por sitio)."""
    h = pd.read_csv(HOBO_CSV)
    h["datetime"] = pd.to_datetime(h["Fecha/hora (Argentina Standard Time)"].astype(str).str.strip(),
                                   errors="coerce")
    h["date"] = h["datetime"].dt.normalize()
    h["site"] = h["site"].str.upper().str.replace("-", "_")
    h = h[h["depth"] == 0]
    keep = pd.Series(True, index=h.index)
    for s in HOBO_INSTALL:
        m = h["site"] == s
        rev = pd.Timestamp(HOBO_REVISIT[s])
        keep &= ~(m & ((h["date"] < pd.Timestamp(HOBO_INSTALL[s]))
                       | h["date"].between(rev - pd.Timedelta(days=HOBO_REVISIT_DAYS),
                                           rev + pd.Timedelta(days=HOBO_REVISIT_DAYS))
                       | (h["date"] >= pd.Timestamp(HOBO_EXTRACT[s]))))
    d = (h[keep].groupby(["site", "date"])["temperature"]
         .agg(t_min="min", t_max="max", t_mean="mean", t_std="std").reset_index())
    d["hobo"] = ((d["t_max"] <= HOBO_TMAX) & ((d["t_max"] - d["t_min"]) <= HOBO_AMPLITUDE)).astype(int)
    return d


def scores(pred, obs):
    """Exactitud, exactitud balanceada, tasas de acierto y matriz de confusión."""
    pred, obs = np.asarray(pred, int), np.asarray(obs, int)
    tp = int(((pred == 1) & (obs == 1)).sum()); tn = int(((pred == 0) & (obs == 0)).sum())
    fp = int(((pred == 1) & (obs == 0)).sum()); fn = int(((pred == 0) & (obs == 1)).sum())
    tpr, tnr = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"n": len(obs), "acc": (tp + tn) / max(len(obs), 1), "bacc": (tpr + tnr) / 2,
            "tpr": tpr, "tnr": tnr, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Figura: {path}")


# %% 2. MUESTREO, SERIE DE REFERENCIA Y VERIFICACIÓN
FACIES = sample_facies(RULES)
FACIES["snow"] = snow_rule(FACIES, RULES["c1_min"], RULES["debris_frac"], RULES["c3_ref"])
FACIES.to_csv(os.path.join(OUT_DIR, "facies_por_escena.csv"), index=False)
print(f"Escenas: {FACIES['date'].nunique()} fechas, {FACIES['raster'].nunique()} rasters "
      f"({FACIES['date'].min().date()} a {FACIES['date'].max().date()})")

# La referencia sin nieve tiene que reproducir C3_REF del CSV de parámetros
c3_check = (FACIES[FACIES["date"].dt.month.isin(RULES["ref_months"])]
            .groupby("site")["c3"].median())
assert all(abs(c3_check[s] - RULES["c3_ref"][s]) < 0.01 for s in SITES), c3_check

SNOW_DAILY = daily_series(FACIES, RULES["period"])
SCENE_DAYS = FACIES.groupby(["site", "date"])["snow"].max().unstack("site")
CONF = pd.DataFrame({s: confidence(SCENE_DAYS[s], SNOW_DAILY.index) for s in SITES})

# Verificación: igual a la columna snow_presence de forcings_v2 (día a día)
for s in SITES:
    f = pd.read_csv(os.path.join(FORCINGS_DIR, f"met_data_{s}.csv"), parse_dates=["date"])
    f_daily = f.set_index("date")["snow_presence"].resample("D").max().reindex(SNOW_DAILY.index)
    n_diff = int((f_daily != SNOW_DAILY[s]).sum())
    assert n_diff == 0, f"{s}: {n_diff} días distintos de forcings_v2"
print("Verificación: la serie es idéntica a snow_presence de forcings_v2 en los seis sitios.")

out = SNOW_DAILY.copy()
out.columns = [f"snow_{c}" for c in out.columns]
out = out.join(CONF.add_prefix("conf_"))
out.index.name = "date"
out.to_csv(os.path.join(OUT_DIR, "serie_nieve_diaria.csv"))


# %% 3. CONTROL: COBERTURA TEMPORAL DE ESCENAS
scenes = FACIES.drop_duplicates(["date", "sensor"])[["date", "sensor"]]
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
for k, (sensor, g) in enumerate(scenes.groupby("sensor")):
    ax[0].plot(g["date"], np.full(len(g), k), "|", ms=14, label=sensor)
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(sorted(scenes["sensor"].unique()))
ax[0].set_title("Escenas ANDESMAG por sensor")
monthly = scenes.groupby([scenes["date"].dt.to_period("M"), "sensor"]).size().unstack(fill_value=0)
monthly.index = monthly.index.to_timestamp()
monthly.plot(kind="bar", stacked=True, ax=ax[1], width=0.9, legend=True)
ax[1].set_ylabel("Escenas por mes")
ax[1].set_xticks(range(0, len(monthly), 3))
ax[1].set_xticklabels([d.strftime("%Y-%m") for d in monthly.index[::3]], rotation=90)
plt.tight_layout()
save(fig, "control_cobertura_escenas.png")

gap = scenes.drop_duplicates("date").sort_values("date")["date"].diff().dt.days
print(f"Días entre escenas: mediana {gap.median():.0f}, P90 {gap.quantile(0.9):.0f}, "
      f"máximo {gap.max():.0f}")


# %% 4. CONTROL: FRACCIONES DE CLASE Y DECISIÓN POR SITIO
fig, axes = plt.subplots(len(SITES), 1, figsize=(12, 2.1 * len(SITES)), sharex=True)
for ax, s in zip(axes, SITES):
    g = FACIES[FACIES["site"] == s].sort_values("date")
    ax.stackplot(g["date"], g["c0"], g["c1"], g["c3"], g["c8"],
                 colors=["#9ecae1", "#ffffff", "#a6761d", "#525252"], alpha=0.9,
                 labels=["hielo (c0)", "nieve (c1)", "detrito (c3)", "sombra (c8)"],
                 edgecolor="0.6", linewidth=0.2)
    ax.axhline(RULES["c1_min"], color="tab:blue", ls="--", lw=0.8)
    ax.axhline(RULES["debris_frac"] * RULES["c3_ref"][s], color="tab:red", ls=":", lw=1.0)
    snow = g[g["snow"] == 1]
    ax.plot(snow["date"], np.full(len(snow), 103), "v", color="k", ms=3, clip_on=False)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"{s}\n%", fontsize=8)
axes[0].legend(ncol=4, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.15))
axes[0].set_title("Fracción del buffer por clase. Triángulos: escena con nieve; "
                  "azul: c1 = umbral; rojo: c3 = fracción de C3_REF", fontsize=9, loc="left")
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.tight_layout()
save(fig, "control_fracciones_de_clase.png")

print("\nComposición mediana del buffer (%) en verano (ene-mar) e invierno (jun-ago):")
FACIES["m"] = FACIES["date"].dt.month
for s in SITES:
    g = FACIES[FACIES["site"] == s]
    su, wi = g[g["m"].isin([1, 2, 3])], g[g["m"].isin([6, 7, 8])]
    print(f"  {s}: verano c0 {su.c0.median():3.0f} c1 {su.c1.median():3.0f} c3 {su.c3.median():3.0f} "
          f"| invierno c0 {wi.c0.median():3.0f} c1 {wi.c1.median():3.0f} c3 {wi.c3.median():3.0f} "
          f"| escenas con nieve {100 * g['snow'].mean():.0f} %")


# %% 5. SERIE DE NIEVE POR SITIO Y DÍAS CON NIEVE POR TEMPORADA
fig, ax = plt.subplots(figsize=(12, 3.6))
for i, s in enumerate(SITES[::-1]):
    snow = SNOW_DAILY[s] == 1
    for conf, alpha in [("obs", 1.0), ("same", 0.6), ("transition", 0.3), ("edge", 0.3)]:
        d = SNOW_DAILY.index[snow & (CONF[s] == conf)]
        ax.bar(d, 0.8, bottom=i - 0.4, width=1.0, color=SITE_COLORS[s], alpha=alpha, lw=0)
    obs = SCENE_DAYS[s].dropna().index
    ax.plot(obs, np.full(len(obs), i + 0.45), "|", color="k", ms=4)
ax.set_yticks(range(len(SITES))); ax.set_yticklabels(SITES[::-1])
ax.set_title("Días con nieve (oscuro: día con escena; claro: interpolado). Marcas: escenas",
             fontsize=9, loc="left")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax.get_xticklabels(), rotation=90)
plt.tight_layout()
save(fig, "serie_nieve_por_sitio.png")

SEASON_DAYS = snow_days_by_season(SNOW_DAILY)
SEASON_DAYS.to_csv(os.path.join(OUT_DIR, "dias_con_nieve_por_temporada.csv"))
print("\nDías con nieve por temporada de ablación (nov-abr):")
print(SEASON_DAYS.to_string())

fig, ax = plt.subplots(figsize=(8, 3.5))
SEASON_DAYS[SITES].plot(kind="bar", ax=ax, color=[SITE_COLORS[s] for s in SITES], width=0.85)
ax.set_ylabel("Días con nieve (nov-abr)")
ax.legend(ncol=3, fontsize=8)
plt.tight_layout()
save(fig, "dias_con_nieve_por_temporada.png")


# %% 6. VALIDACIÓN CONTRA LOS HOBO (4400-DC y 4500-DC)
HOBO = hobo_snow_days()
rows, mats = [], {}
for s in HOBO_INSTALL:
    h = HOBO[HOBO["site"] == s].set_index("date")["hobo"]
    sc = SCENE_DAYS[s].dropna()
    common = sc.index.intersection(h.index)
    rows.append({"site": s, "nivel": "escena", **scores(sc[common], h[common])})
    dd = SNOW_DAILY[s].reindex(h.index).dropna()
    rows.append({"site": s, "nivel": "diario", **scores(dd, h[dd.index])})
    mats[s] = rows[-2]
VALIDATION = pd.DataFrame(rows)
VALIDATION.to_csv(os.path.join(OUT_DIR, "validacion_hobo.csv"), index=False)
print("\nValidación contra los HOBO (nieve si Tmax <= 0.5 °C y amplitud <= 1 °C):")
print(VALIDATION[["site", "nivel", "n", "acc", "bacc", "tpr", "tnr", "fp", "fn"]]
      .to_string(index=False, float_format="%.2f"))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, (s, r) in zip(axes, mats.items()):
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], float)
    cm_pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_pct[i, j]:.0f} %\n({int(cm[i, j])})", ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["sin nieve", "nieve"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["sin nieve", "nieve"])
    ax.set_xlabel("ANDESMAG (escena)"); ax.set_ylabel("HOBO")
    ax.set_title(f"{s}: exactitud {r['acc']:.2f}", fontsize=9)
plt.tight_layout()
save(fig, "validacion_hobo_matrices.png")

# Serie diaria HOBO + ANDESMAG interpolado (figuras S6, S7 y S8 del suplemento)
andesmag_daily = (SNOW_DAILY.rename_axis(index="date", columns="site").stack()
                  .rename("andesmag").reset_index())
HOBO.merge(andesmag_daily, on=["site", "date"], how="left").to_csv(
    os.path.join(OUT_DIR, "validacion_hobo_diaria.csv"), index=False, float_format="%.3f")
