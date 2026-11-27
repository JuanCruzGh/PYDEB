# -*- coding: utf-8 -*-
"""
albedo_estimation.py

Albedo de banda ancha en los sitios de hielo descubierto (4500-I y 4600-I) a
partir de las mismas escenas que usan los mapas de facies ANDESMAG
(Sentinel-2 y Landsat 7/8, 2023-2026), separado en hielo y nieve.

Referencia metodológica: Shaw et al. (2021, J. Glaciol. 67(261), 158-169,
doi:10.1017/jog.2020.102), albedo de glaciares de los Andes extratropicales
con Landsat. Se sigue su procedimiento donde aplica:
  - Conversión de Liang (2001), los mismos coeficientes para todos los
    sensores ajustando los números de banda (OLI: B2, B4, B5, B6, B7;
    ETM+: B1, B3, B4, B5, B7). Para Sentinel-2 (B2, B4, B8, B11, B12) se sigue
    a Naegeli et al. (2017), que aplican la conversión de Liang (2001) a
    Sentinel-2 y validan Liang en glaciares (Shaw et al. lo citan como
    respaldo).
        a = 0.356 azul + 0.130 rojo + 0.373 NIR + 0.085 SWIR1 + 0.072 SWIR2 - 0.0018
  - Albedo fuera de 0.05-1 = sin dato; se descartan píxeles saturados,
    nubosos o con bandeo de ETM+ (bandas de calidad de cada producto).
  - Sombra topográfica: se excluye la escena en un sitio si el sol está por
    debajo del horizonte en ese azimut (horizontes de forcings_v2, el mismo
    DEM de 30 m que la onda corta). Además se descartan los píxeles que el
    mapa de facies marca como sombra.
  - Sin corrección topográfica ni anisotrópica (Shaw et al. la consideran
    despreciable en zonas de hielo poco inclinadas; aquí 9.7 y 12.2 grados;
    también excluyen pendientes > 45 grados, que no hay en estos sitios).
  - Hielo = píxeles que nunca tienen nieve en su análisis; aquí: píxeles del
    buffer de 50 m que NUNCA fueron detrito, con la clase hielo o nieve de
    cada escena según el mapa de facies. Como en Shaw et al., el valor por
    escena es la media de los píxeles válidos y se resume además el fin de
    verano (12 mar-12 abr).
  - Incertidumbre de referencia: +-0.025 (2 desvíos del albedo fuera del
    glaciar sin nieve) y RMSE < 0.1 frente a estaciones (Shaw et al., 2021).
    No hay radiómetros sobre hielo en Horcones Superior para validar.
Diferencias con Shaw et al.: se usa reflectancia de superficie Level 2
(Landsat Collection 2, Sentinel-2 SR armonizado) en lugar de la corrección
DOS, se agrega Sentinel-2 y se usan todas las escenas sin nubes del año, no
solo una por verano. La separación hielo/nieve viene de ANDESMAG y no del
umbral de Otsu en el NIR; el límite de hielo de Shaw et al. (albedo < 0.25)
y el de nieve húmeda (0.60) se muestran como referencia.

Celdas
    0. Configuración
    1. Funciones
    2. Píxeles del buffer sin detrito (mapas de facies locales)
    3. Reflectancia desde GEE (con caché)
    4. Filtros y albedo por píxel y por escena
    5. Control: máscara de píxeles
    6. Serie de albedo por sitio (hielo y nieve)
    7. Distribuciones, resumen, fin de verano, consistencia entre sensores y
       diagnóstico de nieve no detectada
    8. Albedo adoptado por sitio (mediana nov-abr; D19.5) y figuras

Google Earth Engine
    La reflectancia de cada píxel y escena se descarga de Google Earth Engine
    (Landsat Collection 2 Level 2 y Sentinel-2 SR armonizado) y se guarda en
    outputs/albedo_estimation/reflectancia_pixeles.csv. El paquete incluye esa
    caché completa: con REFRESH_GEE = False el script corre sin GEE y
    reproduce el albedo adoptado. Para volver a descargar hace falta una
    cuenta de GEE con un proyecto de Google Cloud habilitado (GEE_PROJECT), el
    paquete earthengine-api y autenticarse una vez (earthengine authenticate).
"""

# %% 0. CONFIGURACIÓN
import os
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PARAMS_CSV = os.path.join(ROOT, "datasets", "aws_interpolation_parameters.csv")
HORIZONS_CSV = os.path.join(ROOT, "datasets", "forcings_v2", "horizons.csv")
OUT_DIR = os.path.join(ROOT, "outputs", "albedo_estimation")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_CSV = os.path.join(OUT_DIR, "reflectancia_pixeles.csv")

_p = pd.read_csv(PARAMS_CSV).set_index("parameter")
FACIES_DIR = os.path.join(ROOT, _p.loc["facies_dir", "source"])   # mismos mapas y buffer que la
BUFFER_SHP = os.path.join(ROOT, _p.loc["snow_buffer", "source"])   # serie de nieve (forcings_PYDEB)

GEE_PROJECT = "your-gee-project"   # proyecto de Google Cloud con Earth Engine (solo si hay que descargar)
REFRESH_GEE = False          # True: vuelve a descargar todo aunque exista la caché

ICE_SITES = ["4500_I", "4600_I"]
SITE_COLORS = {"4500_I": "#2166ac", "4600_I": "#67a9cf"}
DEBRIS, SHADOW = 3, 8
CLASS_NAME = {0: "hielo", 1: "nieve"}
ABLATION_MONTHS = (11, 12, 1, 2, 3, 4)
END_SUMMER = ((3, 12), (4, 12))      # fin de verano (Shaw et al., 2021)
MODEL_ICE_ALBEDO = 0.34      # albedo de hielo publicado que usaba el primer envío (referencia en las figuras)
SHAW_ICE_MAX = 0.25          # Shaw et al. (2021): albedo < 0.25 = hielo
SNOW_LIKE_ALBEDO = 0.60      # límite inferior de nieve húmeda (Cuffey y Paterson, 2010)
ALBEDO_RANGE = (0.05, 1.0)   # Shaw et al. (2021)
SHAW_UNCERTAINTY = 0.025
MIN_VALID_FRAC = 0.99        # fracción del píxel de 30 m sin nube/saturación/relleno

# Liang (2001); Naegeli et al. (2017) para Sentinel-2
LIANG = {"blue": 0.356, "red": 0.130, "nir": 0.373, "swir1": 0.085, "swir2": 0.072}
LIANG_CONST = -0.0018
BANDS = {
    "LC08": {"blue": "SR_B2", "red": "SR_B4", "nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7"},
    "LC09": {"blue": "SR_B2", "red": "SR_B4", "nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7"},
    "LE07": {"blue": "SR_B1", "red": "SR_B3", "nir": "SR_B4", "swir1": "SR_B5", "swir2": "SR_B7"},
    "S2":   {"blue": "B2", "red": "B4", "nir": "B8", "swir1": "B11", "swir2": "B12"},
}
SR_SCALE = {"LC08": (2.75e-5, -0.2), "LC09": (2.75e-5, -0.2), "LE07": (2.75e-5, -0.2),
            "S2": (1e-4, 0.0)}
COLLECTIONS = {
    "LC08": ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC08/C02/T2_L2"],
    "LC09": ["LANDSAT/LC09/C02/T1_L2", "LANDSAT/LC09/C02/T2_L2"],
    "LE07": ["LANDSAT/LE07/C02/T1_L2", "LANDSAT/LE07/C02/T2_L2"],
    "S2":   ["COPERNICUS/S2_SR_HARMONIZED"],
}
REDUCE_SCALE = {"LC08": 30, "LC09": 30, "LE07": 30, "S2": 10}
# Landsat QA_PIXEL: 0 relleno (incluye bandeo ETM+), 1 nube dilatada, 2 cirros,
# 3 nube, 4 sombra de nube. Sentinel-2 SCL: 0 sin dato, 1 saturado/defectuoso,
# 3 sombra de nube, 8-9 nube, 10 cirros.
LANDSAT_QA_BITS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
S2_SCL_BAD = (0, 1, 3, 8, 9, 10)
SENSOR_MARKER = {"LE07": "s", "LC08": "o", "LC09": "o", "S2": "^"}
SENSOR_FAMILY = {"LE07": "Landsat", "LC08": "Landsat", "LC09": "Landsat", "S2": "Sentinel-2"}


# %% 1. FUNCIONES
def scene_info(name):
    """Fecha, sensor e id de la imagen en GEE a partir del nombre del mapa de facies."""
    date = pd.to_datetime(re.search(r"(?<!\d)(\d{8})(?!\d)", name).group(1), format="%Y%m%d")
    m = re.search(r"(L[CE]0\d)_(\d{6})_(\d{8})", name)
    if m:
        return date, m.group(1), f"{m.group(1)}_{m.group(2)}_{m.group(3)}"
    m = re.search(r"(\d{8}T\d{6}_\d{8}T\d{6}_T\w{5})", name)
    return date, "S2", m.group(1)


def facies_pixels():
    """Clase de cada píxel del buffer de los sitios de hielo en cada mapa de facies."""
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask
    from rasterio.transform import xy

    gdf = gpd.read_file(BUFFER_SHP)
    gdf = gdf.set_crs(32719) if gdf.crs is None else gdf.to_crs(32719)
    gdf["site"] = gdf["Site"].str.replace("-", "_")
    gdf = gdf[gdf["site"].isin(ICE_SITES)]
    rows = []
    for tif in sorted(os.listdir(FACIES_DIR)):
        if not tif.endswith(".tif"):
            continue
        date, sensor, img_id = scene_info(tif)
        with rasterio.open(os.path.join(FACIES_DIR, tif)) as src:
            epsg = src.crs.to_epsg()
            for _, b in gdf.iterrows():
                geom = gpd.GeoSeries([b.geometry], crs=32719).to_crs(src.crs).tolist()
                a, tr = mask(src, geom, crop=True, nodata=-9999, filled=True)
                r, c = np.nonzero(a[0] != -9999)
                xs, ys = xy(tr, r, c)                      # centro del píxel
                xs, ys = np.asarray(xs), np.asarray(ys)
                y32719 = ys + 1e7 if epsg == 32619 else ys  # misma zona UTM, otro hemisferio
                for x, y, yk, cls in zip(xs, ys, y32719, a[0][r, c]):
                    rows.append({"raster": tif, "date": date, "sensor": sensor, "img_id": img_id,
                                 "epsg": epsg, "site": b["site"], "x": x, "y": y,
                                 "key": f"{x:.0f}_{yk:.0f}", "cls": int(cls)})
    return pd.DataFrame(rows)


def load_image(ee, sensor, img_id):
    """Imagen de reflectancia de superficie en GEE (Landsat: Tier 1 o Tier 2)."""
    col = None
    for c in COLLECTIONS[sensor]:
        ic = ee.ImageCollection(c).filter(ee.Filter.eq("system:index", img_id))
        col = ic if col is None else col.merge(ic)
    return ee.Image(col.first())


def quality_mask(ee, img, sensor):
    """1 donde el píxel no tiene nube, sombra de nube, saturación ni relleno."""
    if sensor == "S2":
        scl = img.select("SCL")
        ok = ee.Image(1)
        for v in S2_SCL_BAD:
            ok = ok.And(scl.neq(v))
        return ok
    return (img.select("QA_PIXEL").bitwiseAnd(LANDSAT_QA_BITS).eq(0)
            .And(img.select("QA_RADSAT").eq(0)))


def sun_geometry(ee, img, sensor):
    """Elevación y azimut solar de la escena (metadatos de cada producto)."""
    if sensor == "S2":
        return (ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_ZENITH_ANGLE"))),
                ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
    return ee.Number(img.get("SUN_ELEVATION")), ee.Number(img.get("SUN_AZIMUTH"))


def fetch_reflectance(pix):
    """Reflectancia media de cada píxel de 30 m en su escena; guarda una caché incremental.
    Si la caché ya tiene todos los píxeles, no se conecta a GEE."""
    done = (pd.read_csv(CACHE_CSV) if os.path.exists(CACHE_CSV) and not REFRESH_GEE
            else pd.DataFrame(columns=["pid"]))
    todo = pix[~pix["pid"].isin(done["pid"])]
    n_todo = todo["raster"].nunique()
    print(f"Escenas por descargar: {n_todo} (en caché: {done['pid'].nunique()} píxeles)")
    if n_todo == 0:
        return done
    import ee
    ee.Initialize(project=GEE_PROJECT)
    new = []
    for k, (raster, g) in enumerate(todo.groupby("raster"), 1):
        sensor, img_id, epsg = g["sensor"].iloc[0], g["img_id"].iloc[0], int(g["epsg"].iloc[0])
        names = BANDS[sensor]
        feats = [ee.Feature(ee.Geometry.Rectangle([x - 15, y - 15, x + 15, y + 15],
                                                  f"EPSG:{epsg}", False), {"pid": pid})
                 for pid, x, y in zip(g["pid"], g["x"], g["y"])]
        try:
            img0 = load_image(ee, sensor, img_id)
            ok = quality_mask(ee, img0, sensor)
            img = (img0.select(list(names.values()), list(names.keys())).updateMask(ok)
                   .addBands(ok.rename("valid").toFloat()))
            el, az = sun_geometry(ee, img0, sensor)
            fc = (img.reduceRegions(ee.FeatureCollection(feats), ee.Reducer.mean(),
                                    scale=REDUCE_SCALE[sensor])
                  .map(lambda f: f.set("sun_elev", el, "sun_az", az))).getInfo()
            for f in fc["features"]:
                pr = f["properties"]
                new.append({"pid": pr["pid"], "valid": pr.get("valid", np.nan),
                            "sun_elev": pr.get("sun_elev", np.nan),
                            "sun_az": pr.get("sun_az", np.nan),
                            **{b: pr.get(b, np.nan) for b in names}})
        except Exception as e:                 # imagen ausente en GEE u otro error
            print(f"  {raster}: sin reflectancia ({str(e)[:80]})")
            new += [{"pid": pid} for pid in g["pid"]]
        if k % 20 == 0 or k == n_todo:
            out = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
            out.to_csv(CACHE_CSV, index=False)
            print(f"  {k}/{n_todo} escenas", flush=True)
    return pd.concat([done, pd.DataFrame(new)], ignore_index=True) if new else done


def liang_albedo(df):
    """Albedo de banda ancha (Liang, 2001) a partir de los DN de cada sensor."""
    gain = df["sensor"].map(lambda s: SR_SCALE[s][0])
    offset = df["sensor"].map(lambda s: SR_SCALE[s][1])
    alb = pd.Series(LIANG_CONST, index=df.index)
    for band, coef in LIANG.items():
        alb += coef * (df[band] * gain + offset)
    return alb


def in_cast_shadow(df, horizons):
    """True si el sol está por debajo del horizonte del sitio en su azimut."""
    out = pd.Series(False, index=df.index)
    az = horizons.index.to_numpy()
    for s, g in df.groupby("site"):
        h = np.interp(g["sun_az"].to_numpy(), az, horizons[s].to_numpy(), period=360)
        out[g.index] = g["sun_elev"].to_numpy() < h
    return out


def season_of(ts):
    return f"{ts.year}-{ts.year + 1}" if ts.month >= 11 else f"{ts.year - 1}-{ts.year}"


def is_end_summer(dates):
    md = dates.dt.month * 100 + dates.dt.day
    (m0, d0), (m1, d1) = END_SUMMER
    return md.between(m0 * 100 + d0, m1 * 100 + d1)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Figura: {path}")


# %% 2. PÍXELES DEL BUFFER SIN DETRITO
ALL_PIX = facies_pixels()
per_key = (ALL_PIX.groupby(["site", "key"])
           .agg(n_obs=("cls", "size"), n_debris=("cls", lambda c: int((c == DEBRIS).sum())),
                epsg=("epsg", "first"))
           .reset_index())
per_key["never_debris"] = per_key["n_debris"] == 0
VALID_KEYS = per_key[per_key["never_debris"]]
print("Píxeles del buffer (por grilla de 30 m) y los que nunca fueron detrito:")
for s in ICE_SITES:
    k = per_key[per_key["site"] == s]
    by_grid = k[k["never_debris"]].groupby("epsg").size().rename({32719: "S2", 32619: "Landsat"})
    print(f"  {s}: {len(k)} píxeles, {int(k['never_debris'].sum())} nunca detrito "
          f"({by_grid.to_dict()})")

_valid_pix = ALL_PIX.merge(VALID_KEYS[["site", "key"]], on=["site", "key"])
PIX = _valid_pix[_valid_pix["cls"].isin(CLASS_NAME)].copy()
PIX["pid"] = PIX["raster"] + "|" + PIX["site"] + "|" + PIX["key"]
print(f"Observaciones píxel-escena de hielo o nieve: {len(PIX)} en {PIX['raster'].nunique()} "
      f"escenas; sombra según facies: {int((_valid_pix['cls'] == SHADOW).sum())}")


# %% 3. REFLECTANCIA DESDE GEE (usa la caché; descargar tarda varios minutos)
REFL = fetch_reflectance(PIX)


# %% 4. FILTROS Y ALBEDO POR PÍXEL Y POR ESCENA
HORIZONS = pd.read_csv(HORIZONS_CSV).set_index("azimuth_deg")
ALB = PIX.merge(REFL, on="pid", how="left")
ALB["albedo"] = liang_albedo(ALB)
ALB["clase"] = ALB["cls"].map(CLASS_NAME)
ALB["month"] = ALB["date"].dt.month
ALB["familia"] = ALB["sensor"].map(SENSOR_FAMILY)

n0 = len(ALB)
f_img = ALB["sun_elev"].notna()
f_qa = f_img & (ALB["valid"] >= MIN_VALID_FRAC)
f_shadow = f_qa & ~in_cast_shadow(ALB.fillna({"sun_elev": 90, "sun_az": 0}), HORIZONS)
f_range = f_shadow & ALB["albedo"].between(*ALBEDO_RANGE)
print("Filtros (píxeles-escena):")
print(f"  hielo o nieve sin detrito nunca: {n0}")
print(f"  con imagen en GEE:               {int(f_img.sum())}")
print(f"  sin nube/saturación/relleno:     {int(f_qa.sum())}")
print(f"  sol sobre el horizonte del sitio: {int(f_shadow.sum())}")
print(f"  albedo entre {ALBEDO_RANGE[0]} y {ALBEDO_RANGE[1]}:      {int(f_range.sum())}")
ALB = ALB[f_range].copy()
ALB.drop(columns=["pid"]).to_csv(os.path.join(OUT_DIR, "albedo_pixeles.csv"), index=False)

SCENE = (ALB.groupby(["site", "date", "sensor", "familia", "clase"])["albedo"]
         .agg(albedo="mean", sd="std", n_pix="size").reset_index())
SCENE.to_csv(os.path.join(OUT_DIR, "albedo_escena.csv"), index=False)
print(f"Escenas con albedo: {SCENE['date'].nunique()} fechas")


# %% 5. CONTROL: MÁSCARA DE PÍXELES
fig, axes = plt.subplots(1, len(ICE_SITES), figsize=(10, 4.5))
for ax, s in zip(axes, ICE_SITES):
    k = per_key[per_key["site"] == s].copy()
    k["xk"] = k["key"].str.split("_").str[0].astype(float)
    k["yk"] = k["key"].str.split("_").str[1].astype(float)
    frac = k["n_debris"] / k["n_obs"]
    for grid, mk in [(32719, "^"), (32619, "o")]:
        g = (k["epsg"] == grid).to_numpy()
        sc = ax.scatter(k.loc[g, "xk"], k.loc[g, "yk"], c=frac[g], cmap="YlOrBr", vmin=0, vmax=0.5,
                        marker=mk, s=160, linewidths=1.5,
                        edgecolors=np.where(k.loc[g, "never_debris"], "k", "r"),
                        label="Sentinel-2" if grid == 32719 else "Landsat")
    ax.set_title(f"{s}: borde negro = nunca detrito", fontsize=9)
    ax.set_aspect("equal"); ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
fig.colorbar(sc, ax=axes, label="fracción de escenas con detrito")
save(fig, "control_mascara_pixeles.png")


# %% 6. SERIE DE ALBEDO POR SITIO (HIELO Y NIEVE)
fig, axes = plt.subplots(len(ICE_SITES), 1, figsize=(12, 3.4 * len(ICE_SITES)), sharex=True)
for ax, s in zip(axes, ICE_SITES):
    for y0 in range(2022, 2026):
        ax.axvspan(pd.Timestamp(f"{y0}-11-01"), pd.Timestamp(f"{y0 + 1}-05-01"),
                   color="0.93", zorder=0)
    g = SCENE[SCENE["site"] == s]
    for clase, color in [("hielo", SITE_COLORS[s]), ("nieve", "0.6")]:
        for sensor, mk in SENSOR_MARKER.items():
            h = g[(g["clase"] == clase) & (g["sensor"] == sensor)]
            if len(h):
                ax.scatter(h["date"], h["albedo"], marker=mk, s=18, color=color,
                           edgecolor="k" if clase == "hielo" else "none", lw=0.3,
                           label=f"{clase} ({sensor})", zorder=3)
    ice = g[g["clase"] == "hielo"].set_index("date")["albedo"].sort_index()
    ice = ice.groupby(level=0).mean()
    if len(ice):
        ax.plot(ice.rolling("30D", center=True, min_periods=2).median(),
                color=SITE_COLORS[s], lw=1.2, zorder=2)
    ax.axhline(MODEL_ICE_ALBEDO, color="k", ls="--", lw=0.8)
    ax.axhline(SHAW_ICE_MAX, color="0.3", ls="-.", lw=0.6)
    ax.axhline(SNOW_LIKE_ALBEDO, color="tab:red", ls=":", lw=0.8)
    ax.set_ylim(0, 1); ax.set_ylabel(f"{s}\nalbedo")
    ax.legend(fontsize=6, ncol=6, loc="upper left")
axes[0].set_title("Media por escena de los píxeles sin detrito. Gris: nov-abr; línea: mediana móvil "
                  "30 d del hielo; --: modelo (0.34); -.: hielo según Shaw et al. (0.25); "
                  "..: nieve húmeda (0.60)", fontsize=8, loc="left")
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(axes[-1].get_xticklabels(), rotation=90)
plt.tight_layout()
save(fig, "serie_albedo_hielo_nieve.png")


# %% 7. DISTRIBUCIONES, RESUMEN Y DIAGNÓSTICO
fig, axes = plt.subplots(2, len(ICE_SITES), figsize=(12, 7))
for j, s in enumerate(ICE_SITES):
    g = ALB[(ALB["site"] == s) & (ALB["clase"] == "hielo")]
    ax = axes[0, j]
    ax.boxplot([g.loc[g["month"] == m, "albedo"].to_numpy() for m in range(1, 13)],
               showfliers=True, flierprops={"markersize": 2})
    for v, st, c in [(MODEL_ICE_ALBEDO, "--", "k"), (SHAW_ICE_MAX, "-.", "0.3"),
                     (SNOW_LIKE_ALBEDO, ":", "tab:red")]:
        ax.axhline(v, color=c, ls=st, lw=0.8)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(range(1, 13))
    ax.set_xlabel("mes"); ax.set_ylabel("albedo"); ax.set_ylim(0, 1)
    ax.set_title(f"{s}: píxeles clasificados como hielo", fontsize=9)
    ax = axes[1, j]
    a = ALB[(ALB["site"] == s) & ALB["month"].isin(ABLATION_MONTHS)]
    bins = np.linspace(0, 1, 41)
    for clase, color in [("hielo", SITE_COLORS[s]), ("nieve", "0.6")]:
        ax.hist(a.loc[a["clase"] == clase, "albedo"], bins=bins, color=color, alpha=0.7,
                label=f"{clase} (facies)")
    for v, st, c in [(MODEL_ICE_ALBEDO, "--", "k"), (SHAW_ICE_MAX, "-.", "0.3"),
                     (SNOW_LIKE_ALBEDO, ":", "tab:red")]:
        ax.axvline(v, color=c, ls=st, lw=0.8)
    ax.set_xlabel("albedo (nov-abr)"); ax.set_ylabel("píxeles-escena"); ax.legend(fontsize=8)
plt.tight_layout()
save(fig, "albedo_distribuciones.png")

rows = []
for s in ICE_SITES:
    for clase in CLASS_NAME.values():
        g = ALB[(ALB["site"] == s) & (ALB["clase"] == clase)]
        for periodo, sel in [("todo", g), ("nov-abr", g[g["month"].isin(ABLATION_MONTHS)]),
                             ("ene-mar", g[g["month"].isin([1, 2, 3])]),
                             ("fin de verano", g[is_end_summer(g["date"])])]:
            if len(sel):
                rows.append({"site": s, "clase": clase, "periodo": periodo,
                             "escenas": sel["date"].nunique(), "pixeles": len(sel),
                             "media": sel["albedo"].mean(), "mediana": sel["albedo"].median(),
                             "p10": sel["albedo"].quantile(0.1), "p90": sel["albedo"].quantile(0.9),
                             "frac_ge_060": (sel["albedo"] >= SNOW_LIKE_ALBEDO).mean()})
SUMMARY = pd.DataFrame(rows)
SUMMARY.to_csv(os.path.join(OUT_DIR, "albedo_resumen.csv"), index=False)
print("\nAlbedo por sitio, clase y período (píxeles sin detrito):")
print(SUMMARY.to_string(index=False, float_format="%.3f"))

ice_sc = SCENE[SCENE["clase"] == "hielo"].copy()
ice_sc["temporada"] = ice_sc["date"].map(season_of)
print("\nHielo, fin de verano (12 mar-12 abr, Shaw et al., 2021): media de escenas por año")
es = ice_sc[is_end_summer(ice_sc["date"])]
print(es.groupby([es["date"].dt.year, "site"])["albedo"].agg(["mean", "count"]).unstack("site")
      .round(3).to_string())
print("\nHielo, nov-abr por temporada (mediana de escenas):")
print(ice_sc[ice_sc["date"].dt.month.isin(ABLATION_MONTHS)]
      .pivot_table(index="temporada", columns="site", values="albedo", aggfunc="median")
      .round(3).to_string())

print("\nConsistencia entre sensores: escenas de hielo Landsat y Sentinel-2 a <= 1 día")
for s in ICE_SITES:
    g = ice_sc[ice_sc["site"] == s]
    L, S = g[g["familia"] == "Landsat"], g[g["familia"] == "Sentinel-2"]
    pairs = [(r.albedo, S.loc[(S["date"] - r.date).abs() <= pd.Timedelta(days=1), "albedo"].mean())
             for r in L.itertuples()]
    pairs = np.array([p for p in pairs if np.isfinite(p[1])])
    if len(pairs):
        d = pairs[:, 0] - pairs[:, 1]
        print(f"  {s}: {len(d)} pares, Landsat - Sentinel-2 = {d.mean():+.3f} "
              f"(RMSD {np.sqrt((d ** 2).mean()):.3f})")
    else:
        print(f"  {s}: sin pares (solo hay píxeles válidos de una grilla)")

print(f"\nDiagnóstico: fracción de píxeles clasificados como HIELO con albedo >= {SNOW_LIKE_ALBEDO} "
      f"(probable nieve no detectada), por mes:")
ice_px = ALB[ALB["clase"] == "hielo"]
print((ice_px.assign(snowlike=ice_px["albedo"] >= SNOW_LIKE_ALBEDO)
       .pivot_table(index="month", columns="site", values="snowlike", aggfunc="mean")
       .round(2).to_string()))


# %% 8. ALBEDO ADOPTADO POR SITIO Y FIGURAS DE JUSTIFICACIÓN (D19.5)
# Valor adoptado: mediana de las medias por escena del hielo en nov-abr,
# redondeada a 0.01. La ventana coincide con la temporada de ablación del
# modelo y cubre los períodos entre lecturas de balizas.
N_BOOT = 5000
rng = np.random.default_rng(42)
ice_sc = SCENE[SCENE["clase"] == "hielo"].copy()
ice_sc["month"] = ice_sc["date"].dt.month
ice_sc["temporada"] = ice_sc["date"].map(season_of)
ice_abl = ice_sc[ice_sc["month"].isin(ABLATION_MONTHS)]
print(ice_abl.groupby("site")["albedo"].agg(["median", "std", "size"]).round(3))


def boot_median(v):
    return np.median(rng.choice(v, (N_BOOT, len(v))), axis=1)


ADOPTED, BOOT, rows = {}, {}, []
for s in ICE_SITES:
    v = ice_abl.loc[ice_abl["site"] == s, "albedo"].to_numpy()
    BOOT[s] = boot_median(v)
    ADOPTED[s] = round(float(np.median(v)), 2)
    rows.append({"site": s, "escenas_nov_abr": len(v), "mediana": np.median(v),
                 "adoptado": ADOPTED[s], "ic95_mediana_bajo": np.percentile(BOOT[s], 2.5),
                 "ic95_mediana_alto": np.percentile(BOOT[s], 97.5),
                 "p10": np.percentile(v, 10), "p25": np.percentile(v, 25),
                 "p75": np.percentile(v, 75), "p90": np.percentile(v, 90),
                 "albedo_anterior": MODEL_ICE_ALBEDO})
ADOPT = pd.DataFrame(rows)
ADOPT.to_csv(os.path.join(OUT_DIR, "albedo_adoptado.csv"), index=False)
diff = BOOT["4600_I"] - BOOT["4500_I"]
print("\nAlbedo de hielo adoptado (mediana de escenas nov-abr):")
print(ADOPT.to_string(index=False, float_format="%.3f"))
print(f"Diferencia 4600-I - 4500-I: {np.median(diff):+.3f} "
      f"(IC95 {np.percentile(diff, 2.5):+.3f} a {np.percentile(diff, 97.5):+.3f})")

# Robustez del valor frente a la ventana, el estadístico y el sensor
rob = []
for s in ICE_SITES:
    g = ice_sc[ice_sc["site"] == s]
    px = ALB[(ALB["site"] == s) & (ALB["clase"] == "hielo")]
    cases = {
        "nov-abr, mediana de escenas (adoptado)": g[g["month"].isin(ABLATION_MONTHS)]["albedo"].median(),
        "nov-abr, media de escenas": g[g["month"].isin(ABLATION_MONTHS)]["albedo"].mean(),
        "nov-abr, mediana de píxeles": px[px["month"].isin(ABLATION_MONTHS)]["albedo"].median(),
        "dic-mar, mediana de escenas": g[g["month"].isin([12, 1, 2, 3])]["albedo"].median(),
        "ene-mar, mediana de escenas": g[g["month"].isin([1, 2, 3])]["albedo"].median(),
        "fin de verano (Shaw et al.)": g[is_end_summer(g["date"])]["albedo"].median(),
        "nov-abr, solo Sentinel-2": g[g["month"].isin(ABLATION_MONTHS)
                                      & (g["familia"] == "Sentinel-2")]["albedo"].median(),
        "nov-abr, solo Landsat": g[g["month"].isin(ABLATION_MONTHS)
                                   & (g["familia"] == "Landsat")]["albedo"].median(),
    }
    rob += [{"site": s, "estadistico": k, "albedo": v} for k, v in cases.items()]
ROB = pd.DataFrame(rob).pivot(index="estadistico", columns="site", values="albedo")
ROB = ROB.reindex(list(cases))
ROB.to_csv(os.path.join(OUT_DIR, "albedo_robustez.csv"))
print("\nRobustez del valor adoptado:")
print(ROB.round(3).to_string())

MONTH_ORDER = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (a) ciclo anual
ax = axes[0, 0]
ax.axvspan(3.5, 9.5, color="0.93", zorder=0)
for k, s in enumerate(ICE_SITES):
    g = ice_sc[ice_sc["site"] == s].groupby("month")["albedo"]
    med = g.median().reindex(MONTH_ORDER)
    q1, q3 = g.quantile(0.25).reindex(MONTH_ORDER), g.quantile(0.75).reindex(MONTH_ORDER)
    x = np.arange(12) + (k - 0.5) * 0.15
    ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt="o-", color=SITE_COLORS[s], ms=4,
                capsize=2, label=s)
    ax.axhline(ADOPTED[s], color=SITE_COLORS[s], ls="--", lw=1)
ax.axhline(MODEL_ICE_ALBEDO, color="k", ls=":", lw=1, label="anterior (0.34)")
ax.set_xticks(range(12)); ax.set_xticklabels(MONTH_ORDER)
ax.set_xlabel("mes (gris: nov-abr)"); ax.set_ylabel("albedo del hielo")
ax.set_title("(a) Ciclo anual: mediana y rango intercuartil de escenas", fontsize=9, loc="left")
ax.legend(fontsize=8)

# (b) distribución nov-abr y valor adoptado
ax = axes[0, 1]
for k, s in enumerate(ICE_SITES):
    v = ice_abl.loc[ice_abl["site"] == s, "albedo"].to_numpy()
    ax.boxplot(v, positions=[k], widths=0.5, showfliers=False)
    ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=8, color=SITE_COLORS[s], alpha=0.6)
    r = ADOPT.set_index("site").loc[s]
    ax.errorbar(k + 0.38, r["mediana"], yerr=[[r["mediana"] - r["ic95_mediana_bajo"]],
                                                [r["ic95_mediana_alto"] - r["mediana"]]],
                fmt="D", color="k", capsize=3)
    ax.text(k + 0.45, r["adoptado"], f"{r['adoptado']:.2f}\n(n={int(r['escenas_nov_abr'])})",
            va="center", fontsize=8)
ax.axhline(MODEL_ICE_ALBEDO, color="k", ls=":", lw=1)
ax.set_xticks(range(len(ICE_SITES))); ax.set_xticklabels(ICE_SITES); ax.set_xlim(-0.6, 1.9)
ax.set_ylabel("albedo del hielo (escenas nov-abr)")
ax.set_title(f"(b) Nov-abr: escenas, mediana e IC95 (bootstrap). Diferencia "
             f"{np.median(diff):+.3f} [{np.percentile(diff, 2.5):+.3f}, "
             f"{np.percentile(diff, 97.5):+.3f}]", fontsize=9, loc="left")

# (c) mediana por temporada
ax = axes[1, 0]
seasons = sorted(ice_abl["temporada"].unique())
for k, s in enumerate(ICE_SITES):
    g = ice_abl[ice_abl["site"] == s].groupby("temporada")["albedo"]
    med, n = g.median().reindex(seasons), g.size().reindex(seasons)
    x = np.arange(len(seasons)) + (k - 0.5) * 0.25
    ax.bar(x, med, width=0.25, color=SITE_COLORS[s], label=s)
    for xi, m, ni in zip(x, med, n):
        ax.text(xi, m + 0.005, f"{int(ni) if np.isfinite(ni) else 0}", ha="center", fontsize=7)
    ax.axhline(ADOPTED[s], color=SITE_COLORS[s], ls="--", lw=1)
ax.axhline(MODEL_ICE_ALBEDO, color="k", ls=":", lw=1)
ax.set_xticks(range(len(seasons))); ax.set_xticklabels(seasons)
ax.set_ylim(0.2, 0.5); ax.set_ylabel("mediana nov-abr")
ax.set_title("(c) Mediana por temporada (números: escenas)", fontsize=9, loc="left")
ax.legend(fontsize=8)

# (d) robustez
ax = axes[1, 1]
y = np.arange(len(ROB))
for k, s in enumerate(ICE_SITES):
    ax.plot(ROB[s], y + (k - 0.5) * 0.2, "o", color=SITE_COLORS[s], label=s)
    ax.axvline(ADOPTED[s], color=SITE_COLORS[s], ls="--", lw=1)
ax.axvline(MODEL_ICE_ALBEDO, color="k", ls=":", lw=1)
ax.set_yticks(y); ax.set_yticklabels(ROB.index, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("albedo del hielo")
ax.set_title("(d) Sensibilidad a la ventana, el estadístico y el sensor", fontsize=9, loc="left")
ax.legend(fontsize=8)
plt.tight_layout()
save(fig, "albedo_adoptado_justificacion.png")
