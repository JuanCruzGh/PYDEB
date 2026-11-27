# -*- coding: utf-8 -*-
"""
plots_main_manuscript.py

Figuras del manuscrito principal (PYDEB, versión 1.0.1).

Una celda (# %%) por figura. Correr primero la celda 0 (rutas, estilo y
funciones comunes); después cada figura se corre sola y en cualquier orden.
Ninguna figura usa variables creadas por otra celda de figura: todo se lee
de archivos.

Rutas: todas están en la celda 0 y apuntan a datasets/ (insumos) o
outputs/ (salidas de los scripts), dentro de la carpeta del paquete.

  Fig. 1  Ubicación del área de estudio
  Fig. 2  Ablación acumulada modelada y balizas
  Fig. 3  Temperatura del detrito y flujo conductivo: observado y modelado
  Fig. 4  Balance de energía estacional y diurno por tipo de superficie
  Fig. 5  Ablación diaria por componente y cobertura de nieve
  Fig. 6  Sensibilidad de la ablación a z0 y k
  Fig. 7  Curvas de Østrem
"""

# %% 0. RUTAS, ESTILO Y FUNCIONES COMUNES
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# --------------------------------------------------------------------- RUTAS
ROOT     = Path(__file__).resolve().parents[1]      # carpeta del paquete
DATASETS = ROOT / "datasets"
OUTPUTS  = ROOT / "outputs"
FIG_DIR  = OUTPUTS / "plots_main_manuscript"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Módulos del modelo: config.py (parámetros adoptados por sitio) y gapfill.py
# (relleno de vacíos D13.1).
PYDEB_DIR = ROOT / "scripts" / "PYDEB_rev1"

# Forzantes horarios por sitio, met_data_<sitio>.csv (date, snow_presence, ...).
FORCING_DIR = DATASETS / "forcings_v2"

# Salidas de DEBruncode.py por sitio:
#   outputs_<sitio>_<período>.csv  serie horaria: regime, flujos (W m-2),
#                                  fusión y sublimación (m w.e.), T_s y T_d_i
#   ablation_filled_<sitio>.csv    ablación horaria con el relleno D13.1
#                                  (ablation_m_we)
MODEL_RUN_DIR = OUTPUTS / "pydeb_runs"          # se regenera con los parámetros nuevos

# Coordenadas de sitios y AWS (filas lon_<id> y lat_<id>), de forcings_PYDEB.py.
PARAMS_CSV = DATASETS / "aws_interpolation_parameters.csv"

# DEM de 30 m de la Fig. 1 (sombreado de fondo y curvas de nivel del panel c):
# recorte de DEM-AC-30m (SRTM 30 m, Andes Centrales; alturas sobre el nivel del
# mar). La figura publicada usa la ortoimagen y el DEM Pléiades de marzo de
# 2024 (curvas en m s.n.m. con EGM2008), que no se distribuyen por la licencia
# de Airbus.
DEM_TIF = DATASETS / "dem_hs_rsun_clip.tif"

# Cotas EGM2008 de sitios y estaciones (GNSS de feb-2024 y geoide de Copernicus
# GLO-30; el CSV se incluye ya calculado).
SITE_ELEV_CSV = DATASETS / "site_elevations_egm2008.csv"

# Balizas: site, start_date, end_date, cum_ablation_mweq, cum_ablation_err_mweq.
STAKES_XLSX = DATASETS / "ablation_stakes_v1.xlsx"

# Termistores HOBO en el detrito de 4400-DC y 4500-DC, cada 30 min:
# 'Fecha/hora (Argentina Standard Time)', temperature (°C), depth (cm), site.
HOBO_CSV = DATASETS / "HOBO_HS_ALL.csv"

# Barridos de parameters_sensibility.py (ablación total, m w.e.; D20.3):
#   sensibilidad_z0_datos.csv  índice z0, una columna por sitio
#   sensibilidad_k_datos.csv   índice k, una columna por sitio con detrito
#   sensibilidad_resumen.csv   site, parameter, opt, meas, d_abl_pct, elasticidad
SENS_DIR = OUTPUTS / "parameters_sensibility"

# Tabla 4 (equifinality_ablation_effect.py): site, k_opt, k_meas, k_acc_min/max,
# z0_opt, z0_meas, z0_acc_min/max, opt_aceptable, rmse_opt, rmse_meas (contra
# las balizas, período de cada una), abl_opt, abl_meas, delta_abl_pct (años
# hidrológicos 2023/24 y 2024/25, D26.11).
TABLE4_CSV = OUTPUTS / "sweep_parameters" / "tabla4_parametros_optimizados_vs_medidos.csv"

# k medido con los HOBO (thermal_conductivity.py): site, mediana (W m-1 K-1).
K_MEAS_CSV = OUTPUTS / "thermal_conductivity" / "thermal_conductivity_k_estadisticos.csv"

# z0 medido sobre los DEM VANT (z0_DEMestimation.py): site, z0_median (m).
Z0_MEAS_CSV = OUTPUTS / "z0_DEMestimation" / "z0_rounce_estadisticos.csv"

# Curvas de Østrem (ostrem_curves.py, D20.5):
#   ostrem_familia_curvas.csv   site, d_m, ablation_opt, ablation_band_min,
#                               ablation_band_max (m w.e. a-1; d_m = 0 es hielo)
#   ostrem_familia_balizas.csv  site, d_m, d_err, rate, rate_err (m w.e. a-1)
OSTREM_DIR = OUTPUTS / "ostrem_curves"

# Capas del mapa de ubicación (Fig. 1). No se distribuyen con el paquete;
# si se copian en datasets/fig01_layers/, la celda de la Fig. 1 las usa.
LAYERS_DIR       = DATASETS / "fig01_layers"
GLACIER_SHP      = LAYERS_DIR / "Horcones_superior.shp"         # contorno del glaciar (ING)
GLACIERS_ARG_SHP = LAYERS_DIR / "ING_ARG_central_andes.shp"     # Inventario Nacional de Glaciares,
                                                                # recortado al recuadro del panel b
BASIN_SHP        = LAYERS_DIR / "CuencaRioMendozaDissolve.shp"  # cuenca del río Mendoza (ING)
COUNTRIES_SHP    = LAYERS_DIR / "ne_10m_admin_0_countries.shp"  # Natural Earth 1:10m

# ------------------------------------------------------- MÓDULOS DEL MODELO
if str(PYDEB_DIR) in sys.path:
    sys.path.remove(str(PYDEB_DIR))
sys.path.insert(0, str(PYDEB_DIR))
for _module in ("config", "gapfill"):      # descarta módulos homónimos ya cargados
    sys.modules.pop(_module, None)
from config import CONSTANTS, MODEL, SITES
from gapfill import GAP_MIN_HOURS_VALID, GAP_SNOW_FRAC, fill_daily_gaps

# Años hidrológicos (abril a marzo) de las figuras y cifras del modelo (D26.2).
# Regla: todo lo que no sean lecturas de balizas o datos medidos una vez por
# año se resume por año hidrológico, nunca por año calendario. Son los dos
# años completos que simula el modelo (22-02-2023 a 28-02-2026; al 2025/26 le
# falta marzo de 2026). Los seis sitios se simulan en los dos años, aunque las
# balizas de I y T empiezan en feb-2024.
HYDRO_YEARS = {"2023/24": (pd.Timestamp("2023-04-01"), pd.Timestamp("2024-04-01")),
               "2024/25": (pd.Timestamp("2024-04-01"), pd.Timestamp("2025-04-01"))}


def hydro_year(dates):
    """Etiqueta del año hidrológico de cada fecha (NaN fuera de HYDRO_YEARS)."""
    dates = pd.DatetimeIndex(dates)
    label = pd.Series(np.nan, index=dates, dtype=object)
    for name, (start, end) in HYDRO_YEARS.items():
        label[(dates >= start) & (dates < end)] = name
    return label.to_numpy()

# --------------------------------------------------------------------- ESTILO
CM  = 1 / 2.54
DPI = 300
SITE_COLORS = {
    "4500_I":  "#35978f", "4600_I":  "#005046",
    "4500_T":  "silver",  "4600_T":  "grey",
    "4400_DC": "#bf812d", "4500_DC": "#6e4007",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5,
})


# ------------------------------------------------------------------ FUNCIONES
def site_label(site):
    """'4500_DC' -> '4500-DC'."""
    return site.replace("_", "-")


def model_output(site):
    """Serie horaria de DEBruncode.py del sitio (exige un único archivo)."""
    files = sorted(MODEL_RUN_DIR.glob(f"outputs_{site}_*.csv"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"Se esperaba un outputs_{site}_*.csv en {MODEL_RUN_DIR}; hay {len(files)}.")
    return pd.read_csv(files[0], parse_dates=["Fecha"])


def daily_snow_fraction(site, days):
    """Fracción diaria de horas con nieve en el forzante (0-1)."""
    met = pd.read_csv(FORCING_DIR / f"met_data_{site}.csv", parse_dates=["date"],
                      usecols=["date", "snow_presence"]).set_index("date")
    return (met["snow_presence"].fillna(0).resample("D").mean()
            .reindex(days).fillna(0))


def read_stakes():
    stakes = pd.read_excel(STAKES_XLSX)
    for col in ("start_date", "end_date"):
        stakes[col] = pd.to_datetime(stakes[col])
    return stakes


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.show()
    print(f"Figura guardada en {path.with_suffix('.png')} (+ PDF)")


# %% FIGURA 1 — Ubicación del área de estudio
# a: Sudamérica | b: Andes Centrales, glaciares (ING Argentina) y cuenca del
#    río Mendoza
# c: sombreado del DEM de 30 m, contorno del glaciar, curvas de nivel, sitios
#    de balizas y AWS. (Figura publicada: ortoimagen y DEM Pléiades, más el
#    inventario chileno IPG 2022; no se distribuyen.)
# Las capas del mapa (datasets/fig01_layers/: inventario de glaciares y Natural
# Earth) no se distribuyen con el paquete. Sin ellas la figura se saltea y el
# resto del script corre igual.
if not LAYERS_DIR.exists():
    print("Fig. 1: faltan las capas de datasets/fig01_layers/ (no se distribuyen); se saltea.")
else:
    from matplotlib.colors import LightSource
    import geopandas as gpd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    from shapely.geometry import box

    UTM       = "EPSG:32719"
    EXTENT_C  = (397700, 401300, 6386400, 6389700)   # panel c: xmin, xmax, ymin, ymax (UTM 19S)
    EXTENT_B  = (-72.0, -67.6, -36.4, -31.6)         # panel b: lon y lat
    EXTENT_A  = (-82.0, -34.0, -56.0, 13.0)          # panel a
    ACONCAGUA = (-70.0109, -32.6532)                 # lon, lat
    DEM_STEP     = 10      # m, remuestreo bilineal del DEM de 30 m (sombreado y curvas)
    CONTOUR_STEP = 100     # m
    GRID_LON = [-70.08, -70.06]
    GRID_LAT = [-32.65, -32.64, -32.63]
    LAND, OCEAN = "#f2efe9", "#dbe7ee"
    GLACIER_GREEN, BASIN_COLOR, STUDY_RED = "#00594f", "#7fcdbb", "#e05a5a"

    # Orden de la leyenda y desplazamiento de la etiqueta de cada sitio (puntos;
    # dx > 0 etiqueta a la derecha del punto, dx < 0 a la izquierda)
    MAP_SITES = {"4600_I": (6, 3), "4500_I": (-6, 7), "4600_T": (6, -7),
                 "4500_T": (6, -8), "4500_DC": (-6, 7), "4400_DC": (-6, 7)}
    AWS = {"MUL_C1": "AWS\nMulas-C1", "MUL_C2": "AWS\nMulas-C2"}

    HALO_DARK  = [pe.withStroke(linewidth=1.6, foreground="0.15")]
    HALO_LIGHT = [pe.withStroke(linewidth=1.8, foreground="white")]

    plt.rcParams.update({"font.size": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})

    # --- coordenadas de sitios y AWS --------------------------------------------
    params = pd.read_csv(PARAMS_CSV).set_index("parameter")["value"]
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    to_geo = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    xy = {key: to_utm.transform(float(params[f"lon_{key}"]), float(params[f"lat_{key}"]))
          for key in list(MAP_SITES) + list(AWS)}

    xmin, xmax, ymin, ymax = EXTENT_C

    # --- DEM de 30 m: sombreado de fondo y curvas de nivel ------------------------
    # SRTM: alturas sobre el nivel del mar, sin corrección de geoide.
    with rasterio.open(DEM_TIF) as src:
        win = from_bounds(xmin, ymin, xmax, ymax, src.transform)
        shape = (int(win.height * src.res[1] / DEM_STEP), int(win.width * src.res[0] / DEM_STEP))
        dem = src.read(1, window=win, out_shape=shape, resampling=Resampling.bilinear,
                       masked=True).filled(np.nan).astype(float)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(dem, dx=DEM_STEP, dy=DEM_STEP)
    rgb = plt.cm.gray(0.25 + 0.6 * shade)[..., :3]            # gris medio, sin negros
    dem_x = xmin + (np.arange(dem.shape[1]) + 0.5) * (xmax - xmin) / dem.shape[1]
    dem_y = ymax - (np.arange(dem.shape[0]) + 0.5) * (ymax - ymin) / dem.shape[0]
    levels = np.arange(np.nanmin(dem) // CONTOUR_STEP * CONTOUR_STEP,
                       np.nanmax(dem) + CONTOUR_STEP, CONTOUR_STEP)

    # --- capas vectoriales -------------------------------------------------------
    glacier   = gpd.read_file(GLACIER_SHP).to_crs(UTM)
    countries = gpd.read_file(COUNTRIES_SHP)
    basin     = gpd.read_file(BASIN_SHP).to_crs("EPSG:4326")
    frame_b   = gpd.GeoSeries([box(EXTENT_B[0], EXTENT_B[2], EXTENT_B[1], EXTENT_B[3])], crs="EPSG:4326")
    glaciers  = gpd.read_file(GLACIERS_ARG_SHP, bbox=frame_b).to_crs("EPSG:4326")["geometry"]
    chile     = countries.loc[countries["ADMIN"] == "Chile", "geometry"].iloc[0]
    argentina = countries.loc[countries["ADMIN"] == "Argentina", "geometry"].iloc[0]
    border    = gpd.GeoSeries([chile.boundary.intersection(argentina.buffer(0.01))],   # límite
                              crs="EPSG:4326").explode(index_parts=False)               # Chile-Argentina
    border    = border[border.geom_type == "LineString"]

    # --- figura ------------------------------------------------------------------
    fig = plt.figure(figsize=(17 * CM, 12.3 * CM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 3.6], height_ratios=[1, 2.5],
                          wspace=0.08, hspace=0.05)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # a: Sudamérica
    countries[countries["CONTINENT"] == "South America"].plot(
        ax=ax_a, facecolor="0.85", edgecolor="white", lw=0.3)
    ax_a.add_patch(Rectangle((EXTENT_B[0], EXTENT_B[2]), EXTENT_B[1] - EXTENT_B[0],
                             EXTENT_B[3] - EXTENT_B[2], fc=STUDY_RED, ec="0.2", lw=0.6, alpha=0.85))
    ax_a.set_xlim(EXTENT_A[:2]); ax_a.set_ylim(EXTENT_A[2:])
    ax_a.set_facecolor("white")
    ax_a.set_xticks([]); ax_a.set_yticks([])

    # b: Andes Centrales
    ax_b.set_facecolor(OCEAN)
    countries.plot(ax=ax_b, facecolor=LAND, edgecolor="0.6", lw=0.4)
    basin.plot(ax=ax_b, facecolor=BASIN_COLOR, edgecolor="none", alpha=0.6)
    glaciers.plot(ax=ax_b, facecolor=GLACIER_GREEN, edgecolor="none")
    border.plot(ax=ax_b, color="0.15", lw=1.0, linestyle="--")
    ax_b.plot(*ACONCAGUA, marker="s", ms=9, mfc=STUDY_RED, mec="0.2", mew=0.6, alpha=0.85)
    ax_b.plot(*ACONCAGUA, marker="^", ms=6, mfc="white", mec="black", mew=0.6)
    ax_b.text(ACONCAGUA[0] - 0.25, ACONCAGUA[1] - 0.1, "Aconcagua\n6962 m asl",
              ha="right", va="top", fontsize=6.5, path_effects=HALO_LIGHT)
    ax_b.text(-69.0, -33.45, "Mendoza\nBasin", color="#2c8c7c", ha="center", fontsize=7,
              path_effects=HALO_LIGHT)
    ax_b.text(-71.45, -34.9, "CHILE", rotation=90, ha="center", fontsize=8)
    ax_b.text(-68.1, -34.6, "ARGENTINA", rotation=270, ha="center", fontsize=8)
    ax_b.text(-69.0, -36.2, "Central Andes\nof Argentina", ha="center", fontsize=6.5, color="0.35")
    ax_b.set_xlim(EXTENT_B[:2]); ax_b.set_ylim(EXTENT_B[2:])
    ax_b.set_aspect(1 / np.cos(np.deg2rad(np.mean(EXTENT_B[2:]))))
    ax_b.set_xticks([-70, -68]); ax_b.set_yticks([-35, -33])

    # c: glaciar Horcones Superior
    ax_c.imshow(rgb, extent=EXTENT_C, origin="upper")
    contours = ax_c.contour(dem_x, dem_y, dem, levels=levels, colors="white",
                            linewidths=0.4, alpha=0.6)
    ax_c.clabel(contours, fmt="%d", fontsize=5.5, inline=True)
    glacier.boundary.plot(ax=ax_c, color="white", lw=1.2)
    for site, offset in MAP_SITES.items():
        color = SITE_COLORS[site]
        ax_c.plot(*xy[site], "o", ms=5, mfc=color, mec="white", mew=0.8, zorder=5)
        ax_c.annotate(site_label(site), xy[site], xytext=offset, textcoords="offset points",
                      ha="left" if offset[0] > 0 else "right", va="center",
                      color=color, fontsize=7.5, fontweight="bold", path_effects=HALO_DARK)
    for key, text in AWS.items():
        ax_c.plot(*xy[key], "^", ms=7, mfc="0.2", mec="white", mew=0.6, zorder=5)
        ax_c.annotate(text, xy[key], xytext=(0, 7), textcoords="offset points",
                      ha="center", va="bottom", fontsize=7, path_effects=HALO_LIGHT)
    ax_c.annotate("Plaza de Mulas\nbase camp", xy["MUL_C2"], xytext=(0, 32),
                  textcoords="offset points", ha="center", va="bottom", fontsize=7,
                  path_effects=HALO_LIGHT)

    # leyenda de sitios
    ax_c.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, mfc=SITE_COLORS[s], mec="0.3",
                                label=site_label(s)) for s in MAP_SITES],
                title="Sites", loc="center left", frameon=True, framealpha=0.85,
                edgecolor="none", fontsize=7, title_fontsize=7.5)

    # barra de escala (0-0.5-1 km)
    x0, y0 = xmin + 250, ymin + 220
    for start, color in ((0, "black"), (500, "white")):
        ax_c.add_patch(Rectangle((x0 + start, y0), 500, 35, fc=color, ec="black", lw=0.5, zorder=6))
    for dist, text in ((0, "0"), (500, "0.5"), (1000, "1 km")):
        ax_c.text(x0 + dist, y0 + 70, text, ha="center", va="bottom", fontsize=7,
                  path_effects=HALO_LIGHT, zorder=6)

    # norte
    ax_c.annotate("N", xy=(0.95, 0.97), xytext=(0.95, 0.87), xycoords="axes fraction",
                  ha="center", va="center", fontweight="bold", path_effects=HALO_LIGHT,
                  arrowprops=dict(facecolor="white", edgecolor="black", width=2.5, headwidth=8))

    # grilla geográfica en los bordes (UTM -> lon/lat en el centro del panel)
    lon_c, lat_c = to_geo.transform((xmin + xmax) / 2, (ymin + ymax) / 2)
    ax_c.set_xticks([to_utm.transform(lon, lat_c)[0] for lon in GRID_LON],
                    [f"{lon:.2f}" for lon in GRID_LON])
    ax_c.set_yticks([to_utm.transform(lon_c, lat)[1] for lat in GRID_LAT],
                    [f"{lat:.2f}" for lat in GRID_LAT], rotation=90, va="center")
    ax_c.tick_params(direction="in", top=True, labeltop=True, bottom=False, labelbottom=False,
                     right=True, labelright=True, left=False, labelleft=False)
    ax_c.set_xlim(xmin, xmax); ax_c.set_ylim(ymin, ymax)

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        ax.text(0.04, 0.96, letter, transform=ax.transAxes, fontsize=9, va="top",
                fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=10)

    save(fig, "fig01_location")


# %% FIGURA 2 — Ablación acumulada modelada y balizas
# Filas: hielo descubierto, detrito fino, detrito grueso.
# Columnas: valle Horcones | valle El Cuerno.
# Ablación del modelo con el relleno de vacíos D13.1, acumulada desde la
# instalación de la baliza (hielo: fusión + sublimación - deposición;
# detrito: fusión bajo el detrito).
PANELS = [["4500_I", "4600_I"],
          ["4500_T", "4600_T"],
          ["4400_DC", "4500_DC"]]
XLIM       = (pd.Timestamp("2023-02-22"), pd.Timestamp("2026-03-22"))
YLIM_CUM   = (0, 5)       # m w.e.
YLIM_DAILY = (0, 0.06)    # m w.e. d-1

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5})

stakes = read_stakes()

fig, axes = plt.subplots(3, 2, figsize=(6.85, 6), sharex=True)
for row, sites in enumerate(PANELS):
    for col, site in enumerate(sites):
        ax, color = axes[row, col], SITE_COLORS[site]
        st = stakes[stakes["site"] == site]
        ablation = pd.read_csv(MODEL_RUN_DIR / f"ablation_filled_{site}.csv",
                               parse_dates=["Fecha"], usecols=["Fecha", "ablation_m_we"]
                               ).set_index("Fecha")["ablation_m_we"]
        daily = ablation[ablation.index >= st["start_date"].min()].resample("D").sum()

        # eje secundario: ablación diaria (área), dibujado detrás
        ax2 = ax.twinx()
        ax2.fill_between(daily.index, 0, daily, color=color, alpha=0.30, lw=0)
        ax2.set_ylim(*YLIM_DAILY)
        ax2.tick_params(labelright=(col == 1))
        ax2.spines["top"].set_visible(False)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        # eje principal: ablación acumulada y balizas
        ax.plot(daily.index, daily.cumsum(), color=color, lw=1.4, zorder=3)
        ax.errorbar(st["end_date"], st["cum_ablation_mweq"], yerr=st["cum_ablation_err_mweq"],
                    fmt="o", color="black", elinewidth=0.9, capsize=2.5, ms=3.5, zorder=5)
        ax.text(0.02, 0.95, site_label(site), transform=ax.transAxes, fontsize=8,
                fontweight="bold", color=color, va="top", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM_CUM)
        ax.spines["top"].set_visible(False)

axes[0, 0].set_title("Horcones valley", fontweight="bold", pad=8)
axes[0, 1].set_title("El Cuerno valley", fontweight="bold", pad=8)
for ax in axes[-1]:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

fig.supylabel("Cumulative ablation (m w.e.)", fontsize=9, x=0.035)
fig.text(0.995, 0.55, r"Daily ablation (m w.e. d$^{-1}$)", rotation=270,
         va="center", ha="right", fontsize=9)
fig.legend(handles=[
    Line2D([], [], color="grey", lw=1.4, label="Modelled cumulative ablation"),
    Patch(facecolor="grey", alpha=0.30, label="Daily ablation"),
    Line2D([], [], color="black", marker="o", ls="", ms=3.5, label="Ablation stakes")],
    frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=[0.02, 0.03, 0.97, 1])
save(fig, "fig02_cumulative_ablation")


# %% FIGURA 2 — ANÁLISIS: cifras del texto (Resultados 4.1, resumen, Discusión, Conclusiones)
# Lecturas de balizas (excepción a los años hidrológicos, D26.2): tasa media
# anual = ablación acumulada en la última lectura / años desde la instalación;
# su error, el de la última lectura dividido por los mismos años.
#   - tasa y error por sitio;
#   - cociente hielo descubierto / detrito grueso (promedio de cada par);
#   - reducción El Cuerno respecto de Horcones por tipo de superficie, y si la
#     diferencia supera la incertidumbre combinada (raíz de la suma de cuadrados).
# Forzantes (años hidrológicos 2023/24 y 2024/25, HYDRO_YEARS):
#   - diferencia de cota, temperatura media del aire y onda corta media entre
#     sitios del mismo tipo (onda corta también en nov-abr);
#   - duración media diaria de sol directo (año completo y nov-abr): sol sobre el horizonte topográfico
#     (forcings_v2/horizons.csv) y sobre el plano de la superficie (pendiente y
#     orientación de aws_interpolation_parameters.csv), en pasos de 5 min, con
#     las ecuaciones solares de NOAA que usa forcings_PYDEB.py. Es geometría
#     pura: no usa el umbral de 10° de elevación del modelo de onda corta.
PAIRS = {"debris-free ice": ("4500_I", "4600_I"),
         "thin debris": ("4500_T", "4600_T"),
         "thick debris": ("4400_DC", "4500_DC")}       # (Horcones, El Cuerno)
SUN_STEP_MIN = 5
ABLATION_MONTHS_TEXT = [11, 12, 1, 2, 3, 4]       # nov-abr dentro de los años hidrológicos


def solar_position(times, lat, lon, utc_offset):
    """Altura y azimut solar (grados), ecuaciones de NOAA (copia de forcings_PYDEB.py)."""
    jd = (times - pd.Timedelta(hours=utc_offset)).to_julian_date().to_numpy()
    T = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360
    M = np.radians(357.52911 + T * (35999.05029 - 0.0001537 * T))
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (np.sin(M) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + np.sin(2 * M) * (0.019993 - 0.000101 * T) + np.sin(3 * M) * 0.000289)
    om = np.radians(125.04 - 1934.136 * T)
    lam = np.radians(L0 + C - 0.00569 - 0.00478 * np.sin(om))
    eps = np.radians(23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813)))
                           / 60) / 60 + 0.00256 * np.cos(om))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    y, L0r = np.tan(eps / 2) ** 2, np.radians(L0)
    eot = 4 * np.degrees(y * np.sin(2 * L0r) - 2 * e * np.sin(M)
                         + 4 * e * y * np.sin(M) * np.cos(2 * L0r)
                         - 0.5 * y ** 2 * np.sin(4 * L0r) - 1.25 * e ** 2 * np.sin(2 * M))
    tst = (((jd + 0.5) % 1) * 1440 + eot + 4 * lon) % 1440
    ha, la = np.radians(tst / 4 - 180), np.radians(lat)
    cz = np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)
    zen = np.arccos(cz)
    ca = np.clip((np.sin(la) * cz - np.sin(dec)) / (np.cos(la) * np.sin(zen)), -1, 1)
    acos = np.degrees(np.arccos(ca))
    az = np.where(ha > 0, (acos + 180) % 360, (540 - acos) % 360)
    return 90 - np.degrees(zen), az


# --- balizas: tasa media anual -------------------------------------------------
stakes = read_stakes()
rates = {}
for site, st in stakes.groupby("site"):
    last = st.sort_values("end_date").iloc[-1]
    years = (last["end_date"] - st["start_date"].min()).days / 365.25
    rates[site] = {"desde": st["start_date"].min().date(), "hasta": last["end_date"].date(),
                   "anos": years, "tasa": last["cum_ablation_mweq"] / years,
                   "error": last["cum_ablation_err_mweq"] / years}
rates = pd.DataFrame(rates).T
print("Ablación media anual medida (m w.e. a-1):")
print(rates.assign(anos=rates["anos"].astype(float).round(2),
                   tasa=rates["tasa"].astype(float).round(2),
                   error=rates["error"].astype(float).round(2)).to_string())

ice = rates.loc[list(PAIRS["debris-free ice"]), "tasa"].mean()
thick = rates.loc[list(PAIRS["thick debris"]), "tasa"].mean()
print(f"\nHielo descubierto / detrito grueso: {ice:.2f} / {thick:.2f} = {ice / thick:.1f} veces")

# --- forzantes en los años hidrológicos -------------------------------------
params = pd.read_csv(PARAMS_CSV).set_index("parameter")["value"]
site_elev = pd.read_csv(SITE_ELEV_CSV).set_index("point")      # cotas EGM2008
horizons = pd.read_csv(FORCING_DIR / "horizons.csv")
utc_offset = float(params["utc_offset"])
steps = pd.date_range(min(a for a, _ in HYDRO_YEARS.values()),
                      max(b for _, b in HYDRO_YEARS.values()),
                      freq=f"{SUN_STEP_MIN}min", inclusive="left")
n_days = len(pd.unique(steps.normalize()))
forcing_stats = {}
for site in sorted({s for pair in PAIRS.values() for s in pair}):
    lat, lon = float(params[f"lat_{site}"]), float(params[f"lon_{site}"])
    h, az = solar_position(steps, lat, lon, utc_offset)
    sl, asp = np.radians(float(params[f"slope_{site}"])), float(params[f"aspect_{site}"])
    hr = np.radians(h)
    cos_inc = np.sin(hr) * np.cos(sl) + np.cos(hr) * np.sin(sl) * np.cos(np.radians(az - asp))
    horizon = np.interp(az, horizons["azimuth_deg"], horizons[site], period=360)
    sunny = (h > horizon) & (h > 0) & (cos_inc > 0)
    abl = steps.month.isin(ABLATION_MONTHS_TEXT)
    n_days_abl = len(pd.unique(steps[abl].normalize()))
    met = pd.read_csv(FORCING_DIR / f"met_data_{site}.csv", parse_dates=["date"],
                      usecols=["date", "t_a_k", "sdown_wm2"])
    met = met[pd.notna(hydro_year(met["date"]))]
    met_abl = met[met["date"].dt.month.isin(ABLATION_MONTHS_TEXT)]
    forcing_stats[site] = {"cota_m": float(site_elev.loc[site, "H_egm2008_m"]),
                           "Ta_media_C": met["t_a_k"].mean() - 273.15,
                           "Sdown_media_Wm2": met["sdown_wm2"].mean(),
                           "Sdown_novabr_Wm2": met_abl["sdown_wm2"].mean(),
                           "sol_directo_min_dia": sunny.sum() * SUN_STEP_MIN / n_days,
                           "sol_directo_novabr_min_dia": (sunny & abl).sum() * SUN_STEP_MIN / n_days_abl}
forcing_stats = pd.DataFrame(forcing_stats).T

rows = []
for surface, (h_site, c_site) in PAIRS.items():
    r_h, r_c = rates.loc[h_site], rates.loc[c_site]
    f_h, f_c = forcing_stats.loc[h_site], forcing_stats.loc[c_site]
    diff = r_h["tasa"] - r_c["tasa"]
    rows.append({"superficie": surface, "Horcones": h_site, "El Cuerno": c_site,
                 "tasa_Horcones": r_h["tasa"], "tasa_Cuerno": r_c["tasa"],
                 "reduccion_pct": 100 * diff / r_h["tasa"],
                 "supera_incertidumbre": abs(diff) > np.hypot(r_h["error"], r_c["error"]),
                 "dif_cota_m": f_c["cota_m"] - f_h["cota_m"],
                 "dif_Ta_C": f_c["Ta_media_C"] - f_h["Ta_media_C"],
                 "dif_Sdown_pct": 100 * (f_c["Sdown_media_Wm2"] / f_h["Sdown_media_Wm2"] - 1),
                 "dif_Sdown_novabr_pct": 100 * (f_c["Sdown_novabr_Wm2"] / f_h["Sdown_novabr_Wm2"] - 1),
                 "dif_sol_min_dia": f_c["sol_directo_min_dia"] - f_h["sol_directo_min_dia"],
                 "dif_sol_novabr_min_dia": (f_c["sol_directo_novabr_min_dia"]
                                            - f_h["sol_directo_novabr_min_dia"])})
cuerno = pd.DataFrame(rows)
print("\nEl Cuerno frente a Horcones (balizas; forzantes en los años hidrológicos 2023/24 y 2024/25):")
print(cuerno.round(2).to_string(index=False))
print("\nForzantes por sitio (años hidrológicos 2023/24 y 2024/25):")
print(forcing_stats.round(1).to_string())

rates.to_csv(FIG_DIR / "analisis_fig02_tasas_balizas.csv")
cuerno.to_csv(FIG_DIR / "analisis_fig02_cuerno_vs_horcones.csv", index=False)
forcing_stats.to_csv(FIG_DIR / "analisis_fig02_forzantes.csv")
print(f"\nGuardado en {FIG_DIR} (analisis_fig02_*.csv)")


# %% FIGURA 3 — Temperatura del detrito y flujo conductivo: observado y modelado
# a, b: perfil de temperatura (media y envolvente p1-p99) por profundidad
# c, d: ciclo diurno medio por profundidad
# e, f: ciclo diurno del flujo conductivo G = k (T_sup - T_inf) / dz entre
#       G_PAIR_CM, con la misma fórmula y la misma k (config.py) para el
#       observado y el modelado. No es el QC_W_m2 interno del modelo.
# Modelo: temperatura de los nodos interpolada a la profundidad de cada sensor
# (nodos cada d/N, superficie = T_s, base = 0 °C).
# Muestra (D26.7): dic-abr, desde la instalación hasta EXTRACT, sin los días de
# revisita y solo las horas con los seis sensores funcionando (perfil
# completo): todas las profundidades y G comparten las mismas horas.
THERMAL_SITES = {"4400_DC": "4400-dc", "4500_DC": "4500-dc"}   # sitio: nombre en HOBO
INSTALL  = {"4400-dc": "2023-02-23", "4500-dc": "2023-02-22"}  # días previos excluidos
REVISIT  = {"4400-dc": "2024-02-17", "4500-dc": "2024-02-18"}  # se excluye +- REVISIT_DAYS
EXTRACT  = "2025-02-05"                                        # desde acá excluido
REVISIT_DAYS = 2
MONTHS     = [12, 1, 2, 3, 4]
SENSORS_CM = [0, 10, 20, 30, 40, 50]
TRUMPET_Q  = (1, 99)
MIN_AMPLITUDE = 0.5    # °C (precisión del HOBO): sin marca de máximo diurno por debajo
G_PAIR_CM  = (40, 50)
OBS_INK, MOD_INK, DASH = "0.22", "#b2182b", (0, (2.4, 1.4))
DEPTH_COLORS = {0: "#f0c24f", 10: "#e8924a", 20: "#de6b55",     # superficie clara,
                30: "#a8473f", 40: "#5e2f27", 50: "#2b1d12"}     # fondo oscuro

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "axes.linewidth": 0.7})

# --- HOBO: fuera de los períodos de instalación, revisita y extracción --------
hobo = pd.read_csv(HOBO_CSV)
hobo["datetime"] = pd.to_datetime(
    hobo["Fecha/hora (Argentina Standard Time)"].astype(str).str.strip(), errors="coerce")
hobo = hobo.dropna(subset=["datetime"])
day = hobo["datetime"].dt.normalize()
excluded = day >= pd.Timestamp(EXTRACT)
for hobo_site in INSTALL:
    revisit = pd.Timestamp(REVISIT[hobo_site])
    excluded |= (hobo["site"] == hobo_site) & (
        (day < pd.Timestamp(INSTALL[hobo_site]))
        | day.between(revisit - pd.Timedelta(days=REVISIT_DAYS),
                      revisit + pd.Timedelta(days=REVISIT_DAYS)))
hobo = hobo[~excluded].copy()
hobo["depth"] = hobo["depth"].astype(int)


def thermal_pairs(site, hobo_site):
    """{profundidad_cm: DataFrame horario con columnas obs y mod}."""
    d, n = SITES[site]["d"], MODEL["N"]
    out = model_output(site).set_index("Fecha")
    node_cols = sorted([c for c in out.columns if c.startswith("T_d_")],
                       key=lambda c: int(c.split("_")[-1]))
    nodes = np.r_[0.0, np.arange(1, n) * d / n, d]
    profile = np.column_stack([out["T_s_surface_C"], out[node_cols], np.zeros(len(out))])

    def at_depth(z):
        j = min(np.searchsorted(nodes, z, side="right") - 1, len(nodes) - 2)
        w = (z - nodes[j]) / (nodes[j + 1] - nodes[j])
        return (1 - w) * profile[:, j] + w * profile[:, j + 1]

    mod = pd.DataFrame({z: at_depth(z / 100) for z in SENSORS_CM if z / 100 <= d},
                       index=out.index)
    obs = (hobo[hobo["site"] == hobo_site]
           .pivot_table(index="datetime", columns="depth", values="temperature",
                        aggfunc="mean").resample("h").mean())
    depths = [z for z in SENSORS_CM if z in mod.columns and z in obs.columns]
    # Perfil completo (D26.7): solo las horas con los seis sensores funcionando
    # y el detrito sin nieve en el modelo, iguales para todas las profundidades.
    common = obs[depths].dropna().index.intersection(mod[depths].dropna().index)
    common = common[common.month.isin(MONTHS)]
    return {z: pd.DataFrame({"obs": obs.loc[common, z], "mod": mod.loc[common, z]})
            for z in depths}


pairs = {site: thermal_pairs(site, hobo_site) for site, hobo_site in THERMAL_SITES.items()}
sites = list(THERMAL_SITES)

fig = plt.figure(figsize=(12 * CM, 16.5 * CM))
gs = fig.add_gridspec(3, 2, left=0.135, right=0.985, bottom=0.125, top=0.965,
                      wspace=0.10, hspace=0.42)
ax_tr = [fig.add_subplot(gs[0, j]) for j in range(2)]
ax_di = [fig.add_subplot(gs[1, j]) for j in range(2)]
ax_g  = [fig.add_subplot(gs[2, j]) for j in range(2)]

# a, b: perfiles
for ax, site in zip(ax_tr, sites):
    depths = sorted(pairs[site])
    pct  = lambda kind, q: [np.percentile(pairs[site][z][kind], q) for z in depths]
    mean = lambda kind: [pairs[site][z][kind].mean() for z in depths]
    ax.axvline(0, color="0.70", lw=0.6, ls=":")
    ax.fill_betweenx(depths, pct("obs", TRUMPET_Q[0]), pct("obs", TRUMPET_Q[1]),
                     color="0.55", alpha=0.25, lw=0)
    for q in TRUMPET_Q:
        ax.plot(pct("obs", q), depths, "-", color=OBS_INK, lw=0.9)
        ax.plot(pct("mod", q), depths, ls=DASH, color=MOD_INK, lw=0.9)
    ax.plot(mean("obs"), depths, "-o", color=OBS_INK, lw=1.4, ms=3.0, zorder=5)
    ax.plot(mean("mod"), depths, ls=DASH, marker="D", mfc="white", color=MOD_INK,
            lw=1.4, ms=2.9, zorder=6)
    ax.set_xlabel("Debris temperature (°C)", labelpad=1.5)
    ax.set_title(site_label(site), loc="right", fontweight="bold", color="0.15", pad=3)

all_pairs = [p for site in sites for p in pairs[site].values()]
t0 = min(np.percentile(p[k], TRUMPET_Q[0]) for p in all_pairs for k in ("obs", "mod"))
t1 = max(np.percentile(p[k], TRUMPET_Q[1]) for p in all_pairs for k in ("obs", "mod"))
for j, ax in enumerate(ax_tr):
    ax.set_xlim(t0 - 0.05 * (t1 - t0), t1 + 0.05 * (t1 - t0))
    ax.set_ylim(SENSORS_CM[-1] + 5, -4)
    ax.set_yticks(SENSORS_CM)
    ax.tick_params(labelleft=(j == 0))
ax_tr[0].set_ylabel("Sensor depth (cm)")

# c, d: ciclo diurno por profundidad
diurnal = {site: {z: p.groupby(p.index.hour).mean().reindex(range(24))
                  for z, p in pairs[site].items()} for site in sites}
for ax, site in zip(ax_di, sites):
    ax.axhline(0, color="0.70", lw=0.6, ls=":")
    for z, cycle in diurnal[site].items():
        color = DEPTH_COLORS[z]
        ax.plot(cycle.index, cycle["obs"], "-", color=color, lw=1.4)
        ax.plot(cycle.index, cycle["mod"], ls=DASH, color=color, lw=0.9)
        for kind, style in (("obs", dict(ms=2.6, mfc=color, mec="white", mew=0.5)),
                            ("mod", dict(ms=3.0, mfc="none", mec=color, mew=0.8))):
            if cycle[kind].max() - cycle[kind].min() >= MIN_AMPLITUDE:
                h = cycle[kind].idxmax()
                ax.plot(h, cycle[kind][h], "o", zorder=5, **style)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day", labelpad=1.5)

d0 = min(c.min().min() for site in sites for c in diurnal[site].values())
d1 = max(c.max().max() for site in sites for c in diurnal[site].values())
for j, ax in enumerate(ax_di):
    ax.set_ylim(d0 - 0.07 * (d1 - d0), d1 + 0.07 * (d1 - d0))
    ax.tick_params(labelleft=(j == 0))
ax_di[0].set_ylabel("Debris temperature (°C)")

# e, f: flujo conductivo
z_up, z_lo = G_PAIR_CM
flux = {}
for site in sites:
    upper, lower = pairs[site][z_up], pairs[site][z_lo]
    idx = upper.index.intersection(lower.index)
    g = SITES[site]["k_d"] * (upper.loc[idx] - lower.loc[idx]) / ((z_lo - z_up) / 100)
    by_hour = g.groupby(g.index.hour)
    flux[site] = pd.DataFrame({"obs": by_hour["obs"].mean(), "mod": by_hour["mod"].mean(),
                               "q25": by_hour["obs"].quantile(0.25),
                               "q75": by_hour["obs"].quantile(0.75)})
for ax, site in zip(ax_g, sites):
    f = flux[site]
    ax.axhline(0, color="0.70", lw=0.6, ls=":")
    ax.fill_between(f.index, f["q25"], f["q75"], color="0.55", alpha=0.22, lw=0)
    ax.plot(f.index, f["obs"], "-", color=OBS_INK, lw=1.5)
    ax.plot(f.index, f["mod"], ls=DASH, color=MOD_INK, lw=1.2)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day", labelpad=1.5)

g0 = min(flux[s]["q25"].min() for s in sites)
g1 = max(max(flux[s]["q75"].max(), flux[s]["mod"].max()) for s in sites)
for j, ax in enumerate(ax_g):
    ax.set_ylim(g0 - 0.10 * (g1 - g0), g1 + 0.10 * (g1 - g0))
    ax.tick_params(labelleft=(j == 0))
ax_g[0].set_ylabel("Conductive flux $G$ (W m$^{-2}$)")

for ax, letter in zip(ax_tr + ax_di + ax_g, "abcdef"):
    clean_axes(ax)
    ax.tick_params(width=0.7, length=2.5)
    ax.text(-0.055, 1.13, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")

legend_depth = ax_di[1].legend(
    handles=[Line2D([], [], color=DEPTH_COLORS[z], lw=2.2, label=f"{z}") for z in SENSORS_CM],
    title="Depth (cm)", loc="upper right", bbox_to_anchor=(1.02, 1.1), ncol=2,
    frameon=False, fontsize=6, handlelength=1.3, handletextpad=0.4,
    columnspacing=0.8, labelspacing=0.3)
legend_depth.get_title().set_fontsize(6.5)
fig.legend(handles=[
    Line2D([], [], color=OBS_INK, lw=1.5, label="Observed"),
    Line2D([], [], color=MOD_INK, lw=1.2, ls=DASH, label="Modelled"),
    Line2D([], [], color="0.35", marker="o", ms=2.6, mfc="0.35", mec="white", mew=0.5,
           lw=0, label="Obs. diurnal max"),
    Line2D([], [], color="0.35", marker="o", ms=3.0, mfc="none", mec="0.35", mew=0.8,
           lw=0, label="Mod. diurnal max"),
    Rectangle((0, 0), 1, 1, fc="0.55", alpha=0.22, ec="none", label="Observed IQR (e, f)")],
    loc="lower center", ncol=3, frameon=False, handlelength=1.7,
    handletextpad=0.45, columnspacing=1.6)
save(fig, "fig03_debris_temperature")


# %% FIGURA 3 — ANÁLISIS: cifras del texto (Resultados 4.2, Discusión)
# Usa los pares horarios observado/modelado de la celda de la Fig. 3 (pairs):
# hay que correr antes esa celda. Muestra (D26.7): dic-abr, desde la
# instalación hasta 2025-02-05, sin los días de revisita, solo con el perfil
# completo (seis sensores funcionando); se informa cuántas horas aporta cada
# año hidrológico.
#   - por profundidad: diferencia media (modelado - observado) y NMAD
#     (1.4826 x mediana de |error - mediana del error|), en °C;
#   - desfase de los extremos diarios (hora del modelado - hora del observado,
#     en (-12, 12] h; media y desvío entre días), para el máximo y el mínimo,
#     en los días con 24 h y amplitud >= MIN_AMPLITUDE en las dos series;
#   - flujo conductivo G entre G_PAIR_CM: medias observada y modelada, y horas
#     del ciclo medio modelado dentro del rango intercuartil observado;
#   - espesor de detrito entre el sensor más profundo y el hielo.
assert "pairs" in globals(), "Correr antes la celda de la Fig. 3"


def nmad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def extremum_lags(p, kind):
    """Desfase diario (h) del máximo o mínimo modelado respecto del observado."""
    lags = []
    for _, d in p.groupby(p.index.normalize()):
        if len(d) < 24 or (d.max() - d.min()).min() < MIN_AMPLITUDE:
            continue
        pick = (lambda s: s.idxmax()) if kind == "max" else (lambda s: s.idxmin())
        lag = (pick(d["mod"]) - pick(d["obs"])).total_seconds() / 3600
        lags.append((lag + 12) % 24 - 12 if lag != -12 else 12)
    return np.array(lags)


rows = []
for site, by_depth in pairs.items():
    for z, p in sorted(by_depth.items()):
        err = p["mod"] - p["obs"]
        lmax, lmin = extremum_lags(p, "max"), extremum_lags(p, "min")
        hy = pd.Series(hydro_year(p.index)).fillna("fuera de los años hidrológicos")
        rows.append({"site": site, "prof_cm": z, "horas": len(p),
                     "dif_media_C": err.mean(), "NMAD_C": nmad(err),
                     "obs_media_C": p["obs"].mean(), "mod_media_C": p["mod"].mean(),
                     # sin días válidos (amplitud < MIN_AMPLITUDE): NaN
                     "desfase_max_h": lmax.mean() if len(lmax) else np.nan,
                     "desfase_max_std_h": lmax.std() if len(lmax) else np.nan,
                     "desfase_min_h": lmin.mean() if len(lmin) else np.nan,
                     "desfase_min_std_h": lmin.std() if len(lmin) else np.nan,
                     "dias_con_extremo": len(lmax),
                     **{f"horas_{k}": v for k, v in hy.value_counts().items()}})
temp_stats = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("Temperatura del detrito, modelado frente a observado (dic-abr):")
print(temp_stats.round(2).to_string(index=False))

g_rows = []
for site, f in flux.items():
    inside = ((f["mod"] >= f["q25"]) & (f["mod"] <= f["q75"])).sum()
    g_rows.append({"site": site, "G_obs_media_Wm2": f["obs"].mean(), "G_mod_media_Wm2": f["mod"].mean(),
                   "G_dif_Wm2": f["mod"].mean() - f["obs"].mean(),
                   "horas_ciclo_mod_en_IQR": f"{inside}/24",
                   "detrito_bajo_sensor_profundo_m": SITES[site]["d"] - max(SENSORS_CM) / 100})
g_stats = pd.DataFrame(g_rows)
print(f"\nFlujo conductivo G entre {G_PAIR_CM[0]} y {G_PAIR_CM[1]} cm (ciclo diario medio):")
print(g_stats.round(2).to_string(index=False))

temp_stats.to_csv(FIG_DIR / "analisis_fig03_temperatura.csv", index=False)
g_stats.to_csv(FIG_DIR / "analisis_fig03_flujo_G.csv", index=False)
print(f"\nGuardado en {FIG_DIR} (analisis_fig03_*.csv)")


# %% FIGURA 4 — Balance de energía estacional y diurno por tipo de superficie
# Columna izquierda: media mensual (nov-abr) de cada término, barras apiladas
#   (fuentes arriba, sumideros abajo). Rombo = energía de fusión del modelo
#   (TotalMelt_m_we). Cuadrado = energía de sublimación (Sublimation_W_m2),
#   solo en hielo descubierto. Área punteada = % de horas con nieve.
# Columna derecha: ciclo diurno medio, banda = +-1 desvío estándar entre días,
#   punto = extremo de cada término, franja gris = horas sin sol.
# Flujos: solo horas sin nieve (regime != 'snow'), sitios de cada tipo juntos,
# nov-abr de los años hidrológicos HYDRO_YEARS (2023/24 y 2024/25; D26.2), la
# misma muestra que las cifras del texto. Ec. 1: S_net + L_net + H + LE + P + G = 0.
# Los sitios de hielo están cubiertos de nieve hasta enero: en nov-dic casi no
# tienen horas sin nieve (se simulan desde feb-2023, no es un problema de datos).
# Barras mensuales: un mes del grupo con menos de MIN_SNOWFREE_DAYS días sin
# nieve (horas sin nieve / 24, sumando los sitios del grupo) no se dibuja y
# lleva la marca "< 10 d" (D25.3): con tan pocas horas el promedio no
# representa al grupo.
GROUPS = {"Debris-free ice":       ["4500_I", "4600_I"],
          "Thin debris (<10 cm)":  ["4500_T", "4600_T"],
          "Thick debris (>50 cm)": ["4400_DC", "4500_DC"]}
SUBLIMATION_GROUP = "Debris-free ice"
MONTHS = [11, 12, 1, 2, 3, 4]
MONTH_LABELS = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr"]
NIGHT = [(0, 7), (20, 24)]                 # horas sin radiación solar (sombreado)
TERMS = ["Snet", "Lnet", "H", "LE", "P", "G"]
TERM_COLORS = {"Snet": "#D73027", "Lnet": "#4575B4", "H": "#FEE090",
               "LE": "#91BFDB", "P": "#762A83", "G": "#7F7F7F"}
TERM_LABELS = {"Snet": r"$S_{net}$", "Lnet": r"$L_{net}$", "H": r"$H$",
               "LE": r"$LE$", "P": r"$P$", "G": r"$G$"}
MIN_EXTREME = 5.0      # W m-2: sin punto de extremo si el término es menor
MIN_SNOWFREE_DAYS = 10 # días sin nieve por grupo y mes para dibujar la barra (D25.3)
SNOW_STYLE = dict(facecolor="0.92", edgecolor="0.45", hatch="....", linewidth=0.0, alpha=0.55)
SNOW_AXIS  = "0.45"
RHO_W_LF   = CONSTANTS["rho_w"] * CONSTANTS["L_f"]     # J m-3

plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.linewidth": 0.7})

frames = []
for group, group_sites in GROUPS.items():
    for site in group_sites:
        d = model_output(site)
        dt = d["Fecha"].diff().dt.total_seconds().median()
        d = d[pd.notna(hydro_year(d["Fecha"]))]
        frames.append(pd.DataFrame({
            "group": group, "site": site, "month": d["Fecha"].dt.month,
            "hour": d["Fecha"].dt.hour, "snow": d["regime"].eq("snow"),
            "Ts": d["T_s_surface_C"],                    # para la celda de análisis
            "Snet": d["Snet_W_m2"], "Lnet": d["Ldown_W_m2"] + d["Lup_W_m2"],
            "H": d["H_W_m2"], "LE": d["LE_W_m2"], "P": d["P_W_m2"], "G": d["QC_W_m2"],
            "Emelt": d["TotalMelt_m_we"].fillna(0) * RHO_W_LF / dt,
            "Esubl": d["Sublimation_W_m2"].fillna(0)}))
df = pd.concat(frames, ignore_index=True)
df = df[df["month"].isin(MONTHS)]
snow_free = df[~df["snow"]]

monthly = {g: snow_free[snow_free["group"] == g].groupby("month")[TERMS + ["Emelt", "Esubl"]]
              .mean().reindex(MONTHS) for g in GROUPS}
snowfree_days = {g: snow_free[snow_free["group"] == g].groupby("month").size()
                    .reindex(MONTHS, fill_value=0) / 24 for g in GROUPS}
for g in GROUPS:                                        # D25.3: meses con pocas horas
    monthly[g].loc[snowfree_days[g] < MIN_SNOWFREE_DAYS] = np.nan
print("Días sin nieve por grupo y mes (horas / 24):")
print(pd.DataFrame(snowfree_days).T.set_axis(MONTH_LABELS, axis=1).round(1).to_string())
snow_pct = {g: df[df["group"] == g].groupby("month")["snow"].mean().reindex(MONTHS) * 100
            for g in GROUPS}
hourly = {g: snow_free[snow_free["group"] == g].groupby("hour")[TERMS] for g in GROUPS}
hour_mean = {g: hourly[g].mean().reindex(range(24)) for g in GROUPS}
hour_std  = {g: hourly[g].std().reindex(range(24)) for g in GROUPS}

x = np.arange(len(MONTHS))
top = max(monthly[g][TERMS].fillna(0).clip(lower=0).sum(axis=1).max() for g in GROUPS)
bottom = min(monthly[g][TERMS].fillna(0).clip(upper=0).sum(axis=1).min() for g in GROUPS)
margin = 0.08 * (top - bottom)

fig, axs = plt.subplots(3, 2, figsize=(17 * CM, 13 * CM), sharex="col", sharey="col")
for i, group in enumerate(GROUPS):
    # ---------------------------------------- izquierda: barras mensuales
    ax = axs[i, 0]
    ax_snow = ax.twinx()
    ax_snow.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    ax_snow.bar(x, snow_pct[group], width=1.0, **SNOW_STYLE)
    ax_snow.set_ylim(0, 100)
    ax_snow.set_yticks([0, 50, 100])
    ax_snow.spines[["top", "left"]].set_visible(False)
    ax_snow.spines["right"].set_color(SNOW_AXIS)
    ax_snow.tick_params(axis="y", colors=SNOW_AXIS, labelsize=6.5, width=0.6, length=2, pad=1.5)
    if i == 1:
        ax_snow.set_ylabel("Snow cover (% days)", color=SNOW_AXIS, fontsize=7,
                           rotation=270, labelpad=8)

    m = monthly[group]
    pos, neg = np.zeros(len(MONTHS)), np.zeros(len(MONTHS))
    for term in TERMS:
        v = np.nan_to_num(m[term].to_numpy())
        ax.bar(x, v.clip(min=0), bottom=pos, width=0.62, color=TERM_COLORS[term],
               ec="white", lw=0.3, zorder=3)
        ax.bar(x, v.clip(max=0), bottom=neg, width=0.62, color=TERM_COLORS[term],
               ec="white", lw=0.3, zorder=3)
        pos += v.clip(min=0)
        neg += v.clip(max=0)
    ax.plot(x, m["Emelt"], "D", ms=3.2, mfc="black", mec="white", mew=0.5, zorder=5)
    if group == SUBLIMATION_GROUP:
        ax.plot(x, m["Esubl"], "s", ms=3.4, mfc="silver", mec="white", mew=0.5, zorder=5)
    for k in np.flatnonzero(m[TERMS].isna().all(axis=1)):   # < MIN_SNOWFREE_DAYS días sin nieve
        ax.text(k, 0, "snow", ha="center", va="center", fontsize=6, color="0.35",
                style="italic", zorder=6, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.axhline(0, color="black", lw=0.7, zorder=4)
    ax.set_xlim(-0.5, len(MONTHS) - 0.5)
    ax.set_ylim(bottom - margin, top + margin)
    ax.set_title(f"{'ace'[i]}   {group}", loc="left", fontweight="bold", color="0.15", pad=2)

    # ---------------------------------------- derecha: ciclo diurno
    ax = axs[i, 1]
    for a, b in NIGHT:
        ax.axvspan(a - 0.5, b - 0.5, color="0.94", lw=0, zorder=0)
    for term in TERMS:
        v, s = hour_mean[group][term], hour_std[group][term]
        if v.abs().max() < 0.5:                     # término nulo en este tipo de superficie
            continue
        ax.fill_between(range(24), v - s, v + s, color=TERM_COLORS[term], alpha=0.14, lw=0, zorder=3)
        ax.plot(range(24), v, color=TERM_COLORS[term], lw=1.3, zorder=4)
        if v.abs().max() >= MIN_EXTREME:
            h = v.abs().idxmax()
            ax.plot(h, v[h], "o", ms=2.8, mfc=TERM_COLORS[term], mec="white", mew=0.6, zorder=5)
    ax.axhline(0, color="0.25", lw=0.7, zorder=2)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_title(f"{'bdf'[i]}   {group}", loc="left", fontweight="bold", color="0.15", pad=2)

for ax in axs.flat:
    clean_axes(ax)
    ax.tick_params(width=0.7, length=2.5)
axs[-1, 0].set_xticks(x, MONTH_LABELS)
axs[-1, 0].set_xlabel("Month")
axs[-1, 1].set_xlabel("Hour of day (ART)")
fig.supylabel(r"Energy flux (W m$^{-2}$)", fontsize=7.5, x=0.01)

handles = [Patch(facecolor=TERM_COLORS[t], edgecolor="none") for t in TERMS] + [
    Patch(**SNOW_STYLE),
    Line2D([], [], marker="D", ls="", mfc="black", mec="white", ms=4),
    Line2D([], [], marker="s", ls="", mfc="silver", mec="white", ms=4.2)]
labels = [TERM_LABELS[t] for t in TERMS] + ["Snow cover", "Melt energy", "Sublimation and evaporation energy"]
fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
           columnspacing=1.2, handlelength=1.2, handletextpad=0.5)
fig.tight_layout(rect=[0.02, 0.06, 1, 1], h_pad=0.6, w_pad=1.4)
fig.align_xlabels(axs[-1, :])
save(fig, "fig04_energy_balance")


# %% FIGURA 4 — ANÁLISIS: cifras del texto (Resultados 4.3 [80]-[86], Discusión [107])
# Usa df y snow_free de la celda de la Fig. 4: hay que correr antes esa celda.
# Muestra (la de la figura, D26.2): nov-abr de los años hidrológicos 2023/24 y
# 2024/25, las dos temporadas juntas; flujos en horas sin nieve, salvo las
# cifras "bajo nieve" (horas con nieve de la misma muestra). Definiciones (las
# del primer envío, salvo la de G):
#   - influjo = suma de los términos medios dirigidos hacia la superficie
#     (positivos) entre Snet, Lnet, H, LE, P y G;
#   - energía para la ablación del glaciar = energía de sublimación y
#     evaporación (Esubl = -LE si LE < 0) + energía de fusión (Emelt); en
#     detrito Esubl ~ 0 y Emelt es la fusión del hielo bajo el detrito;
#   - sublimación = horas con T_s < 0 °C; su fracción de las pérdidas de vapor
#     se da en masa, con L_s y L_v (D11.1);
#   - ganancias / pérdidas = suma de los términos medios positivos / negativos;
#   - conducción hacia el detrito = -media(G) (G > 0 hacia la superficie), como
#     en las barras de la figura (D26.8; el primer envío usaba la media de |G|,
#     que suma también la conducción nocturna hacia la superficie);
#   - día = horas 7-19 (las horas sin sol de la figura, NIGHT, son la noche);
#   - meses: solo los del sitio con >= MIN_SNOWFREE_DAYS días sin nieve (D25.3).
assert "snow_free" in globals(), "Correr antes la celda de la Fig. 4"
L_S, L_V = CONSTANTS["L_s"], CONSTANTS["L_v"]
DAY_HOURS = range(NIGHT[0][1], NIGHT[1][0])                 # 7-19 h
SITE_GROUP = {s: g for g, ss in GROUPS.items() for s in ss}
DEBRIS = GROUPS["Thin debris (<10 cm)"] + GROUPS["Thick debris (>50 cm)"]
snow_rows = df[df["snow"]]


def gains(m):
    return m[m > 0].sum()


def losses(m):
    return -m[m < 0].sum()


def share(m, term, kind):
    """% del término en las ganancias (kind='gain') o pérdidas ('loss') medias."""
    v = m[term] if kind == "gain" else -m[term]
    total = gains(m) if kind == "gain" else losses(m)
    return 100 * max(v, 0) / total if total > 0 and pd.notna(v) else np.nan


# --- 1. Por sitio: energía para la ablación, radiación, turbulentos, G [80]-[82], [85]
rows = []
for site, group in SITE_GROUP.items():
    ns = snow_free[snow_free["site"] == site]
    sn = snow_rows[snow_rows["site"] == site]
    m = ns[TERMS].mean().dropna()
    subl = ns["Esubl"].where(ns["Ts"] < 0, 0.0)
    evap = ns["Esubl"] - subl
    vapour_mass = subl.sum() / L_S + evap.sum() / L_V
    e_abl = ns["Esubl"].mean() + ns["Emelt"].mean()
    sn_lnet, sn_le = (-sn["Lnet"]).clip(lower=0).sum(), (-sn["LE"]).clip(lower=0).sum()
    rows.append({
        "site": site, "grupo": group, "dias_sin_nieve": len(ns) / 24,
        "influjo_Wm2": gains(m), "E_ablacion_Wm2": e_abl,
        "pct_del_influjo": 100 * e_abl / gains(m),
        "E_subl_evap_Wm2": ns["Esubl"].mean(), "E_fusion_Wm2": ns["Emelt"].mean(),
        "subl_pct_vapor_masa": 100 * subl.sum() / L_S / vapour_mass if vapour_mass > 0 else np.nan,
        "Snet_Wm2": m["Snet"], "Snet_bajo_nieve_Wm2": sn["Snet"].mean(),
        "Lnet_Wm2": m["Lnet"], "H_Wm2": m["H"], "LE_Wm2": m["LE"],
        "G_hacia_detrito_Wm2": -m["G"] if site in DEBRIS else np.nan,
        "H_pct_perdidas": share(m, "H", "loss"), "Lnet_pct_perdidas": share(m, "Lnet", "loss"),
        "nieve_Lnet_pct_perdidas": 100 * sn_lnet / (sn_lnet + sn_le),
        "nieve_LE_pct_perdidas": 100 * sn_le / (sn_lnet + sn_le)})
site_stats = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("Balance de energía por sitio (nov-abr, AH 2023/24 y 2024/25; W m-2 y %):")
print(site_stats.round(1).T.to_string(header=False))

all_snow = snow_rows
sn_lnet, sn_le = (-all_snow["Lnet"]).clip(lower=0).sum(), (-all_snow["LE"]).clip(lower=0).sum()
print(f"\nBajo nieve, los seis sitios juntos: Lnet {100 * sn_lnet / (sn_lnet + sn_le):.0f} % y "
      f"LE {100 * sn_le / (sn_lnet + sn_le):.0f} % de las pérdidas")

# --- 2. Mensual por sitio: signos [81], [107] y mes de máxima conducción [85]
month_days = snow_free.groupby(["site", "month"]).size() / 24
monthly_site = snow_free.groupby(["site", "month"])[TERMS].mean()
monthly_site = monthly_site[month_days >= MIN_SNOWFREE_DAYS]
monthly_site["dias_sin_nieve"] = month_days
debris_months = monthly_site.loc[monthly_site.index.get_level_values("site").isin(DEBRIS)]
print(f"\nMeses por sitio con >= {MIN_SNOWFREE_DAYS} días sin nieve: {len(monthly_site)}")
print(f"  Snet > 0 en todos:            {(monthly_site['Snet'] > 0).all()}")
print(f"  Lnet < 0 en todos:            {(monthly_site['Lnet'] < 0).all()}")
# Sobre detrito LE es nulo sin lluvia (D10.1): se pide que nunca sea una ganancia
print(f"  LE <= 0 en todos (máximo {monthly_site['LE'].max():.2f}): {(monthly_site['LE'] <= 0).all()}")
print(f"  H < 0 en los meses de detrito: {(debris_months['H'] < 0).sum()} de {len(debris_months)}")
peak_g = debris_months["G"].groupby(level="site").idxmin().map(lambda ix: MONTH_LABELS[MONTHS.index(ix[1])])
print("  Mes de máxima conducción hacia el detrito:", peak_g.to_dict())

# --- 3. Ciclo diurno por tipo de superficie (sitios juntos) [86]
d_rows = []
for group in GROUPS:
    ns = snow_free[snow_free["group"] == group]
    day, night = ns[ns["hour"].isin(DAY_HOURS)], ns[~ns["hour"].isin(DAY_HOURS)]
    md, mn = day[TERMS].mean().dropna(), night[TERMS].mean().dropna()
    hourly_h = ns.groupby("hour")["H"].mean()
    r = {"grupo": group,
         "H_min_horaria_Wm2": hourly_h.min(), "hora_H_min": int(hourly_h.idxmin()),
         "H_cambios_de_signo": int((np.sign(hourly_h).diff().fillna(0) != 0).sum()),
         "H_pct_ganancias_noche": share(mn, "H", "gain"),
         "LE_pct_perdidas_dia": share(md, "LE", "loss"),
         "LE_pct_perdidas_noche": share(mn, "LE", "loss"),
         "mayor_perdida_noche": (-mn).idxmax()}
    if group != SUBLIMATION_GROUP:
        r.update({"H_pct_Snet_dia": 100 * -md["H"] / md["Snet"],
                  "G_pct_Snet_dia": 100 * -md["G"] / md["Snet"],
                  "Lnet_pct_Snet_dia": 100 * -md["Lnet"] / md["Snet"],
                  "G_pct_ganancias_noche": share(mn, "G", "gain")})
    d_rows.append(r)
diurnal_stats = pd.DataFrame(d_rows)
print("\nCiclo diurno sin nieve (día = 7-19 h; sitios de cada tipo juntos):")
print(diurnal_stats.round(1).T.to_string(header=False))
print("\nMínimo horario de LE por sitio de hielo (W m-2, hora):")
for site in GROUPS[SUBLIMATION_GROUP]:
    le = snow_free[snow_free["site"] == site].groupby("hour")["LE"].mean()
    print(f"  {site}: {le.min():.0f} a las {int(le.idxmin())} h")

site_stats.to_csv(FIG_DIR / "analisis_fig04_por_sitio.csv", index=False)
monthly_site.to_csv(FIG_DIR / "analisis_fig04_mensual.csv")
diurnal_stats.to_csv(FIG_DIR / "analisis_fig04_diurno.csv", index=False)
print(f"\nGuardado en {FIG_DIR} (analisis_fig04_*.csv)")


# %% FIGURA 5 — Ablación diaria por componente y cobertura de nieve
# Seis componentes apiladas (mm w.e. d-1): fusión, sublimación y evaporación,
# del glaciar (hielo o bajo detrito) y de la nieve. Vacíos de forzante
# rellenados con gapfill.fill_daily_gaps (D13.1): componentes del glaciar en
# días sin nieve, de la nieve en días con nieve.
# Glaciar: sublimación si T_s < 0 °C, evaporación si no.
# Nieve: T_s es NaN, así que la fase sale del calor latente implícito
# L = Sublimation_W_m2 * dt / masa (el más cercano entre L_s y L_v).
# Eje secundario: cobertura de nieve diaria del forzante (%).
# Ablación y nieve con media móvil centrada de SMOOTH_DAYS días.
PANELS = ["4600_I", "4500_I", "4600_T", "4500_T", "4500_DC", "4400_DC"]
XLIM = (pd.Timestamp("2023-02-01"), pd.Timestamp("2026-03-31"))
SMOOTH_DAYS = 5
COMPONENTS = {                    # columna: (etiqueta, color); orden de apilado
    "melt_glacier": ("Glacier melt",        "#00a9cf"),
    "melt_snow":    ("Snow melt",           "#8cd8e9"),
    "subl_glacier": ("Glacier sublimation", "#003466"),
    "subl_snow":    ("Snow sublimation",    "#8856a7"),
    "evap_glacier": ("Glacier evaporation", "#f69320"),
    "evap_snow":    ("Snow evaporation",    "#c9a227"),
}
SNOW_STYLE = dict(facecolor="0.92", edgecolor="0.45", hatch="....", linewidth=0.0, alpha=0.20)
SNOW_AXIS  = "0.45"
L_S, L_V   = CONSTANTS["L_s"], CONSTANTS["L_v"]

plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8})


def daily_components(site, smoothed=True):
    """Componentes diarias rellenadas (mm w.e.) y cobertura de nieve (%).
    Con smoothed=False: series diarias sin suavizar y cobertura en fracción
    (0-1), para la celda de análisis."""
    d = model_output(site).set_index("Fecha")
    dt = d.index.to_series().diff().dt.total_seconds().median()
    cold = d["T_s_surface_C"] < 0
    vapour_glacier = d["Sublimation_m_we"].fillna(0)
    vapour_snow = d["SnowSublimation_m_we"].fillna(0)
    latent = d["Sublimation_W_m2"].fillna(0) * dt / (vapour_snow.where(vapour_snow > 0) * 1000)
    snow_sublimates = (latent - L_S).abs() <= (latent - L_V).abs()
    hourly = pd.DataFrame({
        "melt_glacier": d["IceMelt_m_we"].fillna(0) + d["DebrisMelt_m_we"].fillna(0),
        "melt_snow":    d["SnowMelt_m_we"].fillna(0),
        "subl_glacier": vapour_glacier.where(cold, 0.0),
        "subl_snow":    vapour_snow.where(snow_sublimates, 0.0),
        "evap_glacier": vapour_glacier.where(~cold, 0.0),
        "evap_snow":    vapour_snow.where(~snow_sublimates, 0.0)})

    daily = hourly.resample("D").sum() * 1000.0
    gap_day = d["regime"].resample("D").count().reindex(daily.index, fill_value=0) < GAP_MIN_HOURS_VALID
    snow_fraction = daily_snow_fraction(site, daily.index)
    snowy_day = snow_fraction >= GAP_SNOW_FRAC
    for comp in daily:
        target = snowy_day if comp.endswith("_snow") else ~snowy_day
        daily[comp] += fill_daily_gaps(daily[comp], gap_day, target).to_numpy()

    if not smoothed:
        return daily, snow_fraction
    smooth = lambda s: s.rolling(SMOOTH_DAYS, center=True, min_periods=1).mean()
    return smooth(daily), smooth(snow_fraction * 100)


fig, axes = plt.subplots(len(PANELS), 1, figsize=(6.69, 5), sharex=True, sharey=True)
for ax, site in zip(axes, PANELS):
    daily, snow = daily_components(site)

    ax_snow = ax.twinx()                       # cobertura de nieve, detrás
    ax_snow.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    ax_snow.fill_between(snow.index, 0, snow, zorder=0, **SNOW_STYLE)
    ax_snow.set_ylim(0, 100)
    ax_snow.set_yticks([0, 50, 100])
    ax_snow.tick_params(axis="y", colors=SNOW_AXIS, labelsize=7, width=0.7, length=2.5)
    ax_snow.spines[["top", "left"]].set_visible(False)
    ax_snow.spines["right"].set_color(SNOW_AXIS)

    base = np.zeros(len(daily))
    for comp, (_, color) in COMPONENTS.items():
        v = daily[comp].to_numpy()
        ax.fill_between(daily.index, base, base + v, color=color, lw=0, alpha=0.9, zorder=2)
        base += v
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.text(0.012, 0.8, site_label(site), transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left", zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    clean_axes(ax)

axes[-1].set_xlim(*XLIM)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
axes[-1].xaxis.set_minor_locator(mdates.MonthLocator())
fig.supylabel(r"Ablation (mm w.e. d$^{-1}$)", fontsize=9, x=0.04)
fig.text(0.96, 0.55, "Snow cover (%)", rotation=270, va="center", ha="left",
         fontsize=9, color=SNOW_AXIS)

handles = [Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.9) for _, c in COMPONENTS.values()]
handles.append(Patch(**SNOW_STYLE))
labels = [label for label, _ in COMPONENTS.values()] + ["Snow cover"]
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.035))
fig.tight_layout(rect=[0.02, 0.05, 0.965, 1])
save(fig, "fig05_daily_ablation_components")


# %% FIGURA 5 — ANÁLISIS: cifras del texto (Resultados 4.4 [88]-[93], Discusión [110], resumen, Conclusiones [135]-[136])
# Usa daily_components() de la celda de la Fig. 5: hay que correr antes esa
# celda. Series diarias sin suavizar, con el relleno D13.1 (como la figura).
# Muestra: años hidrológicos HYDRO_YEARS (2023/24 y 2024/25; D26.1). Las cifras
# anuales son la media de los dos años (m w.e. a-1, días a-1).
# Definiciones (las del primer envío, plotsPaper.py, salvo el ciclo diurno):
#   - fusión total = fusión del glaciar (hielo o bajo detrito) + de la nieve;
#     vapor = sublimación + evaporación del glaciar y de la nieve;
#   - día con nieve: fracción diaria de horas con nieve del forzante
#     >= GAP_SNOW_FRAC (la regla del relleno y de la figura);
#   - días que acumulan el 90 % de la fusión anual del hielo: días ordenados de
#     mayor a menor fusión, por año hidrológico;
#   - tasa de fusión del hielo = fusión del glaciar en días sin nieve / días
#     sin nieve (mm w.e. d-1);
#   - mes de inicio de la fusión del hielo: primer mes con >= F_START de la
#     fusión anual, contando desde el mes de menor fusión;
#   - climatología mensual: media diaria por mes de los dos años; la fuente
#     dominante (nieve o glaciar) solo en meses con fusión >= MIN_MONTH_MELT;
#   - sublimación y evaporación del hielo descubierto: fracción de la ablación
#     del glaciar (sin la nieve) y de la ablación total (con la nieve);
#   - ciclo diurno (sin código en el primer envío): fusión horaria del glaciar
#     en dic-mar (MELT_MONTHS) de los dos años, media por hora y por sitio; el
#     ciclo de cada tipo de superficie es la media de sus dos sitios. Hora del
#     máximo con interpolación parabólica entre las tres horas del pico;
#     desfase = hora del máximo - hora del máximo del hielo descubierto (mod
#     24 h); amplitud = máximo - mínimo del ciclo medio.
# No salen de esta celda (se registran en D26 y se evalúan con su script):
#   contrafáctico LE = 0 [109] (contrafacting_experiment_sublimation.py),
#   incertidumbre por la nieve [94], [126] (snow_uncertanty_effect.py) y
#   validación de la nieve con los HOBO [126] (snow_days_andesmag.py).
assert "daily_components" in globals(), "Correr antes la celda de la Fig. 5"
SURFACE = {"4500_I": "hielo", "4600_I": "hielo", "4500_T": "delgado",
           "4600_T": "delgado", "4400_DC": "grueso", "4500_DC": "grueso"}
VAPOUR_COMPS = ["subl_glacier", "evap_glacier", "subl_snow", "evap_snow"]
MELT_MONTHS = [12, 1, 2, 3]
F_CONC, F_START = 0.90, 0.01
MIN_MONTH_MELT = 0.5           # mm w.e. d-1
MONTH_NAMES = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
               7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
HY_MONTHS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]


def days_for_fraction(x, frac):
    """Días (de mayor a menor) que acumulan la fracción frac del total."""
    v = np.sort(x.to_numpy())[::-1]
    return int(np.searchsorted(np.cumsum(v), frac * v.sum()) + 1) if v.sum() > 0 else np.nan


def peak_hour(cycle):
    """Hora del máximo de un ciclo de 24 h, con interpolación parabólica."""
    y = cycle.to_numpy()
    i = int(y.argmax())
    y0, y1, y2 = y[(i - 1) % 24], y[i], y[(i + 1) % 24]
    den = y0 - 2 * y1 + y2
    return (i + (0.5 * (y0 - y2) / den if den != 0 else 0.0)) % 24


# --- 1. Por sitio: totales anuales, nieve, concentración y tasa [88], [89], [92]
site_rows, clim_rows = [], []
for site in PANELS:
    daily, snow_fraction = daily_components(site, smoothed=False)
    hy = pd.Series(hydro_year(daily.index), index=daily.index)
    keep = hy.notna().to_numpy()
    d, hy, snowy = daily[keep].copy(), hy[keep], (snow_fraction >= GAP_SNOW_FRAC)[keep]
    d["melt"] = d["melt_glacier"] + d["melt_snow"]
    d["vapour"] = d[VAPOUR_COMPS].sum(axis=1)
    d["vapour_glacier"] = d["subl_glacier"] + d["evap_glacier"]

    per_hy = []
    for year in HYDRO_YEARS:
        dy, sy = d[hy == year], snowy[hy == year]
        ice = dy["melt_glacier"]
        per_hy.append({
            "fusion_total": dy["melt"].sum(), "fusion_glaciar": ice.sum(),
            "fusion_nieve": dy["melt_snow"].sum(), "vapor_glaciar": dy["vapour_glacier"].sum(),
            "vapor_total": dy["vapour"].sum(), "dias_con_nieve_pct": 100 * sy.mean(),
            "dias_sin_nieve": (~sy).sum(),
            "tasa_hielo_sin_nieve_mm_d": ice[~sy].sum() / max((~sy).sum(), 1),
            "dias_90pct_fusion_hielo": days_for_fraction(ice, F_CONC),
            "hielo_dic_mar_pct": 100 * ice[ice.index.month.isin(MELT_MONTHS)].sum() / ice.sum()})
    a = pd.DataFrame(per_hy).mean()

    clim = d.groupby(d.index.month)[["melt", "vapour", "melt_glacier", "melt_snow"]].mean()
    share = d["melt_glacier"].groupby(d.index.month).sum()
    share = (share / share.sum()).reindex(range(1, 13), fill_value=0)
    trough = HY_MONTHS.index(int(share.reindex(HY_MONTHS).idxmin()))
    order = HY_MONTHS[trough:] + HY_MONTHS[:trough]
    start = next(m for m in order if share[m] >= F_START)
    melting = clim["melt"] >= MIN_MONTH_MELT
    site_rows.append({
        "site": site, "superficie": SURFACE[site],
        "fusion_total_m_a": a["fusion_total"] / 1000, "fusion_glaciar_m_a": a["fusion_glaciar"] / 1000,
        "fusion_nieve_m_a": a["fusion_nieve"] / 1000,
        "nieve_pct_fusion": 100 * a["fusion_nieve"] / a["fusion_total"],
        "vapor_pct_ablacion_glaciar": 100 * a["vapor_glaciar"] / (a["vapor_glaciar"] + a["fusion_glaciar"]),
        "vapor_pct_ablacion_total": 100 * a["vapor_total"] / (a["vapor_total"] + a["fusion_total"]),
        # [88] máxima diaria: fusión del glaciar, sin la nieve (D26.9)
        "fusion_glaciar_max_diaria_mm": d["melt_glacier"].max(),
        "fecha_fusion_glaciar_max": d["melt_glacier"].idxmax().date(),
        "mes_pico_fusion_total": MONTH_NAMES[int(clim["melt"].idxmax())],
        "meses_vapor_domina": ",".join(MONTH_NAMES[m] for m in HY_MONTHS
                                       if m in clim.index and clim.loc[m, "vapour"] > clim.loc[m, "melt"]),
        "meses_nieve_domina": ",".join(MONTH_NAMES[m] for m in HY_MONTHS if m in clim.index and melting[m]
                                       and clim.loc[m, "melt_snow"] > clim.loc[m, "melt_glacier"]),
        "meses_glaciar_domina": ",".join(MONTH_NAMES[m] for m in HY_MONTHS if m in clim.index and melting[m]
                                         and clim.loc[m, "melt_glacier"] >= clim.loc[m, "melt_snow"]),
        "mes_inicio_fusion_hielo": MONTH_NAMES[start],
        **{k: a[k] for k in ("hielo_dic_mar_pct", "dias_90pct_fusion_hielo", "dias_sin_nieve",
                             "dias_con_nieve_pct", "tasa_hielo_sin_nieve_mm_d")}})
    clim_rows.append(clim.assign(site=site))
site_stats = pd.DataFrame(site_rows)
pd.set_option("display.width", 250)
print("Fusión y ablación por sitio (media de los AH 2023/24 y 2024/25):")
print(site_stats.round(2).T.to_string(header=False))

# --- 2. Por tipo de superficie (media de los dos sitios) [89]
group_stats = site_stats.groupby("superficie")[
    ["fusion_total_m_a", "fusion_glaciar_m_a", "fusion_nieve_m_a", "dias_con_nieve_pct",
     "dias_sin_nieve", "tasa_hielo_sin_nieve_mm_d"]].mean().reindex(["hielo", "delgado", "grueso"])
print("\nPor tipo de superficie (media de los dos sitios):")
print(group_stats.round(2).to_string())
g = group_stats
print(f"  Fusión del hielo: grueso {g.loc['hielo', 'fusion_glaciar_m_a'] / g.loc['grueso', 'fusion_glaciar_m_a']:.1f} "
      f"veces menor que el hielo descubierto; delgado / descubierto = "
      f"{g.loc['delgado', 'fusion_glaciar_m_a'] / g.loc['hielo', 'fusion_glaciar_m_a']:.2f}")
print(f"  Detrito delgado frente al hielo descubierto: tasa {100 * g.loc['delgado', 'tasa_hielo_sin_nieve_mm_d'] / g.loc['hielo', 'tasa_hielo_sin_nieve_mm_d']:.0f} % "
      f"en {g.loc['delgado', 'dias_sin_nieve'] / g.loc['hielo', 'dias_sin_nieve']:.2f} veces más días sin nieve")
dominant_glacier = site_stats.loc[site_stats["nieve_pct_fusion"] < 50, "site"].tolist()
print(f"  Sitios donde la fusión del glaciar supera a la de la nieve: {dominant_glacier}")

# --- 3. Ciclo diurno de la fusión del hielo, dic-mar [93], [110], [135]
cycles = {}
for site in PANELS:
    out = model_output(site).set_index("Fecha")
    out = out[pd.notna(hydro_year(out.index)) & out.index.month.isin(MELT_MONTHS)]
    melt_h = (out["IceMelt_m_we"].fillna(0) + out["DebrisMelt_m_we"].fillna(0)) * 1000
    cycles[site] = melt_h.groupby(melt_h.index.hour).mean().reindex(range(24))
d_rows = []
for surface in ("hielo", "delgado", "grueso"):
    members = [s for s in PANELS if SURFACE[s] == surface]
    cyc = sum(cycles[s] for s in members) / len(members)
    d_rows.append({"superficie": surface, "hora_max": peak_hour(cyc),
                   "amplitud_mm_h": cyc.max() - cyc.min(), "media_mm_h": cyc.mean(),
                   **{f"hora_max_{s}": peak_hour(cycles[s]) for s in members}})
diurnal_stats = pd.DataFrame(d_rows).set_index("superficie")
ice_peak, ice_amp = diurnal_stats.loc["hielo", ["hora_max", "amplitud_mm_h"]]
signed_lag = lambda h: (h + 12) % 24 - 12                   # en (-12, 12] h
diurnal_stats["desfase_h"] = (diurnal_stats["hora_max"] - ice_peak) % 24
diurnal_stats["desfase_firmado_h"] = signed_lag(diurnal_stats["hora_max"] - ice_peak)
diurnal_stats["amplitud_relativa_al_hielo"] = ice_amp / diurnal_stats["amplitud_mm_h"]
print("\nCiclo diurno de la fusión del hielo (dic-mar, media de los dos sitios de cada tipo):")
print(diurnal_stats.round(2).to_string())
# Detrito delgado frente al hielo descubierto del mismo valle (mismo forzante de altura)
for ice_site, thin_site in (("4500_I", "4500_T"), ("4600_I", "4600_T")):
    lag = signed_lag(peak_hour(cycles[thin_site]) - peak_hour(cycles[ice_site]))
    print(f"  {thin_site} frente a {ice_site}: desfase {lag:+.2f} h ({60 * lag:+.0f} min)")

site_stats.to_csv(FIG_DIR / "analisis_fig05_por_sitio.csv", index=False)
pd.concat(clim_rows).rename_axis("mes").to_csv(FIG_DIR / "analisis_fig05_mensual.csv")
diurnal_stats.to_csv(FIG_DIR / "analisis_fig05_diurno.csv")
print(f"\nGuardado en {FIG_DIR} (analisis_fig05_*.csv)")


# %% FIGURA 6 — Sensibilidad de la ablación a z0 y k
# Eje X: cambio de la ablación total respecto de la simulada con los
# parámetros de config.py. Eje izquierdo (log): z0, línea sólida. Eje
# derecho: k, línea discontinua (solo sitios con detrito).
# Cuadrado = valor adoptado (config.py). Círculo = valor medido (z0 sobre los
# DEM VANT; k con los HOBO, solo 4400-DC y 4500-DC).
ORDER = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
XLIM_PCT = (-100, 100)
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]

plt.rcParams.update({"font.size": 8, "axes.labelsize": 10, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8})

z0_sweep = pd.read_csv(SENS_DIR / "sensibilidad_z0_datos.csv", index_col="z0")
k_sweep  = pd.read_csv(SENS_DIR / "sensibilidad_k_datos.csv", index_col="k")
z0_meas = (pd.read_csv(Z0_MEAS_CSV)
           .assign(site=lambda t: t["site"].str.replace("-", "_"))
           .set_index("site")["z0_median"])
k_meas = (pd.read_csv(K_MEAS_CSV)
          .assign(site=lambda t: t["site"].str.upper().str.replace("-", "_"))
          .set_index("site")["mediana"])


def change_pct(ablation, baseline):
    return 100.0 * (ablation - baseline) / baseline


fig, axes = plt.subplots(3, 2, figsize=(7.0, 8.6))
for i, site in enumerate(ORDER):
    row, col = divmod(i, 2)
    ax, color, cfg = axes[row, col], SITE_COLORS[site], SITES[site]
    baseline = np.interp(cfg["z_0_d"], z0_sweep.index, z0_sweep[site])
    ax.axvline(0, color="0.8", lw=0.8, ls=":", zorder=0)

    # z0
    ax.plot(change_pct(z0_sweep[site], baseline), z0_sweep.index, "-", color=color, lw=2.0, zorder=3)
    ax.set_yscale("log")
    ax.plot(0.0, cfg["z_0_d"], "s", color="0.35", mec="black", mew=0.8, ms=5.5,
            zorder=7, path_effects=HALO)
    z0 = z0_meas[site]
    ax.plot(change_pct(np.interp(z0, z0_sweep.index, z0_sweep[site]), baseline), z0, "o",
            color=color, mec="black", mew=1.0, ms=6.5, zorder=7, path_effects=HALO)

    # k (solo detrito)
    if site in k_sweep.columns:
        ax_k = ax.twinx()
        ax_k.plot(change_pct(k_sweep[site], baseline), k_sweep.index, "--", color=color, lw=2.0)
        ax_k.plot(change_pct(np.interp(cfg["k_d"], k_sweep.index, k_sweep[site]), baseline),
                  cfg["k_d"], "s", color="0.35", mec="black", mew=0.8, ms=5.5, zorder=7,
                  path_effects=HALO)
        if site in k_meas.index:
            k = k_meas[site]
            ax_k.plot(change_pct(np.interp(k, k_sweep.index, k_sweep[site]), baseline), k, "o",
                      color=color, mec="black", mew=1.0, ms=6.5, zorder=7, path_effects=HALO)
        ax_k.spines["top"].set_visible(False)
        if col == 1:
            ax_k.set_ylabel(r"$k$ (W m$^{-1}$ K$^{-1}$)")
    else:
        ax.spines["right"].set_visible(False)

    ax.set_xlim(*XLIM_PCT)
    ax.spines["top"].set_visible(False)
    ax.text(0.6, 0.94, site_label(site), transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold", color=color)
    if col == 0:
        ax.set_ylabel(r"$z_0$ (m)")
    if row == 2:
        ax.set_xlabel("Ablation change (%)")

fig.legend(handles=[
    Line2D([], [], color="0.3", ls="-", lw=2.0, label=r"$z_0$ (left axis)"),
    Line2D([], [], color="0.3", ls="--", lw=2.0, label=r"$k$ (right axis)"),
    Line2D([], [], marker="s", ls="", color="0.35", ms=5, label="Optimized"),
    Line2D([], [], marker="o", ls="", color="0.3", mec="black", mew=0.5, ms=6, label="Measured")],
    ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.005), fontsize=8)
fig.tight_layout(rect=[0, 0.04, 1, 1])
save(fig, "fig06_sensitivity_z0_k")


# %% FIGURA 6 — ANÁLISIS: cifras del texto (Resultados 4.5 [96], [102]-[104], Tabla 4, Discusión [113]-[115], resumen, Conclusiones [137])
# Usa z0_meas y k_meas de la celda de la Fig. 6: hay que correr antes esa celda.
# Fuentes de cada cifra:
#   - k medido, mediana +- desvío entre días (thermal_conductivity.py, K_MEAS_CSV);
#   - z0 medido, mediana +- desvío (z0_DEMestimation.py, Z0_MEAS_CSV);
#   - k y z0 optimizados, RMSE contra las balizas (período de cada una) y
#     Δabl con k y z0 medidos a la vez, en los años hidrológicos 2023/24 y
#     2024/25: Tabla 4 (TABLE4_CSV, D26.11). En 4500-T y 4600-T la k es la de
#     4400-DC (D19.6), medida y optimizada;
#   - elasticidad y Δabl con un solo parámetro medido por vez, en los mismos
#     años hidrológicos: parameters_sensibility.py (los datos de la figura).
#     Elasticidad = (ΔA/A) / (Δp/p) alrededor del valor adoptado.
# Comparación con Melo-Velasco et al. (2025), rangos optimizados en el glaciar
# Pirámide (su Tabla 4, z0 optimizado por sitio 0.075, 0.03 y 0.035 m):
# k 0.92-1.26 W m-1 K-1, z0 0.03-0.075 m.
# No salen de esta celda: sesgos de Beck y Nicholson [101] (herramienta
# externa) y precisión de los DEM de VANT [102] (suplemento S10).
assert "z0_meas" in globals(), "Correr antes la celda de la Fig. 6"
MELO_K, MELO_Z0 = (0.92, 1.26), (0.03, 0.075)
DEBRIS_SITES = ["4400_DC", "4500_DC", "4500_T", "4600_T"]
THICK_SITES  = ["4400_DC", "4500_DC"]

k_stats = (pd.read_csv(K_MEAS_CSV)
           .assign(site=lambda t: t["site"].str.upper().str.replace("-", "_")).set_index("site"))
z0_stats = (pd.read_csv(Z0_MEAS_CSV)
            .assign(site=lambda t: t["site"].str.replace("-", "_")).set_index("site"))
table4 = pd.read_csv(TABLE4_CSV).set_index("site").reindex(ORDER)
sens = pd.read_csv(SENS_DIR / "sensibilidad_resumen.csv")

# --- 1. Valores medidos [96], [102], [113]
print("k medido (mediana ± desvío entre días, W m-1 K-1):")
for s in k_stats.index:
    print(f"  {s}: {k_stats.loc[s, 'mediana']:.2f} ± {k_stats.loc[s, 'desvio']:.2f} (n = {k_stats.loc[s, 'n']} días)")
ka, kb = k_stats.loc["4400_DC"], k_stats.loc["4500_DC"]
print(f"  4500-DC frente a 4400-DC: {100 * (kb['mediana'] / ka['mediana'] - 1):+.0f} % en la mediana; "
      f"desvío {kb['desvio'] / ka['desvio']:.1f} veces mayor")
print("\nz0 medido (mediana ± desvío, m):")
for s in ORDER:
    print(f"  {s}: {z0_stats.loc[s, 'z0_median']:.3f} ± {z0_stats.loc[s, 'z0_std']:.3f}")
zmin, zmax = z0_stats["z0_median"].min(), z0_stats["z0_median"].max()
print(f"  de {zmin:.3f} ({z0_stats['z0_median'].idxmin()}) a {zmax:.3f} m "
      f"({z0_stats['z0_median'].idxmax()}): {zmax / zmin:.0f} veces")

# --- 2. Optimizados frente a medidos, Tabla 4 [103], [104], [113], [114]
t = table4.copy()
t["k_dif_pct"] = 100 * (t["k_opt"] - t["k_meas"]).abs() / t["k_meas"]
t["z0_veces"] = np.maximum(t["z0_opt"], t["z0_meas"]) / np.minimum(t["z0_opt"], t["z0_meas"])
t["z0_opt_mayor_que_medido"] = t["z0_opt"] > t["z0_meas"]
t["rmse_medido_menor"] = t["rmse_meas"] < t["rmse_opt"]
t["k_en_rango_Melo"] = t["k_opt"].between(*MELO_K).where(t["k_opt"].notna())
t["z0_en_rango_Melo"] = t["z0_opt"].between(*MELO_Z0)
cols = ["k_opt", "k_meas", "k_dif_pct", "z0_opt", "z0_meas", "z0_veces", "z0_opt_mayor_que_medido",
        "opt_aceptable", "rmse_opt", "rmse_meas", "rmse_medido_menor", "delta_abl_pct",
        "k_en_rango_Melo", "z0_en_rango_Melo"]
pd.set_option("display.width", 250)
print("\nOptimizados (config.py) frente a medidos, contra las balizas (Tabla 4):")
print(t[cols].round(4).to_string())
deb = t.loc[DEBRIS_SITES]
print(f"\n  k optimizado: {deb['k_opt'].min():.2f}-{deb['k_opt'].max():.2f}; "
      f"diferencia con el medido: {deb['k_dif_pct'].min():.1f}-{deb['k_dif_pct'].max():.1f} %")
print(f"  z0 optimizado: {t['z0_opt'].min():.4f}-{t['z0_opt'].max():.4f} m "
      f"(detrito {deb['z0_opt'].min():.4f}-{deb['z0_opt'].max():.4f}); "
      f"medido / optimizado: {t['z0_veces'].min():.1f}-{t['z0_veces'].max():.1f} veces "
      f"(menor en {t['z0_veces'].idxmin()})")
thick = t.loc[THICK_SITES]
print(f"  Detrito grueso: z0 optimizado {thick['z0_opt'].min():.4f}-{thick['z0_opt'].max():.4f} frente a "
      f"medido {thick['z0_meas'].min():.3f}-{thick['z0_meas'].max():.3f} m")
print(f"  RMSE: optimizado {t['rmse_opt'].min():.3f}-{t['rmse_opt'].max():.3f}; con los medidos "
      f"{t['rmse_meas'].min():.2f}-{t['rmse_meas'].max():.2f} m w.e.")
print("  Δabl con los medidos: " + ", ".join(f"{s} {t.loc[s, 'delta_abl_pct']:+.0f} %" for s in ORDER))

# --- 3. Sensibilidad (datos de la figura) [115], [137]
el = sens.pivot(index="site", columns="parameter", values="elasticidad").reindex(ORDER)
d_meas = sens.pivot(index="site", columns="parameter", values="d_abl_pct").reindex(ORDER)
s_tab = pd.DataFrame({"elasticidad_k": el["k"], "elasticidad_z0": el["z0"],
                      "cociente_k_z0": (el["k"] / el["z0"]).abs(),
                      "d_abl_k_medido_pct": d_meas["k"], "d_abl_z0_medido_pct": d_meas["z0"]})
print("\nSensibilidad de la ablación (AH 2023/24 y 2024/25, alrededor del valor adoptado):")
print(s_tab.round(2).to_string())
sd = s_tab.loc[DEBRIS_SITES]
print(f"  Detrito: elasticidad k {sd['elasticidad_k'].min():.2f}-{sd['elasticidad_k'].max():.2f}, "
      f"z0 {sd['elasticidad_z0'].min():.2f} a {sd['elasticidad_z0'].max():.2f}; "
      f"k/z0 {sd['cociente_k_z0'].min():.1f}-{sd['cociente_k_z0'].max():.1f} veces")
print(f"  Con el k medido: {s_tab['d_abl_k_medido_pct'].dropna().round(1).tolist()} %; "
      f"con el z0 medido en detrito grueso: {s_tab.loc[THICK_SITES, 'd_abl_z0_medido_pct'].round(1).tolist()} %")

t[cols].to_csv(FIG_DIR / "analisis_fig06_parametros.csv")
s_tab.to_csv(FIG_DIR / "analisis_fig06_sensibilidad.csv")
print(f"\nGuardado en {FIG_DIR} (analisis_fig06_*.csv)")


# %% FIGURA 7 — Curvas de Østrem
# Ablación anual simulada vs espesor del detrito (feb-2024 a feb-2026) con los
# parámetros de config.py (línea) y banda entre los pares (k, z0) aceptables
# extremos del barrido. d = 0: hielo descubierto con los parámetros de 4500-I.
# Círculos: tasa medida en la baliza en la misma ventana (± error de espesor y
# tasa). Datos de ostrem_curves.py (D20.5).
ORDER = ["4400_DC", "4500_DC", "4500_T", "4600_T"]
BAND_ALPHA = 0.12

plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7, "axes.linewidth": 0.8})

curves = pd.read_csv(OSTREM_DIR / "ostrem_familia_curvas.csv")
stake_rates = pd.read_csv(OSTREM_DIR / "ostrem_familia_balizas.csv").set_index("site")

fig, ax = plt.subplots(figsize=(3.4, 3.3))
for site in ORDER:
    c, s, color = curves[curves["site"] == site], stake_rates.loc[site], SITE_COLORS[site]
    ax.fill_between(c["d_m"], c["ablation_band_min"], c["ablation_band_max"],
                    color=color, alpha=BAND_ALPHA, lw=0, zorder=2)
    ax.plot(c["d_m"], c["ablation_opt"], "-", color=color, lw=1.6, alpha=0.85, zorder=4)
    ax.errorbar(s["d_m"], s["rate"], xerr=s["d_err"], yerr=s["rate_err"], fmt="o",
                color=color, mec="black", mew=0.6, ecolor=color, capsize=2, ms=5,
                elinewidth=0.9, zorder=6)

ax.set_xlabel("Debris thickness (m)")
ax.set_ylabel(r"Ablation (m w.e. a$^{-1}$)")
ax.set_xlim(-0.01, 1.0)
ax.set_ylim(0, curves.loc[curves["site"].isin(ORDER), "ablation_opt"].max() * 1.05)
clean_axes(ax)
ax.legend(handles=[Line2D([], [], color=SITE_COLORS[s], lw=1.6, label=site_label(s)) for s in ORDER]
          + [Line2D([], [], marker="o", ls="", color="0.4", mec="black", mew=0.6, ms=5,
                    label="Measured stake")],
          frameon=False, fontsize=7, loc="upper right", handlelength=1.3,
          labelspacing=0.3, borderaxespad=0.3)
fig.tight_layout()
save(fig, "fig07_ostrem_curves")


# %% FIGURA 7 — ANÁLISIS: cifras del texto (Discusión [119], [122], [123], Conclusiones [135])
# Usa curves y stake_rates de la celda de la Fig. 7: hay que correr antes esa celda.
# Ventana: la de la figura, feb-2024 a feb-2026, porque las curvas se comparan
# con las tasas de las balizas (excepción a los años hidrológicos, D20.5, D26.2).
# Definiciones:
#   - espesor crítico (Mattson et al., 1993; Østrem, 1959): espesor en el que
#     la ablación bajo detrito vuelve a igualar la del hielo descubierto (d = 0)
#     en la rama descendente de la curva; interpolación lineal entre los dos
#     espesores de la grilla que lo encierran. La ablación en ese espesor es la
#     del hielo descubierto con el forzante del sitio;
#   - rango por equifinalidad: el mismo cálculo con las curvas extremas de la
#     banda (ablation_band_min y ablation_band_max), con el mismo d = 0;
#   - máximo de la curva: espesor y ablación máximos de la grilla, y cociente
#     frente al hielo descubierto;
#   - balizas: curva central interpolada en el espesor medido, frente a la
#     tasa medida ± error en la misma ventana.
assert "curves" in globals(), "Correr antes la celda de la Fig. 7"


def critical_thickness(d, abl, abl_ice):
    """Primer cruce descendente de la ablación con la del hielo (d > 0)."""
    d, abl = np.asarray(d, float), np.asarray(abl, float)
    for i in range(len(d) - 1):
        if d[i] > 0 and abl[i] >= abl_ice > abl[i + 1]:
            return d[i] + (d[i + 1] - d[i]) * (abl[i] - abl_ice) / (abl[i] - abl[i + 1])
    return np.nan


rows = []
for site in ORDER:
    c = curves[curves["site"] == site].sort_values("d_m")
    ice = float(c.loc[c["d_m"] == 0, "ablation_opt"].iloc[0])
    crit = {col: critical_thickness(c["d_m"], c[col], ice)
            for col in ("ablation_opt", "ablation_band_min", "ablation_band_max")}
    peak = c.loc[c["d_m"] > 0, "ablation_opt"].idxmax()
    s = stake_rates.loc[site]
    model_at_stake = float(np.interp(s["d_m"], c["d_m"], c["ablation_opt"]))
    rows.append({
        "site": site, "ablacion_hielo_d0_m_a": ice,
        "espesor_critico_cm": 100 * crit["ablation_opt"],
        "espesor_critico_banda_cm": f"{100 * np.nanmin(list(crit.values())):.1f}-"
                                    f"{100 * np.nanmax(list(crit.values())):.1f}",
        "espesor_max_cm": 100 * c.loc[peak, "d_m"], "ablacion_max_m_a": c.loc[peak, "ablation_opt"],
        "max_sobre_hielo": c.loc[peak, "ablation_opt"] / ice,
        "baliza_d_m": s["d_m"], "baliza_tasa_m_a": s["rate"], "baliza_err_m_a": s["rate_err"],
        "curva_en_baliza_m_a": model_at_stake,
        "curva_dentro_del_error": abs(model_at_stake - s["rate"]) <= s["rate_err"]})
ostrem_stats = pd.DataFrame(rows).set_index("site")
pd.set_option("display.width", 250)
print("Curvas de Østrem (feb-2024 a feb-2026, m w.e. a-1):")
print(ostrem_stats.round(3).to_string())
oc = ostrem_stats["espesor_critico_cm"]
oi = ostrem_stats["ablacion_hielo_d0_m_a"]
print(f"\n  Espesor crítico: {oc.min():.1f}-{oc.max():.1f} cm; ablación en ese espesor (hielo): "
      f"{oi.min():.1f}-{oi.max():.1f} m w.e. a-1")
thinnest = stake_rates["d_m"].min()
print(f"  Espesor medido más delgado: {thinnest:.2f} m; espesores críticos por debajo: "
      f"{(oc / 100 <= thinnest).all()}")
print(f"  Grilla de espesores cerca del cruce: {sorted(curves['d_m'].unique())[:9]} m")

ostrem_stats.to_csv(FIG_DIR / "analisis_fig07_ostrem.csv")
print(f"\nGuardado en {FIG_DIR} (analisis_fig07_ostrem.csv)")