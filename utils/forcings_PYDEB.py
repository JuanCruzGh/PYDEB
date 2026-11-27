# -*- coding: utf-8 -*-
"""
forcings_PYDEB.py

Forzantes meteorológicos de PYDEB (EGUSPHERE-2026-5820, The Cryosphere).
Una celda (# %%) por variable.

Celdas
    0. Configuración (rutas, constantes, estaciones, sitios, gradientes)
    1. Funciones comunes            6. Onda larga
    2. Temperatura                  7. Viento
    3. Humedad relativa             8. Precipitación y fase
    4. Presión                      9. Serie de nieve
    5. Onda corta                  10. Exportación

Todas las constantes se escriben en la celda 0 y se exportan a
aws_interpolation_parameters.csv. Ninguna depende de variables de sesión.
Cada paso se describe en el manuscrito (Sect. 3.2) y en las secciones S2-S7 del suplemento.
La celda 11 escribe las tablas de las Figs. S1-S4 del suplemento.
"""

# %% 0. CONFIGURACIÓN
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
ROOT       = Path(__file__).resolve().parents[1]      # carpeta del paquete
DATA_DIR   = ROOT / "datasets"
AWS_DIR    = DATA_DIR / "aws_series"                   # series horarias de las tres AWS
OUT_DIR    = DATA_DIR / "forcings_v2"
PARAMS_CSV = DATA_DIR / "aws_interpolation_parameters.csv"

# Las cotas que usan los forzantes son mediciones de campo: hoja 'metadata'
# en las estaciones y GNSS (feb 2024) en los sitios. El DEM Pléiades unido y
# corregido contra ese GNSS solo se usa para verificarlas (z_dem) y para
# verificar la pendiente y la orientación de SITE_TOPO, con
# VERIFY_CONSTANTS = True. El DEM Pléiades NO se distribuye (licencia de
# Airbus): sin él, esas dos verificaciones se saltean y los valores fijados
# abajo se usan igual. Las demás verificaciones (gradientes, Ec. S1 y S2,
# viento, onda corta y nieve) solo usan las series de este paquete.
DEM_PATH     = DATA_DIR / "Pleiades_2024-03_DEM_SGM_1m_merged_GNSScorr.tif"
DEM_NAME     = "Pleiades SGM 1 m, Mar 2024, merged, GNSS-corrected"
DEM_WINDOW_M = 5.0      # z_dem = mediana en una ventana de +-5 m (11 x 11 px)

# Si True, recalcula z_dem (DEM) y los gradientes (series AWS) y verifica que
# coincidan con las constantes fijadas abajo.
VERIFY_CONSTANTS = False

# ----------------------------------------------------------------------------
# Períodos (índice horario idéntico al de los CSV anteriores)
# ----------------------------------------------------------------------------
T_START  = "2023-01-01 00:00"
T_END    = "2026-03-01 00:00"
FREQ     = "h"
C1_END   = "2025-02-09 09:00"   # último dato de Mulas C1 (hotel)
C2_START = "2025-02-22 16:00"   # primer dato de Mulas C2
# Ventana fija para las medianas de los gradientes horarios Nido - Mulas C2
GRAD_WINDOW = ("2025-02-22 00:00", "2026-02-28 23:59")

# ----------------------------------------------------------------------------
# Constantes físicas
# ----------------------------------------------------------------------------
SIGMA = 5.670374e-8    # W m-2 K-4, Stefan-Boltzmann
G     = 9.80665        # m s-2
R_D   = 287.05         # J kg-1 K-1, aire seco
T0_K  = 273.15         # K

# Límites de plausibilidad (los del script de forzantes del primer envío)
BOUNDS = {
    "T":  (-40.0, 40.0),     # degC
    "RH": (0.0, 100.0),      # %
    "P":  (450.0, 900.0),    # hPa
    "L":  (50.0, 600.0),     # W m-2
    "U":  (0.0, 50.0),       # m s-1
    "PP": (0.0, 100.0),      # mm h-1
}

# ----------------------------------------------------------------------------
# Vacíos cortos y períodos excluidos
# ----------------------------------------------------------------------------
MAX_GAP_H    = 3            # se rellenan solo vacíos completos de <= 3 h
NO_FILL_COLS = ("r_mm",)    # la precipitación nunca se interpola
EXCLUDE_PERIODS = [         # días de traslado de la estación: quedan en NaN
    ("2025-02-08 00:00", "2025-02-09 00:00"),   # desmontaje de Mulas C1
    ("2025-02-22 00:00", "2025-02-23 00:00"),   # instalación de Mulas C2
]

# ----------------------------------------------------------------------------
# Estaciones. z = cota de la hoja 'metadata' (la que se usa);
# z_dem = DEM corregido en las coordenadas de la metadata (solo verificación).
# Las coordenadas de MUL_C1 son aproximadas: no cierran con su cota.
# ----------------------------------------------------------------------------
STATIONS = {
    "MUL_C1": dict(name="Plaza de Mulas (hotel)", file="2.08 MUL hot.xlsx",
                   lon=-70.0651, lat=-32.6539, z=4320.0, z_dem=4402.84,
                   rename={"tair_c": "tair1_c", "ws_ms": "ws_mea_ms"}),
    "MUL_C2": dict(name="Plaza de Mulas", file="2.08 MUL.xlsx",
                   lon=-70.0596, lat=-32.6528, z=4335.0, z_dem=4336.23,
                   rename={}),
    "NID":    dict(name="Nido de Condores", file="2.05 NID.xlsx",
                   lon=-70.0276, lat=-32.6361, z=5610.0, z_dem=5614.64,
                   rename={}),
}

# ----------------------------------------------------------------------------
# Sitios. z = cota GNSS de febrero de 2024 (la que se usa);
# z_dem = DEM corregido (solo verificación).
# ----------------------------------------------------------------------------
SITES = {
    "4400_DC": dict(lon=-70.061944, lat=-32.644487, z=4432.329, z_dem=4433.36),
    "4500_DC": dict(lon=-70.056080, lat=-32.638318, z=4564.240, z_dem=4563.96),
    "4500_I":  dict(lon=-70.068027, lat=-32.638269, z=4550.082, z_dem=4549.44),
    "4500_T":  dict(lon=-70.068478, lat=-32.639167, z=4543.393, z_dem=4543.55),
    "4600_I":  dict(lon=-70.057917, lat=-32.633012, z=4684.920, z_dem=4683.47),
    "4600_T":  dict(lon=-70.058175, lat=-32.633574, z=4672.242, z_dem=4671.55),
}

DZ_NID_C2 = STATIONS["NID"]["z"] - STATIONS["MUL_C2"]["z"]     # 1275 m

# ----------------------------------------------------------------------------
# Gradientes altitudinales constantes: mediana de los gradientes horarios
# (Nido - Mulas C2) / DZ_NID_C2 en GRAD_WINDOW (n = 8527 h).
# Se aplican (i) a todo el período C1 y (ii) en C2 cuando falta Nido.
# ----------------------------------------------------------------------------
GRAD_VARS = {            # variable: (columna en la hoja 'hour', límites)
    "T":  ("tair1_c", *BOUNDS["T"]),
    "RH": ("rh_per",  *BOUNDS["RH"]),
    "P":  ("ap_mbar", *BOUNDS["P"]),
    "L":  ("lwi_w",   *BOUNDS["L"]),
}
GAMMA = {
    "T":  -0.008583,     # degC m-1   (-8.58 degC km-1)
    "RH": +0.007302,     # %    m-1
    "P":  -0.071529,     # hPa  m-1
    "L":  -0.034431,     # W m-2 m-1  (onda larga)
}
GAMMA_UNITS = {"T": "degC m-1", "RH": "% m-1", "P": "hPa m-1", "L": "W m-2 m-1"}

# ----------------------------------------------------------------------------
# Presión en C1 (Ec. S1). Mulas C1 no midió presión: la presión media diaria
# a la cota de Mulas C2 se estima con la temperatura máxima diaria,
#     p_diaria [hPa] = P_REG_A0 + P_REG_A1 * Tmax_diaria [degC]
# ajustada con Mulas C2 en GRAD_WINDOW (ver fit_pressure_regression).
# El valor diario se repite en las 24 h del día.
# ----------------------------------------------------------------------------
P_REG_A1        = 0.4788                    # hPa degC-1
P_REG_A0        = 604.063                   # hPa
P_REG_MIN_HOURS = 20                        # horas válidas mínimas por día
P_REG_Z_REF     = STATIONS["MUL_C2"]["z"]   # la regresión predice a 4335 m

# ----------------------------------------------------------------------------
# Onda corta: corrección topográfica de la radiación medida en Mulas.
# No se aplica gradiente altitudinal.
# ----------------------------------------------------------------------------
UTC_OFFSET_H      = -3.0        # hora local de las series respecto de UTC
# Centro de la hora promediada respecto de la etiqueta horaria (min): ahí se
# evalúa la posición del sol.
SW_TIME_SHIFT_MIN = {"C1": 0.0, "C2": -13.0}
SW_MAX            = 1400.0      # W m-2, límite superior de plausibilidad
SW_I0             = 1368.0      # W m-2, constante solar
SW_TAU            = 0.75        # transmisividad de cielo claro
SW_P0             = 101325.0    # Pa
SW_MIN_SUN_ELEV   = 10.0        # grados; por debajo todo se trata como difusa
SW_CLOUD_A, SW_CLOUD_B = -1.25, 1.25    # nubosidad = A * (S/K) + B
SW_CLOUD_FULL     = 0.2         # S/K por debajo del cual nubosidad = 1
SW_DF_A, SW_DF_B  = 0.65, 0.15  # fracción difusa = A * nubosidad + B

# Pendiente y orientación (cuesta abajo, grados desde el norte) de cada sitio:
# plano ajustado al DEM Pléiades corregido en una ventana de SLOPE_WINDOW_M.
# albedo: albedo del terreno para el término reflejado.
SLOPE_WINDOW_M = 30
SITE_TOPO = {
    "4400_DC": dict(slope=4.36,  aspect=8.0,   albedo=0.2),
    "4500_DC": dict(slope=10.30, aspect=110.4, albedo=0.2),
    "4500_I":  dict(slope=9.71,  aspect=153.5, albedo=0.4),
    "4500_T":  dict(slope=13.32, aspect=82.2,  albedo=0.2),
    "4600_I":  dict(slope=12.21, aspect=187.8, albedo=0.4),
    "4600_T":  dict(slope=19.23, aspect=132.2, albedo=0.2),
}

# Horizonte para la sombra proyectada (DEM de 30 m, observador a la cota del DEM).
# dem_hs_rsun_clip.tif es un recorte exacto de DEM-AC-30m (SRTM 30 m, Andes
# Centrales) alrededor del glaciar.
HORIZON_DEM    = DATA_DIR / "dem_hs_rsun_clip.tif"
HORIZON_N_AZ   = 360       # azimuts (1 grado)
HORIZON_MAX_M  = 15000     # distancia máxima de búsqueda
HORIZON_STEP_M = 50        # paso a lo largo de cada azimut

# Homogeneización de la onda corta de Mulas C1 respecto de Mulas C2: cociente
# de las medianas del índice de claridad horario (S / S_cielo_claro) con el
# sol a más de SW_HOMOG_MIN_ELEV grados, donde el horizonte no influye.
SW_C1_FACTOR      = 1.078
SW_HOMOG_MIN_ELEV = 50.0
# Cielo claro de Lhomme et al. (2007):
#   S0 = I0 * d * cosZ * exp(-SW_LHOMME_K * p[kPa] / cosZ)
SW_LHOMME_K       = 0.0018

# ----------------------------------------------------------------------------
# Onda larga en C1 (Ec. S2). Mulas C1 no midió onda larga:
#   L = eps_cc * sigma * T^4 * (LW_A + LW_B * HR + LW_C * tau_n)
#   eps_cc = LW_EPS_K * (e / T)^LW_EPS_EXP      Brutsaert (1975), e en hPa, T en K
#   HR como fracción; tau_n = índice de claridad diario normalizado:
#   (suma diaria de S / suma diaria de S0, con sol >= SW_MIN_SUN_ELEV)
#   dividido por el percentil 95 de la estación y recortado a [0, 1].
# Coeficientes ajustados con Mulas C2 en GRAD_WINDOW, todas las horas.
# ----------------------------------------------------------------------------
LW_EPS_K         = 1.24
LW_EPS_EXP       = 1.0 / 7.0
LW_A             = 1.4905
LW_B             = 0.0916
LW_C             = -0.4343
LW_TAU_P95       = {"C1": 0.9747, "C2": 0.9936}    # percentil 95 de tau diaria
LW_TAU_MIN_HOURS = 4          # horas diurnas mínimas para la tau de un día

# ----------------------------------------------------------------------------
# Viento. Idéntico en los seis sitios (sin gradiente). Mulas C1 y Mulas C2 se
# llevan a un nivel intermedio común, U_MEDIAN_TARGET: el promedio de la
# mediana de C1 en U_C1_REF_PERIOD (dos años completos) y la mediana de C2 en
# GRAD_WINDOW. Cada estación se multiplica por U_MEDIAN_TARGET / su mediana.
# ----------------------------------------------------------------------------
U_MEDIAN_C1     = 5.539      # m s-1
U_MEDIAN_C2     = 2.965      # m s-1
U_MEDIAN_TARGET = 4.252      # m s-1, promedio de las dos medianas
U_C1_FACTOR     = 0.768
U_C2_FACTOR     = 1.434
U_C1_REF_PERIOD = ("2023-01-01 00:00", "2024-12-31 23:59")

# ----------------------------------------------------------------------------
# Precipitación y fase. Solo la lluvia (fase líquida) entra en los forzantes;
# es la misma en los seis sitios.
#   C2: disdrómetro OTT Parsivel (pp_mm) con fase por código de tiempo presente.
#   C1 y horas de C2 sin código reconocido: modelo logístico de Jennings et al.
#       (2018): P(nieve) = 1 / (1 + exp(ALPHA + BETA * T + GAMMA * HR)),
#       T en degC y HR en %, con T y HR de la estación.
# ----------------------------------------------------------------------------
PARSIVEL_SOLID  = (71, 72, 73, 87, 88, 89)
PARSIVEL_LIQUID = (51, 52, 53, 54, 55, 56, 57, 58, 61, 62, 63, 64, 65)
JENNINGS_ALPHA  = -10.04
JENNINGS_BETA   = 1.41
JENNINGS_GAMMA  = 0.09
JENNINGS_THR    = 0.50     # nieve si P(nieve) >= umbral

# ----------------------------------------------------------------------------
# Serie de nieve (snow_presence). Mapas de facies ANDESMAG muestreados en un
# buffer de 50 m alrededor de cada baliza. Clases: 0 hielo, 1 nieve,
# 3 detrito, 8 sombra. Criterio uniforme para los seis sitios:
#   nieve si  c1 >= SNOW_C1_MIN   o   c3 <= SNOW_DEBRIS_FRAC * C3_REF[sitio]
# C3_REF = mediana de la fracción de detrito en las escenas de
# SNOW_REF_MONTHS (situación sin nieve). Entre escenas se mantiene el último
# estado observado; varias escenas el mismo día: nieve si alguna lo indica.
# El umbral es inclusivo: perder justo la mitad del detrito (p. ej. 1 de 2
# píxeles) cuenta como nieve. Por eso C3_REF se guarda con su valor exacto.
# ----------------------------------------------------------------------------
# Mapas de facies ANDESMAG y buffer de 50 m de las balizas
FACIES_DIR       = DATA_DIR / "andesmag" / "facies_map"
SNOW_BUFFER_SHP  = DATA_DIR / "andesmag" / "shapes" / "BalizaSitesHS_Buffer50m.shp"
FACIES_CLASSES   = (0, 1, 3, 8)
SNOW_C1_MIN      = 10.0     # % del buffer clasificado como nieve (>= 1 de 9 píxeles; D9.5)
SNOW_DEBRIS_FRAC = 0.5      # fracción de C3_REF por debajo de la cual hay nieve
SNOW_REF_MONTHS  = (1, 2, 3)
C3_REF = {                  # % de detrito sin nieve (mediana ene-mar)
    "4400_DC": 100.0, "4500_DC": 100.0, "4500_I": 100 / 9,    # 1 de 9 píxeles
    "4500_T": 100.0,  "4600_I": 200 / 9,  "4600_T": 58.3333,  # 4600_I: 2 de 9
}

# ----------------------------------------------------------------------------
# Exportación: mismo formato que los CSV del primer envío (DEBruncode.py).
# d_m es el espesor de detrito de cada sitio (igual que SITES[...]['d'] en
# PYDEB_rev1/config.py; D15.1).
# ----------------------------------------------------------------------------
EXPORT_COLUMNS = ["date", "t_a_k", "rh_a_per", "u_ms", "sdown_wm2", "r_mm", "d_m",
                  "rh_sfc_per", "ldown_wm2", "p_a_pa", "snow_presence"]
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEBRIS_THICKNESS_M = {"4400_DC": 0.53, "4500_DC": 0.68, "4500_I": 0.0,
                      "4500_T": 0.09, "4600_I": 0.0, "4600_T": 0.06}


# ----------------------------------------------------------------------------
# Lectura de estaciones y verificación reproducible de las constantes
# ----------------------------------------------------------------------------
def load_aws(key):
    """Hoja 'hour' de una estación, indexada por tiempo y sin duplicados."""
    st = STATIONS[key]
    df = pd.read_excel(AWS_DIR / st["file"], sheet_name="hour")
    df["date_h"] = pd.to_datetime(df["date_h"], errors="coerce")
    df = df.dropna(subset=["date_h"]).set_index("date_h").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df.rename(columns=st["rename"])


def bounded(series, lo, hi):
    """Valores fuera de [lo, hi] pasan a NaN."""
    s = series.astype(float)
    return s.where((s >= lo) & (s <= hi))


def sample_dem_elevations(dem_path=DEM_PATH, half_window_m=DEM_WINDOW_M):
    """z_dem de cada estación y sitio: mediana del DEM en una ventana centrada."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    points = {**STATIONS, **SITES}
    out = {}
    with rasterio.open(dem_path) as ds:
        tr = Transformer.from_crs("EPSG:4326", ds.crs.to_wkt(), always_xy=True)
        h = int(round(half_window_m / ds.res[0]))
        for key, p in points.items():
            x, y = tr.transform(p["lon"], p["lat"])
            r, c = ds.index(x, y)
            a = ds.read(1, window=Window(c - h, r - h, 2 * h + 1, 2 * h + 1),
                        boundless=True, fill_value=np.nan).astype(float)
            a[(a == ds.nodata) | (a < 0)] = np.nan
            out[key] = float(np.nanmedian(a))
    return out


def compute_median_gradients(window=GRAD_WINDOW):
    """Mediana de los gradientes horarios Nido - Mulas C2 en la ventana fija."""
    nid, mul = load_aws("NID"), load_aws("MUL_C2")
    out = {}
    for var, (col, lo, hi) in GRAD_VARS.items():
        diff = (bounded(nid[col], lo, hi) - bounded(mul[col], lo, hi))
        diff = diff.loc[window[0]:window[1]].dropna()
        out[var] = (float((diff / DZ_NID_C2).median()), len(diff))
    return out


def fit_site_planes(window_m=SLOPE_WINDOW_M, dem_path=DEM_PATH):
    """Pendiente y orientación (cuesta abajo) de cada sitio por plano ajustado."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    out = {}
    with rasterio.open(dem_path) as ds:
        tr = Transformer.from_crs("EPSG:4326", ds.crs.to_wkt(), always_xy=True)
        n = int(round(window_m / ds.res[0] / 2))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        for key, p in SITES.items():
            x, y = tr.transform(p["lon"], p["lat"])
            r, c = ds.index(x, y)
            a = ds.read(1, window=Window(c - n, r - n, 2 * n + 1, 2 * n + 1)).astype(float)
            ok = (a != ds.nodata) & (a > 0)
            A = np.c_[np.ones(ok.sum()), xx[ok] * ds.res[0], -yy[ok] * ds.res[1]]
            _, dz_de, dz_dn = np.linalg.lstsq(A, a[ok], rcond=None)[0]
            out[key] = (float(np.degrees(np.arctan(np.hypot(dz_de, dz_dn)))),
                        float(np.degrees(np.arctan2(-dz_de, -dz_dn)) % 360))
    return out


def daily_valid(series, how, min_hours=P_REG_MIN_HOURS):
    """Agregado diario ('max' o 'mean') solo en días con horas válidas suficientes."""
    g = series.resample("D")
    return getattr(g, how)().where(g.count() >= min_hours)


def fit_pressure_regression(window=GRAD_WINDOW):
    """Ajuste de la Ec. S1 con Mulas C2: (a1, a0, r, RMSE diario, n días)."""
    mul = load_aws("MUL_C2")
    T = bounded(mul["tair1_c"], *BOUNDS["T"]).loc[window[0]:window[1]]
    P = bounded(mul["ap_mbar"], *BOUNDS["P"]).loc[window[0]:window[1]]
    d = pd.DataFrame({"tmax": daily_valid(T, "max"),
                      "p": daily_valid(P, "mean")}).dropna()
    a1, a0 = np.polyfit(d["tmax"], d["p"], 1)
    resid = a0 + a1 * d["tmax"] - d["p"]
    r = float(np.corrcoef(d["tmax"], d["p"])[0, 1])
    return float(a1), float(a0), r, float(np.sqrt((resid ** 2).mean())), len(d)


def build_parameters_table():
    """Todas las constantes de la celda 0 como tabla (para el CSV)."""
    rows = []

    def add(parameter, value, units, applies_to, description, source):
        rows.append(dict(parameter=parameter, value=value, units=units,
                         applies_to=applies_to, description=description,
                         source=source))

    add("dem_verification", DEM_NAME, "-", "all",
        "DEM used only to verify the field elevations (z_dem)", DEM_PATH.name)
    add("dem_window_half_width", DEM_WINDOW_M, "m", "all",
        "z_dem = median of the DEM in a +-5 m window", "this script")
    for key, st in STATIONS.items():
        add(f"z_{key}", st["z"], "m", key, f"Elevation of {st['name']}",
            f"metadata sheet, {st['file']}")
        add(f"z_dem_{key}", st["z_dem"], "m", key,
            "GNSS-corrected DEM at the metadata coordinates (verification only)",
            DEM_NAME)
        add(f"lon_{key}", st["lon"], "deg", key, "Longitude", st["file"])
        add(f"lat_{key}", st["lat"], "deg", key, "Latitude", st["file"])
    for key, s in SITES.items():
        add(f"z_{key}", s["z"], "m", key, "Site elevation",
            "GNSS survey, Feb 2024")
        add(f"z_dem_{key}", s["z_dem"], "m", key,
            "GNSS-corrected DEM at the site (verification only)", DEM_NAME)
        add(f"lon_{key}", s["lon"], "deg", key, "Longitude",
            "GNSS survey, Feb 2024")
        add(f"lat_{key}", s["lat"], "deg", key, "Latitude",
            "GNSS survey, Feb 2024")
        add(f"dz_{key}_minus_MUL_C1", round(s["z"] - STATIONS["MUL_C1"]["z"], 3),
            "m", key, "Elevation difference site - Mulas C1", "field elevations")
        add(f"dz_{key}_minus_MUL_C2", round(s["z"] - STATIONS["MUL_C2"]["z"], 3),
            "m", key, "Elevation difference site - Mulas C2", "field elevations")
    add("dz_NID_minus_MUL_C2", round(DZ_NID_C2, 2), "m", "C2",
        "Elevation difference Nido - Mulas C2", "metadata sheets")
    add("period_start", T_START, "-", "all", "First timestep of the forcings", "-")
    add("period_end", T_END, "-", "all", "Last timestep of the forcings", "-")
    add("C1_end", C1_END, "-", "C1", "Last record of Mulas C1 (hotel)",
        STATIONS["MUL_C1"]["file"])
    add("C2_start", C2_START, "-", "C2", "First record of Mulas C2",
        STATIONS["MUL_C2"]["file"])
    add("gradient_window_start", GRAD_WINDOW[0], "-", "C1; C2 without Nido",
        "Start of the window for the median gradients", "-")
    add("gradient_window_end", GRAD_WINDOW[1], "-", "C1; C2 without Nido",
        "End of the window for the median gradients", "-")
    for var, g in GAMMA.items():
        add(f"gamma_{var}", g, GAMMA_UNITS[var], "C1; C2 without Nido",
            "Median of hourly (Nido - Mulas C2) / dz gradients in the window",
            "2.05 NID.xlsx, 2.08 MUL.xlsx")
    for var, (lo, hi) in BOUNDS.items():
        add(f"bound_min_{var}", lo, "degC | % | hPa | W m-2 | m s-1 | mm h-1", "all",
            "Lower plausibility bound", "first-submission forcing script")
        add(f"bound_max_{var}", hi, "degC | % | hPa | W m-2 | m s-1 | mm h-1", "all",
            "Upper plausibility bound", "first-submission forcing script")
    add("p_reg_a1", P_REG_A1, "hPa degC-1", "C1",
        "Eq. S1 slope: daily mean pressure vs daily maximum air temperature",
        "fit on Mulas C2 in the gradient window")
    add("p_reg_a0", P_REG_A0, "hPa", "C1", "Eq. S1 intercept",
        "fit on Mulas C2 in the gradient window")
    add("p_reg_min_hours", P_REG_MIN_HOURS, "h", "C1",
        "Minimum valid hours for a day to enter the fit or be estimated",
        "this script")
    add("p_reg_z_ref", P_REG_Z_REF, "m", "C1",
        "Elevation at which Eq. S1 predicts pressure (Mulas C2)",
        "metadata sheet")
    add("utc_offset", UTC_OFFSET_H, "h", "all", "Local time of the series minus UTC",
        "station records")
    for per, v in SW_TIME_SHIFT_MIN.items():
        add(f"sw_time_shift_{per}", v, "min", per,
            "Centre of the averaged hour relative to the hourly label; solar "
            "position is evaluated there", "raw logger timestamps (HH:17) and "
            "daily centroid of measured shortwave")
    add("sw_max", SW_MAX, "W m-2", "all", "Upper plausibility bound, shortwave",
        "first-submission forcing script")
    add("sw_solar_constant", SW_I0, "W m-2", "all", "Solar constant",
        "Reid and Brock (2010) MATLAB code")
    add("sw_clear_sky_transmissivity", SW_TAU, "-", "all",
        "Clear-sky transmissivity: K = I0 * tau^(p/p0) * sin(h)", "Reid and Brock (2010) MATLAB code")
    add("sw_p0", SW_P0, "Pa", "all", "Reference sea-level pressure", "-")
    add("sw_min_sun_elevation", SW_MIN_SUN_ELEV, "deg", "all",
        "Below this solar elevation all measured shortwave is treated as diffuse",
        "Reid and Brock (2010) MATLAB code (modified: no energy is discarded)")
    add("sw_cloud_a", SW_CLOUD_A, "-", "all", "cloud = a * (S/K) + b", "Reid and Brock (2010) MATLAB code")
    add("sw_cloud_b", SW_CLOUD_B, "-", "all", "cloud = a * (S/K) + b", "Reid and Brock (2010) MATLAB code")
    add("sw_cloud_full_ratio", SW_CLOUD_FULL, "-", "all",
        "S/K below which cloud = 1", "Reid and Brock (2010) MATLAB code")
    add("sw_diffuse_a", SW_DF_A, "-", "all", "diffuse fraction = a * cloud + b",
        "Reid and Brock (2010) MATLAB code")
    add("sw_diffuse_b", SW_DF_B, "-", "all", "diffuse fraction = a * cloud + b",
        "Reid and Brock (2010) MATLAB code")
    add("slope_window", SLOPE_WINDOW_M, "m", "all",
        "Side of the window for the plane fit that gives slope and aspect",
        DEM_NAME)
    for key, t in SITE_TOPO.items():
        add(f"slope_{key}", t["slope"], "deg", key, "Surface slope", DEM_NAME)
        add(f"aspect_{key}", t["aspect"], "deg from N", key,
            "Downslope direction", DEM_NAME)
        add(f"terrain_albedo_{key}", t["albedo"], "-", key,
            "Albedo for the terrain-reflected term", "first-submission forcing script")
    add("horizon_dem", HORIZON_DEM.name, "-", "all",
        "30 m DEM for cast shadows; observer at the DEM elevation", "-")
    add("horizon_azimuths", HORIZON_N_AZ, "-", "all", "Azimuth directions", "-")
    add("horizon_max_distance", HORIZON_MAX_M, "m", "all", "Search distance", "-")
    add("horizon_step", HORIZON_STEP_M, "m", "all", "Step along each azimuth", "-")
    add("sw_c1_factor", SW_C1_FACTOR, "-", "C1",
        "Multiplier that homogenises Mulas C1 shortwave to Mulas C2: ratio of "
        "median hourly clearness index with the sun above 50 deg",
        "2.08 MUL.xlsx, 2.08 MUL hot.xlsx")
    add("sw_homog_min_sun_elevation", SW_HOMOG_MIN_ELEV, "deg", "C1",
        "Minimum solar elevation for the homogenisation ratio", "this script")
    add("sw_lhomme_k", SW_LHOMME_K, "kPa-1", "all",
        "Clear-sky shortwave S0 = I0 d cosZ exp(-k p / cosZ), for the "
        "clearness index", "Lhomme et al. (2007)")
    add("lw_eps_k", LW_EPS_K, "-", "C1",
        "Clear-sky emissivity eps = k (e/T)^m, e in hPa, T in K", "Brutsaert (1975)")
    add("lw_eps_exp", round(LW_EPS_EXP, 6), "-", "C1",
        "Exponent m of the clear-sky emissivity (1/7)", "Brutsaert (1975)")
    add("lw_A", LW_A, "-", "C1", "Eq. S2: L = eps sigma T^4 (A + B RH + C tau_n)",
        "fit on Mulas C2 in the gradient window, all hours")
    add("lw_B", LW_B, "-", "C1", "Eq. S2 coefficient of RH (fraction)",
        "fit on Mulas C2 in the gradient window, all hours")
    add("lw_C", LW_C, "-", "C1",
        "Eq. S2 coefficient of the normalised daily clearness index",
        "fit on Mulas C2 in the gradient window, all hours")
    for per, v in LW_TAU_P95.items():
        add(f"lw_tau_p95_{per}", v, "-", per,
            "95th percentile of the daily clearness index; normalises tau",
            "station shortwave record")
    add("lw_tau_min_hours", LW_TAU_MIN_HOURS, "h", "all",
        "Minimum daytime hours (sun >= 10 deg) for a daily clearness index",
        "this script")
    add("u_median_C1", U_MEDIAN_C1, "m s-1", "C1",
        "Median wind speed of Mulas C1 in its reference period", "2.08 MUL hot.xlsx")
    add("u_median_C2", U_MEDIAN_C2, "m s-1", "C2",
        "Median wind speed of Mulas C2 in the gradient window", "2.08 MUL.xlsx")
    add("u_median_target", U_MEDIAN_TARGET, "m s-1", "all",
        "Common intermediate level: mean of the two station medians", "this script")
    add("u_c1_factor", U_C1_FACTOR, "-", "C1",
        "Multiplier for Mulas C1 wind speed: target / median C1", "this script")
    add("u_c2_factor", U_C2_FACTOR, "-", "C2",
        "Multiplier for Mulas C2 wind speed: target / median C2", "this script")
    add("u_c1_ref_period", " / ".join(U_C1_REF_PERIOD), "-", "C1",
        "Two complete years of Mulas C1 used for its median", "-")
    add("parsivel_solid_codes", " ".join(map(str, PARSIVEL_SOLID)), "-", "C2",
        "Present-weather codes classified as solid precipitation", "OTT Parsivel")
    add("parsivel_liquid_codes", " ".join(map(str, PARSIVEL_LIQUID)), "-", "C2",
        "Present-weather codes classified as liquid precipitation", "OTT Parsivel")
    add("jennings_alpha", JENNINGS_ALPHA, "-", "C1; C2 without code",
        "P(snow) = 1 / (1 + exp(alpha + beta T + gamma RH))", "Jennings et al. (2018)")
    add("jennings_beta", JENNINGS_BETA, "degC-1", "C1; C2 without code",
        "Air temperature coefficient", "Jennings et al. (2018)")
    add("jennings_gamma", JENNINGS_GAMMA, "%-1", "C1; C2 without code",
        "Relative humidity coefficient", "Jennings et al. (2018)")
    add("jennings_threshold", JENNINGS_THR, "-", "C1; C2 without code",
        "Snow if P(snow) >= threshold", "first-submission forcing script")
    add("facies_dir", FACIES_DIR.name, "-", "all",
        "ANDESMAG facies maps (classes 0 ice, 1 snow, 3 debris, 8 shadow)",
        FACIES_DIR.relative_to(ROOT).as_posix())
    add("snow_buffer", SNOW_BUFFER_SHP.name, "-", "all",
        "50 m buffer around each stake used to sample the facies maps",
        SNOW_BUFFER_SHP.relative_to(ROOT).as_posix())
    add("snow_c1_min", SNOW_C1_MIN, "%", "all",
        "Snow if at least this share of the buffer is classified as snow",
        "this script")
    add("snow_debris_frac", SNOW_DEBRIS_FRAC, "-", "all",
        "Snow if the debris share drops to this fraction of its snow-free value",
        "this script; tested against HOBO at 4400-DC and 4500-DC")
    add("snow_ref_months", " ".join(map(str, SNOW_REF_MONTHS)), "-", "all",
        "Months whose scenes define the snow-free debris share", "this script")
    for key, v in C3_REF.items():
        add(f"c3_ref_{key}", v, "%", key,
            "Snow-free debris share of the buffer (median of reference months)",
            "ANDESMAG facies maps")
    for key, v in DEBRIS_THICKNESS_M.items():
        add(f"d_m_{key}", v, "m", key, "Debris thickness written in column d_m",
            "field measurement (D15.1); same as PYDEB_rev1/config.py")
    add("max_gap_filled", MAX_GAP_H, "h", "all except r_mm",
        "Linear interpolation only for complete gaps up to this length; "
        "edges of longer gaps are not touched", "this script")
    add("no_fill_columns", "; ".join(NO_FILL_COLS), "-", "all",
        "Columns never interpolated", "this script")
    for i, (a, b) in enumerate(EXCLUDE_PERIODS, 1):
        add(f"excluded_period_{i}", f"{a} / {b}", "-", "all",
            "Station relocation day set to NaN in every variable",
            "first-submission forcing script")
    add("sigma", SIGMA, "W m-2 K-4", "all", "Stefan-Boltzmann constant", "-")
    add("g", G, "m s-2", "all", "Gravity", "-")
    add("R_d", R_D, "J kg-1 K-1", "all", "Gas constant of dry air", "-")
    return pd.DataFrame(rows)


if VERIFY_CONSTANTS and not DEM_PATH.exists():
    print(f"  {DEM_PATH.name} no está (no se distribuye): se saltean las "
          "verificaciones de z_dem y de la pendiente y orientación.")
if VERIFY_CONSTANTS and DEM_PATH.exists():
    z_dem = sample_dem_elevations()
    for key, p in {**STATIONS, **SITES}.items():
        assert abs(z_dem[key] - p["z_dem"]) < 0.01, (key, z_dem[key], p["z_dem"])
if VERIFY_CONSTANTS:
    grads = compute_median_gradients()
    for var, (g, n) in grads.items():
        assert abs(g - GAMMA[var]) < 1e-6, (var, g, GAMMA[var])
        print(f"  gamma_{var:2s} = {g:+.6f} {GAMMA_UNITS[var]}  (n = {n})")
    a1, a0, r, rmse, n = fit_pressure_regression()
    print(f"  Ec. S1: a1 = {a1:.4f} hPa/degC, a0 = {a0:.3f} hPa, r = {r:.3f}, "
          f"R2 = {r * r:.3f}, RMSE = {rmse:.2f} hPa (n = {n} días)")
    assert abs(a1 - P_REG_A1) < 5e-5 and abs(a0 - P_REG_A0) < 5e-4, (a1, a0)
    if DEM_PATH.exists():
        for key, (slope, aspect) in fit_site_planes().items():
            assert abs(slope - SITE_TOPO[key]["slope"]) < 0.01, (key, slope)
            assert abs(aspect - SITE_TOPO[key]["aspect"]) < 0.1, (key, aspect)
    print("Constantes verificadas contra las series AWS"
          + (" y el DEM." if DEM_PATH.exists() else "."))

OUT_DIR.mkdir(parents=True, exist_ok=True)
params_df = build_parameters_table()
params_df.to_csv(PARAMS_CSV, index=False)
print(f"Celda 0 lista: {len(params_df)} parámetros -> {PARAMS_CSV.name}")


# %% 1. FUNCIONES COMUNES
FULL_INDEX = pd.date_range(T_START, T_END, freq=FREQ)
PERIODS    = {"C1": (T_START, C1_END), "C2": (C2_START, T_END)}


def on_full_index(series):
    """Serie sobre el índice horario completo de los forzantes."""
    return series.reindex(FULL_INDEX)


def apply_exclusions(obj):
    """Pone en NaN los períodos de EXCLUDE_PERIODS (Series o DataFrame)."""
    out = obj.copy()
    for start, end in EXCLUDE_PERIODS:
        out.loc[start:end] = np.nan
    return out


def fill_short_gaps(series, max_gap=MAX_GAP_H):
    """
    Interpolación lineal SOLO de vacíos completos de hasta max_gap horas.

    Un vacío se rellena si toda su extensión es <= max_gap y tiene dato
    válido a ambos lados. Los vacíos más largos quedan intactos, incluidos
    sus bordes, y no se extrapola al inicio ni al final de la serie.
    La serie debe estar sobre un índice horario regular.
    """
    isna = series.isna()
    if not isna.any() or isna.all():
        return series.copy()
    run_id  = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    inside  = ((series.index > series.first_valid_index())
               & (series.index < series.last_valid_index()))
    fillable = isna & (run_len <= max_gap) & inside
    out = series.copy()
    out[fillable] = series.interpolate(method="time", limit_area="inside")[fillable]
    return out


def list_gaps(series, name=None):
    """Tabla de vacíos (inicio, fin, horas) de una serie horaria."""
    isna = series.isna()
    run_id = (isna != isna.shift()).cumsum()
    t = series.index.to_series()[isna]
    gaps = t.groupby(run_id[isna]).agg(start="first", end="last", hours="size")
    gaps = gaps.reset_index(drop=True)
    if name is not None:
        gaps.insert(0, "variable", name)
    return gaps


def extrapolate(base, gamma, dz):
    """Valor en el sitio: base + gamma * dz (gamma constante o serie horaria)."""
    return base + gamma * dz


def two_period_extrapolation(var, c1, c2, nid, z_c1=None):
    """
    Lleva una variable de las estaciones a los seis sitios.

      C2 con Nido   : gradiente horario (Nido - Mulas C2) / dz    -> "C2_inst"
      C2 sin Nido   : gradiente mediano GAMMA[var] desde Mulas C2 -> "C2_const"
      C1            : gradiente mediano GAMMA[var] desde Mulas C1 -> "C1_const"
      sin estación  : NaN                                         -> "none"

    z_c1 es la cota a la que corresponde la serie c1 (por defecto, Mulas C1).
    Devuelve (DataFrame con una columna por sitio, Serie con la fuente).
    """
    z_c1 = STATIONS["MUL_C1"]["z"] if z_c1 is None else z_c1
    c1, c2, nid = (on_full_index(s) for s in (c1, c2, nid))
    gamma = ((nid - c2) / DZ_NID_C2).fillna(GAMMA[var])
    source = pd.Series("none", index=FULL_INDEX)
    source[c1.notna()] = "C1_const"
    source[c2.notna()] = "C2_const"
    source[c2.notna() & nid.notna()] = "C2_inst"
    sites = {}
    for key, s in SITES.items():
        v2 = extrapolate(c2, gamma, s["z"] - STATIONS["MUL_C2"]["z"])
        v1 = extrapolate(c1, GAMMA[var], s["z"] - z_c1)
        sites[key] = v2.fillna(v1)
    return pd.DataFrame(sites), source


def station_series(key, col, var):
    """
    Serie horaria de una estación lista para extrapolar: límites de
    plausibilidad, índice completo, días excluidos y relleno de vacíos cortos.
    """
    s = bounded(AWS[key][col], *BOUNDS[var])
    return fill_short_gaps(apply_exclusions(on_full_index(s)))


AWS = {key: load_aws(key) for key in STATIONS}      # hojas 'hour' crudas
print("Celda 1 lista: funciones comunes definidas y estaciones cargadas.")


# %% 2. TEMPERATURA DEL AIRE
# Sensor tair1_c en las tres estaciones. C2: gradiente horario Nido - Mulas;
# C1 y C2 sin Nido: gradiente mediano GAMMA["T"]. Salida en K (t_a_k).
T_C1  = station_series("MUL_C1", "tair1_c", "T")
T_C2  = station_series("MUL_C2", "tair1_c", "T")
T_NID = station_series("NID",    "tair1_c", "T")

T_site_C, T_source = two_period_extrapolation("T", T_C1, T_C2, T_NID)
t_a_k = T_site_C + T0_K

print("\nTemperatura (K): media por sitio")
print(t_a_k.mean().to_string(float_format="%.3f"))
print("Fuente por hora:", T_source.value_counts().to_dict())


# %% 3. HUMEDAD RELATIVA
# Columna rh_per en las tres estaciones. Mismo esquema que la temperatura,
# con GAMMA["RH"]; el resultado se recorta a [0, 100] %.
RH_C1  = station_series("MUL_C1", "rh_per", "RH")
RH_C2  = station_series("MUL_C2", "rh_per", "RH")
RH_NID = station_series("NID",    "rh_per", "RH")

RH_site_raw, RH_source = two_period_extrapolation("RH", RH_C1, RH_C2, RH_NID)
rh_a_per = RH_site_raw.clip(*BOUNDS["RH"])

print("\nHumedad relativa (%): media por sitio")
print(rh_a_per.mean().to_string(float_format="%.3f"))
print("Fuente por hora:", RH_source.value_counts().to_dict())


# %% 4. PRESIÓN ATMOSFÉRICA
# C2: gradiente horario Nido - Mulas C2 (GAMMA["P"] si falta Nido).
# C1: Ec. S1 con la Tmax diaria de Mulas C1 -> presión diaria a P_REG_Z_REF,
#     repetida en las 24 h del día, y GAMMA["P"] hasta cada sitio.
# Salida en Pa (p_a_pa).
P_C2  = station_series("MUL_C2", "ap_mbar", "P")
P_NID = station_series("NID",    "ap_mbar", "P")

p_c1_daily = P_REG_A0 + P_REG_A1 * daily_valid(T_C1, "max")
P_C1_est = pd.Series(p_c1_daily.reindex(FULL_INDEX.floor("D")).to_numpy(),
                     index=FULL_INDEX)
P_C1_est = apply_exclusions(P_C1_est)

P_site_hpa, P_source = two_period_extrapolation("P", P_C1_est, P_C2, P_NID,
                                                z_c1=P_REG_Z_REF)
p_a_pa = P_site_hpa.apply(lambda s: bounded(s, *BOUNDS["P"])) * 100.0

print("\nPresión (Pa): media por sitio")
print(p_a_pa.mean().to_string(float_format="%.1f"))
print("Fuente por hora:", P_source.value_counts().to_dict())


# %% 5. ONDA CORTA
# Radiación medida en Mulas (C2; C1 antes del traslado) llevada a cada sitio:
#   directa : proyectada sobre la pendiente/orientación del sitio y anulada
#             cuando el horizonte tapa el sol (sombra proyectada)
#   difusa  : fracción difusa por índice de nubosidad, por cos2(pendiente/2)
#   reflejo : albedo del terreno * S * sin2(pendiente/2)
# Sin gradiente altitudinal. Basado en el código MATLAB de Reid y Brock (2010).
def solar_position(times, lat, lon, utc_offset=UTC_OFFSET_H):
    """Altura y azimut solar (grados) con las ecuaciones de NOAA."""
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


def horizon_profiles():
    """Ángulo de horizonte por azimut para cada sitio (DataFrame, grados)."""
    import rasterio
    from pyproj import Transformer

    az = np.arange(HORIZON_N_AZ) * 360.0 / HORIZON_N_AZ
    dist = np.arange(1, HORIZON_MAX_M // HORIZON_STEP_M + 1) * HORIZON_STEP_M
    out = {}
    with rasterio.open(HORIZON_DEM) as ds:
        dem, t = ds.read(1).astype(float), ds.transform
        tr = Transformer.from_crs("EPSG:4326", ds.crs.to_wkt(), always_xy=True)
        for key, p in SITES.items():
            x0, y0 = tr.transform(p["lon"], p["lat"])
            r0, c0 = ds.index(x0, y0)
            z0 = dem[r0, c0]                       # observador a la cota del DEM
            h = np.zeros(len(az))
            for i, a in enumerate(np.radians(az)):
                c = np.round((x0 + dist * np.sin(a) - t.c) / t.a).astype(int)
                r = np.round((y0 + dist * np.cos(a) - t.f) / t.e).astype(int)
                ins = (r >= 0) & (r < dem.shape[0]) & (c >= 0) & (c < dem.shape[1])
                if not ins.all():
                    ins[np.argmin(ins):] = False
                if ins.any():
                    ang = np.degrees(np.arctan2(dem[r[ins], c[ins]] - z0, dist[ins]))
                    h[i] = max(0.0, np.nanmax(ang))
            out[key] = h
    return pd.DataFrame(out, index=pd.Index(az, name="azimuth_deg"))


def sw_station(key):
    """Onda corta de una estación: >= 0, <= SW_MAX, exclusiones y vacíos cortos."""
    s = AWS[key]["swi_w"].astype(float).clip(lower=0)
    return fill_short_gaps(apply_exclusions(on_full_index(s.where(s <= SW_MAX))))


def sw_to_site(S, h, az, p_pa, slope, aspect, albedo, hz_az, hz_el):
    """Onda corta sobre la superficie del sitio a partir de la medida S."""
    low = h < SW_MIN_SUN_ELEV
    hr = np.radians(np.where(low, 0.0, h))
    sin_h, cos_h = np.sin(hr), np.cos(hr)
    K = SW_I0 * SW_TAU ** (p_pa / SW_P0) * sin_h
    K = np.where((K > 0) & (K < S), S, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(K > 0, S / K, 0.0)
        s_norm = np.where(sin_h > 0, S / sin_h, 0.0)
    cloud = np.where(ratio >= 1, 0.0,
                     np.where(ratio < SW_CLOUD_FULL, 1.0, SW_CLOUD_A * ratio + SW_CLOUD_B))
    d_f = np.where(low, 1.0, SW_DF_A * cloud + SW_DF_B)
    shaded = h < np.interp(az, hz_az, hz_el, period=360)
    sl = np.radians(slope)
    cos_inc = sin_h * np.cos(sl) + cos_h * np.sin(sl) * np.cos(np.radians(az - aspect))
    direct = np.where(low | shaded, 0.0, np.clip((1 - d_f) * s_norm * cos_inc, 0, None))
    diffuse = d_f * S * np.cos(sl / 2) ** 2 + albedo * S * np.sin(sl / 2) ** 2
    return direct + diffuse


def clear_sky_sw(times, lat, lon, p_hpa):
    """Onda corta de cielo claro S0 (Lhomme et al., 2007) y altura solar."""
    h, _ = solar_position(times, lat, lon)
    cosz = np.clip(np.sin(np.radians(h)), 0, None)
    dm = 1 + 0.033 * np.cos(2 * np.pi * times.dayofyear.to_numpy() / 365)
    safe = np.where(cosz > 0, cosz, 1.0)
    s0 = np.where(cosz > 0,
                  SW_I0 * dm * cosz * np.exp(-SW_LHOMME_K * (p_hpa / 10.0) / safe), 0.0)
    return s0, h


def station_clear_sky(key, p_hpa):
    """S0 y altura solar en una estación, como Series sobre FULL_INDEX."""
    st = STATIONS[key]
    p = p_hpa.fillna(p_hpa.mean()).to_numpy()
    s0, h = clear_sky_sw(SW_TIMES, st["lat"], st["lon"], p)
    return pd.Series(s0, index=FULL_INDEX), pd.Series(h, index=FULL_INDEX)


def fit_sw_homogenisation():
    """Cociente C2/C1 de la mediana de S/S0 con sol alto (factor para C1)."""
    med = {}
    for key, s, (a, b) in [("MUL_C1", S_C1_raw, PERIODS["C1"]),
                           ("MUL_C2", S_C2_st, GRAD_WINDOW)]:
        k = (H_ST[key] >= SW_HOMOG_MIN_ELEV) & s.notna()
        med[key] = float((s / S0_ST[key])[k].loc[a:b].median())
    return med["MUL_C2"] / med["MUL_C1"], med


_shift = np.where(FULL_INDEX >= pd.Timestamp(C2_START),
                  SW_TIME_SHIFT_MIN["C2"], SW_TIME_SHIFT_MIN["C1"])
SW_TIMES = FULL_INDEX + pd.to_timedelta(_shift, unit="min")

S_C2_st  = sw_station("MUL_C2")
S_C1_raw = sw_station("MUL_C1")
S0_ST, H_ST = {}, {}
for _key, _p in [("MUL_C1", P_C1_est), ("MUL_C2", P_C2)]:
    S0_ST[_key], H_ST[_key] = station_clear_sky(_key, _p)
if VERIFY_CONSTANTS:
    _f, _med = fit_sw_homogenisation()
    print(f"  Onda corta C1: factor = {_f:.4f} (medianas S/S0 con sol alto: {_med})")
    assert abs(_f - SW_C1_FACTOR) < 0.002, _f
S_C1_st   = S_C1_raw * SW_C1_FACTOR          # C1 homogeneizada a C2
S_station = S_C2_st.combine_first(S_C1_st)
HORIZONS = horizon_profiles()
HORIZONS.to_csv(OUT_DIR / "horizons.csv", float_format="%.2f")

sdown_wm2 = {}
for _site, _t in SITE_TOPO.items():
    _h, _az = solar_position(SW_TIMES, SITES[_site]["lat"], SITES[_site]["lon"])
    _p = p_a_pa[_site].fillna(p_a_pa[_site].mean()).to_numpy()
    sdown_wm2[_site] = sw_to_site(S_station.to_numpy(), _h, _az, _p, _t["slope"],
                                  _t["aspect"], _t["albedo"],
                                  HORIZONS.index.to_numpy(), HORIZONS[_site].to_numpy())
sdown_wm2 = pd.DataFrame(sdown_wm2, index=FULL_INDEX)

print("\nOnda corta (W m-2): media por sitio")
print(sdown_wm2.mean().to_string(float_format="%.1f"))


# %% 6. ONDA LARGA
# C2: onda larga medida en Mulas C2 con gradiente horario Nido - Mulas C2
#     (GAMMA["L"] si falta Nido).
# C1: Ec. S2 con T, HR y onda corta de Mulas C1, y GAMMA["L"] hasta cada sitio.
def vapour_pressure_hpa(t_c, rh_pct):
    """Presión de vapor (hPa) a partir de T (degC) y HR (%)."""
    return rh_pct / 100.0 * 6.108 * np.exp(17.27 * t_c / (237.3 + t_c))


def clear_sky_emissivity(t_c, rh_pct):
    """Emisividad de cielo claro de Brutsaert (1975), e en hPa y T en K."""
    return LW_EPS_K * (vapour_pressure_hpa(t_c, rh_pct) / (t_c + T0_K)) ** LW_EPS_EXP


def daily_clearness(key, s):
    """
    Índice de claridad diario sin normalizar: suma diaria de S / suma diaria
    de S0 con el sol a SW_MIN_SUN_ELEV grados o más. Vale para las 24 h del día.
    """
    ok = (H_ST[key] >= SW_MIN_SUN_ELEV) & s.notna()
    day = FULL_INDEX.floor("D")
    num = s.where(ok).groupby(day).sum(min_count=LW_TAU_MIN_HOURS)
    den = S0_ST[key].where(ok).groupby(day).sum(min_count=LW_TAU_MIN_HOURS)
    return pd.Series((num / den).reindex(day).to_numpy(), index=FULL_INDEX)


def longwave_model(t_c, rh_pct, tau_n, coef=None):
    """Ec. S2: L = eps_cc * sigma * T^4 * (A + B * HR + C * tau_n)."""
    a, b, c = (LW_A, LW_B, LW_C) if coef is None else coef
    return (clear_sky_emissivity(t_c, rh_pct) * SIGMA * (t_c + T0_K) ** 4
            * (a + b * rh_pct / 100.0 + c * tau_n))


def skill(mod, obs):
    """r, R2, sesgo y RMSE de mod frente a obs (horas con ambos datos)."""
    k = mod.notna() & obs.notna()
    m, o = mod[k], obs[k]
    e = m - o
    return dict(n=int(k.sum()), r=float(np.corrcoef(m, o)[0, 1]),
                R2=float(1 - (e ** 2).sum() / ((o - o.mean()) ** 2).sum()),
                bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())))


TAU_C1 = daily_clearness("MUL_C1", S_C1_st)
TAU_C2 = daily_clearness("MUL_C2", S_C2_st)
L_C2_raw = on_full_index(bounded(AWS["MUL_C2"]["lwi_w"], *BOUNDS["L"]))   # sin relleno
_win = slice(*GRAD_WINDOW)

if VERIFY_CONSTANTS:
    from scipy.optimize import least_squares
    _p95 = {"C1": float(TAU_C1.loc[slice(*PERIODS["C1"])].quantile(0.95)),
            "C2": float(TAU_C2.loc[_win].quantile(0.95))}
    _tn = (TAU_C2 / _p95["C2"]).clip(0, 1)
    _k = (L_C2_raw.notna() & T_C2.notna() & RH_C2.notna() & _tn.notna()).to_numpy()
    _k &= (FULL_INDEX >= GRAD_WINDOW[0]) & (FULL_INDEX <= GRAD_WINDOW[1])
    _fit = least_squares(
        lambda q: (longwave_model(T_C2[_k], RH_C2[_k], _tn[_k], q) - L_C2_raw[_k]).to_numpy(),
        (1.0, 0.1, -0.1)).x
    print(f"  Ec. S2: A = {_fit[0]:.4f}, B = {_fit[1]:.4f}, C = {_fit[2]:.4f} "
          f"(n = {int(_k.sum())}); p95 tau: C1 = {_p95['C1']:.4f}, C2 = {_p95['C2']:.4f}")
    assert all(abs(_p95[k] - LW_TAU_P95[k]) < 5e-4 for k in _p95), _p95
    assert np.allclose(_fit, (LW_A, LW_B, LW_C), atol=5e-4), _fit

TAUN_C1 = (TAU_C1 / LW_TAU_P95["C1"]).clip(0, 1)
TAUN_C2 = (TAU_C2 / LW_TAU_P95["C2"]).clip(0, 1)
L_C1_mod = apply_exclusions(longwave_model(T_C1, RH_C1, TAUN_C1))
L_C2_mod = longwave_model(T_C2, RH_C2, TAUN_C2)

# Desempeño de la Ec. S2 frente a la onda larga medida en Mulas C2
_h2 = H_ST["MUL_C2"]
LW_SKILL = pd.DataFrame({
    "todas": skill(L_C2_mod.loc[_win], L_C2_raw.loc[_win]),
    "dia":   skill(L_C2_mod.where(_h2 >= SW_MIN_SUN_ELEV).loc[_win], L_C2_raw.loc[_win]),
    "noche": skill(L_C2_mod.where(_h2 < 0).loc[_win], L_C2_raw.loc[_win]),
}).T
print("\nEc. S2 frente a la onda larga medida en Mulas C2 (W m-2)")
print(LW_SKILL.to_string(float_format="%.3f"))

L_C2  = station_series("MUL_C2", "lwi_w", "L")
L_NID = station_series("NID",    "lwi_w", "L")
L_site, L_source = two_period_extrapolation("L", L_C1_mod, L_C2, L_NID)
ldown_wm2 = L_site.apply(lambda s: bounded(s, *BOUNDS["L"]))

print("\nOnda larga (W m-2): media por sitio")
print(ldown_wm2.mean().to_string(float_format="%.1f"))
print("Fuente por hora:", L_source.value_counts().to_dict())


# %% 7. VIENTO
# Viento medio horario de Mulas (C2: ws_mea_ms; C1: ws_ms), igual en los seis
# sitios. Las dos estaciones se llevan a un nivel intermedio común (promedio
# de sus medianas): C1 por U_C1_FACTOR y C2 por U_C2_FACTOR.
def fit_wind_factors():
    """Medianas de C1 y C2, nivel intermedio y factor de cada estación."""
    u1 = bounded(AWS["MUL_C1"]["ws_mea_ms"], *BOUNDS["U"])
    u2 = bounded(AWS["MUL_C2"]["ws_mea_ms"], *BOUNDS["U"])
    m1 = float(u1.loc[U_C1_REF_PERIOD[0]:U_C1_REF_PERIOD[1]].median())
    m2 = float(u2.loc[GRAD_WINDOW[0]:GRAD_WINDOW[1]].median())
    target = 0.5 * (m1 + m2)
    return dict(median_C1=m1, median_C2=m2, target=target,
                f_C1=target / m1, f_C2=target / m2)


if VERIFY_CONSTANTS:
    _w = fit_wind_factors()
    print("  Viento:", {k: round(v, 4) for k, v in _w.items()})
    assert abs(_w["f_C1"] - U_C1_FACTOR) < 0.002 and abs(_w["f_C2"] - U_C2_FACTOR) < 0.002, _w
    assert abs(_w["target"] - U_MEDIAN_TARGET) < 0.002, _w

U_C2_raw = station_series("MUL_C2", "ws_mea_ms", "U")
U_C1_raw = station_series("MUL_C1", "ws_mea_ms", "U")
U_station = (U_C2_raw * U_C2_FACTOR).combine_first(U_C1_raw * U_C1_FACTOR)
u_ms = pd.DataFrame({site: U_station for site in SITES})

print("\nViento (m s-1): media por sitio")
print(u_ms.mean().to_string(float_format="%.3f"))


# %% 8. PRECIPITACIÓN Y FASE
# r_mm = lluvia horaria (mm), igual en los seis sitios. La precipitación
# sólida no entra en los forzantes (la nieve va por snow_presence).
# No se rellenan vacíos en la lluvia.
def snow_probability(t_c, rh_pct):
    """Probabilidad de nieve de Jennings et al. (2018)."""
    return 1.0 / (1.0 + np.exp(JENNINGS_ALPHA + JENNINGS_BETA * t_c + JENNINGS_GAMMA * rh_pct))


def rain_by_jennings(precip, t_c, rh_pct):
    """Lluvia: la precipitación se anula si P(nieve) >= umbral.
    Si falta T o HR, la precipitación se conserva como lluvia."""
    return precip.where(~(snow_probability(t_c, rh_pct) >= JENNINGS_THR), 0.0)


def raw_series(key, col, var):
    """Serie de estación con límites de plausibilidad, sin relleno."""
    return on_full_index(bounded(AWS[key][col], *BOUNDS[var]))


# --- C2: Parsivel. El sensor informa NaN cuando no precipita: se pone 0 en
#     las horas con temperatura en los forzantes (T_C2, que incluye los vacíos
#     de hasta 3 h ya rellenados). En las caídas largas de la estación queda NaN.
_T2, _R2 = raw_series("MUL_C2", "tair1_c", "T"), raw_series("MUL_C2", "rh_per", "RH")
PP_C2 = raw_series("MUL_C2", "pp_mm", "PP")
PP_C2 = PP_C2.where(~(PP_C2.isna() & T_C2.notna()), 0.0)
PW_C2 = on_full_index(AWS["MUL_C2"]["pw_code"].astype(float))
_liq, _sol = PW_C2.isin(PARSIVEL_LIQUID), PW_C2.isin(PARSIVEL_SOLID)
RAIN_C2 = rain_by_jennings(PP_C2, _T2, _R2)             # sin código reconocido
RAIN_C2 = RAIN_C2.where(~_liq, PP_C2)                   # código líquido
RAIN_C2 = RAIN_C2.where(~(_sol & PP_C2.notna()), 0.0)   # código sólido

# --- C1: pluviómetro (rain_mm) con fase por Jennings
_T1, _R1 = raw_series("MUL_C1", "tair1_c", "T"), raw_series("MUL_C1", "rh_per", "RH")
PP_C1 = raw_series("MUL_C1", "rain_mm", "PP")
RAIN_C1 = rain_by_jennings(PP_C1, _T1, _R1)

PP_station   = apply_exclusions(PP_C2.combine_first(PP_C1))       # precipitación total
RAIN_station = apply_exclusions(RAIN_C2.combine_first(RAIN_C1))   # lluvia
r_mm = pd.DataFrame({site: RAIN_station for site in SITES})

print("\nLluvia (mm por hora): media por sitio")
print(r_mm.mean().to_string(float_format="%.5f"))


# %% 9. SERIE DE NIEVE
# snow_presence: 1 si el sitio está cubierto de nieve, 0 si no. Valor diario
# repetido en las 24 h. Criterio uniforme definido sin usar la ablación simulada.
def sample_facies():
    """Porcentaje de cada clase de facies en el buffer de cada sitio y escena."""
    import re
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask

    gdf = gpd.read_file(SNOW_BUFFER_SHP)
    gdf = gdf.set_crs(32719) if gdf.crs is None else gdf.to_crs(32719)
    rows = []
    for tif in sorted(FACIES_DIR.glob("*.tif")):
        date = pd.to_datetime(re.search(r"(?<!\d)(\d{8})(?!\d)", tif.name).group(1),
                              format="%Y%m%d")
        with rasterio.open(tif) as src:
            for _, b in gdf.iterrows():
                geom = gpd.GeoSeries([b.geometry], crs=32719).to_crs(src.crs).tolist()
                a, _ = mask(src, geom, crop=True, nodata=-9999, filled=True)
                v = a[0].astype(float).ravel()
                v = v[np.isin(v, FACIES_CLASSES)]
                if len(v) == 0:
                    continue
                row = {"site": b["Site"].replace("-", "_"), "date": date}
                row.update({f"c{c}": 100.0 * np.mean(v == c) for c in FACIES_CLASSES})
                rows.append(row)
    return pd.DataFrame(rows)


def snow_from_scene(df):
    """Criterio uniforme de nieve por escena."""
    ref = df["site"].map(C3_REF)
    return ((df["c1"] >= SNOW_C1_MIN) | (df["c3"] <= SNOW_DEBRIS_FRAC * ref)).astype(int)


FACIES = sample_facies()
if VERIFY_CONSTANTS:
    _ref = (FACIES[FACIES["date"].dt.month.isin(SNOW_REF_MONTHS)]
            .groupby("site")["c3"].median())
    print("  C3_REF:", _ref.round(2).to_dict())
    assert all(abs(_ref[k] - v) < 0.01 for k, v in C3_REF.items()), _ref

FACIES["snow"] = snow_from_scene(FACIES)
SNOW_SCENES = FACIES.groupby(["site", "date"])["snow"].max().unstack("site")
_days = pd.date_range(FULL_INDEX[0].normalize(), FULL_INDEX[-1].normalize(), freq="D")
SNOW_DAILY = SNOW_SCENES.reindex(SNOW_SCENES.index.union(_days)).ffill().bfill().reindex(_days)
snow_presence = pd.DataFrame(
    {site: SNOW_DAILY[site].reindex(FULL_INDEX.floor("D")).to_numpy() for site in SITES},
    index=FULL_INDEX)

print("\nEscenas ANDESMAG: %d (%s a %s)" % (
    SNOW_SCENES.shape[0], SNOW_SCENES.index.min().date(), SNOW_SCENES.index.max().date()))
print("Presencia de nieve (fracción de horas): media por sitio")
print(snow_presence.mean().to_string(float_format="%.3f"))


# %% 10. EXPORTACIÓN
# Un CSV por sitio (formato que lee DEBruncode.py), más dos tablas:
#   gaps.csv     vacíos que quedan, por sitio y variable
#   sources.csv  fuente de cada hora (T, HR, P y onda larga)
# horizons.csv (horizonte por azimut) se escribe en la celda 5.
FORCINGS = {
    "t_a_k": t_a_k, "rh_a_per": rh_a_per, "u_ms": u_ms, "sdown_wm2": sdown_wm2,
    "r_mm": r_mm, "ldown_wm2": ldown_wm2, "p_a_pa": p_a_pa,
    "snow_presence": snow_presence,
}

gap_tables = []
for site in SITES:
    out = pd.DataFrame({col: FORCINGS[col][site] for col in FORCINGS}, index=FULL_INDEX)
    out["d_m"] = DEBRIS_THICKNESS_M[site]
    out["rh_sfc_per"] = out["rh_a_per"]          # igual que en el primer envío
    out.insert(0, "date", FULL_INDEX.strftime(DATE_FORMAT))
    out[EXPORT_COLUMNS].to_csv(OUT_DIR / f"met_data_{site}.csv", index=False)
    for col in FORCINGS:
        g = list_gaps(out[col], col)
        g.insert(0, "site", site)
        gap_tables.append(g)

GAPS = pd.concat(gap_tables, ignore_index=True)
GAPS.to_csv(OUT_DIR / "gaps.csv", index=False, date_format=DATE_FORMAT)

pd.DataFrame({"date": FULL_INDEX.strftime(DATE_FORMAT),
              "source_T_RH": T_source.to_numpy(),
              "source_P": P_source.to_numpy(),
              "source_Ldown": L_source.to_numpy()}).to_csv(
    OUT_DIR / "sources.csv", index=False)

print("\nVacíos que quedan (horas por sitio y variable):")
print(GAPS.pivot_table(index="variable", columns="site", values="hours",
                       aggfunc="sum", fill_value=0).to_string())
print(f"\nForzantes escritos en {OUT_DIR}")

# %% 11. TABLAS PARA EL MATERIAL SUPLEMENTARIO
# No modifica los forzantes; usa variables de las celdas 0 a 8.
# Figuras del suplemento (numeración D27.1):
#   lapse_rates_nido_mulas_c2.csv     S1: gradientes horarios (Nido - Mulas C2) / dz de
#                                     T, RH, P y L en GRAD_WINDOW (los que usan los
#                                     forzantes; su mediana es GAMMA)
#   pressure_eqS1_mulas_c2.csv        S2: Tmax y presión media diarias de Mulas C2
#   longwave_eqS2_mulas_c2.csv        S3: onda larga medida y Ec. S2 (horaria, ventana de ajuste)
#   precipitation_phase_parsivel.csv  S4: horas con código Parsivel reconocido y pp > 0
SUPP_DIR = ROOT / "outputs" / "forcings_PYDEB"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

# Mismo cálculo que compute_median_gradients (celda 0): límites de
# plausibilidad, ventana fija y horas con las dos estaciones.
_nid, _mul2 = load_aws("NID"), load_aws("MUL_C2")
lapse_table = pd.DataFrame({
    var: ((bounded(_nid[col], lo, hi) - bounded(_mul2[col], lo, hi))
          .loc[GRAD_WINDOW[0]:GRAD_WINDOW[1]] / DZ_NID_C2)
    for var, (col, lo, hi) in GRAD_VARS.items()}).dropna(how="all")
lapse_table.columns = [f"gamma_{v}" for v in lapse_table.columns]
for var in GRAD_VARS:                                   # control: la mediana es GAMMA
    assert abs(lapse_table[f"gamma_{var}"].median() - GAMMA[var]) < 1e-6, var
lapse_table.rename_axis("date").to_csv(SUPP_DIR / "lapse_rates_nido_mulas_c2.csv",
                                       date_format=DATE_FORMAT, float_format="%.7g")

lw_table = (pd.DataFrame({"ldown_obs_wm2": L_C2_raw, "ldown_mod_wm2": L_C2_mod})
            .loc[slice(*GRAD_WINDOW)].dropna())
lw_table.rename_axis("date").to_csv(SUPP_DIR / "longwave_eqS2_mulas_c2.csv",
                                    date_format=DATE_FORMAT, float_format="%.2f")

phase_table = pd.DataFrame({"tair_c": _T2, "rh_pct": _R2, "pw_code": PW_C2, "pp_mm": PP_C2,
                            "snow": _sol.astype(int)})
phase_table = phase_table[(_liq | _sol) & (PP_C2 > 0)].dropna(subset=["tair_c", "rh_pct"])
phase_table.rename_axis("date").to_csv(SUPP_DIR / "precipitation_phase_parsivel.csv",
                                       date_format=DATE_FORMAT)

_mul = load_aws("MUL_C2")
pressure_table = pd.DataFrame({
    "tmax_c": daily_valid(bounded(_mul["tair1_c"], *BOUNDS["T"]), "max"),
    "p_mean_hpa": daily_valid(bounded(_mul["ap_mbar"], *BOUNDS["P"]), "mean")}).dropna(how="all")
pressure_table["in_fit_window"] = (
    (pressure_table.index >= pd.Timestamp(GRAD_WINDOW[0]).normalize())
    & (pressure_table.index <= pd.Timestamp(GRAD_WINDOW[1])))
pressure_table.rename_axis("date").to_csv(SUPP_DIR / "pressure_eqS1_mulas_c2.csv",
                                          date_format="%Y-%m-%d", float_format="%.3f")
print(f"Tablas del suplemento en {SUPP_DIR}: {len(lapse_table)} h de gradientes, "
      f"{len(lw_table)} h de onda larga, "
      f"{len(phase_table)} h con fase Parsivel, {int(pressure_table['in_fit_window'].sum())} "
      f"días en la ventana de la Ec. S1")