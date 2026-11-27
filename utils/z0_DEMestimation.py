# -*- coding: utf-8 -*-
"""
z0_DEMestimation.py

Longitud de rugosidad aerodinámica z0 de los seis sitios a partir de los DEM
de VANT (dron) de febrero de 2024, con el método de obstáculos de Rounce et
al. (2015), Eq. (2):

    z0 = 0.5 * h*^2 / d*

En cada sitio se extrae un parche de 20 m x 20 m centrado en la baliza, del
DEM con mejor cobertura (al menos MIN_VALID_FRACTION de celdas válidas), se le
resta un plano ajustado y se recorren filas y columnas en las cuatro
direcciones cardinales. En cada transecto los obstáculos se ordenan por altura
decreciente y se toman hasta que la suma de sus profundidades llega al 30 % de
la longitud del transecto (Smith, 2014). Ver la sección S10 del suplemento.

Insumos:  datasets/vant_2024/dem/DEM_HS_*.tif (cinco vuelos, WGS84 geográfico)
Salidas (outputs/z0_DEMestimation/):
    z0_rounce_estadisticos.csv   estadísticos de z0 por sitio y DEM usado
                                 (lo leen equifinality_ablation_effect.py,
                                 parameters_sensibility.py, plots_supplementary.py
                                 y las figuras)
    z0_rounce_box_strip.png      distribución de z0 por sitio y dirección
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from pyproj import Transformer
import matplotlib.pyplot as plt

# Consolas Windows con cp1252 no soportan algunos caracteres de los prints
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
DEM_DIR = os.path.join(ROOT, "datasets", "vant_2024", "dem")
OUT_DIR = os.path.join(ROOT, "outputs", "z0_DEMestimation")
os.makedirs(OUT_DIR, exist_ok=True)

# UTM 19S — los DEMs están en grados. El CRS se pasa como WKT (vía pyproj)
# porque en algunos entornos conda GDAL no encuentra proj.db para códigos EPSG.
DST_CRS = CRS.from_wkt(pyproj.CRS.from_epsg(32719).to_wkt())

# Balizas: nombre -> lat/lon (WGS84), tamaño de parche [m],
# offset (dx, dy) [m] en UTM para desplazar el parche si hace falta.
SITES = {
    "4400-DC": {"latlon": (-32.644487, -70.061944), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
    "4500-T" : {"latlon": (-32.639167, -70.068478), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
    "4500-I" : {"latlon": (-32.638269, -70.068027), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
    "4500-DC": {"latlon": (-32.638318, -70.056080), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
    "4600-T" : {"latlon": (-32.633574, -70.058175), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
    "4600-I" : {"latlon": (-32.633012, -70.057917), "patch_m": 20.0, "offset_m": (0.0, 0.0)},
}

MIN_VALID_FRACTION = 0.90   # fracción mínima de celdas válidas en el parche

# =============================================================================
# FUNCIONES
# =============================================================================

def resolucion_utm(src):
    """Resolución nativa aproximada del DEM reproyectado a DST_CRS [m]."""
    transform, _, _ = calculate_default_transform(
        src.crs, DST_CRS, src.width, src.height, *src.bounds)
    return transform.a


def extraer_parche(dem_path, x_utm, y_utm, patch_m, offset_m=(0.0, 0.0)):
    """
    Extrae un parche cuadrado en UTM centrado en (x + dx, y + dy),
    reproyectando al vuelo con WarpedVRT (bilineal, NoData -> NaN).
    Retorna (array 2D con NaN en NoData, tamaño de celda [m]).
    """
    with rasterio.open(dem_path) as src:
        cell = resolucion_utm(src)
        cx, cy = x_utm + offset_m[0], y_utm + offset_m[1]
        half = patch_m / 2.0
        n = max(int(round(patch_m / cell)), 1)

        vrt_transform = from_origin(cx - half, cy + half, cell, cell)
        with WarpedVRT(src, crs=DST_CRS, transform=vrt_transform,
                       width=n, height=n, resampling=Resampling.bilinear,
                       src_nodata=src.nodata, nodata=np.nan) as vrt:
            arr = vrt.read(1).astype(float)

    return arr, cell


def detrend_plano(z):
    """
    Remueve un plano ajustado por mínimos cuadrados (pendiente local).
    Ignora NaN. Retorna el residuo (misma forma, NaN preservados).

    Resuelto con ecuaciones normales en numpy puro (centrado -> sistema 2x2)
    en lugar de np.linalg.lstsq: LAPACK/MKL crashea en Windows cuando las
    DLLs de GDAL ya están cargadas en el proceso.
    """
    ny, nx = z.shape
    X, Y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    mask = np.isfinite(z)

    xm, ym = X[mask].mean(), Y[mask].mean()
    x, y = X[mask] - xm, Y[mask] - ym
    w = z[mask]
    wm = w.mean()
    w = w - wm

    Sxx, Syy, Sxy = (x * x).sum(), (y * y).sum(), (x * y).sum()
    Sxz, Syz = (x * w).sum(), (y * w).sum()
    det = Sxx * Syy - Sxy * Sxy
    if det == 0:
        a = b = 0.0
    else:
        a = (Sxz * Syy - Syz * Sxy) / det
        b = (Syz * Sxx - Sxz * Sxy) / det

    plano = a * (X - xm) + b * (Y - ym) + wm
    return z - plano

# =============================================================================
# MÉTODO DE ROUNCE ET AL. (2015)
# =============================================================================
# Los obstáculos se identifican en cada transecto como subidas entre un mínimo
# local y el máximo local siguiente:
#   - altura      = z(máximo) - z(mínimo previo)  [cara expuesta al viento]
#   - profundidad = distancia entre los dos mínimos que rodean al máximo
#                   (NaN si el mínimo siguiente cae fuera del transecto;
#                    la altura igual se usa en el promedio, como en el paper)
# Se recorren las cuatro direcciones cardinales (E-W, W-E, N-S, S-N) porque la
# identificación de la cara expuesta no es simétrica al invertir el sentido.

DENSIDAD_OBJETIVO = 0.30   # densidad de obstáculos objetivo (Rounce et al. 2015)


def obstaculos_transecto(p, cell):
    """
    Identifica obstáculos en un perfil 1D detrendado (sentido de avance =
    dirección del viento). Retorna lista de (altura [m], profundidad [m]),
    con profundidad = NaN si el mínimo posterior queda fuera del transecto.
    """
    n = p.size
    if n < 3:
        return []

    # Secuencia alternada de extremos locales (mesetas toleradas por ffill)
    s = np.sign(np.diff(p))
    for i in range(1, s.size):
        if s[i] == 0:
            s[i] = s[i - 1]
    if s[0] == 0:
        return []

    # Extremos: arranque, cambios de signo, final
    extremos = [(0, "min" if s[0] > 0 else "max")]
    for i in range(s.size - 1):
        if s[i] > 0 and s[i + 1] < 0:
            extremos.append((i + 1, "max"))
        elif s[i] < 0 and s[i + 1] > 0:
            extremos.append((i + 1, "min"))
    extremos.append((n - 1, "min" if s[-1] < 0 else "max"))

    obs = []
    for k, (idx, tipo) in enumerate(extremos):
        if tipo != "max" or k == 0:
            continue
        i_min_prev = extremos[k - 1][0]
        altura = p[idx] - p[i_min_prev]
        if altura <= 0:
            continue
        # Profundidad: entre los dos mínimos que rodean al máximo. Si el
        # "mínimo" posterior es el borde del transecto, queda indefinida.
        if k + 1 < len(extremos) and extremos[k + 1][0] < n - 1:
            profundidad = (extremos[k + 1][0] - i_min_prev) * cell
        else:
            profundidad = np.nan
        obs.append((altura, profundidad))

    return obs


def z0_transecto_rounce(p, cell, dens_obj=DENSIDAD_OBJETIVO):
    """
    z0 de un transecto 1D detrendado según Rounce et al. (2015).
    Equivale al umbral iterativo del paper: se incluyen obstáculos de mayor
    a menor altura hasta que la densidad acumulada alcanza dens_obj.
    Retorna np.nan si no hay señal suficiente.
    """
    p = p[np.isfinite(p)]
    if p.size < 10:
        return np.nan

    obs = obstaculos_transecto(p, cell)
    if not obs:
        return np.nan

    L = p.size * cell
    seleccion, prof_acum = [], 0.0
    for h, d in sorted(obs, key=lambda o: -o[0]):
        seleccion.append((h, d))
        if np.isfinite(d):
            prof_acum += d
        if prof_acum >= dens_obj * L:
            break
    # (si nunca llega al 30 %, se usan todos los obstáculos)

    alturas = [h for h, _ in seleccion]
    profundidades = [d for _, d in seleccion if np.isfinite(d)]
    if not profundidades:
        return np.nan

    h_eff = np.mean(alturas)          # h*  : altura efectiva promedio
    d_obst = np.mean(profundidades)   # d*  : profundidad promedio
    return 0.5 * h_eff ** 2 / d_obst


def z0_parche_rounce(arr, cell):
    """
    Aplica Rounce et al. (2015) a todos los transectos del parche en las
    cuatro direcciones cardinales. Retorna dict de listas de z0 válidos.
    """
    z = detrend_plano(arr)
    out = {"W-E": [], "E-W": [], "N-S": [], "S-N": []}

    for i in range(z.shape[0]):                       # transectos por filas
        for direc, perfil in (("W-E", z[i, :]), ("E-W", z[i, ::-1])):
            v = z0_transecto_rounce(perfil, cell)
            if np.isfinite(v):
                out[direc].append(v)

    for j in range(z.shape[1]):                       # transectos por columnas
        for direc, perfil in (("N-S", z[:, j]), ("S-N", z[::-1, j])):
            v = z0_transecto_rounce(perfil, cell)
            if np.isfinite(v):
                out[direc].append(v)

    return out


# --- Resultados Rounce et al. (2015) por sitio -------------------------------

resultados = []
pools = {}   # z0 crudos por sitio, para el box + strip plot
pools_dir = {}   # z0 por dirección de transecto, para colorear el strip

for site, cfg in SITES.items():
    lat, lon = cfg["latlon"]
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32719", always_xy=True)
    x_utm, y_utm = to_utm.transform(lon, lat)

    # Mismo criterio que el pipeline principal: DEM con mejor cobertura
    mejor = None
    for dem in sorted(glob.glob(os.path.join(DEM_DIR, "*.tif"))):
        arr, cell = extraer_parche(dem, x_utm, y_utm,
                                   cfg["patch_m"], cfg["offset_m"])
        vf = np.isfinite(arr).mean()
        if vf >= MIN_VALID_FRACTION and (mejor is None or vf > mejor[0]):
            mejor = (vf, dem, arr, cell)

    if mejor is None:
        print(f"{site}: sin cobertura suficiente, se omite.")
        continue
    _, dem_sel, arr_sel, cell_sel = mejor

    # Rounce et al. (2015)
    d_rounce = z0_parche_rounce(arr_sel, cell_sel)
    pool_r = np.array(sum(d_rounce.values(), []))

    if pool_r.size == 0:
        print(f"{site}: sin transectos válidos.")
        continue

    pools[site] = pool_r
    pools_dir[site] = d_rounce   # dict {"W-E": [...], "E-W": [...], ...}

    p05, p10, p25, p75, p90, p95 = np.percentile(pool_r, [5, 10, 25, 75, 90, 95])
    resultados.append({
        "site"      : site,
        "dem"       : os.path.basename(dem_sel),
        "z0_mean"   : np.mean(pool_r),
        "z0_median" : np.median(pool_r),
        "z0_p05"    : p05,
        "z0_p10"    : p10,
        "z0_p25"    : p25,
        "z0_p75"    : p75,
        "z0_p90"    : p90,
        "z0_p95"    : p95,
        "z0_iqr"    : p75 - p25,
        "z0_std"    : np.std(pool_r, ddof=1),
        "n"         : pool_r.size,
    })

df_rounce = pd.DataFrame(resultados)

print("\n" + "=" * 108)
print("z0 según Rounce et al. (2015) — estadísticos por sitio (valores en m)")
print("=" * 108)
print(f"{'Sitio':10s} {'media':>9s} {'mediana':>9s} {'p5':>9s} {'p10':>9s} "
      f"{'p25':>9s} {'p75':>9s} {'p90':>9s} {'p95':>9s} {'std':>9s} {'n':>5s}")
print("-" * 108)
for _, r in df_rounce.iterrows():
    print(f"{r['site']:10s} {r['z0_mean']:>9.4f} {r['z0_median']:>9.4f} "
          f"{r['z0_p05']:>9.4f} {r['z0_p10']:>9.4f} {r['z0_p25']:>9.4f} "
          f"{r['z0_p75']:>9.4f} {r['z0_p90']:>9.4f} {r['z0_p95']:>9.4f} "
          f"{r['z0_std']:>9.4f} {int(r['n']):>5d}")

res_path = os.path.join(OUT_DIR, "z0_rounce_estadisticos.csv")
df_rounce.to_csv(res_path, index=False)
print(f"\n✅ Resultados guardados en {res_path}")

# --- Figura: box + strip plot (strip coloreado por dirección de transecto) ---
if len(df_rounce):
    fig, ax = plt.subplots(figsize=(6, 5))
    sitios = df_rounce["site"].tolist()
    data = [pools[s] for s in sitios]
    xpos = np.arange(1, len(sitios) + 1)

    # Colores por dirección: azules = eje E-W, terracotas = eje N-S
    # Colores por dirección: 4 tonos bien diferenciados (Okabe-Ito)
    DIR_COLORS = {"W-E": '#0072B2',    # azul
                  "E-W": '#D55E00',    # bermellón
                  "N-S": '#009E73',    # verde azulado
                  "S-N": '#CC79A7'}    # rosa violáceo

    # Strip plot: jitter reproducible, un color por dirección
    rng = np.random.default_rng(42)
    for x, s in zip(xpos, sitios):
        for direc, vals in pools_dir[s].items():
            if not vals:
                continue
            xj = rng.normal(x, 0.07, size=len(vals))
            ax.plot(xj, vals, "o", color=DIR_COLORS[direc], markersize=3.5,
                    alpha=0.45, markeredgewidth=0, zorder=1,
                    label=direc if x == xpos[0] else None)

    # Boxplot por encima (sobre el pool combinado, igual que antes)
    ax.boxplot(data, positions=xpos, widths=0.45,
               showfliers=False, zorder=3,
               showmeans=True,
               meanprops=dict(marker="D", markerfacecolor="#333333",
                              markeredgecolor="none", markersize=5),
               medianprops=dict(color="#333333", linewidth=1.8),
               boxprops=dict(color="#333333", linewidth=1.2),
               whiskerprops=dict(color="#333333", linewidth=1.2),
               capprops=dict(color="#333333", linewidth=1.2))

    ax.set_xticks(xpos)
    ax.set_xticklabels(sitios)
    ax.set_ylabel("z0 (m)")
    ax.set_yscale("log")
    ax.legend(frameon=False, title="Transect direction", ncol=2,
              loc='upper right')
    ax.grid(False)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "z0_rounce_box_strip.png")
    plt.savefig(fig_path, dpi=300)
    print(f"✅ Figura guardada en {fig_path}")
    plt.show()
