# -*- coding: utf-8 -*-
"""
plots_supplementary.py

Figuras del material suplementario (PYDEB, versión 1.0.1).

Misma lógica que plots_main_manuscript.py: correr primero la celda 0 (rutas,
estilo y funciones comunes); después cada figura se corre sola y en cualquier
orden. Todo se lee de archivos: ninguna figura usa variables del kernel.

Tamaño: ancho exacto de The Cryosphere, una columna (COL1 = 8.3 cm) o dos
(COL2 = 17 cm). Las figuras usan layout "constrained" y se guardan SIN
bbox_inches="tight", así el archivo conserva el ancho nominal.

Rutas: todas en la celda 0, dentro de datasets/ y outputs/ de la carpeta del
paquete. Cada figura lee un dataset y no genera información. Antes de correr:
forcings_PYDEB.py celdas 0 a 8 y 11 (S1-S4), snow_days_andesmag.py (S6-S8,
S10), snow_uncertanty_effect.py (S9, S11), DEBruncode.py (S10, S11) y
z0_DEMestimation.py (S12). Los recortes de ortomosaico de la S12 ya están en
outputs/vant_2024_inputs/ (los ortomosaicos completos no se distribuyen).

Figuras, con la numeración del suplemento:
  S1   Gradientes altitudinales horarios Nido de Cóndores - Mulas C2
  S2   Presión media diaria y temperatura máxima diaria (Ec. S1)
  S3   Onda larga modelada (Ec. S2) y medida en Mulas C2
  S4   Fase de la precipitación: Jennings et al. (2018) y umbral de temperatura
  S5   Viento antes y después de la reubicación de la AWS Mulas y ERA5-Land:
       la dibuja AWS_reubication_effect.py, no este script
  S6   Temperatura superficial del detrito (HOBO) y días con nieve
  S7   Validación diaria de ANDESMAG interpolado con los HOBO
  S8   Matrices de confusión ANDESMAG / HOBO
  S9   Monte Carlo de días con nieve en nov-abr
  S10  Serie de presencia de nieve por sitio
  S11  Ablación del glaciar en el período de cada baliza: IC 95 % por la
       incertidumbre de la nieve y lecturas de las balizas
  S12  DEM VANT y buffer de z0 por sitio
"""

# %% 0. RUTAS, ESTILO Y FUNCIONES COMUNES
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------- RUTAS
ROOT     = Path(__file__).resolve().parents[1]      # carpeta del paquete
DATASETS = ROOT / "datasets"
OUTPUTS  = ROOT / "outputs"
FIG_DIR  = OUTPUTS / "plots_supplementary"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Constantes de los forzantes y coordenadas (columnas parameter, value):
# gamma_<var>, gradient_window_*, jennings_*, p_reg_a0, p_reg_a1, lw_A/B/C,
# lon_<id>, lat_<id>. Lo exporta forcings_PYDEB.py (celda 0).
PARAMS_CSV = DATASETS / "aws_interpolation_parameters.csv"

# Tablas de la celda 11 de forcings_PYDEB.py (correr las celdas 0 a 8 y la 11):
#   lapse_rates_nido_mulas_c2.csv     horario: date, gamma_T, gamma_RH, gamma_P,
#                                     gamma_L ((Nido - Mulas C2) / 1275 m, en la
#                                     ventana de los gradientes)
#   longwave_eqS2_mulas_c2.csv        horario: date, ldown_obs_wm2, ldown_mod_wm2
#                                     (ventana de ajuste, horas con ambos datos)
#   precipitation_phase_parsivel.csv  horario: date, tair_c, rh_pct, pw_code, pp_mm,
#                                     snow (1 sólida, 0 líquida); horas con código
#                                     Parsivel reconocido y pp > 0
#   pressure_eqS1_mulas_c2.csv        diario: date, tmax_c, p_mean_hpa,
#                                     in_fit_window (días usados en la Ec. S1)
FORCINGS_SUPP_DIR = OUTPUTS / "forcings_PYDEB"

# Tablas de snow_days_andesmag.py:
#   serie_nieve_diaria.csv      date, snow_<sitio> (0/1), conf_<sitio>
#                               (obs = día con escena; same, transition, edge = interpolado)
#   validacion_hobo_diaria.csv  site, date, t_min, t_max, t_mean, t_std (sensor de
#                               superficie, °C), hobo (nieve HOBO, 0/1),
#                               andesmag (nieve ANDESMAG interpolada, 0/1)
SNOW_DIR = OUTPUTS / "snow_days_andesmag"

# Monte Carlo de la serie de nieve (snow_uncertanty_effect.py, D22.1-D22.2;
# días y ablación en nov-abr de los años hidrológicos 2023/24 y 2024/25):
#   mc_dias_nieve_novabr.csv  site, dias_referencia, media_mc, mediana_mc,
#                             ic95_bajo, ic95_alto, dias_distintos_media (días)
#   mc_dias_nieve_draws.csv   site, realizacion, dias_nieve_novabr (10 000 por sitio)
#   ic95_ablacion_nieve.csv   site, referencia, mediana_mc, ic95_bajo, ic95_alto,
#                             ancho_pct_referencia (ablación del glaciar, m w.e.);
#                             baliza_inicio, baliza_fin, referencia_baliza,
#                             ic95_bajo_baliza, ic95_alto_baliza (período de la baliza)
#   mc_ablacion_corridas.csv  site, corrida, ablacion_glaciar_m_we,
#                             ablacion_periodo_baliza_m_we
MC_DIR = OUTPUTS / "snow_uncertanty_effect"

# Balizas (S11): site, start_date, end_date, cum_ablation_mweq, cum_ablation_err_mweq
STAKES_XLSX = DATASETS / "ablation_stakes_v1.xlsx"

# Salidas de DEBruncode.py: ablation_filled_<sitio>.csv (columna Fecha, horaria);
# de ahí sale el período simulado (2023-02-22 a 2026-02-28).
RUNS_DIR = OUTPUTS / "pydeb_runs"

# VANT de feb-2024 (D27.12):
#   datasets/vant_2024/dem/DEM_HS_*.tif  DEM de los vuelos (WGS84 geográfico); el
#                                        de cada sitio es el del cálculo de z0
#   outputs/vant_2024_inputs/ortho_<sitio>.tif  ventana de 40 m del ortomosaico
#                                        del mismo vuelo, UTM 19 S, 0.10 m, RGBA
#                                        (incluida en el paquete)
VANT_DEM_DIR   = DATASETS / "vant_2024" / "dem"
VANT_ORTHO_DIR = OUTPUTS / "vant_2024_inputs"
# DEM de cada sitio: columna dem (la del cálculo de z0, z0_DEMestimation.py)
Z0_STATS_CSV = OUTPUTS / "z0_DEMestimation" / "z0_rounce_estadisticos.csv"
# Ondulación del geoide EGM2008 por punto (CSV incluido ya calculado): los DEM
# de VANT están en alturas elipsoidales (GNSS); se pasan a m s.n.m. (D27.15)
SITE_ELEV_CSV = DATASETS / "site_elevations_egm2008.csv"

# --------------------------------------------------------------------- ESTILO
CM   = 1 / 2.54
COL1 = 8.3 * CM          # una columna de The Cryosphere (pulgadas)
COL2 = 17.0 * CM         # dos columnas
DPI  = 300
SITE_COLORS = {
    "4500_I":  "#35978f", "4600_I":  "#005046",
    "4500_T":  "silver",  "4600_T":  "grey",
    "4400_DC": "#bf812d", "4500_DC": "#6e4007",
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "mathtext.fontset": "custom", "mathtext.rm": "sans",
    "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ------------------------------------------------------------------ FUNCIONES
def site_key(name):
    """'4400-dc', '4400-DC' o '4400_DC' -> '4400_DC'."""
    return name.replace("-", "_").upper()


def site_label(site):
    """'4400_DC' -> '4400-DC'."""
    return site.replace("_", "-")


def read_params():
    """Constantes de aws_interpolation_parameters.csv como Serie (texto)."""
    return pd.read_csv(PARAMS_CSV).set_index("parameter")["value"]


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def day_spans(ax, days, color, alpha=1.0):
    """Sombrea días como bloques continuos (sin líneas entre días contiguos)."""
    days = pd.DatetimeIndex(days).sort_values()
    if days.empty:
        return
    block = (days.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    for _, d in days.to_series().groupby(block.to_numpy()):
        ax.axvspan(d.iloc[0], d.iloc[-1] + pd.Timedelta(days=1), fc=color, alpha=alpha, lw=0)


def binary_scores(pred, obs):
    """Exactitud, precisión, sensibilidad, F1 y matriz de confusión (HOBO = referencia)."""
    pred, obs = np.asarray(pred, int), np.asarray(obs, int)
    tp = int(((pred == 1) & (obs == 1)).sum()); tn = int(((pred == 0) & (obs == 0)).sum())
    fp = int(((pred == 1) & (obs == 0)).sum()); fn = int(((pred == 0) & (obs == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"n": len(obs), "acc": (tp + tn) / max(len(obs), 1), "prec": prec, "rec": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def save(fig, name):
    """PNG + PDF al tamaño nominal (sin recorte)."""
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=DPI)
    plt.show()
    w, h = fig.get_size_inches() / CM
    print(f"Figura guardada en {FIG_DIR / name}.png (+ PDF), {w:.1f} x {h:.1f} cm")


# %% FIGURA S1 — Gradientes altitudinales horarios Nido de Cóndores - Mulas C2
# Distribución de los gradientes horarios (Nido - Mulas C2) / Δz (Δz = 1275 m)
# en la ventana fija de los forzantes, para las cuatro variables a las que los
# forzantes les aplican gradiente (T, HR, onda larga y presión; Tabla 1). La
# onda corta no lleva gradiente (D5.1), el viento se homogeneiza (D7.2) y la
# lluvia es la misma en los seis sitios. Caja = rango intercuartil, línea =
# mediana (el valor aplicado, gamma_<var> de aws_interpolation_parameters.csv),
# bigotes = 1.5 x IQR, puntos = valores fuera de los bigotes.
LAPSE_PANELS = [   # columna, parámetro, título, unidad, color
    ("gamma_T",  "gamma_T",  "Air temperature",        r"°C m$^{-1}$",        "#E63946"),
    ("gamma_RH", "gamma_RH", "Relative humidity",      r"% m$^{-1}$",         "#457B9D"),
    ("gamma_L",  "gamma_L",  "Incoming longwave radiation", r"W m$^{-2}$ m$^{-1}$", "#6A4C93"),
    ("gamma_P",  "gamma_P",  "Air pressure",           r"hPa m$^{-1}$",       "#2A9D8F"),
]

lapse = pd.read_csv(FORCINGS_SUPP_DIR / "lapse_rates_nido_mulas_c2.csv", parse_dates=["date"])
params = read_params()
window = (params["gradient_window_start"], params["gradient_window_end"])

fig, axes = plt.subplots(2, 2, figsize=(COL2, 8.5 * CM), layout="constrained")
for ax, (col, par, title, unit, color), letter in zip(axes.flat, LAPSE_PANELS, "abcd"):
    v = lapse[col].dropna()
    median, applied = v.median(), float(params[par])
    assert abs(median - applied) < 1e-6, (col, median, applied)   # dataset = forzantes
    ax.boxplot(v, vert=False, widths=0.5, whis=1.5, patch_artist=True,
               boxprops=dict(fc=color, alpha=0.6, ec=color, lw=0.8),
               medianprops=dict(color="black", lw=1.2),
               whiskerprops=dict(color=color, lw=0.8), capprops=dict(color=color, lw=0.8),
               flierprops=dict(marker="o", ms=1.5, mfc=color, mec="none", alpha=0.25))
    if v.min() < 0 < v.max():                 # el cero solo si cae dentro de los datos
        ax.axvline(0, color="0.5", ls=":", lw=0.7, zorder=0)
    ax.set_ylim(0.6, 1.75)                    # espacio arriba para el texto
    ax.set_yticks([])
    ax.set_xlabel(f"Lapse rate ({unit})")
    ax.set_title(f"({letter}) {title}", loc="left", pad=3)
    ax.text(0.02, 0.93, f"Median = {median:+.5f} {unit}\nn = {len(v)} h",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
print(f"Ventana: {window[0]} a {window[1]}; Δz = 1275 m")
save(fig, "figS01_lapse_rates")


# %% FIGURA S2 — Presión media diaria y temperatura máxima diaria (Ec. S1)
# Mulas C2, solo la ventana de ajuste (in_fit_window; la de los gradientes y los
# forzantes, D27.3): (a) serie diaria, con los días sin dato en blanco (sin
# línea que los una); (b) días con los dos datos y recta de la Ec. S1 con los
# coeficientes de los forzantes (p_reg_a0, p_reg_a1). La celda comprueba que
# esos coeficientes sean el ajuste por mínimos cuadrados de estos días.
COLOR_T, COLOR_P = "#E63946", "#457B9D"

params = read_params()
a0, a1 = float(params["p_reg_a0"]), float(params["p_reg_a1"])
pres = pd.read_csv(FORCINGS_SUPP_DIR / "pressure_eqS1_mulas_c2.csv", parse_dates=["date"])
pres = pres[pres["in_fit_window"]]
series = pres.set_index("date").asfreq("D")            # días sin dato = NaN (cortes)
fit = pres.dropna(subset=["tmax_c", "p_mean_hpa"])
b1, b0 = np.polyfit(fit["tmax_c"], fit["p_mean_hpa"], 1)
assert abs(b1 - a1) < 5e-4 and abs(b0 - a0) < 5e-3, (b1, b0, a1, a0)   # dataset = forzantes
r = np.corrcoef(fit["tmax_c"], fit["p_mean_hpa"])[0, 1]
resid = fit["p_mean_hpa"] - (a0 + a1 * fit["tmax_c"])
r2 = 1 - (resid ** 2).sum() / ((fit["p_mean_hpa"] - fit["p_mean_hpa"].mean()) ** 2).sum()
print(f"Ventana {series.index.min():%Y-%m-%d} a {series.index.max():%Y-%m-%d}: "
      f"{len(fit)} días con Tmax y presión; a1 = {a1} hPa °C-1, a0 = {a0} hPa")

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(COL2, 6.5 * CM), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.08})
ax_a.plot(series.index, series["tmax_c"], color=COLOR_T, lw=0.7)
ax_a.set_ylabel("Daily maximum air temperature (°C)", color=COLOR_T)
ax_a.tick_params(axis="y", colors=COLOR_T)
ax_p = ax_a.twinx()
ax_p.plot(series.index, series["p_mean_hpa"], color=COLOR_P, lw=0.7)
ax_p.set_ylabel("Daily mean air pressure (hPa)", color=COLOR_P)
ax_p.tick_params(axis="y", colors=COLOR_P)
ax_a.spines["top"].set_visible(False); ax_p.spines["top"].set_visible(False)
ax_a.spines["left"].set_color(COLOR_T); ax_p.spines["right"].set_color(COLOR_P)
ax_a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax_a.get_xticklabels(), rotation=30, ha="right")
ax_a.text(0.03, 0.05, "(a)", transform=ax_a.transAxes, fontweight="bold")

ax_b.scatter(fit["tmax_c"], fit["p_mean_hpa"], s=4, color=COLOR_P, alpha=0.45, lw=0,
             label="Daily observation")
xs = np.linspace(fit["tmax_c"].min(), fit["tmax_c"].max(), 100)
ax_b.plot(xs, a0 + a1 * xs, color=COLOR_T, lw=1.2,
          label=f"Eq. S1: p = {a1:.3f} T$_{{max}}$ + {a0:.1f}\n"
                f"R$^2$ = {r2:.2f}, r = {r:.2f}, n = {len(fit)} d")
ax_b.set_xlabel("Daily maximum air temperature (°C)")
ax_b.set_ylabel("Daily mean air pressure (hPa)")
ax_b.legend(loc="lower right", framealpha=0.85, fontsize=6)
ax_b.text(0.03, 0.93, "(b)", transform=ax_b.transAxes, fontweight="bold")
clean_axes(ax_b)
save(fig, "figS02_pressure_eqS1")


# %% FIGURA S3 — Onda larga modelada (Ec. S2) y medida en Mulas C2
# Todas las horas de la ventana de ajuste con los dos datos: es el conjunto de
# calibración de la Ec. S2, que usa el índice de claridad diario en las 24 h
# (F D6.2-D6.3; D27.4). Métricas iguales a las que imprime forcings_PYDEB.py,
# fila "todas" (R2 = 1 - SSE / SST). Coeficientes A, B, C de los forzantes.
lw = pd.read_csv(FORCINGS_SUPP_DIR / "longwave_eqS2_mulas_c2.csv", parse_dates=["date"])
params = read_params()
lw_a, lw_b, lw_c = (float(params[k]) for k in ("lw_A", "lw_B", "lw_C"))
obs, mod = lw["ldown_obs_wm2"], lw["ldown_mod_wm2"]
err = mod - obs
r = np.corrcoef(obs, mod)[0, 1]
r2 = 1 - (err ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
lims = (min(obs.min(), mod.min()) - 5, max(obs.max(), mod.max()) + 5)
print(f"{lw['date'].min():%Y-%m-%d} a {lw['date'].max():%Y-%m-%d}: n = {len(lw)} h; "
      f"r = {r:.3f}, R2 = {r2:.3f}, sesgo = {err.mean():.1f}, RMSE = {np.sqrt((err ** 2).mean()):.1f} W m-2")

fig, ax = plt.subplots(figsize=(COL1, COL1), layout="constrained")
ax.scatter(obs, mod, s=3, color="black", alpha=0.25, edgecolors="none", rasterized=True)
ax.plot(lims, lims, "k--", lw=0.8)
ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
ax.set_xlabel(r"Observed LWI (W m$^{-2}$)")
ax.set_ylabel(r"Modelled LWI (W m$^{-2}$)")
ax.text(0.05, 0.96, f"r = {r:.2f}\nR$^2$ = {r2:.2f}\nBias = {err.mean():.1f} W m$^{{-2}}$\n"
        f"RMSE = {np.sqrt((err ** 2).mean()):.1f} W m$^{{-2}}$\nn = {len(obs)} h\n\n"
        f"A = {lw_a:.3f}\nB = {lw_b:.3f}\nC = {lw_c:.3f}",
        transform=ax.transAxes, va="top", fontsize=6.5)
clean_axes(ax)
save(fig, "figS03_longwave_eqS2")


# %% FIGURA S4 — Fase de la precipitación: Jennings et al. (2018) y umbral de T
# Campo: P(nieve) de Jennings et al. (2018) con los coeficientes de los
# forzantes. Puntos: horas con precipitación y código Parsivel (Mulas C2).
# (a) frontera de Jennings (P = umbral); (b) umbral fijo de temperatura, solo
# como comparación (no se usa en los forzantes).
# Se imprime el desempeño frente al Parsivel (cifras del texto de la sección S6):
# exactitud de Jennings y del umbral de T, y AUC de P(nieve) (Mann-Whitney).
T_THRESHOLD = -1.0                     # °C
FIELD_CMAP  = "viridis"
LINE_COLOR  = "#D7191C"
RAIN_STYLE  = dict(s=11, alpha=0.85, color="#D7191C", edgecolors="white", linewidths=0.3)
SNOW_STYLE  = dict(s=7, alpha=0.7, color="white", edgecolors="#2B2B2B", linewidths=0.3)

params = read_params()
alpha_j, beta_j, gamma_j = (float(params[k]) for k in ("jennings_alpha", "jennings_beta", "jennings_gamma"))
threshold_j = float(params["jennings_threshold"])
phase = pd.read_csv(FORCINGS_SUPP_DIR / "precipitation_phase_parsivel.csv", parse_dates=["date"])

p_obs = 1.0 / (1.0 + np.exp(alpha_j + beta_j * phase["tair_c"] + gamma_j * phase["rh_pct"]))
is_snow = phase["snow"] == 1
ranks = p_obs.rank()
n_snow, n_rain = int(is_snow.sum()), int((~is_snow).sum())
auc = (ranks[is_snow].sum() - n_snow * (n_snow + 1) / 2) / (n_snow * n_rain)
print(f"Parsivel, Mulas C2: {phase['date'].min():%Y-%m-%d} a {phase['date'].max():%Y-%m-%d}; "
      f"{len(phase)} h con precipitación ({n_snow} nieve = {100 * n_snow / len(phase):.1f} %, "
      f"{n_rain} lluvia, {phase.loc[~is_snow, 'date'].dt.normalize().nunique()} días con lluvia)")
print(f"  Exactitud: Jennings {((p_obs >= threshold_j) == is_snow).mean():.3f}; "
      f"T < {T_THRESHOLD} °C {((phase['tair_c'] < T_THRESHOLD) == is_snow).mean():.3f}; AUC = {auc:.3f}")

TT, RR = np.meshgrid(np.linspace(-20, 10, 200), np.linspace(0, 100, 200))
P_SNOW = 1.0 / (1.0 + np.exp(alpha_j + beta_j * TT + gamma_j * RR))

fig, axes = plt.subplots(1, 2, figsize=(COL2, 7.6 * CM), sharey=True, layout="constrained")
for ax, title, with_t in zip(axes, ["(a) Jennings et al. (2018)",
                                    f"(b) T < {T_THRESHOLD} °C threshold"], [False, True]):
    field = ax.contourf(TT, RR, P_SNOW, levels=np.linspace(0, 1, 21), cmap=FIELD_CMAP)
    ax.contour(TT, RR, P_SNOW, levels=[threshold_j], colors=[LINE_COLOR], linewidths=1.2,
               alpha=0.25 if with_t else 1.0)
    handles = [Line2D([], [], color=LINE_COLOR, lw=1.2, label=f"Jennings thr = {threshold_j}")]
    if with_t:
        ax.axvline(T_THRESHOLD, color=LINE_COLOR, lw=1.2, ls="--")
        handles.append(Line2D([], [], color=LINE_COLOR, lw=1.2, ls="--", label=f"T < {T_THRESHOLD} °C"))
    snow, rain = phase[phase["snow"] == 1], phase[phase["snow"] == 0]
    ax.scatter(snow["tair_c"], snow["rh_pct"], zorder=3, **SNOW_STYLE)
    ax.scatter(rain["tair_c"], rain["rh_pct"], zorder=4, **RAIN_STYLE)
    handles += [Line2D([], [], marker="o", ls="", mfc=RAIN_STYLE["color"], mec="white",
                       mew=0.3, ms=4, label="Rain"),
                Line2D([], [], marker="o", ls="", mfc="white", mec="#2B2B2B",
                       mew=0.3, ms=4, label="Snow")]
    legend = ax.legend(handles=handles, loc="lower left", framealpha=0.85, borderpad=0.4,
                       handlelength=1.4, labelspacing=0.35)
    legend.get_frame().set_linewidth(0.4)
    legend.set_zorder(5)
    ax.grid(color="white", alpha=0.15, lw=0.4)
    ax.set_xlabel("Air temperature (°C)")
    ax.set_title(title, loc="left", pad=3)
axes[0].set_ylabel("Relative humidity (%)")
cbar = fig.colorbar(field, ax=axes, location="right", pad=0.02, fraction=0.03, aspect=25)
cbar.set_label("Snow probability (Jennings et al., 2018)")
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
cbar.outline.set_linewidth(0.6)
save(fig, "figS04_precipitation_phase")


# %% FIGURA S6 — Temperatura superficial del detrito (HOBO) y días con nieve
# Línea: media diaria del sensor de superficie; banda: rango diario (mínimo a
# máximo; D27.6). Sombreado: días con nieve según el HOBO (Tmax <= HOBO_TMAX y
# amplitud <= HOBO_AMPLITUDE, la regla de snow_days_andesmag.py; la celda
# comprueba que la columna hobo la cumpla). Días sin dato (revisita) en blanco.
# Barras bajo el eje: año.
HOBO_SITES = ["4400_DC", "4500_DC"]
HOBO_TMAX, HOBO_AMPLITUDE = 0.5, 1.0   # °C, iguales a snow_days_andesmag.py
YEAR_COLORS = ["0.55", "#1f5f7a", "0.3"]

hobo = pd.read_csv(SNOW_DIR / "validacion_hobo_diaria.csv", parse_dates=["date"])
hobo["site"] = hobo["site"].map(site_key)
rule = (hobo["t_max"] <= HOBO_TMAX) & ((hobo["t_max"] - hobo["t_min"]) <= HOBO_AMPLITUDE)
assert (rule.astype(int) == hobo["hobo"]).all(), "la columna hobo no sigue la regla"
start, end = hobo["date"].min(), hobo["date"].max() + pd.Timedelta(days=1)
ylim = (5 * np.floor(hobo["t_min"].min() / 5), 5 * np.ceil(hobo["t_max"].max() / 5))
for site, g in hobo.groupby("site"):
    print(f"{site}: {g['date'].min():%Y-%m-%d} a {g['date'].max():%Y-%m-%d}, {len(g)} días, "
          f"{int(g['hobo'].sum())} con nieve según el HOBO")

fig, axes = plt.subplots(2, 1, figsize=(COL2, 12.5 * CM), sharex=True, sharey=True,
                         layout="constrained")
for ax, site in zip(axes, HOBO_SITES):
    d = hobo[hobo["site"] == site].set_index("date").asfreq("D")     # días sin dato = NaN
    day_spans(ax, d.index[d["hobo"] == 1], "lightblue", alpha=0.25)
    ax.fill_between(d.index, d["t_min"], d["t_max"], color="steelblue", alpha=0.3, lw=0)
    ax.plot(d.index, d["t_mean"], color="steelblue", lw=1.0)
    ax.axhline(0, color="red", ls="--", lw=0.8)
    ax.text(0.98, 0.94, site_label(site), transform=ax.transAxes, ha="right", va="top",
            fontsize=8, fontweight="bold")
    ax.set_ylabel("Temperature (°C)")
    ax.set_ylim(*ylim)
axes[-1].set_xlim(start, end)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
for i, year in enumerate(range(start.year, end.year + 1)):      # barras de año
    a = max(start, pd.Timestamp(year, 1, 1))
    b = min(end, pd.Timestamp(year + 1, 1, 1))
    color = YEAR_COLORS[i % len(YEAR_COLORS)]
    axes[-1].plot([a, b], [-0.11, -0.11], transform=axes[-1].get_xaxis_transform(),
                  clip_on=False, color=color, lw=2, solid_capstyle="butt")
    axes[-1].text(a + pd.Timedelta(days=12), -0.14, str(year), transform=axes[-1].get_xaxis_transform(),
                  va="top", color=color, fontsize=8)
save(fig, "figS06_hobo_surface_temperature")


# %% FIGURA S7 — Validación diaria de ANDESMAG interpolado con los HOBO
# Día correcto, falso positivo (ANDESMAG nieve, HOBO no) o falso negativo
# (ANDESMAG sin nieve, HOBO con nieve). HOBO = referencia.
# Colores y estilo del suplemento del primer envío (D27.7). Se imprimen las
# tasas de falsos positivos y negativos para el texto de la sección S8.
HOBO_SITES = ["4400_DC", "4500_DC"]
COLOR_CORRECT, COLOR_FP, COLOR_FN = "skyblue", "darkblue", "#D55E00"
TEXT_COLOR = "#262626"                  # texto gris oscuro del primer envío

val = pd.read_csv(SNOW_DIR / "validacion_hobo_diaria.csv", parse_dates=["date"])
val["site"] = val["site"].map(site_key)
val = val.dropna(subset=["hobo", "andesmag"])

fig, axes = plt.subplots(2, 1, figsize=(COL2, 9.8 * CM), sharex=True, layout="constrained")
for ax, site in zip(axes, HOBO_SITES):
    d = val[val["site"] == site]
    m = binary_scores(d["andesmag"], d["hobo"])
    print(f"{site_label(site)}: {d['date'].min():%Y-%m-%d} a {d['date'].max():%Y-%m-%d}, N = {m['n']}; "
          f"Acc {m['acc']:.3f}, Prec {m['prec']:.3f}, Rec {m['rec']:.3f}, F1 {m['f1']:.3f}; "
          f"falsos negativos {100 * m['fn'] / (m['fn'] + m['tp']):.1f} % de los días con nieve, "
          f"falsos positivos {100 * m['fp'] / (m['fp'] + m['tn']):.1f} % de los días sin nieve")
    day_spans(ax, d.loc[d["andesmag"] == d["hobo"], "date"], COLOR_CORRECT)
    day_spans(ax, d.loc[(d["andesmag"] == 1) & (d["hobo"] == 0), "date"], COLOR_FP, alpha=0.8)
    day_spans(ax, d.loc[(d["andesmag"] == 0) & (d["hobo"] == 1), "date"], COLOR_FN, alpha=0.8)
    ax.set_title(f"{site_label(site)}  |  N={m['n']}  |  Acc={m['acc']:.2f}  "
                 f"Prec={m['prec']:.2f}  Rec={m['rec']:.2f}  F1={m['f1']:.2f}", fontweight="bold",
                 color=TEXT_COLOR)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelcolor=TEXT_COLOR)   # sin marcas, como en el primer envío
    for spine in ax.spines.values():
        spine.set_color("0.8")
axes[-1].set_xlim(val["date"].min(), val["date"].max() + pd.Timedelta(days=1))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.legend(handles=[Patch(color=COLOR_CORRECT, alpha=0.7, label="Correct classification"),
                    Patch(color=COLOR_FP, alpha=0.7, label="False positive (ANDESMAG=1, HOBO=0)"),
                    Patch(color=COLOR_FN, alpha=0.7, label="False negative (ANDESMAG=0, HOBO=1)")],
           loc="outside lower center", ncol=3, frameon=False, labelcolor=TEXT_COLOR)
save(fig, "figS07_snow_validation_timeline")


# %% FIGURA S8 — Matrices de confusión ANDESMAG interpolado / HOBO
# Porcentaje por fila (normalizado por la clase HOBO). Colores y estilo del
# suplemento del primer envío (D27.8): rótulo HOBO y clases en los dos paneles,
# texto gris oscuro, celdas con borde blanco.
HOBO_SITES = ["4400_DC", "4500_DC"]
CELL_COLORS = [["skyblue", "darkblue"],      # HOBO sin nieve: TN, FP
               ["#D55E00", "skyblue"]]       # HOBO con nieve: FN, TP
TEXT_COLOR = "#262626"

val = pd.read_csv(SNOW_DIR / "validacion_hobo_diaria.csv", parse_dates=["date"])
val["site"] = val["site"].map(site_key)
val = val.dropna(subset=["hobo", "andesmag"])

fig, axes = plt.subplots(1, 2, figsize=(COL1, 4.4 * CM), layout="constrained")
fig.get_layout_engine().set(wspace=0.06, w_pad=0.02)
for ax, site in zip(axes, HOBO_SITES):
    m = binary_scores(*val.loc[val["site"] == site, ["andesmag", "hobo"]].T.to_numpy())
    print(f"{site_label(site)}: TN {m['tn']}, FP {m['fp']}, FN {m['fn']}, TP {m['tp']} (N = {m['n']})")
    counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], float)
    pct = 100 * counts / counts.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=CELL_COLORS[i][j],
                                       ec="white", lw=1.0))
            ax.text(j, i, f"{pct[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                    fontweight="bold", color="white" if CELL_COLORS[i][j] == "darkblue" else "black")
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(1.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1], ["No snow", "Snow"])
    ax.set_yticks([0, 1], ["No snow", "Snow"])
    ax.tick_params(length=0, labelcolor=TEXT_COLOR, labelsize=6.5, pad=2)
    ax.set_xlabel("ANDESMAG interpolated", color=TEXT_COLOR, fontsize=6.5, labelpad=2)
    ax.set_ylabel("HOBO", color=TEXT_COLOR, fontsize=6.5, labelpad=2)
    ax.set_title(site_label(site), fontweight="bold", color=TEXT_COLOR, fontsize=7, pad=3)
    for spine in ax.spines.values():
        spine.set_color("0.8")
save(fig, "figS08_snow_confusion_matrices")


# %% FIGURA S9 — Monte Carlo de días con nieve en nov-abr
# Histograma de las 10 000 realizaciones (solo muestreo temporal, D22.2) de los
# días con nieve de nov-abr en los años hidrológicos 2023/24 y 2024/25; línea =
# serie de referencia; discontinua = mediana; banda = IC 95 %. Título: ancho del
# IC (Δ) y días distintos de la referencia en promedio (exp. error). Estilo del
# suplemento del primer envío (D27.9). La celda comprueba que el resumen salga
# de las realizaciones.
ORDER = ["4400_DC", "4500_DC", "4500_I", "4500_T", "4600_I", "4600_T"]
BAR, LINE = "#4e7fa6", "#1f4e79"

summary = pd.read_csv(MC_DIR / "mc_dias_nieve_novabr.csv")
summary["site"] = summary["site"].map(site_key)
summary = summary.set_index("site")
draws = pd.read_csv(MC_DIR / "mc_dias_nieve_draws.csv")
draws["site"] = draws["site"].map(site_key)

fig, axes = plt.subplots(3, 2, figsize=(COL2, 15 * CM), layout="constrained")
for ax, site in zip(axes.flat, ORDER):
    s, d = summary.loc[site], draws.loc[draws["site"] == site, "dias_nieve_novabr"]
    assert abs(np.median(d) - s["mediana_mc"]) < 1e-9 and \
        abs(np.percentile(d, 2.5) - s["ic95_bajo"]) < 1e-9, site
    print(f"{site_label(site)}: referencia {s['dias_referencia']:.0f} d, mediana {s['mediana_mc']:.0f}, "
          f"IC95 {s['ic95_bajo']:.0f}-{s['ic95_alto']:.0f} (Δ = {s['ic95_alto'] - s['ic95_bajo']:.0f}), "
          f"días distintos {s['dias_distintos_media']:.1f} ({len(d)} realizaciones)")
    # Días enteros: bins de ancho entero (≤ 25 barras) centrados en los días, para
    # que no haya barras con uno y dos valores alternados (artefacto de 25 bins
    # sobre un rango de ~20-40 días)
    width = max(1, int(np.ceil((d.max() - d.min() + 1) / 25)))
    edges = np.arange(d.min() - 0.5, d.max() + width + 0.5, width)
    ax.hist(d, bins=edges, color=BAR, alpha=0.85, edgecolor="white", linewidth=0.2)
    ax.axvline(s["dias_referencia"], color=LINE, lw=1.4, label=f"Baseline = {s['dias_referencia']:.0f}")
    ax.axvline(s["mediana_mc"], color=LINE, lw=1.4, ls="--", label=f"MC median = {s['mediana_mc']:.0f}")
    ax.axvspan(s["ic95_bajo"], s["ic95_alto"], color=BAR, alpha=0.2,
               label=f"95% CI [{s['ic95_bajo']:.0f}, {s['ic95_alto']:.0f}]")
    ax.set_title(f"{site_label(site)}  |  Δ = {s['ic95_alto'] - s['ic95_bajo']:.0f} d  |  "
                 f"exp. error = {s['dias_distintos_media']:.1f} d", fontweight="bold")
    ax.set_xlabel("Snow-covered days (Nov–Apr)")
    ax.set_ylabel("Frequency")
    ax.legend(frameon=False, fontsize=6)
    clean_axes(ax)
save(fig, "figS09_snow_days_montecarlo")


# %% FIGURA S10 — Serie de presencia de nieve por sitio
# Bandas: días con nieve; oscuro = día con escena ANDESMAG; claro = interpolado.
# Marcas: días con escena del propio sitio. Período: el simulado por el modelo
# (primer y último día de ablation_filled_<sitio>.csv; D27.10), que es la serie
# de nieve que usa el modelo; el % de días con nieve se refiere a ese período.
ORDER = ["4600_I", "4500_I", "4600_T", "4500_T", "4500_DC", "4400_DC"]
COLOR_OBS, COLOR_INTERP = "#0072B2", "#56B4E9"

spans = {s: pd.read_csv(RUNS_DIR / f"ablation_filled_{s}.csv", usecols=["Fecha"],
                        parse_dates=["Fecha"])["Fecha"].agg(["min", "max"]) for s in ORDER}
sim_start, sim_end = spans[ORDER[0]]["min"].normalize(), spans[ORDER[0]]["max"].normalize()
assert all((v["min"].normalize(), v["max"].normalize()) == (sim_start, sim_end) for v in spans.values())
snow = pd.read_csv(SNOW_DIR / "serie_nieve_diaria.csv", parse_dates=["date"]).set_index("date")
snow = snow.loc[sim_start:sim_end]
print(f"Período simulado: {sim_start:%Y-%m-%d} a {sim_end:%Y-%m-%d} ({len(snow)} días)")

fig, axes = plt.subplots(len(ORDER), 1, figsize=(COL2, 13.5 * CM), sharex=True,
                         layout="constrained")
for ax, site in zip(axes, ORDER):
    is_snow, conf = snow[f"snow_{site}"] == 1, snow[f"conf_{site}"]
    day_spans(ax, snow.index[is_snow & (conf != "obs")], COLOR_INTERP)
    day_spans(ax, snow.index[is_snow & (conf == "obs")], COLOR_OBS)
    scenes = snow.index[conf == "obs"]
    ax.scatter(scenes, np.full(len(scenes), 0.06), marker="|", color="black", s=14,
               linewidths=0.5, zorder=3)
    n_days = int(snow[f"snow_{site}"].notna().sum())
    assert n_days == len(snow), site                     # serie sin vacíos
    print(f"  {site_label(site)}: {int(is_snow.sum())} días con nieve "
          f"({100 * is_snow.sum() / n_days:.1f} %), {len(scenes)} días con escena")
    ax.text(0.005, 0.82, f"{site_label(site)}   |   Snow: {int(is_snow.sum())} days "
            f"({100 * is_snow.sum() / n_days:.0f} % of {n_days} days)",
            transform=ax.transAxes, fontsize=7, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.8))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
axes[-1].set_xlim(snow.index.min(), snow.index.max() + pd.Timedelta(days=1))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 5, 8, 11]))   # como el original
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")
fig.legend(handles=[Patch(color=COLOR_OBS, label="Snow (ANDESMAG data)"),
                    Patch(color=COLOR_INTERP, label="Snow (Interpolated)"),
                    Line2D([], [], marker="|", color="black", lw=0, ms=8, label="ANDESMAG data")],
           loc="outside lower center", ncol=3, frameon=False)
save(fig, "figS10_snow_series")


# %% FIGURA S11 — Ablación del glaciar en el período de cada baliza: IC 95 % por la nieve y balizas
# Ablación del glaciar (fusión del hielo o bajo el detrito + sublimación neta,
# sin la nieve) desde la instalación de cada baliza hasta su última lectura,
# ambos días incluidos. Los sitios DC cubren feb-2023 a feb-2026 y los I y T
# feb-2024 a feb-2026; el período va bajo el nombre del sitio. 4500-DC se
# instaló el 2023-02-20 y el modelo empieza el 2023-02-22, igual que en la
# Fig. 2 y en la Tabla 4.
#   - punto azul: corrida con la serie de nieve de referencia;
#   - barra azul: IC 95 % de las 100 corridas con series de nieve del Monte
#     Carlo (solo muestreo temporal);
#   - círculo gris: última lectura de la baliza ± su error.
# Las balizas van corridas STAKE_DX en X para no tapar el punto del modelo.
# La celda comprueba el IC95 contra las corridas y el período y la lectura
# contra ablation_stakes_v1.xlsx. También imprime el IC95 de los años
# hidrológicos 2023/24 y 2024/25 (cifras del texto principal, Sect. 4.4).
ORDER = ["4400_DC", "4500_T", "4500_I", "4500_DC", "4600_T", "4600_I"]
STAKE_DX = 0.22
CI_COLOR, REF_COLOR, STAKE_COLOR = "#67A9CF", "#2166AC", "grey"

ci = pd.read_csv(MC_DIR / "ic95_ablacion_nieve.csv", parse_dates=["baliza_inicio", "baliza_fin"])
ci["site"] = ci["site"].map(site_key)
ci = ci.set_index("site").loc[ORDER]
runs = pd.read_csv(MC_DIR / "mc_ablacion_corridas.csv")
runs["site"] = runs["site"].map(site_key)
stakes = pd.read_excel(STAKES_XLSX)
stakes["site"] = stakes["site"].str.replace(r"_C$", "", regex=True).map(site_key)
for col in ("start_date", "end_date"):
    stakes[col] = pd.to_datetime(stakes[col])
last = stakes.sort_values("end_date").groupby("site").tail(1).set_index("site").loc[ORDER]

print("Años hidrológicos 2023/24 y 2024/25 (cifras del texto):")
for site in ORDER:
    a = runs.loc[runs["site"] == site, "ablacion_glaciar_m_we"]
    lo, hi = np.percentile(a, [2.5, 97.5])
    assert abs(lo - ci.loc[site, "ic95_bajo"]) < 1e-9 and abs(hi - ci.loc[site, "ic95_alto"]) < 1e-9, site
    r = ci.loc[site]
    print(f"  {site_label(site)}: referencia {r['referencia']:.3f} m w.e., IC95 {r['ic95_bajo']:.3f}-"
          f"{r['ic95_alto']:.3f} (ancho {r['ancho_ic95']:.3f} = {r['ancho_pct_referencia']:.1f} %), "
          f"dentro: {r['ic95_bajo'] <= r['referencia'] <= r['ic95_alto']} ({len(a)} corridas)")

rows = []
for site in ORDER:
    a = runs.loc[runs["site"] == site, "ablacion_periodo_baliza_m_we"]
    lo, hi = np.percentile(a, [2.5, 97.5])
    r, s = ci.loc[site], last.loc[site]
    assert abs(lo - r["ic95_bajo_baliza"]) < 1e-9 and abs(hi - r["ic95_alto_baliza"]) < 1e-9, site
    assert r["baliza_inicio"] == stakes.loc[stakes["site"] == site, "start_date"].min().normalize(), site
    assert r["baliza_fin"] == s["end_date"].normalize(), site
    obs, err = s["cum_ablation_mweq"], s["cum_ablation_err_mweq"]
    rows.append({"sitio": site_label(site), "desde": r["baliza_inicio"].date(), "hasta": r["baliza_fin"].date(),
                 "baliza": obs, "error": err, "referencia": r["referencia_baliza"],
                 "ic95_bajo": lo, "ic95_alto": hi, "dif_ref_baliza": r["referencia_baliza"] - obs,
                 "dif_pct": 100 * (r["referencia_baliza"] - obs) / obs,
                 "ref_dentro_del_error": abs(r["referencia_baliza"] - obs) <= err,
                 "ic95_solapa_error": (lo <= obs + err) and (hi >= obs - err), "corridas": len(a)})
print("Ablación del glaciar en el período de cada baliza (m w.e.):")
print(pd.DataFrame(rows).round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(COL1, COL1), layout="constrained")
x = np.arange(len(ci))
h_ci = ax.errorbar(x, (ci["ic95_bajo_baliza"] + ci["ic95_alto_baliza"]) / 2,
                   yerr=(ci["ic95_alto_baliza"] - ci["ic95_bajo_baliza"]) / 2,
                   fmt="none", ecolor=CI_COLOR, elinewidth=6, capsize=5, alpha=0.9,
                   label="Model 95% CI (snow uncertainty)")
h_ref, = ax.plot(x, ci["referencia_baliza"], "o", color=REF_COLOR, ms=6, alpha=0.9,
                 label="Model (reference snow series)")
h_st = ax.errorbar(x + STAKE_DX, last["cum_ablation_mweq"], yerr=last["cum_ablation_err_mweq"],
                   fmt="o", color=STAKE_COLOR, ms=5, elinewidth=0.9, capsize=2.5, zorder=4,
                   label="Ablation stake ± uncertainty")
ax.set_xlim(-0.6, len(ci) - 0.4)
ax.set_xticks(x, [f"{site_label(s)}\n{r['baliza_inicio']:%Y}–{r['baliza_fin']:%y}"
                  for s, r in ci.iterrows()])
ax.set_ylabel("Glacier ablation (m w.e.)")
clean_axes(ax)
fig.legend(handles=[h_ref, h_ci, h_st], loc="outside lower center", ncol=1,
           frameon=False, fontsize=6, borderpad=1.2)    # borderpad: que no se corte el bigote
save(fig, "figS11_ablation_stakes_snow_uncertainty")


# %% FIGURA S12 — DEM VANT y buffer de z0 por sitio
# Ventana de WINDOW_M centrada en la baliza: hillshade coloreado por elevación
# del DEM con el que se calculó z0 en el sitio (columna dem de
# z0_rounce_estadisticos.csv; D27.12), ortomosaico del mismo vuelo translúcido
# encima, parche de z0 (BUFFER_M x BUFFER_M, el de Rounce et al., 2015) en gris
# y barra de escala. El CRS UTM se pasa como WKT (en el env xdem rasterio no
# encuentra proj.db para códigos EPSG).
import pyproj
import rasterio
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Polygon, Rectangle
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform

UTM = CRS.from_wkt(pyproj.CRS.from_epsg(32719).to_wkt())
PANELS = ["4500_I", "4600_I", "4500_T", "4600_T", "4400_DC", "4500_DC"]   # columnas: Horcones | El Cuerno
WINDOW_M, BUFFER_M, SCALE_M = 40.0, 20.0, 20.0
CMAP_DEM, VERT_EXAG = "viridis", 2.0
ORTHO_ALPHA = 0.25
HALO = [pe.withStroke(linewidth=2, foreground="white")]


def dem_window(path, x, y, size_m):
    """Ventana cuadrada del DEM en UTM centrada en (x, y), a resolución nativa;
    NoData -> NaN. Devuelve (elevación, tamaño de celda en m)."""
    with rasterio.open(path) as src:
        cell = calculate_default_transform(src.crs, UTM, src.width, src.height,
                                           *src.bounds)[0].a
        n = max(int(round(size_m / cell)), 1)
        transform = from_origin(x - size_m / 2, y + size_m / 2, cell, cell)
        with WarpedVRT(src, crs=UTM, transform=transform, width=n, height=n,
                       resampling=Resampling.bilinear, src_nodata=src.nodata,
                       nodata=np.nan) as vrt:
            return vrt.read(1).astype(float), cell


def ortho_clip(site):
    """Ventana RGBA (0-1) del ortomosaico del sitio, ya en UTM; la banda 4 marca el
    NoData. Devuelve también su extensión (xmin, xmax, ymin, ymax)."""
    with rasterio.open(VANT_ORTHO_DIR / f"ortho_{site}.tif") as src:
        rgba = np.moveaxis(src.read().astype(float) / 255.0, 0, -1)
        b = src.bounds
    return rgba, (b.left, b.right, b.bottom, b.top)


def north_arrow(ax, cx=0.89, cy=0.82, r=0.055):
    """Rosa de 4 puntas (mitades negra y blanca) en fracción de ejes."""
    r_in = 0.28 * r
    for ang in np.deg2rad([90, 0, -90, 180]):
        tip = (cx + r * np.cos(ang), cy + r * np.sin(ang))
        for side, fc in ((np.pi / 4, "black"), (-np.pi / 4, "white")):
            base = (cx + r_in * np.cos(ang + side), cy + r_in * np.sin(ang + side))
            ax.add_patch(Polygon([(cx, cy), tip, base], fc=fc, ec="black", lw=0.4,
                                 transform=ax.transAxes, zorder=7))
    ax.text(cx, cy + r + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7, fontweight="bold", path_effects=HALO, zorder=7)


params = read_params()
to_utm = Transformer.from_crs("EPSG:4326", UTM.to_wkt(), always_xy=True)
dem_of = (pd.read_csv(Z0_STATS_CSV).assign(site=lambda t: t["site"].map(site_key))
          .set_index("site")["dem"])
geoid_n = pd.read_csv(SITE_ELEV_CSV).set_index("point")["N_egm2008_m"]

# 17 x 23 cm (alto máximo de página; D27.12): columnas casi juntas y barras de
# color finas para que los paneles sean lo más grandes posible, como en el original
fig, axes = plt.subplots(3, 2, figsize=(COL2, 23 * CM), layout="constrained")
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
for ax, site, letter in zip(axes.flat, PANELS, "abcdef"):
    x, y = to_utm.transform(float(params[f"lon_{site}"]), float(params[f"lat_{site}"]))
    dem = VANT_DEM_DIR / dem_of[site]
    z, cell = dem_window(dem, x, y, WINDOW_M)
    z = z - geoid_n[site]                                  # elipsoidal -> m s.n.m. (EGM2008)
    rgba, o_ext = ortho_clip(site)
    assert np.allclose(o_ext, (x - WINDOW_M / 2, x + WINDOW_M / 2, y - WINDOW_M / 2, y + WINDOW_M / 2),
                       atol=0.05), site                   # recorte centrado en la baliza
    rgba[..., 3] *= ORTHO_ALPHA
    buf, _ = dem_window(dem, x, y, BUFFER_M)
    print(f"{site_label(site)}: {dem.name}, celda {cell:.2f} m, parche de z0 con dato "
          f"{100 * np.isfinite(buf).mean():.0f} %")

    vmin, vmax = np.nanpercentile(z, [2, 98])
    shade = LightSource(azdeg=315, altdeg=45).shade(
        np.where(np.isfinite(z), z, np.nanmedian(z)), cmap=plt.get_cmap(CMAP_DEM),
        blend_mode="soft", vert_exag=VERT_EXAG, dx=cell, dy=cell, vmin=vmin, vmax=vmax)
    shade[..., 3] = np.isfinite(z)
    extent = (x - WINDOW_M / 2, x + WINDOW_M / 2, y - WINDOW_M / 2, y + WINDOW_M / 2)
    ax.imshow(shade, extent=extent, interpolation="none", zorder=1)
    ax.imshow(rgba, extent=extent, interpolation="none", zorder=2)

    ax.add_patch(Rectangle((x - BUFFER_M / 2, y - BUFFER_M / 2), BUFFER_M, BUFFER_M,
                           fc="grey", alpha=0.35, ec="black", lw=0.8, zorder=4))
    ax.plot(x, y, "o", ms=5, mfc="white", mec="black", mew=1.1, zorder=5)
    x0, y0 = extent[0] + 0.07 * WINDOW_M, extent[2] + 0.06 * WINDOW_M
    ax.plot([x0, x0 + SCALE_M], [y0, y0], color="black", lw=2.5, solid_capstyle="butt", zorder=6)
    ax.text(x0 + SCALE_M / 2, y0 + 0.02 * WINDOW_M, f"{SCALE_M:.0f} m", ha="center",
            va="bottom", fontsize=7, path_effects=HALO, zorder=6)
    north_arrow(ax)
    ax.text(0.03, 0.97, f"({letter}) {site_label(site)}", transform=ax.transAxes, ha="left",
            va="top", fontsize=8, fontweight="bold", path_effects=HALO, zorder=7)
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

    cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=CMAP_DEM), ax=ax,
                      location="bottom", shrink=0.7, aspect=40, pad=0.01, fraction=0.04)
    cb.set_label("Elevation (m a.s.l.)", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    cb.locator = plt.MaxNLocator(4)
    cb.update_ticks()
save(fig, "figS12_vant_dem_z0_buffer")
