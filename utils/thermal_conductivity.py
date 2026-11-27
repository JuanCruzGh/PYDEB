# -*- coding: utf-8 -*-
"""
thermal_conductivity.py

Conductividad térmica del detrito (k) a partir de los perfiles de temperatura
de los HOBO de 4400-DC y 4500-DC, por el método de amplitud (Horton et al.,
1983): el cálculo de k que usa el manuscrito (sección S9 del suplemento) y que
da los percentiles de k de sweep_parameters_range.csv.

Método
    La semiamplitud diaria A = (Tmax - Tmin) / 2 decae con la profundidad z
    (solución de la ecuación del calor para un semiespacio homogéneo con
    temperatura de superficie sinusoidal; Horton et al., 1983, Ecs. 3-6):
        A(z) = A0 exp(-z / delta)
    Ajustando ln(A) contra z se obtiene delta (profundidad de amortiguamiento),
    y de ella la difusividad y la conductividad:
        kappa = (omega / 2) delta^2,   omega = 2 pi / 86400 s
        k     = rho_d c_d kappa
    Horton et al. (1983, Ec. 6) usan el cociente de amplitudes entre dos
    profundidades; acá se ajustan todas las profundidades válidas a la vez
    (con dos profundidades se obtiene el mismo valor). La selección de días y
    los filtros de abajo son propios de este trabajo.

Referencia
    Horton, R., Wierenga, P. J., and Nielsen, D. R.: Evaluation of methods for
    determining the apparent thermal diffusivity of soil near the surface,
    Soil Sci. Soc. Am. J., 47, 25-32,
    https://doi.org/10.2136/sssaj1983.03615995004700010005x, 1983.

Selección y filtros
    - Sensores con A > A_MIN (0.5 °C, del orden del error del termistor).
    - Días cuya amplitud máxima del perfil cae entre los percentiles P_LOW y
      P_HIGH (60-75) de todos los días: señal suficiente sin conducción muy
      forzada.
    - Perfiles con al menos N_SENSORS_MIN (4) sensores, pendiente negativa y
      R² >= R2_MIN (0.80).
    - Filtro físico de la difusividad: KAPPA_MIN a KAPPA_MAX.

Datos
    HOBO_HS_ALL.csv (seis termistores cada 10 cm, 0-50 cm, cada 30 min). Se
    excluyen los días antes de la instalación, ±2 días alrededor de la
    revisita y desde la extracción; ambos sitios se recortan a la última fecha
    del sensor de superficie de 4400-DC.

Salidas (outputs/thermal_conductivity/)
    thermal_conductivity_k_por_dia.csv       k, kappa, delta y ajuste por día y sitio
    thermal_conductivity_k_estadisticos.csv  media, mediana, desvío y P5-P95 por sitio
    thermal_conductivity_k_boxplot.png/.pdf  distribución de k por sitio
"""

# %% 0. CONFIGURACIÓN
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
HOBO_CSV = os.path.join(ROOT, "datasets", "HOBO_HS_ALL.csv")
OUT_DIR = os.path.join(ROOT, "outputs", "thermal_conductivity")
os.makedirs(OUT_DIR, exist_ok=True)

# Fechas de intervención por sitio: instalación, revisita y extracción
INSTALL   = {"4400-dc": "2023-02-23", "4500-dc": "2023-02-22"}
REVISIT   = {"4400-dc": "2024-02-17", "4500-dc": "2024-02-18"}
EXTRACT   = {"4400-dc": "2025-02-05", "4500-dc": "2025-02-05"}
REVISIT_DAYS = 2           # se excluyen +- días alrededor de la revisita

# Propiedades del detrito (las mismas que config.py)
SITE_PARAMS = {
    "4400-dc": {"rho_d": 2685, "c_d": 816},   # kg m-3, J kg-1 K-1
    "4500-dc": {"rho_d": 2685, "c_d": 816},
}

# Parámetros del método
P_LOW         = 60         # percentil inferior de la amplitud máxima diaria
P_HIGH        = 75         # percentil superior
A_MIN         = 0.5        # °C, amplitud mínima por sensor
N_SENSORS_MIN = 4          # sensores mínimos por perfil
R2_MIN        = 0.80       # R² mínimo del ajuste ln(A) vs z
KAPPA_MIN     = 1e-7       # m2 s-1, difusividad mínima física
KAPPA_MAX     = 5e-6       # m2 s-1, difusividad máxima física
OMEGA         = 2 * np.pi / 86400.0   # rad s-1, frecuencia diurna


# %% 1. DATOS HOBO
hobo = pd.read_csv(HOBO_CSV)
hobo['datetime'] = pd.to_datetime(
    hobo['Fecha/hora (Argentina Standard Time)'].astype(str).str.strip(), errors='coerce')
hobo['date'] = pd.to_datetime(hobo['datetime'].dt.date)
print(f"Registros: {len(hobo)} | sin fecha: {int(hobo['datetime'].isna().sum())} | "
      f"{hobo['datetime'].min()} a {hobo['datetime'].max()}")

exclude = pd.Series(False, index=hobo.index)
for site in INSTALL:
    s = hobo['site'] == site
    rev = pd.Timestamp(REVISIT[site])
    exclude |= s & (hobo['date'] < pd.Timestamp(INSTALL[site]))
    exclude |= s & hobo['date'].between(rev - pd.Timedelta(days=REVISIT_DAYS),
                                        rev + pd.Timedelta(days=REVISIT_DAYS))
    exclude |= s & (hobo['date'] >= pd.Timestamp(EXTRACT[site]))
hobo = hobo[~exclude].reset_index(drop=True)
print(f"Tras excluir instalación, revisita y extracción: {len(hobo)} registros")

# Ambos sitios hasta la última fecha del sensor de superficie de 4400-DC
last_date = hobo.loc[(hobo['site'] == '4400-dc') & (hobo['depth'] == 0), 'date'].max()
PROFILES = {}
for site in SITE_PARAMS:
    d = hobo[(hobo['site'] == site) & (hobo['date'] <= last_date)].copy()
    d['z_m'] = d['depth'].astype(int) / 100.0          # m, positivo hacia abajo
    PROFILES[site] = d
    print(f"{site}: {len(d)} registros | profundidades (cm): "
          f"{sorted(d['depth'].astype(int).unique())}")


# %% 2. MÉTODO DE AMPLITUD (HORTON ET AL., 1983)
def daily_amplitude(df):
    """Semiamplitud diaria A por profundidad; solo sensores con A > A_MIN."""
    amp = (df.groupby(['date', 'z_m'])['temperature'].agg(Tmax='max', Tmin='min')
           .reset_index())
    amp['A'] = (amp['Tmax'] - amp['Tmin']) / 2.0
    return amp[amp['A'] > A_MIN].copy()


def select_days(amp):
    """Días cuya amplitud máxima del perfil está entre P_LOW y P_HIGH."""
    daily_max = amp.groupby('date')['A'].max()
    lo, hi = np.percentile(daily_max, [P_LOW, P_HIGH])
    days = daily_max[(daily_max >= lo) & (daily_max <= hi)].index
    print(f"  Amplitud máxima del perfil: P{P_LOW} = {lo:.2f} °C, P{P_HIGH} = {hi:.2f} °C "
          f"| días seleccionados: {len(days)}")
    return days


def fit_damping(amp_sel):
    """Ajuste ln(A) = ln(A0) - z / delta por día; aplica los filtros del perfil."""
    rows = []
    for date, g in amp_sel.groupby('date'):
        if len(g) < N_SENSORS_MIN:
            continue
        g = g.sort_values('z_m')
        res = linregress(g['z_m'].to_numpy(), np.log(g['A'].to_numpy()))
        if res.slope >= 0 or res.rvalue ** 2 < R2_MIN:
            continue
        rows.append({'date': date, 'delta_m': -1.0 / res.slope, 'r2': res.rvalue ** 2,
                     'slope': res.slope, 'slope_se': res.stderr, 'n_sensors': len(g)})
    print(f"  Perfiles con ajuste válido: {len(rows)}")
    return pd.DataFrame(rows)


def conductivity(df_delta, rho_d, c_d):
    """Difusividad y conductividad por día, con el filtro físico de kappa."""
    df = df_delta.copy()
    df['kappa'] = (OMEGA / 2.0) * df['delta_m'] ** 2
    df = df[(df['kappa'] >= KAPPA_MIN) & (df['kappa'] <= KAPPA_MAX)].copy()
    df['k'] = rho_d * c_d * df['kappa']
    print(f"  Días tras el filtro de kappa: {len(df)}")
    return df


def amplitude_method(df_site, site, rho_d, c_d):
    """k por día de un sitio (DataFrame vacío si ningún perfil pasa los filtros)."""
    print(f"\n{'=' * 60}\n  Método de amplitud: {site} "
          f"(rho_d = {rho_d} kg m-3, c_d = {c_d} J kg-1 K-1)\n{'=' * 60}")
    amp = daily_amplitude(df_site)
    amp_sel = amp[amp['date'].isin(select_days(amp))]
    surf = amp_sel.loc[amp_sel.groupby('date')['A'].idxmax(), 'z_m'] * 100
    print(f"  Sensor con la amplitud máxima del perfil (cm): "
          f"{surf.value_counts().sort_index().to_dict()}")
    df_delta = fit_damping(amp_sel)
    if df_delta.empty:
        return df_delta
    df_k = conductivity(df_delta, rho_d, c_d)
    df_k.insert(0, 'site', site)
    return df_k


# %% 3. RESULTADOS
k_days = pd.concat([amplitude_method(PROFILES[s], s, **SITE_PARAMS[s]) for s in SITE_PARAMS],
                   ignore_index=True)
q = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
stats = (k_days.groupby('site')['k']
         .agg(n='size', media='mean', desvio='std',
              **{f"P{int(p * 100):02d}": (lambda x, p=p: x.quantile(p)) for p in q})
         .reset_index())
stats = stats.rename(columns={"P50": "mediana"})
stats['kappa_mediana'] = k_days.groupby('site')['kappa'].median().to_numpy()

k_days.to_csv(os.path.join(OUT_DIR, "thermal_conductivity_k_por_dia.csv"), index=False)
stats.to_csv(os.path.join(OUT_DIR, "thermal_conductivity_k_estadisticos.csv"), index=False)
print("\nConductividad térmica k (W m-1 K-1) por sitio")
print(stats.to_string(index=False, float_format="%.3f"))

# Distribución de k por sitio: caja (sin valores extremos) y puntos por día
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
sites = list(SITE_PARAMS)
fig, ax = plt.subplots(figsize=(3.35, 4.0), dpi=300)
bp = ax.boxplot([k_days.loc[k_days['site'] == s, 'k'].to_numpy() for s in sites],
                widths=0.42, showfliers=False, patch_artist=True)
for i in range(len(sites)):
    bp['boxes'][i].set(facecolor='none', edgecolor='#333333', linewidth=1.4, alpha=0.65)
    for part in ('whiskers', 'caps'):
        for line in bp[part][2 * i:2 * i + 2]:
            line.set(color='#333333', linewidth=1.2, alpha=0.65)
    bp['medians'][i].set(color='#333333', linewidth=2.2, alpha=0.9)
rng = np.random.default_rng(42)
for i, (s, col) in enumerate(zip(sites, ['#4e7fa6', '#c0714f'])):
    y = k_days.loc[k_days['site'] == s, 'k'].to_numpy()
    ax.scatter(rng.normal(i + 1, 0.045, len(y)), y, s=16, color=col, alpha=0.35,
               edgecolors='none', zorder=3)
ax.set_xticks(np.arange(1, len(sites) + 1))
ax.set_xticklabels([s.upper() for s in sites])
ax.set_ylabel(r"Thermal conductivity $k$ (W m$^{-1}$ K$^{-1}$)")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "thermal_conductivity_k_boxplot.png")
plt.savefig(path, dpi=300)
plt.savefig(path.replace('.png', '.pdf'))
plt.show()
print(f"Figura: {path}")
