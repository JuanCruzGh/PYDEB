# -*- coding: utf-8 -*-
"""
tables_main_manuscript.py

Tablas del manuscrito principal que se arman directamente de los archivos del
modelo, para que nunca difieran de lo que se corrió.

  Tabla 3  Parámetros del modelo por sitio y de la nieve, leídos de
           PYDEB_rev1/config.py, con la fuente de cada valor.
  Tabla 4  k y z0 optimizados y medidos, rangos aceptables, RMSE contra las
           balizas y efecto en la ablación, leídos de la salida de
           equifinality_ablation_effect.py (no simula).

Formato de los valores
  - espesor del detrito: 2 decimales (m);
  - z0: 3 cifras significativas en la Tabla 3 y 3 decimales en la Tabla 4 (m);
  - k: 2 decimales (W m-1 K-1);
  - densidad y calor específico: enteros; emisividad y albedo: 2 decimales;
  - RMSE: 3 decimales (m w.e.); Δabl: entero (%).

Fuentes de la Tabla 3 (notas al pie). Todo lo que sale de este estudio lleva
la misma nota; cómo se obtuvo cada valor se describe en la metodología:
  a  este estudio: espesor medido; k y z0 calibrados contra las balizas (k de
     los sitios T fijado en el de 4400-DC; z0 de 4600-I efectivo); albedo del
     hielo satelital
  b  Reid y Brock (2010): emisividad del hielo
  c  Brock et al. (2010): albedo y emisividad del detrito
  d  Melo-Velasco et al. (2025): densidad y calor específico del detrito
  e  Fyffe et al. (2014): albedo, z0 y emisividad de la nieve

Celdas
    0. Configuración.
    1. Tabla 3.
    2. Tabla 4 (correr antes equifinality_ablation_effect.py).

Salidas (outputs/tables_main_manuscript/):
    tabla3_parametros.csv          formato del manuscrito (valor + letra de la fuente)
    tabla3_parametros_valores.csv  valores numéricos sin formato
    tabla3_notas.txt               notas al pie
    tabla4_parametros.csv          Tabla 4 con el formato del manuscrito
"""

# %% 0. CONFIGURACIÓN
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # carpeta del paquete
PYDEB_DIR = os.path.join(ROOT, "scripts", "PYDEB_rev1")
OUT_DIR   = os.path.join(ROOT, "outputs", "tables_main_manuscript")
os.makedirs(OUT_DIR, exist_ok=True)

if PYDEB_DIR in sys.path:
    sys.path.remove(PYDEB_DIR)
sys.path.insert(0, PYDEB_DIR)
sys.modules.pop("config", None)
from config import SITES, SNOW                               # noqa: E402

ORDER = ["4400_DC", "4500_DC", "4500_T", "4600_T", "4500_I", "4600_I"]
DEBRIS = [s for s in ORDER if SITES[s]["d"] > 0]
ICE = [s for s in ORDER if SITES[s]["d"] == 0]
K_FROM = {"4500_T": "4400_DC", "4600_T": "4400_DC"}          # D19.6 (control)

NOTES = {
    "a": "This study.",
    "b": "Reid and Brock (2010).",
    "c": "Brock et al. (2010).",
    "d": "Melo-Velasco et al. (2025).",
    "e": "Fyffe et al. (2014).",
}


# %% 1. TABLA 3
def sig3(v):
    """3 cifras significativas, conservando los ceros finales (0.0150, 0.00520)."""
    return f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}"


def cell(value, fmt, note):
    return f"{fmt(value)} {note}" if note else fmt(value)


f2 = lambda v: f"{v:.2f}"
f0 = lambda v: f"{v:.0f}"
rows, values = [], []


def add(name, unit, per_site, snow=None):
    """per_site: {sitio: (valor, formato, nota)}; snow: (valor, formato, nota) o None."""
    row = {"Parameter": name}
    for s in ORDER:
        v = per_site.get(s)
        row[s.replace("_", "-")] = "–" if v is None else cell(*v)
        values.append({"parameter": name, "site": s, "value": None if v is None else v[0]})
    row["Snow"] = "–" if snow is None else cell(*snow)
    values.append({"parameter": name, "site": "snow", "value": None if snow is None else snow[0]})
    row["Unit"] = unit
    rows.append(row)


add("Debris thickness", "m",
    {s: (SITES[s]["d"], f2, "a") if s in DEBRIS else (SITES[s]["d"], f0, "") for s in ORDER})
add("Aerodynamic roughness length", "m",
    {s: (SITES[s]["z_0_d"], sig3, "a") for s in ORDER},
    (SNOW["z_0_s"], lambda v: f"{v:.4f}", "e"))           # 0.0023 (D27.15)
add("Thermal conductivity", "W m⁻¹ K⁻¹",
    {s: (SITES[s]["k_d"], f2, "a") for s in DEBRIS})
add("Bulk density", "kg m⁻³", {s: (SITES[s]["rho_d"], f0, "d") for s in DEBRIS})
add("Specific heat capacity", "J kg⁻¹ K⁻¹", {s: (SITES[s]["c_d"], f0, "d") for s in DEBRIS})
add("Emissivity", "–",
    {**{s: (SITES[s]["epsilon_d"], f2, "c") for s in DEBRIS},
     **{s: (SITES[s]["epsilon_i"], f2, "b") for s in ICE}},
    (SNOW["epsilon_s"], f2, "e"))
add("Albedo", "–",
    {**{s: (SITES[s]["albedo_d"], f2, "c") for s in DEBRIS},
     **{s: (SITES[s]["albedo_i"], f2, "a") for s in ICE}},
    (SNOW["albedo_s"], f2, "e"))

# Control: los sitios T usan el k de 4400-DC (D19.6)
for s, src in K_FROM.items():
    assert SITES[s]["k_d"] == SITES[src]["k_d"], f"{s}: k distinto del de {src}"

TABLE3 = pd.DataFrame(rows)
TABLE3.to_csv(os.path.join(OUT_DIR, "tabla3_parametros.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(values).to_csv(os.path.join(OUT_DIR, "tabla3_parametros_valores.csv"), index=False)
used = sorted({n for v in TABLE3.drop(columns=["Parameter", "Unit"]).to_numpy().ravel()
               for n in str(v).split(" ")[-1].split(",") if n in NOTES})
with open(os.path.join(OUT_DIR, "tabla3_notas.txt"), "w", encoding="utf-8") as fh:
    fh.write(" ".join(f"({n}) {NOTES[n]}" for n in used) + "\n")

pd.set_option("display.width", 200)
print("Tabla 3 (config.py):")
print(TABLE3.to_string(index=False))
print("\nNotas: " + " ".join(f"({n}) {NOTES[n]}" for n in used))
print(f"\nGuardado en {OUT_DIR}")


# %% 2. TABLA 4
# Lee la salida de equifinality_ablation_effect.py (no simula): k y z0
# optimizados (config.py), medianas medidas, rangos aceptables del barrido,
# RMSE contra las balizas (período de cada baliza) y Δabl en los años
# hidrológicos 2023/24 y 2024/25. Sitios T: k fijo en el de 4400-DC.
# 4600-I: sin combinación aceptable.
TABLE4_CSV = os.path.join(ROOT, "outputs", "sweep_parameters",
                          "tabla4_parametros_optimizados_vs_medidos.csv")
T4_NOTES = {"a": "4500-T and 4600-T have no debris temperature profiles and use "
                 "the measured k of 4400-DC."}

tab4 = pd.read_csv(TABLE4_CSV).set_index("site").loc[ORDER]

# Control: la Tabla 4 tiene que estar hecha con los parámetros de config.py
for s in ORDER:
    assert np.isclose(tab4.at[s, "z0_opt"], SITES[s]["z_0_d"]), \
        f"{s}: z0_opt de la Tabla 4 distinto de config.py; volver a correr equifinality_ablation_effect.py"
    if SITES[s]["d"] > 0:
        assert np.isclose(tab4.at[s, "k_opt"], SITES[s]["k_d"]), \
            f"{s}: k_opt de la Tabla 4 distinto de config.py; volver a correr equifinality_ablation_effect.py"


def num(x, nd, sign=False):
    """Número con nd decimales y signo menos tipográfico (−); NaN -> '–'."""
    if pd.isna(x):
        return "–"
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", "−")


def rng(lo, hi, nd):
    return "–" if pd.isna(lo) else f"{num(lo, nd)}–{num(hi, nd)}"


HEADERS = ["Site", "k_opt (W m-1 K-1)", "k_meas^a (W m-1 K-1)", "k range (W m-1 K-1)",
           "z0_opt (m)", "z0_meas (m)", "z0 range (m)", "RMSE_opt (m w.e.)",
           "RMSE_meas (m w.e.)", "Δabl (%)"]

body = []
for s, r in tab4.iterrows():
    k_fixed = isinstance(r["k_fijo_de"], str) and r["k_fijo_de"] != ""
    body.append([
        s.replace("_", "-"),
        num(r["k_opt"], 2),
        num(r["k_meas"], 2),
        f"fixed ({r['k_fijo_de'].replace('_', '-')})" if k_fixed
        else rng(r["k_acc_min"], r["k_acc_max"], 2),
        num(r["z0_opt"], 3),
        num(r["z0_meas"], 3),
        rng(r["z0_acc_min"], r["z0_acc_max"], 3) if bool(r["opt_aceptable"])
        else "no acceptable combination",
        num(r["rmse_opt"], 3),
        num(r["rmse_meas"], 3),
        num(r["delta_abl_pct"], 0, sign=True),
    ])
TABLE4 = pd.DataFrame(body, columns=HEADERS)
TABLE4.to_csv(os.path.join(OUT_DIR, "tabla4_parametros.csv"), index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("Tabla 4 (equifinality_ablation_effect.py):")
print(TABLE4.to_string(index=False))
print("\nNotas: " + " ".join(f"({n}) {t}" for n, t in T4_NOTES.items()))
print(f"\nGuardado: {os.path.join(OUT_DIR, 'tabla4_parametros.csv')}")
