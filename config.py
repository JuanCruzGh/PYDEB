# -*- coding: utf-8 -*-
"""
config.py

Constantes, opciones del modelo y parámetros por sitio de PYDEB (versión
1.0.1). Todos los scripts leen los parámetros de este archivo.
"""
# =============================================================================
# UNIVERSAL CONSTANTS
# =============================================================================

CONSTANTS = {

    "g"      : 9.81,
    "k_vk"   : 0.41,
    "sigma"  : 5.67e-8,
    "Rgas"   : 8.31447,
    "Mair"   : 0.0289644,
    "p0"     : 101325,
    "T0"     : 288.15,
    "Lapse"  : 0.0065,
    "L_v"    : 2476000,
    "L_f"    : 334000,
    "L_s"    : 2.83e6,
    "rho_w"  : 999.7,
    "c_w"    : 4181.3,
    "c_ad"   : 1005,
    "rho_i"  : 915,
    "T_f"    : 0.0,

}

# =============================================================================
# MODEL SETTINGS
# =============================================================================

MODEL = {

    "timestep" : 3600,
    "z_a"      : 2.0,
    "range_"   : 0.5,
    "N"        : 10,

}

# =============================================================================
# SNOW PARAMETERS
# =============================================================================

SNOW = {

    "z_0_s"     : 0.00231,
    "albedo_s"  : 0.52,
    "epsilon_s" : 0.97,

}

# =============================================================================
# SITE PARAMETERS
# =============================================================================
# Valores congelados para la revisión (D20.1; 2026-11-18).
#   k_d, z_0_d : valor adoptado por sweep_parameters.py (barrido de la revisión del
#                2026-11-18, forzantes_v2 con nieve c1 >= 10 %, D9.5), regla
#                D19.3: menor RMSE entre las combinaciones aceptables (D19.2).
#                Fuente: outputs/sweep_parameters/barrido_detrito_k_z0_resumen_por_sitio.csv
#                y barrido_hielo_z0_resumen_por_sitio.csv (columnas k_opt, z0_opt).
#   albedo_i   : mediana satelital nov-abr del hielo (D19.5, albedo_estimation.py).
#   d          : espesor de detrito medido en campo (D15.1).
# =============================================================================

SITES = {

    "4400_DC": {

        "meteo_file" : "met_data_4400_DC.csv",

        # Debris thickness
        "d" : 0.53,   # medido en campo (± 0.025 m); D15.1

        # Debris parameters
        "z_0_d"     : 0.0151,   # D19.3
        "k_d"       : 0.9985,   # D19.3
        "rho_d"     : 2685,
        "c_d"       : 816,
        "epsilon_d" : 0.94,
        "albedo_d"  : 0.13,

    },

    "4500_T": {

        "meteo_file" : "met_data_4500_T.csv",

        "d" : 0.09,

        "z_0_d"     : 0.00812,  # D19.3 con k fijo (D19.6)
        "k_d"       : 0.9985,   # D19.6: k adoptado en 4400-DC
        "rho_d"     : 2685,
        "c_d"       : 816,
        "epsilon_d" : 0.94,
        "albedo_d"  : 0.13,

    },

    "4500_I": {

        "meteo_file" : "met_data_4500_I.csv",

        "d" : 0.0,

        "z_0_d"     : 0.0150,   # D19.3; sublimación 15 %
        "epsilon_i" : 0.97,
        "albedo_i"  : 0.32,     # mediana satelital nov-abr (D19.5)

    },


    "4500_DC": {

        "meteo_file" : "met_data_4500_DC.csv",

        # Debris thickness
        "d" : 0.68,

        # Debris parameters
        "z_0_d"     : 0.0052,   # D19.3; límite inferior del rango (P10)
        "k_d"       : 1.372,    # D19.3
        "rho_d"     : 2685,
        "c_d"       : 816,
        "epsilon_d" : 0.94,
        "albedo_d"  : 0.13,

    },

    "4600_T": {

        "meteo_file" : "met_data_4600_T.csv",

        "d" : 0.06,

        "z_0_d"     : 0.0841,   # D19.3 con k fijo (D19.6)
        "k_d"       : 0.9985,   # D19.6: k adoptado en 4400-DC
        "rho_d"     : 2685,
        "c_d"       : 816,
        "epsilon_d" : 0.94,
        "albedo_d"  : 0.13,

    },

    "4600_I": {

        "meteo_file" : "met_data_4600_I.csv",

        "d" : 0.0,

        "z_0_d"     : 0.103,    # D19.7: sin combinación aceptable; menor
                                # RMSE con sublimación <= 50 % (46 %). Valor efectivo,
                                # no una rugosidad física.
        "epsilon_i" : 0.97,
        "albedo_i"  : 0.36,     # mediana satelital nov-abr (D19.5)

    },

}