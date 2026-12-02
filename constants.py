M_E_MEV = 0.51099895
M_P_MEV = 938.272088
R_E_COMPTON_FM = 386.159268
R_P_CHARGE_FM = 0.841
R_P_COMPTON_FM = 0.2103089
E_SCHWINGER_VM = 1.323e18
CHI_BUCKLING_CRIT = 1.0

DEFAULT_MEDIUM = {
    "alpha_nl": 1.0e-4,
    "gamma_nl": 0.12194,
    "beta_nl": 1.0,
    "eta_visc": 0.02512,
    "delta_pack": 26.2248,
}

# Калиброванная константа связи из Препринта I: xi = G / c^2 (в м/кг) и перевод в кпк / M_sun
XI_G_OVER_C2_M_KG = 7.425915e-28
KPC_IN_M = 3.085677581e19
M_SUN_KG = 1.98847e30
XI_G_OVER_C2_KPC_MSUN = XI_G_OVER_C2_M_KG * M_SUN_KG / KPC_IN_M  # ~ 4.785e-17 кпк / M_sun

# Характерная плотность энергии в единицах M_sun / кпк^3 для нормировки поля
RHO_VIRGO_NORM_MSUN_KPC3 = 3.5e4


HBAR_C_MEV_FM = 197.3269804
R_CORE_VAC_FM = 0.841
L_VAC_FM = 1.0


# Явный физический шаг по времени на один подшаг траектории (в условных единицах времени среды)
DT_STEP = 0.5
SUBSTEPS_PER_FRAME = 500000
