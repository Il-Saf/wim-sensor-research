"""Законы материалов: мастер-кривая асфальта |E*(T, f)|, ПНСТ, homogeneous, компаунд PU200 и датчик."""

import math
from typing import Dict
from .config import ModelConfig

KSI_TO_PA = 6.894757e6
HMA_PARAMS = {
    "E_min_ksi": 2.6, "E_max_ksi": 3415.5,
    "beta": -1.020, "gamma": -0.490,
    "dEa_J_mol": 177905.0, "T_ref_C": 20.0, "R_gas": 8.314,
}
PNST_T = [10.0, 20.0, 30.0, 40.0, 50.0]
PNST_E_GPA = [2.60, 1.40, 0.85, 0.40, 0.30]


def loading_frequency_hz(v_kmh: float, L_footprint_m: float, depth_m: float) -> float:
    return (v_kmh / 3.6) / (L_footprint_m + 2.0 * abs(depth_m))


def asphalt_modulus_master_curve_pa(T_C: float, f_hz: float) -> float:
    p = HMA_PARAMS
    delta, alpha = math.log10(p["E_min_ksi"]), math.log10(p["E_max_ksi"])
    log_aT = (p["dEa_J_mol"] / (2.303 * p["R_gas"])) * (1.0 / (T_C + 273.15) - 1.0 / (p["T_ref_C"] + 273.15))
    log_fr = math.log10(max(f_hz, 1e-6)) + log_aT
    return (10.0 ** (delta + (alpha - delta) / (1.0 + math.exp(p["beta"] + p["gamma"] * log_fr)))) * KSI_TO_PA


def asphalt_modulus_pnst_pa(T_C: float, f_hz: float, f_ref_hz: float = 60.0) -> float:
    if T_C <= PNST_T[0]:
        slope = math.log(PNST_E_GPA[1] / PNST_E_GPA[0]) / (PNST_T[1] - PNST_T[0])
        E_ref_gpa = PNST_E_GPA[0] * math.exp(slope * (T_C - PNST_T[0]))
    elif T_C >= PNST_T[-1]:
        E_ref_gpa = PNST_E_GPA[-1]
    else:
        for i in range(len(PNST_T) - 1):
            if PNST_T[i] <= T_C <= PNST_T[i + 1]:
                E_ref_gpa = PNST_E_GPA[i] + (PNST_E_GPA[i + 1] - PNST_E_GPA[i]) * (T_C - PNST_T[i]) / (PNST_T[i + 1] - PNST_T[i])
                break
    return E_ref_gpa * 1e9 * ((f_hz / f_ref_hz) ** (0.30 + 0.004 * (T_C - 20.0)))


def asphalt_poisson(T_C: float) -> float:
    t = max(-20.0, min(50.0, T_C))
    return 0.25 + 0.15 * (t + 20.0) / 70.0


def grout_pu200_props(T_C: float) -> Dict[str, float]:
    """Логистическая модель заливочного компаунда PU200 (0.24–1.69 ГПа)."""
    E_min, E_max, Tg, dT = 0.20, 2.20, -5.0, 14.0
    E_gpa = E_min + (E_max - E_min) / (1.0 + math.exp((T_C - Tg) / dT))
    t = max(-20.0, min(50.0, T_C))
    nu = 0.37 + 0.07 * (t + 20.0) / 70.0
    return {"E": E_gpa * 1e9, "nu": nu, "rho": 1350.0}


def get_road_materials(cfg: ModelConfig) -> Dict[str, Dict[str, float]]:
    if cfg.asphalt_law == "homogeneous":
        mats = {k: {"E": 1.0e9, "nu": 0.35, "rho": 2400.0, "f_hz": 0.0} for k in ("asph_top", "asph_bot", "base", "subgrade")}
    else:
        _, L_m = cfg.footprint_dims
        f_top = loading_frequency_hz(cfg.v_kmh, L_m, abs(cfg.z_eval_m))
        f_bot = loading_frequency_hz(cfg.v_kmh, L_m, cfg.h_asph_top + cfg.h_asph_bot / 2.0)
        fn = asphalt_modulus_master_curve_pa if cfg.asphalt_law == "master_curve" else asphalt_modulus_pnst_pa
        nu_a = asphalt_poisson(cfg.T_C)
        mats = {
            "asph_top": {"E": fn(cfg.T_C, f_top), "nu": nu_a, "rho": 2400.0, "f_hz": f_top},
            "asph_bot": {"E": fn(cfg.T_C, f_bot), "nu": nu_a, "rho": 2350.0, "f_hz": f_bot},
            "base":     {"E": 0.30e9, "nu": 0.35, "rho": 2100.0},
            "subgrade": {"E": 0.06e9, "nu": 0.40, "rho": 1900.0},
        }
    if cfg.mode in ("buried_full", "buried_segmented"):
        g = grout_pu200_props(cfg.T_C)
        g["E"] *= cfg.grout_scale
        if cfg.nu_grout >= 0.0:
            g["nu"] = cfg.nu_grout
        mats["grout"] = g
        mats["sensor"] = {"E": cfg.E_sensor, "nu": 0.34, "rho": 2600.0}
    return mats
