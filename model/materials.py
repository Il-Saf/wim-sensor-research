"""Законы материалов дорожной одежды: сигмоидальная мастер-кривая |E*(T, f)| и ПНСТ 542-2021."""

import math
from typing import Dict
from .config import ModelConfig

# Параметры экспериментальной сигмоидальной мастер-кривой Superpave HMA (Mix #1, US DOT / UDOT)
# log10|E*(ksi)| = delta + (alpha - delta) / (1 + exp(beta + gamma * log10(f_r)))
KSI_TO_PA = 6.894757e6
HMA_PARAMS = {
    "E_min_ksi": 2.6,
    "E_max_ksi": 3415.5,
    "beta": -1.020,
    "gamma": -0.490,
    "dEa_J_mol": 177905.0,
    "T_ref_C": 20.0,
    "R_gas": 8.314,
}

# Нормативные точки ПНСТ 542-2021 (для сравнительного режима --asphalt-law pnst), ГПа
PNST_T = [10.0, 20.0, 30.0, 40.0, 50.0]
PNST_E_GPA = [2.60, 1.40, 0.85, 0.40, 0.30]


def loading_frequency_hz(v_kmh: float, L_footprint_m: float, depth_m: float) -> float:
    """Характерная частота импульса нагружения f = v / (L + 2z), Гц."""
    v_ms = v_kmh / 3.6
    return v_ms / (L_footprint_m + 2.0 * abs(depth_m))


def asphalt_modulus_master_curve_pa(T_C: float, f_hz: float) -> float:
    """Динамический модуль плотного асфальтобетона |E*(T, f)| по сигмоиде MEPDG + Аррениус, Па."""
    p = HMA_PARAMS
    delta = math.log10(p["E_min_ksi"])
    alpha = math.log10(p["E_max_ksi"])
    log_aT = (p["dEa_J_mol"] / (2.303 * p["R_gas"])) * (
        1.0 / (T_C + 273.15) - 1.0 / (p["T_ref_C"] + 273.15)
    )
    log_fr = math.log10(max(f_hz, 1e-6)) + log_aT
    log_E_ksi = delta + (alpha - delta) / (1.0 + math.exp(p["beta"] + p["gamma"] * log_fr))
    return (10.0 ** log_E_ksi) * KSI_TO_PA


def asphalt_modulus_pnst_pa(T_C: float, f_hz: float, f_ref_hz: float = 60.0) -> float:
    """Модуль асфальтобетона по ПНСТ 542-2021 с экстраполяцией (для сравнения), Па."""
    if T_C <= PNST_T[0]:
        # Экспоненциальная экстраполяция вниз по наклону 10..20 °C
        slope = math.log(PNST_E_GPA[1] / PNST_E_GPA[0]) / (PNST_T[1] - PNST_T[0])
        E_ref_gpa = PNST_E_GPA[0] * math.exp(slope * (T_C - PNST_T[0]))
    elif T_C >= PNST_T[-1]:
        E_ref_gpa = PNST_E_GPA[-1]
    else:
        for i in range(len(PNST_T) - 1):
            if PNST_T[i] <= T_C <= PNST_T[i + 1]:
                t0, t1 = PNST_T[i], PNST_T[i + 1]
                e0, e1 = PNST_E_GPA[i], PNST_E_GPA[i + 1]
                E_ref_gpa = e0 + (e1 - e0) * (T_C - t0) / (t1 - t0)
                break
    n_T = 0.30 + 0.004 * (T_C - 20.0)
    return E_ref_gpa * 1e9 * ((f_hz / f_ref_hz) ** n_T)


def asphalt_poisson(T_C: float) -> float:
    """Коэффициент Пуассона асфальтобетона: плавный переход 0.25 (−20 °C) -> 0.40 (+50 °C)."""
    t_clamped = max(-20.0, min(50.0, T_C))
    return 0.25 + 0.15 * (t_clamped + 20.0) / 70.0


def get_road_materials(cfg: ModelConfig) -> Dict[str, Dict[str, float]]:
    """Возвращает словарь упругих параметров всех слоёв дорожной одежды."""
    _, L_m = cfg.footprint_dims
    f_top = loading_frequency_hz(cfg.v_kmh, L_m, abs(cfg.z_eval_m))
    f_bot = loading_frequency_hz(cfg.v_kmh, L_m, cfg.h_asph_top + cfg.h_asph_bot / 2.0)

    if cfg.asphalt_law == "master_curve":
        E_top = asphalt_modulus_master_curve_pa(cfg.T_C, f_top)
        E_bot = asphalt_modulus_master_curve_pa(cfg.T_C, f_bot)
    elif cfg.asphalt_law == "pnst":
        E_top = asphalt_modulus_pnst_pa(cfg.T_C, f_top)
        E_bot = asphalt_modulus_pnst_pa(cfg.T_C, f_bot)
    else:
        raise ValueError(f"Неизвестный закон асфальта: {cfg.asphalt_law}")

    nu_asph = asphalt_poisson(cfg.T_C)
    return {
        "asph_top": {"E": E_top, "nu": nu_asph, "rho": 2400.0, "f_hz": f_top},
        "asph_bot": {"E": E_bot, "nu": nu_asph, "rho": 2350.0, "f_hz": f_bot},
        "base":     {"E": 0.30e9, "nu": 0.35, "rho": 2100.0},
        "subgrade": {"E": 0.06e9, "nu": 0.40, "rho": 1900.0},
    }
