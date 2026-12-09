"""Постобработка: экспорт поля σz(x, y) на плоскости z = cfg.z_eval_m и расчёт интегральных метрик."""

from pathlib import Path
import numpy as np
from .config import ModelConfig
from .loads import _edge_window, compute_normalization_factor


def _surface_p_tire_strip(cfg: ModelConfig, xs: np.ndarray) -> np.ndarray:
    """Аналитический профиль поверхностного давления p_tire(x, 0) для расчёта эталона Sx_ref."""
    W, L = cfg.footprint_dims
    norm_area = compute_normalization_factor(cfg)
    p0_scale = cfg.wheel_load_N / norm_area

    dx = xs - cfg.x_wheel_m
    ux = dx / (W / 2.0)
    win = _edge_window(dx, W / 2.0) * _edge_window(np.zeros_like(xs), L / 2.0)

    if cfg.profile == "supergaussian":
        core = 0.35 + 0.65 * np.exp(-2.0 * (ux ** 4))
    elif cfg.profile == "uniform":
        core = np.ones_like(xs)
    elif cfg.profile == "double_peak":
        core = 0.45 + 0.55 * (1.0 - np.exp(-4.0 * (ux ** 2)))
    else:
        raise ValueError(f"Неизвестный профиль давления: {cfg.profile}")
    return p0_scale * win * core


def evaluate_plane_metrics(
    model,
    cfg: ModelConfig,
    run_dir: Path | None = None,
    half_win: float = 0.36,
    step: float = 0.004,
) -> dict:
    """Экспортирует -solid.sz на регулярной 2D-сетке z = cfg.z_eval_m и вычисляет метрики."""
    jm = model.java
    out_csv = (run_dir / "sz_plane.csv") if run_dir is not None else Path("sz_plane.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Настройка регулярной 2D-сетки экспорта в COMSOL
    x_min, x_max = cfg.x_wheel_m - half_win, cfg.x_wheel_m + half_win
    y_min, y_max = -half_win, half_win
    grid_x = f"range({x_min:.6f},{step:.6f},{x_max:.6f})"
    grid_y = f"range({y_min:.6f},{step:.6f},{y_max:.6f})"
    grid_z = f"{cfg.z_eval_m:.6f}"

    exp_tag = "exp_sz_plane"
    try:
        jm.result().export().remove(exp_tag)
    except Exception:
        pass

    exp = jm.result().export().create(exp_tag, "Data")
    exp.set("expr", ["-solid.sz"])
    exp.set("unit", ["Pa"])
    exp.set("location", "grid")
    exp.set("struct", "spreadsheet")
    exp.set("separator", ",")
    exp.set("gridx3", grid_x)
    exp.set("gridy3", grid_y)
    exp.set("gridz3", grid_z)
    exp.set("filename", str(out_csv.resolve()))
    exp.set("header", False)
    exp.run()

    # Чтение выгруженной таблицы: x, y, z, sz_Pa
    data = np.loadtxt(out_csv, delimiter=",", comments="%")
    if data.ndim == 1:
        data = data[None, :]
    x_vals = np.unique(np.round(data[:, 0], 6))
    y_vals = np.unique(np.round(data[:, 1], 6))
    nx, ny = len(x_vals), len(y_vals)

    # Сортировка по (y, x) для формирования 2D-матрицы SZ[iy, ix]
    order = np.lexsort((np.round(data[:, 0], 6), np.round(data[:, 1], 6)))
    sz_grid = data[order, 3].reshape(ny, nx)

    dx = float(x_vals[1] - x_vals[0]) if nx > 1 else step
    dy = float(y_vals[1] - y_vals[0]) if ny > 1 else step

    XX, YY = np.meshgrid(x_vals, y_vals)
    W, L = cfg.footprint_dims
    inside = (np.abs(XX - cfg.x_wheel_m) <= W / 2.0) & (np.abs(YY) <= L / 2.0)

    f_dep = float(np.sum(sz_grid) * dx * dy)
    f_dep_over_f = f_dep / cfg.wheel_load_N
    spread_pct = float(100.0 * (1.0 - np.sum(sz_grid[inside]) / np.sum(sz_grid)))

    iy0 = int(np.argmin(np.abs(y_vals)))
    ix0 = int(np.argmin(np.abs(x_vals - cfg.x_wheel_m)))
    sz_center_kpa = float(sz_grid[iy0, ix0] / 1e3)

    sx = float(np.sum(sz_grid[iy0, :]) * dx)
    p_strip = _surface_p_tire_strip(cfg, x_vals)
    sx_ref = float(np.sum(p_strip) * dx)
    k_sx = sx / sx_ref if sx_ref > 0 else float("nan")

    return {
        "cache_key": cfg.cache_key(),
        "mode": cfg.mode,
        "asphalt_law": cfg.asphalt_law,
        "T_C": cfg.T_C,
        "v_kmh": cfg.v_kmh,
        "footprint": cfg.footprint,
        "profile": cfg.profile,
        "z_eval_m": cfg.z_eval_m,
        "F_dep_over_F": round(f_dep_over_f, 5),
        "spread_pct": round(spread_pct, 3),
        "sz_center_kPa": round(sz_center_kpa, 2),
        "Sx_N_per_m": round(sx, 2),
        "Sx_ref_N_per_m": round(sx_ref, 2),
        "K_Sx": round(k_sx, 5),
    }