"""
model/postprocess.py — Извлечение метрик напряжения, баланса сил, K_Sx
и посегментного отклика датчиков через нативный экспорт COMSOL Data Export.
Совместим с main.py, verification_road_model.py и analysis_road_sensors_model.py.
"""
from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np
from .config import ModelConfig
from .loads import _edge_window, compute_normalization_factor


def _compute_surface_Sx_ref(cfg: ModelConfig, step: float = 0.001) -> float:
    """Точный линейный интеграл поверхностного давления p_tire(x, y=0) по x."""
    W, L = cfg.footprint_dims
    norm_area = compute_normalization_factor(cfg)
    p0_scale = cfg.wheel_load_N / norm_area

    xs = np.arange(-W / 2.0 - 0.01, W / 2.0 + 0.01 + step, step)
    ux = xs / (W / 2.0)
    win = _edge_window(xs, W / 2.0) * _edge_window(np.zeros_like(xs), L / 2.0)

    if cfg.profile == "supergaussian":
        p_line = p0_scale * win * (0.35 + 0.65 * np.exp(-2.0 * ux ** 4))
    elif cfg.profile == "uniform":
        p_line = p0_scale * win
    elif cfg.profile == "double_peak":
        p_line = p0_scale * win * (0.45 + 0.55 * (1.0 - np.exp(-4.0 * ux ** 2)))
    else:
        raise ValueError(f"Неизвестный профиль давления: {cfg.profile}")

    return float(np.trapezoid(p_line, xs))


def _export_grid(jm, tag: str, gx: str, gy: str, gz: str, out_csv: Path) -> np.ndarray:
    """Выполняет экспорт -solid.sz на регулярной сетке из COMSOL в CSV."""
    try:
        jm.result().export().remove(tag)
    except Exception:
        pass
    exp = jm.result().export().create(tag, "Data")
    exp.set("expr", ["-solid.sz"])
    exp.set("unit", ["Pa"])
    exp.set("location", "grid")
    exp.set("struct", "spreadsheet")
    exp.set("separator", ",")
    exp.set("gridx3", gx)
    exp.set("gridy3", gy)
    exp.set("gridz3", gz)
    exp.set("filename", str(out_csv.resolve()))
    exp.set("header", False)
    exp.run()
    return np.loadtxt(out_csv, delimiter=",", comments="%")


def evaluate_plane_metrics(model, cfg: ModelConfig, run_dir: Path | None = None, z_eval: float | None = None) -> dict:
    """
    Извлекает метрики на глубине z_eval (по умолчанию cfg.z_eval_m = -0.019 м):
      - F_dep_over_F, spread_pct (по 2D-сетке ±0.36 м вокруг x_wheel_m)
      - Sx_N_per_m, Sx_ref_N_per_m, K_Sx, sz_center_kPa (по линии y = 0 с шагом 2 мм)
      - для buried_segmented: Sx_seg1..Sx_seg6 и K_Sx_segments
    """
    if z_eval is None:
        z_eval = cfg.z_eval_m

    jm = model.java
    xw = cfg.x_wheel_m
    W, L = cfg.footprint_dims
    half_w = 0.36

    tmp_ctx = None
    if run_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory()
        work_dir = Path(tmp_ctx.name)
    else:
        work_dir = Path(run_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. 2D-сетка для F_dep и spread_pct
        plane_csv = work_dir / "sz_plane.csv"
        gx = f"range({xw - half_w:.4f},0.006,{xw + half_w:.4f})"
        gy = f"range({-half_w:.4f},0.006,{half_w:.4f})"
        gz = f"{z_eval:.6f}"
        data2d = _export_grid(jm, "exp_sz_plane", gx, gy, gz, plane_csv)

        xs_u = np.unique(np.round(data2d[:, 0], 6))
        ys_u = np.unique(np.round(data2d[:, 1], 6))
        nx, ny = len(xs_u), len(ys_u)
        # Сортируем по (x, y) для надёжного reshape
        order = np.lexsort((np.round(data2d[:, 1], 6), np.round(data2d[:, 0], 6)))
        sz_grid = np.maximum(data2d[order, 3].reshape(nx, ny), 0.0)

        F_dep = float(np.trapezoid(np.trapezoid(sz_grid, ys_u, axis=1), xs_u, axis=0))
        F_dep_over_F = F_dep / cfg.wheel_load_N

        XX, YY = np.meshgrid(xs_u, ys_u, indexing="ij")
        outside = (np.abs(XX - xw) > W / 2.0) | (np.abs(YY) > L / 2.0)
        F_out = float(np.trapezoid(np.trapezoid(np.where(outside, sz_grid, 0.0), ys_u, axis=1), xs_u, axis=0))
        spread_pct = 100.0 * F_out / F_dep if F_dep > 0 else 0.0

        # 2. Мелкая 1D-линия вдоль оси датчика y = 0 (шаг 2 мм) для точного S_x и сегментов
        line_csv = work_dir / "sz_line_y0.csv"
        x_min = min(xw - half_w, -0.65)
        x_max = max(xw + half_w, 0.65)
        data1d = _export_grid(jm, "exp_sz_line", f"range({x_min:.4f},0.002,{x_max:.4f})", "0", gz, line_csv)
        order1 = np.argsort(data1d[:, 0])
        xl = data1d[order1, 0]
        sz_l = np.maximum(data1d[order1, 3], 0.0)

        win_mask = (xl >= xw - half_w - 1e-6) & (xl <= xw + half_w + 1e-6)
        Sx = float(np.trapezoid(sz_l[win_mask], xl[win_mask]))
        Sx_ref = _compute_surface_Sx_ref(cfg)
        K_Sx = Sx / Sx_ref if Sx_ref > 0 else 0.0
        sz_center_kPa = float(np.interp(xw, xl, sz_l) / 1e3)

        res = {
            "cache_key": cfg.cache_key(),
            "mode": cfg.mode,
            "asphalt_law": cfg.asphalt_law,
            "T_C": cfg.T_C,
            "v_kmh": cfg.v_kmh,
            "footprint": cfg.footprint,
            "profile": cfg.profile,
            "E_sensor_GPa": round(cfg.E_sensor / 1e9, 2),
            "x_wheel_m": round(xw, 4),
            "z_eval_m": z_eval,
            "F_dep_over_F": round(F_dep_over_F, 5),
            "spread_pct": round(spread_pct, 3),
            "sz_center_kPa": round(sz_center_kPa, 2),
            "Sx_N_per_m": round(Sx, 2),
            "Sx_ref_N_per_m": round(Sx_ref, 2),
            "K_Sx": round(K_Sx, 5),
        }

        if cfg.mode == "buried_segmented":
            n_seg, L_seg, gap = 6, 0.20, 0.02
            total_L = n_seg * L_seg + (n_seg - 1) * gap
            x_start = -total_L / 2.0
            seg_sum = 0.0
            for i in range(n_seg):
                x0 = x_start + i * (L_seg + gap)
                x1 = x0 + L_seg
                m_seg = (xl >= x0 - 1e-6) & (xl <= x1 + 1e-6)
                sx_i = float(np.trapezoid(sz_l[m_seg], xl[m_seg])) if np.any(m_seg) else 0.0
                res[f"Sx_seg{i+1}_N_per_m"] = round(sx_i, 2)
                seg_sum += sx_i
            res["Sx_segments_sum_N_per_m"] = round(seg_sum, 2)
            res["K_Sx_segments"] = round(seg_sum / Sx_ref, 5) if Sx_ref > 0 else 0.0

        if cfg.mode in ("buried_full", "buried_segmented"):
            from .sensor_avg import eval_sensor_avg
            res.update(eval_sensor_avg(model, cfg))

        return res
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# Алиас для обратной совместимости
extract_metrics = evaluate_plane_metrics
