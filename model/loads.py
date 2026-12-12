"""Задание поля контактного давления колеса p_tire(x, y) и граничных условий Solid Mechanics."""

import numpy as np
from .config import ModelConfig


def _edge_window(a: np.ndarray, half_size: float, ramp: float = 0.01) -> np.ndarray:
    a = np.abs(a)
    a0 = half_size - ramp
    return np.where(a <= a0, 1.0, np.where(a < half_size, 0.5 * (1.0 + np.cos(np.pi * (a - a0) / ramp)), 0.0))


def compute_normalization_factor(cfg: ModelConfig, step: float = 0.002) -> float:
    """Вычисляет интеграл ненормированного профиля давления для точной нормировки на F = wheel_load_N."""
    W, L = cfg.footprint_dims
    xs = np.arange(-W / 2.0 - 0.01, W / 2.0 + 0.01, step)
    ys = np.arange(-L / 2.0 - 0.01, L / 2.0 + 0.01, step)
    XX, YY = np.meshgrid(xs, ys)
    ux, uy = XX / (W / 2.0), YY / (L / 2.0)
    win = _edge_window(XX, W / 2.0) * _edge_window(YY, L / 2.0)

    if cfg.profile == "supergaussian":
        p_raw = win * np.exp(-2.0 * np.abs(uy) ** 6) * (0.35 + 0.65 * np.exp(-2.0 * ux ** 4))
    elif cfg.profile == "uniform":
        p_raw = win
    elif cfg.profile == "double_peak":
        p_raw = win * np.exp(-2.0 * np.abs(uy) ** 6) * (0.45 + 0.55 * (1.0 - np.exp(-4.0 * ux ** 2)))
    else:
        raise ValueError(f"Неизвестный профиль давления: {cfg.profile}")

    return float(p_raw.sum() * (step ** 2))


def apply_physics_and_loads(java_model, cfg: ModelConfig) -> None:
    """Создаёт интерфейс Solid Mechanics, закрепления и нагрузку p_tire на верхней грани."""
    W, L = cfg.footprint_dims
    norm_area = compute_normalization_factor(cfg)
    p0_scale = cfg.wheel_load_N / norm_area

    params = java_model.param()
    params.set("F_wheel", f"{cfg.wheel_load_N}[N]")
    params.set("W_fp", f"{W}[m]")
    params.set("L_fp", f"{L}[m]")
    params.set("x_w", f"{cfg.x_wheel_m}[m]")
    params.set("p0_scale", f"{p0_scale:.6f}[N/m^2]")

    # Аналитическое выражение профиля p_tire(x, y) в COMSOL
    comp = java_model.component("comp1")
    an = comp.func().create("p_tire", "Analytic")
    an.set("args", ["x", "y"])
    an.set("argunit", "m, m")
    an.set("fununit", "Pa")
    ew_x = "if(abs(x-x_w)<=W_fp/2-0.01,1,if(abs(x-x_w)<W_fp/2,0.5*(1+cos(pi*(abs(x-x_w)-(W_fp/2-0.01))/0.01)),0))"
    ew_y = "if(abs(y)<=L_fp/2-0.01,1,if(abs(y)<L_fp/2,0.5*(1+cos(pi*(abs(y)-(L_fp/2-0.01))/0.01)),0))"
    if cfg.profile == "supergaussian":
        core = "exp(-2*abs(y/(L_fp/2))^6)*(0.35+0.65*exp(-2*((x-x_w)/(W_fp/2))^4))"
    elif cfg.profile == "uniform":
        core = "1"
    else:
        core = "exp(-2*abs(y/(L_fp/2))^6)*(0.45+0.55*(1-exp(-4*((x-x_w)/(W_fp/2))^2)))"
    an.set("expr", f"p0_scale*({ew_x})*({ew_y})*({core})")

    solid = comp.physics().create("solid", "SolidMechanics", "geom1")
    fix = solid.create("fix1", "Fixed", 2)
    fix.selection().named("sel_bot")

    bndl = solid.create("bndl1", "BoundaryLoad", 2)
    bndl.selection().named("sel_top")
    bndl.set("FperArea", ["0", "0", "-p_tire(x,y)"])

    if getattr(cfg, "side_bc", "free") == "roller":
        comp = java_model.component("comp1")
        Lx2, Ly2 = cfg.road_length_x / 2.0, cfg.road_width_y / 2.0
        eps = 1e-4
        for tag, key, val in (("xm", "x", -Lx2), ("xp", "x", Lx2), ("ym", "y", -Ly2), ("yp", "y", Ly2)):
            sel = comp.selection().create(f"sel_side_{tag}", "Box")
            sel.set("entitydim", "2")
            sel.set("condition", "allvertices")
            sel.set(f"{key}min", str(val - eps))
            sel.set(f"{key}max", str(val + eps))
            roll = solid.create(f"roll_{tag}", "Roller", 2)
            roll.selection().named(f"sel_side_{tag}")