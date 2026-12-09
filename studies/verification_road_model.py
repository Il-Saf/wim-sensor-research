"""
Этап 2: Полная численная верификация базовой модели road_only в COMSOL.
Работает без scipy (только numpy, pandas, mph).

Включает 3 теста:
  1. boussinesq — сверка однородной модели (asphalt_law="homogeneous") с 2D-свёрткой Буссинеска по 5 пятнам контакта.
  2. mesh       — сеточная сходимость (base vs fine) на крайних режимах master_curve (-20 °C/60 км/ч и +50 °C/20 км/ч).
  3. sweep      — температурная развёртка master_curve (-20, 0, 20, 40, 50 °C при 60 км/ч, square) — эффект Бёрмистера.

Запуск:
    python studies/verify_stage2_road.py
    python studies/verify_stage2_road.py --only boussinesq
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Добавляем корень проекта в sys.path при запуске из studies/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig, FOOTPRINTS
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics


def fftconvolve2d_same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s1, s2 = np.array(a.shape), np.array(b.shape)
    full = s1 + s2 - 1
    fshape = [1 << (int(x) - 1).bit_length() for x in full]
    ret = np.fft.irfft2(np.fft.rfft2(a, fshape) * np.fft.rfft2(b, fshape), fshape)
    ret = ret[:full[0], :full[1]]
    start = (full - s1) // 2
    return ret[start[0]:start[0] + s1[0], start[1]:start[1] + s1[1]]


def ew(a: np.ndarray, h: float, r: float = 0.01) -> np.ndarray:
    a = np.abs(a); a0 = h - r
    return np.where(a <= a0, 1.0, np.where(a < h, 0.5 * (1.0 + np.cos(np.pi * (a - a0) / r)), 0.0))


def boussinesq_reference(w_m: float, l_m: float, force_n: float = 25000.0, depth_m: float = 0.019, half_win: float = 0.36, step_m: float = 0.002) -> dict:
    xs = np.arange(-half_win, half_win + step_m / 2.0, step_m)
    XX, YY = np.meshgrid(xs, xs)
    ux, uy = XX / (w_m / 2.0), YY / (l_m / 2.0)
    p_raw = ew(XX, w_m / 2.0) * ew(YY, l_m / 2.0) * np.exp(-2.0 * np.abs(uy) ** 6) * (0.35 + 0.65 * np.exp(-2.0 * ux ** 4))
    p_surf = force_n * p_raw / (p_raw.sum() * step_m ** 2)

    n = len(xs)
    kx = np.arange(-(n - 1), n, dtype=float) * step_m
    KXX, KYY = np.meshgrid(kx, kx)
    G = (3.0 / (2.0 * np.pi)) * (depth_m ** 3) / ((KXX ** 2 + KYY ** 2 + depth_m ** 2) ** 2.5) * (step_m ** 2)
    sz = fftconvolve2d_same(p_surf, G)

    c = n // 2
    inside = (np.abs(XX) <= w_m / 2.0) & (np.abs(YY) <= l_m / 2.0)
    sx_b = float(sz[c, :].sum() * step_m)
    sx_r = float(p_surf[c, :].sum() * step_m)
    return {
        "sz_Bouss_kPa": round(float(sz[c, c] / 1e3), 2),
        "KSx_Bouss": round(sx_b / sx_r, 5),
        "F_dep_Bouss": round(float(sz.sum() * step_m ** 2 / force_n), 5),
        "spread_Bouss_pct": round(float(100.0 * (1.0 - sz[inside].sum() / sz.sum())), 3),
    }


def run_case(client, cfg: ModelConfig, sub_dir: Path) -> dict:
    sub_dir.mkdir(parents=True, exist_ok=True)
    model, mats = build_comsol_model(client, cfg, solve=True, save_mph=None)
    m = evaluate_plane_metrics(model, cfg, run_dir=sub_dir)
    m["E_asph_top_GPa"] = round(mats["asph_top"]["E"] / 1e9, 3)
    client.remove(model)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Этап 2: Верификация road_only")
    ap.add_argument("--only", choices=["all", "boussinesq", "mesh", "sweep"], default="all")
    ap.add_argument("--build-dir", type=Path, default=Path("build"))
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.build_dir / "result" / f"{stamp}_stage2_verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    import mph
    client = mph.start()

    if args.only in ("all", "boussinesq"):
        print("\n=== [1/3] Верификация по Буссинеску (homogeneous, 5 пятен) ===")
        rows = []
        for fp, (w_m, l_m) in FOOTPRINTS.items():
            cfg = ModelConfig(mode="road_only", asphalt_law="homogeneous", footprint=fp, mesh_preset="base")
            c = run_case(client, cfg, out_dir / f"bouss_{fp}")
            b = boussinesq_reference(w_m, l_m)
            rows.append({
                "footprint": fp,
                "sz_Bouss_kPa": b["sz_Bouss_kPa"],
                "sz_COMSOL_kPa": c["sz_center_kPa"],
                "err_sz_pct": round((c["sz_center_kPa"] - b["sz_Bouss_kPa"]) / b["sz_Bouss_kPa"] * 100.0, 2),
                "KSx_Bouss": b["KSx_Bouss"],
                "KSx_COMSOL": c["K_Sx"],
                "err_KSx_pct": round((c["K_Sx"] - b["KSx_Bouss"]) / b["KSx_Bouss"] * 100.0, 2),
                "F_dep_COMSOL": c["F_dep_over_F"],
            })
        df1 = pd.DataFrame(rows)
        df1.to_csv(out_dir / "boussinesq_homogeneous.csv", index=False)
        print(df1.to_string(index=False))

    if args.only in ("all", "mesh"):
        print("\n=== [2/3] Сеточная сходимость road_only (base vs fine, master_curve) ===")
        rows = []
        for T_C, v_kmh in [(-20.0, 60.0), (50.0, 20.0)]:
            res_pair = {}
            for preset in ("base", "fine"):
                cfg = ModelConfig(mode="road_only", asphalt_law="master_curve", T_C=T_C, v_kmh=v_kmh, footprint="square", mesh_preset=preset)
                res_pair[preset] = run_case(client, cfg, out_dir / f"mesh_T{int(T_C)}_v{int(v_kmh)}_{preset}")
            b, f = res_pair["base"], res_pair["fine"]
            rows.append({
                "T_C": T_C, "v_kmh": v_kmh, "E_top_GPa": b["E_asph_top_GPa"],
                "sz_base_kPa": b["sz_center_kPa"], "sz_fine_kPa": f["sz_center_kPa"],
                "err_sz_pct": round((f["sz_center_kPa"] - b["sz_center_kPa"]) / b["sz_center_kPa"] * 100.0, 2),
                "KSx_base": b["K_Sx"], "KSx_fine": f["K_Sx"],
                "err_KSx_pct": round((f["K_Sx"] - b["K_Sx"]) / b["K_Sx"] * 100.0, 2),
            })
        df2 = pd.DataFrame(rows)
        df2.to_csv(out_dir / "mesh_convergence.csv", index=False)
        print(df2.to_string(index=False))

    if args.only in ("all", "sweep"):
        print("\n=== [3/3] Температурная развёртка road_only (master_curve, v=60 км/ч, square) ===")
        rows = []
        for T_C in (-20.0, 0.0, 20.0, 40.0, 50.0):
            cfg = ModelConfig(mode="road_only", asphalt_law="master_curve", T_C=T_C, v_kmh=60.0, footprint="square", mesh_preset="base")
            c = run_case(client, cfg, out_dir / f"sweep_T{int(T_C)}")
            rows.append({
                "T_C": T_C, "E_top_GPa": c["E_asph_top_GPa"],
                "F_dep_over_F": c["F_dep_over_F"], "spread_pct": c["spread_pct"],
                "sz_center_kPa": c["sz_center_kPa"], "K_Sx": c["K_Sx"],
            })
        df3 = pd.DataFrame(rows)
        df3.to_csv(out_dir / "temperature_sweep.csv", index=False)
        print(df3.to_string(index=False))

    print(f"\nВсе результаты Этапа 2 сохранены в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
