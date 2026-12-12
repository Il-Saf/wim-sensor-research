"""
studies/check_reviewer_runs.py — проверки по замечаниям оппонента.
  force  : баланс вертикальной силы с обнулением и без обнуления растяжения
  fwd    : чаша прогибов FWD при разных частотах нагружения
  domain : влияние размеров расчётного блока (в стороны и вглубь)
"""
from __future__ import annotations
import argparse
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model.materials as materials
from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics, _export_grid


@contextmanager
def fixed_frequency(f_hz):
    """На время сборки модели задаёт одну частоту нагружения для обоих слоёв асфальта."""
    if f_hz is None:
        yield
        return
    orig = materials.loading_frequency_hz
    materials.loading_frequency_hz = lambda v_kmh, L_m, depth_m: f_hz
    try:
        yield
    finally:
        materials.loading_frequency_hz = orig


def force_balance(jm, cfg, z, out_dir, tag, half=0.36, step=0.006):
    xw = cfg.x_wheel_m
    gx = f"range({xw - half:.4f},{step},{xw + half:.4f})"
    gy = f"range({-half:.4f},{step},{half:.4f})"
    data = _export_grid(jm, f"exp_fb_{tag}", gx, gy, f"{z:.6f}", out_dir / f"fb_{tag}.csv")
    xs = np.unique(np.round(data[:, 0], 6))
    ys = np.unique(np.round(data[:, 1], 6))
    order = np.lexsort((np.round(data[:, 1], 6), np.round(data[:, 0], 6)))
    sz = data[order, 3].reshape(len(xs), len(ys))   # сжатие положительное

    def integ(a):
        return float(np.trapezoid(np.trapezoid(a, ys, axis=1), xs, axis=0))

    F = cfg.wheel_load_N
    return {
        "z_m": z,
        "F_net_over_F": round(integ(sz) / F, 5),
        "F_compr_over_F": round(integ(np.maximum(sz, 0.0)) / F, 5),
        "F_tens_over_F": round(integ(np.minimum(sz, 0.0)) / F, 5),
        "sz_min_kPa": round(float(sz.min()) / 1e3, 1),
        "sz_max_kPa": round(float(sz.max()) / 1e3, 1),
    }


def run_force(client, out_dir):
    cases = [("road_only", 20.0), ("buried_full", -20.0), ("buried_full", 20.0), ("buried_full", 50.0)]
    rows = []
    for mode, T in cases:
        cfg = ModelConfig(mode=mode, asphalt_law="master_curve", T_C=T, v_kmh=60.0, footprint="square")
        mdl, _ = build_comsol_model(client, cfg, solve=True, save_mph=None)
        m = evaluate_plane_metrics(mdl, cfg)
        for z in (-0.019, -0.045):
            r = force_balance(mdl.java, cfg, z, out_dir, f"{mode}_T{int(T)}_z{int(-z*1000)}")
            r.update({"mode": mode, "T_C": T, "F_dep_over_F_postprocess": m["F_dep_over_F"], "K_Sx": m["K_Sx"]})
            rows.append(r)
        client.remove(mdl)
    df = pd.DataFrame(rows)[["mode", "T_C", "z_m", "F_net_over_F", "F_compr_over_F", "F_tens_over_F",
                             "sz_min_kPa", "sz_max_kPa", "F_dep_over_F_postprocess", "K_Sx"]]
    df.to_csv(out_dir / "force_balance.csv", index=False)
    print(df.to_string(index=False))


def fwd_basin(client, cfg, f_hz, out_dir, tag):
    with fixed_frequency(f_hz):
        mdl, mats = build_comsol_model(client, cfg, solve=True, save_mph=None)
    jm = mdl.java
    csv = out_dir / f"fwd_{tag}.csv"
    exp = jm.result().export().create("exp_fwd", "Data")
    exp.set("expr", ["-w*1e6"])
    exp.set("unit", ["1"])
    exp.set("location", "grid")
    exp.set("struct", "spreadsheet")
    exp.set("separator", ",")
    exp.set("gridx3", "range(0,0.01,0.60)")
    exp.set("gridy3", "0")
    exp.set("gridz3", "0")
    exp.set("filename", str(csv.resolve()))
    exp.set("header", False)
    exp.run()
    data = np.loadtxt(csv, delimiter=",", comments="%")
    xs_mm, w_um = data[:, 0] * 1000.0, data[:, 3]
    d = {r: float(np.interp(r, xs_mm, w_um)) for r in (0, 200, 300, 450, 600)}
    res = {
        "f_Hz": "из скорости" if f_hz is None else f_hz,
        "E_top_GPa": round(mats["asph_top"]["E"] / 1e9, 3),
        "E_bot_GPa": round(mats["asph_bot"]["E"] / 1e9, 3),
        "D0_um": round(d[0], 1), "D200_um": round(d[200], 1), "D300_um": round(d[300], 1),
        "D450_um": round(d[450], 1), "D600_um": round(d[600], 1),
        "D300/D0": round(d[300] / d[0], 3), "D600/D0": round(d[600] / d[0], 3),
        "SCI_um": round(d[0] - d[300], 1),
    }
    client.remove(mdl)
    return res


def fwd_cfg(**kw):
    return ModelConfig(mode="road_only", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0,
                       footprint="square", wheel_load_N=40000.0, mesh_preset="base", **kw)


def run_fwd(client, out_dir):
    rows = []
    for f_hz in (None, 30.0, 20.0, 16.7, 10.0):
        tag = "base60" if f_hz is None else f"f{f_hz:g}"
        rows.append(fwd_basin(client, fwd_cfg(), f_hz, out_dir, tag))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fwd_frequency.csv", index=False)
    print(df.to_string(index=False))
    print("Эталон FHWA: D0~467 (250-600), D300~252, D600~130 мкм; D300/D0~0.54, D600/D0~0.28")


VARIANTS = {
    "base": {},\
    "wideH4": {"road_length_x": 3.30, "road_width_y": 2.40, "h_subgrade": 3.62},
    "wideH8": {"road_length_x": 3.30, "road_width_y": 2.40, "h_subgrade": 7.62},
    "both": {"road_length_x": 3.30, "road_width_y": 2.40, "h_subgrade": 1.62},
    "wide": {"road_length_x": 3.30, "road_width_y": 2.40},
    "deep": {"h_subgrade": 1.62}
}


def run_domain(client, out_dir, names):
    rows = []
    for name in names:
        kw = VARIANTS[name]
        cfg_b = ModelConfig(mode="buried_full", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0,
                            footprint="square", E_sensor=2.5e9, **kw)
        mdl, _ = build_comsol_model(client, cfg_b, solve=True, save_mph=None)
        m = evaluate_plane_metrics(mdl, cfg_b)
        client.remove(mdl)
        f = fwd_basin(client, fwd_cfg(**kw), None, out_dir, f"domain_{name}")
        rows.append({"variant": name, "K_Sx": m["K_Sx"], "sz_center_kPa": m["sz_center_kPa"],
                     "F_dep_over_F": m["F_dep_over_F"], "D0_um": f["D0_um"], "D300_um": f["D300_um"],
                     "D600_um": f["D600_um"], "D300/D0": f["D300/D0"], "D600/D0": f["D600/D0"]})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "domain_size.csv", index=False)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "force", "fwd", "domain"], default="all")
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = ap.parse_args()

    out_dir = Path("build") / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_reviewer_checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    import mph
    client = mph.start()
    if args.only in ("all", "force"):
        print("\n=== 1. Баланс силы: с растяжением и без ===")
        run_force(client, out_dir)
    if args.only in ("all", "fwd"):
        print("\n=== 2. FWD при разных частотах ===")
        run_fwd(client, out_dir)
    if args.only in ("all", "domain"):
        print("\n=== 3. Размеры расчётного блока ===")
        run_domain(client, out_dir, args.variants)
    print(f"\nСохранено в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()