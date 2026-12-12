from __future__ import annotations
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import _export_grid


def plane_force(jm, cfg, tag, z, hx, hy, out_dir, ysplit=0.03):
    gx = f"range({-hx:.4f},0.01,{hx:.4f})"
    net = pos = strip = 0.0
    bands = [(-hy, -ysplit, 0.01), (-ysplit, ysplit, 0.001), (ysplit, hy, 0.01)]
    for k, (y0, y1, dy) in enumerate(bands):
        gy = f"range({y0:.4f},{dy},{y1:.4f})"
        d = _export_grid(jm, f"exp_{tag}_{k}", gx, gy, f"{z:.6f}", out_dir / f"{tag}_{k}.csv")
        xs = np.unique(np.round(d[:, 0], 6))
        ys = np.unique(np.round(d[:, 1], 6))
        o = np.lexsort((np.round(d[:, 1], 6), np.round(d[:, 0], 6)))
        sz = d[o, 3].reshape(len(xs), len(ys))
        integ = lambda a: float(np.trapezoid(np.trapezoid(a, ys, axis=1), xs, axis=0))
        net += integ(sz)
        pos += integ(np.maximum(sz, 0.0))
        if k == 1:
            strip = integ(sz)
    F = cfg.wheel_load_N
    return round(net / F, 4), round(pos / F, 4), round(strip / F, 4)


def main():
    out_dir = Path("build") / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_force_anomaly"
    out_dir.mkdir(parents=True, exist_ok=True)
    import mph
    client = mph.start()
    rows = []
    for mode in ("road_only", "buried_full"):
        cfg = ModelConfig(mode=mode, asphalt_law="master_curve", T_C=20.0, v_kmh=60.0, footprint="square")
        mdl, _ = build_comsol_model(client, cfg, solve=True, save_mph=None)
        jm = mdl.java
        try:
            print(mode, "доменов в геометрии:", jm.component("comp1").geom("geom1").getNDomains())
        except Exception as e:
            print(mode, "число доменов получить не удалось:", e)
        for z in (-0.002, -0.019, -0.045, -0.100):
            for hx, hy, name in ((0.36, 0.36, "окно 0.36"), (1.14, 0.59, "вся плоскость")):
                tag = f"{mode}_z{int(-z*1000)}_{name[:3]}"
                net, pos, strip = plane_force(jm, cfg, tag, z, hx, hy, out_dir)
                rows.append({"mode": mode, "z_m": z, "область": name,
                             "F_net/F": net, "F_compr/F": pos, "F_полоса_y<3см/F": strip})
        client.remove(mdl)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "force_anomaly.csv", index=False)
    print(df.to_string(index=False))
    print(f"Сохранено в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()