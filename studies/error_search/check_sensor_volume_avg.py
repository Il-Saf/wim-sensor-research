from __future__ import annotations
import math
import sys
from datetime import datetime
from pathlib import Path
import mph
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics
from model.sensor_avg import add_sensor_avg_operators, eval_sensor_avg

R = math.sqrt(2.0)
SCALES = [2.0, R, 1.0, 1.0 / R]
SIZES = [(3.30, 2.40), (4.60, 3.60), (6.00, 5.00)]


def run(client, cfg):
    model, _ = build_comsol_model(client, cfg, solve=False)
    add_sensor_avg_operators(model.java, cfg)
    model.solve()
    m = evaluate_plane_metrics(model, cfg)
    m.update(eval_sensor_avg(model, cfg))
    client.remove(model)
    return m


def gci(f3, f2, f1):
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0 or e32 * e21 <= 0:
        return None
    p = math.log(abs(e32 / e21)) / math.log(R)
    return {"p": p, "f_ext": f1 + (f1 - f2) / (R ** p - 1.0),
            "GCI_obs": 1.25 * abs(e21 / f1) / (R ** p - 1.0) * 100.0,
            "GCI_p2": 1.25 * abs(e21 / f1) / (R ** 2 - 1.0) * 100.0}


def main() -> None:
    out_dir = ROOT / "build" / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_check_sensor_volume_avg"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = mph.start()

    rows = []
    print("\n=== A. Сетки (buried_full, 20 °C, блок 3.30x2.40, roller) ===")
    for s in SCALES:
        cfg = ModelConfig(mode="buried_full", T_C=20.0, mesh_scale=s)
        try:
            m = run(client, cfg)
        except Exception as exc:
            print(f"s={s:.4f}: не выполнен ({str(exc)[:100]})")
            continue
        m["mesh_scale"] = round(s, 4)
        rows.append(m)
        print(f"s={s:.4f} -> K_Sx={m['K_Sx']:.5f}, sz_avg_sensor={m['sz_sensor_avg_kPa']:.3f} кПа")
        pd.DataFrame(rows).to_csv(out_dir / "A_mesh.csv", index=False)
    for name in ("K_Sx", "sz_sensor_avg_kPa"):
        vals = [r[name] for r in rows]
        for i in range(len(vals) - 2):
            g = gci(vals[i], vals[i + 1], vals[i + 2])
            tag = f"{name}: s={rows[i]['mesh_scale']},{rows[i+1]['mesh_scale']},{rows[i+2]['mesh_scale']}"
            print(f"{tag} -> " + ("не монотонно" if g is None else
                  f"p={g['p']:.2f}, ext={g['f_ext']:.4f}, GCI(набл.)={g['GCI_obs']:.2f}%, GCI(p=2)={g['GCI_p2']:.2f}%"))

    rows_b = []
    print("\n=== B. Размер блока (s=2.0, buried_full, 20 °C) ===")
    for lx, wy in SIZES:
        for bc in ("free", "roller"):
            cfg = ModelConfig(mode="buried_full", T_C=20.0, road_length_x=lx,
                              road_width_y=wy, side_bc=bc, mesh_scale=2.0)
            try:
                m = run(client, cfg)
            except Exception as exc:
                print(f"{lx}x{wy} {bc}: не выполнен ({str(exc)[:100]})")
                continue
            m.update({"Lx": lx, "Wy": wy, "side_bc": bc})
            rows_b.append(m)
            print(f"{lx:.2f}x{wy:.2f} {bc:6s} -> K_Sx={m['K_Sx']:.5f}, sz_avg_sensor={m['sz_sensor_avg_kPa']:.3f} кПа")
            pd.DataFrame(rows_b).to_csv(out_dir / "B_domain.csv", index=False)
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()