from __future__ import annotations
import argparse
import sys
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics
from check_reviewer_runs import fwd_basin, fwd_cfg, VARIANTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["base", "wide"])
    args = ap.parse_args()
    out_dir = Path("build") / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_side_bc"
    out_dir.mkdir(parents=True, exist_ok=True)
    import mph
    client = mph.start()
    rows = []
    for name in args.variants:
        for bc in ("free", "roller"):
            kw = dict(VARIANTS[name], side_bc=bc)
            cfg_b = ModelConfig(mode="buried_full", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0,
                                footprint="square", E_sensor=2.5e9, **kw)
            mdl, _ = build_comsol_model(client, cfg_b, solve=True, save_mph=None)
            m = evaluate_plane_metrics(mdl, cfg_b)
            client.remove(mdl)
            f = fwd_basin(client, fwd_cfg(**kw), None, out_dir, f"{name}_{bc}")
            row = {"variant": name, "side_bc": bc, "K_Sx": m["K_Sx"], "sz_center_kPa": m["sz_center_kPa"],
                   "F_dep_over_F": m["F_dep_over_F"], "D0_um": f["D0_um"], "D300_um": f["D300_um"],
                   "D600_um": f["D600_um"], "D300/D0": f["D300/D0"], "D600/D0": f["D600/D0"]}
            rows.append(row)
            print(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "side_bc.csv", index=False)
    print(df.to_string(index=False))
    print(f"Сохранено в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()