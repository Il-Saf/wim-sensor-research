from __future__ import annotations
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

NU_LIST = [0.30, 0.35, -1.0, 0.45, 0.49]
T_C = 20.0


def main() -> None:
    out_dir = ROOT / "build" / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_check_grout_nu"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = mph.start()
    rows = []
    for nu in NU_LIST:
        cfg = ModelConfig(mode="buried_full", T_C=T_C, nu_grout=nu)
        model, mats = build_comsol_model(client, cfg, solve=True)
        m = evaluate_plane_metrics(model, cfg)
        client.remove(model)
        m["nu_grout_used"] = round(mats["grout"]["nu"], 4)
        rows.append(m)
        print(f"nu_grout={m['nu_grout_used']:.3f} -> K_Sx={m['K_Sx']:.5f}, "
              f"sz={m['sz_center_kPa']:.1f} кПа, F_dep/F={m['F_dep_over_F']:.4f}")
        pd.DataFrame(rows).to_csv(out_dir / "grout_nu.csv", index=False)
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()