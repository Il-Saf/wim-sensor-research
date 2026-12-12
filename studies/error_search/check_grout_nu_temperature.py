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
from model.sensor_avg import add_sensor_avg_operators, eval_sensor_avg

NU_LIST = [0.37, 0.41, 0.44]
T_LIST = [-20.0, 20.0, 50.0]


def main() -> None:
    out_dir = ROOT / "build" / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_check_grout_nu_T"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = mph.start()
    rows = []
    for nu in NU_LIST:
        for T in T_LIST:
            cfg = ModelConfig(mode="buried_full", T_C=T, nu_grout=nu)
            model, _ = build_comsol_model(client, cfg, solve=False)
            add_sensor_avg_operators(model.java, cfg)
            model.solve()
            m = evaluate_plane_metrics(model, cfg)
            m.update(eval_sensor_avg(model, cfg))
            client.remove(model)
            m["nu_grout"] = nu
            rows.append(m)
            print(f"nu={nu:.2f} T={T:+4.0f} -> K_Sx={m['K_Sx']:.5f}, "
                  f"sz_avg_sensor={m['sz_sensor_avg_kPa']:.3f} кПа")
            pd.DataFrame(rows).to_csv(out_dir / "grout_nu_T.csv", index=False)
    df = pd.DataFrame(rows)
    for nu, g in df.groupby("nu_grout"):
        k = g.set_index("T_C")["K_Sx"]
        print(f"nu={nu:.2f}: K_Sx(+50)/K_Sx(-20)-1 = {100*(k[50.0]-k[-20.0])/k[-20.0]:+.2f}%")
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()