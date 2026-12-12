from __future__ import annotations
import sys
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics


def main():
    out_dir = Path("build") / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_segmented_scan"
    out_dir.mkdir(parents=True, exist_ok=True)
    import mph
    client = mph.start()
    rows = []
    for T in (-20.0, 20.0, 50.0):
        for xw in (0.0, 0.025, 0.05, 0.075, 0.11):
            cfg = ModelConfig(mode="buried_segmented", asphalt_law="master_curve", T_C=T, v_kmh=60.0,
                              footprint="square", E_sensor=2.5e9, x_wheel_m=xw)
            mdl, _ = build_comsol_model(client, cfg, solve=True)
            m = evaluate_plane_metrics(mdl, cfg)
            client.remove(mdl)
            rows.append(m)
            print(f"T={T:+.0f} x={xw:.3f} K_line={m['K_Sx']:.5f} K_segments={m['K_Sx_segments']:.5f}")
            pd.DataFrame(rows).to_csv(out_dir / "segmented_scan.csv", index=False)
    print(f"Сохранено в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()