"""
studies/stage3_grout_sensitivity.py — Влияние жёсткости заливочного компаунда (grout_scale = 0.5, 1.0, 3.0)
на отклик buried_full при температурах T = -20, +20, +50 °C (v = 60 км/ч, E_sensor = 2.5 ГПа).
"""
from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime
import mph
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics


def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "build" / "result" / f"{ts}_stage3_grout_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = mph.start()
    rows = []

    print("\n=== 3.4. Влияние модуля компаунда (grout_scale = 0.5, 1.0, 3.0) при T = -20, +20, +50 °C ===")
    for gs in [0.5, 1.0, 3.0]:
        ks_by_t = {}
        for T in [-20.0, 20.0, 50.0]:
            cfg = ModelConfig(
                mode="buried_full",
                asphalt_law="master_curve",
                T_C=T,
                v_kmh=60.0,
                footprint="square",
                E_sensor=2.5e9,
                grout_scale=gs,
            )
            model, mats = build_comsol_model(client, cfg, solve=True)
            m = evaluate_plane_metrics(model, cfg)
            client.remove(model)

            m["grout_scale"] = gs
            m["E_grout_GPa"] = round(mats["grout"]["E"] / 1e9, 3)
            rows.append(m)
            ks_by_t[T] = m["K_Sx"]
            print(f"  scale={gs:.1f} | T={T:+4.0f} °C | E_grout={m['E_grout_GPa']:.3f} ГПа -> "
                  f"K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.1f} кПа")
        drift_pct = 100.0 * (ks_by_t[50.0] - ks_by_t[-20.0]) / ks_by_t[-20.0]
        print(f"  --> Температурный дрейф K_Sx (-20..+50 °C) при scale={gs:.1f}: {drift_pct:+.2f}%\n")

    df = pd.DataFrame(rows)
    out_csv = out_dir / "stage3_grout_sensitivity.csv"
    df.to_csv(out_csv, index=False)
    print(f"Сохранено в: {out_csv}")


if __name__ == "__main__":
    main()
