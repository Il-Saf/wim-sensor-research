"""
studies/analysis_road_sensors_model.py — Полное исследование Этапа 3:
  1. Чувствительность buried_full к эффективному модулю датчика E_sensor (2.5, 10, 40, 80 ГПа)
  2. Температурная развёртка buried_full (T = -20, 0, 20, 40, 50 °C, v = 60 км/ч)
  3. Проезд колеса над стыком сегментов buried_segmented (x_wheel_m = 0.00, 0.05, 0.11 м)
"""
from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime
import mph
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics


def run_case(client, cfg: ModelConfig) -> dict:
    model, _ = build_comsol_model(client, cfg, solve=True)
    m = evaluate_plane_metrics(model, cfg)
    client.remove(model)
    return m


def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "build" / "result" / f"{ts}_stage3_sensors_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = mph.start()

    print("\n=== 3.1. Чувствительность buried_full к E_sensor (20 °C, 60 км/ч) ===")
    rows_e = []
    for e_gpa in [2.5, 10.0, 40.0, 80.0]:
        cfg = ModelConfig(mode="buried_full", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0,
                          footprint="square", E_sensor=e_gpa * 1e9)
        m = run_case(client, cfg)
        rows_e.append(m)
        print(f"  E_sensor={e_gpa:4.1f} ГПа -> K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.1f} кПа, F_dep/F={m['F_dep_over_F']:.4f}")
    pd.DataFrame(rows_e).to_csv(out_dir / "stage3_1_Esensor_sensitivity.csv", index=False)

    print("\n=== 3.2. Температурная развёртка buried_full (E_sensor = 2.5 ГПа, v = 60 км/ч) ===")
    rows_t = []
    for T in [-20.0, 0.0, 20.0, 40.0, 50.0]:
        cfg = ModelConfig(mode="buried_full", asphalt_law="master_curve", T_C=T, v_kmh=60.0,
                          footprint="square", E_sensor=2.5e9)
        m = run_case(client, cfg)
        rows_t.append(m)
        print(f"  T={T:+4.0f} °C -> K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.1f} кПа, F_dep/F={m['F_dep_over_F']:.4f}")
    pd.DataFrame(rows_t).to_csv(out_dir / "stage3_2_buried_full_temp_sweep.csv", index=False)

    print("\n=== 3.3. Тест стыка buried_segmented (E_sensor = 2.5 ГПа, 20 °C, 60 км/ч) ===")
    rows_s = []
    for xw in [0.00, 0.05, 0.11]:
        cfg = ModelConfig(mode="buried_segmented", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0,
                          footprint="square", E_sensor=2.5e9, x_wheel_m=xw)
        m = run_case(client, cfg)
        rows_s.append(m)
        print(f"  x_wheel={xw:.2f} м -> K_Sx_line={m['K_Sx']:.5f}, K_Sx_segments={m['K_Sx_segments']:.5f}, "
              f"seg3={m['Sx_seg3_N_per_m']:.0f}, seg4={m['Sx_seg4_N_per_m']:.0f}")
    pd.DataFrame(rows_s).to_csv(out_dir / "stage3_3_buried_segmented_gap.csv", index=False)

    print(f"\nВсе результаты Этапа 3 сохранены в: {out_dir}")


if __name__ == "__main__":
    main()
