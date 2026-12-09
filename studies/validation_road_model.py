"""
Этап 2.4: Валидация базовой модели road_only по полевым данным FWD (FHWA-HRT-16-011).
Извлекает чашу поверхностных прогибов D0, D200, D300, D450, D600 (мкм) при нагрузке 40 кН.

Запуск:
    python studies/validate_stage2_fwd.py
"""

from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("build") / "result" / f"{stamp}_stage2_fwd_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Стандартная нагрузка FWD = 40 кН (эквивалент полуоси 80 кН)
    cfg = ModelConfig(
        mode="road_only",
        asphalt_law="master_curve",
        T_C=20.0,
        v_kmh=60.0,
        footprint="square",
        wheel_load_N=40000.0,
        mesh_preset="base",
    )

    import mph
    client = mph.start()
    model, mats = build_comsol_model(client, cfg, solve=True, save_mph=None)
    jm = model.java

    # Экспорт вертикального прогиба (-w, мкм) вдоль оси X на поверхности z = 0
    out_csv = out_dir / "fwd_basin.csv"
    exp = jm.result().export().create("exp_fwd", "Data")
    exp.set("expr", ["-w*1e6"])
    exp.set("unit", ["1"])
    exp.set("location", "grid")
    exp.set("struct", "spreadsheet")
    exp.set("separator", ",")
    exp.set("gridx3", "range(0,0.01,0.60)")
    exp.set("gridy3", "0")
    exp.set("gridz3", "0")
    exp.set("filename", str(out_csv.resolve()))
    exp.set("header", False)
    exp.run()

    data = np.loadtxt(out_csv, delimiter=",", comments="%")
    xs_mm = data[:, 0] * 1000.0
    w_um = data[:, 3]

    offsets = [0, 200, 300, 450, 600]
    vals = {r: float(np.interp(r, xs_mm, w_um)) for r in offsets}
    sci = vals[0] - vals[300]

    df = pd.DataFrame([
        {"Offset_mm": 0,   "COMSOL_um": round(vals[0], 1),   "FHWA_ref_um": "250–600 (типовой: 467)"},
        {"Offset_mm": 200, "COMSOL_um": round(vals[200], 1), "FHWA_ref_um": "—"},
        {"Offset_mm": 300, "COMSOL_um": round(vals[300], 1), "FHWA_ref_um": "~252"},
        {"Offset_mm": 450, "COMSOL_um": round(vals[450], 1), "FHWA_ref_um": "—"},
        {"Offset_mm": 600, "COMSOL_um": round(vals[600], 1), "FHWA_ref_um": "~130"},
    ])
    df.to_csv(out_dir / "fwd_comparison.csv", index=False)

    print(f"=== Валидация road_only по FWD (F = 40 кН, T = 20 °C, E_top = {mats['asph_top']['E']/1e9:.2f} ГПа) ===")
    print(df.to_string(index=False))
    print(f"\nИндекс кривизны поверхности SCI (D0 - D300) = {sci:.1f} мкм (FHWA ориентир ~215 мкм)")
    print(f"Сохранено в: {out_dir.resolve()}")
    client.remove(model)


if __name__ == "__main__":
    main()
