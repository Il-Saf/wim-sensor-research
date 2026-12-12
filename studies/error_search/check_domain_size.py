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

SIZES = [(3.30, 2.40), (4.60, 3.60), (6.00, 5.00)]
MESH_SCALE = 2.0


def main() -> None:
    out_dir = ROOT / "build" / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_check_domain_size"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = mph.start()
    rows = []
    for lx, wy in SIZES:
        for bc in ("free", "roller"):
            cfg = ModelConfig(mode="buried_full", T_C=20.0, road_length_x=lx,
                              road_width_y=wy, side_bc=bc, mesh_scale=MESH_SCALE)
            try:
                model, _ = build_comsol_model(client, cfg, solve=True)
                m = evaluate_plane_metrics(model, cfg)
                client.remove(model)
            except Exception as exc:
                print(f"{lx}x{wy} {bc}: расчёт не выполнен ({str(exc)[:120]})")
                continue
            m.update({"Lx": lx, "Wy": wy, "side_bc": bc})
            rows.append(m)
            print(f"{lx:.2f}x{wy:.2f} м, {bc:6s} -> K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.1f} кПа")
            pd.DataFrame(rows).to_csv(out_dir / "domain_size.csv", index=False)
    df = pd.DataFrame(rows)
    for (lx, wy), g in df.groupby(["Lx", "Wy"]):
        k = g.set_index("side_bc")["K_Sx"]
        if {"free", "roller"} <= set(k.index):
            print(f"{lx:.2f}x{wy:.2f}: разброс free/roller = {100*(k['free']-k['roller'])/k['roller']:.2f}%")
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()