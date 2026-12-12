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

R = math.sqrt(2.0)
SCALES = [2.0, R, 1.0, 1.0 / R]


def gci(f3, f2, f1):
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0 or e32 * e21 <= 0:
        return None
    p = math.log(abs(e32 / e21)) / math.log(R)
    out = {"p": p, "f_ext": f1 + (f1 - f2) / (R ** p - 1.0)}
    out["GCI_pct_p_obs"] = 1.25 * abs(e21 / f1) / (R ** p - 1.0) * 100.0
    out["GCI_pct_p2"] = 1.25 * abs(e21 / f1) / (R ** 2 - 1.0) * 100.0
    return out


def main() -> None:
    out_dir = ROOT / "build" / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_check_gci_mesh"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = mph.start()
    rows = []
    for s in SCALES:
        cfg = ModelConfig(mode="buried_full", T_C=20.0, mesh_scale=s)
        try:
            model, _ = build_comsol_model(client, cfg, solve=True)
            m = evaluate_plane_metrics(model, cfg)
            client.remove(model)
        except Exception as exc:
            print(f"s={s:.4f}: расчёт не выполнен ({str(exc)[:120]})")
            continue
        m["mesh_scale"] = round(s, 4)
        rows.append(m)
        print(f"s={s:.4f} -> K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.2f} кПа")
        pd.DataFrame(rows).to_csv(out_dir / "gci_mesh.csv", index=False)

    for name in ("K_Sx", "sz_center_kPa"):
        vals = [r[name] for r in rows]
        for i in range(len(vals) - 2):
            g = gci(vals[i], vals[i + 1], vals[i + 2])
            tag = f"{name}: сетки s={rows[i]['mesh_scale']}, {rows[i+1]['mesh_scale']}, {rows[i+2]['mesh_scale']}"
            if g is None:
                print(f"{tag} -> сходимость немонотонная, GCI не определён")
            else:
                print(f"{tag} -> p={g['p']:.2f}, экстраполяция={g['f_ext']:.5f}, "
                      f"GCI(p набл.)={g['GCI_pct_p_obs']:.2f}%, GCI(p=2)={g['GCI_pct_p2']:.2f}%")
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()