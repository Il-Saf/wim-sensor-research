import sys
from pathlib import Path
import mph

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import ModelConfig
from model.builder import build_comsol_model
from model.postprocess import evaluate_plane_metrics

client = mph.start()
for preset in ("base", "fine"):
    cfg = ModelConfig(
        mode="buried_full",
        asphalt_law="master_curve",
        T_C=20.0,
        v_kmh=60.0,
        footprint="square",
        E_sensor=2.5e9,
        mesh_preset=preset,
    )
    model, _ = build_comsol_model(client, cfg, solve=True)
    m = evaluate_plane_metrics(model, cfg)
    client.remove(model)
    print(f"{preset:4s} -> K_Sx={m['K_Sx']:.5f}, sz={m['sz_center_kPa']:.2f} кПа, F_dep/F={m['F_dep_over_F']:.5f}")