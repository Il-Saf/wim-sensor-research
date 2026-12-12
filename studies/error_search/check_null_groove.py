from __future__ import annotations
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "studies"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import model.builder as builder
from model.config import ModelConfig
from model.postprocess import evaluate_plane_metrics
from check_force_anomaly import plane_force

ORIG = builder.get_road_materials


def patched(variant):
    def fn(cfg):
        mats = ORIG(cfg)
        if variant == "null":
            mats["grout"] = dict(mats["asph_top"])
            mats["sensor"] = dict(mats["asph_top"])
        elif variant == "no_sensor":
            mats["sensor"] = dict(mats["grout"])
        return mats
    return fn


def load_and_reaction(mdl):
    out = {}
    try:
        comp = mdl.java.component("comp1")
        for name, sel, expr in (("top", "sel_top", "p_tire(x,y)"), ("bot", "sel_bot", "-solid.sz")):
            op = comp.cpl().create(f"int_{name}", "Integration")
            op.set("opname", f"int_{name}")
            op.selection().geom("geom1", 2)
            op.selection().named(sel)
            out[name] = float(np.ravel(mdl.evaluate(f"int_{name}({expr})"))[0])
    except Exception as e:
        out["err"] = str(e)[:80]
    return out


def main():
    out_dir = Path("build") / "result" / f"{datetime.now():%Y%m%d_%H%M%S}_null_groove"
    out_dir.mkdir(parents=True, exist_ok=True)
    import mph
    client = mph.start()
    rows = []
    for variant in ("real", "no_sensor", "null"):
        builder.get_road_materials = ORIG if variant == "real" else patched(variant)
        cfg = ModelConfig(mode="buried_full", asphalt_law="master_curve", T_C=20.0, v_kmh=60.0, footprint="square")
        mdl, _ = builder.build_comsol_model(client, cfg, solve=True, save_mph=None)
        m = evaluate_plane_metrics(mdl, cfg)
        lr = load_and_reaction(mdl)
        for z in (-0.019, -0.045, -0.100):
            net, pos, strip = plane_force(mdl.java, cfg, f"{variant}_z{int(-z*1000)}", z, 1.14, 0.59, out_dir)
            rows.append({"variant": variant, "z_m": z, "F_net/F": net, "F_strip/F": strip,
                         "K_Sx": m["K_Sx"], "load_top_N": lr.get("top"), "reaction_bot_N": lr.get("bot"),
                         "err": lr.get("err")})
        client.remove(mdl)
    builder.get_road_materials = ORIG
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "null_groove.csv", index=False)
    print(df.to_string(index=False))
    print(f"Сохранено в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()