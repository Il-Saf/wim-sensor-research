from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "studies"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import model.builder as builder
from model.config import ModelConfig


def geom_info(jm):
    g = jm.component("comp1").geom("geom1")
    probes = {
        "features": lambda: [str(t) for t in g.feature().tags()],
        "n_domains": lambda: int(g.getNDomains()),
        "n_boundaries": lambda: int(g.getNBoundaries()),
        "fin_action": lambda: str(g.feature("fin").getString("action")),
    }
    info = {}
    for k, fn in probes.items():
        try:
            info[k] = fn()
        except Exception as e:
            info[k] = f"err: {str(e)[:60]}"
    return info


def add_ops(jm):
    comp = jm.component("comp1")
    for name, sel in (("int_top", "sel_top"), ("int_bot", "sel_bot")):
        op = comp.cpl().create(name, "Integration")
        op.set("opname", name)
        op.selection().geom("geom1", 2)
        op.selection().named(sel)


def eval_first(mdl, exprs):
    last = ""
    for e in exprs:
        try:
            return float(np.ravel(mdl.evaluate(e))[0]), e
        except Exception as ex:
            last = str(ex)[:60]
    return None, "err: " + last


def main():
    import mph
    client = mph.start()
    rows = []
    for mode in ("road_only", "buried_full"):
        cfg = ModelConfig(mode=mode, asphalt_law="master_curve", T_C=20.0, v_kmh=60.0, footprint="square")
        mdl, _ = builder.build_comsol_model(client, cfg, solve=False, save_mph=None)
        jm = mdl.java
        info = geom_info(jm)
        add_ops(jm)
        mdl.solve()
        res = {"mode": mode, **info}
        for key, base in (("area_top_m2", "int_top(1)"), ("area_bot_m2", "int_bot(1)"),
                          ("load_top_N", "int_top(p_tire(x,y))"), ("reaction_bot_N", "int_bot(-solid.sz)")):
            variants = [base, "comp1." + base]
            val, used = eval_first(mdl, variants)
            res[key] = val
            res[key + "_expr"] = used
        rows.append(res)
        client.remove(mdl)
    df = pd.DataFrame(rows)
    pd.set_option("display.max_colwidth", 200)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
