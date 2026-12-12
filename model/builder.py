"""Общая оркестрация сборки COMSOL-модели для всех режимов: road_only, buried_full, buried_segmented."""

from pathlib import Path
from .config import ModelConfig
from .materials import get_road_materials
from .geometry import build_road_geometry
from .loads import apply_physics_and_loads
from .mesh import build_mesh


def build_comsol_model(client, cfg: ModelConfig, solve: bool = False, save_mph: Path | None = None):
    model = client.create(f"wim_{cfg.mode}_{cfg.cache_key()}")
    jm = model.java
    jm.component().create("comp1", True)

    build_road_geometry(jm, cfg)
    mats = get_road_materials(cfg)

    comp = jm.component("comp1")
    bindings = [
        ("asph_top", "geom1_blk_asph_top_dom"),
        ("asph_bot", "geom1_blk_asph_bot_dom"),
        ("base",     "geom1_blk_base_dom"),
        ("subgrade", "geom1_blk_subgrade_dom"),
    ]
    if cfg.mode in ("buried_full", "buried_segmented"):
        bindings.append(("grout", "geom1_blk_groove_dom"))
        if cfg.mode == "buried_full":
            bindings.append(("sensor", "geom1_blk_sensor_dom"))
        else:
            for i in range(6):
                bindings.append(("sensor", f"geom1_blk_seg{i+1}_dom"))

    for idx, (mat_key, dom_name) in enumerate(bindings):
        m = comp.material().create(f"mat_{mat_key}_{idx}", "Common")
        m.selection().named(dom_name)
        m.propertyGroup("def").set("youngsmodulus", str(mats[mat_key]["E"]))
        m.propertyGroup("def").set("poissonsratio", str(mats[mat_key]["nu"]))
        m.propertyGroup("def").set("density", str(mats[mat_key]["rho"]))

    apply_physics_and_loads(jm, cfg)
    build_mesh(jm, cfg)
    if cfg.mode in ("buried_full", "buried_segmented"):
        from .sensor_avg import add_sensor_avg_operators
        add_sensor_avg_operators(jm, cfg)

    std = jm.study().create("std1")
    std.create("stat", "Stationary")
    if solve:
        model.solve()
    if save_mph is not None:
        save_mph.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_mph))
    return model, mats
