"""Общая оркестрация сборки COMSOL-модели из модулей config, materials, geometry, loads, mesh."""

from pathlib import Path
from .config import ModelConfig
from .materials import get_road_materials
from .geometry import build_road_geometry
from .loads import apply_physics_and_loads
from .mesh import build_mesh


def build_comsol_model(client, cfg: ModelConfig, solve: bool = False, save_mph: Path | None = None):
    """Собирает модель в COMSOL через MPh-клиент и опционально запускает стационарный расчёт."""
    if cfg.mode != "road_only":
        raise NotImplementedError("На Этапе 1 реализован режим road_only; buried_full/segmented подключаются на Этапе 3.")

    model = client.create(f"wim_{cfg.mode}_{cfg.cache_key()}")
    jm = model.java
    jm.component().create("comp1", True)

    build_road_geometry(jm, cfg)
    mats = get_road_materials(cfg)

    comp = jm.component("comp1")
    for layer_key, blk_name in [
        ("asph_top", "geom1_blk_asph_top_dom"),
        ("asph_bot", "geom1_blk_asph_bot_dom"),
        ("base",     "geom1_blk_base_dom"),
        ("subgrade", "geom1_blk_subgrade_dom"),
    ]:
        m = comp.material().create(f"mat_{layer_key}", "Common")
        m.selection().named(blk_name)
        m.propertyGroup("def").set("youngsmodulus", str(mats[layer_key]["E"]))
        m.propertyGroup("def").set("poissonsratio", str(mats[layer_key]["nu"]))
        m.propertyGroup("def").set("density", str(mats[layer_key]["rho"]))

    apply_physics_and_loads(jm, cfg)
    build_mesh(jm, cfg)

    std = jm.study().create("std1")
    std.create("stat", "Stationary")
    if solve:
        model.solve()
    if save_mph is not None:
        save_mph.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_mph))
    return model, mats
