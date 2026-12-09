"""Построение 3D-геометрии слоёв дорожной одежды и пространственных выборок в COMSOL."""

from .config import ModelConfig


def build_road_geometry(java_model, cfg: ModelConfig) -> None:
    """Создаёт 4-слойный блок дороги (road_only) и выборки доменов/границ."""
    geom = java_model.component("comp1").geom().create("geom1", 3)
    geom.lengthUnit("m")

    Lx, Ly = cfg.road_length_x, cfg.road_width_y
    z0 = 0.0
    layers = [
        ("blk_asph_top", cfg.h_asph_top),
        ("blk_asph_bot", cfg.h_asph_bot),
        ("blk_base",     cfg.h_base),
        ("blk_subgrade", cfg.h_subgrade),
    ]

    z_cur = z0
    for name, h in layers:
        z_cur -= h
        blk = geom.create(name, "Block")
        blk.set("size", [Lx, Ly, h])
        blk.set("pos", [-Lx / 2.0, -Ly / 2.0, z_cur])
        blk.set("selresult", True)

    geom.run()

    # Выборки границ (верхняя грань, нижнее основание, боковые грани)
    eps = 1e-4
    sel_top = java_model.component("comp1").selection().create("sel_top", "Box")
    sel_top.set("entitydim", "2")
    sel_top.set("zmin", str(-eps)); sel_top.set("zmax", str(eps))

    sel_bot = java_model.component("comp1").selection().create("sel_bot", "Box")
    sel_bot.set("entitydim", "2")
    sel_bot.set("zmin", str(-cfg.total_depth - eps)); sel_bot.set("zmax", str(-cfg.total_depth + eps))
