"""Построение 3D-геометрии: road_only, buried_full (паз + цельный датчик) и buried_segmented (6x20 см)."""

from .config import ModelConfig


def build_road_geometry(java_model, cfg: ModelConfig) -> None:
    geom = java_model.component("comp1").geom().create("geom1", 3)
    geom.lengthUnit("m")

    Lx, Ly = cfg.road_length_x, cfg.road_width_y
    z_cur = 0.0
    for name, h in [
        ("blk_asph_top", cfg.h_asph_top),
        ("blk_asph_bot", cfg.h_asph_bot),
        ("blk_base",     cfg.h_base),
        ("blk_subgrade", cfg.h_subgrade),
    ]:
        z_cur -= h
        blk = geom.create(name, "Block")
        blk.set("size", [Lx, Ly, h])
        blk.set("pos", [-Lx / 2.0, -Ly / 2.0, z_cur])
        blk.set("selresult", True)

    if cfg.mode in ("buried_full", "buried_segmented"):
        # Паз 19 мм (ширина по Y) x 38 мм (глубина по Z) на всю длину 1.30 м (+ запас по X)
        g_len, g_w, g_d = 1.34, 0.019, 0.038
        grv = geom.create("blk_groove", "Block")
        grv.set("size", [g_len, g_w, g_d])
        grv.set("pos", [-g_len / 2.0, -g_w / 2.0, -g_d])
        grv.set("selresult", True)

        s_w, s_h, s_z = 0.0065, 0.0015, abs(cfg.z_eval_m)
        if cfg.mode == "buried_full":
            s_len = 1.30
            sb = geom.create("blk_sensor", "Block")
            sb.set("size", [s_len, s_w, s_h])
            sb.set("pos", [-s_len / 2.0, -s_w / 2.0, -s_z - s_h / 2.0])
            sb.set("selresult", True)
        else:
            # 6 сегментов по 0.20 м с зазором 0.02 м (общая база 6*0.20 + 5*0.02 = 1.30 м)
            n_seg, seg_len, gap = 6, 0.20, 0.02
            x_start = -(n_seg * seg_len + (n_seg - 1) * gap) / 2.0
            for i in range(n_seg):
                sb = geom.create(f"blk_seg{i+1}", "Block")
                sb.set("size", [seg_len, s_w, s_h])
                sb.set("pos", [x_start + i * (seg_len + gap), -s_w / 2.0, -s_z - s_h / 2.0])
                sb.set("selresult", True)

    geom.run()

    eps = 1e-4
    sel_top = java_model.component("comp1").selection().create("sel_top", "Box")
    sel_top.set("entitydim", "2")
    sel_top.set("condition", "allvertices")
    sel_top.set("zmin", str(-eps)); sel_top.set("zmax", str(eps))

    sel_bot = java_model.component("comp1").selection().create("sel_bot", "Box")
    sel_bot.set("entitydim", "2")
    sel_bot.set("condition", "allvertices")
    sel_bot.set("zmin", str(-cfg.total_depth - eps)); sel_bot.set("zmax", str(-cfg.total_depth + eps))
