"""Построение сетки FreeTet с локальным измельчением на верхней грани, пазу и датчике."""

from .config import ModelConfig


def build_mesh(java_model, cfg: ModelConfig) -> None:
    comp = java_model.component("comp1")
    mesh = comp.mesh().create("mesh1")
    ft = mesh.create("ftet1", "FreeTet")

    k = cfg.mesh_scale
    fine = cfg.mesh_preset == "fine"

    size_top = ft.create("size_top", "Size")
    size_top.selection().geom("geom1", 2)
    size_top.selection().named("sel_top")
    size_top.set("custom", True); size_top.set("hmaxactive", True)
    size_top.set("hmax", f"{(0.010 if fine else 0.015) * k:.6f}")

    if cfg.mode in ("buried_full", "buried_segmented"):
        size_g = ft.create("size_groove", "Size")
        size_g.selection().geom("geom1", 3)
        size_g.selection().named("geom1_blk_groove_dom")
        size_g.set("custom", True); size_g.set("hmaxactive", True)
        size_g.set("hmax", f"{(0.007 if fine else 0.015) * k:.6f}")

        if cfg.mode == "buried_full":
            s_doms = ["geom1_blk_sensor_dom"]
        else:
            s_doms = [f"geom1_blk_seg{i+1}_dom" for i in range(6)]
        for idx, dom in enumerate(s_doms):
            sz = ft.create(f"size_s{idx+1}", "Size")
            sz.selection().geom("geom1", 3)
            sz.selection().named(dom)
            sz.set("custom", True); sz.set("hmaxactive", True)
            sz.set("hmax", f"{(0.0025 if fine else 0.005) * k:.6f}")

    mesh.run()