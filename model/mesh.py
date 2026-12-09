"""Построение тетраэдральной сетки FreeTet с пресетами base / fine."""

from .config import ModelConfig


def build_mesh(java_model, cfg: ModelConfig) -> None:
    comp = java_model.component("comp1")
    mesh = comp.mesh().create("mesh1")
    ft = mesh.create("ftet1", "FreeTet")

    size_top = ft.create("size_top", "Size")
    size_top.selection().geom("geom1", 2)
    size_top.selection().named("sel_top")
    size_top.set("custom", True)
    size_top.set("hmaxactive", True)
    size_top.set("hmax", "0.010" if cfg.mesh_preset == "fine" else "0.015")

    mesh.run()
