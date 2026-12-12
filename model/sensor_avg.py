"""Объёмное среднее напряжение сигма_z в датчике (по секциям)."""
import numpy as np
from .config import ModelConfig


def sensor_domains(cfg: ModelConfig) -> list[str]:
    if cfg.mode == "buried_full":
        return ["geom1_blk_sensor_dom"]
    return [f"geom1_blk_seg{i+1}_dom" for i in range(6)]


def add_sensor_avg_operators(jm, cfg: ModelConfig) -> None:
    """Вызывать до model.solve(); повторный вызов безопасен."""
    comp = jm.component("comp1")
    existing = {str(t) for t in comp.cpl().tags()}
    for i, dom in enumerate(sensor_domains(cfg)):
        tag = f"int_sens{i+1}"
        if tag in existing:
            continue
        op = comp.cpl().create(tag, "Integration")
        op.set("opname", tag)
        op.selection().geom("geom1", 3)
        op.selection().named(dom)


def _eval(model, expr: str) -> float:
    for e in (expr, "comp1." + expr):
        try:
            return float(np.ravel(model.evaluate(e))[0])
        except Exception:
            last = e
    raise RuntimeError(f"Не удалось вычислить {last}")


def eval_sensor_avg(model, cfg: ModelConfig) -> dict:
    n = len(sensor_domains(cfg))
    num = den = 0.0
    out = {}
    for i in range(n):
        a = _eval(model, f"int_sens{i+1}(-solid.sz)")
        v = _eval(model, f"int_sens{i+1}(1)")
        if n > 1:
            out[f"sz_avg_seg{i+1}_kPa"] = round(a / v / 1e3, 2)
        num += a
        den += v
    out["sz_sensor_avg_kPa"] = round(num / den / 1e3, 3)
    return out