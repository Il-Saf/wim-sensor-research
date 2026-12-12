"""Конфигурация расчётной модели (ModelConfig) и детерминированный ключ кэша."""

from dataclasses import dataclass, asdict
import hashlib
import json

FOOTPRINTS = {
    "wide_short":  (0.32, 0.20),
    "med_wide":    (0.26, 0.20),
    "square":      (0.24, 0.24),
    "med_long":    (0.22, 0.28),
    "narrow_long": (0.20, 0.32),
}

@dataclass(frozen=True)
class ModelConfig:
    mode: str = "road_only"                # road_only | buried_full | buried_segmented
    asphalt_law: str = "master_curve"      # master_curve | pnst
    T_C: float = 20.0                      # Температура покрытия, °C
    v_kmh: float = 60.0                    # Скорость движения колеса, км/ч
    footprint: str = "square"              # Ключ из FOOTPRINTS
    profile: str = "supergaussian"         # supergaussian | uniform | double_peak
    wheel_load_N: float = 25000.0          # Вертикальная нагрузка на колесо, Н
    x_wheel_m: float = 0.0                 # Поперечное смещение центра колеса, м
    z_eval_m: float = -0.019               # Глубина оценки напряжений (плоскость датчика), м
    mesh_preset: str = "base"              # base | fine
    side_bc: str = "roller"                  # free | roller (боковые грани блока)

    # Геометрия расчётного блока дороги, м
    road_length_x: float = 4.60
    road_width_y: float = 3.60
    h_asph_top: float = 0.05
    h_asph_bot: float = 0.08
    h_base: float = 0.25
    h_subgrade: float = 1.62

    E_sensor: float = 2.5e9
    grout_scale: float = 1.0               # Множитель модуля упругости заливочного компаунда
    nu_grout: float = -1.0                 # <0: из модели PU200; иначе заданное значение
    mesh_scale: float = 1.0                # множитель всех размеров hmax сетки

    @property
    def footprint_dims(self) -> tuple[float, float]:
        if self.footprint not in FOOTPRINTS:
            raise ValueError(f"Неизвестное пятно контакта: {self.footprint}")
        return FOOTPRINTS[self.footprint]

    @property
    def total_depth(self) -> float:
        return self.h_asph_top + self.h_asph_bot + self.h_base + self.h_subgrade

    def cache_key(self) -> str:
        """Уникальный ключ расчёта, включающий все физические и сеточные параметры."""
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
