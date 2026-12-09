"""
Главная точка входа проекта wim_comsol (Этап 1: модульная сборка и расчёт road_only).

Структура выходных данных:
    build/
    ├── mphl/                              # Собранные .mph-модели COMSOL
    └── result/
        └── <YYYYMMDD_HHMMSS>_<run_tag>/   # Индивидуальная папка каждого запуска (config.json, metrics.json)

Примеры запуска:
    python main.py --dry-run --T -20 --v 60 --asphalt-law master_curve
    python main.py --mode road_only --asphalt-law master_curve --T 20 --v 60 --solve
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from model.config import ModelConfig, FOOTPRINTS
from model.materials import get_road_materials


def make_run_tag(cfg: ModelConfig) -> str:
    t_str = f"{cfg.T_C:g}".replace("-", "m")
    v_str = f"{cfg.v_kmh:g}"
    return f"{cfg.mode}_{cfg.asphalt_law}_T{t_str}_v{v_str}_{cfg.footprint}_{cfg.mesh_preset}_{cfg.cache_key()}"


def prepare_build_paths(cfg: ModelConfig, build_dir: Path, custom_mph: Path | None = None) -> tuple[Path, Path]:
    """Создаёт директории build/mphl и build/result/<timestamp>_<run_tag>."""
    mph_dir = build_dir / "mphl"
    mph_dir.mkdir(parents=True, exist_ok=True)

    run_tag = make_run_tag(cfg)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = build_dir / "result" / f"{stamp}_{run_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    mph_path = custom_mph if custom_mph is not None else (mph_dir / f"{run_tag}.mph")
    return mph_path, run_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Сборка и расчёт МКЭ-модели WIM в COMSOL")
    ap.add_argument("--mode", choices=["road_only", "buried_full", "buried_segmented"], default="road_only")
    ap.add_argument("--asphalt-law", choices=["master_curve", "pnst"], default="master_curve")
    ap.add_argument("--T", type=float, default=20.0, help="Температура покрытия, °C")
    ap.add_argument("--v", type=float, default=60.0, help="Скорость движения, км/ч")
    ap.add_argument("--footprint", choices=list(FOOTPRINTS.keys()), default="square")
    ap.add_argument("--profile", choices=["supergaussian", "uniform", "double_peak"], default="supergaussian")
    ap.add_argument("--x-wheel", type=float, default=0.0, help="Смещение колеса по оси X, м")
    ap.add_argument("--mesh", choices=["base", "fine"], default="base")
    ap.add_argument("--build-dir", type=Path, default=Path("build"), help="Корневая папка артефактов (по умолчанию build)")
    ap.add_argument("--save-mph", type=Path, default=None, help="Переопределить путь сохранения .mph (по умолчанию build/mphl/<tag>.mph)")
    ap.add_argument("--no-save-mph", action="store_true", help="Не сохранять .mph-файл на диск")
    ap.add_argument("--solve", action="store_true", help="Запустить стационарный расчёт в COMSOL")
    ap.add_argument("--dry-run", action="store_true", help="Вывести параметры, пути и модули без запуска COMSOL")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ModelConfig(
        mode=args.mode,
        asphalt_law=args.asphalt_law,
        T_C=args.T,
        v_kmh=args.v,
        footprint=args.footprint,
        profile=args.profile,
        x_wheel_m=args.x_wheel,
        mesh_preset=args.mesh,
    )
    mats = get_road_materials(cfg)
    print(f"[Config] key={cfg.cache_key()} | mode={cfg.mode} | law={cfg.asphalt_law} | T={cfg.T_C:g} °C | v={cfg.v_kmh:g} км/ч | fp={cfg.footprint}")
    print(f"  asph_top: E = {mats['asph_top']['E']/1e9:.3f} ГПа, nu = {mats['asph_top']['nu']:.3f}, f = {mats['asph_top']['f_hz']:.1f} Гц")
    print(f"  asph_bot: E = {mats['asph_bot']['E']/1e9:.3f} ГПа, nu = {mats['asph_bot']['nu']:.3f}, f = {mats['asph_bot']['f_hz']:.1f} Гц")
    print(f"  base:     E = {mats['base']['E']/1e9:.3f} ГПа | subgrade: E = {mats['subgrade']['E']/1e9:.3f} ГПа")

    if args.dry_run:
        run_tag = make_run_tag(cfg)
        print(f"  [dry-run] mph  -> {args.build_dir / 'mphl' / (run_tag + '.mph')}")
        print(f"  [dry-run] res  -> {args.build_dir / 'result' / ('<YYYYMMDD_HHMMSS>_' + run_tag)}")
        return

    mph_path, run_dir = prepare_build_paths(cfg, args.build_dir, args.save_mph)
    save_target = None if args.no_save_mph else mph_path

    # Сохраняем паспорт запуска в build/result/<run_id>/config.json
    (run_dir / "config.json").write_text(
        json.dumps({"config": asdict(cfg), "materials": mats, "mph_path": str(save_target)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    import mph
    from model.builder import build_comsol_model
    from model.postprocess import evaluate_plane_metrics

    client = mph.start()
    model, _ = build_comsol_model(client, cfg, solve=args.solve, save_mph=save_target)

    if args.solve:
        metrics = evaluate_plane_metrics(model, cfg, run_dir=run_dir)
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Результаты сохранены в: {run_dir}")
    if save_target is not None:
        print(f"Модель сохранена в:     {save_target}")


if __name__ == "__main__":
    main()