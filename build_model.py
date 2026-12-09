import argparse
import csv
from pathlib import Path
import jpype
import mph


# =============================================================================
# 1. КОНФИГУРАЦИЯ МОДЕЛИ
# =============================================================================
ROAD_X_MIN, ROAD_X_MAX = -0.80, 1.50
ROAD_Y_HALF = 0.60

ROAD_LAYERS = [
    ("asph_top", "Asphalt Top",    0.05, 3.5e9, 0.35, 2400.0),
    ("asph_bot", "Asphalt Bottom", 0.08, 2.5e9, 0.35, 2350.0),
    ("base",     "Crushed Stone",  0.25, 3.0e8, 0.35, 2100.0),
    ("subgrade", "Subgrade Soil",  0.62, 6.0e7, 0.40, 1850.0),
]

# Слои, модуль которых задаётся глобальным параметром COMSOL
E_PARAM_NAME = {"asph_top": "E_asph_top", "asph_bot": "E_asph_bot"}

GROOVE_W = 0.019
GROOVE_D = 0.038
GROOVE_MARGIN_X = 0.05
EPOXY_MAT = dict(E=3.0e9, nu=0.35, rho=1400.0)

SENSOR_W = 0.0065
SENSOR_H = 0.0015

SENSOR_CONFIGS = {
    "multi": [
        ("s_main",  0.00, 1.00),
        ("s_aux1", -0.10, 0.08),
        ("s_aux2", -0.20, 0.08),
        ("s_aux3", -0.30, 0.08),
    ],
    "full": [
        ("s_full", -0.30, 1.30),  # один сплошной датчик на всю общую длину [-0.30, 1.00]
    ],
}


def make_segmented_sensors(n_seg=6, seg_len=0.20, seg_gap=0.02, x_center=0.35):
    """Генерирует массив из n_seg одинаковых отрезков, симметрично относительно x_center."""
    total_len = n_seg * seg_len + (n_seg - 1) * seg_gap
    x0 = x_center - total_len / 2.0
    return [(f"s_seg{i+1}", round(x0 + i * (seg_len + seg_gap), 6), seg_len) for i in range(n_seg)]

TIRE_PARAMS = {
    "x_tire": "0[m]",
    "y_tire": "0[m]",
    "ny_sg": "6",
    "F_load": "25000[N]",
    "W_tire": "0.24[m]",
    "L_tire": "0.20[m]",
    "pedestal": "0.35",
    "edge_r": "0.01[m]",
    "profile_id": "0",
}

X_TIRE_SWEEP = ["-0.25", "-0.10", "0.0", "0.25", "0.50"]


def add_box_selection(comp, tag, entity_dim, xmin, xmax, ymin, ymax, zmin, zmax, condition="inside"):
    sel = comp.selection().create(tag, "Box")
    sel.label(tag)
    sel.set("entitydim", jpype.JInt(entity_dim))
    sel.set("xmin", str(xmin))
    sel.set("xmax", str(xmax))
    sel.set("ymin", str(ymin))
    sel.set("ymax", str(ymax))
    sel.set("zmin", str(zmin))
    sel.set("zmax", str(zmax))
    sel.set("condition", condition)
    return sel


def add_union_selection(comp, tag, entity_dim, input_tags):
    sel = comp.selection().create(tag, "Union")
    sel.label(tag)
    sel.set("entitydim", jpype.JInt(entity_dim))
    sel.set("input", input_tags)
    return sel


def build_model(
    mode="buried",
    sensors_cfg="multi",
    profile_id=0,
    x_sweep=None,
    run_study=False,
    e_asph_gpa=3.5,
    e_epoxy_gpa=3.0,
    layers="both",
    top_hmax=0.015,
    piezo_hmax=0.005,
    epoxy_hmax=0.015,
    no_sweep=False,
    x0=0.35,
    mech_only=False,
    seg_n=6,
    seg_len=0.20,
    seg_gap=0.02,
    out=None,
):
    """
    mode:
      - 'road_only': чистое дорожное полотно, без паза и датчиков
      - 'buried':    паз с эпоксидкой + датчик на глубине 19 мм
      - 'flush':     паз с эпоксидкой + датчик заподлицо с поверхностью
    layers:
      - 'both': E нижнего асфальта масштабируется вместе с верхним (E_bot = E_top * 2.5/3.5)
      - 'top':  меняется только верхний слой
    no_sweep: без Parametric Sweep; x_tire — обычный параметр (задаётся x0 или из скрипта)
    mech_only: пьезоэлемент — упругое тело без пьезо/электростатики (быстрее; для карт напряжений)
    """
    assert mode in ("road_only", "buried", "flush")
    assert sensors_cfg in (*SENSOR_CONFIGS, "segmented")
    assert layers in ("both", "top")
    if sensors_cfg == "segmented":
        sensors = make_segmented_sensors(n_seg=seg_n, seg_len=seg_len, seg_gap=seg_gap)
    else:
        sensors = SENSOR_CONFIGS[sensors_cfg]
    has_sensors = mode in ("buried", "flush")
    use_piezo = has_sensors and not mech_only
    x_sweep = x_sweep or X_TIRE_SWEEP

    # Имя файла: при параметрах по умолчанию совпадает со старым форматом
    seg_tag = f"seg{seg_n}x{int(round(seg_len*100))}cm_g{int(round(seg_gap*1000))}mm" if sensors_cfg == "segmented" else sensors_cfg
    suffix = f"{mode}_{seg_tag}_p{profile_id}" if has_sensors else mode
    if abs(e_asph_gpa - 3.5) > 1e-6:
        suffix += f"_E{e_asph_gpa:g}GPa"
    if has_sensors and abs(e_epoxy_gpa - 3.0) > 1e-6:
        suffix += f"_ep{e_epoxy_gpa:g}GPa"
    if has_sensors and abs(piezo_hmax - 0.005) > 1e-6:
        suffix += f"_hp{int(round(piezo_hmax * 1000))}mm"
    if has_sensors and no_sweep:
        suffix += "_ns"
    if has_sensors and mech_only:
        suffix += "_mech"

    out_mph = Path(out) if out else Path(f"wim_{suffix}.mph")
    out_mph.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_mph.with_name(f"wim_voltages_{out_mph.stem.removeprefix('wim_')}.csv")

    client = mph.start()
    pymodel = client.create(f"WIM_{mode}")
    model = pymodel.java

    for k, v in TIRE_PARAMS.items():
        model.param().set(k, v)
    model.param().set("profile_id", str(profile_id))

    # --- Модули материалов как глобальные параметры ---
    e_top = e_asph_gpa * 1e9
    e_top_base, e_bot_base = ROAD_LAYERS[0][3], ROAD_LAYERS[1][3]
    e_bot = e_bot_base * e_top / e_top_base if layers == "both" else e_bot_base
    model.param().set("E_asph_top", f"{e_top:.6g}[Pa]")
    model.param().set("E_asph_bot", f"{e_bot:.6g}[Pa]")
    model.param().set("E_epoxy", f"{e_epoxy_gpa * 1e9:.6g}[Pa]")
    model.param().set("nu_epoxy", "0.35")
    model.param().set("E_sensor", "2.5e9[Pa]")
    if has_sensors and no_sweep:
        model.param().set("x_tire", f"{x0}[m]")

    comp = model.component().create("comp1", True)
    geom = comp.geom().create("geom1", 3)

    # --- Слои дороги ---
    z_top = 0.0
    layer_z_bounds = {}
    road_lx = ROAD_X_MAX - ROAD_X_MIN
    road_ly = 2.0 * ROAD_Y_HALF

    for tag, _, thick, _, _, _ in ROAD_LAYERS:
        z_bot = z_top - thick
        blk = geom.create(f"blk_{tag}", "Block")
        blk.set("pos", [str(ROAD_X_MIN), str(-ROAD_Y_HALF), str(z_bot)])
        blk.set("size", [str(road_lx), str(road_ly), str(thick)])
        layer_z_bounds[tag] = (z_bot, z_top)
        z_top = z_bot
    z_model_bot = z_top

    # --- Паз и датчики (только для buried / flush) ---
    if has_sensors:
        x_min_s = min(x0_ for _, x0_, _ in sensors)
        x_max_s = max(x0_ + length for _, x0_, length in sensors)
        groove_x0 = x_min_s - GROOVE_MARGIN_X
        groove_lx = (x_max_s + GROOVE_MARGIN_X) - groove_x0

        blk_g = geom.create("blk_groove", "Block")
        blk_g.set("pos", [str(groove_x0), str(-GROOVE_W / 2.0), str(-GROOVE_D)])
        blk_g.set("size", [str(groove_lx), str(GROOVE_W), str(GROOVE_D)])

        if mode == "buried":
            z_s_top = -0.019 + SENSOR_H / 2.0
            z_s_bot = -0.019 - SENSOR_H / 2.0
        else:
            z_s_top = 0.0
            z_s_bot = -SENSOR_H

        for tag, x0_, length in sensors:
            blk_s = geom.create(f"blk_{tag}", "Block")
            blk_s.set("pos", [str(x0_), str(-SENSOR_W / 2.0), str(z_s_bot)])
            blk_s.set("size", [str(length), str(SENSOR_W), str(SENSOR_H)])

    geom.run("fin")

    # --- Выборки ---
    eps = 1e-4
    fp_sel_tags = []

    if has_sensors:
        sensor_sel_tags, gnd_sel_tags = [], []
        for i, (tag, x0_, length) in enumerate(sensors, start=1):
            s_dom = f"sel_dom_{tag}"
            add_box_selection(
                comp, s_dom, 3,
                x0_ - eps, x0_ + length + eps,
                -SENSOR_W / 2.0 - eps, SENSOR_W / 2.0 + eps,
                z_s_bot - eps, z_s_top + eps,
            )
            sensor_sel_tags.append(s_dom)

            gnd_tag = f"sel_gnd_{i}"
            add_box_selection(
                comp, gnd_tag, 2,
                x0_ - eps, x0_ + length + eps,
                -SENSOR_W / 2.0 - eps, SENSOR_W / 2.0 + eps,
                z_s_bot - eps, z_s_bot + eps,
            )
            gnd_sel_tags.append(gnd_tag)

            fp_tag = f"sel_fp_{i}"
            add_box_selection(
                comp, fp_tag, 2,
                x0_ - eps, x0_ + length + eps,
                -SENSOR_W / 2.0 - eps, SENSOR_W / 2.0 + eps,
                z_s_top - eps, z_s_top + eps,
            )
            fp_sel_tags.append(fp_tag)

        add_union_selection(comp, "sel_piezo_all", 3, sensor_sel_tags)
        add_union_selection(comp, "sel_gnd_all", 2, gnd_sel_tags)

        add_box_selection(
            comp, "sel_groove_box", 3,
            groove_x0 - eps, groove_x0 + groove_lx + eps,
            -GROOVE_W / 2.0 - eps, GROOVE_W / 2.0 + eps,
            -GROOVE_D - eps, eps,
        )
        sel_epoxy = comp.selection().create("sel_epoxy", "Difference")
        sel_epoxy.label("sel_epoxy")
        sel_epoxy.set("entitydim", jpype.JInt(3))
        sel_epoxy.set("add", ["sel_groove_box"])
        sel_epoxy.set("subtract", ["sel_piezo_all"])

    for tag, _, _, _, _, _ in ROAD_LAYERS:
        z_bot, z_top_l = layer_z_bounds[tag]
        box_tag = f"sel_box_{tag}"
        add_box_selection(
            comp, box_tag, 3,
            ROAD_X_MIN - eps, ROAD_X_MAX + eps,
            -ROAD_Y_HALF - eps, ROAD_Y_HALF + eps,
            z_bot - eps, z_top_l + eps,
        )
        if tag == "asph_top" and has_sensors:
            diff = comp.selection().create(f"sel_dom_{tag}", "Difference")
            diff.label(f"sel_dom_{tag}")
            diff.set("entitydim", jpype.JInt(3))
            diff.set("add", [box_tag])
            diff.set("subtract", ["sel_groove_box"])
        else:
            add_union_selection(comp, f"sel_dom_{tag}", 3, [box_tag])

    add_box_selection(comp, "sel_bottom", 2, ROAD_X_MIN - eps, ROAD_X_MAX + eps, -ROAD_Y_HALF - eps, ROAD_Y_HALF + eps, z_model_bot - eps, z_model_bot + eps)
    add_box_selection(comp, "sel_top", 2, ROAD_X_MIN - eps, ROAD_X_MAX + eps, -ROAD_Y_HALF - eps, ROAD_Y_HALF + eps, -eps, eps)
    add_box_selection(comp, "sel_xmin", 2, ROAD_X_MIN - eps, ROAD_X_MIN + eps, -ROAD_Y_HALF - eps, ROAD_Y_HALF + eps, z_model_bot - eps, eps)
    add_box_selection(comp, "sel_xmax", 2, ROAD_X_MAX - eps, ROAD_X_MAX + eps, -ROAD_Y_HALF - eps, ROAD_Y_HALF + eps, z_model_bot - eps, eps)
    add_box_selection(comp, "sel_ymin", 2, ROAD_X_MIN - eps, ROAD_X_MAX + eps, -ROAD_Y_HALF - eps, -ROAD_Y_HALF + eps, z_model_bot - eps, eps)
    add_box_selection(comp, "sel_ymax", 2, ROAD_X_MIN - eps, ROAD_X_MAX + eps, ROAD_Y_HALF - eps, ROAD_Y_HALF + eps, z_model_bot - eps, eps)
    add_union_selection(comp, "sel_sides", 2, ["sel_xmin", "sel_xmax", "sel_ymin", "sel_ymax"])

    # --- Материалы ---
    def add_iso_material(mat_tag, label, sel_tag, E, nu, rho):
        mat = comp.material().create(mat_tag, "Common")
        mat.label(label)
        mat.selection().named(sel_tag)
        mat.propertyGroup("def").set("youngsmodulus", str(E))
        mat.propertyGroup("def").set("poissonsratio", str(nu))
        mat.propertyGroup("def").set("density", str(rho))

    for tag, label, _, E, nu, rho in ROAD_LAYERS:
        add_iso_material(f"mat_{tag}", label, f"sel_dom_{tag}", E_PARAM_NAME.get(tag, E), nu, rho)

    if has_sensors:
        add_iso_material("mat_epoxy", "Epoxy Compound", "sel_epoxy",
                 **{**EPOXY_MAT, "E": "E_epoxy", "nu": "nu_epoxy"})

        mat_pvdf = comp.material().create("mat_pvdf", "Common")
        mat_pvdf.label("PVDF Piezo" if use_piezo else "PVDF (elastic)")
        mat_pvdf.selection().named("sel_piezo_all")
        mat_pvdf.propertyGroup("def").set("density", "1780")
        mat_pvdf.propertyGroup("def").set("youngsmodulus", "E_sensor")
        mat_pvdf.propertyGroup("def").set("poissonsratio", "0.34")


        if use_piezo:
            pg_sc = mat_pvdf.propertyGroup().create("StrainCharge", "Strain-charge form")
            s11 = "1/E_sensor"
            s12 = "-0.34/E_sensor"
            s44 = "2*(1+0.34)/E_sensor"
            sE = [
                s11, s12, s12, 0, 0, 0,
                s12, s11, s12, 0, 0, 0,
                s12, s12, s11, 0, 0, 0,
                0, 0, 0, s44, 0, 0,
                0, 0, 0, 0, s44, 0,
                0, 0, 0, 0, 0, s44,
            ]
            pg_sc.set("sE", [str(v) for v in sE])
            d_mat = [
                0, 0,  0,
                0, 0,  0,
                0, 0, -34e-12,
                0, 0,  0,
                0, 0,  0,
                0, 0,  0,
            ]
            pg_sc.set("dET", [str(v) for v in d_mat])
            pg_sc.set("epsilonrT", ["12", "0", "0", "0", "12", "0", "0", "0", "12"])

    # --- Переменные нагрузки (4 профиля: 0..3) ---
    intop = comp.cpl().create("intop_top", "Integration")
    intop.selection().named("sel_top")

    var = comp.variable().create("var_load")
    var.set("ux", "(x - x_tire) / (W_tire/2)")
    var.set("uy", "(y - y_tire) / (L_tire/2)")
    var.set("ax", "W_tire/2 - edge_r")
    var.set("ay", "L_tire/2 - edge_r")
    var.set("wx", "if(abs(x - x_tire) <= ax, 1, if(abs(x - x_tire) < W_tire/2, 0.5*(1 + cos(pi*(abs(x - x_tire) - ax)/edge_r)), 0))")
    var.set("wy", "if(abs(y - y_tire) <= ay, 1, if(abs(y - y_tire) < L_tire/2, 0.5*(1 + cos(pi*(abs(y - y_tire) - ay)/edge_r)), 0))")
    var.set("prof_sg",      "exp(-2*(ux^4))")
    var.set("prof_bimod",   "0.5*(exp(-((ux + 0.55)/0.3)^2) + exp(-((ux - 0.55)/0.3)^2))")
    var.set("prof_left",    "exp(-((ux + 0.45)/0.45)^2)")
    var.set("prof_right",   "exp(-((ux - 0.45)/0.45)^2)")
    var.set("prof_x",       "if(profile_id==0, prof_sg, if(profile_id==1, prof_bimod, if(profile_id==2, prof_left, prof_right)))")
    var.set("prof_y",       "exp(-2*(abs(uy)^ny_sg))")
    var.set("p_raw",        "wx * wy * prof_y * (pedestal + (1 - pedestal) * prof_x)")
    var.set("p_tire",       "F_load * p_raw / max(intop_top(p_raw), 1e-12[m^2])")

    # --- Физика ---
    solid = comp.physics().create("solid", "SolidMechanics", "geom1")
    fix = solid.create("fix1", "Fixed", 2)
    fix.selection().named("sel_bottom")
    rol = solid.create("rol1", "Roller", 2)
    rol.selection().named("sel_sides")
    bndl = solid.create("bndl1", "BoundaryLoad", 2)
    bndl.selection().named("sel_top")
    bndl.set("FperArea", ["0", "0", "-p_tire"])

    if use_piezo:
        pzm = solid.create("pzm1", "PiezoelectricMaterialModel", 3)
        pzm.selection().named("sel_piezo_all")
        pzm.set("ConstitutiveRelation", "StrainCharge")

        es = comp.physics().create("es", "Electrostatics", "geom1")
        es.selection().named("sel_piezo_all")
        ccnp = es.create("ccnp1", "ChargeConservationPiezo", 3)
        ccnp.selection().named("sel_piezo_all")
        gnd = es.create("gnd1", "Ground", 2)
        gnd.selection().named("sel_gnd_all")
        for i, fp_sel in enumerate(fp_sel_tags, start=1):
            fp = es.create(f"fp{i}", "FloatingPotential", 2)
            fp.selection().named(fp_sel)
            fp.set("Q0", "0")

        pze = comp.multiphysics().create("pze1", "PiezoelectricEffect", 3)
        pze.set("Solid_physics", "solid")

    # --- Сетка ---
    mesh = comp.mesh().create("mesh1")

    size_top_bnd = mesh.create("size_top_bnd", "Size")
    size_top_bnd.selection().geom("geom1", 2)
    size_top_bnd.selection().named("sel_top")
    size_top_bnd.set("custom", jpype.JBoolean(True))
    size_top_bnd.set("hmaxactive", jpype.JBoolean(True))
    size_top_bnd.set("hmax", str(top_hmax))

    if has_sensors:
        size_piezo = mesh.create("size_piezo", "Size")
        size_piezo.selection().named("sel_piezo_all")
        size_piezo.set("custom", jpype.JBoolean(True))
        size_piezo.set("hmaxactive", jpype.JBoolean(True))
        size_piezo.set("hmax", str(piezo_hmax))
        size_piezo.set("hminactive", jpype.JBoolean(True))
        size_piezo.set("hmin", "0.001")

        size_epoxy = mesh.create("size_epoxy", "Size")
        size_epoxy.selection().named("sel_epoxy")
        size_epoxy.set("custom", jpype.JBoolean(True))
        size_epoxy.set("hmaxactive", jpype.JBoolean(True))
        size_epoxy.set("hmax", str(epoxy_hmax))
    else:
        size_top = mesh.create("size_top", "Size")
        size_top.selection().named("sel_dom_asph_top")
        size_top.set("custom", jpype.JBoolean(True))
        size_top.set("hmaxactive", jpype.JBoolean(True))
        size_top.set("hmax", "0.025")

    mesh.create("ftet1", "FreeTet")
    mesh.run()

    # --- Исследование ---
    std = model.study().create("std1")
    std.create("stat", "Stationary")
    if has_sensors and not no_sweep:
        param_sweep = std.create("param", "Parametric")
        param_sweep.set("pname", ["x_tire"])
        param_sweep.set("plistarr", [" ".join(x_sweep)])
        param_sweep.set("punit", ["m"])

    pymodel.save(str(out_mph))
    print(f"[{mode}] Модель сохранена: {out_mph.resolve()}")

    if run_study:
        pymodel.solve("Study 1")
        pymodel.save(str(out_mph))
        if use_piezo and not no_sweep:
            exprs = [f"es.fp{i}.V0" for i in range(1, len(sensors) + 1)]
            x_vals = pymodel.evaluate("x_tire")
            v_cols = [pymodel.evaluate(e) for e in exprs]
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["x_tire_m"] + [tag for tag, _, _ in sensors])
                for idx in range(len(x_sweep)):
                    writer.writerow([float(x_vals[idx])] + [float(col[idx]) for col in v_cols])
            print(f"[{mode}] Напряжения сохранены: {out_csv.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["road_only", "buried", "flush"], default="road_only")
    parser.add_argument("--sensors", choices=["multi", "full", "segmented"], default="multi")
    parser.add_argument("--seg-n", type=int, default=6, help="Число сегментов для --sensors segmented")
    parser.add_argument("--seg-len", type=float, default=0.20, help="Длина сегмента, м (по умолчанию 0.20)")
    parser.add_argument("--seg-gap", type=float, default=0.02, help="Зазор между сегментами, м (по умолчанию 0.02)")
    parser.add_argument("--profile", type=int, choices=[0, 1, 2, 3], default=0)
    parser.add_argument("--x-list", type=str, default="", help='Пример: --x-list="-0.18,0.35"')
    parser.add_argument("--e-asph", type=float, default=3.5, help="Модуль Юнга asph_top, ГПа")
    parser.add_argument("--e-epoxy", type=float, default=3.0, help="Модуль Юнга эпоксидки, ГПа")
    parser.add_argument("--layers", choices=["both", "top"], default="both",
                        help="both: E нижнего асфальта масштабируется вместе с верхним; top: только верхний")
    parser.add_argument("--top-hmax", type=float, default=0.015, help="Макс. размер сетки на верхней грани, м")
    parser.add_argument("--piezo-hmax", type=float, default=0.005, help="Макс. размер сетки в пьезоэлементе, м")
    parser.add_argument("--epoxy-hmax", type=float, default=0.015, help="Макс. размер сетки в эпоксидке, м (для карт напряжений: 0.005)")
    parser.add_argument("--no-sweep", action="store_true", help="Без Parametric Sweep (x_tire — обычный параметр)")
    parser.add_argument("--x0", type=float, default=0.35, help="x_tire при --no-sweep, м")
    parser.add_argument("--mech-only", action="store_true", help="PVDF как упругое тело, без пьезо/электростатики")
    parser.add_argument("--out", type=str, default="", help="Путь выходного .mph")
    parser.add_argument("--solve", action="store_true")
    args = parser.parse_args()
    x_list = [v.strip() for v in args.x_list.split(",") if v.strip()] if args.x_list else None
    build_model(
        mode=args.mode,
        sensors_cfg=args.sensors,
        profile_id=args.profile,
        x_sweep=x_list,
        run_study=args.solve,
        e_asph_gpa=args.e_asph,
        e_epoxy_gpa=args.e_epoxy,
        layers=args.layers,
        top_hmax=args.top_hmax,
        piezo_hmax=args.piezo_hmax,
        epoxy_hmax=args.epoxy_hmax,
        no_sweep=args.no_sweep,
        x0=args.x0,
        mech_only=args.mech_only,
        seg_n=args.seg_n,
        seg_len=args.seg_len,
        seg_gap=args.seg_gap,
        out=args.out or None,
    )