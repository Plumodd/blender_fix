"""Build the self-contained local MMD report from the Blender and Max measurements."""
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "mmd"
OUT = ROOT / "MMD实测"
IMAGES = OUT / "对照图"
VERSION = "0.3.0"
NAMES = ("少女", "桑多涅", "林尼")
SIDES = {".L": "左", ".R": "右"}
BONES = {"upper_arm": "肩", "forearm": "肘", "hand": "腕",
         "thigh": "髋", "shin": "膝", "foot": "踝"}
SWEEPS = {"knee": range(5, 151, 5), "elbow": range(15, 121, 15)}
BASE_ROTATIONS = {90, 110, 115, 120, 125, 130}
TAGS = ("before", "candidate", "keep")
METRICS = {"patella": "膝前轮廓", "gap": "膝窝开口", "calf": "小腿肚",
           "shin": "胫骨前缘", "thickness": "小腿厚度"}
PICTURES = {"原始站姿": "rest", "姿势测试": "posed", "膝部布线": "knee",
            "右膝侧视": "knee/side", "屈膝线框对照": "knee/wire_compare",
            "从头生成": "gui_glb03", "绑定界面": "gui_rig03"}


def read(path):
    return json.loads((WORK / path).read_text(encoding="utf8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare_max(data):
    """Keep the Max rotation in the first column and the actual matched flexion in the second."""
    rotations = [r["max_rotation_deg"] for r in data["candidate"]["rows"]]
    check(BASE_ROTATIONS.issubset(rotations) and rotations == sorted(set(rotations)),
          "Max 基准角度缺失、重复或顺序有误")
    scale = data["candidate"]["rows"][0]["max_shin_mm"]
    means = {}
    for tag in TAGS:
        source = data[tag]
        rows = source["rows"]
        check(source["tag"] == tag and not source["skipped"] and
              [row["max_rotation_deg"] for row in rows] == rotations,
              f"maxeval/{tag}.json 与其他版本的角度不匹配")
        for r in rows:
            check(abs(r["max_shin_mm"] - scale) < .001 and
                  abs(r["max_flex_deg"] - r["blender_flex_deg"]) <= .05 and
                  round(r["max_flex_deg"] - r["max_rotation_deg"], 2) == 2.56,
                  f"{tag} +{r['max_rotation_deg']}° 的胫骨标尺或实测夹角不匹配")
        means[tag] = {}
        for key in METRICS:
            field = key + "_mae_mm"
            value = mean(row[field] for row in rows)
            check(abs(value - source["mean"][field]) < .00001, f"{tag} 的 {field} 均值不匹配")
            means[tag][key] = value

    summary, angles = [], []
    for key, label in METRICS.items():
        cells = "".join(f"<td>{means[tag][key]:.3f}</td>" for tag in TAGS)
        summary.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    for i, degree in enumerate(rotations):
        actual = data["candidate"]["rows"][i]["max_flex_deg"]
        cells = "".join(f"<td>{data[tag]['rows'][i][key + '_mae_mm']:.3f}</td>"
                        for key in ("patella", "gap", "calf") for tag in TAGS)
        angles.append(f'<tr><th scope="row">+{degree}°</th><td>{actual:.2f}°</td>{cells}</tr>')
    finding = ""
    if all(means["keep"][k] < means["candidate"][k] for k in METRICS):
        finding = "保留原顶点的五项均值都更接近 V5。"
    return {"max-table": "".join(summary), "angles": "".join(angles), "scale": f"{scale:.2f}",
            "angle-count": str(len(rotations)),
            "finding": finding, "gap-before": f'{means["before"]["gap"]:.3f}',
            "gap-after": f'{means["candidate"]["gap"]:.3f}',
            "gap-keep": f'{means["keep"]["gap"]:.3f}'}


def surface_summary(report):
    """Validate the same 49 captures and distinguish silhouette and surface errors."""
    for tag in TAGS:
        data = report["results"][tag]
        sample = WORK / "knee" / (tag + ".npz")
        check(data["frames"] == 49 and data["matched_poses"] == 13 and
              hashlib.sha256(sample.read_bytes()).hexdigest() == data["sha256"],
              f"{tag} 三维结果与当前采样不一致")
    table = []
    for k, label in (("mean_mm", "平均"), ("p95_mm", "P95"), ("max_mm", "采样最大")):
        values = "".join(f'<td>{report["results"][t]["summary"][k]:.3f}</td>' for t in TAGS)
        table.append(f'<tr><th scope="row">{label}</th>{values}</tr>')
    return "".join(table)


def clothing_and_stress():
    test, cloth, hem = read("pose_stress/saved.json"), read("cloth/summary.json"), read("hem/summary.json")
    check(not test["trial"] and not test["autoexec"] and test["dense"]
          and not test["failures"] and set(test["models"]) == set(NAMES), "缺少双腿实测")
    for name, group in test["models"].items():
        poses = group["poses"]
        check(len(poses) == 134 and group["reset_max"] < 1.e-6
              and all(not p["cross_leg"] and not any(p["new_pairs"].values()) for p in poses.values()),
              f"{name} 双腿姿势验证失败")
    check(not cloth["missing_angles"] and cloth["clearance_triangles"] == "evaluated"
          and len(cloth["angles"]) == 32 and set(cloth["samples"]) ==
          {n+s for n in NAMES for s in SIDES}, "缺少服装角度或材质层")
    for name, sample in cloth["samples"].items():
        check(sample["source"] == name[:-2]+".blend" and sample["main"]
              and not any(x["peak_new"] for x in sample["main"].values()), f"{name} 主层穿插")
        if name.startswith("林尼"):
            check(sample["regions"]["腿.主层[小腿]×裤"]["peak_total"] == 0 and
                  all(sample["materials"][k]["peak_total"] == 0
                      for k in ("腿带×裤", "腿带2×裤")), "裤口仍有穿插")
    for name in NAMES[:2]:
        item = hem[name]
        check(item["pose_count"] == 57 and not item["failures"] and not item["new_hits"]
              and item["variants"][-1] == "绑定结果", f"{name} 裙摆验证失败")
    fk = sum(key.startswith("FK_") for v in test["models"].values() for key in v["poses"])
    ik = sum(key.startswith("IK_") for v in test["models"].values() for key in v["poses"])
    state = hem["少女"]
    initial, final = (sum(v for k, v in state[t]["by_pose"]["150,150"].items() if k != "self")
                      for t in ("before", "after"))
    return f"""<p><strong>双腿组合</strong>　重开三份成品，测试 {fk} 组 FK 和 {ik} 组 IK，
        共 {fk+ik} 组角色与控制组合，包含双脚固定下蹲、抬脚、跨步和小腿扭转。
        膝周贯通主层未发现新增自交或两腿间相交。<a href="双腿姿势检查.json">逐姿势数据</a></p>
        <p><strong>衣物与腿面</strong>　六侧膝各测 {len(cloth["angles"])} 个屈膝角度。
        林尼的小腿与裤口、腿带与裤口均未检出交叉。少女、桑多涅另各测 57 组裙摆姿势，
        范围延至小腿长度的 85%。少女双膝 150° 时，加入高裙缘修形后，裙摆与小腿、饰件的相交面片对
        从 {initial} 降至 {final}。此处包含位置重合的两层腿面。</p>
        <p class="note">少女前腰原有一对自交。林尼裤管、封片和腿带有原有嵌合，
        运动后有新相交的面片对，仍需检查。极深屈膝时膝窝和小腿会有局部压缩，导出改变三角化后请复查着色。
        <a href="服装交叉检查.json">服装检查</a>　<a href="裙摆检查.json">裙摆检查</a></p>"""


def intersections(bends):
    """Count each resting layer once, even though each pose lists its resting pairs."""
    expected = {region + side + str(a) for region, sweep in SWEEPS.items()
                for side in SIDES for a in sweep}
    notes = []
    for name in NAMES:
        check(len(bends[name]) == 76 and set(bends[name]) == expected, f"{name} 屈曲采样不完整")
        for region, sweep in SWEEPS.items():
            for side, label in SIDES.items():
                joint = name + label + ("膝" if region == "knee" else "肘")
                samples = [bends[name][region + side + str(a)] for a in sweep]
                check(samples[0] and all(s.keys() == samples[0].keys() for s in samples),
                      f"{joint} 的材质层不一致")
                for material, rest in samples[0].items():
                    neutral = rest["neutral"]
                    existing = []
                    for angle, sample in zip(sweep, samples):
                        row = sample[material]
                        count = row.get("existing", row["bent"] - row["new"])
                        check(row["neutral"] == neutral and 0 <= count <= neutral and
                              row["bent"] == count + row["new"], f"{joint} {angle}° 自交记录矛盾")
                        check(row["new"] == 0, f"{joint} {material} {angle}° 出现新增同层自交")
                        existing.append(count)
                    if neutral:
                        notes.append(f"{joint}「{escape(material)}」层静置时有 {neutral} 对相交面，"
                                     f"{len(sweep)} 个屈曲角度中有 {sum(x > 0 for x in existing)} 个"
                                     f"仍检出原有相交，单次最多 {max(existing)} 对。")
    return {"samples": str(sum(len(bends[n]) for n in NAMES)),
            "neutral": "".join(notes) or "这些局部区域静置时也未检出同层自交。"}


def driver_summary(report):
    check(report["passed"] and not report["trial"] and not report["autoexec"],
          "需要正式绑定文件在关闭脚本自动执行时通过的驱动测试")
    sides = [report["models"][name][side] for name in NAMES for side in SIDES]
    keys = len(report["knots"]) - 1
    check(keys > 0 and all(s["keys"] == keys and s["contact_keys"] == 1
                           and s["samples"] > 0 and s["ik_deg"] for s in sides),
          "屈膝驱动测试缺少形态键或姿势采样")
    return {"blender": escape(report["blender"]),
            "drivers": (f"每膝有 {keys} 个屈曲修形键和 1 个扭转及脚踝接触修形键。关闭脚本自动执行并重新打开工程后，"
                        f"双侧共检查 {sum(s['samples'] for s in sides)} 次驱动响应，覆盖 FK、"
                        f"脚部 IK、转髋、小腿扭转和复位。屈曲键的最大插值误差为 "
                        f"{max(s['max_weight_error'] for s in sides):.2g}，"
                        f"对侧修正键最大权重为 {max(s['max_other_weight'] for s in sides):.2g}，"
                        f"复位后顶点单轴最大偏移为 "
                        f"{1000*max(s['reset_max_vertex_delta'] for s in sides):.3g} mm。")}


def landmark_row(name, case):
    cells = []
    for key in ("original", "anonymous", "anonymous_recovered"):
        sample = case[key]
        if sample["status"] == "rejected":
            cells.append('<td class="rejected">未能定位</td>')
        else:
            check(sample["status"] == "predicted" and sample["n"] == 12,
                  f"{name} {key} 定位点数据不完整")
            cells.append(f"<td>{sample['mean_mm']:.2f}</td>")
    return f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>'


def validate_model(name, record, raw, drivers):
    src, mesh = record["source"], record["result"]
    check(mesh["version"] == VERSION and mesh.get("cf_knee_strips", 0) > 0,
          f"{name} 需要 {VERSION} 重建膝部环线后的测试数据")
    check(src["vertices"] == raw["glb_vertices"] and src["triangles"] == raw["triangles"]
          and mesh["retained_vertices"] + mesh["removed_vertices"] == src["vertices"]
          and mesh["retained_vertices"] + mesh["sampled_vertices"] == mesh["vertices"]
          and mesh["retained_weight_rows_checked"] == mesh["retained_vertices"]
          and mesh["bound_weight_rows_checked"] == mesh["vertices"]
          and mesh["knee_correctives"] == 2 * len(drivers["knots"]),
          f"{name} 的顶点、权重或屈膝修正键记录不匹配")
    check(set(record["joints"]) == {bone + side for bone in BONES for side in SIDES}
          and len(record["tests"]) == 26 and len(record["tests"]["shapes"]) == 4,
          f"{name} 的关节、姿势或表情数据不完整")


def render():
    old, bends = read("baseline.json"), read("bends.json")
    ablation = read("ablation.json")["cases"]
    drivers = read("knee/driver-check.json")
    maxeval = {tag: read(f"maxeval/{tag}.json") for tag in TAGS}
    slots = {"version": VERSION, **compare_max(maxeval), **intersections(bends),
             **driver_summary(drivers), "surface": surface_summary(read("metric-review/surface.json")),
             "cloth": clothing_and_stress()}
    output, rows, detail, landmarks = {}, [], [], []
    for name in NAMES:
        raw = read(f"reference/{name}.json")
        glb = OUT / "GLB" / (name + ".glb")
        for sample in (glb, OUT / "绑定结果" / (name + ".blend")):
            check(sample.is_file() and sample.with_suffix(".cmd").is_file(), f"缺少样本或启动器 {sample}")
        check(hashlib.sha256(glb.read_bytes()).hexdigest() == raw["sha256"], f"{name} GLB 校验失败")
        named, blank = read(f"test/{name}.json"), read(f"anonymous/{name}.json")
        validate_model(name, named, raw, drivers)
        validate_model(name + "（匿名）", blank, raw, drivers)
        src, mesh = named["source"], named["result"]
        joints = {k: v*1000 for k, v in named["joints"].items()}
        bare = [1000 * value for value in blank["joints"].values()]
        case = ablation[name + ".glb"]
        landmarks.append(landmark_row(name, case))
        rows.append(f"""<tr><th scope="row">{name}</th>
          <td>{src['vertices']:,} → {mesh['vertices']:,}</td><td>{src['triangles']:,}</td>
          <td>{mesh['quads']:,}</td><td>{mesh['triangles']:,}</td><td>{mesh['quad_percent']:.2f}%</td>
          <td>{src['morphs']}</td><td>{mean(joints.values()):.2f}</td>
          <td>{mean(bare):.2f}</td><td>{named['seconds']:.2f} s</td></tr>""")
        items = []
        for bone, label in BONES.items():
            for suffix, side in SIDES.items():
                mm = joints[bone+suffix]
                items.append(f"""<div class="meter"><span>{side}{label}</span>
                    <meter aria-label="{name}{side}{label}偏差（毫米）" min="0" max="25" value="{mm:.6f}">{mm:.2f}</meter>
                    <b>{mm:.2f}</b></div>""")
        detail.append(f"""<section><h3>{name}</h3><div class="measure">{''.join(items)}</div>
           <p>最大偏差 {max(joints.values()):.2f} mm · {src['materials']} 组材质 · {src['images']} 张贴图<br>
           膝部移除 {mesh['removed_vertices']:,} 个顶点，重新采样 {mesh['sampled_vertices']:,} 个。</p></section>""")
        output[name] = dict(input=raw, v010=old[name]["KEEP"], landmarks=case,
                            normal=named, anonymous=blank, local_intersections=bends[name],
                            knee_drivers={k: v for k, v in drivers.items() if k != "models"},
                            driver_sides=drivers["models"][name])
    output["桑多涅"]["maxeval"] = maxeval
    slots.update(table="".join(rows), detail="".join(detail), landmarks="".join(landmarks),
                 baseline=f'{old["桑多涅"]["KEEP"]["mean_mm"]:.2f}')
    html = (ROOT / "tools/mmd_report.html").read_text(encoding="utf8")
    for key, value in slots.items():
        token = f"<!--{key}-->"
        check(token in html, f"模板缺少 {token}")
        html = html.replace(token, value)
    return html, json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)


def build():
    assets = {WORK / (src + ".png"): IMAGES / (name + ".png") for name, src in PICTURES.items()}
    assets[WORK / "knee/viewer.html"] = OUT / "膝盖互动对照.html"
    for src, name in {"pose_stress/saved": "双腿姿势检查", "cloth/summary": "服装交叉检查",
                      "hem/summary": "裙摆检查", "metric-review/surface": "三维表面距离"}.items():
        assets[WORK / (src + ".json")] = OUT / (name + ".json")
    missing = [str(path) for path in assets if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError("缺少实测图片或互动页面 " + "、".join(missing))
    # Validate all sources before replacing any part of the existing report.
    html, data = render()
    IMAGES.mkdir(exist_ok=True, parents=True)
    for src, dst in assets.items():
        shutil.copyfile(src, dst)
    (OUT / "实测数据.json").write_text(data, encoding="utf8")
    (OUT / "实测报告.html").write_text(html, encoding="utf8")
    print("Created", OUT / "实测报告.html")


if __name__ == "__main__":
    build()
