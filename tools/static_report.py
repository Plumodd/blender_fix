"""Build the local static-clothing report using data from the saved rigs."""
import hashlib
from html import escape
import json
from pathlib import Path
import shutil

from mmd_report import NAMES, ROOT, OUT, WORK, IMAGES, check, read


PHOTOS = {"站姿": "rest", "左脚抬高 20 厘米": "lift", "静止衣物": "cloth"}
POSES = {"foot.L": "左脚 IK", "foot.R": "右脚 IK", "hand.L": "左手 IK",
         "chest": "转胸 20°", "root": "移动根骨", "FK120": "双膝 120°",
         "FK145": "双膝 145°", "smile": "微笑"}


def build():
    pose = read("static_pose/report.json")
    stress = read("pose_stress/static.json")
    drivers = read("knee/driver-check-static.json")
    check(pose["passed"] and drivers["passed"] and not stress["failures"]
          and stress["static"] and stress["dense"]
          and all(not v["autoexec"] for v in (pose, stress, drivers)), "测试失败或未禁用自动执行")
    gallery, table, details = [], [], []
    counts = dict(poses=0, legs=0, drivers=0)
    data = {}
    for name in NAMES:
        record = read(f"stationary/default/{name}.json")
        blind = read(f"stationary/anonymous/{name}.json")
        result, sweep = pose["models"][name], stress["models"][name]
        digest = hashlib.sha256((OUT / "静态服装" / (name + ".blend")).read_bytes()).hexdigest()
        check(digest == record["sha256"] == result["sha256"] == sweep["sha256"]
              == drivers["sha256"][name], f"{name} 的姿势测试与成品不一致")
        check(record["version"] == blind["version"] == result["version"] == "0.4.0"
              and record["stationary_faces"] == blind["stationary_faces"]
              and record["stationary_vertices"] == result["cloth_vertices"]
              and set(result["poses"]) == set(POSES) and not result["failures"], f"{name} 分区不一致")
        drift = max(v["cloth_max"] for v in result["poses"].values())
        check(drift == 0 and all(not v["cloth_moved"] for v in result["poses"].values())
              and sweep["reset_max"] < 1.e-6 and len(sweep["poses"]) == 134 and
              all(not x["cross_leg"] and not any(x["new_pairs"].values()) for x in sweep["poses"].values()),
              f"{name} 检测到衣物位移或膝部主层新增自交")
        counts["poses"] += len(result["poses"])
        counts["legs"] += len(sweep["poses"])
        counts["drivers"] += sum(v["samples"] for v in drivers["models"][name].values())
        data[name] = {"build": record, "anonymous": blind, "motion": result,
                      "knee_drivers": drivers["models"][name]}
        table.append(f"""<tr><th>{name}</th><td>{record['stationary_faces']:,}</td>
           <td>{record['stationary_vertices']:,}</td><td>{drift*1000:.0f} mm</td>
           <td>{record['body']['quad_percent']:.2f}%</td><td>{record['body']['cf_knee_quads']:,}</td>
           <td>{record['mean_mm']:.2f} mm</td></tr>""")
        slots = "、".join(f"{escape(m['name'])}（{m['static']:,} / {m['total']:,}）"
                         for m in record["slots"] if m["static"])
        details.append(f"""<details><summary>{name}　·　{record['stationary_faces']:,} 个静置面</summary>
            <p>各材质的静置面 / 原始面</p><p>{slots}</p></details>""")
    for title, source in PHOTOS.items():
        img = WORK / "stationary/views" / (source + ".png")
        check(img.is_file() and img.stat().st_size > 10000, f"图片缺失 {img}")
        IMAGES.mkdir(exist_ok=True, parents=True)
        file = IMAGES / ("静态版-" + source + ".png")
        shutil.copyfile(img, file)
        gallery.append(f'<figure><a href="对照图/{file.name}"><img src="对照图/{file.name}" '
                       f'alt="桑多涅 · {title}" width="700" height="896"></a><figcaption>{title}</figcaption></figure>')
    rows = []
    for key, label in POSES.items():
        values = [data[n]["motion"]["poses"][key] for n in NAMES]
        cells = "".join(f'<td>{v["crossings"]["new"]:,}</td>' for v in values)
        rows.append(f'<tr><th>{label}</th>{cells}</tr>')
    html = (ROOT / 'tools/static_report.html').read_text(encoding="utf8")
    fields = {**counts, "version": record["version"], "app": pose["blender"], "gallery": "".join(gallery),
              "table": "".join(table), "breakdown": "".join(details), "crossings": "".join(rows)}
    for key, value in fields.items():
        html = html.replace(f"<!--{key}-->", str(value))
    check("<!--" not in html, "静态服装报告有未填内容")
    (OUT / "静态服装数据.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding="utf8")
    shutil.copyfile(WORK / "pose_stress/static.json", OUT / "静态版双腿测试.json")
    (OUT / "静态服装实测.html").write_text(html, encoding="utf8")
    print("Verified", counts, OUT / "静态服装实测.html")


if __name__ == "__main__":
    build()
