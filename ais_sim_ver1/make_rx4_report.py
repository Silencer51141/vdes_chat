"""将配对、纯噪声、实中频和耗时实验汇成一个独立 HTML。"""
import csv
import json
from pathlib import Path
from string import Template
import sys

import numpy as np
from ais import Config, Channel
from ais.channel import equivalent_frontend, equivalent_noise
from ais.frame import generate_payload
from ais.link import transmit
from ais.sync import detection_profile, BACKGROUND_CAP, CFAR_FACTOR
from ais.wave import to_four
from make_report import STYLE, pct, number, read, plot, table

NAMES = {"fine4":"4 点 · 分数", "peak4":"4 点 · 差分峰", "integer4":"4 点 · 整数",
         "fine1":"1 点 · 末点", "peak1":"1 点 · 差分峰", "legacy8":"原 8 点",
         "phase0":"1 点 · ¼T", "phase1":"1 点 · ½T", "phase2":"1 点 · ¾T"}


def profile(noise=False):
    c = Config()
    rng = np.random.default_rng(42)
    if noise:
        raw = equivalent_noise(c, 8, rng, .5)[:c.length - c.gd // c.ratio]
    else:
        x = transmit(generate_payload(rng), c, base_only=True).base
        raw = equivalent_frontend(x, c, Channel(8, .00731, -3900, 1.7), rng)
    y, g = to_four(raw, c)
    starts, power, bg = detection_profile(y, g)
    gate = CFAR_FACTOR * np.minimum(bg, BACKGROUND_CAP)
    peak = power.argmax()
    title = "纯噪声窗口" if noise else "8 dB 示例帧"
    lines = [f'<article><h3>{title}</h3><svg viewBox="0 0 540 245" role="img" aria-label="{title}的差分检测曲线">']
    x = np.linspace(44, 519, len(starts))
    for value in (0, .1, .2, .3, .4, .5):
        h = 204 - 380*value
        lines.append(f'<path d="M44 {h}H519" stroke="#dae5e6"/><text x="9" y="{h+5}">{value:g}</text>')
    for t in range(3, 12, 2):
        ix = np.interp(t, starts*1000/g.fs, x)
        lines.append(f'<text x="{ix}" y="226">{t}</text>')
    lines.append('<text x="500" y="226">ms</text>')
    for data, color in [(power,"#007568"),(gate,"#c2661d")]:
        points = " ".join(f"{a:.1f},{204-380*b:.2f}" for a,b in zip(x,data))
        lines.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="1.8"/>')
    lines.append(f'<circle cx="{x[peak]}" cy="{204-380*power[peak]}" r="4" fill="#007568"/></svg>')
    result = "检出" if power[peak] > gate[peak] else "拒检"
    lines.append(f'<div class="key"><strong>峰值 {power[peak]:.4f}</strong><span style="color:#a24b00">峰处门限 {gate[peak]:.4f}</span>{result}</div></article>')
    return "".join(lines)


def build(folder):
    meta = json.loads((folder/"study.json").read_text())
    real_meta = json.loads((folder/"ais_if.json").read_text())
    args, real_args = meta["arguments"], real_meta["arguments"]
    if meta["config"] != real_meta["config"] or meta["config"] != vars(Config()) or real_args["mode"] != "joint":
        raise ValueError("报告针对默认配置和 joint 模式，请核对两份 JSON")
    paired, real, times = [read(folder/(name+".csv")) for name in ("paired","ais_if","timing")]
    dbs = sorted(args["snr"])
    by_db = {db: {r["mode"]:r for r in paired if r["esn0_db"]==db} for db in dbs}
    if len(real) != len(real_args["snr"]) or any(set(rows) != set(NAMES) for rows in by_db.values()):
        raise ValueError("仿真结果缺少档位或方案")
    with (folder/"detection.csv").open(encoding="utf-8-sig") as f:
        det = {(r["esn0_db"] if r["esn0_db"]=="noise" else float(r["esn0_db"]),float(r["factor"])):r
               for r in csv.DictReader(f)}
    alpha = meta["factor"]
    fa = det["noise", alpha]
    def chart(label, key):
        return plot(label, [(NAMES[m], [(db,by_db[db][m][key]) for db in dbs])
                            for m in ("peak4","integer4","fine4","fine1")])
    def stats(rows):
        return table(["dB","拒检","失锁","BER₁₆₈","错包 / 总帧","PER","95% 区间","定时 μs","频偏 Hz"],
                     [[f'{r["esn0_db"]:g}',int(r["no_detection"]),int(r["miss"]),number(r["ber168"]),
                       f'{r["packet_errors"]:.0f} / {r["frames"]:.0f}',pct(r["per"]),
                       f'{pct(r["per_lo95"])} – {pct(r["per_hi95"])}',
                       f'{r["timing_rmse_us"]:.2f}',f'{r["cfo_rmse_hz"]:.2f}'] for r in rows])
    modes = ["legacy8","peak4","integer4","fine4","peak1","fine1"]
    compare = table(["dB",*[NAMES[m] for m in modes]],
                    [[f"{db:g}",*[pct(rows[m]["per"]) for m in modes]] for db,rows in by_db.items()])
    levels = [k for key,k in det if key=="noise"]
    gates = table(["倍率","空窗触发","虚警率","95% 区间",*[f"{db:g} dB" for db in dbs[:3]]],
                  [[f"{k:g}",r["triggers"],pct(float(r["rate"])),
                    f'{pct(float(r["lo95"]))} – {pct(float(r["hi95"]))}',
                    *[pct(float(det[db,k]["rate"])) for db in dbs[:3]]]
                   for k in levels for r in [det["noise",k]]])
    focus = min(dbs, key=lambda d:abs(d-8))
    f = by_db[focus]
    panels, buttons = [], []
    for db, rows in by_db.items():
        attr = "true" if db==focus else "false"
        buttons.append(f'<button aria-pressed="{attr}" aria-controls="panel{len(panels)}">{db:g} dB</button>')
        body = table(["方案","错包","PER","BER₁₆₈","定时 μs","仅本方案错","仅默认错"],
                     [[NAMES[m],int(r["packet_errors"]),pct(r["per"]),number(r["ber168"]),
                       f'{r["timing_rmse_us"]:.2f}',int(r["worse"]),int(r["better"])] for m,r in rows.items()])
        hide = "" if db==focus else " hidden"
        panels.append(f'<div id="panel{len(panels)}"{hide}>{body}</div>')
    timing = table(["方案","中位数 ms/帧","最短组 ms/帧","最长组 ms/帧"],
                   [[NAMES[r["mode"]], *[f"{r[k]:.3f}" for k in ("median_ms","min_ms","max_ms")]]
                    for r in times])
    snr = " ".join(str(v) for v in args["snr"])
    real_snr = " ".join(str(v) for v in real_args["snr"])
    tpl = Template(Path(__file__).with_name("rx4_template.html").read_text(encoding="utf-8"))
    html = tpl.substitute(style=STYLE, n=f'{args["frames"]:,}', total=f'{len(dbs)*args["frames"]:,}',
        real_total=f'{len(real)*real_args["frames"]:,}', noise=f'{args["noise"]:,}', seed=args["seed"],
        real_seed=real_args["seed"], n_real=real_args["frames"], db=f"{focus:g}",
        base=pct(f["fine4"]["per"]), peak=pct(f["peak4"]["per"]), single=pct(f["fine1"]["per"]),
        integer=pct(f["integer4"]["per"]), old=pct(f["legacy8"]["per"]),
        rms=f'{f["fine4"]["timing_rmse_us"]:.2f}', peak_rms=f'{f["peak4"]["timing_rmse_us"]:.2f}',
        wins=int(f["peak4"]["worse"]), losses=int(f["peak4"]["better"]),
        false=pct(float(fa["rate"])), false_count=fa["triggers"], alpha=f"{alpha:g}",
        gates=gates, profiles=profile()+profile(True), timing=timing,
        compare=compare, panels="".join(panels), buttons="".join(buttons),
        curves=chart("整包误包率 · PER","per")+chart("已检出帧的载荷误码率 · BER","ber168"),
        stats=stats([r["fine4"] for r in by_db.values()]), real=stats(real),
        python=meta["python"], numpy=meta["numpy"], snr=snr, real_snr=real_snr,
        workers=args["workers"], real_workers=real_args["workers"],
        n_plain=args["frames"], noise_plain=args["noise"])
    (folder/"report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv)>1 else Path("runs/rx4"))
