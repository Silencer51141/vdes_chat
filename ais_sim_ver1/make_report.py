"""从两个入口的 CSV 生成可离线阅读的中文图表。只用标准库。"""
import csv
import json
import math
import sys
from pathlib import Path
from html import escape

COLORS = ["#506698", "#c2661d", "#00826f", "#9b4380"]


def read(path):
    """CSV 中仅 mode 为文字。先把其他列转为数值，避免把 10 dB 排在 8 dB 前。"""
    with path.open(encoding="utf-8-sig") as f:
        rows = []
        for record in csv.DictReader(f):
            row = {}
            for name, value in record.items():
                row[name] = value if name == "mode" else float(value)
            rows.append(row)
        return rows


def number(v):
    """误码率保留四位有效数字，小值自动显示为科学计数法。"""
    return "0" if v == 0 else f"{v:.4g}"


def pct(v):
    """把 0 到 1 的概率换成百分数。"""
    return "0" if v == 0 else f"{100*v:.4g}%"


def table(header, rows):
    """将列标题与每一行的值组成一个可横向滚动的表格。"""
    th = "".join(f"<th>{s}</th>" for s in header)
    lines = "".join("<tr>"+"".join(f"<td>{s}</td>" for s in r)+"</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{lines}</tbody></table></div>'


def plot(label, series):
    """series 由若干组（曲线名，点列）组成，单个点依次为 Es/N0 和测量值。"""
    # 纵轴的零事件单独画在分隔线下，不能在对数坐标里用极小正数代替。
    xx = sorted(set(x for _, points in series for x, _ in points))
    yy = [y for _, pts in series for _, y in pts if y > 0]
    lo = math.floor(math.log10(min(yy))) if yy else -3
    hi = max(lo+1, math.ceil(math.log10(max(yy))) if yy else 0)
    def xp(x):
        # 横轴按实际 dB 间隔绘制。仅有一档时避免除以零。
        return 68+(x-xx[0])/max(xx[-1]-xx[0], 1)*434
    def yp(y):
        # SVG 的 y 坐标向下增大，概率越大越靠上。零值固定放在虚线下。
        return 22+(hi-math.log10(y))/(hi-lo)*212 if y > 0 else 263
    buf = [f'<article><h3>{label}</h3><svg viewBox="0 0 540 320" role="img" aria-label="{label}">']
    for power in range(lo, hi+1):
        y = yp(10**power)
        buf.append(f'<path d="M58 {y}H514" stroke="#dce3e5"/><text x="49" y="{y+4}" text-anchor="end">1e{power}</text>')
    buf.append('<path d="M58 248H514" stroke="#BBC5CB" stroke-dasharray="4 4"/><text x="49" y="267" text-anchor="end">0 次</text>')
    for x in xx:
        buf.append(f'<text x="{xp(x)}" y="288" text-anchor="middle">{x:g}</text>')
    buf.append('<text x="276" y="312" text-anchor="middle">Es/N₀ (dB)</text>')
    legend = []
    for i, (name, pairs) in enumerate(series):
        # 颜色与输入顺序对应。第四条曲线用虚线，便于区分重叠结果。
        col = COLORS[i]
        name = escape(name)
        legend.append(f'<span style="color:{col}">● {name}</span>')
        line = ""
        last = False
        for x, y in pairs:
            if y > 0:
                line += ("L" if last else "M")+f"{xp(x):.2f},{yp(y):.2f} "
            last = y > 0
        if line:
            dash = ' stroke-dasharray="5 4"' if i == 3 else ""
            buf.append(f'<path d="{line}" stroke="{col}" fill="none" stroke-width="2.1"{dash}/>')
        for x, y in pairs:
            dx = (i-1.5)*5 if y == 0 else 0
            buf.append(f'<circle cx="{xp(x)+dx}" cy="{yp(y)}" r="3" stroke="{col}" stroke-width="1.5" fill="white"><title>{name} · {x:g} dB · {y:.5g}</title></circle>')
    return "".join(buf)+'</svg><div class="key">'+"".join(legend)+'</div></article>'


STYLE = """
*{box-sizing:border-box}body{background:#eef3f4;color:#173047;font:15px/1.68 "Microsoft YaHei","PingFang SC",sans-serif;margin:0}
main{max-width:1190px;margin:auto;padding:32px 30px 60px}header{padding:32px 34px;background:#112f43;color:white;border-radius:13px}
header p{color:#d5e8f0;margin:8px 0 0}strong{color:#007464}header b{color:#83e0cc;letter-spacing:2px;font:600 13px monospace}
h1{font-size:clamp(23px,3vw,34px);margin:10px 0}h2{margin:32px 0 10px;font-size:22px}h3{margin:0 0 12px;font-size:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}article,.scroll{background:white;border:1px solid #dee6e9;border-radius:10px;padding:18px;min-width:0}
svg{width:100%;display:block;fill:#486074;font:13px Arial,sans-serif}.key{display:flex;justify-content:center;gap:16px;flex-wrap:wrap;font-size:13px;font-weight:bold}
.scroll{overflow:auto;padding:0}table{border-collapse:collapse;text-align:right;width:100%;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
th,td{padding:10px 13px;border-bottom:1px solid #e6edef}th{background:#dfebed;color:#2b4658}tr:hover{background:#f1faf8}
td:first-child,th:first-child{text-align:left}small{color:#52697a;font-size:13px}p{margin:10px 0 15px}
@media(max-width:800px){main{padding:15px}.grid{grid-template-columns:1fr}article{padding:12px}}
@media print{body{background:white}main{padding:0}article,tr,.scroll{break-inside:avoid}h2{break-after:avoid}th,td{padding:5px;font-size:11px}.scroll{overflow:visible}}
"""


def main(folder):
    """从两个入口各自的输出目录（应为同一路径）读取参数、误码率和同步结果。"""
    real, comp, sync = [read(folder/(n+".csv")) for n in ("ais_if", "compare", "sync")]
    a, b = [json.loads((folder/(n+".json")).read_text(encoding="utf-8")) for n in ("ais_if", "compare")]
    c = a["config"]
    modes = ["1T", "2T", "joint"]
    bymode = {m:[r for r in comp if r["mode"]==m] for m in modes}
    def curve(rows, field):
        return sorted((r["esn0_db"], r[field]) for r in rows)
    def rates(field):
        return [(n, curve(bymode[m], field)) for n, m in zip(["1T","2T","联合"], modes)]+[
            ("实中频 "+real[0]["mode"], curve(real, field))]
    head = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>AIS 单时隙收发仿真</title><style>{STYLE}</style><main>
    <header><b>AIS &nbsp; / &nbsp; GMSK &nbsp; · &nbsp; SIMULATION</b>
    <h1>单时隙收发与差分 Viterbi 解调</h1>
    <p>{c["rate"]} Bd　·　BT = {c["bt"]}　·　发射 {c["sps"]} 点/符号　·　接收 {a.get("rx_fs",c["sps"]*c["rate"])//c["rate"]} 点/符号　·　{c["ratio"]} 倍 CIC　·　实中频 {c["if_hz"]/1e6:g} MHz</p>
    <p>每档实中频 {real[0]["frames"]:,.0f} 帧，配对实验 {comp[0]["frames"]:,.0f} 帧。种子分别为 {a["arguments"]["seed"]} 和 {b["arguments"]["seed"]}。</p></header>"""
    out = [head, "<h2>01　解调结果</h2>"]
    if c != b["config"]:
        out.append("<p>注意，两组配置有差异，请核对 JSON 文件。</p>")
    out.append("<p>三种度量共用每一帧的噪声、时延、多普勒和同步结果。实中频链路独立运行。悬停在点上可查看数值。零事件单列在虚线下方，横向略微错开。</p>")
    out += ['<div class="grid">', plot("原始数据位误码率 · BER", rates("ber168")),
            plot("误包率 · PER", rates("per")), "</div>"]
    out.append("<h2>02　实中频链路</h2>")
    out.append(table(["Es/N₀ (dB)", "错误比特数", "BER₁₆₈", "BER₂₅₆", "错包 / 总包", "PER", "PER 的 95% 区间", "定时 μs", "频偏 Hz"],
        [[f'{r["esn0_db"]:g}', int(r["bit_errors"]), number(r["ber168"]), number(r["ber256"]),
          f'{r["packet_errors"]:.0f} / {r["frames"]:.0f}', pct(r["per"]),
          f'{pct(r["per_lo95"])} – {pct(r["per_hi95"])}', f'{r["timing_rmse_us"]:.2f}', f'{r["cfo_rmse_hz"]:.2f}'] for r in real]))
    out.append("<p><small>未检出计入 PER。BER 和均方根误差仅统计已检出帧，含验帧失败包。BER₁₆₈ 按发送端原始数据位位置计分。BER₂₅₆ 含标志和缓冲区。零错包的置信区间仍有正上限。</small></p>")
    out.append("<h2>03　等效链路配对实验</h2>")
    rows = []
    for x, y, z in zip(*(bymode[m] for m in modes)):
        rows.append([f'{x["esn0_db"]:g}', number(x["ber168"]), number(y["ber168"]),
                     "<strong>"+number(z["ber168"])+"</strong>", pct(x["per"]), pct(y["per"]),
                     "<strong>"+pct(z["per"])+"</strong>", int(z["packet_errors"])])
    out.append(table(["Es/N₀ (dB)", "1T BER", "2T BER", "联合 BER", "1T PER", "2T PER", "联合 PER", "联合错包数"], rows))
    out.append("<h2>04　帧捕获、定时与频偏</h2>")
    out.append("<p>已检出帧中，捕获误差达到半个符号即记为失锁。定时图按各自锁定样本统计。单延迟和两种精估计共享相同的初次定时结果。</p>")
    coarse = ("去均值差分峰","peak") if "peak_miss" in sync[0] else ("半符号粗搜","half")
    ts = [("差分检测","diff"), coarse, ("整数采样","integer"), ("分数定时","fine")]
    fs = [("差分峰","diff"), ("单延迟","lag"), ("加权 M&M","mm"), ("局部谱峰","ml")]
    out += ['<div class="grid">', plot("锁定后定时 RMSE · μs", [(n,curve(sync,k+"_locked_us")) for n,k in ts]),
            plot("频偏 RMSE · Hz", [(n,curve(sync,k+"_hz")) for n,k in fs]), "</div><br>"]
    out.append(table(["Es/N₀ (dB)", "差分失锁", "精搜失锁", "整数 μs", "分数 μs", "差分峰 Hz", "单延迟 Hz", "M&M Hz", "谱峰 Hz"],
        [[f'{r["esn0_db"]:g}', int(r["diff_miss"]), int(r["fine_miss"])]+[f"{r[k]:.3f}" for k in
        ("integer_locked_us","fine_locked_us","diff_hz","lag_hz","mm_hz","ml_hz")] for r in sync]))
    out.append("<p><small>本报告使用每帧恒定的时延、频移、初相和带限高斯噪声。单帧已知存在，未测试空窗口虚警。采用 Wilson 双侧 95% 误包率区间。详细参数、算法和统计口径见项目 README。</small></p></main></html>")
    html = "\n".join(out)
    (folder/"report.html").write_text(html, encoding="utf-8")
    overview(folder, html)


def overview(folder, html):
    """另外导出同一组矢量图，便于插入文档。"""
    import re
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="910" '
             'viewBox="0 0 1160 910" font-family="Microsoft YaHei, sans-serif" fill="#183448">',
             '<rect width="1160" height="910" fill="#f0f5f6"/>',
             '<text x="28" y="40" font-size="24" font-weight="bold">AIS　单时隙收发与同步性能</text>',
             '<text x="1132" y="38" font-size="15" text-anchor="end">对数纵轴　·　虚线下为零事件</text>']
    for i, art in enumerate(re.findall(r'<article>(.*?)</article>', html)):
        title = re.search(r'<h3>(.*?)</h3>', art)[1]
        chart = re.search(r'<svg [^>]+>(.*?)</svg>', art)[1]
        legend = re.findall(r'<span style="color:(.*?)">● (.*?)</span>', art)
        parts.append(f'<g transform="translate({22+i%2*566},{62+i//2*420})">'
                     '<rect width="550" height="404" rx="10" fill="white"/>'
                     f'<text x="20" y="30" font-size="18" font-weight="bold">{title}</text>'
                     f'<g transform="translate(4,40)" font-size="13" fill="#486074">{chart}</g>')
        for j, (color, name) in enumerate(legend):
            parts.append(f'<text x="{34+122*j}" y="384" fill="{color}" font-size="15">● {name}</text>')
        parts.append('</g>')
    (folder/"overview.svg").write_text("".join(parts)+'</svg>', encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
