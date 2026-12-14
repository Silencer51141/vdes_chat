"""把一帧分支分数变成可离线打开的回溯演示。用法 python make_trellis_demo.py runs

Python 计算并核对幸存路径，浏览器只查表。下标 k 是新进入的电平，
分数表中实际应读第 k−4 行。页面不需要服务器或网络。
"""
import json
import sys
from pathlib import Path
import numpy as np
from ais.teaching import walk_trellis
from ais.viterbi import MEMORY, STATES


def prepare(path):
    """从演示 NPZ 还原初态，把分数表和累计分数表一同导出。"""
    with np.load(path, allow_pickle=False) as data:
        scores = data["scores"]
        decided = data["decided"]
        # 前 4 位是接收机已知的上升段电平。这里从已判决结果中取出。
        start = int(decided[:MEMORY] @ np.array([8, 4, 2, 1]))
        output, history, path_states = walk_trellis(scores, start)
        np.testing.assert_array_equal(output, decided)
        mode = str(data["mode"]) if "mode" in data else "joint"

    # 初始几步有些状态尚不可达。JSON 不允许负无穷，用 null 表示。
    rows = []
    for row in history:
        rows.append([float(x) if np.isfinite(x) else None for x in row])
    return dict(scores=scores.tolist(), history=rows, path=path_states.tolist(),
                mode=mode, memory=MEMORY, states=STATES)


def main(folder):
    """把页面样式和演示数据合并为一个自包含文件，移动该文件也能打开。"""
    dataset = prepare(folder / "demo_ais.npz")
    template = (Path(__file__).parent / "ais" / "trellis_template.html").read_text(encoding="utf-8")
    encoded = json.dumps(dataset, allow_nan=False, separators=(",", ":"))
    # 防止带有特殊字符的文字意外终止页面内的数据标签。
    encoded = encoded.replace("<", "\\u003c")
    page = template.replace("__TRELLIS_DATA__", encoded)
    (folder / "trellis_demo.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
