"""讲解专用。这里故意用两层 for 循环展开加、比、选，不追求运行速度。

main_experiment.py --demo 会核对本文件的逐状态回溯和 viterbi.py 的快速回溯。
两者共用分支模板，另在第 44 个电平处用逐点乘法核对两条分支的分数。
"""
import numpy as np
from .config import Channel
from .viterbi import initial_state, rx_filter, templates, traceback, STATES, MEMORY


def example_channel(db, c):
    """两个演示使用同一个固定例子。若自定义搜索界限，保持真值在界限内。"""
    delay = float(np.clip(0.00731, c.delay_min, c.delay_max))
    return Channel(esn0=db, delay=delay, cfo=-min(3900.0, c.max_cfo), phase=1.7)


class Lesson:
    """把同一段讲解输出到终端和 UTF-8 文本，方便复制数值做笔记。"""
    def __init__(self, path):
        self.path = path
        self.lines = []

    def __call__(self, message):
        print(message)
        self.lines.append(message)

    def finish(self):
        """运行到最后才写文件，避免把尚未核对完的讲解当成完整输出。"""
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def show_bits(values):
    """把一维数组 [0,1,1] 显示为 011，不改变位序。"""
    return "".join(str(int(bit)) for bit in values)


def walk_trellis(scores, start):
    """逐个目标状态算路径分，返回判决电平、全部累计分数及完整回溯状态。

    history[step, s] 是处理了 step 个新电平之后，到状态 s 的最大累计分数。
    读者可以在 if low_total >= high_total 处设置条件断点，观察一对候选。
    """
    steps = len(scores)
    history = np.full((steps + 1, STATES), -np.inf)
    history[0, start] = 0.0
    previous = np.zeros((steps, STATES), dtype=int)

    # 逐行处理分支表，每一行相当于新进入一个电平。
    for step in range(steps):
        for target in range(STATES):
            # 固定目标的低四位，在最左边补 0 或 1，就有两个可能的五位分支。
            low_branch = target
            high_branch = target + STATES
            # 去掉右侧的新电平，得到各自前驱。
            low_source = low_branch // 2
            high_source = high_branch // 2

            # 加。历史最优累计分数 + 当前分支分数。
            low_total = history[step, low_source] + scores[step, low_branch]
            high_total = history[step, high_source] + scores[step, high_branch]

            # 比、选。相同得分固定选低编号，与快速版的平局规则一致。
            if low_total >= high_total:
                history[step + 1, target] = low_total
                previous[step, target] = low_source
            else:
                history[step + 1, target] = high_total
                previous[step, target] = high_source

    # 从最后一行挑最高分状态，沿着保存的前驱下标走回起点。
    path = np.zeros(steps + 1, dtype=int)
    path[-1] = history[-1].argmax()
    for step in range(steps - 1, -1, -1):
        path[step] = previous[step, path[step + 1]]

    # 初态给前四位，此后每经过一条分支就多得到一位。
    output = [int(bit) for bit in format(path[0], "04b")]
    for state in path[1:]:
        output.append(state % 2)
    return np.array(output, dtype=np.uint8), history, path


def score_one_branch(symbols, c, k, branch):
    """不用批量矩阵运算，单算内部某个 k 的一条分支。首末行有专用权重，略过。"""
    if not MEMORY < k < len(symbols) - 1:
        raise ValueError("演示只选普通内部窗口，要求 4 < k < 最后一个下标")
    one, two, _, _ = templates(c)
    # 各取一个符号的复波形，逐点相乘，得到 3 组差分观测。
    first = symbols[k - 3]
    middle = symbols[k - 2]
    last = symbols[k - 1]
    observed_a = middle * first.conj()
    observed_b = last * middle.conj()
    observed_c = last * first.conj()

    # 本地 1T 模板的左右两段各长 S 点，2T 模板长 S 点。
    ref_a = one[branch, :c.sps]
    ref_b = one[branch, c.sps:]
    ref_c = two[branch]
    # Re{D·P*} = I_D I_P + Q_D Q_P。相位越接近，得分越大。
    a = np.sum((observed_a * ref_a.conj()).real)
    b = np.sum((observed_b * ref_b.conj()).real)
    d = np.sum((observed_c * ref_c.conj()).real)
    return a, b, d


def explain_survivor(iq, c, tables, log):
    """选择最终回溯路径上的一个状态，打印其两条候选分支，核验每步分数。"""
    start = initial_state(c)
    joint = tables["joint"]
    slow_levels, history, path = walk_trellis(joint, start)
    fast_levels = traceback(joint, start)
    np.testing.assert_array_equal(slow_levels, fast_levels)

    # k=43 是第 44 个电平。前四位构成初态，所以行下标为 39。
    k = 43
    step = k - MEMORY
    target = path[step + 1]
    log(f"\n展开 k={k}，分数表行号 {step}，目标状态 {target}（{target:04b}）")
    log(f"模板比较的是码元 {k-3}、{k-2}、{k-1} 的整段波形。")
    symbols = rx_filter(iq, c).reshape(-1, c.sps)

    for branch in (target, target + STATES):
        source = branch // 2
        a, b, d = score_one_branch(symbols, c, k, branch)
        one_score = (a + b) / 2
        two_score = d
        joint_score = one_score + two_score
        for mode, score in (("1T", one_score), ("2T", two_score), ("joint", joint_score)):
            np.testing.assert_allclose(score, tables[mode][step, branch], atol=1e-10)
        old = history[step, source]
        log(f"分支 {branch:02d}（{branch:05b}），前驱 {source:02d}（{source:04b}），追加 {branch%2}")
        log(f"  1T=({a:.5f} + {b:.5f})/2 = {one_score:.5f}，2T={d:.5f}")
        log(f"  历史 {old:.5f} + 联合分支 {joint_score:.5f} = 候选 {old+joint_score:.5f}")

    log(f"保留前驱 {path[step]}，目标累计分数 {history[step+1, target]:.5f}。")
    log(f"回溯到此时，取目标状态最低位 {target%2}，得到的是 NRZI 电平。")
    log(f"逐状态版与快速版的全部 {len(fast_levels)} 个电平一致。")
