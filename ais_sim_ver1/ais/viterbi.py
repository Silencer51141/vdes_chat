"""16 状态非相干差分 Viterbi。先读 demodulate，再看分支如何打分和回溯。

符号下标 k 从 0 开始。用 bk 表示第 k 个 NRZI 电平，取值 0 或 1。
    源状态  s = [b(k−4), b(k−3), b(k−2), b(k−1)]    共 16 种
    分支    e = [b(k−4), b(k−3), b(k−2), b(k−1), bk] 共 32 种
    目标状态 j = [        b(k−3), b(k−2), b(k−1), bk] 共 16 种
五个电平用于生成局部相位路径。最终比较的是波形路径的差分，不直接比较相角。
"""
from functools import lru_cache
import numpy as np
from .frame import nrzi_encode
from .wave import gmsk, gaussian, smooth

MEMORY = 4
STATES = 2 ** MEMORY
BRANCHES = 2 * STATES
RX_BT = 0.55   # 额外接收高斯平滑的 BT。与发送端 BT=0.4 分开设置。
RX_SPAN = 4    # 平滑滤波器总跨度，单位 T


def demodulate(iq, c, mode="joint", *, phase=None):
    """输入已同步的复基带，输出 NRZI 电平。在 link.decode 中再作 NRZI 逆变换。"""
    start = initial_state(c)
    scores = branch_metrics(iq, c, mode, phase=phase)
    return traceback(scores, start)


def initial_state(c):
    """仅用已知的前四个上升段零初始化。从第 5 个电平开始由网格判决。"""
    ramp = np.zeros(MEMORY, dtype=np.uint8)
    known_levels = nrzi_encode(ramp, c.initial)
    # 初态 0 时四个零产生 1010，二进制转十进制为 10。初态 1 时为 5。
    state = 0
    for bit in known_levels:
        state = 2 * state + int(bit)
    return state


def transitions():
    """逐条给出源状态、四位写法、新电平、目标状态、分支号。"""
    for state in range(STATES):
        for bit in (0, 1):
            branch = 2 * state + bit     # 在右侧追加新电平
            target = branch % STATES    # 去掉最左边的旧电平，只留低四位
            yield state, format(state, "04b"), bit, target, branch


def rx_filter(x, c):
    """接收和本地模板做相同的平滑，减小差分乘积中的高频噪声。"""
    taps = gaussian(RX_BT, c.sps, RX_SPAN)
    return smooth(x, taps)


@lru_cache(16)
def templates(c):
    """预先算出 32 条分支的差分参考。整个仿真同一配置只需做一次。

    返回 one、two、end1、end2。行号是分支号 e。one 有 2S 列，另外三个
    各有 S 列，S=c.sps。end1 和 end2 只给最后一条分支补充末位观测。
    """
    paths = []
    for branch in range(BRANCHES):
        # 例如分支 13 写作 01101，每位都是一个 NRZI 电平。
        levels = np.array([int(bit) for bit in format(branch, "05b")], dtype=np.uint8)

        # GMSK 有记忆。只跟踪五个电平，窗口之外用首尾电平各延拓 3T。
        # 这是有限记忆近似。中间三个码元用于常规度量，末码元用于终止。
        extended = np.pad(levels, 3, mode="edge")
        local_iq = rx_filter(gmsk(extended, c), c)
        symbols = local_iq.reshape(-1, c.sps)
        # 第 0..2 行是左填充，第 3 行是 k−4，第 4..7 行对应 k−3 到 k。
        paths.append(symbols[4:8])

    # paths 维度为 (32, 4, S)。只归一化本地模板，接收样点保留其幅度。
    paths = np.array(paths)
    paths /= np.maximum(abs(paths), 1e-12)
    a = paths[:, 0]  # k−3
    b = paths[:, 1]  # k−2
    d = paths[:, 2]  # k−1
    last = paths[:, 3]  # k，仅终止时使用
    one = np.hstack([b * a.conj(), d * b.conj()])
    two = d * a.conj()
    return one, two, last * d.conj(), last * b.conj()


def match_all(observed, local):
    """每个观测窗口与 32 个模板求复内积实部。返回 [窗口数, 32] 的分数表。

    写成双层循环时，第 i 行第 e 列就是
        np.sum(observed[i] * np.conj(local[e])).real
    einsum 中 i 是窗口，k 是分支，j 是窗口内样点。只对 j 求和。
    """
    return np.einsum("ij,kj->ik", observed, local.conj()).real


def branch_metrics(iq, c, mode="joint", *, phase=None):
    """计算分支分数 λ。256 个符号减去 4 个初始符号，共 252 行、32 列。

    第 0 行对应 k=4，比较码元 1、2、3 的相位变化。新电平 b4 通过
    高斯成形影响邻近波形。每行偏移一个符号，最后一行对应 k=255。
    """
    if mode not in ("1T", "2T", "joint"):
        raise ValueError("mode 只能选 1T、2T 或 joint")
    symbols = rx_filter(iq, c).reshape(-1, c.sps)
    if len(symbols) < MEMORY + 1:
        raise ValueError("至少需要 5 个符号")

    one, two, end1, end2 = templates(c)
    # 符号速率对照。先在原网格平滑，再同步选取观测和参考的同一列。
    # one 的前半与后半各留一个样点，仍然计算两个 1T 和一个 2T。
    if phase is not None:
        if not isinstance(phase, (int, np.integer)) or not 0 <= phase < c.sps:
            raise ValueError("phase 需要是符号内的合法整数采样下标")
        symbols = symbols[:, phase:phase+1]
        one = one[:, phase::c.sps]
        two, end1, end2 = (x[:, phase:phase+1] for x in (two, end1, end2))
    width = symbols.shape[1]
    scores = np.zeros((len(symbols) - MEMORY, BRANCHES))

    if mode in ("1T", "joint"):
        # delay1 的首行是 r2·r1*，下一行是 r3·r2*。相邻两行拼成 2S 列。
        delay1 = symbols[2:-1] * symbols[1:-2].conj()
        paired = np.hstack([delay1[:-1], delay1[1:]])
        # 中间每个 1T 差分被两个相邻窗口使用，因此各取一半权重。
        scores += 0.5 * match_all(paired, one)
        # 第一对和最后一对仅用了一次，需要补上另半份。
        scores[0] += 0.5 * (one[:, :width].conj() @ delay1[0]).real
        scores[-1] += 0.5 * (one[:, width:].conj() @ delay1[-1]).real
        # 常规窗口只到倒数第二个码元。额外利用最后一个码元，不强制尾位为 1。
        last_pair = symbols[-1] * symbols[-2].conj()
        scores[-1] += (end1.conj() @ last_pair).real

    if mode in ("2T", "joint"):
        # 跳过中间一个码元，首行是 r3·r1*，每个窗口只有 S 个差分样点。
        delay2 = symbols[3:-1] * symbols[1:-3].conj()
        scores += match_all(delay2, two)
        last_pair = symbols[-1] * symbols[-3].conj()
        scores[-1] += (end2.conj() @ last_pair).real

    # joint 执行以上两个 if，相加后共用一次回溯。
    return scores


def traceback(scores, start_state):
    """加、比、选，再整帧回溯。相关越大越好，所以每步保留较大值。

    想逐个查看目标状态的两条候选路径，见 teaching.py 中的逐状态实现。
    这里把 16 个目标状态的计算并排执行，用于大批量仿真。
    """
    # 除唯一可达初态外，其余状态初始为 −∞。不能全部填 0。
    best = np.full(STATES, -np.inf)
    best[start_state] = 0.0
    took_high = np.empty((len(scores), STATES), dtype=bool)

    for step, branch_row in enumerate(scores):
        # 加。每个源状态有 0、1 两条出边，repeat(2) 让累计分数与分支号对齐。
        totals = best.repeat(2) + branch_row
        # 比。到目标 j 的两条分支编号为 j 和 j+16，前驱为 j//2 和 j//2+8。
        low = totals[:STATES]
        high = totals[STATES:]
        # 选。若相等，固定选低编号前驱。每个时刻每个状态只需记录一位。
        took_high[step] = high > low
        best = np.maximum(low, high)

    # 从最终得分最大的状态反推。当前状态最后一位就是本步新进入的电平。
    state = int(best.argmax())
    result = np.zeros(len(scores) + MEMORY, dtype=np.uint8)
    for step in range(len(scores) - 1, -1, -1):
        result[step + MEMORY] = state % 2
        older_bit = int(took_high[step, state])
        state = state // 2 + 8 * older_bit

    # 回到初态后，将其四位按高位在前的顺序补回，组成完整 256 个电平。
    result[:MEMORY] = [int(bit) for bit in format(state, "04b")]
    return result
