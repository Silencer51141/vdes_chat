"""把电平变成波形，再把实中频还原为低速复数 IQ。

sps 决定一个符号如何展开。ratio 决定基带和中频之间如何换算。
两者默认为 8 和 448，下面各函数不会把这两个倍率混用。
"""
from functools import lru_cache
from dataclasses import replace
import numpy as np
from .frame import bits


@lru_cache(16)
def _decimator(sps):
    """加窗 sinc。截止频率 1.65 Rs，默认 65 抽头。保留 MSK 累加后采样的约定。"""
    half = 4 * sps
    n = np.arange(-half, half + 1)
    phases = []
    for phase in range(4):
        # gmsk 的第 i 点对应 (i+1)/sps，目标第 j 点对应 (j+1)/4。
        offset = (phase + 1) * sps / 4 - 1
        base = int(offset)
        h = np.sinc(3.3 / sps * (n - (offset - base))) * np.kaiser(len(n), 7)
        phases.append((base, h / h.sum()))
    return phases


def to_four(y, c):
    """CIC 输出 → 4Rs IQ 和配套的同步/解调配置。返回配置仅描述新网格。"""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y):
        raise ValueError("需要一维非空 IQ")
    if c.sps == 4:
        return y, c
    grid = replace(c, sps=4, ratio=round(c.ratio * c.sps / 4))
    half = 4 * c.sps
    padded = np.pad(y, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    out = np.empty(len(y) * 4 // c.sps, dtype=complex)
    for phase, (base, taps) in enumerate(_decimator(c.sps)):
        segment = windows[base::c.sps][:len(out[phase::4])]
        out[phase::4] = np.einsum("ij,j->i", segment, taps)
    return out, grid


def rectangular(levels, sps):
    """NRZI 电平 → 双极性矩形脉冲。例如 [0,1] 在 sps=2 时变成 [-1,-1,1,1]。"""
    # 使用浮点数 2.0 可以避免无符号整数做 0−1 时溢出成 255。
    bipolar = 2.0 * bits(levels) - 1
    return np.repeat(bipolar, sps)


@lru_cache(32)
def gaussian(bt, sps, span):
    """生成归一化的高斯 FIR 系数。相同参数下只计算一次，请勿原地修改缓存。

    t 的单位为符号周期 T。span=4、sps=8 时，采样位置从 −2 到 2，
    两端都保留，所以共有 4×8+1=33 个系数，中心下标为 16。
    """
    half = span * sps // 2
    time_in_symbols = np.arange(-half, half + 1) / sps
    exponent = -2 * np.pi**2 * bt**2 * time_in_symbols**2 / np.log(2)
    taps = np.exp(exponent)
    # 直流增益设为 1，使一长串 +1 在滤波后仍然为 +1。
    return taps / taps.sum()


def smooth(x, h):
    """用奇数长度对称 FIR 居中卷积。输出与输入等长，边界采用端点延拓。"""
    half = len(h) // 2
    extended = np.pad(x, half, mode="edge")
    return np.convolve(extended, h, mode="valid")


def msk(shaped, sps, phase=0.0):
    """频率脉冲 → 连续相位 → 复包络。phase 为累加之前的初相，单位 rad。

    调制指数 h=0.5。若连续 S 个点均为 +1，累积相位恰好增加 π/2。
    第一项输出已经包含第一个增量，接收模板必须使用完全相同的约定。
    """
    radians_per_sample = np.pi / (2 * sps)
    accumulated_phase = phase + np.cumsum(shaped) * radians_per_sample
    return np.exp(1j * accumulated_phase)


def gmsk(levels, c):
    """发送与本地参考共用的调制器。输入 N 个电平，输出 N×sps 个复数。"""
    rectangular_wave = rectangular(levels, c.sps)
    coefficients = gaussian(c.bt, c.sps, c.span)
    frequency_pulse = smooth(rectangular_wave, coefficients)
    return msk(frequency_pulse, c.sps)


@lru_cache(12)
def cic_fir(ratio, stages):
    """得到 CIC 的等效有限冲激响应。一个级联单元等价于长度 R 的滑动平均。

    N 个这样的矩形窗卷积后，长度是 N(R−1)+1，直流增益为 1。
    用 FIR 计算可避免长时间浮点积分带来的数值问题。
    """
    impulse = np.ones(1)
    one_stage = np.ones(ratio) / ratio
    for _ in range(stages):
        impulse = np.convolve(impulse, one_stage)
    return impulse


def cic_interpolate(x, c):
    """把低速复基带提高 R 倍。等价做法为插入 R−1 个零，再与 R·h 卷积。

    直观实现见 tests/test_ais.py 的 test_cic_direct_fir。这里跳过与零相乘
    的部分，每个原始样点直接贡献一段冲激响应，重叠处叠加。
    """
    ratio = c.ratio
    stages = c.stages
    taps = cic_fir(ratio, stages)

    # 插零后每 R 点中只有一个非零点，乘 R 恢复幅度。
    # h 在末尾补零以便按 R 列分块。默认 1342 个系数补至 1344 个。
    zeros_needed = stages * ratio - len(taps)
    padded_taps = np.pad(ratio * taps, (0, zeros_needed))
    blocks = padded_taps.reshape(stages, ratio)

    # 一行记录一个低速样点间隔对应的 R 个高速点。
    output = np.zeros((len(x) + stages - 1, ratio), dtype=complex)
    for block_number, block in enumerate(blocks):
        # x[:, None] 将 x 变成单列，每个输入样点各乘一整行系数。
        contributions = x[:, None] * block
        output[block_number:block_number + len(x)] += contributions

    # 最后一个输入在 (len(x)−1)R 处开始，保留完整尾迹，去掉补齐用的零。
    actual_length = (len(x) - 1) * ratio + len(taps)
    return output.ravel()[:actual_length]


def cic_decimate(iq, c):
    """低通后每 R 点取一个样点。只计算要保留的点，跳过另外 R−1 个输出。

    windows[m] 为从 mR 开始、长度 gd+1 的一段输入。与翻转的 h 做点积
    得到卷积在 mR+gd 的值，恰好扣掉收发两个 CIC 合计的群延迟。
    """
    taps = cic_fir(c.ratio, c.stages)
    all_windows = np.lib.stride_tricks.sliding_window_view(iq, len(taps))
    selected = all_windows[::c.ratio]
    # 对每行做一次点积。einsum 避免复制全部重叠窗口。
    return np.einsum("ij,j->i", selected, taps[::-1], optimize=False)


@lru_cache(3)
def oscillator(length, hz, fs):
    """复本振 exp(j2πfn/Fs)。正号用于上变频，负号用于下变频。"""
    sample_number = np.arange(length)
    return np.exp((2j * np.pi * hz / fs) * sample_number)


def upconvert(iq, c):
    """取复包络旋转后的实部，即 I·cos − Q·sin。返回一维实数波形。"""
    carrier = oscillator(len(iq), c.if_hz, c.rf)
    return (iq * carrier).real.copy()


def downconvert(real_if, c):
    """下变频产生基带和双频镜像。乘 2 补偿取实部造成的系数 1/2，后接 CIC。"""
    local_carrier = oscillator(len(real_if), -c.if_hz, c.rf)
    return (2 * real_if) * local_carrier
