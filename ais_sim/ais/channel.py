"""信道的两种实现。第一次阅读请先看 propagate、band_noise 和 noise_bins。

真实采样率链路使用 34.4064 MHz 实波形。文末的等效链路用于大量重复实验，
直接求抽取后的复样点。两条路径使用同一套功率定义和随机噪声频点。
"""
import numpy as np
from .wave import cic_fir, oscillator


def propagate(tx, ch, rng):
    """给 Tx 中的实中频加时延、初相、频移和带限白噪声，返回固定长度实数组。

    tx 来自 transmit，ch 为 Channel，rng 为随机数发生器。
    时延用秒，但插入接收窗口时必须先转换为高速采样点。
    """
    if tx.real_if is None:
        raise ValueError("实中频信道需要完整发射波形，调用 transmit 时请关闭 base_only")
    config = tx.config
    delay_samples = round(ch.delay * config.rf)
    sample_count = len(tx.real_if)
    end = delay_samples + sample_count
    if delay_samples < 0 or end > config.length * config.ratio:
        raise ValueError("信号超出接收窗口")

    # 1. 给原来的载波附加一个随时间线性增长的相位。
    # 对 cos(原相位+附加相位) 做和角展开，必须同时用到原波形的正交分量。
    # 正交分量只在信道模拟器内部使用，接收机拿到的是单路实数。
    phase_step = 2 * np.pi * ch.cfo / config.rf
    extra_phase = ch.phase + np.arange(sample_count) * phase_step
    carrier = oscillator(sample_count, config.if_hz, config.rf)
    quadrature = (tx.envelope * carrier).imag
    shifted = tx.real_if * np.cos(extra_phase) - quadrature * np.sin(extra_phase)

    # 2. 根据包络能量求名义帧内实信号平均功率 P。
    # 实带通功率取复包络功率的一半，能量含滤波尾迹，分母使用 256T。
    envelope_energy = np.vdot(tx.envelope, tx.envelope).real
    nominal_samples = len(tx.base) * config.ratio
    power = envelope_energy / (2 * nominal_samples)

    # 3. 先铺满噪声，再把波形加到对应区间。到达之前也应有噪声。
    received = band_noise(config, ch.esn0, rng, power)
    received[delay_samples:end] += shifted
    return received


def noise_bins(c, db, rng, power):
    """返回正频率通带的 DFT 下标及随机复系数。db 是 Es/N0，power 是 P。

    长度 L 的实白噪声经理想 DFT 掩模后，带外系数为零。直接抽取保留的
    高斯系数，和先生成 L 个白噪声样点再做相同掩模具有相同分布。
    """
    length = c.length * c.ratio
    resolution_hz = c.rf / length        # 默认 25 Hz 一个频格
    first_bin = int(np.ceil((c.if_hz - c.bandwidth / 2) / resolution_hz))
    stop_bin = int(np.ceil((c.if_hz + c.bandwidth / 2) / resolution_hz))
    indices = np.arange(first_bin, stop_bin)

    # Es=P/Rs，N0=Es/γ，实白噪声双边谱密度为 N0/2。
    # 乘当前高速采样率，得到带限前每个实样点的方差。
    gamma = 10 ** (db / 10)
    variance = power * c.rf / (2 * c.rate * gamma)
    # irfft 自带 1/L 缩放。正频率复系数功率为 L×variance，实虚各分一半。
    unit_noise = rng.normal(size=len(indices)) + 1j * rng.normal(size=len(indices))
    coefficients = unit_noise * np.sqrt(length * variance / 2)
    return indices, coefficients


def band_noise(c, db, rng, power=0.5):
    """得到中频附近总宽 25 kHz 的实噪声。irfft 自动补出共轭负频率。"""
    length = c.length * c.ratio
    indices, coefficients = noise_bins(c, db, rng, power)
    spectrum = np.zeros(length // 2 + 1, dtype=complex)
    spectrum[indices] = coefficients
    return np.fft.irfft(spectrum, n=length)


# 以下是加速实验用的等效计算。读懂上面的逐点链路后再看。
def equivalent_noise(c, db, rng, power):
    """把噪声频点搬到基带，计入 CIC 的增益和抽样相位，直接做低速 IFFT。"""
    indices, amplitudes = noise_bins(c, db, rng, power)
    df = c.fs / c.length
    center_bin = round(c.if_hz / df)
    # 中频可能不在整数频格上，记录剩余频差，最后在时域补偿。
    offset_hz = center_bin * df - c.if_hz
    normalized = (indices * df - c.if_hz) / c.rf

    # N 个矩形窗的频率响应相乘。收发总延迟补偿使噪声多出半个 gd 的相位。
    gain = (np.sinc(c.ratio * normalized) / np.sinc(normalized)) ** c.stages
    phase = np.exp(1j * np.pi * normalized * c.gd)
    base_spectrum = np.zeros(c.length, dtype=complex)
    destination = (indices - center_bin) % c.length
    # 系数 2 来自下变频，1/R 来自两种 IFFT 长度的比值。
    base_spectrum[destination] = (2 / c.ratio) * amplitudes * gain * phase
    correction = np.exp(2j * np.pi * offset_hz / c.fs * np.arange(c.length))
    return np.fft.ifft(base_spectrum) * correction


def equivalent_power(x, taps, c):
    """用重叠脉冲的内积求功率，数值等价于直接累加插值波形模平方。"""
    # GMSK 有单位包络，故对角项直接乘以 len(x)。
    energy = len(x) * np.dot(taps, taps)
    for lag in range(1, c.stages):
        # 相隔 lag 个低速点的两个脉冲，在高速网格上相隔 lag*R 个点。
        shift = lag * c.ratio
        pulse_overlap = np.dot(taps[shift:], taps[:-shift])
        data_overlap = np.vdot(x[lag:], x[:-lag]).real
        energy += 2 * pulse_overlap * data_overlap
    return 0.5 * c.ratio * energy / len(x)


def equivalent_frontend(x, c, ch, rng):
    """从单位模 GMSK 基带 x 直接求接收端 CIC 输出，忽略下混频负频镜像。

    每个输入低速样点只影响附近几个输出。用 j 表示它们的低速下标之差，
    对收、发两个有限长度的脉冲求重叠内积。详见算法说明的双 CIC 推导。
    """
    ratio = c.ratio
    taps = cic_fir(ratio, c.stages)
    delay = round(ch.delay * c.rf)
    last = delay + (len(x) - 1) * ratio + len(taps)
    if delay < 0 or last > c.length * ratio:
        raise ValueError("信号超出接收窗口")

    power = equivalent_power(x, taps, c)
    output = equivalent_noise(c, ch.esn0, rng, power)

    # 把多普勒分成两份。第一份作用于每个脉冲的起点，第二份作用于脉冲内部。
    omega = 2 * np.pi * ch.cfo / c.rf
    initial = ch.phase - 2 * np.pi * c.if_hz * delay / c.rf
    rotated = x * np.exp(1j * (initial + omega * ratio * np.arange(len(x))))
    tx_pulse = ratio * taps * np.exp(1j * omega * np.arange(len(taps)))

    # 两个脉冲均覆盖 0..gd，卷积的有效下标为 0..2gd。
    first_j = (delay - c.gd + ratio - 1) // ratio
    last_j = (delay + c.gd) // ratio
    for j in range(first_j, last_j + 1):
        index = j * ratio + c.gd - delay
        left = max(0, index - c.gd)
        right = min(c.gd, index) + 1
        rx_reversed = taps[index - right + 1:index - left + 1][::-1]
        weight = np.dot(tx_pulse[left:right], rx_reversed)

        # 第 k 个输入贡献到第 k+j 个输出，切片两端都不能越界。
        begin = max(0, -j)
        end = min(len(rotated), len(output) - j)
        output[j + begin:j + end] += weight * rotated[begin:end]

    # 与实中频 sliding_window_view 一样，丢弃尾部无法覆盖完整窗口的点。
    return output[:c.length - c.gd // ratio]
