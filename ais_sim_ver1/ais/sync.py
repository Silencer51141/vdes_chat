"""接收同步。默认使用差分检测、CA-CFAR、M&M 和数据辅助前馈定时。

约定 y 是与当前 c.fs 对应的连续复数数组。start、coarse、initial_pos 的单位均为
低速采样点，从帧上升段算起。除以 c.fs 才得到秒。频率全部使用 Hz。
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from .wave import gmsk
from .frame import prefix, nrzi_encode, SLOT_BITS


@dataclass
class Sync:
    """各级估计结果，便于对照粗搜与精估计的效果。"""
    start: float             # 最终位置，可带小数
    cfo: float               # 最终频偏估计，带正负号
    score: float             # 默认是差分相关的归一化功率
    coarse: int              # 粗搜索到的帧头
    coarse_hz: float = 0.0   # 联合粗搜索到的频率
    initial_pos: float = 0.0 # 第一次精定时位置
    threshold: float = 0.0
    detected: bool = True


CFAR_FACTOR = 15.0
BACKGROUND_CAP = 0.010  # 归一化功率域，限制参考区落入本帧数据造成的门限抬升
GUARD_T = 32
TRAIN_T = 32


def detection_profile(y, c):
    """返回候选起点、差分相关功率和两侧参考单元的均值。位置均为 IQ 样点。"""
    step = c.sps
    local = reference(c)
    d = local[step:] * local[:-step].conj()
    d -= d.mean()  # 抑制固定相位增量与带限噪声自相关的直流分量
    first, last = bounds(c)
    guard = GUARD_T * step
    radius = guard + TRAIN_T * step
    left = max(0, first - radius)
    right = min(last + radius, len(y) - step // 2 - len(local))
    if right < last:
        raise ValueError("IQ 窗口不足以覆盖帧头搜索区")
    section = y[left + step//2:right + step//2 + len(local)]
    product = section[step:] * section[:-step].conj()
    corr = np.correlate(product, d, "valid")
    energy = np.r_[0., np.cumsum(abs(product)**2)]
    norm = (energy[len(d):] - energy[:-len(d)]) * np.vdot(d, d).real
    power = np.divide(abs(corr)**2, norm, out=np.zeros_like(norm), where=norm > 0)

    # 每侧跳过保护区后取参考单元，窗口边缘按实际可用数量计算。
    starts = np.arange(first, last + 1)
    i = starts - left
    a, b = np.maximum(i - radius, 0), np.maximum(i - guard, 0)
    u, v = np.minimum(i + guard + 1, len(power)), np.minimum(i + radius + 1, len(power))
    count = (b - a) + (v - u)
    if np.any(count == 0):
        raise ValueError("IQ 窗口缺少 CFAR 参考单元")
    sums = np.r_[0., power.cumsum()]
    background = (sums[b] - sums[a] + sums[v] - sums[u]) / count
    return starts, power[i], background


def acquire(y, c, factor=CFAR_FACTOR):
    """单突发窗口只检验最大功率峰。拒检时不估频、不进入解调。"""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("CFAR 倍率必须为有限正数")
    starts, power, background = detection_profile(y, c)
    k = int(power.argmax())
    peak = int(starts[k])
    score = float(power[k])
    threshold = float(factor * min(background[k], BACKGROUND_CAP))
    return Sync(float(peak), np.nan, score, peak, initial_pos=float(peak),
                threshold=threshold, detected=score > threshold)


def feedforward(y, c, hit, strategy="fine"):
    """从同一差分峰做 M&M。可选原峰、前馈整数峰、前馈分数峰。"""
    if strategy not in ("peak", "integer", "fine"):
        raise ValueError("定时策略应为 peak、integer 或 fine")
    if not hit.detected:
        return hit
    hz = estimate_mm(wipe(y, c, hit.coarse), c.fs)
    hz = float(np.clip(hz, -c.max_cfo, c.max_cfo))
    pos = float(hit.coarse)
    if strategy != "peak":
        pos, _ = timing(y, c, hit.coarse, hz, fractional=strategy == "fine")
    return replace(hit, start=pos, cfo=hz)


def synchronize(y, c, method="mm", fractional=True, *, strategy=None, factor=CFAR_FACTOR):
    """从整个接收窗口中定位一帧。返回 Sync，后续交给 compensate。

    按输入网格工作。接收入口先调用 to_four。保留 diff、fft_mm、ml 作旧版对照。
    """
    if method == "mm":
        if strategy is None:
            strategy = "fine" if fractional else "integer"
        return feedforward(y, c, acquire(y, c, factor), strategy)
    if method == "diff":
        return differential_detect(y, c)
    if method not in ("ml", "fft_mm"):
        raise ValueError("method 只能选 mm、fft_mm、ml 或 diff")

    # 1. 同时寻找大致的时间和频率，防止大频偏破坏长序列相关。
    rough_start, coarse_hz, _ = coarse_search(y, c)

    # 2. 带着粗频率在粗时间附近逐样点搜索，估出第一次分数起点。
    initial_pos, _ = timing(y, c, rough_start, coarse_hz, fractional)

    # 3. 去掉已知调制和粗频率。理想情况下剩下一个缓慢旋转的复单音。
    residual_tone = wipe(y, c, initial_pos, coarse_hz)

    # 4. 精估计的是剩余频差，必须加回粗频率才得到总频偏。
    if method == "fft_mm":
        residual_hz = estimate_mm(residual_tone, c.fs)
    else:
        residual_hz = estimate_ml(residual_tone, c.fs)
    estimated_hz = float(np.clip(coarse_hz + residual_hz, -c.max_cfo, c.max_cfo))

    # 5. 用更准的频率更新定时。时延和频偏彼此影响，所以再计算一次。
    start, score = timing(y, c, initial_pos, estimated_hz, fractional)
    return Sync(start, estimated_hz, score, rough_start, coarse_hz, initial_pos)


@lru_cache(16)
def reference(c):
    """使用与发射端相同的调制方式生成已知前缀，不读取未知载荷。"""
    known_bits = prefix(c)         # 本实验上升段的 8 个零也已知，共 40 位
    levels = nrzi_encode(known_bits, c.initial)
    local_wave = gmsk(levels, c)
    # 两端各去半个符号，减轻截断边界影响。在 4Rs 下由 160 点变成 156 点。
    trim = c.sps // 2
    return local_wave[trim:-trim]


def bounds(c):
    """把物理时延换为整数搜索边界，两端向外取整，以免漏掉边缘位置。"""
    first = int(np.floor(c.delay_min * c.fs))
    last = int(np.ceil(c.delay_max * c.fs))
    return first, last


def coarse_search(y, c):
    """粗搜。每一行是一个候选起点，每一列是一个候选频率。"""
    first, last = bounds(c)
    half_symbol = c.sps // 2

    # 为了加速，只在粗搜阶段每半个符号取 1 点，临时采样率为 2Rs。
    local = reference(c)[::half_symbol]
    starts = np.arange(first, last + 1, half_symbol)
    # 前面的 half_symbol 是模板裁掉的左边界。广播相加得到二维地址表。
    offsets = half_symbol + half_symbol * np.arange(len(local))
    windows = y[starts[:, None] + offsets]

    # 乘模板共轭消去 GMSK。若起点正确，剩余单音的 FFT 会出现明显峰值。
    fft_size = 256
    coarse_rate = 2 * c.rate
    frequencies = np.fft.fftfreq(fft_size, d=1 / coarse_rate)
    half_bin = c.rate / fft_size
    candidates = np.flatnonzero(abs(frequencies) <= c.max_cfo + half_bin)
    spectrum = np.fft.fft(windows * local.conj(), fft_size, axis=1)
    selected = spectrum[:, candidates]

    # 按窗口能量和模板能量归一化，避免单纯选中能量大的位置。模板为单位模。
    row_energy = np.sum(abs(windows)**2, axis=1)
    denominator = np.maximum(1e-18, len(local) * row_energy[:, None])
    scores = abs(selected)**2 / denominator
    row, column = np.unravel_index(scores.argmax(), scores.shape)
    best_hz = frequencies[candidates[column]]
    return int(starts[row]), float(best_hz), float(scores[row, column])


def parabola(values, i):
    """已知整数峰下标 i，用左右三个样点拟合抛物线，返回相对 i 的小数偏移。"""
    if i <= 0 or i >= len(values) - 1:
        return 0.0
    left, center, right = values[i - 1:i + 2]
    curvature = 2 * center - left - right
    if curvature <= 0:  # 平坦或向上开口时没有可靠的峰顶
        return 0.0
    offset = 0.5 * (right - left) / curvature
    return float(np.clip(offset, -0.5, 0.5))


def timing(y, c, start, freq, fractional=True):
    """在 start 的 ±1T 内逐点计算归一化相关，返回精细位置和整数峰分数。"""
    local = reference(c)
    first, last = bounds(c)
    # 在合法边界外额外保留一个邻点，仅用于三点拟合。
    left = max(first - 1, round(start) - c.sps)
    right = min(last + 1, round(start) + c.sps)
    shifts = np.arange(left, right + 1)
    sample = np.arange(len(local))
    windows = y[shifts[:, None] + c.sps // 2 + sample]

    # 给模板加上已估频偏，等价于把每段接收数据反向旋转再相关。
    rotated = local * np.exp(2j * np.pi * freq / c.fs * sample)
    correlation = np.einsum("ij,j->i", windows, rotated.conj())
    energy = len(local) * np.sum(abs(windows)**2, axis=1)
    scores = abs(correlation)**2 / np.maximum(1e-18, energy)

    peak = int(scores.argmax())
    fraction = parabola(scores, peak) if fractional else 0.0
    position = np.clip(shifts[peak] + fraction, first, last)
    return float(position), float(scores[peak])


def interpolate(y, pos):
    """四点三次 Lagrange 插值，把小数位置变成复样点。I、Q 用同一组权重。

    如 pos=10.25，k=10，f=0.25，使用第 9、10、11、12 点。
    f=0 时只有第 k 点的系数为 1，其余都为 0。
    """
    k = np.floor(pos).astype(int)
    f = pos - k
    # 位置超出数组时重复最近端点，避免负下标意外访问帧尾。
    left = y[np.clip(k - 1, 0, len(y) - 1)]
    center = y[np.clip(k, 0, len(y) - 1)]
    right = y[np.clip(k + 1, 0, len(y) - 1)]
    far_right = y[np.clip(k + 2, 0, len(y) - 1)]

    term1 = -left * f * (f - 1) * (f - 2) / 6
    term2 = center * (f + 1) * (f - 1) * (f - 2) / 2
    term3 = -right * (f + 1) * f * (f - 2) / 2
    term4 = far_right * (f + 1) * f * (f - 1) / 6
    return term1 + term2 + term3 + term4


def wipe(y, c, start, coarse=0.0):
    """只取已知区，依次消除模板调制和粗频偏，留下残差供精估计。"""
    local = reference(c)
    sample = np.arange(len(local))
    observed = interpolate(y, start + c.sps // 2 + sample)
    unmodulated = observed * local.conj()
    return unmodulated * np.exp(-2j * np.pi * coarse / c.fs * sample)


def estimate_mm(z, fs):
    """Mengali–Morelli 频偏估计。z 为已去调制复单音，fs 为 Hz，返回 Hz。

    不同延迟 m 的自相关相角约为 m·ω。相邻两项做共轭积，
    相角变回 ω，最后按可靠程度加权平均。权窗施加在延迟轴上。
    """
    length = len(z)
    max_lag = length // 2
    lag = np.arange(1, max_lag + 1)
    weights = (length - lag) * (length - lag + 1) - max_lag * (length - max_lag)

    # full 相关数组的零延迟位于 length−1。保留 R[0] 至 R[max_lag]。
    full = np.correlate(z, z, "full")
    ac = full[length - 1:length + max_lag]
    increments = np.angle(ac[1:] * ac[:-1].conj())
    radians_per_sample = np.dot(weights, increments) / weights.sum()
    return float(radians_per_sample * fs / (2 * np.pi))


def estimate_ml(z, fs, limit=300.0):
    """局部频谱峰估计。limit 是残差搜索半宽，默认约 ±300 Hz。"""
    # 至少补零到原长度的 8 倍，并向上取到 2 的整数次幂。
    size = 1
    while size < 8 * len(z):
        size *= 2
    radius = max(1, int(np.ceil(limit * size / fs)))
    bins = np.arange(-radius, radius + 1)
    # FFT 的负频率保存在数组尾部，NumPy 负下标可以直接读取。
    power = abs(np.fft.fft(z, size)[bins])**2
    peak = int(power.argmax())
    refined_bin = bins[peak] + parabola(power, peak)
    return refined_bin * fs / size


def compensate(y, c, sync):
    """从分数帧头取 256T，再反向旋转消频偏。输出仍为每符号 sps 个复点。"""
    if not sync.detected:
        raise ValueError("未检出突发，无法切帧")
    sample = np.arange(SLOT_BITS * c.sps)
    if sync.start < 0 or sync.start + sample[-1] >= len(y):
        raise ValueError("IQ 窗口未覆盖完整时隙")
    if float(sync.start).is_integer():
        aligned = y[int(sync.start):int(sync.start) + len(sample)]
    else:
        aligned = interpolate(y, sync.start + sample)
    correction = np.exp(-2j * np.pi * sync.cfo / c.fs * sample)
    return aligned * correction


def differential_detect(y, c):
    """对照方法。先做 1T 共轭差分消初相，相关峰下标给时间，相角给频偏。"""
    step = c.sps
    first, last = bounds(c)
    local = reference(c)
    trim = step // 2
    segment = y[first + trim:last + trim + len(local)]
    observed_diff = segment[step:] * segment[:-step].conj()
    local_diff = local[step:] * local[:-step].conj()
    correlation = np.correlate(observed_diff, local_diff, "valid")

    # 累积和之差等于滑动窗口能量，避免重复计算重叠区间。
    energy_sum = np.r_[0.0, np.cumsum(abs(observed_diff)**2)]
    width = len(local_diff)
    energy = energy_sum[width:] - energy_sum[:-width]
    score = abs(correlation) / np.sqrt(np.maximum(1e-20, width * energy))
    peak = int(score.argmax())
    start = first + peak
    # 两点相隔 T，所以相角是 2π·Δf·T。无模糊频偏范围为 ±Rs/2。
    cfo = np.angle(correlation[peak]) * c.rate / (2 * np.pi)
    return Sync(start, cfo, score[peak], start)
