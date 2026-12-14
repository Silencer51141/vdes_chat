"""两条公开接口 transmit 和 receive。把接收链路拆开，可直接接入已有 IQ 数据。"""
from dataclasses import dataclass
import numpy as np
from .config import Config
from .frame import build_frame, nrzi_encode, nrzi_decode, parse_frame, Check
from .wave import gmsk, cic_interpolate, upconvert, downconvert, cic_decimate, to_four
from .sync import Sync, synchronize, compensate, CFAR_FACTOR
from .viterbi import demodulate


@dataclass
class Tx:
    """发射端中间量。长度按 Config 默认值标注。"""
    config: Config
    frame: np.ndarray              # 256 个线上数据位
    levels: np.ndarray             # 256 个 NRZI 电平
    base: np.ndarray               # 2048 个低速复数
    envelope: np.ndarray | None    # 918398 个高速复数，含 CIC 尾迹
    real_if: np.ndarray | None     # 918398 个实数，单位采样间隔 1/c.rf


@dataclass
class Rx:
    """接收结果。check.ok 确定是否可以使用 check.payload。"""
    sync: Sync
    levels: np.ndarray             # Viterbi 判决的 NRZI 电平
    frame: np.ndarray              # 逆 NRZI 后的 256 位，可与 Tx.frame 比较
    check: Check                   # 标志、去填充、长度和 CRC 的检查结果
    delay_s: float                 # 从接收窗口开始计时，单位秒


def transmit(payload, c=Config(), *, base_only=False):
    """输入 168 个按发送顺序排列的比特。默认生成完整实波形，返回 Tx。"""
    frame = build_frame(payload, c)            # 组帧，内含 FCS 和位填充
    levels = nrzi_encode(frame, c.initial)     # 数据位变为电平
    base = gmsk(levels, c)                     # 矩形脉冲 → 高斯滤波 → 连续相位
    if base_only:
        # 等效实验会在低速端计算两级 CIC 的共同作用，无需存两条长数组。
        return Tx(c, frame, levels, base, None, None)
    envelope = cic_interpolate(base, c)        # 提高采样率，仍为复包络
    real_if = upconvert(envelope, c)           # 混频并取实部
    return Tx(c, frame, levels, base, envelope, real_if)


def frontend(real_if, c):
    """接收前端。输入整段实信号，输出包含前后噪声的低速复数窗口。"""
    mixed = downconvert(real_if, c)
    return cic_decimate(mixed, c)


def decode(iq, sync, c, mode="joint", *, phase=None):
    """输入已经切帧、补偿过频偏的 IQ。sync 在此仅用于返回估计值。"""
    levels = demodulate(iq, c, mode, phase=phase)
    frame = nrzi_decode(levels, c.initial)
    check = parse_frame(frame)
    delay_seconds = sync.start / c.fs
    return Rx(sync, levels, frame, check, delay_seconds)


def rejected(sync):
    """保留被拒峰及门限供诊断，空数组表示未作任何位判决。"""
    empty = np.empty(0, dtype=np.uint8)
    return Rx(sync, empty, empty, Check("no_detection"), np.nan)


def receive_baseband(y, c=Config(), mode="joint", method="mm", *,
                     strategy="fine", phase=None, factor=CFAR_FACTOR):
    """输入采样率 c.fs。默认在 4Rs 同步，phase=None 用全部四点，0..3 用单点。"""
    if method == "mm":
        y, c = to_four(y, c)
    sync = synchronize(y, c, method, strategy=strategy, factor=factor)
    if not sync.detected:
        return rejected(sync)
    aligned = compensate(y, c, sync)      # 分数取样及反向旋转，取出 256T
    return decode(aligned, sync, c, mode, phase=phase)


def receive(real_if, c=Config(), mode="joint", method="mm", *,
            strategy="fine", phase=None, factor=CFAR_FACTOR):
    """完整接收机。只需要实波形和公开配置，不接收真实时延、频偏、初相或载荷。

    mm 默认在 4Rs 工作。旧版对照可选 diff、fft_mm、ml，使用 CIC 原网格。
    """
    baseband_window = frontend(real_if, c)
    return receive_baseband(baseband_window, c, mode, method,
                            strategy=strategy, phase=phase, factor=factor)
