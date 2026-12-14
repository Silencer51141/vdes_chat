"""Config 是双方已知的参数。Channel 保存当前帧的信道真值，不能交给接收机。"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Config:
    """改变参数时创建新对象，防止复用旧滤波器或模板缓存。"""

    # 速率。每个 NRZI 电平占一个符号，二进制调制时符号率等于线上比特率。
    rate: int = 9600        # Rs，符号/秒。单个符号约 104.167 微秒。
    sps: int = 8            # 发射和 CIC 输出的每符号点数。接收检测前转换为 4 点。
    ratio: int = 448        # 发射 CIC 插值倍数 R，同时也是接收抽取倍数。
    stages: int = 3         # CIC 级数 N，增加级数会增大通带下垂和群延迟。

    # 带宽指正频率侧整个通带的宽度，中频两侧各取一半。
    if_hz: float = 7_975_000.0
    bandwidth: float = 25_000.0

    # 发送高斯滤波器。BT 为 3 dB 带宽乘符号周期，无量纲。
    bt: float = 0.4
    span: int = 4           # 总跨度 4T，即左右各 2T，抽头数 span*sps+1。

    # 两个 0/1 彼此独立。
    initial: int = 0        # 第一个符号之前的 NRZI 电平
    first: int = 0          # 编码前的训练首位，0 给出 0101，1 给出 1010

    # 接收机只知道这些范围。实际值由 Channel.random 逐帧产生。
    delay_min: float = 0.003    # 秒，3 ms
    delay_max: float = 0.0117   # 秒，11.7 ms
    max_cfo: float = 4500.0     # Hz，正负都要搜索。CFO 指载波频偏。

    @property
    def fs(self):
        """低速复基带采样率，单位 Hz。默认 9600 × 8 = 76800。"""
        return self.rate * self.sps

    @property
    def rf(self):
        """实中频采样率，单位 Hz。34.4064 MHz 和载波频率 7.975 MHz 是两件事。"""
        return self.fs * self.ratio

    @property
    def gd(self):
        """两个 CIC 合计延迟，单位为高速样点。每个对称 FIR 贡献 N(R−1)/2。"""
        return self.stages * (self.ratio - 1)

    @property
    def length(self):
        """固定接收窗口的低速点数。给最晚到达的帧留出滤波尾迹和余量。"""
        delay_symbols = math.ceil(self.delay_max * self.rate)
        required = 256 + delay_symbols + self.stages + 5
        # 向上对齐至 32 个符号的整数倍，默认 384 个符号，即 40 ms。
        window_symbols = 32 * math.ceil(required / 32)
        return window_symbols * self.sps

    def __post_init__(self):
        """构造时先检查参数，避免在滤波、频移或切帧时出现难定位的错误。"""
        if self.sps < 4 or self.sps % 2:
            raise ValueError("粗搜使用半符号间隔，sps 需为不小于 4 的偶数")
        if self.span < 2 or self.span % 2:
            raise ValueError("高斯滤波器 span 需为正偶数")
        if self.initial not in (0, 1) or self.first not in (0, 1):
            raise ValueError("初态与训练首位只能为 0 或 1")
        if min(self.rate, self.bt, self.stages, self.ratio, self.bandwidth) <= 0:
            raise ValueError("速率、BT、级数、倍率和带宽必须为正")
        if not 0 <= self.delay_min <= self.delay_max:
            raise ValueError("时延范围应满足 0 ≤ 最小时延 ≤ 最大时延")
        if not 0 < self.max_cfo < self.rate / 2:
            raise ValueError("1T 差分法的无模糊范围是正负半个符号率")
        lower_edge = self.if_hz - self.bandwidth / 2
        upper_edge = self.if_hz + self.bandwidth / 2
        if lower_edge <= 0 or upper_edge >= self.rf / 2 or self.bandwidth >= self.fs:
            raise ValueError("检查带宽、实中频奈奎斯特范围和复基带采样率")


@dataclass(frozen=True)
class Channel:
    """一帧内四项条件固定，下一帧可重抽。用 esn0=math.inf 关闭噪声。"""

    esn0: float   # dB，调制符号能量 Es 相对于噪声谱密度 N0 的比值
    delay: float  # 秒，第一个上升段符号的到达时刻
    cfo: float    # Hz，正值表示接收频率偏高
    phase: float  # 弧度，整个突发的附加初相

    @classmethod
    def random(cls, db, rng, c):
        """固定当前信噪比，均匀抽取其余三项。rng 为 NumPy 随机数生成器。"""
        delay_seconds = rng.uniform(c.delay_min, c.delay_max)
        doppler_hz = rng.uniform(-c.max_cfo, c.max_cfo)
        phase_rad = rng.uniform(-math.pi, math.pi)
        return cls(db, delay_seconds, doppler_hz, phase_rad)
