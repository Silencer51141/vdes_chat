"""第 1 步组帧，最后一步验帧。所有数组按发送时间顺序排列。

索引从 0 开始，切片不含右端。设 K 为插入的零数。
[0:8] 上升段 | [8:32] 训练 | [32:40] 起始标志 | [40:224+K] 已填充数据
[224+K:232+K] 结束标志 | [232+K:256] 全 1 缓冲
"""
from dataclasses import dataclass
import numpy as np

PAYLOAD_BITS = 168
FCS_BITS = 16
BODY_BITS = PAYLOAD_BITS + FCS_BITS
MAX_STUFF = 4
DATA_START = 40
SLOT_BITS = 256
FLAG = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)


def bits(x):
    """检查输入后再转为 uint8，避免 0.9 被静默截断成 0。"""
    array = np.asarray(x)
    if array.ndim != 1 or not np.all((array == 0) | (array == 1)):
        raise ValueError("需要一维二进制序列")
    return array.astype(np.uint8, copy=False)


def crc16(x):
    """对传入位流逐位计算 CRC-16/IBM-SDLC，返回 0~65535 的整数。

    寄存器向右移，所以使用 0x1021 的反射表示 0x8408。
    按数组顺序处理比特，函数内部不再把每 8 位倒序。
    """
    register = 0xFFFF
    for bit in bits(x).tolist():
        # 新数据与当前最低位异或，决定本轮是否需要异或生成多项式。
        feedback = (register & 1) ^ bit
        register >>= 1
        if feedback == 1:
            register ^= 0x8408
    return register ^ 0xFFFF


def fcs_bits(x):
    """把校验整数拆为 16 个按发送顺序排列的位，最低位先发。"""
    checksum = crc16(x)
    return np.array([(checksum >> k) & 1 for k in range(FCS_BITS)], dtype=np.uint8)


def stuff(x):
    """五个连续 1 后面立即加一个 0。若最后一位恰好是第五个 1，也要填。"""
    output = []
    consecutive_ones = 0
    for bit in bits(x).tolist():
        output.append(bit)
        if bit == 0:
            consecutive_ones = 0
        else:
            consecutive_ones += 1
        if consecutive_ones == 5:
            output.append(0)
            consecutive_ones = 0
    return np.array(output, dtype=np.uint8)


def destuff(x):
    """对标志之间的位流去填充。1111100 恢复成 111110，保留原来的 0。"""
    output = []
    consecutive_ones = 0
    for bit in bits(x).tolist():
        if consecutive_ones == 5:
            # 当前位必须是发送端插入的 0。跳过它，不写入输出。
            if bit != 0:
                raise ValueError("stuff")
            consecutive_ones = 0
            continue
        output.append(bit)
        consecutive_ones = consecutive_ones + 1 if bit else 0
    if consecutive_ones == 5:
        raise ValueError("stuff")  # 位流在应出现填充零之前结束
    return np.array(output, dtype=np.uint8)


def prefix(c):
    """收发双方已知的前 40 位。训练序列和标志不参与填充。"""
    ramp = np.zeros(8, dtype=np.uint8)
    one_pair = [c.first, 1 - c.first]
    training = np.tile(one_pair, 12).astype(np.uint8)
    return np.concatenate([ramp, training, FLAG])


def body(payload):
    """先用原始 168 位算 FCS，再对拼接后的 184 位统一填充。

    例如数据末尾为 111，FCS 开头为 11，这五个 1 也必须连续计数。
    """
    payload = bits(payload)
    if len(payload) != PAYLOAD_BITS:
        raise ValueError("需要 168 位数据")
    checksum_bits = fcs_bits(payload)
    protected = np.concatenate([payload, checksum_bits])
    return stuff(protected)


def generate_payload(rng):
    """随机生成满足 K≤4 的载荷。超限时整组重抽，不能截断。"""
    while True:
        candidate = rng.integers(0, 2, PAYLOAD_BITS, dtype=np.uint8)
        inserted = len(body(candidate)) - BODY_BITS
        if inserted <= MAX_STUFF:
            return candidate


def build_frame(payload, c):
    """把指定载荷组装为 256 位时隙。数据超限时不替用户换内容。"""
    stuffed_body = body(payload)
    inserted = len(stuffed_body) - BODY_BITS
    if inserted > MAX_STUFF:
        raise ValueError("本实验单时隙最多填充 4 位，请更换数据")
    # 多一个填充位就少一个缓冲位，保证总长不变。
    buffer = np.ones(24 - inserted, dtype=np.uint8)
    return np.concatenate([prefix(c), stuffed_body, FLAG, buffer])


@dataclass
class Check:
    """reason 是首次失败原因。CRC 失败仍保留候选载荷，使用前必须检查 ok。"""
    reason: str
    payload: np.ndarray | None = None

    @property
    def ok(self):
        """只有全部结构检查和 CRC 检查通过才返回 True。"""
        return self.reason == "ok"


def parse_frame(x):
    """独立验帧。接收端只知道时隙结构，不知道发送端插入了几个 0。"""
    frame = bits(x)
    if len(frame) != SLOT_BITS:
        return Check("length")
    if not np.array_equal(frame[32:DATA_START], FLAG):
        return Check("start")

    # 结束标志最迟从 228 开始，到 236 之前结束。只认第一个标志，
    # 避免跳过噪声引入的伪标志后反复试 CRC。每个 uint8 元素恰占一字节。
    last_end = DATA_START + BODY_BITS + MAX_STUFF + len(FLAG)
    search_region = frame[DATA_START:last_end]
    offset = search_region.tobytes().find(FLAG.tobytes())
    if not BODY_BITS <= offset <= BODY_BITS + MAX_STUFF:
        return Check("end")
    try:
        protected = destuff(search_region[:offset])
    except ValueError:
        return Check("stuff")
    if len(protected) != BODY_BITS:
        return Check("length")

    candidate = protected[:PAYLOAD_BITS]
    received_fcs = protected[PAYLOAD_BITS:]
    if not np.array_equal(fcs_bits(candidate), received_fcs):
        return Check("crc", candidate)
    return Check("ok", candidate)


def nrzi_encode(x, initial=0):
    """看到 0 翻转电平，看到 1 保持。输出是 0/1 电平，还没有变为 ±1。"""
    if initial not in (0, 1):
        raise ValueError("initial 必须为 0 或 1")
    level = initial
    result = []
    for bit in bits(x).tolist():
        if bit == 0:
            level = 1 - level
        result.append(level)
    return np.array(result, dtype=np.uint8)


def nrzi_decode(levels, initial=0):
    """比较前后电平。第一个电平要与约定初态比较，不能丢掉第一位。"""
    if initial not in (0, 1):
        raise ValueError("initial 必须为 0 或 1")
    previous = initial
    result = []
    for current in bits(levels).tolist():
        result.append(1 if current == previous else 0)
        previous = current
    return np.array(result, dtype=np.uint8)
