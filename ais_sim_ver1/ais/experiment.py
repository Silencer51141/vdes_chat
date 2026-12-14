"""Monte Carlo 仿真。先看 chunk 的逐帧循环，再看 sweep 如何汇总不同信噪比。"""
import csv
import math
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .frame import generate_payload, DATA_START, PAYLOAD_BITS, SLOT_BITS
from .link import transmit, receive, decode, rejected
from .wave import to_four
from .config import Channel
from .channel import propagate, equivalent_frontend
from .sync import (synchronize, compensate, differential_detect, estimate_mm,
                   estimate_ml, wipe, timing)


def chunk(args):
    """执行一个帧号区间 [start, stop)。一个进程可以连续处理多个区间。"""
    config, db, seed, start, stop, real, modes = args
    stats = {mode: Counter() for mode in modes}
    diagnostic_counts = Counter()

    for index in range(start, stop):
        # 每帧单独派生随机流。改变进程数只影响分块方式，不改变本帧输入。
        db_key = int(round(db * 100000))
        rng = np.random.default_rng([seed, db_key, index])
        payload = generate_payload(rng)
        tx = transmit(payload, config, base_only=not real)
        positions = payload_positions(tx.frame)
        channel = Channel.random(db, rng, config)

        if real:
            # 完整链路。按真实采样率生成一帧，接收端只看到带噪实信号。
            mode = modes[0]
            samples = propagate(tx, channel, rng)
            rx = receive(samples, config, mode)
            accumulate(stats[mode], rx, tx, payload, positions, channel, config)
            del samples, tx  # 及早释放高速数组，降低并行运行时的内存占用
        else:
            # 配对链路。只产生一次噪声，只同步一次，再比较不同的分支度量。
            window = equivalent_frontend(tx.base, config, channel, rng)
            window, grid = to_four(window, config)
            sync = synchronize(window, grid)
            diagnostics(diagnostic_counts, window, sync, channel, grid)
            aligned = compensate(window, grid, sync) if sync.detected else None
            for mode in modes:
                rx = decode(aligned, sync, grid, mode) if sync.detected else rejected(sync)
                accumulate(stats[mode], rx, tx, payload, positions, channel, config)
    return stats, diagnostic_counts


def payload_positions(frame):
    """找出发送帧中 168 个原始数据位所在的位置。只给统计器使用。

    这样即使接收端没找到结束标志，仍能计入相应的位错误，避免只对成功包算 BER。
    """
    index = DATA_START
    ones = 0
    positions = []
    for _ in range(PAYLOAD_BITS):
        positions.append(index)
        ones = ones + 1 if frame[index] else 0
        index += 1
        if ones == 5:
            index += 1  # 跳过发送端确实插入的零
            ones = 0
    return positions


def accumulate(count, rx, tx, p, pos, ch, c):
    """累计一帧。p 是真实载荷，pos 是它在发送帧中的下标，ch 是信道真值。"""
    # 真实数据不同但 CRC 恰巧通过的情形也属于错包。
    undetected = rx.check.ok and not np.array_equal(rx.check.payload, p)
    count["frames"] += 1
    if not rx.sync.detected:
        count["no_detection"] += 1
        count["packets"] += 1
        return True
    count["bit_errors"] += int(np.count_nonzero(rx.frame[pos] != p))
    count["frame_bit_errors"] += int(np.count_nonzero(rx.frame != tx.frame))
    count["packets"] += int(not rx.check.ok or undetected)
    count["undetected"] += int(undetected)
    count[rx.check.reason] += 1

    # 实际时延受到中频样点量化，因此与落在采样网格上的值比较。
    true_delay = round(ch.delay * c.rf) / c.rf
    error_seconds = rx.delay_s - true_delay
    count["dt2"] += (1e6 * error_seconds)**2
    count["df2"] += (rx.sync.cfo - ch.cfo)**2
    count["miss"] += int(abs(error_seconds) * c.rate >= 0.5)
    return bool(not rx.check.ok or undetected)


def diagnostics(count, y, sync, ch, c):
    """对同一观测做同步算法对照。真值只用于算误差，不参与估计。"""
    if not sync.detected:
        count["no_detection"] += 1
        return
    baseline = differential_detect(y, c)
    target = round(ch.delay * c.rf) / c.ratio
    integer, _ = timing(y, c, sync.start, sync.cfo, fractional=False)
    positions = {"diff": baseline.start, "peak": sync.coarse,
                 "integer": integer, "fine": sync.start}
    for name, position in positions.items():
        error = (position - target) / c.fs
        squared_us = (error * 1e6)**2
        count[name + "_dt2"] += squared_us
        # 定时误差达到半个符号视为失锁，另外保存锁定部分的平方误差。
        if abs(error) * c.rate >= 0.5:
            count[name + "_miss"] += 1
        else:
            count[name + "_locked2"] += squared_us

    # 单延迟不使用粗频率。两种精估计共用第一次定时结果和粗频率。
    tone = wipe(y, c, sync.initial_pos)
    lag_correlation = np.vdot(tone[:-c.sps], tone[c.sps:])
    lag_hz = np.angle(lag_correlation) * c.rate / (2 * np.pi)
    coarse_hz = sync.coarse_hz
    residual = tone * np.exp(-2j * np.pi * coarse_hz / c.fs * np.arange(len(tone)))
    mm_hz = coarse_hz + estimate_mm(residual, c.fs)
    ml_hz = coarse_hz + estimate_ml(residual, c.fs)
    estimates = {"diff": baseline.cfo, "lag": lag_hz,
                 "mm": np.clip(mm_hz, -c.max_cfo, c.max_cfo),
                 "ml": np.clip(ml_hz, -c.max_cfo, c.max_cfo)}
    for name, estimate in estimates.items():
        error_hz = float(estimate - ch.cfo)
        count[name + "_df2"] += error_hz**2
        count[name + "_large"] += int(abs(error_hz) > 100)
    count["frames"] += 1


def wilson(k, n):
    """n 个独立包中错 k 包，给出双侧 95% Wilson 区间。k=0 时上限仍大于 0。"""
    probability = k / n
    z = 1.95996398454
    scale = 1 + z * z / n
    center = (probability + z * z / (2 * n)) / scale
    variance = probability * (1 - probability) + z * z / (4 * n)
    half_width = z * math.sqrt(variance / n) / scale
    return max(0.0, center - half_width), min(1.0, center + half_width)


def summary(db, mode, s):
    """把一档的累计次数转换为 BER、PER 和均方根误差。"""
    n = s["frames"]
    valid = n - s["no_detection"]
    denom = valid or math.nan
    low, high = wilson(s["packets"], n)
    row = {
        "esn0_db": db, "mode": mode, "frames": n,
        "bit_errors": s["bit_errors"],
        "no_detection": s["no_detection"], "detected": valid,
        "ber168": s["bit_errors"] / (PAYLOAD_BITS * denom),
        "ber256": s["frame_bit_errors"] / (SLOT_BITS * denom),
        "packet_errors": s["packets"], "per": s["packets"] / n,
        "per_lo95": low, "per_hi95": high,
        "timing_rmse_us": math.sqrt(s["dt2"] / denom),
        "cfo_rmse_hz": math.sqrt(s["df2"] / denom),
    }
    for key in ("miss", "start", "end", "stuff", "length", "crc", "undetected"):
        row[key] = s[key]
    return row


def diag_summary(db, s):
    """锁定后的 RMSE 分母要扣掉失锁数。全部失锁时用 NaN 表示无有效样本。"""
    n = s["frames"]
    row = dict(esn0_db=db, frames=n + s["no_detection"], no_detection=s["no_detection"])
    for name in ("diff", "peak", "integer", "fine"):
        lost = s[name + "_miss"]
        row[name + "_miss"] = lost
        row[name + "_us"] = math.sqrt(s[name + "_dt2"] / n) if n else math.nan
        locked = n - lost
        row[name + "_locked_us"] = math.sqrt(s[name + "_locked2"] / locked) if locked else math.nan
    for name in ("diff", "lag", "mm", "ml"):
        row[name + "_hz"] = math.sqrt(s[name + "_df2"] / n) if n else math.nan
        row[name + "_over100"] = s[name + "_large"]
    return row


def save_csv(path, rows):
    """沿用字典字段顺序，输出带 UTF-8 标记的表格，便于 Windows 阅读。"""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sweep(c, dbs, frames, seed, workers, real, output, mode="joint"):
    """依次仿真多个信噪比。先合并各块的原始计数，再归一化，避免小块权重过大。"""
    output.mkdir(exist_ok=True, parents=True)
    modes = [mode] if real else ["1T", "2T", "joint"]
    filename = "ais_if.csv" if real else "compare.csv"
    rows = []
    diag_rows = []
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for db in dbs:
            # 每个进程约分到 4 个小块，以平衡不同进程的耗时。
            size = max(1, math.ceil(frames / (workers * 4)))
            jobs = []
            for begin in range(0, frames, size):
                stop = min(begin + size, frames)
                jobs.append((c, db, seed, begin, stop, real, modes))
            results = pool.map(chunk, jobs) if pool else map(chunk, jobs)

            totals = {name: Counter() for name in modes}
            diag = Counter()
            for stats, diagnostic_counts in results:
                for name in modes:
                    totals[name].update(stats[name])
                diag.update(diagnostic_counts)

            for name in modes:
                row = summary(db, name, totals[name])
                rows.append(row)
                print(f"{db:5.1f} dB  {name:5}  BER168={row['ber168']:.6g}  "
                      f"PER={row['per']:.6g} ({row['packet_errors']}/{frames})  "
                      f"CFO RMSE={row['cfo_rmse_hz']:.2f} Hz", flush=True)
            # 每跑完一档就落盘，便于长时间运行时先查看已有结果。
            save_csv(output / filename, rows)
            if not real:
                diag_rows.append(diag_summary(db, diag))
                save_csv(output / "sync.csv", diag_rows)
    finally:
        if pool:
            pool.shutdown()
    return rows
