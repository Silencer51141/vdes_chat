"""四倍速接收方案的配对试验及纯噪声虚警验证。只依赖 NumPy。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
from ais import Config, Channel
from ais.channel import equivalent_frontend, equivalent_noise
from ais.experiment import accumulate, payload_positions, save_csv, summary, wilson
from ais.frame import generate_payload
from ais.link import transmit, decode, rejected, receive_baseband
from ais.sync import (acquire, feedforward, compensate, CFAR_FACTOR, BACKGROUND_CAP,
                      GUARD_T, TRAIN_T)
from ais.wave import to_four

FACTORS = (10., 12., CFAR_FACTOR, 18., 20.)
VARIANTS = {"fine4": ("fine", None), "peak4": ("peak", None),
            "integer4": ("integer", None), "fine1": ("fine", 3),
            "peak1": ("peak", 3), "phase0": ("fine", 0),
            "phase1": ("fine", 1), "phase2": ("fine", 2)}


def paired(raw, c):
    """各策略共用噪声和差分检测，旧版基线单独同步。"""
    y, g = to_four(raw, c)
    hit = acquire(y, g)
    aligned = {}
    outputs = {}
    for name, (strategy, phase) in VARIANTS.items():
        if not hit.detected:
            outputs[name] = rejected(hit)
            continue
        if strategy not in aligned:
            sync = feedforward(y, g, hit, strategy)
            aligned[strategy] = (compensate(y, g, sync), sync)
        iq, sync = aligned[strategy]
        outputs[name] = decode(iq, sync, g, phase=phase)
    outputs["legacy8"] = receive_baseband(raw, c, method="fft_mm")
    return hit, outputs


def trial(job):
    db, seed, start, stop = job
    c = Config()
    stats = {name: Counter() for name in [*VARIANTS, "legacy8"]}
    triggers = Counter()
    for i in range(start, stop):
        key = 0 if db is None else round(db * 100000)
        rng = np.random.default_rng([seed, key, i])
        if db is None:
            # 同一带限噪声模型，三种功率循环，原点在 CIC 延迟补偿之后。
            noise = equivalent_noise(c, (0, 10, 20)[i % 3], rng, .5)
            y, grid = to_four(noise[:c.length - c.gd // c.ratio], c)
            hit = acquire(y, grid)
        else:
            payload = generate_payload(rng)
            tx = transmit(payload, c, base_only=True)
            ch = Channel.random(db, rng, c)
            raw = equivalent_frontend(tx.base, c, ch, rng)
            hit, outputs = paired(raw, c)
            pos = payload_positions(tx.frame)
            errors = {name: accumulate(stats[name], rx, tx, payload, pos, ch, c)
                      for name, rx in outputs.items()}
            reference_error = errors["fine4"]
            for name, error in errors.items():
                stats[name]["worse"] += int(error and not reference_error)
                stats[name]["better"] += int(reference_error and not error)
        for alpha in FACTORS:
            triggers[alpha] += int(hit.score > hit.threshold * (alpha / CFAR_FACTOR))
    return stats, triggers


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(arguments=vars(args), config=asdict(Config()), python=platform.python_version(),
                numpy=np.__version__, factor=CFAR_FACTOR, cap=BACKGROUND_CAP,
                guard=GUARD_T, train=TRAIN_T, variants=VARIANTS)
    (args.out / "study.json").write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")
    rates, detection = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for db in [None, *args.snr]:
            n = args.noise if db is None else args.frames
            jobs = [(db, args.seed, i, min(i + 100, n)) for i in range(0, n, 100)]
            total = {name: Counter() for name in [*VARIANTS, "legacy8"]}
            triggers = Counter()
            for counts, events in pool.map(trial, jobs):
                triggers.update(events)
                for name in total:
                    total[name].update(counts[name])
            for alpha in FACTORS:
                k = triggers[alpha]
                lo, hi = wilson(k, n)
                detection.append(dict(esn0_db="noise" if db is None else db, factor=alpha,
                                      windows=n, triggers=k, rate=k/n, lo95=lo, hi95=hi))
            save_csv(args.out / "detection.csv", detection)
            print(db, "triggers", triggers[CFAR_FACTOR], "/", n, flush=True)
            if db is None:
                continue
            for name, s in total.items():
                row = summary(db, name, s)
                row.update(worse=s["worse"], better=s["better"])
                rates.append(row)
            save_csv(args.out / "paired.csv", rates)
            print("packet errors", {m:s["packets"] for m,s in total.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=5000)
    parser.add_argument("--noise", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=67302)
    parser.add_argument("--out", type=Path, default=Path("runs/rx4"))
    parser.add_argument("--snr", type=float, nargs="+", default=[4.5, 6., 8., 9., 10., 12., 15., 20.])
    args = parser.parse_args()
    if min(args.frames, args.noise, args.workers) <= 0 or args.seed < 0 or min(args.snr) <= 0:
        parser.error("帧数、噪声窗口数、进程数和测试 dB 值须为正，种子非负")
    run(args)
