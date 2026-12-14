"""固定一帧，交错运行，比较 CIC 输出到验帧的单进程时间。"""
from pathlib import Path
import sys
from time import perf_counter
from statistics import median
import numpy as np
from ais import Config, Channel
from ais.channel import equivalent_frontend
from ais.frame import generate_payload
from ais.link import transmit, receive_baseband
from ais.experiment import save_csv


def benchmark(folder, repeats=15, count=50):
    c = Config()
    rng = np.random.default_rng(42)
    tx = transmit(generate_payload(rng), c, base_only=True)
    y = equivalent_frontend(tx.base, c, Channel(8, .00731, -3900, 1.7), rng)
    variants = {"fine4": {}, "peak4": dict(strategy="peak"),
                "fine1": dict(phase=3), "legacy8": dict(method="fft_mm")}
    samples = {key: [] for key in variants}
    for options in variants.values():
        if not receive_baseband(y, c, **options).sync.detected:
            raise RuntimeError("基准帧被拒检")
    for _ in range(repeats):
        for name in rng.permutation(list(variants)):
            options = variants[name]
            start = perf_counter()
            for _ in range(count):
                receive_baseband(y, c, **options)
            samples[name].append((perf_counter() - start)*1000 / count)
    rows = [dict(mode=k, repeats=repeats, count=count, median_ms=median(v),
                 min_ms=min(v), max_ms=max(v)) for k,v in samples.items()]
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / "timing.csv", rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/rx4"))
