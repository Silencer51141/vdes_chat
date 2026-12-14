"""两个入口共用的命令行参数。只负责读取配置和记录实验条件，不处理波形。"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import platform
import numpy as np
from .config import Config
from .experiment import save_csv
from .viterbi import transitions


def options(real):
    """real=True 生成完整实中频，False 在低速端对比三种分支度量。"""
    name = "AIS 实中频收发" if real else "差分 Viterbi 配对仿真"
    parser = argparse.ArgumentParser(
        description=name, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--demo", action="store_true", help="只讲解一帧，默认 8 dB、种子 42")
    parser.add_argument("--frames", type=int, default=20 if real else 100, help="批量模式每档帧数")
    parser.add_argument("--snr", nargs="+", type=float, help="Es/N0，dB。演示时只填一档")
    parser.add_argument("--workers", type=int, default=1, help="批量仿真进程数")
    parser.add_argument("--seed", type=int, help="随机种子。相同参数和种子可以重复实验")
    parser.add_argument("--out", type=Path, default=Path("runs"), help="写出目录")
    defaults = Config()
    parser.add_argument("--initial", type=int, choices=[0, 1], default=0, help="NRZI 初始电平")
    parser.add_argument("--first", type=int, choices=[0, 1], default=0, help="训练首位")
    parser.add_argument("--if-hz", type=float, default=defaults.if_hz, help="中频 Hz")
    parser.add_argument("--bt", type=float, default=defaults.bt, help="发送高斯 BT 积")
    parser.add_argument("--span", type=int, default=defaults.span, help="高斯滤波器总跨度，单位 T")
    parser.add_argument("--sps", type=int, default=defaults.sps, help="发射与 CIC 每符号点数，接收检测固定为 4")
    parser.add_argument("--ratio", type=int, default=defaults.ratio, help="CIC 倍率")
    parser.add_argument("--stages", type=int, default=defaults.stages, help="CIC 级数")
    if real:
        parser.add_argument("--mode", choices=["1T", "2T", "joint"], default="joint",
                            help="非相干差分度量")
    args = parser.parse_args()

    if args.seed is None:
        args.seed = 42 if args.demo else (20261213 if real else 20261214)
    if args.snr is None:
        args.snr = [8.0] if args.demo else [4.5, 6., 8., 9., 10., 12., 15., 20.]
    if args.demo and len(args.snr) != 1:
        parser.error("逐步演示只处理一帧，请只给出一个信噪比")
    if min(args.frames, args.workers) < 1 or args.seed < 0:
        parser.error("帧数与进程数必须为正整数，随机种子不能为负")
    if not all(4.5 <= db <= 20 for db in args.snr):
        parser.error("Es/N0 需在 4.5 到 20 dB 之间")

    config = Config(initial=args.initial, first=args.first, if_hz=args.if_hz,
                    bt=args.bt, span=args.span, sps=args.sps,
                    ratio=args.ratio, stages=args.stages)
    args.out.mkdir(exist_ok=True, parents=True)
    return config, args


def save_settings(c, args, real):
    """把与本次运行有关的参数写到 JSON，便于核验曲线的生成条件。"""
    meta = dict(arguments=vars(args), config=asdict(c), numpy=np.__version__,
                python=platform.python_version(), sample_rates=[c.fs, c.rf], rx_fs=4*c.rate)
    filename = "ais_if.json" if real else "compare.json"
    path = args.out / filename
    path.write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")
    if not real:
        rows = []
        for state, levels, bit, target, branch in transitions():
            rows.append(dict(state=state, levels=levels, input_level=bit,
                             next_state=target, branch=branch))
        save_csv(args.out / "trellis.csv", rows)
