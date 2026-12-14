"""入口二，配对比较 1T、2T、联合差分。运行 python main_experiment.py --demo。

比较的关键是三种方法使用同一帧、同一份噪声和相同的同步结果。
先在循环外生成 aligned，循环内只改变打分方法。
"""
import numpy as np
from ais.cli import options, save_settings
from ais.experiment import sweep, payload_positions
from ais.frame import generate_payload, nrzi_decode, parse_frame
from ais.link import transmit
from ais.wave import to_four
from ais.channel import equivalent_frontend
from ais.sync import synchronize, compensate
from ais.viterbi import branch_metrics, initial_state, traceback


def demo(c, args):
    """与 main_ais 的演示共用载荷、信道和随机种子，展示逐分支计算。"""
    from ais.teaching import example_channel, Lesson, explain_survivor
    log = Lesson(args.out / "demo_viterbi.txt")
    rng = np.random.default_rng(args.seed)
    channel = example_channel(args.snr[0], c)

    # 1. 等效前端直接算出抽取后 IQ，省去中频长数组。信道的真值不传给同步器。
    payload = generate_payload(rng)
    tx = transmit(payload, c, base_only=True)
    raw = equivalent_frontend(tx.base, c, channel, rng)
    window, c = to_four(raw, c)
    sync = synchronize(window, c)
    if not sync.detected:
        log("未检出突发，本帧不解调")
        log.finish()
        return
    aligned = compensate(window, c, sync)
    log(f"同一帧，Es/N0={channel.esn0:g} dB，种子 {args.seed}，每符号 {c.sps} 点")
    log(f"估计帧头 {sync.start:.4f} 点，估计频偏 {sync.cfo:.3f} Hz")

    # 2. 只改变分支度量。分数表、网格回溯、NRZI 解码、验帧的顺序保持一致。
    start = initial_state(c)
    positions = payload_positions(tx.frame)
    tables = {}
    for mode in ("1T", "2T", "joint"):
        scores = branch_metrics(aligned, c, mode)
        levels = traceback(scores, start)
        received = nrzi_decode(levels, c.initial)
        check = parse_frame(received)
        wrong = np.count_nonzero(received[positions] != payload)
        log(f"{mode:5}　数据区错 {wrong}/168 位，验帧 {check.reason}")
        tables[mode] = scores

    # 3. 按一个状态一次的顺序再算一遍，与批量版核对，并展开其中一次竞争。
    explain_survivor(aligned, c, tables, log)
    log.finish()


def main():
    """--demo 展开一帧的分支计算。批量时输出 compare.csv、sync.csv 和状态表。"""
    config, args = options(real=False)
    if args.demo:
        demo(config, args)
        return
    save_settings(config, args, real=False)
    sweep(config, args.snr, args.frames, args.seed, args.workers,
          real=False, output=args.out)


if __name__ == "__main__":
    main()
