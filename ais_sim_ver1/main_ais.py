"""入口一，完整实中频收发。第一次建议运行 python main_ais.py --demo。

demo 把 transmit、receive 展开成可单步调试的处理链，每条语句保留自己的中间量。
批量模式复用 ais/link.py 的接口，减少重复计算和内存占用。
"""
import numpy as np
from ais.cli import options, save_settings
from ais.experiment import sweep
from ais.frame import (generate_payload, fcs_bits, stuff, build_frame, nrzi_encode,
                       nrzi_decode, parse_frame)
from ais.wave import (rectangular, gaussian, smooth, msk, cic_interpolate,
                      upconvert, downconvert, cic_decimate, to_four)
from ais.link import Tx
from ais.channel import propagate
from ais.sync import synchronize, compensate
from ais.viterbi import branch_metrics, initial_state, traceback


def demo(c, args):
    """展开一帧。建议在每行 log(...) 前设置断点，观察上一步生成的数组。"""
    from ais.teaching import example_channel, Lesson, show_bits
    log = Lesson(args.out / "demo_ais.txt")
    rng = np.random.default_rng(args.seed)
    channel = example_channel(args.snr[0], c)

    # 第 1 组，位处理。校验位在填充之前算，接收端做相反操作。
    payload = generate_payload(rng)
    checksum = fcs_bits(payload)
    protected = np.concatenate([payload, checksum])
    stuffed = stuff(protected)
    inserted = len(stuffed) - len(protected)
    log(f"01　原始数据 {len(payload)} 位，前 24 位 {show_bits(payload[:24])}")
    log(f"02　FCS 发送顺序 {show_bits(checksum)}，拼接后 {len(protected)} 位")
    log(f"03　插入 {inserted} 个 0，填充后 {len(stuffed)} 位，缓冲剩 {24-inserted} 位")

    # build_frame 内部也会做上面两步。此处重复展示是为了便于检查每一级。
    frame = build_frame(payload, c)
    levels = nrzi_encode(frame, c.initial)
    log(f"04　时隙 {len(frame)} 位，前 40 位 {show_bits(frame[:40])}")
    log(f"05　NRZI 初态 {c.initial}，前 40 个电平 {show_bits(levels[:40])}")

    # 第 2 组，低速复包络。观察连续的 +1 电平如何在码元交界处变平滑。
    rect = rectangular(levels, c.sps)
    taps = gaussian(c.bt, c.sps, c.span)
    shaped = smooth(rect, taps)
    base = msk(shaped, c.sps)
    log(f"06　矩形脉冲 {len(rect)} 点，低速采样率 {c.fs} Hz")
    log(f"07　高斯 BT={c.bt}，跨度 {c.span}T，{len(taps)} 个抽头，系数和 {taps.sum():.6f}")
    log(f"    成形后前 8 点 {np.round(shaped[:8], 4)}")
    log(f"08　MSK 积分后首点 {base[0]:.5f}，最大模长偏差 {max(abs(abs(base)-1)):.2e}")

    # 第 3 组，实中频、接收窗口与下变频。信道使用波形正交分量做频移。
    envelope = cic_interpolate(base, c)
    real_if = upconvert(envelope, c)
    tx = Tx(c, frame, levels, base, envelope, real_if)
    log(f"09　CIC 插值 {c.ratio} 倍，含尾迹 {len(envelope)} 点，采样率 {c.rf} Hz")
    log(f"10　上混频 {c.if_hz:g} Hz，发射数组类型 {real_if.dtype}")
    observed = propagate(tx, channel, rng)
    log(f"11　Es/N0={channel.esn0:g} dB，带宽 {c.bandwidth:g} Hz，接收窗口 {len(observed)} 点")
    log(f"    真值仅用于核对，时延 {channel.delay*1000:.4f} ms，频移 {channel.cfo:g} Hz，初相 {channel.phase:g} rad")
    mixed = downconvert(observed, c)
    raw = cic_decimate(mixed, c)
    window, grid = to_four(raw, c)
    log(f"12　下混频后 {len(mixed)} 个复数，CIC 抽取后 {len(raw)} 个，4Rs 窗口 {len(window)} 点")

    # 第 4 组，接收端只使用 window 和公开配置 c。无需读取真实时延和频偏。
    sync = synchronize(window, grid)
    log(f"13　差分峰 {sync.coarse}，功率 {sync.score:.4f}，CFAR 门限 {sync.threshold:.4f}")
    if not sync.detected:
        log("未检出突发，本帧不解调")
        log.finish()
        return
    log(f"14　M&M 估频 {sync.cfo:+.3f} Hz")
    log(f"15　前馈定时 {sync.start:.4f} 点，时延 {sync.start/grid.fs*1000:.6f} ms")
    aligned = compensate(window, grid, sync)
    log(f"16　分数插值和频率补偿后 {len(aligned)} 点，即 {len(aligned)//grid.sps} 行 × {grid.sps} 点")

    # 第 5 组，先判决电平，再还原数据位，最后独立验帧。
    scores = branch_metrics(aligned, grid, args.mode)
    start = initial_state(c)
    decided = traceback(scores, start)
    received = nrzi_decode(decided, c.initial)
    check = parse_frame(received)
    log(f"17　{args.mode} 分支分数表 {scores.shape}，初始状态 {start}，回溯 {len(decided)} 个电平")
    log(f"18　逆 NRZI 后前 40 位 {show_bits(received[:40])}")
    log(f"19　验帧结果 {check.reason}，整帧错误位置 {np.flatnonzero(received != frame).tolist()}")
    log.finish()

    # 只保存低速数组。高速数组可直接在上面几行打断点查看，避免写出大文件。
    np.savez_compressed(args.out / "demo_ais.npz", payload=payload, fcs=checksum,
                        stuffed=stuffed, frame=frame, levels=levels, rect=rect,
                        taps=taps, shaped=shaped, base=base, window=window,
                        aligned=aligned, scores=scores, decided=decided, received=received,
                        raw=raw, rx_fs=grid.fs, mode=args.mode)


def main():
    """--demo 只走一帧。默认按多个 Es/N0 逐帧统计完整实中频链路。"""
    config, args = options(real=True)
    if args.demo:
        demo(config, args)
        return
    save_settings(config, args, real=True)
    sweep(config, args.snr, args.frames, args.seed, args.workers,
          real=True, output=args.out, mode=args.mode)


if __name__ == "__main__":
    main()
