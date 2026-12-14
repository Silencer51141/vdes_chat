"""python -m unittest discover -s tests -v"""
from itertools import product
import unittest
import numpy as np

from ais.config import Channel, Config
from ais.frame import (FLAG, build_frame, crc16, destuff, fcs_bits, generate_payload,
                       nrzi_decode, nrzi_encode, parse_frame, stuff)
from ais.wave import cic_decimate, cic_fir, cic_interpolate, gaussian, gmsk
from ais.sync import estimate_mm, estimate_ml, interpolate, synchronize
from ais.viterbi import branch_metrics, demodulate, traceback, transitions
from ais.channel import band_noise, equivalent_frontend, propagate
from ais.link import transmit, frontend, receive, receive_baseband
from ais.experiment import payload_positions, chunk


class Protocol(unittest.TestCase):
    def test_crc_vector_and_residue(self):
        """已知串可以排除发送接收同时写错、却在自测中碰巧通过的情形。"""
        x = np.unpackbits(np.frombuffer(b"123456789", np.uint8), bitorder="little")
        self.assertEqual(crc16(x), 0x906e)
        self.assertEqual(crc16(np.r_[x, fcs_bits(x)]) ^ 0xffff, 0xf0b8)

    def test_stuff_edges(self):
        """重点测连续十个 1、末尾缺填充零及超出时隙预算。"""
        a = np.ones(10, np.uint8)
        np.testing.assert_equal(stuff(a), [1]*5+[0]+[1]*5+[0])
        np.testing.assert_equal(destuff(stuff(a)), a)
        for n in (5, 6):
            with self.assertRaises(ValueError):
                destuff(a[:n])
        with self.assertRaises(ValueError):
            build_frame(np.ones(168), Config())

    def test_random_packets(self):
        """独立核对头、尾、载荷和所有五种合法填充长度。"""
        rng = np.random.default_rng(12)
        seen = set()
        for i in range(200):
            p = generate_payload(rng)
            c = Config(first=i % 2)
            x = build_frame(p, c)
            self.assertEqual(len(x), 256)
            np.testing.assert_equal(x[:8], 0)
            np.testing.assert_equal(x[8:32], np.tile([c.first, 1-c.first], 12))
            np.testing.assert_equal(x[32:40], FLAG)
            np.testing.assert_equal(x[payload_positions(x)], p)
            k = len(stuff(np.r_[p, fcs_bits(p)]))-184
            seen.add(k)
            np.testing.assert_equal(x[224+k:232+k], FLAG)
            np.testing.assert_equal(x[232+k:], 1)
            result = parse_frame(x)
            self.assertTrue(result.ok)
            np.testing.assert_equal(result.payload, p)
        self.assertEqual(seen, set(range(5)))

    def test_failure_reasons(self):
        """每次只翻转一处，确认接收端给出对应的失败原因。"""
        x = build_frame(np.zeros(168), Config())
        for index, reason in [(34, "start"), (228, "end"), (53, "crc")]:
            y = x.copy()
            y[index] ^= 1
            self.assertEqual(parse_frame(y).reason, reason)
        self.assertEqual(parse_frame(x[:-1]).reason, "length")
        y = x.copy()
        y[40:48] = 1
        self.assertEqual(parse_frame(y).reason, "stuff")

    def test_nrzi(self):
        """分别从初态 0、1 开始，先看参考电平，再检查逆变换。"""
        x = [0, 1, 1, 0, 0, 1]
        for i in (0, 1):
            levels = nrzi_encode(x, i)
            np.testing.assert_equal(levels, np.array([1, 1, 1, 0, 1, 1]) ^ i)
            np.testing.assert_equal(nrzi_decode(levels, i), x)


class DSP(unittest.TestCase):
    def test_gaussian_and_msk(self):
        """检查直流增益、对称性、3 dB 频率及稳态每符号相移 π/2。"""
        c = Config()
        h = gaussian(c.bt, c.sps, c.span)
        self.assertAlmostEqual(h.sum(), 1)
        np.testing.assert_allclose(h, h[::-1])
        gain = abs(h @ np.exp(-2j*np.pi*c.bt*np.arange(len(h))/c.sps))
        self.assertAlmostEqual(gain, 2**-.5, places=5)
        x = gmsk(np.ones(40), c)
        np.testing.assert_allclose(abs(x), 1.)
        np.testing.assert_allclose(x[8:]*x[:-8].conj(), 1j, atol=1e-12)

    def test_cic_direct_fir(self):
        """显式插零和完整卷积是易理解的基准，用来核对多相实现。"""
        rng = np.random.default_rng(42)
        x = rng.normal(size=51)+1j*rng.normal(size=51)
        for r, n in ((12, 2), (15, 4), (448, 3)):
            c = Config(ratio=r, stages=n, if_hz=250000.)
            h = cic_fir(r, n)
            self.assertAlmostEqual(h.sum(), 1)
            z = np.zeros((len(x)-1)*r+1, complex)
            z[::r] = r*x
            y = cic_interpolate(x, c)
            np.testing.assert_allclose(y, np.convolve(z, h), atol=1e-12)
            np.testing.assert_allclose(cic_decimate(y, c),
                                       np.convolve(y, h, "valid")[::r], atol=1e-12)

    def test_band_noise_and_esn0(self):
        """分别检查带外能量和带内功率，有限样本下允许功率随机波动。"""
        c = Config()
        x = band_noise(c, 6., np.random.default_rng(34))
        f = np.fft.rfftfreq(len(x), 1/c.rf)
        a = np.fft.rfft(x)
        self.assertLess(abs(a[abs(f-c.if_hz)>12500]).max()/abs(a).max(), 1e-10)
        theoretical = .5*c.bandwidth/(c.rate*10**.6)
        self.assertLess(abs(np.mean(x*x)/theoretical-1), .10)

    def test_estimators_and_interpolator(self):
        """先用无噪声纯音验证估频，再用三次多项式验证插值。"""
        t = np.arange(312)
        for f in (-4500, 0, 4500):
            z = np.exp(2j*np.pi*f*t/76800)
            self.assertAlmostEqual(estimate_mm(z, 76800), f, places=6)
        self.assertLess(abs(estimate_ml(np.exp(2j*np.pi*31*t/76800), 76800)-31), .2)
        a = np.array([4.5, 8.2, 300.33])
        np.testing.assert_allclose(interpolate(t**3, a), a**3)

    def test_transition_table(self):
        """逐状态查两条前驱，并把已知序列按四位滑窗转换成状态号。"""
        edges = list(transitions())
        self.assertEqual(len(edges), 32)
        for s in range(16):
            incoming = [e[0] for e in edges if e[3] == s]
            self.assertEqual(incoming, [s//2, s//2+8])
        path = "011000101110"
        states = [int(path[i:i+4], 2) for i in range(len(path)-3)]
        self.assertEqual(states, [6, 12, 8, 1, 2, 5, 11, 7, 14])

    def test_traceback_against_exhaustive(self):
        """短网格只有 2 的 8 次方条路径，可逐条枚举核对最大分数。"""
        scores = np.random.default_rng(9).normal(size=(8, 32))
        def path_value(path):
            s, total = 10, 0.
            for i, b in enumerate(path):
                total += scores[i, 2*s+b]
                s = (2*s+b) & 15
            return total
        best = max(product([0, 1], repeat=8), key=path_value)
        np.testing.assert_equal(traceback(scores, 10), (1, 0, 1, 0)+best)

    def test_phase_and_residual_frequency(self):
        """恒定相位不应改变差分打分，并用非零残差核对判决。"""
        c = Config()
        rng = np.random.default_rng(15)
        tx = transmit(generate_payload(rng), c, base_only=True)
        for mode in ("1T", "2T", "joint"):
            a = branch_metrics(tx.base, c, mode)
            b = branch_metrics(tx.base*np.exp(2.4j), c, mode)
            np.testing.assert_allclose(a, b, atol=1e-12)
            for f in (-150., 150.):
                z = tx.base*np.exp(1j*(2.4+2*np.pi*f*np.arange(len(tx.base))/c.fs))
                np.testing.assert_equal(demodulate(z, c, mode), tx.levels)


class EndToEnd(unittest.TestCase):
    def test_real_if_four_corners(self):
        """组合两端时延与正负最大频移，同时覆盖两种初态和训练首位。"""
        rng = np.random.default_rng(55)
        for initial, first in product((0, 1), repeat=2):
            c = Config(initial=initial, first=first, if_hz=7975013.)
            p = generate_payload(rng)
            tx = transmit(p, c)
            self.assertTrue(np.isrealobj(tx.real_if))
            ch = Channel(np.inf, c.delay_min if initial else c.delay_max,
                         c.max_cfo if first else -c.max_cfo, rng.uniform(-np.pi, np.pi))
            x = propagate(tx, ch, rng)
            rx = receive(x, c)
            np.testing.assert_equal(rx.frame, tx.frame)
            self.assertTrue(rx.check.ok)
            self.assertLess(abs(rx.sync.cfo-ch.cfo), 4)
            self.assertLess(abs(rx.delay_s-ch.delay)*c.fs, .15)
            y = frontend(x, c)
            for mode in ("1T", "2T"):
                r = receive_baseband(y, c, mode, "ml")
                np.testing.assert_equal(r.frame, tx.frame)
            self.assertLess(abs(synchronize(y, c, "diff").cfo-ch.cfo), 30)

    def test_real_fast_same_noise(self):
        """给两条链路相同的噪声频点，比较全部 IQ 和解调结果。"""
        rng = np.random.default_rng(28)
        for c in [Config(), Config(if_hz=7_975_013., first=1, initial=1)]:
            tx = transmit(generate_payload(rng), c)
            ch = Channel.random(4.5, rng, c)
            a = frontend(propagate(tx, ch, np.random.default_rng(17)), c)
            b = equivalent_frontend(tx.base, c, ch, np.random.default_rng(17))
            self.assertLess(abs(a-b).max(), 1e-7)
            np.testing.assert_equal(receive_baseband(a, c).frame, receive_baseband(b, c).frame)

    def test_seed_reproduction(self):
        """重复完全相同的帧号范围，计数及同步统计必须可复现。"""
        args = (Config(), 6., 11, 0, 5, False, ["joint"])
        a, b = chunk(args), chunk(args)
        self.assertEqual(a, b)
        self.assertEqual(a[0]["joint"]["frames"], 5)


if __name__ == "__main__":
    unittest.main()
