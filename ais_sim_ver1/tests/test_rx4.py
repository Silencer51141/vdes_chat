"""四倍速同步、拒检、配对统计及解调相位选择。"""
import unittest
from collections import Counter
from itertools import product

import numpy as np

from ais import Config, Channel
from ais.channel import equivalent_frontend, equivalent_noise
from ais.experiment import accumulate, summary, payload_positions
from ais.frame import generate_payload
from ais.link import transmit, receive_baseband
from ais.sync import (detection_profile, acquire, synchronize, compensate, bounds,
                      CFAR_FACTOR, BACKGROUND_CAP)
from ais.wave import to_four
from ais.viterbi import branch_metrics
from main_rx4 import paired


class Receiver4(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(473)
        self.c = Config()
        self.p = generate_payload(self.rng)
        self.tx = transmit(self.p, self.c, base_only=True)
        self.ch = Channel(9., .00731, -3900, 1.7)
        self.raw = equivalent_frontend(self.tx.base, self.c, self.ch, self.rng)
        self.y, self.grid = to_four(self.raw, self.c)

    def test_grid_and_phase_convention(self):
        for sps in (4, 6, 8, 12):
            c = Config(sps=sps)
            tone = np.exp(2j*np.pi*.75*(np.arange(128*sps)+1)/sps)
            y, grid = to_four(tone, c)
            self.assertEqual(grid.fs, 38400)
            self.assertEqual(len(y), 512)
            expected = np.exp(2j*np.pi*.75*(np.arange(512)+1)/4)
            np.testing.assert_allclose(y[20:-20], expected[20:-20], atol=.001)
        high, _ = to_four(np.exp(2j*np.pi*2.5*np.arange(1024)/8), self.c)
        self.assertLess(np.max(abs(high[20:-20])), .001)

    def test_cfar_scale_and_gate(self):
        y, c = self.y, self.grid
        starts, power, bg = detection_profile(y, c)
        self.assertEqual((starts[0], starts[-1]), bounds(c))
        k = power.argmax()
        self.assertGreater(np.ptp(bg), 0)
        hit = acquire(y, c)
        self.assertTrue(hit.detected)
        self.assertEqual(starts[k], hit.coarse)
        self.assertAlmostEqual(hit.threshold, CFAR_FACTOR * min(bg[k], BACKGROUND_CAP))
        scaled = acquire(y * 0.0001j, c)
        self.assertAlmostEqual(hit.score, scaled.score)
        self.assertAlmostEqual(hit.threshold, scaled.threshold)
        self.assertFalse(acquire(y, c, factor=1000).detected)
        with self.assertRaises(ValueError):
            acquire(y[:300], c)

    def test_reject_and_denominators(self):
        for noise in (np.zeros_like(self.raw), equivalent_noise(self.c, 0, self.rng, .5)):
            rx = receive_baseband(noise, self.c)
            self.assertFalse(rx.sync.detected)
            self.assertEqual(rx.check.reason, "no_detection")
            self.assertEqual(len(rx.frame), 0)
            self.assertTrue(np.isnan(rx.sync.cfo))
            with self.assertRaises(ValueError):
                compensate(self.y, self.grid, rx.sync)
        stats = Counter()
        def add(r):
            accumulate(stats, r, self.tx, self.p, payload_positions(self.tx.frame),
                       self.ch, self.c)
        add(rx)
        self.assertTrue(np.isnan(summary(9, "joint", stats)["ber168"]))
        good = receive_baseband(self.raw, self.c)
        add(good)
        row = summary(9, "joint", stats)
        self.assertEqual(row["per"], (1 + int(not good.check.ok)) / 2)
        self.assertEqual(row["ber168"], row["bit_errors"] / 168)

    def test_noiseless_timing_and_rate(self):
        for first, initial, f in product((0, 1), (0, 1), (-4500, 4500)):
            c = Config(first=first, initial=initial)
            tx = transmit(self.p, c, base_only=True)
            ch = Channel(np.inf, .005797, f, -2.7)
            raw = equivalent_frontend(tx.base, c, ch, self.rng)
            for phase in (None, 3):
                rx = receive_baseband(raw, c, phase=phase)
                self.assertTrue(rx.check.ok)
                np.testing.assert_equal(rx.frame, tx.frame)
                self.assertLess(abs(rx.delay_s - ch.delay)*c.rate, .025)
                self.assertLess(abs(rx.sync.cfo - f), 10)

    def test_joint_equals_sum_of_four_phases(self):
        s = synchronize(self.y, self.grid)
        z = compensate(self.y, self.grid, s)
        self.assertEqual(z.shape, (1024,))
        per_phase = [branch_metrics(z, self.grid, phase=p) for p in range(4)]
        np.testing.assert_allclose(sum(per_phase), branch_metrics(z, self.grid), atol=1e-12)
        with self.assertRaises(ValueError):
            branch_metrics(z, self.grid, phase=4)

    def test_study_matches_public_receiver(self):
        hit, outputs = paired(self.raw, self.c)
        for strategy, phase, key in (("peak", None, "peak4"), ("integer", None, "integer4"),
                                     ("fine", None, "fine4"), ("fine", 3, "fine1")):
            rx = receive_baseband(self.raw, self.c, strategy=strategy, phase=phase)
            self.assertEqual(rx.sync, outputs[key].sync)
            self.assertEqual(rx.sync.coarse, hit.coarse)
            np.testing.assert_equal(rx.frame, outputs[key].frame)
            self.assertEqual(rx.sync.cfo, outputs["fine4"].sync.cfo)


if __name__ == "__main__":
    unittest.main()
