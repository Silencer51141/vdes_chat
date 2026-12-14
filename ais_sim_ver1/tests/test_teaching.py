"""教学版一致性测试。避免演示中的分步实现与正式入口悄悄偏离。"""
import io
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import numpy as np

import main_ais
import main_experiment
from ais import Config
from ais.frame import generate_payload
from ais.channel import propagate, equivalent_frontend
from ais.link import transmit, receive
from ais.sync import synchronize, compensate
from ais.teaching import walk_trellis, score_one_branch, example_channel
from ais.viterbi import branch_metrics, rx_filter, initial_state, traceback


class TeachingTests(unittest.TestCase):
    def test_demo_matches_public_chain(self):
        """以相同种子运行演示与正式收发接口，逐步核对位流、波形和判决。"""
        config = Config()
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(seed=42, snr=[8.0], mode="joint", out=Path(folder))
            with redirect_stdout(io.StringIO()):
                main_ais.demo(config, args)
                main_experiment.demo(config, args)
            log = (args.out / "demo_viterbi.txt").read_text(encoding="utf-8")
            self.assertIn("k=43", log)
            rng = np.random.default_rng(args.seed)
            payload = generate_payload(rng)
            tx = transmit(payload, config)
            channel = example_channel(args.snr[0], config)
            samples = propagate(tx, channel, rng)
            rx = receive(samples, config)
            with np.load(args.out / "demo_ais.npz") as data:
                np.testing.assert_array_equal(data["frame"], tx.frame)
                np.testing.assert_allclose(data["base"], tx.base)
                np.testing.assert_array_equal(data["received"], rx.frame)
                self.assertEqual(data["scores"].shape, (252, 32))

    def test_walk_matches_fast_trellis(self):
        """比较两种回溯算法。全零分数表还可以验证平局时是否选择相同前驱。"""
        rng = np.random.default_rng(12)
        for scores in [rng.normal(size=(252, 32)), np.zeros((20, 32))]:
            for start in range(16):
                levels, history, path = walk_trellis(scores, start)
                self.assertEqual(path[0], start)
                self.assertEqual(history[0, start], 0)
                np.testing.assert_array_equal(levels, traceback(scores, start))

    def test_manual_branch_scores(self):
        """使用另一组参数，逐条核对 32 个分支的 1T、2T 及联合分数。"""
        config = Config(sps=6, initial=1, first=1)
        rng = np.random.default_rng(12)
        payload = generate_payload(rng)
        tx = transmit(payload, config, base_only=True)
        channel = example_channel(9, config)
        y = equivalent_frontend(tx.base, config, channel, rng)
        iq = compensate(y, config, synchronize(y, config))
        symbols = rx_filter(iq, config).reshape(-1, config.sps)
        one = branch_metrics(iq, config, "1T")
        two = branch_metrics(iq, config, "2T")
        joint = branch_metrics(iq, config, "joint")
        self.assertEqual(initial_state(config), 5)
        np.testing.assert_allclose(one + two, joint, atol=1e-11)
        for k in (5, 43, 100, 254):
            for branch in range(32):
                a, b, d = score_one_branch(symbols, config, k, branch)
                self.assertAlmostEqual((a + b) / 2, one[k - 4, branch])
                self.assertAlmostEqual(d, two[k - 4, branch])


if __name__ == "__main__":
    unittest.main()
