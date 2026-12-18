"""H16 NorMuon (--normuon): per-neuron normalization of the orthogonalized Muon update,
Algorithm 1 of arXiv:2510.05491; off is bit-identical to the recipe; resume cannot toggle it."""
import math
import unittest

import torch

from model import MiniPLE, MiniPLEConfig
from muon import NORMUON_BETA2, NORMUON_EPS, MuonAdamW, orthogonalize, update_bucket


def tiny():
    return MiniPLEConfig(vocab_size=64, max_seq_len=32, n_layers=4, d_model=64, d_ff=128,
                         n_heads=2, n_kv_heads=1, head_dim=16, local_window=8,
                         attention_pattern="GLLG", ple_dim=8, attn_backend="sdpa",
                         loss_backend="chunked")


def bucket(seed, rows=6, cols=4):
    g = torch.Generator().manual_seed(seed)
    make = lambda: [torch.randn(rows, cols, generator=g) for _ in range(3)]
    return make(), make(), make()


class NorMuonTest(unittest.TestCase):
    def test_off_is_the_recipe_update(self):
        a, ga, ba = bucket(0)
        b, gb, bb = bucket(0)
        update_bucket(a, ga, ba, torch.tensor(0.01), 0.95, 0.1, 5)
        update_bucket(b, gb, bb, torch.tensor(0.01), 0.95, 0.1, 5, False, None)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_matches_algorithm_1(self):
        lr, wd = 0.01, 0.1
        for rows, cols in ((6, 4), (4, 6)):  # both m > n and m < n are normalized
            weights, grads, buffers = bucket(1, rows, cols)
            before = [w.clone() for w in weights]
            v_prev = [torch.rand(rows) for _ in range(3)]
            moments = [v.clone() for v in v_prev]
            # Reference: same momentum and NS as the recipe, then Algorithm 1 lines 7-11.
            m = [b.clone() for b in buffers]
            torch._foreach_lerp_(m, grads, 0.05)
            o = orthogonalize(torch.stack(torch._foreach_lerp(grads, m, 0.95)), 5).float()
            update_bucket(weights, grads, buffers, torch.tensor(lr), 0.95, wd, 5, False, moments)
            for i in range(3):
                v = NORMUON_BETA2 * v_prev[i] + (1 - NORMUON_BETA2) * o[i].square().mean(dim=1)
                torch.testing.assert_close(moments[i], v)
                o_hat = o[i] / (v.sqrt()[:, None] + NORMUON_EPS)
                eta_hat = 0.2 * lr * math.sqrt(rows * cols) / o_hat.norm()
                expected = before[i] - lr * wd * before[i] - eta_hat * o_hat
                torch.testing.assert_close(weights[i], expected, atol=1e-6, rtol=1e-5)

    def test_update_rms_is_point_two_times_lr(self):
        weights, grads, buffers = bucket(2, 8, 5)
        before = [w.clone() for w in weights]
        moments = [torch.zeros(8) for _ in range(3)]  # first step: no bias correction
        update_bucket(weights, grads, buffers, torch.tensor(0.01), 0.95, 0.0, 5, False, moments)
        for w, x in zip(weights, before):
            self.assertAlmostEqual((w - x).square().mean().sqrt().item(), 0.2 * 0.01, places=6)

    def test_optimizer_state_and_resume_checks(self):
        torch.manual_seed(0)
        model = MiniPLE(tiny())
        kwargs = dict(lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        on = MuonAdamW(model, normuon=True, **kwargs)
        off = MuonAdamW(model, **kwargs)
        self.assertTrue(on.param_groups[0]["normuon"])
        self.assertEqual(on.param_groups[0]["normuon_beta2"], 0.95)
        self.assertFalse(off.param_groups[0]["normuon"])
        model(torch.randint(0, 64, (2, 32)), torch.randint(0, 64, (2, 32))).backward()
        on.step()
        for p in on.param_groups[0]["params"]:
            moment = on.state[p]["neuron_second_moment"]
            self.assertEqual(tuple(moment.shape), (p.shape[0],))
            self.assertTrue(torch.all(moment >= 0) and torch.isfinite(moment).all())
        # Rows with zero gradient (e.g. q/k while out_proj is zero-initialised) keep v = 0.
        self.assertTrue(any(on.state[p]["neuron_second_moment"].gt(0).any()
                            for p in on.param_groups[0]["params"]))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        state = on.state_dict()
        MuonAdamW(model, normuon=True, **kwargs).load_state_dict(state)
        with self.assertRaisesRegex(ValueError, "normuon"):
            MuonAdamW(model, **kwargs).load_state_dict(state)
        old = off.state_dict()  # a checkpoint written before H16 has none of the keys
        for key in ("normuon", "normuon_beta2", "normuon_eps"):
            del old["param_groups"][0][key]
        MuonAdamW(model, **kwargs).load_state_dict(old)
        with self.assertRaisesRegex(ValueError, "normuon"):
            MuonAdamW(model, normuon=True, **kwargs).load_state_dict(old)


if __name__ == "__main__":
    unittest.main()
