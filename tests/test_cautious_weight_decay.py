"""H14 cautious weight decay (--cautious-weight-decay): Muon decays only coordinates where the
update and the weight share a sign; off is bit-identical to the recipe; resume cannot toggle it."""
import math
import unittest

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW, orthogonalize, update_bucket


def tiny():
    return MiniPLEConfig(vocab_size=64, max_seq_len=32, n_layers=4, d_model=64, d_ff=128,
                         n_heads=2, n_kv_heads=1, head_dim=16, local_window=8,
                         attention_pattern="GLLG", ple_dim=8, attn_backend="sdpa",
                         loss_backend="chunked")


def bucket(seed):
    g = torch.Generator().manual_seed(seed)
    weights = [torch.randn(6, 4, generator=g) for _ in range(3)]
    grads = [torch.randn(6, 4, generator=g) for _ in range(3)]
    buffers = [torch.randn(6, 4, generator=g) for _ in range(3)]
    return weights, grads, buffers


def run(cautious, wd, seed=0, lr=0.01):
    weights, grads, buffers = bucket(seed)
    before = [w.clone() for w in weights]
    updates = update_bucket(weights, grads, buffers, torch.tensor(lr), 0.95, wd, 5, cautious)
    return before, weights, updates


class CautiousWeightDecayTest(unittest.TestCase):
    def test_off_is_the_recipe_update(self):
        _, plain, _ = run(False, 0.1)
        weights, grads, buffers = bucket(0)
        update_bucket(weights, grads, buffers, torch.tensor(0.01), 0.95, 0.1, 5)  # old signature
        for a, b in zip(plain, weights):
            self.assertTrue(torch.equal(a, b))

    def test_matches_the_paper_formula(self):
        lr, wd = 0.01, 0.1
        before, after, updates = run(True, wd, lr=lr)
        scale = 0.2 * math.sqrt(6)
        for x, new, u in zip(before, after, updates.float().unbind(0)):
            mask = (u * x >= 0).float()
            expected = x * (1 - lr * wd * mask) - lr * scale * u
            self.assertTrue(torch.allclose(new, expected, atol=1e-6))
            self.assertTrue(0 < mask.mean() < 1)  # both branches exercised

    def test_only_decay_differs_and_never_exceeds_plain_decay(self):
        before, plain, _ = run(False, 0.1)
        _, cautious, _ = run(True, 0.1)
        for x, p, c in zip(before, plain, cautious):
            # Cautious keeps some weights farther from zero, never closer than plain decay.
            self.assertTrue(torch.all((c - p).abs() <= 0.01 * 0.1 * x.abs() + 1e-7))
        _, a, _ = run(True, 0.0)
        _, b, _ = run(False, 0.0)
        for x, y in zip(a, b):  # without decay the flag changes nothing
            self.assertTrue(torch.equal(x, y))

    def test_optimizer_flag_and_resume_checks(self):
        torch.manual_seed(0)
        model = MiniPLE(tiny())
        kwargs = dict(lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
        on = MuonAdamW(model, cautious_weight_decay=True, **kwargs)
        off = MuonAdamW(model, **kwargs)
        self.assertTrue(on.param_groups[0]["cautious_weight_decay"])
        self.assertFalse(off.param_groups[0]["cautious_weight_decay"])
        model(torch.randint(0, 64, (2, 32)), torch.randint(0, 64, (2, 32))).backward()
        on.step()
        state = on.state_dict()
        MuonAdamW(model, cautious_weight_decay=True, **kwargs).load_state_dict(state)
        with self.assertRaisesRegex(ValueError, "cautious_weight_decay"):
            MuonAdamW(model, **kwargs).load_state_dict(state)
        # A checkpoint written before H14 (no key) loads as plain decay only.
        old = off.state_dict()
        del old["param_groups"][0]["cautious_weight_decay"]
        MuonAdamW(model, **kwargs).load_state_dict(old)
        old = off.state_dict()
        del old["param_groups"][0]["cautious_weight_decay"]
        with self.assertRaisesRegex(ValueError, "cautious_weight_decay"):
            MuonAdamW(model, cautious_weight_decay=True, **kwargs).load_state_dict(old)


if __name__ == "__main__":
    unittest.main()
