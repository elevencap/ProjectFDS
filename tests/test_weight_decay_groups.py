"""H19 check: --weight-decay changes only the Muon matrices (decoupled w <- w*(1 - lr*wd));
AdamW parameters (embeddings, norms, scalars) are untouched, with and without NorMuon."""
import unittest

import torch

from model import MiniPLE
from muon import MuonAdamW
from tests.test_cautious_weight_decay import tiny


def one_step(wd, normuon):
    torch.manual_seed(0)
    model = MiniPLE(tiny())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=wd, betas=(0.9, 0.95),
                    normuon=normuon)
    g = torch.Generator().manual_seed(1)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=g)
    opt.step()
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    muon = set(opt.param_groups[0]["param_names"])
    return before, after, muon, opt


class WeightDecayGroupsTest(unittest.TestCase):
    def check(self, normuon):
        w0, a, muon, opt = one_step(0.1, normuon)
        _, b, _, _ = one_step(1.5, normuon)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        for name in a:
            if name in muon:
                # Same update, only the decay factor differs: b - a = -lr*(1.5-0.1)*w0.
                expected = -8e-4 * (1.5 - 0.1) * w0[name]
                torch.testing.assert_close(b[name] - a[name], expected, rtol=1e-3, atol=1e-9)
                if w0[name].abs().max() > 0:
                    self.assertFalse(torch.equal(a[name], b[name]), name)
            else:
                self.assertTrue(torch.equal(a[name], b[name]), f"AdamW param changed: {name}")

    def test_only_muon_weights_depend_on_weight_decay(self):
        self.check(normuon=False)

    def test_same_with_normuon(self):
        self.check(normuon=True)


if __name__ == "__main__":
    unittest.main()
