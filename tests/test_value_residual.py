"""H15 value residual learning (--value-residual): recipe unchanged when off, exact
reduction to the recipe when the mix is (1, 0), gradients reach the new scalars."""
import unittest

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def tiny(value_residual, **extra):
    return MiniPLEConfig(vocab_size=64, max_seq_len=32, n_layers=4, d_model=64, d_ff=128,
                         n_heads=2, n_kv_heads=1, head_dim=16, local_window=8,
                         attention_pattern="GLLG", ple_dim=8, attn_backend="sdpa",
                         loss_backend="chunked", value_residual=value_residual, **extra)


def give_attention_outputs(model):
    # The recipe zero-initialises out_proj; make attention matter for the comparisons.
    torch.manual_seed(1)
    for block in model.blocks:
        torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)


class ValueResidualTest(unittest.TestCase):
    def test_default_model_is_the_recipe(self):
        self.assertFalse(MiniPLEConfig().value_residual)
        model = MiniPLE(MiniPLEConfig(attn_backend="sdpa"))
        self.assertEqual(model.num_parameters(), 146_496_016)
        self.assertTrue(all(b.attn.value_mix is None for b in model.blocks))

    def test_adds_two_scalars_per_layer_after_the_first(self):
        off, on = MiniPLE(tiny(False)), MiniPLE(tiny(True))
        self.assertEqual(on.num_parameters() - off.num_parameters(), 2 * 3)
        self.assertIsNone(on.blocks[0].attn.value_mix)
        for block in on.blocks[1:]:
            self.assertEqual(block.attn.value_mix.tolist(), [0.5, 0.5])
        full = MiniPLE(MiniPLEConfig(attn_backend="sdpa", value_residual=True))
        self.assertEqual(full.num_parameters(), 146_496_016 + 34)

    def test_mix_one_zero_reproduces_the_recipe_exactly(self):
        torch.manual_seed(0)
        off = MiniPLE(tiny(False))
        give_attention_outputs(off)
        on = MiniPLE(tiny(True))
        missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(name.endswith("attn.value_mix") for name in missing))
        with torch.no_grad():
            for block in on.blocks[1:]:
                block.attn.value_mix.copy_(torch.tensor([1.0, 0.0]))
        x = torch.randint(0, 64, (2, 32))
        y = torch.randint(0, 64, (2, 32))
        off.eval(); on.eval()
        torch.testing.assert_close(on(x, y), off(x, y), rtol=0, atol=1e-6)
        # ...and the default (0.5, 0.5) mix really changes the function.
        with torch.no_grad():
            for block in on.blocks[1:]:
                block.attn.value_mix.fill_(0.5)
        self.assertGreater(abs(on(x, y).item() - off(x, y).item()), 1e-5)

    def test_gradients_reach_the_mix_and_checkpointing_matches(self):
        torch.manual_seed(0)
        a = MiniPLE(tiny(True))
        give_attention_outputs(a)
        b = MiniPLE(tiny(True, gradient_checkpointing=True))
        b.load_state_dict(a.state_dict())
        x = torch.randint(0, 64, (2, 32))
        y = torch.randint(0, 64, (2, 32))
        a.train(); b.train()
        la, lb = a(x, y), b(x, y)
        la.backward(); lb.backward()
        torch.testing.assert_close(la, lb)
        for ba, bb in zip(a.blocks[1:], b.blocks[1:]):
            self.assertGreater(ba.attn.value_mix.grad.abs().sum().item(), 0.0)
            torch.testing.assert_close(ba.attn.value_mix.grad, bb.attn.value_mix.grad)

    def test_mix_scalars_go_to_adamw(self):
        model = MiniPLE(tiny(True))
        opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        adamw = next(g for g in opt.param_groups if g["kind"] == "adamw")
        self.assertEqual(sum(n.endswith("attn.value_mix") for n in adamw["param_names"]), 3)

    def test_old_checkpoint_config_loads_with_flag_off(self):
        config = {k: v for k, v in tiny(False).__dict__.items() if k != "value_residual"}
        self.assertFalse(MiniPLEConfig.from_checkpoint(config).value_residual)


if __name__ == "__main__":
    unittest.main()
