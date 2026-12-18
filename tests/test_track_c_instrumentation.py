"""CPU checks for the Track C timing / target-checkpoint instrumentation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import train


class HelperTests(unittest.TestCase):
    def test_target_qualifies_only_once_and_inclusively(self):
        target = 3.0081611946225166
        self.assertFalse(train.should_save_target(3.0085, target, False))
        self.assertTrue(train.should_save_target(target, target, False))  # "<=" not "<"
        self.assertTrue(train.should_save_target(3.0, target, False))
        self.assertFalse(train.should_save_target(3.0, target, True))   # later crossings ignored
        self.assertFalse(train.should_save_target(1.0, None, False))    # disabled

    def test_profile_window_parsing(self):
        self.assertIsNone(train.parse_profile_steps(None))
        self.assertEqual(train.parse_profile_steps("100:10"), (100, 10))
        for bad in ("100", "a:b", "-1:5", "10:0"):
            with self.assertRaises(ValueError):
                train.parse_profile_steps(bad)

    def test_phase_timer_is_noop_by_default_and_accumulates_when_enabled(self):
        timer = train.PhaseTimer(torch.device("cpu"))
        with timer("data"):
            pass
        self.assertEqual(timer.pop(), {})
        timer.sync = True
        for _ in range(2):
            with timer("data"):
                time.sleep(0.01)
        seconds = timer.pop()
        self.assertGreaterEqual(seconds["data"], 0.015)
        self.assertEqual(timer.pop(), {})

    def test_process_clock_is_monotonic_and_logged(self):
        first = train.process_elapsed()
        self.assertGreater(first, 0)
        self.assertGreaterEqual(train.process_elapsed(), first)
        with tempfile.TemporaryDirectory() as directory:
            train.log_metrics(Path(directory), "probe", value=1)
            record = json.loads((Path(directory) / "metrics.jsonl").read_text())
        self.assertEqual(record["event"], "probe")
        self.assertGreaterEqual(record["process_elapsed_s"], first)

    def test_environment_record_is_json_serializable_on_cpu(self):
        args = argparse.Namespace(compile=False, compile_mode="max-autotune-no-cudagraphs")
        env = train.collect_environment(args, torch.device("cpu"))
        json.dumps(env, allow_nan=False)
        self.assertEqual(env["torch"], torch.__version__)
        self.assertIn("packages", env)

    def test_linear_decay_is_unchanged(self):
        # Regression against the original formula: base * (1 - index / (decay_steps - 1)).
        total, stage1, warmup = 18310, 12817, 62
        for step in (0, 61, 62, 5000, 12816, 12817, 15000, 18000, 18309):
            if step < warmup:
                expected = (step + 1) / warmup
            elif step < stage1:
                expected = 1.0
            else:
                expected = 1.0 - (step - stage1) / (total - stage1 - 1)
            self.assertEqual(train.wsd_lr(step, total, stage1, 1.0, warmup), expected)
            self.assertEqual(train.wsd_lr(step, total, stage1, 1.0, warmup, "linear"), expected)

    def test_decay_shapes_share_boundaries_and_order(self):
        total, stage1, warmup = 18310, 12817, 62
        for shape in train.DECAY_SHAPES:
            start = 0.7 if shape == "linear-0.7" else 1.0
            self.assertEqual(train.wsd_lr(12816, total, stage1, 1.0, warmup, shape), 1.0)
            self.assertAlmostEqual(train.wsd_lr(12817, total, stage1, 1.0, warmup, shape), start)
            self.assertEqual(train.wsd_lr(18309, total, stage1, 1.0, warmup, shape), 0.0)
            values = [train.wsd_lr(s, total, stage1, 1.0, warmup, shape) for s in range(stage1, total)]
            self.assertTrue(all(a >= b for a, b in zip(values, values[1:])), shape)
        for step in (13000, 15500, 18000):
            sqrt_ = train.wsd_lr(step, total, stage1, 1.0, warmup, "1-sqrt")
            linear = train.wsd_lr(step, total, stage1, 1.0, warmup, "linear")
            square = train.wsd_lr(step, total, stage1, 1.0, warmup, "1-square")
            self.assertLess(sqrt_, linear)
            self.assertLess(linear, square)
        self.assertAlmostEqual(train.decay_factor(0.25, "1-sqrt"), 0.5)
        self.assertAlmostEqual(train.decay_factor(0.5, "linear-0.7"), 0.35)
        self.assertAlmostEqual(train.decay_factor(0.5, "linear-0.7"), 0.7 * train.decay_factor(0.5, "linear"))
        with self.assertRaises(ValueError):
            train.decay_factor(0.5, "cosine")

    def test_decay_shape_change_only_branches_at_cooldown_start(self):
        train.check_decay_shape_resume("linear", "linear", 15000, 12817)
        train.check_decay_shape_resume("linear", "1-sqrt", 12817, 12817)  # stage1_end.pt branch
        for start in (0, 9155, 12816, 12818, 15000):
            with self.assertRaises(ValueError):
                train.check_decay_shape_resume("linear", "1-sqrt", start, 12817)

    def test_decay_start_default_is_recipe_and_early_start_is_bounded(self):
        tps, warmup, stage1 = 163_840, 62, 12817
        self.assertEqual(train.resolve_decay_start(0, tps, warmup, stage1), stage1)  # recipe
        self.assertEqual(train.resolve_decay_start(1_500_000_000, tps, warmup, stage1), 9155)
        for bad in (tps * warmup, 2_200_000_000):  # inside warmup / after stage 1
            with self.assertRaises(ValueError):
                train.resolve_decay_start(bad, tps, warmup, stage1)
        # Early start: constant LR until 9155, then the same shape over a longer window.
        total = 18310
        self.assertEqual(train.wsd_lr(9154, total, 9155, 1.0, warmup), 1.0)
        self.assertAlmostEqual(train.wsd_lr(9155, total, 9155, 1.0, warmup), 1.0)
        self.assertLess(train.wsd_lr(12817, total, 9155, 1.0, warmup),
                        train.wsd_lr(12817, total, stage1, 1.0, warmup))
        self.assertEqual(train.wsd_lr(18309, total, 9155, 1.0, warmup), 0.0)

    def test_decay_start_change_only_branches_at_new_start(self):
        train.check_decay_start_resume(12817, 12817, 15000)        # unchanged: any resume
        train.check_decay_start_resume(12817, 9155, 9155)          # mix_start.pt branch
        for start in (0, 9154, 9156, 12817):
            with self.assertRaises(ValueError):
                train.check_decay_start_resume(12817, 9155, start)
        with self.assertRaises(ValueError):                         # never move it later
            train.check_decay_start_resume(9155, 12817, 12817)

    def test_cooldown_beta2_applies_only_from_decay_start(self):
        self.assertEqual(train.cooldown_betas(9154, 9155, 0.9, 0.95, 0.999), (0.9, 0.95))
        self.assertEqual(train.cooldown_betas(9155, 9155, 0.9, 0.95, 0.999), (0.9, 0.999))
        self.assertEqual(train.cooldown_betas(18000, 9155, 0.9, 0.95, 0.0), (0.9, 0.95))  # recipe
        train.check_cooldown_beta2_resume(0.0, 0.999, 9155, 9155)     # branch at the decay start
        train.check_cooldown_beta2_resume(0.999, 0.999, 15000, 9155)  # unchanged: any resume
        with self.assertRaises(ValueError):                             # mid-cooldown change
            train.check_cooldown_beta2_resume(0.0, 0.999, 9156, 9155)

    def test_cudagraph_step_marking_only_for_cudagraph_modes(self):
        self.assertFalse(train.uses_cudagraphs(True, "max-autotune-no-cudagraphs"))  # recipe
        self.assertFalse(train.uses_cudagraphs(True, "default"))
        self.assertFalse(train.uses_cudagraphs(False, "max-autotune"))
        self.assertTrue(train.uses_cudagraphs(True, "max-autotune"))

    def test_batch_ramp_parsing_and_resolution(self):
        self.assertEqual(train.parse_batch_ramp(""), [])
        segments = train.parse_batch_ramp("10_000_000:4, 30000000:2")
        self.assertEqual(segments, [(10_000_000, 4), (30_000_000, 2)])
        # Local geometry: 163,840 tokens/update, 40 microbatches; rounded up like warmup.
        resolved = train.resolve_batch_ramp(segments, 163_840, 40, 420)
        self.assertEqual(resolved, [[62, 4], [184, 2]])
        self.assertEqual([train.batch_split(s, resolved) for s in (0, 61, 62, 183, 184, 5000)],
                         [4, 4, 2, 2, 1, 1])
        self.assertEqual(train.batch_split(0, []), 1)  # recipe: one optimizer update per step
        for bad in ("10:1", "0:2", "30:2,10:4", "10:2,30:4", "10-2"):
            with self.assertRaises(ValueError):
                train.parse_batch_ramp(bad)
        with self.assertRaises(ValueError):  # 3 does not divide the 3090 accumulation of 4
            train.resolve_batch_ramp([(10_000_000, 3)], 163_840, 4, 9155)
        with self.assertRaises(ValueError):  # must end before the mixture starts
            train.resolve_batch_ramp([(80_000_000, 2)], 163_840, 40, 420)

    def test_batch_ramp_lr_rule(self):
        self.assertEqual(train.batch_ramp_lr_scale(1, "sqrt"), 1.0)
        self.assertAlmostEqual(train.batch_ramp_lr_scale(4, "sqrt"), 0.5)
        self.assertEqual(train.batch_ramp_lr_scale(4, "constant"), 1.0)

    def test_batch_ramp_beta2_keeps_token_half_life(self):
        import math
        self.assertEqual(train.ramp_beta2(0.95, 4, "fixed"), 0.95)      # H7 as before
        self.assertEqual(train.ramp_beta2(0.95, 1, "halflife"), 0.95)   # outside the ramp
        self.assertAlmostEqual(train.ramp_beta2(0.95, 4, "halflife"), 0.98726, places=5)
        self.assertAlmostEqual(train.ramp_beta2(0.95, 2, "halflife"), 0.97468, places=5)

        def half_life_tokens(tokens_per_update, beta2):
            return tokens_per_update * math.log(0.5) / math.log(beta2)

        full = half_life_tokens(163_840, 0.95)  # ~2.2M tokens
        for split in (2, 4):
            self.assertAlmostEqual(
                half_life_tokens(163_840 // split, train.ramp_beta2(0.95, split, "halflife")), full,
                delta=1.0)
        # Recipe: base betas everywhere. Ramp and cooldown compose (ramp ends before the mix).
        self.assertEqual(train.scheduled_betas(0, 12817, 0.9, 0.95, 0.0, 1, "fixed"), (0.9, 0.95))
        self.assertEqual(train.scheduled_betas(0, 9155, 0.9, 0.95, 0.999, 4, "fixed"), (0.9, 0.95))
        self.assertEqual(train.scheduled_betas(0, 9155, 0.9, 0.95, 0.999, 4, "halflife"),
                         (0.9, 0.95 ** 0.25))
        self.assertEqual(train.scheduled_betas(9155, 9155, 0.9, 0.95, 0.999, 1, "halflife"),
                         (0.9, 0.999))

    def test_batch_ramp_resume_check(self):
        ramp = {"batch_ramp": [[1343, 4], [3998, 2]], "batch_ramp_lr": "constant",
                "batch_ramp_beta2": "halflife"}
        train.check_batch_ramp_resume(dict(ramp), ramp)
        recipe = {"batch_ramp": [], "batch_ramp_lr": None, "batch_ramp_beta2": None}
        train.check_batch_ramp_resume({}, recipe)  # old recipe checkpoint
        old_ramp = {"batch_ramp": [[62, 4], [184, 2]], "batch_ramp_lr": "constant"}
        train.check_batch_ramp_resume(old_ramp, {**old_ramp, "batch_ramp_beta2": "fixed"})
        for checkpoint, current in (
                (old_ramp, {**old_ramp, "batch_ramp_beta2": "halflife"}),  # beta2 rule changed
                (ramp, {**ramp, "batch_ramp_beta2": "fixed"}),
                (ramp, {**ramp, "batch_ramp_lr": "sqrt"}),                 # LR rule changed
                (ramp, {**ramp, "batch_ramp": [[1343, 4]]}),               # ramp changed
                ({}, ramp)):                                                # ramp added on resume
            with self.assertRaises(ValueError):
                train.check_batch_ramp_resume(checkpoint, current)

    def test_new_flags_default_off(self):
        old = sys.argv
        try:
            sys.argv = ["train.py", "--data-dir", "unused"]
            args = train.parse_args()
        finally:
            sys.argv = old
        self.assertIsNone(args.target_loss)
        self.assertFalse(args.stop_at_target or args.phase_timing)
        self.assertEqual(args.stop_after_steps, 0)
        self.assertIsNone(args.profile_steps)
        self.assertEqual(args.decay_shape, "linear")
        self.assertEqual(args.batch_ramp, "")
        self.assertEqual(args.decay_start_tokens, 0)
        self.assertEqual(args.cooldown_beta2, 0.0)
        self.assertEqual(args.batch_ramp_beta2, "fixed")
        self.assertFalse(args.value_residual)
        self.assertFalse(args.cautious_weight_decay)
        self.assertFalse(args.normuon)
        for shape in train.DECAY_SHAPES:  # CLI choices stay in sync with decay_factor
            try:
                sys.argv = ["train.py", "--data-dir", "unused", "--decay-shape", shape]
                self.assertEqual(train.parse_args().decay_shape, shape)
            finally:
                sys.argv = old


@unittest.skipIf(shutil.which("bash") is None, "bash is required for the launcher check")
class LauncherTests(unittest.TestCase):
    """Run scripts/train.sh with inert python/nvidia-smi stand-ins (as check_starter does)."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="miniple-trackc-")
        self.addCleanup(self.directory.cleanup)
        root = self.root = Path(self.directory.name)
        (root / "scripts").mkdir()
        for name in ("train.sh", "profile.sh"):
            shutil.copy2(ROOT / "scripts" / name, root / "scripts" / name)
        reference = root / "baselines/validation"
        reference.mkdir(parents=True)
        (reference / "val_l2.bin").touch()
        (reference / "tokenizer.json").touch()
        data = root / "data/ultrafineweb_3b"
        data.mkdir(parents=True)
        (data / "metadata.json").write_text("{}")
        bindir = root / ".venv/bin"
        bindir.mkdir(parents=True)
        self.log = root / "calls.jsonl"
        (bindir / "python").write_text(
            f"#!{Path(sys.executable).as_posix()}\nimport json, os, sys\n"
            "keys = ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'MINIPLE_COMPILE_CACHE_STATE', 'TORCH_LOGS')\n"
            "with open(os.environ['CALL_LOG'], 'a') as f:\n"
            "    f.write(json.dumps({'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}) + '\\n')\n")
        (bindir / "nvidia-smi").write_text(
            '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
        (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
        for file in bindir.iterdir():
            file.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items()
                    if k not in {"PYTHON", "OUT_DIR", "DATA_DIR", "GPU_ID", "TARGET_LOSS",
                                 "EXTRA_TRAIN_ARGS", "COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR",
                                 "TRITON_CACHE_DIR", "TORCH_LOGS"}}
        self.env.update(PATH=str(bindir) + os.pathsep + self.env["PATH"], CALL_LOG=str(self.log))

    def run_script(self, script, **env):
        subprocess.run(["bash", str(self.root / "scripts" / script)], cwd=self.root,
                       env=dict(self.env, **env), check=True, capture_output=True, text=True)
        return json.loads(self.log.read_text().splitlines()[-1])

    def test_default_launch_saves_target_with_cold_per_run_cache(self):
        call = self.run_script("train.sh", OUT_DIR="runs/ref")
        argv = call["argv"]
        self.assertEqual(argv[argv.index("--target-loss") + 1], "3.0081611946225166")
        self.assertEqual(call["env"]["MINIPLE_COMPILE_CACHE_STATE"], "cold")
        self.assertIn("runs/ref/compile_cache/inductor", call["env"]["TORCHINDUCTOR_CACHE_DIR"].replace("\\", "/"))

    def test_target_can_be_disabled_and_extra_args_are_forwarded(self):
        call = self.run_script("train.sh", OUT_DIR="runs/a", TARGET_LOSS="",
                               EXTRA_TRAIN_ARGS="--stop-after-steps 5 --phase-timing")
        argv = call["argv"]
        self.assertNotIn("--target-loss", argv)
        self.assertEqual(argv[argv.index("--stop-after-steps") + 1], "5")
        self.assertIn("--phase-timing", argv)

    def test_profile_script_bounds_the_pilot(self):
        call = self.run_script("profile.sh", OUT_DIR="runs/pilot", PILOT_STEPS="50",
                               PROFILE_WINDOW="20:5")
        argv = call["argv"]
        self.assertEqual(argv[argv.index("--stop-after-steps") + 1], "50")
        self.assertEqual(argv[argv.index("--profile-steps") + 1], "20:5")
        # argparse keeps the last value: the pilot's save interval overrides the default 1000.
        last_save = len(argv) - 1 - argv[::-1].index("--save-interval")
        self.assertEqual(argv[last_save + 1], "200")
        self.assertEqual(call["env"]["TORCH_LOGS"], "graph_breaks,recompiles")


if __name__ == "__main__":
    unittest.main()
