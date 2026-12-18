from __future__ import annotations

# Track C primary timer: take the monotonic process-start reference before any
# heavy import (NumPy, PyTorch, model code) so import time is included.
import time as _time

_PROCESS_START_MONOTONIC = _time.monotonic()
_PROCESS_START_UNIX = _time.time()

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder, pr360_candidate_count, schedule_transitions
from data_progress import read_progress, wait_for_tokens
from validation_reference import (
    VALIDATION_TOKENS, verify_tokenizer_reference, verify_validation_reference,
)


class MemmapTokenLoader:
    """Sequential low-overhead loader for packed uint16 token streams."""

    def __init__(
        self,
        path: Path,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int,
        progressive: bool = False,
    ):
        self.path = path
        self.progressive = progressive
        ready = int(read_progress(path)["tokens"]) if progressive else path.stat().st_size // 2
        self.tokens = (np.memmap(path, dtype=np.uint16, mode="r", shape=(ready,))
                       if ready else np.empty(0, dtype=np.uint16))
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.need = batch_size * seq_len + 1
        if not progressive and len(self.tokens) < self.need:
            raise ValueError(
                f"{path} has only {len(self.tokens):,} tokens; need >= {self.need:,}"
            )
        self.pos = 0

    def state_dict(self) -> dict[str, Any]:
        return {"pos": self.pos, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pos = int(state.get("pos", 0))
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]

    def reset(self, pos: int = 0) -> None:
        self.pos = int(pos)

    def _wrap_if_needed(self) -> None:
        if self.pos + self.need > len(self.tokens):
            max_start = len(self.tokens) - self.need + 1
            self.pos = int(self.rng.integers(0, max_start))

    def next_batch(self, return_cpu_targets: bool = False, batch_size: int | None = None):
        batch_size = self.batch_size if batch_size is None else batch_size
        if not 0 < batch_size <= self.batch_size:
            raise ValueError("batch_size must be between 1 and the loader's configured batch size")
        need = batch_size * self.seq_len + 1
        if self.pos + need > len(self.tokens):
            if self.progressive:
                ready = wait_for_tokens(self.path, self.pos + need)
                self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r", shape=(ready,))
            else:
                self._wrap_if_needed()

        # One contiguous read. Rows overlap by one boundary token so every target
        # is the true next token in the packed stream.
        chunk = np.array(
            self.tokens[self.pos : self.pos + need],
            dtype=np.int64,
            copy=True,
        )
        self.pos += batch_size * self.seq_len

        # The packed stream lets us form B independent T-token rows without a
        # Python loop: y is simply x shifted by one token in the flat stream.
        chunk_cpu = torch.from_numpy(chunk)
        if self.device.type == "cuda":
            chunk_cpu = chunk_cpu.pin_memory()
        chunk_device = chunk_cpu.to(self.device, non_blocking=True)
        x = chunk_device[:-1].view(batch_size, self.seq_len)
        y = chunk_device[1:].view(batch_size, self.seq_len)
        if return_cpu_targets:
            return x, y, chunk[1:]
        return x, y


class DecayMixtureLoader:
    """
    Deterministic two-stage L2 / QA / Multi-Style microbatch mixture.
    """

    stable_pattern = ("l2", "l2", "l2", "qa", "l2", "l2", "l2", "style")
    cooldown_pattern = ("l2", "l2", "qa", "style")

    def __init__(self, l2: MemmapTokenLoader, qa: MemmapTokenLoader, style: MemmapTokenLoader):
        self.loaders = {"l2": l2, "qa": qa, "style": style}
        self.pattern = self.stable_pattern
        self.index = 0

    def set_pattern(self, pattern: tuple[str, ...]) -> None:
        if self.pattern != pattern:
            self.pattern = pattern
            self.index = 0

    def next_batch(self, return_cpu_targets: bool = False):
        name = self.pattern[self.index % len(self.pattern)]
        self.index += 1
        return self.loaders[name].next_batch(return_cpu_targets=return_cpu_targets)

    def state_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "pattern": self.pattern,
            "loaders": {name: loader.state_dict() for name, loader in self.loaders.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.index = int(state.get("index", 0))
        self.pattern = tuple(state.get("pattern", self.stable_pattern))
        if self.pattern not in (self.stable_pattern, self.cooldown_pattern):
            raise ValueError("Checkpoint has an unsupported data-mixture pattern")
        for name, loader_state in state.get("loaders", {}).items():
            if name in self.loaders:
                self.loaders[name].load_state_dict(loader_state)


def parse_args():
    p = argparse.ArgumentParser(
        description="Train MiniPLE PLE64 (146.5M with learned sinks) with Ultra-FineWeb L2 -> L3 decay curriculum"
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs/baseline_3b"))
    p.add_argument("--validate-data-only", action="store_true",
                   help="Validate prepared data on CPU and exit without initializing training")

    p.add_argument("--stage1-tokens", type=int, default=2_100_000_000)
    p.add_argument("--decay-tokens", type=int, default=900_000_000)
    p.add_argument("--mix-start-tokens", type=int, default=1_500_000_000,
                   help="Switch from L2-only to the 75/12.5/12.5 mixture after this many tokens")
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)

    # Muon hidden matrices and auxiliary AdamW use independent peak rates.
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=8e-4,
                   help="Muon peak LR with Moonlight scaling; --lr controls auxiliary AdamW")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument(
        "--warmup-tokens",
        type=int,
        default=10_000_000,
        help="Warm up linearly for this many predicted tokens before holding the peak LR stable",
    )
    p.add_argument(
        "--decay-shape", choices=["linear", "1-sqrt", "1-square", "linear-0.7"], default="linear",
        help="Cooldown shape from the stable LR to zero (Hägele et al. 2024; linear-0.7 from "
             "Dremov et al. 2025); boundaries are unchanged",
    )
    p.add_argument(
        "--decay-start-tokens", type=int, default=0, metavar="TOKENS",
        help="Start the LR cooldown after this many predicted tokens instead of at the end of "
             "stage 1 (H8: longer cooldown, Schaipp et al. 2025 / Hägele et al. 2024). Only the LR "
             "moves earlier: data-mixture and full-softmax boundaries are unchanged; 0 = recipe",
    )
    p.add_argument(
        "--batch-ramp", default="", metavar="TOKENS:SPLIT[,TOKENS:SPLIT...]",
        help="Batch-size warmup (Merrill et al. 2025, arXiv:2505.23971): until TOKENS predicted "
             "tokens, split each scheduled update into SPLIT optimizer updates of grad-accum/SPLIT "
             "microbatches. Token boundaries, data order and evaluations are unchanged; off by default",
    )
    p.add_argument(
        "--batch-ramp-lr", choices=["sqrt", "constant"], default="sqrt",
        help="LR during the ramp: sqrt scales it by 1/sqrt(SPLIT) (square-root rule for "
             "Adam-like updates); constant keeps the scheduled LR",
    )
    p.add_argument(
        "--batch-ramp-beta2", choices=["fixed", "halflife"], default="fixed",
        help="AdamW beta2 during the ramp: fixed keeps it; halflife uses beta2**(1/SPLIT) so its "
             "half-life in tokens stays constant (Marek et al. 2025, arXiv:2507.07101, Eq. 2). "
             "Muon and beta1 are unchanged",
    )
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument(
        "--cooldown-beta2", type=float, default=0.0, metavar="BETA2",
        help="AdamW beta2 from the LR cooldown start on (Dremov et al. 2025, arXiv:2508.01483 "
             "Sec. 6.2: higher beta2 in the cooldown helps). Affects only the auxiliary AdamW "
             "group, not Muon. Keep 1 - BETA2**(update) ~ 1 at the cooldown start (e.g. 0.999) so "
             "AdamW's bias correction does not jump; 0 = recipe (beta2 unchanged)",
    )
    p.add_argument(
        "--cautious-weight-decay", action="store_true",
        help="H14 (Chen et al., arXiv:2510.12402): apply Muon weight decay only where the update "
             "and the weight share a sign. No new parameters or hyperparameters; AdamW has decay 0 "
             "and is unchanged. Cannot be toggled on resume; off = recipe",
    )
    p.add_argument(
        "--normuon", action="store_true",
        help="H16 NorMuon (Li et al., arXiv:2510.05491): after Newton-Schulz, normalize each row "
             "(output neuron) of the Muon update by an EMA (beta2 0.95) of its mean square, then "
             "rescale to RMS 0.2. Adds one FP32 scalar per row to the optimizer state; model "
             "parameters unchanged. Cannot be toggled on resume; off = recipe",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument(
        "--eval-sequences",
        type=int,
        default=128,
        help="Number of fixed-length validation sequences per evaluation; independent of training micro-batch",
    )
    p.add_argument(
        "--save-interval",
        type=int,
        default=1000,
        help="Overwrite latest.pt every N optimizer steps (0 disables periodic recovery checkpoints)",
    )
    p.add_argument("--log-interval", type=int, default=10)

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument(
        "--loss-backend",
        choices=["auto", "torch", "liger", "chunked"],
        default="auto",
    )
    p.add_argument(
        "--sampled-softmax",
        choices=["pr360", "off"],
        default="pr360",
        help="Training-only shared-negative sampled softmax; validation always uses full vocabulary",
    )
    p.add_argument(
        "--full-softmax-at-decay", action=argparse.BooleanOptionalAction, default=True,
        help="End sampled softmax when WSD cooldown starts",
    )
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--compile-mode",
        choices=["default", "max-autotune", "max-autotune-no-cudagraphs"],
        default="max-autotune-no-cudagraphs",
    )
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument(
        "--value-residual", action="store_true",
        help="H15, value residual learning (Zhou et al., arXiv:2410.17897): layers 2..N mix "
             "their attention values with layer 1's values using two learnable scalars per "
             "layer (+34 params). Architecture change: fixed for the whole run, cannot be "
             "toggled on resume. Off = recipe",
    )
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, cuda:0, ...")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", type=Path, default=None)

    # Track C instrumentation (see proposal/INSTRUMENTATION.md). Defaults keep the
    # historical behaviour; scripts/train.sh enables the target checkpoint.
    p.add_argument(
        "--target-loss", type=float, default=None,
        help="Save target.pt at the first scheduled validation with full-vocabulary CE <= this value",
    )
    p.add_argument("--stop-at-target", action="store_true",
                   help="Exit after the target checkpoint is saved (skips the final checkpoint)")
    p.add_argument("--stop-after-steps", type=int, default=0,
                   help="Bounded pilot: exit after this many updates in this process (0 = off)")
    p.add_argument("--phase-timing", action="store_true",
                   help="Pilot only: synchronize CUDA around each phase and log per-phase seconds; "
                        "the added synchronizations change throughput")
    p.add_argument("--profile-steps", default=None, metavar="START:COUNT",
                   help="Pilot only: torch.profiler trace for COUNT updates starting START updates "
                        "after this process's first update")
    return p.parse_args()


def choose_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(spec: str, device: torch.device):
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp16":
        return torch.float16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type in {"cuda", "mps"} and dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


def make_optimizer(model: nn.Module, args, device: torch.device):
    """Muon for hidden matrices; fused auxiliary AdamW for embeddings/norms."""
    opt = MuonAdamW(
        model, lr=args.lr, muon_lr=args.muon_lr,
        weight_decay=args.weight_decay, betas=(args.beta1, args.beta2),
        momentum=args.muon_momentum, ns_steps=args.muon_ns_steps,
        compile_ns=args.compile and device.type == "cuda",
        cautious_weight_decay=args.cautious_weight_decay,
        normuon=args.normuon,
    )
    for group in opt.param_groups:
        print(f"optimizer {group['kind']}: {sum(p.numel() for p in group['params']):,} "
              f"parameters; peak_lr={group['initial_lr']}; decay={group['weight_decay']}"
              + (" (cautious)" if group.get("cautious_weight_decay") else "")
              + ("; NorMuon per-neuron normalization (beta2 0.95)" if group.get("normuon") else ""))
    return opt


DECAY_SHAPES = ("linear", "1-sqrt", "1-square", "linear-0.7")


def decay_factor(frac: float, shape: str = "linear") -> float:
    """Cooldown multiplier for progress ``frac`` in [0, 1]: 1 at the start, 0 at the end.

    ``1-sqrt`` and ``1-square`` follow Hägele et al. (2024, arXiv:2405.18392v3, Sec. 3.2 and
    App. B.1): 1 - x**0.5 drops the LR early in the cooldown, 1 - x**2 keeps it high longer.
    ``linear-0.7`` is the "lowered linear 0.7" of Dremov et al. (2025, arXiv:2508.01483v1,
    Sec. 4.1, Fig. 5-7): linear from 0.7 x the stable LR to zero, i.e. an immediate 30% drop at
    the cooldown start.
    """
    if shape == "linear":
        return 1.0 - frac
    if shape == "1-sqrt":
        return 1.0 - math.sqrt(frac)
    if shape == "1-square":
        return 1.0 - frac * frac
    if shape == "linear-0.7":
        return 0.7 * (1.0 - frac)
    raise ValueError(f"unknown decay shape {shape!r}; choose from {DECAY_SHAPES}")


def wsd_lr(
    step: int,
    total_steps: int,
    stage1_steps: int,
    base_lr: float,
    warmup_steps: int,
    decay_shape: str = "linear",
) -> float:
    """Warmup -> Stable -> Decay to zero (linear by default; see decay_factor)."""
    warmup_steps = max(1, int(warmup_steps))

    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps

    if step < stage1_steps:
        return base_lr

    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    # First decay step is close to base_lr; final step reaches zero.
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * decay_factor(frac, decay_shape)


def parse_batch_ramp(spec: str) -> list[tuple[int, int]]:
    """Parse ``TOKENS:SPLIT,...``; ends strictly increase and splits strictly decrease (> 1)."""
    if not spec.strip():
        return []
    segments = []
    for part in spec.split(","):
        try:
            tokens_text, split_text = part.strip().split(":")
            tokens, split = int(tokens_text.replace("_", "")), int(split_text)
        except ValueError:
            raise ValueError(f"--batch-ramp segment {part!r} must look like TOKENS:SPLIT") from None
        if tokens <= 0 or split < 2:
            raise ValueError("--batch-ramp needs TOKENS > 0 and SPLIT >= 2")
        if segments and (tokens <= segments[-1][0] or split >= segments[-1][1]):
            raise ValueError("--batch-ramp ends must increase and splits must decrease (batch only grows)")
        segments.append((tokens, split))
    return segments


def resolve_batch_ramp(segments, tokens_per_step: int, grad_accum: int,
                       last_allowed_step: int) -> list[list[int]]:
    """Map token ends to scheduled-update ends (rounded up, like warmup) as [[end_step, split], ...]."""
    resolved = []
    for tokens, split in segments:
        if grad_accum % split:
            raise ValueError(f"--batch-ramp split {split} must divide --grad-accum {grad_accum}")
        end_step = math.ceil(tokens / tokens_per_step)
        if resolved and end_step <= resolved[-1][0]:
            raise ValueError("--batch-ramp segments collapse to the same update; space them further apart")
        resolved.append([end_step, split])
    if resolved and resolved[-1][0] > last_allowed_step:
        raise ValueError("--batch-ramp must end before the data mixture starts")
    return resolved


def batch_split(step: int, resolved) -> int:
    """Optimizer updates inside scheduled update ``step`` (1 outside the ramp)."""
    for end_step, split in resolved:
        if step < end_step:
            return split
    return 1


def batch_ramp_lr_scale(split: int, rule: str) -> float:
    return 1.0 if split == 1 or rule == "constant" else 1.0 / math.sqrt(split)


def resolve_decay_start(decay_start_tokens: int, tokens_per_step: int, warmup_steps: int,
                        stage1_steps: int) -> int:
    """First update of the LR cooldown: stage 1's end by default, or earlier (never later)."""
    if not decay_start_tokens:
        return stage1_steps
    start = decay_start_tokens // tokens_per_step
    if not warmup_steps < start <= stage1_steps:
        raise ValueError(
            f"--decay-start-tokens must fall after the warmup ({warmup_steps:,} updates) and at or "
            f"before the end of stage 1 ({stage1_steps:,} updates); got update {start:,}"
        )
    return start


def check_decay_start_resume(checkpoint_start: int, current_start: int, start_step: int) -> None:
    """Moving the cooldown start EARLIER is allowed only as a branch exactly at the new start.

    Before that update both schedules are identical (warmup + constant LR). Any other resume
    would silently mix two LR schedules in one run.
    """
    if checkpoint_start == current_start:
        return
    if current_start < checkpoint_start and start_step == current_start:
        print(f"cooldown branch: LR decay starts at update {current_start + 1:,} "
              f"(checkpoint schedule: {checkpoint_start + 1:,})")
        return
    raise ValueError(
        f"Resume LR-decay-start mismatch: checkpoint={checkpoint_start}, current={current_start}. "
        f"An earlier cooldown start may only branch from the checkpoint written just before it "
        f"(resuming at update {current_start + 1:,}; e.g. mix_start.pt for the mixture boundary)."
    )


def cooldown_betas(step: int, lr_decay_start: int, beta1: float, beta2: float,
                   cooldown_beta2: float) -> tuple[float, float]:
    """AdamW betas for scheduled update ``step``: the cooldown beta2 applies from the decay start."""
    if cooldown_beta2 and step >= lr_decay_start:
        return (beta1, cooldown_beta2)
    return (beta1, beta2)


def ramp_beta2(beta2: float, split: int, rule: str) -> float:
    """AdamW beta2 for optimizer updates of 1/SPLIT of the scheduled batch.

    ``halflife`` keeps beta2's half-life in tokens fixed: beta2 ** (B_new / B) with
    B_new / B = 1 / SPLIT (Marek et al. 2025, arXiv:2507.07101, Eq. 2). 0.95 -> 0.9873 (split 4),
    0.9747 (split 2), so the second-moment average still spans ~2.2M tokens at 163,840 tokens/update.
    """
    if rule == "fixed" or split == 1:
        return beta2
    return beta2 ** (1.0 / split)


def scheduled_betas(step: int, lr_decay_start: int, beta1: float, beta2: float,
                    cooldown_beta2: float, split: int, ramp_rule: str) -> tuple[float, float]:
    """AdamW betas for scheduled update ``step``: cooldown beta2 first, then the ramp half-life rule."""
    b1, b2 = cooldown_betas(step, lr_decay_start, beta1, beta2, cooldown_beta2)
    return (b1, ramp_beta2(b2, split, ramp_rule))


def check_batch_ramp_resume(checkpoint_schedule: dict, current_schedule: dict) -> None:
    """The batch ramp, its LR rule and its beta2 rule must not change across a resume."""
    saved_ramp = [list(s) for s in checkpoint_schedule.get("batch_ramp", [])]
    # Checkpoints written before --batch-ramp-beta2 existed used a fixed beta2.
    saved_beta2 = checkpoint_schedule.get("batch_ramp_beta2", "fixed" if saved_ramp else None)
    if (saved_ramp != current_schedule["batch_ramp"]
            or checkpoint_schedule.get("batch_ramp_lr") != current_schedule["batch_ramp_lr"]
            or saved_beta2 != current_schedule["batch_ramp_beta2"]):
        raise ValueError("Resume batch-ramp mismatch; keep --batch-ramp/--batch-ramp-lr/"
                         "--batch-ramp-beta2 unchanged")


def check_cooldown_beta2_resume(checkpoint_value: float, current_value: float,
                                start_step: int, lr_decay_start: int) -> None:
    """A different cooldown beta2 may only be chosen before the cooldown has started."""
    if float(checkpoint_value) == float(current_value) or start_step <= lr_decay_start:
        return
    raise ValueError(
        f"Resume cooldown-beta2 mismatch: checkpoint={checkpoint_value}, current={current_value}. "
        f"It may only change when resuming at or before the cooldown start (update {lr_decay_start + 1:,})."
    )


def check_decay_shape_resume(checkpoint_shape: str, current_shape: str,
                             start_step: int, stage1_steps: int) -> None:
    """A cooldown-shape change is allowed only as a branch exactly at the cooldown start.

    Before the cooldown the shape has not been used yet; any later resume must keep the
    shape, otherwise one run would silently mix two schedules.
    """
    if checkpoint_shape == current_shape:
        return
    if start_step == stage1_steps:
        print(f"cooldown branch: decay shape {checkpoint_shape!r} -> {current_shape!r} "
              f"at the cooldown start (update {start_step + 1:,})")
        return
    raise ValueError(
        f"Resume decay-shape mismatch: checkpoint={checkpoint_shape!r}, current={current_shape!r}. "
        f"A different cooldown shape may only branch from the cooldown-start checkpoint "
        f"(stage1_end.pt, resuming at update {stage1_steps + 1:,})."
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    step: int,
    loader_states: dict[str, Any],
    args,
    schedule: dict[str, Any],
    scaler,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loader_states": loader_states,
        "args": vars(args),
        "schedule": schedule,
        "model_config": asdict(model.cfg),
        "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    if next(model.parameters()).device.type == "mps":
        payload["mps_rng"] = torch.mps.get_rng_state()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def compile_training_model(raw_model: MiniPLE, mode: str) -> MiniPLE:
    return torch.compile(raw_model, mode=mode, dynamic=False)


# torch.compile modes that capture CUDA graphs. With gradient accumulation each microbatch must
# start a new CUDA-graph step, otherwise a replay can overwrite outputs still referenced by the
# previous microbatch ("accessing tensor output of CUDAGraphs that has been overwritten").
# NOTE (2026-11-28): necessary but NOT sufficient. `--compile-mode max-autotune` still fails in
# backward with the same error ("Gradient addition node due to multiple use of tensor" at the
# tied token embedding, model.py _decoder). Inert for the recipe (no CUDA graphs).
CUDAGRAPH_COMPILE_MODES = frozenset({"max-autotune"})


def uses_cudagraphs(compile_enabled: bool, mode: str) -> bool:
    return bool(compile_enabled) and mode in CUDAGRAPH_COMPILE_MODES


@torch.no_grad()
def evaluate(model, loader: MemmapTokenLoader, sequences: int, device, dtype):
    """Evaluate a fixed number of T-token sequences independent of micro-batch size."""
    if sequences <= 0:
        raise ValueError("--eval-sequences must be positive")
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("Validation file is too short for --eval-sequences without repeating data")
    was_training = model.training
    model.eval()
    old_state = loader.state_dict()
    loader.reset(0)
    weighted_loss = 0.0
    seen = 0
    remaining = sequences
    try:
        while remaining > 0:
            take = min(remaining, loader.batch_size)
            x, y = loader.next_batch(batch_size=take)
            with autocast_context(device, dtype):
                loss = model(x, y)
            weighted_loss += float(loss.detach()) * take
            seen += take
            remaining -= take
    finally:
        loader.load_state_dict(old_state)
        model.train(was_training)
    return weighted_loss / seen


def load_metadata(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_prepared_data(data_dir: Path, meta: dict[str, Any]) -> None:
    if int(meta.get("format_version", -1)) != 2:
        raise ValueError(
            "Prepared data format is outdated or unknown. Re-run this repo's "
            "prepare_data.py so validation/train/decay slices use the leakage-safe packer."
        )
    packing = meta.get("packing", {})
    if packing.get("split_documents_across_output_files") is not False:
        raise ValueError(
            "Prepared data does not declare document-disjoint output boundaries. "
            "Re-run prepare_data.py with the current repo."
        )
    if int(meta.get("vocab_size", -1)) != 32_768:
        raise ValueError(
            f"This assignment is fixed to vocab_size=32,768; metadata has {meta.get('vocab_size')}"
        )
    tokenizer_meta = meta.get("tokenizer", {})
    tok_name = tokenizer_meta.get("local_file", "tokenizer.json")
    tok_path = data_dir / tok_name
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing frozen tokenizer file: {tok_path}")
    verify_tokenizer_reference(tok_path)
    expected_hash = tokenizer_meta.get("sha256")
    if expected_hash:
        actual_hash = sha256_file(tok_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Tokenizer SHA256 mismatch for {tok_path}: expected {expected_hash}, got {actual_hash}"
            )

    files = meta.get("files", {})
    if files.get("val_l2.bin") != VALIDATION_TOKENS:
        raise ValueError(
            f"Prepared data must declare the frozen validation stream with {VALIDATION_TOKENS:,} tokens"
        )
    for name, expected_tokens in files.items():
        path = data_dir / name
        if meta.get("progressive_preparation") and name == "val_l2.bin":
            wait_for_tokens(path, int(expected_tokens))
        if not path.exists():
            raise FileNotFoundError(f"Missing prepared token file: {path}")
        if path.stat().st_size % np.dtype(np.uint16).itemsize != 0:
            raise ValueError(f"Token file has invalid uint16 byte length: {path}")
        actual_tokens = path.stat().st_size // np.dtype(np.uint16).itemsize
        if meta.get("progressive_preparation"):
            progress = read_progress(path)
            actual_tokens = path.stat().st_size // np.dtype(np.uint16).itemsize
            if (progress.get("error") or int(progress["target_tokens"]) != int(expected_tokens)
                    or not 0 <= int(progress["tokens"]) <= actual_tokens <= int(expected_tokens)):
                raise ValueError(f"Invalid data preparation state for {path}: {progress}")
        elif actual_tokens != int(expected_tokens):
            raise ValueError(
                f"Token count mismatch for {path.name}: metadata={int(expected_tokens):,}, "
                f"file={actual_tokens:,}"
            )
    verify_validation_reference(data_dir / "val_l2.bin", expected_tokens=VALIDATION_TOKENS)


def all_loader_states(stage1, decay_l3, decay_l2, val, sampled_builder=None):
    state = {
        "stage1": stage1.state_dict(),
        "decay_l3": decay_l3.state_dict(),
        "decay_l2": decay_l2.state_dict(),
        "val": val.state_dict(),
    }
    if sampled_builder is not None:
        state["sampled_softmax"] = sampled_builder.state_dict()
    return state


def restore_loader_states(state, stage1, decay_l3, decay_l2, val, sampled_builder=None):
    if not state:
        return
    if "stage1" in state:
        stage1.load_state_dict(state["stage1"])
    if "decay_l3" in state:
        decay_l3.load_state_dict(state["decay_l3"])
    if "decay_l2" in state:
        decay_l2.load_state_dict(state["decay_l2"])
    if "val" in state:
        val.load_state_dict(state["val"])
    if sampled_builder is not None and "sampled_softmax" in state:
        sampled_builder.load_state_dict(state["sampled_softmax"])


def log_metrics(out_dir: Path, event: str, **values) -> None:
    """Append one durable, machine-readable record at existing logging points."""
    record = {"time_unix": time.time(), "process_elapsed_s": process_elapsed(),
              "event": event, **values}
    with (out_dir / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def process_elapsed() -> float:
    """Monotonic seconds since this training process started (Track C primary timer)."""
    return time.monotonic() - _PROCESS_START_MONOTONIC


def _run_text(command: list[str]) -> str | None:
    import subprocess
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30,
                                cwd=Path(__file__).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(name: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_environment(args, device: torch.device) -> dict[str, Any]:
    """Read-only hardware/software record required for Track C timing claims."""
    import platform
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "torch_num_threads": torch.get_num_threads(),
        "packages": {name: _package_version(name) for name in
                     ("flash-attn", "liger-kernel", "triton", "numpy", "datasets", "tokenizers")},
        "env": {name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "TORCHINDUCTOR_CACHE_DIR",
                 "TRITON_CACHE_DIR", "CUDA_VISIBLE_DEVICES", "TORCH_LOGS",
                 "MINIPLE_LAUNCH_UNIX", "MINIPLE_COMPILE_CACHE_STATE")},
        "compile": {"enabled": bool(args.compile), "mode": args.compile_mode},
        "process_start_unix": _PROCESS_START_UNIX,
        "git_revision": _run_text(["git", "rev-parse", "HEAD"]),
        "git_dirty_files": _run_text(["git", "status", "--porcelain", "--untracked-files=no"]),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        env["gpu"] = {
            "name": props.name,
            "uuid": str(getattr(props, "uuid", "")) or None,
            "total_memory_gib": props.total_memory / 2**30,
            "capability": f"{props.major}.{props.minor}",
        }
        # Read-only query; never changes power or clock settings.
        env["nvidia_smi"] = _run_text([
            "nvidia-smi", "-i", str(index),
            "--query-gpu=uuid,driver_version,power.limit,clocks.max.sm,clocks.max.mem,"
            "persistence_mode,temperature.gpu,compute_mode",
            "--format=csv,noheader"])
    return env


def parse_profile_steps(spec: str | None) -> tuple[int, int] | None:
    if spec is None:
        return None
    try:
        start, count = (int(part) for part in spec.split(":"))
    except ValueError:
        raise ValueError("--profile-steps must look like START:COUNT, e.g. 100:10") from None
    if start < 0 or count <= 0:
        raise ValueError("--profile-steps needs START >= 0 and COUNT > 0")
    return start, count


def should_save_target(val_loss: float, target: float | None, already_reached: bool) -> bool:
    """First scheduled validation at or below the target qualifies; later ones do not."""
    return target is not None and not already_reached and val_loss <= target


class PhaseTimer:
    """Optional per-phase timing for pilots.

    Disabled (the default) it is a no-op. With ``sync`` it synchronizes CUDA at
    each boundary so GPU time is attributed to the phase that queued it; those
    extra synchronizations remove CPU/GPU overlap, so use it only in pilots.
    ``label`` adds torch.profiler record_function ranges for trace reading.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.sync = False
        self.label = False
        self.seconds: dict[str, float] = {}

    @contextlib.contextmanager
    def __call__(self, name: str):
        if not (self.sync or self.label):
            yield
            return
        ranged = (torch.profiler.record_function(name) if self.label
                  else contextlib.nullcontext())
        with ranged:
            if self.sync and self.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                yield
            finally:
                if self.sync:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start

    def pop(self) -> dict[str, float]:
        values, self.seconds = self.seconds, {}
        return {name: round(value, 6) for name, value in values.items()}


def cuda_memory_gib(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def main():
    args = parse_args()
    meta = load_metadata(args.data_dir)
    validate_prepared_data(args.data_dir, meta)
    if args.validate_data_only:
        print(f"Prepared data and frozen validation/tokenizer verified: {args.data_dir}")
        return
    for name in ("micro_batch", "grad_accum", "seq_len", "eval_sequences",
                 "log_interval", "ce_chunk_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.stop_after_steps < 0:
        raise ValueError("--stop-after-steps must be >= 0")
    if args.stop_at_target and args.target_loss is None:
        raise ValueError("--stop-at-target requires --target-loss")
    profile_window = parse_profile_steps(args.profile_steps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if args.seq_len > MiniPLEConfig.max_seq_len:
        raise ValueError(f"MiniPLE PLE64 supports context <= {MiniPLEConfig.max_seq_len}")

    data_fingerprint = hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    vocab_size = int(meta["vocab_size"])
    stage1_tokens = int(meta["stage1_tokens"] if args.stage1_tokens is None else args.stage1_tokens)
    decay_tokens = int(meta["decay_tokens"] if args.decay_tokens is None else args.decay_tokens)

    prepared_files = meta.get("files", {})
    ckpt = None
    if args.resume is not None:
        # Check optimizer format before constructing the model.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("optimizer", {}).get("muon_version") != 1:
            raise ValueError("Resume requires a MuonAdamW v1 checkpoint")
        cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
        if cfg.vocab_size != vocab_size or cfg.max_seq_len != args.seq_len:
            raise ValueError("Resume vocabulary/context mismatch; keep data and --seq-len unchanged")
        if cfg.value_residual != args.value_residual:
            raise ValueError(
                f"Resume value-residual mismatch: checkpoint={cfg.value_residual}, "
                f"current={args.value_residual}. It is an architecture change; keep "
                "--value-residual unchanged when resuming/branching."
            )
    else:
        cfg = MiniPLEConfig(vocab_size=vocab_size, max_seq_len=args.seq_len,
                            value_residual=args.value_residual)
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    raw_model = MiniPLE(cfg).to(device)
    print(f"device: {device}; autocast dtype: {dtype}")
    print(
        f"trainable parameters: {raw_model.num_parameters():,} "
        f"({raw_model.num_parameters()/1e6:.3f}M)"
    )
    print(f"position encoding: local=RoPE; global={'NoPE' if cfg.global_nope else 'RoPE'}")
    print(f"attention layout: {cfg.attention_pattern}")
    print(f"attention windows: local={cfg.local_window}; global/context={cfg.max_seq_len}")
    print(f"learned attention sinks: {cfg.n_layers * cfg.n_heads} (one logit per head)")

    optimizer = make_optimizer(raw_model, args, device)
    scaler = torch.amp.GradScaler(
        device.type, enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16)
    )

    def loader(filename: str, seed_offset: int):
        return MemmapTokenLoader(
            args.data_dir / filename,
            args.micro_batch,
            args.seq_len,
            device,
            args.seed + seed_offset,
            progressive=bool(meta.get("progressive_preparation")),
        )

    stage1_loader = loader("stage1_l2.bin", 10)
    l2_decay_source = loader("decay_l2.bin", 20)
    qa_decay_source = loader("decay_l3_qa.bin", 30)
    style_decay_source = loader("decay_l3_style.bin", 40)
    val_loader = loader("val_l2.bin", 50)
    if args.eval_sequences * args.seq_len + 1 > len(val_loader.tokens):
        raise ValueError("Validation file is too short for --eval-sequences without repeating data")

    decay_l3_loader = DecayMixtureLoader(
        l2_decay_source,
        qa_decay_source,
        style_decay_source,
    )
    decay_l2_loader = l2_decay_source
    sampled_builder = CandidateBuilder(vocab_size) if args.sampled_softmax == "pr360" else None

    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    if stage1_tokens < tokens_per_step or decay_tokens < tokens_per_step:
        raise ValueError(
            "Each stage token budget must be at least one optimizer update "
            f"({tokens_per_step:,} tokens with the current batch geometry)."
        )
    # Floor each stage independently so no source file is ever over-consumed.
    # The short remainder (< one optimizer update) is intentionally unused.
    stage1_steps = stage1_tokens // tokens_per_step
    decay_steps = decay_tokens // tokens_per_step
    total_steps = stage1_steps + decay_steps
    mix_start_steps = args.mix_start_tokens // tokens_per_step
    if not 0 < mix_start_steps <= stage1_steps:
        raise ValueError("--mix-start-tokens must fall at or before the learning-rate cooldown")
    stable_mix_steps = stage1_steps - mix_start_steps
    if (
        stable_mix_steps * args.grad_accum % len(DecayMixtureLoader.stable_pattern)
        or decay_steps * args.grad_accum % len(DecayMixtureLoader.cooldown_pattern)
    ):
        raise ValueError("Token budgets and accumulation must complete both data-mixture cycles")
    stage1_scheduled_tokens = stage1_steps * tokens_per_step
    decay_scheduled_tokens = decay_steps * tokens_per_step
    total_scheduled_tokens = stage1_scheduled_tokens + decay_scheduled_tokens
    mix_start_scheduled_tokens = mix_start_steps * tokens_per_step
    if ("mix_start_tokens" in meta
            and int(meta["mix_start_tokens"]) // tokens_per_step != mix_start_steps):
        raise ValueError("Prepared data mix boundary does not match --mix-start-tokens")
    required_tokens = {"stage1_l2.bin": mix_start_scheduled_tokens}
    curriculum = meta.get("curriculum", {})
    expected_stable = {"Ultra-FineWeb L2": 0.75,
                       "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                       "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125}
    expected_cooldown = {"Ultra-FineWeb L2": 0.5,
                         "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                         "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25}
    if (curriculum.get("stable_l3_mix") != expected_stable
            or curriculum.get("decay_l3_mix") != expected_cooldown):
        raise ValueError("Prepared data metadata must declare the 75/12.5/12.5 stable and 50/25/25 cooldown mixtures")
    source_microbatches = {"l2": 0, "qa": 0, "style": 0}
    for steps, pattern in ((stable_mix_steps, DecayMixtureLoader.stable_pattern),
                           (decay_steps, DecayMixtureLoader.cooldown_pattern)):
        cycles, remainder = divmod(steps * args.grad_accum, len(pattern))
        for source in source_microbatches:
            source_microbatches[source] += cycles * pattern.count(source)
            source_microbatches[source] += pattern[:remainder].count(source)
    for source, filename in (("l2", "decay_l2.bin"),
                             ("qa", "decay_l3_qa.bin"),
                             ("style", "decay_l3_style.bin")):
        required_tokens[filename] = source_microbatches[source] * args.micro_batch * args.seq_len
    for name, count in required_tokens.items():
        if int(prepared_files.get(name, 0)) < count + 1:
            raise ValueError(f"{name} needs {count + 1:,} tokens including the final next-token label; re-prepare data")
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    warmup_scheduled_tokens = warmup_steps * tokens_per_step
    if warmup_steps >= stage1_steps:
        raise ValueError(
            f"Warmup ({warmup_steps:,} steps / {warmup_scheduled_tokens:,} tokens) must finish before "
            f"the stable stage ends ({stage1_steps:,} steps). Reduce --warmup-tokens."
        )
    # Ramp stays in the pure-L2 stable stage: only batch size (and its LR rule) changes.
    batch_ramp = resolve_batch_ramp(parse_batch_ramp(args.batch_ramp), tokens_per_step,
                                    args.grad_accum, mix_start_steps)
    if args.batch_ramp_beta2 != "fixed" and not batch_ramp:
        raise ValueError("--batch-ramp-beta2 halflife needs --batch-ramp")
    # LR cooldown start (H8). Equal to stage1_steps for the recipe; data stages never move.
    lr_decay_start = resolve_decay_start(args.decay_start_tokens, tokens_per_step,
                                         warmup_steps, stage1_steps)
    if args.cooldown_beta2 and not 0.0 < args.cooldown_beta2 < 1.0:
        raise ValueError("--cooldown-beta2 must be in (0, 1); 0 disables it")

    schedule = {
        "data_fingerprint": data_fingerprint,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "tokens_per_step": tokens_per_step,
        "stage1_steps": stage1_steps,
        "decay_steps": decay_steps,
        "mix_start_steps": mix_start_steps,
        "mix_start_scheduled_tokens": mix_start_scheduled_tokens,
        "total_steps": total_steps,
        "stage1_scheduled_tokens": stage1_scheduled_tokens,
        "decay_scheduled_tokens": decay_scheduled_tokens,
        "total_scheduled_tokens": total_scheduled_tokens,
        "warmup_tokens_requested": args.warmup_tokens,
        "warmup_steps": warmup_steps,
        "warmup_scheduled_tokens": warmup_scheduled_tokens,
        "lr": args.lr,
        "decay_shape": args.decay_shape,
        "lr_decay_start_steps": lr_decay_start,
        "cooldown_beta2": args.cooldown_beta2,
        "batch_ramp": batch_ramp,
        "batch_ramp_lr": args.batch_ramp_lr if batch_ramp else None,
        "batch_ramp_beta2": args.batch_ramp_beta2 if batch_ramp else None,
        "sampled_softmax": args.sampled_softmax,
        "full_softmax_at_decay": args.full_softmax_at_decay,
        "data_mix_patterns": {
            "stable": DecayMixtureLoader.stable_pattern,
            "cooldown": DecayMixtureLoader.cooldown_pattern,
        },
        "decay_data": "l3_mix",
        "decay_required_tokens": required_tokens,
        "dtype": str(dtype),
    }

    print(f"effective tokens/update: {tokens_per_step:,}")
    print(
        f"stable LR: {stage1_steps:,} steps ({stage1_scheduled_tokens:,} predicted tokens; "
        f"requested {stage1_tokens:,})"
    )
    print(f"data mix starts: step {mix_start_steps:,} after {mix_start_scheduled_tokens:,} tokens")
    print(
        f"decay:   {decay_steps:,} steps ({decay_scheduled_tokens:,} predicted tokens; "
        f"requested {decay_tokens:,}; shape {args.decay_shape})"
    )
    if lr_decay_start != stage1_steps:
        print(f"LR cooldown starts EARLY: update {lr_decay_start + 1:,} "
              f"({lr_decay_start * tokens_per_step:,} tokens); data and softmax boundaries unchanged")
    if args.cooldown_beta2:
        print(f"AdamW beta2 {args.beta2} -> {args.cooldown_beta2} from update {lr_decay_start + 1:,} "
              f"(auxiliary AdamW only; Muon unchanged)")
    print(f"total:   {total_steps:,} steps ({total_scheduled_tokens:,} predicted tokens)")
    print(
        f"warmup:  {warmup_steps:,} steps ({warmup_scheduled_tokens:,} predicted tokens; "
        f"requested {args.warmup_tokens:,}) -> peak LR {args.lr:.2e}"
    )
    if batch_ramp:
        start = 0
        for end_step, split in batch_ramp:
            print(f"batch ramp: updates {start + 1:,}-{end_step:,} split x{split} "
                  f"({tokens_per_step // split:,} tokens/optimizer update; LR rule {args.batch_ramp_lr}; "
                  f"AdamW beta2 {ramp_beta2(args.beta2, split, args.batch_ramp_beta2):.4f})")
            start = end_step
    print(f"uniform-prediction NLL baseline: log(V)={math.log(vocab_size):.4f}")
    if sampled_builder is not None:
        transitions = schedule_transitions(
            total_steps, vocab_size,
            full_start_step=stage1_steps if args.full_softmax_at_decay else None,
        )
        summary = ", ".join(
            f"step {start:,}: {'full' if p == 0 else f'P={p:,}'}"
            for start, p in transitions
        )
        print(f"sampled softmax (PR #360 schedule): {summary}")
        print("validation loss remains full-vocabulary cross entropy")
    else:
        print("sampled softmax: off (full vocabulary for every training step)")

    start_step = 0
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])
        # The optimizer was built with the base betas; a checkpoint written inside the cooldown
        # (--cooldown-beta2) or the ramp (--batch-ramp-beta2 halflife) legitimately stores others.
        saved_betas = ckpt["optimizer"].get("param_groups", [{}, {}])[1].get("betas")
        ckpt_step = int(ckpt["step"])
        expected_betas = scheduled_betas(ckpt_step, lr_decay_start, args.beta1, args.beta2,
                                         args.cooldown_beta2, batch_split(ckpt_step, batch_ramp),
                                         args.batch_ramp_beta2)
        if saved_betas is not None and tuple(saved_betas) == expected_betas:
            optimizer.param_groups[1]["betas"] = tuple(saved_betas)
        if ckpt.get("schedule") is not None:
            # Before the optimizer load, so a changed ramp gets this message, not a betas mismatch.
            check_batch_ramp_resume(ckpt["schedule"], schedule)
        optimizer.load_state_dict(ckpt["optimizer"])
        for key in ("weight_decay", "beta1", "beta2", "grad_clip"):
            previous = ckpt.get("args", {}).get(key, getattr(args, key))
            if previous != getattr(args, key):
                raise ValueError(f"Resume optimizer mismatch for {key}: {previous} vs {getattr(args, key)}")
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        ckpt_schedule = ckpt.get("schedule")
        if ckpt_schedule is not None:
            if ckpt_schedule.get("dtype", str(dtype)) != str(dtype):
                raise ValueError("Resume dtype mismatch; keep --dtype unchanged")
            if ckpt_schedule.get("data_fingerprint") not in {None, data_fingerprint}:
                raise ValueError(
                    "Resume data fingerprint mismatch. Use the exact same prepared "
                    "data/tokenizer metadata when resuming or branching."
                )
            if ckpt_schedule.get("sampled_softmax", "off") != args.sampled_softmax:
                raise ValueError("Resume sampled-softmax mode mismatch; keep the loss schedule unchanged")
            if (sampled_builder is not None
                    and ckpt_schedule.get("full_softmax_at_decay", True) != args.full_softmax_at_decay):
                raise ValueError("Resume full-softmax-at-decay mismatch; keep the loss schedule unchanged")
            if (ckpt_schedule.get("data_mix_patterns") != schedule["data_mix_patterns"]
                    and int(ckpt["step"]) + 1 > mix_start_steps):
                raise ValueError("Cannot change the data-mixture schedule after the mix has started")
            for key in (
                "micro_batch",
                "grad_accum",
                "seq_len",
                "tokens_per_step",
                "stage1_steps",
                "decay_steps",
                "mix_start_steps",
                "total_steps",
                "warmup_tokens_requested",
                "warmup_steps",
                "warmup_scheduled_tokens",
            ):
                previous = ckpt_schedule.get(
                    key, ckpt_schedule.get("stage1_steps", -1) if key == "mix_start_steps" else -1
                )
                if int(previous) != int(schedule[key]):
                    raise ValueError(
                        f"Resume schedule mismatch for {key}: checkpoint={ckpt_schedule.get(key)}, "
                        f"current={schedule[key]}. Keep micro-batch, grad-accum, sequence length, "
                        "token budgets, and warmup unchanged when resuming/branching."
                    )
            ckpt_lr = float(ckpt_schedule.get("lr", float("nan")))
            if not math.isclose(ckpt_lr, float(schedule["lr"]), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"Resume peak-LR mismatch: checkpoint={ckpt_lr}, current={schedule['lr']}. "
                    "Keep --lr unchanged when resuming/branching."
                )
            # Checkpoints written before these options existed used the recipe cooldown.
            check_decay_start_resume(int(ckpt_schedule.get("lr_decay_start_steps", stage1_steps)),
                                     lr_decay_start, int(ckpt["step"]) + 1)
            check_cooldown_beta2_resume(ckpt_schedule.get("cooldown_beta2", 0.0), args.cooldown_beta2,
                                        int(ckpt["step"]) + 1, lr_decay_start)
            check_decay_shape_resume(ckpt_schedule.get("decay_shape", "linear"), args.decay_shape,
                                     int(ckpt["step"]) + 1, lr_decay_start)
        start_step = int(ckpt["step"]) + 1
        restore_loader_states(
            ckpt.get("loader_states", {}),
            stage1_loader,
            decay_l3_loader,
            decay_l2_loader,
            val_loader,
            sampled_builder,
        )
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "numpy_rng" in ckpt:
            np.random.set_state(ckpt["numpy_rng"])
        if "python_rng" in ckpt:
            random.setstate(ckpt["python_rng"])
        if device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        if device.type == "mps" and "mps_rng" in ckpt:
            torch.mps.set_rng_state(ckpt["mps_rng"])
        del ckpt
        print(f"resumed from {args.resume} at optimizer step {start_step}")

    model = raw_model
    if args.compile:
        print(f"compiling model with torch.compile(mode={args.compile_mode!r}) ...")
        model = compile_training_model(raw_model, args.compile_mode)
    # False for the recipe (max-autotune-no-cudagraphs): its loop is unchanged.
    cudagraph_steps = uses_cudagraphs(args.compile, args.compile_mode)

    if start_step > total_steps:
        raise ValueError("Checkpoint is already beyond the final update")

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    # Keep loss accumulation on-device; calling .item() per microbatch would
    # force a CUDA synchronization and materially reduce single-GPU throughput.
    recent_loss = torch.zeros((), device=device, dtype=torch.float32)
    recent_steps = 0
    window_tokens = 0
    window_start = time.perf_counter()
    log_metrics(args.out_dir, "start", step=start_step, total_steps=total_steps,
                resume=str(args.resume) if args.resume else None,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                model_config=asdict(cfg), schedule=schedule)
    log_metrics(args.out_dir, "environment", parameters=raw_model.num_parameters(),
                **collect_environment(args, device))

    target_path = args.out_dir / "target.pt"
    target_reached = target_path.exists()
    if args.target_loss is not None:
        print(f"target checkpoint: {target_path} at first scheduled validation CE <= "
              f"{args.target_loss!r}" + (" (already saved; not re-saved)" if target_reached else ""))
    previous_validation = None
    run_peak = {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}

    def update_run_peak():
        for key, value in cuda_memory_gib(device).items():
            run_peak[key] = max(run_peak[key], value)

    phases = PhaseTimer(device)
    phases.sync = args.phase_timing
    profiler = None
    profile_first = profile_last = None
    if profile_window is not None:
        profile_first = start_step + profile_window[0]
        profile_last = profile_first + profile_window[1] - 1
        (args.out_dir / "profile").mkdir(exist_ok=True)

    # Secondary Track C timer starts here, immediately before the first update.
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_start_monotonic = time.monotonic()
    log_metrics(args.out_dir, "train_loop_start", step=start_step,
                setup_seconds=process_elapsed())

    def train_elapsed() -> float:
        return time.monotonic() - train_start_monotonic

    def timed_save(path: Path, step: int, kind: str) -> None:
        # Checkpoint writes count in the Track C timers; log their cost explicitly.
        save_start = time.perf_counter()
        with phases("checkpoint"):
            states = all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader,
                                       val_loader, sampled_builder)
            save_checkpoint(path, raw_model, optimizer, step, states, args, schedule, scaler)
        log_metrics(args.out_dir, "checkpoint_saved", step=step + 1, kind=kind,
                    checkpoint=str(path), save_seconds=time.perf_counter() - save_start,
                    train_elapsed_s=train_elapsed())

    for step in range(start_step, total_steps):
        if profile_first is not None and step == profile_first:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
                torch.cuda.synchronize()
            profiler = torch.profiler.profile(activities=activities, record_shapes=False,
                                              profile_memory=False, with_stack=False)
            profiler.start()
            # Labels yes, extra synchronizations no: keep the real CPU/GPU overlap visible.
            phases.label, phases.sync = True, False
            print(f"profiler: recording updates {profile_first + 1}-{profile_last + 1}")
        lr_stage = "stable" if step < lr_decay_start else "decay"
        if step < mix_start_steps:
            data_stage = "L2"
        elif step < stage1_steps:
            data_stage = "l3_mix_75"
        else:
            data_stage = "l3_mix_50"
        stage = f"{lr_stage}-{data_stage}"
        if step >= mix_start_steps:
            pattern = (DecayMixtureLoader.stable_pattern if step < stage1_steps
                       else DecayMixtureLoader.cooldown_pattern)
            decay_l3_loader.set_pattern(pattern)
        active_loader = stage1_loader if step < mix_start_steps else decay_l3_loader

        lr_factor = wsd_lr(
            step,
            total_steps,
            lr_decay_start,
            1.0,
            warmup_steps,
            args.decay_shape,
        )
        # Batch ramp: the scheduled update is split into `split` optimizer updates (1 = recipe).
        split = batch_split(step, batch_ramp)
        micro_per_update = args.grad_accum // split
        lr_factor *= batch_ramp_lr_scale(split, args.batch_ramp_lr)
        lr = args.lr * lr_factor
        for group in optimizer.param_groups:
            group["lr"] = group.get("initial_lr", args.lr) * lr_factor
            if group.get("kind") == "adamw":
                group["betas"] = scheduled_betas(step, lr_decay_start, args.beta1, args.beta2,
                                                 args.cooldown_beta2, split, args.batch_ramp_beta2)
        diagnostics_step = (step + 1) % args.log_interval == 0 or step == start_step

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        requested_p = (
            pr360_candidate_count(
                step, total_steps, vocab_size,
                full_start_step=stage1_steps if args.full_softmax_at_decay else None,
            )
            if sampled_builder is not None else 0
        )
        actual_candidate_counts = []
        for micro_index in range(args.grad_accum):
            if micro_index % micro_per_update == 0:
                # Diagnostics only on the scheduled update's last optimizer update.
                optimizer.record_diagnostics = diagnostics_step and micro_index + micro_per_update == args.grad_accum
            if cudagraph_steps:
                torch.compiler.cudagraph_mark_step_begin()
            if requested_p:
                with phases("data"):
                    x, y, cpu_targets = active_loader.next_batch(return_cpu_targets=True)
                with phases("candidates_cpu"):
                    candidates_np, target_pos_np, actual_p = sampled_builder.build(
                        requested_p, cpu_targets
                    )
                actual_candidate_counts.append(actual_p)
                if candidates_np is not None:
                    with phases("candidates_h2d"):
                        candidates = torch.from_numpy(candidates_np)
                        target_pos = torch.from_numpy(target_pos_np)
                        if device.type == "cuda":
                            candidates = candidates.pin_memory()
                            target_pos = target_pos.pin_memory()
                        candidates = candidates.to(device, non_blocking=(device.type == "cuda"))
                        target_pos = target_pos.to(device, non_blocking=(device.type == "cuda"))
                    with phases("forward"), autocast_context(device, dtype):
                        loss = model(
                            x, y, sampled_candidates=candidates, sampled_targets=target_pos
                        ) / micro_per_update
                else:
                    with phases("forward"), autocast_context(device, dtype):
                        loss = model(x, y) / micro_per_update
            else:
                with phases("data"):
                    x, y = active_loader.next_batch()
                actual_candidate_counts.append(vocab_size)
                with phases("forward"), autocast_context(device, dtype):
                    loss = model(x, y) / micro_per_update
            with phases("backward"):
                # Logged loss stays the mean over the whole scheduled update.
                loss_accum.add_(loss.detach().float() if split == 1 else loss.detach().float() / split)
                scaler.scale(loss).backward()

            if (micro_index + 1) % micro_per_update:
                continue
            with phases("grad_clip"):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), args.grad_clip, foreach=(device.type == "cuda"),
                    error_if_nonfinite=True,
                )
            with phases("optimizer"):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if profiler is not None and step == profile_last:
            if device.type == "cuda":
                torch.cuda.synchronize()
            profiler.stop()
            trace = args.out_dir / "profile" / f"trace_steps_{profile_first + 1}-{profile_last + 1}.json"
            profiler.export_chrome_trace(str(trace))
            table = None
            for sort_by in ("self_device_time_total", "self_cuda_time_total", "self_cpu_time_total"):
                try:
                    table = profiler.key_averages().table(sort_by=sort_by, row_limit=60)
                    break
                except (KeyError, AttributeError, ValueError):
                    continue
            if table is not None:
                trace.with_suffix(".txt").write_text(table)
            profiler = None
            phases.label, phases.sync = False, args.phase_timing
            phases.pop()  # profiled window is not a clean phase-timing sample
            print(f"profiler: wrote {trace}")
            log_metrics(args.out_dir, "profile", first_step=profile_first + 1,
                        last_step=profile_last + 1, trace=str(trace))

        recent_loss.add_(loss_accum)
        recent_steps += 1
        window_tokens += tokens_per_step

        if (step + 1) % args.log_interval == 0 or step == start_step:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            tok_s = window_tokens / max(elapsed, 1e-9)
            avg_loss = float((recent_loss / max(1, recent_steps)).item())
            mem = ""
            window_memory = cuda_memory_gib(device)
            if device.type == "cuda":
                mem = f" | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
                update_run_peak()
                torch.cuda.reset_peak_memory_stats()
            phase_record = {}
            if args.phase_timing:
                phase_seconds = phases.pop()
                if phase_seconds:
                    phase_record = {"phase_seconds": phase_seconds,
                                    "phase_other_seconds": round(elapsed - sum(phase_seconds.values()), 6)}
            processed = (step + 1) * tokens_per_step
            p_min = min(actual_candidate_counts)
            p_max = max(actual_candidate_counts)
            softmax_status = (
                "full" if p_min >= vocab_size else
                f"P={p_min:,}" if p_min == p_max else f"P={p_min:,}-{p_max:,}"
            )
            print(
                f"step {step+1:6d}/{total_steps} | {stage:18s} | "
                f"tokens {processed/1e6:7.1f}M | loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                f"softmax {softmax_status} | {tok_s:,.0f} tok/s{mem}"
            )
            log_metrics(args.out_dir, "train", step=step + 1, tokens=processed,
                        stage=stage, loss=avg_loss, averaged_steps=recent_steps,
                        lr=lr, grad_norm=float(grad_norm), tokens_per_second=tok_s,
                        batch_split=split, adamw_beta2=optimizer.param_groups[1]["betas"][1],
                        candidate_min=p_min, candidate_max=p_max,
                        train_elapsed_s=train_elapsed(), window_seconds=elapsed,
                        **window_memory, **phase_record,
                        **{"muon_lr": optimizer.param_groups[0]["lr"],
                           **optimizer.diagnostics()})
            recent_loss.zero_()
            recent_steps = 0
            window_tokens = 0
            window_start = time.perf_counter()

        if (args.eval_interval > 0 and (step + 1) % args.eval_interval == 0) or step + 1 == total_steps:
            # Avoid compiling a second train/eval graph and a partial-batch graph.
            eval_start = time.perf_counter()
            with phases("validation"):
                val_loss = evaluate(raw_model, val_loader, args.eval_sequences, device, dtype)
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_seconds = time.perf_counter() - eval_start
            print(f"  validation L2 loss: {val_loss:.4f} | ppl {math.exp(min(val_loss, 20)):.2f}")
            update_run_peak()
            validation_record = dict(step=step + 1, tokens=(step + 1) * tokens_per_step,
                                     loss=val_loss)
            log_metrics(args.out_dir, "validation", **validation_record,
                        perplexity=math.exp(min(val_loss, 20)),
                        sequences=args.eval_sequences, full_vocabulary=True,
                        eval_seconds=eval_seconds, train_elapsed_s=train_elapsed())
            if should_save_target(val_loss, args.target_loss, target_reached):
                save_start = time.perf_counter()
                with phases("checkpoint"):
                    save_checkpoint(
                        target_path, raw_model, optimizer, step,
                        all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader,
                                          val_loader, sampled_builder),
                        args, schedule, scaler,
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                target_reached = True
                # Both timers stop here: qualifying validation done and target.pt on disk.
                print(f"  TARGET REACHED: CE {val_loss:.6f} <= {args.target_loss!r}; saved {target_path} "
                      f"| process {process_elapsed():.1f}s | train loop {train_elapsed():.1f}s")
                log_metrics(args.out_dir, "target_reached", **validation_record,
                            target_loss=args.target_loss, checkpoint=str(target_path),
                            preceding_validation=previous_validation,
                            target_save_seconds=time.perf_counter() - save_start,
                            train_elapsed_s=train_elapsed(), **run_peak)
                if args.stop_at_target:
                    log_metrics(args.out_dir, "stopped_at_target", step=step + 1,
                                tokens=(step + 1) * tokens_per_step)
                    print("stopping at target (--stop-at-target); final checkpoint not written")
                    return
            previous_validation = validation_record

        if step + 1 == mix_start_steps and mix_start_steps < stage1_steps:
            branch_path = args.out_dir / "mix_start.pt"
            timed_save(branch_path, step, "mix_start")
            print(f"saved data-mixture branch checkpoint: {branch_path}")

        # Save the learning-rate cooldown point once.
        if step + 1 == stage1_steps:
            branch_path = args.out_dir / "stage1_end.pt"
            timed_save(branch_path, step, "stage1_end")
            print(f"saved common stage-1 branch checkpoint: {branch_path}")

        if args.save_interval > 0 and (step + 1) % args.save_interval == 0:
            timed_save(args.out_dir / "latest.pt", step, "latest")

        if args.stop_after_steps and step + 1 - start_step >= args.stop_after_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            update_run_peak()
            log_metrics(args.out_dir, "stopped_early", step=step + 1,
                        tokens=(step + 1) * tokens_per_step,
                        updates_this_process=step + 1 - start_step,
                        train_elapsed_s=train_elapsed(), **run_peak)
            print(f"pilot stop after {args.stop_after_steps} updates (--stop-after-steps); "
                  "no final checkpoint written")
            return

    final_path = args.out_dir / "final_l3_mix.pt"
    timed_save(final_path, total_steps - 1, "final")
    print(f"saved {final_path}")
    update_run_peak()
    log_metrics(args.out_dir, "complete", step=total_steps,
                tokens=total_steps * tokens_per_step, checkpoint=str(final_path),
                train_elapsed_s=train_elapsed(), **run_peak)


if __name__ == "__main__":
    main()
