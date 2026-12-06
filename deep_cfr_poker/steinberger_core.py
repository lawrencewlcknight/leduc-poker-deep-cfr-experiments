"""Neural fitting components for Steinberger's released Leduc experiment.

Architecture, loss, and replay adapted from Eric Steinberger's Deep-CFR (2e664eb)
and PokerRL (e02ea66), MIT licensed: https://github.com/EricSteinberger/Deep-CFR
and https://github.com/EricSteinberger/PokerRL. HistoricalAdam re-expresses the
equations used by https://github.com/pytorch/pytorch/blob/v0.4.1/torch/optim/adam.py.
The release's reservoir denominator and Adam epsilon placement are intentional.

Copyright (c) 2019 Eric Steinberger
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

import math
from numbers import Integral
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer


class _FlatBody(nn.Module):
    def __init__(self, input_size: int, width: int):
        super().__init__()
        self.final_fc_1 = nn.Linear(input_size, width)
        self.final_fc_2 = nn.Linear(width, width)

    def forward(self, features: Tensor) -> Tensor:
        first = torch.relu(self.final_fc_1(features))
        final = torch.relu(self.final_fc_2(first) + first)
        final = final - final.mean(dim=-1).unsqueeze(-1)
        # Sample std, no epsilon and no affine parameters: not nn.LayerNorm.
        return final / final.std(dim=-1, correction=1).unsqueeze(-1)


class SteinbergerValueNet(nn.Module):
    """Shallow Leduc network accepting concatenated private/public features.

    Parameter names match PokerRL DuelingQNet for loading native state dictionaries.
    Only the internal advantage branch is centered; the scalar value head makes
    the final regret vector's arithmetic mean unconstrained.
    """

    def __init__(self, input_size: int = 64, n_actions: int = 3, width: int = 64):
        super().__init__()
        self._mpm = _FlatBody(input_size, width)
        self._adv_layer = nn.Linear(width, width)
        self._state_v_layer = nn.Linear(width, width)
        self._adv = nn.Linear(width, n_actions)
        self._v = nn.Linear(width, 1)

    def forward(self, features: Tensor, legal_action_masks: Tensor) -> Tensor:
        shared = self._mpm(features)
        advantage = self._adv(torch.relu(self._adv_layer(shared)))
        advantage = advantage * legal_action_masks
        mean = (advantage.sum(dim=-1) / legal_action_masks.sum(dim=-1)).unsqueeze(-1)
        advantage = (advantage - mean) * legal_action_masks
        value = self._v(torch.relu(self._state_v_layer(shared)))
        return (value + advantage) * legal_action_masks


def regret_matching(predictions: Tensor, legal_action_masks: Tensor) -> Tensor:
    """Positive-regret matching; nonpositive rows choose the best raw legal value."""
    positive = torch.relu(predictions * legal_action_masks)
    total = positive.sum(dim=-1, keepdim=True)
    best = torch.where(
        legal_action_masks.bool(), predictions, torch.full_like(predictions, -10e20)
    ).argmax(dim=-1, keepdim=True)
    fallback = torch.zeros_like(predictions).scatter_(-1, best, 1.0)
    return torch.where(total > 0, positive / total, fallback)


class HistoricalAdam(Optimizer):
    """Adam with PyTorch 0.4.1's uncorrected-moment epsilon placement.

    Defaults match the author's torch.optim.Adam(parameters, lr=0.001) call.
    Construct a fresh instance each fitting phase, also when warm-starting weights.
    """

    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999), eps=1e-8):
        if lr < 0 or eps < 0 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("Invalid Adam learning rate, epsilon, or betas")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("HistoricalAdam does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"] += 1
                first, second = state["exp_avg"], state["exp_avg_sq"]
                first.mul_(beta1).add_(gradient, alpha=1 - beta1)
                second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                denominator = second.sqrt().add_(group["eps"])
                step_size = (
                    group["lr"] * math.sqrt(1 - beta2 ** state["step"])
                    / (1 - beta1 ** state["step"])
                )
                parameter.addcdiv_(first, denominator, value=-step_size)
        return loss


class ReplayBatch(NamedTuple):
    infoset_ids: Tensor
    targets: Tensor
    loss_weights: Tensor


class SteinbergerAdvantageReplay:
    """Compact CPU replay preserving author sampling and weighting.

    Features/masks live in an immutable infoset table. Duplicate infoset IDs remain
    distinct replay rows. Targets must already be masked; no target transformation
    or per-infoset averaging occurs. Global NumPy/Torch RNGs are used by default.
    """

    def __init__(self, capacity: int = 1_000_000, rng=None):
        if int(capacity) != capacity or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self.capacity = int(capacity)
        self.rng = np.random if rng is None else rng
        self.infoset_ids = torch.empty(self.capacity, dtype=torch.long)
        self.targets = torch.empty((self.capacity, 3), dtype=torch.float32)
        self.iterations = torch.empty(self.capacity, dtype=torch.float32)
        self.size = 0
        self.n_entries_seen = 0
        self.last_accepted_iteration = None

    def __len__(self) -> int:
        return self.size

    def add(self, infoset_id: int, target, iteration: int) -> bool:
        if iteration < 1:
            raise ValueError("Replay iteration labels are one-based")
        target = torch.as_tensor(target, dtype=torch.float32, device="cpu")
        if target.shape != (3,):
            raise ValueError("A Leduc regret target must have three action entries")
        index = None
        if self.size < self.capacity:
            index = self.size
            self.size += 1
        elif self.rng.random() < self.capacity / float(self.n_entries_seen):
            # Historical denominator excludes this arrival: deliberately not n + 1.
            draw_index = getattr(self.rng, "integers", None)
            index = (
                draw_index(self.capacity) if draw_index is not None
                else self.rng.randint(self.capacity)
            )
        if index is not None:
            self.infoset_ids[index] = infoset_id
            self.targets[index].copy_(target)
            self.iterations[index] = float(iteration)
            self.last_accepted_iteration = iteration
        self.n_entries_seen += 1
        return index is not None

    def sample(self, batch_size: int, device="cpu", generator=None) -> ReplayBatch:
        if self.size == 0:
            raise ValueError("Cannot sample an empty replay")
        indices = torch.randint(0, self.size, (batch_size,), generator=generator)
        return ReplayBatch(
            self.infoset_ids[indices].to(device),
            self.targets[indices].to(device),
            self.iterations[indices].to(device) / self.last_accepted_iteration,
        )

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "size": self.size,
            "n_entries_seen": self.n_entries_seen,
            "last_accepted_iteration": self.last_accepted_iteration,
            "infoset_ids": self.infoset_ids[: self.size].clone(),
            "targets": self.targets[: self.size].clone(),
            "iterations": self.iterations[: self.size].clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        required = {"capacity", "size", "n_entries_seen", "last_accepted_iteration",
                    "infoset_ids", "targets", "iterations"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("Replay checkpoint is missing required fields")
        for name in ("capacity", "size", "n_entries_seen"):
            if isinstance(state[name], bool) or not isinstance(state[name], Integral):
                raise ValueError(f"Replay {name} must be an integer")
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity differs from saved state")
        size, seen = int(state["size"]), int(state["n_entries_seen"])
        if seen < 0 or size != min(seen, self.capacity):
            raise ValueError("Replay size and arrival counter are inconsistent")
        for name, shape, dtype in (
            ("infoset_ids", (size,), torch.long),
            ("targets", (size, 3), torch.float32),
            ("iterations", (size,), torch.float32),
        ):
            value = state[name]
            if not isinstance(value, Tensor) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Replay {name} has an invalid shape or dtype")
            if not torch.isfinite(value).all():
                raise ValueError(f"Replay {name} contains non-finite values")
        if (state["infoset_ids"] < 0).any():
            raise ValueError("Replay infoset IDs must be nonnegative")
        last = state["last_accepted_iteration"]
        if size == 0:
            if last is not None:
                raise ValueError("Empty replay must have no last accepted iteration")
        else:
            if isinstance(last, bool) or not isinstance(last, Integral) or last < 1:
                raise ValueError("Last accepted replay iteration must be a positive integer")
            iterations = state["iterations"]
            if (iterations < 1).any() or (iterations != iterations.round()).any():
                raise ValueError("Replay iteration labels must be positive integers")
            # Iteration labels arrive monotonically during training. The latest
            # accepted arrival is stored even if later arrivals are rejected.
            if iterations.max().item() != torch.tensor(last, dtype=torch.float32).item():
                raise ValueError("Last accepted iteration disagrees with stored replay labels")
        # Validate everything before mutating the live replay.
        self.infoset_ids[:size].copy_(state["infoset_ids"])
        self.targets[:size].copy_(state["targets"])
        self.iterations[:size].copy_(state["iterations"])
        self.size, self.n_entries_seen = size, seen
        self.last_accepted_iteration = None if last is None else int(last)


def weighted_regret_loss(predictions: Tensor, targets: Tensor, loss_weights: Tensor) -> Tensor:
    """Mean over all batch/action entries, without renormalizing sample weights."""
    return torch.mean(loss_weights.unsqueeze(-1).expand_as(targets) * (predictions - targets) ** 2)


class TrainingStats(NamedTuple):
    updates: int
    losses: tuple
    last_loss: float | None
    mean_loss: float | None
    fit_seconds: float


def train_advantage(
    net: SteinbergerValueNet,
    replay: SteinbergerAdvantageReplay,
    feature_table,
    legal_mask_table,
    *,
    n_batches: int = 750,
    batch_size: int = 2048,
    lr: float = 0.001,
    grad_norm_clip: float = 10.0,
    device=None,
    generator=None,
) -> TrainingStats:
    """Preserve network weights, reset Adam, and fit raw reservoir targets.

    The author's inactive LR scheduler is omitted: patience 999,999,999 versus
    750 updates. Optimizer state need not be checkpointed at iteration boundaries.
    """
    if n_batches < 0 or batch_size < 1:
        raise ValueError("Training requires nonnegative batches and a positive batch size")
    started = time.perf_counter()
    if device is None:
        device = next(net.parameters()).device
    net.to(device)
    optimizer = HistoricalAdam(net.parameters(), lr=lr)
    if replay.size < batch_size:
        return TrainingStats(0, (), None, None, time.perf_counter() - started)
    features = torch.as_tensor(feature_table, dtype=torch.float32, device=device)
    masks = torch.as_tensor(legal_mask_table, dtype=torch.float32, device=device)
    net.train()
    losses = []
    for _ in range(n_batches):
        batch = replay.sample(batch_size, device=device, generator=generator)
        optimizer.zero_grad()
        prediction = net(features[batch.infoset_ids], masks[batch.infoset_ids])
        loss = weighted_regret_loss(prediction, batch.targets, batch.loss_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Steinberger advantage loss")
        loss.backward()
        if grad_norm_clip is not None:
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_norm_clip,
                                     error_if_nonfinite=True)
        elif any(p.grad is not None and not torch.isfinite(p.grad).all()
                 for p in net.parameters()):
            raise FloatingPointError("Non-finite Steinberger advantage gradient")
        optimizer.step()
        losses.append(loss.item())
    return TrainingStats(
        len(losses), tuple(losses), losses[-1] if losses else None,
        sum(losses) / len(losses) if losses else None, time.perf_counter() - started,
    )
