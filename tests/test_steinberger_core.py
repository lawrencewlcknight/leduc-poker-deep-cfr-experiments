"""Unittest checks for the literal Steinberger Leduc learner components.

Set STEINBERGER_POKERRL_ROOT to a checkout of EricSteinberger/PokerRL to run
the direct native-network output, initialization, and gradient parity check.
STEINBERGER_POKERRL_SOURCE remains supported as an alias.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

import deep_cfr_poker.steinberger_core as core

POKERRL_ROOT = os.environ.get("STEINBERGER_POKERRL_ROOT") or os.environ.get("STEINBERGER_POKERRL_SOURCE")


class NetworkTests(unittest.TestCase):
    def test_legal_centering_preserves_scalar_value(self):
        net = core.SteinbergerValueNet()
        with torch.no_grad():
            net._adv.weight.zero_()
            net._adv.bias.copy_(torch.tensor([1.0, 3.0, 100.0]))
            net._v.weight.zero_()
            net._v.bias.fill_(2.0)
        output = net(torch.randn(1, 64), torch.tensor([[1.0, 1.0, 0.0]]))
        torch.testing.assert_close(output, torch.tensor([[1.0, 3.0, 0.0]]))

    def test_hidden_normalization_is_sample_std_without_affine(self):
        net = core.SteinbergerValueNet()
        hidden = net._mpm(torch.randn(5, 64))
        torch.testing.assert_close(hidden.mean(-1), torch.zeros(5), atol=1e-7, rtol=0)
        torch.testing.assert_close(hidden.std(-1, correction=1), torch.ones(5))
        self.assertEqual(set(net._mpm.state_dict()), {
            "final_fc_1.weight", "final_fc_1.bias", "final_fc_2.weight", "final_fc_2.bias"
        })

    def test_regret_matching_and_raw_legal_argmax(self):
        predictions = torch.tensor([
            [2.0, 6.0, 100.0], [-4.0, -2.0, 900.0],
            [0.0, 0.0, -1.0], [0.0, -8.0, -7.0],
        ])
        masks = torch.tensor([[1., 1., 0.], [1., 1., 0.], [1., 1., 1.], [0., 1., 1.]])
        expected = torch.tensor([[.25, .75, 0.], [0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
        torch.testing.assert_close(core.regret_matching(predictions, masks), expected)
        torch.testing.assert_close(core.regret_matching(predictions[1], masks[1]), expected[1])

    @unittest.skipUnless(POKERRL_ROOT, "Native PokerRL checkout not specified")
    def test_native_author_initialization_output_and_backprop(self):
        source = Path(POKERRL_ROOT) / "PokerRL/rl/neural"

        def load(name):
            spec = importlib.util.spec_from_file_location("native_" + name, source / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        native_body = load("MainPokerModuleFLAT")
        native_head = load("DuelingQNet")
        private = np.zeros((6, 5), dtype=np.float32)
        private[np.arange(6), np.arange(6) // 2] = 1.0
        env = SimpleNamespace(
            N_SEATS=2, N_ACTIONS=3, complete_obs_size=64, pub_obs_size=59,
            priv_obs_size=5, obs_board_idxs=list(range(22, 27)), obs_size_board=5,
            lut_holder=SimpleNamespace(LUT_RANGE_IDX_TO_PRIVATE_OBS=private),
        )
        args = native_head.DuelingQArgs(
            n_units_final=64,
            mpm_args=native_body.MPMArgsFLAT(use_pre_layers=False, other_units=64, normalize=True),
        )
        torch.manual_seed(917)
        native = native_head.DuelingQNet(env_bldr=env, q_args=args, device="cpu")
        torch.manual_seed(917)
        port = core.SteinbergerValueNet()
        self.assertEqual(set(native.state_dict()), set(port.state_dict()))
        for name, tensor in native.state_dict().items():
            torch.testing.assert_close(tensor, port.state_dict()[name], rtol=0, atol=0)
        ranges = torch.tensor([0, 3, 4, 5])
        public = torch.randn(4, 59)
        features = torch.cat((torch.from_numpy(private)[ranges], public), dim=1)
        masks = torch.tensor([[1., 1., 1.], [0., 1., 1.], [1., 1., 0.], [1., 1., 1.]])
        expected = native(pub_obses=public, range_idxs=ranges, legal_action_masks=masks)
        actual = port(features, masks)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        targets = torch.randn(4, 3) * masks
        weights = torch.tensor([0.1, 0.2, 0.7, 1.0])
        native_loss = torch.mean(weights[:, None].expand_as(targets) * (expected - targets) ** 2)
        port_loss = core.weighted_regret_loss(actual, targets, weights)
        torch.testing.assert_close(port_loss, native_loss, rtol=0, atol=0)
        native_loss.backward()
        port_loss.backward()
        for (name, old), (new_name, new) in zip(native.named_parameters(), port.named_parameters()):
            self.assertEqual(name, new_name)
            torch.testing.assert_close(new.grad, old.grad, rtol=0, atol=0)


class ReplayTests(unittest.TestCase):
    def test_historical_acceptance_and_last_accepted_weight(self):
        rng = SimpleNamespace(random=mock.Mock(side_effect=[0.99, 0.7]), randint=mock.Mock(return_value=0))
        replay = core.SteinbergerAdvantageReplay(capacity=2, rng=rng)
        replay.add(4, [1, 2, 0], 1)
        replay.add(5, [3, 4, 0], 2)
        # Source accepts first overflow with probability 2/2 (not correct reservoir 2/3).
        self.assertTrue(replay.add(6, [5, 6, 0], 3))
        # Next probability is 2/3; a rejected iteration must not update the denominator.
        self.assertFalse(replay.add(7, [7, 8, 0], 4))
        self.assertEqual(replay.n_entries_seen, 4)
        self.assertEqual(replay.last_accepted_iteration, 3)
        self.assertEqual(replay.infoset_ids.tolist(), [6, 5])
        generator = torch.Generator().manual_seed(73)
        indices = torch.randint(0, 2, (20,), generator=torch.Generator().manual_seed(73))
        batch = replay.sample(20, generator=generator)
        torch.testing.assert_close(batch.infoset_ids, replay.infoset_ids[indices])
        torch.testing.assert_close(batch.loss_weights, replay.iterations[indices] / 3)
        self.assertEqual(len(batch.infoset_ids.unique()), 2)  # with-replacement sample exceeds capacity

    def test_state_round_trip_preserves_used_records_and_denominator(self):
        replay = core.SteinbergerAdvantageReplay(capacity=5)
        replay.add(1, [1.0, -2.0, 0.0], 2)
        replay.add(1, [2.0, -3.0, 0.0], 7)
        restored = core.SteinbergerAdvantageReplay(capacity=5)
        restored.load_state_dict(replay.state_dict())
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored.last_accepted_iteration, 7)
        self.assertEqual(restored.n_entries_seen, 2)
        torch.testing.assert_close(restored.targets[:2], replay.targets[:2])
        torch.testing.assert_close(restored.iterations[:2], replay.iterations[:2])

    def test_empty_replay_checkpoint_round_trip(self):
        replay = core.SteinbergerAdvantageReplay(capacity=5)
        restored = core.SteinbergerAdvantageReplay(capacity=5)
        restored.load_state_dict(replay.state_dict())
        self.assertEqual(len(restored), 0)
        self.assertEqual(restored.n_entries_seen, 0)
        self.assertIsNone(restored.last_accepted_iteration)

    def test_malformed_checkpoints_rejected_before_mutation(self):
        replay = core.SteinbergerAdvantageReplay(capacity=5)
        replay.add(1, [1.0, -2.0, 0.0], 2)
        replay.add(2, [2.0, -3.0, 0.0], 7)
        original = replay.state_dict()
        mutations = {
            "negative_size": ("size", -1),
            "size_above_capacity": ("size", 6),
            "fractional_size": ("size", 2.5),
            "seen_before_size": ("n_entries_seen", 1),
            "unfilled_reservoir_with_rejections": ("n_entries_seen", 3),
            "negative_seen": ("n_entries_seen", -1),
            "missing_denominator": ("last_accepted_iteration", None),
            "zero_denominator": ("last_accepted_iteration", 0),
            "fractional_denominator": ("last_accepted_iteration", 7.5),
            "old_denominator": ("last_accepted_iteration", 2),
            "unaccepted_denominator": ("last_accepted_iteration", 8),
            "target_shape": ("targets", torch.zeros(2, 2)),
            "target_dtype": ("targets", torch.zeros(2, 3, dtype=torch.float64)),
            "nonfinite_target": ("targets", torch.full((2, 3), float("nan"))),
            "negative_id": ("infoset_ids", torch.tensor([-1, 2])),
            "fractional_id": ("infoset_ids", torch.tensor([1., 2.])),
            "fractional_iteration": ("iterations", torch.tensor([1.5, 7.])),
            "negative_iteration": ("iterations", torch.tensor([-1., 7.])),
            "nonfinite_iteration": ("iterations", torch.tensor([float("inf"), 7.])),
        }
        for name, (field, value) in mutations.items():
            with self.subTest(name=name):
                malformed = copy.deepcopy(original)
                malformed[field] = value
                with self.assertRaises(ValueError):
                    replay.load_state_dict(malformed)
                after = replay.state_dict()
                for key in original:
                    if isinstance(original[key], torch.Tensor):
                        torch.testing.assert_close(after[key], original[key], rtol=0, atol=0)
                    else:
                        self.assertEqual(after[key], original[key])

    def test_loss_is_all_three_action_mean_without_weight_renormalization(self):
        predictions = torch.tensor([[1., 2., 0.], [3., 4., 0.]], requires_grad=True)
        weights = torch.tensor([0.25, 1.])
        loss = core.weighted_regret_loss(predictions, torch.zeros_like(predictions), weights)
        self.assertAlmostEqual(loss.item(), (0.25 * 5 + 25) / 6)
        loss.backward()
        torch.testing.assert_close(predictions.grad, 2 * weights[:, None] * predictions.detach() / 6)


class OptimizerTests(unittest.TestCase):
    def test_nonfinite_loss_stops_before_updating_weights(self):
        net = core.SteinbergerValueNet()
        before = copy.deepcopy(net.state_dict())
        replay = core.SteinbergerAdvantageReplay(capacity=1)
        replay.add(0, [float("nan"), 0., 0.], 1)
        with self.assertRaisesRegex(FloatingPointError, "loss"):
            core.train_advantage(net, replay, torch.randn(1, 64), torch.ones(1, 3),
                                 n_batches=1, batch_size=1)
        for name, value in net.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_nonfinite_gradient_stops_before_updating_weights(self):
        for clip in (10.0, None):
            with self.subTest(clip=clip):
                net = core.SteinbergerValueNet()
                before = copy.deepcopy(net.state_dict())
                next(net.parameters()).register_hook(lambda grad: torch.full_like(grad, float("nan")))
                replay = core.SteinbergerAdvantageReplay(capacity=1)
                replay.add(0, [1., 2., 3.], 1)
                with self.assertRaises((RuntimeError, FloatingPointError)):
                    core.train_advantage(net, replay, torch.randn(1, 64), torch.ones(1, 3),
                                         n_batches=1, batch_size=1, grad_norm_clip=clip)
                for name, value in net.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_historical_adam_epsilon_equation_multiple_steps(self):
        parameter = torch.nn.Parameter(torch.tensor([0.5, -0.75], dtype=torch.float64))
        optimizer = core.HistoricalAdam([parameter])
        expected = parameter.detach().numpy().copy()
        first = np.zeros(2)
        second = np.zeros(2)
        for step, grad in enumerate(([1e-10, -2e-10], [0.3, -0.1], [-0.1, 0.2]), start=1):
            gradient = np.array(grad)
            first = 0.9 * first + 0.1 * gradient
            second = 0.999 * second + 0.001 * gradient ** 2
            expected -= 0.001 * math.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step) * first / (np.sqrt(second) + 1e-8)
            parameter.grad = torch.tensor(grad, dtype=torch.float64)
            optimizer.step()
            np.testing.assert_allclose(parameter.detach().numpy(), expected, atol=1e-15, rtol=0)
        self.assertEqual(optimizer.state[parameter]["step"], 3)

    def test_small_gradient_exposes_difference_from_modern_adam(self):
        historical = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        modern = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        historical.grad = torch.tensor([1e-10], dtype=torch.float64)
        modern.grad = historical.grad.clone()
        core.HistoricalAdam([historical]).step()
        torch.optim.Adam([modern], lr=.001).step()
        self.assertGreater(abs(modern.item()), 20 * abs(historical.item()))

    def test_fit_resets_optimizer_preserves_weights_and_clips(self):
        torch.manual_seed(18)
        net = core.SteinbergerValueNet()
        replay = core.SteinbergerAdvantageReplay(capacity=2)
        replay.add(0, [10000., -20000., 0.], 1)
        replay.add(1, [5000., -15000., 0.], 2)
        features = torch.randn(2, 64)
        masks = torch.tensor([[1., 1., 0.], [1., 1., 0.]])
        optimizers = []
        optimizer_cls = core.HistoricalAdam

        def construct(*args, **kwargs):
            optimizer = optimizer_cls(*args, **kwargs)
            optimizers.append(optimizer)
            return optimizer

        with mock.patch.object(core, "HistoricalAdam", side_effect=construct):
            with mock.patch.object(core.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
                first = core.train_advantage(net, replay, features, masks, n_batches=2, batch_size=2)
                weights_after_first = copy.deepcopy(net.state_dict())
                second = core.train_advantage(net, replay, features, masks, n_batches=2, batch_size=2)
                self.assertEqual(clip.call_count, 4)
                self.assertEqual(clip.call_args.kwargs["max_norm"], 10.0)
        self.assertEqual(first.updates, 2)
        self.assertEqual(second.updates, 2)
        self.assertEqual(len(optimizers), 2)
        self.assertTrue(all(state["step"] == 2 for opt in optimizers for state in opt.state.values()))
        self.assertFalse(all(torch.equal(tensor, net.state_dict()[name]) for name, tensor in weights_after_first.items()))
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()]))
        self.assertLessEqual(norm.item(), 10.00001)
        json.dumps(second._asdict())

    def test_too_small_replay_skips_fitting(self):
        net = core.SteinbergerValueNet()
        before = copy.deepcopy(net.state_dict())
        replay = core.SteinbergerAdvantageReplay(capacity=2)
        replay.add(0, [1., -2., 0.], 1)
        stats = core.train_advantage(net, replay, torch.randn(1, 64), torch.ones(1, 3), n_batches=3, batch_size=2)
        self.assertEqual(stats.updates, 0)
        self.assertIsNone(stats.last_loss)
        for name, tensor in net.state_dict().items():
            torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
