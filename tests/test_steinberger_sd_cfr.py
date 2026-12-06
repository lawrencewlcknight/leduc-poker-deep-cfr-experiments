"""Scientific integration checks for the independent Steinberger reference."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from open_spiel.python.algorithms import expected_game_score, exploitability

from deep_cfr_poker.steinberger_sd_cfr import (
    DEFAULT_CONFIG, REWARD_SCALE, SteinbergerSDCFRSolver, SteinbergerSampledPolicy,
    capture_rng,
)

SMALL = dict(num_traversals=12, advantage_train_steps=2, batch_size=8,
             memory_capacity=80, torch_num_threads=1)


class IntegrationTests(unittest.TestCase):
    def solver(self, seed=1234):
        return SteinbergerSDCFRSolver(SMALL, seed=seed)

    def assert_networks_equal(self, first, second):
        for a, b in zip(first, second):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_default_recipe(self):
        self.assertEqual(DEFAULT_CONFIG, dict(network_width=64, num_traversals=1500,
            advantage_train_steps=750, batch_size=2048, memory_capacity=1_000_000,
            learning_rate=.001, grad_clip_norm=10., torch_num_threads=1))
        with self.assertRaises(ValueError):
            SteinbergerSDCFRSolver({'network_width': 32})

    def test_author_target_scale_and_postorder(self):
        solver = self.solver()
        class Terminal:
            def __init__(self, value): self.value = value
            def is_terminal(self): return True
            def returns(self): return [self.value, -self.value]
        class Decision:
            def is_terminal(self): return False
            def is_chance_node(self): return False
            def current_player(self): return 0
            def legal_actions(self): return [1, 2]
            def child(self, action): return Terminal({1: 2.6, 2: 7.8}[action])
        info_id = next(i for i, m in enumerate(solver.table.legal_masks) if list(m) == [0, 1, 1])
        probabilities = np.asarray([0., .25, .75], dtype=np.float32)
        with patch.object(type(solver.table), 'index', return_value=info_id), \
             patch.object(solver, '_strategy', return_value=probabilities), \
             patch.object(solver.advantage_buffers[0], 'add') as add:
            result = solver._traverse(Decision(), 0, 7)
        self.assertAlmostEqual(result, 2.5)
        np.testing.assert_allclose(add.call_args.args[1], [0., -.75, .25], atol=1e-7)
        self.assertEqual(add.call_args.args[2], 7)
        self.assertEqual(solver.nodes_touched, 3)
        self.assertEqual(REWARD_SCALE, 2.6)

    def test_alternating_updates_and_archive(self):
        solver = self.solver()
        seen = []
        original = solver._traverse
        def wrapped(state, player, iteration):
            if not state.history():
                seen.append((player, len(solver.history[0]), len(solver.history[1])))
            return original(state, player, iteration)
        with patch.object(solver, '_traverse', side_effect=wrapped):
            row = solver.train_iteration()
        self.assertEqual(seen[:12], [(0, 0, 0)] * 12)
        self.assertEqual(seen[12:], [(1, 1, 0)] * 12)
        self.assertEqual(row['alternating_player_updates'], 2)
        self.assertEqual(row['advantage_gradient_steps'], 4)
        self.assertEqual(row['traversals_completed'], 24)
        self.assertEqual([h[0]['iteration'] for h in solver.history], [1, 1])
        self.assertEqual(solver.nodes_touched, solver.decision_nodes_touched +
                         solver.chance_nodes_touched + solver.terminal_nodes_touched)

    def test_restart_and_evaluation_leave_trajectory_identical(self):
        solver = self.solver()
        solver.train_iteration()
        payload = copy.deepcopy(solver.state_dict())
        solver.train_iteration()
        expected = copy.deepcopy(solver.state_dict())
        restarted = self.solver()
        restarted.load_state_dict(payload)
        before = capture_rng()
        candidate = restarted.exact_average_policy()
        self.assertTrue(np.isfinite(exploitability.exploitability(restarted.game, candidate)))
        after = capture_rng()
        self.assertTrue(torch.equal(before['torch'], after['torch']))
        np.testing.assert_array_equal(before['numpy'][1], after['numpy'][1])
        self.assertEqual(before['numpy'][2:], after['numpy'][2:])
        restarted.train_iteration()
        actual = restarted.state_dict()
        self.assertEqual(expected['nodes_touched'], actual['nodes_touched'])
        self.assert_networks_equal(expected['networks'], actual['networks'])
        for a, b in zip(expected['buffers'], actual['buffers']):
            self.assertEqual(set(a), set(b))
            for key in a:
                if isinstance(a[key], np.ndarray):
                    np.testing.assert_array_equal(a[key], b[key])
                elif isinstance(a[key], torch.Tensor):
                    self.assertTrue(torch.equal(a[key], b[key]))
                else:
                    self.assertEqual(a[key], b[key])
        self.assertEqual([h['iteration'] for h in actual['history'][0]], [1, 2])

    def test_exact_mixture_matches_explicit_historical_pair_values(self):
        solver = self.solver()
        for _ in range(3): solver.train_iteration()
        archive = solver.archive_state_dict()
        candidates = []
        for i in range(3):
            one = dict(archive, history=[[archive['history'][p][i]] for p in range(2)])
            candidates.append(SteinbergerSampledPolicy(one, seed=3))
        weights = np.arange(1, 4, dtype=np.float64) / 6.
        explicit = sum(weights[i] * weights[j] * expected_game_score.policy_value(
            solver.game.new_initial_state(), [candidates[i], candidates[j]])[0]
            for i in range(3) for j in range(3))
        averaged = solver.exact_average_policy()
        value = expected_game_score.policy_value(solver.game.new_initial_state(), [averaged] * 2)[0]
        self.assertAlmostEqual(explicit, value, places=6)
        playable = SteinbergerSampledPolicy(archive, seed=7)
        selected = dict(playable.selected_iterations)
        state = solver.game.new_initial_state().child(0).child(2)
        for _ in range(3): playable.action_probabilities(state)
        self.assertEqual(selected, playable.selected_iterations)
        self.assertEqual(len(playable.table.key_to_index), 936)

    def test_bad_archive_weights_rejected_on_resume(self):
        solver = self.solver()
        solver.train_iteration()
        state = copy.deepcopy(solver.state_dict())
        state['history'][0][0]['iteration'] = 0
        with self.assertRaises(ValueError): solver.load_state_dict(state)
        solver._inside_iteration = True
        with self.assertRaises(RuntimeError): solver.state_dict()

    def test_invalid_checkpoint_structure_and_nonfinite_predictions(self):
        solver = self.solver()
        valid = copy.deepcopy(solver.state_dict())
        for key, value in [('networks', valid['networks'][:1]),
                           ('buffers', []), ('nodes_touched', -1),
                           ('nodes_touched', 1), ('completed_iterations', .5),
                           ('traversals_completed', 1)]:
            invalid = dict(valid, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                solver.load_state_dict(invalid)
        with torch.no_grad():
            next(solver.networks[0].parameters()).fill_(float('nan'))
        with self.assertRaises(FloatingPointError):
            solver._network_probabilities(solver.networks[0])


if __name__ == '__main__':
    unittest.main()
