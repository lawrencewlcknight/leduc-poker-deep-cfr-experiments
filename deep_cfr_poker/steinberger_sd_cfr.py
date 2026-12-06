"""Steinberger's released SD-CFR learner adapted to OpenSpiel Standard Leduc.

Traversal/strategy conventions adapted from Eric Steinberger's Deep-CFR,
commit 2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5 (2019, MIT).
See THIRD_PARTY_NOTICES.md and the experiment README for attribution and the
explicit differences between a game-engine port and a bitwise reproduction.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import pyspiel
import torch
from open_spiel.python import policy as osp_policy

from .sd_cfr import build_information_set_catalog, TabularSDCFRPolicy
from .steinberger_core import (SteinbergerValueNet, SteinbergerAdvantageReplay,
                               regret_matching, train_advantage)
from .steinberger_leduc import build_leduc_info_table

DEFAULT_CONFIG = dict(network_width=64, num_traversals=1500,
    advantage_train_steps=750, batch_size=2048, memory_capacity=1_000_000,
    learning_rate=0.001, grad_clip_norm=10.0, torch_num_threads=1)
REWARD_SCALE = 13.0 / 5.0
AUTHOR_COMMIT = '2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5'
POKERRL_COMMIT = 'e02ea667061b96912e424231da071b6f20a262f7'


def capture_rng():
    state = dict(python=random.getstate(), numpy=np.random.get_state(),
                 torch=torch.get_rng_state().clone())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'].cpu())


def clone_weights(network):
    return {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}


class SteinbergerSDCFRSolver:
    """Independent author-reference learner; does not subclass the custom solver.

    Every outer iteration collects and fits player 0, then collects and fits
    player 1 using player 0's updated network. Only complete outer boundaries
    are checkpointable. Adam is freshly created at each fit, as upstream.
    """
    def __init__(self, config=None, seed=1234, device='cpu'):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        if self.config['network_width'] != 64:
            raise ValueError('The author Leduc architecture has fixed width 64')
        for key in ['num_traversals', 'advantage_train_steps', 'batch_size',
                    'memory_capacity', 'torch_num_threads']:
            if int(self.config[key]) != self.config[key] or int(self.config[key]) < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ['learning_rate', 'grad_clip_norm']:
            if not np.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not 0 <= int(seed) < 2**32:
            raise ValueError('Seed must lie in [0, 2**32)')
        self.seed, self.device = int(seed), torch.device(device)
        torch.set_num_threads(int(self.config['torch_num_threads']))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.game = pyspiel.load_game('leduc_poker')
        self.table = build_leduc_info_table(self.game)
        self._features = torch.as_tensor(self.table.features, device=self.device)
        self._masks = torch.as_tensor(self.table.legal_masks, device=self.device)
        self.networks = [SteinbergerValueNet().to(self.device) for _ in range(2)]
        self.advantage_networks = self.networks
        self.advantage_buffers = [SteinbergerAdvantageReplay(int(self.config['memory_capacity']))
                                  for _ in range(2)]
        self.completed_iterations = self.nodes_touched = self.advantage_gradient_steps = 0
        self.decision_nodes_touched = self.chance_nodes_touched = self.terminal_nodes_touched = 0
        self.traversals_completed = 0
        self.history = [[], []]
        self._strategy_tables = [None, None]
        self._inside_iteration = False
        self._catalog = build_information_set_catalog(self.game)
        self._keys = sorted(self.table.key_to_index, key=self.table.key_to_index.get)

    def _network_probabilities(self, network):
        network.eval()
        with torch.no_grad():
            values = network(self._features, self._masks)
            if not torch.isfinite(values).all():
                raise FloatingPointError('Non-finite author-network regret predictions')
            probabilities = regret_matching(values, self._masks)
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError('Non-finite author-network action probabilities')
            return probabilities.cpu().numpy().copy()

    def _strategy(self, info_id, player):
        # No dropout or batch-dependent normalization: a table is an exact
        # memoization over Leduc inputs, up to floating-point kernel rounding.
        if self._strategy_tables[player] is None:
            self._strategy_tables[player] = self._network_probabilities(self.networks[player])
        return self._strategy_tables[player][info_id]

    def _sample_chance(self, state):
        actions, probabilities = zip(*state.chance_outcomes())
        return int(np.random.choice(actions, p=probabilities))

    def _sample_opponent(self, probabilities):
        # Author SamplerBase uses CPU torch.multinomial, including on CPU runs.
        return int(torch.multinomial(torch.as_tensor(probabilities), 1).item())

    def _traverse(self, state, traverser, iteration):
        self.nodes_touched += 1
        if state.is_terminal():
            self.terminal_nodes_touched += 1
            return float(state.returns()[traverser]) / REWARD_SCALE
        if state.is_chance_node():
            self.chance_nodes_touched += 1
            return self._traverse(state.child(self._sample_chance(state)), traverser, iteration)
        self.decision_nodes_touched += 1
        actor = state.current_player()
        info_id = self.table.index(state)
        probabilities = self._strategy(info_id, actor)
        if actor != traverser:
            return self._traverse(state.child(self._sample_opponent(probabilities)), traverser, iteration)
        actions = np.asarray(state.legal_actions(), dtype=np.int64)
        np.random.shuffle(actions)
        regrets = np.zeros(3, dtype=np.float32)
        expected_value = 0.0
        for action in actions:
            value = self._traverse(state.child(int(action)), traverser, iteration)
            contribution = float(probabilities[action]) * value
            expected_value += contribution
            # Same incremental float32 target accumulation as MultiOutcomeSampler.
            regrets -= contribution
            regrets[action] += value
        regrets *= self.table.legal_masks[info_id] / len(actions)
        self.advantage_buffers[actor].add(info_id, regrets, iteration)
        return expected_value

    def train_iteration(self):
        if self._inside_iteration:
            raise RuntimeError('Incomplete iteration cannot be continued or checkpointed')
        self._inside_iteration = True
        started = time.perf_counter()
        iteration, traversal_seconds, fit_seconds, fits = self.completed_iterations + 1, 0.0, 0.0, []
        # Deliberately leave _inside_iteration set if any phase raises: the last
        # complete persisted checkpoint is then the only safe resume point.
        for player in range(2):
            clock = time.perf_counter()
            for _ in range(int(self.config['num_traversals'])):
                self._traverse(self.game.new_initial_state(), player, iteration)
                self.traversals_completed += 1
            traversal_seconds += time.perf_counter() - clock
            clock = time.perf_counter()
            stats = train_advantage(self.networks[player], self.advantage_buffers[player],
                self._features, self._masks, n_batches=int(self.config['advantage_train_steps']),
                batch_size=int(self.config['batch_size']), lr=float(self.config['learning_rate']),
                grad_norm_clip=float(self.config['grad_clip_norm']), device=self.device)
            fit_time = time.perf_counter() - clock
            fit_seconds += fit_time
            self.advantage_gradient_steps += stats.updates
            losses = list(stats.losses)
            fits.append(dict(player=player, steps=stats.updates,
                mean_loss=float(np.mean(losses)) if losses else None,
                last_loss=float(losses[-1]) if losses else None, fit_seconds=fit_time))
            self._strategy_tables[player] = None
            self.history[player].append(dict(iteration=iteration, state_dict=clone_weights(self.networks[player])))
        self.completed_iterations = iteration
        self._inside_iteration = False
        return dict(iteration=iteration, alternating_player_updates=2 * iteration,
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed,
            traversal_seconds=traversal_seconds, advantage_fit_seconds=fit_seconds,
            active_seconds=time.perf_counter()-started, advantage_fits=fits,
            advantage_gradient_steps=self.advantage_gradient_steps,
            advantage_buffer_sizes=[len(b) for b in self.advantage_buffers],
            archive_sizes=[len(h) for h in self.history])

    def exact_average_policy(self, checkpoint=None):
        """Own-reach weighted behavioural form of the linear trajectory mixture.

        This is an evaluation adapter, not a second learned policy. All RNG is
        restored, so evaluating more often cannot change training.
        """
        if self._inside_iteration:
            raise RuntimeError('Evaluate only complete outer iterations')
        checkpoint = self.completed_iterations if checkpoint is None else int(checkpoint)
        if not 0 <= checkpoint <= self.completed_iterations:
            raise ValueError('Requested checkpoint is outside the archive')
        rng = capture_rng()
        try:
            numerators = {key: np.zeros(3, dtype=np.float64) for key in self._keys}
            denominators = {key: 0.0 for key in self._keys}
            network = SteinbergerValueNet().to(self.device)
            for player in range(2):
                records = [r for r in self._catalog.values() if r.player == player]
                for snapshot in self.history[player][:checkpoint]:
                    network.load_state_dict(snapshot['state_dict'])
                    probabilities = self._network_probabilities(network).astype(np.float64)
                    # Ensure each row is a distribution before multiplying own reach.
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    for record in records:
                        reach = 1.0
                        for key, action in record.own_action_sequence:
                            reach *= probabilities[self.table.key_to_index[key], action]
                        weight = snapshot['iteration'] * reach
                        numerators[record.key] += weight * probabilities[self.table.key_to_index[record.key]]
                        denominators[record.key] += weight
            result = {}
            for key in self._keys:
                mask = self.table.legal_masks[self.table.key_to_index[key]].astype(np.float64)
                result[key] = (numerators[key] / denominators[key]
                               if denominators[key] > 0 else mask / mask.sum())
            return TabularSDCFRPolicy(self.game, result)
        finally:
            restore_rng(rng)

    def archive_state_dict(self):
        if self._inside_iteration:
            raise RuntimeError('Cannot archive an incomplete iteration')
        return dict(format='steinberger_sd_cfr_archive_v1', config=copy.deepcopy(self.config),
            seed=self.seed, completed_iterations=self.completed_iterations,
            information_keys=self._keys, history=self.history,
            author_commit=AUTHOR_COMMIT, pokerrl_commit=POKERRL_COMMIT,
            weighting='linear_one_based')

    def state_dict(self):
        """Immediate-save payload at a complete outer boundary; deep copy if held.

        Optimizer moments are intentionally absent: author online=False creates
        a fresh optimizer at every fit. No live optimizer exists at this safe
        boundary. Replay's last accepted iteration IS saved (upstream omitted it).
        """
        payload = self.archive_state_dict()
        payload.update(format='steinberger_sd_cfr_training_v1',
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed,
            advantage_gradient_steps=self.advantage_gradient_steps,
            networks=[n.state_dict() for n in self.networks],
            buffers=[b.state_dict() for b in self.advantage_buffers], rng=capture_rng())
        return payload

    def load_state_dict(self, state):
        if state.get('format') != 'steinberger_sd_cfr_training_v1':
            raise ValueError('Unrecognized Steinberger training checkpoint')
        if state['config'] != self.config or state['information_keys'] != self._keys:
            raise ValueError('Checkpoint configuration or input mapping differs')
        if int(state['seed']) != self.seed:
            raise ValueError('Checkpoint seed differs')
        if state.get('weighting') != 'linear_one_based':
            raise ValueError('Checkpoint archive weighting differs')
        if state.get('author_commit') != AUTHOR_COMMIT or state.get('pokerrl_commit') != POKERRL_COMMIT:
            raise ValueError('Checkpoint author source revisions differ')
        if len(state['networks']) != 2 or len(state['buffers']) != 2:
            raise ValueError('Checkpoint requires both player networks and buffers')
        counter_names = ['completed_iterations', 'nodes_touched', 'decision_nodes_touched',
                         'chance_nodes_touched', 'terminal_nodes_touched', 'traversals_completed',
                         'advantage_gradient_steps']
        for name in counter_names:
            value = state[name]
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'Invalid checkpoint counter: {name}')
        if state['nodes_touched'] != sum(state[name] for name in
                ('decision_nodes_touched', 'chance_nodes_touched', 'terminal_nodes_touched')):
            raise ValueError('Checkpoint node counters do not add up')
        completed = int(state['completed_iterations'])
        if state['traversals_completed'] != 2 * completed * int(self.config['num_traversals']):
            raise ValueError('Checkpoint is not at a complete traversal boundary')
        if completed < 0 or len(state['history']) != 2:
            raise ValueError('Invalid archive checkpoint')
        for history in state['history']:
            if [h['iteration'] for h in history] != list(range(1, completed+1)):
                raise ValueError('Archive must preserve every one-based iteration weight')
        for name in counter_names:
            setattr(self, name, int(state[name]))
        for network, weights in zip(self.networks, state['networks']):
            network.load_state_dict(weights)
            network.eval()
        for buffer, contents in zip(self.advantage_buffers, state['buffers']):
            buffer.load_state_dict(contents)
        self.history = copy.deepcopy(state['history'])
        self._strategy_tables = [None, None]
        self._inside_iteration = False
        restore_rng(state['rng'])

    def fidelity_metadata(self):
        return dict(author_repository='https://github.com/EricSteinberger/Deep-CFR',
            author_commit=AUTHOR_COMMIT, pokerrl_commit=POKERRL_COMMIT,
            source_configuration='paper_experiment_leduc_exploitability.py',
            game=str(self.game), network_parameter_count=sum(p.numel() for p in self.networks[0].parameters()),
            input_information_sets=len(self._keys), input_size=64,
            implementation='Author learner ported to OpenSpiel; not a bitwise PokerRL rerun.',
            game_observation='PokerRL StandardLeduc 13-chip normalized public features and flat history.',
            target='Author scaled terminal reward / 2.6, then regret / number of legal sampled actions.',
            optimizer='PyTorch 0.4.1 Adam formula; fresh moments per player fit, warm network weights.',
            initialization='Random author-style linear parameters, including initial traversal strategies.',
            policy='All post-fit networks, weights 1..T, exact own-reach weighted behavioural evaluation.',
            checkpoint_fixes='Preserve one-based archive weights and last accepted replay iteration on reload.',
            unchanged_replay_quirk='Preserve author capacity/n_entries_seen preincrement acceptance.',
            omitted='Unused Deep CFR average-network training and its replay; Ray and logging workers.',
            random_streams='OpenSpiel chance sampling and removed unused worker initializations change random streams.',
            inference='Memoized batched evaluation over all Leduc infosets; same function up to floating-point rounding.',
            iterations='One outer iteration updates both players; paper alternating-update axis is twice this.',
            nodes_touched='Training recursion entries, including explicit OpenSpiel chance and terminal states.',
            comparison_units='OpenSpiel exploitability=NashConv/2 in antes/game; multiply by1000 for author BR mA/g.')


class SteinbergerSampledPolicy(osp_policy.Policy):
    """A playable archive: sample one network per player, fixed for a whole hand."""
    def __init__(self, archive, seed=None, game=None):
        if archive.get('format') != 'steinberger_sd_cfr_archive_v1':
            raise ValueError('Expected a Steinberger SD-CFR archive')
        self.game = game or pyspiel.load_game('leduc_poker')
        super().__init__(self.game, [0, 1])
        self.table = build_leduc_info_table(self.game)
        self.history = archive['history']
        if any(not entries for entries in self.history):
            raise ValueError('Both players must have at least one archived network')
        self.rng = np.random.default_rng(seed)
        self.selected_iterations = {}
        self.networks = {}
        self.resample_episode()

    def resample_episode(self):
        external = capture_rng()
        try:
            for player, entries in enumerate(self.history):
                weights = np.asarray([e['iteration'] for e in entries], dtype=np.float64)
                if np.any(weights <= 0):
                    raise ValueError('Archive weights must be positive')
                entry = entries[self.rng.choice(len(entries), p=weights / weights.sum())]
                network = SteinbergerValueNet()
                network.load_state_dict(entry['state_dict'])
                network.eval()
                self.networks[player] = network
                self.selected_iterations[player] = entry['iteration']
        finally:
            restore_rng(external)

    def action_probabilities(self, state, player_id=None):
        if state.is_terminal():
            return {}
        if state.is_chance_node():
            return dict(state.chance_outcomes())
        actor = state.current_player()
        if player_id is not None and player_id != actor:
            raise ValueError('Only query the acting player')
        index = self.table.index(state)
        with torch.no_grad():
            masks = torch.as_tensor(self.table.legal_masks[index:index+1])
            raw = self.networks[actor](torch.as_tensor(self.table.features[index:index+1]), masks)
            probabilities = regret_matching(raw, masks)[0].numpy().astype(np.float64)
        probabilities /= probabilities.sum()
        return {a: float(probabilities[a]) for a in state.legal_actions()}
