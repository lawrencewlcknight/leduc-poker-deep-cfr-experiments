"""Published FHP Deep CFR recipe transferred to Leduc.

The structured network follows Brown et al. (ICML 2019), Appendix C, including
its printed width-256 default (which differs from the main paper's parameter
count). The external-sampling recursion follows Algorithm 2 and the
OpenSpiel-derived traversal in this package. Older experiments are unchanged.
"""
from __future__ import annotations

import copy
import random
import time
import numpy as np
import pyspiel
import torch
from torch import nn
from torch.nn import functional as F
from open_spiel.python import policy

DEFAULT_CONFIG = dict(network_width=256, num_traversals=10000,
    advantage_train_steps=4000, strategy_train_steps=4000, batch_size=10000,
    memory_capacity=40000000, learning_rate=.001, grad_clip_norm=1.,
    normalization_epsilon=1e-5, betting_slots_per_round=6, torch_num_threads=8)


def _capture_rng():
    result = dict(python=random.getstate(), numpy=np.random.get_state(),
                  torch=torch.get_rng_state().clone())
    if torch.cuda.is_available():
        result['cuda'] = torch.cuda.get_rng_state_all()
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        result['mps'] = torch.mps.get_rng_state()
    return result


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'].cpu())


class CardEmbedding(nn.Module):
    """Appendix C rank + suit + physical-card embedding, summed within a set."""
    def __init__(self, width):
        super().__init__()
        self.rank = nn.Embedding(13, width)
        self.suit = nn.Embedding(4, width)
        self.card = nn.Embedding(52, width)

    def forward(self, cards):
        valid = cards.ge(0).unsqueeze(-1)
        safe = cards.clamp_min(0)
        embedded = self.card(safe) + self.rank(safe // 4) + self.suit(safe % 4)
        return (embedded * valid).sum(dim=1)


class PaperFHPNetwork(nn.Module):
    """Printed Appendix C topology, with two one-card groups for Leduc.

    The undefined appendix ``normalize`` is implemented as per-row population
    variance normalization, epsilon inside the square root, no affine weights.
    """
    def __init__(self, config):
        super().__init__()
        self.config = {**DEFAULT_CONFIG, **config}
        self.width = width = int(self.config['network_width'])
        self.epsilon = float(self.config['normalization_epsilon'])
        self.card_embeddings = nn.ModuleList([CardEmbedding(width) for _ in range(2)])
        self.card1 = nn.Linear(2 * width, width)
        self.card2 = nn.Linear(width, width)
        self.card3 = nn.Linear(width, width)
        self.bet1 = nn.Linear(4 * int(self.config['betting_slots_per_round']), width)
        self.bet2 = nn.Linear(width, width)
        self.comb1 = nn.Linear(2 * width, width)
        self.comb2 = nn.Linear(width, width)
        self.comb3 = nn.Linear(width, width)
        self.action_head = nn.Linear(width, 3)

    def forward(self, cards, bets):
        cards = torch.cat([embedding(cards[:, i:i+1])
            for i, embedding in enumerate(self.card_embeddings)], dim=1)
        x = F.relu(self.card1(cards))
        x = F.relu(self.card2(x))
        x = F.relu(self.card3(x))
        bet_features = torch.cat([bets.clamp(0, 1e6), bets.ge(0).to(bets.dtype)], dim=1)
        y = F.relu(self.bet1(bet_features))
        y = F.relu(self.bet2(y) + y)
        z = F.relu(self.comb1(torch.cat([x, y], dim=1)))
        z = F.relu(self.comb2(z) + z)
        z = F.relu(self.comb3(z) + z)
        z = (z - z.mean(dim=1, keepdim=True)) / torch.sqrt(
            z.var(dim=1, unbiased=False, keepdim=True) + self.epsilon)
        return self.action_head(z)


def encode_state(state, betting_slots_per_round=6):
    """Encode observable cards and public betting history, never hidden cards.

    Physical Leduc cards 0..5 are J1,J2,Q1,Q2,K1,K2. Map card c to
    4*(c//2)+c%2 in the paper's 52-card vocabulary. Betting slots contain chips
    newly committed by the action, in one-chip ante units. Checks are zero;
    unused slots are -1. Antes are fixed and omitted.
    """
    if state.is_terminal() or state.is_chance_node():
        raise ValueError('Only decision states have a model input')
    private = int(state.private_card(state.current_player()))
    public = int(state.public_card())
    def mapped(card):
        return 4 * (card // 2) + card % 2 if card >= 0 else -1
    cards = np.asarray([mapped(private), mapped(public)], dtype=np.int64)
    bets = np.full(2 * betting_slots_per_round, -1., dtype=np.float32)
    for round_index, actions in enumerate((state.round1(), state.round2())):
        if len(actions) > betting_slots_per_round:
            raise ValueError('Betting history exceeds configured slots')
        committed = [0., 0.]
        for position, action in enumerate(actions):
            player = position % 2
            amount = max(committed) - committed[player]
            if action == 2:
                amount += (2., 4.)[round_index]
            elif action == 0:
                amount = 0.
            elif action != 1:
                raise ValueError(f'Unrecognized Leduc action {action}')
            committed[player] += amount
            bets[round_index * betting_slots_per_round + position] = amount
    return cards, bets


class LeducInformationTable:
    """Lossless decision-input dictionary for compact, exact replay records.

    Enumeration verifies invariance within infosets and absence of feature
    collisions between distinct acting-player infosets.
    """
    def __init__(self, game, slots=6):
        entries, signatures = {}, {}
        self.decision_states_checked = 0
        def visit(state):
            if state.is_terminal():
                return
            if not state.is_chance_node():
                self.decision_states_checked += 1
                key = state.information_state_string()
                cards, bets = encode_state(state, slots)
                legal = np.asarray(state.legal_actions_mask(), dtype=np.bool_)
                signature = (tuple(cards), tuple(bets))
                if key in entries:
                    if not all(np.array_equal(a, b) for a, b in
                               zip(entries[key], (cards, bets, legal))):
                        raise ValueError('Model input leaks hidden information')
                else:
                    other = signatures.get(signature)
                    if other is not None and other != key:
                        raise ValueError(f'Distinct infosets alias: {other!r}, {key!r}')
                    signatures[signature] = key
                    entries[key] = (cards, bets, legal)
            for action in state.legal_actions():
                visit(state.child(action))
        visit(game.new_initial_state())
        self.keys = sorted(entries)
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.cards = np.stack([entries[key][0] for key in self.keys])
        self.bets = np.stack([entries[key][1] for key in self.keys])
        self.legal = np.stack([entries[key][2] for key in self.keys])


class CompactReservoir:
    """Uniform Algorithm-R reservoir; 20 bytes per occupied record.

    Infoset IDs refer to the lossless input table. Arrays grow only as needed;
    no eager allocation of forty-million-record buffers.
    """
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.size = self.add_count = self._allocated = 0
        self.ids = np.empty(0, dtype=np.int32)
        self.iterations = np.empty(0, dtype=np.int32)
        self.targets = np.empty((0, 3), dtype=np.float32)

    def __len__(self):
        return self.size

    def _grow(self):
        new_size = min(self.capacity, max(1024, 2 * self._allocated))
        for name, shape, dtype in [('ids', (new_size,), np.int32),
                ('iterations', (new_size,), np.int32), ('targets', (new_size, 3), np.float32)]:
            value = np.empty(shape, dtype=dtype)
            value[:self.size] = getattr(self, name)[:self.size]
            setattr(self, name, value)
        self._allocated = new_size

    def add(self, info_id, iteration, target, rng):
        self.add_count += 1
        if self.size < self.capacity:
            if self.size == self._allocated:
                self._grow()
            index = self.size
            self.size += 1
        else:
            index = int(rng.integers(self.add_count))
            if index >= self.capacity:
                return
        self.ids[index], self.iterations[index], self.targets[index] = info_id, iteration, target

    def sample(self, count, rng):
        if not self.size:
            raise ValueError('Cannot fit an empty replay reservoir')
        # Replacement is an explicit local minibatch convention. It preserves
        # the prescribed batch size even at the very beginning of training.
        indices = rng.integers(self.size, size=int(count))
        return self.ids[indices], self.iterations[indices], self.targets[indices]

    def state_dict(self):
        return dict(capacity=self.capacity, size=self.size, add_count=self.add_count,
            ids=self.ids[:self.size], iterations=self.iterations[:self.size], targets=self.targets[:self.size])

    def load_state_dict(self, state):
        if int(state['capacity']) != self.capacity:
            raise ValueError('Checkpoint reservoir capacity differs')
        self.size, self.add_count = int(state['size']), int(state['add_count'])
        if not 0 <= self.size <= self.capacity or self.add_count < self.size:
            raise ValueError('Invalid reservoir checkpoint counters')
        self._allocated = self.size
        self.ids = np.asarray(state['ids'], dtype=np.int32).copy()
        self.iterations = np.asarray(state['iterations'], dtype=np.int32).copy()
        self.targets = np.asarray(state['targets'], dtype=np.float32).copy()
        if (self.ids.shape != (self.size,) or self.iterations.shape != (self.size,)
                or self.targets.shape != (self.size, 3)):
            raise ValueError('Invalid reservoir checkpoint shapes')


def regret_matching(values, legal):
    """Legal regret matching, with highest-raw-regret fallback from the paper."""
    probabilities = np.maximum(values, 0.) * legal
    total = probabilities.sum()
    if total > 0:
        return probabilities / total
    probabilities = np.zeros(3, dtype=np.float64)
    probabilities[int(np.argmax(np.where(legal, values, -np.inf)))] = 1.
    return probabilities


class PaperFHPPolicy(policy.Policy):
    """Average network converted to an immutable, fast exact-evaluation table."""
    def __init__(self, network, game=None, table=None):
        game = game or pyspiel.load_game('leduc_poker')
        super().__init__(game, list(range(game.num_players())))
        self.table = table or LeducInformationTable(game, int(network.config['betting_slots_per_round']))
        device = next(network.parameters()).device
        cards = torch.as_tensor(self.table.cards, device=device)
        bets = torch.as_tensor(self.table.bets, device=device)
        legal = torch.as_tensor(self.table.legal, device=device)
        network.eval()
        with torch.no_grad():
            self.probabilities = torch.softmax(
                network(cards, bets).masked_fill(~legal, -torch.inf), dim=1).cpu().numpy()

    def action_probabilities(self, state, player_id=None):
        if state.is_terminal():
            return {}
        if state.is_chance_node():
            return dict(state.chance_outcomes())
        if player_id is not None and player_id != state.current_player():
            raise ValueError('Query must refer to acting player')
        row = self.probabilities[self.table.index[state.information_state_string()]]
        return {action: float(row[action]) for action in state.legal_actions()}


class PaperFHPSolver:
    """Conventional paper-configured Deep CFR with full restart state."""
    def __init__(self, config, seed, device='cpu'):
        self.config = {**DEFAULT_CONFIG, **config}
        for key in ['network_width', 'num_traversals', 'advantage_train_steps',
                'strategy_train_steps', 'batch_size', 'memory_capacity',
                'betting_slots_per_round', 'torch_num_threads']:
            if int(self.config[key]) < 1:
                raise ValueError(f'{key} must be positive')
        for key in ['learning_rate', 'grad_clip_norm', 'normalization_epsilon']:
            if not np.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if int(self.config['betting_slots_per_round']) < 4:
            raise ValueError('Leduc requires at least four betting slots per round')
        self.seed, self.device = int(seed), torch.device(device)
        torch.set_num_threads(int(self.config['torch_num_threads']))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)
        self.game = pyspiel.load_game('leduc_poker')
        self.table = LeducInformationTable(self.game, int(self.config['betting_slots_per_round']))
        self._cards = torch.as_tensor(self.table.cards, device=self.device)
        self._bets = torch.as_tensor(self.table.bets, device=self.device)
        self._legal = torch.as_tensor(self.table.legal, device=self.device)
        self.advantage_networks = [self._new_network() for _ in range(2)]
        for network in self.advantage_networks:
            nn.init.zeros_(network.action_head.weight)
            nn.init.zeros_(network.action_head.bias)
        self.advantage_optimizers = [self._new_optimizer(n) for n in self.advantage_networks]
        self.trained = [False, False]
        self.advantage_buffers = [CompactReservoir(self.config['memory_capacity']) for _ in range(2)]
        self.strategy_buffer = CompactReservoir(self.config['memory_capacity'])
        self.completed_iterations = self.nodes_touched = self.advantage_gradient_steps = 0
        self._strategy_cache = [{}, {}]

    def _new_network(self):
        return PaperFHPNetwork(self.config).to(self.device)

    def _new_optimizer(self, network):
        return torch.optim.Adam(network.parameters(), lr=float(self.config['learning_rate']))

    def _strategy(self, info_id, player):
        cached = self._strategy_cache[player].get(info_id)
        if cached is None:
            if not self.trained[player]:
                values = np.zeros(3, dtype=np.float32)
            else:
                with torch.no_grad():
                    values = self.advantage_networks[player](self._cards[info_id:info_id+1],
                        self._bets[info_id:info_id+1])[0].cpu().numpy()
            cached = regret_matching(values, self.table.legal[info_id])
            self._strategy_cache[player][info_id] = cached
        return cached

    def _traverse(self, state, traverser, iteration):
        # OpenSpiel/Algorithm 2: one chance/opponent child, all traverser children.
        self.nodes_touched += 1
        if state.is_terminal():
            return state.returns()[traverser]
        if state.is_chance_node():
            actions, probabilities = zip(*state.chance_outcomes())
            action = int(self.rng.choice(actions, p=probabilities))
            return self._traverse(state.child(action), traverser, iteration)
        actor = state.current_player()
        info_id = self.table.index[state.information_state_string()]
        probabilities = self._strategy(info_id, actor)
        if actor == traverser:
            values = np.zeros(3, dtype=np.float64)
            for action in state.legal_actions():
                values[action] = self._traverse(state.child(action), traverser, iteration)
            value = float(probabilities @ values)
            regrets = (values - value) * self.table.legal[info_id]
            self.advantage_buffers[actor].add(info_id, iteration, regrets, self.rng)
            return value
        self.strategy_buffer.add(info_id, iteration, probabilities, self.rng)
        action = int(self.rng.choice(3, p=probabilities))
        return self._traverse(state.child(action), traverser, iteration)

    def _fit(self, network, optimizer, buffer, steps, iteration, *, strategy=False):
        network.train()
        losses, norms = [], []
        started = time.perf_counter()
        for _ in range(int(steps)):
            ids, iterations, targets = buffer.sample(self.config['batch_size'], self.rng)
            indices = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            targets = torch.as_tensor(targets, device=self.device)
            weights = torch.as_tensor(2. * iterations.astype(np.float32) / iteration, device=self.device)
            legal = self._legal[indices]
            output = network(self._cards[indices], self._bets[indices])
            if strategy:
                output = torch.softmax(output.masked_fill(~legal, -torch.inf), dim=1)
            loss = (((output - targets).square() * legal).sum(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite paper-FHP fitting loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(network.parameters(),
                float(self.config['grad_clip_norm']), error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            norms.append(float(norm.detach().cpu()))
        network.eval()
        return dict(steps=int(steps), last_loss=losses[-1], mean_loss=float(np.mean(losses)),
            mean_preclip_gradient_norm=float(np.mean(norms)), fit_seconds=time.perf_counter()-started)

    def train_iteration(self):
        iteration, traversal_seconds, fits = self.completed_iterations + 1, 0., []
        for player in range(2):
            started = time.perf_counter()
            for _ in range(int(self.config['num_traversals'])):
                self._traverse(self.game.new_initial_state(), player, iteration)
            traversal_seconds += time.perf_counter() - started
            network = self._new_network()
            optimizer = self._new_optimizer(network)
            fit = self._fit(network, optimizer, self.advantage_buffers[player],
                            self.config['advantage_train_steps'], iteration)
            self.advantage_networks[player], self.advantage_optimizers[player] = network, optimizer
            self.trained[player] = True
            self._strategy_cache[player].clear()
            self.advantage_gradient_steps += int(self.config['advantage_train_steps'])
            fits.append(fit)
        self.completed_iterations = iteration
        return dict(iteration=iteration, nodes_touched=self.nodes_touched,
            traversal_seconds=traversal_seconds, advantage_fit_seconds=sum(f['fit_seconds'] for f in fits),
            advantage_fits=fits, advantage_buffer_sizes=[len(b) for b in self.advantage_buffers],
            strategy_buffer_size=len(self.strategy_buffer), advantage_gradient_steps=self.advantage_gradient_steps)

    def fit_average_policy(self, extraction_seed):
        """Fresh policy extraction with every training RNG restored afterward."""
        if self.completed_iterations < 1:
            raise ValueError('Train at least one iteration before policy extraction')
        external_rng, learner_rng = _capture_rng(), self.rng
        try:
            random.seed(extraction_seed)
            np.random.seed(extraction_seed)
            torch.manual_seed(extraction_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(extraction_seed)
            self.rng = np.random.default_rng(extraction_seed)
            network = self._new_network()
            optimizer = self._new_optimizer(network)
            diagnostics = self._fit(network, optimizer, self.strategy_buffer,
                self.config['strategy_train_steps'], self.completed_iterations, strategy=True)
            diagnostics.update(extraction_seed=int(extraction_seed), iteration=self.completed_iterations,
                policy_parameter_count=sum(p.numel() for p in network.parameters()))
            return network, diagnostics
        finally:
            self.rng = learner_rng
            _restore_rng(external_rng)

    def policy_for_network(self, network):
        return PaperFHPPolicy(network, self.game, self.table)

    def state_dict(self):
        """Full restart payload for immediate torch.save between iterations.

        Replay arrays are views to avoid gigabyte copies. Deep-copy this payload
        if retaining it in memory while continuing to train.
        """
        return dict(format='paper_fhp_leduc_v1', config=copy.deepcopy(self.config), seed=self.seed,
            information_keys=list(self.table.keys), completed_iterations=self.completed_iterations,
            nodes_touched=self.nodes_touched, advantage_gradient_steps=self.advantage_gradient_steps,
            trained=list(self.trained), advantage_networks=[n.state_dict() for n in self.advantage_networks],
            advantage_optimizers=[o.state_dict() for o in self.advantage_optimizers],
            advantage_buffers=[b.state_dict() for b in self.advantage_buffers],
            strategy_buffer=self.strategy_buffer.state_dict(),
            learner_rng=copy.deepcopy(self.rng.bit_generator.state), rng=_capture_rng())

    def load_state_dict(self, state):
        if state.get('format') != 'paper_fhp_leduc_v1':
            raise ValueError('Unrecognized paper FHP checkpoint format')
        if state['config'] != self.config:
            raise ValueError('Checkpoint algorithm configuration differs')
        if state['information_keys'] != self.table.keys:
            raise ValueError('Checkpoint information-set mapping differs')
        self.seed = int(state['seed'])
        self.completed_iterations = int(state['completed_iterations'])
        self.nodes_touched = int(state['nodes_touched'])
        self.advantage_gradient_steps = int(state['advantage_gradient_steps'])
        self.trained = list(state['trained'])
        for network, optimizer, net_state, opt_state in zip(self.advantage_networks,
                self.advantage_optimizers, state['advantage_networks'], state['advantage_optimizers']):
            network.load_state_dict(net_state)
            optimizer.load_state_dict(opt_state)
            network.eval()
        for buffer, buffer_state in zip(self.advantage_buffers, state['advantage_buffers']):
            buffer.load_state_dict(buffer_state)
        self.strategy_buffer.load_state_dict(state['strategy_buffer'])
        self.rng.bit_generator.state = copy.deepcopy(state['learner_rng'])
        self._strategy_cache = [{}, {}]
        _restore_rng(state['rng'])

    def fidelity_metadata(self):
        return dict(paper='https://proceedings.mlr.press/v97/brown19b/brown19b.pdf',
            network_source='https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf#page=8',
            game=str(self.game), network_parameter_count=sum(p.numel() for p in self.advantage_networks[0].parameters()),
            input_information_sets=len(self.table.keys), decision_states_checked=self.table.decision_states_checked,
            transfer='Published FHP recipe transferred to Leduc; no published Leduc result is reproduced.',
            width_choice='Appendix C default; main-paper 98,948 parameter count is not reproduced.',
            normalization='Per-row population variance; epsilon inside sqrt; no learned affine weights.',
            card_mapping='Physical Leduc card c -> 4*(c//2)+c%2; unknown public card -1.',
            bet_encoding='Newly committed chips per action in ante units; check=0, missing=-1; fixed round slots.',
            loss='Mean of 2*t/T times summed legal-action squared errors; legal-action policy softmax.',
            minibatches='Uniform independent sampling with replacement, even before buffer reaches batch size.',
            policy_extraction='Fresh policy/Adam per checkpoint; fit steps are a local assumption; RNG isolated.',
            zero_regret_ties='First legal action among tied highest raw regrets.',
            nodes_touched='Training recursion entries including chance and terminal nodes; evaluation excluded.',
            reservoir_storage='Exact records with lossless infoset IDs; independent capacity for all three buffers.')
