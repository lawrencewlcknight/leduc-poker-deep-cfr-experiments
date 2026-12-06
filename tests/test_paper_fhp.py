"""Scientific-contract and exact-resume tests for the paper FHP transfer."""
import copy
import io

import numpy as np
import pyspiel
import pytest
import torch
from torch.nn import functional as F

from deep_cfr_poker.paper_fhp import (
    CardEmbedding, CompactReservoir, LeducInformationTable, PaperFHPNetwork,
    PaperFHPPolicy, PaperFHPSolver, encode_state, regret_matching,
)


def tiny_config(**updates):
    return dict(network_width=8, num_traversals=6, advantage_train_steps=2,
                strategy_train_steps=3, batch_size=8, memory_capacity=11,
                torch_num_threads=1, **updates)


def assert_identical(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_identical(a, b)
    else:
        assert left == right


def test_checkpoint_roundtrip_matches_uninterrupted_training_with_replacement():
    solver = PaperFHPSolver(tiny_config(), 1234)
    solver.train_iteration()
    solver.train_iteration()
    assert all(buffer.add_count > buffer.capacity for buffer in solver.advantage_buffers)
    assert solver.strategy_buffer.add_count > solver.strategy_buffer.capacity
    stream = io.BytesIO()
    torch.save(solver.state_dict(), stream)
    solver.train_iteration()
    expected = copy.deepcopy(solver.state_dict())
    restored = PaperFHPSolver(tiny_config(), 999)
    stream.seek(0)
    restored.load_state_dict(torch.load(stream, weights_only=False))
    restored.train_iteration()
    assert_identical(expected, restored.state_dict())


def test_policy_extraction_is_rng_isolated_and_repeatable():
    solver = PaperFHPSolver(tiny_config(), 23)
    solver.train_iteration()
    before = copy.deepcopy(solver.state_dict())
    first, _ = solver.fit_average_policy(31415)
    assert_identical(before, solver.state_dict())
    second, _ = solver.fit_average_policy(31415)
    assert_identical(first.state_dict(), second.state_dict())
    solver.train_iteration()
    after_extraction = copy.deepcopy(solver.state_dict())
    control = PaperFHPSolver(tiny_config(), 987)
    control.load_state_dict(before)
    control.train_iteration()
    assert_identical(after_extraction, control.state_dict())


def test_reservoir_matches_literal_algorithm_r_and_is_lazy():
    reservoir = CompactReservoir(7)
    assert reservoir.ids.size == 0
    reference = []
    actual_rng, reference_rng = np.random.default_rng(55), np.random.default_rng(55)
    for item in range(200):
        reservoir.add(item, 2, [item, 0, 0], actual_rng)
        if item < 7:
            reference.append(item)
        else:
            index = reference_rng.integers(item + 1)
            if index < 7:
                reference[index] = item
    assert reservoir.add_count == 200
    assert list(reservoir.ids) == reference
    assert np.array_equal(reservoir.targets[:, 0], reservoir.ids)
    assert reservoir.ids.nbytes + reservoir.iterations.nbytes + reservoir.targets.nbytes == 20 * 7


def test_zero_initialization_legal_highest_regret_and_clipped_positives():
    legal = np.asarray([False, True, True])
    np.testing.assert_allclose(regret_matching(np.array([100., -3., -1.]), legal), [0, 0, 1])
    np.testing.assert_allclose(regret_matching(np.array([100., 2., 6.]), legal), [0, .25, .75])
    np.testing.assert_allclose(regret_matching(np.zeros(3), legal), [0, 1, 0])
    solver = PaperFHPSolver(tiny_config(), 7)
    for network in solver.advantage_networks:
        assert torch.count_nonzero(network(solver._cards, solver._bets)) == 0


def test_game_adapter_observability_and_contributions():
    game = pyspiel.load_game('leduc_poker')
    left, right = game.new_initial_state(), game.new_initial_state()
    for state, opponent_card in [(left, 2), (right, 3)]:
        state.apply_action(0)
        state.apply_action(opponent_card)
    assert left.information_state_string() == right.information_state_string()
    for a, b in zip(encode_state(left), encode_state(right)):
        np.testing.assert_array_equal(a, b)
    left.apply_action(1)  # Check: observed zero, unlike absent -1.
    cards, bets = encode_state(left)
    np.testing.assert_array_equal(cards, [4, -1])
    np.testing.assert_array_equal(bets, [0] + [-1] * 11)
    left.apply_action(2)  # Player 1 adds two chips.
    left.apply_action(1)  # Player 0 calls two chips.
    left.apply_action(4)  # Public K1.
    left.apply_action(2)  # Player 0 adds four chips on round two.
    cards, bets = encode_state(left)
    np.testing.assert_array_equal(cards, [4, 8])
    np.testing.assert_array_equal(bets, [0, 2, 2, -1, -1, -1, 4, -1, -1, -1, -1, -1])


def test_exhaustive_infoset_consistency_and_no_aliases():
    table = LeducInformationTable(pyspiel.load_game('leduc_poker'), 6)
    assert len(table.keys) == 936
    assert table.decision_states_checked == 3780
    assert len(set((tuple(c), tuple(b)) for c, b in zip(table.cards, table.bets))) == 936


def test_appendix_architecture_and_card_masking():
    model = PaperFHPNetwork({})
    assert sum(p.numel() for p in model.parameters()) == 634115
    assert model.card1.in_features == 512
    assert model.bet1.in_features == 24
    assert model.comb1.in_features == 512
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in model.modules())
    embedding = CardEmbedding(8)
    cards = torch.tensor([[0, 4], [4, 0], [-1, -1]])
    output = embedding(cards)
    assert torch.equal(output[0], output[1])
    assert torch.count_nonzero(output[2]) == 0
    # Literal Appendix C forward topology, supplying the documented normalize.
    cards = torch.tensor([[0, -1], [4, 8]])
    bets = torch.tensor([[-1.] * 12, [0., 2., 2.] + [-1.] * 9])
    x = torch.cat([e(cards[:, i:i+1]) for i, e in enumerate(model.card_embeddings)], 1)
    x = F.relu(model.card1(x)); x = F.relu(model.card2(x)); x = F.relu(model.card3(x))
    y = F.relu(model.bet1(torch.cat([bets.clamp(0, 1e6), bets.ge(0).float()], 1)))
    y = F.relu(model.bet2(y) + y)
    z = F.relu(model.comb1(torch.cat([x, y], 1)))
    z = F.relu(model.comb2(z) + z); z = F.relu(model.comb3(z) + z)
    z = (z - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, correction=0, keepdim=True) + 1e-5)
    assert torch.equal(model(cards, bets), model.action_head(z))


def test_fresh_advantage_models_and_optimizers_each_iteration():
    solver = PaperFHPSolver(tiny_config(), 76)
    initial = list(solver.advantage_networks)
    solver.train_iteration()
    first = list(solver.advantage_networks)
    solver.train_iteration()
    for player in range(2):
        assert first[player] is not initial[player]
        assert solver.advantage_networks[player] is not first[player]
        steps = [state['step'].item() for state in solver.advantage_optimizers[player].state.values()]
        assert set(steps) == {2}


def test_paper_weighted_loss_action_sum_and_gradient_clipping():
    solver = PaperFHPSolver(tiny_config(), 18)
    info_id = next(i for i, legal in enumerate(solver.table.legal) if legal.all())
    buffer = CompactReservoir(1)
    buffer.add(info_id, 3, [1., 2., 3.], solver.rng)
    network = solver.advantage_networks[0]
    optimizer = solver.advantage_optimizers[0]
    result = solver._fit(network, optimizer, buffer, 1, 6)
    # Zero predictions: (2*3/6) * (1^2+2^2+3^2) = 14.
    assert result['last_loss'] == pytest.approx(14.)
    norm = torch.sqrt(sum(parameter.grad.square().sum() for parameter in network.parameters()
                          if parameter.grad is not None))
    assert norm <= 1.00001


def test_policy_is_legal_everywhere_and_can_be_evaluated():
    from open_spiel.python.algorithms import exploitability
    solver = PaperFHPSolver(tiny_config(), 19)
    solver.train_iteration()
    network, _ = solver.fit_average_policy(20)
    extracted = PaperFHPPolicy(network)
    assert np.all(np.isfinite(extracted.probabilities))
    assert np.all(extracted.probabilities[~extracted.table.legal] == 0)
    np.testing.assert_allclose(extracted.probabilities.sum(1), 1, atol=2e-7)
    assert np.isfinite(exploitability.nash_conv(solver.game, extracted))


def test_resume_rejects_different_scientific_configuration():
    solver = PaperFHPSolver(tiny_config(), 25)
    state = copy.deepcopy(solver.state_dict())
    state['config']['batch_size'] += 1
    with pytest.raises(ValueError, match='configuration'):
        solver.load_state_dict(state)
