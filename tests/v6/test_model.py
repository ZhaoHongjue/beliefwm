from __future__ import annotations

import pytest
import torch

from beliefwm.v6.model import BeliefWMv6, CompositionPredictor, V6Config, centred_log, segment_mean


def _config(**changes: object) -> V6Config:
    settings: dict[str, object] = {"input_dim": 8, "belief_dim": 4, "prototypes": 3}
    return V6Config(**(settings | changes))  # type: ignore[arg-type]


def test_segment_mean() -> None:
    values = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 5.0]])
    out = segment_mean(values, torch.tensor([0, 0, 2]), 3)
    assert torch.equal(out, torch.tensor([[2.0, 0.0], [0.0, 0.0], [0.0, 5.0]]))


def test_compositions_are_shares() -> None:
    model = BeliefWMv6(_config())
    embeddings = torch.randn(10, 8)
    slot = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4, 4, 5])
    shares = model.compositions(embeddings, slot, torch.tensor([0, 0, 0, 1, 1, 1]), 2)
    assert shares.shape == (2, 3)
    assert torch.allclose(shares.sum(dim=1), torch.ones(2), atol=1e-6)


def test_an_untrained_state_without_gain_is_the_last_window() -> None:
    predictor = CompositionPredictor(_config(gain="none"))
    share = torch.softmax(torch.randn(2, 5, 3), dim=-1)
    states = predictor(share, torch.full((2, 5), 100.0), 1)
    assert torch.allclose(states, centred_log(share), atol=1e-6)
    # one window ahead the deviation has shrunk by rho, far ahead it is gone
    decay = float(predictor.decay.detach())
    assert torch.allclose(centred_log(predictor.ahead(states, 1).exp()), decay * states, atol=1e-5)
    far = predictor.ahead(states, 200).exp()
    assert torch.allclose(far, torch.full_like(far, 1 / 3), atol=1e-4)


def test_a_small_window_only_lets_the_state_decay() -> None:
    predictor = CompositionPredictor(_config(gain="constant"))
    share = torch.softmax(torch.randn(1, 3, 3), dim=-1)
    users = torch.tensor([[50.0, 3.0, 50.0]])
    states = predictor(share, users, 10)
    decay = predictor.decay
    assert torch.allclose(states[:, 1], decay * states[:, 0], atol=1e-6)
    gain = predictor.gain(users)[0, 2]
    expected = (1 - gain) * decay * states[:, 1] + gain * centred_log(share[:, 2])
    assert torch.allclose(states[:, 2], expected, atol=1e-6)


def test_count_gain_trusts_large_windows_more() -> None:
    predictor = CompositionPredictor(_config(gain="count"))
    assert V6Config(input_dim=8).gain == "kalman"
    users = torch.tensor([[10.0, 10000.0]])
    gain = predictor.gain(users)
    assert float(gain[0, 0]) < 0.1 < 0.9 < float(gain[0, 1])
    pseudo = torch.tensor([[float(predictor.pseudo_count.detach())]])
    assert torch.allclose(predictor.gain(pseudo), torch.tensor([[0.5]]))


def test_unknown_gain_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown gain"):
        _config(gain="sometimes")


def test_person_loss_trains_the_encoder_and_not_the_slow_copy() -> None:
    torch.manual_seed(0)
    model = BeliefWMv6(_config())
    loss = model.person_loss(torch.randn(16, 4, 8), torch.randn(16, 4, 8))
    loss.backward()  # type: ignore[no-untyped-call]
    weight = next(model.encoder.parameters())
    assert weight.grad is not None
    assert float(weight.grad.abs().sum()) > 0
    assert model.prototypes.grad is not None
    assert all(parameter.grad is None for parameter in model.slow_encoder.parameters())


@pytest.mark.parametrize("balance", [True, False])
def test_person_target(balance: bool) -> None:
    torch.manual_seed(0)
    model = BeliefWMv6(_config(balance=balance))
    assert torch.isfinite(model.person_loss(torch.randn(12, 2, 8), torch.randn(12, 2, 8)))


def test_slow_encoder_follows() -> None:
    model = BeliefWMv6(_config(momentum=0.5))
    slow, fast = next(model.slow_encoder.parameters()), next(model.encoder.parameters())
    before = slow.clone()
    with torch.no_grad():
        fast.add_(1.0)
    model.update_slow()
    assert torch.allclose(slow, before + 0.5, atol=1e-6)


def test_hidden_layer_makes_an_mlp() -> None:
    model = BeliefWMv6(_config(hidden=5))
    assert model.beliefs(torch.randn(3, 8)).shape == (3, 4)
    assert model.beliefs(torch.randn(3, 8), slow=True).shape == (3, 4)


def test_the_kalman_gain_grows_with_the_users_and_after_a_gap() -> None:
    predictor = CompositionPredictor(_config(gain="kalman"))
    share = torch.softmax(torch.randn(1, 6, 3), dim=-1)
    # windows 2 to 4 are too small to be read: the state only decays and its variance grows
    users = torch.tensor([[500.0, 500.0, 1.0, 1.0, 1.0, 500.0]])
    states, spreads = predictor.filter(share, users, 10)
    assert torch.allclose(states[:, 2], predictor.decay * states[:, 1], atol=1e-6)
    assert float(spreads[0, 4]) > float(spreads[0, 3]) > float(spreads[0, 2]) > float(spreads[0, 1])
    assert float(spreads[0, 5]) < float(spreads[0, 4])
    few, _ = predictor.filter(share[:, :1], torch.tensor([[20.0]]), 10)
    many, _ = predictor.filter(share[:, :1], torch.tensor([[20000.0]]), 10)
    assert float(few.abs().sum()) < float(many.abs().sum())


def test_the_scale_of_the_noises_does_not_move_the_forecasts() -> None:
    torch.manual_seed(0)
    predictor = CompositionPredictor(_config(gain="kalman"))
    share = torch.softmax(torch.randn(40, 3), dim=-1)
    users = torch.full((40,), 200.0)
    before = predictor(share[None], users[None], 10)
    factor = predictor.set_scale(share, users, 10)
    assert factor != 1.0
    assert torch.allclose(predictor(share[None], users[None], 10), before, atol=1e-5)
    # after scaling, the one-step z-scores of the same series have unit mean square
    assert abs(predictor.set_scale(share, users, 10) - 1.0) < 1e-3


def test_swapped_person_loss_is_symmetric_and_trains_the_encoder() -> None:
    model = BeliefWMv6(_config(swapped=True))
    torch.manual_seed(0)
    first, second = torch.randn(12, 4, 8), torch.randn(12, 4, 8)
    loss = model.person_loss(first, second)
    assert torch.allclose(loss, model.person_loss(second, first), atol=1e-6)
    loss.backward()  # type: ignore[no-untyped-call]
    assert all(p.grad is not None for p in model.encoder.parameters())


def test_soft_balance_lets_prototypes_differ_in_size() -> None:
    from beliefwm.reactions.belief_map import balanced_assignment

    torch.manual_seed(0)
    scores = torch.randn(64, 4)
    scores[:, 0] += 3.0
    hard = balanced_assignment(scores, 0.5).sum(0)
    soft = balanced_assignment(scores, 0.5, strength=0.5)
    assert torch.allclose(soft.sum(1), torch.ones(64), atol=1e-4)
    assert torch.allclose(hard, torch.full((4,), 16.0), atol=1.5)
    assert soft.sum(0)[0] > hard[0] + 4
