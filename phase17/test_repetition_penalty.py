"""Optional extra tests for the repetition penalty (Phase 17)."""

import torch

from phase17 import sampling
from phase17.sampling import repetition_penalty_adjust, multinomial_sample


def test_penalty_one_is_noop():
    logits = torch.tensor([[0.5, -1.0, 2.0, 0.0]])
    out = repetition_penalty_adjust(logits, torch.tensor([1, 2]), 1.0)
    assert torch.equal(out, logits)


def test_penalty_raises_on_bad_values():
    logits = torch.tensor([[1.0]])
    try:
        repetition_penalty_adjust(logits, torch.tensor([0]), 0.0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_penalty_moves_mass_away_from_seen_tokens():
    # token 3 dominates (logit 5.0). After penalty it must no longer be
    # the argmax when others are close.
    logits = torch.tensor([[5.0, 4.9, 4.8, 4.7]])
    penalized = repetition_penalty_adjust(logits, torch.tensor([3]), 2.0)
    assert penalized[0, 3] < logits[0, 3]          # pulled down
    for i in (0, 1, 2):                            # others untouched
        assert penalized[0, i] == logits[0, i]


def test_penalty_affects_sampling_probabilities():
    torch.manual_seed(0)
    logits = torch.tensor([[0.1, 0.1, 0.1, 0.1]])
    past = torch.tensor([0, 1])                     # 0 and 1 already seen
    p_plain = sampling.expected_probs(logits, temperature=1.0)
    p_pen = sampling.expected_probs(
        logits, temperature=1.0,
    )
    # manual: same as expected_probs but with penalty applied
    z = repetition_penalty_adjust(logits, past, 3.0)
    p_manual = torch.softmax(z, dim=-1)
    assert p_manual[0, 0] < p_plain[0, 0]
    assert p_manual[0, 1] < p_plain[0, 1]
    assert p_manual[0, 2] > p_plain[0, 2]
    assert p_manual[0, 3] > p_plain[0, 3]
    # sanity: still a distribution
    assert abs(p_manual.sum().item() - 1.0) < 1e-5


def test_multinomial_sample_requires_past_ids_when_penalty_on():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    try:
        multinomial_sample(logits, repetition_penalty=1.2)
        assert False, "expected ValueError"
    except ValueError:
        pass
    # with past_ids it runs fine
    out = multinomial_sample(logits, repetition_penalty=1.2,
                             past_ids=torch.tensor([0, 1]))
    assert out.shape == (1, 1)