"""Functions behind the mixture-of-experts layers: setting checks, expert selection, voting and routing."""
from typing import Callable, NamedTuple, Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.constants import EPSILON
from polyergalio.models.layers.basic_layers import Layer
from polyergalio.models.layers.mixture.mixture_constants import RoutingUnit, VotingActivation, VotingMode
from polyergalio.models.validation import check_divides, raise_first_problem

GROUP_SCORE_EXPERTS = 2


# ------------- setting checks -------------
def check_voting_settings(
    num_experts: int,
    mode: VotingMode,
    activation: VotingActivation,
    top_k: Optional[int],
    normalize: bool,
    load_balancing: float,
) -> None:
    """Raise ValueError for settings that cannot vote or cannot train, see VotingLayer."""
    normalized_weights = mode is VotingMode.WEIGHT and normalize
    raise_first_problem([
        (top_k is not None and not 1 <= top_k <= num_experts,
         f"top_k must fall in [1, {num_experts}], or be None for a dense vote, got {top_k}"),
        (mode is VotingMode.GATE and top_k is None,
         "a gate needs top_k, without it every expert passes"),
        (normalized_weights and top_k == 1,
         "a normalized top_k=1 vote is always 1 and cannot train; use mode='gate', normalize=False or top_k >= 2"),
        (normalized_weights and activation is VotingActivation.SOFTMAX_ONE,
         "normalizing turns softmax_one back into softmax; use normalize=False"),
        (load_balancing < 0, f"load_balancing must be >= 0, got {load_balancing}"),
    ])


def check_group_settings(num_experts: int, top_k: Optional[int], num_groups: int, top_groups: Optional[int]) -> None:
    """Raise ValueError unless top_k experts fit in the top_groups of num_groups equal groups."""
    check_divides("num_groups", num_groups, "num_experts", num_experts)
    raise_first_problem([
        (top_k is None, "group-limited routing needs top_k"),
        (top_groups is None or not 1 <= top_groups <= num_groups,
         f"top_groups must fall in [1, {num_groups}], got {top_groups}"),
    ])
    eligible = top_groups * (num_experts // num_groups)
    raise_first_problem([
        (top_k > eligible, f"top_k {top_k} exceeds the {eligible} experts in the top {top_groups} groups"),
    ])


# ------------- expert selection -------------
def top_k_mask(scores: NDArray, top_k: int) -> NDArray:
    """bool array shaped like scores, True at the top_k largest of the last axis."""
    kept = np.argpartition(scores, -top_k, axis=-1)[..., -top_k:]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, kept, True, axis=-1)
    return mask


def top_group_mask(scores: NDArray, num_groups: int, top_groups: int) -> NDArray:
    """
    (rows, num_experts) bool, True for experts in each row's top_groups of num_groups equal groups, ranked by the sum
    of each group's GROUP_SCORE_EXPERTS highest scores.
    """
    group_size = scores.shape[-1] // num_groups
    grouped = np.sort(scores.reshape(-1, num_groups, group_size), axis=-1)
    group_scores = grouped[..., -min(GROUP_SCORE_EXPERTS, group_size):].sum(axis=-1)
    return np.repeat(top_k_mask(group_scores, top_groups), group_size, axis=-1)


def load_balance_direction(chosen: NDArray, row_mask: Optional[NDArray]) -> NDArray:
    """
    (num_experts,) +1 for an expert chosen by less than an even share of the real rows, -1 for more, 0 when even, in
    the spirit of DeepSeek-V3's auxiliary-loss-free balancing.

    Parameters
    ----------
    chosen : (rows, num_experts) bool, the same number of experts in every row
    row_mask : (rows,), 0 for padding
    """
    real_rows = chosen if row_mask is None else chosen[row_mask.astype(bool)]
    if not len(real_rows):
        return np.zeros(chosen.shape[-1])
    even_share = np.count_nonzero(real_rows[0]) / chosen.shape[-1]
    return np.sign(even_share - real_rows.sum(axis=0) / len(real_rows))


# ------------- votes: (votes, chosen, normalize) -> (output, vote sum or None) -------------
def weigh_votes(votes: NDArray, chosen: NDArray, normalize: bool) -> tuple[NDArray, Optional[NDArray]]:
    """The chosen votes, rescaled to sum to 1 per row when normalize is on."""
    kept = votes * chosen
    if not normalize:
        return kept, None
    vote_sum = np.sum(kept, axis=-1, keepdims=True) + EPSILON
    return kept / vote_sum, vote_sum


def gate_votes(votes: NDArray, chosen: NDArray, normalize: bool) -> tuple[NDArray, None]:
    """1 for a chosen expert and 0 for the rest; normalize is unused."""
    return chosen.astype(votes.dtype), None


VOTE_DISPATCHER = {
    VotingMode.WEIGHT: weigh_votes,
    VotingMode.GATE: gate_votes,
}


def normalized_votes_gradient(gradient: NDArray, output: NDArray, vote_sum: NDArray) -> NDArray:
    """Gradient on the kept votes from the gradient on output = votes / vote_sum."""
    return (gradient - np.sum(gradient * output, axis=-1, keepdims=True)) / vote_sum


# ------------- routing: how leading axes become (rows, positions), and who votes for a row -------------
def token_layout(leading_shape: tuple) -> tuple[int, int]:
    """Every position is its own row."""
    return int(np.prod(leading_shape)), 1


def sample_layout(leading_shape: tuple) -> tuple[int, int]:
    """Every entry of axis 0 is a row, holding all its positions."""
    return leading_shape[0], int(np.prod(leading_shape[1:]))


def token_votes(voter: Layer, pooling: Layer, hidden_state: NDArray, mask: Optional[NDArray]) -> NDArray:
    return voter(hidden_state, mask=mask)


def token_votes_backward(voter: Layer, pooling: Layer, vote_gradient: NDArray) -> NDArray:
    return voter.backward(vote_gradient)


def sample_votes(voter: Layer, pooling: Layer, hidden_state: NDArray, mask: Optional[NDArray]) -> NDArray:
    """One vote per sample, on the mean of its real positions."""
    layout = sample_layout(hidden_state.shape[:-1])
    position_mask = None if mask is None else mask.reshape(layout)
    row_mask = None if mask is None else position_mask.any(axis=1)
    pooled = pooling(hidden_state.reshape(layout + hidden_state.shape[-1:]), mask=position_mask)
    return voter(pooled[:, 0], mask=row_mask)


def sample_votes_backward(voter: Layer, pooling: Layer, vote_gradient: NDArray) -> NDArray:
    return pooling.backward(voter.backward(vote_gradient)[:, None])


class RoutingRule(NamedTuple):
    """
    layout : leading axes -> (rows, positions)
    votes, votes_backward : the voter's forward and backward for that layout
    """
    layout: Callable
    votes: Callable
    votes_backward: Callable


ROUTING_DISPATCHER = {
    RoutingUnit.TOKEN: RoutingRule(token_layout, token_votes, token_votes_backward),
    RoutingUnit.SAMPLE: RoutingRule(sample_layout, sample_votes, sample_votes_backward),
}
