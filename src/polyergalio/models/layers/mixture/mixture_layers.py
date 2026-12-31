"""
Mixture Layers - a VotingLayer weighs or gates Experts, MOEBlock combines them
MOE
"""
from dataclasses import asdict
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from polyergalio.models.layers.basic_layers import FullyConnectedLayer, Layer
from polyergalio.models.layers.mixture.mixture_configs import ExpertConfig, VotingConfig
from polyergalio.models.layers.mixture.mixture_constants import RoutingUnit, VotingActivation, VotingMode
from polyergalio.models.layers.mixture.mixture_utils import (
    ROUTING_DISPATCHER,
    VOTE_DISPATCHER,
    check_group_settings,
    check_voting_settings,
    load_balance_direction,
    normalized_votes_gradient,
    top_group_mask,
    top_k_mask,
)
from polyergalio.models.validation import check_mask_shape, check_range


# ------------- voting -------------
class VotingLayer(Layer):
    """
    Decides (based on the content) which experts are activated, and / or by how much

    Mode "weight" returns the votes themselves (weighted voting)
    Mode "gate" returns a boolean 0 / 1 per expert and trains by straight-through gradients
    An expert with a zero is off

    expert_bias steers top_k selection only and is moved by load balance, not by a loss gradient. Its steps are
        discounted by load_balancing.

    Input shape: (..., input_dim)
    Output shape: (..., num_experts)
    """
    cache_names = ("in_shape", "mask", "token_mask", "vote_sum", "output")

    def __init__(self,
                 input_dim: int,
                 num_experts: int,
                 mode: VotingMode | str = VotingMode.WEIGHT,
                 activation: VotingActivation | str = VotingActivation.SOFTMAX,
                 top_k: Optional[int] = None,
                 normalize: bool = True,
                 hidden_dim: Optional[int] = None,
                 num_groups: Optional[int] = None,
                 top_groups: Optional[int] = None,
                 load_balancing: float = 0.1,
                 ):
        """
        Parameters
        ----------
        input_dim : width of the incoming hidden state
        num_experts : one vote per expert out
        mode : "weight" for continuous votes, "gate" for a boolean pass / no-pass
        activation : "softmax" makes experts compete, "softmax_one" also lets a row vote for no expert, "sigmoid" scores
            each independently
        top_k : keep the k largest votes per row, None keeps every expert. Required by mode "gate"
        normalize : rescale the kept votes to sum to 1 per row; mode "weight" only
        hidden_dim : width of a relu hidden layer, None scores experts with a single projection
        num_groups : split the experts into this many equal groups for group-limited routing (DeepSeek-V3)
        top_groups : groups each row may route into, ranked by the sum of each group's 2 highest scores
        load_balancing : fraction of the optimizer's step applied to expert_bias; 0 turns balancing off
        """
        super().__init__()
        mode, activation = VotingMode(mode), VotingActivation(activation)
        check_voting_settings(num_experts, mode, activation, top_k, normalize, load_balancing)
        if num_groups is not None:
            check_group_settings(num_experts, top_k, num_groups, top_groups)
        elif top_groups is not None:
            raise ValueError("top_groups needs num_groups")

        self.input_dim = input_dim
        self.num_experts = num_experts
        self.mode = mode
        self.activation = activation
        self.top_k = top_k
        self.normalize = normalize
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.top_groups = top_groups
        self.load_balancing = load_balancing
        self.declare_shapes(inputs=((input_dim,),), outputs=((num_experts,),))

        self.expert_bias = np.zeros(num_experts)
        self.hidden_projection = None
        if hidden_dim is not None:
            self.hidden_projection = FullyConnectedLayer(
                input_dimension=input_dim, output_dimension=hidden_dim, activation_type="relu"
            )
        self.vote_projection = FullyConnectedLayer(
            input_dimension=hidden_dim or input_dim,
            output_dimension=num_experts,
            activation_type=activation.value,
            is_output=True,
        )
        hidden_names = () if hidden_dim is None else ("hidden_projection",)
        self.parameter_names = ("expert_bias",) + hidden_names + ("vote_projection",)
        self.zero_gradients()

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        incoming_x : (..., input_dim), any number of leading batch / sequence axes
        mask : (...,) matching incoming_x's leading axes, 1 for a real token and 0 for padding; padding is left out
            of the load balance

        Returns
        -------
        (..., num_experts) one weight or 0 / 1 per expert
        """
        in_shape = incoming_x.shape
        check_mask_shape(mask, in_shape[:-1])

        rows = incoming_x.reshape(-1, self.input_dim)
        if self.hidden_projection is not None:
            rows = self.hidden_projection(rows)
        votes = self.vote_projection(rows)

        chosen = self.select_experts(votes)
        output, vote_sum = VOTE_DISPATCHER[self.mode](votes, chosen, self.normalize)

        if self.training:
            self.in_shape = in_shape
            self.mask = chosen
            self.token_mask = None if mask is None else mask.reshape(-1)
            self.vote_sum = vote_sum
            self.output = None if vote_sum is None else output
        return output.reshape(in_shape[:-1] + (self.num_experts,))

    def backward(self, incoming_grad: NDArray) -> NDArray:
        # keep recast
        balance = load_balance_direction(self.mask, self.token_mask).astype(self.expert_bias.dtype)
        self.accumulate_gradient("expert_bias", -balance)

        grad = incoming_grad.reshape(-1, self.num_experts)
        if self.vote_sum is not None:
            grad = normalized_votes_gradient(grad, self.output, self.vote_sum)
        grad = self.vote_projection.backward(grad * self.mask)
        if self.hidden_projection is not None:
            grad = self.hidden_projection.backward(grad)
        return grad.reshape(self.in_shape)

    def update_weights(self, **gradients) -> None:
        """
        Discount the expert_bias step by load_balancing. Applied to the step and not the gradient, which an adaptive
        optimizer would rescale.
        """
        bias_step = gradients.get("gradient_expert_bias")
        if bias_step is not None:
            gradients["gradient_expert_bias"] = self.load_balancing * bias_step
        super().update_weights(**gradients)

    def select_experts(self, votes: NDArray) -> NDArray:
        """
        (rows, num_experts) bool mask of the top_k experts per row, ranked on votes + expert_bias; all True without
        top_k. With num_groups set, only experts inside each row's top_groups groups are eligible.
        """
        if self.top_k is None:
            return np.ones(votes.shape, dtype=bool)

        scores = votes + self.expert_bias
        if self.num_groups is not None:
            scores = np.where(top_group_mask(scores, self.num_groups, self.top_groups), scores, -np.inf)
        return top_k_mask(scores, self.top_k)

    def __str__(self):
        routing = "dense over" if self.top_k is None else f"top {self.top_k} of"
        return (
            f"VotingLayer, {self.activation.value} {self.mode.value}, {routing} "
            f"{self.num_experts} experts on input width {self.input_dim}"
        )

    def __repr__(self):
        return self.__str__()


# ------------- experts -------------
class Expert(Layer):
    """
    Feed-forward expert - projects up to a hidden state of upscale_dim with nonlinear activation then back down with
        linear forward

    Input shape: (..., input_dim)
    Projected shape: (..., upscale_dim)
    Output shape: (..., output_dim)
    """
    parameter_names = ("gate_proj", "up_proj", "down_proj")
    cache_names = ("gated", "up")

    def __init__(self,
                 input_dim: int,
                 upscale_dim: int,
                 output_dim: int,
                 activation_type: str = "swish",
                 ):
        """
        Parameters
        ----------
        input_dim : width of the incoming hidden state
        upscale_dim : width of the gated projection
        output_dim : width of the outgoing hidden state
        activation_type : Nonlinear activation on the gate projection
        """
        super().__init__()
        self.input_dim = input_dim
        self.upscale_dim = upscale_dim
        self.output_dim = output_dim
        self.activation_type = activation_type
        self.declare_shapes(inputs=((input_dim,),), outputs=((output_dim,),))

        self.gate_proj = FullyConnectedLayer(
            input_dimension=input_dim, output_dimension=upscale_dim, activation_type=activation_type
        )
        self.up_proj = FullyConnectedLayer(
            input_dimension=input_dim, output_dimension=upscale_dim, activation_type="linear"
        )
        self.down_proj = FullyConnectedLayer(
            input_dimension=upscale_dim, output_dimension=output_dim, activation_type="linear"
        )

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """mask : unused here but kept for api consistency"""
        gated = self.gate_proj(incoming_x)
        up = self.up_proj(incoming_x)
        if self.training:
            self.gated, self.up = gated, up
        return self.down_proj(gated * up)

    def backward(self, incoming_grad: NDArray) -> NDArray:
        grad_product = self.down_proj.backward(incoming_grad)
        return self.gate_proj.backward(grad_product * self.up) + self.up_proj.backward(
            grad_product * self.gated
        )

    def __str__(self):
        return (
            f"Expert, {self.activation_type}-gate, "
            f"{self.input_dim} -> {self.upscale_dim} -> {self.output_dim}"
        )

    def __repr__(self):
        return self.__str__()


# ------------- mixture -------------
class MOEBlock(Layer):
    """
    Voter -> experts -> output:

        output = sum(shared experts(x)) + routed_scaling * sum_i vote_i(x) * expert_i(x)

    The voter and experts are built here from their configs, every expert alike. An expert runs only on the rows that
    voted for it, and padded positions get nothing from the routed experts.

    An expert whose vote is zero is off for that row

    DeepSeek-V3 is VotingConfig(activation="sigmoid", top_k=2) or more, plus shared experts.

    The layers are held as voter, expert_1.. and shared_1.., which are the parameter names.

    Input shape: (..., input_dim)
    Output shape: (..., output_dim)
    """
    cache_names = ("in_shape", "vote_shape", "votes", "position_mask", "expert_rows", "expert_outputs")

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_experts: int,
                 expert_config: ExpertConfig,
                 voting_config: Optional[VotingConfig] = None,
                 num_shared_experts: int = 0,
                 routed_scaling: float = 2.5,
                 route_by: RoutingUnit | str = RoutingUnit.TOKEN,
                 ):
        """
        Parameters
        ----------
        input_dim : width of the incoming hidden state
        output_dim : width of the outgoing hidden state
        num_experts : routed experts, one vote each
        expert_config : settings of every expert, routed and shared
        voting_config : settings of the voter that weighs or gates the routed experts, a dense softmax vote if None
        num_shared_experts : experts every token passes through
        routed_scaling : multiplier on the routed experts' combined output (2.5 as weighting)
            1 / top_k averages the experts of a gate
        route_by : "token" votes on every position.
                   "sample" votes once per entry of axis 0, on the mean over the axes between it and the last, and
                    sends the whole sample through the same experts
        """
        super().__init__()
        check_range("num_experts", num_experts, 1)
        check_range("num_shared_experts", num_shared_experts, 0)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.expert_config = expert_config
        self.voting_config = voting_config or VotingConfig()
        self.num_shared_experts = num_shared_experts
        self.routed_scaling = routed_scaling
        self.route_by = RoutingUnit(route_by)
        self.declare_shapes(inputs=((input_dim,),), outputs=((output_dim,),))

        self.voter = VotingLayer(input_dim, num_experts, **asdict(self.voting_config))
        self.pooling = PoolingLayer()
        names = self.expert_names + self.shared_names
        for name in names:
            setattr(self, name, Expert(input_dim, output_dim=output_dim, **asdict(expert_config)))
        self.parameter_names = ("voter",) + names
        self.zero_gradients()

    @property
    def expert_names(self) -> tuple[str, ...]:
        return tuple(f"expert_{n}" for n in range(1, self.num_experts + 1))

    @property
    def shared_names(self) -> tuple[str, ...]:
        return tuple(f"shared_{n}" for n in range(1, self.num_shared_experts + 1))

    @property
    def experts(self) -> list[Expert]:
        return [getattr(self, name) for name in self.expert_names]

    @property
    def shared_experts(self) -> list[Expert]:
        return [getattr(self, name) for name in self.shared_names]

    def forward(self, hidden_state: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        Parameters
        ----------
        hidden_state : (..., input_dim), any number of leading batch / sequence axes
        mask : (...,) matching hidden_state's leading axes, 1 for a real token and 0 for padding

        Returns
        -------
        (..., output_dim)
        """
        in_shape = hidden_state.shape
        check_mask_shape(mask, in_shape[:-1])
        routing = ROUTING_DISPATCHER[self.route_by]
        layout = routing.layout(in_shape[:-1])
        rows = hidden_state.reshape(layout + (self.input_dim,))
        position_mask = np.ones(layout, dtype=bool) if mask is None else mask.reshape(layout).astype(bool)

        raw_votes = routing.votes(self.voter, self.pooling, hidden_state, mask)
        votes = raw_votes.reshape(-1, self.num_experts)
        routed = (votes != 0) & position_mask.any(axis=1, keepdims=True)

        output = np.zeros(layout + (self.output_dim,), dtype=hidden_state.dtype)
        for expert in self.shared_experts:
            output += expert(hidden_state).reshape(output.shape)

        expert_rows, expert_outputs = [], []
        for e, expert in enumerate(self.experts):
            chosen = np.flatnonzero(routed[:, e])
            expert_out = None
            if chosen.size:
                expert_out = expert(rows[chosen]) * position_mask[chosen, :, None]
                output[chosen] += self.routed_scaling * votes[chosen, e, None, None] * expert_out
            expert_rows.append(chosen)
            expert_outputs.append(expert_out)

        if self.training:
            self.in_shape, self.vote_shape, self.votes = in_shape, raw_votes.shape, votes
            self.position_mask, self.expert_rows, self.expert_outputs = position_mask, expert_rows, expert_outputs
        return output.reshape(in_shape[:-1] + (self.output_dim,))

    def backward(self, incoming_grad: NDArray) -> NDArray:
        grad_rows = incoming_grad.reshape(self.position_mask.shape + (self.output_dim,))
        grad_input = np.zeros(self.position_mask.shape + (self.input_dim,), dtype=grad_rows.dtype)

        for expert in self.shared_experts:
            grad_input += expert.backward(incoming_grad).reshape(grad_input.shape)

        vote_grad = np.zeros_like(self.votes)
        for e, expert in enumerate(self.experts):
            chosen, expert_out = self.expert_rows[e], self.expert_outputs[e]
            if not chosen.size:
                continue
            upstream = self.routed_scaling * grad_rows[chosen] * self.position_mask[chosen, :, None]
            grad_input[chosen] += expert.backward(self.votes[chosen, e, None, None] * upstream)
            vote_grad[chosen, e] = np.sum(upstream * expert_out, axis=(1, 2))

        grad_voter = ROUTING_DISPATCHER[self.route_by].votes_backward(
            self.voter, self.pooling, vote_grad.reshape(self.vote_shape)
        )
        return (grad_input + grad_voter.reshape(grad_input.shape)).reshape(self.in_shape)

    def __str__(self):
        return (
            f"MOEBlock, {self.num_shared_experts} shared + {self.num_experts} routed experts by "
            f"{self.route_by.value}, {self.input_dim} -> {self.output_dim}, voter: {self.voter}"
        )

    def __repr__(self):
        return self.__str__()


# ------------- pooling -------------
class PoolingLayer(Layer):
    """
    Mean pooling layer to compute the average across the "sequence" dimension axis[1]

    Input shape: (batch, sequence, hidden)
    Output shape: (batch, 1, hidden)
    """

    preserves_shape = False
    consumes_mask = True
    cache_names = ("in_shape", "weights", "counts", "output")

    def __init__(self):
        super().__init__()
        self.declare_shapes(inputs=((None, None, None),), outputs=((None, 1, None),))

    def forward(self, incoming_x: NDArray, mask: Optional[NDArray] = None) -> NDArray:
        """
        mask : (batch, sequence), 1 for a real position and 0 for padding
        """
        check_mask_shape(mask, incoming_x.shape[:2])
        weights, counts = None, None
        if mask is None:
            self.output = incoming_x.mean(axis=1, keepdims=True)
        else:
            weights = mask[..., None].astype(incoming_x.dtype)
            counts = np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
            self.output = (incoming_x * weights).sum(axis=1, keepdims=True) / counts
        if self.training:
            self.in_shape, self.weights, self.counts = incoming_x.shape, weights, counts
        return self.output

    def backward(self, incoming_grad: NDArray) -> NDArray:
        if self.in_shape is None:
            return incoming_grad

        if self.counts is None:
            return np.broadcast_to(incoming_grad / self.in_shape[1], self.in_shape).copy()

        return np.broadcast_to(incoming_grad / self.counts, self.in_shape) * self.weights

    def __str__(self):
        return "Layer of Sequence Mean Pooling (avg over sequence)"

    def __repr__(self):
        return self.__str__()
