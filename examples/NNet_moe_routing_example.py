"""
Mixture-of-experts routing examples: token- and sample-driven, each with both voting modes.

    TextEmbedding -> MOEBlock -> FullyConnectedLayer classifier

Token-driven (route_by="token"): a substitution cipher. A token's own content decides its answer, so every position
votes for its own experts.

Sample-driven (route_by="sample"): several ciphers, and a key token at the front of each sequence says which one
applies. One vote on the pooled sequence sends every token of the sample through the same experts. Nothing else in the
network mixes positions, so the vote is the only path from the key to the other tokens.

Voting modes: "weight" scales each chosen expert by its vote, "gate" switches experts fully on or off.

LOAD_BALANCING discounts the steps that even out expert load. At 1.0 they are large enough to keep switching a gated
expert on and off near a tie.

Figures, per routing unit and voting mode
    routing : how often each expert is used, which labels it serves, and the load-balancing bias over training
    ablation : held-out accuracy per label with one expert silenced. Routing shows where the votes go; this shows what
        each expert knows. In the sample task each cipher ends up with an expert it cannot do without; in the token task
        the embedding and the shared expert nearly suffice, so no routed expert is missed

Run: python NNet_moe_routing_example.py
"""
from typing import NamedTuple, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from example_utilities import seed_layers, show_figures
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_utilities import token_accuracy
from polyergalio.models.constants import PAD_ID, TOKEN_OFFSET
from polyergalio.models.layers.embedding.embedding import TextEmbedding
from polyergalio.models.layers.basic_layers import FullyConnectedLayer
from polyergalio.models.layers.mixture.mixture_configs import ExpertConfig, VotingConfig
from polyergalio.models.layers.mixture.mixture_constants import RoutingUnit, VotingMode
from polyergalio.models.layers.mixture.mixture_layers import MOEBlock
from polyergalio.models.model_loss import SparseCrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.visuals.nnet_visuals import plot_expert_routing
from polyergalio.visuals.figure_utils import colour_scale
from polyergalio.visuals.visuals_constants import FULL_WIDTH

NUM_SAMPLES = 2000
NUM_TRAIN = 1600
VOCAB_SIZE = 8
MIN_LENGTH = 4
MAX_LENGTH = 8
NUM_CIPHERS = 4
NUM_TOKENS = TOKEN_OFFSET + VOCAB_SIZE + NUM_CIPHERS

HIDDEN_DIM = 24
NUM_EXPERTS = 4
NUM_SHARED_EXPERTS = 1
TOP_K = 2
LOAD_BALANCING = 0.1

LEARNING_RATE = 5e-3
BATCH_SIZE = 128
TRAIN_STEPS = 600
PRINT_EVERY = 200
SEED = 0


class SequenceData(NamedTuple):
    """
    inputs, targets : (samples, positions) token ids
    padding_mask : True for a real token
    scored : True where the prediction counts
    labels : what routing is reported by; (samples, positions), or (samples,) for one label per sample
    label_names : display name per label
    """
    inputs: NDArray
    targets: NDArray
    padding_mask: NDArray
    scored: NDArray
    labels: NDArray
    label_names: list[str]

    def rows(self, chosen) -> "SequenceData":
        return SequenceData(*(values[chosen] for values in self[:-1]), self.label_names)


def token_task() -> SequenceData:
    """One cipher: each token maps to its substitute."""
    inputs, targets, meta = RandomDatasetGenerator(random_seed=SEED).generate(
        "sequence",
        sequence_task="cipher",
        num_samples=NUM_SAMPLES,
        vocab_size=VOCAB_SIZE,
        min_seq_length=MIN_LENGTH,
        max_seq_length=MAX_LENGTH,
        verbose=False,
    )
    mask = meta["padding_mask"]
    return SequenceData(inputs, targets, mask, mask, inputs - TOKEN_OFFSET,
                        [f"token {n}" for n in range(VOCAB_SIZE)])


def sample_task() -> SequenceData:
    """Several ciphers: a key token in front of each sequence names the one to apply."""
    inputs, targets, meta = RandomDatasetGenerator(random_seed=SEED).generate(
        "sequence",
        sequence_task="keyed_cipher",
        lag=0,
        num_keys=NUM_CIPHERS,
        num_samples=NUM_SAMPLES,
        vocab_size=VOCAB_SIZE,
        min_seq_length=MIN_LENGTH + 1,
        max_seq_length=MAX_LENGTH + 1,
        verbose=False,
    )
    return SequenceData(inputs, targets, meta["padding_mask"], meta["scored"], meta["keys"],
                        [f"cipher {n}" for n in range(NUM_CIPHERS)])


def build_network(route_by: str, mode: str) -> Network:
    """
    TextEmbedding -> MOEBlock -> FullyConnectedLayer classifier.

    Parameters
    ----------
    route_by : "token" or "sample", see MOEBlock
    mode : "weight" or "gate", see VotingConfig

    Returns
    -------
    Network mapping token ids to (samples, positions, NUM_TOKENS) logits
    """
    # weights already sum to 1, gates sum to TOP_K
    routed_scaling = 1.0 / TOP_K if mode == "gate" else 1.0
    mixture = MOEBlock(
        input_dim=HIDDEN_DIM,
        output_dim=HIDDEN_DIM,
        num_experts=NUM_EXPERTS,
        expert_config=ExpertConfig(upscale_dim=2 * HIDDEN_DIM),
        voting_config=VotingConfig(mode=mode, activation="sigmoid", top_k=TOP_K, load_balancing=LOAD_BALANCING),
        num_shared_experts=NUM_SHARED_EXPERTS,
        routed_scaling=routed_scaling,
        route_by=route_by,
    )

    net = Network(name=f"moe_{route_by}_{mode}")
    embedded = net.connect(TextEmbedding(NUM_TOKENS, HIDDEN_DIM, padding_idx=PAD_ID), net.input, name="embedding")
    mixed = net.connect(mixture, embedded, name="moe")
    net.output = net.connect(
        FullyConnectedLayer(HIDDEN_DIM, NUM_TOKENS, activation_type="linear", is_output=True),
        mixed,
        name="classifier",
    )
    return net


def accuracy(logits: NDArray, targets: NDArray, mask: Optional[NDArray] = None) -> float:
    """Fraction of unmasked entries whose argmax logit matches the target."""
    return token_accuracy(np.argmax(logits, axis=-1), targets, mask)


def train(net: Network, data: SequenceData) -> dict:
    """
    Minibatch training on masked cross-entropy.

    Returns
    -------
    "loss" : per-step loss; "expert_bias" : (steps, NUM_EXPERTS) the voter's load-balancing bias after each step
    """
    rng = np.random.default_rng(SEED)
    loss_fn = SparseCrossEntropyLoss()
    optimizer = Adam(LEARNING_RATE)
    voter = net.node("moe").layer.voter
    losses, biases = [], []
    net.train()
    for step in range(TRAIN_STEPS):
        batch = data.rows(rng.integers(len(data.inputs), size=BATCH_SIZE))
        net.zero_gradients()
        loss = loss_fn(net.forward(batch.inputs, mask=batch.padding_mask), batch.targets, mask=batch.scored)
        net.backward(loss_fn.backward())
        optimizer.step(net)
        losses.append(float(loss))
        biases.append(voter.expert_bias.copy())
        if step % PRINT_EVERY == 0:
            print(f"  step {step:4d}  loss {loss:.4f}")
    return {"loss": losses, "expert_bias": np.array(biases)}


def routing_rows(net: Network, data: SequenceData) -> tuple[NDArray, NDArray, NDArray]:
    """
    One training-mode forward, read back per routed row: a position for route_by="token", a sequence for "sample".

    Returns
    -------
    chosen : (rows, NUM_EXPERTS) bool, the experts each row was sent to
    shares : (rows, NUM_EXPERTS) share of the routed output each expert carries
    labels : (rows,) the row's label, -1 for padding positions
    """
    moe = net.node("moe").layer
    net.train()
    net.forward(data.inputs, mask=data.padding_mask)
    shares = moe.routed_scaling * moe.votes
    labels = data.labels.reshape(-1)
    if moe.route_by is RoutingUnit.TOKEN:
        labels = np.where(data.padding_mask.reshape(-1), labels, -1)
    return moe.voter.mask.reshape(shares.shape), shares, labels


def print_routing(net: Network, data: SequenceData) -> None:
    """Share of the routed output each expert carries, one row per label."""
    _, shares, labels = routing_rows(net, data)

    print("  expert share by label:")
    for label, name in enumerate(data.label_names):
        row = shares[labels == label].mean(axis=0)
        print(f"    {name:9s} " + "  ".join(f"{share:.2f}" for share in row))


def accuracy_by_label(net: Network, data: SequenceData) -> NDArray:
    """(labels,) share of scored positions answered correctly, for each routing label."""
    net.eval()
    predicted = np.argmax(net.forward(data.inputs, mask=data.padding_mask), axis=-1)
    labels = data.labels if data.labels.ndim == 2 else np.broadcast_to(data.labels[:, None], data.inputs.shape)
    correct = predicted == data.targets
    return np.array([correct[data.scored & (labels == label)].mean() for label in range(len(data.label_names))])


def ablate_experts(net: Network, data: SequenceData) -> dict[str, NDArray]:
    """Accuracy per label as trained, then with each expert's output silenced in turn."""
    moe = net.node("moe").layer
    results = {"none": accuracy_by_label(net, data)}
    named = {f"expert {n}": expert for n, expert in enumerate(moe.experts)}
    named.update({f"shared {n}": expert for n, expert in enumerate(moe.shared_experts)})
    for name, expert in named.items():
        output = expert.down_proj
        weights, bias = output.weights, output.bias
        output.weights, output.bias = np.zeros_like(weights), np.zeros_like(bias)
        results[name] = accuracy_by_label(net, data)
        output.weights, output.bias = weights, bias
    return results


def plot_ablation(results: dict[str, NDArray], label_names: list[str], title: str = "") -> Figure:
    """Labels against the expert silenced; the first column is the network as trained."""
    table = np.stack(list(results.values()), axis=1)
    figure, axis = plt.subplots(figsize=(min(3 + table.shape[1], FULL_WIDTH), 1.8 + 0.42 * table.shape[0]))
    image = axis.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for label, silenced in np.ndindex(table.shape):
        axis.text(silenced, label, f"{table[label, silenced]:.2f}", ha="center", va="center",
                  color="white" if table[label, silenced] > 0.6 else "black")
    axis.set_xticks(range(table.shape[1]), list(results))
    axis.set_yticks(range(table.shape[0]), label_names)
    axis.set(xlabel="expert silenced", title=title or "Accuracy with one expert silenced")
    colour_scale(figure, image, axis, "accuracy")
    return figure


def draw_routing(net: Network, data: SequenceData, history: dict, title: str) -> Figure:
    chosen, shares, labels = routing_rows(net, data)
    real = labels >= 0
    figure = plot_expert_routing(
        chosen[real], shares[real], labels=labels[real], label_names=data.label_names, bias_history=history["expert_bias"],
        top_k=TOP_K,
    )
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def run_example(route_by: str, mode: str, data: SequenceData) -> dict:
    """
    Train one network, then report its accuracy, its routing and what each expert contributes, on held-out sequences.

    Returns
    -------
    dict of net, history, accuracy, ablation, and the routing and ablation figures
    """
    print(f"\nroute_by={route_by!r}, mode={mode!r}")
    training, held_out = data.rows(slice(NUM_TRAIN)), data.rows(slice(NUM_TRAIN, None))
    net = build_network(route_by, mode)
    history = train(net, training)

    net.eval()
    logits = net.forward(held_out.inputs, mask=held_out.padding_mask)
    score = accuracy(logits, held_out.targets, held_out.scored)
    print(f"  held-out accuracy: {score:.3f}")
    print_routing(net, held_out)
    ablation = ablate_experts(net, held_out)
    title = f"routed by {route_by}, votes as {mode}s; held-out accuracy {score:.3f}"
    return dict(net=net, history=history, accuracy=score, ablation=ablation, routing_figure=draw_routing(net, held_out, history, title),
                ablation_figure=plot_ablation(ablation, data.label_names, title))


def main():
    seed_layers(SEED)
    tasks = {"token": token_task(), "sample": sample_task()}
    results = {
        (route_by, mode): run_example(route_by, mode, data)
        for route_by, data in tasks.items()
        for mode in (member.value for member in VotingMode)
    }
    print("\nheld-out accuracy")
    figures = {}
    for (route_by, mode), result in results.items():
        print(f"  {route_by:6s} {mode:6s} {result['accuracy']:.3f}")
        figures[f"{route_by}_{mode}_routing"] = result["routing_figure"]
        figures[f"{route_by}_{mode}_ablation"] = result["ablation_figure"]
    show_figures("moe_routing", figures)


if __name__ == "__main__":
    main()
