"""
Polyergalio models behind the labeling tasks.

Any FittedModel, Network or Layer that maps (rows, input_width) to (rows, output_columns) works. A FittedModel is
trained with fit() and predicts probabilities. A Network or Layer is trained by backpropagation and emits logits.
"""

from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray
from polyergalio.base_model import BasalEstimator, read_serialized
from polyergalio.composite_model import Composite
from polyergalio.fitted_model import FittedModel
from polyergalio.models.activations import sigmoid, softmax
from polyergalio.models.constants import ClassificationTask
from polyergalio.models.layers import FullyConnectedLayer
from polyergalio.models.model_loss import CrossEntropyLoss
from polyergalio.models.network import Network
from polyergalio.models.optimizers import Adam
from polyergalio.models.supervised.scg_regression import GradientDescent

Estimator = BasalEstimator | Network


def objective(multi_label: bool) -> ClassificationTask:
    return ClassificationTask.MULTILABEL if multi_label else ClassificationTask.MULTINOMIAL


def build_regression(inputs: int, outputs: int, multi_label: bool) -> GradientDescent:
    return GradientDescent(task=objective(multi_label), use_elastic_reg=True, reg_lambda=0.01)


def build_network(inputs: int, outputs: int, multi_label: bool, hidden: int = 32) -> Network:
    return Network(
        [FullyConnectedLayer(inputs, hidden, "tanh"), FullyConnectedLayer(hidden, outputs, "linear", is_output=True)],
        input_shape=(inputs,),
    )


ESTIMATORS = {"Regression": build_regression, "Neural network": build_network}
FOLDS = 5


def train(model: Estimator, inputs: NDArray, targets: NDArray, multi_label: bool, steps: int = 200) -> Estimator:
    """Fit a model on (rows, features) and (rows, outputs) arrays, leaving it in inference mode."""
    if isinstance(model, FittedModel):
        model.fit(x_data=inputs, y_data=targets)
        return model.eval()
    loss, optimizer = CrossEntropyLoss(objective(multi_label)), Adam(learning_rate=0.01)
    model.train()
    for _ in range(steps):
        loss(model(inputs), targets)
        model.backward(loss.backward())
        optimizer.step(model)
    return model.eval()


def predict(model: Estimator, inputs: NDArray, multi_label: bool) -> NDArray:
    """(rows, outputs) probabilities."""
    if isinstance(model, FittedModel):
        return np.asarray(model.predict(inputs))
    return (sigmoid if multi_label else softmax)(model(inputs))


def pick_answers(scores: NDArray, multi_label: bool) -> NDArray:
    """(rows, outputs) of 0 and 1: the top answer of each row, or every one at 0.5 and above when multi-label."""
    return (scores >= 0.5).astype(float) if multi_label else np.eye(scores.shape[-1])[scores.argmax(axis=-1)]


def held_out_accuracy(build: Callable[[], Estimator], examples: list[tuple], multi_label: bool) -> Optional[tuple]:
    """
    How often a model is right about samples it was not trained on, by 5-fold cross-validation.

    Parameters
    ----------
    build : Callable
        Returns a new, untrained model.
    examples : list of tuple
        ``(inputs, targets)`` rows of each sample. The rows of one sample stay in the same fold.

    Returns
    -------
    tuple or None
        Share of rows right for the model, and for always giving the most common answer; None below 5 samples.
    """
    if len(examples) < FOLDS:
        return None
    folds = np.random.default_rng(0).permutation(len(examples)) % FOLDS
    right, guessed = [], []
    for fold in range(FOLDS):
        (inputs, targets), (unseen, truth) = (
            [np.vstack(arrays) for arrays in zip(*(example for example, own in zip(examples, folds) if keep(own)))]
            for keep in (lambda own: own != fold, lambda own: own == fold)
        )
        common = scores = np.tile(targets.mean(axis=0), (len(unseen), 1))
        if np.ptp(targets, axis=0).any():
            scores = predict(train(build(), inputs, targets, multi_label), unseen, multi_label)
        right += list((pick_answers(scores, multi_label) == truth).all(axis=-1))
        guessed += list((pick_answers(common, multi_label) == truth).all(axis=-1))
    return float(np.mean(right)), float(np.mean(guessed))


def load_estimator(path) -> Estimator:
    """Rebuild any model written by ``serialize(path)``."""
    payload = read_serialized(path)
    family = Composite if payload["type"] == Network.registry_key() else BasalEstimator
    return family.deserialize(payload)
