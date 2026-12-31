"""
Frequency Domain Attention against SPECTRE: training loss, then training and inference speed and memory.

Encoders (SpectreAttention, FDAEncoder) train on the generators' bidirectional sequence tasks; decoders
(SpectreDecoderAttention, FDADecoder) on causal ones. Every model trains with Adam on mean squared error
over identical data, for several seeds. "FDA" uses the default 32 log bands; "FDA lin" one linear band per
Spectre frequency (sequence_length // 2 + 1), which matches Spectre's parameter count. Speed and memory are measured per training step, per inference forward,
and, for decoders, per decoded token after a prefill.

Run: python profile_fda_vs_spectre.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
from NNet_spectre_latent_example import mse

from polyergalio.generators import RandomDatasetGenerator
from polyergalio.models.layers import basic_layers
from polyergalio.models.layers.attention.frequency_domain_attention import FDADecoder, FDAEncoder
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention, SpectreDecoderAttention
from polyergalio.models.optimizers import Adam
from polyergalio.profiling.profiling import Profiler

ENCODER_TASKS = {name: dict(sequence_task=name) for name in ("shift", "smooth", "mean", "similar")}
DECODER_TASKS = {
    "shift": dict(sequence_task="shift"),
    "smooth": dict(sequence_task="smooth", causal=True),
    "prefix mean": dict(sequence_task="mean", causal=True),
    "delay": dict(sequence_task="shift", lag=4),
}
SEEDS = (0, 1)
STEPS = 300
CHECKPOINTS = (50, 150, 300)
LEARNING_RATE = 3e-3
LOSS_SHAPE = dict(samples=128, length=32, hidden=16, heads=2)
SPEED_SHAPES = (dict(batch=8, length=128, hidden=64, heads=4), dict(batch=4, length=512, hidden=128, heads=8))
REPEATS = 5
MB = 1024 ** 2

ENCODERS = {
    "Spectre": lambda length, hidden, heads: SpectreAttention(length, hidden, num_heads=heads, use_wrm=False),
    "FDA": lambda length, hidden, heads: FDAEncoder(length, hidden, num_heads=heads, use_wrm=False),
    "FDA lin": lambda length, hidden, heads: FDAEncoder(
        length, hidden, num_heads=heads, num_bands=length // 2 + 1, band_spacing="linear", use_wrm=False
    ),
}
DECODERS = {
    "Spectre": lambda length, hidden, heads: SpectreDecoderAttention(length, hidden, num_heads=heads),
    "FDA": lambda length, hidden, heads: FDADecoder(length, hidden, num_heads=heads),
    "FDA lin": lambda length, hidden, heads: FDADecoder(
        length, hidden, num_heads=heads, num_bands=length // 2 + 1, band_spacing="linear"
    ),
}


def draw_set(settings: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random sequences and targets at LOSS_SHAPE for one entry of ENCODER_TASKS or DECODER_TASKS."""
    x, y, _ = RandomDatasetGenerator(random_seed=seed).generate(
        "sequence",
        num_samples=LOSS_SHAPE["samples"],
        min_seq_length=LOSS_SHAPE["length"],
        max_seq_length=LOSS_SHAPE["length"],
        num_features=LOSS_SHAPE["hidden"],
        verbose=False,
        **settings,
    )
    return x, y


def build(make, length: int, hidden: int, heads: int, seed: int):
    np.random.seed(seed)
    basic_layers.RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    return make(length, hidden, heads)


def train(layer, train_set) -> list:
    """Adam on mean squared error; loss per step."""
    x, y = train_set
    optimizer = Adam(LEARNING_RATE)
    losses = []
    layer.train()
    for _ in range(STEPS):
        layer.zero_gradients()
        difference = layer.forward(x) - y
        losses.append(float((difference ** 2).mean()))
        layer.backward(2 * difference / difference.size)
        optimizer.step(layer)
    layer.eval()
    return losses


def loss_table(models: dict, tasks: dict) -> list:
    """One row per task and model: mean over seeds of the train loss at each checkpoint and of the test loss."""
    shape = LOSS_SHAPE
    rows = []
    for task, settings in tasks.items():
        train_set = draw_set(settings, seed=100)
        test_set = draw_set(settings, seed=101)
        for name, make in models.items():
            curves, tests = [], []
            for seed in SEEDS:
                layer = build(make, shape["length"], shape["hidden"], shape["heads"], seed)
                curves.append(train(layer, train_set))
                tests.append(mse(layer, *test_set))
            curve = np.mean(curves, axis=0)
            rows.append(
                dict(task=task, model=name, parameters=int(layer.num_parameters),
                     checkpoints=[curve[step - 1] for step in CHECKPOINTS], test=float(np.mean(tests)),
                     test_spread=float(np.ptp(tests)))
            )
    return rows


def median_ms(function) -> float:
    function()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def peak_mb(function) -> float:
    profiler = Profiler()
    with profiler:
        with profiler.measure("call"):
            function()
    return profiler.measurements["call"].max_peak / MB


def speed_row(name: str, make, shape: dict, dtype: str, causal: bool) -> dict:
    """Training step, inference forward and (decoders) per-token decoding: median ms and peak MB."""
    layer = build(make, shape["length"], shape["hidden"], shape["heads"], seed=0)
    if dtype == "float32":
        layer.recast(np.float32)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(shape["batch"], shape["length"], shape["hidden"])).astype(dtype)
    y = rng.normal(size=x.shape).astype(dtype)
    optimizer = Adam(LEARNING_RATE)

    def training_step():
        layer.train()
        layer.zero_gradients()
        difference = layer.forward(x) - y
        layer.backward(2 * difference / difference.size)
        optimizer.step(layer)

    def inference():
        layer.eval()
        layer.forward(x)

    row = dict(model=name, dtype=dtype, train_ms=median_ms(training_step), train_mb=peak_mb(training_step),
               infer_ms=median_ms(inference), infer_mb=peak_mb(inference))
    if causal:
        half = shape["length"] // 2
        layer.eval()

        def decode():
            layer.prefill(x[:, :half])
            for t in range(half, shape["length"]):
                layer.decode_step(x[:, t])

        tokens = shape["length"] - half
        row.update(decode_ms=median_ms(decode) / tokens, decode_mb=peak_mb(decode))
        layer.train()
        full = layer.forward(x)
        layer.eval()
        steps = [layer.prefill(x[:, :half])] + [layer.decode_step(x[:, t]) for t in range(half, shape["length"])]
        row["decode_error"] = float(np.abs(np.stack(steps, axis=1) - full[:, half - 1:]).max())
    return row


def print_losses(title: str, rows: list) -> None:
    marks = " / ".join(f"step {step}" for step in CHECKPOINTS)
    print(f"\n=== {title}: train loss at {marks}, then test loss (mean of {len(SEEDS)} seeds, spread) ===")
    for row in rows:
        train_losses = " / ".join(f"{value:.4f}" for value in row["checkpoints"])
        print(f"{row['task']:12s}{row['model']:9s}{row['parameters']:7d} params   {train_losses}   "
              f"test {row['test']:.4f} (±{row['test_spread'] / 2:.4f})")


def print_speed(title: str, shape: dict, rows: list, causal: bool) -> None:
    print(f"\n=== {title}: B={shape['batch']}, T={shape['length']}, hidden={shape['hidden']}, heads={shape['heads']} ===")
    header = f"{'model':9s}{'dtype':>9s}{'train ms':>10s}{'train MB':>10s}{'infer ms':>10s}{'infer MB':>10s}"
    if causal:
        header += f"{'ms/token':>10s}{'decode MB':>11s}{'decode err':>12s}"
    print(header)
    for row in rows:
        line = (f"{row['model']:9s}{row['dtype']:>9s}{row['train_ms']:10.1f}{row['train_mb']:10.1f}"
                f"{row['infer_ms']:10.1f}{row['infer_mb']:10.1f}")
        if causal:
            line += f"{row['decode_ms']:10.2f}{row['decode_mb']:11.1f}{row['decode_error']:12.1e}"
        print(line, flush=True)


if __name__ == "__main__":
    print(f"cpu count {os.cpu_count()}, {STEPS} Adam steps at learning rate {LEARNING_RATE}, seeds {SEEDS}")
    print_losses("Encoders", loss_table(ENCODERS, ENCODER_TASKS))
    print_losses("Decoders", loss_table(DECODERS, DECODER_TASKS))
    for shape in SPEED_SHAPES:
        rows = [speed_row(name, make, shape, dtype, causal=False) for name, make in ENCODERS.items() for dtype in ("float32", "float64")]
        print_speed("Encoder speed and memory", shape, rows, causal=False)
        rows = [speed_row(name, make, shape, dtype, causal=True) for name, make in DECODERS.items() for dtype in ("float32", "float64")]
        print_speed("Decoder speed and memory", shape, rows, causal=True)
