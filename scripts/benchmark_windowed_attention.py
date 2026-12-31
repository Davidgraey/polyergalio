"""
Times and memory-profiles WindowedLatentAttention and MultiScaleWindowAttention (MSWA-h) against full
LatentAttention (exact and blocked paths).
"""
import time

import numpy as np

from polyergalio.models.layers import LatentAttention, LatentDecoderAttention
from polyergalio.models.layers.attention.multiscale_window_attention import (
    MultiScaleWindowAttention,
    MultiScaleWindowDecoderAttention,
)
from polyergalio.models.layers.attention.windowed_attention import WindowedLatentAttention, WindowedLatentDecoderAttention
from polyergalio.profiling.profiling import Profiler

BATCH, HIDDEN, HEADS, RANK, MEMORY = 2, 256, 8, 64, 8
LENGTHS = (512, 2048)
WINDOWS = (32, 128)
DTYPE = "float32"
EXACT_LIMIT_MB = 300
REPEATS = 3
MB = 1024 ** 2


def layers(causal: bool) -> dict:
    full, windowed = (LatentDecoderAttention, WindowedLatentDecoderAttention) if causal else (LatentAttention, WindowedLatentAttention)
    built = {
        "full exact": lambda: full(HIDDEN, HEADS, RANK, memory_tokens=MEMORY),
        "full blocked 256": lambda: full(HIDDEN, HEADS, RANK, memory_tokens=MEMORY, block_size=256),
    }
    multiscale = MultiScaleWindowDecoderAttention if causal else MultiScaleWindowAttention
    for window in WINDOWS:
        built[f"windowed {window}"] = lambda window=window: windowed(HIDDEN, HEADS, RANK, window, memory_tokens=MEMORY)
    for window in WINDOWS:
        built[f"MSWA w={window}"] = lambda window=window: multiscale(HIDDEN, HEADS, window, memory_tokens=MEMORY)
    return built


def median_ms(function) -> float:
    function()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def profile(make, length: int) -> tuple:
    np.random.seed(0)
    layer = make()
    layer.recast(np.dtype(DTYPE).type)
    layer.train(True)
    data = np.random.default_rng(0).normal(size=(BATCH, length, HIDDEN)).astype(DTYPE)
    mask = np.ones((BATCH, length), dtype=DTYPE)
    mask[1, length // 2:] = 0
    gradient = np.ones_like(layer.forward(data, mask=mask))
    forward_ms = median_ms(lambda: layer.forward(data, mask=mask))
    backward_ms = median_ms(lambda: (layer.forward(data, mask=mask), layer.backward(gradient))) - forward_ms
    layer.purge()
    profiler = Profiler()
    with profiler:
        with profiler.measure("forward"):
            layer.forward(data, mask=mask)
        with profiler.measure("backward"):
            layer.backward(gradient)
    forward, backward = profiler.measurements["forward"], profiler.measurements["backward"]
    return forward_ms, backward_ms, forward.max_peak / MB, forward.net_bytes / MB, backward.max_peak / MB


def decode_profile(make, length: int) -> tuple:
    np.random.seed(0)
    layer = make()
    layer.recast(np.dtype(DTYPE).type)
    layer.eval()
    data = np.random.default_rng(0).normal(size=(BATCH, length, HIDDEN)).astype(DTYPE)
    half = length // 2

    def decode():
        layer.prefill(data[:, :half])
        for t in range(half, length):
            layer.decode_step(data[:, t])

    milliseconds = median_ms(decode) / (length - half)
    decode()
    cache = layer.latent_cache.nbytes if hasattr(layer, "latent_cache") else layer.key_cache.nbytes + layer.value_cache.nbytes
    return milliseconds, cache / BATCH / 1024


if __name__ == "__main__":
    print(f"B={BATCH}, hidden={HIDDEN}, heads={HEADS}, rank {RANK}, memory {MEMORY}, {DTYPE}, row 1 half padded")
    for causal in (False, True):
        title = "causal" if causal else "bidirectional"
        print(f"\n=== {title} ===")
        header = f"{'layer':18s}{'T':>6s}{'fwd ms':>9s}{'bwd ms':>9s}{'fwd peak MB':>13s}{'kept MB':>9s}{'bwd peak MB':>13s}"
        print(header + (f"{'ms/token':>10s}{'cache KB/seq':>14s}" if causal else ""))
        for length in LENGTHS:
            for name, make in layers(causal).items():
                exact_mb = BATCH * HEADS * length * (length + MEMORY) * np.dtype(DTYPE).itemsize / MB
                if name == "full exact" and exact_mb > EXACT_LIMIT_MB:
                    print(f"{name:18s}{length:6d}  skipped: one score matrix is {exact_mb:.0f} MB")
                    continue
                r = profile(make, length)
                line = f"{name:18s}{length:6d}{r[0]:9.1f}{r[1]:9.1f}{r[2]:13.1f}{r[3]:9.1f}{r[4]:13.1f}"
                if causal:
                    milliseconds, cache_kb = decode_profile(make, length)
                    line += f"{milliseconds:10.2f}{cache_kb:14.1f}"
                print(line, flush=True)
