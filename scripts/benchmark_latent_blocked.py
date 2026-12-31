"""
Times and memory-profiles LatentAttention's exact full-matrix path against its blocked (FlashAttention-style) path.
"""
import time

import numpy as np

from polyergalio.models.layers import LatentAttention, LatentDecoderAttention
from polyergalio.profiling.profiling import Profiler

BATCH, HIDDEN, HEADS, RANK = 2, 256, 8, 64
LENGTHS = (256, 1024, 2048, 4096)
BLOCKS = (None, 128, 256, 512)
DTYPES = ("float32", "float64")
LAYERS = {"bidirectional": LatentAttention, "causal": LatentDecoderAttention}
REPEATS = 3
EXACT_LIMIT_MB = 300

MB = 1024 ** 2


def build(cls, block, dtype):
    np.random.seed(0)
    layer = cls(HIDDEN, HEADS, RANK, block_size=block)
    if dtype == "float32":
        layer.recast(np.float32)
    layer.train(True)
    return layer


def median_ms(function):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def profile(cls, length, block, dtype):
    data = np.random.default_rng(0).normal(size=(BATCH, length, HIDDEN)).astype(dtype)
    mask = np.ones((BATCH, length), dtype=dtype)
    mask[1, length // 2:] = 0
    layer = build(cls, block, dtype)
    gradient = np.ones_like(layer.forward(data, mask=mask))
    layer.backward(gradient)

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


def exact_probability_mb(length, dtype):
    return BATCH * HEADS * length * length * np.dtype(dtype).itemsize / MB


if __name__ == "__main__":
    print(f"B={BATCH}, hidden={HIDDEN}, heads={HEADS} of {HIDDEN // HEADS}, kv/query rank {RANK}, row 1 half padded")
    print(f"{'layer':14s}{'T':>6s}{'dtype':>9s}{'block':>7s}{'fwd ms':>10s}{'bwd ms':>10s}{'fwd peak MB':>13s}{'kept MB':>10s}{'bwd peak MB':>13s}")
    for name, cls in LAYERS.items():
        for length in LENGTHS:
            for dtype in DTYPES:
                for block in BLOCKS:
                    label = "exact" if block is None else str(block)
                    if block is None and exact_probability_mb(length, dtype) > EXACT_LIMIT_MB:
                        print(f"{name:14s}{length:6d}{dtype:>9s}{label:>7s}  skipped: one T x T array is "
                              f"{exact_probability_mb(length, dtype):.0f} MB", flush=True)
                        continue
                    if block is not None and block >= length:
                        continue
                    forward_ms, backward_ms, forward_peak, kept, backward_peak = profile(cls, length, block, dtype)
                    print(f"{name:14s}{length:6d}{dtype:>9s}{label:>7s}{forward_ms:10.1f}{backward_ms:10.1f}"
                          f"{forward_peak:13.1f}{kept:10.1f}{backward_peak:13.1f}", flush=True)
