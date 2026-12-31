"""
Times and memory-profiles the FFT-mixing layers (Spectre family, FourierAttention) across FFT worker counts.
"""
import os
import time

import numpy as np

from polyergalio.models.layers.fft_layers import FourierAttention
from polyergalio.models.layers.attention.frequency_domain_attention import FDADecoder, FDAEncoder
from polyergalio.models.layers.attention.spectre_latent_layers import SpectreBottleneckBlock, SpectreLatentAttention
from polyergalio.models.layers.attention.spectre_layers import SpectreAttention, SpectreDecoderAttention, SpectrePooledAttention
from polyergalio.profiling.profiling import Profiler

try:
    from polyergalio.models import fft_utilities
    WORKERS = sorted({1, 2, os.cpu_count() or 1})
except ImportError:
    fft_utilities = None
    WORKERS = (None,)

BATCH, LENGTH, HIDDEN, HEADS = 4, 512, 512, 8
DTYPES = ("float32", "float64")
REPEATS = 3
MB = 1024 ** 2

LAYERS = {
    "Spectre": lambda: SpectreAttention(LENGTH, HIDDEN, HEADS, memory_tokens=8, use_wrm=False),
    "Spectre+WRM": lambda: SpectreAttention(LENGTH, HIDDEN, HEADS, memory_tokens=8, use_wrm=True),
    "SpectreDecoder c=16": lambda: SpectreDecoderAttention(LENGTH, HIDDEN, HEADS, chunk_size=16),
    "FDAEncoder": lambda: FDAEncoder(LENGTH, HIDDEN, HEADS, memory_tokens=8, use_wrm=False),
    "FDADecoder c=16": lambda: FDADecoder(LENGTH, HIDDEN, HEADS, chunk_size=16),
    "SpectrePooled K=4": lambda: SpectrePooledAttention(LENGTH, HIDDEN, HEADS, memory_tokens=8, num_latent_projections=4),
    "SpectreLatent": lambda: SpectreLatentAttention(LENGTH, HIDDEN, HEADS, query_rank=64, value_rank=64, use_wrm=False),
    "Bottleneck p=1": lambda: SpectreBottleneckBlock(LENGTH, HIDDEN, 1, rank=64, num_heads=HEADS),
    "Bottleneck p=4": lambda: SpectreBottleneckBlock(LENGTH, HIDDEN, 4, rank=64, num_heads=HEADS),
    "Bottleneck p=16": lambda: SpectreBottleneckBlock(LENGTH, HIDDEN, 16, rank=64, num_heads=HEADS),
    "Bottleneck p=4 tokens": lambda: SpectreBottleneckBlock(LENGTH, HIDDEN, 4, rank=64, num_heads=HEADS, expand=False),
    "Fourier 2d": lambda: FourierAttention(HIDDEN, HIDDEN, use_2d=True),
    "Fourier 1d": lambda: FourierAttention(HIDDEN, HIDDEN, use_2d=False),
}


def median_ms(function):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def profile(make, dtype):
    np.random.seed(0)
    layer = make()
    if dtype == "float32":
        layer.recast(np.float32)
    layer.train(True)
    data = np.random.default_rng(0).normal(size=(BATCH, LENGTH, HIDDEN)).astype(dtype)
    kwargs = {} if isinstance(layer, FourierAttention) else {"mask": np.ones((BATCH, LENGTH), dtype=dtype)}
    gradient = np.ones_like(layer.forward(data, **kwargs))
    layer.backward(gradient)

    forward_ms = median_ms(lambda: layer.forward(data, **kwargs))
    backward_ms = median_ms(lambda: (layer.forward(data, **kwargs), layer.backward(gradient))) - forward_ms

    layer.purge()
    profiler = Profiler()
    with profiler:
        with profiler.measure("forward"):
            layer.forward(data, **kwargs)
        with profiler.measure("backward"):
            layer.backward(gradient)
    forward, backward = profiler.measurements["forward"], profiler.measurements["backward"]
    return forward_ms, backward_ms, forward.max_peak / MB, forward.net_bytes / MB, backward.max_peak / MB


if __name__ == "__main__":
    print(f"B={BATCH}, T={LENGTH}, hidden={HIDDEN}, heads={HEADS}, cpu count {os.cpu_count()}")
    print(f"{'layer':22s}{'dtype':>9s}{'workers':>9s}{'fwd ms':>10s}{'bwd ms':>10s}{'fwd peak MB':>13s}{'kept MB':>10s}{'bwd peak MB':>13s}")
    for name, make in LAYERS.items():
        for dtype in DTYPES:
            for workers in WORKERS:
                if fft_utilities is not None:
                    fft_utilities.set_fft_workers(workers)
                forward_ms, backward_ms, forward_peak, kept, backward_peak = profile(make, dtype)
                label = "numpy" if workers is None else str(workers)
                print(f"{name:22s}{dtype:>9s}{label:>9s}{forward_ms:10.1f}{backward_ms:10.1f}"
                      f"{forward_peak:13.1f}{kept:10.1f}{backward_peak:13.1f}", flush=True)
