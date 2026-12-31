"""
Adversarial augmentation ------------------------
Waveform perturbations: shift, stretch, pitch, compress and noise.
"""
import types
from functools import partial
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import istft, resample, stft

from polyergalio.models.constants import EPSILON


class SignalAugmentation:
    def __init__(self,
                 time_shift_ranges: tuple[float, float] = (20, 500),
                 time_stretch_rate: tuple[float, float] = (0.5, 1.5),
                 semitone_shift: tuple[float, float] = (-5, 5),
                 compress_dynamics: tuple[float, float] = (0.5, 0.9),
                 noise_db: tuple[float, float] = (30, 80),
                 hum_fundametnal: tuple[float, float] = (50, 60),
                 seed: Optional[int] = 2
                 ):
        self.time_shift_ranges = time_shift_ranges
        self.time_stretch_rate = time_stretch_rate
        self.semitone_shift = semitone_shift
        self.compress_dynamics = compress_dynamics
        self.noise_db = noise_db
        self.hum_fundamental = hum_fundametnal

        self.RNG = np.random.default_rng(seed)
        
        self.possible = (
            partial(
                time_shift,
                shift_samples=lambda: self.RNG.uniform(
                    time_shift_ranges[0], time_shift_ranges[1]
                ),
                rng=self.RNG,
            ),
            partial(
                time_stretch,
                rate=lambda: self.RNG.uniform(
                    time_stretch_rate[0], time_stretch_rate[1]
                ),
                rng=self.RNG,
            ),
            partial(
                pitch_shift,
                semitones=lambda: self.RNG.uniform(
                    semitone_shift[0], semitone_shift[1]
                ),
                rng=self.RNG,
            ),
            partial(
                compress_amplitude,
                threshold=lambda: self.RNG.uniform(
                    compress_dynamics[0], compress_dynamics[1]
                ),
                ratio=lambda: self.RNG.uniform(1, 3),
                rng=self.RNG,
            ),
            partial(
                add_white_noise,
                snr_db=lambda: self.RNG.uniform(noise_db[0], noise_db[1]),
                rng=self.RNG,
            ),
            partial(
                add_shaped_noise,
                snr_db=lambda: self.RNG.uniform(noise_db[0], noise_db[1]),
                spectral_exponent=self.RNG.uniform(0.5, 5),
                rng=self.RNG,
            ),
            partial(
                add_cycle_hum,
                snr_db=lambda: self.RNG.uniform(noise_db[0], noise_db[1]),
                hum_frequency=lambda: self.RNG.uniform(
                    hum_fundametnal[0], hum_fundametnal[1]
                ),
                rng=self.RNG,
            ),
        )

    def augment(self, waveform: NDArray, sample_rate: int, max_interventions: int = 5):
        if waveform.ndim == 2:
            num_samples = waveform.shape[-1]
        else:
            num_samples = waveform.shape[0]
        _waveform = waveform.copy()
        interventions = min(len(self.possible),  self.RNG.integers(1, max_interventions))
        
        to_run = self.RNG.choice(self.possible, size=interventions, replace=False)

        for process in to_run:
            _waveform = process(_waveform)

        return _waveform


def time_shift(waveform: NDArray,
               rng: np.random._generator,
               shift_samples: int) -> NDArray:
    """
    Slide the waveform in time, filling the vacated samples with zeros.

    Parameters
    ----------
    waveform : (..., length)
    shift_samples : positive delays the signal, negative advances it
    """
    length = waveform.shape[-1]
    shifted = np.zeros_like(waveform)

    if isinstance(shift_samples, types.FunctionType):
        _shift = int(shift_samples())
    else:
        _shift = int(shift_samples)

    if _shift >= 0:
        shifted[..., _shift:] = waveform[..., : max(length - _shift, 0)]
    else:
        shifted[..., : max(length + _shift, 0)] = waveform[..., -_shift:]
    return shifted


def time_stretch(waveform: NDArray,
                 rng: np.random._generator,
                 rate: float,
                 window_size: int = 2048) -> NDArray:
    """
    Change duration without changing pitch.

    Parameters
    ----------
    waveform : (length,)
    rate : above 1 speeds up (shorter), below 1 slows down (longer)
    window_size : STFT window length in samples

    Returns
    -------
    (round(length / rate),)
    """
    hop = window_size // 4
    _, _, spectrum = stft(waveform, nperseg=window_size, noverlap=window_size - hop)

    if isinstance(rate, types.FunctionType):
        _rate = rate()
    else:
        _rate = rate

    expected_advance = 2 * np.pi * hop * np.arange(spectrum.shape[0]) / window_size
    steps = np.arange(0, spectrum.shape[1] - 1, _rate)
    phase = np.angle(spectrum[:, 0])
    stretched = np.empty((spectrum.shape[0], len(steps)), dtype=complex)

    for i, step in enumerate(steps):
        frame, fraction = int(step), step % 1
        current, following = spectrum[:, frame], spectrum[:, frame + 1]
        magnitude = (1 - fraction) * np.abs(current) + fraction * np.abs(following)
        stretched[:, i] = magnitude * np.exp(1j * phase)

        deviation = np.angle(following) - np.angle(current) - expected_advance
        deviation -= 2 * np.pi * np.round(deviation / (2 * np.pi))
        phase += expected_advance + deviation

    _, output = istft(stretched, nperseg=window_size, noverlap=window_size - hop)
    target_length = int(round(waveform.shape[-1] / _rate))
    return np.pad(output[:target_length], (0, max(target_length - len(output), 0)))


def pitch_shift(waveform: NDArray,
                rng: np.random._generator,
                semitones: float,
                window_size: int = 2048) -> NDArray:
    """
    Change pitch while keeping duration: stretch by the pitch ratio, then resample back to the original length.

    Parameters
    ----------
    waveform : (length,)
    semitones : positive raises pitch, negative lowers it
    """
    if isinstance(semitones, types.FunctionType):
            _steps = semitones()
    else:
        _steps = semitones
    ratio = 2.0 ** (_steps / 12.0)
    stretched = time_stretch(waveform, rate=1.0 / ratio, window_size=window_size, rng=rng)
    return resample(stretched, waveform.shape[-1])


def compress_amplitude(waveform: NDArray,
                       rng: np.random._generator,
                       threshold: float = 0.5,
                       ratio: float = 4.0) -> NDArray:
    """
    Static dynamic range compression: the part of each sample above the threshold is divided by `ratio`.

    Parameters
    ----------
    waveform : (..., length)
    threshold : fraction of the peak amplitude where compression starts
    ratio : compression ratio, 1 leaves the signal unchanged
    """
    if isinstance(threshold, types.FunctionType):
            _thresh = threshold()
    else:
        _thresh = threshold
    if isinstance(ratio, types.FunctionType):
        _ratio = ratio()
    else:
        _ratio = ratio
    limit = _thresh * np.max(np.abs(waveform))
    magnitude = np.abs(waveform)
    compressed = np.where(magnitude > limit, limit + (magnitude - limit) / _ratio, magnitude)
    return np.sign(waveform) * compressed


def scale_noise_to_snr(waveform: NDArray,
                       rng: np.random._generator,
                       noise: NDArray,
                       snr_db: float) -> NDArray:
    """noise scaled so that the waveform to noise power ratio is `snr_db`"""
    if waveform.ndim == 0 or waveform.ndim == 1:
        axis = 0
    elif waveform.ndim >= 2:
        axis=-1
    signal_power = np.mean(waveform ** 2, axis=axis, keepdims=True)
    noise_power = np.mean(noise ** 2, axis=axis, keepdims=True)
    target_power = signal_power / (10.0 ** (snr_db / 10.0))
    return noise * np.sqrt(target_power / (noise_power + EPSILON))


def add_white_noise(waveform: NDArray,
                    rng: np.random._generator,
                    snr_db: float = 20.0) -> NDArray:
    """
    Add Gaussian white noise at a given signal to noise ratio.

    Parameters
    ----------
    waveform : (..., length)
    snr_db : SNR in decibels, lower is noisier
    rng : random generator, defaults to a fresh one
    """
    if isinstance(snr_db, types.FunctionType):
        _noise_ratio = snr_db()
    else:
        _noise_ratio = snr_db
    noise = rng.standard_normal(waveform.shape)
    return waveform + scale_noise_to_snr(waveform, rng=rng, noise=noise, snr_db=_noise_ratio)


def add_shaped_noise(waveform: NDArray,
                     rng: np.random._generator,
                     snr_db: float = 20.0,
                     spectral_exponent: float = 1.0
                     ) -> NDArray:
    """
    Add colored noise whose power falls off exponentially
    1 / frequency ** spectral_exponent.

    Parameters
    ----------
    waveform : (..., length)
    rng : random generator
    snr_db : signal to noise ratio in decibels, lower is noisier
    spectral_exponent : 0 is white, 1 is pink, 2 is brown, negative tilts toward high frequencies
    """
    length = waveform.shape[-1]

    if isinstance(snr_db, types.FunctionType):
        _noise_ratio = snr_db()
    else:
        _noise_ratio = snr_db
    if isinstance(spectral_exponent, types.FunctionType):
        _exponent = spectral_exponent()
    else:
        _exponent = spectral_exponent

    spectrum = np.fft.rfft(rng.standard_normal(waveform.shape), axis=-1)
    weights = np.zeros(spectrum.shape[-1])
    weights[1:] = np.fft.rfftfreq(length)[1:] ** (-_exponent / 2.0)

    noise = np.fft.irfft(spectrum * weights, n=length, axis=-1)
    return waveform + scale_noise_to_snr(waveform, rng=rng, noise=noise, snr_db=_noise_ratio)


def add_cycle_hum(waveform: NDArray,
                  rng: np.random._generator,
                  snr_db: float,
                  hum_frequency: int = 50) -> NDArray:

    if isinstance(hum_frequency, types.FunctionType):
        _freq = hum_frequency()
    else:
        _freq = hum_frequency

    if isinstance(snr_db, types.FunctionType):
        _noise_ratio = snr_db()
    else:
        _noise_ratio = snr_db

    hum = np.sin(2 * np.pi * _freq * np.ones_like(waveform))
    # even order harmonic clipping
    hum = np.tanh(2 * hum)

    # odd order harmonic clipping
    # hum = np.abs(drive * hum)
    
    return waveform + scale_noise_to_snr(waveform, rng=rng, noise=hum, snr_db=_noise_ratio)
