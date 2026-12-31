import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import SignalConfig
from polyergalio.generators.generator_constants import EPSILON_TIME, SignalFamily, SignalTask
from polyergalio.generators.generator_utilities import to_onehot


class SignalGenerator(TaskGenerator):
    """
    Signals to classify, forecast or filter.

        waveform : (samples, length) waves; y is the SignalFamily
        orbit : (samples, length, 2) points turning around a circle; y is the turning rate's class
        phase_mix : (samples, length) two sines at random phases; y is the same pair reweighted
        cued_frequency : (samples, length, channels) a noisy sine and a cue channel; y is the clean sine
    """

    def generate(self, config: SignalConfig):
        task = config.signal_task
        X, y, meta = {
            SignalTask.WAVEFORM: self.waveform,
            SignalTask.ORBIT: self.orbit,
            SignalTask.PHASE_MIX: self.phase_mix,
            SignalTask.CUED_FREQUENCY: self.cued_frequency,
        }[task](config)
        meta.update(signal_task=task.value, signal_length=config.signal_length)
        if config.verbose:
            print(f"Signal[{task.value}]: X{X.shape}, y{y.shape}")
        return X, y, meta

    def waveform(self, config: SignalConfig):
        """
        One dimensional waveforms drawn from distinct families.

        Each sample gets its own random phase, amplitude and frequency, so a
        classifier has to key on the shape of the waveform rather than on its
        loudness or where it happens to start. Frequencies are drawn below the
        Nyquist limit of the requested sample rate, so nothing aliases.
        """
        families = tuple(SignalFamily)[: config.num_classes]
        counts = self.split_counts(config.num_samples, len(families))
        seconds = np.arange(config.signal_length) / config.sample_rate
        nyquist = config.sample_rate / 2.0
        high = min(config.freq_high, 0.95 * nyquist)

        waves, frequencies = [], []
        for family, count in zip(families, counts):
            for _ in range(count):
                base = self.rng.uniform(config.freq_low, high)
                phase = self.rng.uniform(0, 2 * np.pi)
                amplitude = self.rng.uniform(0.5, 1.5)
                wave = amplitude * self.draw_wave(family, seconds, base, phase, high, config)
                waves.append(wave + self.rng.normal(0, config.noise_scale * 0.1, size=config.signal_length))
                frequencies.append(base)

        X, y, frequencies = self.shuffle(
            np.asarray(waves), np.repeat(np.arange(len(families)), counts), np.asarray(frequencies)
        )
        meta = dict(
            class_names=tuple(family.value for family in families),
            frequencies=frequencies,
            sample_rate=config.sample_rate,
            nyquist=nyquist,
            class_counts=np.asarray(counts),
        )
        return X, to_onehot(y, len(families)) if config.onehot else y, meta

    def draw_wave(self, family: SignalFamily, seconds: NDArray, base: float, phase: float, high: float,
                  config: SignalConfig) -> NDArray:
        """One clean wave of the family at frequency `base`, no component above `high`."""
        tone = np.sin(2 * np.pi * base * seconds + phase)
        if family == SignalFamily.TONE:
            return tone

        if family == SignalFamily.MULTITONE:
            partial = min(3 * base, high)
            return tone + 0.5 * np.sin(2 * np.pi * partial * seconds + phase)

        if family == SignalFamily.CHIRP:
            # frequency sweeps linearly, so the instantaneous phase is
            # the integral of the rate rather than a constant times t
            end = min(4 * base, high)
            rate = (end - base) / max(seconds[-1], EPSILON_TIME)
            return np.sin(2 * np.pi * (base * seconds + 0.5 * rate * seconds ** 2) + phase)

        if family == SignalFamily.DAMPED:
            decay = self.rng.uniform(3.0, 8.0) / max(seconds[-1], EPSILON_TIME)
            return np.exp(-decay * seconds) * tone

        # band limited: white noise shaped in the frequency domain
        spectrum = self.rng.normal(size=config.signal_length // 2 + 1)
        bins = np.fft.rfftfreq(config.signal_length, 1 / config.sample_rate)
        spectrum = spectrum * (np.abs(bins - base) < base * 0.5)
        wave = np.fft.irfft(spectrum, n=config.signal_length)
        peak = np.max(np.abs(wave))
        return wave / peak if peak > 0 else wave

    def orbit(self, config: SignalConfig):
        """Class c turns c + 1 times around the circle over the signal, from a random phase and without noise."""
        classes = self.rng.integers(0, config.num_classes, config.num_samples)
        phase = self.rng.uniform(0.0, 2.0 * np.pi, config.num_samples)
        steps = np.arange(config.signal_length)[None] / config.signal_length
        angle = 2.0 * np.pi * (classes + 1)[:, None] * steps + phase[:, None]
        X = config.radius * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        meta = dict(phase=phase, radius=config.radius)
        return X, to_onehot(classes, config.num_classes) if config.onehot else classes, meta

    def phase_mix(self, config: SignalConfig):
        """X weights the low and high sine 1 and 0.5, y weights them 2 and 0.1; noise is on X only."""
        steps = np.arange(config.signal_length) / config.signal_length
        phases = self.rng.uniform(0, 2 * np.pi, size=(config.num_samples, 2, 1))
        cycles = np.asarray(config.cycles)[None, :, None]
        low, high = np.moveaxis(np.sin(2 * np.pi * cycles * steps + phases), 1, 0)
        noise = self.rng.normal(0, config.noise_scale * 0.1, size=low.shape)
        return low + 0.5 * high + noise, 2.0 * low + 0.1 * high, dict(phases=phases[..., 0], cycles=config.cycles)

    def cued_frequency(self, config: SignalConfig):
        """Channel 0 holds the low or high sine with noise, channel 1 a constant cue, +1 for low and -1 for high."""
        if config.num_channels < 2:
            raise ValueError("cued_frequency needs num_channels >= 2")
        steps = np.arange(config.signal_length) / config.signal_length
        sines = np.sin(2 * np.pi * np.asarray(config.cycles)[:, None] * steps)
        chosen = self.rng.integers(0, 2, size=config.num_samples)
        X = np.zeros((config.num_samples, config.signal_length, config.num_channels))
        y = np.zeros_like(X)
        y[:, :, 0] = sines[chosen]
        X[:, :, 0] = y[:, :, 0] + self.rng.normal(0, config.noise_scale * 0.1, size=y.shape[:2])
        X[:, :, 1] = np.where(chosen == 0, 1.0, -1.0)[:, None]
        return X, y, dict(chosen=chosen, cycles=config.cycles)
