"""
FFT entry points for the mixing layers: scipy.fft with a shared worker count and supporting a common frequency grid
set_fft_workers(n) sets the thread count for every transform - set to -1 uses all cores

Common grid: pass base_length (in base samples) and spacing (base samples between the signal's own samples,
    e.g.patch_size)

The signal is transformed at length base_length // spacing, so bin j sits at j / base_length cycles
The spectrum is scaled by spacing (a sum over base samples)

Each transform returns the full grid with zeros beyond the signal's own Nyquist freq, so windows, patches and kernels
of different sizes give arrays of one shape on a consistent frequency axis

The inverses read a grid spectrum back at the given spacing, dropping any content above that spacing's Nyquist
"""
from typing import Optional, Sequence, Union

import numpy as np
import scipy.fft
from numpy.typing import NDArray

from polyergalio.models.validation import check_divides

FFT_WORKERS = -1


def set_fft_workers(workers: int) -> None:
    """Threads for every transform; -1 uses all cores, 1 runs single-threaded."""
    global FFT_WORKERS
    FFT_WORKERS = workers


def grid_length(base_length: int, spacing: int) -> int:
    """
    Transform length of a signal sampled every spacing base samples on a grid of base_length base samples
    Parameters
    ----------
    base_length: the base number of sample counts
    spacing: the spacing between samples

    Returns
    -------
    gridded x-axis
    """
    check_divides("spacing", spacing, "base_length", base_length)

    return base_length // spacing


def fast_length(minimum: int) -> int:
    """
    Smallest length at least (minimum) that scipy.fft transforms quickly (small prime factors).
    Parameters
    ----------
    minimum: the minimum supportable target length to support a fast transform

    Returns
    -------
    single real value for the next lowest primt factor length
    """
    return scipy.fft.next_fast_len(minimum, real=True)


def frequencies(base_length: int, real_valued: bool = True) -> NDArray:
    """
    Grid frequencies in cycles per base sample: rfft bins when real_valued (one-side), else fft bins in fft order
    Parameters
    ----------
    base_length: base number of samples
    real_valued: bool - regard only the real-valued transform results, or both imaginary and real

    Returns
    -------
    FFT transform
    """
    if real_valued:
        return scipy.fft.rfftfreq(base_length)
    return scipy.fft.fftfreq(base_length)


def place_bins(spectrum: NDArray, grid_bins: int, axis: int, real_valued: bool) -> NDArray:
    """
    Put a signal's own bins at their positions on a grid of `grid_bins` bins, zero elsewhere

    Parameters
    ----------
    spectrum: array
    grid_bins: bin
    axis:  int
    real_valued: bool - regard only the real-valued transform results, or both imaginary and real

    Returns
    -------

    """
    axis = axis % spectrum.ndim
    signal_bins = spectrum.shape[axis]

    shape = list(spectrum.shape)
    shape[axis] = grid_bins
    grid = np.zeros(shape, dtype=spectrum.dtype)

    if real_valued:
        grid[(slice(None),) * axis + (slice(0, signal_bins),)] = spectrum
        return grid
    positive = (signal_bins + 1) // 2

    # inset the spectrum data into grid positions -- confirm that Nones are correct here
    grid[(slice(None),) * axis + (slice(0, positive),)] = spectrum[(slice(None),) * axis + (slice(0, positive),)]

    if signal_bins - positive:
        grid[(slice(None),) * axis + (slice(grid_bins - (signal_bins - positive), None),)] = (
            spectrum[(slice(None),) * axis + (slice(positive, None),)]
        )
    return grid


def take_bins(grid: NDArray, signal_bins: int, axis: int, real_valued: bool) -> NDArray:
    """
    Read the bins a signal of signal_bins bins holds back off a grid; the inverse of place_bins

    Parameters
    ----------
    grid: array - the actual signal grid
    signal_bins: int - the number of bins to read
    axis: int - the target axis within array
    real_valued: bool - regard only the real-valued transform results, or both imaginary and real

    Returns
    -------

    """
    axis = axis % grid.ndim

    if real_valued:
        return grid[(slice(None),) * axis + (slice(0, signal_bins),)]
    positive = (signal_bins + 1) // 2
    head = grid[(slice(None),) * axis + (slice(0, positive),)]

    if signal_bins == positive:
        return head
    tail = grid[(slice(None),) * axis + (slice(grid.shape[axis] - (signal_bins - positive), None),)]
    return np.concatenate([head, tail], axis=axis)


def crop(signal: NDArray, n: Optional[int], axis: int) -> NDArray:
    """ take up to n indices along `axis`  """
    if n is None:
        return signal
    return signal[(slice(None),) * (axis % signal.ndim) + (slice(0, n),)]


def rfft(signal: NDArray,
         n: Optional[int] = None,
         axis: int = -1,
         spacing: int = 1,
         base_length: Optional[int] = None) -> NDArray:
    """

    Parameters
    ----------
    signal: our data array / signal to process
    n : transform length; ignored when base_length is given
    axis: int - which axis our signal data is expressed in
    spacing : base samples between the signal's samples, used with base_length
    base_length : common grid length in base samples; output then has base_length // 2 + 1 bins

    Returns
    -------
    the binned, transformed data
    """
    if base_length is None:
        return scipy.fft.rfft(signal, n=n, axis=axis, workers=FFT_WORKERS)
    length = grid_length(base_length, spacing)
    spectrum = scipy.fft.rfft(signal, n=length, axis=axis, workers=FFT_WORKERS) * spacing

    return place_bins(spectrum, base_length // 2 + 1, axis, real_valued=True)


def irfft(signal: NDArray,
          n: Optional[int] = None,
          axis: int = -1,
          spacing: int = 1,
          base_length: Optional[int] = None) -> NDArray:
    """
    Parameters
    ----------
    signal: our data array / signal to process
    n : transform length; with base_length, the number of output samples kept (all base_length // spacing if None)
    axis: int - which axis our signal data is expressed in
    spacing : base samples between the signal's samples, used with base_length
    base_length : common grid length in base samples; output then has base_length // 2 + 1 bins

    Returns
    -------
    the binned, transformed data
    """
    if base_length is None:
        return scipy.fft.irfft(signal, n=n, axis=axis, workers=FFT_WORKERS)
    length = grid_length(base_length, spacing)
    own = take_bins(signal, length // 2 + 1, axis, real_valued=True)
    return crop(scipy.fft.irfft(own, n=length, axis=axis, workers=FFT_WORKERS) / spacing, n, axis)


def fft(signal: NDArray,
        n: Optional[int] = None,
        axis: int = -1,
        spacing: int = 1,
        base_length: Optional[int] = None) -> NDArray:
    """
    Two-sided; with base_length the output has base_length bins in fft order
    Includes Imaginary components & real components of the signal

    Parameters
    ----------
    signal: our data array / signal to process
    n : transform length; with base_length, the number of output samples kept (all base_length // spacing if None)
    axis: int - which axis our signal data is expressed in
    spacing : base samples between the signal's samples, used with base_length
    base_length : common grid length in base samples; output then has base_length // 2 + 1 bins

    Returns
    -------
    the binned, transformed data
    """
    if base_length is None:
        return scipy.fft.fft(signal, n=n, axis=axis, workers=FFT_WORKERS)
    length = grid_length(base_length, spacing)
    spectrum = scipy.fft.fft(signal, n=length, axis=axis, workers=FFT_WORKERS) * spacing
    return place_bins(spectrum, base_length, axis, real_valued=False)


def ifft(signal: NDArray,
         n: Optional[int] = None,
         axis: int = -1,
         spacing: int = 1,
         base_length: Optional[int] = None) -> NDArray:
    """
    Zero-pads to n when n exceeds the input length; with base_length

    Parameters
    ----------
    signal: our data array / signal to process
    n : transform length; with base_length, the number of output samples kept (all base_length // spacing if None)
    axis: int - which axis our signal data is expressed in
    spacing : base samples between the signal's samples, used with base_length
    base_length : common grid length in base samples; output then has base_length // 2 + 1 bins

    Returns
    -------
    the binned, transformed data
    """
    if base_length is None:
        return scipy.fft.ifft(signal, n=n, axis=axis, workers=FFT_WORKERS)
    length = grid_length(base_length, spacing)
    own = take_bins(signal, length, axis, real_valued=False)
    return crop(scipy.fft.ifft(own, n=length, axis=axis, workers=FFT_WORKERS) / spacing, n, axis)


def fft2(signal: NDArray,
         axes: tuple = (-2, -1),
         spacing: Union[int, Sequence[int]] = 1,
         base_length: Optional[Union[int, Sequence[int]]] = None) -> NDArray:
    """
    Two-sided over both axes; spacing and base_length take one value per axis, or one for both.
    Parameters
    ----------
    signal: our data array / signal to process
    axes: tuple - which axis our signal data is expressed in
    spacing : base samples between the signal's samples - can be singular or 2d
    base_length : common grid length in base samples; output then has base_length // 2 + 1 bins

    Returns
    -------
    the binned, transformed data
    """
    if base_length is None:
        return scipy.fft.fft2(signal, axes=axes, workers=FFT_WORKERS)
    spacings = (spacing,) * 2 if np.isscalar(spacing) else tuple(spacing)
    lengths = (base_length,) * 2 if np.isscalar(base_length) else tuple(base_length)
    shape = [grid_length(total, step) for total, step in zip(lengths, spacings)]
    spectrum = scipy.fft.fft2(signal, s=shape, axes=axes, workers=FFT_WORKERS) * (spacings[0] * spacings[1])
    for axis, total in zip(axes, lengths):
        spectrum = place_bins(spectrum, total, axis, real_valued=False)
    return spectrum


def hartley(x_array: NDArray, axis: int = -1) -> NDArray:
    x_freq = fft(x_array, axis=axis)
    return x_freq.real - x_freq.imag


def hartley_2d(x_array: NDArray, axes: tuple = (-2, -1)) -> NDArray:
    x_freq = fft2(x_array, axes=axes)
    return x_freq.real - x_freq.imag