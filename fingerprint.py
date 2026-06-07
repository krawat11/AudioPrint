"""The fingerprinting pipeline.

    audio samples
        -> log-magnitude spectrogram          (spectrogram)
        -> sparse set of (time, freq) peaks    (find_peaks)  [the constellation map]
        -> packed integer hashes               (hash_peaks)

A hash encodes a pair of peaks: the two frequencies and the time gap between
them. Pairs are far more distinctive than single peaks, and the anchor time
travels with each hash so we can check time alignment at match time.
"""

from __future__ import annotations

from typing import Iterator, NamedTuple

import numpy as np
from scipy.ndimage import maximum_filter

from .config import Config


class Peak(NamedTuple):
    frame: int   # time index (column of the spectrogram)
    bin: int     # frequency index (row of the spectrogram)


class HashEntry(NamedTuple):
    hash: int
    offset: int  # anchor frame, i.e. where this hash occurs in the clip


def spectrogram(samples: np.ndarray, cfg: Config) -> np.ndarray:
    """Log-magnitude spectrogram in dBFS, shape (freq_bins, frames).

    A plain STFT with a Hann window. Output is clipped so silent regions don't
    blow up to -inf and skew the peak threshold.
    """
    n_fft, hop = cfg.n_fft, cfg.hop_length
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))

    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(samples) - n_fft) // hop
    if n_frames < 1:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.float32)

    # Build the framed view without copying, then window and FFT all frames at once.
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = samples[idx] * window
    spectrum = np.fft.rfft(frames, axis=1)               # (n_frames, n_fft//2 + 1)
    magnitude = np.abs(spectrum).T                        # (freq_bins, n_frames)

    # Normalise to full scale (window sum) and convert to dB.
    ref = (np.sum(window) / 2.0) or 1.0
    db = 20.0 * np.log10(np.maximum(magnitude / ref, 1e-10))
    return db.astype(np.float32)


def find_peaks(spec: np.ndarray, cfg: Config) -> list[Peak]:
    """Local maxima of the spectrogram above the amplitude floor.

    A bin is a peak if it equals the maximum within a (freq x time) neighbourhood
    and clears ``peak_min_amplitude_db``. If the result is denser than
    ``target_peaks_per_second``, the quietest peaks are dropped so the index
    stays bounded regardless of how loud the track is.
    """
    if spec.size == 0:
        return []

    footprint_shape = (cfg.peak_neighborhood_freq, cfg.peak_neighborhood_time)
    local_max = maximum_filter(spec, size=footprint_shape, mode="constant", cval=-np.inf)
    is_peak = (spec == local_max) & (spec > cfg.peak_min_amplitude_db)

    freq_idx, frame_idx = np.where(is_peak)
    if freq_idx.size == 0:
        return []

    n_frames = spec.shape[1]
    duration_s = max(n_frames * cfg.frame_seconds(), 1e-6)
    max_peaks = int(cfg.target_peaks_per_second * duration_s)

    if max_peaks and freq_idx.size > max_peaks:
        amplitudes = spec[freq_idx, frame_idx]
        keep = np.argpartition(amplitudes, -max_peaks)[-max_peaks:]
        freq_idx, frame_idx = freq_idx[keep], frame_idx[keep]

    order = np.argsort(frame_idx, kind="stable")
    return [Peak(int(frame_idx[i]), int(freq_idx[i])) for i in order]


def _pack(freq1: int, freq2: int, delta: int, cfg: Config) -> int:
    """Pack a peak pair into one integer: [freq1 | freq2 | delta]."""
    freq_mask = (1 << cfg.freq_bits) - 1
    delta_mask = (1 << cfg.delta_bits) - 1
    f1 = freq1 & freq_mask
    f2 = freq2 & freq_mask
    dt = delta & delta_mask
    return (f1 << (cfg.freq_bits + cfg.delta_bits)) | (f2 << cfg.delta_bits) | dt


def hash_peaks(peaks: list[Peak], cfg: Config) -> Iterator[HashEntry]:
    """Pair each peak with up to ``fan_value`` later peaks inside the target zone
    and yield one packed hash per pair."""
    freq_clip = (1 << cfg.freq_bits) - 1
    n = len(peaks)
    for i in range(n):
        anchor = peaks[i]
        pairs_made = 0
        for j in range(i + 1, n):
            if pairs_made >= cfg.fan_value:
                break
            target = peaks[j]
            delta = target.frame - anchor.frame
            if delta < cfg.min_time_delta:
                continue
            if delta > cfg.max_time_delta:
                break  # peaks are time-sorted, so everything after is further still
            h = _pack(
                min(anchor.bin, freq_clip),
                min(target.bin, freq_clip),
                delta,
                cfg,
            )
            yield HashEntry(h, anchor.frame)
            pairs_made += 1


def fingerprint(samples: np.ndarray, cfg: Config) -> list[HashEntry]:
    """Full pipeline: samples -> list of (hash, offset)."""
    spec = spectrogram(samples, cfg)
    peaks = find_peaks(spec, cfg)
    return list(hash_peaks(peaks, cfg))
