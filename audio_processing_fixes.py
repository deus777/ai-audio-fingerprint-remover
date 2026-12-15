#!/usr/bin/env python3
"""
Comprehensive fixes for AI Audio Fingerprint Remover
Addresses silent outputs, noise artifacts, and audio corruption issues
"""

import numpy as np
import scipy.signal as signal
import librosa
import logging
from typing import Tuple, Optional, List, Dict, Any

logger = logging.getLogger(__name__)

# Reference sample rate that the FFT sizes in this project were tuned for.
REFERENCE_SAMPLE_RATE = 44100


def scaled_n_fft(sr: int, base_n_fft: int = 2048) -> int:
    """Scale an FFT size with the sample rate.

    The FFT sizes in this project were chosen for 44.1/48 kHz audio. At 96 or
    192 kHz the same size gives half or a quarter of the frequency resolution,
    so narrow-band processing becomes 2-4 times wider than intended. This keeps
    the resolution in Hz roughly constant (2048 -> 4096 at 96 kHz).
    """
    if sr <= 0:
        return base_n_fft
    factor = 2 ** int(round(np.log2(max(sr, 1) / REFERENCE_SAMPLE_RATE)))
    return int(max(256, base_n_fft * max(factor, 0.25)))


# Windowed-sinc interpolation table for fractional-delay resampling.
_SINC_HALF_WIDTH = 16
_SINC_PHASES = 512
_sinc_table: Optional[np.ndarray] = None


def _get_sinc_table() -> np.ndarray:
    global _sinc_table
    if _sinc_table is None:
        taps = np.arange(-_SINC_HALF_WIDTH + 1, _SINC_HALF_WIDTH + 1)
        frac = np.arange(_SINC_PHASES + 1) / _SINC_PHASES
        t = taps[None, :] - frac[:, None]
        table = np.sinc(t) * (0.5 + 0.5 * np.cos(np.pi * t / _SINC_HALF_WIDTH))
        table[np.abs(t) >= _SINC_HALF_WIDTH] = 0.0
        table /= table.sum(axis=1, keepdims=True)  # exact unity gain at DC
        _sinc_table = table
    return _sinc_table


def smooth_time_warp(audio: np.ndarray, sr: int, max_rate_deviation: float,
                     seed: Optional[int] = None) -> np.ndarray:
    """Apply a slow, continuous timing drift (like tape wow) to a mono signal.

    The playback position drifts by a smooth curve whose local speed never
    differs from 1.0 by more than ``max_rate_deviation``. The signal is read at
    the drifted positions with a 32-tap windowed-sinc interpolator, so there
    are no segment boundaries, no phase-vocoder smearing and no level change.
    The drift is zero at both ends, so the length and alignment do not change.

    Use the same ``seed`` for every channel of a file. Different drift per
    channel would move the stereo image.
    """
    n = len(audio)
    if max_rate_deviation <= 0 or n < sr:
        return audio.copy()

    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr
    offset = np.zeros(n, dtype=np.float64)  # seconds
    components = 3
    for _ in range(components):
        freq = rng.uniform(0.15, 0.6)
        amplitude = (max_rate_deviation / components) / (2 * np.pi * freq)
        offset += amplitude * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))

    fade = min(n // 2, 2 * sr)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    offset[:fade] *= ramp
    offset[-fade:] *= ramp[::-1]

    positions = np.arange(n, dtype=np.float64) + offset * sr
    table = _get_sinc_table()
    taps = np.arange(-_SINC_HALF_WIDTH + 1, _SINC_HALF_WIDTH + 1)
    source = np.asarray(audio, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)

    block = 1 << 15
    for start in range(0, n, block):
        pos = positions[start:start + block]
        base = np.floor(pos).astype(np.int64)
        phase = (pos - base) * _SINC_PHASES
        row = np.minimum(phase.astype(np.int64), _SINC_PHASES - 1)
        mix = (phase - row)[:, None]
        weights = table[row] * (1.0 - mix) + table[row + 1] * mix
        index = np.clip(base[:, None] + taps[None, :], 0, n - 1)
        out[start:start + block] = np.einsum('ij,ij->i', source[index], weights)

    return out


class AudioProcessingFixes:
    """Core fixes for audio processing issues."""
    
    @staticmethod
    def validate_audio_content(audio: np.ndarray, min_amplitude: float = 1e-10, 
                              context: str = "") -> bool:
        """
        Enhanced audio validation with detailed checking.
        
        Args:
            audio: Audio array to validate
            min_amplitude: Minimum amplitude threshold
            context: Description of where validation is happening
            
        Returns:
            True if audio is valid, False otherwise
        """
        if audio is None or len(audio) == 0:
            logger.warning(f"{context}: Audio is None or empty")
            return False
        
        # Check for NaN or inf values
        nan_count = np.sum(np.isnan(audio))
        inf_count = np.sum(np.isinf(audio))
        if nan_count > 0 or inf_count > 0:
            logger.warning(f"{context}: Found {nan_count} NaN and {inf_count} inf values")
            return False
        
        # Check maximum amplitude
        max_amp = np.max(np.abs(audio))
        if max_amp < min_amplitude:
            logger.warning(f"{context}: Max amplitude {max_amp:.2e} below threshold {min_amplitude:.2e}")
            return False
        
        # Check RMS (root mean square) - more robust than just max
        rms = np.sqrt(np.mean(audio**2))
        if rms < min_amplitude / 10:
            logger.warning(f"{context}: RMS {rms:.2e} too low")
            return False
        
        # Check for all zeros
        non_zero_count = np.count_nonzero(audio)
        if non_zero_count == 0:
            logger.warning(f"{context}: Audio is all zeros")
            return False
        
        # Check if audio has reasonable dynamic range
        if max_amp > 0:
            dynamic_range = 20 * np.log10(max_amp / (rms + 1e-10))
            if dynamic_range > 100:  # Suspiciously high dynamic range
                logger.warning(f"{context}: Suspicious dynamic range: {dynamic_range:.1f} dB")
        
        return True
    
    @staticmethod
    def safe_filter_design(sr: int, freq_range: List[float], audio_length: int,
                          base_filter_order: int = 4) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Safely design a bandstop filter with comprehensive validation.
        
        Args:
            sr: Sample rate
            freq_range: [low_freq, high_freq] to filter
            audio_length: Length of audio to be filtered
            base_filter_order: Base filter order
            
        Returns:
            (b, a) filter coefficients or (None, None) if design fails
        """
        nyquist = sr / 2
        low_freq, high_freq = freq_range
        
        # Validate frequency range
        if low_freq <= 0 or high_freq >= nyquist:
            logger.warning(f"Invalid frequency range: {freq_range} (Nyquist: {nyquist})")
            return None, None
        
        if low_freq >= high_freq:
            logger.warning(f"Invalid frequency range: low >= high ({low_freq} >= {high_freq})")
            return None, None
        
        # Adaptive filter order based on audio length
        min_length_per_order = 50  # Need at least 50 samples per filter order
        max_possible_order = max(1, audio_length // min_length_per_order)
        filter_order = min(base_filter_order, max_possible_order)
        
        if filter_order < 2:
            logger.warning(f"Audio too short for filtering: {audio_length} samples")
            return None, None
        
        # Normalize frequencies
        low_norm = low_freq / nyquist
        high_norm = high_freq / nyquist
        
        # Add safety margins to prevent numerical issues
        low_norm = max(0.01, low_norm)  # At least 1% of Nyquist
        high_norm = min(0.99, high_norm)  # At most 99% of Nyquist
        
        # Ensure reasonable filter bandwidth
        bandwidth = high_norm - low_norm
        if bandwidth < 0.01:  # Less than 1% bandwidth
            # Expected for low bands (for example 50-200 Hz): a stable
            # band-stop filter is not possible there, so the band stays
            # unchanged. This is not an error.
            logger.info(
                f"Band {low_freq:.0f}-{high_freq:.0f} Hz left unchanged: "
                f"too narrow for a stable filter at {sr} Hz"
            )
            return None, None
        
        try:
            # Design filter with error handling
            b, a = signal.butter(filter_order, [low_norm, high_norm], btype='bandstop')
            
            # Check filter stability
            poles = np.roots(a)
            if np.any(np.abs(poles) >= 1.0):
                logger.warning(f"Unstable filter detected (poles outside unit circle)")
                # Try lower order
                if filter_order > 2:
                    return AudioProcessingFixes.safe_filter_design(
                        sr, freq_range, audio_length, filter_order - 1
                    )
                return None, None
            
            # Check for numerical issues
            if np.any(np.isnan(b)) or np.any(np.isnan(a)) or np.any(np.isinf(b)) or np.any(np.isinf(a)):
                logger.warning("Filter coefficients contain NaN or inf")
                return None, None
            
            return b, a
            
        except Exception as e:
            logger.warning(f"Filter design failed: {e}")
            return None, None
    
    @staticmethod
    def safe_filter_apply(audio: np.ndarray, b: np.ndarray, a: np.ndarray,
                         blend_factor: float = 0.7) -> Optional[np.ndarray]:
        """
        Safely apply a filter with validation and blending.
        
        Args:
            audio: Input audio
            b, a: Filter coefficients
            blend_factor: How much of filtered signal to blend (0-1)
            
        Returns:
            Filtered audio or None if filtering fails
        """
        try:
            # Use filtfilt for zero-phase filtering
            filtered = signal.filtfilt(b, a, audio)
            
            # Validate filtered output
            if not AudioProcessingFixes.validate_audio_content(filtered, context="Post-filter"):
                logger.warning("Filtered audio failed validation")
                return None
            
            # Check if filter removed too much content
            original_rms = np.sqrt(np.mean(audio**2))
            filtered_rms = np.sqrt(np.mean(filtered**2))
            
            if original_rms > 0 and filtered_rms / original_rms < 0.1:
                logger.warning(f"Filter removed too much content: {filtered_rms/original_rms:.1%} remaining")
                return None
            
            # Blend with original to preserve quality
            result = (1 - blend_factor) * audio + blend_factor * filtered
            
            return result
            
        except Exception as e:
            logger.warning(f"Filter application failed: {e}")
            return None
    
    @staticmethod
    def safe_nan_cleanup(audio: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Safely clean NaN/inf values using interpolation instead of zeroing.
        
        Args:
            audio: Audio with potential NaN/inf values
            fallback: Fallback audio if cleanup fails
            
        Returns:
            Cleaned audio
        """
        # Check if cleanup is needed
        if not (np.any(np.isnan(audio)) or np.any(np.isinf(audio))):
            return audio
        
        result = audio.copy()
        
        # Find valid samples
        valid_mask = np.isfinite(audio)
        valid_ratio = np.sum(valid_mask) / len(audio)
        
        if valid_ratio < 0.5:
            logger.warning(f"Too many invalid samples: {1-valid_ratio:.1%}")
            return fallback if fallback is not None else np.zeros_like(audio)
        
        if valid_ratio < 1.0:
            # Interpolate invalid samples
            valid_indices = np.where(valid_mask)[0]
            invalid_indices = np.where(~valid_mask)[0]
            
            if len(valid_indices) > 1:
                # Linear interpolation for invalid samples
                result[invalid_indices] = np.interp(
                    invalid_indices, valid_indices, audio[valid_indices]
                )
            else:
                # Not enough valid samples for interpolation
                result[~valid_mask] = 0.0
        
        return result
    
    @staticmethod
    def adaptive_processing_strength(audio: np.ndarray, sr: int, 
                                   base_strength: float) -> float:
        """
        Adaptively adjust processing strength based on audio characteristics.
        
        Args:
            audio: Input audio
            sr: Sample rate
            base_strength: Base processing strength (0-1)
            
        Returns:
            Adjusted strength
        """
        # Analyze audio characteristics
        rms = np.sqrt(np.mean(audio**2))
        
        # Check spectral centroid (brightness)
        stft = np.abs(librosa.stft(audio, n_fft=2048))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        spectral_centroid = np.sum(freqs[:, np.newaxis] * stft, axis=0) / (np.sum(stft, axis=0) + 1e-10)
        avg_centroid = np.mean(spectral_centroid)
        
        # Reduce strength for quiet or dark audio
        if rms < 0.01:  # Very quiet
            strength_multiplier = 0.5
        elif avg_centroid < sr * 0.1:  # Dark/muffled audio
            strength_multiplier = 0.7
        else:
            strength_multiplier = 1.0
        
        return base_strength * strength_multiplier
    
    @staticmethod
    def safe_time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
        """
        Safely apply time stretching with fallback.
        
        Args:
            audio: Input audio
            rate: Stretch rate
            
        Returns:
            Stretched audio
        """
        try:
            # Limit stretch rate to reasonable bounds
            rate = np.clip(rate, 0.5, 2.0)
            
            # Apply time stretch
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            
            # Validate result
            if AudioProcessingFixes.validate_audio_content(stretched, context="Time stretch"):
                return stretched
            else:
                logger.warning("Time stretch failed validation, returning original")
                return audio
                
        except Exception as e:
            logger.warning(f"Time stretch failed: {e}")
            return audio
    
    @staticmethod
    def safe_stft_processing(audio: np.ndarray, sr: int, 
                            process_func, n_fft: Optional[int] = None) -> np.ndarray:
        """
        Safely process audio in STFT domain with validation.
        
        Args:
            audio: Input audio
            sr: Sample rate
            process_func: Function to process STFT
            n_fft: FFT size. Default: 2048 scaled to the sample rate.
            
        Returns:
            Processed audio
        """
        if n_fft is None:
            n_fft = scaled_n_fft(sr, 2048)
        try:
            # Ensure audio length is sufficient for STFT
            if len(audio) < n_fft:
                logger.warning(f"Audio too short for STFT: {len(audio)} < {n_fft}")
                return audio
            
            # Compute STFT
            hop_length = n_fft // 4
            stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
            
            # Process STFT
            processed_stft = process_func(stft, sr)
            
            # Validate STFT
            if np.any(np.isnan(processed_stft)) or np.any(np.isinf(processed_stft)):
                logger.warning("Processed STFT contains NaN/inf")
                return audio
            
            # Convert back to time domain
            # 'length' is necessary: without it the last partial hop is lost
            # and the end of the audio is replaced with silence.
            result = librosa.istft(processed_stft, hop_length=hop_length, length=len(audio))
            
            # Ensure same length as input
            if len(result) != len(audio):
                if len(result) > len(audio):
                    result = result[:len(audio)]
                else:
                    result = np.pad(result, (0, len(audio) - len(result)))
            
            # Validate result
            if AudioProcessingFixes.validate_audio_content(result, context="STFT processing"):
                return result
            else:
                logger.warning("STFT processing failed validation")
                return audio
                
        except Exception as e:
            logger.warning(f"STFT processing failed: {e}")
            return audio


class WatermarkRemovalFixes:
    """Fixes specifically for watermark removal issues."""
    
    @staticmethod
    def conservative_frequency_removal(audio: np.ndarray, sr: int,
                                     freq_ranges: List[Tuple[float, float]],
                                     max_attenuation_db: float = 6.0) -> np.ndarray:
        """
        Remove frequency bands conservatively to avoid artifacts.
        
        Args:
            audio: Input audio
            sr: Sample rate
            freq_ranges: List of (low_freq, high_freq) to attenuate
            max_attenuation_db: Attenuation inside each band in dB
            
        Returns:
            Processed audio
        """
        result = audio.copy()
        
        for low_freq, high_freq in freq_ranges:
            # Skip invalid ranges
            if low_freq >= high_freq or high_freq > sr / 2:
                continue
            
            # Design conservative filter
            filter_result = AudioProcessingFixes.safe_filter_design(
                sr, [low_freq, high_freq], len(audio), base_filter_order=2
            )
            
            if filter_result[0] is not None:
                b, a = filter_result
                
                # Blend the band-stop result with the original. The blend
                # sets the depth of the cut: gain in the band = 1 - blend.
                blend_factor = float(np.clip(1.0 - 10 ** (-max_attenuation_db / 20), 0.0, 0.9))
                filtered_result = AudioProcessingFixes.safe_filter_apply(
                    result, b, a, blend_factor
                )
                
                if filtered_result is not None:
                    result = filtered_result
        
        return result
    
    @staticmethod
    def psychoacoustic_watermark_removal(audio: np.ndarray, sr: int,
                                       watermark_freqs: List[float]) -> np.ndarray:
        """
        Remove watermarks using psychoacoustic masking principles.
        
        Args:
            audio: Input audio
            sr: Sample rate
            watermark_freqs: List of watermark frequencies
            
        Returns:
            Processed audio
        """
        def process_stft(stft, sr):
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # Calculate masking threshold
            # Simple approximation: 20dB below local average
            kernel_size = 5
            local_avg = signal.convolve2d(
                magnitude, 
                np.ones((kernel_size, 1)) / kernel_size,
                mode='same',
                boundary='wrap'
            )
            masking_threshold = local_avg * 0.1  # -20dB
            
            # Attenuate watermark frequencies only where they exceed masking
            freqs = librosa.fft_frequencies(sr=sr, n_fft=stft.shape[0] * 2 - 1)
            
            for wm_freq in watermark_freqs:
                if 0 < wm_freq < sr / 2:
                    # Find closest frequency bin
                    freq_bin = np.argmin(np.abs(freqs - wm_freq))
                    
                    # Only attenuate if above masking threshold
                    mask = magnitude[freq_bin, :] > masking_threshold[freq_bin, :]
                    magnitude[freq_bin, mask] *= 0.1  # -20dB attenuation
            
            # Reconstruct STFT
            return magnitude * np.exp(1j * phase)
        
        return AudioProcessingFixes.safe_stft_processing(audio, sr, process_stft)

    @staticmethod
    def suppress_repeating_watermark_peaks(
        audio: np.ndarray,
        sr: int,
        max_peaks: int = 12,
        attenuation_db: float = 14.0,
        min_prominence_db: float = 12.0,
        max_variation: float = 0.35,
    ) -> np.ndarray:
        """Attenuate narrow, constant tones of the kind used as watermark carriers.

        A bin is attenuated only if it meets both conditions:

        - It stands at least ``min_prominence_db`` above the neighbouring bins
          (a narrow spectral line, not a broad region such as the bass).
        - Its level is almost constant in time (coefficient of variation not
          more than ``max_variation``). Musical notes start, stop and decay, so
          they do not meet this condition. A carrier tone does.

        No noise is added. Bins that do not qualify are not changed.

        Args:
            audio: Input audio signal.
            sr: Sample rate.
            max_peaks: Maximum number of suspicious peaks to attenuate.
            attenuation_db: Amount of attenuation applied to each peak.
            min_prominence_db: Minimum level above the local spectral floor.
            max_variation: Maximum std/mean of the bin magnitude over time.

        Returns:
            Audio with reduced prominence of constant narrow-band tones.
        """

        def process_stft(stft, sample_rate):
            magnitude = np.abs(stft)
            n_bins = magnitude.shape[0]
            mean_by_bin = magnitude.mean(axis=1)

            if n_bins < 16 or not np.any(mean_by_bin > 0):
                return stft

            eps = 1e-12 * float(mean_by_bin.max())

            # Local spectral floor: median of the neighbouring bins.
            kernel = max(9, (n_bins // 32) | 1)
            padded = np.pad(mean_by_bin, kernel // 2, mode='edge')
            local_floor = signal.medfilt(padded, kernel_size=kernel)[kernel // 2:-(kernel // 2)]

            prominence_db = 20 * np.log10((mean_by_bin + eps) / (local_floor + eps))
            variation = magnitude.std(axis=1) / (mean_by_bin + eps)

            qualifies = (prominence_db >= min_prominence_db) & (variation <= max_variation)
            qualifies[:2] = False       # DC region
            qualifies[-2:] = False      # Nyquist region
            candidates = np.where(qualifies)[0]

            if len(candidates) == 0:
                return stft

            candidates = candidates[np.argsort(prominence_db[candidates])[::-1]][:max_peaks]

            gain = np.ones(n_bins)
            attenuation = 10 ** (-attenuation_db / 20)
            for idx in candidates:
                gain[max(idx - 1, 0):min(idx + 2, n_bins)] = attenuation

            return stft * gain[:, np.newaxis]

        processed = AudioProcessingFixes.safe_stft_processing(audio, sr, process_stft)

        return AudioProcessingFixes.safe_nan_cleanup(processed, fallback=audio)

    @staticmethod
    def detect_suspicious_tones(
        audio: np.ndarray,
        sr: int,
        n_fft: int = 2048,
        max_candidates: int = 8,
        min_prominence_db: float = 6.0,
        min_persistence: float = 0.6,
    ) -> List[Tuple[float, float]]:
        """Identify persistent tonal peaks that resemble watermark carriers.

        The detector looks for frequency bins that stay above the broadband
        median for most frames and exceed it by a configurable prominence. The
        output ranges can be fed into notch filtering or STFT-based suppression.

        Args:
            audio: Input mono audio.
            sr: Sample rate.
            n_fft: FFT size for analysis.
            max_candidates: Maximum number of tone ranges to return.
            min_prominence_db: Minimum dB above the spectral median to consider.
            min_persistence: Minimum fraction of frames a bin must stay above
                the threshold to be considered persistent.

        Returns:
            List of (low_freq, high_freq) tuples for suspicious tones.
        """

        if len(audio) < n_fft:
            return []

        hop_length = n_fft // 4
        stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
        magnitude = np.abs(stft)

        if magnitude.size == 0:
            return []

        mean_by_bin = magnitude.mean(axis=1)
        median_level = np.median(mean_by_bin)

        if median_level <= 0:
            return []

        prominence = mean_by_bin - median_level
        persistence_threshold = median_level * 10 ** (min_prominence_db / 20)
        persistence = (magnitude > persistence_threshold).mean(axis=1)

        candidate_indices = [
            idx
            for idx, prom in enumerate(prominence)
            if prom > 0 and persistence[idx] >= min_persistence
        ]

        # Sort candidates by prominence descending
        candidate_indices = sorted(candidate_indices, key=lambda idx: prominence[idx], reverse=True)
        candidate_indices = candidate_indices[:max_candidates]

        if not candidate_indices:
            return []

        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        bin_width = freqs[1] - freqs[0]

        ranges = []
        for idx in candidate_indices:
            center = freqs[idx]
            # Skip DC and near-Nyquist bins where filtering is unstable
            if center <= 20 or center >= sr / 2 - bin_width:
                continue

            lower = max(center - bin_width, 0.0)
            upper = min(center + bin_width, sr / 2)
            ranges.append((lower, upper))

        return ranges


class AudioQualityEnhancer:
    """Post-processing to enhance audio quality after watermark removal."""
    
    @staticmethod
    def add_natural_variations(audio: np.ndarray, sr: int,
                             variation_amount: float = 0.001,
                             seed: Optional[int] = None,
                             drift_amount: Optional[float] = None) -> np.ndarray:
        """
        Add subtle natural variations to combat AI detection.
        
        Args:
            audio: Input audio
            sr: Sample rate
            variation_amount: Amount of variation (0-1)
            seed: Seed for the timing drift and gain curve. Use the same seed
                for every channel of a file to keep the stereo image stable.
            drift_amount: Maximum speed deviation of the timing drift. 0 turns
                the drift off. Default: the same as variation_amount.
            
        Returns:
            Enhanced audio. The level is not normalised here. The caller
            protects against clipping when it writes the file.
        """
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        rng = np.random.default_rng(seed + 1)

        # 1. Micro-timing variations: one smooth, continuous drift
        if drift_amount is None:
            drift_amount = variation_amount
        result = smooth_time_warp(audio, sr, drift_amount, seed=seed)
        
        # 2. Dynamic micro-variations
        # Slowly varying gain curve: one control point per ~20 ms
        envelope_samples = max(100, int(len(audio) / max(sr * 0.02, 1)))
        random_envelope = rng.standard_normal(envelope_samples) * variation_amount
        smooth_envelope = signal.savgol_filter(random_envelope, 
                                              min(51, (envelope_samples // 2) * 2 - 1), 3)
        
        # Interpolate to full length
        envelope = np.interp(np.arange(len(audio)), 
                           np.linspace(0, len(audio), len(smooth_envelope)),
                           smooth_envelope)
        
        # Apply subtle volume variations
        result *= (1.0 + envelope)
        
        # 3. Add noise in quiet sections
        # The noise level follows the local signal level, so it stays masked
        # and the noise floor of a high-resolution file is not raised.
        frame_length = scaled_n_fft(sr, 2048)
        hop_length = frame_length // 4
        if len(audio) >= frame_length:
            rms = librosa.feature.rms(y=audio, frame_length=frame_length, 
                                      hop_length=hop_length, center=False)[0]
            
            # Find quiet frames (bottom 10%)
            quiet_threshold = np.percentile(rms, 10)
            relative_level = variation_amount * 0.1
            for i in np.where(rms < quiet_threshold)[0]:
                start = i * hop_length
                end = min(start + frame_length, len(result))
                if rms[i] > 0 and start < len(result):
                    result[start:end] += np.random.randn(end - start) * relative_level * rms[i]
        
        return result
    
    @staticmethod
    def harmonic_enhancement(audio: np.ndarray, sr: int,
                           enhancement_amount: float = 0.05) -> np.ndarray:
        """
        Add a small amount of soft-saturation harmonics.
        
        Args:
            audio: Input audio
            sr: Sample rate
            enhancement_amount: Enhancement level (0-1). 0 returns the input.
            
        Returns:
            Enhanced audio
        """
        # Mix in only the difference between the saturated and the clean
        # signal. The amount then controls the distortion level directly:
        # 0.01 gives harmonics about 70 dB below a half-scale signal.
        return audio + enhancement_amount * (np.tanh(audio) - audio)


# Example usage and testing
if __name__ == "__main__":
    # Test the fixes
    import soundfile as sf
    
    # Create test signal
    duration = 1.0
    sr = 44100
    t = np.linspace(0, duration, int(sr * duration))
    
    # Complex test signal with multiple components
    test_audio = (
        0.3 * np.sin(2 * np.pi * 440 * t) +  # A4
        0.2 * np.sin(2 * np.pi * 880 * t) +  # A5
        0.1 * np.sin(2 * np.pi * 1320 * t) + # E6
        0.05 * np.random.randn(len(t))       # Noise
    )
    
    # Add some problematic values
    test_audio[1000:1010] = np.nan
    test_audio[2000:2010] = np.inf
    
    print("Testing audio processing fixes...")
    
    # Test validation
    print(f"1. Validation test: {AudioProcessingFixes.validate_audio_content(test_audio)}")
    
    # Test NaN cleanup
    cleaned = AudioProcessingFixes.safe_nan_cleanup(test_audio)
    print(f"2. NaN cleanup test: {AudioProcessingFixes.validate_audio_content(cleaned)}")
    
    # Test filter design
    b, a = AudioProcessingFixes.safe_filter_design(sr, [18000, 20000], len(cleaned))
    print(f"3. Filter design test: {'Success' if b is not None else 'Failed'}")
    
    # Test conservative watermark removal
    watermark_cleaned = WatermarkRemovalFixes.conservative_frequency_removal(
        cleaned, sr, [(19000, 20000), (15000, 16000)]
    )
    print(f"4. Watermark removal test: {AudioProcessingFixes.validate_audio_content(watermark_cleaned)}")
    
    # Test quality enhancement
    enhanced = AudioQualityEnhancer.add_natural_variations(watermark_cleaned, sr)
    print(f"5. Quality enhancement test: {AudioProcessingFixes.validate_audio_content(enhanced)}")
    
    # Save test output
    sf.write("test_fixes_comprehensive.wav", enhanced, sr)
    print("\nTest complete! Output saved to test_fixes_comprehensive.wav")