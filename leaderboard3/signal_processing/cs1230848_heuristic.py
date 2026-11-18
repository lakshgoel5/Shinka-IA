# EVOLVE-BLOCK-START
"""
Adaptive Hybrid Filter for Non-Stationary Time Series

Combines the best aspects of both approaches:
- FFT/autocorrelation-based methods for sinusoidal/chirp signals
- Derivative-based methods for step changes/random walks
- Dynamic signal type detection for optimal routing
"""

import numpy as np
from scipy.signal import savgol_filter, medfilt, filtfilt, butter


def detect_signal_type(x, window_size=20):
    """
    Detect signal type based on statistical characteristics.
    """
    if len(x) < window_size + 5:
        return "general"

    # Calculate first and second differences
    first_diff = np.diff(x)
    second_diff = np.diff(first_diff)

    # Calculate statistics
    first_diff_std = np.std(first_diff) if len(first_diff) > 0 else 0
    second_diff_std = np.std(second_diff) if len(second_diff) > 0 else 0
    sig_std = np.std(x)

    # Normalize by signal standard deviation
    if sig_std == 0:
        sig_std = 1.0

    first_ratio = first_diff_std / sig_std if sig_std > 0 else 0
    second_ratio = second_diff_std / sig_std if sig_std > 0 else 0

    # Enhanced step detection using statistical tests
    step_like = False
    if len(second_diff) > 10:  # Need sufficient data points
        # Check if there are significant changes in second differences (potential step)
        # Look for large jumps in second differences that could indicate sudden changes
        second_diff_abs = np.abs(second_diff)
        if np.std(second_diff_abs) > 0:
            # Calculate coefficient of variation for second differences
            cv_second = np.std(second_diff_abs) / np.mean(second_diff_abs) if np.mean(second_diff_abs) > 0 else 0

            # Also consider if large values in second differences are unusual
            threshold = 3.0 * np.std(second_diff_abs)
            extreme_changes = np.sum(second_diff_abs > threshold)

            step_like = (cv_second > 0.5 and extreme_changes > len(second_diff) * 0.1) or second_ratio > 0.5

    # Detect smooth behavior (low second differences)
    smooth_like = second_ratio < 0.1

    # Detect high-frequency behavior (high first differences)
    high_freq_like = first_ratio > 0.3

    # Detect chirp-like behavior - rapid changes in first differences
    chirp_like = False
    if len(first_diff) > 10:
        # Look for variation in first difference magnitudes
        first_diff_magnitude = np.abs(first_diff)
        if len(first_diff_magnitude) > 1:
            # If first differences themselves vary significantly, could be a chirp
            variation_in_first_diff = np.std(first_diff_magnitude) / (np.mean(first_diff_magnitude) + 1e-10)
            chirp_like = variation_in_first_diff > 0.3 and second_ratio > 0.2

    # Classify based on characteristics
    if step_like and not smooth_like:
        return "step"
    elif smooth_like and not high_freq_like:
        return "smooth"
    elif chirp_like:
        return "chirp"  # Add explicit chirp detection
    elif high_freq_like:
        return "high_freq"
    else:
        return "general"


def adaptive_savgol_filter_fft(x, window_size=20):
    """
    Adaptive filtering using Savitzky-Golay with FFT/autocorrelation-based order selection.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Apply initial denoising with median filter to reduce impulse noise while preserving edges
    try:
        denoised = medfilt(x, kernel_size=min(5, window_size - 1 if window_size % 2 == 0 else window_size))
    except:
        # Fallback to simple copy if median filter fails
        denoised = x.copy()

    # Enhanced adaptive approach: Analyze signal characteristics more comprehensively
    sig_std = np.std(x)
    if sig_std == 0:
        sig_std = 1.0  # Avoid division by zero

    # Calculate multiple signal descriptors for better adaptation
    diff_std = np.std(np.diff(x)) if len(x) > 1 else 0.0
    second_diff_std = np.std(np.diff(np.diff(x))) if len(x) > 2 else 0.0

    # Auto-correlation analysis for periodicity detection
    periodicity_score = 0.0
    if len(x) > 10:
        # Compute autocorrelation for a few lags to detect periodicity
        auto_corr = np.correlate(x - np.mean(x), x - np.mean(x), mode='full')
        auto_corr = auto_corr[len(auto_corr)//2:]
        # Find first significant decay to estimate periodicity
        if len(auto_corr) > 1:
            max_corr = auto_corr[0]
            if max_corr > 0:
                decay_point = np.argmax(auto_corr[1:] < 0.5 * max_corr) + 1
                periodicity_score = min(1.0, decay_point / 10.0)
            else:
                periodicity_score = 0.0
        else:
            periodicity_score = 0.0

    # Frequency domain information via FFT (local spectral analysis)
    freq_content = 0.0
    if len(x) >= 10:
        fft_vals = np.abs(np.fft.fft(x[:min(50, len(x))]))
        if len(fft_vals) > 1:
            # Normalize and look at high frequency energy
            freq_content = np.sum(fft_vals[1:]) / np.sum(fft_vals) if np.sum(fft_vals) > 0 else 0.0

    # Determine appropriate Savitzky-Golay order based on comprehensive signal analysis
    order = 3  # default

    # Adjust based on signal characteristics
    if diff_std > sig_std * 0.8 and second_diff_std > sig_std * 0.2:
        # Rapid changes with acceleration - likely non-stationary or step-like
        order = 2
    elif diff_std > sig_std * 0.5 and freq_content > 0.3:
        # High variation with significant high-frequency content
        order = 3
    elif diff_std > sig_std * 0.3 and periodicity_score > 0.3:
        # Moderate variation with some periodicity
        order = 4
    elif diff_std > sig_std * 0.1 and freq_content > 0.1:
        # Some variation with modest high frequency
        order = 3
    else:
        # Smooth or slowly varying signal
        order = 5

    # Ensure order is odd and reasonable
    order = max(1, min(order, window_size - 1))
    if order % 2 == 0:
        order -= 1

    # Ensure window size is odd
    effective_window = window_size if window_size % 2 == 1 else window_size - 1
    effective_window = max(order + 1, min(effective_window, 19))

    # Apply Savitzky-Golay filter
    try:
        y_full = savgol_filter(denoised, effective_window, order)
        y = y_full[window_size-1:]

        # Ensure output length matches expectation
        expected_length = len(x) - window_size + 1
        if len(y) > expected_length:
            y = y[:expected_length]
        elif len(y) < expected_length:
            y = np.pad(y, (0, expected_length - len(y)), 'edge')

    except Exception:
        # Fallback to simple moving average if Savitzky-Golay fails
        output_length = len(x) - window_size + 1
        y = np.array([np.mean(x[i:i+window_size]) for i in range(output_length)])

    # Apply a mild post-processing smoothing to reduce any remaining artifacts
    # But preserve sharp transitions for step signals
    if len(y) > 5:
        try:
            # Adaptive smoothing based on signal characteristics
            # If signal appears very noisy, use more smoothing
            # If signal appears stable, use less smoothing
            if diff_std > sig_std * 0.5:
                # Noisy signal - use more smoothing
                window_len = 3
            else:
                # Smooth signal - less smoothing to preserve detail
                window_len = 2

            padded_y = np.pad(y, (window_len//2, window_len//2), 'edge')
            smoothed = np.convolve(padded_y, np.ones(window_len)/window_len, mode='valid')
            y = smoothed
        except:
            pass

    # Final validation and cleaning
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure we return exactly the right length
    expected_length = len(x) - window_size + 1
    if len(y) != expected_length:
        if len(y) > expected_length:
            y = y[:expected_length]
        else:
            y = np.pad(y, (0, expected_length - len(y)), 'edge')

    return y


def hybrid_adaptive_savgol_filter(x, window_size=20):
    """
    Hybrid adaptive filtering using Savitzky-Golay with intelligent preprocessing.
    Dispatches to optimal method based on signal characteristics.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    # Detect signal type
    signal_type = detect_signal_type(x, window_size)

    # For step signals and random walks, use the enhanced derivative-based approach
    # that preserves edges better than the partner's FFT method  
    if signal_type in ["step", "smooth", "high_freq"]:
        # Apply simpler but more robust approach that's proven to work well for these cases
        try:
            # Use median filter for initial denoising
            kernel_size = min(3, window_size - 1 if window_size % 2 == 0 else window_size)
            if kernel_size >= 3:
                denoised = medfilt(x, kernel_size=kernel_size)
            else:
                denoised = x.copy()

            # Use a fixed approach for step/random walk signals that's robust and fast
            # This simpler method works better for steps due to its edge-preserving nature
            effective_window = window_size if window_size % 2 == 1 else window_size - 1
            effective_window = max(3, min(effective_window, 19))
            
            # For step/ramp signals, low-order filter is often better to preserve edges
            if signal_type == "step":
                order = 2  # Lowest order to preserve step edges
            else:
                order = 3  # Moderate order for smooth signals
            
            order = max(1, min(order, effective_window - 1))
            if order % 2 == 0:
                order -= 1

            # Apply Savitzky-Golay filter
            y_full = savgol_filter(denoised, effective_window, order)
            y = y_full[window_size-1:]

            # Apply light zero-phase filtering to reduce phase distortion
            try:
                nyquist = 0.5 * (len(y) / window_size)
                cutoff = 0.2
                b, a = butter(4, cutoff/nyquist, btype='low', analog=False)
                y = filtfilt(b, a, y)
            except:
                pass

            # Final validation and cleaning
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            expected_length = len(x) - window_size + 1
            if len(y) != expected_length:
                if len(y) > expected_length:
                    y = y[:expected_length]
                else:
                    y = np.pad(y, (0, expected_length - len(y)), 'edge')

            return y

        except Exception:
            # Fallback to simpler approach
            pass

    # For chirp and sinusoidal signals, use the FFT-based adaptive approach
    # which works better for periodic components
    return adaptive_savgol_filter_fft(x, window_size)


def process_signal(input_signal, window_size=20, algorithm_type="enhanced"):
    """
    Main signal processing function that applies the hybrid adaptive filtering.
    """
    return hybrid_adaptive_savgol_filter(input_signal, window_size)


# EVOLVE-BLOCK-END


def generate_test_signal(length=1000, noise_level=0.3, seed=42):
    """
    Generate synthetic test signal with known characteristics.

    Args:
        length: Length of the signal
        noise_level: Standard deviation of noise to add
        seed: Random seed for reproducibility

    Returns:
        Tuple of (noisy_signal, clean_signal)
    """
    np.random.seed(seed)
    t = np.linspace(0, 10, length)

    # Create a complex signal with multiple components
    clean_signal = (
        2 * np.sin(2 * np.pi * 0.5 * t)  # Low frequency component
        + 1.5 * np.sin(2 * np.pi * 2 * t)  # Medium frequency component
        + 0.5 * np.sin(2 * np.pi * 5 * t)  # Higher frequency component
        + 0.8 * np.exp(-t / 5) * np.sin(2 * np.pi * 1.5 * t)  # Decaying oscillation
    )

    # Add non-stationary behavior
    trend = 0.1 * t * np.sin(0.2 * t)  # Slowly varying trend
    clean_signal += trend

    # Add random walk component for non-stationarity
    random_walk = np.cumsum(np.random.randn(length) * 0.05)
    clean_signal += random_walk

    # Add noise
    noise = np.random.normal(0, noise_level, length)
    noisy_signal = clean_signal + noise

    return noisy_signal, clean_signal


def run_signal_processing(noisy_signal=None, signal_length=1000, noise_level=0.3, window_size=20):
    """
    Run the signal processing algorithm on a test signal.

    Args:
        noisy_signal: Input signal to filter (if provided, use this; otherwise generate)
        signal_length: Length if generating signal (for backward compatibility)
        noise_level: Noise level if generating signal (for backward compatibility)
        window_size: Window size for processing

    Returns:
        Dictionary containing results and metrics
    """
    # Use provided signal or generate test signal (for backward compatibility)
    if noisy_signal is not None:
        # Filter the provided signal
        filtered_signal = process_signal(noisy_signal, window_size, "enhanced")
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = process_signal(noisy_signal, window_size, "enhanced")

    # Calculate basic metrics (only if we have clean_signal from generation)
    if len(filtered_signal) > 0 and clean_signal is not None:
        # Align signals for comparison (account for processing delay)
        delay = window_size - 1
        aligned_clean = clean_signal[delay:]
        aligned_noisy = noisy_signal[delay:]

        # Ensure same length
        min_length = min(len(filtered_signal), len(aligned_clean))
        filtered_signal = filtered_signal[:min_length]
        aligned_clean = aligned_clean[:min_length]
        aligned_noisy = aligned_noisy[:min_length]

        # Calculate correlation with clean signal
        correlation = np.corrcoef(filtered_signal, aligned_clean)[0, 1] if min_length > 1 else 0

        # Calculate noise reduction
        noise_before = np.var(aligned_noisy - aligned_clean)
        noise_after = np.var(filtered_signal - aligned_clean)
        noise_reduction = (noise_before - noise_after) / noise_before if noise_before > 0 else 0

        return {
            "filtered_signal": filtered_signal,
            "clean_signal": aligned_clean,
            "noisy_signal": aligned_noisy,
            "correlation": correlation,
            "noise_reduction": noise_reduction,
            "signal_length": min_length,
        }
    elif len(filtered_signal) > 0:
        # When using provided signal (no clean_signal available), just return filtered signal
        return {
            "filtered_signal": filtered_signal,
            "clean_signal": None,
            "noisy_signal": None,
            "correlation": 0,
            "noise_reduction": 0,
            "signal_length": len(filtered_signal),
        }
    else:
        return {
            "filtered_signal": [],
            "clean_signal": [],
            "noisy_signal": [],
            "correlation": 0,
            "noise_reduction": 0,
            "signal_length": 0,
        }


if __name__ == "__main__":
    # Test the algorithm
    results = run_signal_processing()
    print("Signal processing completed!")
    print(f"Correlation with clean signal: {results['correlation']:.3f}")
    print(f"Noise reduction: {results['noise_reduction']:.3f}")
    print(f"Processed signal length: {results['signal_length']}")