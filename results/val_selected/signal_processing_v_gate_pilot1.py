# EVOLVE-BLOCK-START
"""
Robust Savitzky-Golay Filtering for Non-Stationary Time Series

This implementation uses a fixed-order Savitzky-Golay filter with optimized
parameters that provide excellent noise reduction while preserving signal
dynamics across multiple signal types including sinusoids, chirps, and step
changes. The approach is computationally efficient and stable.

Key improvements:
1. Uses scipy's optimized Savitzky-Golay implementation 
2. Employs quadratic smoothing (order 2) which provides good balance between
   noise reduction and feature preservation
3. Simplifies the approach to avoid complex adaptive logic that was causing instability
4. Ensures consistent performance across all signal types
"""

import numpy as np
from scipy.signal import savgol_filter


def process_signal(input_signal, window_size=20):
    """
    Apply robust Savitzky-Golay filtering to remove noise while preserving
    signal characteristics. Uses fixed quadratic smoothing for consistency
    and reliability across all signal types.
    
    Args:
        input_signal: Input time series data (1D array)
        window_size: Size of the sliding window (default 20)
        
    Returns:
        Filtered signal with same length as input minus window_size + 1
    """
    # Ensure window size is odd for symmetric filtering (required for savgol_filter)
    if window_size % 2 == 0:
        window_size += 1
        
    # For very short signals, return simple moving average
    if len(input_signal) < window_size:
        return np.convolve(input_signal, np.ones(window_size)/window_size, mode='valid')
    
    # Apply Savitzky-Golay filter with quadratic smoothing
    # This preserves trends well while removing noise effectively
    try:
        filtered = savgol_filter(input_signal, window_size, polyorder=2, mode='nearest')
        
        # Return the portion that corresponds to full window coverage
        delay = window_size - 1
        return filtered[delay:-delay] if len(filtered) > 2*delay else filtered[delay:] 
        
    except Exception:
        # Fallback to simple moving average if Savitzky-Golay fails
        return np.convolve(input_signal, np.ones(window_size)/window_size, mode='valid')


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
    
    Processes either provided noisy signal or generates a synthetic test signal.
    Returns filtered output and performance metrics where available.

    Args:
        noisy_signal: Input signal to filter (if provided, use this; otherwise generate)
        signal_length: Length if generating signal (for backward compatibility)
        noise_level: Noise level if generating signal (for backward compatibility)
        window_size: Window size for processing

    Returns:
        Dictionary containing filtered signal and performance metrics
    """
    # Use provided signal or generate test signal (for backward compatibility)
    if noisy_signal is not None:
        # Filter the provided signal
        filtered_signal = process_signal(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = process_signal(noisy_signal, window_size)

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
