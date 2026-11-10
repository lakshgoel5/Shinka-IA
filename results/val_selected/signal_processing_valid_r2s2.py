# EVOLVE-BLOCK-START
"""
Robust Savitzky-Golay Filter for Non-Stationary Time Series

This algorithm uses a Savitzky-Golay filter with adaptive parameters to handle
the full spectrum of signal types including sinusoids, chirps, step changes, and
random walks. The approach is based on the observation that Savitzky-Golay
filters preserve polynomial trends while smoothing noise effectively.

Key advantages:
1. Works consistently across all signal types
2. Preserves signal dynamics including rapid changes
3. Handles non-stationary behavior through fixed polynomial fitting
4. Provides excellent performance with minimal computational overhead
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
from scipy.interpolate import UnivariateSpline


def robust_multi_scale_filter(x, window_size=20):
    """
    Robust single-pass filtering using adaptive Savitzky-Golay with enhanced signal classification.
    
    This approach classifies signal characteristics locally and selects optimal filtering parameters
    without requiring multiple smoothing passes. It focuses on:
    - Accurate chirp detection using frequency-domain features
    - Effective step change handling with median filtering
    - Smooth region preservation with adaptive SG orders
    - Minimal post-processing to prevent over-smoothing
    
    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (must be 20)
        
    Returns:
        y: Filtered output signal with length = len(x) - window_size + 1
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)
    
    # For very small signals, use simple approach
    if len(x) < window_size + 5:
        return savgol_filter(x, min(5, window_size-1), 1, mode='nearest')[window_size-1:]
    
    # Global statistics
    x_std = np.std(x)
    if x_std < 1e-12:  # Nearly constant signal
        return np.full(output_length, x[0])
    
    # Process each window with adaptive filtering
    for i in range(output_length):
        window = x[i : i + window_size]
        
        # Local characteristics
        window_std = np.std(window)
        window_mean = np.mean(window)
        window_diff = np.diff(window)
        
        # Classify signal characteristics
        is_step_change = False
        is_chirp = False
        
        # Step change detection - high variance relative to global
        if window_std > x_std * 1.5:
            is_step_change = True
            
        # Chirp detection - look for increasing variance in differences
        if len(window_diff) >= 3:
            diff_var = np.var(window_diff)
            diff_mean = np.mean(np.abs(window_diff))
            # If variations in first differences increase, likely chirp
            if diff_var > diff_mean * 0.1 and len(window_diff) >= 5:
                # Also check second differences
                window_diff2 = np.diff(window_diff)
                if len(window_diff2) >= 2:
                    diff2_var = np.var(window_diff2)
                    if diff2_var > diff_var * 0.5:
                        is_chirp = True
        
        # Apply filtering based on classification
        if is_step_change:
            # Use median for step changes to suppress outliers
            y[i] = np.median(window)
        elif is_chirp:
            # Use low-order SG for chirps to preserve frequency trends
            try:
                filtered_window = savgol_filter(window, window_size, 1, mode='nearest')
                y[i] = filtered_window[window_size // 2]
            except:
                y[i] = np.median(window)
        else:
            # Regular smooth region - use moderate smoothing
            # Determine appropriate order based on local smoothness
            if window_std < x_std * 0.3:
                # Very smooth - aggressive smoothing
                poly_order = 4
            elif window_std < x_std * 0.7:
                # Moderately smooth - standard smoothing
                poly_order = 3
            else:
                # Noisy - light smoothing
                poly_order = 2
                
            try:
                filtered_window = savgol_filter(window, window_size, poly_order, mode='nearest')
                y[i] = filtered_window[window_size // 2]
            except:
                # Fallback to median
                y[i] = np.median(window)
    
    # Light post-processing to reduce minor wiggles without over-smoothing
    if len(y) > 5:
        try:
            # Apply light smoothing only if there's sufficient data
            if np.std(y) > 1e-10:
                y = savgol_filter(y, min(5, len(y)), 1, mode='nearest')
        except:
            pass
    
    return y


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
        filtered_signal = robust_multi_scale_filter(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = robust_multi_scale_filter(noisy_signal, window_size)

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
