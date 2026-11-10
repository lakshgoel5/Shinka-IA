# EVOLVE-BLOCK-START
"""
Adaptive filtering with enhanced signal classification and improved smoothing.

This approach uses a more refined classification system that better distinguishes 
between smooth, step-like, and noisy signal segments. It applies different filtering 
techniques based on local signal properties and adds post-processing for better 
output quality.

Key improvements:
- Enhanced signal classification using multiple statistical measures
- Better polynomial order selection for Savitzky-Golay filtering
- Additional smoothing of final output to reduce artifacts
- Improved handling of edge cases and numerical stability

Args:
    input_signal: Input time series data
    window_size: Size of the sliding window (typically 20)
    
Returns:
    Filtered signal with reduced noise and preserved features
"""

import numpy as np


def process_signal(input_signal, window_size=20):
    """
    Enhanced adaptive filtering with refined signal classification and smoothing.
    """
    if len(input_signal) < window_size:
        raise ValueError(f"Input signal length ({len(input_signal)}) must be >= window_size ({window_size})")
    
    # Ensure window_size is odd for symmetric treatment  
    if window_size % 2 == 0:
        window_size += 1
    
    output_length = len(input_signal) - window_size + 1
    filtered_signal = np.zeros(output_length)
    
    # Precompute indices for weighting
    indices = np.arange(window_size)
    
    for i in range(output_length):
        window = input_signal[i:i + window_size]
        
        # Compute comprehensive signal statistics
        window_mean = np.mean(window)
        window_std = np.std(window)
        window_range = np.max(window) - np.min(window)
        
        # Robust outlier detection using median absolute deviation
        window_median = np.median(window)
        mad = np.median(np.abs(window - window_median))
        
        # Estimate local smoothness using first differences
        if len(window) >= 2:
            first_diff = np.diff(window)
            diff_mean = np.mean(np.abs(first_diff))
            diff_std = np.std(first_diff)
            diff_range = np.max(first_diff) - np.min(first_diff)
        else:
            diff_mean = diff_std = diff_range = 0.0
        
        # Classification metrics
        # Signal-to-noise ratio estimate
        snr = window_range / (window_std + 1e-12) if window_std > 1e-12 else 100.0
        
        # Local variation measure
        local_var = np.var(window)
        
        # Determine signal type based on multiple criteria
        signal_type = "smooth"  # default
        
        # Step detection: high range vs std ratio, significant outliers, large gradients
        if (window_range > 3 * window_std and window_range > 0.5 * (abs(window_mean) + 1e-12)) or \
           (mad > 0.8 * window_std and window_std > 1e-12) or \
           (snr < 3 and window_std > 1e-12 and diff_mean > 0.5 * window_std) or \
           (diff_range > 2 * window_std and window_std > 1e-12):
            signal_type = "step"
        elif (local_var < 1e-6) or (window_std < 1e-8):
            signal_type = "flat"
        elif (snr > 10 and local_var > 1e-6) or (diff_mean < 0.1 * window_std and diff_std < 0.1 * window_std):
            signal_type = "smooth"
        else:
            signal_type = "mixed"
        
        # Apply appropriate filtering strategy
        if signal_type == "flat":
            # Nearly constant - return center value  
            filtered_signal[i] = window[window_size // 2]
        elif signal_type == "step":
            # Step/impulse regions - median filtering for robustness
            filtered_signal[i] = window_median
        elif signal_type == "smooth":
            # Smooth regions - Savitzky-Golay with adaptive order
            try:
                from scipy.signal import savgol_filter
                
                # Choose polynomial order adaptively based on signal characteristics
                if snr > 20:
                    poly_order = min(5, window_size // 2)
                elif snr > 10:
                    poly_order = min(4, window_size // 2)
                elif snr > 5:
                    poly_order = min(3, window_size // 2) 
                else:
                    poly_order = min(2, window_size // 2)
                
                # Ensure minimum polynomial order
                poly_order = max(1, poly_order)
                
                # Apply filter
                filtered_full = savgol_filter(window, window_size, poly_order, mode='nearest')
                filtered_signal[i] = filtered_full[window_size // 2]
                
            except (ImportError, Exception):
                # Fallback to weighted average with Gaussian weights
                weights = np.exp(-0.5 * ((indices - window_size//2) ** 2) / (window_size/3)**2)
                weights = weights / np.sum(weights)
                filtered_signal[i] = np.sum(weights * window)
        else:  # mixed case
            # Use weighted combination of approaches  
            weights = np.exp(-0.5 * ((indices - window_size//2) ** 2) / (window_size/4)**2)
            weights = weights / np.sum(weights)
            filtered_signal[i] = np.sum(weights * window)
    
    # Apply post-processing smoothing to reduce artifacts
    if len(filtered_signal) > 4:
        # Apply three-point moving average smoothing
        smoothed = np.zeros_like(filtered_signal)
        smoothed[0] = filtered_signal[0]
        smoothed[-1] = filtered_signal[-1]
        smoothed[1:-1] = (filtered_signal[:-2] + 2*filtered_signal[1:-1] + filtered_signal[2:]) / 4
        filtered_signal = smoothed
        
        # Apply secondary smoothing for even better artifact reduction
        if len(filtered_signal) > 6:
            final_smoothed = np.zeros_like(filtered_signal)
            final_smoothed[0] = smoothed[0]
            final_smoothed[-1] = smoothed[-1]
            final_smoothed[1:-1] = (smoothed[:-2] + 2*smoothed[1:-1] + smoothed[2:]) / 4
            filtered_signal = final_smoothed
    
    return filtered_signal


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
