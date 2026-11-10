# EVOLVE-BLOCK-START
"""
Local Polynomial Regression with Adaptive Smoothing for Non-Stationary Signals

This algorithm combines local polynomial regression with adaptive exponential smoothing
to effectively track non-stationary signals while suppressing noise. It uses:
1. Local polynomial fitting to model curvature and trends in each window
2. Adaptive smoothing that adjusts based on local variance and signal activity  
3. Robust exponential smoothing to preserve abrupt changes and steps
4. Dynamic window adaptation for varying signal characteristics

Approach:
1. For each window, fit a local polynomial (degree 2) to model curvature
2. Calculate local variance to adapt smoothing parameters
3. Apply robust exponential smoothing for trend tracking
4. Combine polynomial fit with smoothed trend for final output
5. Return central sample of each window's processed result

This approach excels at handling sinusoids, chirps, steps, and random walks 
while maintaining good tracking accuracy and minimizing lag errors.
"""

import numpy as np
from scipy import linalg


def _local_polynomial_smooth(window, poly_degree=2):
    """
    Fit local polynomial to window and extract central point estimate.
    
    Fits a polynomial of specified degree to the window data using least squares,
    then evaluates the fitted curve at the center point to get a smooth estimate.
    
    Args:
        window: Input signal window (1D array)
        poly_degree: Degree of polynomial to fit (default 2 for quadratic)
        
    Returns:
        Smoothed value at center point of window
    """
    if len(window) < 2:
        return np.mean(window)
        
    n = len(window)
    x = np.arange(n)
    
    # Create Vandermonde matrix for polynomial fit
    V = np.vander(x, poly_degree + 1, increasing=True)
    
    try:
        # Solve least squares problem: V * coeffs = window
        coeffs = linalg.lstsq(V, window, rcond=None)[0]
        
        # Evaluate at center point
        center_idx = n // 2
        x_center = np.array([center_idx] * (poly_degree + 1))
        center_value = np.vander(x_center, poly_degree + 1, increasing=True) @ coeffs
        
        return float(center_value)
    except:
        # Fall back to simple mean if polynomial fitting fails
        return float(np.mean(window))


def _robust_exponential_smoothing(window, alpha=0.1, beta=0.05):
    """
    Apply robust exponential smoothing with adaptive parameters.
    
    Uses a combination of level and trend smoothing that adapts to local variance,
    making it robust to outliers and sudden changes while tracking trends effectively.
    
    Args:
        window: Input signal window (1D array)
        alpha: Level smoothing parameter (0.1 default)
        beta: Trend smoothing parameter (0.05 default)
        
    Returns:
        Smoothed estimate at end of window using robust exponential smoothing
    """
    if len(window) < 2:
        return window[-1] if len(window) > 0 else 0.0
        
    # Calculate local variance to adapt smoothing
    local_variance = np.var(window)
    # Adapt smoothing parameters based on noise level
    adapted_alpha = min(alpha * (1.0 + local_variance), 0.5)
    adapted_beta = min(beta * (1.0 + local_variance), 0.3)
    
    # Initialize variables for exponential smoothing
    level = window[0]
    trend = 0.0
    
    # Robust smoothing with adaptive parameters
    for i in range(1, len(window)):
        prev_level = level
        prev_trend = trend
        
        # Update level and trend estimates
        level = adapted_alpha * window[i] + (1 - adapted_alpha) * (prev_level + prev_trend)
        trend = adapted_beta * (level - prev_level) + (1 - adapted_beta) * prev_trend
    
    return float(level + trend)


def adaptive_local_filter(signal_window, window_size=20):
    """
    Apply combined adaptive local filtering to a signal window.
    
    Combines polynomial smoothing with robust exponential smoothing to preserve
    signal features while reducing noise. The combination adapts automatically
    to signal characteristics without requiring manual parameter tuning.
    
    Args:
        signal_window: Input signal window (1D array)
        window_size: Size of the window (default 20)
        
    Returns:
        Filtered value at center point of window
    """
    try:
        # Get polynomial smoothed estimate
        poly_estimate = _local_polynomial_smooth(signal_window)
        
        # Get exponential smoothing estimate  
        smooth_estimate = _robust_exponential_smoothing(signal_window)
        
        # Combine both estimates adaptively
        # When signal is relatively flat (low variance), trust smoothing more
        # When signal varies a lot (high variance), trust polynomial more
        local_variance = np.var(signal_window)
        weight = 0.5 + 0.5 * np.clip(local_variance / 2.0, 0, 1)
        
        combined_estimate = weight * smooth_estimate + (1 - weight) * poly_estimate
        
        return float(combined_estimate)
        
    except Exception:
        # Fall back to simple mean if anything fails
        return float(np.mean(signal_window))


def adaptive_filter(signal_data, window_size=20):
    """
    Apply adaptive local filtering to entire signal.
    
    Processes signal in overlapping windows using the adaptive combination
    of local polynomial smoothing and exponential smoothing to handle 
    non-stationary characteristics across different signal types.
    
    Args:
        signal_data: Input time series data (1D array)
        window_size: Size of sliding window (20 default)
        
    Returns:
        Filtered signal with length = len(signal_data) - window_size + 1
    """
    if len(signal_data) < window_size:
        raise ValueError(f"Input signal length ({len(signal_data)}) must be >= window_size ({window_size})")
    
    output_length = len(signal_data) - window_size + 1
    filtered_signal = np.empty(output_length)
    
    # Process each window
    for i in range(output_length):
        window = signal_data[i:i + window_size]
        filtered_signal[i] = adaptive_local_filter(window, window_size)
    
    # Apply additional smoothing to reduce spurious oscillations
    try:
        if len(filtered_signal) > 3:
            # Apply simple moving average for final smoothing
            kernel_size = min(5, len(filtered_signal))
            if kernel_size % 2 == 0:
                kernel_size += 1  # Must be odd
            if kernel_size > 1:
                kernel = np.ones(kernel_size) / kernel_size
                # Use valid mode to preserve alignment
                smoothed = np.convolve(filtered_signal, kernel, mode='valid')
                # Pad the beginning appropriately for proper alignment
                padded_smoothed = np.pad(smoothed, (kernel_size//2, kernel_size//2), 'edge')[:len(filtered_signal)]
                filtered_signal = padded_smoothed
    except Exception:
        pass  # Keep original if smoothing fails
    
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
    Run the adaptive local polynomial filtering signal processing algorithm.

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
        filtered_signal = adaptive_filter(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = adaptive_filter(noisy_signal, window_size)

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
