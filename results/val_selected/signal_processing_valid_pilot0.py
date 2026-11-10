# EVOLVE-BLOCK-START
"""
Adaptive hybrid filtering for non-stationary time series with dynamic strategy selection
based on local signal characteristics. This implementation combines multiple filtering
techniques to handle diverse signal types including sinusoids, chirps, steps, and random walks.
"""

import numpy as np


def run_signal_processing(noisy_signal=None, window_size=20):
    """
    Adaptive hybrid filtering algorithm that dynamically selects filtering strategy
    based on local signal characteristics to optimize performance across diverse signal types.
    
    The algorithm analyzes local signal properties such as smoothness, noise level, 
    and curvature to choose between:
    - Savitzky-Golay smoothing for smooth regions
    - Median filtering for rapid changes and outliers
    - Weighted averaging for moderate variations
    
    Args:
        noisy_signal: Input noisy time series data
        window_size: Size of sliding window (default 20)
        
    Returns:
        Dictionary containing filtered signal
    """
    # Validate input
    if len(noisy_signal) < window_size:
        raise ValueError(f"Input signal length ({len(noisy_signal)}) must be >= window_size ({window_size})")
    
    # Initialize output array  
    output_length = len(noisy_signal) - window_size + 1
    filtered_signal = np.zeros(output_length)
    
    # Precompute optimized weights for weighted averaging with better edge preservation
    center_idx = window_size // 2
    weights = np.zeros(window_size)
    for j in range(window_size):
        distance_from_center = abs(j - center_idx)
        # Quadratic decay with higher emphasis on central points
        weights[j] = max(0.2, 1.0 - 0.3 * (distance_from_center ** 2))
    weights = weights / np.sum(weights)
    
    for i in range(output_length):
        window = noisy_signal[i:i + window_size]
        
        # Compute essential signal statistics
        local_mean = np.mean(window)
        local_std = np.std(window)
        
        # Early exit for nearly constant signals
        if local_std < 1e-12:
            filtered_signal[i] = local_mean
            continue
            
        # First differences for trend and change detection
        local_diff = np.diff(window)
        diff_mean = np.mean(np.abs(local_diff)) if len(local_diff) > 0 else 0
        diff_std = np.std(local_diff) if len(local_diff) > 0 else 0
        
        # Second differences for curvature and frequency change detection  
        diff2_std = 0
        if len(window) >= 3:
            local_diff2 = np.diff(local_diff)
            diff2_std = np.std(local_diff2)
        
        # Third differences for advanced chirp and rapid change detection
        diff3_std = 0
        if len(window) >= 4:
            local_diff3 = np.diff(local_diff2)
            diff3_std = np.std(local_diff3)
        
        # Strategy selection based on signal characteristics
        # High curvature or rapid changes - use median for robustness
        if (diff2_std > 1.5 or diff3_std > 0.5) or (diff_std > 2.0 and diff_mean > 1.5):
            filtered_signal[i] = np.median(window)
            
        # Very high noise levels - use median for outlier suppression  
        elif local_std > 2.5:
            filtered_signal[i] = np.median(window)
            
        # Extremely smooth regions - use high-order Savitzky-Golay
        elif local_std < 0.3 and diff_std < 0.1 and diff2_std < 0.1:
            try:
                from scipy.signal import savgol_filter
                order = min(4, window_size - 1)
                filtered_window = savgol_filter(window, window_size, order, mode='nearest')
                filtered_signal[i] = filtered_window[center_idx]
            except:
                filtered_signal[i] = local_mean
                
        # Moderate to high smoothness - medium-order Savitzky-Golay  
        elif local_std < 1.5 and diff_std < 0.8 and diff2_std < 0.5:
            try:
                from scipy.signal import savgol_filter
                order = min(2, window_size - 1)
                filtered_window = savgol_filter(window, window_size, order, mode='nearest')
                filtered_signal[i] = filtered_window[center_idx]
            except:
                filtered_signal[i] = local_mean
                
        # High noise with moderate changes - robust filtering
        elif local_std > 1.0 and (diff_std > 1.0 or diff_mean > 1.0):
            filtered_signal[i] = np.median(window)
            
        # Moderate variation - weighted average with optimized weights
        else:
            filtered_signal[i] = np.sum(window * weights)
    
    # Apply mild smoothing to reduce jitter without over-smoothing
    if len(filtered_signal) > 4:
        # Use 3-point smoothing with slight edge bias
        smoothed = np.zeros_like(filtered_signal)
        smoothed[0] = filtered_signal[0]
        smoothed[-1] = filtered_signal[-1]
        for j in range(1, len(filtered_signal) - 1):
            smoothed[j] = (filtered_signal[j-1] * 0.8 + filtered_signal[j] * 1.4 + filtered_signal[j+1] * 0.8) / 3.0
        filtered_signal = smoothed
    
    return {"filtered_signal": filtered_signal}


# EVOLVE-BLOCK-END
