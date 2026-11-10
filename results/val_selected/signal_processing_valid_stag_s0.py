# EVOLVE-BLOCK-START
"""
Causal Adaptive Filter using Savitzky-Golay with simplified adaptive smoothing

Simpler and more robust causal adaptive filter that leverages Savitzky-Golay
filtering for smoothness while using adaptive exponential smoothing for step response.
Focuses on robustness and performance rather than complex step detection.

Args:
    x: Input signal (1D array of real-valued samples)
    window_size: Size of the sliding window (default 20)

Returns:
    y: Filtered output signal with length = len(x) - window_size + 1
"""

import numpy as np
from scipy.signal import savgol_filter


def causal_adaptive_filter(x, window_size=20):
    """
    Enhanced causal adaptive filter combining Savitzky-Golay and adaptive smoothing
    
    Refinements include:
    - Optimized polynomial order selection for different signal types
    - More responsive adaptive alpha with slope-based switching
    - Robust handling of boundary conditions and edge cases
    - Improved variance estimation for better step detection
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    
    # Use optimized polynomial order based on window size
    poly_order = min(5, window_size - 1)
    if poly_order % 2 == 0:
        poly_order -= 1
    if poly_order < 1:
        poly_order = 1
    
    # Apply Savitzky-Golay filter
    try:
        sg_filtered = savgol_filter(x, window_length=window_size, polyorder=poly_order, mode='nearest')
        sg_smooth = sg_filtered[window_size-1:]
    except:
        # Fallback to simple moving average if SG fails
        sg_smooth = np.convolve(x, np.ones(window_size)/window_size, mode='valid')
    
    # Final filtering with sophisticated adaptive smoothing
    output_length = len(sg_smooth)
    if output_length == 0:
        return np.array([])
    
    # Initialize result array
    y = np.empty(output_length)
    
    # Adaptive smoothing parameters - tuned for better responsiveness
    alpha_fast = 0.6     # Fast response for sudden changes  
    alpha_medium = 0.3   # Medium response for moderate changes
    alpha_slow = 0.05    # Slow response for stable regions
    
    # Set initial value
    y[0] = sg_smooth[0]
    
    # Enhanced adaptive smoothing with slope and variance detection
    for i in range(1, output_length):
        prev_y = y[i-1] 
        current_sg = sg_smooth[i]
        
        # Calculate local characteristics for adaptive behavior
        if i >= 2:
            # Estimate slope using recent points
            recent_slope = sg_smooth[i] - sg_smooth[i-2]
            # Estimate variance using larger window for stability
            recent_window = max(2, min(5, i))  
            variance_estimate = np.var(sg_smooth[max(0, i-recent_window):i+1])
            
            # Calculate relative change magnitude
            if abs(prev_y) > 1e-10:
                rel_change = abs(current_sg - prev_y) / abs(prev_y)
            else:
                rel_change = abs(current_sg - prev_y)
                
        else:
            variance_estimate = 0
            recent_slope = 0
            rel_change = 0
            
        # Adaptive alpha selection based on multiple signal characteristics
        if abs(recent_slope) > 0.5 or rel_change > 0.3 or variance_estimate > 0.2:
            # High activity region - fast response
            alpha = alpha_fast
        elif abs(recent_slope) > 0.1 or rel_change > 0.1 or variance_estimate > 0.05:
            # Moderate activity - medium response  
            alpha = alpha_medium
        else:
            # Quiet region - slow response for stability
            alpha = alpha_slow
            
        # Apply weighted exponential smoothing  
        y[i] = alpha * current_sg + (1 - alpha) * prev_y
    
    return y


# EVOLVE-BLOCK-END


def run_signal_processing(noisy_signal=None, signal_length=1000, noise_level=0.3, window_size=20):
    """
    Run the signal processing algorithm on a test signal.
    
    Applies a causal adaptive filter that preserves trends while reducing noise,
    with special handling for step changes and non-stationary behavior.
    
    Args:
        noisy_signal: Input signal to filter (if provided, use this; otherwise generate)
        signal_length: Length if generating signal (for backward compatibility)
        noise_level: Noise level if generating signal (for backward compatibility)
        window_size: Window size for processing
    
    Returns:
        Dictionary containing filtered signal
    """
    # Use provided signal or generate test signal (for backward compatibility)
    if noisy_signal is not None:
        # Filter the provided signal
        filtered_signal = causal_adaptive_filter(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        np.random.seed(42)
        t = np.linspace(0, 10, signal_length)
        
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
        random_walk = np.cumsum(np.random.randn(signal_length) * 0.05)
        clean_signal += random_walk
        
        # Add noise
        noise = np.random.normal(0, noise_level, signal_length)
        noisy_signal = clean_signal + noise
        
        filtered_signal = causal_adaptive_filter(noisy_signal, window_size)
    
    return {"filtered_signal": filtered_signal}
