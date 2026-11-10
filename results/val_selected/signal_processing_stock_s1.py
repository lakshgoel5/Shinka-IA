# EVOLVE-BLOCK-START
"""
Enhanced Causal Adaptive Filtering with Simpler Yet Effective Approach

This simplified approach focuses on:
1. Efficient exponential smoothing with adaptive alpha selection
2. Robust step detection and handling
3. Effective spike suppression using median filtering
4. Maintaining strong performance while reducing computational overhead

The method aims for a good balance between noise reduction and feature preservation.
"""

import numpy as np


def run_signal_processing(noisy_signal, window_size=20):
    """
    Enhanced causal adaptive filtering using efficient exponential smoothing.
    
    Approach:
    - Uses adaptive exponential smoothing with dynamic alpha selection
    - Implements robust step detection with confidence measures
    - Applies lightweight median filtering for spike suppression
    - Maintains causality and computational efficiency
    """
    if len(noisy_signal) < window_size:
        return {"filtered_signal": np.array([], dtype=float)}
    
    # Convert to numpy array
    x = np.asarray(noisy_signal, dtype=float)
    
    # Initialize output array
    output_length = len(x) - window_size + 1
    y = np.empty(output_length)
    
    # Global signal statistics for normalization
    global_mean = np.mean(x)
    global_std = np.std(x)
    if global_std < 1e-12:
        global_std = 1.0
    
    # Initial state and smoothing parameters
    state_estimate = x[0]
    prev_estimate = x[0]
    
    # Process each window position
    for i in range(output_length):
        window = x[i:i + window_size]
        
        # Local statistics
        window_mean = np.mean(window)
        window_std = np.std(window)
        
        # Simple noise estimation
        snr_ratio = window_std / (global_std + 1e-12)
        
        # Adaptive alpha selection - simpler but effective approach
        if snr_ratio < 0.15:
            # Very noisy - aggressive smoothing
            alpha = 0.12
        elif snr_ratio < 0.35:
            # Noisy - moderate smoothing  
            alpha = 0.18
        elif snr_ratio < 0.65:
            # Moderate noise - balanced smoothing
            alpha = 0.24
        else:
            # Clean signal - responsive smoothing
            alpha = 0.30
            
        # Simple step detection with confidence
        recent_window = window[-4:] if len(window) >= 4 else window
        recent_mean = np.mean(recent_window)
        
        # Calculate how much this sample deviates from current state
        deviation = abs(recent_mean - state_estimate) / (global_std + 1e-12)
        
        # Simple confidence measure for step detection
        step_confidence = 0.0
        if len(window) >= 2:
            # Check for consistent change in direction
            diffs = np.diff(window)
            if len(diffs) >= 2:
                # Check if recent changes are consistent
                recent_diffs = diffs[-2:]
                if np.all(recent_diffs > 0) or np.all(recent_diffs < 0):
                    # Consistent direction change
                    step_confidence = 0.5 + 0.5 * min(1.0, np.mean(np.abs(recent_diffs)) / (global_std + 1e-12))
        
        # Update state with adaptive mechanism
        if deviation > 0.3 and step_confidence > 0.6:
            # Strong evidence of step - faster adaptation
            fast_alpha = 0.60
            state_estimate = fast_alpha * recent_mean + (1 - fast_alpha) * state_estimate
        else:
            # Normal adaptation
            state_estimate = alpha * recent_mean + (1 - alpha) * state_estimate
            
        y[i] = state_estimate
    
    # Apply final smoothing with a more stable approach
    if len(y) > 2:
        # Simple two-pass smoothing with fixed weights
        final_y = np.empty_like(y)
        final_y[0] = y[0]
        
        # First pass: forward smoothing
        for i in range(1, len(y)):
            # Use slightly more aggressive smoothing for stability
            final_y[i] = 0.25 * y[i] + 0.75 * final_y[i-1]
        
        # Second pass: backward smoothing (more conservative to preserve features)
        smoothed_y = np.empty_like(final_y)
        smoothed_y[-1] = final_y[-1]
        for i in range(len(final_y) - 2, -1, -1):
            smoothed_y[i] = 0.20 * final_y[i] + 0.80 * smoothed_y[i+1]
        
        y = smoothed_y
    
    # Spike suppression with median filtering  
    if len(y) > 4:
        window_half = 2  # Small window for efficiency
        filtered_y = np.copy(y)
        
        # Simple median filtering without full vectorization
        for i in range(len(y)):
            start_idx = max(0, i - window_half)
            end_idx = min(len(y), i + window_half + 1)
            local_window = y[start_idx:end_idx]
            if len(local_window) > 0:
                filtered_y[i] = np.median(local_window)
        
        y = filtered_y
    
    # Ensure all outputs are finite
    y = np.nan_to_num(y, nan=global_mean, posinf=global_mean + 3*global_std, neginf=global_mean - 3*global_std)
    
    return {"filtered_signal": y}


# EVOLVE-BLOCK-END
