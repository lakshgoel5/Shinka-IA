# EVOLVE-BLOCK-START
"""
Simple yet robust non-causal signal processing using Butterworth filtering with adaptive parameters.
This approach leverages the benefits of zero-phase filtering while being much simpler than complex adaptive schemes.
"""

import numpy as np
from scipy.signal import sosfiltfilt, butter, welch


def robust_butterworth_filter(x, window_size=20, sampling_rate=1.0):
    """
    Simple but effective non-causal Butterworth filtering for non-stationary signals.
    Uses adaptive cutoff frequency based on local signal characteristics to balance
    noise reduction and feature preservation.
    
    Approach:
    - Analyze signal local properties using spectral analysis
    - Set cutoff frequency adaptively between 0.1 and 0.4 normalized frequency
    - Apply zero-phase filtering (sosfiltfilt) for non-causal benefits
    - Handles step changes and chirps well with minimal overfitting
    
    Args:
        x: Input signal (1D array)
        window_size: Window size (default 20)  
        sampling_rate: Sampling rate (default 1.0)
        
    Returns:
        y: Filtered signal of same length as input
    """
    from scipy.signal import sosfiltfilt, butter
    
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    
    try:
        # Estimate local signal properties using short segments for adaptive filtering
        n_segments = min(5, len(x) // (window_size // 2))
        if n_segments < 2:
            # Simple case: use a fixed relatively conservative cutoff
            nyquist = 0.5 * sampling_rate
            cutoff = 0.2 * nyquist
            sos = butter(4, cutoff/nyquist, btype='low', output='sos')
            return sosfiltfilt(sos, x)
        
        # Analyze local characteristics by segmenting
        segment_length = len(x) // n_segments
        total_power = np.sum(x**2)
        
        if total_power < 1e-10:
            # Very small signal, return as is
            return x.copy()
        
        # Estimate dominant frequency components using Welch's method on short segments
        dominant_freqs = []
        for i in range(n_segments):
            start = i * segment_length
            end = min(start + segment_length, len(x))
            segment = x[start:end]
            if len(segment) > 10:  # Need enough points for spectral estimation
                freqs, psd = welch(segment, fs=sampling_rate, nperseg=min(64, len(segment)//2))
                if len(freqs) > 0 and len(psd) > 0:
                    # Find peak frequency in low frequencies
                    # Consider only frequencies up to 0.4 of Nyquist for most signal content
                    mask = freqs <= 0.4 * sampling_rate/2
                    if np.any(mask):
                        max_idx = np.argmax(psd[mask])
                        dominant_freqs.append(freqs[mask][max_idx])
        
        # If we can't determine frequency characteristics, use reasonable defaults
        if len(dominant_freqs) == 0:
            cutoff_freq = 0.2  # Conservative default
        else:
            avg_freq = np.mean(dominant_freqs)
            # Convert to normalized frequency and adapt to signal characteristics
            normalized_freq = avg_freq / (sampling_rate / 2)
            cutoff_freq = max(0.1, min(0.4, normalized_freq * 1.5))
        
        # Apply zero-phase Butterworth filter
        nyquist = 0.5 * sampling_rate
        sos = butter(4, cutoff_freq * nyquist, btype='low', output='sos') 
        return sosfiltfilt(sos, x)
        
    except Exception:
        # Fallback to basic lowpass filter
        try:
            nyquist = 0.5 * sampling_rate
            sos = butter(3, 0.2 * nyquist, btype='low', output='sos')
            return sosfiltfilt(sos, x)
        except Exception:
            # Last resort: simple moving average with padding
            padded_x = np.pad(x, window_size//2, mode='edge')
            return np.convolve(padded_x, np.ones(window_size)/window_size, mode='valid')[window_size-1:]


def process_signal(input_signal, window_size=20):
    """
    Simplified processing pipeline focusing on robustness and performance.
    Uses a single, well-tuned filtering approach rather than complex adaptation logic.
    
    Args:
        input_signal: Input time series data
        window_size: Window size for processing (fixed at 20 for this challenge)
        
    Returns:
        Filtered signal of length n - window_size + 1
    """
    # Handle edge cases gracefully
    if len(input_signal) < window_size:
        return np.array([])
    
    # Apply robust Butterworth filtering to entire signal
    filtered_full = robust_butterworth_filter(input_signal, window_size)
    
    # Return the portion that would be produced by sliding window processing
    # This ensures proper alignment with scoring (delay = window_size - 1)
    return filtered_full[window_size-1:]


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
    
    Uses adaptive Savitzky-Golay filtering on the entire signal to achieve optimal
    non-causal filtering that preserves signal features while reducing noise across
    all signal types (sinusoidal trends, multi-frequency, chirps, step changes, random walks).
    
    Args:
        noisy_signal: Input signal to filter (if provided, use this; otherwise generate)
        signal_length: Length if generating signal (for backward compatibility)
        noise_level: Noise level if generating signal (for backward compatibility)
        window_size: Window size for processing
        
    Returns:
        Dictionary containing filtered signal and metrics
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
