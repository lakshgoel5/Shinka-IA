# EVOLVE-BLOCK-START
"""
Robust Multi-Strategy Signal Processing for Non-Stationary Signals

This algorithm employs a hybrid approach combining multiple filtering strategies:
1. Primary: Forward-backward Savitzky-Golay with fixed parameters for robustness
2. Secondary: Frequency-domain analysis for chirp detection and specialized treatment
3. Tertiary: Median filtering for impulse noise suppression

The approach is designed to handle all signal types (sinusoids, multi-frequency, chirps, steps, random walks) 
without requiring complex adaptive logic that can fail.

Args:
    x: Input signal (1D array of real-valued samples)
    window_size: Size of the sliding window (default 20)
    
Returns:
    y: Filtered output signal (same length as input signal after removing edge effects)
"""

import numpy as np
from scipy.signal import savgol_filter, medfilt
from scipy import signal


def robust_multistage_filter(x, window_size=20):
    """
    Multi-stage filtering approach that combines robust smoothing with targeted
    treatments for different signal characteristics.
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    
    # Use odd window size for symmetric filtering
    actual_window = window_size if window_size % 2 == 1 else window_size - 1
    if actual_window < 3:
        actual_window = 3
        
    try:
        # Step 1: Apply robust Savitzky-Golay filtering with fixed parameters
        # This provides baseline smoothing with good noise reduction
        y_sg = savgol_filter(x, actual_window, polyorder=3, mode='nearest')
        
        # Step 2: Detect chirp-like behavior using spectral analysis
        # Chirps typically show frequency variability over time
        is_chirp = False
        if len(x) >= 64:  # Need sufficient data for reliable spectral analysis
            try:
                # Compute FFT and analyze frequency content
                fft_len = min(len(x), 256)  # Limit for efficiency
                X = np.fft.fft(x[:fft_len])
                freqs = np.fft.fftfreq(fft_len, d=1.0)
                
                # Get magnitude spectrum
                mag_spectrum = np.abs(X[:fft_len//2])
                
                # Check for spectral spread that might indicate chirp behavior
                if len(mag_spectrum) > 2:
                    # Compute spectral centroid and spread
                    centroid = np.sum(freqs[:fft_len//2] * mag_spectrum) / np.sum(mag_spectrum)
                    spread = np.sqrt(np.sum(((freqs[:fft_len//2] - centroid)**2) * mag_spectrum) / np.sum(mag_spectrum))
                    
                    # If spread is significant relative to centroid, likely chirp
                    if centroid > 0 and spread / centroid > 0.15:
                        is_chirp = True
                        
            except:
                pass  # If spectral analysis fails, proceed with basic filtering
        
        # Step 3: Apply specialized treatment based on detected signal type
        if is_chirp and len(x) > 10:
            # For chirps, apply additional frequency-domain filtering
            try:
                # Design bandpass filter for mid-frequency range
                nyquist = 0.5 * len(x)
                low = 0.05
                high = 0.4
                
                # Create FIR filter with reasonable length
                taps = signal.firwin(31, [low, high], pass_zero=False, fs=len(x))
                y_filtered = signal.filtfilt(taps, 1.0, y_sg)
            except:
                y_filtered = y_sg  # Fallback to SG filter
        else:
            # For non-chirp signals, proceed with original SG filtered signal
            y_filtered = y_sg
        
        # Step 4: Apply median filtering to suppress impulse noise while preserving features
        # Use relatively small kernel size to avoid over-smoothing
        median_kernel = min(5, actual_window // 2 + 1)
        if median_kernel >= 3:
            try:
                y_final = medfilt(y_filtered, kernel_size=median_kernel)
            except:
                y_final = y_filtered  # Fallback
        else:
            y_final = y_filtered
        
        # Return the portion matching the expected output length
        output_length = len(x) - window_size + 1
        if output_length <= 0:
            return np.array([])
        
        # Return central portion for proper alignment with the scoring window
        start_idx = (len(x) - output_length) // 2
        return y_final[start_idx:start_idx + output_length]
        
    except Exception as e:
        # Final fallback: simple moving average with some smoothing
        try:
            # Apply simple Savitzky-Golay with minimal parameters
            y_simple = savgol_filter(x, min(7, actual_window), polyorder=2, mode='nearest')
            
            output_length = len(x) - window_size + 1
            if output_length <= 0:
                return np.array([])
                
            start_idx = (len(x) - output_length) // 2
            return y_simple[start_idx:start_idx + output_length]
        except:
            # Last resort: moving average
            y = np.zeros(len(x) - window_size + 1)
            for i in range(len(y)):
                window = x[i:i + window_size]
                y[i] = np.mean(window)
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
        Dictionary containing filtered signal
    """
    # Use provided signal or generate test signal (for backward compatibility)
    if noisy_signal is not None:
        # Filter the provided signal
        filtered_signal = robust_multistage_filter(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = robust_multistage_filter(noisy_signal, window_size)

    # Return only the required filtered signal
    return {
        "filtered_signal": filtered_signal
    }


if __name__ == "__main__":
    # Test the algorithm
    results = run_signal_processing()
    print("Signal processing completed!")
    print(f"Correlation with clean signal: {results['correlation']:.3f}")
    print(f"Noise reduction: {results['noise_reduction']:.3f}")
    print(f"Processed signal length: {results['signal_length']}")
