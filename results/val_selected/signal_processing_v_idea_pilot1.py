# EVOLVE-BLOCK-START
"""
Wavelet-based adaptive denoising for non-stationary time series.
This method uses discrete wavelet transform to decompose signals into multi-scale 
components, applies adaptive thresholding to suppress noise while preserving 
important features like edges and step changes, then reconstructs the signal.
"""

import numpy as np
from scipy import signal


def wavelet_denoise_signal(x, window_size=20):
    """
    Apply wavelet-based denoising with adaptive thresholding.
    
    This approach decomposes the signal into wavelet coefficients, estimates 
    noise level locally, and applies thresholding to remove noise while 
    preserving important signal features such as edges and step changes.
    
    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Size of the sliding window (default 20)
        
    Returns:
        y: Filtered output signal with same length as input minus window_size + 1
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")
    
    # Use Daubechies wavelet (db4) which works well for general signal processing
    try:
        import pywt
        wavelet = 'db4'
    except ImportError:
        # Fallback to Haar wavelet if pywt not available
        wavelet = 'haar'
    
    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)
    
    # Process each window with wavelet denoising
    for i in range(output_length):
        window = x[i:i + window_size]
        
        try:
            # Perform discrete wavelet decomposition
            if wavelet == 'haar':
                # Simple approach using Haar wavelet for compatibility
                coeffs = pywt.wavedec(window, wavelet, level=min(3, len(window)//2))
            else:
                coeffs = pywt.wavedec(window, wavelet, level=min(3, len(window)//2))
            
            # Estimate noise standard deviation from the finest scale coefficients
            if len(coeffs) > 0:
                # Use the last level coefficients (highest frequency) for noise estimation
                noise_est = np.std(coeffs[-1])
                
                # Apply universal threshold for soft thresholding
                threshold = noise_est * np.sqrt(2 * np.log(len(window)))
                
                # Soft threshold the coefficients
                processed_coeffs = [pywt.threshold(c, threshold, mode='soft') 
                                  for c in coeffs]
                
                # Reconstruct the signal
                if wavelet == 'haar':
                    reconstructed = pywt.waverec(processed_coeffs, wavelet)
                else:
                    reconstructed = pywt.waverec(processed_coeffs, wavelet)
                
                # Return the center portion of reconstruction (same length as window)
                if len(reconstructed) >= len(window):
                    y[i] = reconstructed[len(reconstructed)//2]
                else:
                    y[i] = np.mean(window)  # Fallback for edge cases
            else:
                # Fallback to simple median for very short segments
                y[i] = np.median(window)
                
        except Exception:
            # If wavelet processing fails, fall back to median filtering
            y[i] = np.median(window)
    
    # Apply additional smoothing to reduce remaining artifacts
    if len(y) > 5:
        try:
            # Apply a simple Savitzky-Golay filter to smooth the output
            from scipy.signal import savgol_filter
            y = savgol_filter(y, min(5, len(y) - 1 if len(y) > 1 else 3), 1)
        except ImportError:
            # Fallback to simple moving average if scipy unavailable
            if len(y) > 3:
                y = np.convolve(y, np.ones(3)/3, mode='same')
    
    return y


def process_signal(input_signal, window_size=20):
    """
    Main signal processing function that applies wavelet denoising.
    
    Args:
        input_signal: Input time series data
        window_size: Window size for processing (default 20)

    Returns:
        Filtered signal
    """
    return wavelet_denoise_signal(input_signal, window_size)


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
