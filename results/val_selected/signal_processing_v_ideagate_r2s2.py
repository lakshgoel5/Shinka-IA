# EVOLVE-BLOCK-START
"""
Adaptive Median Filtering with Spectral Adaptive Windowing

Implements adaptive median filtering that adjusts window size based on local spectral content.
For each window:
1. Computes local spectral energy using FFT to distinguish oscillatory vs trend components  
2. Adjusts window size: larger for low-energy (trend-dominated) regions, smaller for high-energy (oscillatory) regions
3. Applies median filtering within adaptive windows to preserve edges and reject outliers
4. Naturally handles all signal types without complex degree selection

This approach:
- Sinusoids: Get smoothed by larger windows
- Steps: Preserved by localized filtering  
- Chirps: Adapt to changing frequencies via adaptive windowing
- Random walks: Benefit from trend-aware smoothing
- Avoids overfitting and lag typical of polynomial methods
"""

import numpy as np


def adaptive_median_filter(x, window_size=20):
    """
    Adaptive median filtering with spectral energy-based window sizing.
    
    Analyzes local spectral content to determine optimal window size for each position,
    then applies median filtering within that window to preserve edges while reducing noise.
    
    Args:
        x: Input signal (1D array of real-valued samples)
        window_size: Base window size for processing (default 20)
        
    Returns:
        y: Filtered output signal (length = len(x) - window_size + 1)
    """
    if len(x) < window_size:
        raise ValueError(f"Input signal length ({len(x)}) must be >= window_size ({window_size})")

    output_length = len(x) - window_size + 1
    y = np.zeros(output_length)
    
    # For each window position
    for i in range(output_length):
        # Extract current window
        window = x[i : i + window_size]
        
        # Compute spectral energy (variance of FFT)
        fft_vals = np.fft.fft(window)
        # Use magnitude squared for power spectrum
        power_spectrum = np.abs(fft_vals)**2
        # Spectral energy is the sum of powers (excluding DC)
        spectral_energy = np.sum(power_spectrum[1:])  # Exclude DC component
        
        # Adaptive window sizing based on spectral energy
        # Lower energy = more trend-like = larger window needed
        # Higher energy = more oscillatory = smaller window needed
        # Scale from base window to 3x base window
        window_ratio = 1.0 + 2.0 * (spectral_energy / (np.var(window) * len(window)))
        adaptive_window_size = max(3, min(int(window_size * window_ratio), window_size * 3))
        adaptive_window_size = adaptive_window_size // 2 * 2 + 1  # Ensure odd number
        
        # Apply median filter with adaptive window
        # Extend the window for proper median calculation
        extend_size = (adaptive_window_size - 1) // 2
        extended_window_start = max(0, i - extend_size)
        extended_window_end = min(len(x), i + window_size + extend_size)
        extended_signal = x[extended_window_start:extended_window_end]
        
        # Compute median at the center position
        center_pos = i - extended_window_start
        median_val = np.median(extended_signal[center_pos:center_pos + adaptive_window_size])
        
        y[i] = median_val
    
    return y


def spectral_adaptive_filter(x, window_size=20):
    """
    Apply spectral adaptive median filtering.
    
    Implements the core filtering algorithm that dynamically adjusts smoothing based on 
    local spectral content. Low-energy regions get larger windows for better trend smoothing,
    while high-energy regions use smaller windows to preserve oscillations and edges.
    
    Args:
        x: Input signal (1D array)
        window_size: Base window size for processing (default 20)
        
    Returns:
        Filtered signal of length len(x) - window_size + 1
    """
    if len(x) < window_size:
        return x.copy()[:1]
        
    # Apply spectral adaptive median filtering
    filtered = adaptive_median_filter(x, window_size)
    
    return filtered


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
    Run the spectral adaptive median filtering signal processing algorithm.
    
    Applies adaptive median filtering with spectral energy-based window sizing to 
    effectively handle non-stationary time series with various characteristics 
    including sinusoids, chirps, steps, and random walks.
    
    Args:
        noisy_signal: Input signal to filter (if provided, use this; otherwise generate)
        signal_length: Length if generating signal (for backward compatibility)
        noise_level: Noise level if generating signal (for backward compatibility)
        window_size: Window size for processing (default 20)
        
    Returns:
        Dictionary containing filtered signal and metadata
    """
    # Use provided signal or generate test signal (for backward compatibility)
    if noisy_signal is not None:
        # Filter the provided signal using spectral adaptive filtering
        filtered_signal = spectral_adaptive_filter(noisy_signal, window_size)
        clean_signal = None  # Not available when using provided signal
    else:
        # Generate test signal (for __main__ and backward compatibility)
        noisy_signal, clean_signal = generate_test_signal(signal_length, noise_level)
        filtered_signal = spectral_adaptive_filter(noisy_signal, window_size)

    # When using provided signal (no clean_signal available), just return filtered signal
    return {
        "filtered_signal": filtered_signal,
        "clean_signal": None,
        "noisy_signal": None,
        "correlation": 0,
        "noise_reduction": 0,
        "signal_length": len(filtered_signal),
    }


if __name__ == "__main__":
    # Test the algorithm
    results = run_signal_processing()
    print("Signal processing completed!")
    print(f"Correlation with clean signal: {results['correlation']:.3f}")
    print(f"Noise reduction: {results['noise_reduction']:.3f}")
    print(f"Processed signal length: {results['signal_length']}")
