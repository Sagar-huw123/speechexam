import numpy as np
import soundfile as sf
import librosa


# Create a simple test audio (speech-like)
def create_test_audio(filename="recording_1.wav", duration=8.0, sr=22050):
    # Create time array
    t = np.linspace(0, duration, int(sr * duration))

    # Create a base frequency (speech-like)
    f0 = 220  # Fundamental frequency

    # Create harmonics
    signal = np.zeros_like(t)
    for harmonic in range(1, 6):
        amplitude = 1.0 / harmonic
        signal += amplitude * np.sin(2 * np.pi * harmonic * f0 * t)

    # Add some amplitude variation (like speech)
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 0.5 * t))
    signal *= envelope

    # Add some noise (background)
    noise = 0.01 * np.random.randn(len(signal))
    signal += noise

    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.8

    # Save the audio file
    sf.write(filename, signal, sr)
    print(f"Created test audio file: {filename}")
    print(f"Duration: {duration} seconds, Sample rate: {sr} Hz")

    return filename


if __name__ == "__main__":
    create_test_audio()