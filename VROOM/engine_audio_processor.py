import numpy as np
import subprocess
from pathlib import Path
import json
import wave
from scipy import signal
from scipy.fft import fft, fftfreq
import struct

class EngineAudioProcessor:
    """
    Preprocesses and extracts features from engine audio files.
    Compatible with Python 3.14+ using only scipy and numpy.
    """
    
    def __init__(self, target_sr=16000, segment_length=3):
        """
        Args:
            target_sr: Target sample rate in Hz (16000 recommended for ML)
            segment_length: Length of audio segments in seconds
        """
        self.target_sr = target_sr
        self.segment_length = segment_length
        
    def load_audio(self, filepath):
        """Load WAV file and return audio data and sample rate."""
        try:
            # Try opening with wave module
            with wave.open(str(filepath), 'rb') as wf:
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                
                # Read all frames
                frames = wf.readframes(n_frames)
                
                # Convert to numpy array based on sample width
                if sample_width == 1:  # 8-bit
                    audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
                    audio = (audio - 128) / 128.0  # Convert to [-1, 1]
                elif sample_width == 2:  # 16-bit
                    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                    audio = audio / 32768.0  # Convert to [-1, 1]
                elif sample_width == 3:  # 24-bit
                    audio = np.frombuffer(frames, dtype=np.uint8)
                    audio = audio.reshape(-1, 3)
                    # Convert 24-bit to 32-bit
                    audio = np.pad(audio, ((0, 0), (0, 1)), mode='constant')
                    audio = audio.flatten().view(np.int32).astype(np.float32)
                    audio = audio / 2147483648.0  # Convert to [-1, 1]
                elif sample_width == 4:  # 32-bit int or float
                    # Try as float first
                    try:
                        audio = np.frombuffer(frames, dtype=np.float32)
                        # Already in [-1, 1] range typically
                    except:
                        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32)
                        audio = audio / 2147483648.0  # Convert to [-1, 1]
                else:
                    raise ValueError(f"Unsupported sample width: {sample_width}")
                
                # Convert to mono if stereo
                if n_channels == 2:
                    audio = audio.reshape(-1, 2).mean(axis=1)
                elif n_channels > 2:
                    audio = audio.reshape(-1, n_channels).mean(axis=1)
                
                return audio, framerate
                
        except Exception as e:
            # If wave module fails, try using scipy
            from scipy.io import wavfile
            framerate, audio = wavfile.read(filepath)
            
            # Convert to float32 and normalize
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483648.0
            elif audio.dtype == np.float32 or audio.dtype == np.float64:
                audio = audio.astype(np.float32)
                # Normalize if not already in [-1, 1]
                if np.max(np.abs(audio)) > 1.0:
                    audio = audio / np.max(np.abs(audio))
            elif audio.dtype == np.uint8:
                audio = (audio.astype(np.float32) - 128) / 128.0
            
            # Convert to mono if stereo
            if len(audio.shape) == 2:
                audio = audio.mean(axis=1)
            
            return audio, framerate
    
    def resample(self, audio, orig_sr):
        """Resample audio to target sample rate."""
        if orig_sr == self.target_sr:
            return audio
        
        # Calculate resampling ratio
        num_samples = int(len(audio) * self.target_sr / orig_sr)
        return signal.resample(audio, num_samples)
    
    def normalize(self, audio):
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def apply_bandpass_filter(self, audio, lowcut=50, highcut=8000):
        """Apply bandpass filter to remove noise outside engine frequency range."""
        nyquist = self.target_sr / 2
        
        # Ensure cutoff frequencies are valid (must be less than Nyquist frequency)
        if highcut >= nyquist:
            highcut = nyquist * 0.95  # Set to 95% of Nyquist frequency
        
        if lowcut >= highcut:
            lowcut = highcut * 0.1  # Set lowcut to 10% of highcut
        
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # Ensure normalized frequencies are in valid range (0, 1)
        low = max(0.001, min(low, 0.999))
        high = max(0.001, min(high, 0.999))
        
        if low >= high:
            print("Warning: Invalid filter range, skipping bandpass filter")
            return audio
        
        try:
            # Design Butterworth bandpass filter
            sos = signal.butter(4, [low, high], btype='band', output='sos')
            filtered = signal.sosfilt(sos, audio)
            return filtered
        except Exception as e:
            print(f"Warning: Could not apply bandpass filter ({e}), returning original audio")
            return audio
    
    def segment_audio(self, audio):
        """Split audio into fixed-length segments."""
        segment_samples = int(self.segment_length * self.target_sr)
        segments = []
        
        for i in range(0, len(audio) - segment_samples + 1, segment_samples):
            segment = audio[i:i + segment_samples]
            segments.append(segment)
        
        return segments
    
    def extract_spectral_features(self, audio):
        """Extract frequency-domain features."""
        # Compute FFT
        n = len(audio)
        yf = fft(audio)
        xf = fftfreq(n, 1 / self.target_sr)
        
        # Take positive frequencies only
        pos_mask = xf >= 0
        xf = xf[pos_mask]
        yf = np.abs(yf[pos_mask])
        
        # Spectral centroid (weighted mean of frequencies)
        spectral_centroid = np.sum(xf * yf) / np.sum(yf) if np.sum(yf) > 0 else 0
        
        # Spectral rolloff (frequency below which 85% of energy is contained)
        cumsum = np.cumsum(yf)
        rolloff_threshold = 0.85 * cumsum[-1]
        rolloff_idx = np.where(cumsum >= rolloff_threshold)[0]
        spectral_rolloff = xf[rolloff_idx[0]] if len(rolloff_idx) > 0 else 0
        
        # Spectral bandwidth
        spectral_bandwidth = np.sqrt(np.sum(((xf - spectral_centroid) ** 2) * yf) / np.sum(yf))
        
        return {
            'spectral_centroid': float(spectral_centroid),
            'spectral_rolloff': float(spectral_rolloff),
            'spectral_bandwidth': float(spectral_bandwidth)
        }
    
    def extract_temporal_features(self, audio):
        """Extract time-domain features."""
        # Zero crossing rate
        zero_crossings = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))
        
        # RMS energy
        rms = np.sqrt(np.mean(audio ** 2))
        
        # Peak amplitude
        peak_amplitude = np.max(np.abs(audio))
        
        return {
            'zero_crossing_rate': float(zero_crossings),
            'rms_energy': float(rms),
            'peak_amplitude': float(peak_amplitude)
        }
    
    def extract_features(self, audio):
        """Extract all features from audio segment."""
        features = {}
        features.update(self.extract_spectral_features(audio))
        features.update(self.extract_temporal_features(audio))
        
        # Statistical features
        features['mean'] = float(np.mean(audio))
        features['std'] = float(np.std(audio))
        features['skewness'] = float(self._skewness(audio))
        features['kurtosis'] = float(self._kurtosis(audio))
        
        return features
    
    def _skewness(self, data):
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _kurtosis(self, data):
        """Calculate kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def process_file(self, filepath, label=None):
        """Process a single audio file and extract features."""
        print(f"Processing: {Path(filepath).name}")
        
        # Load audio
        audio, sr = self.load_audio(filepath)
        
        # Resample
        audio = self.resample(audio, sr)
        
        # Apply bandpass filter
        audio = self.apply_bandpass_filter(audio)
        
        # Normalize
        audio = self.normalize(audio)
        
        # Segment audio
        segments = self.segment_audio(audio)
        
        # Extract features from each segment
        features_list = []
        for i, segment in enumerate(segments):
            features = self.extract_features(segment)
            features['filename'] = Path(filepath).name
            features['segment_id'] = i
            if label:
                features['label'] = label
            features_list.append(features)
        
        return features_list
    
    def process_directory(self, input_dir, output_file, label=None):
        """Process all WAV files in a directory."""
        input_path = Path(input_dir)
        all_features = []
        
        wav_files = list(input_path.glob('*.wav'))
        
        if not wav_files:
            print(f"No WAV files found in {input_dir}")
            return
        
        print(f"Found {len(wav_files)} WAV files\n")
        
        for i, filepath in enumerate(wav_files, 1):
            print(f"[{i}/{len(wav_files)}] ", end="")
            try:
                features = self.process_file(filepath, label)
                all_features.extend(features)
            except Exception as e:
                print(f"Error: {e}")
        
        # Save features to JSON
        with open(output_file, 'w') as f:
            json.dump(all_features, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Extracted features from {len(all_features)} segments")
        print(f"Saved to: {output_file}")

# Example usage
if __name__ == "__main__":
    processor = EngineAudioProcessor(target_sr=16000, segment_length=3)
    
    # Process healthy engine sounds
    processor.process_directory(
        input_dir=r"D:\aljaz\Documents\VROOM\healthy_wav_files",
        output_file=r"D:\aljaz\Documents\VROOM\features_healthy.json",
        label="healthy"
    )
    
    processor.process_directory(
        input_dir=r"D:\aljaz\Documents\VROOM\faulty_wav_files",
        output_file=r"D:\aljaz\Documents\VROOM\features_faulty.json",
        label="faulty"
    )