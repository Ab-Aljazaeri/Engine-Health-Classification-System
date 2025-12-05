import subprocess
from pathlib import Path

def convert_to_wav(input_file, output_folder=None):
    """
    Convert an audio file to WAV format using ffmpeg.
    
    Args:
        input_file: Path to the input audio file
        output_folder: Optional output folder path. If None, saves in same directory as input.
    
    Returns:
        Path to the converted WAV file
    """
    input_path = Path(input_file)
    
    # Determine output path
    if output_folder:
        output_dir = Path(output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{input_path.stem}.wav"
    else:
        output_path = input_path.with_suffix('.wav')
    
    # Convert using ffmpeg
    command = [
        'ffmpeg',
        '-i', str(input_file),
        '-acodec', 'pcm_s16le',  # Standard WAV codec
        '-ar', '44100',          # Sample rate 44.1kHz
        '-ac', '2',              # Stereo
        '-y',                    # Overwrite output file if exists
        str(output_path)
    ]
    
    result = subprocess.run(command, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✓ Converted: {input_path.name} -> {output_path.name}")
        return str(output_path)
    else:
        raise Exception(f"FFmpeg error: {result.stderr}")

def batch_convert_to_wav(input_folder, output_folder=None, extensions=None):
    """
    Convert all audio files in a folder to WAV format.
    
    Args:
        input_folder: Path to folder containing audio files
        output_folder: Optional output folder path
        extensions: List of file extensions to convert (e.g., ['.mp3', '.m4a'])
                   If None, converts common audio formats
    """
    if extensions is None:
        extensions = ['.mp3', '.m4a', '.flac', '.ogg', '.aac', '.wma', '.opus', '.wav']
    
    input_path = Path(input_folder)
    converted = []
    failed = []
    
    # Get all matching files
    audio_files = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]
    
    if not audio_files:
        print(f"No audio files found in {input_folder}")
        return []
    
    print(f"Found {len(audio_files)} audio file(s) to convert...\n")
    
    for i, file in enumerate(audio_files, 1):
        try:
            print(f"[{i}/{len(audio_files)}] ", end="")
            output = convert_to_wav(file, output_folder)
            converted.append(output)
        except Exception as e:
            print(f"✗ Error converting {file.name}: {e}")
            failed.append(str(file))
    
    print(f"\n{'='*60}")
    print(f"✓ Successfully converted {len(converted)} file(s)")
    if failed:
        print(f"✗ Failed to convert {len(failed)} file(s):")
        for f in failed:
            print(f"  - {Path(f).name}")
    
    return converted

# Example usage:
if __name__ == "__main__":
    # Your specific conversion
    source_folder = r"D:\aljaz\Documents\VROOM\m4a_files"
    destination_folder = r"D:\aljaz\Documents\VROOM\healthy_wav_files"
    
    print("Starting audio conversion...")
    print(f"Source: {source_folder}")
    print(f"Destination: {destination_folder}\n")
    
    batch_convert_to_wav(source_folder, output_folder=destination_folder)