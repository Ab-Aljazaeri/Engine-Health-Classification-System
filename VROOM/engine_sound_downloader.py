import requests
from pathlib import Path
import time

class AudioDownloader:
    """
    Downloads audio files from URLs and organizes them.
    """
    
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def download_file(self, url, filename):
        """Download a file from a URL."""
        try:
            print(f"Downloading: {filename}...", end=" ")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            filepath = self.output_dir / filename
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            print(f"✓ Saved to {filepath}")
            return True
            
        except Exception as e:
            print(f"✗ Error: {e}")
            return False
    
    def download_from_list(self, url_list, delay=1):
        """Download multiple files from a list of URLs."""
        successful = 0
        failed = 0
        
        for i, (url, filename) in enumerate(url_list, 1):
            print(f"[{i}/{len(url_list)}] ", end="")
            
            if self.download_file(url, filename):
                successful += 1
            else:
                failed += 1
            
            # Be polite - add delay between downloads
            if i < len(url_list):
                time.sleep(delay)
        
        print(f"\n{'='*60}")
        print(f"Download complete!")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")


# Example usage with free sound sources
if __name__ == "__main__":
    
    # ============================================================
    # OPTION 1: Internet Archive - Car Engine Sounds Collection
    # ============================================================
    # Visit: https://archive.org/details/car-engines
    # These are free to download and use
    
    internet_archive_urls = [
        # Example URLs from Internet Archive (you'll need to browse and get actual URLs)
        # ("https://archive.org/download/car-engines/engine1.mp3", "archive_engine1.mp3"),
        # ("https://archive.org/download/car-engines/engine2.mp3", "archive_engine2.mp3"),
    ]
    
    # ============================================================
    # OPTION 2: Freesound.org (requires API key - free registration)
    # ============================================================
    # Visit: https://freesound.org/
    # Register for free API key at: https://freesound.org/apiv2/apply/
    # Search for: "car engine", "engine idle", "engine rev", "engine problem"
    
    # ============================================================
    # OPTION 3: Manual download instructions
    # ============================================================
    print("="*60)
    print("ENGINE SOUND DATASET SOURCES")
    print("="*60)
    print()
    print("1. Internet Archive - Car Engine Sounds")
    print("   URL: https://archive.org/details/car-engines")
    print("   - Free download, no registration required")
    print("   - Contains various car engine recordings")
    print()
    print("2. Pixabay Sound Effects")
    print("   URL: https://pixabay.com/sound-effects/search/car-engine/")
    print("   - Free download, no attribution required")
    print("   - High-quality MP3 files")
    print()
    print("3. SoundBible")
    print("   URL: https://soundbible.com/tags-engine.html")
    print("   - Free engine sounds in WAV and MP3")
    print("   - Easy direct download")
    print()
    print("4. Mixkit")
    print("   URL: https://mixkit.co/free-sound-effects/engine/")
    print("   - Free for commercial use")
    print("   - Professional quality")
    print()
    print("5. Freesound.org (Best option for variety)")
    print("   URL: https://freesound.org/")
    print("   - Requires free account")
    print("   - Search terms to try:")
    print("     * 'car engine idle'")
    print("     * 'engine start'")
    print("     * 'engine rev'")
    print("     * 'engine problem'")
    print("     * 'engine knock'")
    print("     * 'engine misfire'")
    print()
    print("="*60)
    print("RECOMMENDED WORKFLOW:")
    print("="*60)
    print()
    print("1. Visit Freesound.org and create free account")
    print("2. Search for engine sounds with terms above")
    print("3. Download diverse samples (healthy and problematic)")
    print("4. Organize into folders:")
    print("   - D:\\aljaz\\Documents\\VROOM\\healthy_raw\\")
    print("   - D:\\aljaz\\Documents\\VROOM\\faulty_raw\\")
    print("5. Convert to WAV using the converter script")
    print("6. Process with the preprocessor script")
    print("7. Train the improved model")
    print()
    print("="*60)
    print()
    
    # If you have specific URLs to download, use this:
    # downloader = AudioDownloader(r"D:\aljaz\Documents\VROOM\downloaded_sounds")
    # downloader.download_from_list(internet_archive_urls)