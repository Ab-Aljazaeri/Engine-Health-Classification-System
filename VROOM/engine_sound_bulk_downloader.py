"""
Freesound Engine Audio Bulk Downloader

This script downloads engine sounds from Freesound.org for machine learning.
You need a FREE API key from: https://freesound.org/apiv2/apply/

Install dependencies:
pip install freesound-api requests
"""

import freesound
from pathlib import Path
import time
import os

class FreesoundEngineDownloader:
    """
    Download engine sounds from Freesound for ML training.
    """
    
    def __init__(self, api_key, output_base_dir):
        """
        Args:
            api_key: Your Freesound API key from https://freesound.org/apiv2/apply/
            output_base_dir: Base directory for downloads
        """
        self.client = freesound.FreesoundClient()
        self.client.set_token(api_key, "token")
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
    def search_and_download(self, query, output_subdir, max_results=50, 
                           duration_range="0 TO 30", license_filter=None):
        """
        Search for sounds and download preview files.
        
        Args:
            query: Search query (e.g., "car engine idle")
            output_subdir: Subdirectory name (e.g., "healthy" or "faulty")
            max_results: Maximum number of sounds to download
            duration_range: Duration filter in seconds (e.g., "0 TO 30")
            license_filter: Optional license filter (e.g., "Creative Commons 0")
        """
        output_dir = self.output_base_dir / output_subdir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Build filter string
        filter_str = f"duration:[{duration_range}]"
        if license_filter:
            filter_str += f' license:"{license_filter}"'
        
        print(f"\n{'='*60}")
        print(f"Searching Freesound for: '{query}'")
        print(f"Filter: {filter_str}")
        print(f"Max results: {max_results}")
        print(f"Output: {output_dir}")
        print(f"{'='*60}\n")
        
        try:
            # Search with filters
            results = self.client.text_search(
                query=query,
                filter=filter_str,
                sort="rating_desc",  # Get highest rated sounds first
                fields="id,name,previews,license,duration,username,tags",
                page_size=min(max_results, 150)  # API limit
            )
            
            downloaded = 0
            failed = 0
            
            for i, sound in enumerate(results, 1):
                if downloaded >= max_results:
                    break
                
                try:
                    # Create safe filename
                    safe_name = self._safe_filename(sound.name)
                    filename = f"{sound.id}_{safe_name}.mp3"
                    filepath = output_dir / filename
                    
                    # Skip if already exists
                    if filepath.exists():
                        print(f"[{i}] ⊙ Skipping (exists): {sound.name}")
                        continue
                    
                    print(f"[{i}] Downloading: {sound.name}", end=" ")
                    
                    # Download preview MP3 (high quality, no OAuth needed)
                    sound.retrieve_preview(str(output_dir), filename)
                    
                    # Save metadata
                    metadata = {
                        'id': sound.id,
                        'name': sound.name,
                        'license': sound.license,
                        'duration': sound.duration,
                        'username': sound.username,
                        'tags': sound.tags if hasattr(sound, 'tags') else []
                    }
                    
                    metadata_file = output_dir / f"{sound.id}_metadata.txt"
                    with open(metadata_file, 'w', encoding='utf-8') as f:
                        for key, value in metadata.items():
                            f.write(f"{key}: {value}\n")
                    
                    print(f"✓ ({sound.duration:.1f}s)")
                    downloaded += 1
                    
                    # Be polite - rate limit
                    time.sleep(0.5)
                    
                except Exception as e:
                    print(f"✗ Error: {e}")
                    failed += 1
                    continue
            
            print(f"\n{'='*60}")
            print(f"Download Summary for '{query}':")
            print(f"  ✓ Successfully downloaded: {downloaded}")
            print(f"  ✗ Failed: {failed}")
            print(f"  Saved to: {output_dir}")
            print(f"{'='*60}\n")
            
            return downloaded, failed
            
        except Exception as e:
            print(f"\nSearch Error: {e}")
            print("Make sure your API key is valid and you have internet connection.")
            return 0, 0
    
    def _safe_filename(self, name):
        """Create a safe filename from sound name."""
        # Remove invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            name = name.replace(char, '_')
        # Limit length
        return name[:100]
    
    def download_engine_dataset(self, healthy_count=30, faulty_count=30):
        """
        Download a balanced dataset of healthy and faulty engine sounds.
        
        Args:
            healthy_count: Number of healthy engine sounds
            faulty_count: Number of faulty engine sounds
        """
        total_downloaded = 0
        
        print("\n" + "="*60)
        print("DOWNLOADING ENGINE SOUND DATASET")
        print("="*60)
        
        # Healthy engine sounds
        healthy_queries = [
            ("car engine idle smooth", "healthy"),
            ("engine running good", "healthy"),
            ("motor idle clean", "healthy"),
            ("engine rev smooth", "healthy"),
        ]
        
        print("\n>>> PHASE 1: Downloading HEALTHY engine sounds...")
        per_query = healthy_count // len(healthy_queries)
        
        for query, subdir in healthy_queries:
            downloaded, _ = self.search_and_download(
                query=query,
                output_subdir=subdir,
                max_results=per_query,
                duration_range="2 TO 30"
            )
            total_downloaded += downloaded
        
        # Faulty/problematic engine sounds
        faulty_queries = [
            ("engine knock", "faulty"),
            ("engine problem", "faulty"),
            ("engine misfire", "faulty"),
            ("car engine rough", "faulty"),
            ("engine rattle", "faulty"),
        ]
        
        print("\n>>> PHASE 2: Downloading FAULTY engine sounds...")
        per_query = faulty_count // len(faulty_queries)
        
        for query, subdir in faulty_queries:
            downloaded, _ = self.search_and_download(
                query=query,
                output_subdir=subdir,
                max_results=per_query,
                duration_range="2 TO 30"
            )
            total_downloaded += downloaded
        
        print("\n" + "="*60)
        print(f"TOTAL DOWNLOADED: {total_downloaded} sounds")
        print("="*60)
        print("\nNext steps:")
        print("1. Convert MP3 files to WAV using your converter script")
        print("2. Process WAV files with the preprocessor script")
        print("3. Train your model with the classifier script")
        print("="*60)


# Example usage
if __name__ == "__main__":
    # ============================================================
    # STEP 1: Get your FREE API key
    # ============================================================
    # Visit: https://freesound.org/apiv2/apply/
    # You'll need to create a free account first
    # Then apply for an API key (instant approval)
    
    API_KEY = input("Enter your Freesound API key (or press Enter to see instructions): ").strip()
    
    if not API_KEY:
        print("\n" + "="*60)
        print("HOW TO GET YOUR FREESOUND API KEY (FREE)")
        print("="*60)
        print("\n1. Go to: https://freesound.org/")
        print("2. Click 'Sign up' and create a free account")
        print("3. Go to: https://freesound.org/apiv2/apply/")
        print("4. Fill out the form (instant approval)")
        print("5. Copy your API key")
        print("6. Run this script again and paste your API key")
        print("\n" + "="*60)
        exit()
    
    # ============================================================
    # STEP 2: Configure and download
    # ============================================================
    output_directory = r"D:\aljaz\Documents\VROOM\freesound_downloads"
    
    downloader = FreesoundEngineDownloader(
        api_key=API_KEY,
        output_base_dir=output_directory
    )
    
    # Download balanced dataset
    downloader.download_engine_dataset(
        healthy_count=30,  # Download 30 healthy sounds
        faulty_count=30    # Download 30 faulty sounds
    )
    
    # Or download specific searches manually:
    # downloader.search_and_download(
    #     query="car engine idle",
    #     output_subdir="healthy",
    #     max_results=20
    # )