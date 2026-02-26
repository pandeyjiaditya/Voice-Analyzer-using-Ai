"""
Download the Vosk speech recognition model.
Run this script once before using voice_assistant.py
"""

import os
import urllib.request
import zipfile
import sys

MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_ZIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vosk-model.zip")
MODEL_FOLDER_NAME = "vosk-model-small-en-us-0.15"


def download_model():
    # Check if model already exists
    if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
        print(f"✅ Model already exists at: {MODEL_DIR}")
        return MODEL_DIR

    print(f"📥 Downloading Vosk model (~40MB)...")
    print(f"   URL: {MODEL_URL}")

    # Download with progress
    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 / total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(f"\r   Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_ZIP, reporthook=report_progress)
        print("\n")
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        sys.exit(1)

    # Extract
    print("📦 Extracting model...")
    try:
        with zipfile.ZipFile(MODEL_ZIP, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(os.path.abspath(__file__)))

        # Rename extracted folder to "model"
        extracted_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FOLDER_NAME)
        if os.path.exists(extracted_path):
            os.rename(extracted_path, MODEL_DIR)

        # Clean up zip file
        os.remove(MODEL_ZIP)

        print(f"✅ Model ready at: {MODEL_DIR}")
        return MODEL_DIR

    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    download_model()
