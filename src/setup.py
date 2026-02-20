from fastai.vision.all import untar_data, URLs
import shutil
from pathlib import Path

def download_data():
    print("Downloading Food-101...")
    path = untar_data(URLs.FOOD)
    print(f"Dataset is here: {path}")

    dest = Path("data/food-101")
    if not dest.exists():
        print("Copying to project folder...")
        shutil.copytree(path / "images", dest)
        print("Done!")
    else:
        print("data/food-101 already exists.")

if __name__ == "__main__":
    download_data()