import kagglehub
import shutil
from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

path = kagglehub.dataset_download("mwahyuadin/dataset-of-fertile-and-infertile-chicken-eggs")

print("Dataset download ke:", path)

shutil.copytree(path, RAW_DIR, dirs_exist_ok=True)

print("Dataset copied to:", RAW_DIR)