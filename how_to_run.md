# How to run this notebook

The notebook was written for Google Colab with the data stored in Google Drive. To run it anywhere else, or on your own Drive, follow the steps below. The notebook file itself is not modified: you only edit three cells after opening your own copy.

## 1. Get the data

Download the Kaggle dataset "Egyptian Hieroglyphs" (https://www.kaggle.com/datasets/alexandrepetit881234/egyptian-hieroglyphs) and keep the file named `archive.zip`. Do not unzip it.

Create a folder named `hieroglyphs_projet` and put `archive.zip` inside:

- On Colab: in your Google Drive, at `MyDrive/hieroglyphs_projet/archive.zip`
- Locally: in the same folder as the notebook, at `hieroglyphs_projet/archive.zip`

## 2. Install the libraries (local only)

```
pip install torch numpy pandas pillow matplotlib scipy
```


## 3. Edit three cells

### Cell "1. Libraries"

Replace this line:

```python
from google.colab import drive
```

with:

```python
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
```

### Cell "3. Google Drive, paths and image size"

Replace these lines:

```python
drive.mount('/content/drive')
```
```python
drive_dir = Path("/content/drive/MyDrive/hieroglyphs_projet")
FIG_DIR = drive_dir / "figures"
SPLIT_CSV = drive_dir / "split_colab.csv"
FIG_DIR.mkdir(exist_ok=True)

# Colab local disk: extracted dataset (faster than reading from Drive)
root = Path("/content/hieroglyphs")
```

with:

```python
if IN_COLAB:
    drive.mount('/content/drive')
    drive_dir = Path("/content/drive/MyDrive/hieroglyphs_projet")
    root = Path("/content/hieroglyphs")
else:
    drive_dir = Path("hieroglyphs_projet")
    root = Path("hieroglyphs_data")

drive_dir.mkdir(exist_ok=True)
FIG_DIR = drive_dir / "figures"
SPLIT_CSV = drive_dir / "split_colab.csv"
FIG_DIR.mkdir(exist_ok=True)
```

Keep the `TAILLE = 64` line and the final `print(os.listdir(drive_dir))` as they are.

### Cell "4. Dataset extraction"

Optional, but it gives a clear message if the zip is missing. Replace:

```python
with zipfile.ZipFile(drive_dir / "archive.zip") as z:
    z.extractall(root)
```

with:

```python
zip_path = drive_dir / "archive.zip"
if not zip_path.exists():
    raise FileNotFoundError(f"Put archive.zip in {drive_dir.resolve()}")
with zipfile.ZipFile(zip_path) as z:
    z.extractall(root)
```

## 4. Run

Run all cells from the top. Figures and the split file are saved in `hieroglyphs_projet/figures` and `hieroglyphs_projet/split_colab.csv`.
