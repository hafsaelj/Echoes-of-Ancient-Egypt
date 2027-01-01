# Echoes of Ancient Egypt

**Live app:** https://pharaoh-glyphs.streamlit.app

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hafsaelj/Echoes-of-Ancient-Egypt/blob/main/Echoes_of_Ancient_Egypt.ipynb)

This project aims to classify Egyptian hieroglyphs, contributing to historical research and helping people unfamiliar with this ancient writing system identify its symbols. We compare an MLP, a CNN, and VGG16 (from scratch and with transfer learning). Through this project, we also hope to gain a deeper understanding of how AI models learn, process images, and make predictions.

## Results (143 test images, 24 classes)

| Selected model | Test accuracy | Macro F1 |
|---|---|---|
| MLP | 73.43 % | 72.73 % |
| CNN | 98.60 % | 98.64 % |
| VGG16 (transfer learning) | 98.60 % | 98.38 % |

## How to run the notebook

**Google Colab**
1. Open the notebook with the button above.
2. Runtime > Change runtime type > T4 GPU.
3. Run all, and allow Google Drive access (used to save the outputs).

**Local machine**
```bash
pip install -r requirements.txt
jupyter notebook Echoes_of_Ancient_Egypt.ipynb
```
A GPU is used if available, otherwise the CPU. If no local data is found, the dataset is downloaded from Kaggle.

## How to run the web app

Online: open the live app. If it is asleep, click "Yes, get this app back up!".

Locally, from the project folder:
```bash
pip install -r hieroglyph_app/requirements.txt
streamlit run hieroglyph_app/app.py
```

See [documentation.md](documentation.md) for the folders and files.

## Dataset

- Kaggle copy used by the notebook: https://www.kaggle.com/datasets/alexandrepetit881234/egyptian-hieroglyphs
- Original: "egyptian heiroglyphics" (v2, 2023-05-20), provided by a Roboflow user, https://universe.roboflow.com/cv-project-j10ka/egyptian-heiroglyphics
- License: CC BY 4.0
- 3890 images, auto-oriented and resized to 640×640 (stretch), with bounding-box annotations.

We cropped the symbols, kept 24 classes (982 crops) and made our own train/validation/test split. The app shows crops from our test set.

The app's home banner was generated with AI.
