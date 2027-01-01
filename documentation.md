# Documentation

## Repository

| Item | Content |
|---|---|
| `Echoes_of_Ancient_Egypt.ipynb` | Data preparation, training, evaluation and all plots |
| `requirements.txt` | Packages for the notebook (local use) |
| `hieroglyph_app/` | Web application |
| `.streamlit/config.toml` | Black and gold theme |
| `figures/` | Figures exported earlier; all plots are visible in the notebook |

## Web application (`hieroglyph_app/`)

| Item | Content |
|---|---|
| `app.py` | The pages: Home, Compare, See Inside, History, Results |
| `core.py` | Model classes and image preprocessing, as in the notebook |
| `prepare.py` | Exports the test crops and scores (already done) |
| `models/` | The three selected models |
| `examples/` | 143 test crops and `examples.csv` (their true signs) |
| `assets/hero.jpg` | Home banner |
| `requirements.txt` | Packages for the app |
| `scores.json` | Test scores written by `prepare.py` |

## Folders produced by the notebook

Each run creates a new folder; nothing is overwritten. On Colab it is in your own Google Drive under `hieroglyphs_projet/`, locally in the project folder.

```
echoes_egypt_outputs/
└── run_<date>_<time>/
    ├── figures/          24 classes and group split figures
    ├── models/           6 models (.pth) and result tables (.csv)
    └── data_split.csv    train / valid / test assignment of each crop
```

| Model file | Model |
|---|---|
| `mlp_baseline.pth` | MLP baseline |
| `mlp_selected.pth` | Selected MLP (used by the app) |
| `cnn_baseline.pth` | CNN baseline |
| `cnn_selected.pth` | Selected CNN (used by the app) |
| `vgg16_scratch_selected.pth` | VGG16 trained from scratch |
| `vgg16_transfer_selected.pth` | Pretrained VGG16, fine-tuned (used by the app) |

## Notebook structure

Setup, data preprocessing (quality checks, grouping of near-duplicates, split, augmentation), data loaders, MLP, CNN, VGG16, comparison, robustness and conclusion.

## Limitations

- Only 24 signs are recognised; any other image still receives one of these labels.
- The app expects one cropped symbol.
- The test set is small (143 images) and results come from limited runs.
- The CNN is sensitive to brightness and contrast changes.
