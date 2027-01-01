"""Run once: exports the test images and computes the official scores.
python prepare.py --dataset ../raw_data --split path/to/data_split.csv"""
import argparse, json
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from core import HERE, load_models, predict

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, help="folder with train, valid, test")
p.add_argument("--split", required=True, help="data_split.csv from your run")
args = p.parse_args()

models, classes = load_models()
table = pd.read_csv(args.split)
test = table[table["split"] == "test"].reset_index(drop=True)
out = HERE / "examples"
out.mkdir(exist_ok=True)
rows, preds = [], {name: [] for name in models}
for i, r in test.iterrows():
    image = Image.open(Path(args.dataset) / r["groupe"] / r["filename"]).convert("RGB")
    crop = image.crop((r["xmin"], r["ymin"], r["xmax"], r["ymax"]))
    crop.save(out / f"{i:03d}.png")
    rows.append({"file": f"{i:03d}.png", "sign": r["class"]})
    for name, model in models.items():
        preds[name].append(classes[predict(model, crop).argmax()])
pd.DataFrame(rows).to_csv(out / "examples.csv", index=False)

truth = test["class"].tolist()
scores = {}
for name, y in preds.items():
    scores[name] = {"Accuracy (%)": 100 * accuracy_score(truth, y),
                    "Macro F1 (%)": 100 * f1_score(truth, y, average="macro")}
    correct = sum(a == b for a, b in zip(truth, y))
    print(f"{name}: {correct}/{len(truth)} correct (compare with your notebook)")
(HERE / "scores.json").write_text(json.dumps(scores, indent=2))
