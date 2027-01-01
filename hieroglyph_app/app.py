import hashlib, io, json, random, time
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from core import HERE, ScratchReLU, load_models, predict, square, to_tensor

st.set_page_config(page_title="Echoes of Ancient Egypt", page_icon="𓂀", layout="wide")
state = st.session_state
state.setdefault("history", {})   # image id -> result, lost on reload
state.setdefault("current", None)  # (id, crop, true sign or None)

@st.cache_resource
def get_models():
    return load_models()

models, classes = get_models()
examples = pd.read_csv(HERE / "examples" / "examples.csv")

def use_example(file):
    row = examples[examples["file"] == file].iloc[0]
    crop = Image.open(HERE / "examples" / file).convert("RGB")
    state.current = (file, crop, row["sign"])

def choose_image():
    source = st.radio("Image", ["Example images", "Upload your own"], horizontal=True)
    if source == "Example images":
        st.button("🎲 Random example",
                  on_click=lambda: use_example(random.choice(list(examples["file"]))))
        sign = st.selectbox("Or pick a sign", sorted(examples["sign"].unique()))
        files = list(examples[examples["sign"] == sign]["file"])
        for start in range(0, len(files), 8):
            for col, file in zip(st.columns(8), files[start:start + 8]):
                col.image(str(HERE / "examples" / file), width=80)
                col.button("Choose", key=file, on_click=use_example, args=(file,))
        return
    upload = st.file_uploader("One hieroglyph, as large and centred as possible",
                              type=["png", "jpg", "jpeg"])
    if not upload:
        return
    data = upload.getvalue()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    left, right = st.slider("Crop left and right (%)", 0, 100, (0, 100))
    top, bottom = st.slider("Crop top and bottom (%)", 0, 100, (0, 100))
    w, h = image.size
    box = (w * left // 100, h * top // 100, w * right // 100, h * bottom // 100)
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        st.warning("The crop is too small. Widen the sliders.")
        return
    crop = image.crop(box)
    st.image(crop, caption="Your crop", width=200)
    truth = st.selectbox("True sign, if you know it", ["I don't know"] + list(classes))
    if st.button("Use this image", type="primary"):
        key = hashlib.sha256(data).hexdigest()
        state.current = (key, crop, None if truth == "I don't know" else truth)

def compare():
    st.title("Echoes of Ancient Egypt")
    st.write("Three models read the same hieroglyph. They only know 24 signs, "
             "so anything else still gets one of those labels.")
    choose_image()
    if state.current is None:
        st.info("Choose an image to see the predictions.")
        return
    key, crop, truth = state.current
    st.divider()
    first, *cols = st.columns([1, 2, 2, 2])
    first.image(crop, width=160, caption=f"True sign: {truth or 'unknown'}")
    result = {"truth": truth}
    for col, (name, model) in zip(cols, models.items()):
        probs = predict(model, crop)
        order = probs.argsort()[::-1][:3]
        best = classes[order[0]]
        mark = "" if truth is None else (" ✅" if best == truth else " ❌")
        col.subheader(f"{name}: {best}{mark}")
        for i in order:
            col.progress(float(probs[i]), text=f"{classes[i]}  {probs[i]:.1%}")
        result[name] = (best, float(probs[order[0]]))
    if truth is not None:
        state.history[key] = result   # one entry per image
    st.caption("A percentage is the model's confidence, not proof that it is right.")

def grid(maps):
    """First 16 feature maps as one 4 x 4 picture."""
    tiles = []
    for m in maps[:16]:
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        img = Image.fromarray((m.numpy() * 255).astype(np.uint8))
        tiles.append(ImageOps.expand(img.resize((96, 96), Image.Resampling.NEAREST), 2, 255))
    sheet = Image.new("L", (400, 400), 255)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 4) * 100, (i // 4) * 100))
    return sheet

def strip(values, width=128):
    """A list of numbers drawn as a block of grey pixels."""
    v = values.numpy().astype(float)
    v = (v - v.min()) / (v.max() - v.min() + 1e-8)
    rows = int(np.ceil(len(v) / width))
    v = np.pad(v, (0, rows * width - len(v))).reshape(rows, width)
    return Image.fromarray((v * 255).astype(np.uint8)).resize(
        (width * 4, rows * 4), Image.Resampling.NEAREST)

def inside():
    st.title("See inside a model")
    if state.current is None:
        st.info("First choose an image on the Compare page.")
        return
    crop = state.current[1]
    name = st.radio("Model", list(models), horizontal=True)
    pause = st.slider("Seconds between steps", 0.0, 3.0, 1.0, 0.5)
    if not st.button("▶ Play", type="primary"):
        st.image(crop, width=200)
        return
    model, bar = models[name], st.progress(0.0)

    def show(title, picture, width=400):
        st.subheader(title)
        st.image(picture, width=width)
        time.sleep(pause)

    show("Your image", crop, 200)
    x = to_tensor(crop)
    show("Padded to a square and resized to 64 × 64", square(crop), 256)
    with torch.inference_mode():
        if name == "MLP":
            layers = list(model.network)
            z, n = layers[0](x), 0
            show(f"Flattened into a list of {z.shape[1]:,} numbers", strip(z[0]), 512)
            for i, layer in enumerate(layers[1:], 1):
                z = layer(z)
                bar.progress(i / (len(layers) - 1))
                if isinstance(layer, ScratchReLU):
                    n += 1
                    show(f"Hidden layer {n}: {z.shape[1]} neurons (brighter is stronger)",
                         strip(z[0], 32), 256)
        else:
            if name == "VGG16":
                x = (x - model.imagenet_mean) / model.imagenet_std
            z, n = x, 0
            total = sum(isinstance(m, torch.nn.MaxPool2d) for m in model.features)
            for layer in model.features:
                z = layer(z)
                if isinstance(layer, torch.nn.MaxPool2d):
                    n += 1
                    bar.progress(n / total)
                    c, h, w = z.shape[1:]
                    show(f"Block {n}: {c} feature maps of {h} × {w} (first 16)", grid(z[0]))
    bar.progress(1.0)
    probs = predict(model, crop)
    st.subheader(f"Answer: {classes[probs.argmax()]}")
    holder = st.empty()
    top = probs.argsort()[::-1][:3]
    for step in range(1, 11):
        with holder.container():
            for i in top:
                st.progress(float(probs[i]) * step / 10, text=f"{classes[i]}  {probs[i]:.1%}")
        time.sleep(0.05)

def history():
    st.title("History of this visit")
    results = list(state.history.values())
    if not results:
        st.info("Predict an image with a known true sign and it will appear here.")
    else:
        n = np.arange(1, len(results) + 1)
        running = pd.DataFrame(
            {m: 100 * np.cumsum([r[m][0] == r["truth"] for r in results]) / n for m in models},
            index=pd.Index(n, name="Images tried"))
        st.subheader(f"Running accuracy on the {len(results)} images you tried (%)")
        st.line_chart(running)
        st.subheader("Confidence in each answer (%)")
        st.line_chart(pd.DataFrame(
            {m: [100 * r[m][1] for r in results] for m in models}, index=running.index))
        agree = sum(len({r[m][0] for m in models}) == 1 for r in results)
        st.write(f"The three models gave the same answer on {agree} of {len(results)} images.")
        st.button("Clear history", on_click=state.history.clear)
    st.subheader("Official scores on the whole test set")
    scores = json.loads((HERE / "scores.json").read_text())
    st.bar_chart(pd.DataFrame(scores).T, stack=False)
    st.dataframe(pd.DataFrame(scores).T.round(2))

st.navigation([st.Page(compare, title="Compare"), st.Page(inside, title="See inside"),
               st.Page(history, title="History")]).run()
st.sidebar.caption("Images: Egyptian Hieroglyphs dataset, "
                   "kaggle.com/datasets/alexandrepetit881234/egyptian-hieroglyphs")
