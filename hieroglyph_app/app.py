import hashlib, io, random, time
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from core import HERE, ScratchLeakyReLU, ScratchReLU, load_models, predict, square, to_tensor

st.set_page_config(page_title="Echoes of Ancient Egypt", page_icon="𓂀", layout="wide")
st.markdown("""<style>
.stApp{background:#0d0b08;color:#f3e9cf}
h1,h2,h3{color:#d4af37!important;font-family:Georgia,serif}
div[data-testid="stMetric"]{border:1px solid #6b5a22;border-radius:10px;padding:12px;background:#1a1610}
</style>""", unsafe_allow_html=True)
state = st.session_state
state.setdefault("history", {})
state.setdefault("current", None)

@st.cache_resource
def get_models():
    return load_models()

models, classes = get_models()
examples = pd.read_csv(HERE / "examples" / "examples.csv")

def load_example(file):
    return Image.open(HERE / "examples" / file).convert("RGB")

@st.cache_data
def test_predictions():
    return {n: [classes[predict(m, load_example(f)).argmax()] for f in examples["file"]]
            for n, m in models.items()}

HERO = """<svg viewBox="0 0 900 260" width="100%" style="border-radius:16px">
<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#0b1026"/>
<stop offset="1" stop-color="#8a5a1e"/></linearGradient></defs>
<rect width="900" height="260" fill="url(#s)"/><circle cx="690" cy="80" r="42" fill="#f2d675"/>
<path d="M60 230L250 60L440 230Z" fill="#b8902f"/><path d="M250 60L440 230H300Z" fill="#6e541b"/>
<path d="M360 230L490 115L620 230Z" fill="#9c7826"/><path d="M490 115L620 230H525Z" fill="#5c4616"/>
<path d="M0 215Q230 190 470 225T900 205V260H0Z" fill="#2a1f0c"/></svg>"""

def home():
    hero = HERE / "assets" / "hero.jpg"
    if hero.exists():
        banner = ImageOps.fit(Image.open(hero).convert("RGB"), (1600, 500))
        st.image(banner, use_container_width=True)
    else:
        st.markdown(HERO, unsafe_allow_html=True)
    st.title("Echoes of Ancient Egypt")
    st.write("Teaching neural networks to recognise Egyptian hieroglyphs, and showing how they see them.")
    if st.button("Start Exploring", type="primary"):
        st.switch_page(PAGES[1])
    for col, label, value in zip(st.columns(3),
            ["Original images", "Classes", "Selected models"], [982, len(classes), len(models)]):
        col.metric(label, value)
    texts = {"MLP": "Reads the image as one long list of pixels.",
             "CNN": "Learns local shapes with its own convolution blocks.",
             "VGG16": "Pretrained on ImageNet, then fine-tuned on hieroglyphs."}
    for col, (name, text) in zip(st.columns(3), texts.items()):
        col.subheader(name)
        col.write(text)

def choose_image():
    mode = st.radio("Image source", ["Dataset examples", "Upload"], horizontal=True)
    if mode == "Dataset examples":
        signs = sorted(examples["sign"].unique())
        if st.button("🎲 Random example"):
            row = examples.iloc[random.randrange(len(examples))]
        else:
            sign = st.selectbox("Sign", signs)
            files = list(examples[examples["sign"] == sign]["file"])
            cols = st.columns(8)
            row = None
            for i, f in enumerate(files):
                cols[i % 8].image(load_example(f), width=80)
                if cols[i % 8].button("Choose", key=f):
                    row = examples[examples["file"] == f].iloc[0]
        if row is not None:
            img = load_example(row["file"])
            state.current = (row["file"], img, img, row["sign"])
        return
    up = st.file_uploader("A photo containing one hieroglyph", type=["png", "jpg", "jpeg"])
    if not up:
        return
    data = up.getvalue()
    original = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    left, right = st.slider("Crop left and right (%)", 0, 100, (0, 100))
    top, bottom = st.slider("Crop top and bottom (%)", 0, 100, (0, 100))
    w, h = original.size
    box = (w * left // 100, h * top // 100, w * right // 100, h * bottom // 100)
    if min(box[2] - box[0], box[3] - box[1]) < 8:
        st.warning("The crop is too small.")
        return
    crop = original.crop(box)
    st.image(crop, caption="Your crop (keep the symbol in the middle)", width=200)
    truth = st.selectbox("True sign, if you know it", ["Unknown"] + list(classes))
    if st.button("Analyse", type="primary"):
        state.current = (hashlib.sha256(data).hexdigest(), original, crop,
                         None if truth == "Unknown" else truth)

def show_predictions(image, truth):
    result = {}
    for col, (name, model) in zip(st.columns(3), models.items()):
        start = time.perf_counter()
        p = predict(model, image)
        ms = 1000 * (time.perf_counter() - start)
        order = p.argsort()[::-1][:3]
        best = classes[order[0]]
        mark = "" if truth is None else (" ✅" if best == truth else " ❌")
        col.subheader(f"{name}: {best}{mark}")
        for i in order:
            col.progress(float(p[i]), text=f"{classes[i]}  {p[i]:.1%}")
        col.caption(f"Inference time: {ms:.0f} ms")
        result[name] = (best, float(p[order[0]]))
    return result

def compare():
    st.title("Compare the models")
    choose_image()
    if state.current is None:
        st.info("Choose or upload an image to begin.")
        return
    key, original, crop, truth = state.current
    a, b = st.columns(2)
    a.image(original, caption=f"Original (true sign: {truth or 'unknown'})", width=220)
    b.image(square(crop).resize((256, 256), Image.Resampling.NEAREST),
            caption="Preprocessed: padded, 64 × 64", width=220)
    normal, lab = st.tabs(["Predictions", "Robustness Lab"])
    with normal:
        result = show_predictions(crop, truth)
        state.history[key] = {"truth": truth, "image": crop, **result}
    with lab:
        brightness = st.slider("Brightness", 0.3, 1.7, 1.0, 0.05)
        contrast = st.slider("Contrast", 0.3, 1.7, 1.0, 0.05)
        blur = st.slider("Blur", 0.0, 3.0, 0.0, 0.1)
        shift = st.slider("Horizontal shift (% of width)", -30, 30, 0)
        x = ImageEnhance.Brightness(crop).enhance(brightness)
        x = ImageEnhance.Contrast(x).enhance(contrast).filter(ImageFilter.GaussianBlur(blur))
        fill = tuple(int(v) for v in np.median(np.array(crop)[[0, -1]].reshape(-1, 3), axis=0))
        x = x.transform(x.size, Image.Transform.AFFINE,
                        (1, 0, -shift * x.width / 100, 0, 1, 0), fillcolor=fill)
        st.image(x, caption="Modified image", width=220)
        show_predictions(x, truth)
        st.caption("Live demonstration on one image. It is not recorded in the history.")

@torch.inference_mode()
def trace(name, model, image):
    """Real activations, step by step."""
    x, steps = to_tensor(image), []
    if name == "MLP":
        for layer in model.network:
            x = layer(x)
            if isinstance(layer, (nn.Flatten, ScratchReLU)):
                kind = "Flattened pixels" if isinstance(layer, nn.Flatten) else "Hidden layer activations"
                steps.append((f"{kind}: {x.shape[1]:,} values", x[0].clone()))
        return steps
    if name == "VGG16":
        x = (x - model.imagenet_mean) / model.imagenet_std
    for layer in model.features:
        x = layer(x)
        wanted = (nn.MaxPool2d,) if name == "VGG16" else (
            nn.Conv2d, ScratchReLU, ScratchLeakyReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)
        if isinstance(layer, wanted):
            label = "End of block" if name == "VGG16" else {
                "Conv2d": "Convolution", "MaxPool2d": "MaxPooling",
                "AdaptiveAvgPool2d": "Global Average Pooling"}.get(type(layer).__name__, "Activation")
            steps.append((f"{label}: {x.shape[1]} maps of {x.shape[2]} × {x.shape[3]}", x[0].clone()))
    return steps

def draw(a):
    if a.ndim == 3 and a.shape[1] > 1:
        return px.imshow(a[:16].numpy(), facet_col=0, facet_col_wrap=4,
                         color_continuous_scale="cividis", height=620)
    v = a.flatten().numpy()
    if len(v) > 1000:
        side = 96
        return px.imshow(v.reshape(-1, side), color_continuous_scale="cividis")
    return px.bar(y=v, labels={"x": "neuron / channel", "y": "activation"},
                  color_discrete_sequence=["#d4af37"])

def inside():
    st.title("See inside a model")
    if state.current is None:
        st.info("First choose an image on the Compare page.")
        return
    image = state.current[2]
    name = st.radio("Model", list(models), horizontal=True)
    steps = trace(name, models[name], image)
    st.image(square(image).resize((192, 192), Image.Resampling.NEAREST), caption="Model input")
    i = st.slider("Layer step", 1, len(steps), 1)
    play = st.button("▶ Play all steps")
    holder = st.empty()
    for k in (range(len(steps)) if play else [i - 1]):
        with holder.container():
            st.subheader(f"Step {k + 1}/{len(steps)}. {steps[k][0]}")
            st.plotly_chart(draw(steps[k][1]), use_container_width=True, key=f"{name}{k}")
        if play:
            time.sleep(1.2)
    st.subheader("Classification")
    p = predict(models[name], image)
    st.plotly_chart(px.bar(x=classes, y=100 * p, labels={"x": "sign", "y": "confidence (%)"},
                           color_discrete_sequence=["#d4af37"]), use_container_width=True)
    st.caption("Maps show what is computed (first 16 per layer); they are not the model's reasoning.")

def history():
    st.title("History of this visit")
    items = list(state.history.values())
    if not items:
        st.info("Analyse an image on the Compare page first.")
        return
    st.metric("Images analysed", len(items))
    rows = []
    for n, r in enumerate(items, 1):
        row = {"#": n, "True sign": r["truth"] or "Unknown"}
        for m in models:
            row[m], row[f"{m} confidence (%)"] = r[m][0], round(100 * r[m][1], 1)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.image([r["image"] for r in items], width=70)
    known = [r for r in items if r["truth"]]
    if known:
        n = np.arange(1, len(known) + 1)
        acc = pd.DataFrame({m: 100 * np.cumsum([r[m][0] == r["truth"] for r in known]) / n
                            for m in models}, index=n)
        st.plotly_chart(px.line(acc, markers=True, title="Session accuracy (not the official test score)",
                                labels={"index": "images with a known sign", "value": "%"}),
                        use_container_width=True)
    st.button("Reset history", on_click=state.history.clear)

def results():
    st.title("Scientific results")
    truth, preds = list(examples["sign"]), test_predictions()
    table = pd.DataFrame([{
        "Model": n,
        "Test accuracy (%)": round(100 * accuracy_score(truth, y), 2),
        "Macro F1 (%)": round(100 * f1_score(truth, y, average="macro"), 2),
        "Correct": f"{sum(a == b for a, b in zip(truth, y))}/{len(truth)}",
        "Parameters": f"{sum(p.numel() for p in models[n].parameters()):,}"}
        for n, y in preds.items()])
    st.caption(f"Computed by the selected models on the {len(truth)} test images.")
    st.dataframe(table, hide_index=True)
    st.plotly_chart(px.bar(table, x="Model", y=["Test accuracy (%)", "Macro F1 (%)"], barmode="group"),
                    use_container_width=True)
    name = st.radio("Confusion matrix", list(models), horizontal=True)
    cm = confusion_matrix(truth, preds[name], labels=classes)
    st.plotly_chart(px.imshow(cm, x=classes, y=classes, text_auto=True, height=700,
                              labels={"x": "Predicted", "y": "True"},
                              color_continuous_scale="cividis"), use_container_width=True)

PAGES = [st.Page(home, title="Home", default=True), st.Page(compare, title="Compare"),
         st.Page(inside, title="See Inside"), st.Page(history, title="History"),
         st.Page(results, title="Results")]
st.navigation(PAGES, position="top").run()
st.caption("Images: Egyptian Hieroglyphs dataset, "
           "kaggle.com/datasets/alexandrepetit881234/egyptian-hieroglyphs")
