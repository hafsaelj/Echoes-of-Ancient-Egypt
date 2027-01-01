"""Models and image preparation, copied from the notebook."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import vgg16_bn

SIZE = 64
HERE = Path(__file__).parent
FILES = {"MLP": "mlp_selected.pth", "CNN": "cnn_selected.pth",
         "VGG16": "vgg16_transfer_selected.pth"}

class ScratchLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out))
    def forward(self, x):
        return x @ self.weight.T + self.bias

class ScratchReLU(nn.Module):
    def forward(self, x):
        return x.clamp(min=0)

class ScratchLeakyReLU(nn.Module):
    def forward(self, x):
        return torch.where(x >= 0, x, 0.01 * x)

class GlyphMLP(nn.Module):
    def __init__(self, d_in=3 * SIZE * SIZE, hidden=(512, 128), n_classes=24,
                 dropout=0.0, batch_norm=False):
        super().__init__()
        layers, d = [nn.Flatten()], d_in
        for h in hidden:
            layers.append(ScratchLinear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(ScratchReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(ScratchLinear(d, n_classes))
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)

class GlyphCNN(nn.Module):
    def __init__(self, channels=(32, 64, 128), n_classes=24, hidden_size=128,
                 activation="relu", dropout=0.0, batch_norm=False, global_pool=False):
        super().__init__()
        act = ScratchReLU if activation == "relu" else ScratchLeakyReLU
        layers, c_in, size = [], 3, SIZE
        for c in channels:
            layers.append(nn.Conv2d(c_in, c, 3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(c))
            layers += [act(), nn.MaxPool2d(2)]
            c_in, size = c, size // 2
        if global_pool:
            layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.features = nn.Sequential(*layers)
        head = [nn.Flatten(),
                ScratchLinear(c_in if global_pool else c_in * size * size, hidden_size), act()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(ScratchLinear(hidden_size, n_classes))
        self.classifier = nn.Sequential(*head)
    def forward(self, x):
        return self.classifier(self.features(x))

class PretrainedVGG16(nn.Module):
    def __init__(self, num_classes=24, dropout=0.6):
        super().__init__()
        self.features = vgg16_bn(weights=None).features
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, num_classes))
        # real values come from the saved file
        self.register_buffer("imagenet_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.ones(1, 3, 1, 1))
    def forward(self, x):
        x = (x - self.imagenet_mean) / self.imagenet_std
        return self.classifier(self.features(x))

def load_models(folder=HERE / "models"):
    models, classes = {}, None
    for name, filename in FILES.items():
        ck = torch.load(Path(folder) / filename, map_location="cpu", weights_only=True)
        if name == "VGG16":
            model = PretrainedVGG16(len(ck["classes"]), float(ck["dropout"]))
        else:
            model = {"MLP": GlyphMLP, "CNN": GlyphCNN}[name](**ck["config"])
        model.load_state_dict(ck["model_state_dict"], strict=True)
        models[name] = model.eval()
        if classes not in (None, ck["classes"]):
            raise ValueError("The three files do not share the same class order.")
        classes = ck["classes"]
    return models, classes

def square(crop):
    """Same padding and resizing as the notebook."""
    a = np.array(crop)
    edges = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    background = tuple(int(x) for x in np.median(edges, axis=0))
    side = max(crop.size) + 2 * int(np.ceil(0.10 * max(crop.size)))
    canvas = Image.new("RGB", (side, side), background)
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas.resize((SIZE, SIZE))

def to_tensor(crop):
    a = np.array(square(crop.convert("RGB")))
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) / 255.0

@torch.inference_mode()
def predict(model, crop):
    return model(to_tensor(crop)).softmax(1)[0].numpy()
