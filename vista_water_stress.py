# =============================================================================
# VISTA AI - WATER STRESS CHECK  (Kaggle ready, uses only torch/numpy/PIL)
#
# The user UPLOADS a leaf photo and TYPES soil moisture, temperature, humidity.
# Output example:
#   "This plant has WATER STRESS (93% confidence) because:
#      - soil moisture is low (18%)  - temperature is high (37 C)"
#
# How it decides:
#   * Leaf photo : a small CNN (trained below on real leaf photos) tells if the
#                  leaf looks healthy or unhealthy.
#   * Sensors    : low soil moisture / high temperature / low humidity raise the
#                  water-stress score (adjustable thresholds in SETTINGS).
#   * Final      : both are combined into one water-stress likelihood.
# Before running: click "Add Input" in Kaggle and add a PlantVillage dataset.
# =============================================================================
import io
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# ------------------------------- SETTINGS ------------------------------------
ROOT = "/kaggle/input"       # leave as is if you added only the photo dataset
IMG = 64                     # photos are resized to IMG x IMG
MAX_PER_GROUP = 600          # photos used for healthy and for unhealthy each
EPOCHS = 12
BATCH = 64
LR = 0.002
SEED = 42

# Water-stress rules (change these for your crop)
SOIL_LOW = 30.0              # soil moisture % below this  -> stress
TEMP_HIGH = 35.0             # temperature C above this    -> stress
HUM_LOW = 30.0               # humidity % below this       -> small extra stress

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on:", device)


# ------------------------- 1. water-stress scoring ---------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def water_stress_assessment(soil, temp, hum, p_leaf_bad):
    """Return (has_stress, confidence_percent, reasons list).
    p_leaf_bad = probability (0-1) that the leaf photo looks unhealthy."""
    a = sigmoid((SOIL_LOW - soil) / 4.0)       # low soil moisture
    b = sigmoid((temp - TEMP_HIGH) / 1.5)      # high temperature
    c = sigmoid((HUM_LOW - hum) / 5.0)         # low humidity
    sensor_score = 1 - (1 - a) * (1 - b)       # soil OR temperature
    score = 1 - (1 - sensor_score) * (1 - 0.3 * p_leaf_bad) * (1 - 0.2 * c)

    reasons = []
    if soil <= SOIL_LOW:
        reasons.append(f"soil moisture is low ({soil:.0f}%)")
    if temp >= TEMP_HIGH:
        reasons.append(f"temperature is high ({temp:.0f} C)")
    if hum <= HUM_LOW:
        reasons.append(f"humidity is low ({hum:.0f}%)")
    if p_leaf_bad >= 0.5:
        reasons.append(f"the leaf photo looks unhealthy ({p_leaf_bad * 100:.0f}% sure) - wilting or discolouration")

    has_stress = score >= 0.5
    confidence = (score if has_stress else 1 - score) * 100
    return has_stress, confidence, reasons


# ------------------------- 2. load leaf photos -------------------------------
IMG_EXT = (".jpg", ".jpeg", ".png")
healthy_files, unhealthy_files = [], []
for dirpath, dirnames, filenames in os.walk(ROOT):
    low = dirpath.lower()
    if "grayscale" in low or "segmented" in low:
        continue
    files = [os.path.join(dirpath, f) for f in filenames if f.lower().endswith(IMG_EXT)]
    if len(files) < 20:
        continue
    if "healthy" in os.path.basename(dirpath).lower():
        healthy_files += files
    else:
        unhealthy_files += files

if not healthy_files or not unhealthy_files:
    raise ValueError("Need a photo dataset with both healthy and diseased leaf folders under "
                     + ROOT + ". Click 'Add Input' and add PlantVillage first.")
print("Photos found - healthy:", len(healthy_files), "| unhealthy:", len(unhealthy_files))


def load_image(path):
    im = Image.open(path).convert("RGB").resize((IMG, IMG))
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0


def load_group(files, label):
    chosen = np.random.permutation(len(files))[:MAX_PER_GROUP]
    imgs = []
    for i in chosen:
        try:
            imgs.append(load_image(files[i]))
        except Exception:
            pass
    return imgs, [label] * len(imgs)


h_imgs, h_lab = load_group(healthy_files, 0)
u_imgs, u_lab = load_group(unhealthy_files, 1)
images = np.stack(h_imgs + u_imgs).astype(np.float32)
labels = np.array(h_lab + u_lab, dtype=np.int64)
print("Loaded", len(labels), "photos")

idx = np.random.permutation(len(labels))
n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def to_t(ix):
    return torch.tensor(images[ix]).to(device), torch.tensor(labels[ix]).to(device)


X_tr, Y_tr = to_t(tr)
X_va, Y_va = to_t(va)
X_te, Y_te = to_t(te)


# ------------------------- 3. leaf model (CNN) -------------------------------
class LeafNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(96, 2),
        )

    def forward(self, x):
        return self.net(x)


model = LeafNet().to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)


def evaluate(X, Y):
    model.eval()
    with torch.no_grad():
        out = model(X)
        return (out.argmax(1) == Y).float().mean().item()


best_acc, best_state = -1.0, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(X_tr), device=device)
    total_loss = 0.0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        if len(b) < 2:
            continue
        xb = X_tr[b]
        if torch.rand(1).item() < 0.5:
            xb = torch.flip(xb, dims=[3])          # simple augmentation
        loss = loss_fn(model(xb), Y_tr[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(b)
    v_acc = evaluate(X_va, Y_va)
    if v_acc >= best_acc:
        best_acc = v_acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"Epoch {epoch:02d}/{EPOCHS} | loss {total_loss / len(perm):.3f} | val accuracy {v_acc:.3f}")

model.load_state_dict(best_state)
print(f"\nLeaf check (healthy vs unhealthy) TEST ACCURACY: {evaluate(X_te, Y_te) * 100:.1f}%")
try:
    os.makedirs("/kaggle/working", exist_ok=True)
    torch.save(best_state, "/kaggle/working/vista_leaf_model.pt")
    print("Model saved to /kaggle/working/vista_leaf_model.pt")
except Exception as err:
    print("(could not save model:", err, ")")


# ------------------------- 4. full prediction --------------------------------
def leaf_unhealthy_probability(image):
    model.eval()
    x = torch.tensor(np.asarray(image, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        return float(torch.softmax(model(x), dim=1)[0, 1].cpu().item())


def check_plant(image, soil, temp, hum):
    p_bad = leaf_unhealthy_probability(image)
    has_stress, conf, reasons = water_stress_assessment(soil, temp, hum, p_bad)
    print("\n" + "=" * 55)
    if has_stress:
        print(f"This plant has WATER STRESS ({conf:.0f}% confidence) because:")
        for r in reasons:
            print("   -", r)
        print("Suggestion: water the plant and shade it from strong heat.")
    else:
        print(f"No water stress detected ({conf:.0f}% confidence).")
        print(f"Soil {soil:.0f}%, temperature {temp:.0f} C, humidity {hum:.0f}% and the leaf look OK.")
        if reasons:
            print("Note:", "; ".join(reasons))
    print("=" * 55)


# ------------------------- 5. user input screen ------------------------------
def first_uploaded_file(upload_widget):
    value = upload_widget.value
    if isinstance(value, dict):                      # ipywidgets 7
        for name, item in value.items():
            return name, bytes(item["content"])
    else:                                            # ipywidgets 8
        for item in value:
            return item["name"], bytes(item["content"])
    return None, None


def image_from_bytes(data):
    im = Image.open(io.BytesIO(data)).convert("RGB").resize((IMG, IMG))
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0


def ask_number(question, low, high):
    while True:
        try:
            v = float(input(question).strip())
        except ValueError:
            print("  Please type a number, for example 25")
            continue
        if low <= v <= high:
            return v
        print(f"  Please type a value between {low} and {high}")


def typed_mode():
    while True:
        path = input("\nPhoto path (or q to quit): ").strip()
        if path.lower() == "q":
            break
        try:
            image = load_image(path)
        except Exception as err:
            print("  Could not open that photo:", err)
            continue
        soil = ask_number("Soil moisture (0-100 %): ", 0, 100)
        temp = ask_number("Temperature (-10 to 60 C): ", -10, 60)
        hum = ask_number("Humidity (0-100 %): ", 0, 100)
        check_plant(image, soil, temp, hum)


try:
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    uploader = widgets.FileUpload(accept="image/*", multiple=False, description="Upload leaf photo")
    style = {"description_width": "130px"}
    w_soil = widgets.BoundedFloatText(value=40, min=0, max=100, description="Soil moisture %", style=style)
    w_temp = widgets.BoundedFloatText(value=25, min=-10, max=60, description="Temperature C", style=style)
    w_hum = widgets.BoundedFloatText(value=50, min=0, max=100, description="Humidity %", style=style)
    button = widgets.Button(description="Check plant", button_style="success")
    out = widgets.Output()

    def on_click(_):
        with out:
            clear_output()
            name, data = first_uploaded_file(uploader)
            if data is None:
                print("Please upload a leaf photo first.")
                return
            try:
                image = image_from_bytes(data)
            except Exception as err:
                print("Could not read that image:", err)
                return
            check_plant(image, w_soil.value, w_temp.value, w_hum.value)

    button.on_click(on_click)
    print("\n1) Upload a leaf photo   2) Enter the 3 sensor values   3) Click 'Check plant'")
    display(uploader, w_soil, w_temp, w_hum, button, out)
except ImportError:
    typed_mode()
