"""DisasterSight engine: finds buildings in a before photo, then grades each one.

Everything here is a copy of what was done in training (same crops, same
normalisation, same model code), only moved to CPU for the website.
"""
import io
import json
import os
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from torchvision import models, transforms

import segmentation_models_pytorch as smp

REPO = "ShrutiBhatt06/DisasterSight"   # GitHub repo that holds the Release with the models
RELEASE = "v1"                         # name (tag) of that Release
MODEL_DIR = os.environ.get("DS_MODEL_DIR", "models")
MODEL_FILES = ["close_model.pt", "wide_model.pt", "building_finder.2.pt"]

LEVELS = ["No damage", "Minor", "Major", "Destroyed"]
COLORS = np.array([[61, 220, 132], [255, 210, 63], [255, 138, 61], [255, 59, 48]], dtype=np.uint8)
MAX_BUILDINGS = 1000   # safety limit so a huge scene cannot run forever on a free CPU

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
to_numbers = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN.tolist(), STD.tolist())])

torch.set_num_threads(max(1, os.cpu_count() or 1))


# ---------- models ----------
class ConvNeXtDamage(nn.Module):
    """Reads the before crop and the after crop, then decides the damage level."""

    def __init__(self):
        super().__init__()
        net = models.convnext_tiny()
        net.classifier[2] = nn.Identity()
        self.eyes = net
        self.decide = nn.Sequential(
            nn.Linear(768 * 3, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 4))

    def forward(self, before, after):
        a, b = self.eyes(before), self.eyes(after)
        return self.decide(torch.cat([a, b, b - a], dim=1))


def _download(name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        url = f"https://github.com/{REPO}/releases/download/{RELEASE}/{name}"
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def _float_state(path):
    state = torch.load(path, map_location="cpu")
    return {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}


def load_models():
    """Download (first time only) and load the three models. Returns (close, wide, finder)."""
    close_path, wide_path, finder_path = [_download(n) for n in MODEL_FILES]
    close, wide = ConvNeXtDamage(), ConvNeXtDamage()
    close.load_state_dict(_float_state(close_path))
    wide.load_state_dict(_float_state(wide_path))
    finder = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    finder.load_state_dict(_float_state(finder_path))
    return close.eval(), wide.eval(), finder.eval()


def load_settings(path="app_settings.json"):
    with open(path) as f:
        return json.load(f)


# ---------- step 1: find the buildings ----------
def grow_labels(labels, distance):
    """Grow every building outwards by `distance` pixels (undoes the training shrink)."""
    if distance <= 0:
        return labels
    dist, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    out = labels.copy()
    near = (labels == 0) & (dist <= distance)
    out[near] = labels[iy[near], ix[near]]
    return out


def find_buildings(photo, finder, settings):
    """Returns a label picture: 0 = no building, 1..N = building number."""
    arr = (np.asarray(photo, dtype=np.float32) / 255 - MEAN) / STD
    h, w = arr.shape[:2]
    arr = np.pad(arr, ((0, (-h) % 32), (0, (-w) % 32), (0, 0)), mode="reflect")
    x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        p = torch.sigmoid(finder(x))
        p += torch.sigmoid(finder(x.flip(3))).flip(3)
        p += torch.sigmoid(finder(x.flip(2))).flip(2)
    prob = (p / 3)[0, 0].numpy()[:h, :w]

    blobs, _ = ndimage.label(prob > settings["building_cutoff"])
    sizes = np.bincount(blobs.ravel())
    specks = np.nonzero(sizes < 10)[0]
    blobs[np.isin(blobs, specks[specks > 0])] = 0
    return grow_labels(blobs, settings["grow_back_pixels"])


def boxes_from_labels(labels):
    """One (left, top, right, bottom) box per building, biggest buildings first."""
    ids, boxes = [], []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is not None:
            ids.append(i)
            boxes.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    order = sorted(range(len(ids)), key=lambda k: -(boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1]))
    order = order[:MAX_BUILDINGS]
    return [ids[k] for k in order], [boxes[k] for k in order]


# ---------- step 2: grade each building ----------
def _crop(photo, box, margin):
    left, top, right, bottom = box
    piece = photo.crop((left - margin, top - margin, right + margin, bottom + margin)).resize((128, 128))
    buffer = io.BytesIO()
    piece.save(buffer, format="JPEG", quality=95)     # same JPEG round trip as in training
    return to_numbers(Image.open(buffer))


def damage_probs(before, after, boxes, close, wide, wide_share, progress=None):
    """Probability of each of the 4 damage levels for every building."""
    out = []
    for i in range(0, len(boxes), 32):
        chunk = boxes[i:i + 32]
        views = []
        for net, margin in ((close, 10), (wide, 32)):
            b = torch.stack([_crop(before, x, margin) for x in chunk])
            a = torch.stack([_crop(after, x, margin) for x in chunk])
            with torch.no_grad():
                views.append(torch.softmax(net(b, a), 1))
        out.append((1 - wide_share) * views[0] + wide_share * views[1])
        if progress:
            progress(min(1.0, (i + 32) / len(boxes)))
    return torch.cat(out).numpy() if out else np.zeros((0, 4), dtype=np.float32)


def apply_mode(probs, boost):
    """Turn probabilities into a damage level; `boost` multiplies the 'no damage' chance."""
    p = probs.copy()
    if len(p):
        p[:, 0] *= boost
        p /= p.sum(1, keepdims=True)
    return p.argmax(1), p.max(1)


# ---------- results ----------
def zone_table(boxes, levels, width, height, grid=4):
    rows = {}
    for (l, t, r, b), lv in zip(boxes, levels):
        col = min(int((l + r) / 2 / (width / grid)), grid - 1)
        row = min(int((t + b) / 2 / (height / grid)), grid - 1)
        rows.setdefault((row, col), [0, 0, 0, 0])[lv] += 1
    table = [{"Zone": f"{'ABCD'[row]}{col + 1}", "Destroyed": n[3], "Major": n[2], "Minor": n[1],
              "No damage": n[0], "Score": 3 * n[3] + 2 * n[2] + n[1]} for (row, col), n in rows.items()]
    cols = ["Zone", "Destroyed", "Major", "Minor", "No damage", "Score"]
    df = pd.DataFrame(table, columns=cols).sort_values("Score", ascending=False).reset_index(drop=True)
    df.index += 1
    df.index.name = "Priority"
    return df


def draw_damage_map(after, labels, ids, levels, conf, low_conf=0.5, grid=4):
    """After photo with every building coloured by damage, a grid and zone names."""
    img = np.asarray(after).copy()
    level_of = np.full(labels.max() + 1, -1, dtype=np.int16)
    level_of[ids] = levels
    lv = level_of[labels]
    paint = lv >= 0
    img[paint] = (0.45 * img[paint] + 0.55 * COLORS[lv[paint]]).astype(np.uint8)

    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    edge[1:, :] |= labels[:-1, :] != labels[1:, :]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:, 1:] |= labels[:, :-1] != labels[:, 1:]
    edge &= paint
    img[edge] = COLORS[lv[edge]]

    unsure = np.zeros(len(level_of), dtype=bool)
    if len(ids):
        unsure[np.array(ids)[np.asarray(conf) < low_conf]] = True
    img[edge & unsure[labels]] = (255, 255, 255)        # white outline = needs a human check

    out = Image.fromarray(img)
    draw = ImageDraw.Draw(out, "RGBA")
    h, w = labels.shape
    try:
        font = ImageFont.load_default(size=max(14, w // 45))
    except TypeError:
        font = ImageFont.load_default()
    for g in range(1, grid):
        draw.line([(g * w / grid, 0), (g * w / grid, h)], fill=(255, 255, 255, 110), width=1)
        draw.line([(0, g * h / grid), (w, g * h / grid)], fill=(255, 255, 255, 110), width=1)
    for row in range(grid):
        for col in range(grid):
            draw.text((col * w / grid + 6, row * h / grid + 4), f"{'ABCD'[row]}{col + 1}",
                      fill=(255, 255, 255, 230), font=font)
    return out
