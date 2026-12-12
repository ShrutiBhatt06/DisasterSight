# DisasterSight

**Satellite damage assessment. Give it a photo from before a disaster and one from after. It finds every building, grades the damage on each one, and ranks the zones that should be reached first.**

Live app: https://disastersight.streamlit.app/

---

## What it does

1. You choose a sample scene or upload your own **before** and **after** satellite photos of the same place.
2. **Step 1, find the buildings.** A segmentation model looks at the before photo and outlines every building it can find.
3. **Step 2, grade the damage.** For each building, two models compare the before crop with the after crop and pick one of four levels: **no damage, minor, major, destroyed**.
4. The app draws a **damage map** (every building coloured by level), splits the photo into a **4 x 4 grid of zones (A1 to D4)** and **ranks the zones** by a damage score, so rescue teams know where to go first.
5. You can slide between the before and after photo, download the map as a PNG and the zone ranking as a CSV.

## Features

- Upload your own before/after photos, or try the built-in sample scenes.
- Two modes: **Balanced** (fewest false alarms) and **Rescue** (marks more buildings as damaged, so fewer are missed, but with more false alarms).
- Before/after slider with a colour bar showing how many buildings are in each damage level.
- A white outline on the map marks buildings where the model is unsure and a person should check.
- Zone ranking: 3 points per destroyed building, 2 per major, 1 per minor.
- Downloads: damage map (PNG) and rescue priority table (CSV).

## How it works

```
before photo ──► building finder (U-Net, ResNet34) ──► building outlines
                                                            │
before + after crops of each building ──► two damage models (ConvNeXt-Tiny) ──► damage level
                                                            │
                          damage per building ──► damage map + zone ranking
```

| Part | What it is |
|---|---|
| Building finder | U-Net with a ResNet34 encoder. Predictions are averaged over 3 views (normal, flipped left-right, flipped up-down), thresholded at 0.7, tiny specks removed, and every building grown back by 3 pixels (the model was trained on slightly shrunk masks). |
| Damage models | Two Siamese ConvNeXt-Tiny networks. Each reads the before crop and the after crop, and decides from both features and their difference. One sees a **close** crop of the building (10 px margin), the other a **wide** crop (32 px margin) for context. Their probabilities are averaged 50/50. |
| Modes | The "no damage" probability is multiplied by 5 in Balanced mode and by 1 in Rescue mode before picking the highest level. |
| Zones | The photo is split into a 4 x 4 grid. Each building belongs to the zone holding its centre. |

## How well it works

Measured on photos the models never saw during training (xBD test split).

**Grading damage** (53,850 test buildings whose positions were given):

| | Result |
|---|---|
| Buildings graded correctly | 89.9% |
| Macro F1 (all four levels counted equally) | 0.778 |
| F1 per level | no damage 0.956, minor 0.629, major 0.688, destroyed 0.840 |

Minor damage is the hardest level to tell apart.

**Finding buildings** (933 test scenes, 54,858 buildings):

| Match rule | Precision | Recall | F1 |
|---|---|---|---|
| Strict (overlap above 0.5) | 0.638 | 0.551 | 0.591 |
| Looser (overlap above 0.3) | 0.753 | 0.670 | 0.709 |

By building size, the finder found about 69% of large buildings, 41% of medium ones and 21% of small ones. So on a new photo the app grades most large buildings but misses many small ones.

## Limitations (please read)

- It does **not** say what kind of disaster happened. It only compares before and after.
- It only sees roofs from above. A building that collapsed straight down can look almost unchanged.
- It misses many small buildings (see the numbers above).
- Rescue mode accuracy was not measured separately.
- The "Severe / Heavy / Moderate / Light" stamp and the zone score weights are simple rules chosen for this project, not an official standard.
- It works best on photos like the training data: about 0.5 metres per pixel, around 1024 x 1024 pixels, the same place and angle before and after. Bigger photos are shrunk to 1024 pixels.
- It is a **planning aid, not a final verdict**. It must never replace people on the ground.

## Tech stack

Python, PyTorch, torchvision, segmentation-models-pytorch, SciPy, NumPy, pandas, Pillow, Streamlit. Models were trained on Kaggle. The website runs on Streamlit Community Cloud (CPU only, so an analysis can take a minute or two).

## Project files

| File | Purpose |
|---|---|
| `app.py` | The website: layout, buttons, results, downloads. |
| `engine.py` | The model code: loading models, finding buildings, grading damage, zone ranking, drawing the map. |
| `app_settings.json` | The tuned numbers (mode boosts, 50/50 mix, 0.7 cutoff, 3 px grow-back). |
| `requirements.txt` | Python packages the website needs (CPU version of PyTorch). |
| `.streamlit/config.toml` | Dark red and black theme and the upload limit. |
| `samples/` | Sample before/after photos. |

The three model files (`close_model.pt`, `wide_model.pt`, `building_finder.2.pt`) are too big for the repository, so they are attached to this repository's **Release v1** and downloaded automatically the first time the app starts.

## Run it on your own computer

```bash
git clone https://github.com/ShrutiBhatt06/DisasterSight.git
cd DisasterSight
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads about 160 MB of models.

## Data and licence

The models were trained on the **xBD dataset** (xView2), which is licensed **CC BY-NC-SA**. Because of that, this project is for **learning and research, not commercial use**.

## Author

Built by **Shruti Bhatt** ([ShrutiBhatt06](https://github.com/ShrutiBhatt06)).
