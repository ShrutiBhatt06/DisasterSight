import base64
import glob
import io
import os

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import engine

st.set_page_config(page_title="DisasterSight", page_icon=None, layout="wide")

# ---------- look and feel ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Outfit', sans-serif; }
.stApp { background: #0F0D0D; color: #F2EDE6; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1080px; padding-top: 0.5rem; padding-bottom: 3rem; }
.hazard { height: 10px; margin: 0 0 18px 0;
  background: repeating-linear-gradient(-60deg, #E0301E 0 12px, #0F0D0D 12px 24px); }
.brand { font-size: 26px; font-weight: 700; letter-spacing: -0.01em; margin: 4px 0 8px; }
.brand span { color: #E0301E; }
.kicker { font-size: 12px; letter-spacing: .14em; color: #E0301E; font-weight: 500; text-transform: uppercase; }
.bignum { font-weight: 700; font-size: clamp(80px, 14vw, 140px); line-height: .95; letter-spacing: -.05em; color: #E0301E; }
.sub { font-size: 20px; font-weight: 500; line-height: 1.25; margin: 6px 0 16px; max-width: 300px; }
.muted { color: #9A918A; font-size: 13px; }
.bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; max-width: 300px; }
.stamp { display: inline-block; border: 3px solid #E0301E; outline: 1px solid #E0301E; outline-offset: 3px;
  color: #E0301E; font-weight: 700; font-size: 18px; letter-spacing: .16em; text-transform: uppercase;
  padding: 2px 12px; border-radius: 3px; transform: rotate(-6deg);
  animation: thud .55s cubic-bezier(.2,1.3,.4,1) both; }
@keyframes thud { 0% { transform: rotate(-6deg) scale(1.8); opacity: 0; }
  55% { transform: rotate(-6deg) scale(.95); opacity: 1; } 100% { transform: rotate(-6deg) scale(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .stamp { animation: none; } }
.prints { position: relative; height: 290px; }
.print { position: absolute; background: #EDE7DD; padding: 7px 7px 26px; border-radius: 2px; }
.print img { width: 100%; display: block; }
.print span { position: absolute; left: 0; right: 0; bottom: 5px; text-align: center; font-size: 12px;
  font-weight: 500; letter-spacing: .1em; color: #2A2420; }
.tape { position: absolute; left: 50%; top: -9px; width: 54px; height: 16px; margin-left: -27px;
  background: rgba(224,48,30,.85); }
.zonename { font-weight: 700; font-size: 28px; line-height: 1.1; }
.rule { border-top: 1px solid #2E2927; margin: 22px 0 14px; }
div.stButton > button, div.stDownloadButton > button { border-radius: 999px; font-weight: 700; border: 1.5px solid #F2EDE6; }
div.stButton > button[kind="primary"] { background: #E0301E; border-color: #E0301E; color: #fff; padding: .5rem 1.6rem; }
button[data-baseweb="tab"] { font-size: 16px; font-weight: 500; }
[data-testid="stFileUploaderDropzone"] { background: #1A1615; border: 1.5px dashed #5A4F4A; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SAMPLE_NAMES = {"palu-tsunami": "Palu tsunami", "hurricane-michael": "Hurricane Michael",
                "santa-rosa-wildfire": "Santa Rosa wildfire"}
DAMAGE_HEX = ["#3DDC84", "#FFD23F", "#FF8A3D", "#FF3B30"]


# ---------- helpers ----------
@st.cache_resource(show_spinner="Loading the models. The first visit takes about a minute.")
def get_models():
    return engine.load_models()


@st.cache_data
def get_settings():
    return engine.load_settings()


def prep(image, size=None):
    image = image.convert("RGB")
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.LANCZOS)
    if size and image.size != size:
        image = image.resize(size, Image.LANCZOS)
    return image


def b64(image, max_side=900, quality=85):
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode()


def samples():
    found = {}
    for path in sorted(glob.glob("samples/*_pre.jpg")):
        key = os.path.basename(path)[:-len("_pre.jpg")]
        pretty = SAMPLE_NAMES.get(key.rsplit("_", 1)[0], key)
        found[pretty] = key
    return found


def show_html(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def compare_slider(before_img, after_img):
    w, h = before_img.size
    html = f"""
    <style>
    body {{ margin:0; background:transparent; font-family: sans-serif; }}
    .c {{ position:relative; width:100%; max-width:{int(640 * w / h)}px; aspect-ratio:{w}/{h}; margin:auto;
         overflow:hidden; border-radius:6px; }}
    .c img {{ position:absolute; inset:0; width:100%; height:100%; }}
    #b {{ clip-path: inset(0 50% 0 0); }}
    #l {{ position:absolute; top:0; bottom:0; left:50%; width:3px; background:#fff; margin-left:-1px; }}
    #r {{ position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0; }}
    .t {{ position:absolute; top:10px; background:#fff; color:#111; border-radius:999px; padding:3px 12px;
         font-size:13px; font-weight:600; }}
    </style>
    <div class="c">
      <img src="data:image/jpeg;base64,{b64(after_img)}">
      <img id="b" src="data:image/jpeg;base64,{b64(before_img)}">
      <div id="l"></div>
      <span class="t" style="left:10px">Before</span>
      <span class="t" style="right:10px">After, damage found</span>
      <input id="r" type="range" min="0" max="100" value="50">
    </div>
    <script>
    const r = document.getElementById('r'), b = document.getElementById('b'), l = document.getElementById('l');
    r.addEventListener('input', () => {{ b.style.clipPath = 'inset(0 ' + (100 - r.value) + '% 0 0)'; l.style.left = r.value + '%'; }});
    </script>
    """
    show_html(html, 670)


def severity(counts):
    total = max(counts.sum(), 1)
    share = (counts[3] + counts[2]) / total
    if share >= 0.40:
        return "Severe"
    if share >= 0.15:
        return "Heavy"
    if share >= 0.05:
        return "Moderate"
    return "Light"


def run_analysis(before, after, name):
    close, wide, finder = get_models()
    settings = get_settings()
    bar = st.progress(0.0, text="Step 1 of 2: finding buildings in the before photo...")
    labels = engine.find_buildings(before, finder, settings)
    ids, boxes = engine.boxes_from_labels(labels)
    if not ids:
        bar.empty()
        return {"name": name, "none": True}
    bar.progress(0.15, text=f"Step 2 of 2: grading {len(ids)} buildings...")
    probs = engine.damage_probs(
        before, after, boxes, close, wide, settings["wide_share"],
        progress=lambda f: bar.progress(0.15 + 0.85 * f, text=f"Step 2 of 2: grading {len(ids)} buildings..."))
    bar.empty()
    return {"name": name, "none": False, "labels": labels, "ids": ids, "boxes": boxes, "probs": probs,
            "before": before, "after": after}


def show_results(r, settings, mode):
    boost = settings["balanced_no_damage_boost"] if mode == "Balanced" else settings["rescue_no_damage_boost"]
    levels, conf = engine.apply_mode(r["probs"], boost)
    counts = np.bincount(levels, minlength=4)
    total = int(counts.sum())
    w, h = r["after"].size
    table = engine.zone_table(r["boxes"], levels, w, h)
    damage_map = engine.draw_damage_map(r["after"], r["labels"], r["ids"], levels, conf)
    unsure = int((conf < 0.5).sum())

    pct = [100 * c / total for c in counts]
    bar = "".join(f'<i style="width:{p:.1f}%;background:{c}"></i>' for p, c in zip(pct, DAMAGE_HEX))
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        st.markdown(
            f'<div class="kicker">{r["name"]}, {mode} mode</div>'
            f'<div class="bignum">{counts[3]}</div>'
            f'<div class="sub">buildings destroyed out of {total} found</div>'
            f'<div class="bar">{bar}</div>'
            f'<div class="muted" style="margin-top:8px">{counts[0]} no damage, {counts[1]} minor, {counts[2]} major'
            f'{f", {unsure} need a human check" if unsure else ""}</div>',
            unsafe_allow_html=True)
    with right:
        st.markdown(
            f'<div style="text-align:right"><span class="stamp">{severity(counts)}</span></div>'
            f'<div class="prints">'
            f'<div class="print" style="left:0;top:34px;width:44%;transform:rotate(-5deg)"><div class="tape"></div>'
            f'<img src="data:image/jpeg;base64,{b64(r["before"], 420)}"><span>BEFORE</span></div>'
            f'<div class="print" style="left:34%;top:0;width:50%;transform:rotate(3deg)"><div class="tape" style="transform:rotate(4deg)"></div>'
            f'<img src="data:image/jpeg;base64,{b64(damage_map, 420)}"><span>AFTER, DAMAGE FOUND</span></div>'
            f'</div>', unsafe_allow_html=True)

    st.markdown('<div class="rule"></div><div class="kicker">Slide to compare</div>', unsafe_allow_html=True)
    compare_slider(r["before"], damage_map)
    st.markdown('<div class="muted">Colours: <span style="color:#3DDC84">no damage</span>, '
                '<span style="color:#FFD23F">minor</span>, <span style="color:#FF8A3D">major</span>, '
                '<span style="color:#FF3B30">destroyed</span>. A white outline means the model is unsure '
                'and a person should check. Grid letters A to D and numbers 1 to 4 name the zones.</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="rule"></div><div class="kicker">Rescue first</div>', unsafe_allow_html=True)
    top = table.head(3).reset_index()
    cols = st.columns(3)
    for col, (_, row), colour in zip(cols, top.iterrows(), ["#FF3B30", "#FF3B30", "#FF8A3D"]):
        with col:
            st.markdown(f'<div class="muted">PRIORITY {int(row["Priority"])}</div>'
                        f'<div class="zonename" style="color:{colour}">Zone {row["Zone"]}</div>'
                        f'<div class="muted">score {int(row["Score"])}, {int(row["Destroyed"])} destroyed</div>',
                        unsafe_allow_html=True)

    buffer = io.BytesIO()
    damage_map.save(buffer, format="PNG")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download map (PNG)", buffer.getvalue(), "damage_map.png", "image/png")
    d2.download_button("Download table (CSV)", table.to_csv().encode(), "rescue_priority.csv", "text/csv")
    st.session_state["table"] = table
    st.caption(f"The finder found {total} buildings. In our tests it finds about 55% of buildings, "
               "and it misses small ones most often (see the About tab).")


# ---------- page ----------
st.markdown('<div class="hazard"></div><div class="brand">Disaster<span>Sight</span></div>', unsafe_allow_html=True)
tab_analyse, tab_rescue, tab_about = st.tabs(["Analyse", "Rescue list", "About"])
settings = get_settings()

with tab_analyse:
    st.markdown("Compare a satellite photo from before a disaster with one from after. "
                "DisasterSight finds the buildings and grades the damage on each one.")
    source = st.radio("Photos", ["Sample scene", "Upload my own"], horizontal=True, label_visibility="collapsed")
    before_img = after_img = None
    scene_name = ""
    if source == "Sample scene":
        found = samples()
        if found:
            scene_name = st.selectbox("Scene", list(found))
            key = found[scene_name]
            before_img = Image.open(f"samples/{key}_pre.jpg")
            after_img = Image.open(f"samples/{key}_post.jpg")
        else:
            st.warning("No sample scenes were found in the app folder.")
    else:
        c1, c2 = st.columns(2)
        f1 = c1.file_uploader("Before photo", type=["png", "jpg", "jpeg"])
        f2 = c2.file_uploader("After photo (same place)", type=["png", "jpg", "jpeg"])
        if f1 and f2:
            scene_name = "Your photos"
            before_img, after_img = Image.open(f1), Image.open(f2)
    mode = st.radio("Mode", ["Balanced", "Rescue"], horizontal=True,
                    help="Balanced gives the fewest false alarms. Rescue marks more buildings as damaged, "
                         "so fewer are missed but there are more false alarms.")
    go = st.button("Analyse damage", type="primary", disabled=before_img is None)

    if go and before_img is not None:
        before = prep(before_img)
        after = prep(after_img, size=before.size)
        if after_img.size != before_img.size:
            st.info("The two photos had different sizes, so the after photo was stretched to match the before photo.")
        st.session_state["result"] = run_analysis(before, after, scene_name)

    result = st.session_state.get("result")
    if result is not None:
        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        if result["none"]:
            st.warning("No buildings were found in the before photo. Try a clearer satellite photo.")
        else:
            show_results(result, settings, mode)

with tab_rescue:
    table = st.session_state.get("table")
    if table is None:
        st.info("Run an analysis first. The zones that need help first will be listed here.")
    else:
        st.markdown("Zones are ranked by a score: 3 points per destroyed building, 2 per major, 1 per minor.")
        st.dataframe(table)

with tab_about:
    st.markdown("""
**What it does.** You give it a satellite photo from before a disaster and one from after. It finds the
buildings in the before photo, then grades each one as no damage, minor, major or destroyed. It then
groups the damage into a 4 by 4 grid and ranks the zones that need help first.

**What it does not do.** It does not say what kind of disaster happened. It only sees roofs from above, so a
building that collapsed straight down can look almost unchanged. It is a planning aid, not a final verdict,
and it should never replace people on the ground.

**How well it works (measured on photos the models never saw)**
- Grading damage: 89.9% of buildings graded correctly, on 53,850 test buildings whose positions were given.
  Averaged evenly across the four levels, the F1 score is 0.778. Minor damage is the hardest level (F1 0.629).
- Finding buildings: on 54,858 test buildings, the finder found 55% with a strict match (F1 0.591) and
  F1 0.709 with a looser match. It finds 69% of large buildings, 41% of medium ones and 21% of small ones.
  So on a new photo, the app grades most large buildings but misses many small ones.
- Rescue mode marks more buildings as damaged. We have not measured its accuracy separately.

**Best results.** Photos like the training data: about 0.5 metres per pixel, around 1024 by 1024 pixels, and the
same place photographed from the same angle before and after. Bigger photos are shrunk to 1024 pixels.

**Data and licence.** Trained on the xBD dataset (xView2), licensed CC BY-NC-SA, so this app is for
learning and research, not commercial use.

Built by Shruti Bhatt.
""")
