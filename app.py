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
.block-container { max-width: 1080px; padding-top: 1.2rem; padding-bottom: 3rem; }

/* logo: all white, with a small red square in front */
.brand { font-size: 26px; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 6px; display: flex; align-items: center; gap: 9px; }
.brand i { display: inline-block; width: 14px; height: 14px; background: #E0301E; transform: rotate(45deg); }

.kicker { font-size: 12px; letter-spacing: .14em; color: #E0301E; font-weight: 500; text-transform: uppercase; }
.label { font-size: 12px; letter-spacing: .14em; color: #9A918A; font-weight: 500; text-transform: uppercase; margin: 22px 0 8px; }
.muted { color: #9A918A; font-size: 13px; }

/* headline: every word white. The first line is an outline (border) only. */
.hero-h { font-weight: 700; font-size: clamp(44px, 6.4vw, 78px); line-height: 1.02; letter-spacing: -.02em;
  color: #F2EDE6; margin: 12px 0 16px; }
.hero-h .outline { display: block; color: #0F0D0D; -webkit-text-stroke: 4px #F2EDE6; paint-order: stroke fill; }
.hero-p { font-size: 16px; line-height: 1.45; color: #CFC7BF; max-width: 440px; margin-bottom: 18px; }
.stats { display: flex; gap: 34px; margin-top: 18px; }
.stats b { display: block; font-size: 30px; font-weight: 700; line-height: 1; }
.stats span { font-size: 12px; color: #9A918A; }

/* photo prints */
.prints { position: relative; height: 350px; margin-top: 18px; }
.print { position: absolute; background: #EDE7DD; padding: 7px 7px 26px; border-radius: 2px; box-shadow: 0 10px 24px rgba(0,0,0,.5); }
.print img { width: 100%; display: block; }
.print span { position: absolute; left: 0; right: 0; bottom: 5px; text-align: center; font-size: 12px;
  font-weight: 500; letter-spacing: .1em; color: #2A2420; }
.tape { position: absolute; left: 50%; top: -9px; width: 54px; height: 16px; margin-left: -27px;
  background: rgba(224,48,30,.85); }

/* sample scene cards */
.card { position: relative; border-radius: 10px; overflow: hidden; border: 2px solid #2E2927; margin-bottom: 8px; }
.card.sel { border-color: #E0301E; }
.card img { width: 100%; height: 130px; object-fit: cover; display: block; }
.card b { position: absolute; left: 8px; bottom: 8px; background: rgba(15,13,13,.85); padding: 2px 9px;
  border-radius: 6px; font-size: 12px; font-weight: 500; }

/* results */
.bignum { font-weight: 700; font-size: clamp(80px, 14vw, 140px); line-height: .95; letter-spacing: -.05em; color: #E0301E; }
.sub { font-size: 20px; font-weight: 500; line-height: 1.25; margin: 6px 0 16px; max-width: 300px; }
.bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; max-width: 300px; }
.stamp { display: inline-block; border: 3px solid #E0301E; outline: 1px solid #E0301E; outline-offset: 3px;
  color: #E0301E; font-weight: 700; font-size: 18px; letter-spacing: .16em; text-transform: uppercase;
  padding: 2px 12px; border-radius: 3px; transform: rotate(-6deg);
  animation: thud .55s cubic-bezier(.2,1.3,.4,1) both; }
@keyframes thud { 0% { transform: rotate(-6deg) scale(1.8); opacity: 0; }
  55% { transform: rotate(-6deg) scale(.95); opacity: 1; } 100% { transform: rotate(-6deg) scale(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .stamp { animation: none; } }
.zonename { font-weight: 700; font-size: 28px; line-height: 1.1; }
.rule { border-top: 1px solid #2E2927; margin: 22px 0 14px; }

/* buttons: outline pills by default, solid red and bulgy for the main ones */
div.stElementContainer:has(button), div.stButton, div.stDownloadButton { width: 100% !important; }
div.stButton > button, div.stDownloadButton > button { width: 100%; border-radius: 999px; font-weight: 700; }
div.stButton > button[kind="secondary"], div.stButton > button[data-testid="stBaseButton-secondary"] {
  background: transparent; color: #F2EDE6; border: 1.5px solid #F2EDE6; }
div.stButton > button[kind="secondary"]:hover, div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
  border-color: #E0301E; color: #fff; }
div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"],
div.stDownloadButton > button {
  background: #E0301E; color: #fff; border: none; padding: .8rem 1.6rem; font-size: 18px;
  box-shadow: 0 6px 0 #8F1A10, 0 12px 22px rgba(224,48,30,.40);
  transition: transform .08s, box-shadow .08s, background .15s; }
div.stButton > button[kind="primary"]:hover, div.stButton > button[data-testid="stBaseButton-primary"]:hover,
div.stDownloadButton > button:hover { background: #F03C28; color: #fff; transform: translateY(-2px);
  box-shadow: 0 8px 0 #8F1A10, 0 16px 26px rgba(224,48,30,.45); }
div.stButton > button[kind="primary"]:active, div.stButton > button[data-testid="stBaseButton-primary"]:active,
div.stDownloadButton > button:active { transform: translateY(5px); box-shadow: 0 1px 0 #8F1A10; }
div.stButton > button[kind="primary"]:disabled, div.stButton > button[data-testid="stBaseButton-primary"]:disabled {
  opacity: .35; box-shadow: none; }
div.stButton > button[kind="primary"] *, div.stButton > button[data-testid="stBaseButton-primary"] *,
div.stDownloadButton > button * { color: #fff !important; }

button[data-baseweb="tab"] { font-size: 16px; font-weight: 500; }
[data-testid="stFileUploaderDropzone"] { background: #1A1615; border: 1.5px dashed #5A4F4A; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SAMPLE_NAMES = {"palu-tsunami": "Palu tsunami", "hurricane-michael": "Hurricane Michael",
                "santa-rosa-wildfire": "Santa Rosa wildfire"}
DAMAGE_HEX = ["#3DDC84", "#FFD23F", "#FF8A3D", "#FF3B30"]
DAMAGE_NAMES = ["No damage", "Minor", "Major", "Destroyed"]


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


@st.cache_data
def sample_photo(key, which, max_side):
    return b64(Image.open(f"samples/{key}_{which}.jpg"), max_side)


def show_html(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def compare_slider(before_img, after_img, counts):
    """Before/after slider with a colour bar (the legend) standing beside the photo."""
    w, h = before_img.size
    total = max(int(sum(counts)), 1)
    order = [3, 2, 1, 0]  # top to bottom: destroyed first
    segments = "".join(
        f'<i style="flex:{max(int(counts[i]), total * 0.03)};background:{DAMAGE_HEX[i]}"></i>' for i in order)
    names = "".join(
        f'<div class="lg"><b style="background:{DAMAGE_HEX[i]}"></b><span>{DAMAGE_NAMES[i]}</span>'
        f'<em>{int(counts[i])}</em></div>' for i in order)
    html = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700&display=swap');
    body {{ margin:0; background:transparent; font-family:'Outfit', sans-serif; color:#F2EDE6; }}
    .row {{ display:flex; gap:18px; align-items:stretch; justify-content:center; }}
    .legend {{ display:flex; gap:12px; flex:0 0 auto; }}
    .vbar {{ width:22px; display:flex; flex-direction:column; gap:2px; border-radius:11px; overflow:hidden; }}
    .vbar i {{ display:block; }}
    .names {{ display:flex; flex-direction:column; gap:14px; padding-top:2px; }}
    .lg {{ display:grid; grid-template-columns:12px auto; column-gap:8px; align-items:center; }}
    .lg b {{ width:12px; height:12px; border-radius:50%; grid-row:span 2; }}
    .lg span {{ font-size:13px; color:#CFC7BF; }}
    .lg em {{ font-style:normal; font-size:24px; font-weight:700; line-height:1.1; }}
    .c {{ position:relative; flex:1 1 auto; max-width:{int(640 * w / h)}px; aspect-ratio:{w}/{h};
         overflow:hidden; border-radius:6px; }}
    .c img {{ position:absolute; inset:0; width:100%; height:100%; }}
    #b {{ clip-path: inset(0 50% 0 0); }}
    #l {{ position:absolute; top:0; bottom:0; left:50%; width:3px; background:#fff; margin-left:-1px; }}
    #r {{ position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0; }}
    .t {{ position:absolute; top:10px; background:#fff; color:#111; border-radius:999px; padding:3px 12px;
         font-size:13px; font-weight:600; }}
    </style>
    <div class="row">
      <div class="legend"><div class="vbar">{segments}</div><div class="names">{names}</div></div>
      <div class="c">
        <img src="data:image/jpeg;base64,{b64(after_img)}">
        <img id="b" src="data:image/jpeg;base64,{b64(before_img)}">
        <div id="l"></div>
        <span class="t" style="left:10px">Before</span>
        <span class="t" style="right:10px">After, damage found</span>
        <input id="r" type="range" min="0" max="100" value="50">
      </div>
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
            f'<div class="prints" style="height:290px">'
            f'<div class="print" style="left:0;top:34px;width:44%;transform:rotate(-5deg)"><div class="tape"></div>'
            f'<img src="data:image/jpeg;base64,{b64(r["before"], 420)}"><span>BEFORE</span></div>'
            f'<div class="print" style="left:34%;top:0;width:50%;transform:rotate(3deg)"><div class="tape" style="transform:rotate(4deg)"></div>'
            f'<img src="data:image/jpeg;base64,{b64(damage_map, 420)}"><span>AFTER, DAMAGE FOUND</span></div>'
            f'</div>', unsafe_allow_html=True)

    st.markdown('<div class="rule"></div><div class="kicker">Slide to compare</div>', unsafe_allow_html=True)
    compare_slider(r["before"], damage_map, counts)
    st.markdown('<div class="muted">A white outline on a building means the model is unsure and a person '
                'should check it. Grid letters A to D and numbers 1 to 4 name the zones.</div>',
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

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    buffer = io.BytesIO()
    damage_map.save(buffer, format="PNG")
    d1, d2 = st.columns(2, gap="large")
    d1.download_button("Download map (PNG)", buffer.getvalue(), "damage_map.png", "image/png",
                       icon=":material/download:")
    d2.download_button("Download table (CSV)", table.to_csv().encode(), "rescue_priority.csv", "text/csv",
                       icon=":material/table_view:")
    st.session_state["table"] = table
    st.caption("The finder can miss small buildings, so some houses may have no colour on the map. "
               "Treat the map as a guide, not as the final answer (see the About tab).")


# ---------- page ----------
st.markdown('<div class="brand"><i></i>DisasterSight</div>', unsafe_allow_html=True)
tab_analyse, tab_rescue, tab_about = st.tabs(["Analyse", "Rescue list", "About"])
settings = get_settings()

with tab_analyse:
    found = samples()
    st.session_state.setdefault("source", "sample")
    if found and st.session_state.get("scene") not in found:
        st.session_state["scene"] = list(found)[0]

    # ----- top part: headline, two buttons, photo prints -----
    hero_left, hero_right = st.columns([1.15, 1], gap="large")
    with hero_left:
        st.markdown(
            '<div class="kicker">Satellite damage assessment</div>'
            '<div class="hero-h"><span class="outline">Find the<br>damage.</span>Reach help first.</div>'
            '<div class="hero-p">Give it a photo from before and after a disaster. It grades every building it '
            'finds and ranks the zones to reach first.</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("Try a sample scene", type="primary"):
            st.session_state["source"] = "sample"
        if b2.button("Upload my photos"):
            st.session_state["source"] = "upload"
        st.markdown('<div class="stats"><div><b>4</b><span>damage levels</span></div>'
                    '<div><b>16</b><span>rescue zones</span></div></div>', unsafe_allow_html=True)
    with hero_right:
        if found:
            hero_key = found[st.session_state["scene"]]
            st.markdown(
                '<div class="prints">'
                '<div class="print" style="left:0;top:48px;width:48%;transform:rotate(-5deg)"><div class="tape"></div>'
                f'<img src="data:image/jpeg;base64,{sample_photo(hero_key, "pre", 480)}"><span>BEFORE</span></div>'
                '<div class="print" style="left:40%;top:0;width:56%;transform:rotate(3deg)">'
                '<div class="tape" style="transform:rotate(4deg)"></div>'
                f'<img src="data:image/jpeg;base64,{sample_photo(hero_key, "post", 480)}"><span>AFTER</span></div>'
                '</div>', unsafe_allow_html=True)

    # ----- choose the photos -----
    before_img = after_img = None
    scene_name = ""
    if st.session_state["source"] == "sample":
        if found:
            st.markdown('<div class="label">Sample scenes</div>', unsafe_allow_html=True)
            for col, (name, key) in zip(st.columns(max(len(found), 3), gap="medium"), found.items()):
                chosen = name == st.session_state["scene"]
                with col:
                    st.markdown(
                        f'<div class="card{" sel" if chosen else ""}">'
                        f'<img src="data:image/jpeg;base64,{sample_photo(key, "post", 420)}"><b>{name}</b></div>',
                        unsafe_allow_html=True)
                    if st.button("Selected" if chosen else "Choose this scene", key=f"pick_{key}"):
                        st.session_state["scene"] = name
                        st.rerun()
            scene_name = st.session_state["scene"]
            key = found[scene_name]
            before_img = Image.open(f"samples/{key}_pre.jpg")
            after_img = Image.open(f"samples/{key}_post.jpg")
        else:
            st.warning("No sample scenes were found in the app folder.")
    else:
        st.markdown('<div class="label">Your photos</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        f1 = c1.file_uploader("Before photo", type=["png", "jpg", "jpeg"])
        f2 = c2.file_uploader("After photo (same place)", type=["png", "jpg", "jpeg"])
        if f1 and f2:
            scene_name = "Your photos"
            before_img, after_img = Image.open(f1), Image.open(f2)

    # ----- mode and the Analyse button -----
    st.markdown('<div class="label">Mode</div>', unsafe_allow_html=True)
    m1, m2 = st.columns([2, 1], vertical_alignment="center", gap="large")
    with m1:
        mode = st.segmented_control(
            "Mode", ["Balanced", "Rescue"], default="Balanced", key="mode", label_visibility="collapsed",
            help="Balanced gives the fewest false alarms. Rescue marks more buildings as damaged, "
                 "so fewer are missed but there are more false alarms.") or "Balanced"
    with m2:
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
