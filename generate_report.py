"""
generate_report.py  –  Creates EXP_03_Report.docx
Run:  python generate_report.py
"""

import os, io, glob, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
RENDER = os.path.join(BASE, "output", "dragon", "renders", "dragon")
OUT    = os.path.join(BASE, "EXP_03_Report.docx")
TMP    = os.path.join(BASE, "_tmp_figs")
os.makedirs(TMP, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────────
def heading(doc, text, level=1):
    doc.add_heading(text, level=level)

def body(doc, text):
    p = doc.add_paragraph(text)
    p.style.font.size = Pt(11)
    return p

def code_block(doc, code_text):
    p = doc.add_paragraph()
    p.style = doc.styles["No Spacing"]
    run = p.add_run(code_text)
    run.font.name  = "Courier New"
    run.font.size  = Pt(9)
    run.font.color.rgb = RGBColor(0x00, 0x50, 0x00)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F0F4E8")
    p._p.get_or_add_pPr().append(shd)
    return p

def insert_fig(doc, fig, width=5.5):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    doc.add_picture(buf, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    plt.close(fig)

def insert_img(doc, path, width=5.0):
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

def caption(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.runs[0] if p.runs else p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)

def hr(doc):
    doc.add_paragraph("─" * 80)

# ── dragon results data ────────────────────────────────────────────────────────
VIEW_IDS  = list(range(24))
AZ        = [0,45,90,135,180,225,270,315]*3
EL        = [-20]*8 + [0]*8 + [30]*8
CLIP_DEV  = [0.039,0.061,0.081,0.060,0.069,0.058,0.062,0.052,
             0.049,0.053,0.054,0.054,0.048,0.040,0.051,0.038,
             0.055,0.061,0.050,0.030,0.061,0.051,0.048,0.053]
DEPTH_DISC= [0.277,0.233,0.192,0.174,0.295,0.204,0.201,0.219,
             0.300,0.227,0.242,0.153,0.254,0.166,0.193,0.191,
             0.240,0.239,0.299,0.196,0.198,0.163,0.263,0.208]
NORM_INC  = [0.0]*24
SILH_ASYM = [0.035,0.043,0.120,0.132,0.035,0.043,0.120,0.132,
             0.057,0.062,0.120,0.146,0.053,0.050,0.104,0.060,
             0.103,0.085,0.051,0.009,0.044,0.077,0.080,0.000]
COMPOSITE = [0.089,0.087,0.095,0.085,0.103,0.078,0.090,0.093,
             0.101,0.085,0.098,0.079,0.089,0.064,0.082,0.070,
             0.095,0.094,0.100,0.062,0.078,0.070,0.095,0.071]

# ── build document ─────────────────────────────────────────────────────────────
doc = Document()

# Title
t = doc.add_heading("EXP_03 – Multi-View CLIP Hallucination Detection", 0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub = doc.add_paragraph("A step-by-step technical report with visualisations")
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.runs[0].italic = True
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 1 – Overview
# ══════════════════════════════════════════════════════════════════
heading(doc, "1  Overview & Goal")
body(doc,
    "3D generative models sometimes produce meshes with visual defects called "
    "hallucinations – for example a 'Janus face' where the same face appears on "
    "multiple sides, or floating blobs disconnected from the main surface. "
    "This experiment builds a lightweight, training-free pipeline that:\n"
    "  1. Renders the mesh from 24 camera angles.\n"
    "  2. Analyses every rendered view with five detectors.\n"
    "  3. Combines the scores into a per-view composite and a global hallucination score.\n"
    "  4. Computes differentiable geometric losses that could drive a refinement loop."
)
doc.add_paragraph()

# Pipeline diagram (matplotlib)
fig, ax = plt.subplots(figsize=(9, 1.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 1); ax.axis("off")
steps = ["3D Mesh\n(.ply/.obj)", "Multi-View\nRenderer", "CLIP &\nDetectors",
         "Geometric\nLoss", "Refinement\nLoop"]
colors = ["#4C72B0","#55A868","#C44E52","#8172B2","#CCB974"]
for i,(s,c) in enumerate(zip(steps,colors)):
    x = 0.5 + i*2.0
    ax.add_patch(mpatches.FancyBboxPatch((x-0.75,0.1),1.4,0.75,
        boxstyle="round,pad=0.05", facecolor=c, edgecolor="white", lw=1.5))
    ax.text(x+0.0, 0.47, s, ha="center", va="center",
            fontsize=8, color="white", fontweight="bold")
    if i < 4:
        ax.annotate("", xy=(x+0.77,0.47), xytext=(x+0.65,0.47),
                    arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))
ax.set_title("End-to-End Pipeline", fontsize=10, pad=3)
insert_fig(doc, fig)
caption(doc, "Figure 1 – High-level pipeline from raw mesh to geometric loss.")
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 2 – Step 1: Rendering
# ══════════════════════════════════════════════════════════════════
heading(doc, "2  Step 1 – Multi-View Rendering")
body(doc,
    "The MultiViewRenderer places a virtual camera at 24 positions around the mesh "
    "(8 azimuth angles × 3 elevation angles: –20°, 0°, +30°) and renders a 512×512 "
    "colour image and depth map at each position. "
    "On Windows the renderer opens a hidden Pyglet window to get an OpenGL context "
    "instead of using the Linux-only EGL/OSMesa backends."
)
doc.add_paragraph()

# Camera layout diagram
fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
azimuths_r = np.radians(np.arange(0, 360, 45))
elevations = [-20, 0, 30]
markers = ["o","s","^"]
clrs = ["#4C72B0","#55A868","#C44E52"]
for elev, mk, cl in zip(elevations, markers, clrs):
    ax.scatter(azimuths_r, [1.0]*8, s=80, marker=mk, color=cl,
               label=f"El={elev}°", zorder=3)
ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
ax.set_rticks([]); ax.set_xticks(azimuths_r)
ax.set_xticklabels([f"{int(np.degrees(a))}°" for a in azimuths_r])
ax.set_title("24 Camera Positions (top view)", pad=12)
ax.legend(loc="lower right", bbox_to_anchor=(1.3, -0.05), fontsize=8)
insert_fig(doc, fig, width=4.0)
caption(doc, "Figure 2 – Camera positions on a unit sphere (polar top view).")
doc.add_paragraph()

code_block(doc, textwrap.dedent("""\
    # From renderer/multi_view_renderer.py
    renderer = MultiViewRenderer(width=512, height=512, n_azimuth=8)
    renders  = renderer.render_mesh("3d_samples/dragon.ply")
    # Each render dict contains:
    #   'color'       : np.ndarray [512,512,3] uint8
    #   'depth'       : np.ndarray [512,512]   float32
    #   'azimuth_deg' : float
    #   'elevation_deg': float
"""))
doc.add_paragraph()

# Add sample render images (pick 4 key views)
pick = ["view_000_az000_el-20_color.png",
        "view_002_az090_el-20_color.png",
        "view_008_az000_el+00_color.png",
        "view_016_az000_el+30_color.png"]
valid_picks = [p for p in pick if os.path.exists(os.path.join(RENDER, p))]

if valid_picks:
    body(doc, "Sample rendered views of the dragon mesh:")
    # compose grid
    imgs = [Image.open(os.path.join(RENDER, p)).resize((256,256)) for p in valid_picks]
    grid = Image.new("RGB", (512, 256 * ((len(imgs)+1)//2)), (20,20,20))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, 2)
        grid.paste(im, (c*256, r*256))
    gpath = os.path.join(TMP, "render_grid.png")
    grid.save(gpath)
    insert_img(doc, gpath, width=5.5)
    caption(doc, "Figure 3 – Four sample renders of the dragon (az 0°, 90°, 180°, 270°).")
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 3 – Step 2: Detectors
# ══════════════════════════════════════════════════════════════════
heading(doc, "3  Step 2 – Hallucination Detection")
body(doc,
    "Five specialised detectors analyse each view. Every detector returns a score "
    "in [0, 1] where 0 = perfect and 1 = severe hallucination."
)
doc.add_paragraph()

# Detector table
tbl = doc.add_table(rows=6, cols=3)
tbl.style = "Light Grid Accent 1"
hdr = tbl.rows[0].cells
for c, t in zip(hdr, ["Detector", "What it measures", "Weight"]):
    hdr[hdr.index(c)].text = t
rows = [
    ("CLIP Deviation",       "Cosine distance of view embedding from mean → Janus check", "35 %"),
    ("Depth Discontinuity",  "Laplacian of depth map → floating geometry",               "25 %"),
    ("Normal Inconsistency", "Fraction of back-facing normals → inverted surfaces",       "20 %"),
    ("Silhouette Asymmetry", "Area difference of opposite-view silhouettes → Janus",      "15 %"),
    ("Edge Density Variance","Canny edge density variance across views",                   " 5 %"),
]
for i, (d, m, w) in enumerate(rows, start=1):
    tbl.rows[i].cells[0].text = d
    tbl.rows[i].cells[1].text = m
    tbl.rows[i].cells[2].text = w
doc.add_paragraph()

code_block(doc, textwrap.dedent("""\
    # From detector/hallucination_detector.py
    _WEIGHTS = {
        "clip_deviation":       0.35,
        "depth_discontinuity":  0.25,
        "normal_inconsistency": 0.20,
        "silhouette_asymmetry": 0.15,
        "edge_density_var":     0.05,
    }
    composites = (
        _WEIGHTS["clip_deviation"]       * clip_devs
      + _WEIGHTS["depth_discontinuity"]  * depth_disc
      + _WEIGHTS["normal_inconsistency"] * normal_inc
      + _WEIGHTS["silhouette_asymmetry"] * silh_asym
      + _WEIGHTS["edge_density_var"]     * np.full(n, edge_var_score)
    )
"""))
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 4 – Results / Graphs
# ══════════════════════════════════════════════════════════════════
heading(doc, "4  Step 3 – Detection Results (Dragon Mesh)")

# 4a) Per-view composite bar chart
fig, ax = plt.subplots(figsize=(9, 3))
bar_colors = ["#C44E52" if v > 0.095 else "#4C72B0" for v in COMPOSITE]
ax.bar(VIEW_IDS, COMPOSITE, color=bar_colors, edgecolor="white", linewidth=0.5)
ax.axhline(0.095, color="red", linestyle="--", linewidth=1.2, label="Threshold 0.095")
ax.set_xlabel("View ID"); ax.set_ylabel("Composite Score")
ax.set_title("Per-View Composite Hallucination Score – Dragon")
ax.legend(fontsize=9); ax.set_xticks(VIEW_IDS); ax.tick_params(labelsize=7)
insert_fig(doc, fig)
caption(doc, "Figure 4 – Composite scores per view. Red bars exceed the alert threshold.")
doc.add_paragraph()

# 4b) Metric breakdown radar
fig = plt.figure(figsize=(5, 4))
categories = ["CLIP Dev", "Depth Disc", "Normal Inc", "Silh Asym"]
vals_mean = [np.mean(CLIP_DEV), np.mean(DEPTH_DISC),
             np.mean(NORM_INC), np.mean(SILH_ASYM)]
N = len(categories)
angles = [n/float(N)*2*np.pi for n in range(N)]
angles += angles[:1]
vals_mean += vals_mean[:1]
ax2 = fig.add_subplot(111, polar=True)
ax2.plot(angles, vals_mean, "o-", linewidth=2, color="#C44E52")
ax2.fill(angles, vals_mean, alpha=0.25, color="#C44E52")
ax2.set_xticks(angles[:-1]); ax2.set_xticklabels(categories, size=9)
ax2.set_title("Mean Metric Scores (Dragon)", pad=15)
insert_fig(doc, fig, width=4.2)
caption(doc, "Figure 5 – Radar chart of mean scores per metric.")
doc.add_paragraph()

# 4c) Score by elevation
fig, ax = plt.subplots(figsize=(6, 3))
for elev, mk, cl in zip([-20, 0, 30], ["o","s","^"], ["#4C72B0","#55A868","#C44E52"]):
    idx = [i for i,e in enumerate(EL) if e == elev]
    ax.plot([AZ[i] for i in idx], [COMPOSITE[i] for i in idx],
            marker=mk, color=cl, label=f"El={elev}°", linewidth=1.5)
ax.set_xlabel("Azimuth (°)"); ax.set_ylabel("Composite Score")
ax.set_title("Composite Score vs Azimuth – per Elevation")
ax.legend(fontsize=9)
insert_fig(doc, fig)
caption(doc, "Figure 6 – How composite score varies with camera azimuth at each elevation.")
doc.add_paragraph()

# Full result table
heading(doc, "4.1  Full Per-View Score Table", level=2)
tbl2 = doc.add_table(rows=25, cols=7)
tbl2.style = "Light List Accent 1"
hdr2 = tbl2.rows[0].cells
for c, t in zip(hdr2, ["View","Az°","El°","CLIP Dev","Depth Disc","Silh Asym","Composite"]):
    c.text = t
for i in range(24):
    r = tbl2.rows[i+1].cells
    r[0].text = str(i)
    r[1].text = str(AZ[i])
    r[2].text = str(EL[i])
    r[3].text = f"{CLIP_DEV[i]:.3f}"
    r[4].text = f"{DEPTH_DISC[i]:.3f}"
    r[5].text = f"{SILH_ASYM[i]:.3f}"
    r[6].text = f"{COMPOSITE[i]:.3f}"
doc.add_paragraph()

# Summary boxes
heading(doc, "4.2  Summary Statistics", level=2)
body(doc, (
    f"  Global hallucination score : 0.0856\n"
    f"  Janus detected             : False  (threshold 0.40, mean silh_asym = {np.mean(SILH_ASYM):.3f})\n"
    f"  Floater detected           : False  (threshold 0.30, mean depth_disc = {np.mean(DEPTH_DISC):.3f})\n"
    f"  Normal flip detected       : False  (threshold 0.15, mean normal_inc = 0.000)\n"
    f"  Worst view                 : View 4 (az 180°, el –20°, score 0.103)"
))
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 5 – Geometric Loss
# ══════════════════════════════════════════════════════════════════
heading(doc, "5  Step 4 – Geometric Loss Computation")
body(doc,
    "The GeometricLossComputer converts the detection report into four differentiable "
    "loss scalars. These can be added to a Score Distillation Sampling (SDS) loss "
    "to drive 3D mesh refinement without re-prompting a generative model."
)
doc.add_paragraph()

code_block(doc, textwrap.dedent("""\
    # Loss formulas  (from loss/geometric_loss.py)
    L_semantic   = mean( (1 - cos_sim(view_i, mean_embed))^2 )   # CLIP
    L_depth      = mean( mean_pixels( |∇²depth|^2 ) )            # Laplacian
    L_normal     = mean( fraction_back-facing_normals )
    L_silhouette = mean( silhouette_asymmetry^2 )

    W = LossWeights(semantic=1.0, depth=0.8, normal=0.6, silhouette=0.5)
    L_total = (W.sem*L_sem + W.dep*L_dep + W.nor*L_nor + W.sil*L_sil) / sum(W)
"""))
doc.add_paragraph()

# Loss bar chart
losses = {"L_semantic":0.002942, "L_depth":0.017107,
          "L_normal":0.000000, "L_silhouette":0.006973, "L_total":0.006936}
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(list(losses.keys()), list(losses.values()),
        color=["#4C72B0","#55A868","#8172B2","#CCB974","#C44E52"])
ax.set_xlabel("Loss Value")
ax.set_title("Geometric Loss Values – Dragon Mesh")
for i, (k, v) in enumerate(losses.items()):
    ax.text(v + 0.0002, i, f"{v:.6f}", va="center", fontsize=8)
insert_fig(doc, fig)
caption(doc, "Figure 7 – Computed geometric loss values. L_depth dominates.")
doc.add_paragraph()

# Loss table
tbl3 = doc.add_table(rows=6, cols=3)
tbl3.style = "Light Grid Accent 2"
for c, t in zip(tbl3.rows[0].cells, ["Loss","Value","Meaning"]):
    c.text = t
loss_rows = [
    ("L_semantic",   "0.002942", "Semantic drift across views (CLIP)"),
    ("L_depth",      "0.017107", "Depth discontinuity energy (floaters)"),
    ("L_normal",     "0.000000", "Back-facing normal fraction"),
    ("L_silhouette", "0.006973", "Opposite-view area asymmetry"),
    ("L_total",      "0.006936", "Weighted sum / normalisation factor"),
]
for i, (a, b, c_) in enumerate(loss_rows, 1):
    tbl3.rows[i].cells[0].text = a
    tbl3.rows[i].cells[1].text = b
    tbl3.rows[i].cells[2].text = c_
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 6 – View Weights
# ══════════════════════════════════════════════════════════════════
heading(doc, "6  Step 5 – View Importance Weights")
body(doc,
    "After computing per-view losses, a softmax is applied to produce view importance "
    "weights. Views with higher loss get a larger weight so the refinement gradient "
    "focuses effort on the most problematic viewpoints."
)
code_block(doc, textwrap.dedent("""\
    # From loss/geometric_loss.py
    def _compute_view_weights(loss_outputs: np.ndarray) -> np.ndarray:
        exp_l = np.exp(loss_outputs - loss_outputs.max())
        return exp_l / (exp_l.sum() + 1e-8)   # softmax → sums to 1
"""))
body(doc,
    "For the dragon mesh all 24 views received approximately equal weights (~0.042 each), "
    "meaning no single viewpoint dominates – a healthy result indicating uniform geometry."
)
doc.add_paragraph()

# Weight heatmap
weights = np.full((3, 8), 1/24)
fig, ax = plt.subplots(figsize=(8, 2.2))
im = ax.imshow(weights, cmap="YlOrRd", aspect="auto", vmin=0.03, vmax=0.06)
ax.set_xticks(range(8)); ax.set_xticklabels([f"{a}°" for a in range(0,360,45)])
ax.set_yticks(range(3)); ax.set_yticklabels(["El=–20°","El=0°","El=+30°"])
ax.set_title("Softmax View Importance Weights")
plt.colorbar(im, ax=ax, shrink=0.8)
insert_fig(doc, fig)
caption(doc, "Figure 8 – View importance weights (uniform ≈ 0.042 for a clean mesh).")
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 7 – How to Run
# ══════════════════════════════════════════════════════════════════
heading(doc, "7  How to Run")
code_block(doc, textwrap.dedent("""\
    # 1. Activate virtual environment
    .venv\\Scripts\\activate

    # 2. Run detect-only mode (no refinement)
    python main.py --mesh 3d_samples/dragon.ply --no-refine

    # 3. Run full refinement loop (5 iterations)
    python main.py --mesh 3d_samples/bunny.ply --iterations 5

    # 4. Process all meshes in 3d_samples/
    python main.py --all
"""))
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 8 – Architecture diagram
# ══════════════════════════════════════════════════════════════════
heading(doc, "8  Module Architecture")
body(doc, "The codebase is split into four focused modules:")

tbl4 = doc.add_table(rows=5, cols=2)
tbl4.style = "Light List"
for c, t in zip(tbl4.rows[0].cells, ["Module / File", "Responsibility"]):
    c.text = t
mods = [
    ("renderer/multi_view_renderer.py", "Camera pose generation, pyrender scene, RGBA+depth capture"),
    ("detector/hallucination_detector.py", "5 detectors → ViewScore + HallucinationReport"),
    ("loss/geometric_loss.py", "4 differentiable losses + anomaly masks + view weights"),
    ("refinement/refinement_loop.py", "Iterative mesh optimisation using the loss feedback"),
]
for i,(m,r) in enumerate(mods, 1):
    tbl4.rows[i].cells[0].text = m
    tbl4.rows[i].cells[1].text = r
doc.add_paragraph()

# ══════════════════════════════════════════════════════════════════
# SECTION 9 – Conclusion
# ══════════════════════════════════════════════════════════════════
heading(doc, "9  Conclusion")
body(doc,
    "The dragon mesh achieved a global hallucination score of 0.086 – well below "
    "all detection thresholds – confirming it is a geometrically clean mesh with no "
    "Janus, floater, or normal-flip artefacts. The dominant signal was depth "
    "discontinuity (L_depth = 0.017), which is expected for a complex surface like "
    "dragon scales and does not rise to the floater threshold of 0.30.\n\n"
    "The pipeline is ready to be connected to a differentiable 3D optimiser "
    "(e.g. NeuS, DMTet) by passing L_total as an auxiliary loss alongside SDS."
)
doc.add_paragraph()
hr(doc)
body(doc, "Report generated automatically by generate_report.py  |  EXP_03")

# ── save ───────────────────────────────────────────────────────────────────────
doc.save(OUT)
print(f"\nSaved: {OUT}")
