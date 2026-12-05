"""Research-group deck, 20 Nov 2026: SWOTxAI from the summer to now. python-pptx, 16:9."""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

F = Path(r"C:\Users\david\documents\columbiaocean\SWOT-data-analysis\docs\figures")
HERE = Path(__file__).parent
OUT = HERE / "swotxai-group-meeting-2026-11-20.pptx"

NAVY, TEAL, ORANGE = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x0E, 0x7C, 0x7B), RGBColor(0xE0, 0x7A, 0x1F)
INK, MUTED, CARD, WHITE, ICE = RGBColor(0x1B, 0x1B, 0x1B), RGBColor(0x5F, 0x6B, 0x7A), RGBColor(0xF1, 0xF4, 0xF7), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xCA, 0xDC, 0xFC)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

import sys; sys.path.insert(0, str(HERE)); import pdfdeck
R = pdfdeck.Renderer(str(OUT.with_suffix(".pdf")))   # PDF twin, drawn alongside every slide
hx = lambda rgb: f"#{rgb}"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
FOOT = "SWOTxAI  ·  group meeting, 20 November 2026"
n_slide = [0]


def bg(slide, rgb):
    f = slide.background.fill; f.solid(); f.fore_color.rgb = rgb
    R.page(hx(rgb))


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6, line=1.1, italic=False, indent=0.0, bullet=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts}) runs."""
    paras = [runs] if isinstance(runs, str) else runs
    R.text(x, y, w, h, [p if isinstance(p, str) else [(t, {**o, **({"color": hx(o["color"])} if "color" in o else {})}) for t, o in p] for p in paras],
           size, hx(color), bold, font, {PP_ALIGN.CENTER: "center", PP_ALIGN.RIGHT: "right"}.get(align, "left"),
           anchor == MSO_ANCHOR.MIDDLE, space_after, line, italic, indent=indent, bullet=bullet)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [runs] if isinstance(runs, str) else runs
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.space_after = Pt(space_after); para.line_spacing = line
        for r in ([(p, {})] if isinstance(p, str) else p):
            t, o = r
            run = para.add_run(); run.text = t
            fn = run.font; fn.name = o.get("font", font); fn.size = Pt(o.get("size", size)); fn.bold = o.get("bold", bold)
            fn.italic = o.get("italic", italic); fn.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, space_after=8):
    tb = text(slide, x, y, w, h, items, size=size, color=color, space_after=space_after, indent=0.25, bullet="–")
    for para in tb.text_frame.paragraphs:
        pPr = para._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25)))); pPr.set("indent", str(-Emu(Inches(0.25))))
        bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "–")
    return tb


def picture(slide, path, x, y, w, h, align="center"):
    """Fit the image inside the box, keep aspect, centre (or 'left'/'top' anchor)."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih); pw, ph = iw * s, ih * s
    px = x if align == "left" else x + (w - pw) / 2
    py = y if align == "top" else y + (h - ph) / 2
    R.picture(path, px, py, pw, ph)
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))


def movie(slide, path, poster, x, y, w, h):
    R.picture(poster, x, y, w, h)
    return slide.shapes.add_movie(str(path), Inches(x), Inches(y), Inches(w), Inches(h), poster_frame_image=str(poster), mime_type="video/mp4")


def card(slide, x, y, w, h, fill=CARD):
    R.card(x, y, w, h, hx(fill), radius=0.06 * min(w, h))
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06; s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, h, number, label, fill=CARD, num_color=NAVY, num_size=30, label_color=MUTED):
    """A rounded card with a big number and a small label. Returns the shapes (for animation)."""
    c = card(slide, x, y, w, h, fill)
    while len(number) * 0.56 * num_size / 72 > w - 0.4 and num_size > 18:   # keep the number on one line
        num_size -= 2
    nh = num_size * 1.3 / 72 + 0.05
    t1 = text(slide, x + 0.2, y + 0.15, w - 0.4, nh, number, size=num_size, color=num_color, bold=True, font=HEAD, space_after=0)
    t2 = text(slide, x + 0.2, y + 0.15 + nh, w - 0.4, h - nh - 0.3, label, size=12, color=label_color, space_after=0, line=1.05)
    return [c, t1, t2]


def content(title, chip):
    """White content slide: numbered chip + title at a fixed position, footer, slide number."""
    s = prs.slides.add_slide(BLANK); n_slide[0] += 1
    bg(s, WHITE)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), Inches(0.5), Inches(0.5), Inches(0.5))
    c.fill.solid(); c.fill.fore_color.rgb = TEAL; c.line.fill.background()
    R.oval(0.6, 0.5, 0.5, 0.5, hx(TEAL)); R.text(0.6, 0.5, 0.5, 0.5, [str(chip)], 14, hx(WHITE), True, BODY, "center", True, 0, 1.0, False)
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(chip)
    r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = BODY
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(s, 1.3, 0.25, 11.4, 1.05, title, size=26, color=NAVY, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space_after=0, line=1.0)
    footer(s)
    return s


def footer(s, color=MUTED):
    text(s, 0.6, 7.05, 8, 0.3, FOOT, size=10, color=color, space_after=0)
    text(s, 12.0, 7.05, 0.73, 0.3, str(n_slide[0]), size=10, color=color, align=PP_ALIGN.RIGHT, space_after=0)


def dark(title, subtitle=None):
    s = prs.slides.add_slide(BLANK); n_slide[0] += 1
    bg(s, NAVY)
    text(s, 0.8, 0.6, 11.7, 1.3, title, size=38, color=WHITE, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    if subtitle:
        text(s, 0.8, 1.9, 11.7, 0.8, subtitle, size=18, color=ICE, space_after=0)
    footer(s, color=ICE)
    return s


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


def appear(slide, groups):
    """Click-to-appear animation: each group (list of shapes) appears on one click, in order."""
    P = "http://schemas.openxmlformats.org/presentationml/2006/main"
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    nid = [2]

    def cTn(**kw):
        e = etree.Element(f"{{{P}}}cTn"); e.set("id", str(nid[0])); nid[0] += 1
        for k, v in kw.items():
            e.set(k, v)
        return e

    def cond(parent_tag, delay):
        lst = etree.Element(f"{{{P}}}{parent_tag}"); c = etree.SubElement(lst, f"{{{P}}}cond"); c.set("delay", delay); return lst

    timing = etree.Element(f"{{{P}}}timing", nsmap={"p": P, "a": A})
    tnLst = etree.SubElement(timing, f"{{{P}}}tnLst"); par = etree.SubElement(tnLst, f"{{{P}}}par")
    root = etree.SubElement(par, f"{{{P}}}cTn"); root.set("id", "1"); root.set("dur", "indefinite"); root.set("restart", "never"); root.set("nodeType", "tmRoot")
    rootCh = etree.SubElement(root, f"{{{P}}}childTnLst"); seq = etree.SubElement(rootCh, f"{{{P}}}seq"); seq.set("concurrent", "1"); seq.set("nextAc", "seek")
    main = cTn(dur="indefinite", nodeType="mainSeq"); seq.append(main); mainCh = etree.SubElement(main, f"{{{P}}}childTnLst")
    for gi, group in enumerate(groups):
        p1 = etree.SubElement(mainCh, f"{{{P}}}par"); c1 = cTn(fill="hold"); p1.append(c1); c1.append(cond("stCondLst", "indefinite")); ch1 = etree.SubElement(c1, f"{{{P}}}childTnLst")
        p2 = etree.SubElement(ch1, f"{{{P}}}par"); c2 = cTn(fill="hold"); p2.append(c2); c2.append(cond("stCondLst", "0")); ch2 = etree.SubElement(c2, f"{{{P}}}childTnLst")
        for si, shp in enumerate(group):
            p3 = etree.SubElement(ch2, f"{{{P}}}par")
            c3 = cTn(presetID="10", presetClass="entr", presetSubtype="0", fill="hold", nodeType="clickEffect" if si == 0 else "withEffect")
            p3.append(c3); c3.append(cond("stCondLst", "0")); ch3 = etree.SubElement(c3, f"{{{P}}}childTnLst")
            st = etree.SubElement(ch3, f"{{{P}}}set"); bh = etree.SubElement(st, f"{{{P}}}cBhvr")
            c4 = cTn(dur="1", fill="hold"); bh.append(c4); c4.append(cond("stCondLst", "0"))
            tg = etree.SubElement(bh, f"{{{P}}}tgtEl"); sp = etree.SubElement(tg, f"{{{P}}}spTgt"); sp.set("spid", str(shp.shape_id))
            an = etree.SubElement(bh, f"{{{P}}}attrNameLst"); etree.SubElement(an, f"{{{P}}}attrName").text = "style.visibility"
            to = etree.SubElement(st, f"{{{P}}}to"); sv = etree.SubElement(to, f"{{{P}}}strVal"); sv.set("val", "visible")
            ae = etree.SubElement(ch3, f"{{{P}}}animEffect"); ae.set("transition", "in"); ae.set("filter", "fade")
            bh2 = etree.SubElement(ae, f"{{{P}}}cBhvr"); c5 = cTn(dur="500"); bh2.append(c5)
            tg2 = etree.SubElement(bh2, f"{{{P}}}tgtEl"); sp2 = etree.SubElement(tg2, f"{{{P}}}spTgt"); sp2.set("spid", str(shp.shape_id))
    for tag, evt in (("prevCondLst", "onPrev"), ("nextCondLst", "onNext")):
        lst = etree.SubElement(seq, f"{{{P}}}{tag}"); c = etree.SubElement(lst, f"{{{P}}}cond"); c.set("evt", evt); c.set("delay", "0")
        tg = etree.SubElement(c, f"{{{P}}}tgtEl"); etree.SubElement(tg, f"{{{P}}}sldTgt")
    slide._element.append(timing)


# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK); n_slide[0] += 1; bg(s, NAVY)
text(s, 0.8, 1.6, 11.7, 1.6, "One SWOT pass, one day of currents", size=46, color=WHITE, bold=True, font=HEAD, space_after=0)
text(s, 0.8, 3.2, 11.7, 1.0, "SWOTxAI from the summer to now: what we built, what broke, what we learned", size=22, color=ICE, space_after=0)
text(s, 0.8, 5.2, 11.7, 0.5, "19 radar networks  ·  3 continents  ·  58 SWOT cycles  ·  11 million held-out rows", size=16, color=TEAL, bold=True, space_after=0)
text(s, 0.8, 6.2, 11.7, 0.5, "David A. Lee  ·  research group meeting  ·  20 November 2026", size=14, color=ICE, space_after=0)
notes(s, "Informal update. Arc: where the project stood in July, the protocol fix in October, the data scale-up and three experiments in November, and what changed in the plan.")

# ---------------------------------------------------------------- 2 the problem
s = content("The question: surface currents from a satellite that sees each place every 21 days", 1)
bullets(s, 0.6, 1.55, 5.3, 4.8, [
    "SWOT measures sea-surface height across a 120 km swath. The slope gives a geostrophic current, but not the wind-driven part, and nothing between passes.",
    "Coastal HF radar gives the hourly surface current on 1 to 6 km grids. That is our truth.",
    "Goal: a learned map from one SWOT pass (plus wind) to the surface current, scored honestly, usable where there is no radar.",
    "Everything today is held-out skill, R² against the radar, u / v components separately.",
], size=16)
picture(s, F / "regions/regions_global.png", 6.2, 1.5, 6.5, 4.9)
text(s, 6.2, 6.45, 6.5, 0.4, "The nineteen radar networks we now use, over the SWOT science-orbit swaths.", size=11, color=MUTED, space_after=0)
notes(s, "Set the problem. SWOT is a snapshot of height; the radar is a continuous current. The thing we are learning is the map between them.")

# ---------------------------------------------------------------- 3 July
s = content("July: an evolved model, and a skill number we did not trust", 2)
picture(s, F / "poster/fitness_evolve_all_science_v1.png", 0.6, 1.5, 6.0, 4.1, align="top")
text(s, 0.6, 5.7, 6.0, 1.2, "AlphaEvolve: an LLM proposes edits to the training code, a temporal holdout scores each candidate, the best survive. Champion gen031_00 is a ridge baseline plus a CNN / MLP residual pair, trained on six pooled US networks.", size=12, color=MUTED, space_after=0)
picture(s, F / "poster/champion_architecture_simple.png", 6.9, 1.5, 5.8, 1.8, align="top")
text(s, 6.9, 3.5, 5.8, 1.7, [
    "The catch: every other number in the project was scored on a random 80/20 row split. Rows from the same pass sat on both sides. That is leakage, and the skill it reports is not transferable.",
    "First job of the autumn was a protocol, not a model.",
], size=14, space_after=6)
for i, (num, lab) in enumerate([("141", "candidates trained in 45 hours"), ("1.5×", "the seed recipe's fitness"), ("6", "US networks pooled")]):
    stat(s, 6.9 + i * 2.0, 5.4, 1.8, 1.4, num, lab)
notes(s, "The summer produced a real model and a search method worth keeping. It also produced numbers scored with leakage, which is why the autumn starts with the protocol.")

# ---------------------------------------------------------------- 4 October protocol
s = content("October: an honest protocol and a ladder of baselines", 3)
picture(s, F / "science/skill_ladder.png", 0.6, 1.4, 12.1, 4.5, align="top")
for i, (head, body) in enumerate([
    ("Protocol", "Temporal holdout, 30-day buffer after the last training pass, block bootstrap over whole passes."),
    ("Baselines on identical rows", "Training mean, per-cell climatology, DUACS and SWOT geostrophy raw and calibrated, each plus wind, a ridge on the stencil."),
    ("What it said", "Raw SWOT geostrophy is worse than the mean. DUACS plus wind ties the network everywhere except the East and Gulf Coast."),
]):
    card(s, 0.6 + i * 4.1, 6.0, 3.9, 0.95)
    text(s, 0.75 + i * 4.1, 6.07, 3.6, 0.85, [[(head + "  ", {"bold": True, "color": NAVY}), (body, {})]], size=11, color=INK, space_after=0, line=1.05)
notes(s, "This ladder is the reference frame for everything after. The network's edge over the best operational baseline is real only on the East and Gulf Coast.")

# ---------------------------------------------------------------- 5 truth tiers
s = content("The truth we scored against was already filtered", 4)
picture(s, F / "science/truth_tiers.png", 0.6, 1.4, 12.1, 3.95, align="top")
text(s, 0.6, 5.5, 7.4, 1.4, [
    "The standard target is a 25-hour running mean of the radar current. It removes the tides, and with them everything sub-daily.",
    "Against the raw hourly current the East Coast skill falls from 0.62 to 0.31. About half of that gap is near-inertial motion.",
], size=15, space_after=6)
card(s, 8.4, 5.5, 4.3, 1.4, fill=CARD)
text(s, 8.6, 5.6, 3.9, 1.2, "Nothing wrong yet. Hold this thought until slide 11.", size=16, color=NAVY, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
notes(s, "Tiers: raw hourly, 18-hour low-pass, the 25-hour mean, 48-hour low-pass. The model is good at the slow part. The fast part is where the story goes later.")

# ---------------------------------------------------------------- 6 divider: data
s = dark("November: scale the data up", "Six European networks, seven Australian, the US record refetched, every record to its full length, SWOT cycles 17 to 58, ERA5 to August 2026, all frozen through the pipeline's own steps.")
for i, (num, lab) in enumerate([("19", "radar networks on three continents"), ("58", "SWOT cycles, July 2023 to October 2026"), ("11 M", "clean held-out rows across two further years"), ("17 TB", "archive drive behind junctions; the laptop disk could not hold it")]):
    stat(s, 0.8 + i * 3.05, 3.4, 2.85, 1.9, num, lab, fill=RGBColor(0x14, 0x36, 0x5D), num_color=WHITE, num_size=40, label_color=ICE)
notes(s, "Two weeks of data work. The point is the evaluation set: two more years, nineteen regions, scored on frozen rows nobody trained on.")

# ---------------------------------------------------------------- 7 video NA
s = content("Radar beside SWOT, every day since July 2023: North America", 5)
movie(s, F / "hfr_animations/north_america/north_america_hfr_swot_since2023.mp4", HERE / "poster_north_america_hfr_swot_since2023.png", 0.6, 1.45, 6.1, 5.3)
bullets(s, 7.1, 1.6, 5.6, 4.6, [
    "Top: the radar's daily mean current on every US network, one frame per day.",
    "Bottom: the SWOT L3 geostrophic current of that day's passes. The swaths move; the radar is always there.",
    "Each radar cell under a swath is one training row. The movie is the whole dataset, 1,200 days of it.",
    "Click to play. Fifty-five seconds, about 22 days per second.",
], size=15)
notes(s, "Play the movie while talking. Point out how sparse the swaths are on any one day, and how the radar footprint is small but continuous.")

# ---------------------------------------------------------------- 8 video EU + AU
s = content("The same for Europe and Australia", 6)
movie(s, F / "hfr_animations/europe/europe_hfr_swot_since2023.mp4", HERE / "poster_europe_hfr_swot_since2023.png", 0.6, 1.45, 6.0, 3.04)
movie(s, F / "hfr_animations/australia/australia_hfr_swot_since2023.mp4", HERE / "poster_australia_hfr_swot_since2023.png", 6.66, 1.45, 6.07, 5.3)
text(s, 0.6, 4.7, 6.0, 2.1, [
    "Europe: Biscay, Galicia, the western Mediterranean, the Ligurian and Tyrrhenian seas, the German Bight, Norway (60°N).",
    "Australia: Rottnest, Turquoise Coast, Coffs Harbour, Newcastle, the South Australian gulfs, the North West Shelf, the Coral Coast (20°S).",
    "Southern hemisphere: the inertial rotation reverses. That is a free test of the physics later on.",
], size=13, space_after=5)
notes(s, "Europe spans 40 to 60 N; Australia 20 to 38 S. Two regions, German Bight and Coffs Harbour, are too thin to use for the hourly work.")

# ---------------------------------------------------------------- 9 experiment 1
s = content("Experiment 1: transfer in time holds, transfer in space does not", 7)
bullets(s, 0.6, 1.55, 4.5, 5.2, [
    "Trained on year one, the recipe keeps its skill over two more years on 13 of 16 regions. Drift slopes are indistinguishable from zero.",
    "Trained on networks it has not seen, it is worse than calibrated geostrophy: u blows up, v survives. Inside a continent as much as across continents.",
    "Giving the model the Coriolis parameter does not rescue it. Training on every network recovers every network.",
    [("Rule for the paper: ", {"bold": True, "color": NAVY}), ("train on every network you intend to predict. The spatial generalisation claim is withdrawn.", {})],
], size=15, space_after=10)
picture(s, F / "holdout/transfer_map.png", 5.3, 1.4, 7.4, 5.5)
notes(s, "Top map: trained on the other continents. Bottom: trained on the region's own continent, scored on later years. Same colour scale.")

# ---------------------------------------------------------------- 10 experiment 2
s = content("Experiment 2: wind history on the daily target adds nothing, but the response is physical", 8)
stat(s, 0.6, 1.5, 3.9, 1.75, "+0.00", "from eight days of wind history, Coriolis and season as extra inputs. Three feature sets, three seeds, a LightGBM control: all inside the seed spread.")
stat(s, 0.6, 3.4, 3.9, 1.75, "1.2 % at 28–41° right", "of the wind speed, 70 to 80 % of it instantaneous: the Ekman direction, and the same as a least-squares fit on the same rows.")
text(s, 0.6, 5.35, 3.9, 1.55, "So the network already knew what to do with the wind it had. Lower than the drogued-drifter literature, not higher. The puzzle was why the history was worthless.", size=14, color=INK, space_after=0)
picture(s, F / "holdout/wind_response.png", 4.8, 1.4, 7.9, 5.5)
notes(s, "The response function is read off by perturbing each lag column. It is the physics we expected, so the input was fine. The target was the problem.")

# ---------------------------------------------------------------- 11 why
s = content("Why: the 25-hour boxcar has its first null on the inertial band", 9)
picture(s, F / "hfr_target/hfr_rotary_spectrum.png", 0.6, 1.4, 6.2, 5.5, align="left")
text(s, 7.1, 1.55, 5.6, 3.1, [
    "Top: the radar's energy peaks at the tides and at the inertial frequency.",
    "Middle: the fraction of variance each target filter keeps. The 25-hour running mean has its first null at 0.96 cycles per day. At 35 to 40°N that is the inertial band.",
    "Wind history explains inertial motion. We had asked the model to predict a target from which that motion had been removed.",
], size=14, space_after=7)
card(s, 7.1, 4.9, 5.6, 1.9, fill=NAVY)
text(s, 7.35, 5.05, 5.1, 1.6, "Averaging the truth had averaged away the physics.", size=22, color=WHITE, italic=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
notes(s, "The single most useful insight of the autumn. Every future input experiment runs on the hourly target first.")

# ---------------------------------------------------------------- 12 experiment 3 design
s = content("Experiment 3: rebuild the target as the detided hourly current", 10)
picture(s, F / "methods/method_hourly_target.png", 0.6, 1.45, 6.4, 3.8, align="top")
picture(s, F / "methods/method_wind_history.png", 7.2, 1.45, 5.5, 2.35, align="top")
bullets(s, 7.2, 4.0, 5.5, 2.9, [
    "Nine target hours per pass, −12 to +12 h every 3 h, one row each. The SWOT stencil is the same pass-time stencil in all of them.",
    "Each row carries the hour offset, the ERA5 wind at eleven lags back from its own target hour (22 columns), and a slab-layer inertial current.",
    "Five tidal harmonics removed per cell. Train on cycles 1 to 16, score on 17 to 58.",
], size=13, space_after=6)
text(s, 0.6, 5.4, 6.4, 1.4, "Why it could work: the wind-driven current is a linear response to the wind history. Eleven lagged wind vectors turn that convolution into a weighted sum, which any network, or a ridge, can represent. The slab current hands it the inertial phase explicitly.", size=12, color=MUTED, space_after=0)
notes(s, "Two numbers people confuse: nine target hours per pass, eleven wind lags per row. Lags are dense over the first day because the inertial period is 18 to 24 hours here.")

# ---------------------------------------------------------------- 13 result: flat
s = content("One pass is good for a whole day, if the wind is current", 11)
picture(s, F / "holdout/hourly_skill_offset.png", 0.6, 1.4, 8.2, 5.5, align="left")
g1 = stat(s, 9.1, 1.5, 3.6, 1.7, "flat across ±12 h", "with the wind lags and slab (pink, orange): uswc 0.29 / 0.37, usegc 0.51 / 0.43 in u / v.")
g2 = stat(s, 9.1, 3.35, 3.6, 1.7, "−25 to −35 %", "for the snapshot with only the offset (blue): the decay was the wind input going stale, not the height field.")
g3 = stat(s, 9.1, 5.2, 3.6, 1.7, "0.19 → 0.28", "West Coast u at the pass hour itself. The gain the daily target could never show.")
appear(s, [g1, g2, g3])
notes(s, "Three clicks. The curves are three-seed ensembles with bootstrap bands. The linear wind-at-that-hour model (light grey) is flat too but ten points lower in u: the lagged, nonlinear part carries the rest.")

# ---------------------------------------------------------------- 14 hourly to daily
s = content("The hourly route also improves the daily number", 12)
picture(s, F / "methods/method_hourly_to_daily.png", 0.6, 1.45, 8.2, 3.3, align="top")
text(s, 9.1, 1.5, 3.6, 3.3, [
    "Average the nine hourly predictions of a pass and score it against the 25-hour mean. Three-seed ensembles on both sides.",
    "The pass-hour prediction alone predicts the daily mean poorly on the West Coast (u 0.14) and well on the East and Gulf (0.64): the West Coast has far more sub-daily motion that cancels over a day.",
], size=13, space_after=7)
groups = []
for i, (num, lab) in enumerate([("0.39 vs 0.35", "West Coast u, hourly route against the daily champion; intervals apart"),
                                ("0.56 vs 0.52", "West Coast v"), ("0.65 vs 0.61", "East and Gulf v"), ("never loses", "ties elsewhere, on every network")]):
    groups.append(stat(s, 0.6 + i * 3.08, 5.1, 2.9, 1.7, num, lab, num_size=24))
appear(s, [groups[0], groups[1] + groups[2], groups[3]])
notes(s, "This is the mechanism by which sparse passes become a continuous product. The whole-ocean plan depends on it.")

# ---------------------------------------------------------------- 15 inertial response
s = content("The network's wind response now resolves the inertial oscillation", 13)
picture(s, F / "holdout/hourly_wind_response.png", 0.6, 1.4, 8.9, 5.5, align="left")
text(s, 9.8, 1.55, 2.9, 5.3, [
    "At lag zero: 1.3 to 1.5 % of the wind speed, 18 to 25° to the right.",
    "The response vector rotates clockwise with lag: right of the wind at 0 to 3 h, left at 15 to 18 h, right again by 24 h.",
    "One turn per local inertial period. Nobody told the model about f.",
], size=14, space_after=8)
notes(s, "Compare with the daily-target response on slide 8: there, 70 to 80 percent was instantaneous. Here the lagged structure is the inertial oscillation itself.")

# ---------------------------------------------------------------- 16 this week
s = content("This week: the checks", 14)
checks = [
    ("Six US networks", "Every hourly model retrained on the daily champion's own training set: midlatitude numbers reproduce within 0.01. Puerto Rico (17.5°N) and Hawaii (21°N): every model weak, wind history adds at most 0.04. The latitude limit."),
    ("All 25 offsets instead of nine", "Same curve within 0.01, the hours in between on a smooth line, daily gain unchanged. Nine is enough; the 25-row design costs 1.25× for nothing."),
    ("Slab constants are not knobs", "Depth H is a pure scale and standardisation removes it. Damping 1 d or 10 d instead of 4 d moves skill by at most 0.02. The 22 wind lags already carry the filter."),
    ("Detide the target", "Five harmonics remove 2 to 4 % of the variance on the West Coast, 7 to 8 % on the East and Gulf. The undetided control loses exactly that much. Neither height nor wind carries tidal phase."),
]
for i, (head, body) in enumerate(checks):
    x, y = 0.6 + (i % 2) * 6.15, 1.45 + (i // 2) * 2.3
    card(s, x, y, 5.95, 2.1)
    text(s, x + 0.25, y + 0.15, 5.45, 0.45, head, size=16, color=NAVY, bold=True, font=HEAD, space_after=0)
    text(s, x + 0.25, y + 0.65, 5.45, 1.4, body, size=12, color=INK, space_after=0, line=1.1)
card(s, 0.6, 6.1, 12.1, 0.8, fill=RGBColor(0xFD, 0xF0, 0xE4))
text(s, 0.85, 6.17, 11.6, 0.66, [[("Europe and Australia hourly runs: ", {"bold": True, "color": NAVY}), ("half trained, paused on 17 November when the laptop's system disk started corrupting files. Resumable; the latitude dependence from 60°N to 20°S is the next result.", {})]], size=12, space_after=0, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Checks done 16 and 17 November. The tropical result is the honest boundary of the hourly story; the EU/AU runs will say where that boundary sits.")

# ---------------------------------------------------------------- 17 closing
s = dark("What this changes")
text(s, 0.8, 2.0, 5.6, 0.5, "Rules for the paper", size=18, color=TEAL, bold=True, space_after=0)
rules = ["Train on every network you intend to predict.", "Run every input experiment on the hourly target first.", "Detide the target; do not ask the model to learn the tide.", "Seed spread is 0.01. Anything smaller is noise until reseeded."]
rg = [text(s, 0.8, 2.6 + i * 0.85, 5.6, 0.8, [[(f"{i + 1}  ", {"bold": True, "color": TEAL}), (r, {})]], size=16, color=WHITE, space_after=0) for i, r in enumerate(rules)]
text(s, 7.0, 2.0, 5.5, 0.5, "Next", size=18, color=ORANGE, bold=True, space_after=0)
nxt = ["Finish Europe and Australia: the gain across six latitude bands, both hemispheres.",
       "An OSSE with LLC4320 for skill where there is no radar.",
       "Drifters: the 6-hourly GDP product can score an open-ocean inference, not train one.",
       "The JGR Oceans draft: scaffold and figure slots exist, numbers are in."]
ng = [text(s, 7.0, 2.6 + i * 0.85, 5.5, 0.8, [[("→  ", {"bold": True, "color": ORANGE}), (r, {})]], size=16, color=WHITE, space_after=0) for i, r in enumerate(nxt)]
appear(s, [[r] for r in rg] + [ng])
notes(s, "Four rules, four next steps. Then questions.")

prs.save(OUT); R.close()
print("wrote", OUT, "slides:", len(prs.slides), "and", OUT.with_suffix(".pdf").name)
