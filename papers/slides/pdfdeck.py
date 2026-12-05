"""Matplotlib twin of the python-pptx deck: same inch coordinates, one PDF page per slide.
Text is laid out word by word with measured widths so per-run bold/colour and wrapping match the slide."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Ellipse
from matplotlib import font_manager
from PIL import Image

W, H = 13.333, 7.5


def _font(name):
    try:
        font_manager.findfont(name, fallback_to_default=False); return name
    except Exception:
        return {"Cambria": "DejaVu Serif", "Calibri": "DejaVu Sans"}.get(name, "DejaVu Sans")


class Renderer:
    def __init__(self, path):
        self.pdf = PdfPages(path); self.fig = None; self.ax = None
        self.fonts = {"Cambria": _font("Cambria"), "Calibri": _font("Calibri")}

    def page(self, rgb):
        self.flush()
        self.fig = plt.figure(figsize=(W, H), dpi=100)
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, W); self.ax.set_ylim(H, 0); self.ax.axis("off")
        self.fig.patch.set_facecolor(rgb)
        self.renderer = self.fig.canvas.get_renderer()

    def flush(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig); plt.close(self.fig); self.fig = None

    def close(self):
        self.flush(); self.pdf.close()

    # ---- primitives (inches from the top-left) ----
    def card(self, x, y, w, h, color, radius=0.12):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=color, ec="none"))

    def oval(self, x, y, w, h, color):
        self.ax.add_patch(Ellipse((x + w / 2, y + h / 2), w, h, fc=color, ec="none"))

    def picture(self, path, x, y, w, h):
        im = Image.open(path).convert("RGB")
        self.ax.imshow(im, extent=[x, x + w, y + h, y], aspect="auto", interpolation="lanczos", zorder=2)

    def _measure(self, s, size, family, bold, italic):
        t = self.ax.text(0, 0, s, fontsize=size, fontfamily=family, fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal")
        bb = t.get_window_extent(self.renderer); t.remove()
        return bb.width / self.fig.dpi

    def text(self, x, y, w, h, paras, size, color, bold, font, align, anchor_middle, space_after, line, italic, indent=0.0, bullet=None):
        """paras: list of paragraphs; paragraph = list of (text, opts). opts: size,color,bold,italic,font."""
        family = self.fonts.get(font, font)
        lines = []  # (height, [(word, xoff, style)...], width)
        for p in paras:
            runs = [(p, {})] if isinstance(p, str) else p
            psize = max(r[1].get("size", size) for r in runs)
            lh = psize * 1.2 * line / 72
            cur, curw, first = [], 0.0, True
            avail = w - (indent if bullet else 0)
            space = self._measure(" ", psize, family, False, False)
            for t, o in runs:
                st = dict(size=o.get("size", size), color=o.get("color", color), bold=o.get("bold", bold), italic=o.get("italic", italic), family=self.fonts.get(o.get("font", font), family))
                for word in t.split(" "):
                    if word == "":
                        continue
                    ww = self._measure(word, st["size"], st["family"], st["bold"], st["italic"])
                    if cur and curw + space + ww > avail:
                        lines.append((lh, cur, curw, first)); cur, curw, first = [], 0.0, False
                    xoff = curw + (space if cur else 0.0)
                    cur.append((word, xoff, st)); curw = xoff + ww
            lines.append((lh, cur, curw, first))
            lines.append((space_after / 72, None, 0, False))
        total = sum(l[0] for l in lines)
        cy = y + (h - total) / 2 if anchor_middle else y
        for lh, words, lw, first in lines:
            if words is None:
                cy += lh; continue
            base = cy + lh * 0.8
            x0 = x + (indent if bullet else 0)
            if align == "center":
                x0 = x + (w - lw) / 2
            elif align == "right":
                x0 = x + w - lw
            if bullet and first:
                self.ax.text(x, base, bullet, fontsize=words[0][2]["size"] if words else size, fontfamily=family, color=color, va="baseline", ha="left")
            for word, xoff, st in words:
                self.ax.text(x0 + xoff, base, word, fontsize=st["size"], fontfamily=st["family"], color=st["color"], va="baseline", ha="left",
                             fontweight="bold" if st["bold"] else "normal", fontstyle="italic" if st["italic"] else "normal", zorder=3)
            cy += lh
