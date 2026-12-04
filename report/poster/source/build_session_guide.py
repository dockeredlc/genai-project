"""Build report/poster/poster_session_guide.html: inline the poster pages and draw three small figures from figdata.tex.

    python3 report/poster/source/build_session_guide.py    # needs soffice (LibreOffice) and pdftoppm; then print the PDF with Chrome

The poster pictures come from the revised poster (report/poster/poster_editable_packet/poster_editable.pptx), rendered with
LibreOffice in a throwaway profile that holds the poster fonts, so nothing gets installed.
"""
import base64
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
OUT = ROOT / "report" / "poster" / "poster_session_guide.html"
html = (HERE / "session_guide_template.html").read_text()
fig = (ROOT / "report" / "final" / "figdata.tex").read_text()

GREEN, PURPLE, PLAIN, INK, MUTED, GRID = "#1E8E5A", "#7048C2", "#8D939E", "#16181D", "#555C69", "#E6E8EC"
FONT = "-apple-system, BlinkMacSystemFont, Segoe UI, Inter, Helvetica, Arial, sans-serif"


def macro(name):
    m = re.search(r"\\def\\" + name + r"\{([^}]*)\}", fig)
    return m.group(1)


def pts(name):
    return [(float(a), float(b)) for a, b in re.findall(r"\(([-\d.]+),([-\d.]+)\)", macro(name))]


def t(x, y, s, size=14, fill=INK, anchor="start", weight=400, italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-family="{FONT}"{st}>{s}</text>')


def path(points):
    return " ".join(("M" if i == 0 else "L") + f"{x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" xmlns="http://www.w3.org/2000/svg">'
            + "".join(body) + "</svg>")


# ------------------------------------------------------------------ twin test (schematic)
def twin():
    b = []
    b.append('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             f'<path d="M0 0 L10 5 L0 10 z" fill="{MUTED}"/></marker></defs>')
    b.append(f'<line x1="20" y1="104" x2="236" y2="104" stroke="{PLAIN}" stroke-width="5" stroke-linecap="round"/>')
    b.append(t(24, 88, "training, updates 0 … t", 14, MUTED))
    b.append(f'<circle cx="244" cy="104" r="11" fill="#fff" stroke="{INK}" stroke-width="3"/>')
    b.append(t(236, 136, "snapshot the whole", 13.5, INK, "end", 600))
    b.append(t(236, 153, "training state", 13.5, INK, "end", 600))
    # edited branch
    b.append(f'<path d="M255 98 C 300 60, 310 52, 350 52 L 600 52" fill="none" stroke="{GREEN}" stroke-width="5" stroke-linecap="round"/>')
    b.append(f'<rect x="337" y="39" width="26" height="26" rx="4" fill="{GREEN}" transform="rotate(45 350 52)"/>')
    b.append(t(372, 36, "edit: W ← W + ΔW, then keep training", 14, GREEN, "start", 700))
    # twin branch
    b.append(f'<path d="M255 110 C 300 150, 310 158, 350 158 L 600 158" fill="none" stroke="{PLAIN}" stroke-width="5" '
             'stroke-dasharray="10 8" stroke-linecap="round"/>')
    b.append(t(372, 184, "twin: the same run with no edit", 14, MUTED, "start", 700))
    b.append(t(478, 110, "same batches, same random numbers", 13.5, MUTED, "middle", 400, True))
    # gain bracket
    b.append(f'<line x1="626" y1="56" x2="626" y2="154" stroke="{INK}" stroke-width="2" marker-start="url(#ah)" marker-end="url(#ah)"/>')
    b.append(t(640, 96, "gain =", 14, INK, "start", 700))
    b.append(t(640, 114, "twin's loss −", 13.5, INK))
    b.append(t(640, 131, "edited loss", 13.5, INK))
    return svg(760, 200, b, "Diagram of the twin test: one snapshot, two branches, one with the edit")


# ------------------------------------------------------------------ updates sooner (real Part 3 mean curves)
def sooner():
    adam, claude = pts("pthreeAdam"), pts("pthreeClaude")
    q, reach = float(macro("pthreeQ")), float(macro("pthreeReachClaude"))
    W, H, L, R, T, B = 760, 330, 62, 600, 22, 268
    X = lambda u: L + (u - 500) / 1500 * (R - L)
    Y = lambda p: T + (420 - p) / 220 * (B - T)
    b = []
    b.append('<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             f'<path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker></defs>')
    for v in (250, 300, 350, 400):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        b.append(t(L - 10, Y(v) + 5, str(v), 13, MUTED, "end"))
    for u in (500, 1000, 1500, 2000):
        b.append(t(X(u), B + 22, f"{u:,}", 13, MUTED, "middle"))
    b.append(t(L - 50, T - 6, "perplexity (lower is better)", 13, MUTED))
    b.append(t((L + R) / 2, B + 44, "update", 13, MUTED, "middle"))
    b.append(f'<path d="{path([(X(u), Y(p)) for u, p in adam])}" fill="none" stroke="{PLAIN}" stroke-width="3" stroke-dasharray="9 7"/>')
    b.append(f'<path d="{path([(X(u), Y(p)) for u, p in claude])}" fill="none" stroke="{GREEN}" stroke-width="4" stroke-linejoin="round"/>')
    # target level and reach
    b.append(f'<line x1="{X(500):.1f}" x2="{X(2000):.1f}" y1="{Y(q):.1f}" y2="{Y(q):.1f}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="2 5"/>')
    b.append(f'<line x1="{X(reach):.1f}" x2="{X(reach):.1f}" y1="{Y(q):.1f}" y2="{B - 4}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="2 5"/>')
    b.append(f'<circle cx="{X(reach):.1f}" cy="{Y(q):.1f}" r="6" fill="{GREEN}" stroke="#fff" stroke-width="2"/>')
    b.append(f'<line x1="{X(reach) + 3:.1f}" x2="{X(2000) - 3:.1f}" y1="{B - 14}" y2="{B - 14}" stroke="{INK}" stroke-width="2" marker-start="url(#ar)" marker-end="url(#ar)"/>')
    b.append(t((X(reach) + X(2000)) / 2, B - 22, "632 updates sooner", 14.5, INK, "middle", 700))
    b.append(t(X(reach) - 10, Y(q) + 22, f"Claude reaches it at {reach:,.0f}", 13.5, GREEN, "end", 700))
    b.append(t(X(505), Y(q) - 8, f"plain's final level ≈ {q:.0f}", 13, INK, "start", 600))
    # end labels
    ya, yc = Y(adam[-1][1]), Y(claude[-1][1])
    b.append(t(R + 12, ya - 4, "plain AdamW", 14, MUTED, "start", 700))
    b.append(t(R + 12, ya + 13, f"ends at {adam[-1][1]:.1f}", 13, MUTED))
    b.append(t(R + 12, yc + 10, "Claude", 14, GREEN, "start", 700))
    b.append(t(R + 12, yc + 27, f"ends at {claude[-1][1]:.1f}", 13, GREEN))
    return svg(W, H, b, "Part 3 mean curves: Claude reaches plain AdamW's final level 632 updates sooner")


# ------------------------------------------------------------------ the head Claude built, and every final model's best head
def head():
    W, H, L, R, T, B = 760, 296, 56, 430, 50, 242
    X = lambda u: L + (u - 250) / 1500 * (R - L)
    Y = lambda v: T + (1 - v) * (B - T)
    b = []
    for v in (0, 0.5, 1):
        b.append(f'<line x1="{L}" x2="{R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        b.append(t(L - 10, Y(v) + 5, f"{v:g}", 13, MUTED, "end"))
    for u in (250, 750, 1250, 1750):
        b.append(t(X(u), B + 22, f"{u:,}", 13, MUTED, "middle"))
    b.append(t(L - 44, 18, "attention on the previous token", 13, MUTED))
    b.append(t((L + R) / 2, B + 44, "update (seed 6)", 13, MUTED, "middle"))
    for nm in ("headLA", "headLC", "headLD"):
        b.append(f'<path d="{path([(X(u), Y(v)) for u, v in pts(nm)])}" fill="none" stroke="{PLAIN}" stroke-width="2" opacity=".8"/>')
    hb = pts("headLB")
    b.append(f'<line x1="{X(250):.1f}" x2="{X(250):.1f}" y1="{T - 4}" y2="{B}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="2 5"/>')
    b.append(t(X(250) + 6, T + 10, "Claude's push", 13, INK, "start", 600))
    b.append(f'<path d="{path([(X(u), Y(v)) for u, v in hb])}" fill="none" stroke="{GREEN}" stroke-width="4" stroke-linejoin="round"/>')
    for u, v in hb:
        b.append(f'<circle cx="{X(u):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{GREEN}"/>')
    b.append(t(X(250) + 12, Y(0.07), f"{hb[0][1]:.2f}", 14, GREEN, "start", 700))
    b.append(t(X(500) + 8, Y(hb[1][1]) + 18, f"{hb[1][1]:.2f}", 14, GREEN, "start", 700))
    b.append(t(X(1750), Y(hb[-1][1]) - 12, f"{hb[-1][1]:.2f}", 14, GREEN, "end", 700))
    b.append(t(X(1000), Y(0.2) + 4, "the other layer-0 heads", 13, MUTED, "middle"))
    # right: best previous-token head in each final model
    x0 = 520
    b.append(t(x0 - 20, 18, "best previous-token head, end of training", 13, MUTED))
    for v in (0, 0.5, 1):
        b.append(f'<line x1="{x0}" x2="{W - 20}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
    cols = (("plain", "endHeadPlain", PLAIN), ("rule", "endHeadRule", PURPLE), ("Claude", "endHeadClaude", GREEN))
    for i, (lab, nm, col) in enumerate(cols):
        cx = x0 + 40 + i * 76
        vals = [float(v) for v in macro(nm).split(",")]
        for j, v in enumerate(vals):
            b.append(f'<circle cx="{cx + (j - 1) * 11:.1f}" cy="{Y(v):.1f}" r="6" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
        b.append(t(cx, B + 22, lab, 13.5, col if lab != "plain" else MUTED, "middle", 700))
        b.append(t(cx, Y(max(vals)) - 12, macro(nm + "Range").replace("--", "–"), 12.5, MUTED, "middle"))
    b.append(t(x0 + 116, B + 44, "seeds 6, 7, 8", 13, MUTED, "middle"))
    return svg(W, H, b, "Claude's previous-token head sharpened during training; only Claude's final models have one")


html = html.replace("<!--SVG twin-->", twin()).replace("<!--SVG sooner-->", sooner()).replace("<!--SVG head-->", head())

alts = {4: "Panel 1, motivation", 5: "Panel 2, setup", 6: "Panel 3, method", 7: "Panel 4, do edits last",
        8: "Panel 5, gains with a judge", 9: "Panel 6, 632 updates sooner", 10: "Panel 7, GPT-3 Small",
        11: "Panel 8, what worked and what broke", 12: "Panel 9, takeaways and AI use"}
PPTX = ROOT / "report/poster/poster_editable_packet/poster_editable.pptx"
PAGES = Path(tempfile.mkdtemp())
fonts = PAGES / "profile" / "user" / "fonts"
fonts.mkdir(parents=True)
for f in (ROOT / "report/poster/fonts").glob("*.ttf"):
    shutil.copy(f, fonts)
subprocess.run(["soffice", f"-env:UserInstallation=file://{PAGES / 'profile'}", "--headless", "--convert-to", "pdf", "--outdir", str(PAGES), str(PPTX)],
               check=True, capture_output=True)
subprocess.run(["pdftoppm", "-jpeg", "-jpegopt", "quality=86", "-r", "120", str(PAGES / "poster_editable.pdf"), str(PAGES / "p")], check=True)
for page, alt in alts.items():
    data = base64.b64encode((PAGES / f"p-{page:02d}.jpg").read_bytes()).decode()
    html = html.replace(f"<!--IMG {page}-->", f'<img alt="{alt}" loading="lazy" src="data:image/jpeg;base64,{data}">')

left = re.findall(r"<!--(IMG|SVG)[^>]*-->", html)
if left:
    sys.exit(f"unreplaced markers: {left}")
OUT.write_text(html)
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
