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


# ------------------------------------------------------------------ concept diagrams (added Dec 4)
LIGHTG, TINT, CONTOUR = "#5DB487", "#E9F6EF", "#D3D8DF"


def th(x, y, s, size=14, fill=INK, anchor="start", weight=400):
    """Text with a white halo, for labels that sit on top of lines."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" '
            f'font-family="{FONT}" stroke="#fff" stroke-width="4" stroke-linejoin="round" paint-order="stroke">{s}</text>')


def tip(name, color):
    return (f'<marker id="{name}" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" '
            f'markerHeight="12" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{color}"/></marker>')


def gradjump():
    W, H, cx, cy = 720, 300, 630, 190
    b = ["<defs>" + tip("gjP", PURPLE) + tip("gjG", GREEN) + "</defs>"]
    for rx, ry in ((60, 13), (175, 36), (310, 60), (450, 84), (580, 108)):
        b.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="{CONTOUR}" stroke-width="1.5"/>')
    P = [(40, 70), (125, 236), (165, 128), (212, 240), (258, 138), (304, 232), (348, 146), (392, 226), (434, 153)]
    b.append(f'<path d="{path(P)}" fill="none" stroke="{PLAIN}" stroke-width="1.6"/>')
    b += [f'<circle cx="{x}" cy="{y}" r="4.5" fill="{PLAIN}"/>' for x, y in P[:-1]]
    b.append(f'<line x1="258" y1="138" x2="434" y2="153" stroke="{LIGHTG}" stroke-width="2" stroke-dasharray="5 4"/>')
    b.append(f'<line x1="434" y1="153" x2="597" y2="167" stroke="{GREEN}" stroke-width="3.5" marker-end="url(#gjG)"/>')
    b.append(f'<line x1="434" y1="153" x2="449" y2="226" stroke="{PURPLE}" stroke-width="3.5" marker-end="url(#gjP)"/>')
    b.append(f'<circle cx="434" cy="153" r="7.5" fill="#fff" stroke="{INK}" stroke-width="3"/>')
    b.append(f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{MUTED}"/>')
    b.append(th(cx + 12, cy + 5, "lowest loss", 13, MUTED))
    b.append(th(30, 34, "AdamW's updates", 14, INK, weight=700))
    b.append(th(30, 52, "zig-zag across the valley, creep along it", 13, MUTED))
    b.append(th(310, 126, "recent movement", 13, "#2F7D57", "middle"))
    b.append(th(434, 133, "now · update 1,000", 13, INK, "middle", 700))
    b.append(th(468, 194, "jump along the path", 15, GREEN, weight=700))
    b.append(th(468, 212, "continue the recent movement", 13, MUTED))
    b.append(th(450, 256, "gradient step", 15, PURPLE, "middle", 700))
    b.append(th(450, 274, "steepest way down, right here", 13, MUTED, "middle"))
    return svg(W, H, b, "Cartoon of a narrow loss valley. AdamW's updates zig-zag across it. A gradient step points across the "
                        "valley; a jump continues the recent movement along it.")


def speed():
    W, H, x0, x1 = 720, 200, 150, 690
    X = lambda u: x0 + (x1 - x0) * u / 2000
    b = []
    for u in (0, 500, 1000, 1500, 2000):
        b.append(f'<line x1="{X(u):.1f}" x2="{X(u):.1f}" y1="36" y2="148" stroke="{GRID}" stroke-width="1"/>')
        b.append(t(X(u), 166, f"{u:,}", 13, MUTED, "middle"))
    b.append(t((x0 + x1) / 2, 190, "training updates", 13, MUTED, "middle"))
    b.append(t(x0 - 12, 66, "plain AdamW", 15, MUTED, "end", 700))
    b.append(f'<rect x="{x0}" y="46" width="{X(2000) - x0:.1f}" height="28" rx="4" fill="#E1E4E9"/>')
    b.append(t(x0 + 10, 65, "2,000 updates to reach its own final quality", 14, INK))
    b.append(t(x0 - 12, 122, "Claude", 15, GREEN, "end", 700))
    b.append(f'<rect x="{x0}" y="102" width="{X(1368) - x0:.1f}" height="28" rx="4" fill="{GREEN}"/>')
    b.append(t(x0 + 10, 121, "1,368 updates to reach that same quality", 14, "#fff", weight=700))
    b.append(f'<rect x="{X(1368) + 2:.1f}" y="102" width="{X(2000) - X(1368) - 2:.1f}" height="28" rx="4" fill="{TINT}" '
             f'stroke="{GREEN}" stroke-dasharray="4 3"/>')
    b.append(t((X(1368) + X(2000)) / 2, 121, "632 saved", 14, "#17704A", "middle", 700))
    b.append(f'<line x1="{X(1368):.1f}" x2="{X(1368):.1f}" y1="32" y2="140" stroke="{INK}" stroke-width="1.5" stroke-dasharray="3 3"/>')
    b.append(t(X(1368), 24, "update 1,368", 13, INK, "middle", 700))
    return svg(W, H, b, "Plain AdamW needs all 2,000 updates to reach its final quality; Claude's runs reach it at update 1,368, 632 sooner")


def twoways():
    W, H, x0 = 720, 150, 150
    X = lambda p: x0 + p * 2.1
    g0, g1 = X(226), X(247)
    b = [t(x0 - 12, 42, "plain AdamW", 15, MUTED, "end", 700),
         f'<rect x="{x0}" y="22" width="{X(247) - x0:.1f}" height="28" rx="4" fill="#E1E4E9"/>',
         t(X(247) - 10, 41, "247", 14, INK, "end", 700),
         t(x0 - 12, 92, "Claude", 15, GREEN, "end", 700),
         f'<rect x="{x0}" y="72" width="{X(226) - x0:.1f}" height="28" rx="4" fill="{GREEN}"/>',
         t(X(226) - 10, 91, "226", 14, "#fff", "end", 700),
         f'<path d="M{g0:.1f} 106 L{g0:.1f} 114 L{g1:.1f} 114 L{g1:.1f} 106" fill="none" stroke="{INK}" stroke-width="1.5"/>',
         t((g0 + g1) / 2, 134, "gap ≈ 21", 14, INK, "middle", 700),
         t(x0, 134, "final perplexity, mean of seeds 6–8 (lower is better)", 13, MUTED)]
    return svg(W, H, b, "Final perplexity: plain AdamW about 247, Claude about 226, a gap of about 21")


def judge():
    W, H, sx, sy = 720, 272, 40, 140
    b = ["<defs>" + tip("jgA", MUTED) + tip("jgB", INK) + "</defs>"]
    rows = ((55, "no-edit copy", PLAIN, ' stroke-dasharray="7 5"'), (110, "patch 1", INK, ""), (165, "patch 2", INK, ""),
            (220, "patch 3", INK, ""))
    for y, lab, col, dash in rows:
        b.append(f'<path d="M{sx + 11} {sy} C {sx + 60} {sy} {sx + 60} {y} {sx + 110} {y} L 420 {y}" fill="none" '
                 f'stroke="{col}" stroke-width="3"{dash}/>')
        b.append(th(sx + 118, y - 9, lab, 13.5, MUTED if col == PLAIN else INK, weight=700))
        b.append(f'<line x1="420" y1="{y}" x2="452" y2="{min(max(y, 96), 186)}" stroke="{MUTED}" stroke-width="1.6" '
                 f'marker-end="url(#jgA)"/>')
    b.append(f'<circle cx="{sx}" cy="{sy}" r="11" fill="#fff" stroke="{INK}" stroke-width="3"/>')
    b.append(t(sx, sy + 34, "update t", 13, INK, "middle", 700))
    b.append(t(285, 22, "each copy trains 0 updates (judge now) or 50 (lookahead), on the same batches", 13, MUTED, "middle"))
    b.append(f'<rect x="458" y="82" width="160" height="118" rx="10" fill="#F1F3F6" stroke="#D5D9E0"/>')
    lines = (("judge", 15, 700), ("loss on the", 13, 400), ("selection set: keep", 13, 400), ("the best patch only if", 13, 400),
             ("it beats the copy", 13, 400), ("by 2 standard errors", 13, 400))
    for i, (s, size, w) in enumerate(lines):
        b.append(t(538, 104 + i * 17, s, size, INK, "middle", w))
    b.append(f'<line x1="626" y1="141" x2="710" y2="141" stroke="{INK}" stroke-width="2.5" marker-end="url(#jgB)"/>')
    b.append(t(668, 126, "keep training", 13, INK, "middle", 700))
    b.append(t(668, 162, "from the winner", 13, MUTED, "middle"))
    b.append(t(12, 262, "3 patches from one editor: Claude, the jump, a gradient step or random directions", 13, MUTED))
    return svg(W, H, b, "One Part 1 round: an unedited copy and three patched copies train on the same batches; a judge keeps "
                        "the best patch only if it clearly beats the unedited copy")


def averaging():
    W, H = 720, 252
    Y = lambda x: 200 - 140 * ((x - 360) / 240) ** 2
    b = ["<defs>" + tip("avA", GREEN) + "</defs>"]
    b.append(f'<path d="{path([(x, Y(x)) for x in range(110, 611, 5)])}" fill="none" stroke="{INK}" stroke-width="2.2"/>')
    P = [(x, Y(x)) for x in (170, 540, 210, 505, 232, 486, 250, 470)]
    b.append(f'<path d="{path(P)}" fill="none" stroke="{PLAIN}" stroke-width="1.4"/>')
    b += [f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{PLAIN}"/>' for x, y in P[:-2]]
    (ax, ay), (bx, by) = P[-2], P[-1]
    mx = bx + 0.25 * (ax - bx)
    b.append(f'<line x1="{bx}" y1="{by:.1f}" x2="{mx + 6:.1f}" y2="{Y(mx) - 4:.1f}" stroke="{GREEN}" stroke-width="2.5" '
             f'stroke-dasharray="5 4" marker-end="url(#avA)"/>')
    for x, y in ((ax, ay), (bx, by)):
        b.append(f'<circle cx="{x}" cy="{y:.1f}" r="6.5" fill="#fff" stroke="{INK}" stroke-width="2.5"/>')
    b.append(f'<circle cx="{mx:.1f}" cy="{Y(mx):.1f}" r="7" fill="{GREEN}" stroke="#fff" stroke-width="2"/>')
    b.append(t(ax - 14, ay + 12, "update 1,500", 13.5, INK, "end", 700))
    b.append(t(bx + 14, by + 12, "update 2,000 (end)", 13.5, INK, "start", 700))
    b.append(t(mx, 226, "averaged: 25% of the way back", 14, GREEN, "middle", 700))
    b.append(t(mx, 244, "+1.18% on test seeds 1–5", 13, MUTED, "middle"))
    b.append(t(20, 24, "constant learning rate: the weights keep bouncing across the valley", 13.5, MUTED))
    b.append(t(20, 42, "(higher on the page = higher loss)", 12.5, MUTED))
    return svg(W, H, b, "Cartoon: at a constant learning rate the weights bounce across a valley; moving the final weights a "
                        "quarter of the way back toward the update-1,500 weights lands lower")


def prevhead():
    W, H = 720, 338
    b = ["<defs>" + tip("phA", GREEN) + tip("phB", LIGHTG) + "</defs>"]
    X = lambda i: 215 + i * 88

    def row(y, words, arcs, title, sub, faint=()):
        for i, w in enumerate(words):
            last = w == "?"
            fill, stroke = ("#fff", GREEN) if last else ("#F1F3F6", "#CDD2DA")
            dash = ' stroke-dasharray="4 3"' if last else ""
            b.append(f'<rect x="{X(i) - 37}" y="{y}" width="74" height="30" rx="6" fill="{fill}" stroke="{stroke}"{dash}/>')
            b.append(t(X(i), y + 20, w, 14.5, GREEN if last else INK, "middle", 600))
        for (a, c), col, mk in [(arc, GREEN, "phA") for arc in arcs] + [(arc, LIGHTG, "phB") for arc in faint]:
            x1, x2 = X(a), X(c)
            h = 16 + 0.12 * (x1 - x2)
            dash = ' stroke-dasharray="4 3"' if col == LIGHTG else ""
            b.append(f'<path d="M{x1 - 10} {y - 1} C {x1 - 10} {y - h:.1f} {x2 + 10} {y - h:.1f} {x2 + 10} {y - 3}" fill="none" '
                     f'stroke="{col}" stroke-width="2.2"{dash} marker-end="url(#{mk})"/>')
        b.append(t(14, y + 12, title, 14.5, GREEN, weight=700))
        b.append(t(14, y + 30, sub, 13, MUTED))

    words = ["The", "cat", "sat", "on", "the", "mat"]
    row(72, words, [(i, i - 1) for i in range(1, 6)], "previous-token head", "built at update 250")
    row(172, words, [(i, i - 2) for i in range(2, 6)], "two-back head", "update 500")
    row(278, ["Harry", "Potter", "said", "…", "Harry", "?"], [(4, 1)], "induction head", "seed 6, update 1,000", faint=[(1, 0)])
    b.append(t(X(5), 330, "predicts “Potter”", 13.5, GREEN, "middle", 700))
    return svg(W, H, b, "Attention patterns: a previous-token head looks one word back, a two-back head two words back, and an "
                        "induction head finds what came after the last copy of the current word")


def scoreboard():
    W, H, x0, x1, lo, hi = 720, 356, 20, 700, -500, 700
    X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
    Z = X(0)
    neg = lambda s: s.replace("-", "−")
    b = []
    for v in (-400, -200, 200, 400, 600):
        b.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="40" y2="312" stroke="{GRID}" stroke-width="1"/>')
        b.append(t(X(v), 328, neg(f"{v:+,}"), 12.5, MUTED, "middle"))
    b.append(t(Z, 328, "0", 12.5, MUTED, "middle"))
    b.append(f'<line x1="{Z:.1f}" x2="{Z:.1f}" y1="40" y2="312" stroke="{INK}" stroke-width="1.5"/>')
    groups = (
        ("Part 3 test · small GPT · seeds 6–8", (("Claude", 632, "+8.5%", GREEN), ("jump rule", 92, "+1.9%", PURPLE))),
        ("Part 4 practice · GPT-3 Small · seed 301", (("Claude", 212, "+3.7%", GREEN), ("jump rule", -440, "−9.7%", PURPLE))),
        ("Part 4 test, locked · GPT-3 Small · seed 11", (("Claude", -235, "−4.7%", GREEN), ("jump rule", -469, "−11.1%", PURPLE))),
        ("Part 4 rerun, post hoc · seed 11 · bug fixed + more effort", (("Claude, rerun", -282, "−6.3%", LIGHTG),)),
    )
    y = 52
    for heading, bars in groups:
        b.append(th(x0, y, heading, 13.5, INK, weight=700))
        y += 8
        for name, v, pct, col in bars:
            xa, xb = sorted((Z, X(v)))
            num = neg(f"{v:+,}")
            b.append(f'<rect x="{xa:.1f}" y="{y}" width="{xb - xa:.1f}" height="17" rx="3" fill="{col}">'
                     f'<title>{name}: {num} updates sooner, {pct} final perplexity</title></rect>')
            lab, inside = f"{num} · {pct}", (xb - xa) > 110
            ink = INK if col == LIGHTG else "#fff"
            if v >= 0:
                b.append(t(X(v) - 6, y + 13, lab, 12.5, ink, "end", 700) if inside else t(X(v) + 6, y + 13, lab, 12.5, INK, "start", 700))
                b.append(t(Z - 8, y + 13, name, 13, col, "end", 700))
            else:
                b.append(t(X(v) + 6, y + 13, lab, 12.5, ink, "start", 700) if inside else t(X(v) - 6, y + 13, lab, 12.5, INK, "end", 700))
                b.append(t(Z + 8, y + 13, name, 13, GREEN if col == LIGHTG else col, "start", 700))
            y += 23
        y += 22
    b.append(t(360, 348, "updates sooner than plain AdamW, same seed (right = better); % = final perplexity gain", 13, MUTED, "middle"))
    return svg(W, H, b, "Updates sooner than plain AdamW: Part 3 test Claude +632, rule +92; Part 4 practice Claude +212, rule -440; "
                        "Part 4 test Claude -235, rule -469; Part 4 rerun Claude -282")


html = html.replace("<!--SVG twin-->", twin()).replace("<!--SVG sooner-->", sooner()).replace("<!--SVG head-->", head())
for name, fn in (("gradjump", gradjump), ("speed", speed), ("twoways", twoways), ("judge", judge), ("averaging", averaging),
                 ("prevhead", prevhead), ("scoreboard", scoreboard)):
    html = html.replace(f"<!--SVG {name}-->", fn())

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
