"""The two figures of the README."""

import matplotlib
import numpy as np
from flint import fmpq

from certificate import candidate
from galerkin import lowest
from inverse import crease, twin

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BODY = np.array([1, 1.3, 1.69])
TWIN = twin(BODY)
INK, GREY, PALE = "#222222", "#6B6B6B", "#B9B9B9"
UP, DOWN = "#C4570E", "#1F5F99"   # the two signs of a vibration
SHORT_COLOR, EVEN_COLOR = "#7A3E9D", "#0B7A5B"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9,
    "axes.titlelocation": "left", "legend.frameon": False})


def vibration(axes, number):
    """The level and, for points on the unit sphere, the derivative
    of its eigenfunction along the normal of the ellipsoid."""
    lam, _, odd = lowest(axes, number, 26)
    x = [fmpq(round(1e9 / s**2), 10**9) for s in axes]
    u = candidate(x, odd[-1], lam[-1], 14)

    def flux(p):
        q = sum(-0.5 * float(s) * sum(e) * p[0]**e[0] * p[1]**e[1]
                * p[2]**e[2] for e, s in u.items())
        return 2 * q * np.sqrt(sum(
            (c / s)**2 for c, s in zip(p, axes)))
    return flux


def picture(axes, flux, pixels=900, half=1.9):
    """The ellipsoid seen from above its long side: shortest axis up,
    longest axis to the right."""
    tilt, turn = np.radians(33), np.radians(-24)
    s = (np.arange(pixels) + 0.5) / pixels * 2 * half - half
    H, V = np.meshgrid(s, -s)
    # screen axes in the order x (up), y (depth), z (right)
    right = np.array([0, np.sin(turn), np.cos(turn)])
    look = np.array([-np.sin(tilt), np.cos(tilt) * np.cos(turn),
                     -np.cos(tilt) * np.sin(turn)])
    up = np.cross(right, look)
    up *= np.sign(up[0])
    start = [H * right[i] + V * up[i] - 9 * look[i] for i in range(3)]
    A = sum((look[i] / axes[i])**2 for i in range(3))
    B = sum(start[i] * look[i] / axes[i]**2 for i in range(3))
    C = sum((start[i] / axes[i])**2 for i in range(3)) - 1
    root = B * B - A * C
    seen = root > 0
    t = (-B - np.sqrt(np.where(seen, root, 0))) / A
    p = [(start[i] + t * look[i]) / axes[i] for i in range(3)]
    n = np.array([p[i] / axes[i] for i in range(3)])
    n /= np.linalg.norm(n, axis=0)
    f = flux(p)
    f = f / np.abs(f[seen]).max()
    color = np.ones((pixels, pixels, 3)) * 0.97
    for sign, name in ((1, UP), (-1, DOWN)):
        rgb = np.array(matplotlib.colors.to_rgb(name))
        w = np.clip(sign * f, 0, 1)[..., None]**0.8
        color = color * (1 - w) + rgb * w
    lamp = np.array([0.80, -0.50, -0.33])
    light = np.clip(np.tensordot(lamp / np.linalg.norm(lamp), n, 1),
                    0, 1)
    color = color * (0.50 + 0.55 * light)[..., None]
    gy, gx = np.gradient(f)
    line = np.clip(1.6 - np.abs(f) / (np.hypot(gx, gy) + 1e-9), 0, 1)
    color *= (1 - 0.75 * line)[..., None]
    edge = np.clip(root / np.nanmax(root) * 60, 0, 1)
    image = np.dstack([np.clip(color, 0, 1), np.where(seen, edge, 0)])
    return image


def bodies():
    fig = plt.figure(figsize=(7.2, 3.35))
    for left, axes, name in (
            (0.0, BODY, "semi-axes 1, 1.3, 1.69"),
            (0.655, TWIN, "semi-axes 0.898, 1.655, 1.686")):
        ax = fig.add_axes([left, 0.12, 0.345, 0.76])
        ax.imshow(picture(axes, vibration(axes, 4)),
                  interpolation="lanczos")
        ax.set_axis_off()
        ax.set_xlim(20, 880)
        ax.set_ylim(790, 110)
        fig.text(left + 0.1725, 0.07, name, ha="center", color=INK)
    ax = fig.add_axes([0.40, 0.12, 0.20, 0.76])
    lam = [lowest(x, 6, 26)[0] for x in (BODY, TWIN)]
    for k in range(6):
        same = k in (0, 1, 3)
        style = dict(color=INK if same else PALE,
                     lw=2.2 if same else 1.4, zorder=3 if same else 2,
                     solid_capstyle="butt")
        ax.plot([0, 0.3], [lam[0][k]] * 2, **style)
        ax.plot([0.7, 1], [lam[1][k]] * 2, **style)
        if same:
            ax.plot([0.3, 0.7], [lam[0][k], lam[1][k]], color=INK,
                    lw=0.9, ls=(0, (2, 2)))
            ax.text(0.5, lam[0][k] + 0.22, f"level {k + 1}",
                    ha="center", va="bottom", fontsize=8,
                    color=INK)
    ax.text(-0.05, lam[0][2], "3", ha="right", va="center",
            fontsize=8, color=GREY)
    ax.text(1.05, lam[1][2], "3", ha="left", va="center", fontsize=8,
            color=GREY)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(5.6, 18.6)
    ax.set_axis_off()
    fig.text(0.5, 0.92, "the first six levels", ha="center",
             color=INK)
    return fig


def map_and_path():
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.2, 3.5), width_ratios=(1.12, 1))
    fig.subplots_adjust(0.075, 0.14, 0.985, 0.91, wspace=0.27)
    # (a) the map of shapes
    bs = np.concatenate([np.linspace(1.003, 1.6, 13),
                         [1.63, 1.655]])
    top, last, image = [], [], []
    for b in bs:
        C = crease(b, 20)
        low, high = b, C[2] - 2e-4
        for _ in range(13):
            c = (low + high) / 2
            low, high = ((low, c) if twin((1, b, c), 20) is not None
                         else (c, high))
        t = twin((1, b, high), 20)
        top.append((b, C[2] / b))
        last.append((b, high / b))
        image.append((t[1] / t[0], t[2] / t[1]))
    top, last, image = map(np.array, (top, last, image))
    ax.fill(*np.concatenate([top, last[::-1]]).T, color=SHORT_COLOR,
            alpha=0.22, lw=0)
    ax.fill(*np.concatenate([top, image[::-1]]).T, color=EVEN_COLOR,
            alpha=0.16, lw=0)
    ax.plot(*top.T, color=INK, lw=1.6)

    def arrow(p, q, **style):
        ax.annotate("", q, p, arrowprops=dict(
            arrowstyle="-|>", shrinkA=0, shrinkB=0,
            mutation_scale=8, **style))
    for b in (1.06, 1.14, 1.22, 1.38, 1.46, 1.54):
        c = 0.55 * np.interp(b, *last.T) + 0.45 * np.interp(b, *top.T)
        t = twin((1, b, c * b), 20)
        arrow((b, c), (t[1] / t[0], t[2] / t[1]), color=GREY, lw=0.7)
    p, q = [(s[1] / s[0], s[2] / s[1]) for s in (BODY, TWIN)]
    arrow(p, q, color=INK, lw=1.3)
    ax.plot(*np.array([p, q]).T, "o", color=INK, ms=4.5)
    ax.text(p[0] - 0.03, p[1] - 0.012, "body", ha="right", va="top")
    ax.text(q[0] + 0.035, q[1] - 0.004, "twin", ha="left",
            va="center")
    ax.annotate("crease: level 4 = level 5", (1.115, 1.565),
                (1.27, 1.66), color=INK, fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.set_xlim(1, 2.2)
    ax.set_ylim(0.985, 1.78)
    ax.set_xlabel("middle / shortest semi-axis")
    ax.set_ylabel("longest / middle semi-axis")
    ax.set_title("a   every body near the crease has a twin")
    # (b) from the body to its twin
    from inverse import EVEN, FIRST, LONG, SHORT, branch
    s = np.linspace(-0.12, 1.12, 63)
    road = [np.exp((1 - r) * np.log(BODY) + r * np.log(TWIN))
            for r in s]
    middle = ((0, 1, 0), 0)
    curves = {w: np.array([branch(x, w, 22)[0] for x in road])
              for w in (FIRST, LONG, middle, SHORT, EVEN)}
    for w in (FIRST, LONG, middle):
        bx.plot(s, curves[w], color=PALE, lw=1.4)
    lower = np.minimum(curves[SHORT], curves[EVEN])
    bx.plot(s, curves[SHORT], color=SHORT_COLOR, lw=1.3,
            ls=(0, (4, 2)))
    bx.plot(s, curves[EVEN], color=EVEN_COLOR, lw=1.3)
    bx.plot(s, lower, color=INK, lw=4, alpha=0.18,
            solid_capstyle="butt")
    for r in (0, 1):
        bx.axvline(r, color=PALE, lw=0.7, zorder=0)
    for w in (FIRST, LONG):
        for r in (0, 1):
            bx.plot(r, np.interp(r, s, curves[w]), "o", color=INK,
                    ms=4.5)
    bx.plot([0, 1], [np.interp(r, s, lower) for r in (0, 1)], "o",
            color=INK, ms=4.5)
    bx.set_xticks([0, 1], ["body", "twin"])
    bx.set_xlim(-0.12, 1.12)
    bx.set_ylim(5.2, 19.4)
    bx.set_ylabel("eigenvalue")
    bx.text(0.5, 6.75, "level 1", color=GREY, ha="center")
    bx.text(0.5, 9.75, "level 2", color=GREY, ha="center",
            va="center")
    bx.text(0.5, 12.05, "level 3", color=GREY, ha="center")
    bx.text(0.96, 18.45, "odd along the\nshortest axis",
            color=SHORT_COLOR, ha="right", va="center", fontsize=8)
    bx.text(0.04, 17.3, "even in all\ndirections", color=EVEN_COLOR,
            ha="left", va="center", fontsize=8)
    bx.text(0.5, 14.3, "level 4", color=INK, ha="center",
            va="center")
    bx.set_title("b   level 4 changes its vibration on the way")
    return fig


if __name__ == "__main__":
    bodies().savefig("two_ellipsoids.png", dpi=220)
    map_and_path().savefig("crease.png", dpi=220)
