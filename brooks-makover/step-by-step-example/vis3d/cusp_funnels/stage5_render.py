"""Stage 5: render Figure 2 (two opposite views, labelled k = 24, 14, 4) -> genus3_cusp_funnels.png"""
import numpy as np, sys
import render_lib as R
from PIL import Image, ImageChops
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'cm'; plt.rcParams['font.family'] = 'serif'
# view directions found by an occlusion-aware visibility search (all handles / the k=4 funnel visible)
VIEWS = {'a': ([1.633, 1.758, 4.613], -35.0),     # front: three handles, k=24 and k=14 funnels
         'b': ([-3.4457714891658795, -0.6904719258520976, -3.832741494552125], 0.0)}    # back: k=4 funnel mouth, k=14 funnel
SIZE = (2800, 2800)

def crop(im, m):
    bb = ImageChops.difference(im, Image.new('RGB', im.size, (255, 255, 255))).getbbox()
    return im.crop((max(0, bb[0] - m), max(0, bb[1] - m), min(im.width, bb[2] + m), min(im.height, bb[3] + m))), bb

def panel(name, eye, roll):
    eye = np.array(eye); d = eye / np.linalg.norm(eye)
    ax24 = R.horn[24]['axis']; up = ax24 - (ax24 @ d) * d; up /= np.linalg.norm(up)
    th = np.radians(roll); up = np.cos(th) * up + np.sin(th) * np.cross(d, up)
    disp = R.render([tuple(eye), (0, 0, 0), tuple(up)], f'raw_{name}.png', size=SIZE, zoom=1.0)
    im = Image.open(f'raw_{name}.png').convert('RGB')
    im, bb = crop(im, 140)
    x0, y0 = max(0, bb[0] - 140), max(0, bb[1] - 140)
    PAD = 320
    cv = Image.new('RGB', (im.width + 2 * PAD, im.height + 2 * PAD), 'white'); cv.paste(im, (PAD, PAD))
    x0 -= PAD; y0 -= PAD
    W, H = cv.size
    fig = plt.figure(figsize=(W / 300, H / 300), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(cv); ax.set_axis_off()
    arr = np.asarray(cv.convert('L'))
    for k, (x, y) in disp.items():
        x -= x0; y -= y0; dx, dy = x - W / 2, y - H / 2; nr = np.hypot(dx, dy)
        for t in range(110, 900, 15):               # push the label outward until it sits on white background
            lx, ly = x + t * dx / nr, y + t * dy / nr
            xa, xb = int(max(0, lx - 150)), int(min(W, lx + 150)); ya, yb = int(max(0, ly - 55)), int(min(H, ly + 55))
            if (arr[ya:yb, xa:xb] < 245).mean() < 0.005:
                break
        ax.text(lx, ly, r'$k=%d$' % k, fontsize=21, ha='center', va='center', color='#111111')
    fig.savefig(f'panel_{name}.png', dpi=300); plt.close(fig)
    out, _ = crop(Image.open(f'panel_{name}.png').convert('RGB'), 40)
    return out

a = panel('a', *VIEWS['a']); b = panel('b', *VIEWS['b'])
Hh = 2000
a = a.resize((round(a.width * Hh / a.height), Hh), Image.LANCZOS)
b = b.resize((round(b.width * Hh / b.height), Hh), Image.LANCZOS)
gap = 80
c = Image.new('RGB', (a.width + gap + b.width, Hh + 90), 'white'); c.paste(a, (0, 90)); c.paste(b, (a.width + gap, 90))
fig = plt.figure(figsize=(c.width / 300, c.height / 300), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(c); ax.set_axis_off()
ax.text(30, 60, r'$\mathrm{(a)}$', fontsize=22, va='center'); ax.text(a.width + gap + 30, 60, r'$\mathrm{(b)}$', fontsize=22, va='center')
fig.savefig('genus3_cusp_funnels.png', dpi=300); plt.close(fig)
Image.open('genus3_cusp_funnels.png').convert('RGB').save('genus3_cusp_funnels.png')
print('saved genus3_cusp_funnels.png')
