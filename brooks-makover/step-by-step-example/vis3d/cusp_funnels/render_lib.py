"""Stage 5 helpers: render the assembled surface (exact clipped sphere + horns/handles, ideal edges, horocycle rings)."""
import numpy as np, pickle, sys
import pyvista as pv
from round_holes import hole_field
from assemble import frame_from

A = pickle.load(open('assembled.pkl', 'rb'))
V, Fc, NB = A['verts'], A['faces'], A['nbase']
horn, loops, centre = A['horn_info'], A['loops'], A['centre']
rim_info = dict(A['rim_info'])
for key, L in loops.items():              # fallback: interpolate actual rim
    if key not in rim_info:
        n = centre[key]; u, v = frame_from(n)
        P = V[L]; rho = np.arccos(np.clip(P @ n, -1, 1)); phi = np.arctan2(P @ v, P @ u)
        o = np.argsort(phi)
        rim_info[key] = dict(n=n, u=u, v=v, interp=(phi[o], rho[o]))


def field(info, P):
    if 'interp' not in info:
        return hole_field(info, P)
    n, u, v = info['n'], info['u'], info['v']
    rho = np.arccos(np.clip(P @ n, -1, 1)); phi = np.arctan2(P @ v, P @ u)
    ps, rs = info['interp']
    r = np.interp(phi, np.r_[ps - 2 * np.pi, ps, ps + 2 * np.pi], np.r_[rs, rs, rs])
    return rho - r


CORE = np.array([0.925, 0.915, 0.875])
HC = {24: np.array([0.13, 0.38, 0.66]), 14: np.array([0.86, 0.47, 0.13]), 4: np.array([0.18, 0.58, 0.32])}

# ---------------- exact sphere, clipped along the analytic rims
sph = pv.Icosphere(radius=1.0, nsub=7)
P = np.asarray(sph.points); P = P / np.linalg.norm(P, axis=1)[:, None]; sph.points = P
f = np.full(len(P), np.inf)
for key, info in rim_info.items():
    f = np.minimum(f, field(info, P))
sph.point_data['f'] = f
sph = sph.clip_scalar(scalars='f', value=0.0, invert=False)
Q = np.asarray(sph.points)
sph.point_data['Normals'] = Q / np.linalg.norm(Q, axis=1)[:, None]
sph.point_data.active_normals_name = 'Normals'
sph.point_data['rgb'] = np.tile((CORE * 255).astype(np.uint8), (sph.n_points, 1))

# ---------------- attachments (horns + handles)
att_faces = Fc[Fc.max(1) >= NB]
att = pv.PolyData(V, np.hstack([np.full((len(att_faces), 1), 3), att_faces]).ravel())
att = att.compute_normals(consistent_normals=True, auto_orient_normals=False, split_vertices=False)
Nr = np.array(att.point_data['Normals'])
rimv = np.unique(att_faces[att_faces < NB])
radial = V[rimv] / np.linalg.norm(V[rimv], axis=1)[:, None]
# orient: at horn/handle vertices next to the rim, the outward normal should roughly follow the rim's radial direction
sgn = np.sign(np.median((Nr[rimv] * radial).sum(1)))
Nr *= sgn; Nr[rimv] = radial
att.point_data['Normals'] = Nr; att.point_data.active_normals_name = 'Normals'
col = np.tile(CORE, (len(V), 1))
WHITE = np.ones(3)
for k, info in horn.items():
    for i, ring in enumerate(info['rings']):
        w = min(1.0, i / 4.0); w = w * w * (3 - 2 * w)
        c = (1 - w) * CORE + w * HC[k]
        if info['us'][i] > info['u_cut'] + 1e-9:          # removed tail beyond the truncation horocycle
            c = 0.38 * HC[k] + 0.62 * WHITE
        col[ring] = c
att.point_data['rgb'] = (np.clip(col, 0, 1) * 255).astype(np.uint8)
NRM = Nr


def lift(idx, eps=0.0045):
    return V[idx] + eps * NRM[idx]


def slerp_fill(pts, n_between=6):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, n_between + 2)[1:]:
            q = (1 - t) * a + t * b; out.append(q)
    return np.array(out)


def surface_line(idx, R=1.0045):
    out = []
    for a, b in zip(idx[:-1], idx[1:]):
        if a < NB and b < NB:
            pa, pb = V[a] / np.linalg.norm(V[a]), V[b] / np.linalg.norm(V[b])
            ang = np.arccos(np.clip(pa @ pb, -1, 1)); n = max(2, int(ang / 0.01))
            for t in np.linspace(0, 1, n)[:-1]:
                q = (1 - t) * pa + t * pb; out.append(R * q / np.linalg.norm(q))
        else:
            pa = V[a] / np.linalg.norm(V[a]) * R if a < NB else lift([a])[0]
            pb = V[b] / np.linalg.norm(V[b]) * R if b < NB else lift([b])[0]
            for t in np.linspace(0, 1, 4)[:-1]:
                out.append((1 - t) * pa + t * pb)
    b = idx[-1]
    out.append(V[b] / np.linalg.norm(V[b]) * R if b < NB else lift([b])[0])
    return np.array(out)


def tube(pts, r):
    line = pv.lines_from_points(pts)
    return line.tube(radius=r, n_sides=10)


def add_lines(p, ideal=True):
    if ideal:
        for E in A['ideal_lines']:
            p.add_mesh(tube(surface_line(E['surface']), 0.0042), color='#3b3b3b', smooth_shading=True)
            for hp in (E['horn_start'], E['horn_end']):
                info = next(inf for inf in horn.values() if hp[0] in inf['rings'][0])
                ic = int(np.argmin(np.abs(info['us'] - info['u_cut'])))
                p.add_mesh(tube(lift(hp[:ic + 1], 0.004), 0.0036), color='#2b2b2b', smooth_shading=True)
                p.add_mesh(tube(lift(hp[ic:], 0.004), 0.0030), color='#9a9a9a', smooth_shading=True)
    for k, info in horn.items():
        us = info['us']
        for uu, rad, colr in [(0.0, 0.0055, '#1e1e1e')] + [(u, 0.0042, '#1e1e1e') for u in info['u_lev']] + [(info['u_cut'], 0.0085, '#c62828')]:
            i = int(np.argmin(np.abs(us - uu)))
            ring = info['rings'][i]
            pts = lift(ring + ring[:1], 0.006)
            p.add_mesh(tube(pts, rad), color=colr, smooth_shading=True)


def render(cam, out, size=(2400, 2000), zoom=1.0, ideal=True, parallel=False):
    p = pv.Plotter(off_screen=True, window_size=size, lighting='none')
    p.set_background('white')
    for m in (sph, att):
        act = p.add_mesh(m, scalars='rgb', rgb=True, smooth_shading=False,
                         ambient=0.30, diffuse=0.72, specular=0.22, specular_power=40)
        act.prop.interpolation = 'phong'
    add_lines(p, ideal)
    eye = np.array(cam[0], float); up = np.array(cam[2], float)
    fwd = -eye / np.linalg.norm(eye); right = np.cross(fwd, up); right /= np.linalg.norm(right); up2 = np.cross(right, fwd)
    for pos, inten in ((eye + 3 * up2 + 2 * right, 0.80), (eye - 2 * right + 0.5 * up2, 0.35), (-eye + up2, 0.25)):
        p.add_light(pv.Light(position=tuple(pos), focal_point=(0, 0, 0), light_type='scene light', intensity=inten))
    p.camera_position = cam
    p.reset_camera()
    if parallel:
        p.enable_parallel_projection()
    p.camera.zoom(zoom)
    try:
        p.enable_anti_aliasing('ssaa')
    except Exception:
        pass
    p.render()
    p.screenshot(out)
    ren = p.renderer; disp = {}
    for k, info in horn.items():
        w = info['tip'] + 0.10 * info['axis']
        ren.SetWorldPoint(*w, 1.0); ren.WorldToDisplay(); x, y, _ = ren.GetDisplayPoint()
        disp[k] = (x, size[1] - y)
    p.close()
    return disp


def autocrop(fn, margin=20):
    from PIL import Image, ImageChops
    im = Image.open(fn).convert('RGB')
    bg = Image.new('RGB', im.size, (255, 255, 255))
    bb = ImageChops.difference(im, bg).getbbox()
    if bb:
        x0, y0, x1, y1 = bb
        im.crop((max(0, x0 - margin), max(0, y0 - margin), min(im.width, x1 + margin), min(im.height, y1 + margin))).save(fn)


