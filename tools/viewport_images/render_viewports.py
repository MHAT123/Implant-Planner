"""Render panoramic, cross-sectional and axial viewport PNGs from a dental CBCT.

Array index order is (z, y, x). Image is LPS with identity direction:
+x = patient Left, +y = Posterior, +z = Superior. Spacing 0.5 mm isotropic.
"""
import json
import sys

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/vp_out"
SP = 0.5  # mm per voxel
LO, HI = 150.0, 1450.0  # display window (level ~800, width ~1300)

YELLOW = (0xF2, 0xC1, 0x4E)
TI = (0xC9, 0xD1, 0xD9)
TI_DARK = (0x6E, 0x78, 0x82)
GREEN = (0x3D, 0xBE, 0x8B)
LILAC = (0xD4, 0xA1, 0xE6)

img = sitk.ReadImage((sys.argv[1] if len(sys.argv) > 1 else "/tmp/td") + "/pre_cbct.nii.gz")
V = sitk.GetArrayFromImage(img).astype(np.float32)
L = sitk.GetArrayFromImage(sitk.ReadImage((sys.argv[1] if len(sys.argv) > 1 else "/tmp/td") + "/pre_labels.nii.gz")).astype(np.uint8)
origin = np.array(img.GetOrigin())


def window(a):
    g = np.clip((a - LO) / (HI - LO), 0, 1)
    return (g ** 0.9 * 255).astype(np.uint8)


def sample(vol, z, y, x, order=1):
    return ndi.map_coordinates(vol, [z, y, x], order=order, mode="constant", cval=0)


def to_rgb(grey):
    return np.repeat(grey[..., None], 3, axis=2).astype(np.float32)


def blend(rgb, mask, color, alpha):
    c = np.array(color, np.float32)
    rgb[mask] = rgb[mask] * (1 - alpha) + c * alpha
    return rgb


def outline(mask, width=1):
    er = ndi.binary_erosion(mask, iterations=width)
    return mask & ~er


# ---------------------------------------------------------------- arch fit
zl = np.arange(62, 100)  # lower tooth crown/root + alveolar level
pts = np.argwhere(np.isin(L[zl], (2, 4)))  # (k, y, x)
# keep the body: drop ramus voxels (far posterior)
ys, xs = pts[:, 1].astype(float), pts[:, 2].astype(float)
keep = ys < np.percentile(ys, 92)
coef = np.polyfit(xs[keep], ys[keep], 2)  # y = f(x)
x_lo, x_hi = np.percentile(xs, 0.5), np.percentile(xs, 99.5)
xf = np.linspace(x_lo, x_hi, 4000)
yf = np.polyval(coef, xf)
seg = np.hypot(np.diff(xf), np.diff(yf)) * SP
s_mm = np.concatenate([[0], np.cumsum(seg)])
arch_len = float(s_mm[-1])
print(f"arch fit y = {coef[0]:.5f} x^2 + {coef[1]:.3f} x + {coef[2]:.1f}; x {x_lo:.0f}..{x_hi:.0f}; arch length {arch_len:.1f} mm")


def arch_at(s):
    """Point (x, y) in voxels and outward (buccal) unit normal at arc length s (mm)."""
    x = np.interp(s, s_mm, xf)
    y = np.polyval(coef, x)
    d = np.polyval(np.polyder(coef), x)
    n = np.stack([d, -np.ones_like(d)], -1)  # outward when the arch opens posteriorly (+y)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return x, y, n


# ---------------------------------------------------------------- panoramic
Z0, Z1 = 22.0, 172.0  # voxel z range: below mandible -> above upper crowns
z_mm = (Z1 - Z0) * SP
px = max(arch_len / 1400, z_mm / 520)
W, H = int(round(arch_len / px)), int(round(z_mm / px))
s_cols = (np.arange(W) + 0.5) * px
z_rows = Z1 - (np.arange(H) + 0.5) * px / SP  # top row = superior
cx, cy, cn = arch_at(s_cols)
offs = np.linspace(-8, 8, 33) / SP  # +-8 mm slab, in voxels
ZZ = np.broadcast_to(z_rows[:, None, None], (H, W, len(offs)))
XX = np.broadcast_to((cx[:, None] + cn[:, 0:1] * offs[None])[None], (H, W, len(offs)))
YY = np.broadcast_to((cy[:, None] + cn[:, 1:2] * offs[None])[None], (H, W, len(offs)))
vals = sample(V, ZZ.ravel(), YY.ravel(), XX.ravel()).reshape(H, W, len(offs))
pano = vals.mean(-1) * 0.6 + vals.max(-1) * 0.4 * 0.85  # slab mean with some MIP for contrast
canal_p = (sample((L == 5).astype(np.float32), ZZ.ravel(), YY.ravel(), XX.ravel(), 0)
           .reshape(H, W, len(offs)).max(-1) > 0)
rgb = to_rgb(window(pano))
rgb = blend(rgb, outline(canal_p, 2), YELLOW, 0.7)
canvas = np.zeros((520, 1400, 3), np.uint8)
oy, ox = (520 - H) // 2, (1400 - W) // 2
canvas[oy:oy + H, ox:ox + W] = rgb.clip(0, 255).astype(np.uint8)
Image.fromarray(canvas).save(f"{OUT}/panoramic.png")
marks = []
for s in np.linspace(0, arch_len, 9):
    xv, yv, _ = arch_at(np.array([s]))
    marks.append({"arc_mm": round(float(s), 2),
                  "px": [round(ox + s / px, 1), round(oy + H / 2, 1)],
                  "voxel_xy": [round(float(xv[0]), 1), round(float(yv[0]), 1)]})
json.dump({"arch_length_mm": round(arch_len, 2),
           "z_range_voxel": [Z0, Z1],
           "z_range_mm_lps": [Z0 * SP + origin[2], Z1 * SP + origin[2]],
           "pixel_size_mm": round(px, 4),
           "image_size": [1400, 520],
           "content_box_px": [ox, oy, W, H],
           "left_of_image": "patient right",
           "top_of_image": "superior",
           "slab_mm": 16, "projection": "0.6*mean + 0.34*max over +-8 mm along arch normal",
           "arc_positions": marks}, open(f"{OUT}/panoramic_meta.json", "w"), indent=2)
print(f"panoramic {W}x{H} content, {px:.4f} mm/px")

# ---------------------------------------------------------------- cross-section site
# patient left = +x. Scan the left posterior arch for an arc position with canal in the plane.
mid_s = float(np.interp(-coef[1] / (2 * coef[0]), xf, s_mm))
best = None
for d in np.arange(22, 36, 0.5):  # mm distally from midline ~ first molar region
    s = mid_s + d
    x, y, n = arch_at(np.array([s]))
    o = np.arange(-30, 31)
    zz = np.arange(30, 110)
    Zs, Os = np.meshgrid(zz, o, indexing="ij")
    lab = sample(L.astype(np.float32), Zs.ravel(), (y + n[0, 1] * Os).ravel(), (x + n[0, 0] * Os).ravel(), 0)
    nc = int((lab == 5).sum())
    if nc > 0 and (best is None or abs(d - 28) < abs(best[0] - 28)):
        best = (d, s, nc)
d_site, s_site, _ = best
print(f"cross-section site {d_site:.1f} mm distal of midline (patient left), arc s={s_site:.1f} mm")

FOV = 36.0  # mm
N = 520
cpx = FOV / N
sx, sy, sn = arch_at(np.array([s_site]))
sx, sy, sn = float(sx[0]), float(sy[0]), sn[0]
# vertical centre: middle of the mandible in this plane
zc = 0.5 * (float(np.argwhere(L[:, int(round(sy)), int(round(sx))] == 2).min()) + 100)
u = (np.arange(N) - N / 2 + 0.5) * cpx  # mm, horizontal: + = buccal -> image LEFT (buccal on left)
v = (N / 2 - np.arange(N) - 0.5) * cpx  # mm, vertical: + = superior
UU, VV = np.meshgrid(-u, v)  # flip so buccal appears on image left
Xs = sx + sn[0] * UU / SP
Ys = sy + sn[1] * UU / SP
Zs = zc + VV / SP
# 1 mm thick slab average along the tangent
tan = np.array([-sn[1], sn[0]])
acc = np.zeros((N, N), np.float32)
for t in (-1, 0, 1):
    acc += sample(V, Zs.ravel(), (Ys + tan[1] * t).ravel(), (Xs + tan[0] * t).ravel()).reshape(N, N)
cs = acc / 3
labc = sample(L.astype(np.float32), Zs.ravel(), Ys.ravel(), Xs.ravel(), 0).reshape(N, N).astype(np.uint8)
mand = labc == 2
canal = labc == 5

# crest: ridge centre = mean horizontal position of mandible in its upper 12 mm; crest = topmost bone there
rows = np.where(mand.any(1))[0]
top_row = rows.min()
upper = mand.copy(); upper[top_row + int(12 / cpx):] = False
cols = np.where(upper.any(0))[0]
ridge_c = int(round(np.argwhere(upper)[:, 1].mean()))
col_band = mand[:, ridge_c - 2:ridge_c + 3].any(1)
crest_row = int(np.where(col_band)[0].min())
crest = np.array([ridge_c, crest_row], float)  # (col, row)
# bone long axis: PCA of mandible pixels in the alveolar part (top 20 mm)
alv = mand.copy(); alv[crest_row + int(20 / cpx):] = False
P = np.argwhere(alv)[:, ::-1].astype(float)  # (col, row)
P -= P.mean(0)
w, evec = np.linalg.eigh(P.T @ P)
axis = evec[:, -1]
if axis[1] < 0:
    axis = -axis  # point downward (increasing row = inferior)
print(f"crest (col,row)=({crest[0]:.0f},{crest[1]:.0f}); bone axis tilt {np.degrees(np.arctan2(axis[0], axis[1])):.1f} deg")

LEN, DP, DA = 10.0, 4.3, 3.0
perp = np.array([axis[1], -axis[0]])
plat = crest
apex = crest + axis * LEN / cpx
poly = [plat + perp * DP / 2 / cpx, apex + perp * DA / 2 / cpx, apex - perp * DA / 2 / cpx, plat - perp * DP / 2 / cpx]
imp_img = Image.new("L", (N, N), 0)
ImageDraw.Draw(imp_img).polygon([tuple(p) for p in poly], fill=1)
imp = np.array(imp_img).astype(bool)

# distance implant body -> canal: implant as a 3D tapered solid (revolved about its axis) vs canal voxels
def px_to_vox(col, row):
    uu = -((col - N / 2 + 0.5) * cpx)
    vv = (N / 2 - row - 0.5) * cpx
    return np.array([sx + sn[0] * uu / SP, sy + sn[1] * uu / SP, zc + vv / SP])  # x, y, z voxel


p_top = px_to_vox(*plat); p_ap = px_to_vox(*apex)
ax3 = (p_ap - p_top) * SP; ax3 /= np.linalg.norm(ax3)
e1 = np.cross(ax3, [tan[0], tan[1], 0.0]); e1 /= np.linalg.norm(e1)
e2 = np.cross(ax3, e1)
ts = np.linspace(0, LEN, 101)
th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
imp_pts = []
for t in ts:
    r = DP / 2 + (DA / 2 - DP / 2) * t / LEN
    for rr in np.linspace(0, r, 6):
        c = p_top * SP + ax3 * t
        imp_pts.append(c + rr * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2))
imp_pts = np.concatenate(imp_pts)
can_vox = np.argwhere(L == 5)[:, ::-1] * SP  # (x, y, z) mm
dist3d = float(cKDTree(can_vox).query(imp_pts)[0].min())
# in-plane distance (what the viewport shows)
if canal.any():
    dmap = ndi.distance_transform_edt(~canal) * cpx
    dist2d = float(dmap[imp].min())
else:
    dist2d = None
print(f"IMPLANT-TO-CANAL shortest distance: {dist3d:.2f} mm (3D, to nearest canal voxel centre); "
      f"{dist2d:.2f} mm in the displayed plane")

# draw
rgb = to_rgb(window(cs))
rgb = blend(rgb, outline(canal, 2), YELLOW, 0.85)
rgb = blend(rgb, imp, TI, 0.85)
rgb = blend(rgb, outline(imp, 1), TI_DARK, 1.0)
# 2 mm safety offset around the apical part of the implant, dashed
dimp = ndi.distance_transform_edt(~imp) * cpx
ring = (np.abs(dimp - 2.0) < 0.6 * cpx * 1.6)
rr_, cc_ = np.mgrid[0:N, 0:N]
along = ((cc_ - plat[0]) * axis[0] + (rr_ - plat[1]) * axis[1]) * cpx
ring &= along > LEN * 0.55
ang = np.arctan2(rr_ - apex[1], cc_ - apex[0])
ring &= (np.floor(ang / np.radians(9)) % 2 == 0)
rgb = blend(rgb, ring, GREEN, 0.95)
Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(f"{OUT}/cross_section.png")
site_vox = [sx, sy, float(zc)]
json.dump({"canal_distance_mm_3d": round(dist3d, 2),
           "canal_distance_mm_in_plane": None if dist2d is None else round(dist2d, 2),
           "side": "patient left",
           "site_arc_mm_from_midline": round(d_site, 1),
           "site_arc_s_mm": round(s_site, 2),
           "site_voxel_xyz": [round(c, 1) for c in site_vox],
           "site_lps_mm": [round(c * SP + o, 2) for c, o in zip(site_vox, origin)],
           "crest_voxel_xyz": [round(float(c), 1) for c in p_top],
           "crest_lps_mm": [round(float(c) * SP + o, 2) for c, o in zip(p_top, origin)],
           "apex_lps_mm": [round(float(c) * SP + o, 2) for c, o in zip(p_ap, origin)],
           "implant": {"length_mm": LEN, "platform_diam_mm": DP, "apex_diam_mm": DA},
           "safety_margin_mm": 2.0,
           "pixel_size_mm": round(cpx, 4), "fov_mm": FOV,
           "image_left": "buccal", "image_top": "superior",
           "buccal_normal_xy": [round(float(sn[0]), 3), round(float(sn[1]), 3)]},
          open(f"{OUT}/cross_section_meta.json", "w"), indent=2)

# ---------------------------------------------------------------- axial
# mid-root level of lower teeth: between CEJ-ish and apex; use middle of lower-tooth z extent biased low
zt = np.where((L == 4).any((1, 2)))[0]
z_ax = int(round(zt.min() + 0.35 * (zt.max() - zt.min())))
m2 = np.isin(L[z_ax], (2, 4))
yy, xx = np.where(m2)
mg = 10 / SP
y0, y1 = yy.min() - mg, yy.max() + mg
x0, x1 = xx.min() - mg, xx.max() + mg
ext = max(y1 - y0, x1 - x0)
ycn, xcn = (y0 + y1) / 2, (x0 + x1) / 2
g = (np.arange(N) + 0.5) / N * ext - ext / 2
GY, GX = np.meshgrid(ycn + g, xcn + g, indexing="ij")  # row = y (anterior at top), col = x (patient right at image left)
GZ = np.full_like(GY, z_ax)
ax_img = sum(sample(V, (GZ + dz).ravel(), GY.ravel(), GX.ravel()) for dz in (-1, 0, 1)).reshape(N, N) / 3
labA = sample(L.astype(np.float32), GZ.ravel(), GY.ravel(), GX.ravel(), 0).reshape(N, N).astype(np.uint8)
rgb = to_rgb(window(ax_img))
rgb = blend(rgb, outline(labA == 2, 1), LILAC, 0.4)
rgb = blend(rgb, labA == 5, YELLOW, 0.8)
Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(f"{OUT}/axial.png")
print(f"axial z={z_ax} (LPS z={z_ax * SP + origin[2]:.1f} mm), FOV {ext * SP:.1f} mm, canal px {(labA == 5).sum()}")
json.dump({"z_voxel": z_ax, "fov_mm": round(ext * SP, 2), "pixel_size_mm": round(ext * SP / N, 4),
           "center_voxel_xy": [round(xcn, 1), round(ycn, 1)], "image_left": "patient right", "image_top": "anterior"},
          open(f"{OUT}/axial_meta.json", "w"), indent=2)
