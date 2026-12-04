# Renders the screenshot views from the public sample CBCT (test-data/pre_*.nii.gz) and the
# placement output (placement/pre/). Paths below are where those files were in the build sandbox;
# edit them to run elsewhere.
import json, numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

OUT = '/tmp/hq_out/'
SP = 0.5
PX = 0.1
SS = 4  # supersampling for vector overlays
W_LO, W_HI = 150.0, 1450.0

vol = sitk.GetArrayFromImage(sitk.ReadImage('/tmp/td/pre_cbct.nii.gz')).astype(np.float32)  # [z,y,x]
lab = sitk.GetArrayFromImage(sitk.ReadImage('/tmp/td/pre_labels.nii.gz'))
canal = ndi.gaussian_filter((lab == 5).astype(np.float32), 0.8)
plan = json.load(open('/mnt/project-files/implant-planner/placement/pre/plan.json'))
implants = []
for im in plan['implants']:
    implants.append(dict(site=im['site_fdi'], plat=np.array(im['platform_lps'], float),
                         apex=np.array(im['apex_lps'], float),
                         dp=im['spec']['platform_diameter_mm'], da=im['spec']['apex_diameter_mm'],
                         L=im['spec']['length_mm']))
for im in implants:
    print(im['site'], im['plat'], im['apex'], im['dp'], im['da'], im['L'], np.linalg.norm(im['plat'] - im['apex']))


def sample(arr, pts_mm, order=1, prefiltered=False):
    """pts_mm (...,3) LPS mm (x,y,z) -> values."""
    sh = pts_mm.shape[:-1]
    p = pts_mm.reshape(-1, 3) / SP
    c = np.stack([p[:, 2], p[:, 1], p[:, 0]])
    r = ndi.map_coordinates(arr, c, order=order, mode='nearest', prefilter=not prefiltered)
    return r.reshape(sh)


def to_grey(img):
    g = np.clip((img - W_LO) / (W_HI - W_LO), 0, 1)
    return (g * 255 + 0.5).astype(np.uint8)


# ---------------- marching squares (level set of a 2D field) -----------------
def contour_segments(f, level=0.5):
    """Return array (N,2,2) of segments in (col,row) pixel coords."""
    f = f.astype(np.float64) - level
    a = f[:-1, :-1]; b = f[:-1, 1:]; c = f[1:, 1:]; d = f[1:, :-1]  # tl,tr,br,bl
    segs = []
    H, W = a.shape
    rr, cc = np.mgrid[0:H, 0:W]

    def interp(v0, v1):
        den = v0 - v1
        den = np.where(den == 0, 1e-12, den)
        return np.clip(v0 / den, 0, 1)
    # edge points: top (tl->tr), right (tr->br), bottom (bl->br), left (tl->bl)
    top = (cc + interp(a, b), rr + 0.0)
    right = (cc + 1.0, rr + interp(b, c))
    bot = (cc + interp(d, c), rr + 1.0)
    left = (cc + 0.0, rr + interp(a, d))
    E = [top, right, bot, left]
    st = (a > 0), (b > 0), (c > 0), (d > 0)
    has = [st[0] != st[1], st[1] != st[2], st[3] != st[2], st[0] != st[3]]
    n = sum(h.astype(int) for h in has)
    # two-crossing cells
    two = n == 2
    idx = np.nonzero(two)
    if len(idx[0]):
        pts = []
        for e in range(4):
            pts.append(has[e][idx])
        order = np.stack(pts, -1)  # (M,4) bool
        # first and second crossing edge
        e1 = np.argmax(order, 1)
        order2 = order.copy(); order2[np.arange(len(e1)), e1] = False
        e2 = np.argmax(order2, 1)
        ex = np.stack([E[e][0][idx] for e in range(4)], -1)
        ey = np.stack([E[e][1][idx] for e in range(4)], -1)
        k = np.arange(len(e1))
        segs.append(np.stack([np.stack([ex[k, e1], ey[k, e1]], -1), np.stack([ex[k, e2], ey[k, e2]], -1)], 1))
    four = np.nonzero(n == 4)
    if len(four[0]):
        ex = np.stack([E[e][0][four] for e in range(4)], -1)
        ey = np.stack([E[e][1][four] for e in range(4)], -1)
        centre = (a[four] + b[four] + c[four] + d[four]) / 4
        tlpos = a[four] > 0
        same = (centre > 0) == tlpos
        # if centre matches tl: connect top-right & bottom-left... (choose consistently)
        pa = np.where(same, 0, 0); pb = np.where(same, 1, 3)
        qa = np.where(same, 2, 2); qb = np.where(same, 3, 1)
        k = np.arange(len(pa))
        segs.append(np.stack([np.stack([ex[k, pa], ey[k, pa]], -1), np.stack([ex[k, pb], ey[k, pb]], -1)], 1))
        segs.append(np.stack([np.stack([ex[k, qa], ey[k, qa]], -1), np.stack([ex[k, qb], ey[k, qb]], -1)], 1))
    if not segs:
        return np.zeros((0, 2, 2))
    return np.concatenate(segs)


def hexrgb(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


CANAL = hexrgb('#F2C14E')
IMP_LINE = hexrgb('#E4E7EA')
IMP_FILL = hexrgb('#C9D1D9')
LW = 1.5


def compose(grey, canal_field, implant_polys, circles=()):
    """grey uint8 HxW; canal_field float HxW (0..1 sampled mask); implant_polys list of (N,2) px coords (col,row);
    circles list of (cx,cy,r) px."""
    H, W = grey.shape
    base = Image.fromarray(np.stack([grey] * 3, -1)).convert('RGBA')
    # canal faint fill (soft from the interpolated mask, at native res)
    if canal_field is not None:
        a = np.clip((canal_field - 0.5) * 4 + 0.5, 0, 1) * 0.15
        fill = np.zeros((H, W, 4), np.uint8)
        fill[..., :3] = CANAL
        fill[..., 3] = (a * 255 + 0.5).astype(np.uint8)
        base = Image.alpha_composite(base, Image.fromarray(fill, 'RGBA'))
    layer = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    lw = LW * SS
    if canal_field is not None:
        segs = contour_segments(canal_field, 0.5)
        segs = (segs + 0.5) * SS  # pixel centre convention
        rad = lw / 2
        for s in segs:
            dr.line([tuple(s[0]), tuple(s[1])], fill=CANAL + (255,), width=int(round(lw)))
            dr.ellipse([s[0][0] - rad, s[0][1] - rad, s[0][0] + rad, s[0][1] + rad], fill=CANAL + (255,))
    ilayer = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    di = ImageDraw.Draw(ilayer)
    for poly in implant_polys:
        p = [tuple(((q + 0.5) * SS)) for q in poly]
        di.polygon(p, fill=IMP_FILL + (int(0.45 * 255),))
        di.line(p + [p[0]], fill=IMP_LINE + (255,), width=int(round(lw)), joint='curve')
    for (cx, cy, r) in circles:
        cx, cy, r = (cx + 0.5) * SS, (cy + 0.5) * SS, r * SS
        di.ellipse([cx - r, cy - r, cx + r, cy + r], fill=IMP_FILL + (int(0.45 * 255),))
        di.ellipse([cx - r - lw / 2, cy - r - lw / 2, cx + r + lw / 2, cy + r + lw / 2], outline=IMP_LINE + (255,),
                   width=int(round(lw)))
    layer = layer.resize((W, H), Image.BOX)
    ilayer = ilayer.resize((W, H), Image.BOX)
    base = Image.alpha_composite(base, layer)
    base = Image.alpha_composite(base, ilayer)
    return base.convert('RGB')


def implant_profile(z_top_px_fn, centre_col, plat_row, apex_row, dp_px, da_px, nround=12):
    """Tapered profile polygon in (col,row); rows increase downward; rounded apex."""
    rp, ra = dp_px / 2, da_px / 2
    pts = [(centre_col - rp, plat_row)]
    # straight taper to apex start of rounding
    round_h = ra * 0.6
    pts.append((centre_col - ra, apex_row - round_h))
    for k in range(1, nround):
        t = np.pi * k / nround
        pts.append((centre_col - ra * np.cos(t), apex_row - round_h + round_h * np.sin(t)))
    pts.append((centre_col + ra, apex_row - round_h))
    pts.append((centre_col + rp, plat_row))
    return np.array(pts)


# ---------------- arch curve -----------------
zlo, zhi = int(42 / SP), int(48 / SP)
m = ((lab[zlo:zhi + 1] == 2) | (lab[zlo:zhi + 1] == 4)).any(0)
teeth_y = np.nonzero((lab == 4).any((0, 2)))[0]
ymax_vox = teeth_y.max() + int(20 / SP)
m[ymax_vox:] = False
ys, xs = np.nonzero(m)
xs_mm, ys_mm = xs * SP, ys * SP
cx = xs_mm.mean(); cy = ymax_vox * SP
ang = np.arctan2(ys_mm - cy, xs_mm - cx)  # anterior points -> negative angles
bins = np.linspace(-np.pi, 0, 61)
cxs, cys, cang = [], [], []
for i in range(len(bins) - 1):
    s = (ang >= bins[i]) & (ang < bins[i + 1])
    if s.sum() > 30:
        cxs.append(xs_mm[s].mean()); cys.append(ys_mm[s].mean()); cang.append(ang[s].mean())
cxs, cys, cang = map(np.array, (cxs, cys, cang))
px_ = np.polyfit(cang, cxs, 4); py_ = np.polyfit(cang, cys, 4)
# dense sampling; extend a bit beyond the data in angle
th = np.linspace(cang.min() - 0.03, cang.max() + 0.03, 20000)
X = np.polyval(px_, th); Y = np.polyval(py_, th)
# order from patient right (small x) to left (large x)
if X[0] > X[-1]:
    X, Y = X[::-1], Y[::-1]
# drop fold-back at the extrapolated ends: each half must move monotonically posterior away from the anterior apex
ia = int(np.argmin(Y))
lo = int(np.argmax(Y[:ia])); hi = ia + int(np.argmax(Y[ia:])) + 1
print('trim', lo, hi, len(X))
X, Y = X[lo:hi], Y[lo:hi]
d = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]
arc_len = d[-1]
ns = int(np.floor(arc_len / PX)) + 1
s_grid = np.arange(ns) * PX
AX = np.interp(s_grid, d, X); AY = np.interp(s_grid, d, Y)
TX = np.gradient(AX); TY = np.gradient(AY)
tn = np.hypot(TX, TY); TX /= tn; TY /= tn
NX, NY = TY, -TX  # outward (buccal) normal
print('arc length', arc_len, 'samples', ns, 'centroids', len(cxs))
# debug arch image
dbg = to_grey(vol[int(42.5 / SP)])
dbgi = Image.fromarray(dbg).convert('RGB').resize((720, 720), Image.BILINEAR)
dd = ImageDraw.Draw(dbgi)
dd.line([(x / SP * 2, y / SP * 2) for x, y in zip(AX[::20], AY[::20])], fill=(255, 0, 0), width=2)
for x, y in zip(cxs, cys):
    dd.ellipse([x / SP * 2 - 3, y / SP * 2 - 3, x / SP * 2 + 3, y / SP * 2 + 3], outline=(0, 255, 0))
for i in range(0, ns, 100):
    dd.line([(AX[i] / SP * 2, AY[i] / SP * 2), ((AX[i] + 6 * NX[i]) / SP * 2, (AY[i] + 6 * NY[i]) / SP * 2)], fill=(0, 255, 255))
pass

# ---------------- panoramic -----------------
mand = lab == 2
zs_m = np.nonzero(mand.any((1, 2)))[0]
# inferior border near the arch body (not condyle): lowest mandible voxel
z_inf = zs_m.min() * SP
z_occ = np.nonzero((lab == 4).any((1, 2)))[0].max() * SP
z_bot = np.floor(z_inf - 5); z_top = np.ceil(z_occ + 15)
nz = int(round((z_top - z_bot) / PX)) + 1
z_grid = z_top - np.arange(nz) * PX  # row 0 = top (superior)
offs = np.arange(-6.0, 6.0001, 0.2)
print('pano z', z_bot, z_top, nz, 'inf', z_inf, 'occ', z_occ)
acc_sum = np.zeros((nz, ns), np.float32); acc_max = np.full((nz, ns), -1e9, np.float32)
can_max = np.zeros((nz, ns), np.float32)
for o in offs:
    P = np.empty((nz, ns, 3), np.float32)
    P[..., 0] = (AX + o * NX)[None, :]
    P[..., 1] = (AY + o * NY)[None, :]
    P[..., 2] = z_grid[:, None]
    val = sample(vol, P, order=1)
    acc_sum += val; acc_max = np.maximum(acc_max, val)
    can_max = np.maximum(can_max, sample(canal, P, order=1))
pano = 0.7 * acc_sum / len(offs) + 0.3 * acc_max
pg = to_grey(pano)
pass
polys = []
pano_meta = dict(arc_length_mm=float(arc_len), mm_per_px_x=PX, mm_per_px_y=PX, z_top_mm=float(z_top),
                 z_bottom_mm=float(z_grid[-1]), width_px=ns, height_px=nz,
                 note='row 0 = z_top (superior); column 0 = arc start at patient right; slab +-6 mm, 0.7*mean+0.3*max',
                 implants={})
for im in implants:
    i = int(np.argmin(np.hypot(AX - im['plat'][0], AY - im['plat'][1])))
    im['arc_i'] = i
    dist = float(np.hypot(AX[i] - im['plat'][0], AY[i] - im['plat'][1]))
    pr = (z_top - im['plat'][2]) / PX; ar = (z_top - im['apex'][2]) / PX
    polys.append(implant_profile(None, i, pr, ar, im['dp'] / PX, im['da'] / PX))
    pano_meta['implants'][str(im['site'])] = dict(x_px=i, arc_mm=float(i * PX), platform_row_px=float(pr),
                                                  apex_row_px=float(ar), offset_from_arch_mm=dist)
    print('pano implant', im['site'], 'x px', i, 'dist from arch', dist)
compose(pg, can_max, polys).save(OUT + 'pano.png')
json.dump(pano_meta, open(OUT + 'pano.json', 'w'), indent=2)

# ---------------- distances implant surface -> canal voxels -----------------
cz, cy_, cx_ = np.nonzero(lab == 5)
CP = np.stack([cx_, cy_, cz], 1) * SP


def frustum_dist(P, im):
    ax = im['apex'] - im['plat']; L = np.linalg.norm(ax); u = ax / L
    rel = P - im['plat']
    t = rel @ u
    r = np.linalg.norm(rel - t[:, None] * u, axis=1)
    rp, ra = im['dp'] / 2, im['da'] / 2

    def segd(px, py, x0, y0, x1, y1):
        dx, dy = x1 - x0, y1 - y0
        h = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(px - x0 - h * dx, py - y0 - h * dy)
    dd = np.minimum.reduce([segd(t, r, 0, 0, 0, rp), segd(t, r, 0, rp, L, ra), segd(t, r, L, ra, L, 0)])
    inside = (t >= 0) & (t <= L) & (r <= rp + (ra - rp) * t / L)
    return np.where(inside, 0, dd)


xsj = {}
for im in implants:
    dc = frustum_dist(CP, im)
    k = int(np.argmin(dc))
    xsj[str(im['site'])] = dict(min_dist_implant_surface_to_canal_voxel_centres_mm=round(float(dc[k]), 3),
                                min_dist_to_canal_voxel_edges_approx_mm=round(float(max(dc[k] - SP / 2, 0)), 3),
                                nearest_canal_voxel_lps_mm=[float(v) for v in CP[k]],
                                plan_reported_clearance_mm=[p for p in plan['implants'] if p['site_fdi'] == im['site']][0]['clearances_mm']['mandibular canal'])
    print('site', im['site'], 'min dist to canal voxel centres', dc[k], 'at', CP[k])

# ---------------- cross-sections -----------------
XW, XH = 30.0, 36.0
nxw, nxh = int(round(XW / PX)), int(round(XH / PX))
for im in implants:
    i = im['arc_i']
    n = np.array([NX[i], NY[i], 0.0]); t = np.array([TX[i], TY[i], 0.0])
    c = im['plat'].copy()
    ztop = im['plat'][2] + 12.0
    cols = (np.arange(nxw) - (nxw - 1) / 2) * PX  # + = buccal (right)
    rows = ztop - np.arange(nxh) * PX
    # crop + prefilter for cubic
    acc = np.zeros((nxh, nxw), np.float32); cacc = np.zeros((nxh, nxw), np.float32)
    slab = np.arange(-0.5, 0.5001, 0.1)
    for o in slab:
        P = (c[None, None, :2] + cols[None, :, None] * n[None, None, :2] + o * t[None, None, :2])
        P3 = np.empty((nxh, nxw, 3), np.float32)
        P3[..., :2] = P; P3[..., 2] = rows[:, None]
        acc += sample(vol, P3, order=1)
    P3 = np.empty((nxh, nxw, 3), np.float32)
    P3[..., :2] = c[None, None, :2] + cols[None, :, None] * n[None, None, :2]
    P3[..., 2] = rows[:, None]
    cfield = sample(canal, P3, order=1)
    img = acc / len(slab)
    col0 = (nxw - 1) / 2
    pr = (ztop - im['plat'][2]) / PX; ar = (ztop - im['apex'][2]) / PX
    poly = implant_profile(None, col0, pr, ar, im['dp'] / PX, im['da'] / PX)
    compose(to_grey(img), cfield, [poly]).save(OUT + f"xs_{im['site']}.png")
    xsj[str(im['site'])].update(dict(width_mm=XW, height_mm=XH, mm_per_px=PX, z_top_mm=float(ztop),
                                     centre_lps=[float(v) for v in c], buccal_dir_lps=[float(v) for v in n],
                                     slab_mm=1.0, implant_col_px=col0, platform_row_px=pr, apex_row_px=ar))
json.dump(xsj, open(OUT + 'xs.json', 'w'), indent=2)

# ---------------- axial -----------------
ax_meta = {}
for im in implants:
    z = im['plat'][2] - 4.0
    zi = z / SP
    mz = mand[int(np.floor(zi)):int(np.floor(zi)) + 2].any(0)
    yy, xx = np.nonzero(mz)
    x0, x1 = xx.min() * SP - 6, xx.max() * SP + 6
    y0, y1 = yy.min() * SP - 6, yy.max() * SP + 6
    W = int(round((x1 - x0) / PX)) + 1; H = int(round((y1 - y0) / PX)) + 1
    gx = x0 + np.arange(W) * PX; gy = y0 + np.arange(H) * PX
    P3 = np.empty((H, W, 3), np.float32)
    P3[..., 0] = gx[None, :]; P3[..., 1] = gy[:, None]; P3[..., 2] = z
    # cubic on a prefiltered sub-volume
    zs0 = max(int(zi) - 4, 0)
    sub = vol[zs0:int(zi) + 6]
    subf = ndi.spline_filter(sub, order=3)
    Q = P3.reshape(-1, 3) / SP
    img = ndi.map_coordinates(subf, np.stack([Q[:, 2] - zs0, Q[:, 1], Q[:, 0]]), order=3, prefilter=False, mode='nearest').reshape(H, W)
    cfield = sample(canal, P3, order=1)
    L = im['L']; depth = 4.0
    rad = (im['dp'] / 2 + (im['da'] / 2 - im['dp'] / 2) * depth / L)
    p_at = im['plat'] + (im['apex'] - im['plat']) * depth / L
    ccol = (p_at[0] - x0) / PX; crow = (p_at[1] - y0) / PX
    compose(to_grey(img), cfield, [], circles=[(ccol, crow, rad / PX)]).save(OUT + f"axial_{im['site']}.png")
    ax_meta[str(im['site'])] = dict(z_mm=float(z), x0_mm=float(x0), y0_mm=float(y0), mm_per_px=PX, width_px=W, height_px=H,
                                    implant_diameter_at_level_mm=float(2 * rad), implant_centre_px=[float(ccol), float(crow)])
    print('axial', im['site'], W, H, 'diam', 2 * rad)
json.dump(ax_meta, open(OUT + 'axial.json', 'w'), indent=2)
