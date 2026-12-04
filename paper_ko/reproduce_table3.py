"""Reproduce Table 3 (stages of the final cascade) of the article "Оценивание позы перекрывающихся шестерён по одному монохромному изображению"
(Computer Optics): stages of the final cascade on XYZ-IBD val scene 000010 (40 views, obj_000002), cross-fitted
over the halves of the views (0-19 / 20-39), BOP24 AP computed with bop_toolkit error functions.

Cascade: YOLO11s boxes (conf >= 0.8) -> crop (box + 8 %) -> YOLO11s-pose, 16 landmarks -> EPnP-RANSAC (+ LM)
-> ResNet-18 depth from a fixed 320x320 window -> fusion Z_F = w Z_P + (1 - w)(Z_N + b) -> quality score.

Example (from the repository root, CPU is enough, ~3 min for inference + ~15 min for AP):
  pip install ultralytics opencv-python torch torchvision scipy pandas trimesh
  pip install git+https://github.com/thodan/bop_toolkit.git
  python paper_ko/reproduce_table3.py --xyzibd <dir with val/ and models/ of XYZ-IBD (BOP format)>
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torchvision, trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument('--xyzibd', type=Path, required=True, help='XYZ-IBD root with val/000010 and models/ (or models_eval/)')
ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
ap.add_argument('--bop-toolkit', type=Path, help='path to a bop_toolkit clone if it is not pip-installed')
ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
if a.bop_toolkit: sys.path.insert(0, str(a.bop_toolkit))
from bop_toolkit_lib import misc, pose_error
from ultralytics import YOLO
torch.set_num_threads(a.threads)

S = a.xyzibd / 'val' / '000010'
gt = json.load(open(S / 'scene_gt_xyz.json')); cam = json.load(open(S / 'scene_camera_xyz.json')); info = json.load(open(S / 'scene_gt_info_xyz.json'))
MD = a.xyzibd / 'models' if (a.xyzibd / 'models' / 'models_info.json').exists() else a.xyzibd / 'models_eval'
mi = json.load(open(MD / 'models_info.json'))['2']
pts = np.asarray(trimesh.load(MD / 'obj_000002.ply', process=False).vertices, float)
syms = misc.get_symmetry_transformations(mi, max_sym_disc_step=0.01); diam = mi['diameter']
MSSD_TH = np.arange(0.05, 0.51, 0.05) * diam; MSPD_TH = np.arange(5, 51, 5) * 1440 / 640
P = np.asarray(json.load(open(a.repo / 'paper_ko' / 'keypoints_3d.json'))['points'], float)
AXIS = [np.eye(3)] + [np.array(m).reshape(4, 4)[:3, :3] for m in mi['symmetries_discrete'] if np.array(m).reshape(4, 4)[2, 2] > .5]
M = a.repo / 'models'
det = YOLO(str(M / 'detect_yolo11s_v2_best.pt')); kpm = YOLO(str(M / 'kp5' / 'obj_000002_y11s_best.pt'))

# ---------------- depth regressor (fixed-scale window) ----------------
WIN = 320
class Net(nn.Module):
    def __init__(self, nfeat=7):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Identity(); self.backbone = m
        self.head = nn.Sequential(nn.Linear(512 + nfeat, 256), nn.ReLU(), nn.Linear(256, 1))
    def forward(self, x, f): return self.head(torch.cat([self.backbone(x), f], 1)).squeeze(1)
net = Net(); net.load_state_dict(torch.load(M / 'depth_v4_fixed_gv3_other.pt', map_location='cpu', weights_only=False)['model']); net.eval()
def window(img, wx, wy):
    H, W = img.shape; out = np.full((WIN, WIN), 114, np.uint8)
    xa, ya, xb, yb = max(0, wx), max(0, wy), min(W, wx + WIN), min(H, wy + WIN)
    out[ya - wy:yb - wy, xa - wx:xb - wx] = img[ya:yb, xa:xb]; return out
@torch.inference_mode()
def depth(gray, boxes, K):
    X, Fe = [], []
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for b in boxes:
        wx, wy = int(round((b[0] + b[2]) / 2 - 160)), int(round((b[1] + b[3]) / 2 - 160)); bw, bh = b[2] - b[0], b[3] - b[1]
        img = cv2.resize(window(gray, wx, wy), (224, 224), interpolation=cv2.INTER_AREA)
        X.append(torch.from_numpy(img).float().div(255).sub(.45).div(.25)[None])
        Fe.append(np.array([(wx + WIN / 2 - cx) / fx, (wy + WIN / 2 - cy) / fy, math.log(fx / 1500),
                            (b[0] + bw / 2 - wx) / WIN - .5, (b[1] + bh / 2 - wy) / WIN - .5, bw / WIN, bh / WIN], np.float32))
    r = net(torch.stack(X), torch.from_numpy(np.stack(Fe))).numpy()
    return fx * np.exp(r - 1)          # Z_N = f exp(r - 1), eq. (3)

# ---------------- PnP ----------------
def solve(xy, kc, K):
    keep = np.isfinite(xy).all(1) & (kc >= .2)
    if keep.sum() < 4: return None
    idx = np.flatnonzero(keep); cv2.setRNGSeed(42)
    ok, rv, tv, inl = cv2.solvePnPRansac(np.ascontiguousarray(P[idx]), np.ascontiguousarray(xy[idx], dtype=np.float64), K, None,
                                         iterationsCount=300, reprojectionError=3.0, confidence=.995, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 4: return None
    R, _ = cv2.Rodrigues(rv); t = tv.ravel()
    if not (np.isfinite(R).all() and np.isfinite(t).all()) or np.any((P @ R.T + t)[:, 2] <= 0): return None
    ii = idx[inl.ravel()]
    rv2, tv2 = cv2.solvePnPRefineLM(np.ascontiguousarray(P[ii]), np.ascontiguousarray(xy[ii], dtype=np.float64), K, None, rv.copy(), tv.copy())
    R2, _ = cv2.Rodrigues(rv2); t2 = tv2.ravel()
    if not np.isfinite(t2).all() or t2[2] <= 0: R2, t2 = R, t
    proj = cv2.projectPoints(P[ii], rv2, tv2, K, None)[0].reshape(-1, 2)
    return dict(R=R, t=t, R2=R2, t2=t2, ninl=len(ii), nkeep=int(keep.sum()), reproj=float(np.linalg.norm(proj - xy[ii], axis=1).mean()),
                kc_mean=float(kc[ii].mean()), n_conf5=int((kc >= .5).sum()))

# ---------------- run the cascade on the 40 views ----------------
F = []
for v in range(40):
    K = np.array(cam[str(v)]['cam_K']).reshape(3, 3)
    img = cv2.imread(str(S / 'gray_xyz' / f'{v:06d}.png'), cv2.IMREAD_COLOR); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = det.predict(img, imgsz=512, conf=.05, device='cpu', verbose=False)[0].boxes
    xyxy, sc = b.xyxy.numpy()[b.cls.numpy() == 0], b.conf.numpy()[b.cls.numpy() == 0]
    ch = np.flatnonzero(sc >= .8)
    bounds = [np.r_[np.maximum(0, np.floor(xyxy[i][:2] - (xyxy[i][2:] - xyxy[i][:2]) * .08)),
                    np.minimum(img.shape[:2][::-1], np.ceil(xyxy[i][2:] + (xyxy[i][2:] - xyxy[i][:2]) * .08))].astype(int) for i in ch]
    zd = depth(gray, [xyxy[i] for i in ch], K) if len(ch) else []
    preds = []
    for s in range(0, len(bounds), 16):
        preds += kpm.predict([img[y0:y1, x0:x1] for x0, y0, x1, y1 in bounds[s:s + 16]], imgsz=256, conf=.25, device='cpu', verbose=False)
    fr = []
    for j, (i, r) in enumerate(zip(ch, preds)):
        if r.keypoints is None or not len(r.keypoints.data): continue
        k = int(r.boxes.conf.argmax()); o = solve(r.keypoints.data[k, :, :2].numpy() + bounds[j][:2], r.keypoints.conf[k].numpy(), K)
        if o is None: continue
        x0, y0, x1, y1 = bounds[j]; o.update(view=v, score=float(sc[i]), zdepth=float(zd[j]), crop=math.sqrt((x1 - x0) * (y1 - y0)), K=K); fr.append(o)
    G = gt[str(v)]; c0 = np.array([(K @ np.array(g['cam_t_m2c']))[:2] / g['cam_t_m2c'][2] for g in G]); used = set()
    for o in sorted(fr, key=lambda o: -o['score']):        # match estimates to GT by projected centre (40 px)
        c = (K @ o['t2'])[:2] / o['t2'][2]; d = np.linalg.norm(c0 - c, axis=1); o['gt'] = -1
        for i in np.argsort(d):
            if d[i] > 40: break
            if i not in used: used.add(i); o['gt'] = int(i); break
        if o['gt'] >= 0: g = G[o['gt']]; o['R0'] = np.array(g['cam_R_m2c']).reshape(3, 3); o['t0'] = np.array(g['cam_t_m2c'], float)
    F += fr
    print(f'view {v}: {len(fr)} poses', flush=True)

# ---------------- fusion and quality score (fitted on one half, applied to the other) ----------------
# The final pose uses the linear fusion (4) with constant w and b. The target of the quality score (share of the ten
# MSSD thresholds at which the pose is correct) is computed, as in the article, for an auxiliary fusion whose weight
# w(f) = sigmoid(theta^T f) depends on the solution features f (fuse_learned); computing it for pose (4) instead
# gives AP 81.99 % instead of 82.01 %.
zfeat = lambda o: np.array([1.0, o['ninl'] / 16, o['reproj'], o['crop'] / 300, o['kc_mean']])
qfeat = lambda o: np.array([1.0, o['score'], o['ninl'] / 16, o['nkeep'] / 16, o['reproj'], o['kc_mean'],
                            abs(o['t2'][2] - o['zdepth']) / o['zdepth'] * 100, o['crop'] / 300, o['n_conf5'] / 16])
def fuse_learned(o, th):
    t = o['t2']; w = 1 / (1 + np.exp(-zfeat(o) @ th[:5])); z = w * t[2] + (1 - w) * (o['zdepth'] + th[5]); return o['R2'], t * z / t[2]
def target(o, R, t):
    if o['gt'] < 0: return 0.0
    return float(np.mean(pose_error.mssd(R, t.reshape(3, 1), o['R0'], o['t0'].reshape(3, 1), pts, syms) < MSSD_TH))
HALF = {0: range(0, 20), 1: range(20, 40)}
def fit(views):
    TR = [o for o in F if o['view'] in views and o['gt'] >= 0]
    th = least_squares(lambda th: np.array([fuse_learned(o, th)[1][2] - o['t0'][2] for o in TR]), np.r_[0, 0, 0, 0, 0, 4.0], loss='soft_l1', f_scale=5.0).x
    lin = least_squares(lambda q: np.array([(q[0] * o['t2'][2] + (1 - q[0]) * (o['zdepth'] + q[1])) - o['t0'][2] for o in TR]), np.r_[.5, 0.], loss='soft_l1', f_scale=5.0).x
    X, y = [], []
    for o in F:
        if o['view'] in views: R, t = fuse_learned(o, th); X.append(qfeat(o)); y.append(target(o, R, t))
    return th, lin, np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
prms = {h: fit(HALF[1 - h]) for h in (0, 1)}
def pose(o, cfg, prm):
    th, (w, b), sw = prm; R, t = o['R2'], o['t2']
    if cfg == 'A0': R, t = o['R'], o['t']
    elif cfg == 'N': t = t * (o['zdepth'] + b) / t[2]
    elif cfg == 'B1': t = t * (.5 * t[2] + .5 * o['zdepth']) / t[2]
    elif cfg in ('L', 'LD'): t = t * (w * t[2] + (1 - w) * (o['zdepth'] + b)) / t[2]
    s = float(np.clip(qfeat(o) @ sw, 1e-4, None)) if cfg == 'LD' else o['score']
    return R, t, s

# ---------------- BOP24 AP (MSSD + MSPD), bop_toolkit error functions ----------------
def ap_from(recs, ngt):
    recs = sorted(recs, key=lambda r: -r[0])
    if not recs: return 0.0
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([not r[1] for r in recs]); rec = tp / ngt; pre = tp / (tp + fp)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[0, pre, 0]
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.searchsorted(mrec, np.linspace(0, 1, 101), side='left')
    return float(np.mean([mpre[i] if i < len(mpre) else 0 for i in idx]))
def evaluate(est, views):
    errs, ngt = {}, 0
    for v in views:
        K = np.array(cam[str(v)]['cam_K']).reshape(3, 3); G = gt[str(v)]; valid = np.array([i['visib_fract'] >= .1 for i in info[str(v)]]); ngt += valid.sum()
        d = sorted([e for e in est if e[0] == v], key=lambda e: -e[1])
        Em = np.full((len(d), len(G)), np.inf); Ep = Em.copy()
        for i, (_, _, R, t) in enumerate(d):
            for j, g in enumerate(G):
                R0 = np.array(g['cam_R_m2c']).reshape(3, 3); t0 = np.array(g['cam_t_m2c'], float).reshape(3, 1); c0 = K @ t0; c = K @ t.reshape(3, 1)
                if np.linalg.norm(c0[:2, 0] / c0[2, 0] - c[:2, 0] / c[2, 0]) > 300: continue
                Em[i, j] = pose_error.mssd(R, t.reshape(3, 1), R0, t0, pts, syms); Ep[i, j] = pose_error.mspd(R, t.reshape(3, 1), R0, t0, K, pts, syms)
        errs[v] = ([e[1] for e in d], Em, Ep, valid)
    out = {}
    for name, ix, ths in (('mssd', 1, MSSD_TH), ('mspd', 2, MSPD_TH)):
        aps = []
        for th in ths:
            recs = []
            for sc, *E in errs.values():
                E_, valid = E[ix - 1], E[2]; used = set()
                for i in range(len(sc)):
                    best, bj = np.inf, -1
                    for j in range(E_.shape[1]):
                        if j not in used and E_[i, j] < th and E_[i, j] < best: best, bj = E_[i, j], j
                    if bj >= 0:
                        used.add(bj)
                        if valid[bj]: recs.append((sc[i], True))
                    else: recs.append((sc[i], False))
            aps.append(ap_from(recs, ngt))
        out[name] = float(np.mean(aps))
    return out
def rot_err(R, R0): return min(np.degrees(np.arccos(np.clip((np.trace(R.T @ R0 @ S_) - 1) / 2, -1, 1))) for S_ in AXIS)

rows = []
for cfg, name in (('A0', 'EPnP-RANSAC без уточнения LM'), ('A1', '+ уточнение LM'), ('N', 'Только сеть: Z_N + b'), ('B1', 'Среднее Z_P и Z_N'),
                  ('L', 'Слияние (4)'), ('LD', '+ оценка уверенности')):
    aps, per = [], []
    for h in (0, 1):
        est = []
        for o in F:
            if (o['view'] >= 20) != bool(h): continue
            R, t, s = pose(o, cfg, prms[h]); est.append((o['view'], s, R, t))
            if o['gt'] >= 0:
                per.append((cKDTree(P @ o['R0'].T + o['t0']).query(P @ R.T + t)[0].mean(), rot_err(R, o['R0']), abs(t[2] - o['t0'][2])))
        aps.append(evaluate(est, HALF[h]))
    per = np.array(per); ex = int(((per[:, 0] < 5) & (per[:, 1] < 5)).sum())
    mssd, mspd = np.mean([x['mssd'] for x in aps]) * 100, np.mean([x['mspd'] for x in aps]) * 100
    rows.append([name, ex, round(ex / 14.8, 2), round(float(np.median(per[:, 2])), 2), int((per[:, 2] > 20).sum()), round(mssd, 2), round(mspd, 2), round((mssd + mspd) / 2, 2)])
    print(rows[-1], flush=True)
tab = pd.DataFrame(rows, columns=['Вариант', 'Точных поз', 'Доля, %', 'Медиана ошибки Z, мм', 'Z > 20 мм', 'AP MSSD, %', 'AP MSPD, %', 'AP, %'])
print(tab.to_string(index=False)); tab.to_csv('table3_reproduced.csv', index=False)
