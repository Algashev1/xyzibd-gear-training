#!/usr/bin/env bash
set -e
export PATH=/home/algashev/miniconda3/envs/gdrn/bin:$PATH
REPO=/mnt/c/Users/Algashev/Documents/GitHub/xyzibd-gear-training/.tmp/gdrnet_src/GDR-Net-main
cd "$REPO"
export PYTHONPATH="$REPO"
python - <<'PY'
import numpy as np, mmcv
from lib.pysixd import inout
from core.csrc.fps.fps_utils import farthest_point_sampling
model = inout.load_ply('datasets/BOP_DATASETS/xyzibd/models/obj_000002.ply', vertex_scale=0.001)
pts = np.asarray(model['pts'], dtype=np.float32)
print('vertices', pts.shape)
sample = farthest_point_sampling(pts, 1024)
center = pts.mean(axis=0, keepdims=True)
entry = {}
for n in (64, 128, 256, 512, 1024):
    entry[f'fps{n}_and_center'] = np.vstack([sample[:n], center]).astype(np.float32)
data = {'2': entry}
mmcv.dump(data, 'datasets/BOP_DATASETS/xyzibd/models/fps_points.pkl')
print('saved fps points', sample.shape)
PY
