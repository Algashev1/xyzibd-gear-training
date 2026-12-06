# encoding: utf-8
"""Reference info for the synthetic XYZ-IBD gear dataset (single object obj_000002)."""
import os.path as osp

import mmcv
import numpy as np

cur_dir = osp.abspath(osp.dirname(__file__))
root_dir = osp.normpath(osp.join(cur_dir, ".."))
output_dir = osp.join(root_dir, "output")

data_root = osp.join(root_dir, "datasets")
bop_root = osp.join(data_root, "BOP_DATASETS/")

dataset_root = osp.join(bop_root, "xyzibd")
train_dir = osp.join(dataset_root, "train_pbr")
test_dir = osp.join(dataset_root, "test")
model_dir = osp.join(dataset_root, "models")
model_eval_dir = osp.join(dataset_root, "models_eval")
vertex_scale = 0.001

objects = ["obj_000002"]
id2obj = {2: "obj_000002"}
obj_num = len(id2obj)
obj2id = {_name: _id for _id, _name in id2obj.items()}

model_paths = [osp.join(model_dir, "obj_{:06d}.ply").format(_id) for _id in id2obj]
texture_paths = None
model_colors = [((i + 1) * 10, (i + 1) * 10, (i + 1) * 10) for i in range(obj_num)]

diameters = np.array([74.0627]) / 1000.0

width = 720
height = 540
zNear = 0.25
zFar = 6.0
center = (height / 2, width / 2)
camera_matrix = np.array([[771.5544, 0, 382.3640], [0, 771.5544, 271.3525], [0, 0, 1]])


def get_models_info():
    models_info_path = osp.join(model_dir, "models_info.json")
    assert osp.exists(models_info_path), models_info_path
    return mmcv.load(models_info_path)


def get_fps_points():
    fps_path = osp.join(model_dir, "fps_points.pkl")
    assert osp.exists(fps_path), fps_path
    return mmcv.load(fps_path)
