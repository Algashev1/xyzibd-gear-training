"""Dataset adapter for the synthetic XYZ-IBD gear dataset (single object) in BOP layout."""
import hashlib
import logging
import os.path as osp
import sys
import time

import mmcv
import numpy as np
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode
from transforms3d.quaternions import mat2quat

cur_dir = osp.dirname(osp.abspath(__file__))
PROJ_ROOT = osp.normpath(osp.join(cur_dir, "../../.."))
sys.path.insert(0, PROJ_ROOT)

import ref  # noqa: E402
from lib.pysixd import inout, misc  # noqa: E402
from lib.utils.mask_utils import binary_mask_to_rle  # noqa: E402
from lib.utils.utils import lazy_property  # noqa: E402

logger = logging.getLogger(__name__)
DATASETS_ROOT = osp.normpath(osp.join(PROJ_ROOT, "datasets"))


class XYZIBD_PBR_Dataset:
    def __init__(self, data_cfg):
        self.name = data_cfg["name"]
        self.data_cfg = data_cfg
        self.objs = data_cfg.get("objs", ["obj_000002"])
        self.dataset_root = data_cfg.get("dataset_root", osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/train_pbr"))
        assert osp.exists(self.dataset_root), self.dataset_root
        self.xyz_root = data_cfg.get("xyz_root", osp.join(self.dataset_root, "xyz_crop"))
        self.models_root = data_cfg.get("models_root", osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/models"))
        self.scale_to_meter = data_cfg.get("scale_to_meter", 0.001)
        self.with_masks = True
        self.with_depth = False
        self.height = data_cfg.get("height", 480)
        self.width = data_cfg.get("width", 640)
        self.cache_dir = data_cfg.get("cache_dir", osp.join(PROJ_ROOT, ".cache"))
        self.use_cache = data_cfg.get("use_cache", True)
        self.num_to_load = data_cfg.get("num_to_load", -1)
        self.filter_invalid = data_cfg.get("filter_invalid", True)
        self.batch_multiple = data_cfg.get("batch_multiple", 8)

        self.cat_ids = [2]
        self.cat2label = {2: 0}
        self.label2cat = {0: 2}
        import collections
        self.obj2label = collections.OrderedDict((obj, i) for i, obj in enumerate(self.objs))
        self.scenes = sorted(d for d in __import__("os").listdir(self.dataset_root)
                             if d.isdigit() and osp.isdir(osp.join(self.dataset_root, d)))

    def __call__(self):
        cache_path = osp.join(self.cache_dir, "dataset_dicts_{}.pkl".format(self.name))
        if osp.exists(cache_path) and self.use_cache:
            return mmcv.load(cache_path)
        t_start = time.perf_counter()
        dataset_dicts = []
        for scene in self.scenes:
            scene_root = osp.join(self.dataset_root, scene)
            gt_dict = mmcv.load(osp.join(scene_root, "scene_gt.json"))
            gt_info_dict = mmcv.load(osp.join(scene_root, "scene_gt_info.json"))
            cam_dict = mmcv.load(osp.join(scene_root, "scene_camera.json"))
            for str_im_id in gt_dict:
                int_im_id = int(str_im_id)
                rgb_path = osp.join(scene_root, "rgb/{:06d}.png".format(int_im_id))
                assert osp.exists(rgb_path), rgb_path
                record = {
                    "dataset_name": self.name,
                    "file_name": osp.relpath(rgb_path, PROJ_ROOT),
                    "height": self.height,
                    "width": self.width,
                    "image_id": int_im_id,
                    "scene_im_id": f"{int(scene)}/{int_im_id}",
                    "cam": np.array(cam_dict[str_im_id]["cam_K"], dtype=np.float32).reshape(3, 3),
                    "depth_factor": 1.0,
                    "img_type": "syn_pbr",
                }
                insts = []
                for anno_i, anno in enumerate(gt_dict[str_im_id]):
                    obj_id = anno["obj_id"]
                    if obj_id not in self.cat_ids:
                        continue
                    cur_label = self.cat2label[obj_id]
                    R = np.array(anno["cam_R_m2c"], dtype="float32").reshape(3, 3)
                    t = np.array(anno["cam_t_m2c"], dtype="float32") / 1000.0
                    pose = np.hstack([R, t.reshape(3, 1)])
                    quat = mat2quat(R).astype("float32")
                    proj = (record["cam"] @ t.T).T
                    proj = proj[:2] / proj[2]
                    info = gt_info_dict[str_im_id][anno_i]
                    x1, y1, w, h = info["bbox_visib"]
                    if self.filter_invalid and (h <= 1 or w <= 1):
                        continue
                    mask_visib_file = osp.join(scene_root, "mask_visib/{:06d}_{:06d}.png".format(int_im_id, anno_i))
                    mask_file = osp.join(scene_root, "mask/{:06d}_{:06d}.png".format(int_im_id, anno_i))
                    mask_single = mmcv.imread(mask_visib_file, "unchanged")
                    if mask_single.sum() < 3:
                        continue
                    inst = {
                        "category_id": cur_label,
                        "bbox": [x1, y1, w, h],
                        "score": 1.0,
                        "bbox_mode": BoxMode.XYWH_ABS,
                        "pose": pose,
                        "quat": quat,
                        "trans": t,
                        "centroid_2d": proj,
                        "segmentation": binary_mask_to_rle(mask_single, compressed=True),
                        "mask_full_file": mask_file,
                        "visib_fract": info.get("visib_fract", 1.0),
                        "xyz_path": osp.join(self.xyz_root, scene, "{:06d}_{:06d}-xyz.pkl".format(int_im_id, anno_i)),
                        "model_info": self.models_info[str(obj_id)],
                        "bbox3d_and_center": self.models[cur_label]["bbox3d_and_center"],
                    }
                    insts.append(inst)
                if not insts:
                    continue
                record["annotations"] = insts
                dataset_dicts.append(record)
        while len(dataset_dicts) % self.batch_multiple:
            dataset_dicts.append(dataset_dicts[-1])
        if self.num_to_load > 0:
            dataset_dicts = dataset_dicts[: int(self.num_to_load)]
        mmcv.mkdir_or_exist(osp.dirname(cache_path))
        mmcv.dump(dataset_dicts, cache_path, protocol=4)
        logger.info("loaded %d records in %.1fs", len(dataset_dicts), time.perf_counter() - t_start)
        return dataset_dicts

    @lazy_property
    def models_info(self):
        return mmcv.load(osp.join(self.models_root, "models_info.json"))

    @lazy_property
    def models(self):
        models = []
        for obj_name in self.objs:
            model = inout.load_ply(osp.join(self.models_root, f"obj_{ref.xyzibd.obj2id[obj_name]:06d}.ply"),
                                   vertex_scale=self.scale_to_meter)
            model["bbox3d_and_center"] = misc.get_bbox3d_and_center(model["pts"])
            models.append(model)
        return models

    def image_aspect_ratio(self):
        return self.width / self.height


def get_xyzibd_metadata(obj_names, ref_key):
    data_ref = ref.__dict__[ref_key]
    classes = obj_names
    cur_sym_infos = {}
    loaded_models_info = data_ref.get_models_info()
    for i, obj_name in enumerate(obj_names):
        obj_id = data_ref.obj2id[obj_name]
        model_info = loaded_models_info[str(obj_id)]
        if "symmetries_discrete" in model_info or "symmetries_continuous" in model_info:
            sym_transforms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
            cur_sym_infos[i] = np.array([sym["R"] for sym in sym_transforms], dtype=np.float32)
        else:
            cur_sym_infos[i] = None
    return {"thing_classes": classes, "sym_infos": cur_sym_infos, "ref_key": ref_key, "objs": obj_names}


def _register(name, cfg):
    DatasetCatalog.register(name, lambda: XYZIBD_PBR_Dataset(cfg)())
    MetadataCatalog.get(name).set(evaluator_type="bop", **get_xyzibd_metadata(cfg["objs"], "xyzibd"))
    return name


def get_available_datasets():
    return ["xyzibd_train", "xyzibd_test"]


def register_with_name_cfg(name, data_cfg=None):
    if name.endswith("_train"):
        cfg = dict(name=name, objs=["obj_000002"],
                   dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/train_pbr"),
                   models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/models"))
    else:
        cfg = dict(name=name, objs=["obj_000002"],
                   dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/test"),
                   models_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/xyzibd/models"))
    return _register(name, cfg)
