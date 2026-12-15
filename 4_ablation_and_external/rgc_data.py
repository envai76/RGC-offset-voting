"""Data and target construction for 4_ablation_and_external.

Copied (logic unchanged) from 1_training/02_random_window_dataset.ipynb and the dataset class of
08_geometry_consistent_finetune.ipynb, so that every variant trains on exactly the same windows and targets as method 08.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

cv2.setNumThreads(0)   # OpenCV threads inside DataLoader workers on Windows can crash; the data is unchanged

SEED = 17
INPUT_SIZE = 512
VALID_SIZE = 384
HALO = (INPUT_SIZE - VALID_SIZE) // 2
STEPS_PER_EPOCH = 4096
POSITIVE_CROP_PROB = 0.88
MIN_SCALE_PX = 5.0
MAX_SCALE_PX = 64.0
MAX_ASSIGN_DISTANCE_PX = 32.0

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / 'RGC_Structured_2').is_dir()), None)
if ROOT is None:
    raise FileNotFoundError('Could not find a parent folder containing RGC_Structured_2.')
V2_ARTIFACTS = ROOT / '1_training' / 'artifacts'
MANIFEST_PATH = V2_ARTIFACTS / 'structured1_animal_split_manifest.csv'


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def extract_points(dot_image, threshold=20, min_area=1):
    binary = (dot_image > threshold).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    points = []
    for label_id in range(1, n):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            x, y = centers[label_id]
            points.append((float(x), float(y)))
    return points


def pad_triplet(image, region, dots, size):
    h, w = image.shape
    pad_h, pad_w = max(0, size - h), max(0, size - w)
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    region = cv2.copyMakeBorder(region, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    dots = cv2.copyMakeBorder(dots, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return image, region, dots


def crop_at(image, region, dots, x0, y0, size):
    return (image[y0:y0 + size, x0:x0 + size], region[y0:y0 + size, x0:x0 + size], dots[y0:y0 + size, x0:x0 + size])


def robust_normalize(image):
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, [1, 99])
    return np.clip((image - lo) / (hi - lo + 1e-6), 0, 1)


def make_geometric_targets(region_u8, dots_u8):
    foreground = (region_u8 > 127).astype(np.uint8)
    points = extract_points(dots_u8)
    h, w = foreground.shape
    offset = np.zeros((2, h, w), np.float32)
    scale = np.zeros((1, h, w), np.float32)
    target_valid = np.zeros((1, h, w), np.float32)
    centroid_map = np.zeros((1, h, w), np.float32)

    if not points:
        offset_valid = np.zeros((1, h, w), np.float32)
        return foreground[None].astype(np.float32), centroid_map, offset, scale, target_valid, offset_valid, points

    center_canvas = np.ones((h, w), np.uint8)
    integer_points = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            center_canvas[yi, xi] = 0
            centroid_map[0, yi, xi] = 1.0
            integer_points.append((xi, yi))

    nearest_distance, nearest = distance_transform_edt(center_canvas, return_indices=True)
    nearest_y, nearest_x = nearest[0], nearest[1]
    yy, xx = np.mgrid[:h, :w]
    fg = foreground.astype(bool)
    assignment_valid = fg & (nearest_distance <= MAX_ASSIGN_DISTANCE_PX)
    offset[0, assignment_valid] = nearest_x[assignment_valid] - xx[assignment_valid]
    offset[1, assignment_valid] = nearest_y[assignment_valid] - yy[assignment_valid]

    pts = np.asarray(integer_points, dtype=np.float32)
    if len(pts) == 1:
        spacing = np.array([MAX_SCALE_PX], dtype=np.float32)
    else:
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(axis=2))
        np.fill_diagonal(d, np.inf)
        spacing = d.min(axis=1)
    spacing = np.clip(spacing, MIN_SCALE_PX, MAX_SCALE_PX)
    spacing_norm = (spacing - MIN_SCALE_PX) / (MAX_SCALE_PX - MIN_SCALE_PX)
    spacing_lookup = {(int(x), int(y)): float(s) for (x, y), s in zip(integer_points, spacing_norm)}
    for (cx, cy), value in spacing_lookup.items():
        basin = assignment_valid & (nearest_x == cx) & (nearest_y == cy)
        scale[0, basin] = value

    valid_center = np.zeros((h, w), bool)
    valid_center[HALO:h - HALO, HALO:w - HALO] = True
    offset_valid = assignment_valid[None].astype(np.float32)
    target_valid[0] = (assignment_valid & valid_center).astype(np.float32)
    return foreground[None].astype(np.float32), centroid_map, offset, scale, target_valid, offset_valid, points


def spatial_augment(image, region, dots, rng):
    if rng.random() < .5:
        image, region, dots = [np.ascontiguousarray(np.fliplr(x)) for x in (image, region, dots)]
    if rng.random() < .5:
        image, region, dots = [np.ascontiguousarray(np.flipud(x)) for x in (image, region, dots)]
    k = int(rng.integers(0, 4))
    if k:
        image, region, dots = [np.ascontiguousarray(np.rot90(x, k)) for x in (image, region, dots)]
    if rng.random() < .35:
        image = np.power(np.clip(image, 0, 1), float(rng.uniform(.8, 1.25)))
    if rng.random() < .35:
        image = np.clip(image * float(rng.uniform(.85, 1.15)) + float(rng.uniform(-.08, .08)), 0, 1)
    if rng.random() < .2:
        image = np.clip(image + rng.normal(0, float(rng.uniform(0, .025)), image.shape).astype(np.float32), 0, 1)
    if rng.random() < .15:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(.2, 1.)))
    return image.astype(np.float32), region, dots


class FullImageNormalizedWindowDataset(Dataset):
    """Online random windows with whole-image percentile normalisation (the dataset of notebook 08)."""

    def __init__(self, frame, steps_per_epoch, training=True, seed=SEED):
        self.frame = frame.reset_index(drop=True)
        self.steps = int(steps_per_epoch)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.by_region = {r: g.index.to_numpy() for r, g in self.frame.groupby('region')}
        assert set(self.by_region) == {'C', 'M', 'P'}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.steps

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * self.steps + int(index))
        region_name = ('C', 'M', 'P')[int(rng.integers(0, 3))]
        row = self.frame.loc[int(rng.choice(self.by_region[region_name]))]
        raw = read_gray(row.raw_path)
        image = robust_normalize(raw)
        region = read_gray(row.region_path if Path(row.region_path).exists() else ROOT / 'RGC_Structured' / 'Regions' / re.split(r'[\\/]', str(row.region_path))[-1])
        dots = read_gray(row.dots_path)
        image, region, dots = pad_triplet(image, region, dots, INPUT_SIZE)
        h, w = image.shape
        points = extract_points(dots)
        positive = self.training and points and rng.random() < POSITIVE_CROP_PROB
        if positive:
            px, py = points[int(rng.integers(0, len(points)))]
            x0 = int(np.clip(round(px - rng.uniform(HALO, INPUT_SIZE - HALO)), 0, w - INPUT_SIZE))
            y0 = int(np.clip(round(py - rng.uniform(HALO, INPUT_SIZE - HALO)), 0, h - INPUT_SIZE))
        else:
            x0 = int(rng.integers(0, w - INPUT_SIZE + 1))
            y0 = int(rng.integers(0, h - INPUT_SIZE + 1))
        image, region, dots = crop_at(image, region, dots, x0, y0, INPUT_SIZE)
        if self.training:
            image, region, dots = spatial_augment(image, region, dots, rng)
        fg, centroids, offset, scale, valid, offset_valid, points = make_geometric_targets(region, dots)
        return {'image': torch.from_numpy(image[None].astype(np.float32)), 'foreground': torch.from_numpy(fg),
                'centroid': torch.from_numpy(centroids), 'offset': torch.from_numpy(offset),
                'scale': torch.from_numpy(scale), 'target_valid': torch.from_numpy(valid),
                'offset_valid': torch.from_numpy(offset_valid), 'image_id': row.image_id, 'region_name': row.region}


def load_structured1_split():
    manifest = pd.read_csv(MANIFEST_PATH, dtype={'animal_id': str})
    return manifest.query("split == 'train'").reset_index(drop=True), manifest.query("split == 'val'").reset_index(drop=True)
