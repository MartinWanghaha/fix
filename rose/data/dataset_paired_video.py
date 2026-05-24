"""
Paired triplet video dataset for ROSE training.

Each sample loads three temporally-aligned videos from the ROSE-Dataset structure:
    - unedited:   the reference video (target object still present)   -> condition V
    - edited:     the ground-truth removal result                     -> target X
    - masked:     the per-pixel mask video (object region annotated)  -> input M

The paper formulates the input to the DiT as ``[X_t; V; M]`` where ``X_t`` is the
noised target latent, ``V`` the unedited latent, and ``M`` the mask. Mask
augmentation (Original / Point-wise / BBox / Dilated / Eroded) is applied here
to improve the model's ability to handle imperfect prompts at inference time.
"""

import csv
import gc
import json
import math
import os
import random
from contextlib import contextmanager

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from decord import VideoReader
from func_timeout import FunctionTimedOut, func_timeout
from torch.utils.data.dataset import Dataset

VIDEO_READER_TIMEOUT = 30


@contextmanager
def VideoReader_contextmanager(*args, **kwargs):
    vr = VideoReader(*args, **kwargs)
    try:
        yield vr
    finally:
        del vr
        gc.collect()


def _read_batch(video_reader, batch_index):
    return video_reader.get_batch(batch_index).asnumpy()


def _read_video_clip(path, batch_index, target_short_side=None):
    with VideoReader_contextmanager(path, num_threads=2) as vr:
        try:
            frames = func_timeout(VIDEO_READER_TIMEOUT, _read_batch, args=(vr, batch_index))
        except FunctionTimedOut:
            raise ValueError(f"Read timeout: {path}")
    if target_short_side is not None:
        out = []
        for i in range(frames.shape[0]):
            f = frames[i]
            h, w = f.shape[:2]
            scale = target_short_side / min(h, w)
            new_h = round(h * scale)
            new_w = round(w * scale)
            out.append(cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA))
        frames = np.stack(out, axis=0)
    return frames


def binarize_mask_video(mask_np, thresh=0.5):
    """Convert RGB mask video to binary {0,1} mask of shape [F, 1, H, W]."""
    if mask_np.ndim == 4 and mask_np.shape[-1] == 3:
        mask_np = mask_np.mean(axis=-1)
    elif mask_np.ndim == 4 and mask_np.shape[1] == 3:
        mask_np = mask_np.mean(axis=1)
    mask = (mask_np.astype(np.float32) / 255.0 > thresh).astype(np.float32)
    return mask  # [F, H, W]


def augment_mask(mask_bin, aug_type=None):
    """
    Mask augmentation operating on a binary mask of shape [F, H, W] (numpy).
    Implements the five variants from the paper:
        original / point / bbox / dilate / erode
    """
    if aug_type is None:
        aug_type = random.choices(
            ["original", "point", "bbox", "dilate", "erode"],
            weights=[0.4, 0.15, 0.15, 0.15, 0.15],
            k=1,
        )[0]

    F, H, W = mask_bin.shape
    out = np.zeros_like(mask_bin)

    if aug_type == "original":
        out = mask_bin.copy()

    elif aug_type == "point":
        # Replace each frame's mask with a few random points inside the region.
        radius = max(1, int(0.01 * min(H, W)))
        for f in range(F):
            ys, xs = np.where(mask_bin[f] > 0.5)
            if len(ys) == 0:
                continue
            num_pts = random.randint(1, 5)
            idxs = np.random.choice(len(ys), size=min(num_pts, len(ys)), replace=False)
            tmp = np.zeros((H, W), dtype=np.uint8)
            for k in idxs:
                cv2.circle(tmp, (int(xs[k]), int(ys[k])), radius, 1, thickness=-1)
            out[f] = tmp.astype(np.float32)

    elif aug_type == "bbox":
        for f in range(F):
            ys, xs = np.where(mask_bin[f] > 0.5)
            if len(ys) == 0:
                continue
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            out[f, y0:y1 + 1, x0:x1 + 1] = 1.0

    elif aug_type == "dilate":
        ksize = random.choice([7, 11, 15, 21])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        for f in range(F):
            out[f] = cv2.dilate(mask_bin[f], kernel, iterations=1)

    elif aug_type == "erode":
        ksize = random.choice([3, 5, 7])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        for f in range(F):
            out[f] = cv2.erode(mask_bin[f], kernel, iterations=1)
            if out[f].sum() < 4:  # keep at least something
                out[f] = mask_bin[f]
    else:
        raise ValueError(f"Unknown mask aug_type {aug_type}")
    return out, aug_type


class PairedVideoDataset(Dataset):
    """Loads (unedited, masked, edited) triplets for ROSE training.

    The JSON index is a list of dicts with keys ``edited`` / ``masked`` /
    ``unedited`` pointing at video files of equal length. Optional ``text``
    key may be present; otherwise an empty prompt is used (the paper uses
    null text conditioning for object removal).
    """

    def __init__(
        self,
        ann_path,
        data_root=None,
        sample_size=(480, 720),
        sample_stride=1,
        sample_n_frames=81,
        text_drop_ratio=1.0,  # paper trains with null prompts
        mask_aug_prob=0.6,
        diff_threshold=0.09,
    ):
        super().__init__()
        if ann_path.endswith(".csv"):
            with open(ann_path, "r") as f:
                self.entries = list(csv.DictReader(f))
        elif ann_path.endswith(".json"):
            with open(ann_path, "r") as f:
                self.entries = json.load(f)
        else:
            raise ValueError(f"Unsupported annotation file: {ann_path}")

        self.data_root = data_root
        self.sample_size = tuple(sample_size) if not isinstance(sample_size, int) else (sample_size, sample_size)
        self.sample_stride = sample_stride
        self.sample_n_frames = sample_n_frames
        self.text_drop_ratio = text_drop_ratio
        self.mask_aug_prob = mask_aug_prob
        self.diff_threshold = diff_threshold

        H, W = self.sample_size
        self.short_side = min(H, W)

        # Wan VAE expects pixel values normalised to [-1, 1].
        self.video_transforms = transforms.Compose(
            [
                transforms.Resize(self.short_side),
                transforms.CenterCrop(self.sample_size),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )
        # The mask stays as a 0/1 tensor; we resize/crop spatially to match.
        self.mask_resize = transforms.Compose(
            [
                transforms.Resize(self.short_side, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(self.sample_size),
            ]
        )

    def __len__(self):
        return len(self.entries)

    def _resolve(self, path):
        if self.data_root and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path

    def _sample_indices(self, video_length):
        clip_length = min(
            video_length, (self.sample_n_frames - 1) * self.sample_stride + 1
        )
        if video_length < clip_length:
            # repeat last frame index to pad
            base = np.linspace(0, video_length - 1, self.sample_n_frames, dtype=int)
            return base
        start_idx = random.randint(0, video_length - clip_length)
        return np.linspace(start_idx, start_idx + clip_length - 1, self.sample_n_frames, dtype=int)

    def _load_triplet(self, entry):
        unedited_path = self._resolve(entry["unedited"])
        masked_path = self._resolve(entry["masked"])
        edited_path = self._resolve(entry["edited"])

        # Determine common length from unedited
        with VideoReader_contextmanager(unedited_path, num_threads=2) as vr:
            video_length = len(vr)
        batch_index = self._sample_indices(video_length)

        unedited = _read_video_clip(unedited_path, batch_index, self.short_side)
        edited = _read_video_clip(edited_path, batch_index, self.short_side)
        masked = _read_video_clip(masked_path, batch_index, self.short_side)
        return unedited, edited, masked

    def __getitem__(self, idx):
        last_err = None
        for _ in range(8):
            try:
                entry = self.entries[idx % len(self.entries)]
                unedited_np, edited_np, masked_np = self._load_triplet(entry)

                # to [F, C, H, W], normalised to [-1, 1] via transforms
                unedited = torch.from_numpy(unedited_np).permute(0, 3, 1, 2).contiguous().float() / 255.0
                edited = torch.from_numpy(edited_np).permute(0, 3, 1, 2).contiguous().float() / 255.0
                unedited = self.video_transforms(unedited)
                edited = self.video_transforms(edited)

                # Mask: collapse RGB -> single channel binary, then augment, then resize/crop
                mask_bin = binarize_mask_video(masked_np)  # [F, H, W] in {0,1}
                if random.random() < self.mask_aug_prob:
                    mask_bin, aug_type = augment_mask(mask_bin)
                else:
                    aug_type = "original"

                mask_t = torch.from_numpy(mask_bin).unsqueeze(1).float()  # [F, 1, H, W]
                mask_t = self.mask_resize(mask_t)
                mask_t = (mask_t > 0.5).float()

                # GT difference mask for DMP supervision: |unedited - edited| > thresh
                with torch.no_grad():
                    diff = (unedited - edited).abs().mean(dim=1, keepdim=True)  # [F, 1, H, W]
                    diff_mask_gt = (diff > self.diff_threshold).float()

                text = entry.get("text", "")
                if random.random() < self.text_drop_ratio:
                    text = ""

                return {
                    "pixel_values": edited,        # ground-truth target X      [F, 3, H, W]
                    "ref_pixel_values": unedited,  # reference video V (=cond)  [F, 3, H, W]
                    "mask": mask_t,                # binary mask M              [F, 1, H, W]
                    "diff_mask_gt": diff_mask_gt,  # auxiliary supervision      [F, 1, H, W]
                    "text": text,
                    "mask_aug_type": aug_type,
                    "idx": idx,
                }

            except Exception as e:
                last_err = e
                idx = random.randint(0, len(self.entries) - 1)
        raise RuntimeError(f"Could not load any triplet after retries: {last_err}")
