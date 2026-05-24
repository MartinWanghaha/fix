"""Debug visualization helpers for ROSE training.

Designed to surface the *correctness* of training, not just the magnitude of
losses. Each function is cheap unless explicitly marked otherwise.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# tensor → image utilities
# ---------------------------------------------------------------------------

def _to_uint8_image(x):
    """[3,H,W] or [1,H,W] float in [-1,1] or [0,1] -> uint8 [H,W,3]."""
    x = x.detach().float().cpu()
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    # Auto-detect range
    if x.min() < -0.05:
        x = (x + 1.0) / 2.0
    x = x.clamp(0, 1)
    x = (x * 255).numpy().astype(np.uint8)
    return np.transpose(x, (1, 2, 0))  # HWC


def _select_frames(t, n=8):
    """[F, C, H, W] -> [n, C, H, W], evenly spaced."""
    F_n = t.shape[0]
    idx = np.linspace(0, F_n - 1, n).astype(int)
    return t[idx]


def _hstack(imgs):
    """List of HxWx3 uint8 images of same H -> single concatenated image."""
    return np.concatenate(imgs, axis=1)


def _vstack(imgs):
    return np.concatenate(imgs, axis=0)


def _label_strip(text, width, height=20):
    """Make a small dark strip with text on it (no font dep: just a flat block)."""
    bar = np.zeros((height, width, 3), dtype=np.uint8)
    return bar  # text-on-image needs PIL/cv2; keep simple


# ---------------------------------------------------------------------------
# Tier 1: data sanity (called once near step 0)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dump_triplet_grid(batch, save_dir, step, n_frames=8, max_samples=2):
    """Save a static PNG showing (unedited / mask / edited / diff_mask_gt)
    for a handful of samples from the first batch. Confirms data alignment.
    """
    import imageio.v2 as imageio

    os.makedirs(save_dir, exist_ok=True)
    edited = batch["pixel_values"]            # [B, F, 3, H, W] in [-1,1]
    unedited = batch["ref_pixel_values"]
    mask = batch["mask"]                       # [B, F, 1, H, W] in {0,1}
    diff_gt = batch["diff_mask_gt"]            # [B, F, 1, H, W] in {0,1}
    aug = batch.get("mask_aug_type", ["?"] * edited.shape[0])

    B = min(edited.shape[0], max_samples)
    for b in range(B):
        rows = []
        for tag, vid, is_mask in [
            ("unedited", unedited[b], False),
            ("edited", edited[b], False),
            ("mask", mask[b], True),
            ("diff_gt", diff_gt[b], True),
        ]:
            picks = _select_frames(vid, n_frames)
            cells = [_to_uint8_image(picks[i]) for i in range(picks.shape[0])]
            rows.append(_hstack(cells))
        full = _vstack(rows)
        out_path = os.path.join(save_dir, f"triplet_step{step}_b{b}_aug-{aug[b]}.png")
        imageio.imwrite(out_path, full)
    return B


# ---------------------------------------------------------------------------
# Tier 1: DMP supervision quality
# ---------------------------------------------------------------------------

@torch.no_grad()
def dmp_metrics(pred_logits, gt, thresh=0.5):
    """Binary IoU / F1 / pixel-accuracy / positive-rate.

    pred_logits, gt: [B, 1, F, H, W] (logits in pred, {0,1} in gt)
    """
    pred = (torch.sigmoid(pred_logits) > thresh).float()
    gt_b = (gt > 0.5).float()
    inter = (pred * gt_b).sum()
    pred_sum = pred.sum()
    gt_sum = gt_b.sum()
    union = pred_sum + gt_sum - inter
    iou = (inter / union.clamp_min(1.0)).item() if union > 0 else 0.0
    f1 = (2 * inter / (pred_sum + gt_sum).clamp_min(1.0)).item() if (pred_sum + gt_sum) > 0 else 0.0
    acc = (pred == gt_b).float().mean().item()
    return {
        "dmp/iou": iou,
        "dmp/f1": f1,
        "dmp/pixel_acc": acc,
        "dmp/pred_pos_rate": pred.mean().item(),
        "dmp/gt_pos_rate": gt_b.mean().item(),
    }


# ---------------------------------------------------------------------------
# Tier 2: DMP prediction vs GT image grid
# ---------------------------------------------------------------------------

@torch.no_grad()
def dump_dmp_grid(pred_logits, gt, save_dir, step, n_frames=8, max_samples=1):
    """Save a PNG showing (gt | sigmoid(pred) | thresholded pred) for a couple frames."""
    import imageio.v2 as imageio

    os.makedirs(save_dir, exist_ok=True)
    prob = torch.sigmoid(pred_logits).detach().float().cpu()
    gt = gt.detach().float().cpu()

    B = min(pred_logits.shape[0], max_samples)
    for b in range(B):
        rows = []
        for tag, vid in [
            ("gt", gt[b]),
            ("pred_prob", prob[b]),
            ("pred_thr0.5", (prob[b] > 0.5).float()),
        ]:
            # vid: [1, F, H, W] -> reshape to [F, 1, H, W]
            v = rearrange(vid, "c f h w -> f c h w")
            picks = _select_frames(v, n_frames)
            cells = [_to_uint8_image(picks[i]) for i in range(picks.shape[0])]
            rows.append(_hstack(cells))
        full = _vstack(rows)
        imageio.imwrite(os.path.join(save_dir, f"dmp_step{step}_b{b}.png"), full)


# ---------------------------------------------------------------------------
# Tier 2: one-step x0 preview decoded through VAE
# ---------------------------------------------------------------------------

@torch.no_grad()
def one_step_x0_preview(
    noisy_latent, predicted_velocity, sigmas, vae, save_dir, step,
    weight_dtype=torch.bfloat16, fps=15, max_samples=1
):
    """For flow matching: x_t = (1-sigma) x0 + sigma * noise, v = noise - x0,
    => x0 = x_t - sigma * v. Decode that approximation and save as gif.

    THIS IS THE MAIN CHECK: at this point in training, what does the model
    *think* the clean target should look like? If it's just the reference,
    the model is collapsing. If it's the edited GT, training is working.
    """
    import imageio.v2 as imageio

    os.makedirs(save_dir, exist_ok=True)
    x0_pred = noisy_latent - sigmas * predicted_velocity  # broadcasting fine
    x0_pred = x0_pred.to(vae.dtype)

    B = min(x0_pred.shape[0], max_samples)
    out = []
    for b in range(B):
        # vae.decode expects [B, C, T, h, w]
        dec = vae.decode(x0_pred[b:b + 1])[0]  # DecoderOutput
        if hasattr(dec, "sample"):
            dec = dec.sample
        # dec: [1, 3, F, H, W] in roughly [-1, 1] (vae decode clamps)
        v = dec[0].clamp(-1, 1)
        v = rearrange(v, "c f h w -> f h w c")
        v = ((v + 1) / 2 * 255).clamp(0, 255).float().cpu().numpy().astype(np.uint8)
        out_path = os.path.join(save_dir, f"x0pred_step{step}_b{b}.gif")
        imageio.mimsave(out_path, list(v), fps=fps)
        out.append(out_path)
    return out


# ---------------------------------------------------------------------------
# Tier 2: side-by-side x0pred vs edited_gt vs unedited
# ---------------------------------------------------------------------------

@torch.no_grad()
def side_by_side_x0_vs_gt(
    noisy_latent, predicted_velocity, sigmas,
    edited_pixels, unedited_pixels, mask_pixels, vae, save_dir, step,
    fps=15, max_samples=1
):
    """Decode x0_pred and stack horizontally with the input ref / mask / GT
    so you can eyeball whether the model is moving from ref-->edited.
    Saves a single GIF.
    """
    import imageio.v2 as imageio

    os.makedirs(save_dir, exist_ok=True)
    x0_pred = noisy_latent - sigmas * predicted_velocity
    x0_pred = x0_pred.to(vae.dtype)

    B = min(x0_pred.shape[0], max_samples)
    for b in range(B):
        dec = vae.decode(x0_pred[b:b + 1])[0]
        if hasattr(dec, "sample"):
            dec = dec.sample
        # All tensors below: [F, 3 or 1, H, W] in pixel space [-1, 1] or {0,1}
        pred_v = dec[0].clamp(-1, 1)
        pred_v = rearrange(pred_v, "c f h w -> f c h w")

        ref_v = unedited_pixels[b].detach().float()  # [F, 3, H, W] in [-1,1]
        gt_v = edited_pixels[b].detach().float()
        mask_v = mask_pixels[b].detach().float()  # [F, 1, H, W] in {0,1}
        # Convert mask to [F, 3, H, W] grayscale
        mask_v = mask_v.repeat(1, 3, 1, 1) * 2 - 1  # to [-1,1]

        # Resize each to match pred_v's spatial size (VAE preserves spatial; should match)
        F_p = pred_v.shape[0]
        ref_v = ref_v[:F_p].to(pred_v.device)
        gt_v = gt_v[:F_p].to(pred_v.device)
        mask_v = mask_v[:F_p].to(pred_v.device)

        # 4-panel video [F, 3, H, 4W]: ref | mask | pred | gt
        stacked = torch.cat([ref_v, mask_v, pred_v, gt_v], dim=-1)
        stacked = ((stacked + 1) / 2).clamp(0, 1)
        stacked = (stacked * 255).cpu().numpy().astype(np.uint8)
        stacked = np.transpose(stacked, (0, 2, 3, 1))  # [F, H, 4W, 3]

        out_path = os.path.join(save_dir, f"compare_step{step}_b{b}.gif")
        imageio.mimsave(out_path, list(stacked), fps=fps)


# ---------------------------------------------------------------------------
# Tier 1: scalars to log every step
# ---------------------------------------------------------------------------

def log_training_scalars(writer, step, *, total_loss, fm_loss, dmp_loss,
                         grad_norm, lr, sigmas, dmp_extra=None):
    if writer is None:
        return
    writer.add_scalar("loss/total", float(total_loss), step)
    writer.add_scalar("loss/flow_match", float(fm_loss), step)
    writer.add_scalar("loss/dmp", float(dmp_loss), step)
    writer.add_scalar("train/lr", float(lr), step)
    if grad_norm is not None:
        writer.add_scalar("train/grad_norm", float(grad_norm), step)
    # sigma stats (cheap), helps detect schedule collapse
    s = sigmas.detach().float().flatten().cpu()
    writer.add_scalar("train/sigma_mean", float(s.mean()), step)
    writer.add_scalar("train/sigma_std", float(s.std() if s.numel() > 1 else 0.0), step)
    if dmp_extra is not None:
        for k, v in dmp_extra.items():
            writer.add_scalar(k, float(v), step)
