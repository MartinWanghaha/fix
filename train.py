"""
ROSE: Reference-based Object eraSurE training script.

Implements the training recipe described in the paper (NeurIPS 2025, arXiv:2508.18633v1):

    - Reference-based formulation: input = [X_t (noisy edited latent); V (unedited latent); M (mask)]
    - Backbone: Wan2.1-Fun-1.3B-InP DiT with patch_embedding expanded to 36 input channels
    - Auxiliary supervision via a Difference Mask Predictor (DMP) attached to
      transformer blocks 5/15/25 (Wan has 30 blocks; selection follows the
      released `wan_transformer3d.py`).
    - Flow matching loss + lambda * MSE_DMP

Trainable: WanTransformer3DModel (full) + DiffMaskPredictor.
Frozen:    AutoencoderKLWan, WanT5EncoderModel, CLIPModel.
"""

import argparse
import gc
import logging
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_density_for_timestep_sampling
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import AutoTokenizer

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from rose.data.dataset_paired_video import PairedVideoDataset
from rose.models import (AutoencoderKLWan, CLIPModel, WanT5EncoderModel,
                         WanTransformer3DModel)
from rose.models.diff_mask_predictor import DiffMaskPredictor
from rose.pipeline.pipeline_wan_fun_inpaint import resize_mask
from rose.utils.debug_viz import (
    dump_triplet_grid, dmp_metrics, dump_dmp_grid,
    side_by_side_x0_vs_gt, log_training_scalars,
)

logger = get_logger(__name__, log_level="INFO")


def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self", "cls"}
    return {k: v for k, v in kwargs.items() if k in valid_params}


def parse_args():
    parser = argparse.ArgumentParser(description="ROSE training")
    parser.add_argument("--config", type=str, required=True, help="Training config YAML.")
    parser.add_argument("--resume_from", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def encode_video_latents(vae, pixel_values, weight_dtype):
    """Encode pixel video [B, F, 3, H, W] in [-1,1] to latent [B, 16, T, h, w]."""
    b, f, c, h, w = pixel_values.shape
    x = rearrange(pixel_values, "b f c h w -> b c f h w").to(vae.dtype)
    latents = []
    for i in range(b):
        z = vae.encode(x[i:i + 1])[0]
        z = z.mode()  # deterministic (use mean)
        latents.append(z)
    latents = torch.cat(latents, dim=0).to(weight_dtype)
    return latents


@torch.no_grad()
def encode_text(tokenizer, text_encoder, prompts, device, max_length=512):
    inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(device)
    attn = inputs.attention_mask.to(device)
    embeds = text_encoder(input_ids, attention_mask=attn)[0]
    # Wan text_encoder returns a list-like; keep as list-of-tensors per batch
    return [embeds[i, : int(attn[i].sum())] for i in range(embeds.shape[0])]


def build_y_tensor(unedited_latents, mask_pixel, vae_temporal_ratio, weight_dtype):
    """
    Build conditional tensor y = [mask_latents (4ch); unedited_video_latents (16ch)]
    matching the pipeline's representation so the pretrained patch_embedding
    (in_channels = 36 = 16 + 4 + 16) stays compatible.

    Args:
        unedited_latents: [B, 16, T, h, w]
        mask_pixel:       [B, 1, F, H, W] in {0,1} at *pixel* resolution
        vae_temporal_ratio: temporal compression of the VAE (4 for Wan)
    """
    b, _, T, h, w = unedited_latents.shape

    # Match pipeline reshape: repeat first frame's mask by `temp_ratio`,
    # then reshape into (T, temp_ratio, H, W) and treat temp_ratio as 4 channels.
    mask = torch.cat(
        [
            mask_pixel[:, :, 0:1].repeat_interleave(vae_temporal_ratio, dim=2),
            mask_pixel[:, :, 1:],
        ],
        dim=2,
    )  # [B, 1, F + 3, H, W]
    bs, _, total_f, H, W = mask.shape
    mask = mask.view(bs, total_f // vae_temporal_ratio, vae_temporal_ratio, H, W)
    mask = mask.transpose(1, 2)  # [B, 4, T, H, W]

    # The pipeline uses (1 - mask) as the kept-region indicator.
    mask_latents = resize_mask(1.0 - mask, unedited_latents, process_first_frame_only=True)
    mask_latents = mask_latents.to(weight_dtype)

    y = torch.cat([mask_latents, unedited_latents.to(weight_dtype)], dim=1)
    return y


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    output_dir = cfg.output_dir
    os.makedirs(output_dir, exist_ok=True)

    accelerator_project_config = ProjectConfiguration(
        project_dir=output_dir,
        logging_dir=os.path.join(output_dir, "logs"),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        mixed_precision=cfg.train.mixed_precision,
        log_with=cfg.train.report_to,
        project_config=accelerator_project_config,
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if cfg.train.seed is not None:
        set_seed(cfg.train.seed)

    # ----------------- Models -----------------
    pretrained = cfg.model.pretrained_model_name_or_path
    model_cfg_path = cfg.model.config_path
    model_cfg = OmegaConf.load(model_cfg_path)

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(pretrained, model_cfg["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(pretrained, model_cfg["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(model_cfg["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
    )
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(pretrained, model_cfg["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(model_cfg["vae_kwargs"]),
    )
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(pretrained, model_cfg["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")),
    )

    transformer_path = cfg.model.pretrained_transformer_path or pretrained
    transformer = WanTransformer3DModel.from_pretrained(
        os.path.join(transformer_path, model_cfg["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(model_cfg["transformer_additional_kwargs"]),
    )
    if cfg.train.gradient_checkpointing:
        try:
            transformer.gradient_checkpointing = True
        except Exception:
            pass

    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(model_cfg["scheduler_kwargs"]))
    )

    # ----------------- DMP -----------------
    H, W = cfg.data.sample_size
    F_p = (cfg.data.sample_n_frames - 1) // model_cfg["vae_kwargs"]["temporal_compression_ratio"] + 1
    H_p = H // model_cfg["vae_kwargs"]["spatial_compression_ratio"] // transformer.config.patch_size[1]
    W_p = W // model_cfg["vae_kwargs"]["spatial_compression_ratio"] // transformer.config.patch_size[2]
    F_p = F_p // transformer.config.patch_size[0] if transformer.config.patch_size[0] > 1 else F_p

    selected_layers = tuple(cfg.model.dmp.selected_layers)
    hidden_dim = transformer.config.dim if hasattr(transformer.config, "dim") else transformer.config.hidden_size
    dmp_in_dim = hidden_dim * len(selected_layers)

    diff_mask_predictor = DiffMaskPredictor(
        input_dim=dmp_in_dim,
        patch_grid=(F_p, H_p, W_p),
        output_grid=(cfg.data.sample_n_frames, H, W),
        hidden_dim=cfg.model.dmp.hidden_dim,
    )

    # ----------------- Freeze / Trainables -----------------
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    clip_image_encoder.requires_grad_(False)
    transformer.requires_grad_(True)
    diff_mask_predictor.requires_grad_(True)

    weight_dtype = {
        "no": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[cfg.train.mixed_precision]

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    clip_image_encoder.to(accelerator.device, dtype=weight_dtype)

    trainable_params = list(transformer.parameters()) + list(diff_mask_predictor.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.train.lr,
        betas=(cfg.train.adam_beta1, cfg.train.adam_beta2),
        weight_decay=cfg.train.adam_weight_decay,
        eps=cfg.train.adam_epsilon,
    )

    # ----------------- Dataset -----------------
    train_dataset = PairedVideoDataset(
        ann_path=cfg.data.ann_path,
        data_root=cfg.data.get("data_root", None),
        sample_size=cfg.data.sample_size,
        sample_stride=cfg.data.sample_stride,
        sample_n_frames=cfg.data.sample_n_frames,
        text_drop_ratio=cfg.data.text_drop_ratio,
        mask_aug_prob=cfg.data.mask_aug_prob,
        diff_threshold=cfg.data.diff_threshold,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    lr_scheduler = get_scheduler(
        cfg.train.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.train.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=cfg.train.max_train_steps * accelerator.num_processes,
    )

    transformer, diff_mask_predictor, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, diff_mask_predictor, optimizer, train_dataloader, lr_scheduler
    )

    # ----------------- Train loop -----------------
    global_step = 0
    if args.resume_from is not None and os.path.exists(args.resume_from):
        accelerator.load_state(args.resume_from)
        try:
            global_step = int(os.path.basename(args.resume_from).split("-")[-1])
        except Exception:
            global_step = 0

    if accelerator.is_main_process:
        tb_writer = SummaryWriter(log_dir=os.path.join(output_dir, "tb"))
    else:
        tb_writer = None

    debug_dir = os.path.join(output_dir, "debug")
    viz_every = int(cfg.train.get("viz_every", 0) or 0)
    video_viz_every = int(cfg.train.get("video_viz_every", 0) or 0)
    viz_max_samples = int(cfg.train.get("viz_max_samples", 1) or 1)
    _did_first_triplet_dump = False

    progress_bar = tqdm(
        range(global_step, cfg.train.max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="train",
    )
    vae_temporal_ratio = model_cfg["vae_kwargs"]["temporal_compression_ratio"]

    transformer.train()
    diff_mask_predictor.train()
    text_encoder.eval()
    vae.eval()
    clip_image_encoder.eval()

    sigmas_train = noise_scheduler.sigmas.clone().to(accelerator.device)

    while global_step < cfg.train.max_train_steps:
        for batch in train_dataloader:
            # ---- One-shot data sanity dump on the very first batch ----
            if (not _did_first_triplet_dump) and accelerator.is_main_process:
                try:
                    dump_triplet_grid(batch, debug_dir, step=global_step,
                                      n_frames=8, max_samples=2)
                    logger.info(f"[debug_viz] wrote triplet grid to {debug_dir}")
                except Exception as e:
                    logger.warning(f"[debug_viz] dump_triplet_grid failed: {e}")
                _did_first_triplet_dump = True

            with accelerator.accumulate(transformer, diff_mask_predictor):
                # ----- shape: [B, F, C, H, W] (pixel domain in [-1, 1]) -----
                edited_pixels = batch["pixel_values"].to(accelerator.device)
                unedited_pixels = batch["ref_pixel_values"].to(accelerator.device)
                mask_pixel = batch["mask"].to(accelerator.device)  # [B, F, 1, H, W]
                diff_mask_gt = batch["diff_mask_gt"].to(accelerator.device)  # [B, F, 1, H, W]
                prompts = list(batch["text"])

                # Re-arrange to [B, C, F, H, W] for VAE
                edited_5d = rearrange(edited_pixels, "b f c h w -> b c f h w")
                unedited_5d = rearrange(unedited_pixels, "b f c h w -> b c f h w")
                mask_5d = rearrange(mask_pixel, "b f c h w -> b c f h w")

                with torch.no_grad():
                    # VAE encode (returns posterior; take mode for determinism)
                    edited_latents = []
                    unedited_latents = []
                    for i in range(edited_5d.shape[0]):
                        edited_latents.append(vae.encode(edited_5d[i:i + 1].to(vae.dtype))[0].mode())
                        unedited_latents.append(vae.encode(unedited_5d[i:i + 1].to(vae.dtype))[0].mode())
                    edited_latents = torch.cat(edited_latents, dim=0).to(weight_dtype)
                    unedited_latents = torch.cat(unedited_latents, dim=0).to(weight_dtype)

                    # Text + CLIP (null-text drop on full-batch level already done in dataset).
                    text_embeds_list = encode_text(tokenizer, text_encoder, prompts, accelerator.device, max_length=cfg.data.text_max_length)
                    # Use a zeroed CLIP image embedding for object-removal (no image prompt).
                    # The transformer expects clip_fea to have batch dim matching x (=B).
                    bsz_clip = edited_latents.shape[0]
                    clip_zero_input = [
                        torch.zeros(3, 1, 224, 224, device=accelerator.device, dtype=weight_dtype)
                        for _ in range(bsz_clip)
                    ]
                    clip_dummy = torch.zeros_like(clip_image_encoder(clip_zero_input))

                # ----- Flow Matching: sample sigma, build noisy latents -----
                B = edited_latents.shape[0]
                # Use logit-normal density (paper-aligned)
                u = compute_density_for_timestep_sampling(
                    weighting_scheme="logit_normal",
                    batch_size=B,
                    logit_mean=cfg.train.logit_mean,
                    logit_std=cfg.train.logit_std,
                    mode_scale=1.29,
                )
                indices = (u * noise_scheduler.config.num_train_timesteps).long().clamp(0, noise_scheduler.config.num_train_timesteps - 1)
                timesteps = noise_scheduler.timesteps.to(accelerator.device)[indices].to(weight_dtype)
                sigmas = sigmas_train[indices].view(B, 1, 1, 1, 1).to(weight_dtype)

                noise = torch.randn_like(edited_latents)
                noisy_latents = (1.0 - sigmas) * edited_latents + sigmas * noise
                target_velocity = noise - edited_latents  # flow-matching target

                # ----- Build conditional y (reference V + mask M as 20 channels) -----
                y = build_y_tensor(unedited_latents, mask_5d, vae_temporal_ratio, weight_dtype)

                # seq_len for transformer
                T = edited_latents.shape[2]
                h_l = edited_latents.shape[3]
                w_l = edited_latents.shape[4]
                p = transformer.module.config.patch_size if hasattr(transformer, "module") else transformer.config.patch_size
                seq_len = math.ceil(T / p[0]) * math.ceil(h_l / p[1]) * math.ceil(w_l / p[2])

                # ----- Forward -----
                model_out, mid_feats = transformer(
                    x=noisy_latents,
                    t=timesteps,
                    context=text_embeds_list,
                    seq_len=seq_len,
                    y=y,
                    clip_fea=clip_dummy,
                    return_intermediate=True,
                    selected_layers=selected_layers,
                )

                # Flow-matching MSE
                fm_loss = F.mse_loss(model_out.float(), target_velocity.float(), reduction="mean")

                # ----- DMP loss -----
                cat_feat = torch.cat(mid_feats, dim=-1)  # [B, L, D_total]
                diff_mask_pred = diff_mask_predictor(cat_feat)  # [B, 1, F, H, W]
                diff_mask_target = rearrange(diff_mask_gt, "b f c h w -> b c f h w").to(diff_mask_pred.dtype)
                dmp_loss = F.binary_cross_entropy_with_logits(diff_mask_pred, diff_mask_target)

                loss = fm_loss + cfg.train.lambda_dmp * dmp_loss

                accelerator.backward(loss)
                grad_norm_val = None
                if accelerator.sync_gradients:
                    grad_norm_val = accelerator.clip_grad_norm_(trainable_params, cfg.train.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if tb_writer is not None and global_step % cfg.train.log_every == 0:
                    try:
                        dmp_extra = dmp_metrics(diff_mask_pred.detach(), diff_mask_target.detach())
                    except Exception as e:
                        logger.warning(f"[debug_viz] dmp_metrics failed: {e}")
                        dmp_extra = None
                    log_training_scalars(
                        tb_writer, global_step,
                        total_loss=loss.item(),
                        fm_loss=fm_loss.item(),
                        dmp_loss=dmp_loss.item(),
                        grad_norm=grad_norm_val,
                        lr=lr_scheduler.get_last_lr()[0],
                        sigmas=sigmas,
                        dmp_extra=dmp_extra,
                    )

                # --- Tier-2: DMP prediction grid (cheap, image-only) ---
                if (viz_every > 0 and accelerator.is_main_process
                        and global_step > 0 and global_step % viz_every == 0):
                    try:
                        dump_dmp_grid(
                            diff_mask_pred.detach(), diff_mask_target.detach(),
                            debug_dir, step=global_step,
                            n_frames=8, max_samples=viz_max_samples,
                        )
                    except Exception as e:
                        logger.warning(f"[debug_viz] dump_dmp_grid failed: {e}")

                # --- Tier-2: x0-preview vs GT (expensive, VAE decode) ---
                if (video_viz_every > 0 and accelerator.is_main_process
                        and global_step > 0 and global_step % video_viz_every == 0):
                    try:
                        side_by_side_x0_vs_gt(
                            noisy_latents.detach(), model_out.detach(), sigmas.detach(),
                            edited_pixels.detach(), unedited_pixels.detach(),
                            mask_pixel.detach(),
                            vae, debug_dir, step=global_step,
                            fps=15, max_samples=viz_max_samples,
                        )
                    except Exception as e:
                        logger.warning(f"[debug_viz] side_by_side_x0_vs_gt failed: {e}")

                if global_step % cfg.train.save_every == 0 and accelerator.is_main_process:
                    ckpt_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(ckpt_dir)
                    # Also save standalone weights for easy inference
                    unwrapped = accelerator.unwrap_model(transformer)
                    torch.save(
                        unwrapped.state_dict(),
                        os.path.join(ckpt_dir, "transformer.pt"),
                    )
                    torch.save(
                        accelerator.unwrap_model(diff_mask_predictor).state_dict(),
                        os.path.join(ckpt_dir, "diff_mask_predictor.pt"),
                    )
                    logger.info(f"Saved checkpoint to {ckpt_dir}")

                if global_step >= cfg.train.max_train_steps:
                    break

            del noisy_latents, noise, model_out, mid_feats, y, edited_latents, unedited_latents
            gc.collect()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = os.path.join(output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        torch.save(
            accelerator.unwrap_model(transformer).state_dict(),
            os.path.join(final_dir, "transformer.pt"),
        )
        torch.save(
            accelerator.unwrap_model(diff_mask_predictor).state_dict(),
            os.path.join(final_dir, "diff_mask_predictor.pt"),
        )
        logger.info(f"Training done. Saved final weights to {final_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
