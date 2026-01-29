#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-Agent PI0.5 - dual VLM architecture for coordinated robot control.

Architecture:
    Agent L: PaliGemma_L + Expert_L → actions_L
    Agent R: PaliGemma_R + Expert_R → actions_R

    Cross-attention at two levels:
    1. Latent level: After VLM prefix encoding, agents share semantic intent
    2. Action level: During denoising, agents coordinate trajectory planning
"""

import logging
import math
from collections import deque
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.policies.pi05.configuration_pi05 import DEFAULT_IMAGE_SIZE
from lerobot.policies.pi05.modeling_pi05 import (
    PaliGemmaWithExpertModel,
    create_sinusoidal_pos_embedding,
    get_gemma_config,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad_torch,
    sample_beta,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    OPENPI_ATTENTION_MASK_VALUE,
)

from .configuration_multi_agent_pi05 import MultiAgentPI05Config


class CrossAgentAttention(nn.Module):
    """Bidirectional cross-attention between two agents."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0, mode: str = "symmetric"):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mode = mode

        # L attends to R
        self.cross_attn_L_from_R = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        # R attends to L
        self.cross_attn_R_from_L = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # Post-attention layer norms
        self.norm_L_attn = nn.LayerNorm(dim)
        self.norm_R_attn = nn.LayerNorm(dim)

        # Feed-forward networks
        self.ffn_L = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.ffn_R = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm_L_ffn = nn.LayerNorm(dim)
        self.norm_R_ffn = nn.LayerNorm(dim)

    def forward(
        self,
        latent_L: torch.Tensor,
        latent_R: torch.Tensor,
        pad_mask_L: torch.Tensor | None = None,
        pad_mask_R: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Bidirectional cross-attention between two agents.

        Args:
            latent_L: (B, seq_L, dim) - Left agent representation
            latent_R: (B, seq_R, dim) - Right agent representation
            pad_mask_L: (B, seq_L) - Padding mask for L (True = valid)
            pad_mask_R: (B, seq_R) - Padding mask for R (True = valid)

        Returns:
            Updated (latent_L, latent_R) after cross-attention
        """
        # Convert padding masks to key_padding_mask format (True = ignore)
        key_pad_L = ~pad_mask_L if pad_mask_L is not None else None
        key_pad_R = ~pad_mask_R if pad_mask_R is not None else None

        # L attends to R
        attn_out_L, _ = self.cross_attn_L_from_R(
            query=latent_L,
            key=latent_R,
            value=latent_R,
            key_padding_mask=key_pad_R,
        )

        if self.mode == "symmetric":
            # R attends to original L (before L is updated)
            attn_out_R, _ = self.cross_attn_R_from_L(
                query=latent_R,
                key=latent_L,
                value=latent_L,
                key_padding_mask=key_pad_L,
            )
            # Apply updates to both
            latent_L = self.norm_L_attn(latent_L + attn_out_L)
            latent_L = self.norm_L_ffn(latent_L + self.ffn_L(latent_L))
            latent_R = self.norm_R_attn(latent_R + attn_out_R)
            latent_R = self.norm_R_ffn(latent_R + self.ffn_R(latent_R))
        else:
            # Sequential: R attends to updated L
            latent_L = self.norm_L_attn(latent_L + attn_out_L)
            latent_L = self.norm_L_ffn(latent_L + self.ffn_L(latent_L))
            attn_out_R, _ = self.cross_attn_R_from_L(
                query=latent_R,
                key=latent_L,
                value=latent_L,
                key_padding_mask=key_pad_L,
            )
            latent_R = self.norm_R_attn(latent_R + attn_out_R)
            latent_R = self.norm_R_ffn(latent_R + self.ffn_R(latent_R))

        return latent_L, latent_R


class MultiAgentPI05Pytorch(nn.Module):
    """Core multi-agent PI0.5 model with configurable VLM and action head architecture.

    Architecture modes (controlled by single_vlm and single_action_head):
        - single_vlm=False, single_action_head=False (default):
            Two VLMs + two action heads + cross-attention at both levels
        - single_vlm=True, single_action_head=False:
            One VLM (all images) + two action heads + cross-attention at action level
        - single_vlm=False, single_action_head=True:
            Two VLMs + one action head (14D) + cross-attention at latent level
        - single_vlm=True, single_action_head=True:
            One VLM + one action head = standard single-model VLA (no cross-attention)
    """

    def __init__(self, config: MultiAgentPI05Config):
        super().__init__()
        self.config = config

        paligemma_config = get_gemma_config(config.paligemma_variant)
        action_expert_config = get_gemma_config(config.action_expert_variant)

        if config.image_resolution[0] != config.image_resolution[1]:
            raise ValueError(
                f"PaliGemma expects square image resolution: {config.image_resolution}"
            )

        expert_width = action_expert_config.width
        vlm_width = paligemma_config.width

        # === VLM backbone(s) ===
        if config.single_vlm:
            # Single VLM for all images
            self.paligemma_with_expert = PaliGemmaWithExpertModel(
                paligemma_config,
                action_expert_config,
                use_adarms=[False, True],
                precision=config.dtype,
                image_size=config.image_resolution[0],
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
            )
        else:
            # Two independent VLM+Expert backbones
            self.paligemma_with_expert_L = PaliGemmaWithExpertModel(
                paligemma_config,
                action_expert_config,
                use_adarms=[False, True],
                precision=config.dtype,
                image_size=config.image_resolution[0],
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
            )
            self.paligemma_with_expert_R = PaliGemmaWithExpertModel(
                paligemma_config,
                action_expert_config,
                use_adarms=[False, True],
                precision=config.dtype,
                image_size=config.image_resolution[0],
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
            )

        # === Action head(s) ===
        if config.single_action_head:
            # Single action head for combined 14D output
            combined_action_dim = config.action_dim_per_agent * config.num_agents
            self.action_in_proj = nn.Linear(combined_action_dim, expert_width)
            self.action_out_proj = nn.Linear(expert_width, combined_action_dim)
            self.time_mlp_in = nn.Linear(expert_width, expert_width)
            self.time_mlp_out = nn.Linear(expert_width, expert_width)
        else:
            # Per-agent action projections
            self.action_in_proj_L = nn.Linear(config.action_dim_per_agent, expert_width)
            self.action_in_proj_R = nn.Linear(config.action_dim_per_agent, expert_width)
            self.action_out_proj_L = nn.Linear(expert_width, config.action_dim_per_agent)
            self.action_out_proj_R = nn.Linear(expert_width, config.action_dim_per_agent)
            # Per-agent timestep MLPs
            self.time_mlp_in_L = nn.Linear(expert_width, expert_width)
            self.time_mlp_out_L = nn.Linear(expert_width, expert_width)
            self.time_mlp_in_R = nn.Linear(expert_width, expert_width)
            self.time_mlp_out_R = nn.Linear(expert_width, expert_width)

        # === Cross-attention layers ===
        # Latent cross-attention only with multiple VLMs
        if config.enable_latent_cross_attn and not config.single_vlm:
            self.latent_cross_attn_layers = nn.ModuleList([
                CrossAgentAttention(
                    dim=vlm_width,
                    num_heads=config.latent_cross_attn_heads,
                    mode=config.cross_attn_mode,
                )
                for _ in range(config.latent_cross_attn_layers)
            ])
        else:
            self.latent_cross_attn_layers = None

        # Action cross-attention only with multiple action heads
        if config.enable_action_cross_attn and not config.single_action_head:
            self.action_cross_attn_layers = nn.ModuleList([
                CrossAgentAttention(
                    dim=expert_width,
                    num_heads=config.action_cross_attn_heads,
                    mode=config.cross_attn_mode,
                )
                for _ in range(config.action_cross_attn_layers)
            ])
        else:
            self.action_cross_attn_layers = None

        self.gradient_checkpointing_enabled = False

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        time_beta = sample_beta(
            self.config.time_sampling_beta_alpha,
            self.config.time_sampling_beta_beta,
            bsize,
            device
        )
        time = time_beta * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def embed_prefix(
        self,
        vlm: PaliGemmaWithExpertModel,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        tokens: torch.Tensor,
        masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images and language tokens for one agent."""
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = vlm.embed_image(img)
            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        # Process language tokens
        lang_emb = vlm.embed_language_tokens(tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(masks)
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        time_mlp_in: nn.Linear,
        time_mlp_out: nn.Linear,
        action_in_proj: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed noisy actions and timestep for one agent."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Action embedding
        action_emb = action_in_proj(noisy_actions)

        # Time MLP
        time_emb = time_mlp_in(time_emb)
        time_emb = F.silu(time_emb)
        time_emb = time_mlp_out(time_emb)
        time_emb = F.silu(time_emb)

        adarms_cond = time_emb
        action_time_emb = action_emb

        embs.append(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Causal attention for actions
        att_masks += [1] + ([0] * (self.config.chunk_size - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        actions_L: torch.Tensor,
        actions_R: torch.Tensor,
        noise_L: torch.Tensor | None = None,
        noise_R: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass for multi-agent flow matching.

        Returns:
            (loss_L, loss_R): Per-element MSE losses for each agent
        """
        bsize = actions_L.shape[0]
        device = actions_L.device

        if noise_L is None:
            noise_L = self.sample_noise(actions_L.shape, device)
        if noise_R is None:
            noise_R = self.sample_noise(actions_R.shape, device)
        if time is None:
            time = self.sample_time(bsize, device)

        time_expanded = time[:, None, None]

        # Interpolate between noise and actions
        x_t_L = time_expanded * noise_L + (1 - time_expanded) * actions_L
        x_t_R = time_expanded * noise_R + (1 - time_expanded) * actions_R
        u_t_L = noise_L - actions_L
        u_t_R = noise_R - actions_R

        # Embed prefix for both agents
        prefix_embs_L, prefix_pad_masks_L, prefix_att_masks_L = self.embed_prefix(
            self.paligemma_with_expert_L, images_L, img_masks_L, lang_tokens, lang_masks
        )
        prefix_embs_R, prefix_pad_masks_R, prefix_att_masks_R = self.embed_prefix(
            self.paligemma_with_expert_R, images_R, img_masks_R, lang_tokens, lang_masks
        )

        # === Latent cross-attention ===
        if self.latent_cross_attn_layers is not None:
            for cross_attn in self.latent_cross_attn_layers:
                prefix_embs_L, prefix_embs_R = cross_attn(
                    prefix_embs_L, prefix_embs_R,
                    prefix_pad_masks_L, prefix_pad_masks_R
                )

        # Embed suffix for both agents
        suffix_embs_L, suffix_pad_masks_L, suffix_att_masks_L, adarms_cond_L = self.embed_suffix(
            x_t_L, time, self.time_mlp_in_L, self.time_mlp_out_L, self.action_in_proj_L
        )
        suffix_embs_R, suffix_pad_masks_R, suffix_att_masks_R, adarms_cond_R = self.embed_suffix(
            x_t_R, time, self.time_mlp_in_R, self.time_mlp_out_R, self.action_in_proj_R
        )

        # Cast to bfloat16 if needed
        dtype = self.paligemma_with_expert_L.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if dtype == torch.bfloat16:
            prefix_embs_L = prefix_embs_L.to(torch.bfloat16)
            suffix_embs_L = suffix_embs_L.to(torch.bfloat16)
            prefix_embs_R = prefix_embs_R.to(torch.bfloat16)
            suffix_embs_R = suffix_embs_R.to(torch.bfloat16)

        # Prepare attention masks
        pad_masks_L = torch.cat([prefix_pad_masks_L, suffix_pad_masks_L], dim=1)
        att_masks_L = torch.cat([prefix_att_masks_L, suffix_att_masks_L], dim=1)
        pad_masks_R = torch.cat([prefix_pad_masks_R, suffix_pad_masks_R], dim=1)
        att_masks_R = torch.cat([prefix_att_masks_R, suffix_att_masks_R], dim=1)

        att_2d_masks_L = make_att_2d_masks(pad_masks_L, att_masks_L)
        att_2d_masks_R = make_att_2d_masks(pad_masks_R, att_masks_R)

        position_ids_L = torch.cumsum(pad_masks_L, dim=1) - 1
        position_ids_R = torch.cumsum(pad_masks_R, dim=1) - 1

        att_2d_masks_4d_L = self._prepare_attention_masks_4d(att_2d_masks_L)
        att_2d_masks_4d_R = self._prepare_attention_masks_4d(att_2d_masks_R)

        # Forward through both VLMs
        (_, suffix_out_L), _ = self.paligemma_with_expert_L.forward(
            attention_mask=att_2d_masks_4d_L,
            position_ids=position_ids_L,
            past_key_values=None,
            inputs_embeds=[prefix_embs_L, suffix_embs_L],
            use_cache=False,
            adarms_cond=[None, adarms_cond_L],
        )
        (_, suffix_out_R), _ = self.paligemma_with_expert_R.forward(
            attention_mask=att_2d_masks_4d_R,
            position_ids=position_ids_R,
            past_key_values=None,
            inputs_embeds=[prefix_embs_R, suffix_embs_R],
            use_cache=False,
            adarms_cond=[None, adarms_cond_R],
        )

        # === Action cross-attention ===
        if self.action_cross_attn_layers is not None:
            for cross_attn in self.action_cross_attn_layers:
                suffix_out_L, suffix_out_R = cross_attn(
                    suffix_out_L, suffix_out_R,
                    suffix_pad_masks_L, suffix_pad_masks_R
                )

        # Extract action predictions
        suffix_out_L = suffix_out_L[:, -self.config.chunk_size:]
        suffix_out_R = suffix_out_R[:, -self.config.chunk_size:]

        suffix_out_L = suffix_out_L.to(dtype=torch.float32)
        suffix_out_R = suffix_out_R.to(dtype=torch.float32)

        v_t_L = self.action_out_proj_L(suffix_out_L)
        v_t_R = self.action_out_proj_R(suffix_out_R)

        # Compute per-element MSE loss
        loss_L = F.mse_loss(u_t_L, v_t_L, reduction="none")
        loss_R = F.mse_loss(u_t_R, v_t_R, reduction="none")

        return loss_L, loss_R

    @torch.no_grad()
    def sample_actions(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        noise_L: torch.Tensor | None = None,
        noise_R: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample actions for both agents using Euler integration."""
        if num_steps is None:
            num_steps = self.config.num_inference_steps

        bsize = lang_tokens.shape[0]
        device = lang_tokens.device

        if noise_L is None:
            noise_L = self.sample_noise(
                (bsize, self.config.chunk_size, self.config.action_dim_per_agent), device
            )
        if noise_R is None:
            noise_R = self.sample_noise(
                (bsize, self.config.chunk_size, self.config.action_dim_per_agent), device
            )

        # Embed prefix for both agents
        prefix_embs_L, prefix_pad_masks_L, prefix_att_masks_L = self.embed_prefix(
            self.paligemma_with_expert_L, images_L, img_masks_L, lang_tokens, lang_masks
        )
        prefix_embs_R, prefix_pad_masks_R, prefix_att_masks_R = self.embed_prefix(
            self.paligemma_with_expert_R, images_R, img_masks_R, lang_tokens, lang_masks
        )

        # === Latent cross-attention ===
        if self.latent_cross_attn_layers is not None:
            for cross_attn in self.latent_cross_attn_layers:
                prefix_embs_L, prefix_embs_R = cross_attn(
                    prefix_embs_L, prefix_embs_R,
                    prefix_pad_masks_L, prefix_pad_masks_R
                )

        # Cache prefix through VLM (no suffix yet)
        prefix_att_2d_masks_L = make_att_2d_masks(prefix_pad_masks_L, prefix_att_masks_L)
        prefix_att_2d_masks_R = make_att_2d_masks(prefix_pad_masks_R, prefix_att_masks_R)
        prefix_position_ids_L = torch.cumsum(prefix_pad_masks_L, dim=1) - 1
        prefix_position_ids_R = torch.cumsum(prefix_pad_masks_R, dim=1) - 1

        prefix_att_4d_L = self._prepare_attention_masks_4d(prefix_att_2d_masks_L)
        prefix_att_4d_R = self._prepare_attention_masks_4d(prefix_att_2d_masks_R)

        self.paligemma_with_expert_L.paligemma.language_model.config._attn_implementation = "eager"
        self.paligemma_with_expert_R.paligemma.language_model.config._attn_implementation = "eager"

        _, past_kv_L = self.paligemma_with_expert_L.forward(
            attention_mask=prefix_att_4d_L,
            position_ids=prefix_position_ids_L,
            past_key_values=None,
            inputs_embeds=[prefix_embs_L, None],
            use_cache=True,
        )
        _, past_kv_R = self.paligemma_with_expert_R.forward(
            attention_mask=prefix_att_4d_R,
            position_ids=prefix_position_ids_R,
            past_key_values=None,
            inputs_embeds=[prefix_embs_R, None],
            use_cache=True,
        )

        # Euler integration from t=1 to t=0
        dt = -1.0 / num_steps
        x_t_L = noise_L
        x_t_R = noise_R

        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)

            v_t_L, v_t_R = self.denoise_step(
                prefix_pad_masks_L, prefix_pad_masks_R,
                past_kv_L, past_kv_R,
                x_t_L, x_t_R,
                time_tensor,
            )

            x_t_L = x_t_L + dt * v_t_L
            x_t_R = x_t_R + dt * v_t_R

        return x_t_L, x_t_R

    def denoise_step(
        self,
        prefix_pad_masks_L: torch.Tensor,
        prefix_pad_masks_R: torch.Tensor,
        past_kv_L,
        past_kv_R,
        x_t_L: torch.Tensor,
        x_t_R: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One denoising step for both agents."""
        # Embed suffix
        suffix_embs_L, suffix_pad_masks_L, suffix_att_masks_L, adarms_cond_L = self.embed_suffix(
            x_t_L, timestep, self.time_mlp_in_L, self.time_mlp_out_L, self.action_in_proj_L
        )
        suffix_embs_R, suffix_pad_masks_R, suffix_att_masks_R, adarms_cond_R = self.embed_suffix(
            x_t_R, timestep, self.time_mlp_in_R, self.time_mlp_out_R, self.action_in_proj_R
        )

        suffix_len = suffix_pad_masks_L.shape[1]
        batch_size = prefix_pad_masks_L.shape[0]
        prefix_len_L = prefix_pad_masks_L.shape[1]
        prefix_len_R = prefix_pad_masks_R.shape[1]

        # Build attention masks for suffix attending to prefix + suffix
        prefix_pad_2d_L = prefix_pad_masks_L[:, None, :].expand(batch_size, suffix_len, prefix_len_L)
        prefix_pad_2d_R = prefix_pad_masks_R[:, None, :].expand(batch_size, suffix_len, prefix_len_R)

        suffix_att_2d_L = make_att_2d_masks(suffix_pad_masks_L, suffix_att_masks_L)
        suffix_att_2d_R = make_att_2d_masks(suffix_pad_masks_R, suffix_att_masks_R)

        full_att_2d_L = torch.cat([prefix_pad_2d_L, suffix_att_2d_L], dim=2)
        full_att_2d_R = torch.cat([prefix_pad_2d_R, suffix_att_2d_R], dim=2)

        prefix_offsets_L = torch.sum(prefix_pad_masks_L, dim=-1)[:, None]
        prefix_offsets_R = torch.sum(prefix_pad_masks_R, dim=-1)[:, None]

        position_ids_L = prefix_offsets_L + torch.cumsum(suffix_pad_masks_L, dim=1) - 1
        position_ids_R = prefix_offsets_R + torch.cumsum(suffix_pad_masks_R, dim=1) - 1

        full_att_4d_L = self._prepare_attention_masks_4d(full_att_2d_L)
        full_att_4d_R = self._prepare_attention_masks_4d(full_att_2d_R)

        self.paligemma_with_expert_L.gemma_expert.model.config._attn_implementation = "eager"
        self.paligemma_with_expert_R.gemma_expert.model.config._attn_implementation = "eager"

        outputs_L, _ = self.paligemma_with_expert_L.forward(
            attention_mask=full_att_4d_L,
            position_ids=position_ids_L,
            past_key_values=past_kv_L,
            inputs_embeds=[None, suffix_embs_L],
            use_cache=False,
            adarms_cond=[None, adarms_cond_L],
        )
        outputs_R, _ = self.paligemma_with_expert_R.forward(
            attention_mask=full_att_4d_R,
            position_ids=position_ids_R,
            past_key_values=past_kv_R,
            inputs_embeds=[None, suffix_embs_R],
            use_cache=False,
            adarms_cond=[None, adarms_cond_R],
        )

        suffix_out_L = outputs_L[1]
        suffix_out_R = outputs_R[1]

        # === Action cross-attention ===
        if self.action_cross_attn_layers is not None:
            for cross_attn in self.action_cross_attn_layers:
                suffix_out_L, suffix_out_R = cross_attn(
                    suffix_out_L, suffix_out_R,
                    suffix_pad_masks_L, suffix_pad_masks_R
                )

        suffix_out_L = suffix_out_L[:, -self.config.chunk_size:]
        suffix_out_R = suffix_out_R[:, -self.config.chunk_size:]

        suffix_out_L = suffix_out_L.to(dtype=torch.float32)
        suffix_out_R = suffix_out_R.to(dtype=torch.float32)

        return self.action_out_proj_L(suffix_out_L), self.action_out_proj_R(suffix_out_R)


class MultiAgentPI05Policy(PreTrainedPolicy):
    """Multi-Agent PI0.5 Policy for dual-robot coordination."""

    config_class = MultiAgentPI05Config
    name = "multi_agent_pi05"

    def __init__(self, config: MultiAgentPI05Config, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.model = MultiAgentPI05Pytorch(config)
        self.model.to(config.device)

        self.reset()

    def reset(self):
        """Reset internal state."""
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def _preprocess_images(
        self, batch: dict[str, Tensor]
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        """Preprocess images and split by agent.

        Image routing depends on single_vlm mode:
        - single_vlm=True: All images go to L list (combined in single VLM)
        - single_vlm=False: Each VLM gets only its agent's images + shared images
          (e.g., VLM_L gets wrist_L, side_L, table_cam; VLM_R gets wrist_R, side_R, table_cam)
        """
        device = next(self.parameters()).device

        images_L = []
        img_masks_L = []
        images_R = []
        img_masks_R = []

        def process_image(img: Tensor) -> Tensor:
            if img.device != device:
                img = img.to(device)
            if img.dtype != torch.float32:
                img = img.to(torch.float32)

            # Handle [B, C, H, W] format
            is_channels_first = img.shape[1] == 3
            if is_channels_first:
                img = img.permute(0, 2, 3, 1)

            if img.shape[1:3] != self.config.image_resolution:
                img = resize_with_pad_torch(img, *self.config.image_resolution)

            # Normalize to [-1, 1]
            img = img * 2.0 - 1.0

            if is_channels_first:
                img = img.permute(0, 3, 1, 2)

            return img

        agent_L_keys = self.config.agent_image_keys.get("L", [])
        agent_R_keys = self.config.agent_image_keys.get("R", [])
        shared_keys = self.config.shared_image_keys

        if self.config.single_vlm:
            # Single VLM mode: all images go to L list
            all_agent_keys = agent_L_keys + agent_R_keys
            for key in all_agent_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_L.append(img)
                    img_masks_L.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
            for key in shared_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_L.append(img)
                    img_masks_L.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
            # R lists stay empty
        else:
            # Dual VLM mode: each VLM sees only its agent's images + shared
            # Agent L VLM sees agent_L images + shared
            for key in agent_L_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_L.append(img)
                    img_masks_L.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
            for key in shared_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_L.append(img)
                    img_masks_L.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))

            # Agent R VLM sees agent_R images + shared
            for key in agent_R_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_R.append(img)
                    img_masks_R.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
            for key in shared_keys:
                if key in batch:
                    img = process_image(batch[key])
                    images_R.append(img)
                    img_masks_R.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))

        return images_L, img_masks_L, images_R, img_masks_R

    def prepare_images(self, batch: dict[str, Tensor]):
        """Alias for _preprocess_images for compatibility."""
        return self._preprocess_images(batch)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single action given environment observations."""
        self.eval()

        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, :self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))

        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Predict a chunk of actions for both agents."""
        self.eval()

        images_L, img_masks_L, images_R, img_masks_R = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        actions_L, actions_R = self.model.sample_actions(
            images_L, img_masks_L, images_R, img_masks_R, tokens, masks
        )

        # Concatenate agent actions: (B, chunk_size, 14)
        actions = torch.cat([actions_L, actions_R], dim=-1)
        return actions

    def forward(
        self,
        batch: dict[str, Tensor],
        noise_L: Tensor | None = None,
        noise_R: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict]:
        """Forward pass for training."""
        images_L, img_masks_L, images_R, img_masks_R = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # Split actions by agent
        actions = batch[ACTION]
        if actions.ndim == 2:
            # (B, action_dim) -> (B, 1, action_dim)
            actions = actions.unsqueeze(1)
        elif actions.ndim == 3 and actions.shape[1] != self.config.chunk_size:
            # Handle temporal dimension
            actions = actions[:, -self.config.chunk_size:, :]

        actions_L = actions[:, :, :self.config.action_dim_per_agent]
        actions_R = actions[:, :, self.config.action_dim_per_agent:self.config.action_dim_per_agent * 2]

        # Forward pass
        loss_L, loss_R = self.model.forward(
            images_L, img_masks_L, images_R, img_masks_R,
            tokens, masks,
            actions_L, actions_R,
            noise_L, noise_R, time,
        )

        # Compute weighted loss
        weight_L = self.config.agent_loss_weights.get("L", 1.0)
        weight_R = self.config.agent_loss_weights.get("R", 1.0)

        loss_L_mean = loss_L.mean()
        loss_R_mean = loss_R.mean()

        if reduction == "mean":
            loss = weight_L * loss_L_mean + weight_R * loss_R_mean
        else:
            loss = weight_L * loss_L.mean(dim=(1, 2)) + weight_R * loss_R.mean(dim=(1, 2))

        info = {
            "loss_L": loss_L_mean.item(),
            "loss_R": loss_R_mean.item(),
            "loss": (loss_L_mean + loss_R_mean).item(),
        }

        return loss, info
