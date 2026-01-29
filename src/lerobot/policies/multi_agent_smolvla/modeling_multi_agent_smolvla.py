#!/usr/bin/env python
# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""
Multi-Agent SmolVLA Policy for coordinated dual-robot control.

Extends SmolVLA with cross-agent communication for multi-robot coordination tasks.
Each agent has its own independent VLM backbone, with bidirectional cross-attention
at two levels:
1. Latent-level: Share semantic intent between agents
2. Action-level: Coordinate trajectories between agents

Usage:
    lerobot-train --policy.type=multi_agent_smolvla --dataset.repo_id=local/dual-franka-combined
"""

import math
from collections import deque
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import Unpack

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from .configuration_multi_agent_smolvla import MultiAgentSmolVLAConfig


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None


def pad_tensor(tensor, max_len, pad_value=0):
    """Pads a tensor along sequence dimension to match max_len."""
    b, d = tensor.shape[:2]
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor
    return padded_tensor


class BidirectionalCrossAttention(nn.Module):
    """Bidirectional cross-attention between two agent representations.

    Each agent attends to the other, allowing bidirectional information flow.
    Includes layer normalization and feedforward network for each direction.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dropout: float = 0.1,
        mode: str = "symmetric",
    ):
        super().__init__()
        self.mode = mode
        # L attends to R (L queries, R provides key/value)
        self.cross_attn_L_from_R = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        # R attends to L (R queries, L provides key/value)
        self.cross_attn_R_from_L = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        # Layer norms for attention outputs
        self.norm_L_attn = nn.LayerNorm(dim)
        self.norm_R_attn = nn.LayerNorm(dim)

        # Feedforward networks
        self.ffn_L = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.ffn_R = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

        # Layer norms for FFN outputs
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


class MultiAgentVLAFlowMatching(nn.Module):
    """Flow matching model with configurable VLM and action head architecture.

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

    def __init__(self, config: MultiAgentSmolVLAConfig):
        super().__init__()
        self.config = config

        # === VLM backbone(s) ===
        if config.single_vlm:
            # Single VLM for all images
            self.vlm = SmolVLMWithExpertModel(
                model_id=config.vlm_model_name,
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
                load_vlm_weights=config.load_vlm_weights,
                attention_mode=config.attention_mode,
                num_expert_layers=config.num_expert_layers,
                num_vlm_layers=config.num_vlm_layers,
                self_attn_every_n_layers=config.self_attn_every_n_layers,
                expert_width_multiplier=config.expert_width_multiplier,
                device=config.device if config.device is not None else "auto",
            )
            vlm_hidden_size = self.vlm.config.text_config.hidden_size
            expert_hidden_size = self.vlm.expert_hidden_size
            # Combined state projection (28D -> hidden)
            self.state_proj = nn.Linear(config.state_dim_per_agent * config.num_agents, vlm_hidden_size)
        else:
            # Two independent VLM backbones (one per agent)
            self.vlm_L = SmolVLMWithExpertModel(
                model_id=config.vlm_model_name,
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
                load_vlm_weights=config.load_vlm_weights,
                attention_mode=config.attention_mode,
                num_expert_layers=config.num_expert_layers,
                num_vlm_layers=config.num_vlm_layers,
                self_attn_every_n_layers=config.self_attn_every_n_layers,
                expert_width_multiplier=config.expert_width_multiplier,
                device=config.device if config.device is not None else "auto",
            )
            self.vlm_R = SmolVLMWithExpertModel(
                model_id=config.vlm_model_name,
                freeze_vision_encoder=config.freeze_vision_encoder,
                train_expert_only=config.train_expert_only,
                load_vlm_weights=config.load_vlm_weights,
                attention_mode=config.attention_mode,
                num_expert_layers=config.num_expert_layers,
                num_vlm_layers=config.num_vlm_layers,
                self_attn_every_n_layers=config.self_attn_every_n_layers,
                expert_width_multiplier=config.expert_width_multiplier,
                device=config.device if config.device is not None else "auto",
            )
            vlm_hidden_size = self.vlm_L.config.text_config.hidden_size
            expert_hidden_size = self.vlm_L.expert_hidden_size
            # Per-agent state projections
            self.state_proj_L = nn.Linear(config.state_dim_per_agent, vlm_hidden_size)
            self.state_proj_R = nn.Linear(config.state_dim_per_agent, vlm_hidden_size)

        # === Action head(s) ===
        if config.single_action_head:
            # Single action head for combined 14D output
            combined_action_dim = config.action_dim_per_agent * config.num_agents
            self.action_in_proj = nn.Linear(combined_action_dim, expert_hidden_size)
            self.action_out_proj = nn.Linear(expert_hidden_size, combined_action_dim)
            self.action_time_mlp_in = nn.Linear(expert_hidden_size * 2, expert_hidden_size)
            self.action_time_mlp_out = nn.Linear(expert_hidden_size, expert_hidden_size)
        else:
            # Per-agent action projections (input to denoising)
            self.action_in_proj_L = nn.Linear(config.action_dim_per_agent, expert_hidden_size)
            self.action_in_proj_R = nn.Linear(config.action_dim_per_agent, expert_hidden_size)
            # Per-agent action output projections
            self.action_out_proj_L = nn.Linear(expert_hidden_size, config.action_dim_per_agent)
            self.action_out_proj_R = nn.Linear(expert_hidden_size, config.action_dim_per_agent)
            # Per-agent timestep MLPs
            self.action_time_mlp_in_L = nn.Linear(expert_hidden_size * 2, expert_hidden_size)
            self.action_time_mlp_out_L = nn.Linear(expert_hidden_size, expert_hidden_size)
            self.action_time_mlp_in_R = nn.Linear(expert_hidden_size * 2, expert_hidden_size)
            self.action_time_mlp_out_R = nn.Linear(expert_hidden_size, expert_hidden_size)

        # Level 1: Latent cross-attention (after VLM encoding) - only with multiple VLMs
        if config.enable_latent_cross_attn and not config.single_vlm:
            self.latent_cross_attn_layers = nn.ModuleList([
                BidirectionalCrossAttention(
                    dim=config.latent_cross_attn_dim,
                    heads=config.latent_cross_attn_heads,
                    mode=config.cross_attn_mode,
                )
                for _ in range(config.latent_cross_attn_layers)
            ])
            # Projection to/from cross-attention dimension
            self.latent_proj_L = nn.Linear(vlm_hidden_size, config.latent_cross_attn_dim)
            self.latent_proj_R = nn.Linear(vlm_hidden_size, config.latent_cross_attn_dim)
            self.latent_proj_back_L = nn.Linear(config.latent_cross_attn_dim, vlm_hidden_size)
            self.latent_proj_back_R = nn.Linear(config.latent_cross_attn_dim, vlm_hidden_size)

        # Level 2: Action cross-attention (during denoising) - only with multiple action heads
        if config.enable_action_cross_attn and not config.single_action_head:
            self.action_cross_attn_layers = nn.ModuleList([
                BidirectionalCrossAttention(
                    dim=config.action_cross_attn_dim,
                    heads=config.action_cross_attn_heads,
                    mode=config.cross_attn_mode,
                )
                for _ in range(config.action_cross_attn_layers)
            ])
            # Projection to/from cross-attention dimension
            self.action_attn_proj_L = nn.Linear(expert_hidden_size, config.action_cross_attn_dim)
            self.action_attn_proj_R = nn.Linear(expert_hidden_size, config.action_cross_attn_dim)
            self.action_attn_proj_back_L = nn.Linear(config.action_cross_attn_dim, expert_hidden_size)
            self.action_attn_proj_back_R = nn.Linear(config.action_cross_attn_dim, expert_hidden_size)

        # Store token IDs for image processing
        primary_vlm = self.vlm if config.single_vlm else self.vlm_L
        self.fake_image_token = primary_vlm.processor.tokenizer.fake_image_token_id
        self.global_image_token = primary_vlm.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)

        self.add_image_special_tokens = config.add_image_special_tokens
        self.prefix_length = config.prefix_length

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        return time_beta * 0.999 + 0.001

    def forward(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        actions_L: torch.Tensor,
        actions_R: torch.Tensor,
        noise_L: torch.Tensor | None = None,
        noise_R: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass for multi-agent flow matching.

        Args:
            images_L: List of image tensors for left agent [wrist_L, table_cam]
            img_masks_L: List of image masks for left agent
            images_R: List of image tensors for right agent [wrist_R, table_cam]
            img_masks_R: List of image masks for right agent
            lang_tokens: Language tokens (B, seq_len) - shared
            lang_masks: Language attention masks - shared
            state_L: Left agent state (B, state_dim)
            state_R: Right agent state (B, state_dim)
            actions_L: Left agent actions (B, chunk_size, action_dim)
            actions_R: Right agent actions (B, chunk_size, action_dim)
            noise_L: Optional noise for left agent
            noise_R: Optional noise for right agent
            time: Optional shared timestep

        Returns:
            losses_L, losses_R: Per-agent flow matching losses (B, chunk_size, action_dim)
        """
        B = state_L.shape[0]
        device = state_L.device

        # Handle single_action_head mode: combine actions
        if self.config.single_action_head:
            actions_combined = torch.cat([actions_L, actions_R], dim=-1)
            if noise_L is None:
                noise_combined = self.sample_noise(actions_combined.shape, device)
            else:
                noise_combined = torch.cat([noise_L, noise_R], dim=-1)

            if time is None:
                time = self.sample_time(B, device)

            time_expanded = time[:, None, None]
            x_t = time_expanded * noise_combined + (1 - time_expanded) * actions_combined
            u_t = noise_combined - actions_combined

            v_t = self._forward_velocity_single_action_head(
                images_L, img_masks_L, images_R, img_masks_R,
                lang_tokens, lang_masks,
                state_L, state_R, x_t, time
            )

            losses = F.mse_loss(u_t, v_t, reduction="none")
            # Split losses for logging compatibility
            action_dim = self.config.action_dim_per_agent
            losses_L = losses[:, :, :action_dim]
            losses_R = losses[:, :, action_dim:]
            return losses_L, losses_R

        # Standard dual action head mode
        if noise_L is None:
            noise_L = self.sample_noise(actions_L.shape, device)
        if noise_R is None:
            noise_R = self.sample_noise(actions_R.shape, device)

        if time is None:
            time = self.sample_time(B, device)

        # Create noisy actions: x_t = t * noise + (1-t) * actions
        time_expanded = time[:, None, None]
        x_t_L = time_expanded * noise_L + (1 - time_expanded) * actions_L
        x_t_R = time_expanded * noise_R + (1 - time_expanded) * actions_R

        # Target velocity: u_t = noise - actions
        u_t_L = noise_L - actions_L
        u_t_R = noise_R - actions_R

        # Predict velocity
        v_t_L, v_t_R = self._forward_velocity(
            images_L, img_masks_L, images_R, img_masks_R,
            lang_tokens, lang_masks,
            state_L, state_R, x_t_L, x_t_R, time
        )

        # Compute MSE loss
        losses_L = F.mse_loss(u_t_L, v_t_L, reduction="none")
        losses_R = F.mse_loss(u_t_R, v_t_R, reduction="none")

        return losses_L, losses_R

    def _forward_velocity(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        x_t_L: torch.Tensor,
        x_t_R: torch.Tensor,
        time: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict velocity for both agents with cross-attention (dual action heads)."""

        if self.config.single_vlm:
            # Single VLM mode: combine all images and state
            all_images = images_L + images_R
            all_img_masks = img_masks_L + img_masks_R
            state_combined = torch.cat([state_L, state_R], dim=-1)

            prefix, pad_mask, att_mask = self._embed_prefix_single_vlm(
                all_images, all_img_masks, lang_tokens, lang_masks, state_combined
            )

            # Duplicate prefix for both action heads (they share the same VLM output)
            prefix_L = prefix_R = prefix
            pad_mask_L = pad_mask_R = pad_mask
            att_mask_L = att_mask_R = att_mask
        else:
            # Dual VLM mode: each VLM gets all agent images + shared
            prefix_L, pad_mask_L, att_mask_L = self._embed_prefix(
                self.vlm_L, images_L, img_masks_L, lang_tokens, lang_masks, state_L
            )
            prefix_R, pad_mask_R, att_mask_R = self._embed_prefix(
                self.vlm_R, images_R, img_masks_R, lang_tokens, lang_masks, state_R
            )

            # === Level 1 - Latent Cross-Attention (only with dual VLMs) ===
            if self.config.enable_latent_cross_attn and hasattr(self, 'latent_cross_attn_layers'):
                latent_L_proj = self.latent_proj_L(prefix_L)
                latent_R_proj = self.latent_proj_R(prefix_R)

                for cross_attn in self.latent_cross_attn_layers:
                    latent_L_proj, latent_R_proj = cross_attn(
                        latent_L_proj, latent_R_proj, pad_mask_L, pad_mask_R
                    )

                prefix_L = prefix_L + self.latent_proj_back_L(latent_L_proj)
                prefix_R = prefix_R + self.latent_proj_back_R(latent_R_proj)

        # === Embed suffix (noisy actions + timestep) per agent ===
        suffix_L, suffix_pad_L, suffix_att_L = self._embed_suffix(
            x_t_L, time, self.action_in_proj_L, self.action_time_mlp_in_L, self.action_time_mlp_out_L
        )
        suffix_R, suffix_pad_R, suffix_att_R = self._embed_suffix(
            x_t_R, time, self.action_in_proj_R, self.action_time_mlp_in_R, self.action_time_mlp_out_R
        )

        # === Level 2 - Action Cross-Attention (only with dual action heads) ===
        if self.config.enable_action_cross_attn and hasattr(self, 'action_cross_attn_layers'):
            action_L_proj = self.action_attn_proj_L(suffix_L)
            action_R_proj = self.action_attn_proj_R(suffix_R)

            for cross_attn in self.action_cross_attn_layers:
                action_L_proj, action_R_proj = cross_attn(
                    action_L_proj, action_R_proj, suffix_pad_L, suffix_pad_R
                )

            suffix_L = suffix_L + self.action_attn_proj_back_L(action_L_proj)
            suffix_R = suffix_R + self.action_attn_proj_back_R(action_R_proj)

        # === Forward through VLM expert(s) ===
        if self.config.single_vlm:
            v_t_L = self._forward_expert(
                self.vlm, prefix_L, pad_mask_L, att_mask_L,
                suffix_L, suffix_pad_L, suffix_att_L, self.action_out_proj_L
            )
            v_t_R = self._forward_expert(
                self.vlm, prefix_R, pad_mask_R, att_mask_R,
                suffix_R, suffix_pad_R, suffix_att_R, self.action_out_proj_R
            )
        else:
            v_t_L = self._forward_expert(
                self.vlm_L, prefix_L, pad_mask_L, att_mask_L,
                suffix_L, suffix_pad_L, suffix_att_L, self.action_out_proj_L
            )
            v_t_R = self._forward_expert(
                self.vlm_R, prefix_R, pad_mask_R, att_mask_R,
                suffix_R, suffix_pad_R, suffix_att_R, self.action_out_proj_R
            )

        return v_t_L, v_t_R

    def _forward_velocity_single_action_head(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        x_t: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity with single action head (14D output)."""

        if self.config.single_vlm:
            # Single VLM + single action head = standard VLA
            all_images = images_L + images_R
            all_img_masks = img_masks_L + img_masks_R
            state_combined = torch.cat([state_L, state_R], dim=-1)

            prefix, pad_mask, att_mask = self._embed_prefix_single_vlm(
                all_images, all_img_masks, lang_tokens, lang_masks, state_combined
            )
        else:
            # Dual VLM + single action head: cross-attention at latent level, single output
            prefix_L, pad_mask_L, att_mask_L = self._embed_prefix(
                self.vlm_L, images_L, img_masks_L, lang_tokens, lang_masks, state_L
            )
            prefix_R, pad_mask_R, att_mask_R = self._embed_prefix(
                self.vlm_R, images_R, img_masks_R, lang_tokens, lang_masks, state_R
            )

            # Apply latent cross-attention
            if self.config.enable_latent_cross_attn and hasattr(self, 'latent_cross_attn_layers'):
                latent_L_proj = self.latent_proj_L(prefix_L)
                latent_R_proj = self.latent_proj_R(prefix_R)

                for cross_attn in self.latent_cross_attn_layers:
                    latent_L_proj, latent_R_proj = cross_attn(
                        latent_L_proj, latent_R_proj, pad_mask_L, pad_mask_R
                    )

                prefix_L = prefix_L + self.latent_proj_back_L(latent_L_proj)
                prefix_R = prefix_R + self.latent_proj_back_R(latent_R_proj)

            # Concatenate prefixes for single action head
            prefix = torch.cat([prefix_L, prefix_R], dim=1)
            pad_mask = torch.cat([pad_mask_L, pad_mask_R], dim=1)
            att_mask = torch.cat([att_mask_L, att_mask_R], dim=1)

        # Embed combined suffix
        suffix, suffix_pad, suffix_att = self._embed_suffix(
            x_t, time, self.action_in_proj, self.action_time_mlp_in, self.action_time_mlp_out
        )

        # Forward through VLM expert
        vlm = self.vlm if self.config.single_vlm else self.vlm_L
        v_t = self._forward_expert(
            vlm, prefix, pad_mask, att_mask,
            suffix, suffix_pad, suffix_att, self.action_out_proj
        )

        return v_t

    def _embed_prefix_single_vlm(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed all images, language, and combined state for single VLM mode."""
        embs = []
        pad_masks = []
        att_masks = []

        vlm = self.vlm

        # Embed all images with special tokens
        for img, img_mask in zip(images, img_masks, strict=False):
            if self.add_image_special_tokens:
                image_start_token = (
                    vlm.embed_language_tokens(
                        self.global_image_start_token.to(device=vlm.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * image_start_mask.shape[-1]
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = vlm.embed_image(img)
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask_expanded = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask_expanded)
            att_masks += [0] * num_img_embs

            if self.add_image_special_tokens:
                image_end_token = (
                    vlm.embed_language_tokens(
                        self.image_end_token.to(device=vlm.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * image_end_mask.shape[1]

        # Embed language
        lang_emb = vlm.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        # Embed combined state (28D)
        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb

        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device
        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1] * states_seq_len

        # Concatenate
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        # Pad to prefix_length
        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def _embed_prefix(
        self,
        vlm: SmolVLMWithExpertModel,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images, language, and state for one agent (dual VLM mode)."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed images with special tokens
        for img, img_mask in zip(images, img_masks, strict=False):
            if self.add_image_special_tokens:
                # Add image start tokens
                image_start_token = (
                    vlm.embed_language_tokens(
                        self.global_image_start_token.to(device=vlm.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * image_start_mask.shape[-1]
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            # Embed image
            img_emb = vlm.embed_image(img)

            # Normalize image embeddings (sqrt(dim) scaling)
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask_expanded = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask_expanded)
            att_masks += [0] * num_img_embs

            if self.add_image_special_tokens:
                # Add image end token
                image_end_token = (
                    vlm.embed_language_tokens(
                        self.image_end_token.to(device=vlm.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * image_end_mask.shape[1]

        # Embed language
        lang_emb = vlm.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        # Embed state as proper token (not scaled addition!)
        state_emb = self.state_proj_L(state) if vlm is self.vlm_L else self.state_proj_R(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb

        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device
        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # State and actions use causal attention (att_mask=1)
        att_masks += [1] * states_seq_len

        # Concatenate
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        # Pad to prefix_length for consistent KV cache size
        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def _embed_suffix(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        action_proj: nn.Linear,
        time_mlp_in: nn.Linear,
        time_mlp_out: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed noisy actions with timestep (matches original SmolVLA)."""
        embs = []
        pad_masks = []
        att_masks = []

        # Project actions
        action_emb = action_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype

        # Embed timestep using sine-cosine positional encoding
        primary_vlm = self.vlm if self.config.single_vlm else self.vlm_L
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            primary_vlm.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.to(dtype=dtype)

        # Expand and concatenate with action embedding
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        # MLP with SiLU (swish) activation
        action_time_emb = time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = time_mlp_out(action_time_emb)

        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Actions use causal attention (att_mask=1)
        att_masks += [1] * self.config.chunk_size

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, -1)

        return embs, pad_masks, att_masks

    def _forward_expert(
        self,
        vlm: SmolVLMWithExpertModel,
        prefix_embs: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_att_masks: torch.Tensor,
        suffix_embs: torch.Tensor,
        suffix_pad_masks: torch.Tensor,
        suffix_att_masks: torch.Tensor,
        action_out_proj: nn.Linear,
    ) -> torch.Tensor:
        """Forward through VLM expert and project to action space."""
        # Combine prefix and suffix
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        # Create 2D attention mask
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Forward through VLM
        (_, suffix_out), _ = vlm.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )

        # Extract action predictions (last chunk_size tokens)
        suffix_out = suffix_out[:, -self.config.chunk_size:]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Project to action space
        v_t = action_out_proj(suffix_out)

        return v_t

    def sample_actions(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        noise_L: torch.Tensor | None = None,
        noise_R: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample actions using Euler ODE solver (matches original SmolVLA direction)."""
        B = state_L.shape[0]
        device = state_L.device

        # Handle single_action_head mode
        if self.config.single_action_head:
            combined_action_dim = self.config.action_dim_per_agent * self.config.num_agents
            if noise_L is None:
                noise = self.sample_noise((B, self.config.chunk_size, combined_action_dim), device)
            else:
                noise = torch.cat([noise_L, noise_R], dim=-1) if noise_R is not None else noise_L

            actions = self._sample_actions_single_head(
                images_L, img_masks_L, images_R, img_masks_R,
                lang_tokens, lang_masks, state_L, state_R, noise
            )
            # Split into L and R
            action_dim = self.config.action_dim_per_agent
            return actions[:, :, :action_dim], actions[:, :, action_dim:]

        # Standard dual action head mode
        if noise_L is None:
            noise_L = self.sample_noise(
                (B, self.config.chunk_size, self.config.action_dim_per_agent), device
            )
        if noise_R is None:
            noise_R = self.sample_noise(
                (B, self.config.chunk_size, self.config.action_dim_per_agent), device
            )

        # Embed prefixes once for KV caching
        if self.config.single_vlm:
            all_images = images_L + images_R
            all_img_masks = img_masks_L + img_masks_R
            state_combined = torch.cat([state_L, state_R], dim=-1)
            prefix, pad_mask, att_mask = self._embed_prefix_single_vlm(
                all_images, all_img_masks, lang_tokens, lang_masks, state_combined
            )
            prefix_L = prefix_R = prefix
            pad_mask_L = pad_mask_R = pad_mask
            att_mask_L = att_mask_R = att_mask
        else:
            prefix_L, pad_mask_L, att_mask_L = self._embed_prefix(
                self.vlm_L, images_L, img_masks_L, lang_tokens, lang_masks, state_L
            )
            prefix_R, pad_mask_R, att_mask_R = self._embed_prefix(
                self.vlm_R, images_R, img_masks_R, lang_tokens, lang_masks, state_R
            )

            # Apply latent cross-attention once
            if self.config.enable_latent_cross_attn and hasattr(self, 'latent_cross_attn_layers'):
                latent_L_proj = self.latent_proj_L(prefix_L)
                latent_R_proj = self.latent_proj_R(prefix_R)

                for cross_attn in self.latent_cross_attn_layers:
                    latent_L_proj, latent_R_proj = cross_attn(
                        latent_L_proj, latent_R_proj, pad_mask_L, pad_mask_R
                    )

                prefix_L = prefix_L + self.latent_proj_back_L(latent_L_proj)
                prefix_R = prefix_R + self.latent_proj_back_R(latent_R_proj)

        # Compute KV cache for prefixes
        prefix_att_2d_L = make_att_2d_masks(pad_mask_L, att_mask_L)
        prefix_pos_L = torch.cumsum(pad_mask_L, dim=1) - 1

        if self.config.single_vlm:
            _, kv_cache_L = self.vlm.forward(
                attention_mask=prefix_att_2d_L,
                position_ids=prefix_pos_L,
                past_key_values=None,
                inputs_embeds=[prefix_L, None],
                use_cache=self.config.use_cache,
                fill_kv_cache=True,
            )
            kv_cache_R = kv_cache_L  # Same cache for both
        else:
            prefix_att_2d_R = make_att_2d_masks(pad_mask_R, att_mask_R)
            prefix_pos_R = torch.cumsum(pad_mask_R, dim=1) - 1

            _, kv_cache_L = self.vlm_L.forward(
                attention_mask=prefix_att_2d_L,
                position_ids=prefix_pos_L,
                past_key_values=None,
                inputs_embeds=[prefix_L, None],
                use_cache=self.config.use_cache,
                fill_kv_cache=True,
            )
            _, kv_cache_R = self.vlm_R.forward(
                attention_mask=prefix_att_2d_R,
                position_ids=prefix_pos_R,
                past_key_values=None,
                inputs_embeds=[prefix_R, None],
                use_cache=self.config.use_cache,
                fill_kv_cache=True,
            )

        # Euler integration
        num_steps = self.config.num_steps
        dt = -1.0 / num_steps

        x_t_L = noise_L
        x_t_R = noise_R

        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(B)

            v_t_L, v_t_R = self._denoise_step(
                x_t_L, x_t_R, time_tensor,
                prefix_L, pad_mask_L, kv_cache_L,
                prefix_R, pad_mask_R, kv_cache_R,
            )

            x_t_L = x_t_L + dt * v_t_L
            x_t_R = x_t_R + dt * v_t_R

        return x_t_L, x_t_R

    def _sample_actions_single_head(
        self,
        images_L: list[torch.Tensor],
        img_masks_L: list[torch.Tensor],
        images_R: list[torch.Tensor],
        img_masks_R: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Sample actions with single action head (14D output)."""
        B = state_L.shape[0]
        device = state_L.device

        if self.config.single_vlm:
            all_images = images_L + images_R
            all_img_masks = img_masks_L + img_masks_R
            state_combined = torch.cat([state_L, state_R], dim=-1)
            prefix, pad_mask, att_mask = self._embed_prefix_single_vlm(
                all_images, all_img_masks, lang_tokens, lang_masks, state_combined
            )
        else:
            prefix_L, pad_mask_L, att_mask_L = self._embed_prefix(
                self.vlm_L, images_L, img_masks_L, lang_tokens, lang_masks, state_L
            )
            prefix_R, pad_mask_R, att_mask_R = self._embed_prefix(
                self.vlm_R, images_R, img_masks_R, lang_tokens, lang_masks, state_R
            )

            # Apply latent cross-attention
            if self.config.enable_latent_cross_attn and hasattr(self, 'latent_cross_attn_layers'):
                latent_L_proj = self.latent_proj_L(prefix_L)
                latent_R_proj = self.latent_proj_R(prefix_R)

                for cross_attn in self.latent_cross_attn_layers:
                    latent_L_proj, latent_R_proj = cross_attn(
                        latent_L_proj, latent_R_proj, pad_mask_L, pad_mask_R
                    )

                prefix_L = prefix_L + self.latent_proj_back_L(latent_L_proj)
                prefix_R = prefix_R + self.latent_proj_back_R(latent_R_proj)

            # Concatenate prefixes
            prefix = torch.cat([prefix_L, prefix_R], dim=1)
            pad_mask = torch.cat([pad_mask_L, pad_mask_R], dim=1)
            att_mask = torch.cat([att_mask_L, att_mask_R], dim=1)

        # Compute KV cache
        prefix_att_2d = make_att_2d_masks(pad_mask, att_mask)
        prefix_pos = torch.cumsum(pad_mask, dim=1) - 1

        vlm = self.vlm if self.config.single_vlm else self.vlm_L
        _, kv_cache = vlm.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )

        # Euler integration
        num_steps = self.config.num_steps
        dt = -1.0 / num_steps
        x_t = noise

        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(B)

            suffix, suffix_pad, suffix_att = self._embed_suffix(
                x_t, time_tensor, self.action_in_proj, self.action_time_mlp_in, self.action_time_mlp_out
            )

            v_t = self._denoise_step_single(
                vlm, suffix, suffix_pad, suffix_att,
                pad_mask, kv_cache, self.action_out_proj
            )

            x_t = x_t + dt * v_t

        return x_t

    def _denoise_step(
        self,
        x_t_L: torch.Tensor,
        x_t_R: torch.Tensor,
        timestep: torch.Tensor,
        _prefix_L: torch.Tensor,  # Not used directly; KV cache has the embeddings
        pad_mask_L: torch.Tensor,
        kv_cache_L: dict,
        _prefix_R: torch.Tensor,  # Not used directly; KV cache has the embeddings
        pad_mask_R: torch.Tensor,
        kv_cache_R: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one denoising step with cross-attention (dual action heads)."""
        # Embed suffix
        suffix_L, suffix_pad_L, suffix_att_L = self._embed_suffix(
            x_t_L, timestep, self.action_in_proj_L, self.action_time_mlp_in_L, self.action_time_mlp_out_L
        )
        suffix_R, suffix_pad_R, suffix_att_R = self._embed_suffix(
            x_t_R, timestep, self.action_in_proj_R, self.action_time_mlp_in_R, self.action_time_mlp_out_R
        )

        # Apply action cross-attention (only with dual action heads)
        if self.config.enable_action_cross_attn and hasattr(self, 'action_cross_attn_layers'):
            action_L_proj = self.action_attn_proj_L(suffix_L)
            action_R_proj = self.action_attn_proj_R(suffix_R)

            for cross_attn in self.action_cross_attn_layers:
                action_L_proj, action_R_proj = cross_attn(
                    action_L_proj, action_R_proj, suffix_pad_L, suffix_pad_R
                )

            suffix_L = suffix_L + self.action_attn_proj_back_L(action_L_proj)
            suffix_R = suffix_R + self.action_attn_proj_back_R(action_R_proj)

        # Forward through experts with KV cache
        if self.config.single_vlm:
            v_t_L = self._denoise_step_single(
                self.vlm, suffix_L, suffix_pad_L, suffix_att_L,
                pad_mask_L, kv_cache_L, self.action_out_proj_L
            )
            v_t_R = self._denoise_step_single(
                self.vlm, suffix_R, suffix_pad_R, suffix_att_R,
                pad_mask_R, kv_cache_R, self.action_out_proj_R
            )
        else:
            v_t_L = self._denoise_step_single(
                self.vlm_L, suffix_L, suffix_pad_L, suffix_att_L,
                pad_mask_L, kv_cache_L, self.action_out_proj_L
            )
            v_t_R = self._denoise_step_single(
                self.vlm_R, suffix_R, suffix_pad_R, suffix_att_R,
                pad_mask_R, kv_cache_R, self.action_out_proj_R
            )

        return v_t_L, v_t_R

    def _denoise_step_single(
        self,
        vlm: SmolVLMWithExpertModel,
        suffix_embs: torch.Tensor,
        suffix_pad_masks: torch.Tensor,
        suffix_att_masks: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: dict,
        action_out_proj: nn.Linear,
    ) -> torch.Tensor:
        """Single agent denoise step using KV cache (matches original SmolVLA)."""
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        # Create attention mask that attends to KV cache
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        # Position IDs continue from prefix
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = vlm.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size:]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = action_out_proj(suffix_out)

        return v_t


class MultiAgentSmolVLAPolicy(PreTrainedPolicy):
    """Multi-Agent SmolVLA Policy for coordinated dual-robot control.

    Registered as 'multi_agent_smolvla' in LeRobot's factory system.
    Uses standard training loop - just run: lerobot-train --policy.type=multi_agent_smolvla
    """

    config_class = MultiAgentSmolVLAConfig
    name = "multi_agent_smolvla"

    def __init__(
        self,
        config: MultiAgentSmolVLAConfig,
        **kwargs,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config

        # Create multi-agent flow matching model
        self.model = MultiAgentVLAFlowMatching(config)
        self.reset()

    def reset(self):
        """Reset action queues for both agents."""
        self._queues = {
            f"{ACTION}_L": deque(maxlen=self.config.n_action_steps),
            f"{ACTION}_R": deque(maxlen=self.config.n_action_steps),
        }

    def get_optim_params(self) -> dict:
        return self.parameters()

    def forward(
        self,
        batch: dict[str, Tensor],
        noise_L: Tensor | None = None,
        noise_R: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict]:
        """
        Forward pass for training.

        Args:
            batch: Preprocessed batch with:
                - observation.images.*: Image tensors
                - observation.state: Combined state (B, 28)
                - action: Combined actions (B, chunk_size, 14)
                - OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

        Returns:
            loss: Combined loss for both agents
            info: Dict with per-agent losses for logging
        """
        # Prepare images per agent
        images_L, img_masks_L, images_R, img_masks_R = self.prepare_images(batch)

        # Split state by agent
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state_L = state[:, :self.config.state_dim_per_agent]
        state_R = state[:, self.config.state_dim_per_agent:self.config.state_dim_per_agent * 2]

        # Prepare and split actions
        actions = batch[ACTION]
        actions_L = actions[:, :, :self.config.action_dim_per_agent]
        actions_R = actions[:, :, self.config.action_dim_per_agent:self.config.action_dim_per_agent * 2]

        # Get language tokens
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # Forward through model
        losses_L, losses_R = self.model(
            images_L=images_L,
            img_masks_L=img_masks_L,
            images_R=images_R,
            img_masks_R=img_masks_R,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state_L=state_L,
            state_R=state_R,
            actions_L=actions_L,
            actions_R=actions_R,
            noise_L=noise_L,
            noise_R=noise_R,
            time=time,
        )

        # Build info dict
        loss_dict = {
            "loss_L": losses_L.mean().item(),
            "loss_R": losses_R.mean().item(),
        }

        # Apply agent loss weights
        weight_L = self.config.agent_loss_weights.get("L", 1.0)
        weight_R = self.config.agent_loss_weights.get("R", 1.0)

        if reduction == "none":
            # Return per-sample losses
            per_sample_loss_L = losses_L.mean(dim=(1, 2))
            per_sample_loss_R = losses_R.mean(dim=(1, 2))
            per_sample_loss = weight_L * per_sample_loss_L + weight_R * per_sample_loss_R
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            # Return scalar mean loss
            loss = weight_L * losses_L.mean() + weight_R * losses_R.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def prepare_images(
        self, batch: dict[str, Tensor]
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        """Prepare image tensors and masks, split by agent.

        Image routing depends on single_vlm mode:
        - single_vlm=True: All images go to L list (combined in single VLM)
        - single_vlm=False: Each VLM gets only its agent's images + shared images
          (e.g., VLM_L gets wrist_L, side_L, table_cam; VLM_R gets wrist_R, side_R, table_cam)
        """
        images_L = []
        img_masks_L = []
        images_R = []
        img_masks_R = []

        shared_keys = self.config.shared_image_keys
        agent_L_keys = self.config.agent_image_keys.get("L", [])
        agent_R_keys = self.config.agent_image_keys.get("R", [])

        def process_image(key: str) -> tuple[Tensor, Tensor] | None:
            if key not in batch:
                return None

            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]

            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)

            # Normalize from [0,1] to [-1,1]
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device

            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)

            return img, mask

        if self.config.single_vlm:
            # Single VLM mode: all images go to L list, R list stays empty
            # The model will combine L images (all agent + shared)
            all_agent_keys = agent_L_keys + agent_R_keys
            for key in all_agent_keys:
                result = process_image(key)
                if result is not None:
                    images_L.append(result[0])
                    img_masks_L.append(result[1])
            for key in shared_keys:
                result = process_image(key)
                if result is not None:
                    images_L.append(result[0])
                    img_masks_L.append(result[1])
            # R lists stay empty - model handles single VLM mode
        else:
            # Dual VLM mode: each VLM sees only its agent's images + shared
            # Agent L VLM sees agent_L images + shared
            for key in agent_L_keys:
                result = process_image(key)
                if result is not None:
                    images_L.append(result[0])
                    img_masks_L.append(result[1])
            for key in shared_keys:
                result = process_image(key)
                if result is not None:
                    images_L.append(result[0])
                    img_masks_L.append(result[1])

            # Agent R VLM sees agent_R images + shared
            for key in agent_R_keys:
                result = process_image(key)
                if result is not None:
                    images_R.append(result[0])
                    img_masks_R.append(result[1])
            for key in shared_keys:
                result = process_image(key)
                if result is not None:
                    images_R.append(result[0])
                    img_masks_R.append(result[1])

        return images_L, img_masks_L, images_R, img_masks_R

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        """Predict a chunk of actions for both agents."""
        self.eval()

        images_L, img_masks_L, images_R, img_masks_R = self.prepare_images(batch)

        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state_L = state[:, :self.config.state_dim_per_agent]
        state_R = state[:, self.config.state_dim_per_agent:self.config.state_dim_per_agent * 2]

        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        actions_L, actions_R = self.model.sample_actions(
            images_L,
            img_masks_L,
            images_R,
            img_masks_R,
            lang_tokens,
            lang_masks,
            state_L,
            state_R,
        )

        return torch.cat([actions_L, actions_R], dim=-1)

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Tensor],
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        """
        Select action for inference.

        Returns:
            actions: (B, 14) combined actions for both agents
        """
        self.eval()

        # Check if we need to generate new action chunks
        if len(self._queues[f"{ACTION}_L"]) == 0:
            # Prepare observations
            images_L, img_masks_L, images_R, img_masks_R = self.prepare_images(batch)

            state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
            state_L = state[:, :self.config.state_dim_per_agent]
            state_R = state[:, self.config.state_dim_per_agent:self.config.state_dim_per_agent * 2]

            lang_tokens = batch[OBS_LANGUAGE_TOKENS]
            lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

            # Sample actions
            actions_L, actions_R = self.model.sample_actions(
                images_L, img_masks_L, images_R, img_masks_R,
                lang_tokens, lang_masks, state_L, state_R
            )

            # Add to queues
            for i in range(min(self.config.n_action_steps, actions_L.shape[1])):
                self._queues[f"{ACTION}_L"].append(actions_L[:, i, :])
                self._queues[f"{ACTION}_R"].append(actions_R[:, i, :])

        # Pop actions from queues
        action_L = self._queues[f"{ACTION}_L"].popleft()
        action_R = self._queues[f"{ACTION}_R"].popleft()

        # Combine and return
        return torch.cat([action_L, action_R], dim=-1)
