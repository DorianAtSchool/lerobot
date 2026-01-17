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
Uses bidirectional cross-attention at two levels:
1. Latent-level: Share semantic intent between agents
2. Action-level: Coordinate trajectories between agents

Usage:
    lerobot-train --policy.type=multi_agent_smolvla --dataset.repo_id=local/dual-franka-combined
"""

from collections import deque
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import Unpack

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_vector,
)
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from .configuration_multi_agent_smolvla import MultiAgentSmolVLAConfig


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None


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
    ):
        super().__init__()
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Bidirectional cross-attention between two agents.

        Args:
            latent_L: (B, seq_L, dim) - Left agent representation
            latent_R: (B, seq_R, dim) - Right agent representation

        Returns:
            Updated (latent_L, latent_R) after cross-attention
        """
        # L attends to R
        attn_out_L, _ = self.cross_attn_L_from_R(
            query=latent_L,
            key=latent_R,
            value=latent_R,
        )
        latent_L = self.norm_L_attn(latent_L + attn_out_L)
        latent_L = self.norm_L_ffn(latent_L + self.ffn_L(latent_L))

        # R attends to L
        attn_out_R, _ = self.cross_attn_R_from_L(
            query=latent_R,
            key=latent_L,
            value=latent_L,
        )
        latent_R = self.norm_R_attn(latent_R + attn_out_R)
        latent_R = self.norm_R_ffn(latent_R + self.ffn_R(latent_R))

        return latent_L, latent_R


class MultiAgentVLAFlowMatching(nn.Module):
    """Flow matching model with dual agents and cross-attention communication.

    Architecture:
        1. Shared VLM backbone processes all images + language
        2. Per-agent state projections
        3. Level 1: Latent cross-attention (share semantic intent)
        4. Per-agent action experts
        5. Level 2: Action cross-attention (coordinate trajectories)
    """

    def __init__(self, config: MultiAgentSmolVLAConfig):
        super().__init__()
        self.config = config

        # Shared VLM backbone (processes images + language for both agents)
        self.vlm_with_expert = SmolVLMWithExpertModel(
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

        vlm_hidden_size = self.vlm_with_expert.config.text_config.hidden_size
        expert_hidden_size = self.vlm_with_expert.expert_hidden_size

        # Per-agent state projections
        self.state_proj_L = nn.Linear(config.state_dim_per_agent, vlm_hidden_size)
        self.state_proj_R = nn.Linear(config.state_dim_per_agent, vlm_hidden_size)

        # Per-agent action projections (input to denoising)
        self.action_in_proj_L = nn.Linear(config.action_dim_per_agent, expert_hidden_size)
        self.action_in_proj_R = nn.Linear(config.action_dim_per_agent, expert_hidden_size)

        # Per-agent action output projections
        self.action_out_proj_L = nn.Linear(expert_hidden_size, config.action_dim_per_agent)
        self.action_out_proj_R = nn.Linear(expert_hidden_size, config.action_dim_per_agent)

        # Shared timestep MLP
        self.action_time_mlp_in = nn.Linear(expert_hidden_size * 2, expert_hidden_size)
        self.action_time_mlp_out = nn.Linear(expert_hidden_size, expert_hidden_size)

        # Level 1: Latent cross-attention (after VLM encoding)
        if config.enable_latent_cross_attn:
            self.latent_cross_attn_layers = nn.ModuleList([
                BidirectionalCrossAttention(
                    dim=config.latent_cross_attn_dim,
                    heads=config.latent_cross_attn_heads,
                )
                for _ in range(config.latent_cross_attn_layers)
            ])
            # Projection to/from cross-attention dimension
            self.latent_proj_L = nn.Linear(vlm_hidden_size, config.latent_cross_attn_dim)
            self.latent_proj_R = nn.Linear(vlm_hidden_size, config.latent_cross_attn_dim)
            self.latent_proj_back_L = nn.Linear(config.latent_cross_attn_dim, vlm_hidden_size)
            self.latent_proj_back_R = nn.Linear(config.latent_cross_attn_dim, vlm_hidden_size)

        # Level 2: Action cross-attention (during denoising)
        if config.enable_action_cross_attn:
            self.action_cross_attn_layers = nn.ModuleList([
                BidirectionalCrossAttention(
                    dim=config.action_cross_attn_dim,
                    heads=config.action_cross_attn_heads,
                )
                for _ in range(config.action_cross_attn_layers)
            ])
            # Projection to/from cross-attention dimension
            self.action_attn_proj_L = nn.Linear(expert_hidden_size, config.action_cross_attn_dim)
            self.action_attn_proj_R = nn.Linear(expert_hidden_size, config.action_cross_attn_dim)
            self.action_attn_proj_back_L = nn.Linear(config.action_cross_attn_dim, expert_hidden_size)
            self.action_attn_proj_back_R = nn.Linear(config.action_cross_attn_dim, expert_hidden_size)

        # Store token IDs for image processing
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        return time_beta * 0.999 + 0.001

    def forward(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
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
            images: List of image tensors (shared + per-agent)
            img_masks: List of image masks
            lang_tokens: Language tokens (B, seq_len)
            lang_masks: Language attention masks
            state_L: Left agent state (B, state_dim)
            state_R: Right agent state (B, state_dim)
            actions_L: Left agent actions (B, chunk_size, action_dim)
            actions_R: Right agent actions (B, chunk_size, action_dim)
            noise_L: Optional noise for left agent
            noise_R: Optional noise for right agent
            time: Optional shared timestep

        Returns:
            losses_L, losses_R: Per-agent flow matching losses
        """
        B = state_L.shape[0]
        device = state_L.device

        # Sample noise if not provided
        if noise_L is None:
            noise_L = self.sample_noise(actions_L.shape, device)
        if noise_R is None:
            noise_R = self.sample_noise(actions_R.shape, device)

        # Sample timestep (synchronized for both agents)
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
        v_t_L, v_t_R = self._predict_velocity(
            images, img_masks, lang_tokens, lang_masks,
            state_L, state_R, x_t_L, x_t_R, time
        )

        # Compute MSE loss
        losses_L = F.mse_loss(u_t_L, v_t_L, reduction="none")
        losses_R = F.mse_loss(u_t_R, v_t_R, reduction="none")

        return losses_L, losses_R

    def _predict_velocity(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state_L: torch.Tensor,
        state_R: torch.Tensor,
        x_t_L: torch.Tensor,
        x_t_R: torch.Tensor,
        time: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict velocity for both agents with cross-attention."""
        B = state_L.shape[0]
        device = state_L.device
        dtype = state_L.dtype

        # === Stage 1: Embed images and language with VLM ===
        # For simplicity, we process all images together through the shared VLM
        # In a full implementation, we'd separate shared vs per-agent images
        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_shared_prefix(
            images, img_masks, lang_tokens, lang_masks
        )

        # === Stage 2: Add per-agent state embeddings ===
        state_emb_L = self.state_proj_L(state_L)  # (B, vlm_hidden)
        state_emb_R = self.state_proj_R(state_R)  # (B, vlm_hidden)

        # Create per-agent latent representations
        # In a full implementation, you'd split the VLM output per agent based on image keys
        # For now, we add state embedding to the shared prefix
        latent_L = prefix_embs.clone()
        latent_R = prefix_embs.clone()

        # Add state embeddings as additional tokens
        latent_L = latent_L + state_emb_L.unsqueeze(1).expand(-1, latent_L.shape[1], -1) * 0.1
        latent_R = latent_R + state_emb_R.unsqueeze(1).expand(-1, latent_R.shape[1], -1) * 0.1

        # === Stage 3: Level 1 - Latent Cross-Attention ===
        if self.config.enable_latent_cross_attn:
            # Project to cross-attention dimension
            latent_L_proj = self.latent_proj_L(latent_L)
            latent_R_proj = self.latent_proj_R(latent_R)

            # Apply cross-attention layers
            for cross_attn in self.latent_cross_attn_layers:
                latent_L_proj, latent_R_proj = cross_attn(latent_L_proj, latent_R_proj)

            # Project back and residual connection
            latent_L = latent_L + self.latent_proj_back_L(latent_L_proj)
            latent_R = latent_R + self.latent_proj_back_R(latent_R_proj)

        # === Stage 4: Embed noisy actions with timestep ===
        action_emb_L = self._embed_action_with_time(x_t_L, time, self.action_in_proj_L)
        action_emb_R = self._embed_action_with_time(x_t_R, time, self.action_in_proj_R)

        # === Stage 5: Level 2 - Action Cross-Attention ===
        if self.config.enable_action_cross_attn:
            action_L_proj = self.action_attn_proj_L(action_emb_L)
            action_R_proj = self.action_attn_proj_R(action_emb_R)

            for cross_attn in self.action_cross_attn_layers:
                action_L_proj, action_R_proj = cross_attn(action_L_proj, action_R_proj)

            action_emb_L = action_emb_L + self.action_attn_proj_back_L(action_L_proj)
            action_emb_R = action_emb_R + self.action_attn_proj_back_R(action_R_proj)

        # === Stage 6: Decode to velocity predictions ===
        # Use expert decoder to predict velocity
        v_t_L = self._decode_velocity(latent_L, action_emb_L, prefix_pad_masks, prefix_att_masks)
        v_t_R = self._decode_velocity(latent_R, action_emb_R, prefix_pad_masks, prefix_att_masks)

        # Project to action space
        v_t_L = self.action_out_proj_L(v_t_L)
        v_t_R = self.action_out_proj_R(v_t_R)

        return v_t_L, v_t_R

    def _embed_shared_prefix(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images and language using shared VLM backbone."""
        import math

        embs = []
        pad_masks = []
        att_masks = []

        # Embed images
        for img, img_mask in zip(images, img_masks):
            img_emb = self.vlm_with_expert.embed_image(img)

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * math.sqrt(img_emb_dim)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask_expanded = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask_expanded)
            att_masks += [0] * num_img_embs

        # Embed language
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        # Concatenate
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=embs.device)
        att_masks = att_masks[None, :].expand(embs.shape[0], -1)

        return embs, pad_masks, att_masks

    def _embed_action_with_time(
        self,
        noisy_actions: torch.Tensor,
        time: torch.Tensor,
        action_proj: nn.Linear,
    ) -> torch.Tensor:
        """Embed noisy actions with timestep using MLP."""
        action_emb = action_proj(noisy_actions)
        device = action_emb.device
        dtype = action_emb.dtype

        # Create timestep embedding
        time_emb = create_sinusoidal_pos_embedding(
            time,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        ).to(dtype=dtype)

        # Expand and concatenate
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        # MLP
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        return action_time_emb

    def _decode_velocity(
        self,
        prefix_embs: torch.Tensor,
        action_embs: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_att_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Decode velocity using expert model."""
        B = prefix_embs.shape[0]
        chunk_size = action_embs.shape[1]

        # Create suffix masks
        suffix_pad_masks = torch.ones(B, chunk_size, dtype=torch.bool, device=action_embs.device)
        suffix_att_masks = torch.ones(B, chunk_size, dtype=prefix_att_masks.dtype, device=action_embs.device)

        # Combine masks
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Forward through expert
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, action_embs],
            use_cache=False,
            fill_kv_cache=False,
        )

        # Extract action predictions
        suffix_out = suffix_out[:, -chunk_size:]
        suffix_out = suffix_out.to(dtype=torch.float32)

        return suffix_out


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
        # Prepare images
        images, img_masks = self.prepare_images(batch)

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
            images=images,
            img_masks=img_masks,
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

    def prepare_images(self, batch: dict[str, Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        """Prepare image tensors and masks from batch."""
        from lerobot.policies.smolvla.modeling_smolvla import resize_with_pad

        images = []
        img_masks = []

        for key in self.config.image_features:
            if key not in batch:
                continue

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

            images.append(img)
            img_masks.append(mask)

        return images, img_masks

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

        # Prepare observations
        images, img_masks = self.prepare_images(batch)

        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state_L = state[:, :self.config.state_dim_per_agent]
        state_R = state[:, self.config.state_dim_per_agent:self.config.state_dim_per_agent * 2]

        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # Check if we need to generate new action chunks
        if len(self._queues[f"{ACTION}_L"]) == 0:
            # Sample actions using ODE solver
            actions_L, actions_R = self._sample_actions(
                images, img_masks, lang_tokens, lang_masks, state_L, state_R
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

    def _sample_actions(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state_L: Tensor,
        state_R: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Sample actions using Euler ODE solver."""
        B = state_L.shape[0]
        device = state_L.device

        # Initialize with noise
        actions_L = self.model.sample_noise(
            (B, self.config.chunk_size, self.config.action_dim_per_agent), device
        )
        actions_R = self.model.sample_noise(
            (B, self.config.chunk_size, self.config.action_dim_per_agent), device
        )

        # Euler integration
        dt = 1.0 / self.config.num_steps
        for step in range(self.config.num_steps):
            t = torch.full((B,), step * dt, device=device)

            # Get velocity predictions
            v_L, v_R = self.model._predict_velocity(
                images, img_masks, lang_tokens, lang_masks,
                state_L, state_R, actions_L, actions_R, t
            )

            # Euler step
            actions_L = actions_L + dt * v_L
            actions_R = actions_R + dt * v_R

        return actions_L, actions_R
