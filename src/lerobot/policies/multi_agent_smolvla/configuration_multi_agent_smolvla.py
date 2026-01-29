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

"""Multi-Agent SmolVLA Configuration - extends SmolVLAConfig for dual-robot coordination."""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("multi_agent_smolvla")
@dataclass
class MultiAgentSmolVLAConfig(SmolVLAConfig):
    """Configuration for multi-agent SmolVLA with cross-agent attention.

    Extends SmolVLAConfig to handle dual-robot coordination tasks.
    Uses LeRobot's registration system for seamless integration.

    Architecture modes (controlled by single_vlm and single_action_head):
        - single_vlm=False, single_action_head=False (default):
            Two VLMs + two action heads + cross-attention at both levels
        - single_vlm=True, single_action_head=False:
            One VLM (all images) + two action heads + cross-attention at action level
        - single_vlm=False, single_action_head=True:
            Two VLMs + one action head (14D) + cross-attention at latent level
        - single_vlm=True, single_action_head=True:
            One VLM + one action head = standard single-model VLA (no cross-attention)

    Image routing:
        - single_vlm=True: VLM receives all images (all agent + shared)
        - single_vlm=False: Each VLM receives all agent images + shared images

    Usage:
        Train with: lerobot-train --policy.type=multi_agent_smolvla
    """

    # ===== Multi-Agent Configuration =====
    num_agents: int = 2
    agent_ids: list[str] = field(default_factory=lambda: ["L", "R"])

    # ===== Architecture Flags =====
    # single_vlm: Use one VLM for all images instead of one per agent
    #   - If True: latent cross-attention is disabled (nothing to cross-attend)
    #   - If False: each VLM sees all agent images + shared images
    single_vlm: bool = False

    # single_action_head: Use one action head (14D output) instead of one per agent
    #   - If True: action cross-attention is disabled (nothing to cross-attend)
    #   - If False: two action heads with 7D output each
    single_action_head: bool = False

    # Per-agent action/state dimensions (before padding to max_action_dim/max_state_dim)
    action_dim_per_agent: int = 7   # 6D pose delta + gripper
    state_dim_per_agent: int = 14   # 9 joints + 2 gripper + 3 eef

    # ===== Cross-Agent Attention Mode =====
    # "symmetric": both agents attend to each other's original representations simultaneously
    # "sequential": L attends to R first, then R attends to updated L
    cross_attn_mode: str = "symmetric"

    # ===== Cross-Agent Attention (Level 1: Latent) =====
    enable_latent_cross_attn: bool = True
    latent_cross_attn_layers: int = 2
    latent_cross_attn_heads: int = 8
    latent_cross_attn_dim: int = 512

    # ===== Cross-Agent Attention (Level 2: Action) =====
    enable_action_cross_attn: bool = True
    action_cross_attn_layers: int = 2
    action_cross_attn_heads: int = 8
    action_cross_attn_dim: int = 256

    # ===== Observation Keys =====
    # Shared observations (same for both agents)
    shared_image_keys: list[str] = field(
        default_factory=lambda: ["observation.images.table_cam"]
    )

    # Per-agent observations (images)
    agent_image_keys: dict[str, list[str]] = field(
        default_factory=lambda: {
            "L": ["observation.images.wrist_L"],
            "R": ["observation.images.wrist_R"],
        }
    )

    # ===== Training Options =====
    # Whether to use synchronized timesteps in flow matching
    sync_denoising_timesteps: bool = True

    # Loss weighting per agent (for asymmetric coordination tasks)
    agent_loss_weights: dict[str, float] = field(
        default_factory=lambda: {"L": 1.0, "R": 1.0}
    )

    # ===== Override parent defaults for dual-arm =====
    # Increase max dims to accommodate both agents' data
    max_state_dim: int = 32   # 14 * 2 = 28, with some padding
    max_action_dim: int = 16  # 7 * 2 = 14, with some padding

    def __post_init__(self):
        super().__post_init__()

        # Ensure max dimensions can hold both agents' data
        required_action_dim = self.action_dim_per_agent * self.num_agents
        required_state_dim = self.state_dim_per_agent * self.num_agents

        if self.max_action_dim < required_action_dim:
            self.max_action_dim = required_action_dim
        if self.max_state_dim < required_state_dim:
            self.max_state_dim = required_state_dim

        # Validate cross-attention mode
        if self.cross_attn_mode not in ("symmetric", "sequential"):
            raise ValueError(
                f"cross_attn_mode must be 'symmetric' or 'sequential', got '{self.cross_attn_mode}'"
            )

        # Note: Cross-attention flags are independent from single_vlm/single_action_head.
        # Users can enable cross-attention even with single VLM or single action head
        # (e.g., for self-attention style coordination or experimental setups).

        # Validate configuration
        if len(self.agent_ids) != self.num_agents:
            raise ValueError(
                f"len(agent_ids)={len(self.agent_ids)} != num_agents={self.num_agents}"
            )

        # Ensure agent_loss_weights has correct keys
        for agent_id in self.agent_ids:
            if agent_id not in self.agent_loss_weights:
                self.agent_loss_weights[agent_id] = 1.0

    @property
    def image_features(self) -> list[str]:
        """Return all image feature keys for this config."""
        keys = list(self.shared_image_keys)
        for agent_keys in self.agent_image_keys.values():
            keys.extend(agent_keys)
        # Remove duplicates while preserving order
        seen = set()
        result = []
        for k in keys:
            if k not in seen:
                seen.add(k)
                result.append(k)
        return result
