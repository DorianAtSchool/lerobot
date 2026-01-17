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

    Architecture:
        - Shared VLM backbone (processes all images + language once)
        - Dual action experts with per-agent state projections
        - Level 1: Latent cross-attention (share semantic intent)
        - Level 2: Action cross-attention (coordinate trajectories)

    Usage:
        Train with: lerobot-train --policy.type=multi_agent_smolvla
    """

    # ===== Multi-Agent Configuration =====
    num_agents: int = 2
    agent_ids: list[str] = field(default_factory=lambda: ["L", "R"])

    # Per-agent action/state dimensions (before padding to max_action_dim/max_state_dim)
    action_dim_per_agent: int = 7   # 6D pose delta + gripper
    state_dim_per_agent: int = 14   # 9 joints + 2 gripper + 3 eef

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
    # Whether experts share weights (False = independent experts)
    share_expert_weights: bool = False

    # Whether to use synchronized timesteps in flow matching
    sync_denoising_timesteps: bool = True

    # Loss weighting per agent (for asymmetric coordination tasks)
    agent_loss_weights: dict[str, float] = field(
        default_factory=lambda: {"L": 1.0, "R": 1.0}
    )

    def __post_init__(self):
        super().__post_init__()

        # Update max dimensions to accommodate both agents
        # The dataset will have combined state/action, so max dims should be 2x
        self.max_action_dim = max(
            self.max_action_dim,
            self.action_dim_per_agent * self.num_agents
        )
        self.max_state_dim = max(
            self.max_state_dim,
            self.state_dim_per_agent * self.num_agents
        )

        # Validate configuration
        if len(self.agent_ids) != self.num_agents:
            raise ValueError(
                f"len(agent_ids)={len(self.agent_ids)} != num_agents={self.num_agents}"
            )

        if len(self.agent_loss_weights) != self.num_agents:
            # Use default weights if not specified
            self.agent_loss_weights = {
                agent_id: 1.0 for agent_id in self.agent_ids
            }
