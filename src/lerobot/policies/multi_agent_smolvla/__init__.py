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

"""Multi-Agent SmolVLA Policy for coordinated dual-robot control.

This policy extends SmolVLA with cross-agent communication for multi-robot coordination tasks.
It uses bidirectional cross-attention at two levels:
1. Latent-level: Share semantic intent between agents
2. Action-level: Coordinate trajectories between agents
"""

from lerobot.policies.multi_agent_smolvla.configuration_multi_agent_smolvla import (
    MultiAgentSmolVLAConfig,
)
from lerobot.policies.multi_agent_smolvla.modeling_multi_agent_smolvla import (
    MultiAgentSmolVLAPolicy,
)

__all__ = [
    "MultiAgentSmolVLAConfig",
    "MultiAgentSmolVLAPolicy",
]
