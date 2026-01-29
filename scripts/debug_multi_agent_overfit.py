#!/usr/bin/env python
"""Quick overfit test for multi-agent SmolVLA on a few episodes."""

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.multi_agent_smolvla.configuration_multi_agent_smolvla import MultiAgentSmolVLAConfig

# Settings
NUM_EPISODES =16
NUM_STEPS = 2000
BATCH_SIZE = 8
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_REPO_ID = "DorianAtSchool/dual-franka-combined"
VIDEO_BACKEND = "torchcodec"
OVERFIT_SINGLE_BATCH = True


def main():
    print("=" * 60)
    print("Multi-Agent SmolVLA Overfit Test")
    print("=" * 60)

    # Create model config with cross-attention disabled first (baseline)
    print("\nCreating model (cross-attention ENABLED for baseline)...")
    config = MultiAgentSmolVLAConfig(
        enable_latent_cross_attn=True,
        enable_action_cross_attn=True,
        train_expert_only=False,  # Faster training
        device=DEVICE,
    )

    # Load dataset and filter to first N episodes
    print(f"\nLoading dataset (first {NUM_EPISODES} episodes)...")
    ds_meta = LeRobotDatasetMetadata(DATASET_REPO_ID)
    delta_timestamps = resolve_delta_timestamps(config, ds_meta)
    dataset = LeRobotDataset(
        repo_id=DATASET_REPO_ID,
        delta_timestamps=delta_timestamps,
        video_backend=VIDEO_BACKEND,
    )
    if not hasattr(dataset.meta, "stats"):
        raise RuntimeError("Dataset stats missing; cannot normalize inputs.")

    # Get indices for first N episodes
    indices = [i for i in range(len(dataset)) if dataset.hf_dataset[i]['episode_index'] < NUM_EPISODES]
    print(f"  Subset size: {len(indices)} frames")

    # Create a simple subset
    from torch.utils.data import Subset, DataLoader
    subset = Subset(dataset, indices)
    dataloader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    policy = make_policy(cfg=config, ds_meta=dataset.meta)
    policy = policy.to(DEVICE)
    policy.train()

    # Count parameters
    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy.config, dataset_stats=dataset.meta.stats
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=LR
    )

    print(f"\nTraining for {NUM_STEPS} steps...")
    print("-" * 60)

    step = 0
    losses = []
    fixed_batch = None

    if OVERFIT_SINGLE_BATCH:
        print("\nOverfitting a single batch...")
        fixed_batch = preprocessor(next(iter(dataloader)))
        while step < NUM_STEPS:
            optimizer.zero_grad()
            loss, info = policy.forward(fixed_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())

            if step % 50 == 0:
                avg_loss = sum(losses[-50:]) / len(losses[-50:])
                loss_L = info.get("loss_L", 0)
                loss_R = info.get("loss_R", 0)
                print(f"Step {step:4d}: loss={avg_loss:.4f} (L={loss_L:.4f}, R={loss_R:.4f})")

            step += 1
    else:
        while step < NUM_STEPS:
            for batch in dataloader:
                if step >= NUM_STEPS:
                    break

                batch = preprocessor(batch)

                # Forward pass
                optimizer.zero_grad()
                loss, info = policy.forward(batch)

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

                losses.append(loss.item())

                if step % 50 == 0:
                    avg_loss = sum(losses[-50:]) / len(losses[-50:])
                    loss_L = info.get("loss_L", 0)
                    loss_R = info.get("loss_R", 0)
                    print(f"Step {step:4d}: loss={avg_loss:.4f} (L={loss_L:.4f}, R={loss_R:.4f})")

                step += 1

    if fixed_batch is not None:
        policy.eval()
        with torch.no_grad():
            eval_loss, eval_info = policy.forward(fixed_batch)
        eval_loss_L = eval_info.get("loss_L", 0.0)
        eval_loss_R = eval_info.get("loss_R", 0.0)
        print("-" * 60)
        print(
            f"Overfit batch eval: loss={eval_loss.item():.4f} "
            f"(L={eval_loss_L:.4f}, R={eval_loss_R:.4f})"
        )

    print("-" * 60)
    print(f"\nFinal loss: {losses[-1]:.4f}")
    print(f"Average of last 50: {sum(losses[-50:]) / 50:.4f}")

    if losses[-1] < 0.1:
        print("\n✓ Model successfully overfit! Architecture is likely correct.")
    elif losses[-1] < 0.3:
        print("\n⚠ Model partially converged. May need more steps or tuning.")
    else:
        print("\n✗ Model failed to overfit. Architecture issue likely.")

    print("=" * 60)


if __name__ == "__main__":
    main()
