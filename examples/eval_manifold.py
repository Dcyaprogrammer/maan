"""Compare released state policies on fixed Push-T or perturbed Tool-Hang states."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from mip.agent import TrainingAgent

CHECKPOINT_REPO = "ChaoyiPan/mip-checkpoints"
CHECKPOINT_REVISION = "126fc8515dfb2da9b60c596778969bf764111d98"
TASKS = {"pusht": "pusht_state", "tool-hang": "tool_hang_ph_state_abs"}
CHECKPOINTS = {
    "pusht": {
        "regression": "pusht/pusht_ph_state_regression_chiunet_256_seed0_success91.pt",
        "flow": "pusht/pusht_ph_state_flow_chiunet_256_seed0_success99.pt",
    },
    "tool-hang": {
        "regression": "robomimic/tool_hang_ph_state/abs/regression_chiunet_s0/model_best.pt",
        "flow": "robomimic/tool_hang_ph_state/abs/flow_chiunet_s0/model_best.pt",
    },
}


def load_config(args):
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parent / "configs"), version_base=None
    ):
        config = compose(
            config_name="main",
            overrides=[f"task={TASKS[args.task]}", "network=chiunet"],
        )
    config.optimization.device = args.device
    config.optimization.sample_mode = "zero"
    # Chi-UNet uses the next power-of-two horizon in both training entry points.
    config.task.horizon = 1 << (config.task.horizon - 1).bit_length()
    config.task.num_envs = 1
    return config


def policy_predictions(args, config, obs):
    """Yield the executable portion of each predicted chunk in policy coordinates."""
    device = config.optimization.device
    start = config.task.obs_steps - 1
    stop = start + config.task.act_steps
    for method, steps in [("regression", [1]), ("flow", args.flow_steps)]:
        policy_config = deepcopy(config)
        policy_config.optimization.loss_type = method
        public_path = CHECKPOINTS[args.task][method]
        checkpoint = getattr(args, f"{method}_checkpoint") or hf_hub_download(
            CHECKPOINT_REPO, public_path, revision=CHECKPOINT_REVISION
        )
        print(f"Loading {method}: {checkpoint}", flush=True)
        agent = TrainingAgent(policy_config)
        agent.load(str(checkpoint))
        agent.eval()
        for nfe in steps:
            predictions = []
            for offset in range(0, len(obs), args.batch_size):
                batch = torch.as_tensor(
                    obs[offset : offset + args.batch_size],
                    dtype=torch.float32,
                    device=device,
                )
                initial = batch.new_zeros(
                    (len(batch), config.task.horizon, config.task.act_dim)
                )
                prediction = agent.sample(initial, {"state": batch}, num_steps=nfe)
                predictions.append(prediction[:, start:stop].cpu().numpy())
            actions = np.concatenate(predictions)
            if not np.isfinite(actions).all():
                raise ValueError(f"Non-finite predictions from {method} at NFE {nfe}")
            yield method, nfe, actions
        del agent


def plot_pusht(output, frame, scene_points, plans, actual_paths):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    points = np.clip(np.vstack([scene_points, *plans.values(), *actual_paths]), 0, 512)
    low, high = points.min(axis=0), points.max(axis=0)
    half_width = min(256, np.max(high - low) / 2 + 19)
    center = np.clip((low + high) / 2, half_width, 512 - half_width)
    xlim = (center[0] - half_width, center[0] + half_width)
    ylim = (center[1] + half_width, center[1] - half_width)
    fig, axes = plt.subplots(1, len(plans), figsize=(2.35 * len(plans), 2.65))
    for ax, ((method, nfe), plan), actual in zip(
        axes, plans.items(), actual_paths, strict=True
    ):
        color = "#b74939" if method == "regression" else "#08785c"
        ax.imshow(frame, extent=(0, 512, 512, 0))
        ax.plot(*np.vstack([actual[0], plan]).T, "--", color=color, lw=1.15, alpha=0.70)
        ax.plot(*actual.T, color="white", lw=3.8, solid_capstyle="round")
        ax.plot(*actual.T, color=color, lw=2, solid_capstyle="round")
        ax.scatter(*actual[-1], s=16, color=color, edgecolor="white", linewidth=0.65)
        ax.scatter(*plan[-1], s=20, facecolor="none", edgecolor=color, linewidth=0.75)
        ax.set_title("Regression" if method == "regression" else f"Flow · {nfe} NFE")
        ax.set(xlim=xlim, ylim=ylim)
        ax.axis("off")
    fig.legend(
        handles=[
            Line2D([0], [0], ls="--", color="#4f6263", label="Action targets"),
            Line2D([0], [0], color="#4f6263", label="Executed pusher path"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.11, top=0.88, wspace=0.035)
    for suffix in ["png", "svg"]:
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=240, transparent=True)
    plt.close(fig)


def evaluate_pusht(args, config):
    import pygame

    from mip.datasets.pusht_dataset import make_dataset
    from mip.envs.pusht.pusht_env import PushTEnv

    if args.dataset:
        with open_dict(config.task):
            del config.task.dataset_repo
            config.task.dataset_path = str(args.dataset)
    dataset = make_dataset(config.task)
    env = PushTEnv(render_size=512, render_action=False)
    scenes = []
    try:
        if args.demo_frames:
            ends = dataset.replay_buffer.episode_ends[:]
            starts = np.r_[0, ends[:-1]]
            for episode, frame in args.demo_frames:
                if (
                    episode >= len(ends)
                    or not config.task.obs_steps - 1
                    <= frame
                    < ends[episode] - starts[episode]
                ):
                    raise ValueError(
                        f"Demo frame {episode}:{frame} has no complete observation history"
                    )
                index = starts[episode] + frame
                clip = dataset.replay_buffer["state"][
                    index - config.task.obs_steps + 1 : index + 1
                ].copy()
                scenes.append(
                    (
                        f"demo_{episode}_frame_{frame}",
                        {"episode": episode, "frame": frame},
                        clip,
                    )
                )
        else:
            for seed in args.seeds:
                state, _ = env.reset(seed=seed)
                clip = np.repeat(state[None, :], config.task.obs_steps, axis=0)
                scenes.append((f"seed_{seed}", {"seed": seed}, clip))

        history = np.stack([clip for _, _, clip in scenes])
        for i, clip in enumerate(history):
            env.reset_to_state = clip[-1].copy()
            clip[-1] = env.reset(seed=0)[0]
        state_normalizer = dataset.normalizer["obs"]["state"]
        action_normalizer = dataset.normalizer["action"]
        plans = {
            (method, nfe): action_normalizer.unnormalize(prediction)
            for method, nfe, prediction in policy_predictions(
                args, config, state_normalizer.normalize(history)
            )
        }
        rows = []
        for i, (name, source, clip) in enumerate(scenes):
            paths, scene_plans = [], {}
            env.reset_to_state = clip[-1].copy()
            env.reset(seed=0)
            env.goal_color = pygame.Color("#cbe2d5")
            for shape in env.block.shapes:
                shape.color = pygame.Color("#b59c77")
            for shape in env.agent.shapes:
                shape.color = pygame.Color("#263e48")
            frame = env.render("rgb_array")
            goal = env._get_goal_pose_body(env.goal_pose)
            scene_points = np.array(
                [
                    tuple(body.local_to_world(vertex))
                    for body in (env.block, goal)
                    for shape in env.block.shapes
                    for vertex in shape.get_vertices()
                ]
            )
            for (method, nfe), batch in plans.items():
                observation, _ = env.reset(seed=0)
                np.testing.assert_allclose(observation, history[i, -1], atol=1e-5)
                actual = [observation[:2]]
                contacts, rewards = [], []
                for action in batch[i]:
                    observation, reward, done, truncated, info = env.step(action)
                    actual.append(observation[:2])
                    contacts.append(info["n_contacts"])
                    rewards.append(float(reward))
                    if done or truncated:
                        break
                paths.append(np.stack(actual))
                scene_plans[method, nfe] = batch[i]
                rows.append(
                    {
                        **source,
                        "scene": name,
                        "method": method,
                        "nfe": nfe,
                        "initial_observation": history[i, -1].tolist(),
                        "goal_pose": env.goal_pose.tolist(),
                        "action_targets": batch[i].tolist(),
                        "executed_pusher_positions": paths[-1].tolist(),
                        "contacts": contacts,
                        "final_block_pose": observation[2:].tolist(),
                        "max_reward_in_chunk": max(rewards),
                    }
                )
            plot_pusht(args.output / name, frame, scene_points, scene_plans, paths)
        (args.output / "trajectories.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
    finally:
        env.close()


def eligible_frames(episode_ends, history, chunk):
    starts = np.r_[0, episode_ends[:-1]]
    return [
        np.arange(start + history - 1, end - chunk + 1)
        for start, end in zip(starts, episode_ends, strict=True)
    ]


def tool_hang_split(path, episode_count, fallback_holdout):
    import h5py

    with h5py.File(path, "r") as file:
        if "mask/train" in file and "mask/valid" in file:
            train, valid = [
                [
                    int(demo.decode().removeprefix("demo_"))
                    for demo in file[f"mask/{split}"][:]
                ]
                for split in ("train", "valid")
            ]
            if not train or not valid or set(train) & set(valid):
                raise ValueError(
                    "The train and valid masks must be nonempty and disjoint"
                )
            return train, valid, "dataset train/valid masks"
    if fallback_holdout >= episode_count:
        raise ValueError("Hold out fewer demos than the dataset contains")
    split = episode_count - fallback_holdout
    return range(split), range(split, episode_count), "trailing-demo holdout"


def projection_error(action, neighbor_actions):
    """Distance to the uncentered span of the expert action chunks."""
    target = np.asarray(action, dtype=np.float64).ravel()
    basis = (
        np.asarray(neighbor_actions, dtype=np.float64)
        .reshape(len(neighbor_actions), -1)
        .T
    )
    coefficients, _, rank, _ = np.linalg.lstsq(basis, target, rcond=None)
    return float(np.linalg.norm(target - basis @ coefficients)), int(rank)


def tool_hang_queries(args, config, dataset, path, frames):
    import h5py

    from mip.envs.robomimic.robomimic_env import make_robomimic_env

    task = config.task
    rng = np.random.default_rng(args.seed)
    raw_obs = dataset.replay_buffer["obs"][:]
    action_normalizer = dataset.normalizer["action"]
    state_normalizer = dataset.normalizer["obs"]["state"]
    episode_ends = dataset.replay_buffer.episode_ends[:]
    episode_ids = np.searchsorted(episode_ends, frames, side="right")
    starts = np.r_[0, episode_ends[:-1]]
    env = make_robomimic_env(task, 0)().unwrapped
    histories, rows = [], []
    last_demo = None

    def restore(state, gripper, gripper_command):
        env.env.env.sim.reset()
        env.env.reset_to(state)
        gripper.current_action = gripper_command.copy()

    try:
        with h5py.File(path, "r") as file:
            for episode, index in zip(episode_ids, frames, strict=True):
                demo_id = f"demo_{episode}"
                demo = file["data"][demo_id]
                frame = int(index - starts[episode])
                if demo_id != last_demo:
                    initial = {"states": demo["states"][0]}
                    if "model_file" in demo.attrs:
                        initial["model"] = demo.attrs["model_file"]
                        initial["ep_meta"] = demo.attrs.get("ep_meta")
                    env.env.reset_to(initial)
                    last_demo = demo_id
                state = {"states": demo["states"][frame]}
                robot = env.env.env.robots[0]
                gripper = robot.gripper[robot.arms[0]]
                # MuJoCo's flattened state omits the gripper's command accumulator.
                gripper.current_action = np.zeros(gripper.dof)
                for command in demo["actions"][:frame, -1:]:
                    gripper.format_action(command)
                gripper_command = gripper.current_action.copy()

                expert_action = dataset.replay_buffer["action"][index]
                normalized_action = action_normalizer.normalize(expert_action)
                restore(state, gripper, gripper_command)
                current_obs = env.get_observation()
                clean_next, _, _, _ = env.step(demo["actions"][frame])
                clean_normalized = state_normalizer.normalize(clean_next)
                prior = raw_obs[index - task.obs_steps + 2 : index]
                for perturbation in range(args.perturbations):
                    noise = rng.normal(0, args.noise_std, normalized_action.shape)
                    action = action_normalizer.unnormalize(normalized_action + noise)
                    restore(state, gripper, gripper_command)
                    noisy_next, _, _, _ = env.step(
                        dataset.undo_transform_action(action)
                    )
                    histories.append(
                        np.vstack([prior, current_obs, noisy_next])[-task.obs_steps :]
                    )
                    rows.append(
                        {
                            "demo": demo_id,
                            "frame": frame,
                            "perturbation": perturbation,
                            "noise_l2": float(np.linalg.norm(noise)),
                            "obs_shift_l2": float(
                                np.linalg.norm(
                                    state_normalizer.normalize(noisy_next)
                                    - clean_normalized
                                )
                            ),
                        }
                    )
    finally:
        env.close()
    return state_normalizer.normalize(np.stack(histories)), rows


def evaluate_tool_hang(args, config):
    from scipy.spatial import cKDTree

    from mip.datasets.robomimic_dataset import make_dataset

    task = config.task
    path = args.dataset or hf_hub_download(
        task.dataset_repo, task.dataset_filename, repo_type="dataset"
    )
    with open_dict(task):
        del task.dataset_repo
        task.dataset_path = str(path)
    dataset = make_dataset(task)
    task.obs_dim = dataset.replay_buffer["obs"].shape[-1]
    ends = dataset.replay_buffer.episode_ends[:]
    train_demos, valid_demos, split = tool_hang_split(
        path, len(ends), args.holdout_demos
    )
    frames = eligible_frames(ends, task.obs_steps, task.act_steps)
    reference = np.concatenate([frames[episode] for episode in train_demos])
    # Perturb action at t, then evaluate predictions starting at t+1.
    candidates = np.concatenate([frames[episode][:-1] for episode in valid_demos])
    print(
        f"Using {split}: {len(reference)} reference frames and {len(candidates)} query candidates",
        flush=True,
    )
    if args.states > len(candidates) or args.neighbors > len(reference):
        raise ValueError("Requested more evaluation states or neighbors than available")
    if args.neighbors >= task.act_steps * task.act_dim:
        raise ValueError("Use fewer neighbors than the flattened action dimension")
    rng = np.random.default_rng(args.seed)
    queries = np.sort(rng.choice(candidates, args.states, replace=False))
    history, cases = tool_hang_queries(args, config, dataset, path, queries)
    if not np.isfinite(history).all() or not any(
        row["obs_shift_l2"] > 0 for row in cases
    ):
        raise ValueError(
            "Perturbation must produce finite observations and a nonzero shift"
        )

    state_normalizer = dataset.normalizer["obs"]["state"]
    action_normalizer = dataset.normalizer["action"]
    ref_obs = state_normalizer.normalize(dataset.replay_buffer["obs"][reference])
    tree = cKDTree(ref_obs)
    _, nearest = tree.query(history[:, -1], k=list(range(1, args.neighbors + 1)))
    neighbor_frames = reference[nearest]
    offsets = np.arange(task.act_steps)
    ref_actions = action_normalizer.normalize(dataset.replay_buffer["action"][:])
    neighbor_actions = ref_actions[neighbor_frames[..., None] + offsets]
    clean_history = state_normalizer.normalize(dataset.replay_buffer["obs"][:])[
        queries[:, None] + np.arange(2 - task.obs_steps, 2)
    ]
    clean_targets = ref_actions[queries[:, None] + 1 + offsets]

    rows, summaries, predictions = [], [], {}
    for method, nfe, chunks in policy_predictions(
        args, config, np.concatenate([history, clean_history])
    ):
        chunks, clean_chunks = np.split(chunks, [len(history)])
        scores = []
        for case, action, expert in zip(cases, chunks, neighbor_actions, strict=True):
            distance, rank = projection_error(action, expert)
            scores.append(distance)
            rows.append(
                {
                    **case,
                    "method": method,
                    "nfe": nfe,
                    "rank": rank,
                    "off_manifold_l2": distance,
                }
            )
        summary = {
            "method": method,
            "nfe": nfe,
            "samples": len(scores),
            "mean_off_manifold_l2": float(np.mean(scores)),
            "clean_states": len(clean_targets),
            "mean_clean_l2": float(
                np.linalg.norm(
                    (clean_chunks - clean_targets).reshape(len(clean_targets), -1),
                    axis=1,
                ).mean()
            ),
        }
        summaries.append(summary)
        predictions[f"{method}_{nfe}"] = chunks
        print(json.dumps(summary), flush=True)
    with (args.output / "samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.output / "predictions.npz",
        observations=history,
        clean_observations=clean_history,
        clean_action_targets=clean_targets,
        neighbor_frames=neighbor_frames,
        **predictions,
    )
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def demo_frame(value):
    try:
        episode, frame = (int(part) for part in value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected EPISODE:FRAME") from error
    if min(episode, frame) < 0:
        raise argparse.ArgumentTypeError("episode and frame must be nonnegative")
    return episode, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--device", default="cpu")
    common.add_argument(
        "--dataset", type=Path, help="Local Push-T Zarr or Tool-Hang HDF5"
    )
    common.add_argument("--regression-checkpoint", type=Path)
    common.add_argument("--flow-checkpoint", type=Path)
    common.add_argument("--batch-size", type=positive_int, default=32)
    common.add_argument("--flow-steps", type=positive_int, nargs="+", default=[1, 3, 9])
    subparsers = parser.add_subparsers(dest="task", required=True)
    push = subparsers.add_parser("pusht", parents=[common])
    scenes = push.add_mutually_exclusive_group()
    scenes.add_argument("--seeds", type=int, nargs="+")
    scenes.add_argument(
        "--demo-frames", type=demo_frame, nargs="+", metavar="EPISODE:FRAME"
    )
    tool = subparsers.add_parser("tool-hang", parents=[common])
    tool.add_argument("--seed", type=int, default=0)
    tool.add_argument("--states", type=positive_int, default=4)
    tool.add_argument("--perturbations", type=positive_int, default=2)
    tool.add_argument("--neighbors", type=positive_int, default=5)
    tool.add_argument(
        "--holdout-demos",
        type=positive_int,
        default=10,
        help="Fallback when the HDF5 has no train/valid masks",
    )
    tool.add_argument("--noise-std", type=float, default=0.05)
    args = parser.parse_args()
    if args.task == "tool-hang" and not (
        np.isfinite(args.noise_std) and args.noise_std > 0
    ):
        parser.error("--noise-std must be finite and positive")
    if len(set(args.flow_steps)) != len(args.flow_steps):
        parser.error("--flow-steps must be unique")
    if args.task == "pusht":
        if not (args.seeds or args.demo_frames):
            args.seeds = [0, 1, 2]
        scenes = args.seeds or args.demo_frames
        if len(set(scenes)) != len(scenes):
            parser.error("Push-T scenes must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = load_config(args)
    if args.task == "pusht":
        evaluate_pusht(args, config)
    else:
        evaluate_tool_hang(args, config)
    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata["sample_mode"] = "zero"
    metadata["checkpoints"] = {
        method: str(
            getattr(args, f"{method}_checkpoint")
            or f"{CHECKPOINT_REPO}@{CHECKPOINT_REVISION}/{path}"
        )
        for method, path in CHECKPOINTS[args.task].items()
    }
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
