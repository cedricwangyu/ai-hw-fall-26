"""Generate small, untrained MuJoCo group rollouts and inspectable visual assets."""

import argparse
import csv
import html
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

import gymnasium
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.mujoco_rollouts import ENVIRONMENTS, Rollout, collect_group
from src.policy_gradient import advantages

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#147D73", "#B54538", "#355C7D", "#8D6399")
SLUGS = {"InvertedPendulum-v5": "inverted_pendulum", "Reacher-v5": "reacher"}


def font(size: int) -> Any:
    """Use Matplotlib's bundled font so rendered labels do not depend on the OS."""
    from matplotlib.font_manager import findfont

    return ImageFont.truetype(findfont("DejaVu Sans"), size=size)


def compose_frame(
    environment: str, trajectories: List[Rollout], timestamp: float,
    frame_stride: int, playback_speed: float,
) -> Image.Image:
    """Synchronize four trajectories; explicitly label frozen terminal frames."""
    canvas = Image.new("RGB", (800, 910), "#F5F7F7")
    drawing = ImageDraw.Draw(canvas)
    drawing.text((16, 10), environment, font=font(23), fill="#223038")
    drawing.text((16, 43), f"Same initial state | fixed policy | simulation t={timestamp:.2f}s | {playback_speed:g}x speed", font=font(15), fill="#223038")
    returns = np.array([trajectory.rewards.sum() for trajectory in trajectories])
    weights = advantages(returns, "standardized")
    for index, trajectory in enumerate(trajectories):
        left, top = (index % 2)*400, 78+(index // 2)*416
        render_steps = np.array(list(range(0, len(trajectory.rewards), frame_stride))+[len(trajectory.rewards)])
        simulation_step = int(np.searchsorted(trajectory.times, timestamp+1e-10, side="right")-1)
        simulation_step = int(np.clip(simulation_step, 0, len(trajectory.rewards)))
        frame_index = int(np.searchsorted(render_steps, simulation_step, side="right")-1)
        canvas.paste(Image.fromarray(trajectory.frames[frame_index]), (left, top+30))
        drawing.rectangle((left, top, left+399, top+29), fill=COLORS[index])
        drawing.text((left+12, top+5), f"Trajectory {index+1}", font=font(16), fill="white")
        finished = timestamp >= trajectory.times[-1]-1e-10
        state = ("TERMINATED" if trajectory.terminated else "TIME LIMIT") if finished else "RUNNING"
        drawing.text((left+12, top+338), f"{state} | steps {simulation_step}/{len(trajectory.rewards)}", font=font(15), fill="#223038")
        drawing.text((left+12, top+362), f"Cumulative reward: {trajectory.rewards[:simulation_step].sum():.2f}", font=font(15), fill="#223038")
        drawing.text((left+12, top+386), f"Final return {returns[index]:.2f} | final std. A {weights[index]:+.2f}", font=font(15), fill="#223038")
    return canvas


def save_media(environment: str, trajectories: List[Rollout], timestep: float, stride: int, output: Path) -> Dict[str, Any]:
    """Encode side-by-side MuJoCo renders using bundled FFmpeg and Pillow."""
    speed = 0.5 if environment == "Reacher-v5" else 1.0
    duration = max(trajectory.times[-1] for trajectory in trajectories)
    timeline = np.unique(np.append(np.arange(0, duration, timestep*stride), duration))
    frames = [compose_frame(environment, trajectories, float(timestamp), stride, speed) for timestamp in timeline]
    frame_duration = timestep*stride/speed
    frames[0].save(output / "rollouts.gif", save_all=True, append_images=frames[1:],
                   duration=round(1000*frame_duration), loop=0, optimize=False)
    with imageio.get_writer(output / "rollouts.mp4", fps=1/frame_duration, codec="libx264", macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    frames[-1].save(output / "final_group.png")
    middle = len(trajectories[0].frames)//2
    Image.fromarray(trajectories[0].frames[middle]).save(output / "simulation_still.png")
    return {"encoded_frames": len(frames), "simulation_seconds": float(duration),
            "playback_speed": speed, "nominal_fps": 1/frame_duration,
            "final_frames_held_after_episode_end": True}


def plot_diagnostics(environment: str, trajectories: List[Rollout], output: Path) -> None:
    """Plot actual state, action, return, and standardized group weights."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for index, trajectory in enumerate(trajectories):
        label = f"Trajectory {index+1}"
        color = COLORS[index]
        state = trajectory.observations[:, 1] if environment == "InvertedPendulum-v5" else np.linalg.norm(trajectory.observations[:, 8:10], axis=1)
        axes[0, 0].plot(trajectory.times, state, color=color, label=label)
        axes[0, 1].plot(trajectory.times, np.r_[0, np.cumsum(trajectory.rewards)], color=color)
        for dimension in range(trajectory.actions.shape[1]):
            axes[1, 0].plot(trajectory.times[1:], trajectory.actions[:, dimension], color=color,
                            linestyle="-" if dimension == 0 else "--", alpha=0.8)
    if environment == "InvertedPendulum-v5":
        for threshold in (-0.2, 0.2):
            axes[0, 0].axhline(threshold, color="#555555", linestyle=":", linewidth=1)
    axes[0, 0].set(title="Pole angle" if environment == "InvertedPendulum-v5" else "Fingertip distance to target",
                   ylabel="Angle (rad)" if environment == "InvertedPendulum-v5" else "Distance (m)")
    axes[0, 0].legend(fontsize=8, loc="best")
    axes[0, 1].set(title="Accumulated native reward", ylabel="Undiscounted reward")
    axes[1, 0].set(title="Control action" if environment == "InvertedPendulum-v5" else "Joint torques (solid: 1, dashed: 2)", ylabel="Action")
    returns = np.array([trajectory.rewards.sum() for trajectory in trajectories])
    axes[1, 1].bar(np.arange(1, 5), advantages(returns, "standardized"), color=COLORS)
    axes[1, 1].axhline(0, color="#555555", linewidth=0.7)
    axes[1, 1].set(title="Group-standardized outcome weights", xlabel="Trajectory", ylabel="Advantage (ddof=0)", xticks=[1, 2, 3, 4])
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Simulation time (s)")
    figure.savefig(output / "diagnostics.png", dpi=180)
    figure.savefig(output / "diagnostics.pdf")
    plt.close(figure)


def write_dashboard(output: Path, reports: Dict[str, Any]) -> None:
    """Write a local GIF viewer that does not require file-protocol video support."""
    sections = []
    for environment, report in reports.items():
        slug = SLUGS[environment]
        rows = "".join(f"<tr><td>{item['trajectory']}</td><td>{item['steps']}</td><td>{item['return']:.3f}</td><td>{item['centered']:+.3f}</td><td>{item['loo']:+.3f}</td><td>{item['standardized']:+.3f}</td></tr>" for item in report["trajectories"])
        sections.append(f"""<section><h2>{html.escape(environment)}</h2>
<img class="rollouts" src="{slug}/rollouts.gif" alt="Four independently sampled MuJoCo trajectories for {environment}">
<p>Fixed stochastic feedback policy. Playback: {report['media']['playback_speed']:g}x simulation speed. No training.</p>
<p><a href="{slug}/rollouts.gif">GIF animation</a> &middot; <a href="{slug}/rollouts.mp4">MP4 video</a> &middot; <a href="{slug}/metrics.csv">Trajectory metrics</a></p>
<div class="table"><table><thead><tr><th>Trajectory</th><th>Steps</th><th>Return</th><th>Centered</th><th>LOO</th><th>Standardized</th></tr></thead><tbody>{rows}</tbody></table></div>
<img src="{slug}/diagnostics.png" alt="State, reward, action, and group advantage plots for {environment}"></section>""")
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MuJoCo Group Rollouts</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;color:#223038;background:#f5f7f7;font:16px Georgia,serif;line-height:1.55}header,section{max-width:1080px;margin:auto;padding:28px 20px}header{border-bottom:2px solid #147d73}h1{font-size:30px;margin:0}h2{font-size:24px}section{border-bottom:1px solid #ccd5d3}a{color:#126d64}img{display:block;width:100%;height:auto;margin-top:24px}.rollouts{max-width:800px;aspect-ratio:800/910}table{width:100%;border-collapse:collapse;font:14px monospace}th,td{text-align:right;padding:8px;border-bottom:1px solid #ccd5d3}th:first-child,td:first-child{text-align:left}.table{overflow-x:auto}p{max-width:850px}
</style><header><h1>MuJoCo Group Rollouts</h1><p>InvertedPendulum and Reacher. Four independently sampled trajectories per environment, each from an identical seeded simulator state. Fixed policies, native rewards, no RL training or performance comparison.</p></header>""" + "".join(sections) + "</html>\n"
    (output / "index.html").write_text(page, encoding="ascii")


def overview(output: Path, reports: Dict[str, Any]) -> None:
    """Make a compact physics figure suitable for the ten-minute presentation."""
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 5), gridspec_kw={"height_ratios": [2.4, 1]}, constrained_layout=True)
    for column, environment in enumerate(ENVIRONMENTS):
        slug = SLUGS[environment]
        axes[0, column].imshow(Image.open(output / slug / "simulation_still.png"))
        axes[0, column].set_title(environment, fontsize=12)
        axes[0, column].axis("off")
        records = reports[environment]["trajectories"]
        bars = axes[1, column].bar(np.arange(1, 5), [item["standardized"] for item in records], color=COLORS)
        for bar, item in zip(bars, records):
            axes[1, column].annotate(f"R={item['return']:.1f}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                                    ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)
        axes[1, column].set(xticks=[1, 2, 3, 4], xlabel="Trajectory", ylabel="Std. advantage", ylim=(-2.1, 2.1))
        axes[1, column].spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "physics_overview.png", dpi=200)
    figure.savefig(output / "physics_overview.pdf")
    plt.close(figure)


def run(output: Path, seed: int, horizon: int) -> None:
    """Collect only eight short trajectories, encode media, and record provenance."""
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    reports: Dict[str, Any] = {}
    for environment in ENVIRONMENTS:
        environment_started = perf_counter()
        directory = output / SLUGS[environment]
        directory.mkdir(exist_ok=True)
        stride = 2 if environment == "InvertedPendulum-v5" else 1
        trajectories, timestep = collect_group(environment, horizon=horizon, seed=seed, render=True, frame_stride=stride)
        returns = np.array([trajectory.rewards.sum() for trajectory in trajectories])
        scores = np.stack([trajectory.trajectory_score for trajectory in trajectories])
        weights = {method: advantages(returns, method) for method in ("centered", "loo", "standardized")}
        records = []
        for index, trajectory in enumerate(trajectories):
            np.testing.assert_array_equal(trajectory.initial_state, trajectories[0].initial_state)
            record = {"trajectory": index+1, "steps": len(trajectory.rewards), "return": float(returns[index]),
                      "terminated": trajectory.terminated, "truncated": trajectory.truncated,
                      **{method: float(values[index]) for method, values in weights.items()}}
            records.append(record)
            np.savez_compressed(directory / f"trajectory_{index+1}.npz", observations=trajectory.observations,
                                actions=trajectory.actions, rewards=trajectory.rewards, times=trajectory.times,
                                initial_state=trajectory.initial_state, positions=trajectory.positions,
                                trajectory_score=trajectory.trajectory_score)
        with (directory / "metrics.csv").open("w", encoding="ascii", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        centered = np.mean(weights["centered"][:, None]*scores, axis=0)
        loo = np.mean(weights["loo"][:, None]*scores, axis=0)
        np.testing.assert_allclose(centered, 0.75*loo, rtol=1e-12, atol=1e-10)
        media = save_media(environment, trajectories, timestep, stride, directory)
        plot_diagnostics(environment, trajectories, directory)
        reports[environment] = {"seed": seed, "group_size": 4, "dt": timestep,
                                "noise_std": 0.32 if environment == ENVIRONMENTS[0] else 0.12,
                                "identical_full_initial_state": True, "trajectories": records,
                                "centered_gradient": centered.tolist(), "loo_gradient": loo.tolist(),
                                "centered_loo_identity_max_error": float(np.max(np.abs(centered-0.75*loo))),
                                "media": media, "wall_seconds": perf_counter()-environment_started}
        print(environment, "returns", returns.tolist(), "wall_seconds", reports[environment]["wall_seconds"])
    write_dashboard(output, reports)
    overview(output, reports)
    metadata = {"purpose": "Fixed-policy visualization only; no training, benchmark, or exact-gradient claim.",
                "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
                "seed": seed, "requested_pendulum_horizon": horizon, "environments": reports,
                "total_wall_seconds": perf_counter()-started}
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="ascii")
    print("Total wall seconds:", metadata["total_wall_seconds"])


def main() -> None:
    """Parse the optional visualization configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--horizon", type=int, default=160)
    parser.add_argument("--output", type=Path, default=ROOT / "results/mujoco")
    args = parser.parse_args()
    run(args.output, args.seed, args.horizon)


if __name__ == "__main__":
    main()