"""用原生 VMAS 在同一批初始条件上评估 Balance 策略。"""

import argparse
import csv
import re
import time
from pathlib import Path

import torch

from vmas import make_env
from vmas.scenarios.balance import HeuristicPolicy


def checkpoints(run, wait_seeds):
    if not wait_seeds:
        yield from sorted(run.glob("*_seed*.pt"))
        return
    # 训练端以原子替换写入最终权重，因此 CPU 可在 GPU 训练下一组时评估上一组。
    for seed in range(wait_seeds):
        for algo in ("cppo", "mappo", "ippo"):
            path = run / f"{algo}_seed{seed}.pt"
            start = time.monotonic()
            while not path.is_file():
                if time.monotonic() - start > 1800:
                    raise TimeoutError(f"等待训练权重超时 {path}")
                time.sleep(2)
            yield path


def policies(run, n_agents, seed, wait_seeds):
    # 随机基线使用单独的生成器，不影响场景初始化或其他策略。
    generator = torch.Generator().manual_seed(seed)

    def random_action(obs):
        return torch.empty(*obs.shape[:2], 2).uniform_(-1, 1, generator=generator)

    heuristic = HeuristicPolicy(continuous_action=True)

    def heuristic_action(obs):
        action = heuristic.compute_action(obs.flatten(0, 1), u_range=1.0)
        return action.view(*obs.shape[:2], 2)

    yield "random", -1, random_action
    yield "heuristic", -1, heuristic_action

    from .model import Policy

    for path in checkpoints(run, wait_seeds):
        match = re.fullmatch(r"(cppo|mappo|ippo)_seed(\d+)\.pt", path.name)
        if not match:
            continue
        algo, train_seed = match.groups()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["n_agents"] != n_agents:
            raise ValueError(f"{path} 的智能体数量与评估环境不一致")
        policy = Policy(algo, n_agents=n_agents, hidden=config["hidden"])
        policy.load_state_dict(checkpoint["model"])
        policy.eval()
        yield algo, int(train_seed), policy.act_deterministic


@torch.inference_mode()
def rollout(env, act, initial_obs):
    """每行只统计第一次终止或截断之前的轨迹，包含最后一步的奖励。"""
    obs = initial_obs
    returns = torch.zeros(env.num_envs, dtype=torch.float64)
    lengths = torch.zeros(env.num_envs, dtype=torch.long)
    active = torch.ones(env.num_envs, dtype=torch.bool)
    fell = torch.zeros_like(active)
    reached = torch.zeros_like(active)
    package = env.scenario.package
    for _ in range(env.max_steps):
        actions = act(obs)
        new_obs, rewards, terminated, truncated, _ = env.step(actions.unbind(1))
        obs = torch.stack(new_obs, dim=1)
        # Balance 共享团队奖励，重复加总会把回报放大到智能体数量倍。
        returns[active] += rewards[0][active]
        lengths += active
        fell |= active & env.scenario.on_the_ground
        reached |= active & env.world.is_overlapping(package, package.goal)
        active &= ~(terminated | truncated)
        if not active.any():
            break

    if active.any() or not torch.isfinite(returns).all():
        raise RuntimeError("评估存在未结束的回合或非有限回报")
    # 优先级为触地、到达、超时。另存同时触地和到达的次数，避免重复计数。
    return {
        "return": returns,
        "length": lengths,
        "success": reached & ~fell,
        "fall": fell,
        "timeout": ~(reached | fell),
        "both": reached & fell,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run, episodes=1024, seed=20261226, n_agents=4, wait_seeds=0):
    torch.set_num_threads(1)
    run = Path(run)
    if not run.is_dir() or episodes <= 0:
        raise ValueError("请指定有效的训练目录和正整数评估回合数")
    env = make_env(
        "balance",
        num_envs=episodes,
        n_agents=n_agents,
        max_steps=200,
        device="cpu",
        continuous_actions=True,
        terminated_truncated=True,
    )
    reference = torch.stack(env.reset(seed=seed), dim=1)
    summaries, records = [], []
    for algo, train_seed, act in policies(run, n_agents, seed, wait_seeds):
        initial_obs = torch.stack(env.reset(seed=seed), dim=1)
        if not torch.equal(initial_obs, reference):
            raise RuntimeError("不同策略的初始观测不一致")
        data = rollout(env, act, initial_obs)
        label = {"algo": algo, "seed": train_seed, "eval_seed": seed}
        summary = dict(
            label,
            episodes=episodes,
            return_mean=data["return"].mean().item(),
            return_std=data["return"].std(unbiased=False).item(),
            success_rate=data["success"].double().mean().item(),
            fall_rate=data["fall"].double().mean().item(),
            timeout_rate=data["timeout"].double().mean().item(),
            length_mean=data["length"].double().mean().item(),
            both_count=data["both"].sum().item(),
        )
        summaries.append(summary)
        write_csv(run / "evaluation.csv", summaries)
        for idx, values in enumerate(zip(*(v.tolist() for v in data.values()))):
            records.append(dict(label, episode=idx, **dict(zip(data, values))))
        print(
            f"{algo} seed={train_seed}  平均回报 {summary['return_mean']:.3f}"
            f"  成功率 {summary['success_rate']:.2%}",
            flush=True,
        )
    if len(summaries) == 2:
        raise FileNotFoundError(f"{run} 中未找到训练好的策略文件")
    write_csv(run / "episodes.csv", records)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--wait-seeds", type=int, default=0,
                        help="边训练边评估时，按从 0 开始的种子顺序等待指定组数")
    evaluate(**vars(parser.parse_args()))
