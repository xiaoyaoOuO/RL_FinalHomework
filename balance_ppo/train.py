"""运行 Balance 实验。每个算法和训练种子单独写入一份学习曲线和最终策略。"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from .model import Policy, gae, ppo_loss
from .rollout import BalanceBatch


class Learner:
    def __init__(self, model, config):
        self.model, self.cfg = model, config
        self.cuda = model.log_std.is_cuda
        self.lr = torch.tensor(config.lr, device=config.device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr if self.cuda else config.lr,
            eps=1e-5, fused=self.cuda, capturable=self.cuda,
        )
        self.graph = None
        self.updates = 0

    def step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        loss, stats = ppo_loss(self.model, *batch, self.cfg.clip)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return stats

    def update(self, batch):
        self.updates += 1
        if not self.cuda or self.updates <= 4:
            return self.step(batch)
        # 预热后捕获固定形状的小批量更新。每次重放前装入本轮新抽取的数据。
        if self.graph is None:
            self.buffers = [x.clone() for x in batch]
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.stats = self.step(self.buffers)
        else:
            for dst, src in zip(self.buffers, batch):
                dst.copy_(src)
        self.graph.replay()
        return self.stats

    def fit(self, batch, progress):
        lr = self.cfg.lr * (1 - 0.9 * progress)
        if self.cuda:
            self.lr.fill_(lr)
        else:
            self.optimizer.param_groups[0]["lr"] = lr
        stats = torch.zeros(4, device=self.cfg.device)
        for _ in range(self.cfg.epochs):
            order = torch.randperm(len(batch[0]), device=self.cfg.device)
            for idx in order.split(self.cfg.minibatch):
                stats += self.update([x.index_select(0, idx) for x in batch])
        return stats / (self.cfg.epochs * len(batch[0]) // self.cfg.minibatch)


class Collector:
    def __init__(self, cfg, algo, seed):
        self.cfg = cfg
        self.env = BalanceBatch(cfg.envs, cfg.device, cfg.n_agents, cfg.horizon, seed)
        self.returns = torch.zeros(cfg.envs, device=cfg.device)
        self.lengths = torch.zeros_like(self.returns)
        self.tensors = {}
        for name, dims in {
            "obs": (cfg.n_agents, 16), "raw": (cfg.n_agents, 2),
            "lp": (1 if algo == "cppo" else cfg.n_agents,),
            "value": (cfg.n_agents if algo == "ippo" else 1,),
            "final": (cfg.n_agents, 16), "reward": (), "term": (), "done": (),
            "fall": (), "episode_return": (), "episode_length": (),
        }.items():
            dtype = torch.bool if name in ("term", "done", "fall") else torch.float32
            self.tensors[name] = torch.empty(cfg.steps, cfg.envs, *dims, device=cfg.device, dtype=dtype)

    @torch.no_grad()
    def collect(self, model):
        c, b = self.cfg, self.tensors
        for t in range(c.steps):
            obs = self.env.obs
            b["obs"][t].copy_(obs)
            raw, lp, value = model.sample(obs)
            _, reward, term, done, fall, final = self.env.step(raw.tanh())
            self.returns.add_(reward)
            self.lengths.add_(1)
            for key, x in (("raw", raw), ("lp", lp), ("value", value), ("reward", reward),
                           ("term", term), ("done", done), ("fall", fall), ("final", final),
                           ("episode_return", self.returns), ("episode_length", self.lengths)):
                b[key][t].copy_(x)
            self.returns.masked_fill_(done, 0)
            self.lengths.masked_fill_(done, 0)

        # final 始终取重置前的观测。价值网络只在采样时计算目标，整个 PPO 更新期间保持不变。
        adv, targets = gae(b["reward"] * c.reward_scale, b["value"], model.value(b["final"]),
                           b["term"], b["done"], c.gamma, c.lam)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        batch = [x.flatten(0, 1) for x in (b["obs"], b["raw"], b["lp"], adv, targets)]

        # 统计在本轮结束的完整回合，保留跨越多个采样片段的累计回报和长度。
        done = b["done"]
        count = done.sum()
        def mean(x):
            return (x * done).sum() / count.clamp_min(1)
        metrics = torch.stack((count, mean(b["episode_return"]), mean(b["episode_length"]),
                               mean(b["term"] & ~b["fall"]), mean(b["fall"]), mean(~b["term"])))
        return batch, metrics


def run(cfg, algo, seed):
    name = f"{algo}_seed{seed}"
    path = cfg.run / (name + ".pt")
    if path.exists():
        print("已完成，跳过", name, flush=True)
        return
    start = time.monotonic()
    torch.manual_seed(seed)
    model = Policy(algo, cfg.n_agents, cfg.hidden).to(cfg.device)
    collector = Collector(cfg, algo, seed)
    learner = Learner(model, cfg)
    config = {**vars(cfg), "algo": algo, "seed": seed, "run": str(cfg.run)}
    history = cfg.run / (name + ".csv")
    print("开始", name, flush=True)
    with history.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algo", "seed", "iteration", "env_steps", "episodes", "return_mean",
                         "length_mean", "success_rate", "fall_rate", "timeout_rate",
                         "actor_loss", "critic_loss", "approx_kl", "clip_fraction", "std", "seconds"])
        for it in range(1, cfg.iterations + 1):
            batch, metrics = collector.collect(model)
            stats = learner.fit(batch, (it-1) / cfg.iterations)
            values = torch.cat((metrics, stats, model.log_std.detach().exp().mean().view(1))).tolist()
            if not all(map(math.isfinite, values)):
                raise RuntimeError(f"{name} 第 {it} 轮出现非有限值")
            if values[0] == 0:
                values[1:6] = [""] * 5
            elapsed = time.monotonic() - start
            writer.writerow([algo, seed, it, it * cfg.envs * cfg.steps, *values, round(elapsed, 3)])
            f.flush()
            if it <= 2 or it % 20 == 0 or it == cfg.iterations:
                print(f"{name} {it:3d}/{cfg.iterations}  R={str(values[1])[:7]} "
                      f"success={str(values[3])[:6]} std={values[-1]:.3f} "
                      f"KL={values[-3]:.5f} t={elapsed:.1f}s", flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"config": config, "model": model.state_dict()}, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--algos", nargs="+", choices=["cppo", "mappo", "ippo"], default=["cppo", "mappo", "ippo"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--envs", type=int, default=3000)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=7500)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--reward-scale", type=float, default=0.05)
    p.set_defaults(n_agents=4, horizon=200)
    cfg = p.parse_args()
    if cfg.envs * cfg.steps % cfg.minibatch != 0:
        p.error("每轮环境步数必须能被 minibatch 整除")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg.run.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(cfg).items() if k not in ("seeds", "algos", "run")}
    metadata = cfg.run / "config.json"
    if metadata.exists() and json.loads(metadata.read_text()) != settings:
        raise ValueError("该目录中已有不同的实验设置，请另选输出目录")
    metadata.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for seed in cfg.seeds:
        for algo in cfg.algos:
            run(cfg, algo, seed)


if __name__ == "__main__":
    main()
