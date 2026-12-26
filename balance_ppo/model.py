"""三种 PPO 共用更新公式，区别在于动作概率的粒度和两张网络可见的信息。"""

import math

import torch
from torch import nn


def mlp(inputs, hidden, outputs, gain):
    layers = nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, outputs),
    )
    for layer in layers[::2]:
        nn.init.orthogonal_(layer.weight, gain=gain if layer is layers[-1] else math.sqrt(2))
        nn.init.zeros_(layer.bias)
    return layers


class Policy(nn.Module):
    def __init__(self, algo, n_agents=4, hidden=64):
        super().__init__()
        if algo not in ("cppo", "mappo", "ippo"):
            raise ValueError(algo)
        self.algo = algo
        self.n_agents = n_agents
        self.joint = algo == "cppo"
        self.central_value = algo != "ippo"
        self.actor = mlp(16*n_agents if self.joint else 16, hidden, 2*n_agents if self.joint else 2, 0.01)
        self.critic = mlp(16*n_agents if self.central_value else 16, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((n_agents if self.joint else 1, 2), -0.2))
        # 保留原始 16 维观测，只调整速度、角度的量级。分散策略不借用其他队员的数据。
        self.register_buffer("scale", torch.tensor(
            [1, 1, 5, 5, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 3, 1/math.pi]
        ))

    def mean(self, obs):
        x = obs * self.scale
        # CPPO 一次产生整队的联合动作。另两种方法用同一网络独立处理每个智能体的观测。
        if self.joint:
            return self.actor(x.flatten(-2)).unflatten(-1, (self.n_agents, 2))
        return self.actor(x)

    def value(self, obs):
        x = obs * self.scale
        # 团队奖励相同，集中式 Critic 估计一个共享价值。IPPO 逐个估计局部价值。
        if self.central_value:
            return self.critic(x.flatten(-2))
        return self.critic(x).squeeze(-1)

    def act_deterministic(self, obs):
        return self.mean(obs).tanh()

    def log_prob(self, mean, raw):
        # 保存 tanh 前的样本。计算新旧策略比值时，同一动作的雅可比修正和常数项相消。
        z = (raw - mean) * (-self.log_std).exp()
        lp = (-0.5*z.square() - self.log_std).sum(-1)
        # 联合策略用整队动作的概率比，分散策略对每位智能体分别裁剪。
        return lp.sum(-1, keepdim=True) if self.joint else lp

    def sample(self, obs):
        mean = self.mean(obs)
        raw = mean + torch.randn_like(mean) * self.log_std.exp()
        return raw, self.log_prob(mean, raw), self.value(obs)


def gae(rewards, values, next_values, terminated, done, gamma, lam):
    # 真正终止时没有未来价值。时间截断保留末观测的价值，但两者都不能把下一局的优势传回来。
    delta = rewards.unsqueeze(-1) + gamma * (~terminated).unsqueeze(-1) * next_values - values
    keep = (gamma * lam) * (~done).unsqueeze(-1)
    adv = torch.empty_like(values)
    carry = torch.zeros_like(values[0])
    for t in reversed(range(len(values))):
        carry = delta[t] + keep[t] * carry
        adv[t] = carry
    return adv, values + adv


def ppo_loss(model, obs, raw, old_lp, adv, targets, clip):
    log_ratio = model.log_prob(model.mean(obs), raw) - old_lp
    ratio = log_ratio.exp()
    # MAPPO 的团队优势广播给各智能体，每个动作仍使用自己的概率比。
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    policy_loss = -objective.mean()
    value_loss = (model.value(obs) - targets).square().mean()
    with torch.no_grad():
        diagnostics = torch.stack((policy_loss, value_loss, (ratio - 1 - log_ratio).mean(),
                                   ((ratio - 1).abs() > clip).float().mean()))
    return policy_loss + 0.5 * value_loss, diagnostics
