"""检查信息可见性、概率比、优势递推和实际参数更新。"""

import pytest
import torch

from .model import Policy, gae, ppo_loss


@pytest.mark.parametrize("algo", ["cppo", "mappo", "ippo"])
def test_information_and_parameter_sharing(algo):
    torch.manual_seed(3)
    policy = Policy(algo)
    obs = torch.randn(6, 4, 16)
    altered = obs.clone()
    altered[:, 1] += 1
    # 只改变第二名队员的观测，看第一名的动作和价值能否受到影响。
    a, b = policy.mean(obs), policy.mean(altered)
    v, w = policy.value(obs), policy.value(altered)
    assert torch.equal(a[:, 0], b[:, 0]) == (algo != "cppo")
    assert torch.equal(v[:, 0], w[:, 0]) == (algo == "ippo")
    if algo != "cppo":
        torch.testing.assert_close(policy.mean(obs.flip(1)), a.flip(1))
    if algo == "ippo":
        torch.testing.assert_close(policy.value(obs.flip(1)), v.flip(1))


@pytest.mark.parametrize("algo", ["cppo", "mappo", "ippo"])
def test_probability_ratio_and_gradients(algo):
    torch.manual_seed(4)
    policy = Policy(algo)
    obs = torch.randn(18, 4, 16)
    with torch.no_grad():
        raw, lp, value = policy.sample(obs)
        assert lp.shape == (18, 1 if algo == "cppo" else 4)
        assert value.shape == (18, 4 if algo == "ippo" else 1)
        assert raw.tanh().abs().max() <= 1
        mean = policy.mean(obs)
        std = policy.log_std.exp()
        old = torch.distributions.Normal(mean, std).log_prob(raw)
        new = torch.distributions.Normal(mean + 0.1, std).log_prob(raw)
        expected = (new - old).sum(-1)
        if algo == "cppo":
            expected = expected.sum(-1, keepdim=True)
        torch.testing.assert_close(policy.log_prob(mean + 0.1, raw) - lp, expected)
    loss, stats = ppo_loss(policy, obs, raw, lp, torch.randn_like(value), value + 1, 0.2)
    assert stats[2] == 0 and stats[3] == 0
    loss.backward()
    for p in policy.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_gae_terminal_and_timeout():
    # 第二步分别终止、截断。截断仍引导末状态价值，两列都不应包含下一回合的 100 分。
    rewards = torch.tensor([[1., 1.], [2., 2.], [100., 100.]])
    values = torch.zeros(3, 2, 1)
    next_values = values.clone()
    next_values[1] = 8
    term = torch.tensor([[False, False], [True, False], [False, False]])
    done = term.clone()
    done[1, 1] = True
    adv, targets = gae(rewards, values, next_values, term, done, gamma=0.5, lam=1.0)
    expected = torch.tensor([[2., 4.], [2., 6.], [100., 100.]])
    torch.testing.assert_close(adv[..., 0], expected)
    torch.testing.assert_close(targets, adv)
