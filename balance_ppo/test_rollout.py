"""用原版 VMAS 检查 Balance 采样器的状态转移、终止信号和自动重置。"""

import pytest
import torch
import vmas

from .rollout import BalanceBatch


def _reference(device, horizon):
    env = vmas.make_env(
        "balance", num_envs=8, device=device, n_agents=4, seed=0,
        continuous_actions=True, max_steps=horizon, terminated_truncated=True,
    )
    batch = BalanceBatch(8, device, n_agents=4, horizon=horizon, seed=0)
    initial = torch.stack(env.reset(seed=0), dim=1)
    assert batch.obs.shape == (8, 4, 16)
    torch.testing.assert_close(batch.obs, initial)
    return env, batch


def _compare_step(env, batch, actions):
    expected, rewards, term, trunc, _ = env.step(list(actions.unbind(1)))
    obs, reward, terminated, done, fallen, final = batch.step(actions)
    assert reward.shape == terminated.shape == done.shape == fallen.shape == (8,)
    torch.testing.assert_close(terminated, term)
    torch.testing.assert_close(done, term | trunc)
    torch.testing.assert_close(fallen, env.scenario.on_the_ground)
    torch.testing.assert_close(final, torch.stack(expected, 1), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(reward, rewards[0], atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(batch.obs, obs)
    torch.testing.assert_close(obs[~done], final[~done])
    return done, fallen, final


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
    )),
])
def test_actions_truncation_and_replay(device):
    # 改变每一步的动作，能同时检查图重放时动作和物理状态是否都在更新。
    env, batch = _reference(device, horizon=6)
    actions = torch.linspace(-1, 1, 8 * 4 * 2, device=device).reshape(8, 4, 2)
    for step in range(6):
        done, fallen, final = _compare_step(env, batch, actions.roll(step, dims=1))
        assert not fallen.any()
        assert (done == (step == 5)).all()
    assert not env.scenario.done().any()
    assert not torch.equal(batch.obs, final)
    torch.testing.assert_close(batch.obs[..., 2:4], torch.zeros_like(actions))

    # 第二次截断应使用新的随机布局，排除捕获时把随机数固化的情况。
    first_reset = batch.obs.clone()
    for step in range(6):
        _, _, term, done, _, _ = batch.step(actions)
        assert not term.any()
        assert (done == (step == 5)).all()
    assert not torch.equal(first_reset, batch.obs)


def test_fall_resets_only_completed_rows():
    env, batch = _reference("cpu", horizon=200)
    # 前四局让智能体向两侧散开，后四局持续托举，直到出现部分环境触地。
    actions = torch.zeros(8, 4, 2)
    actions[:4, :, 0] = torch.tensor([-1, -1, 1, 1])
    actions[4:, :, 1] = 1
    for _ in range(100):
        done, fallen, final = _compare_step(env, batch, actions)
        if done.any():
            assert not done.all()
            torch.testing.assert_close(done, fallen)
            assert not torch.equal(batch.obs[done], final[done])
            assert (batch.obs[done, :, 1] == -1).all()
            assert (batch.obs[done, :, 2:4] == 0).all()
            return
    pytest.fail("未观察到预期的触地终止")
