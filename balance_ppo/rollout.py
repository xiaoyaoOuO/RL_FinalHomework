"""Balance 专用的批量采样器。物理、观测、奖励和随机初始布局均调用原版 VMAS。"""

import torch
import vmas
from torch.fx.experimental.proxy_tensor import make_fx


def _static_pairs(world):
    # 原版先对整批取 any，再用 Python 分支跳过远离的实体对。CUDA Graph 要求拓扑固定，
    # 因此保留每种可能碰撞的形状对，把同一粗筛条件移到累加力和力矩之前。
    masks = {}
    accumulate = world.update_env_forces

    def collides(a, b):
        if not a.collides(b) or not b.collides(a):
            return False
        if not (a.movable or a.rotatable or b.movable or b.rotatable):
            return False
        distance = torch.linalg.vector_norm(a.state.pos - b.state.pos, dim=-1)
        limit = a.shape.circumscribed_radius() + b.shape.circumscribed_radius()
        masks[a, b] = masks[b, a] = (distance <= limit).any()
        return True

    def update(a, fa, ta, b, fb, tb):
        active = masks[a, b]
        accumulate(a, fa * active, ta * active, b, fb * active, tb * active)

    world.collides = collides
    world.update_env_forces = update


class BalanceBatch:
    """状态按行保存，结束的行立即重置，同时保留重置前的观测用于时间截断。"""

    def __init__(self, size, device, n_agents=4, horizon=200, seed=0):
        self.env = vmas.make_env(
            "balance", num_envs=size, n_agents=n_agents, device=device,
            continuous_actions=True, max_steps=horizon, seed=seed, terminated_truncated=True,
        )
        self.horizon = horizon
        self.steps = torch.zeros(size, device=device, dtype=torch.long)
        self.obs = torch.stack(self.env.reset(seed=seed), 1)
        self.actions = torch.zeros(size, n_agents, 2, device=device)
        self.state = [x.clone() for x in self._state()]
        if self.obs.is_cuda:
            self._capture()

    def _state(self):
        s = self.env.scenario
        state = [s.package.goal.state.pos, s.global_shaping, s.line.state.rot, s.line.state.ang_vel]
        for entity in [s.package, s.line, *self.env.agents]:
            state.extend((entity.state.pos, entity.state.vel))
        return state

    def _step(self, actions, steps, *state):
        s = self.env.scenario
        s.package.goal.state.pos, s.global_shaping, s.line.state.rot, s.line.state.ang_vel = state[:4]
        for i, entity in enumerate([s.package, s.line, *self.env.agents]):
            entity.state.pos, entity.state.vel = state[4+2*i:6+2*i]
        # Balance 的智能体采用无噪声全向动力学，策略已将连续动作限制在 [-1, 1]。
        for i, agent in enumerate(self.env.agents):
            agent.action.u = actions[:, i] * agent.action.u_multiplier_tensor
            s.env_process_action(agent)
        s.world.step()
        reward = s.reward(self.env.agents[0])
        terminated = s.done()
        fallen = s.on_the_ground
        steps = steps + 1
        done = terminated | (steps >= self.horizon)
        final_obs = torch.stack([s.observation(a) for a in self.env.agents], 1)
        next_state = self._state()
        # 为全部行产生候选初态，只在已经结束的行替换。避免逐个调用 reset_at 的同步开销。
        s.env_reset_world_at(None)
        new_state = [torch.where(done.view(-1, *([1] * (x.ndim - 1))), y, x)
                     for x, y in zip(next_state, self._state())]
        reset_obs = torch.stack([s.observation(a) for a in self.env.agents], 1)
        obs = torch.where(done[:, None, None], reset_obs, final_obs)
        return obs, reward, terminated, done, fallen, final_obs, steps.masked_fill(done, 0), *new_state

    def _capture(self):
        _static_pairs(self.env.world)
        # 先将 VMAS 固定参数（如重力、实心地板）产生的常量绑定到设备。
        # 输入包括所有可变物理状态，输出写回同一组缓冲区，以便安全重放。
        inputs = (self.actions, self.steps, *self.state)
        step = make_fx(self._step, _error_on_data_dependent_ops=False)(*inputs)
        step.graph.eliminate_dead_code()
        step.recompile()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            out = step(*inputs)
            self.outputs = out[:6]
            for dest, src in zip(inputs[1:], out[6:]):
                dest.copy_(src)
        self._compiled_step = step

    def _replay(self, actions):
        self.actions.copy_(actions)
        self.graph.replay()
        return self.outputs

    def step(self, actions):
        if self.obs.is_cuda:
            values = self._replay(actions)
        else:
            out = self._step(actions, self.steps, *self.state)
            values, self.steps, self.state = out[:6], out[6], out[7:]
        self.obs = values[0]
        return values
