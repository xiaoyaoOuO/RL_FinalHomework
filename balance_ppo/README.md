# Balance 实验复现

实验对应 [VMAS 论文第 6 节和图 4(c)](https://arxiv.org/pdf/2207.03530#page=11)。每种算法用种子 0 至 9 各训练 400 轮，每轮采集 60,000 个环境步。一个环境步包含整队的动作。每个模型训练 2,400 万步，三种算法合计 7.2 亿步。

## 方法

采用[仓库的 Balance 示例设置](../vmas/examples/rllib.py)，每局 4 个智能体，连续动作，最多 200 步。包裹质量为 5，初始位置在杆上随机采样。每个智能体有 16 维观测，输出二维控制量。

| 方法 | 策略输入与输出 | 价值网络输入 | PPO 裁剪 |
| --- | --- | --- | --- |
| CPPO | 全队 64 维观测，联合输出 8 维动作 | 全队观测 | 整队联合概率比 |
| MAPPO | 各自 16 维观测，共享策略，分别输出 2 维动作 | 全队观测，估计共享团队价值 | 各智能体的概率比 |
| IPPO | 各自 16 维观测，共享策略，分别输出 2 维动作 | 各自观测，共享价值网络 | 各智能体的概率比 |

本实验用 PyTorch 实现训练循环。网络均有两层 64 单元的 Tanh 隐藏层，策略对高斯样本做 tanh 限幅。每轮从 3,000 个并行环境各取 20 步，按 7,500 个环境步划分小批量，优化 3 遍。折扣因子为 0.99，GAE 系数为 0.95，PPO 裁剪范围为 0.2，Adam 学习率从 0.0007 线性降至约 0.00007。训练价值网络时奖励乘 0.05，日志和图表均使用原始回报。以上优化参数为本次实验选取，论文采用 RLlib，未逐项公布 Balance 的超参数。

训练使用 [VMAS 原版物理与场景函数](rollout.py)，用 CUDA Graph 重放计算。每个子环境结束时单独重置。真正终止时后继价值为零，超时时用重置前的观测估计后继价值，两种情况均中断 GAE 递推。最终评估独立使用原版 CPU 环境的 `env.step`。

## 重跑

在仓库根目录执行。实验环境为 Python 3.12.3、PyTorch 2.7.0+cu126、NumPy 2.1.2、Gym 0.26.2、gym-notices 0.0.8、pyglet 1.5.27、Matplotlib 3.10.9。建议先准备支持 CUDA 的 PyTorch 环境。以下命令将新实验保存至 `new_run`，已有的结果保存在 `balance_results`。

```powershell
python -m pip install -r requirements.txt matplotlib==3.10.9 pytest
python -m pytest -q balance_ppo
python -m balance_ppo.train --run new_run --device cuda
python -m balance_ppo.evaluate --run new_run --episodes 1024 --seed 20261226
python -m balance_ppo.summarize --run new_run
```

训练程序自动跳过已有最终权重的组。若只想验证流程，可在训练命令中添加 `--seeds 0 --iterations 20`，汇总时也添加 `--seeds 0`。重新绘制已有结果只需执行 `python -m balance_ppo.summarize --run balance_results`。

## 读取结果

- `balance.png` 与 `summary.csv` 展示训练和独立评估的汇总。跨种子统计等权，标准差使用总体标准差。基线只有一次独立评估，不计算跨种子标准差。
- `learning_curve.csv` 给出每轮各算法的原始均值和标准差。每个种子统计该轮结束的完整回合，跨采样片段累加。没有完整回合时留空。训练使用随机动作，记录的是更新前采集的回报。
- `*_seed*.csv` 和 `*_seed*.pt` 分别保存逐轮训练日志与最终权重。`config.json` 保存训练配置。
- `evaluation.csv` 和 `episodes.csv` 分别记录每个策略与每个回合的独立评估结果。每个最终模型都在相同的 1,024 个初始局面上使用确定性动作，另测原版手写策略与均匀随机策略。评估种子为 20261226。

团队共享奖励只计一次。回合回报等于起点到目标的距离减去终点到目标的距离，再乘 100，触地额外扣 10 分。送达要求包裹和目标重叠且没有触地。托杆或包裹触地记为失败，其余到步数上限的回合记为超时。因此接近目标就能获得正回报，送达率应单独解读。
