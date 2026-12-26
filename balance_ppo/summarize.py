"""从训练日志和独立评估记录汇总数据，所有跨种子统计等权。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ALGOS = ("cppo", "mappo", "ippo")
COLORS = dict(cppo="#2855B2", mappo="#00806D", ippo="#CD541B",
              heuristic="#606C7D", random="#A3AAB5")
NAMES = dict(cppo="CPPO", mappo="MAPPO", ippo="IPPO", heuristic="手写策略", random="随机策略")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def collect(run, seeds):
    if len(seeds) != len(set(seeds)):
        raise ValueError("训练种子不能重复")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    n = cfg["iterations"]
    step_size = cfg["envs"] * cfg["steps"]
    evaluation = rows(run / "evaluation.csv")
    results = {(r["algo"], int(r["seed"])): r for r in evaluation}
    if len(results) != len(evaluation) or len({(r["eval_seed"], r["episodes"]) for r in evaluation}) != 1:
        raise ValueError("重复的种子或不一致的独立评估条件")
    curves, summary, history = {}, [], []
    for algo in (*ALGOS, "heuristic", "random"):
        group = seeds if algo in ALGOS else [-1]
        records = [results[algo, s] for s in group]
        item = dict(algo=algo, runs=len(group), eval_episodes_each=int(records[0]["episodes"]))
        if algo in ALGOS:
            returns = []
            for seed in group:
                name = f"{algo}_seed{seed}"
                data = rows(run / (name + ".csv"))
                if len(data) != n or not (run / (name + ".pt")).exists():
                    raise ValueError(f"{name} 的迭代数或模型文件不完整")
                for i, line in enumerate(data, start=1):
                    if (int(line["iteration"]) != i or int(line["env_steps"]) != i * step_size
                            or int(line["seed"]) != seed or line["algo"] != algo):
                        raise ValueError(f"{name} 第 {i} 行训练日志有误")
                returns.append([float(r["return_mean"]) if float(r["episodes"]) else np.nan for r in data])
            returns = np.array(returns)
            # 只有该轮结束的完整回合参与统计。没有完整回合的轮次不填成零。
            counts = np.isfinite(returns).sum(0)
            means, stds = np.full(n, np.nan), np.full(n, np.nan)
            valid = counts > 0
            means[valid] = np.nanmean(returns[:, valid], axis=0)
            stds[valid] = np.nanstd(returns[:, valid], axis=0)
            curves[algo] = means, stds
            item.update(train_steps_each=step_size * n, last_return_mean=means[-1],
                        last_return_std=stds[-1], last20_return_mean=np.nanmean(returns[:, -20:]))
            for i in range(n):
                history.append(dict(algo=algo, iteration=i+1, env_steps=(i+1)*step_size,
                                    seeds=counts[i], return_mean=means[i] if counts[i] else "",
                                    return_std=stds[i] if counts[i] else ""))
        for key in ("return_mean", "success_rate", "fall_rate", "timeout_rate", "length_mean"):
            x = np.array([float(r[key]) for r in records])
            if not np.isfinite(x).all():
                raise ValueError("评估结果中存在非有限值")
            label = "eval_" + key.removesuffix("_mean")
            item[label + "_mean"] = x.mean()
            item[label + "_std"] = x.std() if len(x) > 1 else ""
        summary.append(item)
    write(run / "summary.csv", summary)
    write(run / "learning_curve.csv", history)
    return curves, summary, [r for r in evaluation if int(r["seed"]) in seeds or int(r["seed"]) == -1]


def plot(run, curves, summary, eval_rows):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [
            "Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 10, "text.color": "#172843",
        "axes.labelcolor": "#435572", "xtick.color": "#53627A", "ytick.color": "#53627A",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#CCD4DD", "xtick.major.size": 0, "ytick.major.size": 0,
    })
    count, episodes = summary[0]["runs"], summary[0]["eval_episodes_each"]
    iterations = len(curves["cppo"][0])
    step_size = summary[0]["train_steps_each"] // iterations
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.2, 6.6), gridspec_kw={"width_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.059, right=.95, bottom=.21, top=.69, wspace=.31)
    fig.text(.043, .899, "Balance  /  多智能体协作托举", size=20, weight="bold")
    fig.text(.044, .839, f"VMAS 1.5.2     ·     每种算法 {count} 个训练种子     ·     "
             f"每个种子 {iterations} 轮 × {step_size:,} 环境步     ·     每局 4 个智能体，最多 200 步",
             size=10.5, color="#53627A")
    for panel, title in ((ax, "训练中的平均回合回报"), (bx, "独立评估中的送达率")):
        panel.set_title(title, loc="left", pad=24, weight="bold", fontsize=13, color="#152944")
        panel.set_axisbelow(True)
        panel.tick_params(pad=7)
    ax.grid(axis="y", color="#E3E9F0", linewidth=.8)
    x = np.arange(1, iterations+1)
    for algo in ALGOS:
        mean, std = curves[algo]
        ax.fill_between(x, mean-std, mean+std, color=COLORS[algo], alpha=.13, linewidth=0)
        ax.plot(x, mean, color=COLORS[algo], lw=1.5, label=NAMES[algo])
    ax.axhline(summary[3]["eval_return_mean"], color=COLORS["heuristic"], lw=1.35,
               linestyle=(0, (4, 3)), label="手写策略")
    ax.set_xlim(0, iterations)
    ax.set_xticks(np.linspace(0, iterations, 5))
    ax.set_xlabel("训练轮次", labelpad=8)
    ax.set_ylim(min(-25, ax.get_ylim()[0]), max(140, ax.get_ylim()[1]))
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(.61, .17), columnspacing=2)

    # 纵向轻微错开重叠点，横坐标保留每次训练的真实送达率。
    groups = {r["algo"]: i for i, r in enumerate(summary)}
    max_rate = max(float(r["success_rate"]) for r in eval_rows)
    limit = max(.1, np.ceil(max_rate*10 + 0.65)/10)
    for r in summary:
        algo, mean = r["algo"], r["eval_success_rate_mean"]
        rates = [float(z["success_rate"]) for z in eval_rows if z["algo"] == algo]
        y = groups[algo]
        offsets = np.linspace(-.13, .13, len(rates)) if len(rates) > 1 else np.array([0])
        bx.barh(y, mean, color=COLORS[algo], height=.5, alpha=.19)
        bx.scatter(rates, y+offsets, s=21, color=COLORS[algo], alpha=.67, zorder=3, clip_on=False)
        bx.vlines(mean, y-.25, y+.25, lw=2.6, color=COLORS[algo], clip_on=False)
        bx.text(limit, y, f"{mean:.1%}", ha="right", va="center",
                color=COLORS[algo], weight="bold", size=10.5)
    bx.set_yticks(list(groups.values()), [NAMES[a] for a in groups])
    bx.set_ylim(len(summary)-.48, -.52)
    bx.set_xlim(0, limit)
    bx.grid(axis="x", color="#E3E9F0", linewidth=.8)
    bx.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    bx.set_xlabel("包裹到达目标且未触地的回合占比", labelpad=8)
    fig.text(.044, .047, "训练曲线为各轮完整回合回报的跨种子均值，阴影为 ±1 标准差。"
             f"右图每个点代表一个策略在相同的 {episodes:,} 个初始局面上的送达率，竖线为均值。",
             size=9.5, color="#53627A")
    fig.savefig(run / "balance.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = p.parse_args()
    plot(args.run, *collect(args.run, args.seeds))
