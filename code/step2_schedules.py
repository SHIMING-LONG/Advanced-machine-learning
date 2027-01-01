"""
第二步：dropout 调度（研究问题 Q1、Q2）
  让 dropout 率 p 在训练过程中按事先定好的规则变化，比较 5 种调度：
    none        无 dropout          p 一直是 0
    fixed       固定                p 一直是 0.3
    linear      线性递增            0 → 0.3
    exp         指数递增（Morerio） p(t) = 0.3 · (1 − e^(−γt))
    decreasing  递减                0.3 → 0.1

  训练中：每个 epoch 结束后在验证集上记录当前的 p 和 ECE，用来画"校准如何随训练变化"的曲线。
  训练后，在测试集上用三种方式评估：
    (a) 普通预测（关闭 dropout）
    (b) MC dropout，测试时 p = 0.3          ← 主结果：所有调度用同样的 p，差别只来自训练方式
    (c) MC dropout，测试时 p = 训练结束时的 p ← 补充结果：提案原来的设定

  为了快速试跑，这里只用 10% 的训练数据（每类 550 张，共 5500 张）。

运行：  .venv/bin/python step2_schedules.py
"""
import time
import json
import os
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")          # 不弹窗口，直接把图存成文件
import matplotlib.pyplot as plt

# 从 step1 导入：数据、模型、训练一个 epoch、两种预测方法、指标
# （step1 的训练部分写在 if __name__ == "__main__" 里，所以导入时不会重新训练）
from step1_baseline import (
    SEED, BATCH, train_set, train_full, val_loader, test_loader,
    SmallCNN, train_one_epoch, predict_standard, predict_mc_dropout, metrics, report,
)

# ---------------- 0. 设置 ----------------
FRACTION = 0.1     # 使用训练集的比例（10%）
EPOCHS = 30        # 数据少，所以多训练几轮（总更新次数约 1300 次）
P_MAX = 0.3        # 调度的最大 dropout 率
P_END_DEC = 0.1    # 递减调度的终点（不降到 0，否则测试时没有 MC dropout）
GAMMA = 10.0       # 指数调度的速度（Morerio 等人建议的 10/总步数，这里按训练进度换算）
P_TEST = 0.3       # 主结果中测试时统一使用的 p
T_VAL = 10         # 训练中验证集上的 MC 采样次数（少一点，省时间）
T_TEST = 30        # 测试集上的 MC 采样次数
SCHEDULES = ["none", "fixed", "linear", "exp", "decreasing"]
OUT = "../results/step2"


# ---------------- 1. 10% 的训练数据（每类数量相同） ----------------
def balanced_subset(subset, fraction, seed):
    """从 step1 划好的 55000 张训练图里，每个类别各取相同数量，组成一个小训练集。"""
    idx = np.array(subset.indices)                     # 这 55000 张图在原始训练集里的位置
    labels = train_full.targets[idx].numpy()           # 它们的类别
    per_class = int(len(idx) * fraction / 10)          # 每类取多少张（10% → 550）
    rng = np.random.RandomState(seed)
    chosen = []
    for c in range(10):
        chosen.extend(rng.choice(np.where(labels == c)[0], per_class, replace=False))
    return torch.utils.data.Subset(subset, sorted(chosen))


small_train = balanced_subset(train_set, FRACTION, SEED)
train_loader = torch.utils.data.DataLoader(small_train, batch_size=BATCH, shuffle=True)


# ---------------- 2. 调度：第几个 epoch 用多大的 p ----------------
def dropout_rate(schedule, epoch, epochs=EPOCHS):
    """返回第 epoch 个 epoch（从 0 数起）使用的 dropout 率。
    s 是训练进度：第一个 epoch 为 0，最后一个 epoch 为 1。
    epochs 是总 epoch 数，默认用本文件的 EPOCHS；step 5 换别的 epoch 数时会传入。"""
    s = epoch / (epochs - 1) if epochs > 1 else 0.0
    if schedule == "none":
        return 0.0
    if schedule == "fixed":
        return P_MAX
    if schedule == "linear":
        return P_MAX * s                                   # 0 → 0.3，匀速
    if schedule == "exp":
        return P_MAX * (1 - math.exp(-GAMMA * s))          # 0 → 0.3，先快后慢
    if schedule == "decreasing":
        return P_MAX + (P_END_DEC - P_MAX) * s             # 0.3 → 0.1，匀速
    raise ValueError(schedule)


# ---------------- 3. 用一种调度训练一个模型 ----------------
def run(schedule):
    torch.manual_seed(SEED)      # 每种调度用同样的初始权重，保证比较公平
    model = SmallCNN(p=dropout_rate(schedule, 0))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = []                 # 每个 epoch 的记录
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.p = dropout_rate(schedule, epoch)            # ← 调度就是这一行
        loss = train_one_epoch(model, opt, train_loader)

        # 在验证集上看当前的校准情况（MC dropout，用当前的 p）
        val = metrics(*predict_mc_dropout(model, val_loader, T=T_VAL))
        history.append({"epoch": epoch + 1, "p": model.p, "train_loss": loss,
                        "val_ece": val["ece"], "val_gap": val["gap"], "val_acc": val["acc"]})
        print(f"  epoch {epoch + 1:2d}  p {model.p:.3f}  loss {loss:.4f}  "
              f"val acc {val['acc']:.4f}  val ECE {val['ece']:.4f}  val gap {val['gap']:+.4f}  "
              f"({time.time() - t0:.0f}s)")

    # 训练结束后在测试集上评估
    final_p = model.p
    test = {"final_p": final_p}
    test["standard"] = report("(a) Standard", *predict_standard(model, test_loader))

    model.p = P_TEST
    test["mc_p_test"] = report(f"(b) MC p={P_TEST}", *predict_mc_dropout(model, test_loader, T=T_TEST))

    if final_p > 0:          # 无 dropout 的模型最后 p=0，MC 预测就等于普通预测，跳过
        model.p = final_p
        test["mc_p_final"] = report(f"(c) MC p={final_p:.2f}", *predict_mc_dropout(model, test_loader, T=T_TEST))
    else:
        test["mc_p_final"] = None
    return history, test


# ---------------- 4. 画图 ----------------
COLORS = {"none": "#257de0", "fixed": "#f47230", "linear": "#00b894",
          "exp": "#f2a600", "decreasing": "#ee7fac"}
LABELS = {"none": "No dropout", "fixed": "Fixed", "linear": "Linear increasing",
          "exp": "Exponential increasing", "decreasing": "Decreasing"}


def plot_curves(all_history, path):
    """三张小图，横轴都是 epoch：dropout 率 p、验证集 ECE、验证集过度自信差。"""
    panels = [("p", "Dropout rate p"),
              ("val_ece", "Validation ECE (MC, current p)"),
              ("val_gap", "Validation gap (confidence − accuracy)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, title) in zip(axes, panels):
        for name in SCHEDULES:
            h = all_history[name]
            ax.plot([r["epoch"] for r in h], [r[key] for r in h], color=COLORS[name],
                    lw=2, marker="o", ms=3, label=LABELS[name])
        if key == "val_gap":
            ax.axhline(0, color="#9c9c9c", lw=1)          # 0 = 刚好校准
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(SCHEDULES), frameon=False, fontsize=10)
    fig.suptitle(f"Dropout schedules on {int(FRACTION * 100)}% of Fashion-MNIST (seed {SEED})",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))     # 底部留出图例的位置
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 5. 汇总表：三种测试方式并排对比 ----------------
def print_summary(all_test, names=None, labels=None):
    """每种调度一行，并排列出 (a) 普通预测、(b) MC p=0.3、(c) MC p=训练结束时的 p。
    names / labels 默认是本文件的 5 种调度；step3 会传入加上新方法后的列表。"""
    names = names or SCHEDULES
    labels = labels or LABELS
    w = max(24, max(len(labels[n]) for n in names) + 2)     # 第一列宽度，按最长的名字自动调整
    methods = [("standard", "(a) Std"), ("mc_p_test", f"(b) MC{P_TEST}"), ("mc_p_final", "(c) MCend")]
    print(f"\n汇总（测试集）  (a) 普通预测  (b) MC dropout, p = {P_TEST}（主结果）  "
          f"(c) MC dropout, p = 训练结束时的 p")
    for key, title in [("ece", "ECE（越低越好）"), ("nll", "NLL（越低越好）"),
                       ("gap", "gap = 置信度 − 准确率（>0 过度自信，<0 不够自信）"), ("acc", "准确率")]:
        print(f"\n{title}")
        print(f"{'schedule':<{w}}" + "".join(f"{label:>11}" for _, label in methods) + f"{'end p':>8}")
        for name in names:
            row = f"{labels[name]:<{w}}"
            for m, _ in methods:
                r = all_test[name][m]
                row += f"{'—':>11}" if r is None else (f"{r[key]:>+11.4f}" if key == "gap" else f"{r[key]:>11.4f}")
            print(row + f"{all_test[name]['final_p']:>8.2f}")


# ---------------- 6. 执行：5 种调度依次训练、评估、保存 ----------------
if __name__ == "__main__":
    print(f"训练集 {len(small_train)} 张（{FRACTION:.0%}），{EPOCHS} 个 epoch\n")
    all_history, all_test = {}, {}
    for name in SCHEDULES:
        print(f"=== {LABELS[name]} ===")
        all_history[name], all_test[name] = run(name)
        print()

    print_summary(all_test)

    os.makedirs(OUT, exist_ok=True)
    settings = {"seed": SEED, "fraction": FRACTION, "n_train": len(small_train), "epochs": EPOCHS,
                "p_max": P_MAX, "p_end_decreasing": P_END_DEC, "gamma": GAMMA,
                "p_test": P_TEST, "T_val": T_VAL, "T_test": T_TEST}
    with open(f"{OUT}/step2_results.json", "w") as f:
        json.dump({"settings": settings, "test": all_test, "history": all_history}, f, indent=2)
    plot_curves(all_history, f"{OUT}/step2_curves.png")
    print(f"\n已保存: {OUT}/step2_results.json, {OUT}/step2_curves.png")
