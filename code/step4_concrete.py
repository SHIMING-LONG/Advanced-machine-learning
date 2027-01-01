"""
第四步：Concrete Dropout（已有方法，作为 baseline；Gal, Hron & Kendall, 2017）
  把 dropout 率 p 当作模型参数，用梯度下降和其他权重一起学习。
  难点：普通 dropout 的"丢 / 不丢"是硬开关，不能求导。Concrete Dropout 训练时把它换成
  一个平滑的版本（Concrete 分布，温度 t 越小越接近硬开关），这样损失就能对 p 求导。

  训练时的损失：
    总损失 = 交叉熵
           + 权重正则  (l² / N) · ‖W‖² / (1 − p)                 p 越大惩罚越大，防止 p 太大
           + 熵正则    (2 / N) · K · [p·log p + (1 − p)·log(1 − p)]   防止 p 缩到 0
    N = 训练集大小，K = 这一处 dropout 的输入维度。两处 dropout 各有自己的 p。

  设置和 step 2、3 完全相同（10% 数据、30 个 epoch、同一个随机种子、同样的初始权重）。
  测试方式同前：
    (a) 普通预测
    (b) MC dropout，两处都用 p = 0.3              ← 和 step 2、3 的主结果同条件比较
    (c) MC dropout，用学到的 p                    ← 这个方法本来的用法

运行：  .venv/bin/python step4_concrete.py      （需要先运行过 step 2 和 step 3，用它们的结果做对比）
"""
import time
import json
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 从 step 1 导入：模型、两种预测方法、指标
from step1_baseline import (SEED, val_loader, test_loader, SmallCNN,
                            predict_standard, predict_mc_dropout, metrics, report)
# 从 step 2 导入：同样的 10% 训练数据和设置、调度的名字和颜色、汇总表
from step2_schedules import (train_loader, small_train, FRACTION, EPOCHS, P_TEST, T_VAL, T_TEST,
                             SCHEDULES, LABELS, COLORS, print_summary)
# 从 step 3 导入：我们方法的名字和颜色（画图、汇总表用）
from step3_feedback import NAME as FB_NAME, FEEDBACK_LABEL, FEEDBACK_COLOR

# ---------------- 0. 参数 ----------------
P_INIT = 0.1          # 两处 dropout 的起始 p（原论文代码的默认值，也和我们的方法相同）
LENGTH_SCALE = 1e-4   # 长度尺度 l：权重先验的强度
TEMP = 0.1            # Concrete 分布的温度 t（原论文的固定值）
N_TRAIN = len(small_train)
WEIGHT_REG = LENGTH_SCALE ** 2 / N_TRAIN   # 权重正则系数 l² / N
DROPOUT_REG = 2.0 / N_TRAIN                # 熵正则系数 2 / N
NAME = "concrete"
CONCRETE_LABEL = "Concrete Dropout"
CONCRETE_COLOR = "#6a4ce2"
OUT = "../results/step4"
STEP2_RESULTS = "../results/step2/step2_results.json"
STEP3_RESULTS = "../results/step3/step3_results.json"


# ---------------- 1. 模型：在 SmallCNN 的基础上，把两处 dropout 换成可学习 p 的版本 ----------------
class ConcreteCNN(SmallCNN):
    """卷积和全连接层和 SmallCNN 完全一样（同一个随机种子 → 同样的初始权重），
    只有 dropout 不同：两处 dropout 各有一个可学习的 p。"""

    def __init__(self, p_init=P_INIT, temp=TEMP, n_train=N_TRAIN):
        super().__init__(p=None)       # self.p = None 表示"用学到的 p"；设成一个数则两处都用这个数
        self.temp = temp
        # 正则系数和训练集大小 N 有关；默认用本文件的 10% 数据，step 5 换数据量时会传入 n_train
        self.weight_reg = LENGTH_SCALE ** 2 / n_train    # l² / N
        self.dropout_reg = 2.0 / n_train                 # 2 / N
        # 学的是 logit(p)，经过 sigmoid 变回 p，这样 p 永远在 0 和 1 之间
        logit = math.log(p_init) - math.log(1 - p_init)
        self.p_logit = nn.Parameter(torch.full((2,), logit))

    def rates(self):
        """两处 dropout 当前的 p。"""
        if self.p is not None:                         # 测试方式 (b)：强制使用某个固定的 p
            return torch.full((2,), float(self.p))
        return torch.sigmoid(self.p_logit)

    def concrete_dropout(self, x, p):
        if not (self.training or self.mc):             # 普通预测：不做 dropout
            return x
        if self.training:
            # 训练：平滑版本的 dropout。z 接近 1 表示"丢掉"，接近 0 表示"保留"，而且可以对 p 求导
            eps = 1e-7
            u = torch.rand_like(x)
            z = torch.sigmoid((torch.log(p + eps) - torch.log(1 - p + eps)
                               + torch.log(u + eps) - torch.log(1 - u + eps)) / self.temp)
        else:
            # 测试时的 MC dropout：和其他方法一样用普通的硬开关
            z = (torch.rand_like(x) < p).float()
        return x * (1 - z) / (1 - p)                   # 除以 (1 − p)：保持输出的期望不变

    def forward(self, x):
        p1, p2 = self.rates()
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)          # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)          # 14 -> 7
        x = self.concrete_dropout(x.flatten(1), p1)         # 卷积之后的 dropout（p1）
        x = F.relu(self.fc1(x))
        x = self.concrete_dropout(x, p2)                    # 分类层之前的 dropout（p2）
        return self.fc2(x)

    def regularization(self):
        """两项正则：每处 dropout 后面那一层的权重正则 + 这处 dropout 的熵正则。"""
        reg = 0.0
        for p, layer in zip(torch.sigmoid(self.p_logit), [self.fc1, self.fc2]):
            sq = layer.weight.pow(2).sum() + layer.bias.pow(2).sum()
            weight_term = self.weight_reg * sq / (1 - p)
            k = layer.in_features                           # 这处 dropout 的输入维度 K
            entropy_term = self.dropout_reg * k * (p * torch.log(p) + (1 - p) * torch.log(1 - p))
            reg = reg + weight_term + entropy_term
        return reg


# ---------------- 2. 训练一个 epoch：交叉熵 + 正则 ----------------
def train_one_epoch_concrete(model, opt, loader):
    """和 step 1 的 train_one_epoch 一样，只是损失多了正则项。返回平均交叉熵和平均正则项。"""
    model.train()
    total_ce, total_reg, n = 0.0, 0.0, 0
    for x, y in loader:
        opt.zero_grad()
        ce = F.cross_entropy(model(x), y)
        reg = model.regularization()
        (ce + reg).backward()
        opt.step()
        total_ce += ce.item() * len(y)
        total_reg += reg.item() * len(y)
        n += len(y)
    return total_ce / n, total_reg / n


# ---------------- 3. 训练和测试 ----------------
def run_concrete():
    torch.manual_seed(SEED)          # 和 step 2、3 一样的初始权重
    model = ConcreteCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = []
    t0 = time.time()
    for epoch in range(EPOCHS):
        ce, reg = train_one_epoch_concrete(model, opt, train_loader)
        p1, p2 = model.rates().detach().tolist()
        # 在验证集上看当前的校准情况（MC dropout，用当前学到的 p）。这个方法训练时不用验证集，这里只是记录
        val = metrics(*predict_mc_dropout(model, val_loader, T=T_VAL))
        history.append({"epoch": epoch + 1, "p": (p1 + p2) / 2, "p1": p1, "p2": p2,
                        "train_loss": ce, "reg": reg,
                        "val_ece": val["ece"], "val_gap": val["gap"], "val_acc": val["acc"]})
        print(f"  epoch {epoch + 1:2d}  p1 {p1:.3f}  p2 {p2:.3f}  loss {ce:.4f}  reg {reg:+.5f}  "
              f"val acc {val['acc']:.4f}  val ECE {val['ece']:.4f}  val gap {val['gap']:+.4f}  "
              f"({time.time() - t0:.0f}s)")

    p1, p2 = model.rates().detach().tolist()
    test = {"final_p": (p1 + p2) / 2, "final_p1": p1, "final_p2": p2}
    test["standard"] = report("(a) Standard", *predict_standard(model, test_loader))
    model.p = P_TEST
    test["mc_p_test"] = report(f"(b) MC p={P_TEST}", *predict_mc_dropout(model, test_loader, T=T_TEST))
    model.p = None
    test["mc_p_final"] = report(f"(c) MC p={p1:.2f}/{p2:.2f}",
                                *predict_mc_dropout(model, test_loader, T=T_TEST))
    return history, test


# ---------------- 4. 画图：Concrete Dropout、我们的方法和 step 2 的 5 种调度 ----------------
def plot_curves(history, step2_history, fb_history, path):
    panels = [("p", "Dropout rate p"),
              ("val_ece", "Validation ECE (MC, current p)"),
              ("val_gap", "Validation gap (confidence − accuracy)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ep = [r["epoch"] for r in history]
    for ax, (key, title) in zip(axes, panels):
        for name in SCHEDULES:                       # step 2：淡色细线，作为背景参照
            h = step2_history[name]
            ax.plot([r["epoch"] for r in h], [r[key] for r in h], color=COLORS[name],
                    lw=1.5, alpha=0.35, label=LABELS[name])
        ax.plot([r["epoch"] for r in fb_history], [r[key] for r in fb_history], color=FEEDBACK_COLOR,
                lw=2, alpha=0.8, label=FEEDBACK_LABEL)          # 我们的方法
        if key == "p":                               # Concrete Dropout 的两个 p 分开画
            ax.plot(ep, [r["p1"] for r in history], color=CONCRETE_COLOR, lw=2.5, marker="o", ms=4,
                    label=f"{CONCRETE_LABEL} (p1, after conv)")
            ax.plot(ep, [r["p2"] for r in history], color=CONCRETE_COLOR, lw=2.5, ls="--", marker="s",
                    ms=4, label=f"{CONCRETE_LABEL} (p2, before output)")
        else:
            ax.plot(ep, [r[key] for r in history], color=CONCRETE_COLOR, lw=2.5, marker="o", ms=4,
                    label=CONCRETE_LABEL)
        if key == "val_gap":
            ax.axhline(0, color="#9c9c9c", lw=1)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(f"Concrete Dropout vs. calibration feedback and fixed schedules, {int(FRACTION * 100)}% "
                 f"of Fashion-MNIST (seed {SEED}; l = {LENGTH_SCALE:g}, t = {TEMP})",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 5. 执行 ----------------
if __name__ == "__main__":
    print(f"训练集 {N_TRAIN} 张（{FRACTION:.0%}），{EPOCHS} 个 epoch；起始 p = {P_INIT}，"
          f"l = {LENGTH_SCALE:g}，t = {TEMP}，权重正则系数 {WEIGHT_REG:.2e}，熵正则系数 {DROPOUT_REG:.2e}\n")
    print(f"=== {CONCRETE_LABEL} ===")
    history, test = run_concrete()

    # 和 step 2 的 5 种调度、step 3 的我们的方法放在一起比较
    step2 = json.load(open(STEP2_RESULTS))
    step3 = json.load(open(STEP3_RESULTS))
    all_test = dict(step2["test"], **{FB_NAME: step3["test"], NAME: test})
    print_summary(all_test, names=SCHEDULES + [FB_NAME, NAME],
                  labels=dict(LABELS, **{FB_NAME: FEEDBACK_LABEL, NAME: CONCRETE_LABEL}))
    print("\n注：Concrete Dropout 的 end p 是两处 dropout 学到的 p 的平均值，"
          f"分别为 p1 = {test['final_p1']:.3f}，p2 = {test['final_p2']:.3f}")

    os.makedirs(OUT, exist_ok=True)
    settings = {"seed": SEED, "fraction": FRACTION, "n_train": N_TRAIN, "epochs": EPOCHS,
                "p_init": P_INIT, "length_scale": LENGTH_SCALE, "temperature": TEMP,
                "weight_reg": WEIGHT_REG, "dropout_reg": DROPOUT_REG,
                "p_test": P_TEST, "T_val": T_VAL, "T_test": T_TEST}
    with open(f"{OUT}/step4_results.json", "w") as f:
        json.dump({"settings": settings, "test": test, "history": history}, f, indent=2)
    plot_curves(history, step2["history"], step3["history"], f"{OUT}/step4_curves.png")
    print(f"\n已保存: {OUT}/step4_results.json, {OUT}/step4_curves.png")
