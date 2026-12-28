"""
第三步：calibration-feedback dropout（我们的方法，研究问题 Q4）
  不事先规定 p 怎么变，而是每个 epoch 结束后看模型在验证集上是否过度自信，再调整 p：
    1. 量：在验证集上做 MC dropout 预测，gap = 平均置信度 − 准确率
    2. 平滑：ḡ = β·ḡ + (1 − β)·gap                  （滑动平均，减少逐轮的波动）
    3. 调整：p = clip(p + η·ḡ, p_min, p_max)
  gap > 0（过度自信）→ p 变大；gap < 0（不够自信）→ p 变小。

  设置和 step2 完全相同（10% 数据、30 个 epoch、同一个随机种子、同样的初始权重），
  所以结果可以直接和 step2 的 5 种调度放进同一张表比较。

  测试方式同 step2：
    (a) 普通预测
    (b) MC dropout，p = 0.3                     ← 和 step2 的主结果同条件比较
    (c) MC dropout，p = 方法最后调出来的 p        ← 我们方法本来的用法

运行：  .venv/bin/python step3_feedback.py      （需要先运行过 step2，用它保存的结果做对比）
"""
import time
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 从 step1 导入：模型、训练一个 epoch、两种预测方法、指标
from step1_baseline import (SEED, val_loader, test_loader, SmallCNN, train_one_epoch,
                            predict_standard, predict_mc_dropout, metrics, report)
# 从 step2 导入：同样的 10% 训练数据和设置、5 种调度的名字和颜色、汇总表
from step2_schedules import (train_loader, small_train, FRACTION, EPOCHS, P_TEST, T_VAL, T_TEST,
                             SCHEDULES, LABELS, COLORS, print_summary)

# ---------------- 0. 我们方法的参数 ----------------
P_START = 0.1      # 起始 p（不从 0 开始：p = 0 时 MC dropout 没有随机性，量不出 gap）
P_MIN = 0.05       # p 的下限
P_MAX = 0.5        # p 的上限（留出空间让方法自己找，不限制在 0.3）
ETA = 2.0          # 步长 η：每次根据 gap 调多少
BETA = 0.7         # 平滑系数 β：滑动平均里旧值的权重
NAME = "feedback"
OUT = "../results/step3"
STEP2_RESULTS = "../results/step2/step2_results.json"


# ---------------- 1. 训练：每个 epoch 结束后根据验证集 gap 调整 p ----------------
def run_feedback():
    torch.manual_seed(SEED)      # 和 step2 一样的初始权重
    model = SmallCNN(p=P_START)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    g_smooth = 0.0               # 平滑后的 gap，一开始设为 0（= 先不调整）
    history = []
    t0 = time.time()
    for epoch in range(EPOCHS):
        p_used = model.p
        loss = train_one_epoch(model, opt, train_loader)          # 用当前的 p 训练一个 epoch

        # ① 量：验证集上的 MC dropout 预测，得到 gap
        val = metrics(*predict_mc_dropout(model, val_loader, T=T_VAL))
        # ② 平滑
        g_smooth = BETA * g_smooth + (1 - BETA) * val["gap"]
        # ③ 调整下一个 epoch 的 p
        model.p = float(np.clip(model.p + ETA * g_smooth, P_MIN, P_MAX))

        history.append({"epoch": epoch + 1, "p": p_used, "train_loss": loss,
                        "val_ece": val["ece"], "val_gap": val["gap"], "val_acc": val["acc"],
                        "gap_smooth": g_smooth, "p_next": model.p})
        print(f"  epoch {epoch + 1:2d}  p {p_used:.3f}  loss {loss:.4f}  val acc {val['acc']:.4f}  "
              f"val ECE {val['ece']:.4f}  gap {val['gap']:+.4f}  smoothed {g_smooth:+.4f}  "
              f"→ next p {model.p:.3f}  ({time.time() - t0:.0f}s)")

    # 测试。最终 p = 方法根据最后一次反馈调出来的 p
    final_p = model.p
    test = {"final_p": final_p}
    test["standard"] = report("(a) Standard", *predict_standard(model, test_loader))
    model.p = P_TEST
    test["mc_p_test"] = report(f"(b) MC p={P_TEST}", *predict_mc_dropout(model, test_loader, T=T_TEST))
    model.p = final_p
    test["mc_p_final"] = report(f"(c) MC p={final_p:.2f}", *predict_mc_dropout(model, test_loader, T=T_TEST))
    return history, test


# ---------------- 2. 画图：我们的方法和 step2 的 5 种调度放在一起 ----------------
FEEDBACK_COLOR = "#008a17"
FEEDBACK_LABEL = "Calibration feedback (ours)"


def plot_curves(history, step2_history, path):
    panels = [("p", "Dropout rate p"),
              ("val_ece", "Validation ECE (MC, current p)"),
              ("val_gap", "Validation gap (confidence − accuracy)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, title) in zip(axes, panels):
        for name in SCHEDULES:                      # step2 的调度：细线、半透明，作为背景参照
            h = step2_history[name]
            ax.plot([r["epoch"] for r in h], [r[key] for r in h], color=COLORS[name],
                    lw=1.5, alpha=0.45, label=LABELS[name])
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], color=FEEDBACK_COLOR,
                lw=2.5, marker="o", ms=4, label=FEEDBACK_LABEL)   # 我们的方法：粗线
        if key == "val_gap":
            ax.axhline(0, color="#9c9c9c", lw=1)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9.5)
    fig.suptitle(f"Calibration-feedback dropout vs. fixed schedules, {int(FRACTION * 100)}% of "
                 f"Fashion-MNIST (seed {SEED}; η = {ETA}, β = {BETA})", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 3. 执行 ----------------
if __name__ == "__main__":
    print(f"训练集 {len(small_train)} 张（{FRACTION:.0%}），{EPOCHS} 个 epoch；"
          f"p 从 {P_START} 开始，范围 [{P_MIN}, {P_MAX}]，η = {ETA}，β = {BETA}\n")
    print(f"=== {FEEDBACK_LABEL} ===")
    history, test = run_feedback()

    # 和 step2 的 5 种调度放在一起比较
    step2 = json.load(open(STEP2_RESULTS))
    all_test = dict(step2["test"], **{NAME: test})
    print_summary(all_test, names=SCHEDULES + [NAME], labels=dict(LABELS, **{NAME: FEEDBACK_LABEL}))

    os.makedirs(OUT, exist_ok=True)
    settings = {"seed": SEED, "fraction": FRACTION, "n_train": len(small_train), "epochs": EPOCHS,
                "p_start": P_START, "p_min": P_MIN, "p_max": P_MAX, "eta": ETA, "beta": BETA,
                "p_test": P_TEST, "T_val": T_VAL, "T_test": T_TEST}
    with open(f"{OUT}/step3_results.json", "w") as f:
        json.dump({"settings": settings, "test": test, "history": history}, f, indent=2)
    plot_curves(history, step2["history"], f"{OUT}/step3_curves.png")
    print(f"\n已保存: {OUT}/step3_results.json, {OUT}/step3_curves.png")
