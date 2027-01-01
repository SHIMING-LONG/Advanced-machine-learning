"""
第五步：批量正式运行
  所有需要训练的方法 × 三种数据量（1%、10%、100%）× 5 个随机种子，
  每次训练后在测试集上做 (a)(b)(c) 三种评估，并保存训练好的模型（给 step 6 用）。

  9 个方法：
    none            无 dropout
    fixed_0.1       固定 p = 0.1
    fixed           固定 p = 0.3（和 step 2 的 "fixed" 相同）
    fixed_0.5       固定 p = 0.5
    linear          线性递增 0 → 0.3
    exp             指数递增（Morerio）
    decreasing      递减 0.3 → 0.1
    feedback        calibration-feedback dropout（我们的方法，参数同 step 3）
    concrete        Concrete Dropout（参数同 step 4，正则系数按各数据量的 N 计算）

  种子会改变：初始权重、训练时的打乱顺序和 dropout 掩码，以及 1%、10% 时抽到哪些训练图。
  验证集和测试集始终不变。种子 0、10% 数据、30 个 epoch 时，结果和 step 2-4 完全相同。

  断点续跑：每完成一次训练，就把结果存成一个单独的文件。再次运行同一条命令时，
  已经完成的会自动跳过，所以中途按 Ctrl+C 或关机都没关系，最多重做正在跑的那一次。

用法（都在 code 文件夹里运行）：
  1) 正式运行（全部 135 次训练；caffeinate -i 防止 Mac 睡眠）：
       caffeinate -i .venv/bin/python -u step5_batch.py 2>&1 | tee -a ../results/step5/log.txt
  2) 看进度 / 汇总表 / 种子 0 的训练曲线（不训练）：
       .venv/bin/python step5_batch.py --status
       .venv/bin/python step5_batch.py --summary
       .venv/bin/python step5_batch.py --plot
  3) 全部跑完后：汇总表、成对比较和图（只读结果文件，不训练）：
       .venv/bin/python step5_batch.py --analysis | tee ../results/step5/step5_summary.txt
  （可选）单独试跑：--pilot，结果放在 results/step5_pilot/
  也可以只跑一部分，例如：--fractions 0.1 --methods feedback concrete --seeds 0 1
"""
import argparse
import glob
import json
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# step 1：数据划分、模型、训练一个 epoch、两种预测方法、指标
from step1_baseline import (BATCH, train_set, val_loader, test_loader, SmallCNN, train_one_epoch,
                            predict_standard, predict_mc_dropout, metrics)
# step 2：按类别均衡抽取训练子集、调度函数、测试设置
from step2_schedules import balanced_subset, dropout_rate, P_TEST, T_VAL, T_TEST
# step 3：我们方法的参数
from step3_feedback import P_START, P_MIN, P_MAX as FB_P_MAX, ETA, BETA
# step 4：Concrete Dropout 的模型和训练函数
from step4_concrete import ConcreteCNN, train_one_epoch_concrete

# ---------------- 0. 设置 ----------------
FRACTIONS = [0.1, 0.01, 1.0]      # 运行顺序：先跑快的（10%、1%），最慢的 100% 放最后
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["none", "fixed_0.1", "fixed", "fixed_0.5", "linear", "exp", "decreasing",
           "feedback", "concrete"]
FIXED_P = {"fixed_0.1": 0.1, "fixed": 0.3, "fixed_0.5": 0.5}

# 每种数据量的 epoch 数：在看任何正式结果之前定好，所有方法相同；故意给得宽裕，保证各方法都训练到变平。
#   1%：550 张图，每个 epoch 约 5 次更新 → 150 个 epoch，约 750 次更新
#   10%：step 4 显示 30 个 epoch 时 Concrete 的 p 还在涨 → 80 个 epoch（约 2.7 倍），约 3400 次更新
#   100%：step 1 跑 10 个 epoch 时损失还在降 → 30 个 epoch（3 倍），约 13000 次更新
# 检查：10% 种子 0 的 9 个方法跑完后，用 --plot 看曲线是否已经变平；不够就停下来调整
EPOCHS = {0.01: 150, 0.1: 80, 1.0: 30}

# 试跑：用较长的 epoch 数，看训练损失、验证集准确率和 p 在第几个 epoch 变平
PILOT_EPOCHS = {0.01: 200, 0.1: 80, 1.0: 40}
PILOT_METHODS = ["fixed", "feedback", "concrete"]

OUT = "../results/step5"
PILOT_OUT = "../results/step5_pilot"

LABELS = {"none": "No dropout", "fixed_0.1": "Fixed p=0.1", "fixed": "Fixed p=0.3",
          "fixed_0.5": "Fixed p=0.5", "linear": "Linear increasing", "exp": "Exponential increasing",
          "decreasing": "Decreasing", "feedback": "Calibration feedback (ours)",
          "concrete": "Concrete Dropout"}


def run_name(fraction, method, seed):
    """每次训练的文件名，例如 10pct_feedback_seed0。"""
    return f"{round(fraction * 100):g}pct_{method}_seed{seed}"


# ---------------- 1. 训练数据 ----------------
def make_train_loader(fraction, seed):
    """1%、10%：每类抽取相同数量（抽到哪些图由种子决定）；100%：step 1 划好的 55000 张全部使用。"""
    subset = train_set if fraction >= 1.0 else balanced_subset(train_set, fraction, seed)
    return torch.utils.data.DataLoader(subset, batch_size=BATCH, shuffle=True), len(subset)


# ---------------- 2. 一次训练 + 测试 ----------------
def train_and_test(method, fraction, seed, epochs):
    loader, n_train = make_train_loader(fraction, seed)
    torch.manual_seed(seed)                       # 同一个种子下，所有方法的初始权重相同

    if method == "concrete":
        model = ConcreteCNN(n_train=n_train)      # 正则系数按这个数据量的 N 计算
    elif method == "feedback":
        model = SmallCNN(p=P_START)
    else:
        model = SmallCNN(p=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 验证集评估很花时间（约 10 秒一次）。我们的方法每个 epoch 都必须评估（它靠这个调 p）；
    # 其他方法只是为了画曲线，每隔几个 epoch 记录一次就够了（约 30 个点），最后一个 epoch 一定记录
    val_every = 1 if method == "feedback" else max(1, epochs // 30)

    g_smooth = 0.0
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        # ① 这个 epoch 用多大的 p
        if method in FIXED_P:
            model.p = FIXED_P[method]
        elif method in ("none", "linear", "exp", "decreasing"):
            model.p = dropout_rate(method, epoch, epochs)
        p_used = model.p                         # concrete 为 None（用学到的 p）

        # ② 训练一个 epoch
        if method == "concrete":
            loss, reg = train_one_epoch_concrete(model, opt, loader)
        else:
            loss = train_one_epoch(model, opt, loader)
        rec = {"epoch": epoch + 1, "train_loss": loss}
        if method == "concrete":
            p1, p2 = model.rates().detach().tolist()
            rec.update({"p": (p1 + p2) / 2, "p1": p1, "p2": p2, "reg": reg})
        else:
            rec["p"] = p_used

        # ③ 验证集（MC dropout，用当前的 p）
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs:
            val = metrics(*predict_mc_dropout(model, val_loader, T=T_VAL))
            rec.update({"val_acc": val["acc"], "val_nll": val["nll"],
                        "val_ece": val["ece"], "val_gap": val["gap"]})
            if method == "feedback":             # 我们的方法：根据 gap 调整下一个 epoch 的 p
                g_smooth = BETA * g_smooth + (1 - BETA) * val["gap"]
                model.p = float(np.clip(model.p + ETA * g_smooth, P_MIN, FB_P_MAX))
                rec.update({"gap_smooth": g_smooth, "p_next": model.p})
        history.append(rec)

        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch + 1 == epochs:
            p_text = f"p1 {rec['p1']:.3f} p2 {rec['p2']:.3f}" if method == "concrete" else f"p {rec['p']:.3f}"
            val_text = (f"  val acc {rec['val_acc']:.4f}  val ECE {rec['val_ece']:.4f}  "
                        f"val gap {rec['val_gap']:+.4f}") if "val_acc" in rec else ""
            print(f"    epoch {epoch + 1:3d}/{epochs}  {p_text}  loss {loss:.4f}{val_text}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    train_time = time.time() - t0

    # ④ 测试：(a) 普通预测  (b) MC，p = 0.3  (c) MC，p = 训练结束时的 p
    test = {}
    if method == "concrete":
        p1, p2 = model.rates().detach().tolist()
        final_p = (p1 + p2) / 2
        test.update({"final_p1": p1, "final_p2": p2})
    else:
        final_p = model.p                        # feedback：最后一次反馈调出来的 p
    test["final_p"] = final_p
    test["standard"] = metrics(*predict_standard(model, test_loader))
    model.p = P_TEST
    test["mc_p_test"] = metrics(*predict_mc_dropout(model, test_loader, T=T_TEST))
    if method == "concrete":
        model.p = None
        test["mc_p_final"] = metrics(*predict_mc_dropout(model, test_loader, T=T_TEST))
    elif final_p > 0:
        model.p = final_p
        test["mc_p_final"] = metrics(*predict_mc_dropout(model, test_loader, T=T_TEST))
    else:                                        # 无 dropout：p = 0 时 MC 预测等于普通预测
        test["mc_p_final"] = None
    model.p = None if method == "concrete" else final_p

    info = {"method": method, "fraction": fraction, "seed": seed, "epochs": epochs,
            "n_train": n_train, "final_p": final_p, "train_time_s": train_time,
            "total_time_s": time.time() - t0}
    return model, {"info": info, "test": test, "history": history}


def save_run(out, name, model, result):
    """先存模型，再存结果。结果文件最后写，而且写完整后才改名，
    所以只要结果文件存在，这次训练就一定是完整的（断点续跑靠这个判断）。"""
    os.makedirs(f"{out}/runs", exist_ok=True)
    os.makedirs(f"{out}/models", exist_ok=True)
    torch.save(model.state_dict(), f"{out}/models/{name}.pt")
    tmp = f"{out}/runs/{name}.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    os.replace(tmp, f"{out}/runs/{name}.json")


# ---------------- 3. 批量运行（自动跳过已完成的） ----------------
def planned_runs(fractions, methods, seeds):
    """运行顺序：数据量 → 种子 → 方法。这样每跑完一个种子，所有方法就都有一个结果可以比较。"""
    return [(f, m, s) for f in fractions for s in seeds for m in methods]


def is_done(out, f, m, s):
    return os.path.exists(f"{out}/runs/{run_name(f, m, s)}.json")


def run_batch(out, fractions, methods, seeds, epochs_by_fraction):
    runs = planned_runs(fractions, methods, seeds)
    todo = [r for r in runs if not is_done(out, *r)]
    print(f"共 {len(runs)} 次训练：已完成 {len(runs) - len(todo)}，这次要跑 {len(todo)}")
    print("epoch 数：" + "，".join(f"{round(f * 100):g}% → {epochs_by_fraction[f]}" for f in fractions)
          + "\n", flush=True)
    t_start = time.time()
    for i, (f, m, s) in enumerate(todo):
        name = run_name(f, m, s)
        print(f"[{i + 1}/{len(todo)}] {name}  ({LABELS[m]}, {epochs_by_fraction[f]} epochs)", flush=True)
        model, result = train_and_test(m, f, s, epochs_by_fraction[f])
        save_run(out, name, model, result)
        t = result["test"]
        ece_c = "—" if t["mc_p_final"] is None else f"{t['mc_p_final']['ece']:.4f}"
        print(f"    完成，用时 {result['info']['total_time_s'] / 60:.1f} 分钟。测试 ECE："
              f"(a) {t['standard']['ece']:.4f}  (b) {t['mc_p_test']['ece']:.4f}  (c) {ece_c}  "
              f"end p {t['final_p']:.3f}", flush=True)
        elapsed = time.time() - t_start
        left = len(todo) - i - 1
        if left:
            print(f"    已运行 {elapsed / 3600:.1f} 小时，剩 {left} 次", flush=True)
    print(f"\n全部完成。结果在 {out}/runs/，模型在 {out}/models/")


# ---------------- 4. 进度和汇总表（只读取结果文件，不训练） ----------------
def load_runs(out):
    results = []
    for path in sorted(glob.glob(f"{out}/runs/*.json")):
        with open(path) as f:
            results.append(json.load(f))
    return results


def print_status(out, fractions, methods, seeds):
    print(f"进度（{out}）：✓ 已完成的种子数 / {len(seeds)}\n")
    w = max(len(LABELS[m]) for m in methods) + 2
    print(f"{'method':<{w}}" + "".join(f"{round(f * 100):g}%".rjust(8) for f in fractions))
    total = 0
    for m in methods:
        row = f"{LABELS[m]:<{w}}"
        for f in fractions:
            n = sum(is_done(out, f, m, s) for s in seeds)
            total += n
            row += f"{n}/{len(seeds)}".rjust(8)
        print(row)
    print(f"\n合计 {total} / {len(fractions) * len(methods) * len(seeds)}")


def print_summary(out, fractions, methods):
    """每种数据量一张表：各方法在所有已完成种子上的 均值 ± 标准差。"""
    results = load_runs(out)
    cols = [("ECE (a)", "standard", "ece"), ("ECE (b)", "mc_p_test", "ece"),
            ("ECE (c)", "mc_p_final", "ece"), ("NLL (b)", "mc_p_test", "nll"),
            ("acc (b)", "mc_p_test", "acc")]
    w = max(len(LABELS[m]) for m in methods) + 2
    for f in sorted(fractions):
        rows = [r for r in results if r["info"]["fraction"] == f]
        if not rows:
            continue
        print(f"\n=== {round(f * 100):g}% 训练数据（{rows[0]['info']['n_train']} 张，"
              f"{rows[0]['info']['epochs']} epochs）  均值 ± 标准差 ===")
        print(f"{'method':<{w}}{'seeds':>6}" + "".join(f"{c[0]:>17}" for c in cols) + f"{'end p':>8}")
        for m in methods:
            rs = [r for r in rows if r["info"]["method"] == m]
            if not rs:
                continue
            line = f"{LABELS[m]:<{w}}{len(rs):>6}"
            for _, mode, key in cols:
                vals = [r["test"][mode][key] for r in rs if r["test"][mode] is not None]
                line += f"{'—':>17}" if not vals else f"{np.mean(vals):>10.4f} ± {np.std(vals):.4f}"
            line += f"{np.mean([r['test']['final_p'] for r in rs]):>8.2f}"
            print(line)
    print("\n(a) 普通预测  (b) MC dropout，所有方法都用 p = 0.3  (c) MC dropout，每个方法用自己训练结束时的 p")


def print_comparisons(out, fractions, seeds):
    """我们的方法和各个对手的成对比较：同一个种子（同样的初始权重和训练数据）下相减，
    看 5 个种子里我们赢了几次，并给出成对 t 值（|t| > 2.78 约等于 5 个种子时 p < 0.05）。"""
    runs = {(r["info"]["fraction"], r["info"]["method"], r["info"]["seed"]): r for r in load_runs(out)}

    def test(f, m, s, key):              # 测试方式 (c)；无 dropout 没有 (c)，用普通预测
        t = runs[(f, m, s)]["test"]
        return (t["mc_p_final"] or t["standard"])[key]

    def pick_fixed(f, s):                # 在验证集上挑最好的固定 p：看最后一个 epoch 的验证集 ECE
        return min(["fixed_0.1", "fixed", "fixed_0.5"], key=lambda m: runs[(f, m, s)]["history"][-1]["val_ece"])

    def line(name, ours, other):
        out_ = f"  vs {name:<34}"
        for key in ("ece", "nll"):
            d = np.array(ours[key]) - np.array(other[key])
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else float("nan")
            out_ += f"  {key.upper()} 差 {d.mean():+.4f}（赢 {(d < 0).sum()}/{len(d)}，t = {t:+.2f}）"
        print(out_)

    print("\n=== 成对比较：calibration feedback − 对手（测试方式 (c)，负数 = 我们更好）===")
    for f in sorted(fractions):
        if not all((f, m, s) in runs for m in METHODS for s in seeds):
            continue
        ours = {k: [test(f, "feedback", s, k) for s in seeds] for k in ("ece", "nll")}
        picks = [pick_fixed(f, s) for s in seeds]
        print(f"\n{round(f * 100):g}% 数据（我们的方法最后的 p：" +
              " ".join(f"{runs[(f, 'feedback', s)]['test']['final_p']:.2f}" for s in seeds) + "）")
        best = {k: [test(f, m, s, k) for m, s in zip(picks, seeds)] for k in ("ece", "nll")}
        line(f"验证集挑出的固定 p（{'/'.join(sorted(set(FIXED_P[m] and str(FIXED_P[m]) for m in picks)))}）", ours, best)
        for m in ["none", "fixed_0.1", "fixed", "fixed_0.5", "linear", "exp", "decreasing", "concrete"]:
            line(LABELS[m], ours, {k: [test(f, m, s, k) for s in seeds] for k in ("ece", "nll")})


def plot_by_data_size(out, fractions, methods, seeds):
    """汇总图：横轴是数据量，纵轴是测试 ECE / NLL（方式 (c)），每个方法一条线，误差线 = 种子间标准差。"""
    runs = {(r["info"]["fraction"], r["info"]["method"], r["info"]["seed"]): r for r in load_runs(out)}
    fracs = sorted(fractions)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, title in [(axes[0], "ece", "Test ECE (MC dropout, own final p)"),
                           (axes[1], "nll", "Test NLL (MC dropout, own final p)")]:
        for i, m in enumerate(methods):
            means, stds = [], []
            for f in fracs:
                v = [(runs[(f, m, s)]["test"]["mc_p_final"] or runs[(f, m, s)]["test"]["standard"])[key]
                     for s in seeds if (f, m, s) in runs]
                means.append(np.mean(v))
                stds.append(np.std(v))
            x = np.arange(len(fracs)) + (i - len(methods) / 2) * 0.03     # 稍微错开，误差线不重叠
            bold = m in ("feedback", "concrete")
            ax.errorbar(x, means, yerr=stds, color=COLORS[m], lw=2.5 if bold else 1.6, marker="o",
                        ms=6 if bold else 4, capsize=3, label=LABELS[m])
        ax.set_xticks(range(len(fracs)), [f"{round(f * 100):g}%" for f in fracs])
        ax.set_xlabel("Training data")
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"Calibration vs. training-set size (mean ± std over {len(seeds)} seeds)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path = f"{out}/step5_by_data_size.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"已保存: {path}")


# ---------------- 5. 试跑曲线：判断 epoch 数够不够 ----------------
COLORS = {"none": "#257de0", "fixed_0.1": "#f4a37a", "fixed": "#f47230", "fixed_0.5": "#b8460e",
          "linear": "#00b894", "exp": "#f2a600", "decreasing": "#ee7fac",
          "feedback": "#008a17", "concrete": "#6a4ce2"}


def plot_runs(out, fractions, methods, seed=0):
    """每行一种数据量，四列：训练损失、验证集准确率、验证集 NLL、p。看它们在第几个 epoch 变平。"""
    results = {(r["info"]["fraction"], r["info"]["method"]): r for r in load_runs(out)
               if r["info"]["seed"] == seed}
    fracs = [f for f in fractions if any((f, m) in results for m in methods)]
    if not fracs:
        print("还没有可以画图的结果")
        return
    panels = [("train_loss", "Training loss"), ("val_acc", "Validation accuracy (MC)"),
              ("val_nll", "Validation NLL (MC)"), ("p", "Dropout rate p")]
    fig, axes = plt.subplots(len(fracs), 4, figsize=(17, 3.6 * len(fracs)), squeeze=False)
    for row, f in zip(axes, fracs):
        for ax, (key, title) in zip(row, panels):
            for m in methods:
                if (f, m) not in results:
                    continue
                h = [r for r in results[(f, m)]["history"] if key in r]
                ep = [r["epoch"] for r in h]
                if key == "p" and m == "concrete":
                    ax.plot(ep, [r["p1"] for r in h], color=COLORS[m], lw=2, marker="o", ms=2, label=f"{LABELS[m]} p1")
                    ax.plot(ep, [r["p2"] for r in h], color=COLORS[m], lw=2, ls="--", marker="o", ms=2,
                            label=f"{LABELS[m]} p2")
                else:
                    ax.plot(ep, [r[key] for r in h], color=COLORS[m], lw=2, marker="o", ms=2, label=LABELS[m])
            ax.set_title(f"{round(f * 100):g}% data · {title}", fontsize=10.5, loc="left")
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.25)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles, labels = [], []
    for ax in axes.flat:                          # 合并所有小图的图例，去掉重复
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False, fontsize=10)
    fig.suptitle(f"Training curves (seed {seed}): when do they flatten?", fontsize=12, x=0.01, ha="left")
    legend_rows = -(-len(labels) // 5)                  # 图例有几行（向上取整）
    fig.tight_layout(rect=(0, (0.35 * legend_rows + 0.3) / fig.get_figheight(), 1, 1))
    path = f"{out}/curves_seed{seed}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"已保存: {path}")


# ---------------- 6. 执行 ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Step 5：批量正式运行")
    ap.add_argument("--pilot", action="store_true", help="试跑：3 个方法 × 3 种数据量 × 种子 0，epoch 数较长")
    ap.add_argument("--fractions", type=float, nargs="+", help="只跑这些数据量，例如 0.1 0.01")
    ap.add_argument("--methods", nargs="+", choices=METHODS, help="只跑这些方法")
    ap.add_argument("--seeds", type=int, nargs="+", help="只跑这些种子")
    ap.add_argument("--epochs", type=int, help="所有数据量都用这个 epoch 数（一般不需要）")
    ap.add_argument("--out", help="结果文件夹")
    ap.add_argument("--status", action="store_true", help="只看进度")
    ap.add_argument("--summary", action="store_true", help="只打印汇总表")
    ap.add_argument("--plot", action="store_true", help="只画训练曲线")
    ap.add_argument("--analysis", action="store_true", help="汇总表 + 成对比较 + 按数据量的汇总图")
    args = ap.parse_args()

    out = args.out or (PILOT_OUT if args.pilot else OUT)
    fractions = args.fractions or FRACTIONS
    methods = args.methods or (PILOT_METHODS if args.pilot else METHODS)
    seeds = args.seeds or ([0] if args.pilot else SEEDS)
    epochs = dict(PILOT_EPOCHS if args.pilot else EPOCHS)
    if args.epochs:
        epochs = {f: args.epochs for f in fractions}

    if args.status:
        print_status(out, fractions, methods, seeds)
    elif args.summary:
        print_summary(out, fractions, methods)
    elif args.plot:
        plot_runs(out, fractions, methods)
    elif args.analysis:
        print_summary(out, fractions, methods)
        print_comparisons(out, fractions, seeds)
        plot_by_data_size(out, fractions, methods, seeds)
        plot_runs(out, sorted(fractions), methods)
    else:
        os.makedirs(out, exist_ok=True)
        run_batch(out, fractions, methods, seeds, epochs)
