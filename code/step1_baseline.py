"""
第一步：最小流程（预实验）
  在 Fashion-MNIST 上训练一个小 CNN（固定 dropout p=0.3），
  然后比较两种预测方式的准确率 / NLL / ECE：
    (a) 普通预测：测试时关闭 dropout，只预测一次
    (b) MC dropout：测试时保持 dropout 打开，预测 T=30 次取平均

运行：  .venv/bin/python step1_baseline.py

文件分两部分：
  第 0-5 节：定义（数据、模型、训练函数、预测函数、指标）。后面的 step 会直接导入这些。
  第 6 节：执行（训练、评估、保存）。只在直接运行本文件时执行，被别的文件导入时不会执行。
"""
import time
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

# ---------------- 0. 基本设置 ----------------
SEED = 0
P_DROP = 0.3      # dropout 率 p
EPOCHS = 10
BATCH = 128
T_MC = 30         # MC dropout 的采样次数
torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cpu"    # 用 CPU 保证结果可复现


# ---------------- 1. 数据 ----------------
# Fashion-MNIST: 28x28 灰度图，10 类衣物；训练 60000 张，测试 10000 张
tfm = transforms.ToTensor()
train_full = datasets.FashionMNIST("data", train=True, download=True, transform=tfm)
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=tfm)

# 从训练集中划出 5000 张作为验证集（以后给温度缩放和我们的新方法用）
g = torch.Generator().manual_seed(SEED)
train_set, val_set = torch.utils.data.random_split(train_full, [55000, 5000], generator=g)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_set, batch_size=1000)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=1000)


# ---------------- 2. 模型 ----------------
class SmallCNN(nn.Module):
    """两个卷积块 + 全连接分类头。
    dropout 率 self.p 是一个普通变量，以后做“调度”时可以在每个 epoch 修改它。"""

    def __init__(self, p=0.3):
        super().__init__()
        self.p = p
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.mc = False  # True 时测试阶段也保持 dropout 打开（= MC dropout）

    def forward(self, x):
        drop = self.training or self.mc
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)          # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)          # 14 -> 7
        x = F.dropout(x.flatten(1), self.p, training=drop)  # 卷积之后的 dropout
        x = F.relu(self.fc1(x))
        x = F.dropout(x, self.p, training=drop)             # 分类层之前的 dropout
        return self.fc2(x)                                  # 输出 logits


# ---------------- 3. 训练（一个 epoch） ----------------
def train_one_epoch(model, opt, loader):
    """把 loader 里的所有训练图看一遍，返回这个 epoch 的平均训练损失。"""
    model.train()      # 训练模式：dropout 打开
    total_loss, n = 0.0, 0
    for x, y in loader:             # 每次 128 张图 x 和它们的正确答案 y
        opt.zero_grad()             # ① 清空上一批的梯度
        loss = F.cross_entropy(model(x), y)   # ② 预测并算出损失
        loss.backward()             # ③ 算出每个权重该往哪调
        opt.step()                  # ④ 更新权重
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


# ---------------- 4. 预测 ----------------
# 两种预测方法，都返回所有样本的预测概率 (N, 10) 和真实标签 (N,)

@torch.no_grad()   # 预测时不需要算梯度
def predict_standard(model, loader):
    """方法 (a) 普通预测：关闭 dropout，每张图只预测 1 次。"""
    model.eval()       # 测试模式
    model.mc = False   # dropout 关闭 → 每次预测结果都一样
    probs, labels = [], []
    for x, y in loader:
        p = F.softmax(model(x), dim=1)   # 预测 1 次，得到概率
        probs.append(p)
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def predict_mc_dropout(model, loader, T):
    """方法 (b) MC dropout：保持 dropout 打开，每张图预测 T 次，概率取平均。
    使用的 dropout 率是当前的 model.p。"""
    model.eval()
    model.mc = True    # 测试时也打开 dropout → 每次随机丢掉不同的神经元，结果不同
    probs, labels = [], []
    for x, y in loader:
        samples = []
        for _ in range(T):                          # 重复预测 T 次
            samples.append(F.softmax(model(x), dim=1))
        p = torch.stack(samples).mean(0)            # T 次的概率取平均
        probs.append(p)
        labels.append(y)
    model.mc = False   # 用完关掉开关
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


# ---------------- 5. 指标 ----------------
def ece(probs, labels, n_bins=15):
    """Expected Calibration Error：
    按置信度分成 15 个区间，每个区间里比较 平均置信度 和 实际准确率，
    差距按样本数加权平均。越小越好，0 表示完美校准。"""
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return err


def metrics(probs, labels):
    """计算 4 个指标，返回一个字典。"""
    acc = (probs.argmax(1) == labels).mean()
    nll = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
    gap = probs.max(1).mean() - acc   # 平均置信度 - 准确率；>0 表示过度自信
    return {"acc": float(acc), "nll": float(nll), "ece": float(ece(probs, labels)), "gap": float(gap)}


def report(name, probs, labels):
    """计算指标并打印一行，返回指标字典。"""
    m = metrics(probs, labels)
    print(f"{name:<22} acc {m['acc']:.4f}   NLL {m['nll']:.4f}   ECE {m['ece']:.4f}   "
          f"overconfidence gap {m['gap']:+.4f}")
    return m


# ---------------- 6. 执行：训练、评估、保存 ----------------
# 下面的代码只在直接运行 step1_baseline.py 时执行；step2 导入本文件时不会执行
if __name__ == "__main__":
    model = SmallCNN(P_DROP).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    t0 = time.time()
    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, opt, train_loader)
        print(f"epoch {epoch + 1:2d}  train loss {loss:.4f}  ({time.time() - t0:.0f}s)")

    print()
    probs_a, labels = predict_standard(model, test_loader)          # 方法 (a)
    probs_b, _ = predict_mc_dropout(model, test_loader, T=T_MC)      # 方法 (b)

    results = {
        "standard": report("Standard (dropout off)", probs_a, labels),
        "mc_dropout": report(f"MC dropout (T={T_MC})", probs_b, labels),
    }

    # 指标存成 JSON（以后画图、做表格直接读取），训练好的模型权重存成 .pt（以后不用重新训练）
    # 结果放在和 code 同级的 results/step1/ 文件夹里
    OUT = "../results/step1"
    os.makedirs(OUT, exist_ok=True)
    results["settings"] = {"seed": SEED, "p": P_DROP, "epochs": EPOCHS, "batch": BATCH, "T_mc": T_MC}
    with open(f"{OUT}/step1_results.json", "w") as f:
        json.dump(results, f, indent=2)
    torch.save(model.state_dict(), f"{OUT}/step1_model.pt")
    print(f"\n已保存: {OUT}/step1_results.json, {OUT}/step1_model.pt")
