# Dropout 调度与预测不确定性

SSY317 Advanced Probabilistic Machine Learning · Final Project

## 项目简介

训练神经网络时，dropout 率 p 通常是固定的。本项目研究**让 p 在训练过程中变化（dropout 调度）**，是否会影响 MC dropout 给出的不确定性质量，主要看校准（calibration）。

我们还提出一个新方法：**calibration-feedback dropout**。每个 epoch 结束后，在验证集上检查模型是否过度自信：过度自信就调大 p，不够自信就调小 p。

**研究问题**
- Q1：递增调度是否比固定 p 校准得更好？
- Q2：调度的方向（递增或递减）是否重要，还是只和平均 p 有关？
- Q3：结论在小数据量（1%、10%、100% 训练集）下是否会变？
- Q4：calibration-feedback dropout 能否胜过固定调度、curriculum 调度和 Concrete Dropout？做了温度缩放之后优势是否还在？
- Q5：结论在分布偏移（旋转的 Fashion-MNIST）和 OOD 输入（MNIST）下是否成立？

## 仓库结构

```
code/
  data/                 Fashion-MNIST 原始数据
  step1_baseline.py     第一步：固定 dropout + MC dropout 评估
results/
  step1/                第一步的运行输出和指标
```

## 运行环境

```bash
python3 -m venv code/.venv
code/.venv/bin/pip install torch torchvision numpy
cd code
.venv/bin/python step1_baseline.py
```

所有实验都在 CPU 上运行，以保证结果可复现。

## 进度

| 步骤 | 内容 | 状态 |
|---|---|---|
| Step 1 | 跑通最小流程：固定 p 的 CNN，比较普通预测和 MC dropout | ✅ 完成 |
| Step 2 | 各种 dropout 调度（固定、线性递增、指数递增、递减），每个 epoch 记录 p 和验证集 ECE | ⏳ |
| Step 3 | calibration-feedback dropout（我们的方法） | ⏳ |
| Step 4 | 三种数据量 × 5 个随机种子，批量运行 | ⏳ |
| Step 5 | 温度缩放、Deep Ensemble、旋转偏移、MNIST OOD | ⏳ |
| Step 6 | Concrete Dropout 基线 | ⏳ |
| Step 7 | 出图、出表，写报告 | ⏳ |

---

## Step 1：最小流程（固定 dropout）

代码：[`code/step1_baseline.py`](code/step1_baseline.py) · 结果：[`results/step1/`](results/step1/)

### 目的

在做任何调度实验之前，先确认整条流程**训练 → MC dropout 预测 → 计算校准指标**是正确的。后面的所有步骤都在这个骨架上扩展。

### 思路

1. **数据**：Fashion-MNIST，28×28 灰度图，10 类衣物。从 60000 张训练图中划出 5000 张作为验证集，剩下 55000 张用于训练。验证集这一步还没用到，是留给后面的温度缩放和我们的方法的。测试集 10000 张只用于最终评估。
2. **模型**：一个小 CNN，由两个卷积块（卷积 + ReLU + 池化）和两层全连接组成。dropout 放在两处：卷积之后、分类层之前。
3. **为后续步骤预留的设计**
   - dropout 率存在普通变量 `model.p` 里，前向传播时每次都会重新读取。所以 step2 做调度时，只要每个 epoch 修改 `model.p` 就行，模型结构不用改。
   - 开关 `model.mc`：为 True 时，测试阶段也保持 dropout 打开，也就是 MC dropout。
4. **训练**：固定 p = 0.3，Adam（lr = 1e-3），batch 128，10 个 epoch，随机种子 0。
5. **两种预测方式**
   - 普通预测：测试时关闭 dropout，每张图预测 1 次。
   - MC dropout：测试时打开 dropout，每张图预测 T = 30 次，softmax 概率取平均。
6. **指标**
   - 准确率 acc
   - NLL（负对数似然）：惩罚"自信地答错"
   - ECE（15 个区间）：置信度和实际准确率之间的差距，这是本项目最关心的指标
   - 过度自信差 gap = 平均置信度 − 准确率：大于 0 表示过度自信，小于 0 表示不够自信

### 结果

（全量训练集，1 个随机种子，CPU 训练约 7 分钟）

| 预测方式 | acc | NLL | ECE | gap |
|---|---|---|---|---|
| 普通预测（关闭 dropout） | 0.9125 | 0.2368 | **0.0072** | +0.0061 |
| MC dropout（T = 30） | 0.9118 | 0.2387 | **0.0145** | −0.0124 |

训练损失从 0.571（第 1 个 epoch）降到 0.205（第 10 个 epoch）。

### 发现

- 流程能完整跑通，准确率约 91%，符合小 CNN 在 Fashion-MNIST 上的常见水平。
- **在这个设置下，MC dropout 的校准反而更差**：ECE 是普通预测的两倍，原因是它让模型变得**不够自信**（gap < 0）。
- 可能的解释：数据量大、只训练了 10 个 epoch，模型还没开始过拟合，普通预测本身已经校准得很好。再加上 p = 0.3 的 MC dropout，就"矫枉过正"了。
- **对项目的意义**：MC dropout 并不总是更好，p 的选择很关键。p 太大会让模型不够自信，太小又起不到作用。这正是 calibration-feedback dropout 的动机：根据过度自信或不够自信的方向来自动调整 p。MC dropout 的优势预计会出现在模型过度自信的情况下，例如小数据量（Q3）和分布偏移（Q5）。

### 局限

只用了 1 个随机种子、1 个 p 值、全量数据和 10 个 epoch，所以以上只是流程检查，不是结论。正式比较在 step4 中用 5 个种子和三种数据量完成。
