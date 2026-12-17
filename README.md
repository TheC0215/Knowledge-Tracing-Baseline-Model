# Knowledge Tracing Baseline

知识追踪（Knowledge Tracing）基线仓库：统一的数据预处理流程 + pyKT 风格的多种经典深度知识追踪基线模型的五折交叉验证。

- `preprocessdata.py`：数据集清洗、划分、编码，输出标准格式的序列文件
- `other model/main_baseline.py`：统一入口，运行对应基线模型
- `data/`：存放原始数据集与预处理产物

## 支持的模型

模型实现对齐 [pyKT](https://pykt.org/)（`pykt/models/` 的 qid 版），接口适配本仓库的数据格式。

| 模型 | 论文 | 会议/年份 |
| ---- | ---- | --------- |
| DKT | Deep Knowledge Tracing | NIPS 2015 |
| DKVMN | Dynamic Key-Value Memory Networks for Knowledge Tracing | WWW 2017 |
| SAKT | A Self-Attentive Model for Knowledge Tracing | EDM 2019 |
| GKT | Graph-based Knowledge Tracing: Modeling Student Proficiency Using Graph Neural Network | WWW 2019 |
| AKT | Context-Aware Attentive Knowledge Tracing | KDD 2020 |
| simpleKT | simpleKT: A Simple But Tough-to-Beat Baseline for Knowledge Tracing | ICLR 2023 |
| UKT | Uncertainty-aware Knowledge Tracing | AAAI 2025 |
| DyGKT | Dynamic Graph based Knowledge Tracing（动态图 KT） | 2024 |
| RIGL | A Unified Reciprocal Approach for Tracing the Independent and Group Learning Processes | KDD 2024 |
| CoKT | Improving Knowledge Tracing with Collaborative Information | WSDM 2022 |
| CoSKT | Collaborative Self-supervised Learning for Knowledge Tracing | IEEE TLT 2024 |

## 目录结构

```
Knowledge Tracing Baseline/
├── preprocessdata.py        # 数据预处理主脚本
├── data/                    # 数据集目录
│   ├── assist09/            # ASSISTments 2009-2010（原始 CSV 放这里）
│   ├── assist12/            # ASSISTments 2012-2013
│   └── NeurIPS 2020/        # NeurIPS 2020 Education Challenge（Task 3&4）
└── other model/             # 模型实现与训练入口
    ├── main_baseline.py     # 训练主脚本（五折交叉验证）
    ├── run.py               # 单 epoch 训练/评估
    ├── load_data.py         # 数据加载器
    ├── utils.py             # 公共工具函数
    ├── dkt.py               # 各模型实现
    ├── dkvmn.py
    ├── akt.py
    ├── sakt.py
    ├── gkt.py
    ├── simplekt.py
    ├── ukt.py
    ├── dygkt.py             # 新增：DyGKT（动态图 KT）
    ├── rigl.py              # 新增：RIGL（KDD'24，单分支+虚拟组移植）
    ├── cokt.py              # 新增：CoKT（WSDM'22，同伴协作信息）
    ├── coskt.py             # 新增：CoSKT（IEEE TLT'24，协作自监督）
    ├── eval_coldstart.py    # 新增：五折合并冷启动评测
    └── smoke_test.py        # 新增：四个新模型的形状/反向冒烟测试
```

## 环境依赖

- Python 3.8+
- numpy、pandas、scikit-learn、tqdm
- PyTorch（支持 CPU / CUDA）

```bash
pip install numpy pandas scikit-learn tqdm torch
```

## 快速开始

### 1. 准备数据集

把原始 CSV 放入对应的 `data/<数据集>/` 目录：

| 目录 | 需要的文件 | 数据来源 |
| ---- | ---------- | -------- |
| `data/assist09/` | `skill_builder_data_corrected_collapsed.csv` | [ASSISTments 2009-2010 skill builder 数据](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) |
| `data/assist12/` | `2012-2013-data-with-predictions-4-final.csv` | [ASSISTments 2012-2013 school data with affect](https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect) |
| `data/NeurIPS 2020/` | `train_task_3_4.csv`、`question_metadata_task_3_4.csv` | [NeurIPS 2020 Education Challenge](https://competitions.codalab.org/competitions/25449) 官方下载：[data.zip](https://dqanonymousdata.blob.core.windows.net/neurips-public/data.zip) |

### 2. 数据预处理

在 `preprocessdata.py` 中设置 `dataname`（`"assist09"` / `"assist12"` / `"NeurIPS 2020"`），然后运行：

```bash
python preprocessdata.py
```

脚本依次完成：清洗（去重、排序、移除空技能/脚手架题目）→ 按学生 8:2 划分训练/测试集 → 编码题目/技能 → 训练学生随机分 5 折 → 构建题目-技能映射 → 生成序列文件（超长会话按 `MAX_SEQ=200` 切段）。

在 `data/<数据集>/` 下生成：

| 文件 | 说明 |
| ---- | ---- |
| `ques_skill.csv` | 题目→技能映射（两列：`ques,skill`） |
| `train_question.txt` / `test_question.txt` | 题目序列（3 行块：长度 / 题目 / 作答） |
| `train_skill.txt` / `test_skill.txt` | 技能序列（3 行块：长度 / 技能 / 作答） |
| `train_fold.txt` | 每个训练块对应的折号（与训练文件逐块对齐） |

### 3. 训练与评估

```bash
cd "other model"
python main_baseline.py --model_name gkt --dataset assist09 --n_folds 5
```

参数：

| 参数 | 说明 |
| ---- | ---- |
| `--model_name` | 模型名，必填：`dkt` / `dkvmn` / `akt` / `sakt` / `simplekt` / `ukt` / `gkt` / `dygkt` / `rigl` / `cokt` / `coskt` |
| `--dataset` | 数据集：`assist09`（默认）/ `assist12` / `NeurIPS 2020` |
| `--n_folds` | 交叉验证折数，默认 5 |
| `--epochs` | 每折最大轮数，默认 200 |
| `--patience` | 验证 AUC 早停耐心值，默认 10 |
| `--lr` / `--batch_size` / `--dropout` | 覆盖注册表里的超参（默认 None = 用注册表值），调参用 |
| `--only_folds` | 只跑指定折（如 `0` 或 `0,1`），快速调参用；默认跑满 `n_folds` 折 |
| `--graph_mode` | 仅 RIGL：`proto`（默认）/ `peer` / `group` / `none` |

训练 CoKT / CoSKT 的示例：

```bash
python main_baseline.py --model_name cokt  --dataset assist09 --n_folds 5
python main_baseline.py --model_name coskt --dataset assist09 --n_folds 5
```

各模型的超参与学习率（与对应论文脚本对齐）：

| 模型 | 学习率 | batch_size |
| ---- | ------ | ---------- |
| DKT | 1e-3 | 256 (assist12是32) |
| DKVMN | 1e-3 | 256 |
| AKT | 1e-4 | 64 |
| SAKT | 1e-3 | 256 |
| simpleKT | 1e-4 | 256 |
| UKT | 1e-4 | 256 |
| GKT | 1e-2 | 16 |
| DyGKT | 1e-3 | 64 |
| RIGL | 1e-4 | 64 |
| CoKT | 1e-3 | 128 |
| CoSKT | 1e-3 | 128 |

CoKT / CoSKT 的其余超参写在 `main_baseline.py` 的 `MODELS` 注册表里：
CoKT 用 `dim=48, n_layer=1, heads=4, dropout=0.0, peer_topk=10, peer_bank_size=1024`；
CoSKT 用 `hidden_dim=80, num_heads=8, peer_topk=18, peer_bank_size=1024, cl_weight=0.1, temperature=0.4`。
两者原论文的 batch 分别为 6 / 16（面向 mini_data），本仓库在完整数据集上改用 128 摊薄逐时间步 Python 开销。

训练结束后，在 `other model/` 下输出：

- `{模型}_{数据集}_results.txt`：总体 AUC/ACC（各折平均）与逐折 AUC
- `{模型}_{数据集}_{折号}_model.pkl`：每折最优 checkpoint（按验证 AUC 选择）

## 新增模型的移植说明

`dygkt.py` / `rigl.py` / `cokt.py` / `coskt.py` 都是从各自论文官方仓库移植而来，接口与本框架其它
模型完全一致（`forward(last_problem, last_ans, next_problem, next_ans) -> (P, None)`），
训练协议、五折划分、早停规则与既有基线完全相同，因此指标可直接横向比较。

| 模型 | 官方仓库 | 保留的核心机制 | 必须做的适配 |
| ---- | -------- | -------------- | ------------ |
| DyGKT | DyGKT-main | 双衰减时间编码、节点/边/时间/结构投影、GRU 更新器、Merge 预测头 | 无真实时间戳/学生 ID → 时序图邻居限定在会话内，时间戳换成位置间隔 |
| RIGL | RIGL-main | reciprocal 嵌入（组上下文 ↔ 学生）、时序 transformer、bias-aware 对比学习；组-学生/学生-学生图作为可切换分支保留 | 无 group 数据 → 用 K 个可学习"组原型"代替真实小组序列（`graph_mode='proto'`，默认）；移除 torch_geometric（GCN 手写） |
| CoKT | CoKT-main | 题目表示 = 知识点均值嵌入 + 题目嵌入；同伴 / 自身双方向多头注意力按可学习权重融合；GRU 更新状态、用更新前状态预测以保持因果 | 原依赖 Elasticsearch 做同伴检索 → 改为训练期在线环形状态库；检索分数 = 隐藏相似度 + 知识点相似度 + 同题匹配；用「首个真实题目 id」作排除签名，避免未来答案泄漏 |
| CoSKT | lucky7-code/CoSKT | LSTM 个体状态 + 相似学生 top-k 检索 + 多头注意力聚合共性状态与期望作答 + SimCLR 一致性（温度 0.4）+ 门控融合预测 | 原依赖离线 pickle 相似学生邻接表 → 改为训练期在线环形状态库；Jaccard overlap 用「历史题嵌入均值 + 当前题嵌入 + 状态」相似度近似；题目级 logits 改为二分类答对概率 |

CoKT 与 CoSKT 同属「协作式知识追踪」：都从其他学生的作答经历中检索同伴信息来辅助当前学生预测。
两者都用训练期在线状态库替代原论文的离线检索——每个训练 batch 前向时缓存**因果状态**
（只用到 t 时刻及之前的作答），`optimizer.step()` 后由 `update_peer_bank()` 写入环形 buffer；
验证/测试阶段只读不写，因此不会把验证/测试答案泄漏进模型。状态库及指针都注册为 buffer，
随 checkpoint 保存/加载，保证 `main_baseline.py` 的最佳模型选择与 `eval_coldstart.py` 口径一致。
两者都依赖 `ques_skill.csv` 构建题目-技能隶属矩阵（`build_model()` 中对 `cokt`/`coskt` 与
`dygkt`/`rigl` 走同一分支）。

RIGL 的 group 分支有三种模式（`--graph_mode`）：`proto`（默认，可学习组原型）、
`peer`（把一个 batch 当虚拟组 + 学生 top-k 图）、`group`（只有组节点）、`none`（无图）。
在 assist09 第 0 折上实测（40 epoch，其余超参相同）：`proto` ≈ 0.724 > `none` ≈ 0.711 >
`peer` ≈ 0.66 —— 随机 batch 组队会把别人的作答流混进当前学生的表达，等于注入噪声，
所以默认用 `proto`。

RIGL 与 CoSKT 的对比损失通过 `model.aux_loss` 交给 `run.py` 汇总（对其它模型无影响）；
CoKT / CoSKT 的状态库写入通过 `update_peer_bank()` 钩子完成。`run.py` 的改动是纯增量的：
只在模型具有对应属性/方法时才叠加损失或调用钩子，不影响其余基线。

冒烟测试（随机张量，验证前向/反向/形状，覆盖 dygkt / rigl / cokt / coskt）：

```bash
python smoke_test.py all          # GPU
python smoke_test.py all --cpu    # CPU
```

CoKT / CoSKT 五折训练进度与结果记录在 `other model/FULL_RESULTS.md`（截至该文件记录时 CoKT
结果仍在产出中，CoSKT 尚未列入汇总表），跑完的格式与其余模型相同。

## 训练协议

- 训练/测试按**学生** 8:2 划分，测试学生完全不参与训练
- 训练学生随机分 5 折（pyKT 风格），轮流用 4 折训练、1 折验证
- 每折最多 200 epoch，验证 AUC 连续 10 轮不涨则早停
- 序列窗口：最小 3 步、最大 200 步；梯度裁剪 15.0
- 评价指标：AUC 与 ACC（预测概率 ≥ 0.5 判为答对）
- 测试集仅在每折选出最优 checkpoint 后用于最终评测
- 新增模型沿用同一协议；DyGKT/RIGL 用 `utils.pad_lens`、CoKT/CoSKT 用
  `utils.valid_mask_from_pad` 从左侧零填充序列推断真实长度做掩码
  （题目 id 0 是合法题目，不能用 `!= 0` 计数）

## 自定义数据集

在 `preprocessdata.py` 的 `DATASET_CONFIGS` 中新增一条配置（参考注释掉的 `mydata` 模板），并把原始 CSV 放到 `data/<数据集名>/`：

- 交互表有知识点列：填写 `col_skill`
- 交互表没有知识点列：像 `NeurIPS 2020` 一样提供 `meta_file` / `meta_problem` / `meta_skill` 指向题目元数据表

同时在 `main_baseline.py` 的 `mp2path` 中注册该数据集的输出路径。

## 致谢

模型实现基于 [pyKT](https://github.com/pykt-team/pykt-toolkit)（MIT License）移植，数据预处理与训练框架参考 pyKT 的公共脚本。

## License

本项目采用 [MIT License](LICENSE.md)。
