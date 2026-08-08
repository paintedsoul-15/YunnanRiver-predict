# Yunnan RiverPredict 公开发布版

本仓库公开发布用于河网水位预测的最终 ACST-GT 模型。

发布的模型是内部项目中确定的最佳固定版本，包括：

- 历史闸门 FiLM，采用 `residual_identity` 模式
- `HydraulicTimeStepGraphConv` 水动力时间步图卷积
- graph-first flatten Transformer
- 简单的加性未来解码器

本仓库支持：

- 加载已发布模型参数进行推理
- 使用准备好的受限数据包评估模型
- 使用本地准备的 `dynamic_dataset.npz` 数据包重新训练相同的最终模型结构

仓库不包含真实的运行原始数据。

## 项目结构

```text
yunnan-riverpredict-public/
├── LICENSE
├── README.md
├── .gitignore
├── acst_gt_best_model.py
├── best_model.pth
├── dataset.py
├── edge_dist.npy
├── edge_index.npy
├── evaluate.py
├── model_config.json
├── predict.py
├── preprocessing_metadata.json
├── requirements.txt
├── scalers.pkl
├── smoke_test.py
├── static_R.npy
├── train.py
├── trainer.py
├── configs/
│   ├── evaluate_default.json
│   └── train_default.json
├── data/
│   └── README.md
└── examples/
    ├── future_example.csv
    └── history_example.csv
```

## 项目用途与最终模型

模型根据以下信息预测河网中全部断面的未来水位：

- 历史断面水位
- 历史断面流速
- 历史闸门状态
- 历史外边界水位
- 已知的未来闸门状态
- 已知的未来外边界水位

当前发布的模型预测：

- `210` 个目标断面
- `288` 个未来时间步
- 每个时间步 `5 min`

因此，单次推理输出未来 `24 h` 的全部断面水位轨迹。

## Python 环境与安装

建议使用 Python `3.10+`。

安装依赖：

```bash
pip install -r requirements.txt
```

CPU/GPU 说明：

- 推理支持 CPU 和 GPU。
- smoke test 使用 CPU。
- 训练过程使用 GPU 会明显更快；未检测到 GPU 时会回退到 CPU。

## 数据准备

本仓库仅发布模型代码、推理所需资产和训练/评估入口，不附带真实原始数据、受限处理数据、实验日志或历史内部结果。

重新训练或评估需要准备一个具有相应使用权限的数据包，并通过 `--data-dir` 指定其路径。

数据包应包含：

```text
/path/to/private-data-bundle/
├── dynamic_dataset.npz
├── edge_dist.npy
├── edge_index.npy
├── preprocessing_metadata.json
├── scalers.pkl
└── static_R.npy
```

详细要求请参考[data/README.md](data/README.md)。

## 推理输入格式

`predict.py` 接收两个 CSV 文件。

### 1. `history` 历史输入

数据形状：

- `288` 行
- `429` 列

列顺序如下：

1. `preprocessing_metadata.json["water_level_cols"]` 中的全部列
2. `preprocessing_metadata.json["flow_velocity_cols"]` 中的全部列
3. `preprocessing_metadata.json["gate_level_cols"]` 中的全部列
4. `preprocessing_metadata.json["boundary_col"]` 指定的边界列

当前边界列为：

- `WaterLevel_wusongkou`

完整列顺序可参考[examples/history_example.csv](examples/history_example.csv)。

### 2. `future` 未来输入

数据形状：

- `288` 行
- `9` 列

列顺序如下：

1. `preprocessing_metadata.json["boundary_col"]` 指定的边界列
2. `preprocessing_metadata.json["gate_level_cols"]` 中的全部列

完整列顺序可参考[examples/future_example.csv](examples/future_example.csv)。

## 训练

发布的 `train.py` 提供固定 ACST-GT 最终模型结构的训练入口。

训练配置：

- 损失函数：`MSELoss`
- 优化器：`Adam`
- 学习率策略：固定学习率，最终训练路径不使用学习率调度器
- 随机种子：通过 `--seed` 配置，默认值为 `42`
- 模型保存：保存验证集损失最优的 `state_dict`

训练示例：

```bash
python train.py \
  --data-dir /path/to/private-data-bundle \
  --output-dir outputs/acst_gt_best_seed42 \
  --epochs 50 \
  --batch-size 64 \
  --seed 42
```

训练输出包括：

- `best_model.pth`
- `model_config.json`
- `train_config.json`
- `run_metadata.json`
- `train_losses.npy`
- `val_losses.npy`

训练脚本还会将 `predict.py` 所需的标准化器和图结构文件复制到输出目录，使训练所得模型可以直接用于推理。

## 推理

在仓库根目录执行：

```bash
python predict.py \
  --checkpoint-dir . \
  --history-csv examples/history_example.csv \
  --future-csv examples/future_example.csv \
  --output-csv outputs/sample_predictions.csv
```

示例输入为人工生成的示例数据，仅用于验证代码和输入格式，不代表真实运行数据。

## 评估

`evaluate.py` 使用本地准备的受限 `dynamic_dataset.npz` 数据包评估模型。

```bash
python evaluate.py \
  --data-dir /path/to/private-data-bundle \
  --checkpoint-dir . \
  --dataset-type test \
  --horizons 36 72 144 \
  --output-dir outputs/eval_test
```

评估结果保存在：

```text
outputs/eval_test/prefix_metrics.csv
```

## 模型参数与必要资产

已发布的模型参数和运行资产包括：

- [best_model.pth](best_model.pth)：训练好的模型参数
- [model_config.json](model_config.json)：模型超参数
- [scalers.pkl](scalers.pkl)：数据标准化器
- [static_R.npy](static_R.npy)：节点静态敏感矩阵
- [edge_index.npy](edge_index.npy)：图边索引
- [edge_dist.npy](edge_dist.npy)：图边距离特征
- [preprocessing_metadata.json](preprocessing_metadata.json)：输入列和元数据

## 输出格式、时间步和单位

推理输出为 CSV 文件：

- 每行对应一个未来时间步
- `step_5min` 从 `1` 到 `288`
- 其余列为全部目标断面的预测水位

单位说明：

- 水位：米
- 时间步：`5 min`

除保留的元数据和标准化器外，本仓库不重新定义原始辅助特征的全部业务单位。

## 是否支持重新训练

支持。运行训练流程需要准备文档中所述的、与模型配置相匹配的预处理数据包。

受数据使用范围限制，本仓库仅发布必要的代码和模型资产，不包含：

- 原始数据
- 未公开的清洗后 CSV 文件
- 未公开的数据集构建产物
- 内部实验日志

## 数据发布范围

原项目包含真实的水文运行数据，以及与特定部署环境相关的派生资产。

受数据授权范围和部署环境限制，相关材料未纳入本仓库。这些材料可能包含：

- 敏感的运行观测数据
- 站点标识信息
- 派生工程拓扑
- 特定业务的数据预处理规则

## 派生资产说明

以下文件属于模型运行所需的派生资产，可能包含部署环境相关的信息：

- `preprocessing_metadata.json`
- `static_R.npy`
- `edge_index.npy`
- `edge_dist.npy`

其中：

- `preprocessing_metadata.json` 包含断面和闸门标识
- `static_R.npy`、`edge_index.npy` 和 `edge_dist.npy` 编码了派生的结构先验和图关系

这些文件是当前发布模型运行所必需的，其适用的发布范围取决于相关数据授权和部署环境要求。

## 最小验证

执行：

```bash
python smoke_test.py
```

smoke test 会检查：

1. 模型可以初始化
2. 已发布模型参数可以加载
3. `predict.py` 可以使用人工数据运行
4. 输出形状正确
5. 运行不依赖原始数据路径

## 许可证

本仓库当前使用 [MIT License](LICENSE)。

如果所在单位或项目要求其他开源许可证或内部发布许可，请在正式发布前替换许可证文件。

## 引用

如果使用本仓库，请引用对应论文和本仓库版本。

以下 BibTeX 为占位模板，正式发布版本应替换为对应的作者、论文和仓库信息：

```bibtex
@misc{yunnan_riverpredict_acstgt,
  title  = {Yunnan RiverPredict Public Release},
  author = {Replace with official author list},
  year   = {2026},
  note   = {Replace with the official paper or repository citation}
}
```

## 模型局限性

- 模型针对特定河网设计，不应直接假设可以迁移到其他流域。
- 输入必须严格遵循文档规定的列顺序。
- 推理时必须提供未来闸门状态和边界条件。
- 如果缺少原始数据和完整预处理流程，研究环境中的性能结果可能无法完全复现。
