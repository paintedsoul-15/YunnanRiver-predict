# 数据范围与准备说明

本仓库未附带真实的训练数据或评估数据。相关数据由使用者根据自身的数据权限和研究环境另行准备。

## 数据发布范围

原项目包含运行水文数据和派生工程资产，其中可能涉及河网拓扑、工程关系或站点标识信息。受数据授权范围限制，这些源文件不作为本仓库内容发布。

## 重新训练或评估所需的数据包

运行重新训练或评估流程需要一个具有相应使用权限的受限数据目录，并通过 `--data-dir` 传入：

```text
your-data-dir/
├── dynamic_dataset.npz
├── edge_dist.npy
├── edge_index.npy
├── preprocessing_metadata.json
├── scalers.pkl
└── static_R.npy
```

### 文件用途与要求

- `dynamic_dataset.npz`
  - 预处理后的动态数据集
  - 应包含以下数组：
    - `global_X`
    - `global_Cg`
    - `global_W`
    - `global_Y`
    - `train_indices`
    - `val_indices`
    - `test_indices`
    - `history_steps`
    - `future_steps`
    - `step_size`

- `scalers.pkl`
  - 已拟合的数据标准化器
  - 应包含：
    - `scaler_x`
    - `scaler_cg`
    - `scaler_w`
    - `scaler_y`

- `static_R.npy`
  - 节点级静态敏感矩阵

- `edge_index.npy`
  - 图边列表，形状为 `[2, E]`

- `edge_dist.npy`
  - 图边距离特征，形状为 `[E]`

- `preprocessing_metadata.json`
  - `predict.py` 和 `smoke_test.py` 使用的输入列顺序元数据

## 原始数据说明

以下内容不属于本公开仓库的发布范围：

- 保密的原始 Excel、CSV 或数据库文件
- 未公开的运行数据
- 未公开的运行日志
- 未脱敏的站点或工程信息

如需重新构建 `dynamic_dataset.npz`，相关预处理应在具备相应访问控制的环境中完成；生成的数据集仅用于授权范围内的训练或评估。
