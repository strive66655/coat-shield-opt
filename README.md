# Coat Shield Optimization

基于 **ResidualMLP 代理模型**与 **NSGA-II 多目标优化**的复合涂层屏蔽方案搜索工具。

项目使用 Geant4 仿真数据训练电子/质子能谱代理模型，并在给定工程约束下搜索 B₄C、W、ZnO 等材料的厚度组合，从屏蔽效果、面密度和涂层厚度之间寻找 Pareto 最优解。

## 功能概览

- 分别训练电子能谱与质子能谱代理模型
- 使用 ResidualMLP 快速预测不同涂层组合的屏蔽提升率
- 使用 NSGA-II 搜索 Pareto 候选方案
- 支持增重、总厚度和最低提升率等工程约束
- 提供“性能优先”和“成本优先”两种推荐模式
- 自动保存模型、指标、图表与优化结果

## 项目结构

```text
coat-shield-opt/
├── configs/
│   ├── config_electron.yaml       # 电子能谱训练配置
│   └── config_proton.yaml         # 质子能谱训练配置
├── data/
│   ├── data.xlsx      # 原始训练数据
│   ├── electron_spectrum.csv      # 电子能谱训练数据
│   └── proton_spectrum.csv        # 质子能谱训练数据
    
├── src/
│   ├── models/
│   │   └── residual_model.py      # ResidualMLP 模型
│   ├── train/
│   │   └── train.py               # 模型训练入口
│   ├── utils/
│   │   ├── core.py                # NSGA-II 核心逻辑
│   │   ├── dataset.py             # 数据加载与预处理
│   │   └── metrics.py             # 模型评估指标
│   └── nsga2_optimize.py          # 多目标优化入口
├── requirements.txt
└── README.md
```

## 环境准备

推荐使用 Conda 创建独立的 Python 3.10 环境：

```powershell
conda create -n coat-shield-opt python=3.10 -y
conda activate coat-shield-opt
python -m pip install --upgrade pip
pip install -r requirements.txt
```

开始前请确认训练数据位于 `data/` 目录，且字段名称与对应 YAML 配置一致。

## 快速开始

### 1. 训练代理模型

训练电子能谱模型：

```powershell
python src\train\train.py --config configs\config_electron.yaml
```

训练质子能谱模型：

```powershell
python src\train\train.py --config configs\config_proton.yaml
```

训练结果默认写入：

```text
experiments/
├── surrogate_mlp_electron_spectrum/
└── surrogate_mlp_proton_spectrum/
```

每个实验目录通常包含：

| 文件或目录 | 说明 |
| --- | --- |
| `models/*_improvement_surrogate.pth` | 训练后的代理模型及其元数据 |
| `surrogate_metrics.csv` | MAE、R² 等评估指标 |
| `used_dataset.csv` | 实际参与训练的数据 |
| `plots/` | 预测结果与损失曲线 |

### 2. 运行多目标优化

同时优化电子和质子模型：

```powershell
python src\nsga2_optimize.py --run_suite --optimization_case both
```

建议先使用小种群和少量迭代进行冒烟测试：

```powershell
python src\nsga2_optimize.py `
  --run_suite `
  --zno_values "50" `
  --pop_size 10 `
  --n_gen 2 `
  --output_dir experiments\_smoke_nsga2_spectrum_suite
```

正式运行示例：

```powershell
python src\nsga2_optimize.py `
  --run_suite `
  --optimization_case both `
  --zno_values "50,100,150,200" `
  --pop_size 100 `
  --n_gen 200 `
  --output_dir experiments\nsga2_spectrum_optimization
```

默认输出结构：

```text
experiments/nsga2_spectrum_optimization/
├── electron_spectrum/
│   ├── constrained_best/
│   └── min_cost_at_50pct/
└── proton_spectrum/
    ├── constrained_best/
    └── min_cost_at_50pct/
```

## 推荐模式

### 1. 性能优先模式

在满足硬约束的方案中优先选择屏蔽提升率更高的方案。

默认约束：

- 涂层总厚度不超过 500 μm
- 相对基准结构的增重比例不超过 15%

排序优先级：可行性 → 提升率降序 → 面密度升序 → 涂层厚度升序。

### 2. 成本优先模式

先满足最低提升率，再优先选择更轻、更薄的方案。

默认约束：

- 屏蔽提升率不低于 50%

排序优先级：可行性 → 面密度升序 → 涂层厚度升序 → 提升率降序。

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--run_suite` | 关闭 | 同时运行电子和质子模型 |
| `--optimization_case` | `both` | 使用 `constrained_best`、`min_cost_at_50pct` 或 `both` |
| `--zno_values` | `50,100,150,200` | 固定 ZnO 厚度列表，单位为 μm |
| `--al_thickness_um` | `300` | 固定 Al 厚度，单位为 μm |
| `--pop_size` | `100` | NSGA-II 种群大小 |
| `--n_gen` | `200` | NSGA-II 迭代代数 |
| `--seed` | `42` | 随机种子 |
| `--max_coating_thickness_um` | `500` | 最大涂层总厚度 |
| `--max_coating_mass_increase_ratio` | `0.15` | 相对基准结构的最大增重比例 |
| `--target_improvement` | `0.5` | 成本优先模式的最低提升率 |
| `--b4c_bounds` | 自动推断 | B₄C 厚度搜索范围 |
| `--w_bounds` | 自动推断 | W 厚度搜索范围 |
| `--domain_margin_um` | `0` | 训练数据域边界扩展量 |
| `--save_all_candidates` | 关闭 | 保存全部 Pareto 与可行候选 CSV |

完整参数可通过以下命令查看：

```powershell
python src\nsga2_optimize.py --help
```

## 配置说明

训练超参数、输入特征、目标字段和输出选项均在 `configs/*.yaml` 中配置。修改配置时请特别确认：

- `data.file_path` 指向有效的 CSV 文件
- `features.input_cols` 与数据列名一致
- `target.model_tasks[].output_cols` 与预测目标列一致
- 模型输出目录与优化阶段使用的模型路径一致

## 注意事项

- 代理模型在接近训练数据分布的区域内更可靠；外推结果需谨慎使用。
- NSGA-II 输出的是候选方案，并不等同于最终工程设计。
- 正式采用方案前，应使用 Geant4 仿真、实验或其他高保真方法复核。
- 若修改训练特征、材料参数或模型结构，请重新训练代理模型后再运行优化。

## License

本项目的许可信息见 [LICENSE](LICENSE)。
