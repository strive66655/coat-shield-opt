# coat-shield-opt

涂层屏蔽方案代理模型训练与 NSGA-II 多目标优化项目。

当前流程：

```text
data.xlsx
-> data/electron_spectrum.csv, data/proton_spectrum.csv
-> 训练 ResidualMLP 代理模型
-> 使用 NSGA-II 搜索 B4C/W 涂层厚度方案
```

## 项目结构

```text
configs/
  config_electron.yaml        # 电子能谱代理模型训练配置
  config_proton.yaml          # 质子能谱代理模型训练配置

data/
  electron_spectrum.csv       # 电子能谱训练数据
  proton_spectrum.csv         # 质子能谱训练数据

src/
  train/train.py              # 代理模型训练入口
  nsga2_optimize.py           # NSGA-II 优化入口
  models/residual_model.py    # ResidualMLP 模型
  utils/core.py               # NSGA-II 优化核心逻辑
```

## 训练代理模型

训练电子模型：

```powershell
conda run -n ML python src\train\train.py --config configs\config_electron.yaml
```

训练质子模型：

```powershell
conda run -n ML python src\train\train.py --config configs\config_proton.yaml
```

训练输出：

```text
experiments/surrogate_mlp_electron_spectrum/
experiments/surrogate_mlp_proton_spectrum/
```

主要文件：

```text
models/*_improvement_surrogate.pth   # 训练好的代理模型
surrogate_metrics.csv                # MAE、R2 等指标
used_dataset.csv                     # 实际用于训练的数据
plots/                               # 预测图和 loss 曲线
```

## NSGA-II 多目标优化

推荐同时优化电子和质子模型：

```powershell
conda run -n ML python src\nsga2_optimize.py --run_suite --optimization_case both
```

快速测试：

```powershell
conda run -n ML python src\nsga2_optimize.py --run_suite --zno_values "50" --pop_size 10 --n_gen 2 --output_dir experiments\_smoke_nsga2_spectrum_suite
```

正式运行示例：

```powershell
conda run -n ML python src\nsga2_optimize.py `
  --run_suite `
  --optimization_case both `
  --zno_values "50,100,150,200" `
  --pop_size 100 `
  --n_gen 200 `
  --output_dir experiments\nsga2_spectrum_optimization
```

默认输出目录：

```text
experiments/nsga2_spectrum_optimization/
  electron_spectrum/
    constrained_best/
    min_cost_at_50pct/
  proton_spectrum/
    constrained_best/
    min_cost_at_50pct/
```

## 优化思路

当前优化时固定：

```text
Al = 300 um
ZnO = 指定值，例如 50/100/150/200 um
```

NSGA-II 搜索：

```text
B4C_thickness_um
W_thickness_um
```

三个优化目标：

```text
1. 最小化 total_areal_density_g_cm2
2. 最小化 coating_thickness_um
3. 最大化 selected_energy_improvement
```

代码中 NSGA-II 默认做最小化，所以第三项实际写成：

```text
-selected_energy_improvement
```

这里没有加权求和。优化阶段输出的是 Pareto 候选解，后续推荐方案只是按工程偏好排序。

## 两种优化模式

### constrained_best

含义：在硬约束内，优先找屏蔽提升更高的方案。

硬约束：

```text
coating_thickness_um <= 500
coating_mass_increase_ratio <= 0.15
```

排序方式：

```text
1. is_feasible 为 True
2. selected_energy_improvement 越高越好
3. total_areal_density_g_cm2 越低越好
4. coating_thickness_um 越低越好
```

### min_cost_at_50pct

含义：先满足提升率不低于 50%，再优先找更轻、更薄的方案。

约束：

```text
selected_energy_improvement >= 0.5
```

排序方式：

```text
1. is_feasible 为 True
2. total_areal_density_g_cm2 越低越好
3. coating_thickness_um 越低越好
4. selected_energy_improvement 越高越好
```

## 常用参数

```text
--run_suite
  同时运行 electron_spectrum 和 proton_spectrum 两个模型。

--optimization_case
  constrained_best、min_cost_at_50pct 或 both。

--zno_values
  固定 ZnO 厚度列表，例如 "50,100,150,200"。

--pop_size
  NSGA-II 种群大小，默认 100。

--n_gen
  NSGA-II 迭代代数，默认 200。

--max_coating_thickness_um
  涂层总厚度上限，默认 500。

--max_coating_mass_increase_ratio
  相对基准结构的最大增重比例，默认 0.15。

--target_improvement
  min_cost_at_50pct 模式下的最低提升率，默认 0.5。

--save_all_candidates
  保存完整 Pareto 候选和可行候选 CSV。
```

## 增重比例

`coating_mass_increase_ratio` 的计算方式：

```text
base = Al(300 um) + ZnO(100 um) 的基准面密度
total = 当前 Al + B4C + W + ZnO 的总面密度

coating_mass_increase_ratio = (total - base) / base
```

因此：

```text
coating_mass_increase_ratio <= 0.15
```

表示当前方案总面密度相对基准结构增重不超过 15%。

## 注意

代理模型只在接近训练数据分布的区域内更可靠。NSGA-II 输出的是候选方案，正式推荐前应结合仿真或实验复核。
