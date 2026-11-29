# fiber-section-analyzer

![CI](https://github.com/seedbro-1/fiber-section-analyzer/actions/workflows/ci.yml/badge.svg)

自动化纤维截面显微图像分析工具：集成**实例分割**、**256px 区域质量门控**、**KDTree 局部密度主区 ROI 提取**、**分裂对与残片几何过滤**，以及**极值（头尾各 5 根）人工复核闭环**，一键输出逐根审计表、单视野统计汇总与可视化诊断图。

## 核心流水线

1. **图像读取与预处理（`io.py`）**：统一转为 8-bit 灰度图，支持可选极性反转（`--invert`）与局部对比度增强（`--clahe`）。
2. **实例分割（`segment.py`）**：
   - 默认 `watershed`（CLAHE + Otsu + 距离变换分水岭）：零深度学习大权重依赖，CPU 秒级运行；
   - 可选 `cellpose`（支持 Cellpose 3.x / 4.x 与自定义微调权重）：适合高密集粘连截面。
3. **区域质量门控（`quality.py`）**：
   - 默认 `physics`：在 256×256 原分辨率网格上计算拉普拉斯方差、Tenengrad 梯度与局部对比度（先做全局 `P02–P98` 归一化抵抗跨批次光照漂移），可用面积占比 `< 20%` 时整图保守拒收；
   - 可选 `cnn`：保留轻量 4 层 `TileNet` 推理接口；或 `none` 跳过门控。
4. **样品主区 ROI（`roi.py`）**：基于 `cKDTree` 统计局部纤维密度，保留成规模的纤维束团块（同时采用绝对根数与相对最大块比例双下限），剔除飘散孤立噪点。
5. **分裂对与残片过滤（`fragments.py`）**：全在像素域按中位数与鲁棒离散度（MAD）计算尺度无关判据，识别单根碎残片与疑似劈裂对（默认保守双双排除并完整审计）。
6. **统计输出与极值审核（`stats.py`）**：计算面积、圆度与等效直径均值及样本 CV%，渲染 `overlay.png`，并自动裁剪面积最小与最大的极值纤维生成 `tails_review.png` 与 `tails_review.json`。

## 5 分钟快速上手

### 安装

```bash
git clone https://github.com/seedbro-1/fiber-section-analyzer.git
cd fiber-section-analyzer
pip install -e .
```

> Gitee 镜像：https://gitee.com/seedbro/fiber-section-analyzer

如需开发测试工具（`pytest`、`ruff`）或 Cellpose 后端：

```bash
pip install -e ".[dev]"
# 可选：启用 Cellpose 或 CNN 质量门控
pip install -e ".[cellpose]"
```

### 运行单图分析

```bash
fiber-analyze run examples/sample_cross_section.png --out out
```

批处理整个目录：

```bash
fiber-analyze batch path/to/images --out out_batch
```

常用参数：

- `--segment-backend watershed|cellpose`：分割后端（默认 `watershed`）
- `--quality-backend physics|cnn|none`：质量门控后端（默认 `physics`）
- `--px-per-um 6.8`：空间标定（像素/微米）
- `--diam-px 64`：预期纤维直径（像素）
- `--tails 5`：头尾极值抽检每端保留根数（默认各 5 根）

## 输出文件说明

运行完成后，输出目录会生成 6 个核心文件：

- `summary.csv`：保留纤维的样本统计（取样数、面积均值/CV%、圆度均值/CV%、等效直径均值/CV%）
- `audit.csv`：全量候选实例逐根特征及保留/排除原因（`keep` / `unusable_or_boundary_tile` / `image_border` / `outside_dense_sample` / `oversize` / `suspected_fragment` / `suspected_split_pair`）
- `overlay.png`：诊断叠加图（红线=纳入统计纤维，绿线=样品主区 ROI，淡橙遮罩=低质量不可用块）
- `tails_review.png`：面积最小 5 根（上排）与最大 5 根（下排）局部放大审阅拼图
- `tails_review.json`：极值纤维审核清单，支持填入 `verdict`（`valid` / `merged` / `split_or_fragment` / `artifact` / `blurry`）用于后续阈值校准与困难样本沉淀
- `provenance.json`：完整运行参数、门控状态与中间统计溯源

## 效果示例

对脱敏示例图 `examples/sample_cross_section.png`（1024×1024）运行同一套质量门控、ROI 与过滤流水线，对比 **轻量基线 (`watershed`)** 与 **生产推荐 (`cellpose` 零样本 `cpsam_v2`)**：

| 指标 | `watershed`（无 GPU / CI 基线） | `cellpose`（`cpsam_v2` 零样本） |
|---|---|---|
| 原始检出实例数 | 180 | 170 |
| 保留纤维根数 (`n_fibers`) | 98 | 97 |
| 可用质量区域占比 | 93.75% | 93.75% |
| 面积均值 ± CV% | 77.64 µm² (40.03%) | 120.09 µm² (29.61%) |
| 圆度均值 ± CV% | 0.5962 (22.78%) | **0.8367 (3.26%)** |
| 等效直径均值 ± CV% | 9.76 µm (19.45%) | 12.24 µm (14.26%) |

> **为什么需要两种后端？** 真实纤维截面常带有内部深色折痕/暗裂，传统 Otsu 阈值会把暗裂误判为背景导致欠分割或轮廓锯齿（圆度均值跌至 `0.596`）；`cellpose` 基于深度学习上下文感知完整外轮廓（圆度恢复至 `0.837`，圆度 CV 降至 `3.26%`）。`watershed` 作为零大模型依赖的轻量后端，主要用于无 GPU 环境快速冒烟和 GitHub Actions CI 验证。

### 诊断叠加图 (`overlay.png`，Cellpose `cpsam_v2` 后端)

红线为纳入统计的纤维外轮廓，绿线为 KDTree 密度自动圈定的主样品 ROI，右下角淡橙色遮罩为物理清晰度/对比度门控拦截的空白背景块：

![诊断叠加图](docs/overlay_example.png)

### 头尾极值抽检拼图 (`tails_review.png`，Cellpose `cpsam_v2` 后端)

自动提取面积最小 5 根（上排 `MIN`）与最大 5 根（下排 `MAX`），方便快速抽检极端值是否为真纤维：

![头尾极值抽检拼图](docs/tails_review_example.png)

## 后端选择建议

- **分割后端**：日常开发、无 GPU 环境与 CI 自动化测试使用默认的 `watershed`；大批量高密集紧贴截面（追求更高检出率与圆度精度）建议安装 `.[cellpose]` 并切换到 `--segment-backend cellpose --gpu`。
- **质量门控后端**：
  - 默认 `physics` 在 256×256 原分辨率下计算拉普拉斯方差、Tenengrad 与动态范围，无模型权重依赖且不存在 CNN 跨批次概率漂移。**适用边界**：它仅用于拦截空白背景与明显离焦模糊，无法识别“成像清晰但制样破损（如斜切、压溃、严重裂纹）”的区域；
  - 如需语义级制样质量筛选且已积累特定倍率标注与权重，可切换 `--quality-backend cnn --cnn-model <path.pt>`（后续 v0.2 规划升级为预训练视觉特征 + 域泛化增强的跨批次稳健分类器）。
