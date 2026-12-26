# fiber-section-analyzer

![CI](https://github.com/seedbro-1/fiber-section-analyzer/actions/workflows/ci.yml/badge.svg)

自动化纤维截面显微图像分析工具（`v0.2.0`）：内置 **4.05 MB 蒸馏 ONNX 端侧模型（零 PyTorch / Cellpose / GPU 依赖）** 与纯 CPU 流场解码器，结合 **`unbiased_v4` 四级纯画质无偏门控**、**KDTree 局部密度主区 ROI**、**分裂对与残片保守过滤**、**SIFT 重叠筛查 + Best-1 最低剔除率自动选图**以及**极值人工复核闭环**，支持在普通办公 CPU 上秒级分析 `4032×3044` 原图并打包为离线本地 EXE。

---

## 核心架构与流水线（v0.2.0）

1. **图像读取与预处理（`io.py`）**
   - 统一转为 8-bit 灰度图；
   - **严格红线**：物理/画质门控灰度图严禁施加 CLAHE，避免破坏梯度标尺；仅分割输入支持按需启用 `--invert`（极性反转）与 `--clahe`。
2. **三后端实例分割（`segment.py` + `flow_decoder.py`）**
   - **`onnx`（生产端侧推荐，零 PyTorch）**：内置由微调 Cellpose Teacher 知识蒸馏得到的 `MiniCellposeNet`（1.06M 参数、**4.05 MB** 单文件 Opset 17 ONNX，同构输出 `[dP_y, dP_x, cellprob_logit]`）。推理链路为：2× `INTER_AREA` 下采样 → 整图 `P01–P99` 百分位归一化 → Reflect Pad 至 16 倍数 → ONNX Runtime CPU 推理 → 纯 CPU `cv2.remap` 两段流场追踪与奈奎斯特高斯双三次回映原图。
   - **`watershed`（默认轻量 CI 基线）**：CLAHE + Otsu + 距离变换分水岭，零权重依赖，适合无模型环境快速冒烟与 CI 验证。
   - **`cellpose`（可选高精度/微调参考）**：支持 Cellpose 3.x / 4.x 与自定义微调权重。
3. **区域与单根画质门控（`quality.py`）**
   - **`unbiased_v4`（推荐，搭配 `onnx` / `cellpose`，零形状偏见）**：严禁使用圆度或 `solidity` 过滤真实异形截面（保护腰果形、凹陷等真实形貌），分四级纯画质拦截：
     - **级 1（256px 块级）**：前景占比、平均 `cellprob`、边缘 SNR 与边界梯度；可用面积 `< 20%` 时整图保守拒收；
     - **级 2（单根防糊底线）**：单实例平均 `cellprob`、边界梯度与边缘 SNR；
     - **级 3（边界 8 扇区短板清晰度）**：识别局部失焦导致的伪畸形轮廓；
     - **级 4（内部景深合成马赛克/接缝检出）**：在实例内部识别景深合成拼缝与暗裂伪影。
   - **`physics`（默认轻量门控）**：在 256×256 原分辨率下计算拉普拉斯方差、Tenengrad 梯度与局部对比度（先做全局 `P02–P98` 归一化），适合无 `cellprob` 输出的 `watershed` 后端。
   - **`cnn` / `none`**：保留轻量 `TileNet` 推理接口或跳过门控。
4. **样品主区 ROI 与几何过滤（`roi.py`、`fragments.py`）**
   - 图像边缘 1 根中位纤维半径保护带 → `cKDTree` 局部密度主区 ROI（`2.6×` 中位直径、`>= 12` 邻居）→ 最大等效直径过滤（默认 `<= 18.0 µm`）→ 像素域中位数与鲁棒离散度（MAD）尺度无关判据保守排除残片与疑似分裂对（`allow_pair_merge=False`）。
5. **批处理质控与统计复核（`batch_select.py`、`stats.py`）**
   - 同倍率 **SIFT + RANSAC** 视野重叠筛查（`--check-overlap`）；
   - **Best-1 自动选图**（`--best1`）：在同一样品的 `accepted` 视野中按单根总剔除率 `excl_rate` 最低优先（并列比可用面积占比与保留根数），**严禁按面积 CV% 挑图**；
   - 输出逐根审计表、单视野/批处理汇总、诊断叠加图与头尾极值抽检拼图。

---

## 5 分钟快速上手

### 安装

```bash
git clone https://github.com/seedbro-1/fiber-section-analyzer.git
cd fiber-section-analyzer
# 推荐：安装端侧 ONNX 生产后端（零 PyTorch 依赖）
pip install -e ".[onnx]"
```

> Gitee 镜像：https://gitee.com/seedbro/fiber-section-analyzer

其他可选安装组合：

```bash
pip install -e .              # 轻量基础版（watershed + physics）
pip install -e ".[dev]"       # 开发测试工具（pytest、ruff）
pip install -e ".[excel]"     # Excel 导出支持（openpyxl）
pip install -e ".[cellpose]"  # 可选 Cellpose 后端（含 PyTorch）
```

### 运行命令

**1. 推荐生产模式（4 MB ONNX + 四级无偏门控）**

```bash
# 单图分析
fiber-analyze run path/to/image.tif --out out --segment-backend onnx --quality-backend unbiased_v4

# 批处理（含 SIFT 重叠筛查 + Best-1 自动选图）
fiber-analyze batch path/to/images --out out_batch --segment-backend onnx --quality-backend unbiased_v4 --check-overlap --best1
```

**2. 零权重快速冒烟（默认 `watershed` + `physics`）**

```bash
fiber-analyze run examples/sample_cross_section.png --out out
```

### 常用参数速查

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--segment-backend` | 分割后端：`watershed` \| `onnx` \| `cellpose` | `watershed` |
| `--quality-backend` | 质量门控：`physics` \| `unbiased_v4` \| `cnn` \| `none` | `physics` |
| `--onnx-model` | 自定义 `.onnx` 模型路径 | 内置 `fiber_20x_student.onnx` |
| `--onnx-threads` | ONNX Runtime CPU 线程数（`0` 为运行时默认） | `0` |
| `--px-per-um` | 空间标定比例（像素/微米） | `6.8` |
| `--diam-px` | 预期纤维直径（像素） | `64.0` |
| `--max-diam-um` | 最大等效直径上限（微米，`<=0` 禁用） | `18.0` |
| `--tails` | 头尾极值抽检每端保留根数 | `5` |
| `--invert` / `--clahe` | 灰度极性反转 / 仅对分割输入启用 CLAHE | 关闭 |
| `--gpu` | 为 `cellpose` 后端启用 CUDA | 关闭 |
| `--best1` | 批处理模式：按最低 `excl_rate` 为每个样品选 1 张最稳视野输出 `best1_summary.csv` | 关闭 |
| `--check-overlap` | 批处理模式：运行同倍率 SIFT 重叠筛查输出 `overlap_pairs.json` | 关闭 |

> **离线 EXE 部署**：由于 `onnx` 后端完全不依赖 PyTorch 与 CUDA 且内置模型仅 4.05 MB，可直接配合 PyInstaller 等工具打包为 Windows 独立 `.exe`，供无 Python / 无 GPU 的办公或产线电脑双击运行。

---

## 输出文件说明

**单视野输出目录（6 个核心文件）**

- `summary.csv`：保留纤维的样本统计（取样数、面积均值/CV%、圆度均值/CV%、等效直径均值/CV%、可用面积占比及各类剔除统计）
- `audit.csv`：全量候选实例逐根特征及保留/排除原因（`keep` / `unusable_or_boundary_tile` / `image_border` / `blur_or_low_conf` / `grip_a_partial_blur` / `grip_b_mosaic_seam` / `outside_dense_sample` / `oversize` / `suspected_fragment` / `suspected_split_pair`）
- `overlay.png`：诊断叠加图（红线=纳入统计纤维，绿线=样品主区 ROI，淡橙遮罩=低质量不可用块）
- `tails_review.png`：面积最小与最大极值纤维局部放大审阅拼图
- `tails_review.json`：极值纤维审核清单，支持填入 `verdict`（`valid` / `merged` / `split_or_fragment` / `artifact` / `blurry`）沉淀困难样本
- `provenance.json`：完整运行参数、门控状态与中间统计溯源

**批处理额外输出**

- `batch_summary.csv`：所有 `accepted` 视野的汇总表
- `best1_summary.csv`：开启 `--best1` 后按样品选出的最优单视野汇总
- `overlap_pairs.json`：开启 `--check-overlap` 后检出的同倍率重叠视野对

---

## 蒸馏 ONNX 实测验证与效果示例

### 1. ONNX 蒸馏模型基准与盲测对拍（`4032×3044` 20X 原图，81 张按样品零泄漏切分）

- **模型规格**：`MiniCellposeNet`（1.06M 参数，**4.05 MB** 单文件 Opset 17 ONNX）；验证集 `fg_iou = 0.9467`、`flow_cos = 0.9910`；ONNX vs PyTorch `1536×2016` 输出最大绝对误差 `1.72e-5`（均值 `9.8e-7`）。
- **纯 CPU 耗时（`4032×3044` 原图实测）**：ONNX Runtime 前向中位数 **0.70 s**（12 线程，对比 PyTorch CPU 1.26 s），纯 CPU 流场解码 **0.50–1.05 s**，含 `unbiased_v4` 四级门控与统计全链路 **3.5–5.4 s/张**。

| 独立测试集（相对微调 Cellpose Teacher 基准） | Best-1 选图一致率 | 面积均值偏差 | 面积 CV 偏差 | 圆度均值偏差 |
|---|---|---|---|---|
| **金标测试集**（6 样品 / 10 视野） | **6/6（100%）** | `-1.06% ~ +0.93%` | `≤ 0.31 pp` | `≤ 0.0073` |
| **跨批次完全盲测集**（7 样品 / 14 视野） | **6/7**（差异样品学生选出剔除率更低、根数更多且 CV 更稳视野） | 一致样品多在 `±2.5%` 内（单视野最大 `4.93%`） | 一致样品 `≤ 1.08 pp` | `≤ 0.0069` |

### 2. 脱敏示例图对比与可视化

对脱敏示例图 `examples/sample_cross_section.png`（1024×1024）运行同一套质量门控、ROI 与过滤流水线，对比 **轻量基线 (`watershed`)** 与 **深度学习后端 (`cellpose` 零样本 `cpsam_v2`)**：

| 指标 | `watershed`（无 GPU / CI 基线） | `cellpose`（`cpsam_v2` 零样本） |
|---|---|---|
| 原始检出实例数 | 180 | 170 |
| 保留纤维根数 (`n_fibers`) | 98 | 97 |
| 可用质量区域占比 | 93.75% | 93.75% |
| 面积均值 ± CV% | 77.64 µm² (40.03%) | 120.09 µm² (29.61%) |
| 圆度均值 ± CV% | 0.5962 (22.78%) | **0.8367 (3.26%)** |
| 等效直径均值 ± CV% | 9.76 µm (19.45%) | 12.24 µm (14.26%) |

> **为什么需要深度学习后端？** 真实纤维截面常带有内部深色折痕/暗裂，传统 Otsu 阈值会把暗裂误判为背景导致轮廓锯齿或欠分割（圆度均值跌至 `0.596`）；深度学习后端基于上下文感知完整外轮廓（圆度恢复至 `0.837`，圆度 CV 降至 `3.26%`）。`onnx` 后端进一步将微调模型的精度压缩进 4.05 MB 单文件中，在无 GPU 的普通办公 CPU 上即可跑出与 Teacher 一致的统计口径。

**诊断叠加图 (`overlay.png`)**

红线为纳入统计的纤维外轮廓，绿线为 KDTree 密度自动圈定的主样品 ROI，右下角淡橙色遮罩为质量门控拦截的空白背景块：

![诊断叠加图](docs/overlay_example.png)

**头尾极值抽检拼图 (`tails_review.png`)**

自动提取面积最小 5 根（上排 `MIN`）与最大 5 根（下排 `MAX`），方便快速抽检极端值是否为真纤维：

![头尾极值抽检拼图](docs/tails_review_example.png)

---

## 后端选型建议

- **`onnx` + `unbiased_v4`（日常办公 CPU / 生产批处理首选）**：零 PyTorch/CUDA 依赖，4.05 MB 单文件模型 + 纯 CPU 流场解码，单张 20X 超大图 3.5–5.4 s 跑完，兼具四级无偏画质门控、SIFT 重叠筛查与 Best-1 选图。
- **`watershed` + `physics`（无模型依赖 / CI 冒烟）**：适合无权重环境的快速流水线验证与 GitHub Actions 自动化测试。
- **`cellpose`（高精度参考 / Teacher 微调）**：适合有 GPU 环境时作为多倍率零样本基线或微调新倍率 Teacher 模型。
