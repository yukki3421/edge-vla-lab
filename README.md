# Edge VLA 硬件协同与实测实验台（Robotics Co-Design Lab）

面向机器人端侧芯片与具身智能 VLA 模型（`π0.5`、`LingBot-VLA-V2` 等）的 **纯静态离线实测看板 + Roofline 硬件协同分析实验台**。  
零外部 CDN 依赖、零构建步骤，可直接通过 GitHub Pages 发布，也可双击 `index.html` 离线浏览。

## 核心特性

- **聚焦手头 4 款实测芯片 + 云端/调研芯片**：
  - `NVIDIA Jetson Thor T4000 (64G)`、`NVIDIA Jetson Orin NX (16G)`、`香橙派 OrangePi AIpro 20T (昇腾 310B1)`、`NVIDIA RTX 3090 (24G)`
  - 附带云端对照（`A800 80G`、`Thor T5000`）以及 24 款推理芯片全量选型矩阵
- **6 大分析视图**：
  1. **总览与六重约束 (C1–C6)**：实时控制频率红线、统一内存/显存容量墙、动作专家带宽倒挂墙、量化原生支持与长尾风险、CPU 占核与 CUDA Graph 派发、功耗能效包络
  2. **多芯片 Log-Log Roofline 与理论计算器**：支持调整相机路数、Action Horizon、去噪步数、分模块精度（`BF16/FP16/FP8/INT8/NVFP4/W4A16`）与自定义芯片参数
  3. **实测总表与分阶段耗时拆解**：整合 65 条实测记录，支持排序、多维筛选、CPU/Vision/VLM/Action Expert 四段堆叠拆解，以及 `LingBot` 动作专家内部 6 项剖析与 `TRT #5012` 排查链路
  4. **系统资源画像**：峰值显存/统一内存占可用容量比、CPU 等效占核数 & GPU 利用率、能效比（`FPS/W`）
  5. **精度长尾与真机误差**：P95 / P99 / Max 长尾偏差、预测步长 GT 曲线（`t+0 → t+50`）、子任务 MAE 与 14-DoF 关节误差
  6. **芯片选型库与 A/B 对比**：支持任意两条实测记录并排 A/B 对比，或理论快照 A vs 实时参数 B 对比

## 建模方法（Roofline + 标定 Cost Model）

- **Roofline**：`T_ideal,m = max(F_m / P_peak, W_m / B_eff)`，`AI* = P_peak / B_eff`；峰值一律取**稠密**口径。
- **Cost Model**：`T_m = max(F_m / (η_c·P_peak), W_m / (η_b·B_eff))`，`T_frame = T_cpu + T_vis + T_vlm + T_exp`。
- **标定**：`η_c = F/(P·T̂)`、`η_b = W/(B·T̂)`，由每条带分阶段数据的实测记录反推；阶段耗时先按 `k = T_model,graph / ΣT_stage` 归一到真实 Graph 延迟。
  按「同芯片·同模型·同实现类 → 同芯片·同模型 → 同芯片·同实现类 → 同芯片 → 先验」分层回退，实现类为 `trt / ptg / pte`。
- **验证**：留一法（LOO），预测某条记录时把它自己从标定集中剔除；无分阶段数据的记录作为 hold-out。
- **已知局限**：MoE 门控、Attention、RoPE、Norm 等非 GEMM 开销没有单列，被吸收进 `η_b`；未借测芯片只能用先验 η，结果是外推（手头 Thor / Orin / 3090 / 4090 / 香橙派 20T 均已实测标定）。
- 新增实测时若填入 `stages`（cpu / vision / vlm / expert / nonGraphSum），该芯片会自动被标定。

## 目录结构

```text
edge-gpu-test/
├── index.html            # 单页主入口
├── styles.css            # Silicon Lab 浅色主题样式（零 CDN）
├── data/
│   └── benchmarks.json   # 统一结构化数据源（GitHub Pages 自动加载此文件）
└── js/
    ├── data.js           # 与 benchmarks.json 同步的离线兜底包（供双击 file:// 打开）
    ├── engine.js         # VLA Roofline、显存与六重硬件约束计算引擎
    ├── charts.js         # 零依赖主题自适应交互式 SVG 图表库
    └── app.js            # 交互控制、筛选排序、A/B 对比与 JSON 导入导出
```

## 本地预览

```bash
# 方式 1：Python 启动本地静态服务（推荐，直接读取 data/benchmarks.json）
python -m http.server 8080
# 浏览器打开 http://localhost:8080

# 方式 2：直接双击 index.html（自动回退到 js/data.js 离线数据）
```

## 后续如何追加新实验数据（如新借测板卡 / 新模型）

1. 在网页右上角点击 **「+ 新增 / 导入实测」** 填入新数据，立刻在全部图表与表格中生效；
2. 点击右上角 **「导出 JSON」** 下载更新后的 `benchmarks.json`，覆盖仓库中的 `data/benchmarks.json`；
3. （可选，仅双击本地 `file://` 打开时需要同步 `js/data.js`）：
   ```powershell
   $raw = Get-Content .\data\benchmarks.json -Raw -Encoding UTF8
   [System.IO.File]::WriteAllText(".\js\data.js", "window.VLA_DEFAULT_DATA = $($raw.Trim());`n", [System.Text.UTF8Encoding]::new($false))
   ```

## 一键部署到 GitHub Pages

```bash
git init
git add .
git commit -m "feat: Edge VLA benchmark & roofline co-design lab"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

推送完成后，在 GitHub 仓库进入 **Settings → Pages → Build and deployment**：
- Source 选择 **Deploy from a branch**
- Branch 选择 **`main`** / **`/(root)`** → 点击 **Save**，约 1 分钟即可通过 `https://<你的用户名>.github.io/<仓库名>/` 访问。
