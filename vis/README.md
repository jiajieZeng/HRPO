# HRPO Route Composition Visualizer

这是一个基于 `hidden_state_action_composition_report_20260407` 的联动可视化系统，重点服务 `25_route_pair_report_500q_paragraph_pool_10bin_v1.md` 及其 `report_data`。它把静态报告里的全局统计、题内曲线和典型案例资产连成一个可交互 explorer。

## What it contains

- `app.py`
  - 本地 HTTP 服务入口。
- `build_dataset.py`
  - 把源目录里的 JSON/markdown 整理成前端数据集。
- `data_loader.py`
  - 数据适配层，负责 question metrics、story presets、case assets。
- `static/`
  - 页面、样式和前端联动逻辑。
- `PLAN.md`
  - 设计方案与架构思路。
- `TODO.md`
  - 已完成与后续增强项。
- `STORY.md`
  - 推荐叙事路径。

## Views

页面默认提供 6 个互相联动的视图：

1. `Question Scatter`
2. `Global Benchmark`
3. `Selected Question Curve`
4. `Gap over Progress`
5. `Case Notes`
6. `Pair Trajectory PCA`

核心联动方式是：点击 `Question Scatter` 或 `Story Mode` 卡片，下面的题内曲线、gap、案例说明和 PCA 视图会同步更新。

## Run

在仓库根目录执行：

```bash
./vis/run_vis.sh
```

打开：

```text
http://127.0.0.1:8765
```

如果你只想先生成前端数据，不启动服务：

```bash
PYTHON=/root/miniconda3/bin/python ./vis/run_vis.sh --build-only
```

生成的数据缓存默认写到：

```text
vis/build/app_dataset.json
```

## Runtime Environment

这套 `vis` 的后端运行时要求很低：

- `Python >= 3.10`
- 可读访问源数据目录
- 浏览器

后端不要求这些 Python 包：

- `dash`
- `plotly` Python 包
- `pandas`
- `flask`
- `streamlit`

也就是说，运行依赖只有 Python 标准库。`run_vis.sh` 会自动寻找 `python3`、`python` 或 AutoDL 常见路径 `/root/miniconda3/bin/python`：

```bash
./vis/run_vis.sh
```

如果你希望把依赖边界单独固定下来，可以参考：

```text
vis/requirements.txt
```

## Data source

默认读取下面这个目录：

```text
/root/autodl-tmp/HRPO/outputs/math_qwen25_7b_rollout_500q_8a_hidden_states_20260406_105031/hidden_state_action_composition_report_20260407
```

如果以后要换数据源，可以设置环境变量：

```bash
export HRPO_VIS_SOURCE_ROOT=/your/other/report_dir
./vis/run_vis.sh
```

## Notes

- Python 服务端不依赖 Dash / Plotly Python / pandas。
- 前端图形默认依赖 Plotly.js CDN。
- 如果运行环境不能访问外网，可以把 `plotly.min.js` 本地化到 `vis/static/`。
- 当前版本聚焦 route-pair v1；后续可以按同样方式扩展到 path/semantic 其他 summary。

## Offline Mode

如果目标机器不能访问公网，建议这样处理：

1. 下载一个兼容版本的 `plotly.min.js`
2. 放到：

```text
vis/static/plotly.min.js
```

3. 把 [vis/static/index.html](/root/autodl-tmp/HRPO/vis/static/index.html:8) 里的：

```html
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
```

改成：

```html
<script src="./plotly.min.js"></script>
```

完成后，整套系统就只依赖：

- 本地 Python
- 本地静态文件
- 本地报告数据目录
