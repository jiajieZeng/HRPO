# HRPO `vis` Plan

## Goal

围绕 `hidden_state_action_composition_report_20260407` 里的 route-pair 报告数据，做一个可直接运行的联动可视化系统。它要同时服务两个阅读场景：

1. 快速判断全局上 `Different Path` 与 `Same Path` 的分离是否稳健。
2. 针对单题下钻，解释“哪道题在什么阶段开始分叉、分叉是否能映射回方法层故事”。

## Scope

- 主数据源：`report_data/route_pair_report_500q_paragraph_pool_10bin_v1/`
- 参考文档：`25_route_pair_report_500q_paragraph_pool_10bin_v1.md`
- 补充案例：`cases/question_*.md`
- 输出位置：`./vis`

## Architecture

### 1. Data layer

- Python 读取 route report 的 summary、global curve、question curve、gap curve、case PCA JSON。
- 在启动时生成一个轻量化 `app_dataset.json` 缓存，供前端一次性加载。
- 保留问题级指标：
  - `same/different` 曲线
  - `midlate/late/endpoint` gap
  - pair 数量
  - story/case asset 可用性

### 2. Serving layer

- 使用标准库 `http.server` 提供本地 HTTP 服务。
- 提供一个 `/api/dataset` 端点，减少前端对源目录结构的耦合。
- 不强依赖 Dash/Plotly Python 包，避免环境里缺包导致跑不起来。

### 3. Frontend layer

- 单页联动仪表盘。
- 至少 6 个视图，其中核心联动链路为：
  - `Question Scatter`
  - `Global Benchmark`
  - `Selected Question Curve`
  - `Gap over Progress`
  - `Case Notes`
  - `Pair Trajectory PCA`
- 故事模式放在首屏，允许一步步跳到关键案例题。

## Interaction design

- 点击散点或故事卡片，会同步更新题目选择器和全部题内视图。
- `Filter` 用于切换：
  - 所有问题
  - 仅可比较的多路径题
  - 仅单路径基线题
- `Quick Jump` 预置 story / strongest positive / strongest negative / baseline。

## Why this design

- 现有数据已经是“图后数据”，适合直接做 explorer，不必回到原始 hidden states。
- 单纯复刻静态图价值有限；真正有价值的是把“全局统计”和“单题解释”接起来。
- Python 标准库服务端 + 前端 Plotly.js 的方案，能在最少依赖下完成多视图联动。
