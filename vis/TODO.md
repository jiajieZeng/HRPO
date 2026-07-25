# HRPO `vis` TODO

## Completed

- [x] 盘点 route report 可复用数据资产与案例资产。
- [x] 设计联动可视化信息架构与故事线。
- [x] 实现数据构建器，把源目录整理成前端可直接消费的数据集。
- [x] 实现本地 Python HTTP 服务与 `/api/dataset` 接口。
- [x] 实现多视图联动页面：
  - [x] Question Scatter
  - [x] Global Benchmark
  - [x] Selected Question Curve
  - [x] Gap over Progress
  - [x] Case Notes
  - [x] Pair Trajectory PCA
- [x] 写好 `README / PLAN / TODO / STORY`。

## Next

- [ ] 如果后续要完全离线运行，把 Plotly.js 改成本地 vendor 文件。
- [ ] 加一个“路径报告 / 语义报告”切换层，让同一套 UI 适配更多 summary.json。
- [ ] 对没有案例 markdown 的问题，自动补一份 prompt 摘要卡片。
- [ ] 增加导出当前选中题视图快照的按钮。
- [ ] 增加移动端更紧凑的故事浏览模式。
