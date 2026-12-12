# RESULT — REQ-20261201-007 Nine station paired statistics

- 完成时间：2026-12-01 22:50（Asia/Shanghai）
- 状态：done

## 结论摘要

正式 1728 条数据尚未生成（`shared\cross-station-generalization-20261201\` 现仅有 plan.md 与种子表），故本次按约束只交付**可独立运行的正式分析脚本**与无数据说明，未产生任何合成结果。脚本 `analyze_nine_station.py` 已实测：数据缺失时自动写 NO_DATA.md 并以 0 退出；统计内核（McNemar 精确检验、带聚类稳健 SE 的 IRLS logistic）经内存自检，与已知值一致并能如实标记完全分离。

## 交付文件清单

- `analyze_nine_station.py` — 正式分析脚本。数据到位后运行 `python analyze_nine_station.py <data_root>`，自动执行：①验证（恰 1728 行、每格 8 冻结种子 64000–64007、方法间逐项哈希配对、is_home/is_unseen 与工位表一致）；②九工位站点曲线 PNG/PDF（未见工位底纹、训练工位虚线、布局 A/B 分行）；③80% 泛化宽度（零基线与超区间如实标注）；④专家↔合并成败转移 + McNemar 精确检验（含仅未见工位与 global 作用域）；⑤`success ~ offset×layout×model` logistic（(task,seed) 聚类稳健 SE、分离检测）；⑥故障标签计数。
- `NO_DATA.md` — 脚本自动生成的无数据说明（含期望目录结构与复跑命令）。
- `ANALYSIS_SPEC.md` — 方法论口径：验证规则、宽度插值定义、McNemar 公式、logistic 设定、相关性/样本局限与故障标签 caveats。

## 给 Codex 的建议

数据目录建议直接放在 `shared\cross-station-generalization-20261201\formal\`（脚本会自动探测，也可命令行传参）。对照组 original_base/multistation 目录可选，出现即纳入。跑完后先看 `validation_report.txt` 再引用任何数字；合并独有成功仅指对独立专家的配对差异，论文中建议以 McNemar（H3）为主、logistic 趋势为辅。

<details><summary>附：运行环境</summary>

Windows 10，Python 3（pandas / numpy / matplotlib，无 scipy/statsmodels 依赖，统计检验手写实现）。

</details>
