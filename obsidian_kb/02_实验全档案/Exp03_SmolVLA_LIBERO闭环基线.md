---
title: Exp03_SmolVLA_LIBERO闭环基线
type: experiment
stage: Phase-1
date: 2026-11-30
status: completed
tags:
  - Exp03
  - SmolVLA
  - LIBERO
  - closed-loop-baseline
related:
  - "[[Exp00_前期准备_NexArm硬件排查与SmolVLA软件验收]]"
  - "[[02_核心数据总表与实验对比矩阵]]"
  - "[[下一步行动路线图_论文完善与真机迁移]]"
---

# Exp 03：SmolVLA / LIBERO 闭环基线验收

## 1. 元信息与材料溯源
- **日期**：2026-11-30
- **计划节点**：P1 专家与测量链路
- **本地归档**：`../实验记录/2026-11-30_03_SmolVLA_LIBERO闭环基线/`
- **工作站目录**：`/data/user2/smolvla-fresh-20261104/outputs/smolvla-libero-20261130-160604`

---

## 2. 实验设置
- **代码与检查点**：LeRobot `0.6.2`（commit `ba83e4cf...`），公开官方检查点 `lerobot/smolvla_libero`（rev `a24f1f38...`）。
- **环境输入输出**：LIBERO Panda 20 Hz 闭环，前视 + 腕部双相机、8 维本体状态、7 维相对动作；Spatial 任务 0（碗放盘）与 Object 任务 0（罐放篮），硬重置，种子 7。

---

## 3. 实验结果

| 测试项 | Spatial | Object | 合计 | 备注 |
| --- | --- | --- | --- | --- |
| 单环境预检 | 1/1 | 1/1 | 2/2 | 验证观测—执行—成功谓词 |
| 单环境基线 | 8/10 | 8/10 | **16/20 (80%)** | 总耗时 83.565 s（含仿真与回放输出） |
| 双环境批处理 (`B=2`) | 2/2 | 2/2 | **4/4** | 验收同策略双环境批处理链路 |

---

## 4. 核心定位与遗留
- 证明了研究计划中 **SmolVLA（450M）** 架构在 LIBERO 闭环与 `B=2` 批处理上的完整工程可运行性。
- 主战线随后优先在 1.41B 参数规模更大、显存压力更真实的 **MergeVLA（LIBERO Goal 专家族）** 上推进 Exp 04–11；SmolVLA 成为第二架构拓展预留基线（见 [[下一步行动路线图_论文完善与真机迁移]]）。

---

## 5. 上下游知识勾连
- **承前**：[[Exp00_前期准备_NexArm硬件排查与SmolVLA软件验收]]
- **启后**：[[下一步行动路线图_论文完善与真机迁移]]（未来将 [[方法_离线功能兼容性探针与LOTO边界选择]] 迁移至 SmolVLA 验证跨架构普适性）
