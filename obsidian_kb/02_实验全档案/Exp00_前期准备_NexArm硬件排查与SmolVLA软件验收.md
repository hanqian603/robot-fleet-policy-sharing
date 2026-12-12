---
title: Exp00_前期准备_NexArm硬件排查与SmolVLA软件验收
type: experiment
stage: Phase-0
date: 2026-11-02
status: completed-with-blockers
tags:
  - Exp00
  - NexArm
  - SmolVLA
  - hardware-debug
  - env-check
related:
  - "[[01_研究演进时间线与决策转折]]"
  - "[[Exp03_SmolVLA_LIBERO闭环基线]]"
  - "[[下一步行动路线图_论文完善与真机迁移]]"
  - "[[踩坑清单_数据分布与训练推理一致性]]"
---

# Exp 00：前期准备、从零重启与 NexArm / SmolVLA 软硬件验收

## 1. 元信息与原始材料位置
- **时间跨度**：2026-11-02 ~ 2026-11-23（北京时间）
- **核心文档**：`docs/2026-11-02-SmolVLA研究跨对话交接.md`、`docs/superpowers/plans/2026-11-02-NexArm研究计划.md`、`docs/2026-11-04-服务器环境验收.md`、`docs/2026-11-04-首个任务与先导采集协议.md`、`docs/2026-11-05-主臂被动接收结果.md`
- **服务器环境**：`/data/user2/smolvla-fresh-20261104/.venv`（Ubuntu，NVIDIA RTX 5880 Ada 48 GB，250 GiB RAM）
- **本地硬件排查证据**：`artifacts/passive-rx/20261105T114701090600Z-COM10/`、`artifacts/leader-query/20261105T144927980137Z-COM10/`

---

## 2. 关键决策：从零重启（2026-11-02）
本地资产初审（`docs/audits/2026-11-02/本地资产初审.md`）发现旧比赛资产（`H:/finsh/src/lerobot` 及黄绿蓝训练目录）存在严重问题：
- 动作使用舵机原始编码而非物理弧度；
- 仅基于离线预测（75 次只读）且无自主完整抓放验收；
- 存在目标—反馈偏差、保护参数缺口与偶发原生进程异常。
因此决定**彻底抛弃旧资产，从官方固定版本建立可复现基线**（历史 MergeVLA 交接手册中记录的公开专家 1782/2000 = 89.1% 仅作背景参考，不作新结果基线）。

---

## 3. 软件基础验收（2026-11-04 通过）
1. **固定依赖栈**：LeRobot `0.6.2`（commit `ba83e4cf43737e2665be0aafcb5f513b83c7d0f3`）、Python 3.12.3、`torch 2.11.0+cu128`、`transformers 5.22.1`。
2. **官方基座加载**：`lerobot/smolvla_base`（rev `5e8d12a6...`）+ `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`（rev `7b375e1b...`），共 450,046,176 参数，严格加载与 GPU 迁移通过。
3. **双相机合成训练与跨进程重载**：
   - 将三路相机配置为 `front` + `wrist`（256×256）+ 6 维状态；
   - 运行 `scripts/synthetic_dual_camera_check.py` 完成 1 步前向（loss `0.231858`）、反向传播与参数更新，峰值显存 `1986.5 MiB`；
   - 两个独立进程（PID 3216813 & 3217092）严格加载 `synthetic_checkpoint`，同输入与固定噪声下输出 `shape=[1,50,6]`，**最大绝对误差 `0.0`**。

---

## 4. NexArm 真机硬件排查与阻塞点（2026-11-04 ~ 11-23）
- **串口与相机配置**：Windows 端主臂 COM10（CH340 驱动 3.9.2024.9，USB `1-2.2`）、从臂 COM9；腕部相机 PID 9005、前视相机 PID 9221。
- **被动接收（2026-11-05）**：COM10 以 1 Mbps 被动接收 5 秒（`capture-summary.json`），收到 5 条约 1 Hz 的 ASCII 调试文本 `[POS] 2801 1715 1347 2865 3335 1657`，0 条 `FF FF` 二进制帧（后查 `README_NEXARM.md` 确认为板载每秒调试日志，且失败时回退 `last_valid_pos` 缓存）。
- **三大硬件阻塞点**：
  1. **COM10 串口打开卡顿**：主动查询脚本 `scripts/query_leader_position.py`（发 `CMD96` `ffffff02609e`）在 `serialwin32.py` 第 54 行 `win32.CreateFile` 阶段发生 `hard_timeout`（`blocked-stack.txt`）；
  2. **机械阻力**：主臂底部关节存在阻力，从臂无法正常手动拖动；
  3. **相机与后续重连**：前视取流占用与视角遮挡待解决；2026-11-23 复核时 CH340 与外接相机均未枚举，硬件暂缓。

---

## 5. 上下游知识勾连
- **承前**：`docs/superpowers/plans/2026-11-02-NexArm研究计划.md` 定义 H1–H4 与 12–16 周路线。
- **启后**：因真机硬件暂缓，研究切入 LIBERO 仿真闭环验证：[[Exp01_外部相机视角旋转]]、[[Exp03_SmolVLA_LIBERO闭环基线]]。
- **未来恢复**：真机重启检查单详见 [[下一步行动路线图_论文完善与真机迁移]]。
