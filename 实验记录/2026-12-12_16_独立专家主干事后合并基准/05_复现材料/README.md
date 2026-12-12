# 实验 16 复核与复跑

## 本地复核

从本轮实验目录运行。需 Python 3.10 以上及 NumPy，保持断言开启。保留原有文件的 LF 换行，避免改变脚本和方案的 SHA-256。

```powershell
python 05_复现材料/verify16.py
python 05_复现材料/test_verify16.py
python 05_复现材料/report16.py
```

第一条命令校验工作站脚本、合并清单、退出码、初态、逐回合配对和完整性，从 06_原始归档 重建 03_实验数据 下的 CSV。第二条检查原始表并验证缺行、种子重复、图像错配等异常能被拦截。第三条生成可离线打开的 01_文字记录/实验16配对结果.html，可任意指定两种方法，点选场景查看八组结果。检查页面可用 Node.js、Playwright 和 Chromium 运行 `node 05_复现材料/check16.cjs <浏览器路径> 01_文字记录/实验16配对结果.html`。

- episodes.csv 每行是一个闭环回合。success 为任务终止且环境判定成功，steps 不含开始的 10 步静置。四个哈希依次对应初态、静置后状态、腕部图像和前视图像。matched.csv 每行固定任务、视角和种子，A–H 为成功标志。
- success.csv 中 T1–T4 是每项任务 20 回合里的成功数。worst_loss_pp 是任务内 A 减当前组的最大差，单位为百分点。paired.csv 的差值取 method 减 reference，wins 和 losses 分别为仅前者和仅后者成功的次数，末 20 列给出每个种子在四个任务上的净胜数。
- 配对分析采用 Kimi 交付的 exp16_review.py（REQ-20261212-005），可单独运行 `python 05_复现材料/exp16_review.py 03_实验数据/episodes.csv --strict`。verify16.py 独立枚举全部 2²⁰ 种种子整块符号翻转，核对动态规划数值。检验假定布局相互独立，且零假设下差值符号可交换。双侧精确 McNemar 忽略同场景内的相关性，仅作敏感性分析。优先看 C 对 B，勿从不显著推断等效。探索性区间和其他比较见 04_运行日志/review.txt。
- native.csv 为独立专家在每项任务开头四个初态的首个动作块，比较 B=4 与原生单条路径。mae 和 maximum 包含全部 8×7 个未后处理的动作分量，flips 为夹爪 0.5 阈值两侧不一致次数。该检查不参与权重选择。

## 模型与方法

共同起点为实验 14 的 Goal。沿用 fullft_Ti_Vi 目录名。实际训练为主干线性层 rank-8 LoRA（alpha=16），更新动作查询、完整动作头和状态投影。A 为已折叠专家，H 为各自原始未折叠 LoRA 与单独的动作查询。两者的 BF16 运算顺序不同。B 完全还原 Goal 主干及其查询。全部方法固定相同的任务私有动作头、状态投影和推理所需的归一化统计。合并时只处理权重，其他私有文件仅记录校验值。未加载原始示教，未使用观测或梯度选择方法。

C–F 处理整个主干，包括动作查询。用 FP32 计算再转回检查点精度。C 为等权参数平均，D 为基座加四个增量之和。E 为逐张量 TIES 变体，每个专家按幅度取排序第 floor(0.8N) 个元素作下阈值，保留等于阈值的元素，按保留增量之和选符号，零和弃权，非零同号项求均值。F 为 DARE 后平均，丢弃率 0.5，保留项乘 2，按键排序、CUDA 随机种子 160016，跳过四套均无变化的张量。G 复用 MergeVLA 的 TALL 思路，共同增量 S 为四个增量之和，任务 i 的恢复权重为 W₀ + S × 1{|Δᵢ| > 0.6 |S − Δᵢ|}，动作查询单独平均。G 使用共同 Goal 和私有动作头，复现主干掩码规则，未复跑原项目整套合并流程。

## 在工作站复跑

原容器需要 MergeVLA、LIBERO、实验 09 的 stations.py 和 qualify_experts.py、实验 14 的脚本与专家权重、实验 15 的初态摘要输入文件。详见 env.sh、06_原始归档/results/environment.json、weights.json。仓库不含模型。使用可信检查点。以下操作在 /workspace/outputs 下新的空目录中运行，保持与原实验 14、15 目录平级。复制本目录的 env.sh、prepare.sh、protocol.txt 和 merge16.py、audit16.py、provenance16.py、sim16.py、evaluate16.py、check_private16.py 到新目录。不要覆盖已有实验。

```bash
mkdir inputs logs results frames
stage() {
  local label="$1"
  shift
  bash env.sh "$@" >"logs/$label.log" 2>&1
  local rc=$?
  echo "$rc" >"logs/$label.exit"
  return "$rc"
}
stage merge merge16.py && stage prepare sim16.py && stage audit2 audit16.py && stage provenance provenance16.py || exit 1
stage eval1 evaluate16.py 1 2 &
lane=$!
stage eval3 evaluate16.py 3 4 || exit 1
wait "$lane" || exit 1
stage private2 check_private16.py
```

实际运行由 prepare.sh 等待 merge.exit，评测再等待 prepare.exit。audit16.py 抽检四个矩阵，C、D、E、G 对照重算，G 调用上游掩码函数，F 校验每个元素来自 16 种可能的保留组合之一。第一次抽检脚本漏载上游依赖，补齐后 audit2 成功，不涉及重选参数。严格复用物理输入可用归档中的 inputs 替代生成值。用新目录运行可避免断点文件混入旧结果。每个评测进程每次只运行一个任务，每批四个种子，完成的槽位用活跃请求填充并丢弃输出。使用 Qwen 聊天模板、两路 224 像素图像、中心裁剪、每次八步动作。此设计不提供异构任务共享吞吐。

## 私有适配器检查

第二个任务加载 LoRA 时 PEFT 提示模型已存在配置。原评测在每次加载前严格匹配基座的键集合与全部张量，并记录 383 个 LoRA 层。评测结束后 check_private16.py 独立重放两组加载和卸载顺序。核对各层只有一个启用的 default 适配器，逐个比对每份文件的 766 个 LoRA 张量及 1 个语言输出层权重，卸载后检查无 LoRA 键且可严格恢复基座。检查日志见 logs/private2.log。初版检查只统计 LoRA 张量，未计入 PEFT 额外保存的输出权重。两次补充核验均未变更评测权重或回合。
