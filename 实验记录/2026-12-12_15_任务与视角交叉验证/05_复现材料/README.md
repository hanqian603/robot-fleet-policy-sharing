# 实验 15 复现说明

## 本地复核

从本实验目录运行以下命令。Python 3.10 及以上版本配合 NumPy 即可，校验脚本需要开启断言。

```powershell
python 05_复现材料/verify15.py
python 05_复现材料/report15.py
```

第一个命令读取 `06_原始归档` 下的原始记录，检查每个场景和实验组的配对关系，然后重建 `03_实验数据`。第二个命令生成自包含 HTML，直接用浏览器打开即可筛选或导出。浏览器打印选择 A4、启用背景、关闭页眉页脚。另附的 render15.cjs 需要 Node.js、Playwright 和兼容的 Chromium 可执行文件，参数依次为浏览器路径、HTML 路径、PDF 路径、final。截图写至当前目录的 .cache，需提前创建该目录。该脚本还检查四幅图像、64 个统计单元格、筛选、CSV 下载和窄屏显示。

### 如何读数据

- `episodes.csv` 合并主实验和补充对照。外部相机为 V1 至 V4。每个视角的具体角度见实验 14 的 exp14_a_selected_views.json。step 上限 300。success 为环境结束且任务谓词成立。
- `matched.csv` 每行包含同任务、视角、种子下的四种方法。task 为原适配器，goal 为未适配基座，compose 为 T1 当前视角投影，anchor 为 T1 目标任务原训练视角投影。后两种方法沿用目标任务的本体投影、动作末段和归一化信息。anchor 是探索性补充。
- `cells.csv` 每行对应某方法在一个任务与视角组合的 8 次测试。`subsets.csv` 中 target_cross 是主比较，排除投影供体 T1 与对角线。target_diag 是 T2 至 T4 的原训练视角。各子集存在交叠。
- `paired.csv` 按前者相对后者统计胜、负与持平。8 个种子列分别为该场景下成功数之差。场景内所有任务和视角一起翻转符号，精确枚举 256 种组合。此参考检验依赖独立、对称的场景差异假设。只有 8 个场景，次要比较未做多重校正。
- `calibration.csv` 的 direct 比较相同短提示词下批量路由与逐条加载模块的输出，prompt 比较相同批次下短提示词和聊天模板。校准样本来自实验 14 的校准示教，每格两个起始帧，四方法共 128 次比较。每次按动作块 8 步、6 个运动分量求绝对差均值。夹爪另按符号变化计数。此检查不计入闭环成功率。

## 工作站复跑

已归档的 CSV 复核无需 GPU。以下仿真流程依赖原工作站容器中的 MergeVLA、LIBERO、实验 09 的 stations.py 和 qualify_experts.py、实验 14 的基础模型、轻量权重、校准示教及脚本。仓库只保存模型哈希，不包含工作站权重。程序读取本地 PyTorch 检查点，仅应使用已验证的可信文件。

1. 在容器的 /workspace/outputs 下创建一个新的实验目录，保持与 exp14-viewpoint-20261209 平级。在新目录中创建 inputs、logs、results 和 control、frames 五个子目录，将本目录中 env.sh、sim15.py、eval15.py、make_control.py、calibration15.py 复制到新目录根。不要覆盖原始归档。
2. 下方第一条仿真命令生成物理初态与库存初态摘要。若要严格复用此次输入，请将归档中的 inputs 和 logs/prepare.exit 原样复制到新目录，跳过生成初态的命令。初态种子为 150120–150127，全部任务复用相同布局。
3. 执行下列命令。每个阶段仅在上一步成功后执行。eval15.py 与 anchor15.py 按每批四任务保存记录，可在未变更代码、权重和输入的新目录中断点续跑。重新试验不同设置时换一个空目录。

```bash
set -e
bash env.sh sim15.py > logs/prepare.log 2>&1 && echo 0 > logs/prepare.exit
test "$(cat logs/prepare.exit)" = 0
bash env.sh eval15.py > logs/eval.log 2>&1 && echo 0 > logs/eval.exit
test "$(cat logs/eval.exit)" = 0
bash env.sh make_control.py
bash env.sh anchor15.py > logs/anchor.log 2>&1 && echo 0 > logs/anchor.exit
test "$(cat logs/anchor.exit)" = 0
bash env.sh calibration15.py > logs/calibration.log 2>&1 && echo 0 > logs/calibration.exit
test "$(cat logs/calibration.exit)" = 0
```

4. 取回 inputs、frames、results、control、logs 和 calibration 中的 actions.csv、sha256.json。无需复制三个暂存模型目录。运行时多个环境动态退出，批次大小可变化，浮点误差可能导致轨迹分化。

本轮在单张 RTX 5880 Ada 上完成。主试验与补充对照在同一容器内部分重叠执行，日志墙钟时间不能作为独占吞吐基准。
