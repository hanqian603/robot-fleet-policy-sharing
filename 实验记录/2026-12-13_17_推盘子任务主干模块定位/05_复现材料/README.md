# 实验 17 复核与复跑

## 从归档重建结果

在本实验目录下运行以下命令。保留相邻的实验 15 和 16 归档，使用 Python 3.10 及以上、NumPy 和启用断言的解释器。无需模型或 GPU。

```powershell
python 05_复现材料/test_verify17.py
python 05_复现材料/report17.py
```

第一条使用合成样例检查缺行、重复布局、错配的双相机图像、错误方法、统计校正等异常。第二条先执行 `verify17.py`，通过后重建 CSV、复核 JSON 和可离线打开的 `01_文字记录/实验17模块定位.html`。单独运行 `python 05_复现材料/verify17.py` 可仅复算数据。使用 Node、Playwright 和 Chromium 时，`node 05_复现材料/check17.cjs <浏览器程序路径> 01_文字记录/实验17模块定位.html` 检查 256 种有序配对和窄屏显示。

- 文件 `06_原始归档/results/design.json` 记录评测前固定的方案、脚本、输入、专家文件与平均权重的 SHA-256。`mean_audit.json` 为另行在 CPU 上复算全体平均权重的记录。`native_T2.json` 比较独立专家首批四个初态的首块动作与原生单条推理。`logs` 下保留退出码和实际日志，容器日志使用 UTC。
- `03_实验数据/episodes.csv` 的 `bits` 按 V、P、L、Q 排列，作为四位字符串读取。依次对应 `vision_backbone`、`projector`、`language_model`、`action_queries`。1 表示取 T2 折叠专家，0 表示取四专家平均。原始文件中 A 为 1111，C 为 0000，其他组在四位前加 M。`success` 为环境终止且确认任务成功。`steps` 为执行的控制步数。四个哈希记录初态、静置后状态、首帧腕部和前视图像。`matched.csv` 按布局列出 16 组结果。`success.csv` 给出各组总计。
- `paired.csv` 的 `one` 和 `zero` 仅一个模块不同。`wins` 是仅前者成功，`losses` 是仅后者成功。两者之差乘 5 即百分点差。8 项检验共用一次 Holm 校正，假定各布局独立、零假设下不一致对的两个方向等概率。`effects.csv` 的主效应是其余模块 8 种取值下的平均差。两因素交互是另两模块 4 种取值下的平均差中差，即成功率 `11 − 10 − 01 + 00`。交互仅作描述。
- 配对复核脚本 `review17.py` 由 Kimi 交付，请求编号 `REQ-20261213-001`。`verify17.py` 独立按布局计算差值，枚举所有不一致对的符号组合，核对 8 项精确双侧检验、校正值、主效应和二阶交互。复核结果保存为 `04_运行日志/review.json`。

## 在工作站复跑闭环

沿用实验 16 的容器、模型和目录布局。需要已有 `exp14-viewpoint-20261209` 中的专家与 Goal、实验 15 和 16 的初态、实验 16 的 `weights/C.safetensors` 及原始 `results/{weights,environment}.json`。大模型、第三方环境和训练示教未放入 Git。脚本会检查检查点、外部依赖及输入清单。复核脚本中的固定摘要用于识别此轮归档，修改运行环境或设计后应另外归档并核对变化。

将本目录下的 `env.sh`、`merge16.py`、`evaluate16.py`、`sim17.py`、`evaluate17.py`、`audit17.py` 和 `protocol17.txt` 按原始 LF 换行放入 `/workspace/outputs` 下新的同级目录，进入该目录后执行以下命令。

```bash
set -eu
mkdir inputs logs results frames
stage() {
  local name="$1" status=0
  bash env.sh "$2" >"logs/$name.log" 2>&1 || status=$?
  echo "$status" >"logs/$name.exit"
  return "$status"
}
stage eval evaluate17.py
stage audit audit17.py
```

`evaluate17.py` 会生成 20 个布局，也可事先将归档中的 `T2.npy` 和 `T2_official.json` 一起复制到 inputs。模型依据四位编码逐张量装配，在载入后核对模型内全部参数。每批运行同任务的 4 个初态，提前结束时补齐批次并丢弃填充预测。评测沿用实验 16 的 Qwen 模板、两路 224 像素输入、中心裁剪和每次 8 步的动作预测。CPU 校验只读取检查点和已锁定的设计，原运行在闭环评测期间独立执行。请用新目录复跑，避免脚本跳过已经存在的批次文件。
