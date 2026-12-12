# 九工位实测复核 — 成功率表

配对键 (task, layout, station, reset_seed), 每格 n=8。
参考行 = 同任务独立专家(independent)在自身工位的成功率。

## 布局 fixed_table

### independent

|                      |   T1 |   T2 |    T3 |   T4 |
|:---------------------|-----:|-----:|------:|-----:|
| -9 cm                | 87.5 |  0   |  62.5 |    0 |
| -3 cm                | 62.5 | 87.5 |  87.5 |   75 |
| +3 cm                | 25   | 87.5 | 100   |  100 |
| +9 cm                |  0   | 62.5 |   0   |  100 |
| 同任务专家自工位参考 | 87.5 | 87.5 | 100   |  100 |

### mean

|                      |   T1 |    T2 |   T3 |    T4 |
|:---------------------|-----:|------:|-----:|------:|
| -9 cm                | 62.5 |   0   |    0 |  62.5 |
| -3 cm                | 87.5 | 100   |  100 | 100   |
| +3 cm                | 37.5 | 100   |  100 |  87.5 |
| +9 cm                | 87.5 |  50   |   25 |  12.5 |
| 同任务专家自工位参考 | 87.5 |  87.5 |  100 | 100   |

### merged_goal_base

|                      |   T1 |    T2 |    T3 |   T4 |
|:---------------------|-----:|------:|------:|-----:|
| -9 cm                | 75   |   0   |  50   |    0 |
| -3 cm                | 50   |  87.5 |  87.5 |  100 |
| +3 cm                | 37.5 | 100   | 100   |  100 |
| +9 cm                |  0   |  50   |  25   |  100 |
| 同任务专家自工位参考 | 87.5 |  87.5 | 100   |  100 |

### original_base

|                      |   T1 |   T2 |   T3 |   T4 |
|:---------------------|-----:|-----:|-----:|-----:|
| -9 cm                |  0   |  0   |    0 |    0 |
| -3 cm                |  0   |  0   |    0 |    0 |
| +3 cm                |  0   |  0   |    0 |    0 |
| +9 cm                |  0   |  0   |    0 |    0 |
| 同任务专家自工位参考 | 87.5 | 87.5 |  100 |  100 |

## 布局 moving_table

### independent

|                      |   T1 |   T2 |    T3 |    T4 |
|:---------------------|-----:|-----:|------:|------:|
| -9 cm                |  100 |    0 |  87.5 |  37.5 |
| -3 cm                |  100 |  100 | 100   |  75   |
| +3 cm                |  100 |  100 |  87.5 | 100   |
| +9 cm                |  100 |    0 | 100   | 100   |
| 同任务专家自工位参考 |  100 |  100 |  87.5 | 100   |

### mean

|                      |    T1 |    T2 |    T3 |    T4 |
|:---------------------|------:|------:|------:|------:|
| -9 cm                |  37.5 |   0   | 100   |  62.5 |
| -3 cm                |  87.5 |  87.5 | 100   |  87.5 |
| +3 cm                |  87.5 | 100   | 100   |  87.5 |
| +9 cm                | 100   |  25   | 100   |  75   |
| 同任务专家自工位参考 | 100   | 100   |  87.5 | 100   |

### merged_goal_base

|                      |   T1 |   T2 |    T3 |    T4 |
|:---------------------|-----:|-----:|------:|------:|
| -9 cm                |   75 |    0 |  87.5 |  25   |
| -3 cm                |  100 |  100 |  87.5 | 100   |
| +3 cm                |  100 |  100 |  87.5 | 100   |
| +9 cm                |  100 |    0 | 100   |  87.5 |
| 同任务专家自工位参考 |  100 |  100 |  87.5 | 100   |

### original_base

|                      |   T1 |   T2 |   T3 |   T4 |
|:---------------------|-----:|-----:|-----:|-----:|
| -9 cm                |    0 |    0 |  0   |    0 |
| -3 cm                |    0 |    0 |  0   |    0 |
| +3 cm                |    0 |    0 |  0   |    0 |
| +9 cm                |    0 |    0 |  0   |    0 |
| 同任务专家自工位参考 |  100 |  100 | 87.5 |  100 |

## 成功数总览 (按范围)

| method           | layout       | scope     |   n |   success |   rate |
|:-----------------|:-------------|:----------|----:|----------:|-------:|
| independent      | fixed_table  | overall   | 288 |       159 |   55.2 |
| independent      | fixed_table  | home      |  32 |        30 |   93.8 |
| independent      | fixed_table  | other_arm |  96 |        45 |   46.9 |
| independent      | fixed_table  | unseen    | 160 |        84 |   52.5 |
| independent      | moving_table | overall   | 288 |       227 |   78.8 |
| independent      | moving_table | home      |  32 |        31 |   96.9 |
| independent      | moving_table | other_arm |  96 |        72 |   75   |
| independent      | moving_table | unseen    | 160 |       124 |   77.5 |
| mean             | fixed_table  | overall   | 288 |       170 |   59   |
| mean             | fixed_table  | home      |  32 |        22 |   68.8 |
| mean             | fixed_table  | other_arm |  96 |        59 |   61.5 |
| mean             | fixed_table  | unseen    | 160 |        89 |   55.6 |
| mean             | moving_table | overall   | 288 |       216 |   75   |
| mean             | moving_table | home      |  32 |        24 |   75   |
| mean             | moving_table | other_arm |  96 |        75 |   78.1 |
| mean             | moving_table | unseen    | 160 |       117 |   73.1 |
| merged_goal_base | fixed_table  | overall   | 288 |       160 |   55.6 |
| merged_goal_base | fixed_table  | home      |  32 |        29 |   90.6 |
| merged_goal_base | fixed_table  | other_arm |  96 |        48 |   50   |
| merged_goal_base | fixed_table  | unseen    | 160 |        83 |   51.9 |
| merged_goal_base | moving_table | overall   | 288 |       221 |   76.7 |
| merged_goal_base | moving_table | home      |  32 |        28 |   87.5 |
| merged_goal_base | moving_table | other_arm |  96 |        72 |   75   |
| merged_goal_base | moving_table | unseen    | 160 |       121 |   75.6 |
| original_base    | fixed_table  | overall   | 288 |         0 |    0   |
| original_base    | fixed_table  | home      |  32 |         0 |    0   |
| original_base    | fixed_table  | other_arm |  96 |         0 |    0   |
| original_base    | fixed_table  | unseen    | 160 |         0 |    0   |
| original_base    | moving_table | overall   | 288 |         0 |    0   |
| original_base    | moving_table | home      |  32 |         0 |    0   |
| original_base    | moving_table | other_arm |  96 |         0 |    0   |
| original_base    | moving_table | unseen    | 160 |         0 |    0   |
