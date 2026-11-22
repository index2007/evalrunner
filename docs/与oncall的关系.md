# evalrunner 与 On-call Copilot 的关系与合作边界

> 这是"新工作区"提示的真正内容：两个项目怎么连、连到什么程度、哪些东西必须一致、哪些必须分开。
> 结论：**evalrunner 是尺子，oncall 是零件；尺子要能测别的零件，但它的第一批刻度是在 oncall 上刻出来的。**

---

## 1. 一句话关系

| 角色 | 项目 | 负责什么 |
|---|---|---|
| 被测对象（SUT） | oncall-copilot | 产出一个答案（诊断卡 / 分类结果），以及每次运行的原始结果 |
| 测量工具 | evalrunner | 读用例与结果，打分、落库、对比基线、报退化 |

工具的价值一半来自通用设计，一半来自 oncall 提供的**真实失败样本**（e003 引到真块但无关、e018 gold 没进候选池、e005 上下文重复块）。所以两个项目是"共演"关系，不是"依赖"关系。

---

## 2. 三条连接通道（由松到紧）

| 通道 | 做法 | 优点 | 代价 | 建议 |
|---|---|---|---|---|
| **A. HTTP 黑盒** | evalrunner 调 oncall 的 `POST /v1/diagnose` | 完全解耦，oncall 改实现工具不用动；测的是真实端到端 | 只能看最终输出，测不到中间层 | **默认用它采数据** |
| **B. 离线结果回放** | oncall 用已有的 `--dump-results` 产出 JSONL，evalrunner 读文件评分 | 零网络、可重放历史、天然适合 CI；评分与采集分离 | 依赖 oncall 的 JSONL 字段稳定 | **默认用它做评分与回归** |
| C. 进程内 import | evalrunner 直接 import oncall 的 retriever/reranker | 能测单层 | 两个项目绑死，oncall 一改就断；venv 也要混 | 不做 |

推荐组合：**A 采数据 → B 评分与 diff**。这样 oncall 侧只多一个"导出结果"的约定，evalrunner 侧完全不进 oncall 的进程。

```
报错文本 ──► oncall（检索/重排/生成/校验）──► 诊断卡
                                              │
                                    --dump-results
                                              ▼
                        results.jsonl（逐条：row_id / 输出 / 延迟 / 成本）
                                              │
                                              ▼
        evalrunner：读 cases.jsonl + results.jsonl → 打分 → SQLite → diff → 报告
```

---

## 3. 数据契约（两边必须对齐的字段）

| evalrunner 用例字段 | 来源 | 说明 |
|---|---|---|
| `case_id` | oncall 的 `row_id`（e001…n010） | **一旦分配永不复用**，否则历史 baseline 失效 |
| `input` | oncall 的 `symptom` | 报错文本 |
| `expected` | oncall 的 `gold_root_cause` / `gold_doc_urls` | 允许多值；负样本 expected 为空 |
| `context`（可选） | oncall 的 candidate chunk | 只在测"给定上下文时的生成质量"时需要 |
| `tags`（可选） | domain / negative / resource_type | 用于分组报告（如 nginx 子集） |
| `weight`（可选） | — | oncall 不用；evalrunner 保留，便于后续数据集加权 |

反向约定：evalrunner 的 `Score` 不回写给 oncall。oncall 的评测脚本仍是它自己的（`eval/run_eval.py`），两边**并存**，不是替换——这个边界要在文档里写清楚，否则会被问"为什么不直接合并"。

---

## 4. 必须保持一致的口径（最容易出坑的地方）

1. **分母**：池级 recall@20 的分母是全部可用正样本；引用命中率的分母是作答样本数。两边各写一份必然对不上。
2. **judge 设计**：关键词先判、漏判才调模型；judge 缓存 key 必须含模型名 + prompt 版本（oncall 踩过串结果的坑）。
3. **记录温度与版本**：每条结果记录 `git_sha` + `dataset_hash` + 模型名 + `temperature`。缺任意一项，diff 出来的"退化"可能只是采样噪声。
4. **非确定性声明**：oncall 实测 `temperature=0` 隔天 Top-1 也会从 92.5% 掉到 87.5%。所以 evalrunner 的 diff 必须能区分"真退化"与"单条抖动"（建议：报告里同时给逐条变化与聚合变化，并标注 n 很小时的置信度）。

---

## 5. 各自的边界（互相不侵蚀）

| 事项 | oncall 负责 | evalrunner 负责 |
|---|---|---|
| 语料、索引、检索、生成 | ✅ | ❌ 不复制语料、不重写提示词 |
| 用例集本身 | 提供第一批 50 条 + 失败锚点 | 维护版本、支持第二 SUT 的用例 |
| 评分实现 | 已有 `scoring.py`（单脚本） | 抽象成可插拔 scorer（多套口径并存） |
| 报告 | 自己的 `report_d7.md` 等 | 通用报告 + baseline diff + 历史库 |
| CI | 无 | 提供 PR 回归示例 |

一句话：**oncall 不升级成评测框架，evalrunner 不变成第二个 RAG。**

---

## 6. 共同演进路径（这也是两个项目能连起来的原因）

- oncall 若按 D10 拓展点继续做（多轮追问、告警聚合、反馈闭环），evalrunner 顺势扩展 case 类型（多轮会话 case、fingerprint 合并 case）——工具跟着被测系统长，不需要重写；
- evalrunner 的反馈闭环（好/坏标记）可以反向喂 oncall 的语料与提示词迭代——这是唯一的双向通道，且必须人工确认后合入，不做自动改 prompt。

---

## 7. 简历叙事上怎么讲这层关系

- **不要**说"我做了个评测脚本给项目用"——那是附属品；
- **要**说"我有一个被评估的系统，又把评估这件事做成了可复用的工具；工具的第一批刻度来自前者的真实失败样本"；
- 追问"两个项目什么关系"时，答案是：**尺子与零件**。尺子能测别的零件（第二被测对象），而刻度的校准是在第一个零件上完成的。

---

## 8. 若真的换工作区，只记三件事

1. 数据集**复制**过去（不引用），并在新项目里用数据集 hash 锁版本；
2. oncall 只通过 HTTP 与结果文件来往，不共享 venv、不 import 它的代码；
3. 新项目 `.gitignore` 排掉 `runs/`、venv、`.secrets`；oncall 那边保持只读（不改它，做新项目期间它只当被测对象）。
