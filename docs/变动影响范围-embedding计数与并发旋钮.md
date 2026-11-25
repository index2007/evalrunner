# 变动影响范围：embedding 请求数落库 / 判分并发独立旋钮

> 本文只做影响分析，**不改代码**。两件事互相独立，可以分开做、分开回滚。
> 结论先行：两件都不改评分结果，不需要升 `scorer version`、不需要重跑历史 run；
> A 的改动量比原先估计的小（不碰 `RunRecord`、不碰表结构），B 只是多一个参数。
>
> **后续状态（2026-11-25）**：A 已实现并实测（冷跑 5 次 / 热跑 0 次），执行记录见
> `docs/D6-前置与工程欠账.md` §B.7；B 已按用户要求写进该文件 §B.8 的 Day 计划（⚠ 待触发，条件未满足前不实现）。
> 本文以下内容是当时的分析原文，保留备查。

---

## 0. 结论表

| 项 | 动契约？ | 动表结构？ | 影响评分结果？ | 估算 | 建议 |
|---|---|---|---|---|---|
| A. 整轮 embedding 请求数进 run 记录 | **否** | **否** | 否 | 1–1.5 h | 值得做：报告能解释"这 2.2 s 是 5 次请求还是 37 次" |
| B. 判分并发独立旋钮 | **否** | 否 | 否 | 0.5–1 h | 先不做，除非真要单独压 judge 并发 |

估算为**推测**，未实测；两件事加起来不超过半天。

---

## A. 整轮 embedding 请求数进 run 记录 —— ✅ 已实现（执行记录见 D6 §B.7）

### A.1 口径

记**一次 run 内 embedding 的真实 HTTP 次数**，满足三个约束：

1. **按 run 取增量**，不用累计值——`EmbeddingClient.requests` 从 0 开始，但如果将来复用 client，
   直接读绝对值会串。做法：run 开始前快照，结束后求差；
2. **重试算多次**：一次 429 重试确实占用了时间与配额，报告要能解释墙钟；
3. **不等于文本条数，也不等于缓存命中数**：74 条文本按 `batch_size=16` 是 5 次请求（B.3.1 实测），
   热跑是 0 次。

放哪里：`RunRecord.totals`（`models.py:137`）。`totals` 是自由 `dict[str, float]`，
已经有 `cost_cny` / `elapsed_s` / `elapsed_sut_s` 这类非 scorer 键，加一两个键**不算契约变更**，
也不需要 `ALTER TABLE`——`totals` 整段 JSON 落在 `runs.totals TEXT`（`store.py:22`、`store.py:100`）。

### A.2 影响面

| 层 | 是否影响 | 具体 |
|---|---|---|
| `RunRecord` 模型 | 否 | `totals` 是自由 dict；不加字段、不改 `extra="forbid"` |
| SQLite 表结构 | 否 | 仍是 `runs.totals TEXT`；旧库不用迁移 |
| `dataset_hash` / 缓存 key | 否 | 与数据集、评分文本无关 |
| 报告 | 是 | run.md「成本与耗时」加计数；run.json 自动多两个键 |
| CLI | 否 | 参数不变 |
| diff | 否 | diff 只读 scores，不读 totals |
| 校准 `calibrate` | 否 | 只读 scores |
| 测试 | 是 | 约 +3 条 |
| 文档 | 是 | D1 契约 §1.5 的 totals 说明、README |

### A.3 逐文件改动清单

| 文件 | 位置 | 改动 |
|---|---|---|
| `src/evalrunner/runner.py` | `runner.py:31`（`__init__`）、`runner.py:109`（`_score`）、`runner.py:140`（`_totals`） | run 开始时快照各 scorer 的 `embedder.requests`，结束时求差，写 `totals["embedding_http_requests"]`。读取方式用 `getattr(scorer, "embedder", None)` + `getattr(client, "requests", 0)`，不 import 具体 scorer，避免 Runner 反向依赖 |
| `src/evalrunner/report.py` | `report.py:141-153`（成本与耗时段） | 有键就追加"embedding 请求 N 次"；**缺键整段不渲染**（老 run 没有这个统计，不能显示 0） |
| `tests/test_runner.py` | 文件末尾 | 假 scorer 带计数 client：断言增量、重试算多次、复用 Runner 不串值 |
| `tests/test_report.py` | 同文件 fixture 区 | 有键/无键两种渲染，锁住"缺键不显示 0" |
| `docs/D1-契约.md` | §1.5 `RunRecord.totals` 那行（约 `D1-契约.md:99`） | 补一句：totals 允许放非 scorer 的聚合键，如 `elapsed_s` / `embedding_http_requests` |
| `README.md` | 「已实现」表 Runner 行 | 一句"totals 记录 embedding 请求数" |

**可选扩展**（同一处 helper，+15 行）：顺手记 `judge_http_requests`。判分是更贵的一段，
报告里能直接看到"20 次 judge 调用"更有解释力。建议一起做，但可以分开提交。

### A.4 兼容、风险、回滚

- **老 run**：`totals` 里没有新键，报告走"缺键不渲染"分支；`run.json` 消费者看到的是少两个键，不是 `0`。
- **diff**：totals 不参与比较，历史对比不受影响。
- **回滚**：revert 一个 commit 即可；DB 里已经写进去的键无害（报告只是不认识就会忽略）。
- **风险 1**：Runner 通过鸭子类型读 `scorer.embedder`，改名就静默记 0。用测试锁住，并在
  `SemanticScorer` 上保留 `embedder` 属性名（现在是构造参数，已稳定）。
- **风险 2**：重试让"请求数"大于"批次数"。这是有意的口径，报告里写"次"不写"批"。
- **风险 3**：`--no-embedding` 时计数为 0；报告显示 0 次是**真实的 0**（不是没统计），
  与"缺键不渲染"要区分开——测试里两种都覆盖。

### A.5 验收（做完后跑）

```powershell
# 1. 冷跑：74 条文本 / batch 16 → 期望 embedding_http_requests=5
.\.venv\Scripts\python.exe -m evalrunner run ... --run-id a-cold

# 2. 热跑：期望 0，且 run.md 显示"0 次"，不是"—"
.\.venv\Scripts\python.exe -m evalrunner run ... --run-id a-warm

# 3. 老 run 回放：报告不显示该字段、不报错
.\.venv\Scripts\python.exe -m evalrunner run --run-id ... （读历史 run 的逻辑在 diff/calibrate，不在 run）

# 4. 全量
.\.venv\Scripts\python.exe -m pytest -q
```

注意：`run` 不能"重放"历史 run；验证老 run 兼容性要看 `diff` 的输出和 `Store.load_run` 的读回，
或直接用报告渲染器的单测。

---

## B. 判分并发独立旋钮 —— ⏸ 已写入 D6 §B.8 的 Day 计划（待触发，暂不实现）

### B.1 现状

`Runner(max_workers=4)` 一个值同时管两段：`_execute`（跑 SUT，`runner.py:70`）与
`_score`（判分，`runner.py:109`）。CLI 只有 `--max-workers`（`cli.py:377`），帮助文本写的是
"SUT 与打分的并发上限；1 为串行"。

B.3.2 的实测里这是刻意的取舍（两个阶段峰值不重叠，多一个旋钮就多一个要记录的口径）。
现在要单独控制判分并发，只会因为一个真实需求：**judge 限流**——SUT 想开 8，judge 只想开 2。

### B.2 三个方案

| 方案 | 改动 | 优点 | 缺点 |
|---|---|---|---|
| **A（推荐）** 加 `--score-workers`，缺省跟随 `--max-workers` | Runner 一个参数 + CLI 一个参数 | 默认行为完全不变；`--max-workers 1` 仍是全串行 | 多一个参数要写进帮助与 README |
| B 两个都拆（`--sut-workers` + `--score-workers`） | 两个参数 | 最灵活 | 没人会同时调两个；参数面变大 |
| C 环境变量 | 不动 CLI | 零参数 | 不可见、不可记、CI 里容易忘 |

选 A。**不选 B** 的理由：SUT 并发现在没有独立需求；**不选 C** 的理由：隐式配置比多一个参数更难排查。

### B.3 影响面

| 层 | 是否影响 | 具体 |
|---|---|---|
| `RunRecord` | 否 | worker 数不影响结果，B.3.2 已用"同缓存换 worker 数 diff 0/200"证明；不记进溯源 |
| DB / 报告 | 否 | 不新增列、不新增指标 |
| CLI | 是 | 新增 `--score-workers`；`--max-workers` 帮助文本改成"SUT 并发上限" |
| Runner | 是 | `__init__` 加 `score_workers: int \| None = None`，`_score` 用它 |
| 测试 | 是 | 约 +3 条：默认跟随、独立取值、`--max-workers 1` 全串行不变 |
| 文档 | 是 | README 运行示例、D6 §B.3.2「取舍」段要改口（原来明确说"不拆"） |

### B.4 逐文件改动清单

| 文件 | 位置 | 改动 |
|---|---|---|
| `src/evalrunner/runner.py` | `runner.py:31` | `score_workers=None`；`self.score_workers = max(1, score_workers or max_workers)`；`_score` 的 `ThreadPoolExecutor` 用它 |
| `src/evalrunner/cli.py` | `cli.py:148-154`、`cli.py:377` | 传 `score_workers=args.score_workers`；新增参数，`default=None`，帮助写"缺省同 --max-workers" |
| `tests/test_runner.py` | 并发测试附近 | 独立值下分别测 SUT 与打分的峰值；默认值等价于 `max_workers` |
| `tests/test_cli.py` | 参数解析 | `--score-workers 2` 能传到 Runner（monkeypatch 或假 SUT 计数） |
| `README.md` | 运行示例注释、已实现表 | 两个旋钮的关系 |
| `docs/D6-前置与工程欠账.md` | §B.3.2「取舍」段（`D6-前置与工程欠账.md:215`） | 把"没有拆"改成"当时没拆，B.5 拆了判分侧" |

### B.5 兼容、风险、回滚

- **默认行为不变**：`--score-workers` 不给时等价于现在；`--max-workers 1` 仍然全串行。
- **回滚**：删参数 + 删 `score_workers` 分支；已落库的 run 不受影响（本来就没记）。
- **风险**：judge 并发调高可能触发 429；现有退避（`Retry-After` / 指数 + 抖动）已能扛，
  但 `--score-workers 8` 没有实测数据，文档里不能写"支持 8"。
- **不记进 `RunRecord` 的理由**：它不改变结果，只改变墙钟；记了会让 `scorer_params` 混入运行参数，
  反而误导"改并发会让分数不可比"。

### B.6 验收

1. `--max-workers 4 --score-workers 1`：SUT 峰值 >1、打分峰值 =1；
2. 同一缓存下，默认与 `--score-workers 1` 的 diff 为 0 变化；
3. `--max-workers 1`（不给 score-workers）仍然全串行。

---

## C. 两件事的共同事项

| 事项 | 结论 |
|---|---|
| 升 `scorer version` | **不需要**。两者都不改变任何 score 的 value / passed |
| 重跑历史 run | **不需要**。旧 run 依旧可 diff、可校准 |
| 数据集 / 缓存 | 不受影响；`dataset_hash`、缓存 key 都不动 |
| 表结构迁移 | 不需要（A 走 totals JSON，B 不落库） |
| 提交拆分 | 建议两次提交：`feat(run): 记录 embedding 请求数`、`feat(cli): 判分并发独立旋钮`，各自可回滚 |
| 文档同步 | D1 契约（A）、D6（B 的取舍段）、README（两者） |

---

## D. 建议顺序

1. **先 A**：它是观测能力，做完之后 B 的收益才可量化（"把 judge 并发从 4 调到 2，请求数不变、墙钟变多少"）；
2. **B 等有真实限流需求再做**。现在 4 worker 没触发过 429，多一个没人调的旋钮是负资产；
3. 两件都做完后再更新一次 README 的「已知局限」：并发旋钮只影响墙钟，不影响分数可比性。

---

## E. 如果两件都不做，会怎样

### E.1 不做 A（embedding 请求数不落库）

| 维度 | 后果 |
|---|---|
| 观测 | 报告只能说"耗时 11.4 s"，说不出其中 embedding 是 5 次请求还是 37 次；`cache hit/miss` 只在 CLI 的 stdout 里出现一次，run 落库后就查不回来了 |
| **回归盲区** | 这是最实际的一条：如果有人把 `prepare()` 改坏、退回逐 case 请求，**分数逐位不变、墙钟涨 5 倍**，而 `diff` 只比分数——工具发现不了自己性能退化 |
| 复现/归因 | 想回答"这条 run 为什么慢"只能清缓存重跑（花钱花时间），或 diff `.cache/scorers.jsonl` 这种共享文件，无法归因到某一次 run |
| 不影响 | 正确性、历史 diff、校准都不受影响；不做的代价是"看不见"，不是"算错" |
| 什么时候变疼 | 冷跑变慢要查原因时、CI 超时排查时、调 `batch_size` / 换 embedding 模型时 |
| 现有缓解 | stdout 的 `cache: {'hit':…,'miss':…}` 加墙钟。能看，但都是瞬时输出，不进任何产物 |

一句话：A 缺的是"解释为什么慢"的证据，不是结果正确性。

### E.2 不做 B（判分并发不能单独调）

| 维度 | 后果 |
|---|---|
| 想降 judge 并发只能连坐 SUT | 唯一手段是 `--max-workers 1`，它把 HTTP SUT 也变成串行；`oncall-ask-sse` 单条约 3 s，50 条就从并发几十秒变成 150 s 以上 |
| 想升 SUT 并发就会压 judge | 调大 `--max-workers` 同时放大 judge 并发，可能触发 429；反过来没有"只升 SUT"的开关 |
| 现状 | B.3.2 全冷 4 worker 实测 0 次 judge 失败，没有 429 记录——**当前不改没有实际痛点** |
| 不影响 | 正确性、默认行为、历史 run 都不受影响 |
| 什么时候变疼 | 数据集变大、GLM 收紧限流、或换回 HTTP SUT 跑全量且想压总时长时 |
| 现有缓解 | 改源码里的 `Runner(max_workers=…)`（CLI 无法只调判分），或临时把 `--max-workers` 调到 1 接受 SUT 串行 |

一句话：B 缺的是运维灵活性，不是能力；默认单旋钮在现在的数据量下没有造成过问题。

### E.3 延迟成本（两件事不一样）

| | 现在不做、以后补 | 拖着的额外代价 |
|---|---|---|
| A | 加 1–2 个 totals 键，不需要迁移、不需要重跑 | **有**：拖得越久，历史 run 越缺请求数；想补齐只能清缓存重跑（花钱），或接受那段历史永远是空白 |
| B | 加一个带默认值的参数，默认行为不变 | **几乎没有**：纯功能开关，晚做不影响任何已有数据 |

结论：A 是"早做便宜"的观测投资，B 是"没需求就不做"的开关。两者都**没有技术债式的时间压力**，
但 A 拖久了会留下解释不了的历史 run。
