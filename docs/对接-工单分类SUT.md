# 工单分类 SUT 对接文档

> 被测对象：`C:\Users\chuan\Documents\deepseek-harness\ticket-classifier-workspace`（HEAD `26f6e73`，工作树干净）
> 需求来源：`docs/第二被测对象-需求.md`（v1，已冻结）
> 校验时间：2026-11-25。**结论先行**：40 条用例与我方 `EvalCase` 契约完全兼容（我方 pydantic 直接解析通过，0 报错）；
> 回放 dump 是 schema v1，但**我方现有 `ReplaySUT` 读不了它**（字段名不同），需要新增一个适配器；
> 指标由我方独立复算，与对方 `accuracy.md` 完全一致（v1 38/40、v0 32/40）。

---

## 1. 交付物与溯源

| 文件 | 规模 | sha256（前 12） | 说明 |
|---|---|---|---|
| `handoff/cases_ticket.jsonl` | 40 行 | `f076c0960b35` | 评测集（EvalCase JSONL） |
| `handoff/sut_dump_ticket.jsonl` | 40 行 | `700d5a617c23` | v1 回放（0 error） |
| `handoff/sut_dump_ticket_v0.jsonl` | 40 行 | `93840236e815` | v0 弱化版回放（用来证明 diff 抓得到退化） |
| `handoff/manifest.json` | — | — | v1 溯源清单 |
| `handoff/manifest_v0.json` | — | — | v0 溯源清单 |
| `handoff/accuracy.md` | — | — | 准确率 / 混淆矩阵 / 一致性 / 成本 / 局限 |
| `handoff/label_guide.md` | 与 `docs/label_guide.md` 逐字节相同 | — | 五类边界、P1–P3、拒答四条 |

溯源字段（`manifest.json` v1 / `manifest_v0.json`）：

| 字段 | v1 | v0 |
|---|---|---|
| `model` / `temperature` | `deepseek-flash` / `0.0` | 同 |
| `prompt_version` | `473935d98a7e` | `2ffa13e7f722` |
| `sut_git_sha` | `a771fda08e477d01a91746d9ae1536751d9543a8` | `4072556b29e1c1f4321a2b75318708d33756dbe2` |
| `created_at` | `2026-11-25T00:49:11Z` | `2026-11-25T00:52:41Z` |
| `runtime_s` / `total_cost_cny` | 44.1 / 0.022603 | 39.1 / 0.017636 |
| `dirty_worktree` | false | false |

我方独立算出的两个指纹（**与 manifest 一致**）：

- 文件级 `sha256(cases_ticket.jsonl)` = `f076c0960b3546298756fbc62abb472042c31029e5c7fa5b5e0cc2907c3dbec9`
- 内容级 `dataset_hash`（按 `case_id` 排序、排除 `meta`，`dataset.py:dataset_hash`）=
  `3d2cdfee145e432baedd94010cc1b1e30a781288834e6d6fcbd0a2c7ea8175a7`

> 注意：`sut_git_sha` 是**产出 dump 时**的代码提交，不是当前 HEAD（`26f6e73` 之后只加了产物与文档）。
> 我方记录 `git_sha` 时要填 `a771fda…`，填当前 HEAD 会让溯源指向一段没参与生成的代码。

---

## 2. 独立校验结果

校验不用对方的 `scripts/check_handoff.py`，而是用我方模型 + 自写脚本逐项过契约（脚本用完即删）。
对方脚本也各自跑了一遍，两份 dump 均 `exit 0`。

| 检查项 | 结果 |
|---|---|
| 40 行 cases 用 `EvalCase.model_validate` 解析（`extra="forbid"`） | 通过，0 报错 |
| `case_id` 唯一且为 `t001`–`t040` | 通过 |
| `expected.doc_urls == []` | 40/40 |
| `expected.keywords[0]` ∈ 五类代码（非拒答 34 条） | 34/34 |
| 拒答 6 条的 `keywords` / `answer_terms` 为空 | 与需求 §152 一致 |
| `context` 恒 `null`、`weight` 恒 `1.0` | 40/40 |
| `tags` 带 `split:dev` / `split:holdout` | 28 / 12 |
| dump 与 cases 的 `case_id` 集合一致 | 通过 |
| dump 的 `citations` / `retrieved_urls` / `context_urls` 全空 | 40/40 |
| `extra.rule_gate` ∈ 五值 | `passed` 34 / `llm_abstain` 3 / `out_of_scope` 3 |
| 拒答行 `units == []` 且 `extra.decision is null` | 6/6 |
| `passed` 行的 `decision.category` ∈ 五类、`units[0]` 非空 | 34/34 |
| `error` 行 | 0 |
| `prompt_version`（文件 / manifest / dump）三处一致 | `473935d98a7e` |
| `manifest.dataset_sha256` 与 cases 文件一致 | 通过 |

分布（我方复算）：类别 `INFRA 7 / APP 7 / DATA 7 / ACCESS 7 / BILLING 6` + 拒答 `6`；
优先级 `P1 12 / P2 16 / P3 6`；`needs_human=true` `24/34`。

**指标复算**（按 `extra.decision.category == expected.keywords[0]`，拒答样本按是否拒答计）：

| 口径 | 命中 | 准确率 | 与 `accuracy.md` |
|---|---|---|---|
| v1 | 38/40 | 0.950 | 一致 |
| v0 | 32/40 | 0.800 | 一致 |
| 拒答 6 条 | 6/6 | 1.000 | 一致 |

两处漏判与对方报告一致：`t024`（gold DATA，判 APP）、`t033`（gold BILLING，判 APP），都是标注口径争议。

---

## 3. 与需求文档的四处差异

不是缺陷，但都要落进文档，否则后续会当成 bug 或重复讨论。

| # | 项 | 需求怎么写 | 实际交付 | 影响与处理 |
|---|---|---|---|---|
| 1 | 拒答样本的 `keywords` | §151「`keywords[0]` 固定为 gold 类别代码」，§152 又说拒答样本可为空 | 6 条拒答样本 `keywords=[]` | 两句互相矛盾。按 §152 处理（拒答没有类别），**§151 已改成"非拒答样本"**；我方 `label_exact` 对 `must_abstain` 直接不适用 |
| 2 | 第五个 `rule_gate` | 只给 `passed` / `short` / `out_of_scope` / `llm_abstain` | 增加 `model_error`（error 非空、abstained=false、decision=null、units=[]） | 对方是对的：旧四值无法表达"调模型失败"。适配器按五值实现；本次 40 行没出现 `model_error` |
| 3 | 4 条 hard 样本 | §163 要求 5×6 + 拒答 6 + hard 4 | 数量对（34 非拒答 = 30 + 4），但**没有 `hard` 标签** | 报告无法单独看 hard 子集；要么补 `tags: hard`，要么承认不做子集分析 |
| 4 | gold 是否人工校对 | §7 要求人工校对 | `labels/label_review.csv` 的 `review_*` 四列 40 行**全空** | 95% 是"agent 预标 vs 模型"，不是人工真值；两处漏判正好落在标注争议上 |

---

## 4. 我方对接方案

### 4.1 需要的三个新组件（都不改现有行为）

| 组件 | 文件 | 行为 | 测试 |
|---|---|---|---|
| `JsonlReplaySUT` | `src/evalrunner/sut_jsonl.py` | 读 schema v1：`case_id / units / text / citations / retrieved_urls / context_urls / abstained / error / latency_ms / ttft_ms / cost_cny / extra`；`answer.units ← units`、`text ← text`、`extra` 原样保留；缺行返回 error 不抛异常 | 8 条 |
| `LabelExactScorer` | `src/evalrunner/scorers/label.py` | `name="label_exact"`；`must_abstain` → `value=None` 不适用（交给 `abstain_guard`）；否则 `extra.decision.category == expected.keywords[0]` → `1.0 / 0.0`，`passed` 同值；`detail` 存 `gold`、`predicted`、`needs_human` | 6 条 |
| `--scorers` 选择 | `cli.py` | 逗号分隔，例如 `label_exact,abstain_guard`；缺省仍是现有四件套，`--no-judge` / `--no-embedding` 保持兼容 | 3 条 |

### 4.2 为什么工单 SUT 必须能关掉 `keyword_hit`

实测：34 条非拒答样本的 `keyword_hit` 命中 **34/34**（平均每条命中 10.7 个关键词）。
原因是 `units[0]` 会复述工单原文，而 `expected.keywords[1:]` 恰好就是原文里的证据词——
关键词分在工单任务上恒为 1.0，不区分好坏，还会在 `diff` 里制造假的"改善/退化"。
所以工单 SUT 的默认评分口径应是 `label_exact + abstain_guard`。

### 4.3 溯源怎么填

`manifest.json` 的字段名与我方 `read_sidecar` 期望的 `report_*.json` 不同（我方读 `model` / `temperature` 顶层键），
所以**暂不直接吃 manifest**，命令行显式声明、`provenance_sources` 标 `declared`：

```powershell
--git-sha a771fda08e477d01a91746d9ae1536751d9543a8 --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e
```

### 4.4 接通后的计划命令（`jsonl-replay` 与新 scorer 落地后可用）

```powershell
$T = "C:\Users\chuan\Documents\deepseek-harness\ticket-classifier-workspace\handoff"
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset "$T\cases_ticket.jsonl" `
  --sut jsonl-replay --results "$T\sut_dump_ticket.jsonl" `
  --scorers label_exact,abstain_guard `
  --git-sha a771fda08e477d01a91746d9ae1536751d9543a8 `
  --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --out runs/ticket-v1

# v0 对照：同一数据集、换 dump 与 prompt_version
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset "$T\cases_ticket.jsonl" `
  --sut jsonl-replay --results "$T\sut_dump_ticket_v0.jsonl" `
  --scorers label_exact,abstain_guard `
  --git-sha 4072556b29e1c1f4321a2b75318708d33756dbe2 `
  --model deepseek-flash --temperature 0 --prompt-version 2ffa13e7f722 `
  --out runs/ticket-v0

.\.venv\Scripts\python.exe -m evalrunner diff --baseline <v0-run-id> --candidate <v1-run-id> --out runs/ticket-diff
```

**实际数字**（2026-11-25 接通后端到端跑出来，见 §7）：

| 指标 | v1 | v0 |
|---|---|---|
| `label_exact.pass_rate`（分母 34） | 32/34 = **0.941** | 26/34 = **0.765** |
| `abstain_guard.pass_rate`（分母 6） | 6/6 = 1.000 | 6/6 = 1.000 |
| 类别命中合计（含拒答判对） | 38/40 = 0.950 | 32/40 = 0.800 |
| `n_errors` | 0 | 0 |
| diff（v0→v1） | **improved 7 / regressed 1**（`t024`）/ unchanged 72 | — |

> 两个 scorer 的分母不同，别把 `label_exact 0.941` 与"总体 38/40 = 0.95"混着说：
> 0.941 是"该给类别的 34 条里对了 32 条"，另外 6 条拒答由 `abstain_guard` 单独判。

数据集 hash `3d2cdfee…` 接通后写进测试锁住，防止用例被悄悄改动。

### 4.5 要不要接实时 HTTP 服务

不必要。对方的 `POST /v1/classify`（8021）能跑，但回放已经覆盖"同一 SUT 换实现"的论证，
且回放零成本、可进 CI。实时服务留作演示时的手动验证：`curl /healthz` 看 `prompt_version` 是否 `473935d98a7e`。

---

## 5. 风险与引用口径

1. **单次 run 不稳定**：对方三次跑 v1 得 37/38/38，`t031` 翻档过一次。对比必须用**同一份 dump**，不要拿两次独立冷跑比。
2. **n 很小**：40 条里一条 = 2.5pp；holdout 12 条里一条 = 8.3pp，"holdout 83.3%" 与 "dev 100%" 的差在 n=12 下没有统计意义。
3. **holdout 不是分布外**：同一人、同一套口径、同一批句式，只是留出 12 条。
4. **95% 不是能力上界**：gold 未人工校对，且 prompt 曾按 dev 的三条错判调过一次（holdout 因此从 12/12 掉到 10/12）。
5. 成本数字依赖 2026-11-25 的官方单价与 ECB 汇率快照，模型调价后会失真。

---

## 6. 我方待办（约 3 h）

| 项 | 产物 | 估算 |
|---|---|---|
| 1. `JsonlReplaySUT` | `src/evalrunner/sut_jsonl.py` + 8 测试 | 1.0 h |
| 2. `LabelExactScorer` | `src/evalrunner/scorers/label.py` + 6 测试 | 1.0 h |
| 3. `--scorers` 选择 | `cli.py` + 3 测试 | 0.5 h |
| 4. 接通并验收 | `runs/ticket-v1`、`runs/ticket-v0`、diff；把数字写回本文与验收第 5 条 | 0.5 h |

完成后，`docs/周计划与验收.md` 第 5 条（两个 SUT 走同一套 Runner）即可打勾，
证据是：同一 `Runner`/`Store`/`report`/`diff` 代码路径，输入只有 `--sut` 与 `--scorers` 不同。

---

## 7. 执行记录（2026-11-25，已完成）

### 7.1 代码

| 文件 | 内容 | 测试 |
|---|---|---|
| `src/evalrunner/sut_jsonl.py` | `JsonlReplaySUT`（`name="jsonl-replay"`）：字段搬运、text 缺失回退 units 拼接、缺行返回 error、`extra` 原样透传 | `tests/test_sut_jsonl.py` 8 条 |
| `src/evalrunner/scorers/label.py` | `LabelExactScorer`（`label_exact` v1）：`decision.category == keywords[0]`；拒答不适用；**缺 `decision` 记 0 分而不是不适用**（否则 SUT 崩掉时分母变小） | `tests/test_scorers_label.py` 6 条 |
| `src/evalrunner/cli.py` | `--sut jsonl-replay`；`--scorers`（逗号分隔，未知名字由 argparse 退 2）；`abstain_guard` 始终补上 | `tests/test_cli.py` +4 |

全量：**303 passed**（原 285 + 18）；mypy 29 文件无错。

### 7.2 端到端实跑

```powershell
# 两次 run 用各自的 --out，避免 run.md / run.json 互相覆盖（DB 共用一份）
.\.venv\Scripts\python.exe -m evalrunner run --dataset "...\handoff\cases_ticket.jsonl" `
  --sut jsonl-replay --scorers label_exact --model deepseek-flash --temperature 0 `
  --db runs\ticket\eval.db --out runs\ticket\v1 --results "...\handoff\sut_dump_ticket.jsonl" `
  --git-sha a771fda... --prompt-version 473935d98a7e --run-id ticket-v1
# v0 同理：--results sut_dump_ticket_v0.jsonl、不同 git-sha / prompt-version、--out runs\ticket\v0

.\.venv\Scripts\python.exe -m evalrunner diff --db runs\ticket\eval.db `
  --baseline ticket-v0 --candidate ticket-v1 --out runs\ticket\diff --fail-on-regression
```

结果：v1 `label_exact 32/34 = 0.941`、`abstain_guard 6/6`、0 error、成本 ¥0.0226（SUT 侧成本，来自 dump）；
v0 `26/34 = 0.765`、`6/6`、¥0.0176。diff `improved 7 / regressed 1 / unchanged 72`，`--fail-on-regression` 退 **3**。

### 7.3 一处意外的真实信号

v0→v1 不是"纯改善"：**7 条变对、1 条变错**（`t024` 在 v0 被判 `DATA` 正确，v1 改判 `APP` 错）。
对方 `accuracy.md` 只报了各自的总准确率（80% → 95%），看不出这条回归——这正是 diff 门禁存在的理由，
也说明 `--fail-on-regression` 在这类"换 prompt"的改动上会真的拦下来。要不要接受这条回归是人的决定，不是工具的。

### 7.4 已知小坑

- 同一次 `--out` 跑两个 run 会互相覆盖 `run.md` / `run.json`（DB 不受影响）。要么各自给 `--out`，要么后跑的那个覆盖。已在上面命令里规避。
- `run.md` 把 `git_sha` / `model` / `prompt_version` 标成「人工声明」是对的：manifest 不是我方 `read_sidecar` 认的格式，这几项只能手传。
