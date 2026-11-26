# evalrunner

轻量级 LLM 评测/回归工具：JSONL 用例 → 多 scorer 打分 → SQLite 落库 → 与基线 diff 出退化清单。

**状态：V1 收尾完成（2026-11-25，D1–D7 全部完成）。** 两个被测对象（oncall RAG + 工单分类非 RAG）共用同一套 Runner/Store/report/diff；四个 scorer；校准实验完成（AI 复核口径）；lint 与 regression 两个 workflow 已在 GitHub Actions 首跑验证（run 45557669791 / 45557669938）；规范阶段 3 已完成；B.8 已移入后续迭代。

> 5 分钟演示：`docs/演示脚本.md`（全程离线、无密钥）。复盘、局限与后续建议：`docs/复盘与后续建议.md`。

首个被测对象（SUT）是 `oncall-copilot`（只读，通过 HTTP 或结果文件交互，不共享代码与 venv）。

## 从这里读

1. `docs/交接文档.md` — 开工前置、环境约束、素材路径、已知坑
2. `docs/周计划与验收.md` — 7 天任务与验收 7 条
3. `docs/与oncall的关系.md` — 与 On-call Copilot 的连接通道、数据契约、口径与边界
4. `docs/D1-契约.md` — **当前生效的字段与口径定义**（v0.3，已冻结）
5. `docs/D3-计划.md` — D3 的计划与执行记录（含 50 条端到端实测）；D2 的补记在 `docs/D2-计划.md`
6. `docs/D4-计划.md` — D4 diff/报告的计划、并行分派与验收实测
7. `docs/D5-标注说明.md` — 20 条三档标注、校对记录（AI 复核，§10.4）与校准结果（§8）
8. `docs/第二被测对象-需求.md` — 第二个 SUT（工单分类）的开发需求与交付契约，交给独立工作区执行
9. `docs/对接-工单分类SUT.md` — 对方交付的独立校验结果、契约差异与接通方案（先读这篇再动手接）
10. `docs/D6-计划.md` — **D6 本体清单**：第二被测对象与 CI 均已完成（含 10 条 checklist 与 Actions 首跑记录）
11. `docs/D6-前置与工程欠账.md` — HTTP SSE 适配器、工程欠账 B.1–B.7 的执行记录；B.8 已移入后续迭代
12. `docs/规范收口-分阶段清单.md` — 静态规范（ruff/mypy）收口的分阶段计划与证据
13. `docs/D7-计划.md` — D7 的计划与执行记录（干净目录实测、演示与简历的交付口径）
14. `docs/演示脚本.md` — **5 分钟演示**：空目录 → 报告 → diff → 制造退化退 3（无密钥）
15. `docs/简历-三行.md` — 三条简历条目、每个数字的出处、面试追问的诚实答法
16. `docs/复盘与后续建议.md` — 交付清单、决策代价、局限、教训、P0–P2 后续建议

## 快速开始

### 从零跑通（只用仓库内数据，无密钥，约 40 s）

在干净副本（无 venv、无 `.secrets`、无 `runs/`）里实测：`304 passed + 1 skipped`、跑完一次报告 + 两次 diff 共 0.71 s。
完整讲解见 `docs/演示脚本.md`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "pydantic>=2.6" "pytest>=8"
$env:PYTHONPATH = "$PWD\src"

# 1) 评测工单分类回放（非 RAG），落 SQLite + run.md/run.json
.\.venv\Scripts\python.exe -m evalrunner run --dataset datasets\ticket\cases_ticket.jsonl `
  --sut jsonl-replay --results datasets\ticket\sut_dump_v1.jsonl --scorers label_exact `
  --git-sha demo --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\demo\eval.db --out runs\demo\a --run-id demo-a

# 2) 再跑一遍并对比：无退化，退 0
.\.venv\Scripts\python.exe -m evalrunner run --dataset datasets\ticket\cases_ticket.jsonl `
  --sut jsonl-replay --results datasets\ticket\sut_dump_v1.jsonl --scorers label_exact `
  --git-sha demo --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\demo\eval.db --out runs\demo\b --run-id demo-b
.\.venv\Scripts\python.exe -m evalrunner diff --db runs\demo\eval.db `
  --baseline demo-a --candidate demo-b --out runs\demo\diff --fail-on-regression

# 3) 改坏一条决策，门禁必须退 3
.\.venv\Scripts\python.exe scripts\make_broken_dump.py `
  --src datasets\ticket\sut_dump_v1.jsonl --dst runs\demo\broken.jsonl --case t001 --category BILLING
.\.venv\Scripts\python.exe -m evalrunner run --dataset datasets\ticket\cases_ticket.jsonl `
  --sut jsonl-replay --results runs\demo\broken.jsonl --scorers label_exact `
  --git-sha demo --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\demo\eval.db --out runs\demo\broken --run-id demo-broken
.\.venv\Scripts\python.exe -m evalrunner diff --db runs\demo\eval.db `
  --baseline demo-a --candidate demo-broken --out runs\demo\diff-red --fail-on-regression
```

### 完整演示（接 oncall，需要本机 oncall 仓库与 `.secrets`）

```powershell
# 解释器：便携 3.12.16（本机全局只有 3.14，装不上 torch）
# venv 已建好；重建时用
#   ...\default-workspace\tools\python312\python.exe -m venv .venv
# 依赖（国内网络走镜像，否则 2 分钟装不完）
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "pydantic>=2.6" "pytest>=8"

# CLI（src 布局未做 editable install，venv 里有一条 evalrunner-src.pth 指向 src/）
.\.venv\Scripts\python.exe -m evalrunner --help

# 转换数据集（raw → EvalCase，50 条）
.\.venv\Scripts\python.exe -m evalrunner convert `
  --raw datasets/oncall_cases_raw.jsonl `
  --out datasets/oncall_cases.jsonl `
  --ids datasets/case_ids.txt

# 跑一次评测：replay oncall 的 --dump-results，四个 scorer 打分，落 SQLite
# 全冷约 11 s（4 worker：embedding 2.2 s + judge 7 s）；同输入重跑 0.01 s（缓存全命中）
# --max-workers 同时管 SUT 与打分；1 为串行（对照用）
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset datasets/oncall_cases.jsonl --sut oncall-replay `
  --results ..\default-workspace\oncall-copilot\eval\results_d7.jsonl --variant full `
  --repo ..\default-workspace\oncall-copilot `
  --sidecar ..\default-workspace\oncall-copilot\eval\report_d7.json `
  --prompt-file ..\default-workspace\oncall-copilot\app\core\prompts.py `
  --oncall-env-file ..\default-workspace\.secrets\oncall-copilot.env `
  --out runs

# 真实 HTTP SUT：/v1/ask 的 SSE 流式诊断（需先起 oncall，见 docs/D6-前置与工程欠账.md §A.4）
# --resolve-hits 逐条查 /v1/sources 还原召回池 URL；--dump 落成可回放 JSONL
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset datasets/oncall_cases.jsonl --sut oncall-ask-sse `
  --base-url http://127.0.0.1:8017 --resolve-hits `
  --dump runs/http_dump.jsonl --dump-variant http ...

# 第二个被测对象（非 RAG 的工单分类）：回放 schema v1 dump，只跑 label_exact + abstain_guard
# 关键词口径在这种任务上恒命中（候选会复述工单原文），所以显式关掉，见 docs/对接-工单分类SUT.md
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset <ticket>\handoff\cases_ticket.jsonl --sut jsonl-replay `
  --results <ticket>\handoff\sut_dump_ticket.jsonl --scorers label_exact `
  --git-sha a771fda08e477d01a91746d9ae1536751d9543a8 `
  --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\ticket\eval.db --out runs\ticket\v1 --run-id ticket-v1

# 与基线对比：五类变化（改善 / 退化 / 变为不适用 / 新增 / 消失）
# + "新获得的判定"（baseline 侧没有判定）与"判定缺失"（scorer 崩了 / SUT 空输出）
# 不给 --candidate 时会隐式取最新 run，并打警示 + 在报告里标 [隐式]
# --fail-on-regression：有真退化退 3；判定缺失、candidate 少了 scorer/用例、两次数据集不同退 4
# （4 不是退化，是"这次比较不可信"，同样不能放行）；两种情况都必须显式给 --candidate
.\.venv\Scripts\python.exe -m evalrunner diff `
  --baseline <run_id> --candidate <run_id> `
  --out runs/diff.md --fail-on-regression

# 测试（默认不联网、不花钱）
.\.venv\Scripts\python.exe -m pytest -q

# 真实 API 冒烟（会打 embedding 与 judge，各 1–2 次调用）
.\.venv\Scripts\python.exe -m pytest -m live -q

# 本地等价命令：CI 的四道 lint 门（不需要 Actions、不联网）
.\.venv\Scripts\python.exe -m ruff format --check src tests
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -q

# 本地等价命令：CI 的回归门禁（回放 datasets/ticket，绿路径必须退 0）
# 红路径：把某条 decision.category 改坏后再 diff，必须退 3（见 .github/workflows/regression.yml）
.\.venv\Scripts\python.exe -m evalrunner run --dataset datasets\ticket\cases_ticket.jsonl `
  --sut jsonl-replay --results datasets\ticket\sut_dump_v1.jsonl --scorers label_exact `
  --git-sha ci --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\ci\eval.db --out runs\ci\a --run-id ci-a
.\.venv\Scripts\python.exe -m evalrunner run --dataset datasets\ticket\cases_ticket.jsonl `
  --sut jsonl-replay --results datasets\ticket\sut_dump_v1.jsonl --scorers label_exact `
  --git-sha ci --model deepseek-flash --temperature 0 --prompt-version 473935d98a7e `
  --db runs\ci\eval.db --out runs\ci\b --run-id ci-b
.\.venv\Scripts\python.exe -m evalrunner diff --db runs\ci\eval.db `
  --baseline ci-a --candidate ci-b --out runs\ci\diff --fail-on-regression
```

## 四个 scorer 的口径（改了就升 version）

| scorer | value | passed | 不看模型的路径 |
|---|---|---|---|
| `keyword_hit` | 命中比例 | 任意命中（与 oncall 同口径） | 全部 |
| `semantic_sim` | 最大余弦（原值落 `detail.cos_raw`） | cos ≥ 0.70 | 全部（远程 embed） |
| `llm_judge` | correct 1.0 / partial 0.5 / wrong 0.0 | verdict == correct | 关键词命中即判过，标 `keyword_prejudged=True` |
| `abstain_guard` | 拒答 1.0 / 作答 0.0 | `answer.abstained` | 全部（零外部调用） |

**拒答口径（A.6）**：`must_abstain` 样本只由 `abstain_guard` 判定"该不该拒答"；前三个 scorer 在拒答样本上直接不适用（`value=None, reason="must_abstain"`），不再拿"拒答理由"去和 gold 比相似度。前三个 scorer 因此在 A.6 后由 `v1` 升到 `v2`——老 baseline 的 judge 分数不可与新 run 混比。

judge 缓存 key = `sha256(model | prompt_version | scorer_version | gold | candidate)`；`prompt_version` 由提示词模板正文算出，改一个字缓存自动失效。embedding 缓存 key = `sha256(model | text)`，命中是可复现的前提——远程 embedding 同文本两次调用仍有约 0.0023 的逐维漂移。

## 评估器自身的评估（D5 实测）

三条实测，细节与数据来源见 `docs/D5-标注说明.md` §8：

**1. 语义阈值 0.70 落在数据最密集处，±0.05 能翻转 12 条判定**

| threshold | 0.60 | 0.65 | **0.70** | 0.75 | 0.80 |
|---|---|---|---|---|---|
| passed（38 条 scored） | 35 | 29 | **18** | 6 | 1 |
| pass_rate | 0.921 | 0.763 | **0.474** | 0.158 | 0.026 |

38 条里有 25 条的余弦落在 0.64–0.76。**绝对分数不可跨阈值比较**，报告必须写清阈值。

**2. judge 同输入判 3 次：20 条里 8 条档位翻转（flip_rate 0.40）**

| 候选形态 | 条数 | 翻转 | 翻转率 |
|---|---|---|---|
| 正常答案 | 14 | 5 | 0.357 |
| 空答案（拒答类） | 6 | 3 | 0.500 |

主要抖法是 `correct ↔ partial`（e007/e009/e030/e033/e036）。空答案那 6 条是输入构造的产物
（gold 写着"应拒答"，候选是空串），不纯是模型方差。

**3. judge 与复核后标注的一致率 14/20（0.70），两侧都是 AI**

2026-11-25 完成 AI 复核（用户决定以它作为最终校对，不再另做人工校对）：20 条里 1 条改档
（e016 `correct → partial`，理由见 [D5 §10.1](<docs/D5-标注说明.md>)），一致率从 15/20 降到 **14/20**；
不一致是 e007、e016、e027、n001、n003、n008。**标注与 judge 都是 AI**，所以这不是"judge 的人工准确率"，
Cohen's κ 也算不出来（缺第二个人）。

已知局限（≥3 条，完整 9 条见 D5 文档 §9）：

1. 阈值敏感度基于一次 run 的落盘 `cos_raw`；embedding 有 0.0023 漂移，重 embed 后边界条目可能翻面。
2. 3 次重复、20 条的统计力很弱：8/20 的 95% 区间大致 0.19–0.64，只能当方向。
3. 只测了 glm-5.3-flash + 当前 prompt 模板；换模型或改模板必须重测。
4. 语义分测的是"改写相似"，不是"结论一致"（否定句 0.8695 高于同义改写 0.7057）。
5. **两次独立冷跑之间不可比**：judge 每次真调会翻档（D5 实测 20 条翻 8 条）。要判断"改动有没有让结果变差"，
   先固定缓存或用同一份热缓存跑两遍——B.3.2 的并发验收就是靠"同缓存换 worker 数 diff 为 0"。
6. `totals.embedding_http_requests` 只数 embedding，**judge 的 HTTP 次数仍未记录**；慢在 judge 上时这个键帮不上。
7. **标注与校对都是 AI 做的**：20 条完成的是 AI 复核（D5 §10.4），没有真人标注，一致率只能当 AI 对 AI 的吻合度。
8. **文件级 sha 随 checkout 行尾变化**：同一 blob 在 Windows（core.autocrlf）可能是 CRLF、Linux 是 LF，
   `file_sha256` 因此不可跨机比较；**跨机器比较一律用内容级 `dataset_hash`**（它本来就与行尾无关）。

## 目录

```
docs/      交接与契约 + D1/D2/D3/D4/D6 计划与执行记录
datasets/  oncall_cases_raw.jsonl（原始，只读）
           oncall_cases.jsonl（EvalCase，脚本生成）
           case_ids.txt（case_id 账本，只增不删）
           ticket/（第二个 SUT 的 40 条 cases + v1 dump，CI 回放用；溯源见 PROVENANCE.md）
.github/   workflows/lint.yml（ruff format/check + mypy + pytest）
           workflows/regression.yml（回放两遍必须无退化；改坏一条必须退 3）
src/       evalrunner/
             models.py protocol.py dataset.py text.py cache.py env.py cli.py
             sut.py sut_http.py provenance.py runner.py store.py diff.py report.py calibration.py
             clients/   embed.py（远程 embedding）judge.py（GLM）
             scorers/   keyword.py semantic.py judge.py abstain.py
scripts/   make_broken_dump.py（演示/手工验证：把一条决策改坏，供 diff 门禁演练）
tests/     305 条离线 + 3 live + fixtures/cases_mini.jsonl
runs/      eval.db + run.md/json + diff.md/json（gitignore，一条命令重建）
```

## 已实现

| 能力 | 位置 | 验收 |
|---|---|---|
| 五个模型 + 校验 | `src/evalrunner/models.py` | 序列化往返、拒绝空 case_id/空 expected、拒绝未知字段 |
| Scorer 协议 | `src/evalrunner/protocol.py` | 运行时 `isinstance` 检查，缺 version 不算 scorer |
| 文本标准化 + 关键词匹配 | `src/evalrunner/text.py` | 15 条边界测试；gold 自命中 37/40（下限 36 已钉进测试） |
| 两个缓存（embedding / judge） | `src/evalrunner/cache.py` | 只追加；改 model/正文/提示词版本必未命中；读/写/计数持锁，判分线程池可并发（B.3.2） |
| 远程 embedding 客户端 | `src/evalrunner/clients/embed.py` | 批量、去重、4xx 不重试、5xx 重试、跨实例复用落盘缓存；`prepare()` 整轮一次预取（37 次请求 → 5 次） |
| GLM judge 客户端 | `src/evalrunner/clients/judge.py` | JSON 解析容错、空串重试、`max_tokens<512` 直接拒绝；429 优先 `Retry-After`、否则指数退避 + 抖动 |
| 四个 scorer | `src/evalrunner/scorers/` | keyword / semantic / judge / abstain_guard；拒答样本只由 `abstain_guard` 判（A.6） |
| raw→EvalCase 转换 | `src/evalrunner/dataset.py` | 50 条、40 正 10 负、逐字段与 raw 一致 |
| 内容级 dataset_hash | 同上 | 改内容必变；改 meta/格式不变；与顺序无关 |
| case_id 账本 | 同上 | 只增；退役只告警不删 |
| CLI | `src/evalrunner/cli.py` | `convert`/`run`/`diff`/`calibrate` 全部可用；`--sut` 支持 replay 与 `/v1/ask` SSE |
| SUT 适配器 | `src/evalrunner/sut.py` | `SUTAdapter` 协议 + `ReplaySUT`（variant 过滤、缺行报错、旧 dump 没有 context_urls） |
| 第二个 SUT（非 RAG） | `src/evalrunner/sut_jsonl.py` + `scorers/label.py` | `jsonl-replay`（schema v1 回放）+ `label_exact`（类别精确命中）；`--scorers` 可只开需要的 scorer，`abstain_guard` 始终补上 |
| 溯源装配 | `src/evalrunner/provenance.py` | 缺 git_sha/model/temperature/prompt_version 直接拒绝；每字段标 measured/declared |
| Runner | `src/evalrunner/runner.py` | SUT 与打分都受控并发（峰值可测）、异常重试、墙钟补时、scorer 崩溃不毁运行；`totals` 记分段耗时与 `embedding_http_requests`（B.7） |
| SQLite 三表 | `src/evalrunner/store.py` | 单事务写入、`run_id` 重复拒绝、按 run 查 150 行逐条分数 |
| baseline diff | `src/evalrunner/diff.py` | 五类变化 + 新获得的判定 + 判定缺失（`broken`）；`dataset_mismatch` 警告；`--fail-on-regression` 退 3/4 |
| 双格式报告 | `src/evalrunner/report.py` | run/diff 各出 Markdown + JSON；13 条测试；缺键渲染 `—` 不炸 |
| `diff` 子命令 | `src/evalrunner/cli.py` | `--fail-on-regression` 退 3（退化）/ 4（判定缺失或比较不可信）且强制显式 `--candidate`；隐式候选打警示并写进报告；`run` 同时落 `eval.db` + `run.md` + `run.json` |
| 静态门禁 | `pyproject.toml` + `.github/workflows/lint.yml` | `ruff format --check` / `ruff check` / `mypy` / `pytest` 四道门；ruff 从 53 条清到 0，ruff/mypy 配置入库 |
| 回归门禁 | `.github/workflows/regression.yml` + `datasets/ticket/` | 回放两遍必须 0 退化；故意改坏一条决策必须退 3（断言退出码，不让主分支常态变红） |

当前数据集 hash：`c4ac9c5217e90be042b47ccc12c504de0701a1b326134cd86bd5abbeb2c171f2`（测试里锁住）。

## 代码约定

- **一律绝对导入**：`from evalrunner.models import EvalCase`，不写 `from .models import …` / `from ..models import …`。`tests/test_import_style.py` 用 AST 守着这条，违反直接红。
- 改了 scorer 实现就升 `version`（缓存 key 与 baseline 可比性都挂在它上面）。

## 环境坑（本机实测，别再踩）

1. **Windows 沙箱下 `0o700` 目录不可用**：pytest 的 `tmp_path` 和 `tempfile.mkdtemp` 都按 0o700 建目录，目标 ACL 只给 owner，沙箱 token 不是 owner → 读写都 `WinError 5`。用 `tests/conftest.py` 的 `tmp_dir`（`Path.mkdir`，默认权限）。
2. **`-p no:cacheprovider` 已写进 `pyproject.toml`**：pytest 缓存写盘要原子替换临时目录，同样被拒。
3. **装依赖必须带镜像**：默认源 51 kB/s，2 分钟预算装不完 pydantic-core。
4. `.tmp/pytest`、`pytest-cache-files-*` 这类被锁住的残留目录删不掉，已 gitignore，别去较劲。
