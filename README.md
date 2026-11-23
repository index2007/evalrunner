# evalrunner

轻量级 LLM 评测/回归工具：JSONL 用例 → 多 scorer 打分 → SQLite 落库 → 与基线 diff 出退化清单。

**状态：D1 契约层 + D2 三个 scorer + D3 Runner/SQLite + D4 diff/报告 完成（190 条离线测试 + 3 条真实 API 冒烟全绿）。下一站 D5 人工校准实验。**

首个被测对象（SUT）是 `oncall-copilot`（只读，通过 HTTP 或结果文件交互，不共享代码与 venv）。

## 从这里读

1. `docs/交接文档.md` — 开工前置、环境约束、素材路径、已知坑
2. `docs/周计划与验收.md` — 7 天任务与验收 7 条
3. `docs/与oncall的关系.md` — 与 On-call Copilot 的连接通道、数据契约、口径与边界
4. `docs/D1-契约.md` — **当前生效的字段与口径定义**（v0.3，已冻结）
5. `docs/D3-计划.md` — D3 的计划与执行记录（含 50 条端到端实测）；D2 的补记在 `docs/D2-计划.md`
6. `docs/D4-计划.md` — D4 diff/报告的计划、并行分派与验收实测
7. `docs/D5-标注说明.md` — 20 条预标、三档口径与校对方法（校准实验尚未开跑）

## 快速开始

```powershell
# 解释器：便携 3.12.16（本机全局只有 3.14，装不上 torch）
# venv 已建好；重建时用
#   ...\default-workspace\tools\python312\python.exe -m venv .venv
# 依赖（国内网络走镜像，否则 2 分钟装不完）
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pydantic>=2.6 pytest>=8

# CLI（src 布局未做 editable install，venv 里有一条 evalrunner-src.pth 指向 src/）
.\.venv\Scripts\python.exe -m evalrunner --help

# 转换数据集（raw → EvalCase，50 条）
.\.venv\Scripts\python.exe -m evalrunner convert `
  --raw datasets/oncall_cases_raw.jsonl `
  --out datasets/oncall_cases.jsonl `
  --ids datasets/case_ids.txt

# 跑一次评测：replay oncall 的 --dump-results，三个 scorer 打分，落 SQLite
# 冷跑约 45 s；同输入重跑 0.2 s（缓存全命中）
.\.venv\Scripts\python.exe -m evalrunner run `
  --dataset datasets/oncall_cases.jsonl --sut oncall-replay `
  --results ..\default-workspace\oncall-copilot\eval\results_d7.jsonl --variant full `
  --repo ..\default-workspace\oncall-copilot `
  --sidecar ..\default-workspace\oncall-copilot\eval\report_d7.json `
  --prompt-file ..\default-workspace\oncall-copilot\app\core\prompts.py `
  --oncall-env-file ..\default-workspace\.secrets\oncall-copilot.env `
  --out runs

# 与基线对比：四类变化（改善 / 退化 / 新增 / 消失），出 diff.md + diff.json
# --fail-on-regression 时有退化退出码 3（CI 用）
.\.venv\Scripts\python.exe -m evalrunner diff `
  --baseline <run_id> --candidate <run_id> `
  --out runs/diff.md --fail-on-regression

# 测试（默认不联网、不花钱）
.\.venv\Scripts\python.exe -m pytest -q

# 真实 API 冒烟（会打 embedding 与 judge，各 1–2 次调用）
.\.venv\Scripts\python.exe -m pytest -m live -q
```

## 三个 scorer 的口径（改了就升 version）

| scorer | value | passed | 不看模型的路径 |
|---|---|---|---|
| `keyword_hit` | 命中比例 | 任意命中（与 oncall 同口径） | 全部 |
| `semantic_sim` | 最大余弦（原值落 `detail.cos_raw`） | cos ≥ 0.70 | 全部（远程 embed） |
| `llm_judge` | correct 1.0 / partial 0.5 / wrong 0.0 | verdict == correct | 关键词命中即判过，标 `keyword_prejudged=True` |

judge 缓存 key = `sha256(model | prompt_version | scorer_version | gold | candidate)`；`prompt_version` 由提示词模板正文算出，改一个字缓存自动失效。embedding 缓存 key = `sha256(model | text)`，命中是可复现的前提——远程 embedding 同文本两次调用仍有约 0.0023 的逐维漂移。

## 目录

```
docs/      交接与契约 + D1/D2/D3/D4 计划与执行记录
datasets/  oncall_cases_raw.jsonl（原始，只读）
           oncall_cases.jsonl（EvalCase，脚本生成）
           case_ids.txt（case_id 账本，只增不删）
src/       evalrunner/
             models.py protocol.py dataset.py text.py cache.py env.py cli.py
             sut.py provenance.py runner.py store.py diff.py report.py
             clients/   embed.py（远程 embedding）judge.py（GLM）
             scorers/   keyword.py semantic.py judge.py
tests/     190 条离线 + 3 live + fixtures/cases_mini.jsonl
runs/      eval.db + run.md/json + diff.md/json（gitignore，一条命令重建）
```

## 已实现

| 能力 | 位置 | 验收 |
|---|---|---|
| 五个模型 + 校验 | `src/evalrunner/models.py` | 序列化往返、拒绝空 case_id/空 expected、拒绝未知字段 |
| Scorer 协议 | `src/evalrunner/protocol.py` | 运行时 `isinstance` 检查，缺 version 不算 scorer |
| 文本标准化 + 关键词匹配 | `src/evalrunner/text.py` | 15 条边界测试；gold 自命中 37/40（下限 36 已钉进测试） |
| 两个缓存（embedding / judge） | `src/evalrunner/cache.py` | 只追加；改 model/正文/提示词版本必未命中 |
| 远程 embedding 客户端 | `src/evalrunner/clients/embed.py` | 批量、去重、4xx 不重试、5xx 重试、跨实例复用落盘缓存 |
| GLM judge 客户端 | `src/evalrunner/clients/judge.py` | JSON 解析容错、空串重试、`max_tokens<512` 直接拒绝 |
| 三个 scorer | `src/evalrunner/scorers/` | keyword / semantic / judge，各 10–11 条边界测试 |
| raw→EvalCase 转换 | `src/evalrunner/dataset.py` | 50 条、40 正 10 负、逐字段与 raw 一致 |
| 内容级 dataset_hash | 同上 | 改内容必变；改 meta/格式不变；与顺序无关 |
| case_id 账本 | 同上 | 只增；退役只告警不删 |
| CLI 骨架 | `src/evalrunner/cli.py` | `convert` 可用；`run` 已接 Runner；`diff/calibrate` 占位，退出码 2 |
| SUT 适配器 | `src/evalrunner/sut.py` | `SUTAdapter` 协议 + `ReplaySUT`（variant 过滤、缺行报错、旧 dump 没有 context_urls） |
| 溯源装配 | `src/evalrunner/provenance.py` | 缺 git_sha/model/temperature/prompt_version 直接拒绝；每字段标 measured/declared |
| Runner | `src/evalrunner/runner.py` | SUT 受控并发（峰值可测）、异常重试、墙钟补时、scorer 崩溃不毁运行 |
| SQLite 三表 | `src/evalrunner/store.py` | 单事务写入、`run_id` 重复拒绝、按 run 查 150 行逐条分数 |
| baseline diff | `src/evalrunner/diff.py` | 四类变化（改善/退化/新增/消失）+ `dataset_mismatch` 警告；15 条测试 |
| 双格式报告 | `src/evalrunner/report.py` | run/diff 各出 Markdown + JSON；13 条测试；缺键渲染 `—` 不炸 |
| `diff` 子命令 | `src/evalrunner/cli.py` | `--fail-on-regression` 退 3；`run` 同时落 `eval.db` + `run.md` + `run.json` |

当前数据集 hash：`c4ac9c5217e90be042b47ccc12c504de0701a1b326134cd86bd5abbeb2c171f2`（测试里锁住）。

## 环境坑（本机实测，别再踩）

1. **Windows 沙箱下 `0o700` 目录不可用**：pytest 的 `tmp_path` 和 `tempfile.mkdtemp` 都按 0o700 建目录，目标 ACL 只给 owner，沙箱 token 不是 owner → 读写都 `WinError 5`。用 `tests/conftest.py` 的 `tmp_dir`（`Path.mkdir`，默认权限）。
2. **`-p no:cacheprovider` 已写进 `pyproject.toml`**：pytest 缓存写盘要原子替换临时目录，同样被拒。
3. **装依赖必须带镜像**：默认源 51 kB/s，2 分钟预算装不完 pydantic-core。
4. `.tmp/pytest`、`pytest-cache-files-*` 这类被锁住的残留目录删不掉，已 gitignore，别去较劲。
