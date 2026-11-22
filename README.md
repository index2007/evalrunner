# evalrunner

轻量级 LLM 评测/回归工具：JSONL 用例 → 多 scorer 打分 → SQLite 落库 → 与基线 diff 出退化清单。

**状态：D1 契约层完成；D2 进行中（文本标准化已落地，51 条测试全绿）。**

首个被测对象（SUT）是 `oncall-copilot`（只读，通过 HTTP 或结果文件交互，不共享代码与 venv）。

## 从这里读

1. `docs/交接文档.md` — 开工前置、环境约束、素材路径、已知坑
2. `docs/周计划与验收.md` — 7 天任务与验收 7 条
3. `docs/与oncall的关系.md` — 与 On-call Copilot 的连接通道、数据契约、口径与边界
4. `docs/D1-契约.md` — **当前生效的字段与口径定义**（v0.2，已冻结）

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

# 测试
.\.venv\Scripts\python.exe -m pytest -q
```

## 目录

```
docs/      四份文档（三份交接 + D1 契约）
datasets/  oncall_cases_raw.jsonl（原始，只读）
           oncall_cases.jsonl（EvalCase，脚本生成）
           case_ids.txt（case_id 账本，只增不删）
src/       evalrunner/{models,protocol,dataset,cli}.py
tests/     36 条测试 + fixtures/cases_mini.jsonl（5 条最小样例）
```

## 已实现

| 能力 | 位置 | 验收 |
|---|---|---|
| 五个模型 + 校验 | `src/evalrunner/models.py` | 序列化往返、拒绝空 case_id/空 expected、拒绝未知字段 |
| Scorer 协议 | `src/evalrunner/protocol.py` | 运行时 `isinstance` 检查，缺 version 不算 scorer |
| 文本标准化 + 关键词匹配 | `src/evalrunner/text.py` | 15 条边界测试；gold 自命中 37/40（下限 36 已钉进测试） |
| raw→EvalCase 转换 | `src/evalrunner/dataset.py` | 50 条、40 正 10 负、逐字段与 raw 一致 |
| 内容级 dataset_hash | 同上 | 改内容必变；改 meta/格式不变；与顺序无关 |
| case_id 账本 | 同上 | 只增；退役只告警不删 |
| CLI 骨架 | `src/evalrunner/cli.py` | `convert` 可用；`run/diff/calibrate` 占位，调用退出码 2 |

当前数据集 hash：`c4ac9c5217e90be042b47ccc12c504de0701a1b326134cd86bd5abbeb2c171f2`（测试里锁住）。

## 环境坑（本机实测，别再踩）

1. **Windows 沙箱下 `0o700` 目录不可用**：pytest 的 `tmp_path` 和 `tempfile.mkdtemp` 都按 0o700 建目录，目标 ACL 只给 owner，沙箱 token 不是 owner → 读写都 `WinError 5`。用 `tests/conftest.py` 的 `tmp_dir`（`Path.mkdir`，默认权限）。
2. **`-p no:cacheprovider` 已写进 `pyproject.toml`**：pytest 缓存写盘要原子替换临时目录，同样被拒。
3. **装依赖必须带镜像**：默认源 51 kB/s，2 分钟预算装不完 pydantic-core。
4. `.tmp/pytest`、`pytest-cache-files-*` 这类被锁住的残留目录删不掉，已 gitignore，别去较劲。
