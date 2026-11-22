# evalrunner

轻量级 LLM 评测 / 回归工具：JSONL 用例 → 多 scorer 打分 → SQLite 落库 → 与基线 diff 出退化清单。

**状态：规划完成，代码未开始（D1 待做）。**

## 从这里读

1. `docs/交接文档.md` — 开工前置、环境约束、素材路径、已知坑（**先读这个**）
2. `docs/周计划与验收.md` — 7 天任务与验收 7 条
3. `docs/与oncall的关系.md` — 与 On-call Copilot 的连接通道、数据契约、口径与边界

## 目录

```
docs/      三份文档
datasets/  oncall_cases_raw.jsonl（50 条原始用例，oncall 字段，D1 转成 EvalCase）
src/       源码（空）
tests/     测试（空）
```

## 首个被测对象

`default-workspace/oncall-copilot`（只读，通过 HTTP 或结果文件交互，不共享代码与 venv）。
