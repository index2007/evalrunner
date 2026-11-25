# 工单分类 SUT 回放数据（CI 用）

来源：`C:\Users\chuan\Documents\deepseek-harness\ticket-classifier-workspace`（交付工作区，HEAD `26f6e73`）。
对接与校验记录见 `docs/对接-工单分类SUT.md`；CI 清单见 `docs/D6-计划.md`。

| 文件 | 内容 | sha256 |
|---|---|---|
| `cases_ticket.jsonl` | 40 条评测集（EvalCase JSONL） | `f076c0960b3546298756fbc62abb472042c31029e5c7fa5b5e0cc2907c3dbec9` |
| `sut_dump_v1.jsonl` | v1 回放 dump（40 行，0 error） | `700d5a617c235a3a0fc50fa6b6251a06ec936503d21b995ca546633fca48b3e7` |

溯源（来自对方 `manifest.json`）：

- `model=deepseek-flash`、`temperature=0.0`、`prompt_version=473935d98a7e`
- `sut_git_sha=a771fda08e477d01a91746d9ae1536751d9543a8`（产出 dump 时的代码提交，不是对方仓库当前 HEAD）
- 生成时间 `2026-11-25T00:49:11Z`，耗时 44.1 s，成本 ¥0.022603

## CI 怎么用它

回放零网络、零成本、结果确定（同一份 JSONL 逐字节可复现），所以 CI 不需要任何密钥。

**注意**：这两份数据**不能**直接拿来比 v0→v1。v0→v1 实测是 `improved 7 / regressed 1`，
回归项 `t024` 是真实的（v0 判 DATA 碰对、v1 判 APP 判错），拿它当"必须无退化"的门禁会假红。
CI 的绿路径是**同一份 v1 dump 跑两遍**（应 0 变化）；红路径是故意改坏一条 `decision.category`，
断言门禁退 3。见 `.github/workflows/regression.yml`。

## 口径提醒

- `label_exact` 分母是 34（非拒答样本），另有 6 条拒答由 `abstain_guard` 判。
- gold 是 agent 预标、`label_review.csv` 未人工校对；这两份数据只用于演示门禁机制与通用性，**不是准确率基准**。
