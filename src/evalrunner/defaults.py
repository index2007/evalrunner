"""跨模块共享的默认值。

`SEP` 与 `DEFAULT_THRESHOLD` 原来分散在 `cache` / `dataset` / `calibration` / `semantic` 里，
同一份语义抄了三四处，改一处忘三处就出现口径漂移。收在这里，谁要谁取。

为什么不放 `calibration.py`：`scorers/semantic.py` 要用阈值，而 `scorers → calibration`
是反向依赖（calibration 依赖 scorer 的分数），分层会坏。
"""

from __future__ import annotations

# 字段分隔符：不会出现在正常文本里，拼字符串做 key 时用它避免边界歧义
SEP = "\x1f"

# 语义 scorer 的默认判定阈值。D5 扫过 0.50–0.90：0.70 是数据最密处，不是"最优"，
# 改它会让边界条目大面积翻面，所以任何跨 run 比较都要带上阈值。
DEFAULT_THRESHOLD = 0.70
