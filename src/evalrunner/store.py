"""SQLite 三表：runs / cases / scores。单事务写入，run_id 重复直接拒绝。

表结构见 docs/D1-契约.md §5。JSON 列统一存 model_dump_json，读出来再 validate——
好处是字段演进时不用改表，坏处是不能用 SQL 直接查嵌套字段（当前不需要）。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from evalrunner.models import CaseOutput, RunRecord, Score
from evalrunner.runner import RunOutcome

_COUNT_SQL = {
    "runs": "SELECT COUNT(*) FROM runs",
    "cases": "SELECT COUNT(*) FROM cases",
    "scores": "SELECT COUNT(*) FROM scores",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, created_at TEXT, sut TEXT, sut_params TEXT,
  git_sha TEXT, dataset_hash TEXT, model TEXT, judge_model TEXT,
  temperature REAL, prompt_version TEXT, scorer_versions TEXT,
  scorer_params TEXT, provenance_sources TEXT, n_cases INTEGER, n_errors INTEGER,
  cost_cny REAL, totals TEXT
);
CREATE TABLE IF NOT EXISTS cases (
  run_id TEXT, case_id TEXT, error TEXT, abstained INTEGER,
  latency_ms REAL, ttft_ms REAL, cost_cny REAL, answer TEXT, extra TEXT,
  PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS scores (
  run_id TEXT, case_id TEXT, scorer TEXT, version TEXT,
  value REAL, passed INTEGER, detail TEXT,
  PRIMARY KEY (run_id, case_id, scorer)
);
CREATE INDEX IF NOT EXISTS idx_scores_scorer ON scores(scorer);
CREATE INDEX IF NOT EXISTS idx_cases_case ON cases(case_id);
"""


class RunExistsError(RuntimeError):
    """run_id 已存在。静默覆盖会让历史 baseline 消失，所以拒绝。"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self._migrate_cases_extra()
        self.conn.commit()

    def _migrate_cases_extra(self) -> None:
        """建表语句只对新库生效；旧库缺 extra 列时补上，重复打开必须无副作用。"""
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(cases)")}
        if "extra" in columns:
            return
        try:
            self.conn.execute("ALTER TABLE cases ADD COLUMN extra TEXT")
        except sqlite3.Error as exc:
            self.conn.close()
            raise RuntimeError(f"迁移 cases.extra 失败（{self.path}）：{exc}") from exc

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def save_run(self, outcome: RunOutcome) -> None:
        record = outcome.record
        if self.conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (record.run_id,)).fetchone():
            raise RunExistsError(f"run_id 已存在：{record.run_id}")
        try:
            self._insert_run(outcome)
        except sqlite3.IntegrityError as exc:
            # SELECT 与 INSERT 不在同一事务，两个进程同时写同一 run_id 时靠主键兜底。
            raise RunExistsError(f"run_id 已存在：{record.run_id}") from exc

    def _insert_run(self, outcome: RunOutcome) -> None:
        record = outcome.record
        with self.conn:
            self.conn.execute(
                """INSERT INTO runs (run_id, created_at, sut, sut_params, git_sha, dataset_hash,
                       model, judge_model, temperature, prompt_version, scorer_versions,
                       scorer_params, provenance_sources, n_cases, n_errors, cost_cny, totals)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    record.run_id,
                    record.created_at.isoformat(),
                    record.sut,
                    json.dumps(record.sut_params, ensure_ascii=False),
                    record.git_sha,
                    record.dataset_hash,
                    record.model,
                    record.judge_model,
                    record.temperature,
                    record.prompt_version,
                    json.dumps(record.scorer_versions, ensure_ascii=False),
                    json.dumps(record.scorer_params, ensure_ascii=False),
                    json.dumps(record.provenance_sources, ensure_ascii=False),
                    record.n_cases,
                    record.n_errors,
                    record.cost_cny,
                    json.dumps(record.totals, ensure_ascii=False),
                ),
            )
            self.conn.executemany(
                """INSERT INTO cases (run_id, case_id, error, abstained, latency_ms, ttft_ms, cost_cny, answer, extra)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        record.run_id,
                        o.case_id,
                        o.error,
                        1 if o.answer.abstained else 0,
                        o.latency_ms,
                        o.ttft_ms,
                        o.cost_cny,
                        o.answer.model_dump_json(),
                        json.dumps(o.extra, ensure_ascii=False),
                    )
                    for o in outcome.outputs
                ],
            )
            self.conn.executemany(
                """INSERT INTO scores (run_id, case_id, scorer, version, value, passed, detail)
                   VALUES (?,?,?,?,?,?,?)""",
                [
                    (
                        record.run_id,
                        s.case_id,
                        s.scorer,
                        s.version,
                        s.value,
                        1 if s.passed else 0,
                        json.dumps(s.detail, ensure_ascii=False),
                    )
                    for s in outcome.scores
                ],
            )

    def load_run(self, run_id: str) -> RunOutcome:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"没有这个 run：{run_id}")
        columns = [c[0] for c in self.conn.execute("SELECT * FROM runs LIMIT 0").description]
        data = dict(zip(columns, row, strict=True))
        record = RunRecord(
            run_id=data["run_id"],
            created_at=data["created_at"],
            sut=data["sut"],
            sut_params=json.loads(data["sut_params"]),
            git_sha=data["git_sha"],
            dataset_hash=data["dataset_hash"],
            model=data["model"],
            judge_model=data["judge_model"],
            temperature=data["temperature"],
            prompt_version=data["prompt_version"],
            scorer_versions=json.loads(data["scorer_versions"]),
            scorer_params=json.loads(data["scorer_params"]),
            provenance_sources=json.loads(data["provenance_sources"]),
            n_cases=data["n_cases"],
            n_errors=data["n_errors"],
            cost_cny=data["cost_cny"],
            totals=json.loads(data["totals"]),
        )
        outputs = [
            CaseOutput(
                case_id=case_id,
                answer=json.loads(answer),
                error=error,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                cost_cny=cost_cny,
                extra=json.loads(extra or "{}"),
            )
            for case_id, error, latency_ms, ttft_ms, cost_cny, answer, extra in self.conn.execute(
                "SELECT case_id, error, latency_ms, ttft_ms, cost_cny, answer, extra FROM cases WHERE run_id = ? ORDER BY case_id",
                (run_id,),
            )
        ]
        scores = [
            Score(
                case_id=case_id,
                scorer=scorer,
                version=version,
                value=value,
                passed=bool(passed),
                detail=json.loads(detail),
            )
            for case_id, scorer, version, value, passed, detail in self.conn.execute(
                "SELECT case_id, scorer, version, value, passed, detail FROM scores WHERE run_id = ?",
                (run_id,),
            )
        ]
        return RunOutcome(record=record, outputs=outputs, scores=scores)

    def scores_for(self, run_id: str) -> list[Score]:
        """按 run 取逐条分数——验收里"DB 能按 run_id 查出逐条分数"就是这条路径。"""
        rows = self.conn.execute(
            "SELECT case_id, scorer, version, value, passed, detail FROM scores WHERE run_id = ? ORDER BY case_id, scorer",
            (run_id,),
        ).fetchall()
        return [
            Score(case_id=r[0], scorer=r[1], version=r[2], value=r[3], passed=bool(r[4]), detail=json.loads(r[5]))
            for r in rows
        ]

    def list_runs(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT run_id, created_at, sut, model, git_sha, n_cases, n_errors, cost_cny FROM runs ORDER BY created_at"
        ).fetchall()
        return [
            {
                "run_id": r[0],
                "created_at": r[1],
                "sut": r[2],
                "model": r[3],
                "git_sha": r[4],
                "n_cases": r[5],
                "n_errors": r[6],
                "cost_cny": r[7],
            }
            for r in rows
        ]

    def count(self, table: str) -> int:
        sql = _COUNT_SQL.get(table)
        if sql is None:
            raise ValueError(f"未知表：{table}；可选：{', '.join(_COUNT_SQL)}")
        return int(self.conn.execute(sql).fetchone()[0])
