"""Store：三表往返、run_id 拒绝重复、按 run 查逐条分数。"""

from __future__ import annotations

import sqlite3
from typing import ClassVar

import pytest

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected, Score
from evalrunner.provenance import Provenance
from evalrunner.runner import Runner
from evalrunner.store import RunExistsError, Store

PROV = Provenance(
    git_sha="c1f712e" + "0" * 33,
    dataset_hash="c4ac9c52",
    model="deepseek-flash",
    judge_model="glm-5.3-flash",
    temperature=0.0,
    prompt_version="p7f3a91c2e8b",
    sources={"git_sha": "measured", "temperature": "declared"},
)


class FakeSUT:
    name = "fake-sut"
    params: ClassVar[dict] = {"variant": "full"}

    def run_one(self, c: EvalCase) -> CaseOutput:
        return CaseOutput(
            case_id=c.case_id,
            answer=Answer(units=["OOMKilled"], text="OOMKilled", abstained=c.case_id.startswith("n")),
            latency_ms=100.0,
            ttft_ms=50.0,
            cost_cny=0.01,
        )


class HalfScorer:
    name = "half"
    version = "v1"
    requires_judge = False
    requires_embedding = False
    params: ClassVar[dict] = {"threshold": 0.5}

    def score(self, c, output):
        passed = not c.case_id.endswith("0")
        return Score(
            case_id=c.case_id,
            scorer=self.name,
            version=self.version,
            value=1.0 if passed else 0.0,
            passed=passed,
            detail={"note": "详情也要能往返"},
        )


@pytest.fixture
def outcome():
    cases = [EvalCase(case_id=f"c{i}", input="x", expected=Expected(keywords=["OOMKilled"])) for i in range(3)]
    return Runner(FakeSUT(), [HalfScorer()], run_id="run-1").run(cases, PROV)


def test_tables_and_indexes_exist(tmp_dir):
    with Store(tmp_dir / "eval.db") as store:
        names = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','index')")}
    assert {"runs", "cases", "scores", "idx_scores_scorer", "idx_cases_case"} <= names


def test_roundtrip(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        loaded = store.load_run("run-1")
    assert loaded.record.model_dump() == outcome.record.model_dump()
    assert [o.case_id for o in loaded.outputs] == ["c0", "c1", "c2"]
    assert loaded.outputs[0].answer.units == ["OOMKilled"]
    assert loaded.outputs[0].latency_ms == 100.0
    assert len(loaded.scores) == 3
    assert loaded.scores[0].detail["note"] == "详情也要能往返"


def test_persisted_between_instances(tmp_dir, outcome):
    path = tmp_dir / "eval.db"
    with Store(path) as store:
        store.save_run(outcome)
    with Store(path) as store:
        assert store.count("runs") == 1
        assert store.count("cases") == 3
        assert store.count("scores") == 3


def test_duplicate_run_id_is_refused(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        with pytest.raises(RunExistsError, match="已存在"):
            store.save_run(outcome)


def test_scores_for_run_returns_per_case_scores(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        scores = store.scores_for("run-1")
    assert len(scores) == 3
    assert [s.case_id for s in scores] == ["c0", "c1", "c2"]
    assert scores[0].passed is False and scores[1].passed is True


def test_list_runs_is_readable(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-1"
    assert runs[0]["n_cases"] == 3
    assert runs[0]["git_sha"].startswith("c1f712e")


def test_abstained_roundtrips_as_bool(tmp_dir):
    cases = [EvalCase(case_id="n1", input="x", expected=Expected(must_abstain=True, keywords=["k"]))]
    result = Runner(FakeSUT(), [HalfScorer()], run_id="run-n").run(cases, PROV)
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(result)
        loaded = store.load_run("run-n")
    assert loaded.outputs[0].answer.abstained is True
    assert loaded.record.totals["abstained"] == 1.0


def test_missing_run_raises_keyerror(tmp_dir):
    with Store(tmp_dir / "eval.db") as store, pytest.raises(KeyError):
        store.load_run("nope")


def test_unknown_table_is_rejected(tmp_dir):
    with Store(tmp_dir / "eval.db") as store, pytest.raises(ValueError):
        store.count("scores; drop table runs")


def test_json_columns_are_text_not_pickled(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        row = store.conn.execute("SELECT scorer_params, totals FROM runs").fetchone()
    assert isinstance(row[0], str) and row[0].startswith("{")
    assert isinstance(row[1], str) and "half.pass_rate" in row[1]


OLD_SCHEMA_WITHOUT_EXTRA = """
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, created_at TEXT, sut TEXT, sut_params TEXT,
  git_sha TEXT, dataset_hash TEXT, model TEXT, judge_model TEXT,
  temperature REAL, prompt_version TEXT, scorer_versions TEXT,
  scorer_params TEXT, provenance_sources TEXT, n_cases INTEGER, n_errors INTEGER,
  cost_cny REAL, totals TEXT
);
CREATE TABLE cases (
  run_id TEXT, case_id TEXT, error TEXT, abstained INTEGER,
  latency_ms REAL, ttft_ms REAL, cost_cny REAL, answer TEXT,
  PRIMARY KEY (run_id, case_id)
);
CREATE TABLE scores (
  run_id TEXT, case_id TEXT, scorer TEXT, version TEXT,
  value REAL, passed INTEGER, detail TEXT,
  PRIMARY KEY (run_id, case_id, scorer)
);
"""


def make_old_db(path):
    """手工建一个没有 cases.extra 列的旧库，并留一行旧数据。"""
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA_WITHOUT_EXTRA)
    conn.execute(
        """INSERT INTO runs (run_id, created_at, sut, sut_params, git_sha, dataset_hash,
               model, judge_model, temperature, prompt_version, scorer_versions,
               scorer_params, provenance_sources, n_cases, n_errors, cost_cny, totals)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "run-old",
            "2024-01-01T00:00:00+00:00",
            "fake-sut",
            "{}",
            "c1f712e" + "0" * 33,
            "c4ac9c52",
            "deepseek-flash",
            "glm-5.3-flash",
            0.0,
            "p7f3a91c2e8b",
            "{}",
            "{}",
            "{}",
            1,
            0,
            0.0,
            "{}",
        ),
    )
    conn.execute(
        """INSERT INTO cases (run_id, case_id, error, abstained, latency_ms, ttft_ms, cost_cny, answer)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            "run-old",
            "c0",
            None,
            0,
            12.5,
            3.0,
            0.0,
            '{"units": [], "citations": [], "retrieved_urls": [], "context_urls": [], "abstained": false, "text": ""}',
        ),
    )
    conn.commit()
    conn.close()
    return path


def test_extra_roundtrips(tmp_dir, outcome):
    outcome.outputs[0].extra = {"row_id": "r1", "rerank_top1": 0.88}
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        loaded = store.load_run("run-1")
    assert loaded.outputs[0].case_id == "c0"
    assert loaded.outputs[0].extra == {"row_id": "r1", "rerank_top1": 0.88}


def test_empty_extra_reads_back_as_empty_dict(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        loaded = store.load_run("run-1")
    assert [o.extra for o in loaded.outputs] == [{}, {}, {}]


def test_extra_column_is_never_null_and_sits_after_answer(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        columns = [r[1] for r in store.conn.execute("PRAGMA table_info(cases)")]
        stored = [r[0] for r in store.conn.execute("SELECT extra FROM cases")]
    assert columns.index("extra") == columns.index("answer") + 1
    assert stored == ["{}", "{}", "{}"]


def test_old_database_is_migrated(tmp_dir):
    path = make_old_db(tmp_dir / "old.db")
    with Store(path) as store:
        columns = [r[1] for r in store.conn.execute("PRAGMA table_info(cases)")]
        loaded = store.load_run("run-old")
    assert "extra" in columns
    assert loaded.outputs[0].case_id == "c0"
    assert loaded.outputs[0].extra == {}
    assert loaded.outputs[0].latency_ms == 12.5


def test_reopening_old_database_is_idempotent(tmp_dir):
    path = make_old_db(tmp_dir / "old.db")
    with Store(path) as store:
        assert store.count("cases") == 1
    with Store(path) as store:
        columns = [r[1] for r in store.conn.execute("PRAGMA table_info(cases)")]
        assert columns.count("extra") == 1
        assert store.load_run("run-old").outputs[0].extra == {}


def test_case_columns_stay_aligned(tmp_dir, outcome):
    first, second = outcome.outputs[0], outcome.outputs[1]
    first.latency_ms, first.ttft_ms, first.error, first.answer.text = 11.5, 1.5, "err-a", "first"
    second.latency_ms, second.ttft_ms, second.error, second.answer.text = 22.5, 2.5, None, "second"
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        loaded = {o.case_id: o for o in store.load_run("run-1").outputs}
    assert loaded["c0"].latency_ms == 11.5 and loaded["c0"].ttft_ms == 1.5
    assert loaded["c0"].error == "err-a" and loaded["c0"].answer.text == "first"
    assert loaded["c1"].latency_ms == 22.5 and loaded["c1"].ttft_ms == 2.5
    assert loaded["c1"].error is None and loaded["c1"].answer.text == "second"


def test_save_run_maps_integrity_error_to_run_exists(tmp_dir, outcome):
    class RacingStore(Store):
        def _insert_run(self, outcome):  # type: ignore[override]
            raise sqlite3.IntegrityError("UNIQUE constraint failed: runs.run_id")

    with RacingStore(tmp_dir / "race.db") as store, pytest.raises(RunExistsError, match="run_id 已存在"):
        store.save_run(outcome)
