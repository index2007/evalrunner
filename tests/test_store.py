"""Store：三表往返、run_id 拒绝重复、按 run 查逐条分数。"""

from __future__ import annotations

import sqlite3

import pytest

from evalrunner.models import Answer, CaseOutput, EvalCase, Expected, Score
from evalrunner.provenance import Provenance
from evalrunner.runner import Runner, RunOutcome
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
    params = {"variant": "full"}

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
    params = {"threshold": 0.5}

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
    with Store(tmp_dir / "eval.db") as store:
        with pytest.raises(KeyError):
            store.load_run("nope")


def test_unknown_table_is_rejected(tmp_dir):
    with Store(tmp_dir / "eval.db") as store:
        with pytest.raises(ValueError):
            store.count("scores; drop table runs")


def test_json_columns_are_text_not_pickled(tmp_dir, outcome):
    with Store(tmp_dir / "eval.db") as store:
        store.save_run(outcome)
        row = store.conn.execute("SELECT scorer_params, totals FROM runs").fetchone()
    assert isinstance(row[0], str) and row[0].startswith("{")
    assert isinstance(row[1], str) and "half.pass_rate" in row[1]
