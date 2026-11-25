"""provenance：缺项必须报错，来源必须标 measured / declared。"""

from __future__ import annotations

import json

import pytest

import conftest
from evalrunner import dataset
from evalrunner.provenance import ProvenanceError, assemble, read_git_sha


@pytest.fixture
def cases(repo_root):
    return dataset.load_cases(repo_root / "datasets" / "oncall_cases.jsonl")


def test_read_git_sha_parses_ref_file(git_repo):
    sha = read_git_sha(git_repo)
    assert sha == conftest.FAKE_SHA


def test_read_git_sha_rejects_non_repo(tmp_dir):
    with pytest.raises(ProvenanceError, match="不是 git 仓库"):
        read_git_sha(tmp_dir)


def test_sidecar_gives_measured_model_and_temperature(cases, git_repo, tmp_dir):
    sidecar = tmp_dir / "report.json"
    sidecar.write_text(json.dumps({"model": "deepseek-flash", "temperature": 0.0}), encoding="utf-8")
    prov = assemble(
        cases=cases,
        repo=git_repo,
        sidecar=sidecar,
        prompt_version="p7f3a91c2e8b",
        judge_model="glm-5.3-flash",
    )
    assert prov.model == "deepseek-flash"
    assert prov.temperature == 0.0
    assert prov.sources["model"] == "measured"
    assert prov.sources["temperature"] == "measured"
    assert prov.sources["git_sha"] == "measured"
    assert prov.sources["prompt_version"] == "declared"
    assert prov.dataset_hash == dataset.dataset_hash(cases)


def test_explicit_params_win_and_are_declared(cases, git_repo, tmp_dir):
    sidecar = tmp_dir / "report.json"
    sidecar.write_text(json.dumps({"model": "old-model", "temperature": 0.7}), encoding="utf-8")
    prov = assemble(
        cases=cases,
        repo=git_repo,
        sidecar=sidecar,
        model="deepseek-flash",
        temperature=0.0,
        prompt_version="p1",
        judge_model="glm-5.3-flash",
    )
    assert prov.model == "deepseek-flash"
    assert prov.sources["model"] == "declared"
    assert prov.sources["temperature"] == "declared"


def test_missing_temperature_fails_with_actionable_message(cases, git_repo, tmp_dir):
    sidecar = tmp_dir / "old_report.json"
    sidecar.write_text(json.dumps({"model": "deepseek-flash"}), encoding="utf-8")  # 老 report.json 没有 temperature
    with pytest.raises(ProvenanceError, match="temperature"):
        assemble(cases=cases, repo=git_repo, sidecar=sidecar, prompt_version="p1", judge_model="glm-5.3-flash")


def test_missing_prompt_version_fails(cases, git_repo, tmp_dir):
    sidecar = tmp_dir / "report.json"
    sidecar.write_text(json.dumps({"model": "m", "temperature": 0.0}), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="prompt_version"):
        assemble(cases=cases, repo=git_repo, sidecar=sidecar, judge_model="glm-5.3-flash")


def test_missing_git_sha_fails(cases):
    with pytest.raises(ProvenanceError, match="git_sha"):
        assemble(cases=cases, model="m", temperature=0.0, prompt_version="p", judge_model="g")


def test_explicit_git_sha_is_declared(cases):
    prov = assemble(
        cases=cases,
        git_sha="c1f712e",
        model="m",
        temperature=0.0,
        prompt_version="p",
        judge_model="g",
    )
    assert prov.git_sha == "c1f712e"
    assert prov.sources["git_sha"] == "declared"
    assert prov.sources["judge_model"] == "declared"


def test_sidecar_missing_file_is_an_error(cases, git_repo, tmp_dir):
    with pytest.raises(ProvenanceError, match="sidecar 不存在"):
        assemble(cases=cases, repo=git_repo, sidecar=tmp_dir / "nope.json", prompt_version="p", judge_model="g")
