"""真实 API 冒烟：默认跳过，`pytest -m live` 才跑。

它证明的是"接线对、缓存生效"，不是"指标好看"——3 次调用的成本可以忽略。
"""

from __future__ import annotations

import pytest

from evalrunner.cache import JsonlCache
from evalrunner.clients.embed import EmbeddingClient
from evalrunner.clients.judge import JudgeClient
from evalrunner.env import EnvError, load_env, require
from evalrunner.scorers.judge import PROMPT_VERSION, JudgeScorer
from evalrunner.scorers.semantic import SemanticScorer

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def env(repo_root):
    try:
        loaded = load_env(repo_root / ".secrets" / "evalrunner.env")
        oncall_env = loaded.get("ONCALL_ENV_FILE")
        if oncall_env:
            loaded = load_env(repo_root / ".secrets" / "evalrunner.env", oncall_env)
        require(loaded, "GLM_API_KEY", "GLM_BASE_URL", "JUDGE_MODEL")
        require(loaded, "SF_API_KEY", "SF_BASE_URL", "EMBED_MODEL")
    except EnvError as exc:
        pytest.skip(f"缺真实 API 配置，跳过 live：{exc}")
    return loaded


def test_embedding_live_call_and_cache(env, tmp_dir):
    cache = JsonlCache(tmp_dir / "embed.jsonl")
    client = EmbeddingClient(
        api_key=env["SF_API_KEY"], base_url=env["SF_BASE_URL"], model=env["EMBED_MODEL"], cache=cache
    )
    texts = ["存活探针在健康端口尚未监听时就开始探测，连续失败后容器被杀死"]
    first = client.embed_many(texts)
    second = client.embed_many(texts)

    assert len(first[0]) == int(env.get("EMBED_DIM", len(first[0])))
    assert first == second
    assert client.requests == 1, "第二次必须命中缓存"
    assert cache.stats()["hit"] == 1


def test_semantic_scorer_live(env, tmp_dir):
    client = EmbeddingClient(
        api_key=env["SF_API_KEY"],
        base_url=env["SF_BASE_URL"],
        model=env["EMBED_MODEL"],
        cache=JsonlCache(tmp_dir / "embed.jsonl"),
    )
    score = SemanticScorer(client).score(
        _case("存活探针 livenessProbe 探测过早，容器被反复杀死"),
        _output("liveness probe 启动太早导致容器不断重启"),
    )
    assert score.value is not None and 0.0 <= score.value <= 1.0
    assert score.detail["model"] == env["EMBED_MODEL"]
    assert score.detail["cos_raw"] == score.value


def test_judge_live_call_and_cache(env, tmp_dir):
    cache = JsonlCache(tmp_dir / "judge.jsonl")
    client = JudgeClient(
        api_key=env["GLM_API_KEY"],
        base_url=env["GLM_BASE_URL"],
        model=env["JUDGE_MODEL"],
        cache=cache,
        prompt_version=PROMPT_VERSION,
    )
    scorer = JudgeScorer(client, keyword_first=False)
    case = _case("容器内存超过 limits.memory 被 OOM 杀死，需要调大内存")
    output = _output("容器用内存太多被杀掉，应该加大内存限制")

    first = scorer.score(case, output)
    second = scorer.score(case, output)

    assert first.detail["verdict"] in {"correct", "partial", "wrong"}
    assert first.detail["cache_hit"] is False
    assert second.detail["cache_hit"] is True
    assert client.requests == 1
    assert first.value == second.value


def _case(gold: str):
    from evalrunner.models import EvalCase, Expected

    return EvalCase(case_id="live-1", input="任意", expected=Expected(answer_terms=[gold]))


def _output(text: str):
    from evalrunner.models import Answer, CaseOutput

    return CaseOutput(case_id="live-1", answer=Answer(text=text))
