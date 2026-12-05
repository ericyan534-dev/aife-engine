import json
from pathlib import Path

import pandas as pd
import pytest

from aife import llm, teacher
from aife.llm import BudgetExceededError, LLMConfig, Teacher


def reply(payload: dict[str, object]) -> llm.Generate:
    def call(text: str, schema: dict[str, object]) -> tuple[str, int, int]:
        return json.dumps(payload), 1000, 100

    return call


def test_prompts_match_the_manuscript() -> None:
    score, task, canon = llm.prompt("aife_score"), llm.prompt("task_category"), llm.prompt("canonicalize")
    assert "Senior Technical Recruiter and Labor Economist" in score
    assert (
        "8–10 (AI-Core / Developer): The role involves researching, architecting, fine-tuning, or deploying AI" in score
    )
    assert "3. Penalize buzzword usage not supported by technical requirements." in score
    assert '"AIFE_Score": [Integer 0–10]' in score
    assert "5. Do not infer task content from the job title alone; read the full description." in task
    assert "5. Do not hallucinate entity names. If unsure, return UNKNOWN." in canon


def test_cache_is_checkpoint_and_replay(tmp_path: Path) -> None:
    cache = tmp_path / "cache.jsonl"
    live = Teacher(LLMConfig(), cache, reply({"reasoning": "r", "AIFE_Score": 7}))
    assert live.ask("prompt", teacher.Score) == teacher.Score(reasoning="r", AIFE_Score=7)
    assert live.spent_usd == pytest.approx((1000 * 0.10 + 100 * 0.40) / 1e6)
    replay = Teacher(LLMConfig(offline=True), cache)
    assert replay.ask("prompt", teacher.Score) == teacher.Score(reasoning="r", AIFE_Score=7)
    assert replay.estimate_usd(["prompt"]) == 0
    with pytest.raises(KeyError):
        replay.ask("other", teacher.Score)


def test_invalid_answers_are_dropped_and_budget_enforced(tmp_path: Path) -> None:
    bad = Teacher(LLMConfig(retries=2), tmp_path / "a.jsonl", reply({"reasoning": "r", "AIFE_Score": 11}))
    assert bad.ask("p", teacher.Score) is None
    assert not (tmp_path / "a.jsonl").exists()
    broke = Teacher(LLMConfig(budget_usd=0.0), tmp_path / "b.jsonl", reply({}))
    with pytest.raises(BudgetExceededError):
        broke.ask("p", teacher.Score)


def test_transport_errors_are_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    calls = iter([RuntimeError("503"), (json.dumps({"reasoning": "r", "task_category": "Creative"}), 1, 1)])

    def flaky(text: str, schema: dict[str, object]) -> tuple[str, int, int]:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert Teacher(LLMConfig(), tmp_path / "c.jsonl", flaky).ask("p", teacher.Task) == teacher.Task(
        reasoning="r", task_category="Creative"
    )


def test_label_renders_whole_posting_and_drops_failures(tmp_path: Path) -> None:
    long = "x " * 20_000

    def fake(text: str, schema: dict[str, object]) -> tuple[str, int, int]:
        assert "{JOB_TITLE}" not in text
        assert "{JOB_DESCRIPTION}" not in text
        if "Organizational Psychologist" in text:
            return json.dumps({"reasoning": "r", "task_category": "Routine"}), 1, 1
        return json.dumps({"reasoning": "r", "AIFE_Score": 0 if long in text else 99}), 1, 1

    postings = pd.DataFrame({"posting_id": ["keep", "drop"], "title": ["A", "B"], "description": [long, "short"]})
    out = teacher.label(postings, Teacher(LLMConfig(retries=1), tmp_path / "c.jsonl", fake))
    assert list(out.posting_id) == ["keep"]
    assert out.teacher_score.iloc[0] == 0


def test_gemini_request_uses_the_paper_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    sent: dict[str, object] = {}

    class Models:
        def generate_content(self, model: str, contents: str, config: object) -> object:
            sent.update(model=model, contents=contents, config=config)
            usage = type("U", (), {"prompt_token_count": 12, "candidates_token_count": 3})()
            return type("R", (), {"text": '{"ok": 1}', "usage_metadata": usage})()

    monkeypatch.setattr(genai, "Client", type("C", (), {"models": Models()}))
    call = llm.gemini(LLMConfig())
    assert call("prompt text", {"type": "object"}) == ('{"ok": 1}', 12, 3)
    config = sent["config"]
    assert sent["model"] == "gemini-2.0-flash-001"
    assert (config.temperature, config.top_k, config.response_mime_type) == (0.0, 1, "application/json")  # type: ignore[attr-defined]
    assert {s.threshold.name for s in config.safety_settings} == {"BLOCK_NONE"}  # type: ignore[attr-defined]
