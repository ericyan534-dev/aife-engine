"""Teacher labelling with the Box 4.2.2 scoring prompt and the Appendix C task prompt (section 4.2)."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aife.llm import Teacher, prompt

TASKS = ("Routine", "Complex", "Creative")


class Score(BaseModel):
    """Box 4.2.2 output format."""

    model_config = ConfigDict(populate_by_name=True)
    reasoning: str
    aife_score: int = Field(alias="AIFE_Score", ge=0, le=10)


class Task(BaseModel):
    """Appendix C output format."""

    model_config = ConfigDict(populate_by_name=True)
    reasoning: str
    task_category: Literal["Routine", "Complex", "Creative"]


def render(template: str, title: str, description: str) -> str:
    """Inject a posting into a prompt; descriptions are passed whole, without truncation."""
    return template.replace("{JOB_TITLE}", title).replace("{JOB_DESCRIPTION}", description)


def label(postings: pd.DataFrame, teacher: Teacher) -> pd.DataFrame:
    """Score and classify each posting, one posting per call; failed postings are dropped."""
    rows = list(zip(postings.title, postings.description, strict=True))
    scores = teacher.ask_all([render(prompt("aife_score"), t, d) for t, d in rows], Score)
    tasks = teacher.ask_all([render(prompt("task_category"), t, d) for t, d in rows], Task)
    out = postings[["posting_id"]].copy()
    out["teacher_score"] = [s.aife_score if isinstance(s, Score) else None for s in scores]
    out["task"] = [t.task_category if isinstance(t, Task) else None for t in tasks]
    out["score_reasoning"] = [s.reasoning if isinstance(s, Score) else None for s in scores]
    out["task_reasoning"] = [t.reasoning if isinstance(t, Task) else None for t in tasks]
    return out.dropna(subset=["teacher_score", "task"]).astype({"teacher_score": int})
