from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aife import student
from aife.student import StudentConfig

TINY = StudentConfig(tiny_hidden=32, head_hidden=16, max_length=64, batch_size=8, lr=3e-3, epochs=8, patience=8)


class Constant(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = type("C", (), {"hidden_size": 4})()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> object:
        return type("O", (), {"last_hidden_state": torch.ones(len(input_ids), 3, 4)})()


def test_loss_is_mse_plus_lambda_cross_entropy() -> None:
    model = student.Student(Constant(), 4, 8)  # type: ignore[arg-type]
    batch = {
        "input_ids": torch.zeros(2, 3, dtype=torch.long),
        "attention_mask": torch.ones(2, 3),
        "score": torch.tensor([1.0, 3.0]),
        "task": torch.tensor([0, 2]),
    }
    score, logits, cls = model(batch["input_ids"], batch["attention_mask"])
    expected = torch.nn.functional.mse_loss(score, batch["score"]) + 0.5 * torch.nn.functional.cross_entropy(
        logits, batch["task"]
    )
    assert student.loss(model, batch, 0.5).item() == pytest.approx(expected.item())
    assert cls.shape == (2, 4)
    assert isinstance(model.regression[1], torch.nn.GELU)


def test_split_is_70_15_15() -> None:
    df = pd.DataFrame({"year": [2020, 2021] * 50, "x": range(100)})
    train, val, test = student.split(df, seed=0)
    assert (len(train), len(val), len(test)) == (70, 15, 15)
    assert train.year.value_counts().min() == 35


def test_tiny_student_learns_and_round_trips(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    ai = ["machine learning engineer pytorch models", "train neural networks cuda"]
    plain = ["warehouse picker shifts", "cashier store customers"]
    rows = [
        (f"p{i}", t, 9.0 if t in ai else 0.0, "Creative" if t in ai else "Routine", 2023)
        for i, t in enumerate(rng.choice(ai + plain, 120))
    ]
    df = pd.DataFrame(rows, columns=["posting_id", "text", "label", "task", "year"])
    metrics = student.train(df, TINY, tmp_path)
    assert metrics["train"] == 84
    assert metrics["test_mae"] < 2.0
    scored, embeddings = student.score(df.drop(columns=["label", "task"]), tmp_path)
    assert embeddings.shape == (120, 32)
    assert scored.student_score.between(0, 10).all()
    assert scored.student_score[df.label == 9].mean() > scored.student_score[df.label == 0].mean() + 4
