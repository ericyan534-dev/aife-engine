"""ModernBERT student distilled from teacher labels (paper section 4.3, Appendix G)."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    ModernBertConfig,
    ModernBertModel,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    get_linear_schedule_with_warmup,
)

from aife.teacher import TASKS

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StudentConfig:
    backbone: str = "answerdotai/ModernBERT-large"
    max_length: int = 8192
    head_hidden: int = 1024
    lam: float = 1.0
    lr: float = 2e-5
    warmup: float = 0.1
    batch_size: int = 32
    weight_decay: float = 0.01
    epochs: int = 3
    patience: int = 1
    seed: int = 0
    #: A randomly initialised ModernBERT of this width, with a word-level tokenizer fitted to the
    #: training text, replaces the pretrained backbone when > 0. Used for CPU smoke runs.
    tiny_hidden: int = 0


class Student(nn.Module):
    """Encoder with a regression head (2-layer MLP, GELU) and a 3-way task head on [CLS]."""

    def __init__(self, encoder: PreTrainedModel, hidden: int, head_hidden: int) -> None:
        super().__init__()
        self.encoder: PreTrainedModel = encoder
        self.regression = nn.Sequential(nn.Linear(hidden, head_hidden), nn.GELU(), nn.Linear(head_hidden, 1))
        self.classifier = nn.Linear(hidden, len(TASKS))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.regression(cls).squeeze(-1), self.classifier(cls), cls


def loss(student: Student, batch: dict[str, torch.Tensor], lam: float) -> torch.Tensor:
    """Equations (1) and (2): L = MSE(score) + lambda * cross-entropy(task)."""
    score, logits, _ = student(batch["input_ids"], batch["attention_mask"])
    reg = nn.functional.mse_loss(score, batch["score"])
    return reg + lam * nn.functional.cross_entropy(logits, batch["task"])


def _tiny(texts: list[str], config: StudentConfig) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(vocab_size=8000, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]"
    )
    encoder = ModernBertModel(
        ModernBertConfig(
            vocab_size=tok.get_vocab_size(),
            hidden_size=config.tiny_hidden,
            intermediate_size=2 * config.tiny_hidden,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=config.max_length,
            pad_token_id=0,
            cls_token_id=2,
            sep_token_id=3,
        )
    )
    return tokenizer, encoder


def _batches(
    tokenizer: PreTrainedTokenizerBase,
    df: pd.DataFrame,
    config: StudentConfig,
    shuffle_seed: int | None = None,
) -> list[dict[str, torch.Tensor]]:
    order = df if shuffle_seed is None else df.sample(frac=1, random_state=shuffle_seed)
    out = []
    for start in range(0, len(order), config.batch_size):
        part = order.iloc[start : start + config.batch_size]
        batch = dict(
            tokenizer(list(part.text), truncation=True, max_length=config.max_length, padding=True, return_tensors="pt")
        )
        if "label" in part:
            batch["score"] = torch.tensor(part.label.to_numpy(), dtype=torch.float32)
            batch["task"] = torch.tensor(part.task.map(TASKS.index).to_numpy())
        out.append(batch)
    return out


def split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 split stratified by year and, when present, sector."""
    key = df.year.astype(str) + "|" + (df.sector.astype(str) if "sector" in df else "")
    strata = key if key.value_counts().min() >= 4 else None
    train, rest = train_test_split(df, test_size=0.3, random_state=seed, stratify=strata)
    rest_strata = rest.index.map(key) if strata is not None else None
    val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest_strata)
    return train, val, test


def train(labelled: pd.DataFrame, config: StudentConfig, out: Path) -> dict[str, float]:
    """Fit the student on columns text, label (0-10), task, year; save it to ``out``."""
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te = split(labelled, config.seed)
    if config.tiny_hidden:
        tokenizer, encoder = _tiny(list(tr.text), config)
    else:
        tokenizer, encoder = AutoTokenizer.from_pretrained(config.backbone), AutoModel.from_pretrained(config.backbone)
    model = Student(encoder, int(encoder.config.hidden_size), config.head_hidden).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps = config.epochs * -(-len(tr) // config.batch_size)
    schedule = get_linear_schedule_with_warmup(optimiser, int(config.warmup * steps), steps)
    val_batches = _batches(tokenizer, va, config)
    best, best_state, stale, history = float("inf"), copy.deepcopy(model.state_dict()), 0, []
    for epoch in range(config.epochs):
        model.train()
        for batch in _batches(tokenizer, tr, config, shuffle_seed=config.seed + epoch):
            optimiser.zero_grad()
            loss(model, {k: v.to(device) for k, v in batch.items()}, config.lam).backward()
            optimiser.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            val = float(
                np.mean([loss(model, {k: v.to(device) for k, v in b.items()}, config.lam).item() for b in val_batches])
            )
        history.append(val)
        log.info("epoch %d validation loss %.4f", epoch + 1, val)
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        elif (stale := stale + 1) >= config.patience:
            break
    model.load_state_dict(best_state)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out)
    model.encoder.save_pretrained(out / "encoder")
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}, out / "heads.pt")
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))
    scored = score(te.drop(columns=["label", "task"]), out)[0]
    metrics = {
        "train": len(tr),
        "validation": len(va),
        "test": len(te),
        "best_validation_loss": best,
        "test_mae": float(np.mean(np.abs(scored.student_score.to_numpy() - te.label.to_numpy()))),
        "test_task_accuracy": float(np.mean(scored.student_task.to_numpy() == te.task.to_numpy())),
    }
    (out / "metrics.json").write_text(json.dumps({**metrics, "validation_history": history}, indent=2))
    return metrics


def score(postings: pd.DataFrame, model_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Score postings (column text) and return their [CLS] embeddings in the same order."""
    config = StudentConfig(**json.loads((model_dir / "config.json").read_text()))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoder = AutoModel.from_pretrained(model_dir / "encoder")
    model = Student(encoder, int(encoder.config.hidden_size), config.head_hidden)
    model.load_state_dict(torch.load(model_dir / "heads.pt"), strict=False)
    model.eval()
    scores, tasks, embeddings = [], [], []
    with torch.no_grad():
        for batch in _batches(tokenizer, postings, config):
            s, logits, cls = model(batch["input_ids"], batch["attention_mask"])
            scores.append(s.clamp(0, 10))
            tasks.append(logits.argmax(-1))
            embeddings.append(cls)
    out = postings[["posting_id"]].copy()
    out["student_score"] = torch.cat(scores).numpy()
    out["student_task"] = [TASKS[i] for i in torch.cat(tasks).tolist()]
    return out, torch.cat(embeddings).numpy()
