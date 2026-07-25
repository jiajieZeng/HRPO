from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from prefix_hidden_state_mlp.common import (
    build_prefix_end_positions,
    load_tensor,
    response_hidden_state_path,
)


@dataclass(slots=True)
class AnswerRecord:
    question_id: str
    answer_index: int
    hidden_state_path: str
    label: int


def build_answer_records(
    run_dir: Path,
    answer_rows: list[dict[str, str]],
) -> list[AnswerRecord]:
    answer_path_cache: dict[tuple[str, int], str] = {}
    records: list[AnswerRecord] = []
    for row in answer_rows:
        question_id = row["question_id"]
        answer_index = int(row["answer_index"])
        key = (question_id, answer_index)
        hidden_state_path = answer_path_cache.get(key)
        if hidden_state_path is None:
            hidden_state_path = str(response_hidden_state_path(run_dir, question_id, answer_index))
            answer_path_cache[key] = hidden_state_path
        records.append(
            AnswerRecord(
                question_id=question_id,
                answer_index=answer_index,
                hidden_state_path=hidden_state_path,
                label=int(row["correct"]),
            )
        )
    return records


def subset_answer_records(samples: Iterable[AnswerRecord], allowed_question_ids: set[str]) -> list[AnswerRecord]:
    return [sample for sample in samples if sample.question_id in allowed_question_ids]


class PrefixSequenceDataset(Dataset):
    def __init__(self, samples: list[AnswerRecord], segments: int) -> None:
        self.samples = samples
        self.segments = int(segments)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        raw_sequence = load_tensor(Path(sample.hidden_state_path)).to(torch.float16)
        prefix_end_positions = build_prefix_end_positions(int(raw_sequence.size(0)), self.segments)
        return {
            "raw_sequence": raw_sequence,
            "prefix_end_positions": torch.tensor(prefix_end_positions, dtype=torch.long),
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "question_id": sample.question_id,
            "answer_index": sample.answer_index,
        }


def collate_prefix_sequence_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    sequences = []
    labels = []
    lengths = []
    prefix_indices = []
    progress_end = []
    question_ids = []
    answer_indices = []

    for item in batch:
        raw_sequence = item["raw_sequence"]
        prefix_end_positions = item["prefix_end_positions"]
        label = item["label"]
        question_id = item["question_id"]
        answer_index = item["answer_index"]
        assert isinstance(raw_sequence, torch.Tensor)
        assert isinstance(prefix_end_positions, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        for prefix_index, end_position in enumerate(prefix_end_positions.tolist()):
            sequences.append(raw_sequence[:end_position])
            labels.append(label)
            lengths.append(end_position)
            prefix_indices.append(prefix_index)
            progress_end.append(float(prefix_index + 1) / float(len(prefix_end_positions)))
            question_ids.append(question_id)
            answer_indices.append(answer_index)

    padded_sequences = pad_sequence(sequences, batch_first=True)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    time_index = torch.arange(int(padded_sequences.size(1)), dtype=torch.long).unsqueeze(0)
    attention_mask = time_index < lengths_tensor.unsqueeze(1)

    return {
        "hidden_state": padded_sequences,
        "attention_mask": attention_mask,
        "lengths": lengths_tensor,
        "label": torch.stack(labels, dim=0),
        "question_id": question_ids,
        "answer_index": answer_indices,
        "prefix_index": prefix_indices,
        "progress_end": progress_end,
    }


class PrefixSequenceTransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        num_layers: int,
        dropout: float,
        max_positions: int,
    ) -> None:
        super().__init__()
        self.max_positions = int(max_positions)
        self.input_projection = nn.Linear(input_dim, model_dim) if int(input_dim) != int(model_dim) else nn.Identity()
        self.position_embedding = nn.Embedding(self.max_positions, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Linear(model_dim, 1)

    def forward(self, hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _hidden_dim = hidden_state.shape
        if sequence_length > self.max_positions:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds max_positions={self.max_positions}. "
                "Increase --max-positions for the transformer model."
            )

        x = self.input_projection(hidden_state)
        position_ids = torch.arange(sequence_length, device=hidden_state.device).unsqueeze(0).expand(batch_size, -1)
        x = x + self.position_embedding(position_ids)

        key_padding_mask = ~attention_mask.to(torch.bool)
        encoded = self.encoder(x, src_key_padding_mask=key_padding_mask)
        encoded = self.output_norm(encoded)

        valid_mask = attention_mask.to(encoded.dtype).unsqueeze(-1)
        pooled = (encoded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled).squeeze(-1)


def infer_sequence_input_dim(samples: list[AnswerRecord]) -> int:
    if not samples:
        raise ValueError("No answer samples found.")
    tensor = load_tensor(Path(samples[0].hidden_state_path))
    return int(tensor.size(1))
