"""Embedding helpers backed by a lightweight BERT model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import warnings

warnings.filterwarnings(
    "ignore",
    message="Failed to initialize NumPy",
    category=UserWarning,
)

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_TORCH_SAFELOAD_MIN = (2, 6, 0)


def _parse_version(raw: str) -> tuple[int, int, int]:
    base = raw.split("+")[0]
    parts = base.split(".")
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0
    return major, minor, patch


def _torch_allows_unsafe_load() -> bool:
    return _parse_version(torch.__version__) >= _TORCH_SAFELOAD_MIN


@dataclass
class BertEmbedder:
    """Load a BERT family model and create text embeddings via mean pooling."""

    model_name: str = "prajjwal1/bert-tiny"
    device: str = "cpu"
    max_length: int = 48
    require_safetensors: bool = True

    def __post_init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        load_kwargs: dict[str, object] = {}
        if self.require_safetensors:
            load_kwargs["use_safetensors"] = True

        try:
            self._model = AutoModel.from_pretrained(self.model_name, **load_kwargs)
        except ValueError as err:
            if self.require_safetensors and not _torch_allows_unsafe_load():
                raise RuntimeError(
                    "Model does not provide safetensors weights. Upgrade torch to >=2.6 or choose a checkpoint "
                    "published with safetensors to avoid the torch.load vulnerability."
                ) from err
            # Fallback to default loading only when runtime meets the fixed torch version.
            if not _torch_allows_unsafe_load():
                raise
            self._model = AutoModel.from_pretrained(self.model_name)

        self._model.to(self.device)
        self._model.eval()

    @property
    def tokenizer(self) -> AutoTokenizer:
        return self._tokenizer

    @property
    def model(self) -> AutoModel:
        return self._model

    def embed(self, texts: Sequence[str], *, normalize: bool = True) -> torch.Tensor:
        """Return sentence embeddings for the given texts as CPU tensors."""

        inputs = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            token_embeddings = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
            masked = token_embeddings * mask
            summed = masked.sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts

        pooled = pooled.detach().cpu()
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled

    def embed_one(self, text: str, *, normalize: bool = True) -> torch.Tensor:
        return self.embed([text], normalize=normalize)[0]

    def embed_tokens(self, tokens: Iterable[str], *, normalize: bool = True) -> dict[str, torch.Tensor]:
        unique_tokens = list(dict.fromkeys(tokens))
        vectors = self.embed(unique_tokens, normalize=normalize)
        return dict(zip(unique_tokens, vectors))
