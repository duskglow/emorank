"""Middle-layer residual-stream hidden state extraction via PyTorch forward hooks."""

from __future__ import annotations

import logging
import threading
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


class _LayerCaptureDone(Exception):
    """Internal sentinel raised by the forward hook to early-exit right after target layer."""


@runtime_checkable
class HiddenStateExtractor(Protocol):
    """Protocol for extracting raw middle-layer hidden states from text chunks."""

    @property
    def model_id(self) -> str: ...

    @property
    def layer_idx(self) -> int: ...

    @property
    def hidden_size(self) -> int: ...

    @property
    def device_name(self) -> str: ...

    def extract(self, texts: list[str]) -> np.ndarray:
        """Extract raw hidden states of shape (len(texts), hidden_size) in float32."""
        ...

    def close(self) -> None:
        """Release model/hook resources."""
        ...


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to cuda -> mps -> cpu, or validate an explicit PyTorch device string."""
    import torch

    requested = device.strip().lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def resolve_dtype(dtype: str = "float32", device: str = "cpu"):
    """Resolve dtype string to a torch.dtype."""
    import torch

    normalized = dtype.strip().lower()
    if normalized == "auto":
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from float32, float16, bfloat16, auto.")
    selected = mapping[normalized]
    if device == "cpu" and selected == torch.float16:
        logger.warning("float16 requested on CPU; falling back to float32 for stability.")
        return torch.float32
    return selected


def _get_transformer_layers(model):
    """Locate the ordered transformer block list (prioritizing model.model.layers)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"Could not locate transformer layer list on model {type(model).__name__} "
        "(expected model.model.layers)."
    )


def _prune_unused_model_parts(model, layer_idx: int) -> None:
    """Drop transformer layers above `layer_idx` (and untied lm_head) to reduce memory footprint."""
    import torch.nn as nn

    layers = _get_transformer_layers(model)
    if isinstance(layers, nn.ModuleList) and len(layers) > layer_idx + 1:
        del layers[layer_idx + 1 :]


class TransformerHiddenStateExtractor:
    """Extracts last non-padding token hidden states from a middle transformer layer.

    Registers a single forward hook on `model.model.layers[layer_idx]` under
    `torch.inference_mode()` that captures the layer output and immediately
    early-exits (skipping upper layers, final norm, and the lm_head projection).
    Uses right-padding + length-sorted micro-batching so batched outputs remain
    bit-identical to single-item outputs while minimizing padding overhead.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B",
        layer_idx: int | None = 12,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 16,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._model_id = model_id
        self._device_str = resolve_device(device)
        self._device = torch.device(self._device_str)
        self._dtype = resolve_dtype(dtype, self._device_str)
        self._batch_size = max(1, int(batch_size))
        self._max_length = max(8, int(max_length))
        self._lock = threading.Lock()
        self._captured: torch.Tensor | None = None
        self._hook_handle = None

        self._tokenizer = self._load_with_offline_first(
            AutoTokenizer.from_pretrained,
            model_id=model_id,
            local_files_only=local_files_only,
        )
        # Right-padding ensures causal self-attention at every non-pad token is invariant to batching.
        self._tokenizer.padding_side = "right"
        if self._tokenizer.pad_token is None:
            if self._tokenizer.eos_token is not None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            else:
                self._tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        self._model = self._load_model_with_offline_first(
            AutoModelForCausalLM.from_pretrained,
            model_id=model_id,
            dtype=self._dtype,
            local_files_only=local_files_only,
        )

        layers = _get_transformer_layers(self._model)
        num_layers = len(layers)
        resolved_layer = (num_layers // 2) if layer_idx is None else int(layer_idx)
        if not (0 <= resolved_layer < num_layers):
            raise ValueError(
                f"Requested layer_idx={resolved_layer} out of bounds for {model_id} "
                f"(num_layers={num_layers})."
            )
        self._layer_idx = resolved_layer
        self._hidden_size = int(self._model.config.hidden_size)

        # Prune layers above target layer before moving to device to save RAM/VRAM
        _prune_unused_model_parts(self._model, self._layer_idx)
        self._model.to(self._device)
        self._model.eval()

        target_layer = _get_transformer_layers(self._model)[self._layer_idx]
        self._hook_handle = target_layer.register_forward_hook(self._forward_hook)
        logger.info(
            "Loaded %s on %s (dtype=%s, layer=%d/%d, early_exit=True, hidden_size=%d)",
            self._model_id,
            self._device_str,
            self._dtype,
            self._layer_idx,
            num_layers,
            self._hidden_size,
        )

    @staticmethod
    def _load_with_offline_first(loader, model_id: str, local_files_only: bool, **kwargs):
        """Try loading from local cache first so cached models make zero network calls."""
        try:
            return loader(model_id, local_files_only=True, **kwargs)
        except (OSError, ValueError) as exc:
            if local_files_only:
                raise RuntimeError(
                    f"Model '{model_id}' not found in local Hugging Face cache and "
                    "local_files_only=True was set."
                ) from exc
            logger.info("Local cache miss for %s; downloading from Hugging Face Hub.", model_id)
            return loader(model_id, local_files_only=False, **kwargs)

    @classmethod
    def _load_model_with_offline_first(cls, loader, model_id: str, dtype, local_files_only: bool):
        """Load causal LM supporting both transformers v5 (`dtype`) and v4 (`torch_dtype`)."""
        try:
            return cls._load_with_offline_first(
                loader,
                model_id=model_id,
                local_files_only=local_files_only,
                dtype=dtype,
            )
        except TypeError:
            return cls._load_with_offline_first(
                loader,
                model_id=model_id,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            )

    def _forward_hook(self, _module, _inputs, output) -> None:
        hs = output[0] if isinstance(output, tuple) else output
        self._captured = hs.detach()
        # Early-exit immediately: skip layers > layer_idx, final norm, and lm_head
        raise _LayerCaptureDone()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def layer_idx(self) -> int:
        return self._layer_idx

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def device_name(self) -> str:
        return self._device_str

    def extract(self, texts: list[str]) -> np.ndarray:
        """Extract last non-padding token hidden states at `layer_idx` for a list of strings.

        Sorts inputs by character length before micro-batching to minimize padding waste,
        then restores the original caller order. Because causal attention with right-padding
        is batch-invariant, outputs remain deterministic and bit-identical.
        """
        import torch

        n = len(texts)
        if n == 0:
            return np.zeros((0, self._hidden_size), dtype=np.float32)

        # Stable sort by text length to group similarly-sized chunks into each micro-batch
        if n > self._batch_size:
            order = sorted(range(n), key=lambda idx: len(texts[idx]))
            sorted_texts = [texts[idx] for idx in order]
        else:
            order = None
            sorted_texts = texts

        outputs: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, n, self._batch_size):
                batch_texts = sorted_texts[start : start + self._batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                )
                input_ids = encoded["input_ids"].to(self._device)
                attention_mask = encoded["attention_mask"].to(self._device)

                self._captured = None
                try:
                    _ = self._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                except _LayerCaptureDone:
                    pass

                if self._captured is None:
                    raise RuntimeError(
                        f"Forward hook on layer {self._layer_idx} did not capture any activations."
                    )

                # Last non-padding token index per row (works for both left and right padding)
                seq_len = attention_mask.shape[1]
                last_token_indices = seq_len - 1 - torch.flip(attention_mask, dims=[1]).argmax(dim=1)
                batch_indices = torch.arange(self._captured.shape[0], device=self._captured.device)
                last_hidden = self._captured[batch_indices, last_token_indices]
                outputs.append(last_hidden.to(dtype=torch.float32).cpu().numpy())
                self._captured = None

        stacked = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
        if order is None:
            return stacked

        restored = np.empty_like(stacked)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[sorted_pos]
        return restored

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
