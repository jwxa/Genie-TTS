import logging
import os
import threading
from typing import Optional, Sequence

import numpy as np
import onnxruntime as ort

from ..ModelManager import SESS_OPTIONS
from ..Utils.Constants import BERT_FEATURE_DIM

logger = logging.getLogger(__name__)

DEFAULT_ROBERTA_ID = os.getenv("ROBERTA_MODEL_ID", "hfl/chinese-roberta-wwm-ext-large")
DEFAULT_ROBERTA_ONNX = os.getenv("ROBERTA_ONNX_PATH")
ORT_PROVIDERS = ["CPUExecutionProvider"]


def _pad_or_truncate(features: np.ndarray) -> np.ndarray:
    if features.shape[1] == BERT_FEATURE_DIM:
        return features.astype(np.float32)
    if features.shape[1] > BERT_FEATURE_DIM:
        return features[:, :BERT_FEATURE_DIM].astype(np.float32)

    pad = np.zeros((features.shape[0], BERT_FEATURE_DIM - features.shape[1]), dtype=np.float32)
    return np.concatenate([features, pad], axis=1).astype(np.float32)


class RobertaEncoder:
    """RoBERTa 编码器，支持 ONNX 优先、PyTorch 兜底。"""

    def __init__(self):
        self._session: Optional[ort.InferenceSession] = None
        self._tokenizer = None
        self._torch_model = None
        self._hidden_size: int = BERT_FEATURE_DIM
        self._lock = threading.Lock()
        self._ready: bool = False

    def _load_tokenizer(self, model_id: str):
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    def _load_onnx(self, onnx_path: str, model_id: str) -> bool:
        self._load_tokenizer(model_id)
        self._session = ort.InferenceSession(
            onnx_path,
            providers=ORT_PROVIDERS,
            sess_options=SESS_OPTIONS,
        )
        output_shape = self._session.get_outputs()[0].shape
        if output_shape and len(output_shape) >= 3 and output_shape[-1]:
            self._hidden_size = int(output_shape[-1])
        return True

    def _load_torch(self, model_id: str) -> bool:
        try:
            from transformers import AutoModel
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - 兜底提示
            logger.warning(
                "Failed to import transformers/torch for RoBERTa: %s. "
                "Please install `transformers` and `torch`, or provide ROBERTA_ONNX_PATH.",
                exc,
            )
            return False

        self._load_tokenizer(model_id)
        self._torch_model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        self._torch_model.eval()
        self._hidden_size = getattr(self._torch_model.config, "hidden_size", BERT_FEATURE_DIM)
        return True

    def _ensure_ready(self) -> bool:
        with self._lock:
            if self._ready:
                return True

            model_id = os.getenv("ROBERTA_MODEL_ID", DEFAULT_ROBERTA_ID)
            onnx_path = os.getenv("ROBERTA_ONNX_PATH", DEFAULT_ROBERTA_ONNX)

            if onnx_path and os.path.isfile(onnx_path):
                try:
                    if self._load_onnx(onnx_path, model_id):
                        self._ready = True
                        logger.info("Loaded RoBERTa ONNX from %s", onnx_path)
                        return True
                except Exception as exc:  # pragma: no cover - 兜底提示
                    logger.warning("Failed to load RoBERTa ONNX, fallback to PyTorch: %s", exc)

            if self._load_torch(model_id):
                self._ready = True
                logger.info("Loaded RoBERTa model %s via transformers.", model_id)
                return True

            return False

    def encode(self, text: str, tokens_per_char: Sequence[int]) -> np.ndarray:
        """
        生成 RoBERTa 特征，并按字符扩展到音素长度。
        tokens_per_char: 每个字符对应的音素数量，保证长度 = len(text)。
        """
        total_tokens = sum(tokens_per_char)
        if not text or total_tokens == 0:
            return np.zeros((0, BERT_FEATURE_DIM), dtype=np.float32)

        if len(tokens_per_char) != len(text):
            logger.warning("tokens_per_char length mismatch, expected %d got %d", len(text), len(tokens_per_char))

        if not self._ensure_ready():
            return np.zeros((total_tokens, BERT_FEATURE_DIM), dtype=np.float32)

        if self._session:
            inputs = self._tokenizer(
                list(text),
                is_split_into_words=True,
                add_special_tokens=False,
                return_tensors="np",
            )
            ort_inputs = {k: v for k, v in inputs.items()}
            hidden = self._session.run(None, ort_inputs)[0][0]
        else:
            import torch

            inputs = self._tokenizer(
                list(text),
                is_split_into_words=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            with torch.no_grad():
                hidden_states = self._torch_model(**inputs).last_hidden_state
            hidden = hidden_states.squeeze(0).cpu().numpy()

        expanded: list[np.ndarray] = []
        for idx, count in enumerate(tokens_per_char):
            base_emb = hidden[idx] if idx < hidden.shape[0] else np.zeros((self._hidden_size,), dtype=np.float32)
            for _ in range(max(count, 1)):
                expanded.append(base_emb)

        features = np.vstack(expanded).astype(np.float32) if expanded else np.zeros(
            (total_tokens, self._hidden_size), dtype=np.float32
        )
        return _pad_or_truncate(features)


roberta_encoder = RobertaEncoder()
