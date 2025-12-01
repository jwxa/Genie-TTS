import logging
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..Chinese.G2P import chinese_text_to_phoneme_ids, contains_chinese
from ..Chinese.RobertaEmbedding import roberta_encoder
from ..Japanese.JapaneseG2P import japanese_to_phones
from ..Japanese.SymbolsV2 import symbols_v2
from ..Utils.Constants import BERT_FEATURE_DIM

logger = logging.getLogger(__name__)

HIRAGANA_RE = re.compile(r"[\u3040-\u309F]")
KATAKANA_RE = re.compile(r"[\u30A0-\u30FF]")
LANG_TAG_RE = re.compile(r"^\s*\[(ZH|JP)\]\s*", re.IGNORECASE)


@dataclass
class TextEncoding:
    phoneme_ids: np.ndarray  # shape: (1, seq_len)
    text_bert: np.ndarray  # shape: (seq_len, BERT_FEATURE_DIM)


class TextFrontend:
    """Unified text frontend routing to language-specific G2P/BERT."""

    def _extract_tag(self, text: str) -> Tuple[Optional[str], str]:
        """Extract optional language prefix ([ZH]/[JP]); the tag itself is not synthesized."""
        match = LANG_TAG_RE.match(text)
        if not match:
            return None, text
        tag = match.group(1).upper()
        lang = "zh" if tag == "ZH" else "ja"
        return lang, text[match.end() :]

    def detect_language(self, text: str) -> str:
        has_kana = bool(HIRAGANA_RE.search(text) or KATAKANA_RE.search(text))
        has_cn = contains_chinese(text)
        # Prefer Japanese if kana is present; only-Han defaults to Chinese; otherwise fallback Japanese
        lang = "ja" if has_kana else ("zh" if has_cn else "ja")
        logger.info(
            "[TextFrontend] detect_language=%s len_text=%d sample=%s",
            lang,
            len(text),
            text[:50],
        )
        return lang

    def encode(self, text: str, language: Optional[str] = None) -> TextEncoding:
        tag_lang, stripped_text = self._extract_tag(text)
        effective_text = stripped_text
        lang = language or tag_lang or self.detect_language(effective_text)

        if lang == "zh":
            phoneme_ids, tokens_per_char = chinese_text_to_phoneme_ids(effective_text)
            bert = roberta_encoder.encode(effective_text, tokens_per_char)
        else:
            phoneme_ids = japanese_to_phones(effective_text)
            bert = np.zeros((len(phoneme_ids), BERT_FEATURE_DIM), dtype=np.float32)

        phoneme_array = np.array([phoneme_ids], dtype=np.int64)

        if bert.shape[0] != phoneme_array.shape[1]:
            # BERT 未加载或长度不匹配时兜底补零
            bert = np.zeros((phoneme_array.shape[1], BERT_FEATURE_DIM), dtype=np.float32)

        flat_ids = phoneme_array[0].tolist()
        token_preview = [
            symbols_v2[idx] if 0 <= idx < len(symbols_v2) else str(idx)
            for idx in flat_ids[:50]
        ]
        logger.info(
            "[TextFrontend] lang=%s len_text=%d seq_len=%d bert_shape=%s tokens=%s",
            lang,
            len(effective_text),
            phoneme_array.shape[1],
            bert.shape,
            token_preview,
        )

        return TextEncoding(
            phoneme_ids=phoneme_array,
            text_bert=bert,
        )


text_frontend = TextFrontend()
