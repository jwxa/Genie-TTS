import logging
import os
import re
from typing import Dict, List, Optional, Tuple

from pypinyin import Style
from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials

from .g2pw import G2PWPinyin
from ..Japanese.SymbolsV2 import symbol_to_id_v2

logger = logging.getLogger(__name__)

CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
SUPPORTED_PUNCT = {"!", "?", ",", ".", "-"}
UNK_TOKEN = "UNK"
SPACE_TOKEN = "SP"

PUNCT_NORMALIZATION: Dict[str, str] = {
    "，": ",",
    ",": ",",
    "。": ".",
    ".": ".",
    "！": "!",
    "!": "!",
    "？": "?",
    "?": "?",
    "、": ",",
    "；": ".",
    ";": ".",
    "：": ".",
    ":": ".",
    "——": "-",
    "—": "-",
    "－": "-",
    "…": ".",
    "·": ",",
    "（": ",",
    "）": ",",
    "【": ",",
    "】": ",",
    "「": ",",
    "」": ",",
    "《": ",",
    "》": ",",
}

OPENCPOP_MAP_PATH = os.path.join(os.path.dirname(__file__), "opencpop-strict.txt")
DEFAULT_MODEL_DIR = os.getenv("G2PW_MODEL_DIR") or os.path.join(os.path.dirname(__file__), "G2PWModel")
DEFAULT_MODEL_SOURCE = os.getenv("G2PW_MODEL_SOURCE") or os.getenv("bert_path")


def _token_to_id(token: str) -> int:
    return symbol_to_id_v2.get(token, symbol_to_id_v2[UNK_TOKEN])


def _load_pinyin_symbol_map(file_path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                mapping[parts[0]] = parts[1]
    except FileNotFoundError:
        logger.warning("Pinyin symbol map not found at %s", file_path)
    return mapping


class ChineseG2P:
    """中文 G2P：复用 GPT-SoVITS 的 g2pw 推理逻辑"""

    def __init__(self, model_dir: Optional[str] = None, model_source: Optional[str] = None):
        self._pinyin_map = _load_pinyin_symbol_map(OPENCPOP_MAP_PATH)
        self._model_dir = model_dir or DEFAULT_MODEL_DIR
        self._model_source = model_source or DEFAULT_MODEL_SOURCE
        self._g2pw: Optional[G2PWPinyin] = None

    def _init_g2pw(self) -> Optional[G2PWPinyin]:
        os.makedirs(os.path.dirname(self._model_dir) or ".", exist_ok=True)
        try:
            return G2PWPinyin(
                model_dir=self._model_dir,
                model_source=self._model_source,
                enable_non_tradional_chinese=False,
                v_to_u=False,
                neutral_tone_with_five=True,
            )
        except Exception as exc:  # pragma: no cover - 兜底错误提示
            logger.warning("Failed to init g2pw: %s", exc)
            return None

    def _ensure_g2pw(self) -> bool:
        if self._g2pw:
            return True
        self._g2pw = self._init_g2pw()
        return self._g2pw is not None

    def _normalize_text(self, text: str) -> str:
        normalized = []
        for ch in text:
            normalized.append(PUNCT_NORMALIZATION.get(ch, ch))
        return "".join(normalized)

    def _predict_pinyin(self, text: str) -> List[str]:
        if not self._ensure_g2pw():
            return []
        try:
            return self._g2pw.lazy_pinyin(text, neutral_tone_with_five=True, style=Style.TONE3)
        except Exception as exc:  # pragma: no cover
            logger.warning("g2pw inference failed: %s", exc)
            return []

    def _pinyin_to_tokens(self, pinyin: str) -> List[str]:
        if not pinyin or not pinyin[-1].isdigit():
            return [UNK_TOKEN]

        tone = pinyin[-1]
        initial = to_initials(pinyin)
        final = to_finals_tone3(pinyin, neutral_tone_with_five=True)
        if not final:
            return [UNK_TOKEN]

        final_base = final[:-1]
        pinyin_base = initial + final_base

        if initial:
            v_rep_map = {"uei": "ui", "iou": "iu", "uen": "un"}
            if final_base in v_rep_map:
                pinyin_base = initial + v_rep_map[final_base]
        else:
            pinyin_rep_map = {"ing": "ying", "i": "yi", "in": "yin", "u": "wu"}
            if pinyin_base in pinyin_rep_map:
                pinyin_base = pinyin_rep_map[pinyin_base]
            else:
                single_rep_map = {"v": "yu", "e": "e", "i": "y", "u": "w"}
                if pinyin_base and pinyin_base[0] in single_rep_map:
                    pinyin_base = single_rep_map[pinyin_base[0]] + pinyin_base[1:]

        mapped = self._pinyin_map.get(pinyin_base)
        if not mapped:
            logger.debug("Unknown pinyin base %s from %s", pinyin_base, pinyin)
            return [UNK_TOKEN]

        initial_symbol, final_symbol = mapped.split(" ")
        return [initial_symbol, f"{final_symbol}{tone}"]

    def _map_non_chinese(self, char: str) -> str:
        if char in PUNCT_NORMALIZATION:
            return PUNCT_NORMALIZATION[char]
        if char in SUPPORTED_PUNCT:
            return char
        if char.isspace():
            return SPACE_TOKEN
        return UNK_TOKEN

    def text_to_ids(self, text: str) -> Tuple[List[int], List[int]]:
        if not text:
            return [], []

        if not self._ensure_g2pw():
            raise RuntimeError("g2pw is not available; please check dependencies.")

        normalized_text = self._normalize_text(text)
        pinyins = self._predict_pinyin(normalized_text)

        if len(pinyins) != len(normalized_text):
            logger.warning(
                "g2pw output length mismatch: text_len=%d pinyin_len=%d", len(normalized_text), len(pinyins)
            )

        phoneme_tokens: List[str] = []
        tokens_per_char: List[int] = []

        for idx, char in enumerate(normalized_text):
            pinyin = pinyins[idx] if idx < len(pinyins) else ""
            if CHINESE_CHAR_RE.match(char):
                tokens = self._pinyin_to_tokens(pinyin)
            else:
                tokens = [self._map_non_chinese(char)]

            phoneme_tokens.extend(tokens)
            tokens_per_char.append(len(tokens))

        phoneme_ids = [_token_to_id(tok) for tok in phoneme_tokens]

        logger.info(
            "[G2P zh] len_text=%d tokens=%d sample=%s",
            len(text),
            len(phoneme_ids),
            phoneme_tokens[:50],
        )

        return phoneme_ids, tokens_per_char


chinese_g2p = ChineseG2P()


def chinese_text_to_phoneme_ids(text: str) -> Tuple[List[int], List[int]]:
    return chinese_g2p.text_to_ids(text)


def contains_chinese(text: str) -> bool:
    has_cn = bool(CHINESE_CHAR_RE.search(text))
    logger.info("[G2P zh] contains_chinese=%s len=%d sample=%s", has_cn, len(text), text[:50])
    return has_cn
