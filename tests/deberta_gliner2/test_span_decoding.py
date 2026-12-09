"""End-to-end CPU tests for GLiNER2 span decoding: preprocess, pooler, format.

The pooler's heads are replaced with fakes so the tests need neither vLLM nor
gliner2: every span scores ``sigmoid(HIDDEN)`` and the count head predicts a
fixed number of instances. That isolates what the serving code does with the
model's output.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from plugins.deberta_gliner2.processor import (
    build_special_token_ids,
    decode_output,
    format_results,
    infer_schemas_from_dict,
    normalize_gliner2_schema,
    preprocess,
)

_STUBS = {}
for _pkg in ["vllm_factory", "vllm_factory.pooling", "vllm_factory.pooling.protocol"]:
    if _pkg not in sys.modules:
        _mod = types.ModuleType(_pkg)
        _mod.__path__ = []
        _STUBS[_pkg] = _mod
        sys.modules[_pkg] = _mod
if "vllm_factory.pooling.protocol" in _STUBS:
    _STUBS["vllm_factory.pooling.protocol"].PoolerContext = type("PoolerContext", (), {})
    _STUBS["vllm_factory.pooling.protocol"].split_hidden_states = lambda *a, **kw: None

_POOLER_PATH = Path(__file__).resolve().parents[2] / "poolers" / "gliner2.py"
_spec = importlib.util.spec_from_file_location("gliner2_pooler_span_test", str(_POOLER_PATH))
_pooler_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pooler_mod)
for _name, _mod in _STUBS.items():
    if sys.modules.get(_name) is _mod:
        del sys.modules[_name]

GLiNER2Pooler = _pooler_mod.GLiNER2Pooler

HIDDEN = 8
MAX_WIDTH = 4


class _VocabTokenizer:
    """One token per word; each distinct token gets its own id."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def tokenize(self, token: str) -> list[str]:
        return [token] if token else []

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab.setdefault(token, len(self.vocab) + 1) for token in tokens]


class _FixedCount(torch.nn.Module):
    """Count head that always predicts ``count`` instances."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.count = count

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = torch.full((embeddings.shape[0], 20), -10.0)
        logits[:, self.count] = 10.0
        return logits


def _pooler(count: int) -> GLiNER2Pooler:
    pooler = GLiNER2Pooler.__new__(GLiNER2Pooler)
    torch.nn.Module.__init__(pooler)
    pooler.max_width = MAX_WIDTH
    pooler.count_pred = _FixedCount(count)
    pooler.count_embed = lambda fields, n: fields.unsqueeze(0).expand(n, *fields.shape)
    pooler.span_rep = lambda tokens, spans: torch.ones(1, tokens.shape[1], MAX_WIDTH, HIDDEN)
    return pooler


def _serve(text: str, schema: dict, count: int, **flags) -> dict:
    tokenizer = _VocabTokenizer()
    normalized = normalize_gliner2_schema(schema)
    prepared = preprocess(
        tokenizer, text, normalized, special_token_ids=build_special_token_ids(tokenizer)
    )
    kwargs = {**prepared, "threshold": 0.5}
    hidden = torch.ones(len(prepared["input_ids"]), HIDDEN)
    packed = _pooler(count)._process_single(hidden, kwargs)
    results = decode_output(packed, normalized, prepared["task_types"])
    return format_results(results, threshold=0.5, **flags)


def _assert_inside(text: str, span: dict) -> None:
    assert 0 <= span["start"] < span["end"] <= len(text), span
    assert text[span["start"] : span["end"]] == span["text"], span


@pytest.mark.parametrize("label_count", [1, 83, 300])
def test_entities_keep_every_label_when_the_count_head_predicts_zero(label_count):
    text = "Ann went to Rome."
    labels = [f"label_{index}" for index in range(label_count - 1)] + ["person"]

    result = _serve(text, {"entities": labels}, count=0, include_spans=True)

    assert list(result["entities"]) == labels
    assert result["entities"]["person"]
    for span in result["entities"]["person"]:
        _assert_inside(text, span)


@pytest.mark.parametrize("text", ["Tom", "hi", "Tom went home"])
def test_spans_stay_inside_an_input_without_final_punctuation(text):
    result = _serve(
        text, {"entities": ["person"]}, count=1, include_confidence=True, include_spans=True
    )

    assert result["entities"]["person"]
    for span in result["entities"]["person"]:
        _assert_inside(text, span)


def test_preprocess_keeps_offsets_in_the_caller_text():
    prepared = preprocess(_VocabTokenizer(), "Tom", normalize_gliner2_schema({"entities": ["x"]}))

    assert prepared["text_tokens"] == ["tom", "."]
    assert prepared["start_mapping"] == [0, 3]
    assert prepared["end_mapping"] == [3, 3]
    assert prepared["original_text"] == "Tom"


def test_each_relation_is_its_own_head_and_tail_schema():
    schema = normalize_gliner2_schema(
        {"relations": {"works_at": {"description": "person works at organization"}, "lives_in": {}}}
    )

    inferred = infer_schemas_from_dict(schema)

    assert inferred["task_types"] == ["relations", "relations"]
    assert inferred["schemas"] == [
        ["(", "[P]", "works_at: person works at organization", "(", "[R]", "head", "[R]", "tail", ")", ")"],
        ["(", "[P]", "lives_in", "(", "[R]", "head", "[R]", "tail", ")", ")"],
    ]


@pytest.mark.parametrize(
    "relations", [["works_at"], {"works_at": {"description": "person works at organization"}}]
)
def test_relations_return_head_and_tail_with_offsets(relations):
    text = "Ann works at Acme."

    result = _serve(
        text, {"relations": relations}, count=1, include_confidence=True, include_spans=True
    )

    (instance,) = result["relation_extraction"]["works_at"]
    for side in ("head", "tail"):
        assert set(instance[side]) == {"text", "confidence", "start", "end"}
        _assert_inside(text, instance[side])


def test_relations_still_follow_a_zero_count_prediction():
    result = _serve("Ann works at Acme.", {"relations": ["works_at"]}, count=0)

    assert result == {"relation_extraction": {"works_at": []}}


def test_two_relations_of_one_type_decode_their_own_head_and_tail():
    text = "Ann works at Acme. Bob works at Globex."
    start_map = [0, 4, 10, 13, 17, 19, 23, 29, 32, 38]
    end_map = [3, 9, 12, 17, 18, 22, 28, 31, 38, 39]
    text_len = len(start_map)
    scores = torch.zeros(2, 2, text_len, MAX_WIDTH)
    scores[0, 0, 0, 0] = 0.9
    scores[0, 1, 3, 0] = 0.8
    scores[0, 1, 1, 0] = 0.6
    scores[1, 0, 5, 0] = 0.95
    scores[1, 1, 8, 0] = 0.85

    decoded = GLiNER2Pooler.__new__(GLiNER2Pooler)._decode_relations(
        scores, 2, ["head", "tail"], text_len, [], text, start_map, end_map, 0.5, "works_at"
    )
    result = format_results(
        {"works_at": decoded}, include_confidence=True, include_spans=True
    )

    assert result == {
        "relation_extraction": {
            "works_at": [
                {
                    "head": {"text": "Ann", "confidence": pytest.approx(0.9), "start": 0, "end": 3},
                    "tail": {"text": "Acme", "confidence": pytest.approx(0.8), "start": 13, "end": 17},
                },
                {
                    "head": {"text": "Bob", "confidence": pytest.approx(0.95), "start": 19, "end": 22},
                    "tail": {
                        "text": "Globex",
                        "confidence": pytest.approx(0.85),
                        "start": 32,
                        "end": 38,
                    },
                },
            ]
        }
    }
    plain = format_results({"works_at": decoded})
    assert plain == {"relation_extraction": {"works_at": [("Ann", "Acme"), ("Bob", "Globex")]}}
