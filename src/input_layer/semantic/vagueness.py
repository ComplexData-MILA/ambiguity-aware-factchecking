"""
Vagueness / imprecision baseline.

Steps:
1. Load a categorized lexicon (JSON: VA/VG/VD/VC buckets).
2. Split lexicon phrases into single-word vs multiword keys (lowercased word sequences).
3. Scan the claim.
4. Density = 100 * (vague hits) / (words in claim); normalized score = min(density / scale, 1).

"""

import logging
from pathlib import Path
from typing import Any, Iterable

import json
import re

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def words_in_text(text: str) -> list[str]:
    """Extract consecutive alphabetic words (simple contractions supported)."""

    return [m.group(0) for m in _WORD_RE.finditer(text)]


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def score_to_level(score: float) -> str:
    """
    Generic qualitative mapping for normalized scores in [0,1].

    Buckets: [0, 1/3) -> low, [1/3, 2/3) -> medium, else high.
    """

    s = clamp01(float(score))
    if s < 1.0 / 3.0:
        return "low"
    if s < 2.0 / 3.0:
        return "medium"
    return "high"


def load_json(path: str) -> object:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def lexicon_from_dict(d: dict[str, Any]) -> dict[str, set[str]]:
    """
    Build a normalized lexicon from a raw JSON dict.

    Returns: category -> set of phrase strings (lowercased).
    """

    cats: dict[str, set[str]] = {}
    for k, v in d.items():
        if not isinstance(k, str) or not isinstance(v, list):
            continue
        cats[k] = {str(x).lower() for x in v if str(x).strip()}
    return cats


def _all_phrases(categories: dict[str, set[str]]) -> set[str]:
    out: set[str] = set()
    for s in categories.values():
        out |= s
    return out


def _split_unigrams_and_multiword(phrases: Iterable[str]) -> tuple[set[str], set[tuple[str, ...]]]:
    """
    Partition lexicon entries into:
    - single-word set (for fast membership), and
    - multiword tuples of consecutive words (after :func:`words_in_text`).
    """

    unigrams: set[str] = set()
    multi: set[tuple[str, ...]] = set()
    for p in phrases:
        wds = tuple(words_in_text(p.lower()))
        if not wds:
            continue
        if len(wds) == 1:
            unigrams.add(wds[0])
        else:
            multi.add(wds)
    return unigrams, multi


def load_vague_lexicon(*, lexicon_path: str | None = None) -> dict[str, set[str]]:
    """Load lexicon JSON, returning category -> set of lowercase phrases."""

    if lexicon_path:
        path = Path(lexicon_path)
        if not path.exists():
            raise FileNotFoundError(f"Vague lexicon file not found: {path}")
        raw = load_json(str(path))
        if not isinstance(raw, dict):
            raise ValueError(f"Vague lexicon JSON must be an object/dict. Got: {type(raw).__name__}")
        return lexicon_from_dict(raw)

    default_path = Path(__file__).resolve().parent.joinpath("data", "vague_lexicon.json")
    if not default_path.exists():
        raise FileNotFoundError(
            f"Default vague lexicon not found: {default_path}. "
            "Place your lexicon JSON there (VA/VG/VD/VC lists)."
        )
    raw = load_json(str(default_path))
    if not isinstance(raw, dict):
        raise ValueError(f"Vague lexicon JSON must be an object/dict. Got: {type(raw).__name__}")
    return lexicon_from_dict(raw)


def build_vagueness_indexes(
    categories: dict[str, set[str]],
) -> tuple[set[str], set[tuple[str, ...]], dict[str, str]]:
    """
    Precompute indexes for fast scoring.

    Returns (unigrams, multiword_phrases, phrase_to_category).
    """

    unigrams, multi = _split_unigrams_and_multiword(_all_phrases(categories))

    phrase_to_category: dict[str, str] = {}
    for cat, terms in categories.items():
        for t in terms:
            phrase_to_category[t] = cat
    return unigrams, multi, phrase_to_category


def analyze_vagueness(
    claim: str,
    *,
    lexicon_path: str | None = None,
    density_scale_per_100_words: float = 20.0,
) -> dict[str, Any]:
    """
    Detect vague terms in `claim`, compute density per 100 words, and a normalized score in [0,1].

    Returns a dict with keys:
      vague_terms, num_vague_terms, num_words, density_per_100_words, score, category_counts
    """

    categories = load_vague_lexicon(lexicon_path=lexicon_path)
    unigrams, multi, phrase_to_category = build_vagueness_indexes(categories)

    words = [w.lower() for w in words_in_text(claim)]
    n_words = len(words)

    found_terms: list[str] = []
    category_counts: dict[str, int] = {k: 0 for k in categories.keys()}

    used = [False] * n_words

    multi_sorted = sorted(multi, key=len, reverse=True)
    for i in range(n_words):
        if used[i]:
            continue
        for phrase in multi_sorted:
            n = len(phrase)
            if i + n > n_words:
                continue
            if any(used[i : i + n]):
                continue
            if tuple(words[i : i + n]) == phrase:
                term = " ".join(phrase)
                found_terms.append(term)
                used[i : i + n] = [True] * n
                cat = phrase_to_category.get(term, "VC")
                category_counts[cat] = category_counts.get(cat, 0) + 1
                break

    for i, t in enumerate(words):
        if used[i]:
            continue
        if t in unigrams:
            found_terms.append(t)
            cat = phrase_to_category.get(t, "VG")
            category_counts[cat] = category_counts.get(cat, 0) + 1

    num_vague = len(found_terms)
    density = 0.0 if n_words == 0 else (100.0 * num_vague / n_words)
    scale = float(density_scale_per_100_words)
    score = clamp01(0.0 if scale <= 0 else density / scale)

    return {
        "vague_terms": found_terms,
        "num_vague_terms": num_vague,
        "num_words": n_words,
        "density_per_100_words": density,
        "score": score,
        "category_counts": category_counts,
    }


__all__ = [
    "analyze_vagueness",
    "build_vagueness_indexes",
    "clamp01",
    "lexicon_from_dict",
    "load_vague_lexicon",
    "score_to_level",
    "words_in_text",
]


if __name__ == "__main__":
    # Hard-coded toy claims for quick manual testing 
    toy_claims = [
        "There are bats everywhere.",
        "This is kind of effective and very impressive.",
        "Many people think the situation is significant.",
        "The bank is near the river.",
    ]

    for claim in toy_claims:
        r = analyze_vagueness(claim)
        print("=" * 80)
        print(f"Claim: {claim}")
        print(
            f"Vagueness score: {r['score']:.3f} ({score_to_level(r['score'])}) | "
            f"vague_terms={r['num_vague_terms']} | density/100={r['density_per_100_words']:.1f} | "
            f"terms={r['vague_terms']}"
        )
