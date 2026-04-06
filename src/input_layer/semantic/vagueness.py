"""
Vagueness / imprecision baseline.

Steps:
1. Load a categorized lexicon (JSON: VA/VG/VD/VC buckets).
2. Split lexicon phrases into single-word vs multiword keys (lowercased word sequences).
3. Scan the claim.
4. Density = 100 * (vague hits) / (words in claim); normalized score = min(density / scale, 1).

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


@dataclass(frozen=True)
class VaguenessConfig:
    """
    Lexicon-based vagueness: which JSON file to load and how to scale density into [0,1].
    """

    lexicon_path: str | None = None
    density_scale_per_100_words: float = 20.0


@dataclass(frozen=True)
class VaguenessResult:
    vague_terms: list[str]
    num_vague_terms: int
    num_words: int
    density_per_100_words: float
    score: float
    category_counts: dict[str, int]


@dataclass(frozen=True)
class VagueLexicon:
    """
    In-memory lexicon: category code -> set of phrase strings (lower case).

    On-disk JSON shape::

        {
          "VA": ["about", "around", ...],
          "VG": ["thing", "stuff", ...],
          "VD": ["big", "effective", ...],
          "VC": ["and/or", "etc", "kind of", "sort of", ...]
        }
    """

    categories: dict[str, set[str]]

    @classmethod
    def from_dict(cls, d: dict) -> "VagueLexicon":
        """Build from a raw JSON dict; skips malformed entries."""

        cats: dict[str, set[str]] = {}
        for k, v in d.items():
            if not isinstance(k, str) or not isinstance(v, list):
                continue
            cats[k] = {str(x).lower() for x in v if str(x).strip()}
        return cls(categories=cats)

    def all_phrases(self) -> set[str]:
        """Flatten all phrases from every category (for building match indexes)."""

        out: set[str] = set()
        for s in self.categories.values():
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


def _load_default_lexicon() -> VagueLexicon:
    """Package-bundled seed lexicon (``data/vague_lexicon_sample.json``)."""

    from importlib import resources
    import json

    lex_path = resources.files(__package__).joinpath("data", "vague_lexicon_sample.json")
    d = json.loads(lex_path.read_text(encoding="utf-8"))
    return VagueLexicon.from_dict(d)


class VaguenessScorer:
    """
    Lexicon-based vagueness scorer.

    Thread-safe after construction (immutable lexicon + precomputed indexes).
    """

    def __init__(self, config: VaguenessConfig | None = None) -> None:
        self.config = config or VaguenessConfig()
        self.lexicon = self._load_lexicon()
        # Pre-split phrases so ``analyze`` only scans the claim.
        self._unigrams, self._multi = _split_unigrams_and_multiword(self.lexicon.all_phrases())

        # Map phrase string -> category label (first category wins if duplicated across keys).
        cat_lookup: dict[str, str] = {}
        for cat, terms in self.lexicon.categories.items():
            for t in terms:
                cat_lookup[t] = cat
        self._category_lookup = cat_lookup

    def _load_lexicon(self) -> VagueLexicon:
        """User path overrides bundled default."""

        if self.config.lexicon_path:
            path = Path(self.config.lexicon_path)
            if not path.exists():
                raise FileNotFoundError(f"Vague lexicon file not found: {path}")
            d = load_json(str(path))
            return VagueLexicon.from_dict(d)
        # Default: sibling data file (keep just one lexicon file in-repo).
        default_path = Path(__file__).resolve().parent.joinpath("data", "vague_lexicon.json")
        if not default_path.exists():
            raise FileNotFoundError(
                f"Default vague lexicon not found: {default_path}. "
                "Place your lexicon JSON there (VA/VG/VD/VC lists)."
            )
        d = load_json(str(default_path))
        return VagueLexicon.from_dict(d)

    def analyze(self, claim: str) -> VaguenessResult:
        """
        Detect vague terms in ``claim``, compute density per 100 words, and a normalized score in [0,1].
        """

        # Lowercase surface words for case-insensitive matching.
        words = [w.lower() for w in words_in_text(claim)]
        n_words = len(words)

        found_terms: list[str] = []
        category_counts: dict[str, int] = {k: 0 for k in self.lexicon.categories.keys()}

        # Greedy: mark positions consumed by a multiword hit so we do not double-count parts.
        used = [False] * n_words

        # Longer phrases first so "kind of" wins over "kind" + "of" as separate unigrams if both existed.
        multi_sorted = sorted(self._multi, key=len, reverse=True)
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
                    cat = self._category_lookup.get(term, "VC")
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                    break

        # Remaining positions: single-word lexicon hits.
        for i, t in enumerate(words):
            if used[i]:
                continue
            if t in self._unigrams:
                found_terms.append(t)
                cat = self._category_lookup.get(t, "VG")
                category_counts[cat] = category_counts.get(cat, 0) + 1

        num_vague = len(found_terms)
        density = 0.0 if n_words == 0 else (100.0 * num_vague / n_words)
        scale = float(self.config.density_scale_per_100_words)
        score = clamp01(0.0 if scale <= 0 else density / scale)

        return VaguenessResult(
            vague_terms=found_terms,
            num_vague_terms=num_vague,
            num_words=n_words,
            density_per_100_words=density,
            score=score,
            category_counts=category_counts,
        )


if __name__ == "__main__":
    scorer = VaguenessScorer()

    # Hard-coded toy claims for quick manual testing (no CLI args).
    toy_claims = [
        "There are bats everywhere.",
        "This is kind of effective and very impressive.",
        "Many people think the situation is significant.",
        "The bank is near the river.",
    ]

    for claim in toy_claims:
        r = scorer.analyze(claim)
        print("=" * 80)
        print(f"Claim: {claim}")
        print(
            f"Vagueness score: {r.score:.3f} ({score_to_level(r.score)}) | "
            f"vague_terms={r.num_vague_terms} | density/100={r.density_per_100_words:.1f} | "
            f"terms={r.vague_terms}"
        )
