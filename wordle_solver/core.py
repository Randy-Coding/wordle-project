from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random

Pattern = tuple[int, ...]


@lru_cache(maxsize=250_000)
def feedback(guess: str, answer: str) -> Pattern:
    """Gray=0, yellow=1, green=2. Greens consume letters first."""
    if len(guess) != len(answer):
        raise ValueError('Guess and answer lengths differ')
    colors = [0] * len(guess)
    unused = Counter(a for g, a in zip(guess, answer) if g != a)
    for i, (g, a) in enumerate(zip(guess, answer)):
        if g == a:
            colors[i] = 2
        elif unused[g]:
            colors[i] = 1
            unused[g] -= 1
    return tuple(colors)


def partition(candidates: tuple[str, ...], guess: str) -> dict[Pattern, tuple[str, ...]]:
    groups = defaultdict(list)
    for word in candidates:
        groups[feedback(guess, word)].append(word)
    return {pattern: tuple(words) for pattern, words in groups.items()}


@dataclass(frozen=True)
class State:
    candidates: tuple[str, ...]
    remaining: int

    def observe(self, guess: str, pattern: Pattern) -> 'State':
        candidates = tuple(w for w in self.candidates if feedback(guess, w) == pattern)
        if not candidates:
            raise ValueError('Feedback is inconsistent with every remaining answer')
        return State(candidates, self.remaining - 1)


def validate(state: State, legal: tuple[str, ...]) -> None:
    if state.remaining < 1 or not state.candidates:
        raise ValueError('A decision requires candidates and a positive guess budget')
    if not legal or len(set(legal)) != len(legal):
        raise ValueError('Legal dictionary must be nonempty and unique')
    if len(set(state.candidates)) != len(state.candidates) or not set(state.candidates) <= set(legal):
        raise ValueError('Candidates must be unique legal words')
    if len({len(w) for w in legal}) != 1 or not all(w.isascii() and w.isalpha() and w.islower() for w in legal):
        raise ValueError('Use lowercase ASCII words of one length')


def load_dictionary(path: Path, length: int, size: int | None, seed: int) -> tuple[str, ...]:
    words = sorted({w.strip().lower() for w in path.read_text(encoding='utf-8-sig').splitlines()
                    if len(w.strip()) == length and w.strip().isascii() and w.strip().isalpha()})
    if not words:
        raise ValueError(f'No usable {length}-letter words in {path}')
    if size is not None:
        if size < 1 or size > len(words):
            raise ValueError(f'Size must be between 1 and {len(words)}')
        Random(seed).shuffle(words)
        words = sorted(words[:size])
    return tuple(words)
