"""Greedy entropy and two objectives over a shared sampled expectimax engine."""
from dataclasses import dataclass, field
from math import isclose, log2
from random import Random
from time import perf_counter
from typing import Protocol

from .core import State, feedback, partition, validate


@dataclass(frozen=True)
class SearchConfig:
    depth: int = 1
    rollouts: int = 10
    action_limit: int | None = 100
    seed: int = 0

    def __post_init__(self):
        if self.depth < 1 or self.rollouts < 1:
            raise ValueError('Depth and rollouts must be positive')
        if self.action_limit is not None and self.action_limit < 1:
            raise ValueError('Action limit must be positive or omitted')


@dataclass
class Decision:
    guess: str
    values: dict[str, float]
    seconds: float
    leaf_rollouts: int = 0
    action_evaluations: int = 0
    diagnostics: dict = field(default_factory=dict)


class Solver(Protocol):
    def choose(self, state: State, legal: tuple[str, ...]) -> Decision: ...


def select(values, candidates):
    """Ties within numerical tolerance: candidate first, then alphabetical."""
    best = max(values.values())
    ties = [g for g, v in values.items() if isclose(v, best, rel_tol=0, abs_tol=1e-12)]
    return min(ties, key=lambda g: (g not in candidates, g))


class EntropySolver:
    def choose(self, state, legal):
        start = perf_counter()
        validate(state, legal)
        if len(state.candidates) == 1:
            word = state.candidates[0]
            return Decision(word, {word: 0.0}, perf_counter() - start)
        n = len(state.candidates)
        values = {}
        for guess in sorted(legal):
            values[guess] = -sum((len(group) / n) * log2(len(group) / n)
                                 for group in partition(state.candidates, guess).values())
        return Decision(select(values, state.candidates), values, perf_counter() - start,
                        action_evaluations=len(values))


class ExpectimaxSolver:
    def __init__(self, objective: str, config: SearchConfig = SearchConfig()):
        if objective not in ('guesses', 'win', 'information'):
            raise ValueError('Objective must be guesses, win, or information')
        self.objective = objective
        self.config = config
        self.rng = Random(config.seed)

    def choose(self, state, legal):
        start = perf_counter()
        validate(state, legal)
        rng = self.rng
        objective = self.objective
        config = self.config
        rollout_count = 0
        evaluations = 0
        # Caches live for this decision only. A leaf estimate is reused rather
        # than re-sampled when identical belief states appear in different paths.
        memo = {}
        action_cache = {}
        leaf_stats = []
        action_samples = []
        rollout_lengths = {}

        def available(words):
            if words not in action_cache:
                pool = sorted(legal)
                if config.action_limit is not None and len(pool) > config.action_limit:
                    candidates = sorted(words)
                    candidate_set = set(words)
                    others = [w for w in pool if w not in candidate_set]
                    # Reserve half for candidates, half for other legal guesses.
                    # Fill unused slots from the other group without duplicates.
                    count_candidates = min(len(candidates), (config.action_limit + 1) // 2)
                    count_others = min(len(others), config.action_limit - count_candidates)
                    count_candidates = min(len(candidates), config.action_limit - count_others)
                    pool = sorted(rng.sample(candidates, count_candidates)
                                  + rng.sample(others, count_others))
                choices = []
                for guess in pool:
                    groups = partition(words, guess)
                    if guess in words or len(groups) > 1:
                        choices.append((guess, groups))
                if not choices:
                    # A legal candidate always either solves or eliminates itself.
                    # Only evaluate this extra action if the sample is useless.
                    guess = rng.choice(words)
                    choices = [(guess, partition(words, guess))]
                action_samples.append(dict(candidates=words, sampled=pool,
                                           evaluated=[g for g, _ in choices]))
                action_cache[words] = choices
            return action_cache[words]

        def simulate(words, budget):
            # The sampled secret stays fixed; guesses cannot inspect it.
            answer = rng.choice(words)
            count = 0
            initial_count = len(words)
            while objective == 'guesses' or count < budget:
                guess = rng.choice(words)
                count += 1
                if guess == answer:
                    rollout_lengths[count] = rollout_lengths.get(count, 0) + 1
                    if objective == 'information':
                        # One explicit completion point distinguishes winning
                        # from merely reducing the candidate set to one.
                        return log2(initial_count) + 1.0
                    return float(-count if objective == 'guesses' else 1)
                pattern = feedback(guess, answer)
                words = tuple(w for w in words if feedback(guess, w) == pattern)
            rollout_lengths[count] = rollout_lengths.get(count, 0) + 1
            if objective == 'information':
                return log2(initial_count / len(words))
            return 0.0

        def value(words, budget, depth):
            nonlocal rollout_count
            if objective != 'guesses' and budget <= 0:
                return 0.0
            if len(words) == 1:
                if objective == 'information':
                    return 1.0  # A budgeted guess submits the identified answer.
                return -1.0 if objective == 'guesses' else 1.0
            key = (words, budget if objective != 'guesses' else 0, depth)
            if key not in memo:
                if depth == 0:
                    rollout_count += config.rollouts
                    samples = [simulate(words, budget) for _ in range(config.rollouts)]
                    average = sum(samples) / len(samples)
                    memo[key] = average
                    leaf_stats.append(dict(candidates=words, remaining=budget, samples=len(samples),
                                           mean=average, sample_variance=(sum((x-average)**2 for x in samples)
                                           / (len(samples)-1)) if len(samples) > 1 else None,
                                           successes=sum(x == 1 for x in samples) if objective == 'win' else None))
                else:
                    memo[key] = max(score(words, budget, depth, g, groups)
                                    for g, groups in decision_actions(words, budget))
            return memo[key]

        def score(words, budget, depth, guess, groups):
            nonlocal evaluations
            evaluations += 1
            total = 0.0
            for group in groups.values():
                solved = group == (guess,)
                future = 0.0 if solved else value(group, budget - 1, depth - 1)
                reward = -1.0 + future if objective == 'guesses' else (1.0 if solved else future)
                if objective == 'information':
                    reward = log2(len(words) / len(group)) + (1.0 if solved else future)
                total += len(group) / len(words) * reward
            return total

        def decision_actions(words, budget):
            if objective == 'information' and budget == 1:
                # With uniform answers every candidate has the same immediate
                # success probability; information breaks the candidate ties.
                candidates = sorted(words)
                if config.action_limit is not None and len(candidates) > config.action_limit:
                    candidates = sorted(rng.sample(candidates, config.action_limit))
                choices = [(g, partition(words, g)) for g in candidates]
                action_samples.append(dict(candidates=words, sampled=candidates,
                                           evaluated=candidates, final_answer_only=True))
                return choices
            return available(words)

        if len(state.candidates) == 1:
            word = state.candidates[0]
            return Decision(word, {word: -1.0 if objective == 'guesses' else 1.0}, perf_counter() - start)
        values = {g: score(state.candidates, state.remaining, config.depth, g, groups)
                  for g, groups in decision_actions(state.candidates, state.remaining)}
        return Decision(select(values, state.candidates), values, perf_counter() - start,
                        rollout_count, evaluations,
                        dict(action_samples=action_samples, leaves=leaf_stats,
                             rollout_length_histogram=rollout_lengths,
                             shared_leaf_estimates=True))
