# Wordle Solver Project Outline

## Purpose

Explore three meanings of a "best" Wordle strategy: gaining information, using fewer guesses, and winning within a guess limit. Compare where each strategy excels or struggles as game conditions change. The project does not seek a single overall winner; the preferred strategy depends on what the player values.

## Game setup

- Implement in Python.
- Start with five-letter words, six guesses, and standard Wordle feedback, including repeated-letter handling.
- Use the same dictionary for legal guesses and possible answers. The solver knows this dictionary.
- Select the hidden answer uniformly from the dictionary.
- Keep all words in the starting dictionary legal to guess throughout a game, even when feedback eliminates them as possible answers.
- Start word-length experiments with four-, five-, and six-letter words; adjust the range later if useful.

## Three strategies

### 1. Maximum information gain - inspired by 3Blue1Brown

Choose the guess that maximizes expected information gained from the next feedback result, measured using entropy over possible feedback outcomes.

Use a greedy maximum-entropy baseline inspired by 3Blue1Brown's exploration of information-theoretic Wordle solving. His full solver includes additional refinements; this project isolates the next-guess information objective.

### 2. Fewest guesses on average - inspired by WordleBot

Use tree-based planning to choose guesses that minimize the expected total number of guesses until the answer is guessed. Planning may continue beyond the experimental guess limit; separately evaluate whether the strategy succeeds within that limit.

This strategy is inspired by WordleBot's objective of solving in as few steps as possible on average. Implement it using our own tree search, rather than attempting an exact reproduction of WordleBot's algorithm.

### 3. Highest probability of winning - the student's strategy

The student's proposed strategy uses tree-based planning to choose guesses that maximize the probability of guessing the answer within the actual remaining guess budget. In standard play, it starts with six guesses and adjusts its planning horizon as guesses are used. In experiments, it adapts to the configured guess limit. Its objective is winning within that budget, rather than gaining the most information or using the fewest guesses on average.

The two planning strategies will provisionally use Monte Carlo Tree Search (MCTS), sharing search machinery and comparable computation budgets while using different scoring objectives. Detailed search settings will be decided during algorithm design.

Before substantial implementation, prototype the planning approach to check whether it can meaningfully evaluate future outcomes within an acceptable computation budget at the intended dictionary scale. It does not need to outperform entropy to pass this feasibility check. Target seconds to tens of seconds per demo decision and hours or overnight for batch experiments; these are provisional targets to validate by measurement.

## Required search-problem formulation

### State

The set of answers consistent with all feedback so far, plus the remaining guess budget. Retain guess-and-feedback history for display and explanation. For the minimum-guesses strategy, the candidate set remains relevant when simulated play continues beyond the evaluation budget.

Knowing the answer because only one candidate remains does not itself finish the game: the solver must guess it.

### State space

All candidate sets and guess-budget values reachable through legal guesses and their feedback outcomes. Simulations for the minimum-guesses objective may extend past the evaluation cutoff.

### Actions

Choose any word from the game's starting dictionary.

### Transition model

For a guess and hidden answer:

1. Compute standard Wordle feedback.
2. Keep only candidates that would produce that same feedback for the guess.
3. Consume one guess.
4. End successfully if the guess equals the hidden answer; otherwise continue, or record failure when the evaluation budget is exhausted.

Feedback is deterministic given the guess and answer. From the solver's perspective, feedback outcomes have probabilities because the answer is unknown.

### Goal and objectives

The game goal is to guess the hidden answer within the allowed number of guesses. The three strategies choose actions using their respective information, expected-guess, or win-probability objectives.

### Search tree

Decision nodes choose guesses. Outcome nodes branch on possible feedback patterns. Each outcome leads to a successor candidate set and another decision, unless play has ended.

The entropy baseline evaluates the immediate feedback partition. The two planning strategies explore future guess-and-feedback sequences.

### Branching factor

- At a decision node, there are at most D available guesses, where D is the starting dictionary size.
- For a word of length L, a guess has at most 3^L possible feedback patterns, with fewer actually reachable. The number of nonempty outcomes is also at most the remaining candidate count.
- For five-letter words, the feedback upper bound is 243 patterns per guess.
- Measure practical branching during experiments. Any action shortlisting or other search restrictions must be documented and applied consistently to the two planning strategies.

## Required probabilistic component

The tree-search solvers maintain a probability distribution over remaining possible answers. Under the uniform starting distribution and deterministic feedback, remaining candidates are equally likely.

During planning, the solvers sample hidden answers from this distribution and perform Monte Carlo rollouts of future guesses and feedback. They use simulated outcomes to estimate expected guesses or the probability of solving within the remaining budget.

This sampling occurs inside solver planning. The entropy baseline may calculate feedback probabilities directly without sampling.

## Experimental structure

### Baseline

Compare all three strategies using five-letter words, six guesses, and one shared dictionary. Evaluate them on the same hidden answers.

### Change one condition at a time

1. **Dictionary size:** Increase or decrease the number of words, using reproducible subsets of a source dictionary. Within each condition, the answer and legal-guess sets remain the same set.
2. **Word length:** Compare four-, five-, and six-letter words. Where available, use a common dictionary size to help separate word-length effects from dictionary-size effects.
3. **Guess budget:** Increase or decrease the allowed guesses while holding word length and dictionary fixed.

Choose exact sizes, budgets, and repetition counts after inspecting available word lists and computational feasibility. Use the same conditions for all strategies. Include a few difficult example states to illustrate different decisions.

## Evaluation

Measure:

- Solve rate within the guess budget.
- Guess-count distributions and average guesses among successful games, always presented alongside solve rate.
- Total guesses until solved for the minimum-guesses objective where evaluated beyond the cutoff.
- Information gained per guess.
- Computation time and search effort.
- Examples where strategies choose different guesses and the consequences of those choices.

Use comparable planning budgets for the two tree-search strategies and report runtime for all three. Document randomness and use reproducible seeds. Do not assume the objectives will produce different decisions or solve rates in every condition.

Interpret findings as results for these implementations, dictionaries, and computation budgets. The entropy-versus-tree-search comparison changes both the objective and planning horizon; acknowledge this when explaining results. Do not claim global optimality.

## Front end and demonstration

Provide a simple way to run the solvers and watch them play the same puzzle. Display guesses, feedback, remaining candidate counts, and final outcomes. Interactive sliders are not required.

The presentation opens with a live demonstration of all three strategies on the same puzzle, using their decisions to introduce their objectives. Then move to prepared graphs and results across thousands of games. A single demo illustrates behavior; the batch experiments support performance conclusions. Exact demo mechanics and experiment counts remain design decisions.

Batch experiments can take hours and be prepared in advance. This is compatible with a faster live demo because one game requires far fewer decisions than a large benchmark. Use precomputed experiment results rather than running full benchmarks live.

## Deliverables

1. **Code:** A working, reasonably documented Python implementation that runs end-to-end, including the game, three strategies, experiment runner, and simple demonstration.
2. **Report:** The student's evaluation and discussion of how strategy and game-condition changes helped or hurt performance, supported by recorded results.
3. **Presentation/demo:** An approximately five-minute presentation and working demonstration, or recorded demo as appropriate to the assignment.

## Presentation flow

1. Start with a live demonstration of all three strategies on the same puzzle.
2. Use the demo to introduce three meanings of "best" and explain each strategy's objective and decisions.
3. Move to the report/slides and show prepared baseline results across thousands of games.
4. Introduce dictionary size, word length, and guess budget one at a time, using prepared graphs.
5. Discuss the observed tradeoffs and which preferences each strategy serves. Similar performance or ties are valid findings.

## Remaining design work before implementation

- Inspect and select source word lists and references.
- Finalize the tree-search method, rollout policy, scoring, stopping rules, and computation limits.
- Select feasible experimental ranges and evaluation sets.
- Specify the simple demo and development sequence.

This outline records the agreed project scope. Algorithm details remain provisional; implementation has not been authorized to begin.
