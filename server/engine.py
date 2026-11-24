"""In-memory demo coordinator. No experiment runner or algorithm changes."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import multiprocessing as mp
from secrets import choice, token_urlsafe
from threading import RLock
from time import monotonic

from wordle_solver.core import State, feedback
from wordle_solver.solvers import Decision, ExpectimaxSolver, SearchConfig

STRATEGIES = {
    'entropy': 'Maximum information',
    'guesses': 'Fewest guesses on average',
    'win': 'Highest win probability',
}
PRESETS = {'demo-10': dict(depth=1, rollouts=10, action_limit=100, seed=0),
           'demo-100': dict(depth=1, rollouts=100, action_limit=100, seed=565)}
# Keep the existing API key for frontend/session compatibility.
UNITS = {'entropy': 'estimated information + completion score', 'guesses': 'estimated guesses to solve',
         'win': 'estimated success probability'}


def _choose_in_process(solver, state, legal):
    """Return the decision and advanced RNG state from a CPU worker."""
    return solver.choose(state, legal), solver


class ApiError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


@dataclass
class Board:
    state: State
    solver: object
    moves: list = field(default_factory=list)
    solved: bool = False
    failed: bool = False
    next_decision: Decision | None = None
    next_solver: object = None
    forecast: dict | None = None
    planning_seconds: float = 0.0
    last_planning_seconds: float = 0.0


class Engine:
    def __init__(self, legal, workers=1, queue=6, max_sessions=20, ttl=3600, processes=False):
        if not 1 <= workers <= 4 or not 3 <= workers + queue <= 30 or not 1 <= max_sessions <= 100 or not 60 <= ttl <= 86400:
            raise ValueError('Use 1–4 workers, capacity 3–30, 1–100 sessions and TTL 60–86400 seconds.')
        self.dictionaries = legal if isinstance(legal, dict) else {'original': legal}
        if not self.dictionaries or any(not words for words in self.dictionaries.values()):
            raise ValueError('At least one nonempty dictionary is required.')
        self.legal = self.dictionaries.get('original', next(iter(self.dictionaries.values())))
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='demo')
        self.compute_pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'))
                             if processes else None)
        self.capacity = workers + queue
        self.max_sessions, self.ttl = max_sessions, ttl
        self.sessions, self.jobs = {}, {}
        self.lock = RLock()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.compute_pool:
            self.compute_pool.shutdown(wait=True, cancel_futures=True)

    def _choose(self, solver, state, legal):
        if self.compute_pool is None:
            return solver.choose(state, legal), solver
        return self.compute_pool.submit(_choose_in_process, solver, state, legal).result()

    def _clean(self):
        now = monotonic()
        for sid, session in list(self.sessions.items()):
            active = any(self.jobs[j]['status'] in ('pending', 'running') for j in session['jobs'])
            if not active and now - session['touched'] > self.ttl:
                self._delete(sid)

    def _delete(self, sid):
        session = self.sessions.pop(sid)
        for jid in session['jobs']:
            job = self.jobs.get(jid)
            # Retain in-flight entries for queue accounting until workers exit.
            if job and job['status'] not in ('pending', 'running'):
                self.jobs.pop(jid, None)

    def delete(self, sid):
        with self.lock:
            if sid in self.sessions:
                self._delete(sid)
            return {'deleted': True}

    def _session(self, sid):
        self._clean()
        if sid not in self.sessions:
            raise ApiError(404, 'Session expired or server restarted. Reset to start again.')
        session = self.sessions[sid]
        session['touched'] = monotonic()
        return session

    def create(self, answer=None, budget=6, preset='demo-100', opener='stare', dictionary='original'):
        with self.lock:
            self._clean()
            if len(self.sessions) >= self.max_sessions:
                raise ApiError(503, 'Demo is busy. Try again after an existing session expires.')
            if preset not in PRESETS or budget not in (3, 4, 6):
                raise ApiError(422, 'Choose a supported preset and budget.')
            if dictionary not in self.dictionaries:
                raise ApiError(422, 'Choose a supported dictionary.')
            legal = self.dictionaries[dictionary]
            opener = opener.lower().strip()
            if opener not in legal:
                raise ApiError(422, 'Opener must be in the selected dictionary.')
            answer = answer.lower().strip() if answer else choice(legal)
            if answer not in legal:
                raise ApiError(422, 'Answer must be in the selected dictionary.')
            config = SearchConfig(**PRESETS[preset])
            sid = token_urlsafe(24)
            self.sessions[sid] = dict(answer=answer, budget=budget, preset=preset, opener=opener,
                dictionary=dictionary, legal=legal, version=0, rounds={}, jobs=[],
                human=Board(State(legal, budget), None), touched=monotonic(), boards={
                    name: Board(State(legal, budget),
                                ExpectimaxSolver('information' if name == 'entropy' else name, config))
                    for name in STRATEGIES})
            self._human_move(self.sessions[sid], opener, fixed=True)
            return self.snapshot(sid)

    def _human_move(self, session, guess, fixed=False):
        board = session['human']
        pattern = feedback(guess, session['answer'])
        state = board.state.observe(guess, pattern)
        solved = guess == session['answer']
        board.state = state
        board.solved, board.failed = solved, not solved and state.remaining == 0
        board.moves.append(dict(strategy='human', guess=guess, feedback=pattern,
            turn=len(board.moves) + 1, candidates=len(state.candidates), remaining=state.remaining,
            planning_seconds=0, cumulative_seconds=0, selected_value=None, units='',
            fixed_opener=fixed, solved=board.solved, failed=board.failed))

    def human_guess(self, sid, guess, version):
        with self.lock:
            s = self._session(sid)
            board = s['human']
            guess = guess.lower()
            if guess not in s['legal']:
                raise ApiError(422, 'Use a word from the selected dictionary.')
            # Version is the number of human moves already observed by the client.
            if 1 <= version < len(board.moves) and board.moves[version]['guess'] == guess:
                return self.snapshot(sid)
            if version != len(board.moves):
                raise ApiError(409, 'Human board changed. Reload the page to refresh it.')
            if board.solved or board.failed:
                raise ApiError(409, 'Your board has finished. Reset to play again.')
            self._human_move(s, guess)
            return self.snapshot(sid)

    def snapshot(self, sid, reveal=False):
        with self.lock:
            s = self._session(sid)
            result = dict(id=sid, version=s['version'], budget=s['budget'], preset=s['preset'], opener=s['opener'],
                dictionary=s['dictionary'], dictionary_size=len(s['legal']),
                human=dict(moves=deepcopy(s['human'].moves), candidates=len(s['human'].state.candidates),
                           solved=s['human'].solved, failed=s['human'].failed),
                boards={name: dict(moves=deepcopy(b.moves), candidates=len(b.state.candidates),
                                  forecast=deepcopy(b.forecast), planning_seconds=b.planning_seconds,
                                  last_planning_seconds=b.last_planning_seconds,
                                  solved=b.solved, failed=b.failed) for name, b in s['boards'].items()},
                jobs=[jid for jid in s['jobs'] if self.jobs[jid]['status'] in ('pending', 'running', 'failed')])
            if reveal:
                result['answer'] = s['answer']
            return result

    def rounds(self, sid, version):
        with self.lock:
            s = self._session(sid)
            # Exact request replay remains safe even after completion.
            if version in s['rounds']:
                return deepcopy(s['rounds'][version])
            if version != s['version']:
                raise ApiError(409, 'Round version changed. Reload the session state.')
            if any(self.jobs[j]['status'] in ('pending', 'running', 'failed') for j in s['jobs']):
                raise ApiError(409, 'Finish or retry the current round before advancing.')
            names = [n for n, b in s['boards'].items() if not (b.solved or b.failed)]
            active = sum(j['status'] in ('pending', 'running') for j in self.jobs.values())
            if active + len(names) > self.capacity:
                raise ApiError(503, 'Solver queue is busy. Retry shortly.')
            ids = []
            for name in names:
                jid = token_urlsafe(24)
                self.jobs[jid] = dict(id=jid, session=sid, strategy=name, status='pending', move=None, error=None)
                s['jobs'].append(jid)
                ids.append(jid)
                board = s['boards'][name]
                forced = not board.moves
                cached = board.next_decision
                if forced or cached is not None:
                    # Publish every ready guess before any next-move CPU work
                    # starts. Thus all boards advance immediately on Next.
                    solver = deepcopy(board.next_solver if cached is not None else board.solver)
                    decision = Decision(s['opener'], {}, 0.0) if forced else cached
                    move = self._apply_move(s, board, name, decision, solver, forced, counted=True)
                    self.jobs[jid].update(move=move, phase='forecast')
            result = dict(jobs=ids, version=version + (1 if names else 0))
            s['rounds'][version] = result
            s['version'] = result['version']
            result['session'] = self.snapshot(sid)
            for jid in ids:
                self.pool.submit(self._run, jid)
            return deepcopy(result)

    def _apply_move(self, session, board, name, decision, solver, forced, counted):
        """Caller holds lock. Feedback is cheap; search never happens here."""
        pattern = feedback(decision.guess, session['answer'])
        state = board.state.observe(decision.guess, pattern)
        value = decision.values.get(decision.guess)
        if not forced and not counted:
            board.planning_seconds += decision.seconds
            board.last_planning_seconds = decision.seconds
        move = dict(strategy=name, guess=decision.guess, feedback=pattern,
            turn=len(board.moves) + 1, candidates=len(state.candidates), remaining=state.remaining,
            planning_seconds=decision.seconds, cumulative_seconds=board.planning_seconds,
            selected_value=-value if name == 'guesses' and value is not None else value,
            units=UNITS[name], fixed_opener=forced, solved=decision.guess == session['answer'],
            failed=state.remaining == 0 and decision.guess != session['answer'])
        board.state, board.solver = state, solver
        board.moves.append(move)
        board.solved, board.failed = move['solved'], move['failed']
        board.next_decision, board.next_solver = None, None
        board.forecast = (None if board.solved or board.failed else
                          dict(status='thinking', after_turn=len(board.moves)))
        return move

    def job(self, jid):
        with self.lock:
            self._clean()
            if jid not in self.jobs:
                raise ApiError(404, 'Job expired. Reset to start again.')
            return deepcopy(self.jobs[jid])

    def retry(self, jid):
        with self.lock:
            job = self.job(jid)
            self._session(job['session'])
            if job['status'] == 'failed':
                if sum(j['status'] in ('pending', 'running') for j in self.jobs.values()) >= self.capacity:
                    raise ApiError(503, 'Solver queue is busy. Retry shortly.')
                self.jobs[jid].update(status='pending', error=None)
                self.pool.submit(self._run, jid)
            return self.job(jid)

    def _run(self, jid):
        j = None
        try:
            with self.lock:
                j = self.jobs.get(jid)
                if j is None:
                    return
                if j['session'] not in self.sessions:
                    return
                j['status'] = 'running'
                s = self.sessions[j['session']]
                name = j['strategy']
                board = s['boards'][name]
                phase = j.get('phase', 'move')
                units = UNITS[name]
                if phase == 'move':
                    state = board.state
                    forced = not board.moves
                    cached = board.next_decision
                    solver = deepcopy(board.next_solver if cached is not None else board.solver)
            if phase == 'move':
                if forced:
                    decision = Decision(s['opener'], {}, 0.0)
                elif cached is not None:
                    decision = cached
                else:
                    decision, solver = self._choose(solver, state, s['legal'])
                with self.lock:
                    if j['session'] not in self.sessions:
                        return
                    move = self._apply_move(s, board, name, decision, solver, forced, counted=cached is not None)
                    # A failed forecast retry resumes here, never applies this move twice.
                    j.update(move=move, phase='forecast')
            with self.lock:
                if j['session'] not in self.sessions:
                    return
                if board.solved or board.failed:
                    j.update(status='complete', error=None)
                    return
                board.forecast = dict(status='thinking', after_turn=len(board.moves))
                solver = deepcopy(board.solver)
                state = board.state
            # One additional decision only, using the visible board's belief state.
            # No feedback is applied and no further forecast is scheduled.
            decision, solver = self._choose(solver, state, s['legal'])
            value = decision.values[decision.guess]
            with self.lock:
                if j['session'] not in self.sessions:
                    return
                # Cache only the selected action, not diagnostic trees/root scores.
                board.next_decision = Decision(decision.guess, {decision.guess: value}, decision.seconds)
                board.next_solver = solver
                board.planning_seconds += decision.seconds
                board.last_planning_seconds = decision.seconds
                board.forecast = dict(status='ready', after_turn=len(board.moves),
                    selected_value=-value if name == 'guesses' else value, units=units,
                    planning_seconds=decision.seconds)
                j.update(status='complete', error=None)
        except Exception:
            import logging
            logging.exception('Demo move failed')
            with self.lock:
                if j is None or j['session'] not in self.sessions:
                    return
                if j.get('phase') == 'forecast':
                    board.forecast = dict(status='failed', after_turn=len(board.moves))
                j.update(status='failed', error=('Next-move evaluation failed. Retry to update the estimate.'
                         if j.get('phase') == 'forecast' else 'Move computation failed. Retry this move or reset.'))
        finally:
            with self.lock:
                if j is not None and j['session'] not in self.sessions:
                    self.jobs.pop(jid, None)
