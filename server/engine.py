"""In-memory demo coordinator. No experiment runner or algorithm changes."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from secrets import choice, token_urlsafe
from threading import RLock
from time import monotonic

from wordle_solver.core import State, feedback
from wordle_solver.solvers import Decision, EntropySolver, ExpectimaxSolver, SearchConfig

STRATEGIES = {
    'entropy': 'Maximum information',
    'guesses': 'Fewest guesses on average',
    'win': 'Highest win probability',
}
PRESETS = {'demo-10': dict(depth=1, rollouts=10, action_limit=100, seed=0)}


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


class Engine:
    def __init__(self, legal, workers=1, queue=6, max_sessions=20, ttl=3600):
        if not 1 <= workers <= 4 or not 3 <= workers + queue <= 30 or not 1 <= max_sessions <= 100 or not 60 <= ttl <= 86400:
            raise ValueError('Use 1–4 workers, capacity 3–30, 1–100 sessions and TTL 60–86400 seconds.')
        self.legal = legal
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='demo')
        self.capacity = workers + queue
        self.max_sessions, self.ttl = max_sessions, ttl
        self.sessions, self.jobs = {}, {}
        self.lock = RLock()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _clean(self):
        now = monotonic()
        for sid, session in list(self.sessions.items()):
            active = any(self.jobs[j]['status'] in ('pending', 'running') for j in session['jobs'])
            if not active and now - session['touched'] > self.ttl:
                self._delete(sid)

    def _delete(self, sid):
        session = self.sessions.pop(sid)
        for jid in session['jobs']:
            self.jobs.pop(jid, None)

    def _session(self, sid):
        self._clean()
        if sid not in self.sessions:
            raise ApiError(404, 'Session expired or server restarted. Reset to start again.')
        session = self.sessions[sid]
        session['touched'] = monotonic()
        return session

    def create(self, answer=None, budget=6, preset='demo-10', opener='stare'):
        with self.lock:
            self._clean()
            if len(self.sessions) >= self.max_sessions:
                raise ApiError(503, 'Demo is busy. Try again after an existing session expires.')
            if preset not in PRESETS or budget not in (3, 4, 6):
                raise ApiError(422, 'Choose a supported preset and budget.')
            opener = opener.lower().strip()
            if opener not in self.legal:
                raise ApiError(422, 'Opener must be in the original five-letter answer dictionary.')
            answer = answer.lower().strip() if answer else choice(self.legal)
            if answer not in self.legal:
                raise ApiError(422, 'Answer must be in the original five-letter answer dictionary.')
            config = SearchConfig(**PRESETS[preset])
            sid = token_urlsafe(24)
            self.sessions[sid] = dict(answer=answer, budget=budget, preset=preset, opener=opener,
                version=0, rounds={}, jobs=[], human=Board(State(self.legal, budget), None), touched=monotonic(), boards={
                    name: Board(State(self.legal, budget), EntropySolver() if name == 'entropy'
                                else ExpectimaxSolver(name, config)) for name in STRATEGIES})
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
            if guess not in self.legal:
                raise ApiError(422, 'Use a word from the original 2,315-answer dictionary.')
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
                human=dict(moves=deepcopy(s['human'].moves), candidates=len(s['human'].state.candidates),
                           solved=s['human'].solved, failed=s['human'].failed),
                boards={name: dict(moves=deepcopy(b.moves), candidates=len(b.state.candidates),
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
            result = dict(jobs=ids, version=version + (1 if names else 0))
            s['rounds'][version] = result
            s['version'] = result['version']
            for jid in ids:
                self.pool.submit(self._run, jid)
            return deepcopy(result)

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
        with self.lock:
            j = self.jobs[jid]
            j['status'] = 'running'
            s = self.sessions[j['session']]
            board = s['boards'][j['strategy']]
            # Work on a copy so an exception cannot advance the persistent RNG.
            solver = deepcopy(board.solver)
            state = board.state
            forced = not board.moves
        try:
            decision = Decision(s['opener'], {}, 0.0) if forced else solver.choose(state, self.legal)
            pattern = feedback(decision.guess, s['answer'])
            next_state = state.observe(decision.guess, pattern)
            value = decision.values.get(decision.guess)
            name = j['strategy']
            move = dict(strategy=name, guess=decision.guess, feedback=pattern,
                turn=len(board.moves) + 1, candidates=len(next_state.candidates),
                remaining=next_state.remaining, planning_seconds=decision.seconds,
                cumulative_seconds=sum(m['planning_seconds'] for m in board.moves) + decision.seconds,
                selected_value=-value if name == 'guesses' and value is not None else value,
                units={'entropy': 'bits', 'guesses': 'estimated remaining guesses', 'win': 'estimated success probability'}[name],
                fixed_opener=forced, solved=decision.guess == s['answer'],
                failed=next_state.remaining == 0 and decision.guess != s['answer'])
            with self.lock:
                board.state, board.solver = next_state, solver
                board.moves.append(move)
                board.solved, board.failed = move['solved'], move['failed']
                j.update(status='complete', move=move)
        except Exception:
            import logging
            logging.exception('Demo move failed')
            with self.lock:
                j.update(status='failed', error='Move computation failed. Retry this move or reset.')
