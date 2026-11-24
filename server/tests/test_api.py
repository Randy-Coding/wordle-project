"""Small isolated dictionary only; no research experiments."""
import time
import unittest
from threading import Event
from fastapi.testclient import TestClient

from server.app import create_app
from server.engine import Engine
from wordle_solver.core import State, feedback
from wordle_solver.solvers import ExpectimaxSolver, SearchConfig

WORDS = tuple(sorted(('stare', 'eerie', 'serve', 'cigar', 'rebut', 'sissy', 'awake')))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(WORDS, workers=1, queue=6)
        self.client = TestClient(create_app(self.engine))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def wait(self, ids):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            jobs = [self.client.get('/api/jobs/' + jid).json() for jid in ids]
            if all(j['status'] in ('complete', 'failed') for j in jobs):
                self.assertTrue(all(j['status'] == 'complete' for j in jobs), jobs)
                return jobs
            time.sleep(.01)
        self.fail('Tiny test jobs did not finish')

    def create(self, **kwargs):
        r = self.client.post('/api/sessions', json={'answer': 'eerie', **kwargs})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_information_board_uses_shared_planner(self):
        session = self.create()
        solver = self.engine.sessions[session['id']]['boards']['entropy'].solver
        self.assertIsInstance(solver, ExpectimaxSolver)
        self.assertEqual(solver.objective, 'information')

    def test_delete_releases_capacity_and_is_idempotent(self):
        self.engine.max_sessions = 1
        session = self.create()
        url = f"/api/sessions/{session['id']}"
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertEqual(self.client.delete(url).status_code, 200)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertNotIn(session['id'], self.engine.sessions)
        self.create()

    def test_deleted_pending_job_is_discarded(self):
        session = self.create()
        sid = session['id']
        jid = 'pending-deletion-test'
        self.engine.jobs[jid] = dict(id=jid, session=sid, strategy='win', status='pending')
        self.engine.sessions[sid]['jobs'].append(jid)
        self.engine.delete(sid)
        self.assertIn(jid, self.engine.jobs)
        self.engine._run(jid)
        self.assertNotIn(jid, self.engine.jobs)

    def test_replay_opener_filtering_and_budget(self):
        s = self.create(budget=3)
        self.assertNotIn('answer', s)
        url = f"/api/sessions/{s['id']}"
        request = {'version': 0}
        first = self.client.post(url + '/rounds', json=request).json()
        self.assertEqual(first, self.client.post(url + '/rounds', json=request).json())
        jobs = self.wait(first['jobs'])
        expected = State(WORDS, 3).observe('stare', feedback('stare', 'eerie'))
        for j in jobs:
            m = j['move']
            self.assertEqual(m['guess'], 'stare')
            self.assertTrue(m['fixed_opener'])
            self.assertIsNone(m['selected_value'])
            self.assertEqual(m['planning_seconds'], 0)
            self.assertEqual(m['candidates'], len(expected.candidates))
            self.assertEqual(m['feedback'], list(feedback('stare', 'eerie')))
            self.assertEqual(m['remaining'], 2)
        for version in (1, 2):
            result = self.client.post(url + '/rounds', json={'version': version})
            self.assertEqual(result.status_code, 200, result.text)
            self.wait(result.json()['jobs'])
        end = self.client.get(url).json()
        self.assertTrue(all(b['solved'] or b['failed'] for b in end['boards'].values()))
        lengths = [len(b['moves']) for b in end['boards'].values()]
        self.assertEqual(self.client.post(url + '/rounds', json={'version': end['version']}).json()['jobs'], [])
        self.assertEqual(lengths, [len(b['moves']) for b in self.client.get(url).json()['boards'].values()])
        self.assertEqual(self.client.get(url + '?reveal=true').json()['answer'], 'eerie')

    def test_opener_can_solve_and_session_isolation(self):
        s = self.create(answer='stare')
        ids = self.client.post(f"/api/sessions/{s['id']}/rounds", json={'version': 0}).json()['jobs']
        self.assertTrue(all(j['move']['solved'] for j in self.wait(ids)))
        other = self.create()
        self.assertTrue(all(not b['moves'] for b in other['boards'].values()))

    def test_validation_expiry_and_cors(self):
        self.assertEqual(self.client.post('/api/sessions', content='x' * 4097,
                         headers={'Content-Type': 'application/json'}).status_code, 413)
        self.assertEqual(self.client.post('/api/sessions', json={'answer': 'xxxxx'}).status_code, 422)
        self.assertEqual(self.client.post('/api/sessions', json={'budget': 100}).status_code, 422)
        self.assertEqual(self.client.post('/api/sessions', json={'depth': 100}).status_code, 422)
        self.assertEqual(self.client.get('/api/sessions/missing').status_code, 404)
        s = self.create()
        self.engine.sessions[s['id']]['touched'] -= self.engine.ttl + 1
        self.assertEqual(self.client.get(f"/api/sessions/{s['id']}").status_code, 404)
        allowed = self.client.get('/health', headers={'Origin': 'http://localhost:5173'})
        self.assertEqual(allowed.headers['access-control-allow-origin'], 'http://localhost:5173')
        denied = self.client.get('/health', headers={'Origin': 'https://untrusted.example'})
        self.assertNotIn('access-control-allow-origin', denied.headers)

    def test_failure_retry_does_not_consume_turn(self):
        s = self.create()
        board = self.engine.sessions[s['id']]['boards']['entropy']
        url = f"/api/sessions/{s['id']}"
        self.wait(self.client.post(url + '/rounds', json={'version': 0}).json()['jobs'])
        original = board.solver

        class Broken:
            def choose(self, state, legal):
                raise RuntimeError('test failure')

        board.solver = Broken()
        board.next_decision, board.next_solver = None, None
        ids = self.client.post(url + '/rounds', json={'version': 1}).json()['jobs']
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            jobs = [self.client.get('/api/jobs/' + jid).json() for jid in ids]
            if all(j['status'] in ('complete', 'failed') for j in jobs):
                break
            time.sleep(.01)
        failed = next(j for j in jobs if j['strategy'] == 'entropy')
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(len(board.moves), 1)
        self.assertEqual(self.client.post(url + '/rounds', json={'version': 2}).status_code, 409)
        board.solver = original
        self.client.post(f"/api/jobs/{failed['id']}/retry")
        self.wait([failed['id']])
        self.assertEqual(len(board.moves), 2)

    def test_forecast_matches_visible_board_and_cached_move_is_reused(self):
        s = self.create()
        url = f"/api/sessions/{s['id']}"
        board = self.engine.sessions[s['id']]['boards']['guesses']
        calls = []

        class Counting:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def choose(self, state, legal):
                calls.append(state)
                return self.wrapped.choose(state, legal)

        board.solver = Counting(board.solver)
        self.wait(self.client.post(url + '/rounds', json={'version': 0}).json()['jobs'])
        snapshot = self.client.get(url).json()
        current = snapshot['boards']['guesses']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], board.state)
        self.assertEqual(current['forecast']['after_turn'], 1)
        self.assertEqual(current['forecast']['status'], 'ready')
        self.assertEqual(current['forecast']['selected_value'], -board.next_decision.values[board.next_decision.guess])
        self.assertEqual(current['planning_seconds'], board.next_decision.seconds)
        self.assertEqual(current['moves'][0]['planning_seconds'], 0)
        self.assertNotIn('guess', current['forecast'])
        for name, visible in snapshot['boards'].items():
            if visible['candidates'] == 1:
                self.assertEqual(visible['forecast']['selected_value'], 0 if name == 'entropy' else 1)
        cached_guess, cached_seconds = board.next_decision.guess, board.next_decision.seconds
        self.wait(self.client.post(url + '/rounds', json={'version': 1}).json()['jobs'])
        # The second move is played directly from cache; another call is made
        # only if a third move needs planning from the new visible state.
        self.assertEqual(board.moves[1]['guess'], cached_guess)
        self.assertEqual(board.moves[1]['planning_seconds'], cached_seconds)
        self.assertEqual(len(calls), 1 if board.solved or board.failed else 2)
        if len(board.state.candidates) == 1 and not board.solved:
            self.assertEqual(board.forecast['selected_value'], 1)

    def test_round_publishes_guesses_before_forecasts_finish(self):
        s = self.create()
        gate = Event()

        class Waiting:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def choose(self, state, legal):
                if not gate.wait(5):
                    raise RuntimeError('Test did not release forecast worker')
                return self.wrapped.choose(state, legal)

        for board in self.engine.sessions[s['id']]['boards'].values():
            board.solver = Waiting(board.solver)
        url = f"/api/sessions/{s['id']}"
        try:
            response = self.client.post(url + '/rounds', json={'version': 0})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            for board in result['session']['boards'].values():
                self.assertEqual(len(board['moves']), 1)
                self.assertEqual(board['moves'][0]['guess'], 'stare')
                self.assertEqual(board['forecast']['status'], 'thinking')
            visible = self.client.get(url).json()
            self.assertTrue(all(len(b['moves']) == 1 for b in visible['boards'].values()))
            self.assertEqual(result, self.client.post(url + '/rounds', json={'version': 0}).json())
        finally:
            gate.set()
        self.wait(result['jobs'])

    def test_failed_forecast_retry_does_not_replay_committed_move(self):
        s = self.create()
        url = f"/api/sessions/{s['id']}"
        board = self.engine.sessions[s['id']]['boards']['entropy']
        original = board.solver

        class Broken:
            def choose(self, state, legal):
                raise RuntimeError('forecast failure')

        board.solver = Broken()
        ids = self.client.post(url + '/rounds', json={'version': 0}).json()['jobs']
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            jobs = [self.client.get('/api/jobs/' + jid).json() for jid in ids]
            if all(j['status'] in ('complete', 'failed') for j in jobs):
                break
            time.sleep(.01)
        failed = next(j for j in jobs if j['strategy'] == 'entropy')
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['phase'], 'forecast')
        self.assertEqual(len(board.moves), 1)
        self.assertEqual(board.forecast['status'], 'failed')
        board.solver = original
        self.client.post(f"/api/jobs/{failed['id']}/retry")
        self.wait([failed['id']])
        self.assertEqual(len(board.moves), 1)
        self.assertEqual(board.forecast['status'], 'ready')

    def test_terminal_boards_have_no_next_move_forecast(self):
        s = self.create(answer='stare')
        ids = self.client.post(f"/api/sessions/{s['id']}/rounds", json={'version': 0}).json()['jobs']
        self.wait(ids)
        snapshot = self.client.get(f"/api/sessions/{s['id']}").json()
        for board in snapshot['boards'].values():
            self.assertIsNone(board['forecast'])
            self.assertEqual(board['planning_seconds'], 0)

    def test_preplanning_preserves_original_solver_random_streams(self):
        # Several words share STARE feedback, exercising actual sampled search
        # and RNG advancement rather than only the singleton shortcut.
        legal = tuple(sorted(set(WORDS) | {'hyper', 'mover', 'offer', 'buyer', 'ruler',
                       'miner', 'cider', 'rider', 'drier', 'plier', 'flier', 'crier', 'pried'}))
        self.engine.legal = legal
        expected = {}
        for name in ('entropy', 'guesses', 'win'):
            solver = ExpectimaxSolver('information' if name == 'entropy' else name, SearchConfig())
            state = State(legal, 4)
            sequence = []
            while state.remaining:
                guess = 'stare' if not sequence else solver.choose(state, legal).guess
                sequence.append(guess)
                state = state.observe(guess, feedback(guess, 'hyper'))
                if guess == 'hyper':
                    break
            expected[name] = sequence
        s = self.create(answer='hyper', budget=4)
        url = f"/api/sessions/{s['id']}"
        for version in range(4):
            result = self.client.post(url + '/rounds', json={'version': version})
            self.assertEqual(result.status_code, 200, result.text)
            self.wait(result.json()['jobs'])
            current = self.client.get(url).json()
            if all(b['solved'] or b['failed'] for b in current['boards'].values()):
                break
        for name, sequence in expected.items():
            self.assertEqual([m['guess'] for m in current['boards'][name]['moves']], sequence)

    def test_queue_and_session_limits(self):
        self.engine.max_sessions = 1
        s = self.create()
        self.assertEqual(self.client.post('/api/sessions', json={}).status_code, 503)
        self.engine.capacity = 2
        self.assertEqual(self.client.post(f"/api/sessions/{s['id']}/rounds", json={'version': 0}).status_code, 503)
        self.assertEqual(self.engine.sessions[s['id']]['version'], 0)

    def test_human_guesses_are_independent_and_retry_safe(self):
        s = self.create(budget=3)
        url = f"/api/sessions/{s['id']}/human-guesses"
        self.assertEqual(s['human']['moves'][0]['guess'], 'stare')
        self.assertEqual(s['human']['moves'][0]['remaining'], 2)
        self.assertTrue(s['human']['moves'][0]['fixed_opener'])
        invalid = self.client.post(url, json={'guess': 'xxxxx', 'version': 1})
        self.assertEqual(invalid.status_code, 422)
        body = {'guess': 'serve', 'version': 1}
        first = self.client.post(url, json=body)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), self.client.post(url, json=body).json())
        self.assertEqual(first.json()['version'], 0)
        self.assertTrue(all(not b['moves'] for b in first.json()['boards'].values()))
        self.assertEqual(first.json()['human']['moves'][-1]['feedback'], list(feedback('serve', 'eerie')))
        self.assertEqual(self.client.post(url, json={'guess': 'cigar', 'version': 1}).status_code, 409)
        win = self.client.post(url, json={'guess': 'EERIE', 'version': 2})
        self.assertEqual(win.status_code, 200, win.text)
        self.assertTrue(win.json()['human']['solved'])
        self.assertEqual(len(win.json()['human']['moves']), 3)
        self.assertEqual(self.client.post(url, json={'guess': 'eerie', 'version': 2}).status_code, 200)
        self.assertEqual(self.client.post(url, json={'guess': 'cigar', 'version': 3}).status_code, 409)

    def test_human_budget_loss_and_session_isolation(self):
        s = self.create(budget=3)
        url = f"/api/sessions/{s['id']}/human-guesses"
        self.client.post(url, json={'guess': 'cigar', 'version': 1})
        result = self.client.post(url, json={'guess': 'rebut', 'version': 2}).json()
        self.assertTrue(result['human']['failed'])
        self.assertFalse(result['human']['solved'])
        self.assertEqual(self.client.post(url, json={'guess': 'eerie', 'version': 3}).status_code, 409)
        other = self.create(answer='stare')
        self.assertEqual(len(other['human']['moves']), 1)
        self.assertTrue(other['human']['solved'])

    def test_custom_opener_is_shared_and_validated(self):
        self.assertEqual(self.client.post('/api/sessions', json={'opener': 'xxxxx'}).status_code, 422)
        self.assertEqual(self.client.post('/api/sessions', json={'opener': 'a'}).status_code, 422)
        s = self.create(opener='SERVE')
        self.assertEqual(s['opener'], 'serve')
        self.assertEqual(s['human']['moves'][0]['guess'], 'serve')
        result = self.client.post(f"/api/sessions/{s['id']}/rounds", json={'version': 0})
        for job in self.wait(result.json()['jobs']):
            self.assertEqual(job['move']['guess'], 'serve')
            self.assertTrue(job['move']['fixed_opener'])
            self.assertEqual(job['move']['remaining'], 5)
            self.assertEqual(job['move']['planning_seconds'], 0)
            self.assertIsNone(job['move']['selected_value'])
        solved = self.create(opener='EERIE')
        self.assertTrue(solved['human']['solved'])

    def test_setup_validation_does_not_create_sessions_or_jobs(self):
        for body, expected in [
            ({'opener': 'STARE'}, {'opener_valid': True, 'answer_valid': True}),
            ({'opener': 'xxxxx', 'answer': 'eerie'}, {'opener_valid': False, 'answer_valid': True}),
            ({'opener': 'serve', 'answer': 'xxxxx'}, {'opener_valid': True, 'answer_valid': False}),
        ]:
            result = self.client.post('/api/validate-setup', json=body)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json(), expected)
        self.assertEqual(self.client.post('/api/validate-setup', json={'opener': 'ab'}).status_code, 422)
        self.assertFalse(self.engine.sessions)
        self.assertFalse(self.engine.jobs)


if __name__ == '__main__':
    unittest.main()
