"""Small isolated dictionary only; no research experiments."""
import time
import unittest
from fastapi.testclient import TestClient

from server.app import create_app
from server.engine import Engine
from wordle_solver.core import State, feedback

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

    def test_queue_and_session_limits(self):
        self.engine.max_sessions = 1
        s = self.create()
        self.assertEqual(self.client.post('/api/sessions', json={}).status_code, 503)
        self.engine.capacity = 2
        self.assertEqual(self.client.post(f"/api/sessions/{s['id']}/rounds", json={'version': 0}).status_code, 503)
        self.assertEqual(self.engine.sessions[s['id']]['version'], 0)


if __name__ == '__main__':
    unittest.main()
