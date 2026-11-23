import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from server.gateway.app import create_app


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            'WORDLE_UPSTREAM_URL': 'https://homelab.example',
            'WORDLE_UPSTREAM_TOKEN': 'test-private-token', 'VERCEL_ENV': 'production',
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_path_query_body_and_private_token_forwarding(self):
        calls = []

        def upstream(request):
            calls.append(request)
            self.assertEqual(request.headers['authorization'], 'Bearer test-private-token')
            self.assertNotIn('origin', request.headers)
            self.assertNotIn('cookie', request.headers)
            return httpx.Response(200, json={'id': 'session'})

        with TestClient(create_app(httpx.MockTransport(upstream))) as client:
            result = client.get('/api/sessions/abc?reveal=true', headers={
                'Authorization': 'Bearer browser-token', 'Origin': 'https://web.example', 'Cookie': 'private=browser'})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(str(calls[-1].url), 'https://homelab.example/api/sessions/abc?reveal=true')
            self.assertEqual(result.headers['cache-control'], 'no-store')
            self.assertNotIn('authorization', result.headers)
            body = {'version': 2}
            result = client.post('/api/sessions/abc/rounds', json=body)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(calls[-1].content, b'{"version":2}')
            self.assertEqual(len(calls), 2)

    def test_upstream_errors_preserve_status_and_mutations_not_retried(self):
        calls = []

        def upstream(request):
            calls.append(request)
            return httpx.Response(503, json={'detail': 'Queue busy'})

        with TestClient(create_app(httpx.MockTransport(upstream))) as client:
            result = client.post('/api/sessions', json={})
            self.assertEqual(result.status_code, 503)
            self.assertEqual(result.json()['detail'], 'Queue busy')
            self.assertEqual(len(calls), 1)

    def test_no_proxy_for_unknown_routes_or_oversized_body(self):
        def upstream(request):
            self.fail('Rejected request reached upstream')

        with TestClient(create_app(httpx.MockTransport(upstream))) as client:
            self.assertEqual(client.get('/docs').status_code, 404)
            self.assertEqual(client.get('/api/unknown').status_code, 404)
            self.assertEqual(client.post('/api/sessions', content=b'x' * 4097).status_code, 413)

    def test_missing_or_insecure_production_upstream_is_rejected(self):
        with TestClient(create_app()) as client:
            for url in ('', 'http://homelab.example', 'http://127.0.0.1:18000', 'https://host.example/api', 'https://[broken', 'https://host.example:bad'):
                with patch.dict(os.environ, {'WORDLE_UPSTREAM_URL': url}):
                    self.assertEqual(client.get('/health').status_code, 503)

    def test_local_development_tunnel_is_allowed(self):
        with patch.dict(os.environ, {'WORDLE_UPSTREAM_URL': 'http://127.0.0.1:18000', 'VERCEL_ENV': 'development'}):
            with TestClient(create_app(httpx.MockTransport(lambda request: httpx.Response(200, json={'status': 'ready'})))) as client:
                self.assertEqual(client.get('/health').json(), {'status': 'ready'})

    def test_timeout_redirect_and_proxy_login_page_handling(self):
        def timeout(request):
            raise httpx.ReadTimeout('timeout', request=request)

        transports = [
            (timeout, 504),
            (lambda r: httpx.Response(302, headers={'location': 'https://login.example'}), 502),
            (lambda r: httpx.Response(200, text='<html>Login</html>', headers={'content-type': 'text/html'}), 502),
        ]
        for handler, expected in transports:
            with TestClient(create_app(httpx.MockTransport(handler))) as client:
                self.assertEqual(client.get('/health').status_code, expected)


if __name__ == '__main__':
    unittest.main()
