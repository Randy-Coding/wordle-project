"""Stateless Vercel gateway. All sessions and solver work stay on the homelab."""
import os
import re
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

# Service rewrites preserve the public prefix; do not strip /api.
ROUTES = (
    ('GET', r'/health'),
    ('GET', r'/api/config'),
    ('POST', r'/api/validate-setup'),
    ('POST', r'/api/sessions'),
    ('GET', r'/api/sessions/[A-Za-z0-9_-]{1,128}'),
    ('POST', r'/api/sessions/[A-Za-z0-9_-]{1,128}/(?:rounds|human-guesses)'),
    ('GET', r'/api/jobs/[A-Za-z0-9_-]{1,128}'),
    ('POST', r'/api/jobs/[A-Za-z0-9_-]{1,128}/retry'),
)


def create_app(transport=None):
    app = FastAPI(title='Wordle API gateway', docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route('/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS', 'HEAD'])
    async def proxy(request: Request, path: str):
        if not any(request.method == method and re.fullmatch(pattern, request.url.path)
                   for method, pattern in ROUTES):
            return JSONResponse(status_code=404, content={'detail': 'API route not found.'},
                                headers={'Cache-Control': 'no-store'})
        upstream = os.getenv('WORDLE_UPSTREAM_URL', '').rstrip('/')
        try:
            parsed = urlsplit(upstream)
            parsed.port  # Validate malformed/non-numeric ports before forwarding.
        except ValueError:
            parsed = urlsplit('')
        # An external origin is required in production; allow loopback HTTP only
        # for vercel dev. No client-controlled URL or redirect may select a host.
        local = parsed.hostname in ('127.0.0.1', 'localhost', '::1')
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ('', '/') or
                not (parsed.scheme == 'https' or (parsed.scheme == 'http' and local and os.getenv('VERCEL_ENV') != 'production'))):
            return JSONResponse(status_code=503, content={
                'detail': 'Gateway upstream is not configured. Set WORDLE_UPSTREAM_URL to the homelab HTTPS origin.'
            }, headers={'Cache-Control': 'no-store'})
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4096:
                return JSONResponse(status_code=413, content={'detail': 'Request body exceeds 4 KiB.'},
                                    headers={'Cache-Control': 'no-store'})
            body.extend(chunk)
        headers = {'Accept': 'application/json'}
        if body:
            headers['Content-Type'] = 'application/json'
        token = os.getenv('WORDLE_UPSTREAM_TOKEN')
        if token:
            headers['Authorization'] = f'Bearer {token}'
        url = httpx.URL(upstream + request.url.path).copy_with(query=request.scope['query_string'])
        try:
            # Do not retry mutations: a lost response is handled using the
            # application's existing round/human move version identifiers.
            async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(10, connect=5),
                                         follow_redirects=False, trust_env=False) as client:
                result = await client.request(request.method, url, content=bytes(body), headers=headers)
            if 300 <= result.status_code < 400:
                return JSONResponse(status_code=502, content={'detail': 'Homelab API returned an unexpected redirect.'},
                                    headers={'Cache-Control': 'no-store'})
            if 'application/json' not in result.headers.get('content-type', '').lower():
                return JSONResponse(status_code=502, content={
                    'detail': 'Homelab API returned a non-JSON response. Check proxy access and routing.'
                }, headers={'Cache-Control': 'no-store'})
            return Response(content=result.content, status_code=result.status_code,
                            headers={'Content-Type': 'application/json', 'Cache-Control': 'no-store'})
        except httpx.TimeoutException:
            return JSONResponse(status_code=504, content={'detail': 'Homelab API timed out. Retry the request.'},
                                headers={'Cache-Control': 'no-store'})
        except httpx.RequestError:
            return JSONResponse(status_code=502, content={'detail': 'Cannot reach the homelab API. Check its HTTPS endpoint.'},
                                headers={'Cache-Control': 'no-store'})

    return app


app = create_app()
