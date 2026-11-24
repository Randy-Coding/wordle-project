import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from server.engine import ApiError, Engine, PRESETS, STRATEGIES
from wordle_solver.core import load_dictionary

ROOT = Path(__file__).resolve().parents[1]


class BodyLimit:
    """Bound JSON bodies even when a client streams without Content-Length."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] != 'POST':
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            body.extend(message.get('body', b''))
            if len(body) > 4096:
                return await JSONResponse(status_code=413, content={'detail': 'Request body exceeds 4 KiB.'})(scope, receive, send)
            if not message.get('more_body', False):
                break
        delivered = False

        async def limited_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
            return await receive()

        await self.app(scope, limited_receive, send)


def create_app(engine=None):
    @asynccontextmanager
    async def lifespan(app):
        if engine is None:
            original = load_dictionary(Path(os.getenv('WORDLE_DICTIONARY', str(ROOT / 'wordle_resources/wordle_repo/math/data/shared/words/mystery.txt'))), 5, None, 0)
            expanded = load_dictionary(Path(os.getenv('WORDLE_EXPANDED_DICTIONARY', str(ROOT / 'wordle_resources/wordle_repo/math/data/shared/words/guess.txt'))), 5, None, 0)
            if len(original) != 2315 or 'stare' not in original:
                raise RuntimeError('Demo requires the original 2,315 answers including STARE.')
            if len(expanded) != 12972 or not set(original) <= set(expanded):
                raise RuntimeError('Expanded demo requires 12,972 words including all original answers.')
            app.state.engine = Engine({'original': original, 'expanded': expanded}, workers=int(os.getenv('WORDLE_WORKERS', '3')),
                queue=int(os.getenv('WORDLE_QUEUE', '6')), max_sessions=int(os.getenv('WORDLE_MAX_SESSIONS', '20')),
                ttl=int(os.getenv('WORDLE_TTL_SECONDS', '3600')), processes=True)
        else:
            app.state.engine = engine
        try:
            yield
        finally:
            app.state.engine.close()

    app = FastAPI(title='Wordle comparison API', lifespan=lifespan)
    app.add_middleware(BodyLimit)
    origins = [x.strip() for x in os.getenv('WORDLE_CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',') if x.strip()]
    if '*' in origins:
        raise RuntimeError('Configure exact CORS origins; wildcard is not supported.')
    app.add_middleware(CORSMiddleware, allow_origins=origins,
                       allow_methods=['GET', 'POST', 'DELETE'], allow_headers=['Content-Type'])

    @app.exception_handler(ApiError)
    async def api_error(request, error):
        return JSONResponse(status_code=error.status, content={'detail': error.message})

    @app.get('/health')
    def health():
        return {'status': 'ready'}

    @app.get('/api/config')
    def config(request: Request):
        dictionaries={key: dict(label=('Original Wordle' if key == 'original' else 'Expanded dictionary'),
                                size=len(words))
                      for key,words in request.app.state.engine.dictionaries.items()}
        return dict(dictionary='Original Wordle · 2,315 answers', dictionaries=dictionaries,
                    word_length=5, opener='stare',
                    current_board_estimates=True,
                    budgets=[3, 4, 6], presets=PRESETS, strategies=STRATEGIES,
                    preset_note='Provisional demo settings; confirm before the final presentation.',
                    session_ttl_seconds=request.app.state.engine.ttl)

    @app.post('/api/sessions')
    def create(body: SessionInput, request: Request):
        return request.app.state.engine.create(body.answer, body.budget, body.preset, body.opener, body.dictionary)

    @app.post('/api/validate-setup')
    def validate_setup(body: SetupInput, request: Request):
        legal = request.app.state.engine.dictionaries.get(body.dictionary)
        if legal is None:
            raise ApiError(422, 'Choose a supported dictionary.')
        return dict(opener_valid=body.opener.lower() in legal,
                    answer_valid=body.answer is None or body.answer.lower() in legal)

    @app.get('/api/sessions/{sid}')
    def snapshot(sid: str, request: Request, reveal: bool = False):
        return request.app.state.engine.snapshot(sid, reveal)

    @app.delete('/api/sessions/{sid}')
    def delete_session(sid: str, request: Request):
        return request.app.state.engine.delete(sid)

    @app.post('/api/sessions/{sid}/rounds')
    def rounds(sid: str, body: RoundInput, request: Request):
        return request.app.state.engine.rounds(sid, body.version)

    @app.get('/api/jobs/{jid}')
    def job(jid: str, request: Request):
        return request.app.state.engine.job(jid)

    @app.post('/api/sessions/{sid}/human-guesses')
    def human_guess(sid: str, body: HumanGuessInput, request: Request):
        return request.app.state.engine.human_guess(sid, body.guess, body.version)

    @app.post('/api/jobs/{jid}/retry')
    def retry(jid: str, request: Request):
        return request.app.state.engine.retry(jid)

    return app


class SessionInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer: str | None = Field(default=None, min_length=5, max_length=5, pattern=r'^[a-zA-Z]{5}$')
    budget: int = Field(default=6, strict=True)
    preset: str = Field(default='demo-100', max_length=32)
    opener: str = Field(default='stare', min_length=5, max_length=5, pattern=r'^[a-zA-Z]{5}$')
    dictionary: str = Field(default='original', max_length=32)


class SetupInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    opener: str = Field(min_length=5, max_length=5, pattern=r'^[a-zA-Z]{5}$')
    answer: str | None = Field(default=None, min_length=5, max_length=5, pattern=r'^[a-zA-Z]{5}$')
    dictionary: str = Field(default='original', max_length=32)


class RoundInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: int = Field(ge=0, le=6, strict=True)


class HumanGuessInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    guess: str = Field(min_length=5, max_length=5, pattern=r'^[a-zA-Z]{5}$')
    version: int = Field(ge=1, le=6, strict=True)


app = create_app()
