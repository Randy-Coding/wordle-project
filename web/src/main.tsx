import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

type Name = 'entropy' | 'guesses' | 'win';
type Move = { guess: string; feedback: number[]; turn: number; candidates: number; remaining: number; planning_seconds: number; cumulative_seconds: number; selected_value: number | null; units: string; fixed_opener: boolean; solved: boolean; failed: boolean };
type Forecast = { status: 'thinking' | 'ready' | 'failed'; after_turn: number; selected_value?: number; units?: string; planning_seconds?: number };
type Board = { moves: Move[]; candidates: number; solved: boolean; failed: boolean; forecast?: Forecast | null; planning_seconds?: number; last_planning_seconds?: number };
type Session = { id: string; version: number; budget: number; preset: string; opener?: string; dictionary?: string; dictionary_size?: number; boards: Record<Name, Board>; human?: Board; jobs: string[]; answer?: string };
type Job = { id: string; strategy: Name; status: 'pending' | 'running' | 'complete' | 'failed'; error: string | null };
type Config = { dictionary: string; dictionaries?: Record<string, {label: string; size: number}>; opener: string; budgets: number[]; presets: Record<string, {depth: number; rollouts: number; action_limit: number; seed: number}>; preset_note: string };
const names: Name[] = ['entropy', 'guesses', 'win'];
const boardNames = [...names, 'human'] as const;
const titles = { entropy: 'Maximum information', guesses: 'Fewest guesses on average', win: 'Highest win probability', human: 'Your guesses' };
const descriptions = { entropy: 'Plan for the most information gained within the remaining budget.', guesses: 'Estimate the shortest path to the answer, including beyond the cutoff.', win: 'Estimate the best chance of finishing within the remaining budget.', human: 'Same word, same budget, same opener. Choose your next guess.' };
// Services deployments use the current origin and route /api at Vercel.
// Explicit overrides remain available for the separate local/homelab setup.
const apiBase = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');
class HttpError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}
async function api<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBase}${path}`, { method: body === undefined ? 'GET' : 'POST', headers: body === undefined ? {} : {'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(15000) });
  } catch { throw new Error('Cannot reach the solver API. Check its connection, HTTPS address, and allowed origin, then retry.'); }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new HttpError(typeof data.detail === 'string' ? data.detail : `Request rejected (${response.status}). Check the answer and settings.`, response.status);
  }
  return response.json();
}

async function deleteSession(id: string): Promise<void> {
  const response = await fetch(`${apiBase}/api/sessions/${encodeURIComponent(id)}`, {
    method: 'DELETE', signal: AbortSignal.timeout(15000),
  });
  if (!response.ok && response.status !== 404) throw new Error('Could not release the old session. Retry before starting another comparison.');
}

function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [answer, setAnswer] = useState('');
  const [opener, setOpener] = useState('stare');
  const [validation, setValidation] = useState<{key: string; opener_valid: boolean; answer_valid: boolean} | null>(null);
  const [validationError, setValidationError] = useState('');
  const [validationRetry, setValidationRetry] = useState(0);
  const [revealed, setRevealed] = useState(false);
  const [secret, setSecret] = useState('');
  const [budget, setBudget] = useState(6);
  const [dictionary, setDictionary] = useState('original');
  const [playing, setPlaying] = useState(false);
  const [delay, setDelay] = useState(1500);
  const [busy, setBusy] = useState(false);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState('');
  const [waiting, setWaiting] = useState(0);
  const [pollNonce, setPollNonce] = useState(0);
  const [humanGuess, setHumanGuess] = useState('');
  const [showHuman, setShowHuman] = useState(true);
  const [paintedTurns, setPaintedTurns] = useState<Record<string, string>>({});
  const [humanBusy, setHumanBusy] = useState(false);
  const [humanError, setHumanError] = useState('');
  const humanSubmitting = useRef(false);
  const humanAttempt = useRef<{guess: string; version: number} | null>(null);
  const epoch = useRef(0);
  const submitting = useRef(false);
  const pendingRound = useRef<number | null>(null);
  const failedCreate = useRef(false);
  const sessionRef = useRef<Session | null>(null);
  const abandonedSessions = useRef(new Set<string>());
  async function releaseAbandonedSessions() {
    for (const id of [...abandonedSessions.current]) {
      await deleteSession(id);
      abandonedSessions.current.delete(id);
    }
  }
  const working = jobs.some(j => j.status === 'pending' || j.status === 'running');
  const failed = jobs.some(j => j.status === 'failed');
  const done = !!session && names.every(n => session.boards[n].solved || session.boards[n].failed);
  const setupKey = `${dictionary}:${opener.toLowerCase()}:${answer.toLowerCase()}`;
  const checkedSetup = validation?.key === setupKey ? validation : null;
  const setupValid = !!checkedSetup?.opener_valid && !!checkedSetup.answer_valid;
  const visibleTurnsKey = session ? `${session.id}:${names.map(name => session.boards[name].moves.length).join(',')}` : '';

  useEffect(() => {
    if (!session) return;
    const keys = Object.fromEntries(names.map(name => [name, `${session.id}:${session.boards[name].moves.length}`]));
    let secondFrame = 0;
    // Paint the new letters/feedback first, even if a fast evaluation arrived
    // in the same snapshot. Publish its score after the board has had a paint.
    const firstFrame = requestAnimationFrame(() => {
      secondFrame = requestAnimationFrame(() => setPaintedTurns(keys));
    });
    return () => { cancelAnimationFrame(firstFrame); cancelAnimationFrame(secondFrame); };
  }, [visibleTurnsKey]);

  useEffect(() => {
    setValidationError('');
    if (session || opener.length !== 5 || (answer.length !== 0 && answer.length !== 5)) return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const result = await api<{opener_valid: boolean; answer_valid: boolean}>('/api/validate-setup',
          {opener, answer: answer || null, dictionary});
        if (!cancelled) setValidation({...result, key: setupKey});
      } catch (e) { if (!cancelled) setValidationError((e as Error).message); }
    }, 200);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [opener, answer, dictionary, session?.id, setupKey, validationRetry]);

  function accept(s: Session | null) {
    const previous = sessionRef.current;
    // Poll responses issued before a human guess must not rewind that board.
    if (s && previous?.id === s.id && previous.human &&
        previous.human.moves.length > (s.human?.moves.length ?? 0)) {
      s = {...s, human: previous.human};
    }
    sessionRef.current = s; setSession(s);
  }
  async function loadConfig() {
    try { setConfig(await api<Config>('/api/config')); setError(''); }
    catch (e) { setError((e as Error).message); }
  }
  useEffect(() => {
    void loadConfig();
    const saved = sessionStorage.getItem('wordle-session');
    if (saved) {
      const current = epoch.current;
      setBusy(true);
      api<Session>(`/api/sessions/${saved}`).then(s => {
        if (current === epoch.current) accept(s);
      }).catch(e => { if (current === epoch.current) setError(e.message); })
        .finally(() => { if (current === epoch.current) setBusy(false); });
    }
  }, []);

  // Poll from the server's authoritative snapshot. A reset invalidates every old callback.
  useEffect(() => {
    if (!session?.jobs.length || error) return;
    let cancelled = false;
    const current = epoch.current;
    const sid = session.id;
    const ids = session.jobs;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const results = await Promise.all(ids.map(id => api<Job>(`/api/jobs/${id}`)));
        const snapshot = await api<Session>(`/api/sessions/${sid}`);
        if (cancelled || current !== epoch.current) return;
        // A job can finish between its status request and the newer snapshot.
        // Retain only jobs that snapshot still considers unfinished.
        setJobs(results.filter(j => snapshot.jobs.includes(j.id)));
        accept(snapshot);
        if (results.some(j => j.status === 'failed')) setPlaying(false);
        if (snapshot.jobs.length && results.some(j => ['pending', 'running'].includes(j.status))) timer = setTimeout(poll, 800);
      } catch (e) {
        if (!cancelled && current === epoch.current) { setError((e as Error).message); setPlaying(false); }
      }
    }
    void poll();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [session?.id, session?.jobs.join(','), error, pollNonce]);

  useEffect(() => {
    if (!working) { setWaiting(0); return; }
    const started = Date.now();
    const timer = setInterval(() => setWaiting((Date.now() - started) / 1000), 200);
    return () => clearInterval(timer);
  }, [working]);

  async function next() {
    const s = sessionRef.current;
    if (!s || submitting.current || working || failed) return;
    submitting.current = true;
    setBusy(true); setError('');
    const current = epoch.current;
    const version = pendingRound.current ?? s.version;
    pendingRound.current = version;
    try {
      const round = await api<{jobs: string[]; session?: Session}>(`/api/sessions/${s.id}/rounds`, { version });
      if (current !== epoch.current) return;
      if (round.session) {
        accept(round.session);
        setJobs(round.jobs.map(id => ({id, strategy: 'entropy', status: 'pending', error: null})));
      }
      const snapshot = await api<Session>(`/api/sessions/${s.id}`);
      if (current !== epoch.current) return;
      pendingRound.current = null;
      setJobs(snapshot.jobs.map(id => ({id, strategy: 'entropy', status: 'pending', error: null})));
      accept(snapshot);
    } catch (e) { if (current === epoch.current) { setError((e as Error).message); setPlaying(false); } }
    finally { if (current === epoch.current) { submitting.current = false; setBusy(false); } }
  }

  useEffect(() => {
    if (!playing || busy || working || failed || done || error || !session) return;
    const timer = setTimeout(() => void next(), delay);
    return () => clearTimeout(timer);
  }, [playing, busy, working, failed, done, error, session, delay]);

  function reset() {
    const previousId = sessionRef.current?.id ?? sessionStorage.getItem('wordle-session');
    if (previousId) abandonedSessions.current.add(previousId);
    epoch.current++; submitting.current = false; pendingRound.current = null;
    failedCreate.current = false;
    humanSubmitting.current = false;
    humanAttempt.current = null;
    setHumanGuess(''); setHumanBusy(false); setHumanError('');
    setPlaying(false); setBusy(false); setJobs([]); setError('');
    setRevealed(false); setSecret(''); accept(null);
    sessionStorage.removeItem('wordle-session');
    const resetEpoch = epoch.current;
    void releaseAbandonedSessions().catch(() => {
      if (resetEpoch === epoch.current) setError('Could not release the previous session. Start comparison will retry cleanup.');
    });
  }

  async function start() {
    if (submitting.current || !setupValid) return;
    submitting.current = true; setBusy(true); setError('');
    const current = epoch.current;
    try {
      // Do not create another stored session until known abandoned ones are released.
      await releaseAbandonedSessions();
      if (current !== epoch.current) return;
      const s = await api<Session>('/api/sessions', {answer: answer.trim() || null, budget, preset: 'demo-100', opener, dictionary});
      if (current !== epoch.current) {
        abandonedSessions.current.add(s.id);
        await releaseAbandonedSessions();
        return;
      }
      accept(s); sessionStorage.setItem('wordle-session', s.id);
      failedCreate.current = false;
      // Start always presents the shared, non-search opening round.
      submitting.current = false;
      await next();
    } catch (e) { if (current === epoch.current) { failedCreate.current = true; setError((e as Error).message); } }
    finally { if (current === epoch.current) { submitting.current = false; setBusy(false); } }
  }

  async function retry() {
    setError('');
    if (!config) { await loadConfig(); return; }
    if (!sessionRef.current) {
      if (failedCreate.current) await start();
      else {
        const saved = sessionStorage.getItem('wordle-session');
        if (saved) {
          const current = epoch.current;
          try { const s = await api<Session>(`/api/sessions/${saved}`); if (current === epoch.current) accept(s); }
          catch (e) { if (current === epoch.current) setError((e as Error).message); }
        }
      }
      return;
    }
    if (pendingRound.current !== null) { await next(); return; }
    const current = epoch.current;
    try {
      await Promise.all(jobs.filter(j => j.status === 'failed').map(j => api(`/api/jobs/${j.id}/retry`, {})));
      const s = await api<Session>(`/api/sessions/${sessionRef.current.id}`);
      if (current === epoch.current) {
        setJobs([]); accept(s);
        // Force a fresh polling subscription even when IDs are unchanged.
        setError('');
        setPollNonce(n => n + 1);
      }
    } catch (e) { if (current === epoch.current) setError((e as Error).message); }
  }
  async function reveal() {
    if (revealed) { setRevealed(false); return; }
    if (!session) return;
    const current = epoch.current;
    try { const s = await api<Session>(`/api/sessions/${session.id}?reveal=true`); if (current === epoch.current) { setSecret(s.answer || ''); setRevealed(true); } }
    catch (e) { if (current === epoch.current) setError((e as Error).message); }
  }
  async function submitHuman(event: React.FormEvent) {
    event.preventDefault();
    const s = sessionRef.current;
    if (!s?.human || humanSubmitting.current || s.human.solved || s.human.failed) return;
    const current = epoch.current;
    humanSubmitting.current = true; setHumanBusy(true); setHumanError('');
    const attempt = humanAttempt.current ?? {guess: humanGuess, version: s.human.moves.length};
    humanAttempt.current = attempt;
    try {
      const updated = await api<Session>(`/api/sessions/${s.id}/human-guesses`,
        attempt);
      if (current !== epoch.current) return;
      // Human input changes only its own board; keep the latest solver snapshot.
      accept({...sessionRef.current!, human: updated.human});
      humanAttempt.current = null;
      setHumanGuess('');
    } catch (e) {
      if (current === epoch.current) {
        if (e instanceof HttpError && e.status < 500) humanAttempt.current = null;
        setHumanError((e as Error).message + (humanAttempt.current ? ' Submit again to retry the same move.' : ''));
      }
    }
    finally { if (current === epoch.current) { humanSubmitting.current = false; setHumanBusy(false); } }
  }
  return <main>
    <header><a className="brand" href="./"><span className="brand-icon">W</span> WORDLE LAB</a></header>
    <section className="intro"><h1>Wordle Strategy Comparison</h1></section>
    <section className="console" aria-label="Demo controls">
      <div className="setup"><label>Hidden answer<input value={answer} onChange={e => setAnswer(e.target.value.replace(/[^a-z]/gi, '').slice(0, 5))} type="password" maxLength={5} placeholder="Random answer" autoComplete="off" disabled={!!session || busy}/></label>
        <button disabled={!!session || busy} onClick={() => setAnswer('')}>Use random</button>
        <label>Opening guess<input value={session?.opener ?? opener} onChange={e => setOpener(e.target.value.replace(/[^a-z]/gi, '').slice(0, 5).toLowerCase())} maxLength={5} autoComplete="off" spellCheck={false} disabled={!!session || busy} style={{textTransform: 'uppercase'}}/></label>
        <label>Dictionary<select value={session?.dictionary ?? dictionary} onChange={e => setDictionary(e.target.value)} disabled={!!session || busy}>{Object.entries(config?.dictionaries || {original:{label:'Original Wordle',size:2315}}).map(([key, value]) => <option key={key} value={key}>{value.label} · {value.size.toLocaleString()}</option>)}</select></label>
        <label>Guess budget<select value={budget} onChange={e => setBudget(Number(e.target.value))} disabled={!!session || busy}>{(config?.budgets || [3,4,6]).map(n => <option key={n} value={n}>{n} guesses</option>)}</select></label>
        <label>Playback interval<select value={delay} onChange={e => setDelay(Number(e.target.value))}><option value={750}>0.75 seconds</option><option value={1500}>1.5 seconds</option><option value={3000}>3 seconds</option></select></label>
        {!session ? <button className="primary" disabled={!config || busy || !setupValid || !!validationError} onClick={() => void start()}>{busy ? 'Starting…' : 'Start comparison'}</button> : <div className="actions"><button className="primary" disabled={busy || working || failed || done || !!error} onClick={() => void next()}>Next round</button><button disabled={done || failed || !!error} onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button></div>}
      </div>
      {!session && checkedSetup && !setupValid && <p className="setup-validation" role="status">{!checkedSetup.opener_valid ? 'Opening guess is not in the dictionary.' : 'Hidden answer is not in the dictionary.'}</p>}
      {!session && validationError && <div className="error" role="alert"><span>{validationError}</span><button onClick={() => {setValidation(null); setValidationRetry(n => n + 1);}}>Retry word check</button></div>}
      <div className="console-bottom"><span>{config?.dictionaries?.[session?.dictionary ?? dictionary]?.label || config?.dictionary || 'Connecting to solver API…'} · {(session?.dictionary_size ?? config?.dictionaries?.[dictionary]?.size ?? 2315).toLocaleString()} answers · Fixed opener <strong>{(session?.opener ?? opener).toUpperCase()}</strong></span><div><button className="text-button" disabled={!session} onClick={() => void reveal()}>{revealed ? 'Conceal answer' : 'Reveal answer'}</button><button className="text-button" onClick={reset}>Reset</button></div></div>
      {revealed && <p className="answer">Hidden answer: <strong>{secret.toUpperCase()}</strong></p>}
    </section>
    {(error || failed) && <div className="error" role="alert"><span>{error || jobs.find(j => j.status === 'failed')?.error}</span><button onClick={() => void retry()}>Retry</button><button onClick={reset}>Reset session</button></div>}
    <div className="round-status">
      <span role="status">{working ? `Thinking · ${waiting.toFixed(1)}s waiting (includes queue time)` : done ? showHuman && session?.human && !session.human.solved && !session.human.failed ? 'Solvers finished · you can keep playing your board' : 'Comparison complete' : playing ? 'Playback · waiting for the next round' : session ? 'Ready for the next round' : 'Choose an answer, or leave it blank for a random puzzle'}</span>
      <label className="human-toggle"><input type="checkbox" role="switch" checked={showHuman} onChange={event => setShowHuman(event.target.checked)}/>Human player</label>
    </div>
    <section className={`boards${showHuman ? '' : ' boards-without-human'}`} aria-label="Strategy comparison">{boardNames.filter(name => showHuman || name !== 'human').map((name, index) => {
      const board = name === 'human' ? session?.human : session?.boards[name];
      const last = board?.moves.at(-1);
      const forecast = board?.forecast?.after_turn === board?.moves.length ? board?.forecast : null;
      const boardPainted = paintedTurns[name] === `${session?.id}:${board?.moves.length}`;
      const job = jobs.find(j => j.strategy === name && ['pending', 'running'].includes(j.status));
      const evaluating = !!job || forecast?.status === 'thinking';
      return <article className={`board board-${name}`} key={name}>
        <div className="board-heading"><span className="strategy-label">{['EXPECTIMAX · INFORMATION', 'EXPECTIMAX · GUESS COST', 'EXPECTIMAX · WIN RATE', 'HUMAN'][index]}</span><span className={`badge ${board?.solved ? 'success' : ''}`}>{board?.solved ? 'Solved' : board?.failed ? 'Budget reached' : evaluating ? 'Thinking…' : 'Ready'}</span></div>
        <h2>{titles[name]}</h2><p className="objective">{descriptions[name]}</p>
        <div className="tiles" aria-label={`${titles[name]} guesses`}>{Array.from({length: session?.budget || budget}, (_, row) => {
          const move = board?.moves[row];
          return <div className="tile-row" key={row}>{Array.from({length: 5}, (_, col) => <div className={`tile ${move ? `color-${move.feedback[col]}` : ''}`} key={col} aria-label={move ? `${move.guess[col]}, ${['absent', 'wrong position', 'correct position'][move.feedback[col]]}` : 'Empty'}><span aria-hidden="true">{move?.guess[col].toUpperCase()}</span>{move && <small aria-hidden="true">{['−', '~', '✓'][move.feedback[col]]}</small>}</div>)}<span className="row-label">{move?.fixed_opener ? 'FIXED' : move && name !== 'human' ? `${move.planning_seconds.toFixed(2)}s` : ''}</span></div>;
        })}</div>
        <div className="metrics"><div><span>Guess</span><strong>{board?.moves.length || 0}<small> / {session?.budget || budget}</small></strong></div><div><span>Candidates left</span><strong>{(board?.candidates ?? session?.dictionary_size ?? config?.dictionaries?.[dictionary]?.size ?? 2315).toLocaleString()}</strong></div></div>
        {name === 'human' ? <div className="human-controls">
          <form onSubmit={event => void submitHuman(event)}>
            <label htmlFor="human-guess">Your next guess</label>
            <div className="human-entry"><input id="human-guess" value={humanGuess} onChange={event => {setHumanGuess(event.target.value.replace(/[^a-z]/gi, '').slice(0, 5)); setHumanError('');}} placeholder="5-letter word" maxLength={5} autoComplete="off" autoCapitalize="characters" spellCheck={false} disabled={!board || board.solved || board.failed || humanBusy || !!humanAttempt.current} aria-describedby={humanError ? 'human-error' : undefined}/><button type="submit" disabled={!board || board.solved || board.failed || humanBusy || humanGuess.length !== 5}>{humanBusy ? 'Checking…' : 'Guess'}</button></div>
          </form>
          {humanError && <p id="human-error" role="alert">{humanError}</p>}
          <p role="status">{!session ? 'Start a comparison to join in.' : !board ? 'Update and restart the backend, then reset to play.' : board.solved ? 'You solved it!' : board.failed ? 'No guesses left. Reveal the answer or reset to play again.' : 'Play independently of the solver rounds.'}</p>
        </div> : <>
          <div className="timing"><span>Last planning <strong>{(board?.last_planning_seconds ?? last?.planning_seconds ?? 0).toFixed(3)}s</strong></span><span>Total planning <strong>{(board?.planning_seconds ?? last?.cumulative_seconds ?? 0).toFixed(3)}s</strong></span></div>
          {board && last && <p className="insight" role="status">{board.solved ? 'Solved.' : board.failed ? 'No guesses left.' : forecast?.status === 'ready' && forecast.selected_value !== undefined ? boardPainted ? `${name === 'win' ? `${(forecast.selected_value * 100).toFixed(1)}%` : forecast.selected_value.toFixed(3)} ${forecast.units}.` : 'Updating estimate…' : forecast?.status === 'failed' ? 'Next-move evaluation failed. Retry to update the estimate.' : evaluating ? 'Evaluating next move…' : 'Current-board estimate unavailable. Update and restart the backend, then reset.'}</p>}
        </>}
      </article>;
    })}</section>
  </main>;
}
createRoot(document.getElementById('root')!).render(<App/>);
