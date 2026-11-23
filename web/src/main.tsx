import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

type Name = 'entropy' | 'guesses' | 'win';
type Move = { guess: string; feedback: number[]; turn: number; candidates: number; remaining: number; planning_seconds: number; cumulative_seconds: number; selected_value: number | null; units: string; fixed_opener: boolean; solved: boolean; failed: boolean };
type Board = { moves: Move[]; candidates: number; solved: boolean; failed: boolean };
type Session = { id: string; version: number; budget: number; preset: string; boards: Record<Name, Board>; jobs: string[]; answer?: string };
type Job = { id: string; strategy: Name; status: 'pending' | 'running' | 'complete' | 'failed'; error: string | null };
type Config = { dictionary: string; opener: string; budgets: number[]; presets: Record<string, {depth: number; rollouts: number; action_limit: number; seed: number}>; preset_note: string };
const names: Name[] = ['entropy', 'guesses', 'win'];
const titles = { entropy: 'Maximum information', guesses: 'Fewest guesses on average', win: 'Highest win probability' };
const descriptions = { entropy: 'Choose the guess that reveals the most information right now.', guesses: 'Estimate the shortest path to the answer, including beyond the cutoff.', win: 'Estimate the best chance of finishing within the remaining budget.' };
const apiBase = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
async function api<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBase}${path}`, { method: body === undefined ? 'GET' : 'POST', headers: body === undefined ? {} : {'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(15000) });
  } catch { throw new Error('Cannot reach the solver API. Check its connection, HTTPS address, and allowed origin, then retry.'); }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : `Request rejected (${response.status}). Check the answer and settings.`);
  }
  return response.json();
}

function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [answer, setAnswer] = useState('');
  const [revealed, setRevealed] = useState(false);
  const [secret, setSecret] = useState('');
  const [budget, setBudget] = useState(6);
  const [playing, setPlaying] = useState(false);
  const [delay, setDelay] = useState(1500);
  const [busy, setBusy] = useState(false);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState('');
  const [waiting, setWaiting] = useState(0);
  const [pollNonce, setPollNonce] = useState(0);
  const epoch = useRef(0);
  const submitting = useRef(false);
  const pendingRound = useRef<number | null>(null);
  const failedCreate = useRef(false);
  const sessionRef = useRef<Session | null>(null);
  const working = jobs.some(j => j.status === 'pending' || j.status === 'running');
  const failed = jobs.some(j => j.status === 'failed');
  const done = !!session && names.every(n => session.boards[n].solved || session.boards[n].failed);

  function accept(s: Session | null) { sessionRef.current = s; setSession(s); }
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
      await api(`/api/sessions/${s.id}/rounds`, { version });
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
    epoch.current++; submitting.current = false; pendingRound.current = null;
    failedCreate.current = false;
    setPlaying(false); setBusy(false); setJobs([]); setError('');
    setRevealed(false); setSecret(''); accept(null);
    sessionStorage.removeItem('wordle-session');
  }

  async function start() {
    if (submitting.current) return;
    submitting.current = true; setBusy(true); setError('');
    const current = epoch.current;
    try {
      const s = await api<Session>('/api/sessions', {answer: answer.trim() || null, budget, preset: 'demo-10'});
      if (current !== epoch.current) return;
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
  const preset = config?.presets['demo-10'];
  return <main>
    <header><a className="brand" href="./"><span className="brand-icon">W</span> WORDLE LAB</a><span className="tag">A study in decision-making</span></header>
    <section className="intro"><p className="eyebrow">ONE PUZZLE. THREE OBJECTIVES.</p><h1>Same word.<br/><span>Different ways to win.</span></h1><p className="lede">Watch three real solvers weigh information, speed, and the chance of success. No strategy is assumed to be the universal winner.</p></section>
    <section className="console" aria-label="Demo controls">
      <div className="setup"><label>Hidden answer<input value={answer} onChange={e => setAnswer(e.target.value.replace(/[^a-z]/gi, '').slice(0, 5))} type="password" maxLength={5} placeholder="Random answer" autoComplete="off" disabled={!!session || busy}/></label>
        <button disabled={!!session || busy} onClick={() => setAnswer('')}>Use random</button>
        <label>Guess budget<select value={budget} onChange={e => setBudget(Number(e.target.value))} disabled={!!session || busy}>{(config?.budgets || [3,4,6]).map(n => <option key={n} value={n}>{n} guesses</option>)}</select></label>
        <label>Playback interval<select value={delay} onChange={e => setDelay(Number(e.target.value))}><option value={750}>0.75 seconds</option><option value={1500}>1.5 seconds</option><option value={3000}>3 seconds</option></select></label>
        {!session ? <button className="primary" disabled={!config || busy} onClick={() => void start()}>{busy ? 'Starting…' : 'Start comparison'}</button> : <div className="actions"><button className="primary" disabled={busy || working || failed || done || !!error} onClick={() => void next()}>Next round</button><button disabled={done || failed || !!error} onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button></div>}
      </div>
      <div className="console-bottom"><span>{config?.dictionary || 'Connecting to solver API…'} · Fixed opener <strong>STARE</strong></span><div><button className="text-button" disabled={!session} onClick={() => void reveal()}>{revealed ? 'Conceal answer' : 'Reveal answer'}</button><button className="text-button" onClick={reset}>Reset</button></div></div>
      {revealed && <p className="answer">Hidden answer: <strong>{secret.toUpperCase()}</strong></p>}
    </section>
    {(error || failed) && <div className="error" role="alert"><span>{error || jobs.find(j => j.status === 'failed')?.error}</span><button onClick={() => void retry()}>Retry</button><button onClick={reset}>Reset session</button></div>}
    <div className="round-status" role="status">{working ? `Thinking · ${waiting.toFixed(1)}s waiting (includes queue time)` : done ? 'Comparison complete · all boards have reached their result' : playing ? 'Playback · waiting for the next round' : session ? 'Ready for the next round' : 'Choose an answer, or leave it blank for a random puzzle'}<span>Gray − absent · Yellow ~ misplaced · Green ✓ correct</span></div>
    <section className="boards" aria-label="Strategy comparison">{names.map((name, index) => {
      const board = session?.boards[name];
      const last = board?.moves.at(-1);
      const job = jobs.find(j => j.strategy === name && ['pending', 'running'].includes(j.status));
      return <article className={`board board-${name}`} key={name}>
        <div className="board-heading"><span className="strategy-label">{['GREEDY ENTROPY', 'EXPECTIMAX · GUESS COST', 'EXPECTIMAX · WIN RATE'][index]}</span><span className={`badge ${board?.solved ? 'success' : ''}`}>{board?.solved ? 'Solved' : board?.failed ? 'Budget reached' : job ? 'Thinking…' : 'Ready'}</span></div>
        <h2>{titles[name]}</h2><p className="objective">{descriptions[name]}</p>
        <div className="tiles" aria-label={`${titles[name]} guesses`}>{Array.from({length: session?.budget || budget}, (_, row) => {
          const move = board?.moves[row];
          return <div className="tile-row" key={row}>{Array.from({length: 5}, (_, col) => <div className={`tile ${move ? `color-${move.feedback[col]}` : ''}`} key={col} aria-label={move ? `${move.guess[col]}, ${['absent', 'wrong position', 'correct position'][move.feedback[col]]}` : 'Empty'}><span aria-hidden="true">{move?.guess[col].toUpperCase()}</span>{move && <small aria-hidden="true">{['−', '~', '✓'][move.feedback[col]]}</small>}</div>)}<span className="row-label">{move?.fixed_opener ? 'FIXED' : move ? `${move.planning_seconds.toFixed(2)}s` : ''}</span></div>;
        })}</div>
        <div className="metrics"><div><span>Guess</span><strong>{board?.moves.length || 0}<small> / {session?.budget || budget}</small></strong></div><div><span>Candidates left</span><strong>{(board?.candidates ?? 2315).toLocaleString()}</strong></div></div>
        <div className="timing"><span>Last planning <strong>{(last?.planning_seconds || 0).toFixed(3)}s</strong></span><span>Total planning <strong>{(last?.cumulative_seconds || 0).toFixed(3)}s</strong></span></div>
        <p className="insight">{last ? last.fixed_opener ? 'STARE is the shared fixed opener. It uses one guess and performs no search.' : `${last.selected_value === null ? '—' : name === 'win' ? `${(last.selected_value * 100).toFixed(1)}%` : last.selected_value.toFixed(3)} ${last.units}${name === 'win' ? ' · An estimate, not a guaranteed win.' : '.'}` : 'The same fixed opener starts every strategy on equal footing.'}</p>
      </article>;
    })}</section>
    <footer><div><strong>Inside this comparison</strong><p>Demo-10 · {preset ? `Depth ${preset.depth} · ${preset.rollouts} rollouts per unfinished leaf · ${preset.action_limit} sampled planner actions · seed ${preset.seed}` : 'Loading settings…'}<br/>Planner actions use a 50/50 candidate/other-word mixture. Entropy evaluates all legal guesses.</p></div><p>Planning times are live demo measurements, not controlled benchmarks. Playback adds a separate delay after computation. Pause stops future rounds; an active move finishes. Sessions are temporary and may expire after inactivity or a server restart.</p></footer>
    <p className="preset-note">{config?.preset_note} The planners estimate random-compatible continuations; they do not reproduce WordleBot exactly.</p>
  </main>;
}
createRoot(document.getElementById('root')!).render(<App/>);
