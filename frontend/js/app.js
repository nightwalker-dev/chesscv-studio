import { pieceSvg } from './pieces.js';
import { sound } from './sound.js';

const TIME_PRESETS = [
  { id: 'bullet_1_0', label: 'Bullet 1+0', minutes: 1, increment: 0, enabled: true },
  { id: 'blitz_3_2', label: 'Blitz 3+2', minutes: 3, increment: 2, enabled: true },
  { id: 'blitz_5_0', label: 'Blitz 5+0', minutes: 5, increment: 0, enabled: true },
  { id: 'rapid_10_0', label: 'Rapid 10+0', minutes: 10, increment: 0, enabled: true },
  { id: 'rapid_15_10', label: 'Rapid 15+10', minutes: 15, increment: 10, enabled: true },
  { id: 'classical_30_0', label: 'Classical 30+0', minutes: 30, increment: 0, enabled: true },
  { id: 'no_clock', label: 'No clock', minutes: 0, increment: 0, enabled: false },
];

const NAV_GROUPS = [
  { id: 'play', icon: '♟', label: 'Play', items: [['Live Board', 'play'], ['New Game', 'new_game']] },
  { id: 'camera', icon: '📷', label: 'Camera', items: [['Live Vision', 'vision'], ['Calibrate Corners', 'calibrate'], ['Collect & Label', 'collect']] },
  { id: 'engine', icon: '🧠', label: 'Engine', items: [['Difficulty & Time', 'engine']] },
  { id: 'players', icon: '👥', label: 'Players', items: [['Profiles', 'players']] },
  { id: 'stats', icon: '📊', label: 'Stats', items: [['Overview', 'stats'], ['History & Replay', 'history']] },
  { id: 'settings', icon: '⚙️', label: 'Settings', items: [['Preferences', 'settings']] },
  { id: 'help', icon: '❓', label: 'Help', items: [['Shortcuts', 'help']] },
];

const SKILL_NAMES = [[0, 'Beginner'], [3, 'Novice'], [6, 'Casual'], [9, 'Club'], [12, 'Intermediate'], [15, 'Advanced'], [18, 'Expert'], [20, 'Master']];
const getSkillLabel = (lvl) => SKILL_NAMES.reduce((acc, [k, v]) => (lvl >= k ? v : acc), 'Beginner');
const FILES = 'abcdefgh';
const RANKS = '87654321';

let state = null;
let flipped = false;
let activeView = 'play';
let reviewPly = null; // null => live game
let lastSoundPly = 0;
let lastLowTick = 0;
let calibPoints = [];
let calibImg = null;
let visionTimer = null;
let ws = null;
let openGroup = 'play';
let lastAnimatedMoveKey = null;
let lastAnimatedEnginePreview = null;

const $ = (id) => document.getElementById(id);

async function api(path, method = 'GET', body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Request failed');
  }
  return res.json();
}

function toast(message, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function showModal(title, bodyHtml, actions) {
  const root = $('modal-root');
  root.className = 'modal-backdrop';
  root.innerHTML = `<div class="clay-card modal-card" role="dialog" aria-modal="true" aria-label="${title}">
    <h3 style="margin:0 0 12px">${title}</h3>
    <div>${bodyHtml}</div>
    <div class="row" style="justify-content:flex-end;margin-top:16px" id="modal-actions"></div>
  </div>`;
  const actEl = $('modal-actions');
  actions.forEach(({ label, cls = '', onClick }) => {
    const b = document.createElement('button');
    b.className = `clay-btn sm ${cls}`;
    b.textContent = label;
    b.onclick = () => { closeModal(); onClick(); };
    actEl.appendChild(b);
  });
}

function closeModal() {
  const root = $('modal-root');
  root.className = 'hidden';
  root.innerHTML = '';
}

function fmtClock(sec) {
  const s = Math.max(0, sec);
  if (s > 0 && s < 20) return `${s.toFixed(1)}s`;
  const total = Math.floor(s);
  const m = Math.floor(total / 60);
  const r = total % 60;
  return `${m}:${String(r).padStart(2, '0')}`;
}

function getLiveClockSec(side) {
  if (!state?.clocks?.enabled) return 0;
  const base = side === 'white' ? state.clocks.white_sec : state.clocks.black_sec;
  if (state.clocks.paused || state.clocks.running !== side || !state.clocks.server_ts) return base;
  const elapsed = Math.max(0, Date.now() / 1000 - state.clocks.server_ts);
  return Math.max(0, base - elapsed);
}

function parseFenBoard(fen) {
  const rows = (fen || '8/8/8/8/8/8/8/8').split(' ')[0].split('/');
  const grid = {};
  for (let r = 0; r < 8; r++) {
    let c = 0;
    for (const ch of rows[r] || '') {
      if (/\d/.test(ch)) c += parseInt(ch, 10);
      else {
        grid[`${FILES[c]}${RANKS[r]}`] = ch;
        c++;
      }
    }
  }
  return grid;
}

function findKingSquare(grid, color) {
  const target = color === 'white' ? 'K' : 'k';
  return Object.keys(grid).find((sq) => grid[sq] === target) || null;
}

function renderSidebar() {
  const el = $('sidebar');
  el.innerHTML = NAV_GROUPS.map((g) => {
    const active = (g.id === 'play' && ['play', 'new_game'].includes(activeView))
      || (g.id === 'players' && activeView === 'players')
      || (g.id === 'stats' && ['stats', 'history'].includes(activeView))
      || (g.id === 'engine' && activeView === 'engine')
      || (g.id === 'camera' && ['calibrate', 'vision', 'collect'].includes(activeView))
      || (g.id === 'settings' && activeView === 'settings')
      || (g.id === 'help' && activeView === 'help');
    const subs = openGroup === g.id
      ? `<div class="submenu">${g.items.map(([lbl, target]) => `<button data-target="${target}">${lbl}</button>`).join('')}</div>`
      : '';
    return `<div class="nav-group">
      <button class="clay-btn nav-item ${active ? 'active' : ''}" data-group="${g.id}">
        <span aria-hidden="true">${g.icon}</span><span class="nav-label">${g.label}</span>
      </button>${subs}
    </div>`;
  }).join('');

  el.querySelectorAll('[data-group]').forEach((btn) => {
    btn.onclick = () => {
      const gid = btn.dataset.group;
      openGroup = openGroup === gid ? '' : gid;
      const defaultMap = { play: 'play', players: 'players', stats: 'stats', engine: 'engine', camera: 'vision', settings: 'settings', help: 'help' };
      switchView(defaultMap[gid] || 'play');
    };
  });
  el.querySelectorAll('[data-target]').forEach((btn) => {
    btn.onclick = () => {
      const t = btn.dataset.target;
      if (t === 'retake') { triggerCapture(); return; }
      switchView(t);
    };
  });
}

function renderTopbar() {
  if (!state) return;
  const u = state.user || { name: 'Player', avatar_color: '#7c6cf0' };
  $('chip-user').innerHTML = `<span class="avatar" style="background:${u.avatar_color}">${u.name[0].toUpperCase()}</span><span>${u.name}</span>`;
  const tc = state.clocks.enabled ? state.clocks.preset.replace(/_/g, ' ') : 'No clock';
  $('chip-tc').textContent = tc;
  const cam = state.camera;
  const dotCls = cam.status === 'connected' || cam.status === 'mock' ? 'green' : (cam.status === 'dark' ? 'amber' : 'red');
  const camLbl = cam.device_name
    ? `${cam.device_name} (${cam.status === 'connected' ? 'USB' : cam.status})`
    : (cam.status === 'no_usb' ? 'No USB Cam' : (cam.status === 'dark' ? 'Dark/Blocked' : 'No Camera'));
  $('chip-cam').innerHTML = `<span class="dot ${dotCls}"></span><span>${camLbl}</span>`;
}

function sqToPctCenter(sq) {
  const fi = FILES.indexOf(sq[0]);
  const ri = RANKS.indexOf(sq[1]);
  if (fi < 0 || ri < 0) return [50, 50];
  const col = flipped ? 7 - fi : fi;
  const row = flipped ? 7 - ri : ri;
  return [col * 12.5 + 6.25, row * 12.5 + 6.25];
}

function spawnKillExplosionFX(fxLayer, toSq, victimCode) {
  const [cx, cy] = sqToPctCenter(toSq);
  const boardWrap = $('board-wrap');
  if (boardWrap) {
    boardWrap.classList.remove('kill-shake');
    void boardWrap.offsetWidth;
    boardWrap.classList.add('kill-shake');
    setTimeout(() => boardWrap.classList.remove('kill-shake'), 340);
  }

  // 1. Expanding shockwave ring
  const ring = document.createElement('div');
  ring.className = 'fx-shockwave';
  ring.style.left = `${cx}%`;
  ring.style.top = `${cy}%`;
  fxLayer.appendChild(ring);
  setTimeout(() => ring.remove(), 520);

  // 2. Victim piece knockback & shatter
  if (victimCode) {
    const vic = document.createElement('div');
    vic.className = 'fx-victim-piece';
    vic.style.left = `${cx}%`;
    vic.style.top = `${cy}%`;
    vic.innerHTML = pieceSvg(victimCode);
    fxLayer.appendChild(vic);
    setTimeout(() => vic.remove(), 540);
  }

  // 3. 12 radial 3D clay shards in the killed piece's palette
  const victimWhite = victimCode ? victimCode === victimCode.toUpperCase() : false;
  const palette = victimWhite
    ? ['#fffaf2', '#ffd166', '#f5b651', '#ff5470']
    : ['#3a3452', '#7c6cf0', '#ff5470', '#ffd166'];
  for (let i = 0; i < 12; i++) {
    const sh = document.createElement('div');
    sh.className = 'fx-shard';
    const ang = (Math.PI * 2 * i) / 12 + (Math.random() - 0.5) * 0.35;
    const dist = 34 + Math.random() * 38;
    sh.style.left = `${cx}%`;
    sh.style.top = `${cy}%`;
    sh.style.background = palette[i % palette.length];
    sh.style.setProperty('--dx', `${(Math.cos(ang) * dist).toFixed(1)}px`);
    sh.style.setProperty('--dy', `${(Math.sin(ang) * dist - 8).toFixed(1)}px`);
    sh.style.setProperty('--rot', `${Math.round((Math.random() - 0.5) * 260)}deg`);
    fxLayer.appendChild(sh);
    setTimeout(() => sh.remove(), 560);
  }

  // 4. Floating tactical capture badge
  const PIECE_NAMES = { p: 'PAWN', n: 'KNIGHT', b: 'BISHOP', r: 'ROOK', q: 'QUEEN', k: 'KING' };
  const pLbl = victimCode ? PIECE_NAMES[victimCode.toLowerCase()] || 'PIECE' : 'CAPTURED';
  const badge = document.createElement('div');
  badge.className = 'fx-kill-badge';
  badge.style.left = `${cx}%`;
  badge.style.top = `${cy}%`;
  badge.textContent = `⚔️ ${pLbl} CAPTURED!`;
  fxLayer.appendChild(badge);
  setTimeout(() => badge.remove(), 900);
}

function flySinglePieceFX(fxLayer, pieceCode, fromSq, toSq, durationMs = 285, isPreview = false, onLand = null) {
  const [x1, y1] = sqToPctCenter(fromSq);
  const [x2, y2] = sqToPctCenter(toSq);
  const flyer = document.createElement('div');
  flyer.className = 'fx-flying-piece';
  flyer.style.left = '0%';
  flyer.style.top = '0%';
  if (isPreview) flyer.style.opacity = '0.78';
  flyer.innerHTML = pieceSvg(pieceCode);
  fxLayer.appendChild(flyer);

  const rect = fxLayer.getBoundingClientRect();
  const w = rect.width || 520;
  const h = rect.height || 520;
  const sx = ((x1 - 6.25) / 100) * w;
  const sy = ((y1 - 6.25) / 100) * h;
  const ex = ((x2 - 6.25) / 100) * w;
  const ey = ((y2 - 6.25) / 100) * h;
  const isKnight = pieceCode && pieceCode.toLowerCase() === 'n';
  const mx = 0.5 * (sx + ex);
  const my = 0.5 * (sy + ey) - (isKnight ? 28 : 10);

  if (typeof flyer.animate === 'function') {
    const anim = flyer.animate(
      [
        { transform: `translate3d(${sx}px, ${sy}px, 0) scale(1)` },
        { transform: `translate3d(${mx}px, ${my}px, 0) scale(${isKnight ? 1.26 : 1.16})`, offset: 0.48 },
        { transform: `translate3d(${ex}px, ${ey}px, 0) scale(1)` },
      ],
      { duration: durationMs, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'forwards' },
    );
    anim.onfinish = () => {
      flyer.remove();
      if (onLand) onLand();
    };
  } else {
    setTimeout(() => {
      flyer.remove();
      if (onLand) onLand();
    }, durationMs);
  }
}

function triggerBoardMoveAndKillFX(prevFen, nextFen, uci, san, isPreview = false) {
  if (!uci || uci.length < 4) return;
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const fxLayer = $('board-fx-layer');
  if (!fxLayer) return;

  const prevGrid = parseFenBoard(prevFen);
  const nextGrid = parseFenBoard(nextFen);
  const fromSq = uci.slice(0, 2);
  const toSq = uci.slice(2, 4);
  const moverCode = prevGrid[fromSq] || nextGrid[toSq];
  if (!moverCode) return;

  // Detect direct capture or en-passant capture
  let victimCode = prevGrid[toSq] || null;
  let victimSq = toSq;
  if (!victimCode && moverCode.toLowerCase() === 'p' && fromSq[0] !== toSq[0]) {
    const epSq = `${toSq[0]}${fromSq[1]}`;
    if (prevGrid[epSq]) {
      victimCode = prevGrid[epSq];
      victimSq = epSq;
    }
  }
  const isCapture = Boolean(victimCode) || Boolean(san && san.includes('x'));
  const dur = isCapture ? 255 : 285;

  // Temporarily hide destination static piece during flight on real moves so it doesn't double-render
  let hiddenTargetSvg = null;
  if (!isPreview) {
    const destCell = document.querySelector(`#chess-grid [aria-label="${toSq}"] svg`);
    if (destCell) {
      destCell.style.opacity = '0';
      hiddenTargetSvg = destCell;
    }
  }

  flySinglePieceFX(fxLayer, moverCode, fromSq, toSq, dur, isPreview, () => {
    if (hiddenTargetSvg) hiddenTargetSvg.style.opacity = '';
    if (isCapture && !isPreview) {
      spawnKillExplosionFX(fxLayer, victimSq, victimCode);
    }
  });

  // Simultaneous rook glide on castling
  if (moverCode.toLowerCase() === 'k' && Math.abs(FILES.indexOf(fromSq[0]) - FILES.indexOf(toSq[0])) === 2) {
    const rank = fromSq[1];
    const kingside = toSq[0] === 'g';
    const rFrom = `${kingside ? 'h' : 'a'}${rank}`;
    const rTo = `${kingside ? 'f' : 'd'}${rank}`;
    const rCode = moverCode === 'K' ? 'R' : 'r';
    flySinglePieceFX(fxLayer, rCode, rFrom, rTo, dur, isPreview);
  }
}

function renderBoardAndStage() {
  if (!state) return;
  const banner = $('status-banner');
  banner.className = 'status-banner';
  if (state.phase === 'copy_engine_move') banner.classList.add('copy');
  else if (state.phase === 'game_over') banner.classList.add('over');
  else if (state.is_check && reviewPly === null) banner.classList.add('check');
  banner.innerHTML = `<span>${reviewPly !== null ? `Reviewing move ${reviewPly} of ${state.moves.length}` : state.status_banner}</span>`;

  const fen = reviewPly !== null
    ? (reviewPly === 0 ? 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1' : (state.moves[reviewPly - 1]?.fen || state.fen))
    : state.fen;
  const grid = parseFenBoard(fen);
  const isEnginePending = Boolean(state.pending_engine_move && reviewPly === null && state.phase === 'copy_engine_move');
  const hlMove = reviewPly !== null
    ? (reviewPly > 0 ? state.moves[reviewPly - 1]?.uci : null)
    : (state.pending_engine_move || state.last_move);
  const fromSq = hlMove ? hlMove.slice(0, 2) : null;
  const toSq = hlMove ? hlMove.slice(2, 4) : null;
  const kingCheckSq = (state.is_check && reviewPly === null) ? findKingSquare(grid, state.turn) : null;
  const pendingMoverCode = isEnginePending && fromSq ? grid[fromSq] : null;
  const pendingIsCapture = isEnginePending && toSq && (Boolean(grid[toSq]) || Boolean(state.pending_engine_capture));

  const gridEl = $('chess-grid');
  const html = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const fileIdx = flipped ? 7 - c : c;
      const rankIdx = flipped ? 7 - r : r;
      const sq = `${FILES[fileIdx]}${RANKS[rankIdx]}`;
      const isLight = (fileIdx + rankIdx) % 2 === 0;
      const cls = ['sq', isLight ? 'light' : 'dark'];
      if (sq === fromSq || sq === toSq) cls.push(isEnginePending ? 'engine' : 'last');
      if (sq === toSq && reviewPly === null) cls.push('moved-to');
      if (sq === toSq && pendingIsCapture) cls.push('capture-target');
      if (sq === kingCheckSq) cls.push('check');
      const coords = `${c === 0 ? `<span class="coord rank">${RANKS[rankIdx]}</span>` : ''}${r === 7 ? `<span class="coord file">${FILES[fileIdx]}</span>` : ''}`;
      const ghostHtml = (isEnginePending && sq === toSq && pendingMoverCode)
        ? `<div class="ghost-piece">${pieceSvg(pendingMoverCode)}</div>`
        : '';
      html.push(`<div class="${cls.join(' ')}" role="gridcell" aria-label="${sq}">${coords}${pieceSvg(grid[sq])}${ghostHtml}</div>`);
    }
  }
  gridEl.innerHTML = html.join('');

  // Arrow overlay
  const arrowSvg = $('arrow-layer');
  arrowSvg.innerHTML = '';
  if (hlMove && hlMove.length >= 4) {
    const pos = (sq) => {
      const fi = FILES.indexOf(sq[0]);
      const ri = RANKS.indexOf(sq[1]);
      const col = flipped ? 7 - fi : fi;
      const row = flipped ? 7 - ri : ri;
      return [col * 80 + 40, row * 80 + 40];
    };
    const [x1, y1] = pos(fromSq);
    const [x2, y2] = pos(toSq);
    const color = state.pending_engine_move && reviewPly === null ? '#2ca87e' : '#e0a92d';
    arrowSvg.innerHTML = `<defs><marker id="ah" markerWidth="6" markerHeight="6" refX="4.5" refY="3" orient="auto"><polygon points="0 0, 6 3, 0 6" fill="${color}"/></marker></defs>
      <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="11" stroke-linecap="round" opacity="0.82" marker-end="url(#ah)"/>`;
  }

  // Eval bar
  const evalBar = $('eval-bar');
  const blBox = $('best-line-box');
  if (state.engine.eval_enabled) {
    evalBar.classList.remove('hidden');
    const cp = state.engine.eval_cp ?? 0;
    const pct = Math.max(5, Math.min(95, 50 + (Math.tanh(cp / 4.0) * 45)));
    $('eval-fill').style.height = `${pct}%`;
    $('eval-label').textContent = Math.abs(cp) >= 90 ? 'M' : (cp >= 0 ? `+${cp.toFixed(1)}` : cp.toFixed(1));
    if (state.engine.best_line) {
      blBox.classList.remove('hidden');
      blBox.textContent = `Best line: ${state.engine.best_line}`;
    } else blBox.classList.add('hidden');
  } else {
    evalBar.classList.add('hidden');
    blBox.classList.add('hidden');
  }

  $('btn-return-live').classList.toggle('hidden', reviewPly === null);

  const pdb = $('play-disagree-box');
  if (pdb) {
    const ds = state.disagreements || [];
    if (!ds.length) {
      pdb.classList.add('hidden');
    } else {
      pdb.classList.remove('hidden');
      pdb.innerHTML = `<div class="row between" style="align-items:flex-start">
        <div><strong>⚠️ Camera &amp; Board Disagree (${ds.length} sq):</strong> ${ds.slice(0, 3).map((d) => d.message).join(' • ')}</div>
        <button id="play-keep-game" class="clay-btn sm">Keep Game</button>
      </div>`;
      $('play-keep-game').onclick = async () => {
        const r = await api('/api/vision/resolve-disagreement', 'POST', { action: 'keep_game' });
        if (r.state) handleStateUpdate(r.state);
      };
    }
  }
  updatePlayCamSummary();
}

function renderPlayerCardsAndMoves() {
  if (!state) return;
  const user = state.user || { name: 'Player 1', avatar_color: '#7c6cf0' };
  const pCol = state.player_color;
  const eCol = pCol === 'white' ? 'black' : 'white';
  const matDiff = state.captured.material_diff;

  const baseTotalSec = Math.max(1, (state.clocks.minutes || 10) * 60);
  const makeCard = (side) => {
    const isHuman = side === pCol;
    const sfReady = Boolean(state.engine?.available);
    const sfThinking = !isHuman && (state.phase === 'engine_thinking' || state.phase === 'copy_engine_move');
    const skillPct = Math.max(8, Math.min(100, Math.round(((state.engine?.skill_level ?? 5) / 20) * 100)));
    const circ = 131.95; // 2 * pi * 21
    const dashOff = (circ * (1 - skillPct / 100)).toFixed(1);
    const evalBadge = (!isHuman && state.engine?.eval_cp != null)
      ? `<span class="sf-status-pill">${state.engine.eval_cp >= 0 ? `+${state.engine.eval_cp.toFixed(1)}` : state.engine.eval_cp.toFixed(1)}</span>`
      : '';
    const sfStatusBadge = !isHuman
      ? `<span class="sf-status-pill ${state.phase === 'copy_engine_move' ? 'turn' : (sfReady ? 'ready' : '')}">${
          state.phase === 'copy_engine_move'
            ? '⚡ AI Moved — Your Turn to Place'
            : (state.phase === 'engine_thinking' ? '🧠 Thinking...' : (sfReady ? '● Stockfish 19' : 'Offline'))
        }</span>${evalBadge}`
      : '';
    const name = isHuman ? user.name : `Stockfish Lv.${state.engine.skill_level} (${state.engine.label})`;
    const av = isHuman
      ? `<div class="avatar lg" style="background:${user.avatar_color}">${user.name[0].toUpperCase()}</div>`
      : `<div class="sf-dial-wrap ${sfThinking ? 'thinking' : ''}" title="Stockfish 19 Skill Dial (${skillPct}%)">
           <svg class="sf-dial-svg" viewBox="0 0 48 48" aria-hidden="true">
             <circle cx="24" cy="24" r="21" fill="none" stroke="rgba(124,108,240,0.20)" stroke-width="3.5"/>
             <circle cx="24" cy="24" r="21" fill="none" stroke="${sfThinking ? '#26c281' : '#7c6cf0'}" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="${circ}" stroke-dashoffset="${dashOff}"/>
           </svg>
           <div class="avatar" style="width:34px;height:34px;background:#3e385c;font-size:0.82rem">SF</div>
         </div>`;
    const caps = side === 'white' ? state.captured.captured_by_white : state.captured.captured_by_black;
    const adv = side === 'white' ? matDiff : -matDiff;
    const sec = getLiveClockSec(side);
    const active = state.clocks.enabled && !state.clocks.paused && state.clocks.running === side;
    const low = state.clocks.enabled && sec <= 20 && sec > 0;
    const pct = state.clocks.enabled ? Math.min(100, Math.max(0, (sec / baseTotalSec) * 100)) : 100;
    const clockHtml = state.clocks.enabled
      ? `<div class="clock ${active ? 'active' : ''} ${low ? 'low' : ''}" data-clock-side="${side}">${fmtClock(sec)}</div>`
      : `<div class="clock" style="opacity:.6">∞</div>`;
    const barHtml = state.clocks.enabled
      ? `<div class="timer-track"><div class="timer-fill ${low ? 'low' : ''}" data-bar-side="${side}" style="width:${pct.toFixed(1)}%"></div></div>`
      : '';
    return `<div class="player-card-top"><div class="player-info">${av}<div><div class="player-name">${name}</div><div class="row" style="gap:5px;margin-top:2px">${sfStatusBadge}<span class="captured-row">${caps.join(' ')} ${adv > 0 ? `<strong>+${adv}</strong>` : ''}</span></div></div></div>${clockHtml}</div>${barHtml}`;
  };

  const topSide = flipped ? 'white' : 'black';
  const botSide = flipped ? 'black' : 'white';
  $('card-top').innerHTML = makeCard(topSide);
  $('card-bottom').innerHTML = makeCard(botSide);

  // Move list
  const ml = $('move-list');
  const rows = [];
  const activePly = reviewPly !== null ? reviewPly : state.moves.length;
  for (let i = 0; i < state.moves.length; i += 2) {
    const mNum = i / 2 + 1;
    const w = state.moves[i];
    const b = state.moves[i + 1];
    rows.push(`<span class="muted" style="padding:4px 0">${mNum}.</span>`);
    rows.push(`<button class="move-btn ${activePly === w.ply ? 'current' : ''}" data-ply="${w.ply}">${w.san}</button>`);
    rows.push(b ? `<button class="move-btn ${activePly === b.ply ? 'current' : ''}" data-ply="${b.ply}">${b.san}</button>` : `<span></span>`);
  }
  ml.innerHTML = rows.join('') || `<span class="muted" style="grid-column:span 3">No moves yet.</span>`;
  ml.querySelectorAll('[data-ply]').forEach((btn) => {
    btn.onclick = () => {
      const p = parseInt(btn.dataset.ply, 10);
      reviewPly = p === state.moves.length ? null : p;
      renderBoardAndStage();
      renderPlayerCardsAndMoves();
    };
  });
  $('btn-pause').textContent = state.clocks.paused ? '▶ Resume' : '⏸ Pause';
  $('link-lichess').href = state.lichess_url || 'https://lichess.org/analysis';
  renderLoopCountdown();
}

function renderLoopCountdown() {
  const chip = $('chip-countdown');
  if (!chip || !state) return;
  const lp = state.loop || {};
  const ls = state.loop_state || state.phase;
  if (ls === 'game_over') {
    chip.textContent = '🏁 Game Over';
  } else if (ls === 'paused') {
    chip.textContent = lp.pause_reason?.includes('Camera') ? '📷 Camera Lost (Paused)' : '⏸ Paused';
  } else if (!lp.enabled) {
    chip.textContent = '⏱ Auto-Check Paused';
  } else if (lp.checking) {
    chip.textContent = '🔎 Detecting move...';
  } else if (lp.is_moving || lp.pending_retry) {
    chip.textContent = '✋ Motion seen — waiting to settle...';
  } else if (lp.castling_hold) {
    chip.textContent = '♜ Verifying castling...';
  } else {
    chip.textContent = `🟢 Auto-Tracking (${(lp.countdown_sec ?? lp.interval_sec ?? 5).toFixed(0)}s)`;
  }
}

function renderAll() {
  renderSidebar();
  renderTopbar();
  renderBoardAndStage();
  renderPlayerCardsAndMoves();
}

function handleStateUpdate(newState, eventTag = null) {
  const prevState = state;
  const prevPly = prevState ? prevState.moves.length : 0;
  const prevFen = prevState ? prevState.fen : null;
  state = newState;
  const newMoveCommitted = state.moves.length > prevPly && prevState !== null;
  const lastMoveObj = state.moves.length > 0 ? state.moves[state.moves.length - 1] : null;

  if (state.moves.length > lastSoundPly && prevState !== null) {
    if (state.phase === 'game_over') sound.gameOver();
    else if (state.is_check) sound.check();
    else if (lastMoveObj?.san?.includes('x')) sound.capture();
    else sound.move();
  }
  lastSoundPly = state.moves.length;

  if (state.pending_ai_underpromotion && eventTag !== 'ai_promo_shown') {
    const pChar = state.pending_ai_underpromotion.slice(-1);
    const pName = { r: 'Rook', b: 'Bishop', n: 'Knight' }[pChar] || 'Piece';
    const toSq = state.pending_ai_underpromotion.slice(2, 4);
    showModal('Confirm AI Under-Promotion', `<p class="muted">The AI promoted to a <strong>${pName}</strong> on <strong>${toSq}</strong>. Confirm once you have placed the ${pName} on your physical board.</p>`, [
      { label: `✓ Confirm ${pName} Placed`, cls: 'primary', onClick: () => api('/api/loop/confirm-ai-promotion', 'POST').then((r) => handleStateUpdate(r.state)) },
    ]);
  }
  if (state.phase === 'promotion_prompt' && eventTag !== 'promo_shown') {
    showModal('Choose Promotion Piece', '<p class="muted">Select the piece you promoted your pawn to:</p>', [
      { label: '♛ Queen', cls: 'primary', onClick: () => api('/api/game/promotion', 'POST', { piece: 'q' }).then((r) => handleStateUpdate(r.state)) },
      { label: '♜ Rook', onClick: () => api('/api/game/promotion', 'POST', { piece: 'r' }).then((r) => handleStateUpdate(r.state)) },
      { label: '♝ Bishop', onClick: () => api('/api/game/promotion', 'POST', { piece: 'b' }).then((r) => handleStateUpdate(r.state)) },
      { label: '♞ Knight', onClick: () => api('/api/game/promotion', 'POST', { piece: 'n' }).then((r) => handleStateUpdate(r.state)) },
    ]);
  }
  renderAll();

  // Trigger piece flight + capture ("killing") explosion FX on committed moves
  if (newMoveCommitted && lastMoveObj && reviewPly === null && activeView === 'play') {
    const mKey = `${lastMoveObj.ply}:${lastMoveObj.uci}`;
    if (mKey !== lastAnimatedMoveKey) {
      lastAnimatedMoveKey = mKey;
      const startFen = state.moves.length >= 2
        ? state.moves[state.moves.length - 2].fen
        : (prevFen || 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');
      triggerBoardMoveAndKillFX(startFen, state.fen, lastMoveObj.uci, lastMoveObj.san, false);
    }
  }

  // Also animate Stockfish's newly announced reply preview (and capture impact preview if AI captures!)
  if (state.pending_engine_move && state.phase === 'copy_engine_move' && reviewPly === null && activeView === 'play') {
    const prevKey = `${state.moves.length}:${state.pending_engine_move}`;
    if (prevKey !== lastAnimatedEnginePreview) {
      lastAnimatedEnginePreview = prevKey;
      triggerBoardMoveAndKillFX(state.fen, state.fen, state.pending_engine_move, state.pending_engine_move_text || '', true);
      if (state.pending_engine_capture) {
        sound.capture();
        const fxLayer = $('board-fx-layer');
        if (fxLayer) spawnKillExplosionFX(fxLayer, state.pending_engine_move.slice(2, 4), state.pending_engine_capture);
      } else {
        sound.move();
      }
    }
  }

  if (activeView === 'vision') refreshVisionPanel();
}

async function triggerCapture() {
  if (!state) return;
  try {
    let res;
    if (browserCamActive && browserVideo && browserVideo.videoWidth > 0) {
      const image_b64 = grabBrowserFrameBase64();
      res = await api('/api/loop/check-now', 'POST', { image_b64 });
    } else if (state.cv_vision?.bootstrapped) {
      res = await api('/api/loop/check-now', 'POST', {});
    } else {
      res = await api('/api/game/capture', 'POST');
    }
    if (res.state) handleStateUpdate(res.state);
    if (['illegal', 'ambiguous', 'low_confidence', 'mismatch', 'blocked', 'uncalibrated', 'unbootstrapped', 'no_frame', 'uncertain', 'wrong_move', 'paused'].includes(res.status)) {
      sound.warn();
      toast(res.message, ['illegal', 'blocked', 'wrong_move'].includes(res.status) ? 'error' : 'warn');
    } else if (['ok', 'move', 'engine_move_verified'].includes(res.status)) {
      toast(res.message, 'ok');
    } else if (['none', 'moving', 'castling_wait', 'busy'].includes(res.status)) {
      toast(res.message, 'info');
    }
  } catch (e) {
    toast(e.message, 'error');
  }
}

// ---------------- Browser Camera (button-gated) + ChessVision Helpers ----------------
let browserStream = null;
let browserVideo = null;
let browserCamActive = false;
let browserStillTimer = null;
let browserAutoStill = false;
const browserWorkCanvas = document.createElement('canvas');
const browserWorkCtx = browserWorkCanvas.getContext('2d');
let snappedQuads = null;
let snappedScore = null;

async function requestBrowserCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return { ok: false, message: 'Browser camera API unavailable. Open ChessCV via http://localhost or HTTPS.' };
  }
  try {
    if (browserStream) {
      browserStream.getTracks().forEach((t) => t.stop());
    }
    browserStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
      audio: false,
    });
    if (!browserVideo) {
      browserVideo = document.createElement('video');
      browserVideo.muted = true;
      browserVideo.playsInline = true;
    }
    browserVideo.srcObject = browserStream;
    await browserVideo.play();
    browserCamActive = true;
    return {
      ok: true,
      width: browserVideo.videoWidth || 1280,
      height: browserVideo.videoHeight || 720,
      message: `Browser camera active (${browserVideo.videoWidth}×${browserVideo.videoHeight}).`,
    };
  } catch (err) {
    browserCamActive = false;
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return { ok: false, message: 'Camera permission was denied. Allow camera access in your browser address bar and try again.' };
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return { ok: false, message: 'No camera was found on this device. Connect a USB webcam or use Mock Camera.' };
    }
    return { ok: false, message: `Camera unavailable (${err.name || 'Error'}): ${err.message || 'check device settings.'}` };
  }
}

function stopBrowserCamera() {
  if (browserStillTimer) { clearInterval(browserStillTimer); browserStillTimer = null; }
  browserAutoStill = false;
  if (browserStream) {
    browserStream.getTracks().forEach((t) => t.stop());
    browserStream = null;
  }
  browserCamActive = false;
}

function grabBrowserFrameBase64(quality = 0.85) {
  if (!browserCamActive || !browserVideo || !browserVideo.videoWidth) return null;
  browserWorkCanvas.width = browserVideo.videoWidth;
  browserWorkCanvas.height = browserVideo.videoHeight;
  browserWorkCtx.drawImage(browserVideo, 0, 0);
  return browserWorkCanvas.toDataURL('image/jpeg', quality);
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawClayPieceOverlays(ctx, pieces, quads, compact = false) {
  if (Array.isArray(quads)) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 212, 0, 0.74)';
    ctx.lineWidth = compact ? 1.2 : 1.5;
    for (const q of quads) {
      ctx.beginPath();
      q.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
  }
  if (!Array.isArray(pieces)) return;
  // Sort back-to-front by bottom y1 (painter's depth order) so front pieces cleanly layer in front of overlapped back pieces
  const ordered = [...pieces]
    .filter((p) => Array.isArray(p.box) && p.box.length === 4)
    .sort((a, b) => a.box[3] - b.box[3]);

  const placedPills = [];
  const pillsOverlap = (a, b) => !(a.x + a.w + 3 < b.x || b.x + b.w + 3 < a.x || a.y + a.h + 2 < b.y || b.y + b.h + 2 < a.y);

  for (const p of ordered) {
    const [x0, y0, x1, y1] = p.box;
    const w = Math.max(8, x1 - x0);
    const h = Math.max(8, y1 - y0);
    const src = p.source || p.state || 'seen';
    const isBehind = Boolean(p.occluded_by) || String(p.state || '').startsWith('behind ');
    const isDetected = src === 'detected' || src.startsWith('seen');
    const isFromGame = src === 'from game state' || src.startsWith('hidden') || isBehind;
    const isBase = src === 'base only';
    const strokeCol = isDetected
      ? (p.color === 'black' ? '#4db8ff' : '#2ee66b')
      : isBase
        ? '#f5b651'
        : isFromGame
          ? '#c7b8ff'
          : '#ff4d6d';
    const pillBg = isDetected
      ? (p.color === 'black' ? 'rgba(205, 236, 255, 0.94)' : 'rgba(191, 240, 219, 0.94)')
      : isBase
        ? 'rgba(255, 228, 181, 0.94)'
        : isFromGame
          ? 'rgba(227, 220, 248, 0.93)'
          : 'rgba(255, 200, 208, 0.95)';
    const pillInk = isDetected
      ? (p.color === 'black' ? '#0e3a5d' : '#144d39')
      : isBase
        ? '#5b3b05'
        : isFromGame
          ? '#3b2e63'
          : '#691423';

    ctx.save();
    ctx.shadowColor = 'rgba(30, 22, 54, 0.30)';
    ctx.shadowBlur = compact ? 3 : 7;
    ctx.shadowOffsetX = 1;
    ctx.shadowOffsetY = 2;
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = compact ? 1.9 : 2.3;
    if (isBehind && !isDetected) {
      ctx.setLineDash([5, 4]);
    }
    drawRoundedRect(ctx, x0, y0, w, h, 8);
    ctx.stroke();
    ctx.setLineDash([]);

    if (Array.isArray(p.base_px) && p.base_px.length === 2) {
      ctx.fillStyle = '#ffd400';
      ctx.beginPath();
      ctx.arc(p.base_px[0], p.base_px[1], compact ? 2.8 : 3.8, 0, Math.PI * 2);
      ctx.fill();
    }

    const sqPrefix = p.square ? `${p.square}:` : '';
    const confTxt = (p.source === 'detected' && p.confidence != null) ? ` ${Math.round(p.confidence * 100)}%` : '';
    const occTag = p.occluded_by && !isDetected ? `↖${p.occluded_by}` : 'mem';
    const shortSt = p.source === 'from game state' ? occTag : (p.source === 'detected' ? confTxt.trim() : src);
    const label = compact ? `${sqPrefix}${p.name}` : `${sqPrefix}${p.name}${shortSt ? ` · ${shortSt}` : ''}`;
    ctx.font = compact ? '800 10.5px system-ui, sans-serif' : '700 11px system-ui, sans-serif';
    const tw = ctx.measureText(label).width + 9;
    const th = compact ? 15 : 17;

    // Stagger pill placement if an overlapping piece already placed a label right here
    let px = x0;
    let py = Math.max(2, y0 - th - 2);
    const candidateOffsets = [
      [0, 0],
      [0, -th - 3],
      [Math.min(22, w * 0.35), -th - 3],
      [-16, 4],
      [w - tw, 3],
    ];
    for (const [dx, dy] of candidateOffsets) {
      const boxCand = {
        x: Math.max(2, px + dx),
        y: Math.max(2, py + dy),
        w: tw,
        h: th,
      };
      if (!placedPills.some((other) => pillsOverlap(boxCand, other))) {
        px = boxCand.x;
        py = boxCand.y;
        break;
      }
    }
    placedPills.push({ x: px, y: py, w: tw, h: th });

    ctx.fillStyle = pillBg;
    drawRoundedRect(ctx, px, py, tw, th, 7);
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.fillStyle = pillInk;
    ctx.fillText(label, px + 4.5, py + (compact ? 11 : 12));
    ctx.restore();
  }
}

let playCamImg = null;
function getActivePieceOverlays() {
  if (!state) return [];
  if (state.detected_pieces && state.detected_pieces.length) return state.detected_pieces;
  if (state.cv_pieces && state.cv_pieces.length) return state.cv_pieces;
  if (state.uncalibrated_pieces && state.uncalibrated_pieces.length) return state.uncalibrated_pieces;
  return [];
}

function updatePlayCamSummary() {
  const el = $('play-piece-summary');
  const sideEl = $('play-side-summary');
  const swBtn = $('btn-switch-side');
  if (sideEl && state) {
    const myCol = state.player_color === 'white' ? 'White (Cream)' : 'Black (Brown)';
    const sfCol = state.player_color === 'white' ? 'Black' : 'White';
    const nearCol = state.cv_vision?.near_color;
    const camTag = nearCol ? ` · Near: ${nearCol[0].toUpperCase() + nearCol.slice(1)}` : '';
    sideEl.textContent = `You: ${myCol} vs SF: ${sfCol}${camTag}`;
  }
  if (swBtn && state) {
    const other = state.player_color === 'white' ? 'Black' : 'White';
    swBtn.textContent = `⇄ Play ${other}`;
  }
  if (!el || !state) return;
  const pc = state.piece_counts;
  const pm = state.piece_memory;
  const memTag = pm && (pm.remembered_pieces > 0 || pm.known_empty_squares > 0)
    ? ` · Mem ${pm.remembered_pieces}p/${pm.known_empty_squares}e`
    : '';
  if (pc && pc.expected_total > 0) {
    el.textContent = `W ${pc.confirmed_white}/${pc.expected_white} · B ${pc.confirmed_black}/${pc.expected_black}${memTag}`;
    return;
  }
  const list = getActivePieceOverlays();
  if (!list.length) {
    el.textContent = state.cv_vision?.calibrated ? 'Auto-syncing...' : 'Auto-locking...';
    return;
  }
  const seenN = list.filter((p) => (p.state || '').startsWith('seen') || p.source === 'detected').length;
  el.textContent = `${seenN}/${list.length} tracked`;
}

function drawPlayMiniCamera() {
  const c = $('play-cam-canvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  if (browserCamActive && browserVideo && browserVideo.videoWidth > 0) {
    c.width = browserVideo.videoWidth;
    c.height = browserVideo.videoHeight;
    ctx.drawImage(browserVideo, 0, 0);
  } else if (playCamImg) {
    c.width = playCamImg.naturalWidth || 640;
    c.height = playCamImg.naturalHeight || 360;
    ctx.drawImage(playCamImg, 0, 0);
  } else {
    ctx.fillStyle = '#1d1b2c';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = '#c5bedd';
    ctx.font = '700 14px system-ui, sans-serif';
    ctx.fillText('Connecting to USB camera feed...', 20, 40);
  }
  drawClayPieceOverlays(ctx, getActivePieceOverlays(), state?.cv_vision?.quads || null, true);
}

function stopVisionTimer() {
  if (visionTimer) { clearInterval(visionTimer); visionTimer = null; }
}

async function switchView(view) {
  activeView = view;
  stopVisionTimer();
  renderSidebar();
  const isPlay = view === 'play';
  $('view-play').classList.toggle('hidden', !isPlay);
  $('view-panel').classList.toggle('hidden', isPlay);
  if (isPlay) return renderBoardAndStage();

  const p = $('view-panel');
  if (view === 'new_game') renderNewGamePanel(p);
  else if (view === 'players') await renderPlayersPanel(p);
  else if (view === 'stats') await renderStatsPanel(p);
  else if (view === 'history') await renderHistoryPanel(p);
  else if (view === 'engine') renderEnginePanel(p);
  else if (view === 'calibrate') await renderCalibratePanel(p);
  else if (view === 'vision') renderVisionPanel(p);
  else if (view === 'collect') await renderCollectPanel(p);
  else if (view === 'settings') renderSettingsPanel(p);
  else if (view === 'help') renderHelpPanel(p);
}

function renderNewGamePanel(p) {
  p.innerHTML = `<div class="clay-card">
    <h2 style="margin-top:0">New Game</h2>
    <div style="display:grid;gap:14px">
      <label><strong>Your Colour</strong>
        <select id="ng-color" class="clay-select" style="margin-top:6px">
          <option value="white">White</option><option value="black">Black</option><option value="random">Random</option>
        </select>
      </label>
      <label><strong>Time Control</strong>
        <select id="ng-tc" class="clay-select" style="margin-top:6px">
          ${TIME_PRESETS.map((t) => `<option value="${t.id}" ${t.id === 'rapid_10_0' ? 'selected' : ''}>${t.label}</option>`).join('')}
          <option value="custom">Custom...</option>
        </select>
      </label>
      <div id="ng-custom-row" class="row hidden">
        <label style="flex:1">Minutes<input id="ng-min" type="number" class="clay-input" value="10" min="0" max="180"/></label>
        <label style="flex:1">Increment (s)<input id="ng-inc" type="number" class="clay-input" value="5" min="0" max="120"/></label>
      </div>
      <label><strong>Stockfish Skill: <span id="ng-sk-lbl">${getSkillLabel(state.engine.skill_level)} (${state.engine.skill_level})</span></strong>
        <input id="ng-skill" type="range" min="0" max="20" value="${state.engine.skill_level}" style="width:100%;margin-top:8px"/>
      </label>
      <button id="ng-start" class="clay-btn primary">Start Game</button>
    </div>
  </div>`;
  $('ng-tc').onchange = () => $('ng-custom-row').classList.toggle('hidden', $('ng-tc').value !== 'custom');
  $('ng-skill').oninput = () => $('ng-sk-lbl').textContent = `${getSkillLabel(+$('ng-skill').value)} (${$('ng-skill').value})`;
  $('ng-start').onclick = async () => {
    const tcId = $('ng-tc').value;
    let tc = TIME_PRESETS.find((t) => t.id === tcId);
    tc = tc ? { preset: tc.id, minutes: tc.minutes, increment: tc.increment, enabled: tc.enabled }
      : { preset: 'custom', minutes: +$('ng-min').value, increment: +$('ng-inc').value, enabled: true };
    const color = $('ng-color').value;
    const st = await api('/api/game/new', 'POST', {
      user_id: state.user?.id,
      color,
      time_control: tc,
      engine: { ...state.engine, skill_level: +$('ng-skill').value },
    });
    flipped = st.player_color === 'black';
    reviewPly = null;
    handleStateUpdate(st);
    toast('New game started!', 'ok');
    switchView('play');
  };
}

async function renderPlayersPanel(p) {
  const users = await api('/api/users');
  p.innerHTML = `<div class="clay-card">
    <h2 style="margin-top:0">Player Profiles</h2>
    <div class="table-list" style="margin-bottom:16px">
      ${users.map((u) => `<div class="list-row" data-uid="${u.id}">
        <span class="row"><span class="avatar" style="background:${u.avatar_color}">${u.name[0].toUpperCase()}</span><span>${u.name}</span></span>
        <span>${state.user?.id === u.id ? 'Active ✓' : 'Switch'}</span>
      </div>`).join('')}
    </div>
    <h3>Add User</h3>
    <div class="row">
      <input id="new-user-name" class="clay-input" style="flex:1" placeholder="Player name"/>
      <input id="new-user-color" type="color" value="#7c6cf0" style="height:40px;width:48px;border:none;border-radius:12px"/>
      <button id="btn-add-user" class="clay-btn primary">Add</button>
    </div>
  </div>`;
  p.querySelectorAll('[data-uid]').forEach((row) => {
    row.onclick = async () => {
      const st = await api(`/api/users/${row.dataset.uid}/switch`, 'POST');
      handleStateUpdate(st);
      toast(`Switched to ${st.user.name}`, 'ok');
      renderPlayersPanel(p);
    };
  });
  $('btn-add-user').onclick = async () => {
    const name = $('new-user-name').value.trim();
    if (!name) return;
    try {
      await api('/api/users', 'POST', { name, avatar_color: $('new-user-color').value });
      state = await api('/api/state');
      renderAll();
      toast(`Created profile ${name}`, 'ok');
      renderPlayersPanel(p);
    } catch (e) { toast(e.message, 'error'); }
  };
}

async function renderStatsPanel(p) {
  const uid = state.user?.id || 1;
  const st = await api(`/api/users/${uid}/stats`);
  const pts = st.trend.map((d, i) => {
    const x = st.trend.length > 1 ? (i / (st.trend.length - 1)) * 280 + 10 : 150;
    const y = 90 - (d.win_rate / 100) * 76;
    return `${x},${y}`;
  }).join(' ');
  const chart = st.trend.length
    ? `<svg viewBox="0 0 300 100" style="width:100%;max-height:140px"><polyline fill="none" stroke="var(--primary)" stroke-width="4" stroke-linecap="round" points="${pts}"/>${st.trend.map((d, i) => {
        const x = st.trend.length > 1 ? (i / (st.trend.length - 1)) * 280 + 10 : 150;
        const y = 90 - (d.win_rate / 100) * 76;
        return `<circle cx="${x}" cy="${y}" r="4" fill="var(--accent)"/>`;
      }).join('')}</svg>`
    : `<p class="muted">Play a game to see your win-rate trend.</p>`;

  p.innerHTML = `<div class="clay-card">
    <h2 style="margin-top:0">Stats — ${state.user?.name || 'Player'}</h2>
    <div class="stat-grid">
      <div class="stat-tile"><div class="stat-val">${st.games}</div><div class="stat-lbl">Games</div></div>
      <div class="stat-tile"><div class="stat-val">${st.wins}</div><div class="stat-lbl">Wins</div></div>
      <div class="stat-tile"><div class="stat-val">${st.losses}</div><div class="stat-lbl">Losses</div></div>
      <div class="stat-tile"><div class="stat-val">${st.draws}</div><div class="stat-lbl">Draws</div></div>
      <div class="stat-tile"><div class="stat-val">${st.win_rate}%</div><div class="stat-lbl">Win Rate</div></div>
      <div class="stat-tile"><div class="stat-val">${st.streak}</div><div class="stat-lbl">Streak</div></div>
      <div class="stat-tile"><div class="stat-val">${st.avg_game_length}</div><div class="stat-lbl">Avg Plies</div></div>
    </div>
    <h3 style="margin-top:18px">Win-Rate Trend</h3>${chart}
    <h3>By Colour</h3>
    <div class="row">
      <span class="chip">White: ${st.by_color.white.win}W / ${st.by_color.white.loss}L / ${st.by_color.white.draw}D</span>
      <span class="chip">Black: ${st.by_color.black.win}W / ${st.by_color.black.loss}L / ${st.by_color.black.draw}D</span>
    </div>
    <h3>By Engine Level</h3>
    <div class="row">${Object.entries(st.by_level).map(([lvl, r]) => `<span class="chip">Lv.${lvl}: ${r.win}W/${r.loss}L/${r.draw}D</span>`).join('') || '<span class="muted">No games recorded yet.</span>'}</div>
  </div>`;
}

async function renderHistoryPanel(p) {
  const games = await api(`/api/games?user_id=${state.user?.id || 1}`);
  p.innerHTML = `<div class="clay-card">
    <h2 style="margin-top:0">Game History & Replay</h2>
    <div class="table-list">
      ${games.map((g) => `<div class="list-row" data-gid="${g.id}">
        <span>${g.played_at.slice(0, 10)} · vs Lv.${g.engine_level} · ${g.player_color}</span>
        <span>${g.result} (${g.outcome}) · ${Math.round(g.duration_sec)}s</span>
      </div>`).join('') || '<p class="muted">No finished games yet.</p>'}
    </div>
    <div id="replay-area" style="margin-top:14px"></div>
  </div>`;
  p.querySelectorAll('[data-gid]').forEach((row) => {
    row.onclick = async () => {
      const g = await api(`/api/games/${row.dataset.gid}`);
      let idx = 0;
      const area = $('replay-area');
      const drawReplay = () => {
        const fen = idx === 0 ? 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1' : g.moves[idx - 1].fen;
        const grid = parseFenBoard(fen);
        const cells = [];
        for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
          const sq = `${FILES[c]}${RANKS[r]}`;
          cells.push(`<div class="sq ${(r + c) % 2 === 0 ? 'light' : 'dark'}">${pieceSvg(grid[sq])}</div>`);
        }
        area.innerHTML = `<div class="board-wrap" style="max-width:340px;margin:auto"><div class="chess-grid">${cells.join('')}</div></div>
          <div class="row" style="justify-content:center;margin-top:10px">
            <button id="rp-prev" class="clay-btn sm">◀ Prev</button>
            <span class="chip">${idx} / ${g.moves.length} ${idx > 0 ? g.moves[idx - 1].san : 'Start'}</span>
            <button id="rp-next" class="clay-btn sm">Next ▶</button>
          </div>`;
        $('rp-prev').onclick = () => { idx = Math.max(0, idx - 1); drawReplay(); };
        $('rp-next').onclick = () => { idx = Math.min(g.moves.length, idx + 1); drawReplay(); };
      };
      drawReplay();
    };
  });
}

function renderEnginePanel(p) {
  const e = state.engine;
  p.innerHTML = `<div class="clay-card" style="display:grid;gap:14px">
    <h2 style="margin:0">Engine Settings ${e.available ? '' : '<span class="chip" style="color:var(--danger)">Stockfish not found</span>'}</h2>
    <label><strong>Skill Level: <span id="eng-sk-lbl">${e.skill_level} — ${getSkillLabel(e.skill_level)}</span></strong>
      <input id="eng-skill" type="range" min="0" max="20" value="${e.skill_level}" style="width:100%;margin-top:6px"/>
    </label>
    <label><strong>Move Time (sec)</strong>
      <input id="eng-time" type="number" step="0.1" min="0.05" max="10" class="clay-input" value="${e.move_time}"/>
    </label>
    <label><strong>Depth Cap (optional)</strong>
      <input id="eng-depth" type="number" min="1" max="30" class="clay-input" placeholder="No cap" value="${e.depth_cap ?? ''}"/>
    </label>
    <label class="row"><input id="eng-human" type="checkbox" ${e.human_like ? 'checked' : ''}/> <strong>Human-like Mode (UCI_Elo)</strong></label>
    <label><strong>Target Elo (1320–3190)</strong>
      <input id="eng-elo" type="number" min="1320" max="3190" class="clay-input" value="${e.target_elo}"/>
    </label>
    <label class="row"><input id="eng-eval" type="checkbox" ${e.eval_enabled ? 'checked' : ''}/> <strong>Show Evaluation Bar & Best Line</strong></label>
    <button id="eng-save" class="clay-btn primary">Apply Engine Settings</button>
  </div>`;
  $('eng-skill').oninput = () => $('eng-sk-lbl').textContent = `${$('eng-skill').value} — ${getSkillLabel(+$('eng-skill').value)}`;
  $('eng-eval').onchange = async () => handleStateUpdate(await api(`/api/engine/eval?enabled=${$('eng-eval').checked}`, 'POST'));
  $('eng-save').onclick = async () => {
    const depthRaw = $('eng-depth').value.trim();
    const st = await api('/api/engine/settings', 'POST', {
      skill_level: +$('eng-skill').value,
      move_time: +$('eng-time').value,
      depth_cap: depthRaw ? +depthRaw : null,
      human_like: $('eng-human').checked,
      target_elo: +$('eng-elo').value,
    });
    handleStateUpdate(st);
    toast('Engine settings updated.', 'ok');
  };
}

async function renderCalibratePanel(p) {
  const cams = await api('/api/camera/list?force=true').catch(() => ({ devices: [] }));
  const devs = cams.devices || [];
  calibPoints = [];
  snappedQuads = state.cv_vision?.quads || null;
  snappedScore = null;
  const CORNER_LABELS = ['a1', 'h1', 'h8', 'a8'];
  p.innerHTML = `<div class="clay-card" style="display:grid;gap:12px">
    <h2 style="margin:0">Calibrate 4 Board Corners</h2>
    <div class="row">
      <select id="cal-src" class="clay-select" style="flex:1;min-width:180px">
        <option value="usb" ${state.camera.source === 'usb' ? 'selected' : ''}>USB Webcam (auto)</option>
        ${devs.map((d) => `<option value="${d.index}" ${!d.selectable ? 'disabled' : ''} ${state.camera.source === String(d.index) ? 'selected' : ''}>${d.name} ${d.is_usb ? '(USB)' : `(${d.kind} — blocked)`}</option>`).join('')}
        <option value="mock" ${state.camera.source === 'mock' ? 'selected' : ''}>Mock Camera</option>
      </select>
      <button id="cal-use" class="clay-btn sm">Switch Source</button>
      <button id="cal-auto" class="clay-btn accent sm">✨ Auto-Detect</button>
      <button id="cal-allow-cam" class="clay-btn sm">📷 ${browserCamActive ? 'Browser Cam On' : 'Browser Cam'}</button>
    </div>
    <div id="cal-status" class="cv-status-bar">Click the 4 inner corners of the 8×8 checkerboard in any order (<span id="cal-cnt">0</span>/4). Orientation &amp; pieces are learned automatically.</div>
    <div class="cv-canvas-wrap"><canvas id="cal-canvas" class="calib-canvas" width="640" height="360"></canvas></div>
    <div class="row">
      <button id="cal-reset" class="clay-btn sm">Reset Corners</button>
      <button id="cal-confirm-grid" class="clay-btn primary sm" ${calibPoints.length === 4 ? '' : 'disabled'}>✓ Save Grid &amp; Start Tracking</button>
    </div>
  </div>`;

  const canvas = $('cal-canvas');
  const ctx = canvas.getContext('2d');
  const setStatus = (html) => { const el = $('cal-status'); if (el) el.innerHTML = html; };

  const drawCal = () => {
    if (browserCamActive && browserVideo && browserVideo.videoWidth > 0) {
      canvas.width = browserVideo.videoWidth;
      canvas.height = browserVideo.videoHeight;
      ctx.drawImage(browserVideo, 0, 0);
    } else if (calibImg) {
      canvas.width = calibImg.naturalWidth || 640;
      canvas.height = calibImg.naturalHeight || 360;
      ctx.drawImage(calibImg, 0, 0);
    } else {
      ctx.fillStyle = '#1d1b2c';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#c5bedd';
      ctx.font = '700 15px sans-serif';
      ctx.fillText('Press "Allow Browser Camera" or select a USB / Mock camera source.', 24, 46);
    }
    if (snappedQuads) {
      drawClayPieceOverlays(ctx, [], snappedQuads);
    }
    calibPoints.forEach(([x, y], i) => {
      ctx.fillStyle = '#f5b651';
      ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#1e1a2e'; ctx.font = 'bold 12px sans-serif';
      ctx.fillText(CORNER_LABELS[i] || String(i + 1), x - 8, y + 4);
    });
    if (calibPoints.length === 4) {
      ctx.strokeStyle = '#2ee66b'; ctx.lineWidth = 3;
      ctx.beginPath();
      calibPoints.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath(); ctx.stroke();
    }
    const cnt = $('cal-cnt');
    if (cnt) cnt.textContent = String(calibPoints.length);
  };

  const loadFrame = () => {
    if (browserCamActive) { drawCal(); return; }
    const img = new Image();
    img.onload = () => { calibImg = img; drawCal(); };
    img.src = `/api/camera/frame?t=${Date.now()}`;
  };
  loadFrame();

  $('cal-allow-cam').onclick = async () => {
    const r = await requestBrowserCamera();
    toast(r.message, r.ok ? 'ok' : 'error');
    setStatus(r.message);
    if (r.ok) {
      $('cal-allow-cam').textContent = '📷 Browser Camera On';
      drawCal();
    }
  };

  canvas.onclick = async (ev) => {
    if (calibPoints.length >= 4) return;
    const rect = canvas.getBoundingClientRect();
    calibPoints.push([
      (ev.clientX - rect.left) * (canvas.width / rect.width),
      (ev.clientY - rect.top) * (canvas.height / rect.height),
    ]);
    drawCal();
    if (calibPoints.length < 4) {
      setStatus(`Next corner: <strong>${CORNER_LABELS[calibPoints.length]}</strong> (${calibPoints.length}/4).`);
      return;
    }
    setStatus('Refining grid corners with checkerboard snap...');
    try {
      const image_b64 = browserCamActive ? grabBrowserFrameBase64() : null;
      const snap = await api('/api/vision/snap', 'POST', { corners: calibPoints, image_b64 });
      calibPoints = snap.corners;
      snappedQuads = snap.quads;
      snappedScore = snap.score;
      $('cal-confirm-grid').disabled = false;
      drawCal();
      setStatus(`Grid snapped (checker match <strong>${Math.round(snap.score * 100)}%</strong>). Inspect the yellow 8×8 grid, then press <strong>Confirm & Save Grid</strong>.`);
    } catch (err) {
      $('cal-confirm-grid').disabled = false;
      setStatus(`Could not auto-snap (${err.message}). You can still confirm these 4 corners or reset.`);
    }
  };

  $('cal-reset').onclick = () => {
    calibPoints = [];
    snappedQuads = null;
    snappedScore = null;
    $('cal-confirm-grid').disabled = true;
    setStatus('Click the 4 outer corners in order: <strong>a1 → h1 → h8 → a8</strong> (0/4).');
    loadFrame();
  };

  $('cal-use').onclick = async () => {
    stopBrowserCamera();
    $('cal-allow-cam').textContent = '📷 Allow Browser Camera';
    const r = await api('/api/camera/select', 'POST', { source: $('cal-src').value });
    state = await api('/api/state');
    renderTopbar();
    if (!r.ok && r.camera?.error) toast(r.camera.error, 'error');
    setTimeout(loadFrame, 450);
  };

  $('cal-auto').onclick = async () => {
    toast('Auto-detecting chessboard from USB feed...', 'info');
    const r = await api('/api/camera/auto-detect', 'POST');
    if (r.ok) {
      calibPoints = r.corners;
      $('cal-confirm-grid').disabled = false;
      drawCal();
      toast(`Locked board via ${r.method} (score ${Math.round(r.score * 100)}%)!`, 'ok');
      state = await api('/api/state');
      renderTopbar();
    } else toast(r.message, 'warn');
  };

  $('cal-confirm-grid').onclick = async () => {
    if (calibPoints.length !== 4) return toast('Click all 4 corners first.', 'warn');
    const r = await api('/api/vision/calibrate', 'POST', { corners: calibPoints });
    if (r.ok) {
      const image_b64 = browserCamActive ? grabBrowserFrameBase64() : null;
      const bRes = await api('/api/vision/bootstrap', 'POST', { image_b64 }).catch(() => null);
      if (bRes?.state) handleStateUpdate(bRes.state);
      else if (r.state) handleStateUpdate(r.state);
      flipped = state?.player_color === 'black';
      toast('Board calibrated & auto-tracking active!', 'ok');
      switchView('play');
    }
  };
}

let visionFeedMode = 'overlay';
function renderVisionPanel(p) {
  p.innerHTML = `<div class="clay-card" style="display:grid;gap:14px">
    <div class="row between">
      <h2 style="margin:0">Live Vision & Per-Piece Status</h2>
      <div class="row">
        <button id="vis-allow-cam" class="clay-btn sm">📷 ${browserCamActive ? 'Browser Cam On' : 'Allow Camera'}</button>
        <label class="chip" style="cursor:pointer"><input id="vis-auto-still" type="checkbox" ${browserAutoStill ? 'checked' : ''}/> Auto Read When Still</label>
        <button id="vis-cal" class="clay-btn sm">Calibrate</button>
        <button id="vis-quality" class="clay-btn sm">Check Quality</button>
        <button id="vis-detect-yolo" class="clay-btn accent sm">🔎 Detect 12-Class</button>
        <button id="vis-save-sample" class="clay-btn sm">💾 Save Test Frame</button>
        <button id="vis-retake" class="clay-btn primary sm">Read / Retake</button>
      </div>
    </div>
    <div id="vis-telemetry" class="row"></div>
    <div id="vis-quality-box" class="cv-status-bar hidden"></div>
    <div id="vis-disagree-box" class="cv-status-bar hidden"></div>
    <div class="row" style="align-items:flex-start">
      <div class="cv-canvas-wrap" style="flex:2;min-width:300px">
        <canvas id="vis-canvas" width="960" height="540"></canvas>
      </div>
      <div style="flex:1;min-width:220px">
        <strong>Per-Piece Status (<span id="vis-piece-cnt">0</span>)</strong>
        <div id="vis-pieces" class="piece-status-grid" style="margin-top:8px"></div>
      </div>
    </div>
    <div><strong>Detection Log</strong><div id="vis-log" class="log-box" style="margin-top:6px"></div></div>
  </div>`;

  const vCanvas = $('vis-canvas');
  const vCtx = vCanvas.getContext('2d');
  let usbImg = null;

  const drawVisionCanvas = () => {
    if (browserCamActive && browserVideo && browserVideo.videoWidth > 0) {
      vCanvas.width = browserVideo.videoWidth;
      vCanvas.height = browserVideo.videoHeight;
      vCtx.drawImage(browserVideo, 0, 0);
    } else if (usbImg) {
      vCanvas.width = usbImg.naturalWidth || 960;
      vCanvas.height = usbImg.naturalHeight || 540;
      vCtx.drawImage(usbImg, 0, 0);
    } else {
      vCtx.fillStyle = '#1d1b2c';
      vCtx.fillRect(0, 0, vCanvas.width, vCanvas.height);
      vCtx.fillStyle = '#c5bedd';
      vCtx.font = '700 15px sans-serif';
      vCtx.fillText('Press "Allow Camera" or calibrate your USB camera to inspect pieces.', 24, 46);
    }
    drawClayPieceOverlays(
      vCtx,
      (state?.detected_pieces && state.detected_pieces.length) ? state.detected_pieces : (state?.cv_pieces || []),
      state?.cv_vision?.quads || null,
    );
  };

  $('vis-allow-cam').onclick = async () => {
    const r = await requestBrowserCamera();
    toast(r.message, r.ok ? 'ok' : 'error');
    if (r.ok) {
      $('vis-allow-cam').textContent = '📷 Browser Cam On';
      drawVisionCanvas();
    }
  };

  $('vis-auto-still').onchange = () => {
    browserAutoStill = $('vis-auto-still').checked;
    if (browserStillTimer) { clearInterval(browserStillTimer); browserStillTimer = null; }
    if (browserAutoStill) {
      browserStillTimer = setInterval(async () => {
        if (!state?.cv_vision?.bootstrapped) return;
        const image_b64 = browserCamActive ? grabBrowserFrameBase64(0.75) : null;
        try {
          const res = await api('/api/vision/frame', 'POST', { image_b64, check_stillness: true, trigger_infer: false });
          if (res.state) handleStateUpdate(res.state);
          if (['wrong_move', 'uncertain'].includes(res.status)) {
            sound.warn();
            toast(res.message, res.status === 'wrong_move' ? 'error' : 'warn');
          } else if (['move', 'engine_move_verified'].includes(res.status)) {
            toast(res.message, 'ok');
          }
        } catch (_) {}
      }, 450);
    }
  };

  $('vis-cal').onclick = () => switchView('calibrate');
  $('vis-quality').onclick = async () => {
    const image_b64 = browserCamActive ? grabBrowserFrameBase64(0.9) : null;
    try {
      const q = await api('/api/vision/quality', 'POST', { image_b64 });
      state = await api('/api/state');
      refreshVisionPanel();
      toast(q.ok ? 'Setup quality looks good!' : (q.warnings?.[0] || 'Check camera setup.'), q.ok ? 'ok' : 'warn');
    } catch (err) {
      toast(err.message, 'error');
    }
  };
  $('vis-detect-yolo').onclick = async () => {
    const image_b64 = browserCamActive ? grabBrowserFrameBase64(0.92) : null;
    try {
      const r = await api('/api/vision/detect-pieces', 'POST', { image_b64 });
      if (r.state) state = r.state;
      refreshVisionPanel();
      drawVisionCanvas();
      if (r.ok) {
        const dCnt = (r.pieces || []).filter((x) => x.source === 'detected').length;
        const gCnt = (r.pieces || []).filter((x) => x.source === 'from game state').length;
        const xCnt = (r.disagreements || []).length;
        toast(`12-class: ${dCnt} detected, ${gCnt} from game state, ${xCnt} disagreements (${r.latency_ms}ms)`, xCnt ? 'warn' : 'ok');
      } else {
        toast(r.skip_reason || r.message || 'Detection skipped.', 'warn');
      }
    } catch (err) {
      toast(err.message, 'error');
    }
  };
  $('vis-save-sample').onclick = async () => {
    const image_b64 = browserCamActive ? grabBrowserFrameBase64(0.95) : null;
    try {
      const r = await api('/api/vision/save-sample', 'POST', { image_b64 });
      toast(`Saved frame #${r.sample_count} to ${r.session_id}`, 'ok');
    } catch (err) {
      toast(err.message, 'error');
    }
  };
  $('vis-retake').onclick = async () => {
    await triggerCapture();
    drawVisionCanvas();
  };

  refreshVisionPanel();
  visionTimer = setInterval(() => {
    if (browserCamActive) {
      drawVisionCanvas();
    } else {
      const img = new Image();
      img.onload = () => { usbImg = img; drawVisionCanvas(); };
      img.src = `/api/camera/frame?t=${Date.now()}`;
    }
  }, 450);
}

function refreshVisionPanel() {
  const tel = $('vis-telemetry');
  if (tel && state) {
    const cv = state.cv_vision || {};
    tel.innerHTML = [
      `<span class="chip">${cv.calibrated ? '✅ Grid Calibrated' : '⚠️ Grid Uncalibrated'}</span>`,
      `<span class="chip">${cv.bootstrapped ? '✅ Position Learned' : '⚠️ Learn Position'}</span>`,
      cv.visible_squares != null ? `<span class="chip">Visible: ${cv.visible_squares}/64 (${cv.hidden_squares} hidden)</span>` : '',
      cv.last_status ? `<span class="chip">Last: ${cv.last_status}${cv.last_margin != null ? ` (margin ${cv.last_margin})` : ''}</span>` : '',
      `<span class="chip">${cv.still === false ? '✋ Motion Detected' : '🟢 Board Still'}</span>`,
      `<span class="chip">${state.yolo_available ? `🧠 YOLO26s (${state.yolo_imgsz || 960}px)` : '🧠 No YOLO weights'}</span>`,
    ].filter(Boolean).join('');
  }
  const db = $('vis-disagree-box');
  if (db && state) {
    const ds = state.disagreements || [];
    if (!ds.length) {
      db.classList.add('hidden');
    } else {
      db.classList.remove('hidden');
      db.innerHTML = `<div class="row between" style="align-items:flex-start">
        <div><strong>⚠️ Camera &amp; Game Disagree (${ds.length} square${ds.length > 1 ? 's' : ''})</strong> — ${ds.slice(0, 6).map((d) => d.message).join(' • ')}</div>
        <div class="row" style="gap:6px">
          <button id="vis-sync-cam" class="clay-btn primary sm">✓ Sync Board to Camera</button>
          <button id="vis-keep-game" class="clay-btn sm">I'll Fix Physical Board</button>
        </div>
      </div>`;
      $('vis-sync-cam').onclick = async () => {
        const r = await api('/api/vision/resolve-disagreement', 'POST', { action: 'sync_from_camera' });
        if (r.state) handleStateUpdate(r.state);
        refreshVisionPanel();
        toast(r.message || 'Synced board to camera!', r.ok ? 'ok' : 'warn');
      };
      $('vis-keep-game').onclick = async () => {
        const r = await api('/api/vision/resolve-disagreement', 'POST', { action: 'keep_game' });
        if (r.state) state = r.state;
        refreshVisionPanel();
        toast(r.message, 'info');
      };
    }
  }
  const qb = $('vis-quality-box');
  if (qb && state) {
    const q = state.cv_quality;
    if (!q) {
      qb.classList.add('hidden');
    } else {
      qb.classList.remove('hidden');
      const metrics = `Near sharpness: ${q.blur_near} · Far sharpness: ${q.blur_far} · Glare: ${(q.glare_fraction * 100).toFixed(1)}% · Hidden: ${q.hidden_squares}${q.drift_px != null ? ` · Drift: ${q.drift_px}px` : ''}`;
      qb.innerHTML = q.warnings && q.warnings.length
        ? `<strong>⚠️ Setup Warnings:</strong> ${q.warnings.join(' • ')}<div class="muted" style="margin-top:4px">${metrics}</div>`
        : `<strong>✅ Setup Quality OK</strong> — <span class="muted">${metrics}</span>`;
    }
  }
  const pc = $('vis-pieces');
  if (pc && state) {
    const list = (state.detected_pieces && state.detected_pieces.length)
      ? state.detected_pieces
      : (state.cv_pieces && state.cv_pieces.length ? state.cv_pieces : (state.pieces || []));
    if ($('vis-piece-cnt')) $('vis-piece-cnt').textContent = String(list.length);
    pc.innerHTML = list.map((p) => {
      const st = p.source || p.state || 'seen';
      const cls = st === 'detected' || st.startsWith('seen')
        ? 'st-seen'
        : st === 'from game state'
          ? 'st-game'
          : st === 'disagreement' || st === 'unexpected'
            ? 'st-disagree'
            : st === 'base only'
              ? 'st-base'
              : st.startsWith('hidden')
                ? 'st-hidden'
                : 'st-check';
      const idTag = p.piece_id ? `<span class="muted">${p.piece_id}</span> ` : '';
      const label = p.name || `${p.color?.[0] || ''}${p.piece_type || '?'}`;
      const conf = p.confidence != null ? ` ${Math.round(p.confidence * 100)}%` : '';
      const dist = p.body_dist != null ? ` · d=${p.body_dist}` : '';
      return `<div class="piece-status-card ${cls}">
        <span>${idTag}${label} <span class="muted">${p.square}</span></span>
        <span class="ps-badge">${st}${conf}${dist}</span>
      </div>`;
    }).join('') || '<span class="muted">Press "Detect 12-Class" or "Read / Retake" to inspect every piece.</span>';
  }
  const log = $('vis-log');
  if (log && state) {
    log.innerHTML = (state.detection_log || []).map((e) => `<div>[${e.time}] ${e.message}</div>`).join('') || '<span class="muted">No events yet.</span>';
  }
}

function renderSettingsPanel(p) {
  const html = document.documentElement;
  const lp = state?.loop || { interval_sec: 5, enabled: true };
  p.innerHTML = `<div class="clay-card" style="display:grid;gap:14px">
    <h2 style="margin:0">Settings</h2>
    <label class="row"><input id="set-sound" type="checkbox" ${sound.enabled ? 'checked' : ''}/> <strong>Sound Effects</strong></label>
    <label class="row"><input id="set-loop-enabled" type="checkbox" ${lp.enabled !== false ? 'checked' : ''}/> <strong>Automatic 5-Second Board Check</strong></label>
    <label><strong>Check Interval (seconds)</strong>
      <div class="row" style="margin-top:6px">
        <input id="set-loop-interval" type="number" class="clay-input" style="width:110px" min="1" max="60" step="0.5" value="${lp.interval_sec ?? 5}"/>
        <button id="set-loop-save" class="clay-btn primary sm">Save Interval</button>
      </div>
    </label>
    <label><strong>Board Style</strong>
      <select id="set-board" class="clay-select" style="margin-top:6px">
        <option value="lavender" ${html.dataset.board === 'lavender' ? 'selected' : ''}>Soft Lavender</option>
        <option value="cream" ${html.dataset.board === 'cream' ? 'selected' : ''}>Warm Cream</option>
        <option value="sage" ${html.dataset.board === 'sage' ? 'selected' : ''}>Mint Sage</option>
      </select>
    </label>
    <div class="row">
      <button id="set-theme" class="clay-btn sm">Toggle Light / Dark Clay</button>
      <a href="/api/data/export" download="chesscv_backup.json" class="clay-btn sm" style="text-decoration:none">Export Data JSON</a>
      <label class="clay-btn sm">Import JSON<input id="set-import" type="file" accept=".json" class="hidden"/></label>
    </div>
  </div>`;
  $('set-sound').onchange = () => { sound.enabled = $('set-sound').checked; };
  $('set-loop-enabled').onchange = async () => {
    const st = await api('/api/loop/settings', 'POST', { enabled: $('set-loop-enabled').checked });
    handleStateUpdate(st);
  };
  $('set-loop-save').onclick = async () => {
    const val = parseFloat($('set-loop-interval').value);
    if (!Number.isFinite(val) || val < 1) return toast('Interval must be at least 1 second.', 'warn');
    const st = await api('/api/loop/settings', 'POST', { interval_sec: val });
    handleStateUpdate(st);
    toast(`Check interval set to ${val}s`, 'ok');
  };
  $('set-board').onchange = () => { html.dataset.board = $('set-board').value; };
  $('set-theme').onclick = toggleTheme;
  $('set-import').onchange = async (ev) => {
    const f = ev.target.files?.[0];
    if (!f) return;
    const data = JSON.parse(await f.text());
    const r = await api('/api/data/import', 'POST', data);
    toast(`Imported ${r.users_added} users, ${r.games_added} games.`, 'ok');
    state = await api('/api/state');
    renderAll();
  };
}

// ---------------- Step 2: 12-Class YOLO Capture & Interactive Box Editor ----------------
const YOLO_CLASS_NAMES = [
  'white_pawn', 'white_knight', 'white_bishop', 'white_rook', 'white_queen', 'white_king',
  'black_pawn', 'black_knight', 'black_bishop', 'black_rook', 'black_queen', 'black_king',
];
let lblSample = null;
let lblBoxes = [];
let lblSel = -1;
let lblDrawMode = false;
let lblImg = null;
let lblDrag = null;

async function renderCollectPanel(p) {
  const [stats, samples] = await Promise.all([
    api('/api/dataset/stats').catch(() => ({ class_counts: {}, split_frames: {}, sessions: [], total_frames: 0, verified_frames: 0 })),
    api('/api/dataset/samples').catch(() => []),
  ]);
  const countsHtml = YOLO_CLASS_NAMES.map((c) => {
    const n = stats.class_counts?.[c] || 0;
    return `<div class="cls-count-pill"><span>${c.replace('white_', 'w_').replace('black_', 'b_')}</span><span>${n}</span></div>`;
  }).join('');
  const sampleRows = samples.slice(-40).reverse().map((s) => `
    <div class="list-row" data-ds-sid="${s.session_id}" data-ds-stem="${s.stem}">
      <span>${s.verified ? '✅' : '📝'} <strong>${s.stem}</strong> <span class="muted">(${s.session_id} · ${s.split})</span></span>
      <span class="chip">${s.box_count} boxes</span>
    </div>`).join('') || '<p class="muted">No samples yet.</p>';

  p.innerHTML = `<div class="clay-card" style="display:grid;gap:14px">
    <div class="row between">
      <h2 style="margin:0">Collect &amp; Label (12-Class YOLO Dataset)</h2>
      <span class="chip">Total: ${stats.total_frames || 0} · Verified: ${stats.verified_frames || 0} · train ${stats.split_frames?.train || 0} / val ${stats.split_frames?.val || 0} / test ${stats.split_frames?.test || 0}</span>
    </div>
    <div class="row">
      <input id="ds-session" class="clay-input" style="width:180px" value="usb_session_1" placeholder="Session ID"/>
      <select id="ds-split" class="clay-select" style="width:110px">
        <option value="train">train</option><option value="val">val</option><option value="test">test</option>
      </select>
      <input id="ds-fen" class="clay-input" style="flex:1;min-width:220px" value="${state?.fen || 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w KQkq - 0 1'}" placeholder="FEN matching physical board"/>
      <label class="chip" style="cursor:pointer"><input id="ds-hand" type="checkbox"/> Hand</label>
      <button id="ds-capture" class="clay-btn primary sm">📷 Capture USB Draft</button>
    </div>
    <div class="row" style="gap:6px">
      <button id="ds-fen-live" class="clay-btn sm">Use Live FEN</button>
      <button id="ds-fen-std" class="clay-btn sm">Std Start</button>
      <button id="ds-fen-phys" class="clay-btn sm">Physical (K=d1, Q=e1)</button>
      <button id="ds-fen-empty" class="clay-btn sm">Empty Board</button>
    </div>
    <div class="label-layout">
      <div class="cv-canvas-wrap">
        <canvas id="lbl-canvas" class="label-canvas" width="760" height="500"></canvas>
      </div>
      <div style="display:grid;gap:10px">
        <div id="lbl-info" class="cv-status-bar">Click a sample below or capture a fresh USB frame to inspect/correct every box.</div>
        <div class="row">
          <select id="lbl-cls" class="clay-select" style="flex:1">${YOLO_CLASS_NAMES.map((c, i) => `<option value="${i}">${i}: ${c}</option>`).join('')}</select>
          <button id="lbl-draw-toggle" class="clay-btn sm">+ Draw Box</button>
          <button id="lbl-del" class="clay-btn sm danger">🗑 Delete</button>
        </div>
        <button id="lbl-save" class="clay-btn primary" disabled>✓ Save &amp; Mark Verified</button>
        <strong>12-Class Example Counts</strong>
        <div class="cls-count-grid">${countsHtml}</div>
      </div>
    </div>
    <div><strong>Recorded Samples (split strictly by recording session)</strong><div class="table-list" style="max-height:200px;overflow-y:auto;margin-top:6px">${sampleRows}</div></div>
  </div>`;

  const canvas = $('lbl-canvas');
  const ctx = canvas.getContext('2d');
  const drawEditor = () => {
    if (!lblImg) {
      ctx.fillStyle = '#1d1b2c';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#c5bedd';
      ctx.font = '700 15px sans-serif';
      ctx.fillText('Select a sample or press "Capture USB Draft".', 24, 46);
      return;
    }
    canvas.width = lblImg.naturalWidth;
    canvas.height = lblImg.naturalHeight;
    ctx.drawImage(lblImg, 0, 0);
    lblBoxes.forEach((b, idx) => {
      const sel = idx === lblSel;
      const isW = b.class_id < 6;
      const col = sel ? '#ffd400' : (isW ? '#2ee66b' : '#ff6b6b');
      ctx.strokeStyle = col;
      ctx.lineWidth = sel ? 3 : 2;
      ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
      const short = (isW ? 'w' : 'b') + (b.class_name.includes('knight') ? 'N' : b.class_name.split('_')[1][0].toUpperCase());
      ctx.fillStyle = col;
      ctx.fillRect(b.x0, Math.max(0, b.y0 - 15), 26, 15);
      ctx.fillStyle = '#14111f';
      ctx.font = 'bold 11px sans-serif';
      ctx.fillText(short, b.x0 + 3, Math.max(11, b.y0 - 4));
      if (sel) {
        [[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]].forEach(([hx, hy]) => {
          ctx.fillStyle = '#ffd400';
          ctx.fillRect(hx - 5, hy - 5, 10, 10);
        });
      }
    });
  };
  const toImgCoords = (ev) => {
    const r = canvas.getBoundingClientRect();
    return [(ev.clientX - r.left) * (canvas.width / r.width), (ev.clientY - r.top) * (canvas.height / r.height)];
  };
  const loadSample = async (sid, stem) => {
    const s = await api(`/api/dataset/sample/${encodeURIComponent(sid)}/${encodeURIComponent(stem)}`);
    lblSample = s;
    lblBoxes = s.boxes.map((b) => ({ ...b }));
    lblSel = lblBoxes.length ? 0 : -1;
    if (lblSel >= 0) $('lbl-cls').value = String(lblBoxes[lblSel].class_id);
    $('lbl-save').disabled = false;
    $('lbl-info').textContent = `${s.session_id}/${s.stem} (${s.split}) · ${lblBoxes.length} boxes · ${s.verified ? 'Verified' : 'Draft — check every box'}`;
    const img = new Image();
    img.onload = () => { lblImg = img; drawEditor(); };
    img.src = `/api/dataset/image/${encodeURIComponent(sid)}/${encodeURIComponent(stem)}?t=${Date.now()}`;
  };

  canvas.onpointerdown = (ev) => {
    if (!lblSample) return;
    const [x, y] = toImgCoords(ev);
    if (lblDrawMode) {
      const cid = parseInt($('lbl-cls').value, 10);
      lblBoxes.push({ class_id: cid, class_name: YOLO_CLASS_NAMES[cid], x0: x, y0: y, x1: x + 2, y1: y + 2 });
      lblSel = lblBoxes.length - 1;
      lblDrag = { mode: 'new', sx: x, sy: y };
      drawEditor();
      return;
    }
    if (lblSel >= 0) {
      const b = lblBoxes[lblSel];
      const corners = [['nw', b.x0, b.y0], ['ne', b.x1, b.y0], ['se', b.x1, b.y1], ['sw', b.x0, b.y1]];
      for (const [tag, cx, cy] of corners) {
        if (Math.hypot(x - cx, y - cy) < 14) { lblDrag = { mode: tag }; return; }
      }
    }
    const hit = lblBoxes.findIndex((b) => x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1);
    lblSel = hit;
    if (hit >= 0) {
      $('lbl-cls').value = String(lblBoxes[hit].class_id);
      lblDrag = { mode: 'move', ox: x - lblBoxes[hit].x0, oy: y - lblBoxes[hit].y0, w: lblBoxes[hit].x1 - lblBoxes[hit].x0, h: lblBoxes[hit].y1 - lblBoxes[hit].y0 };
    }
    drawEditor();
  };
  canvas.onpointermove = (ev) => {
    if (!lblDrag || lblSel < 0) return;
    const [x, y] = toImgCoords(ev);
    const b = lblBoxes[lblSel];
    if (lblDrag.mode === 'move') {
      b.x0 = Math.max(0, x - lblDrag.ox); b.y0 = Math.max(0, y - lblDrag.oy);
      b.x1 = b.x0 + lblDrag.w; b.y1 = b.y0 + lblDrag.h;
    } else if (lblDrag.mode === 'new') {
      b.x0 = Math.min(lblDrag.sx, x); b.y0 = Math.min(lblDrag.sy, y);
      b.x1 = Math.max(lblDrag.sx, x); b.y1 = Math.max(lblDrag.sy, y);
    } else {
      if (lblDrag.mode.includes('w')) b.x0 = Math.min(x, b.x1 - 4);
      if (lblDrag.mode.includes('e')) b.x1 = Math.max(x, b.x0 + 4);
      if (lblDrag.mode.includes('n')) b.y0 = Math.min(y, b.y1 - 4);
      if (lblDrag.mode.includes('s')) b.y1 = Math.max(y, b.y0 + 4);
    }
    drawEditor();
  };
  canvas.onpointerup = () => { lblDrag = null; lblDrawMode = false; $('lbl-draw-toggle').textContent = '+ Draw Box'; };

  $('lbl-cls').onchange = () => {
    if (lblSel >= 0) {
      const cid = parseInt($('lbl-cls').value, 10);
      lblBoxes[lblSel].class_id = cid;
      lblBoxes[lblSel].class_name = YOLO_CLASS_NAMES[cid];
      drawEditor();
    }
  };
  $('lbl-draw-toggle').onclick = () => { lblDrawMode = !lblDrawMode; $('lbl-draw-toggle').textContent = lblDrawMode ? 'Cancel Draw' : '+ Draw Box'; };
  $('lbl-del').onclick = () => { if (lblSel >= 0) { lblBoxes.splice(lblSel, 1); lblSel = Math.min(lblSel, lblBoxes.length - 1); drawEditor(); } };
  $('lbl-save').onclick = async () => {
    if (!lblSample) return;
    await api(`/api/dataset/sample/${encodeURIComponent(lblSample.session_id)}/${encodeURIComponent(lblSample.stem)}`, 'PUT', { boxes: lblBoxes, verified: true });
    toast('Saved verified boxes & YOLO labels!', 'ok');
    renderCollectPanel(p);
  };
  $('ds-fen-live').onclick = () => { $('ds-fen').value = state?.fen || ''; };
  $('ds-fen-std').onclick = () => { $('ds-fen').value = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'; };
  $('ds-fen-phys').onclick = () => { $('ds-fen').value = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w KQkq - 0 1'; };
  $('ds-fen-empty').onclick = () => { $('ds-fen').value = '8/8/8/8/8/8/8/8 w - - 0 1'; };
  $('ds-capture').onclick = async () => {
    try {
      const image_b64 = browserCamActive ? grabBrowserFrameBase64(0.95) : null;
      const r = await api('/api/dataset/capture', 'POST', {
        session_id: $('ds-session').value.trim() || 'usb_session_1',
        split: $('ds-split').value,
        fen: $('ds-fen').value.trim(),
        has_hand: $('ds-hand').checked,
        image_b64,
      });
      toast(`Captured draft ${r.sample.stem} (${r.sample.boxes.length} draft boxes). Review & save!`, 'ok');
      await renderCollectPanel(p);
      await loadSample(r.sample.session_id, r.sample.stem);
    } catch (err) { toast(err.message, 'error'); }
  };
  p.querySelectorAll('[data-ds-sid]').forEach((row) => {
    row.onclick = () => loadSample(row.dataset.dsSid, row.dataset.dsStem);
  });
  drawEditor();
}

function renderHelpPanel(p) {
  p.innerHTML = `<div class="clay-card">
    <h2 style="margin-top:0">Shortcuts & About</h2>
    <ul style="line-height:1.9">
      <li><code>Space</code> / <code>Enter</code> — Capture board & verify move</li>
      <li><code>B</code> — Recalibrate baseline lighting & colours</li>
      <li><code>F</code> — Flip digital board</li>
      <li><code>P</code> — Pause / resume clocks</li>
      <li><code>U</code> — Undo last turn (with confirmation)</li>
      <li><code>Esc</code> — Close modal or return to live board</li>
    </ul>
    <p class="muted"><strong>ChessCV v1.0</strong> — Single-purpose physical chessboard vs. Stockfish AI powered by FastAPI, WebSockets, OpenCV, python-chess, SQLite, and a zero-CDN claymorphism interface.</p>
  </div>`;
}

function toggleTheme() {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === 'dark' ? 'light' : 'dark';
  $('btn-theme').textContent = html.dataset.theme === 'dark' ? '☀️' : '🌙';
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'state') handleStateUpdate(msg.state, msg.event);
    else if (msg.type === 'detection') {
      handleStateUpdate(msg.state);
      if (msg.result?.status && msg.result.status !== 'ok' && msg.result.status !== 'no_move') {
        toast(msg.result.message, msg.result.status === 'illegal' ? 'error' : 'warn');
      }
    } else if (msg.type === 'clock' && state) {
      state.clocks = msg.clocks;
      state.camera = msg.camera;
      if (msg.loop) state.loop = msg.loop;
      if (msg.loop_state) state.loop_state = msg.loop_state;
      renderTopbar();
      renderPlayerCardsAndMoves();
      const activeSec = msg.clocks.running === 'white' ? msg.clocks.white_sec : msg.clocks.black_sec;
      if (msg.clocks.enabled && !msg.clocks.paused && msg.clocks.running && activeSec <= 15 && activeSec > 0 && Date.now() - lastLowTick > 1000) {
        lastLowTick = Date.now();
        sound.lowTime();
      }
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1500);
}

// Wire controls
$('btn-toggle-sidebar').onclick = () => $('sidebar').classList.toggle('collapsed');
$('btn-theme').onclick = toggleTheme;
$('btn-capture').onclick = triggerCapture;
if ($('btn-quick-cal')) $('btn-quick-cal').onclick = () => switchView('calibrate');
if ($('btn-learn-memory')) {
  $('btn-learn-memory').onclick = async () => {
    try {
      const payload = (browserCamActive && browserVideo && browserVideo.videoWidth > 0)
        ? { image_b64: grabBrowserFrameBase64() }
        : {};
      const r = await api('/api/vision/learn-memory', 'POST', payload);
      if (r.state) handleStateUpdate(r.state);
      toast(r.message || 'Refined piece size/shape & empty-square memory!', r.ok ? 'ok' : 'warn');
    } catch (e) {
      toast(e.message, 'error');
    }
  };
}
if ($('btn-auto-lock')) {
  $('btn-auto-lock').onclick = async () => {
    toast('Auto-locking 8×8 board & piece colors...', 'info');
    try {
      const r = await api('/api/camera/auto-detect', 'POST');
      if (r.state) handleStateUpdate(r.state);
      if (r.ok) {
        flipped = state?.cv_vision?.physical_white_side === 'far' || state?.player_color === 'black';
        renderBoardAndStage();
        renderPlayerCardsAndMoves();
        toast(r.message || 'Board auto-locked!', 'ok');
      } else {
        toast(r.message || 'Could not auto-lock — click Corners to mark 4 corners.', 'warn');
      }
    } catch (e) {
      toast(e.message, 'error');
    }
  };
}
if ($('btn-switch-side')) {
  $('btn-switch-side').onclick = async () => {
    try {
      const st = await api('/api/game/switch-side', 'POST');
      flipped = st.cv_vision?.physical_white_side === 'far' || st.player_color === 'black';
      handleStateUpdate(st);
      toast(`You now play ${st.player_color === 'white' ? 'White (Cream)' : 'Black (Brown)'} — Stockfish plays the opposite side!`, 'ok');
    } catch (e) {
      toast(e.message, 'error');
    }
  };
}
$('btn-return-live').onclick = () => { reviewPly = null; renderBoardAndStage(); renderPlayerCardsAndMoves(); };
$('btn-flip').onclick = () => { flipped = !flipped; renderBoardAndStage(); renderPlayerCardsAndMoves(); };
$('btn-pause').onclick = async () => handleStateUpdate(await api('/api/game/pause', 'POST'));
$('btn-undo').onclick = () => showModal('Undo Last Turn?', '<p class="muted">Also reset the pieces on your physical board to match.</p>', [
  { label: 'Cancel', onClick: () => {} },
  { label: 'Undo', cls: 'primary', onClick: async () => handleStateUpdate(await api('/api/game/undo', 'POST')) },
]);
$('btn-draw').onclick = () => showModal('Offer Draw?', '<p class="muted">End the current game as a draw by agreement?</p>', [
  { label: 'Cancel', onClick: () => {} },
  { label: 'Agree Draw', cls: 'accent', onClick: async () => handleStateUpdate(await api('/api/game/draw', 'POST')) },
]);
$('btn-resign').onclick = () => showModal('Resign Game?', '<p class="muted">Are you sure you want to resign?</p>', [
  { label: 'Cancel', onClick: () => {} },
  { label: 'Resign', cls: 'danger', onClick: async () => handleStateUpdate(await api('/api/game/resign', 'POST')) },
]);
$('btn-export-pgn').onclick = () => {
  if (!state) return;
  const blob = new Blob([state.pgn], { type: 'application/x-chess-pgn' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `chesscv_${new Date().toISOString().slice(0, 10)}.pgn`;
  a.click();
};
$('btn-copy-fen').onclick = () => {
  if (!state) return;
  navigator.clipboard?.writeText(state.fen).then(() => toast('FEN copied!', 'ok')).catch(() => toast(state.fen, 'info'));
};

document.addEventListener('keydown', (ev) => {
  const tag = ev.target?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.toLowerCase();

  // Direct keyboard selection during promotion prompt
  if (state?.phase === 'promotion_prompt' && ['q', 'r', 'b', 'n'].includes(k)) {
    ev.preventDefault();
    closeModal();
    api('/api/game/promotion', 'POST', { piece: k }).then((r) => handleStateUpdate(r.state));
    return;
  }

  if (ev.key === ' ' || ev.key === 'Enter') { ev.preventDefault(); triggerCapture(); }
  else if (k === 'f') { flipped = !flipped; renderBoardAndStage(); renderPlayerCardsAndMoves(); }
  else if (k === 'p') $('btn-pause').click();
  else if (k === 'u') $('btn-undo').click();
  else if (k === 'a') {
    api('/api/camera/auto-detect', 'POST').then((r) => {
      toast(r.ok ? `Auto-detected board (${r.method})` : r.message, r.ok ? 'ok' : 'warn');
    });
  }
  else if (ev.key === 'ArrowLeft' && state?.moves?.length) {
    ev.preventDefault();
    const cur = reviewPly === null ? state.moves.length : reviewPly;
    reviewPly = Math.max(0, cur - 1);
    renderBoardAndStage();
    renderPlayerCardsAndMoves();
  }
  else if (ev.key === 'ArrowRight' && state?.moves?.length && reviewPly !== null) {
    ev.preventDefault();
    const next = reviewPly + 1;
    reviewPly = next >= state.moves.length ? null : next;
    renderBoardAndStage();
    renderPlayerCardsAndMoves();
  }
  else if (ev.key === 'Escape') { closeModal(); if (reviewPly !== null) $('btn-return-live').click(); }
});

// Smooth 100ms client-side base timer ticker synced to server clock timestamps
setInterval(() => {
  if (!state?.clocks?.enabled || state.clocks.paused || !state.clocks.running) return;
  const side = state.clocks.running;
  const sec = getLiveClockSec(side);
  const el = document.querySelector(`[data-clock-side="${side}"]`);
  if (el) {
    el.textContent = fmtClock(sec);
    el.classList.toggle('low', sec <= 20 && sec > 0);
  }
  const bar = document.querySelector(`[data-bar-side="${side}"]`);
  if (bar) {
    const baseTotal = Math.max(1, (state.clocks.minutes || 10) * 60);
    bar.style.width = `${Math.min(100, Math.max(0, (sec / baseTotal) * 100)).toFixed(1)}%`;
    bar.classList.toggle('low', sec <= 20 && sec > 0);
  }
}, 100);

// Live mini-camera feed updater on the main Play screen (runs smoothly at ~1.5 fps without user clicks)
setInterval(() => {
  if (activeView !== 'play') return;
  if (browserCamActive) {
    drawPlayMiniCamera();
    return;
  }
  if (!state?.camera || state.camera.status === 'disconnected' || state.camera.status === 'no_usb') {
    drawPlayMiniCamera();
    return;
  }
  const img = new Image();
  img.onload = () => {
    playCamImg = img;
    drawPlayMiniCamera();
  };
  img.src = `/api/camera/frame?t=${Date.now()}`;
}, 650);

(async function init() {
  state = await api('/api/state');
  flipped = state.player_color === 'black';
  lastSoundPly = state.moves.length;
  renderAll();
  drawPlayMiniCamera();
  connectWs();
})();
