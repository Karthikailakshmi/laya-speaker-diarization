/* LAYA frontend: plain JS, hash routing, Chart.js. All numbers come from the saved session via /api. */
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const PAL = ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24', '#34d399', '#fb7185', '#60a5fa', '#c084fc'];
const DEC_COL = {ACCEPT: '#2dd4bf', RETRY: '#f59e0b', UNRESOLVED: '#d0697b'};
const DECS = ['ACCEPT', 'RETRY', 'UNRESOLVED'];

// Same rule as backend/metrics.py: <1 s -> ms, <60 s -> s, else min. Raw values are always seconds.
function fmtDur(s) {
  if (s == null || isNaN(s)) return 'n/a';
  s = +s;
  if (s < 1) { const ms = s * 1000; return (ms < 100 ? ms.toFixed(1) : ms.toFixed(0)) + ' ms'; }
  if (s < 60) return s.toFixed(2) + ' s';
  return (s / 60).toFixed(2) + ' min';
}
function fmtTs(s) { if (s == null) return 'n/a'; const m = Math.floor(s / 60); return String(m).padStart(2, '0') + ':' + (s - m * 60).toFixed(3).padStart(6, '0'); }
const fmtBytes = b => b > 1048576 ? (b / 1048576).toFixed(2) + ' MB' : (b / 1024).toFixed(1) + ' KB';
const fmtConf = c => c == null ? 'n/a' : c.toFixed(2);

const S = {cfg: null, sessions: [], sid: localStorage.getItem('laya_sid'), session: null, segs: [], an: null,
  charts: {}, c3: 'final', logScale: false, poll: null,
  f: {speaker: 'all', decision: 'all', cmin: 0, cmax: 1, retried: false, view: 'speaker'}};

async function api(path, opts) {
  const r = await fetch('/api' + path, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
  return r.json();
}
const spkColor = label => { const i = (S.session?.speakers || []).findIndex(s => s.label === label); return PAL[(i < 0 ? 0 : i) % PAL.length]; };

async function loadSessions() {
  S.sessions = await api('/sessions');
  const pick = $('#sessionPicker');
  pick.innerHTML = S.sessions.length ? S.sessions.map(s => `<option value="${s.id}">${esc(s.filename)} - ${s.status}</option>`).join('') : '<option>No sessions yet</option>';
  if (!S.sessions.find(s => s.id === S.sid)) S.sid = S.sessions[0]?.id || null;
  if (S.sid) pick.value = S.sid;
}
async function loadSession() {
  clearTimeout(S.poll);
  if (!S.sid) { S.session = null; S.segs = []; S.an = null; return; }
  localStorage.setItem('laya_sid', S.sid);
  S.session = await api('/sessions/' + S.sid);
  if (S.session.status === 'completed') {
    [S.segs, S.an] = await Promise.all([api(`/sessions/${S.sid}/segments`), api(`/sessions/${S.sid}/analytics`)]);
  } else { S.segs = []; S.an = null; }
  if (['queued', 'processing'].includes(S.session.status)) S.poll = setTimeout(async () => { await loadSessions(); await loadSession(); render(); }, 900);
}
function banner() {
  const s = S.session, b = $('#banner');
  let h = '';
  if (s?.demo_mode) h += `<div class="demo">DEMO MODE: transcript, speakers and latencies for this session are synthetic. They are not real transcription, real diarization or real model performance (${s.transcription_demo ? 'transcription' : ''}${s.transcription_demo && s.diarization_demo ? ' + ' : ''}${s.diarization_demo ? 'diarization' : ''} used demo adapters).</div>`;
  if (s?.status === 'failed') h += `<div class="err"><b>Processing failed:</b> ${esc(s.error_message)}</div>`;
  (s?.warnings || []).forEach(w => h += `<div class="demo">${esc(w)}</div>`);
  b.innerHTML = h;
}

// ---------- router ----------
const pages = {dashboard, upload, explorer, analysis, history: historyPage, report};
function route() { return (location.hash.replace('#/', '') || 'dashboard').split('?')[0]; }
function render() {
  const r = pages[route()] ? route() : 'dashboard';
  document.querySelectorAll('#nav a').forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#/' + r));
  banner();
  Object.values(S.charts).forEach(c => c.destroy()); S.charts = {};
  pages[r]($('#view'));
}
function needData(v) {
  if (!S.session) { v.innerHTML = '<div class="empty-state"><h2>No session selected</h2><p>Upload an audio file to see LAYA decisions.</p><a class="btn primary" href="#/upload">Upload audio</a></div>'; return true; }
  if (['queued', 'processing'].includes(S.session.status)) { v.innerHTML = `<h1>Processing ${esc(S.session.filename)}</h1><p class="sub">${esc(S.session.stage || '')}</p><div class="bar"><i></i></div>`; return true; }
  if (S.session.status === 'failed') { v.innerHTML = `<div class="empty-state"><h2>This session failed</h2><p>${esc(S.session.error_message)}</p><a class="btn primary" href="#/upload">Try another file</a></div>`; return true; }
  return false;
}

// ---------- dashboard ----------
const PAL2 = ['#fb923c', '#22d3ee', '#a3e635', '#e879f9', '#f87171', '#818cf8', '#facc15', '#4ade80'];  // timeline chart: distinct from PAL
const decCls = d => d === 'ACCEPT' ? 'accept' : d === 'RETRY' ? 'retry' : 'unres';
const badge = d => d ? `<span class="badge b-${d}">${d}</span>` : '<span class="note">n/a</span>';
const fmtScore = x => x == null ? 'n/a' : (+x).toFixed(1);
function stat(k, v, n = '', cls = '') { return `<div class="card stat"><div class="k">${k}</div><div class="v ${cls}">${v}</div><div class="n">${n}</div></div>`; }
function dashboard(v) {
  if (needData(v)) return;
  const s = S.session, o = S.an.overall, sd = s.speaker_detection_latency_s, ls = s.laya_speaker_latency_s;
  const layaResp = (s.laya_latency_s || 0) + (s.retry_latency_s || 0);
  const nDec = S.segs.filter(x => x.current && x.current.decision === o.decision).length;
  const shared = s.diarization_latency_s === 0 && !s.diarization_demo;
  v.innerHTML = `<h1>Dashboard</h1>
  <p class="sub">${esc(s.transcription_model)} + ${esc(s.diarization_model)} | end-to-end ${fmtDur(s.end_to_end_s)} | RTF ${s.rtf == null ? 'n/a' : s.rtf.toFixed(3)} (below 1.0 is faster than real time)</p>
  <div class="grid g7">
   ${stat('File name', esc(s.filename), '', 'fname')}${stat('Duration', fmtDur(s.audio_duration_s), 'audio length')}${stat('Speakers', s.num_speakers, 'detected')}${stat('LAYA speakers', o.laya_speakers, `of ${s.num_speakers} confirmed by LAYA (ACCEPT)`)}
   ${stat('LAYA confidence', fmtConf(o.mean_confidence), 'mean, scale 0.0-1.0')}
   ${stat('LAYA decision', o.decision || 'n/a', `${nDec} of ${o.segments} segments (most common final decision)`, 'pill ' + decCls(o.decision))}
   ${stat('LAYA score', o.mean_score == null ? 'n/a' : `${fmtScore(o.mean_score)} <small>/ 10</small>`, 'mean evidence score, scale 1-10')}
  </div>
  <div class="sect">Latency</div>
  <div class="grid g6">
   ${stat('Transcription', fmtDur(s.transcription_latency_s), 'model call')}
   ${stat('Diarization', fmtDur(s.diarization_latency_s), shared ? 'same Gemini call as transcription' : 'model call')}
   ${stat('Speaker detection', sd == null ? 'n/a' : fmtDur(sd), sd == null ? 'not recorded for this older session' : 'building speaker segments')}
   ${stat('LAYA speaker detection', ls == null ? 'n/a' : fmtDur(ls), ls == null ? 'not recorded for this older session' : 'time for LAYA to count its confirmed speakers')}
   ${stat('LAYA response', fmtDur(layaResp), 'decisions + retries')}
   ${stat('Cumulative', fmtDur(s.cumulative_latency_s), 'sum of all stage latencies')}
  </div>
  <div class="sect">Speakers</div>
  <div class="card panel"><table class="spkt"><thead><tr><th>Speaker</th><th class="r">Speaking time</th><th class="r">Share</th><th class="r">Segments</th><th class="c">LAYA decision</th><th class="c">Confidence (0-1)</th><th class="c">Score (1-10)</th></tr></thead><tbody>
   ${S.an.speakers.map(x => `<tr><td><span class="spkname"><i class="dot" style="background:${spkColor(x.label)}"></i>${esc(x.label)}</span></td><td class="r">${fmtDur(x.total_speaking_s)}</td><td class="r">${x.pct.toFixed(1)}%</td><td class="r">${x.segment_count}</td><td class="c">${badge(x.laya_decision)}</td><td class="c">${fmtConf(x.mean_confidence)}</td><td class="c">${fmtScore(x.mean_score)}</td></tr>`).join('')}
  </tbody></table></div>
  <div class="sect">Charts</div>
  <div class="grid charts">
   <div class="card"><h3>Speaker distribution</h3><p class="note">Speaking time per speaker</p><div class="chartbox"><canvas id="c1"></canvas></div></div>
   <div class="card"><h3>Processing latency</h3><p class="note">Sum of stages vs wall-clock <label><input type="checkbox" id="logs" ${S.logScale ? 'checked' : ''}> log scale</label></p><div class="chartbox"><canvas id="c2"></canvas></div></div>
   <div class="card"><h3>LAYA decision analytics</h3><div class="tabs" id="c3tabs">${[['final', 'Final decisions'], ['all', 'All attempts'], ['conf', 'Confidence'], ['score', 'Evidence score']].map(([k, l]) => `<button class="tab ${S.c3 === k ? 'on' : ''}" data-k="${k}">${l}</button>`).join('')}</div><div class="chartbox"><canvas id="c3"></canvas></div></div>
   <div class="card"><h3>Confidence and score by segment</h3><p class="note">Confidence on the left axis (0-1), evidence score on the right axis (1-10). Two different scales.</p><div class="chartbox"><canvas id="c4"></canvas></div></div>
   <div class="card wide"><h3>Speaker timeline</h3><p class="note">Who speaks when; each bar is one segment</p><div class="chartbox"><canvas id="c5"></canvas></div></div>
  </div>`;
  const dark = {color: '#8e9cbb'}, grid = {color: '#233152'};
  const sp = S.an.speakers;
  S.charts.c1 = new Chart($('#c1'), {type: 'doughnut', data: {labels: sp.map(x => x.label), datasets: [{data: sp.map(x => x.total_speaking_s), backgroundColor: sp.map((_, i) => PAL[i % PAL.length]), borderColor: '#111a2e'}]},
    options: {maintainAspectRatio: false, plugins: {legend: {labels: dark}, tooltip: {callbacks: {label: c => `${c.label}: ${fmtDur(c.raw)} (${sp[c.dataIndex].pct.toFixed(1)}%)`}}}}});
  drawLatency();
  $('#logs').onchange = e => { S.logScale = e.target.checked; S.charts.c2.destroy(); drawLatency(); };
  document.querySelectorAll('#c3tabs .tab').forEach(b => b.onclick = () => { S.c3 = b.dataset.k; render(); });
  drawC3(dark, grid);
  drawC4(dark, grid);
  drawC5(dark, grid);
}
function drawC4(dark, grid) {
  const segs = S.segs.filter(x => x.current);
  S.charts.c4 = new Chart($('#c4'), {type: 'line', data: {labels: segs.map(x => x.segment_id), datasets: [
    {label: 'Confidence (0-1)', data: segs.map(x => x.current.confidence), yAxisID: 'y', borderColor: '#e879f9', backgroundColor: '#e879f933', fill: true, tension: .3, pointRadius: 4, pointBackgroundColor: '#e879f9', spanGaps: false},
    {label: 'Evidence score (1-10)', data: segs.map(x => x.current.evidence_score), yAxisID: 'y1', borderColor: '#a3e635', backgroundColor: '#a3e635', borderDash: [6, 4], tension: .3, pointRadius: 4, pointStyle: 'rectRot', pointBackgroundColor: '#a3e635'}]},
    options: {maintainAspectRatio: false, interaction: {mode: 'index', intersect: false}, plugins: {legend: {labels: dark}, tooltip: {callbacks: {title: c => 'Segment ' + c[0].label, afterTitle: c => segs[c[0].dataIndex].speaker + ' | ' + segs[c[0].dataIndex].current.decision}}},
      scales: {x: {ticks: dark, grid: {display: false}, title: {display: true, text: 'Segment', color: '#8e9cbb'}},
        y: {min: 0, max: 1, position: 'left', ticks: {color: '#e879f9'}, grid, title: {display: true, text: 'Confidence (0-1)', color: '#e879f9'}},
        y1: {min: 1, max: 10, position: 'right', ticks: {color: '#a3e635', precision: 0}, grid: {display: false}, title: {display: true, text: 'Evidence score (1-10)', color: '#a3e635'}}}}});
}
function drawC5(dark, grid) {
  const sp = S.an.speakers.map(x => x.label), segs = S.segs.filter(x => x.start_s != null);
  const ds = segs.map(g => ({label: g.speaker, grouped: false, barPercentage: .7, categoryPercentage: 1, borderRadius: 3,
    backgroundColor: PAL2[sp.indexOf(g.speaker) % PAL2.length], borderColor: DEC_COL[g.current.decision], borderWidth: {top: 0, right: 0, bottom: 2, left: 0},
    data: sp.map(l => l === g.speaker ? [g.start_s, g.end_s] : null), seg: g}));
  S.charts.c5 = new Chart($('#c5'), {type: 'bar', data: {labels: sp, datasets: ds}, options: {indexAxis: 'y', maintainAspectRatio: false, plugins: {legend: {display: false},
      tooltip: {callbacks: {title: c => `Segment ${c[0].dataset.seg.segment_id} | ${c[0].dataset.seg.speaker}`, label: c => `${fmtTs(c.dataset.seg.start_s)} - ${fmtTs(c.dataset.seg.end_s)} (${fmtDur(c.dataset.seg.duration_s)})`, afterLabel: c => 'LAYA: ' + c.dataset.seg.current.decision}}},
    scales: {x: {type: 'linear', min: 0, max: S.session.audio_duration_s, ticks: {...dark, callback: v => fmtTs(v).slice(0, 5)}, grid, title: {display: true, text: 'Time (mm:ss); bar underline = LAYA decision colour', color: '#8e9cbb'}},
      y: {stacked: true, ticks: dark, grid: {display: false}}}}});
}
function drawLatency() {
  const s = S.session, items = [['Transcription', s.transcription_latency_s], ['Diarization', s.diarization_latency_s], ['LAYA', s.laya_latency_s], ['Retry processing', s.retry_latency_s], ['Cumulative (sum)', s.cumulative_latency_s], ['End-to-end (wall)', s.end_to_end_s]];
  S.charts.c2 = new Chart($('#c2'), {type: 'bar', data: {labels: items.map(i => i[0]), datasets: [{data: items.map(i => i[1] || (S.logScale ? null : 0)), backgroundColor: ['#38bdf8', '#a78bfa', '#2dd4bf', '#f59e0b', '#f472b6', '#60a5fa']}]},
    options: {maintainAspectRatio: false, plugins: {legend: {display: false}, tooltip: {callbacks: {label: c => fmtDur(c.raw)}}}, scales: {x: {ticks: {color: '#8e9cbb'}, grid: {display: false}}, y: {type: S.logScale ? 'logarithmic' : 'linear', ticks: {color: '#8e9cbb', callback: v => fmtDur(v)}, grid: {color: '#233152'}}}}});
}
function drawC3(dark, grid) {
  const a = S.an, k = S.c3, ctx = $('#c3'), tip = {callbacks: {}};
  if (k === 'final' || k === 'all') {
    const src = k === 'final' ? a.distribution.final : a.distribution.all_attempts;
    S.charts.c3 = new Chart(ctx, {type: 'doughnut', data: {labels: DECS, datasets: [{data: DECS.map(x => src[x]), backgroundColor: DECS.map(x => DEC_COL[x]), borderColor: '#111a2e'}]},
      options: {maintainAspectRatio: false, plugins: {legend: {labels: dark}, tooltip: {callbacks: {afterLabel: c => { const m = a.means[DECS[c.dataIndex]]; return k === 'final' && m.n ? `mean confidence ${fmtConf(m.confidence)}, mean score ${m.score?.toFixed(1)}` : ''; }}}}}});
    return;
  }
  const h = k === 'conf' ? a.confidence_hist : a.score_hist;
  S.charts.c3 = new Chart(ctx, {type: 'bar', data: {labels: h.bins, datasets: DECS.map(x => ({label: x, data: h[x], backgroundColor: DEC_COL[x]}))},
    options: {maintainAspectRatio: false, plugins: {legend: {labels: dark}, tooltip: tip, title: {display: true, color: '#8e9cbb', text: (k === 'conf' ? 'Confidence (0-1)' : 'Evidence score (1-10)') + ' of final decisions' + (k === 'conf' && a.confidence_unavailable ? `; ${a.confidence_unavailable} without confidence` : '')}},
      scales: {x: {stacked: true, ticks: dark, grid: {display: false}}, y: {stacked: true, ticks: {...dark, precision: 0}, grid}}}});
}

// ---------- upload ----------
function upload(v) {
  v.innerHTML = `<h1>Upload audio</h1><p class="sub">${S.cfg.extensions.join(', ')} | max ${S.cfg.max_upload_mb} MB | validated for type, size and decodability</p>
  <div class="drop" id="drop" tabindex="0" role="button" aria-label="Choose an audio file"><b>Drop an audio file here</b><p class="note">or click to browse</p><input id="file" type="file" hidden accept="${S.cfg.extensions.join(',')},audio/*,video/webm"></div>
  <div id="up" class="card" style="margin-top:16px" hidden></div>
  <p class="note" style="margin-top:14px">Active pipeline: transcription = ${esc(S.cfg.transcription.provider)} (${esc(S.cfg.transcription.model)}); diarization = ${esc(S.cfg.diarization.provider)} (${esc(S.cfg.diarization.model)})${S.cfg.demo_mode ? '. <b>Demo mode is active for at least one stage; its output is synthetic.</b>' : ''}</p>`;
  const drop = $('#drop'), inp = $('#file');
  drop.onclick = () => inp.click(); drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') inp.click(); };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]); };
  inp.onchange = () => inp.files[0] && send(inp.files[0]);
}
async function send(file) {
  const box = $('#up'); box.hidden = false;
  box.innerHTML = `<b>${esc(file.name)}</b> <span class="note">${fmtBytes(file.size)}</span><p>Uploading and validating...</p><div class="bar"><i></i></div>`;
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await api('/upload', {method: 'POST', body: fd});
    S.sid = r.session_id;
    box.innerHTML = `<b>${esc(r.filename)}</b> <span class="note">${fmtBytes(r.size_bytes)} | ${esc(r.format)} | detected duration ${fmtDur(r.duration_s)}</span><p id="st">Queued</p><div class="bar"><i></i></div>`;
    await loadSessions(); await tick(box);
  } catch (e) { box.innerHTML = `<b>${esc(file.name)}</b> <span class="note">${fmtBytes(file.size)}</span><p style="color:#fda4b4">Upload rejected: ${esc(e.message)}</p>`; }
}
async function tick(box) {
  S.session = await api('/sessions/' + S.sid);
  const st = $('#st'); if (st) st.textContent = `${S.session.status}: ${S.session.stage || ''}`;
  if (['queued', 'processing'].includes(S.session.status)) return setTimeout(() => tick(box), 800);
  await loadSessions(); await loadSession(); banner();
  box.innerHTML += S.session.status === 'completed' ? `<p>Finished in ${fmtDur(S.session.end_to_end_s)}. <a class="btn primary" href="#/dashboard">Open dashboard</a> <a class="btn" href="#/explorer">View segments</a></p>` : `<p style="color:#fda4b4">Failed: ${esc(S.session.error_message)}</p>`;
}

// ---------- segment explorer ----------
const FEAT = {overlap_ratio: ['Overlap with other speakers', v => (v * 100).toFixed(0) + '%'], boundary_quality: ['Words fully inside boundaries', v => v == null ? 'n/a' : (v * 100).toFixed(0) + '%'],
  straddling_words: ['Words straddling boundaries', v => v], neighbor_consistency: ['Neighbor consistency', v => v.toFixed(1)], asr_quality: ['ASR quality', v => v == null ? 'not provided' : v.toFixed(2)],
  word_count: ['Words', v => v], overlapping_speakers: ['Overlapping speakers', v => v.join(', ') || 'none'], issues: ['Issues flagged', v => v.join(', ') || 'none'], retry_note: ['Retry note', v => v], retry_error: ['Retry error', v => v]};
function evidenceHtml(sg) {
  const c = sg.current, ev = c.evidence || {};
  const kv = Object.keys(FEAT).filter(k => ev[k] !== undefined).map(k => `<span>${FEAT[k][0]}</span><span>${esc(FEAT[k][1](ev[k]))}</span>`).join('');
  const hist = sg.history.map(h => `<span>Attempt ${h.attempt + 1}</span><span><span class="badge b-${h.decision}">${h.decision}</span> conf ${fmtConf(h.confidence)}, score ${h.evidence_score.toFixed(1)}, decided in ${fmtDur(h.decision_latency_s)}${h.retry_stage_applied ? `, after ${h.retry_stage_applied} retry (${fmtDur(h.retry_latency_s)})` : ''}${h.retry_stage ? `, next: re-run ${h.retry_stage}` : ''}</span>`).join('');
  return `<details class="ev"><summary>Evidence and decision history (${sg.history.length} attempt${sg.history.length > 1 ? 's' : ''})</summary><div class="kv">${kv}</div><div class="kv">${hist}</div></details>`;
}
function card(sg) {
  const c = sg.current;
  return `<article class="seg ${c.decision}" id="seg-${sg.segment_id}"><div class="hd"><h3>Segment ${sg.segment_id}</h3><span class="badge b-${c.decision}">${c.decision}</span><span class="note">${esc(sg.speaker)}</span><span class="t">${fmtTs(sg.start_s)} - ${fmtTs(sg.end_s)} | ${fmtDur(sg.duration_s)}</span></div>
  <p class="tx ${sg.transcript ? '' : 'empty'}">${esc(sg.transcript || '(no transcript)')}</p>
  <div class="m"><span>Confidence <b>${fmtConf(c.confidence)}</b></span><span>Evidence score <b>${c.evidence_score.toFixed(1)}/10</b></span><span>Decision latency <b>${fmtDur(c.decision_latency_s)}</b></span><span>Retries <b>${c.retry_count}</b></span></div>
  <div class="why"><b>Why:</b> ${esc(c.reasoning)}</div>${evidenceHtml(sg)}</article>`;
}
function filtered() {
  const f = S.f;
  return S.segs.filter(s => s.current && (f.speaker === 'all' || s.speaker === f.speaker) && (f.decision === 'all' || s.current.decision === f.decision) &&
    (s.current.confidence == null ? (f.cmin === 0 && f.cmax === 1) : (s.current.confidence >= f.cmin && s.current.confidence <= f.cmax)) && (!f.retried || s.history.length > 1));
}
function explorer(v) {
  if (needData(v)) return;
  const f = S.f, spk = S.session.speakers;
  v.innerHTML = `<h1>Speaker-wise segments</h1><p class="sub">Every segment keeps its own decision; grouping never merges or overwrites them.</p>
  <div class="toolbar">
   <label>Speaker<select id="fs"><option value="all">All</option>${spk.map(s => `<option ${f.speaker === s.label ? 'selected' : ''}>${esc(s.label)}</option>`).join('')}</select></label>
   <label>Decision<select id="fd"><option value="all">All</option>${DECS.map(d => `<option ${f.decision === d ? 'selected' : ''}>${d}</option>`).join('')}</select></label>
   <label>Confidence min<input id="fmin" type="number" min="0" max="1" step="0.05" value="${f.cmin}" style="width:90px"></label>
   <label>Confidence max<input id="fmax" type="number" min="0" max="1" step="0.05" value="${f.cmax}" style="width:90px"></label>
   <label style="flex-direction:row;align-items:center;gap:6px"><input type="checkbox" id="fr" ${f.retried ? 'checked' : ''}> only retried</label>
   <div class="tabs" style="margin:0"><button class="tab ${f.view === 'speaker' ? 'on' : ''}" data-v="speaker">By speaker</button><button class="tab ${f.view === 'time' ? 'on' : ''}" data-v="time">Chronological</button></div></div>
  <div class="timeline" aria-label="Timeline of segments">${S.segs.map(s => `<a href="#/explorer" data-j="${s.segment_id}" title="${s.segment_id} ${esc(s.speaker)} ${s.current.decision}" style="left:${s.start_s / S.session.audio_duration_s * 100}%;width:${Math.max(0.2, s.duration_s / S.session.audio_duration_s * 100)}%;background:${spkColor(s.speaker)};border-color:${DEC_COL[s.current.decision]}"></a>`).join('')}</div>
  <div id="list"></div>`;
  const rows = filtered(), list = $('#list');
  if (!rows.length) list.innerHTML = '<div class="empty-state">No segments match these filters.</div>';
  else if (f.view === 'time') list.innerHTML = `<div class="spkbody">${rows.map(card).join('')}</div>`;
  else list.innerHTML = spk.map(sp => { const m = rows.filter(r => r.speaker === sp.label); if (!m.length) return '';
    return `<details class="spk" open><summary><span class="dot" style="background:${spkColor(sp.label)}"></span>${esc(sp.label)}<span class="note">${m.length} segment${m.length > 1 ? 's' : ''} | ${fmtDur(sp.total_speaking_s)} speaking | ${DECS.map(d => `${m.filter(x => x.current.decision === d).length} ${d}`).join(', ')}</span></summary><div class="spkbody">${m.map(card).join('')}</div></details>`; }).join('');
  const redo = () => explorer(v);
  $('#fs').onchange = e => { f.speaker = e.target.value; redo(); }; $('#fd').onchange = e => { f.decision = e.target.value; redo(); };
  $('#fmin').onchange = e => { f.cmin = Math.max(0, Math.min(1, +e.target.value || 0)); redo(); }; $('#fmax').onchange = e => { f.cmax = Math.max(0, Math.min(1, e.target.value === '' ? 1 : +e.target.value)); redo(); };
  $('#fr').onchange = e => { f.retried = e.target.checked; redo(); };
  document.querySelectorAll('[data-v]').forEach(b => b.onclick = () => { f.view = b.dataset.v; redo(); });
  document.querySelectorAll('.timeline a').forEach(a => a.onclick = e => { e.preventDefault(); const t = document.getElementById('seg-' + a.dataset.j); if (t) { t.closest('details')?.setAttribute('open', ''); t.scrollIntoView({behavior: 'smooth', block: 'center'}); } });
}

// ---------- LAYA decision analysis ----------
function analysis(v) {
  if (needData(v)) return;
  const c = S.cfg.laya, hist = S.segs.flatMap(s => s.history.map(h => ({...h, segment_id: s.segment_id, speaker: s.speaker})));
  const retried = S.segs.filter(s => s.history.length > 1), recovered = retried.filter(s => s.current.decision === 'ACCEPT');
  const rl = hist.filter(h => h.retry_stage_applied).map(h => h.retry_latency_s);
  v.innerHTML = `<h1>LAYA decision analysis</h1><p class="sub">How each decision was reached, attempt by attempt.</p>
  <div class="grid cards">${stat('Segments retried', retried.length)}${stat('Recovered by retry', recovered.length, 'ended as ACCEPT', 'accept')}${stat('Exhausted retries', retried.length - recovered.length, 'ended as UNRESOLVED', 'unres')}${stat('Mean retry latency', rl.length ? fmtDur(rl.reduce((a, b) => a + b, 0) / rl.length) : 'n/a', rl.length + ' retry runs')}</div>
  <h2>How to read the numbers</h2>
  <div class="card note"><p><b>Confidence (0-1)</b> is a reliability index for the segment's speaker attribution: 0.50 x (1 - overlap with other speakers) + 0.30 x share of words inside the boundaries + 0.20 x neighbor consistency. It is deterministic from pipeline evidence, not a calibrated probability, and is never taken from an LLM.</p>
  <p><b>Evidence score (1-10)</b> = 1 + 9 x weighted mean of attribution (0.30), boundaries (0.25), duration adequacy (0.15), neighbor consistency (0.15) and ASR quality (0.15, only if the ASR model supplied it).</p>
  <p><b>ACCEPT</b> needs confidence at least ${c.accept_confidence}, score at least ${c.accept_score} and no flagged issue. <b>RETRY</b> re-runs diarization or transcription on that segment's window (max ${c.max_retries} retries). <b>UNRESOLVED</b> means evidence cannot be improved, retries are exhausted, or LAYA failed.</p></div>
  <h2>Every decision (all attempts)</h2><div class="tw"><table><thead><tr><th>Seg</th><th>Speaker</th><th>Attempt</th><th>Decision</th><th>Conf.</th><th>Score</th><th>Latency</th><th>Retry</th><th>Reasoning</th></tr></thead><tbody>
  ${hist.map(h => `<tr><td>${h.segment_id}</td><td>${esc(h.speaker)}</td><td>${h.attempt + 1}</td><td><span class="badge b-${h.decision}">${h.decision}</span></td><td>${fmtConf(h.confidence)}</td><td>${h.evidence_score.toFixed(1)}</td><td>${fmtDur(h.decision_latency_s)}</td><td>${h.retry_stage ? 'next: ' + h.retry_stage : h.retry_stage_applied ? 'ran ' + h.retry_stage_applied + ' (' + fmtDur(h.retry_latency_s) + ')' : '-'}</td><td>${esc(h.reasoning)}${h.error ? `<br><b>Error:</b> ${esc(h.error)}` : ''}</td></tr>`).join('')}</tbody></table></div>`;
}

// ---------- history ----------
function historyPage(v) {
  v.innerHTML = `<h1>Session history</h1><p class="sub">${S.sessions.length} saved session${S.sessions.length === 1 ? '' : 's'}</p>` + (S.sessions.length ?
    `<div class="tw"><table><thead><tr><th>File</th><th>Created</th><th>Status</th><th>Duration</th><th>Speakers</th><th>Segments</th><th>End-to-end</th><th></th></tr></thead><tbody>${S.sessions.map(s => `<tr><td>${esc(s.filename)}${s.demo_mode ? ' <span class="badge b-RETRY">DEMO</span>' : ''}</td><td>${new Date(s.created_at).toLocaleString()}</td><td>${s.status}${s.status === 'failed' ? '<br><span class="note">' + esc(s.error_message) + '</span>' : ''}</td><td>${fmtDur(s.audio_duration_s)}</td><td>${s.num_speakers ?? '-'}</td><td>${s.num_segments ?? '-'}</td><td>${fmtDur(s.end_to_end_s)}</td><td><button class="btn" data-o="${s.id}">Open</button> <button class="btn danger" data-d="${s.id}">Delete</button></td></tr>`).join('')}</tbody></table></div>` :
    '<div class="empty-state">No sessions yet. <a href="#/upload">Upload audio</a></div>');
  document.querySelectorAll('[data-o]').forEach(b => b.onclick = async () => { S.sid = b.dataset.o; $('#sessionPicker').value = S.sid; await loadSession(); location.hash = '#/dashboard'; render(); });
  document.querySelectorAll('[data-d]').forEach(b => b.onclick = async () => { if (!confirm('Delete this session and its decisions?')) return; await api('/sessions/' + b.dataset.d, {method: 'DELETE'}); await loadSessions(); await loadSession(); render(); });
}

// ---------- report ----------
function report(v) {
  if (needData(v)) return;
  const s = S.session, d = S.an.distribution, id = s.id;
  v.innerHTML = `<h1>Final report and export</h1><p class="sub">Exports are generated from the saved session data.</p>
  <div class="toolbar">${[['pdf', 'PDF report'], ['xlsx', 'Excel workbook'], ['csv', 'CSV segments'], ['json', 'JSON results']].map(([f, l]) => `<a class="btn primary" href="/api/sessions/${id}/export/${f}" download>${l}</a>`).join('')}</div>
  <div class="grid cards">${stat('Session ID', esc(s.id))}${stat('Format', esc(s.audio_format || 'n/a'))}${stat('Audio duration', fmtDur(s.audio_duration_s))}${stat('Speakers / segments', `${s.num_speakers} / ${s.num_segments}`)}
   ${stat('Transcription', fmtDur(s.transcription_latency_s))}${stat('Diarization', fmtDur(s.diarization_latency_s))}${stat('Speaker detection', fmtDur(s.speaker_detection_latency_s))}${stat('LAYA speaker detection', fmtDur(s.laya_speaker_latency_s))}${stat('LAYA evaluation', fmtDur(s.laya_latency_s))}${stat('Retry processing', fmtDur(s.retry_latency_s))}
   ${stat('Cumulative (sum)', fmtDur(s.cumulative_latency_s))}${stat('End-to-end (wall)', fmtDur(s.end_to_end_s))}${stat('Real-time factor', s.rtf == null ? 'n/a' : s.rtf.toFixed(4))}${stat('Final decisions', `${d.final.ACCEPT} / ${d.final.UNRESOLVED}`, 'ACCEPT / UNRESOLVED')}</div>
  <p class="note" style="margin-top:14px">${esc(S.cfg.rtf_explanation)}</p>
  <h2>Speaker statistics</h2><div class="tw"><table><thead><tr><th>Speaker</th><th>Speaking</th><th>Share</th><th>Segments</th><th>ACCEPT</th><th>UNRESOLVED</th><th>Mean confidence (0-1)</th><th>Mean score (1-10)</th><th>LAYA decision</th></tr></thead><tbody>${S.an.speakers.map(x => `<tr><td>${esc(x.label)}</td><td>${fmtDur(x.total_speaking_s)}</td><td>${x.pct.toFixed(1)}%</td><td>${x.segment_count}</td><td>${x.decisions.ACCEPT}</td><td>${x.decisions.UNRESOLVED}</td><td>${fmtConf(x.mean_confidence)}</td><td>${fmtScore(x.mean_score)}</td><td>${badge(x.laya_decision)}</td></tr>`).join('')}</tbody></table></div>`;
}

// ---------- boot ----------
$('#sessionPicker').onchange = async e => { S.sid = e.target.value; await loadSession(); render(); };
window.addEventListener('hashchange', render);
(async function boot() {
  try { S.cfg = await api('/config'); await loadSessions(); await loadSession(); }
  catch (e) { $('#view').innerHTML = `<div class="empty-state">Could not reach the LAYA backend: ${esc(e.message)}</div>`; return; }
  render();
})();
