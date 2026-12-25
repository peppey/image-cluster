"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtBytes = n => { if (n == null) return "–"; const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (n >= 1024 && i < 4) { n /= 1024; i++; } return (i ? n.toFixed(1) : n) + " " + u[i]; };
const fmtDate = s => s ? new Date(s.length <= 19 && !s.endsWith("Z") ? s : s).toLocaleDateString("de-DE", { year: "numeric", month: "short", day: "numeric" }) : "Datum unbekannt";
const fmtTime = s => s ? new Date(s + "Z").toLocaleString("de-DE") : "noch nie";

async function api(path, opts = {}) {
  const o = { method: opts.method || "GET", headers: {} };
  if (opts.body !== undefined) { o.body = JSON.stringify(opts.body); o.headers["Content-Type"] = "application/json"; }
  let r;
  try { r = await fetch("/api" + path, o); } catch { throw new Error("Server nicht erreichbar."); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.error?.message || `Fehler ${r.status}`), { code: data.error?.code });
  return data;
}
let toastTimer;
function toast(msg, isErr = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "show" + (isErr ? " err" : "");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.className = "", isErr ? 8000 : 3500);
}
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message, true); } };

async function pickFolder(title) {
  try { return (await api("/dialog/folder?title=" + encodeURIComponent(title), { method: "POST" })).path; }
  catch (e) { toast(e.message, true); return null; }
}

let poller = null;
function stopPolling() { clearInterval(poller); poller = null; }

// ---------- Sync-Fortschritt ----------
const PHASES = { scanning: "Suche Bilder", importing: "Importiere Bilder", embedding: "Erzeuge Embeddings" };
function progressHtml(j) {
  if (!j || j.state === "idle") return "";
  const s = j.stats, pct = j.total ? Math.round(100 * j.done / j.total) : (j.running ? 0 : 100);
  const stateTxt = { running: PHASES[j.phase] || "Läuft", cancelling: "Wird abgebrochen …", completed: "Abgeschlossen", cancelled: "Abgebrochen", failed: "Fehlgeschlagen" }[j.state];
  return `<div class="panel"><div class="row"><b class="grow">${esc(stateTxt)}</b>
    ${j.running ? `<button class="secondary" data-act="cancel" ${j.state === "cancelling" ? "disabled" : ""}>Abbrechen</button>` : ""}</div>
    <div class="progress"><div style="width:${pct}%"></div></div>
    <div class="small muted">${esc(j.message)} ${j.total ? `(${j.done}/${j.total})` : ""}</div>
    <div class="stats">
      <div><b>${s.found}</b><span>gefunden</span></div><div><b>${s.new}</b><span>neu</span></div>
      <div><b>${s.updated}</b><span>aktualisiert</span></div><div><b>${s.skipped}</b><span>übersprungen</span></div>
      <div><b class="${s.failed ? "err" : ""}">${s.failed}</b><span>fehlerhaft</span></div>
      <div><b>${s.moved}</b><span>verschoben</span></div><div><b>${s.missing}</b><span>nicht verfügbar</span></div>
      <div><b>${s.embedded}</b><span>eingebettet</span></div></div>
    ${s.unreachable.length ? `<p class="err small">Nicht erreichbar (nichts wurde als gelöscht markiert): ${s.unreachable.map(esc).join(", ")}</p>` : ""}
    ${s.warnings.map(w => `<p class="small muted">⚠ ${esc(w)}</p>`).join("")}</div>`;
}
function bindSyncControls(root, afterChange) {
  root.onclick = guard(async e => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "cancel") { await api("/sync/cancel", { method: "POST" }); }
  });
}
function watchSync(render, onDone) {
  stopPolling();
  poller = setInterval(async () => {
    try {
      const j = await api("/sync/status"); render(j);
      if (!j.running) { stopPolling(); onDone && onDone(j); }
    } catch { stopPolling(); }
  }, 700);
}
async function startSync(ids, render, onDone) {
  await api("/sync", { method: "POST", body: { source_ids: ids } });
  watchSync(render, onDone);
}

// ---------- Views ----------
const views = {};

views.setup = async (el) => {
  el.innerHTML = `<div class="setup panel"><h1>Willkommen bei Visual Atlas</h1>
    <p class="muted">Wähle einen Ordner für Datenbank, Embeddings und Thumbnails. Deine Originalbilder werden dort <b>nicht</b> kopiert.
    Verarbeitung und Embeddings laufen vollständig lokal.</p>
    <div class="row"><input class="grow" type="text" id="p" placeholder="/pfad/zum/datenordner"><button class="secondary" id="pick">Ordner wählen …</button></div>
    <div id="info" class="small" style="margin:12px 0"></div>
    <button id="go" disabled>Speicherort verwenden</button></div>`;
  let mode = "new";
  const check = guard(async () => {
    const info = $("#info"), path = $("#p").value.trim(); $("#go").disabled = true;
    if (!path) { info.textContent = ""; return; }
    try {
      const r = await api("/storage/check", { method: "POST", body: { path } });
      mode = r.has_data ? "link" : "new";
      info.innerHTML = `<span class="badge ok">OK</span> ${fmtBytes(r.free_bytes)} frei. ` +
        (r.has_data ? "Vorhandene Visual-Atlas-Daten gefunden – sie werden verknüpft." : "Neue Datenbank wird angelegt.");
      $("#go").textContent = r.has_data ? "Vorhandene Daten verknüpfen" : "Speicherort verwenden"; $("#go").disabled = false;
    } catch (e) { info.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  });
  $("#p").onchange = check;
  $("#pick").onclick = async () => { const p = await pickFolder("Speicherort wählen"); if (p) { $("#p").value = p; check(); } };
  $("#go").onclick = guard(async () => { await api("/storage/set", { method: "POST", body: { path: $("#p").value.trim(), mode } }); await boot(); });
};

views.dashboard = async (el) => {
  const draw = async (job) => {
    const d = await api("/dashboard"), c = d.counts, m = d.model, lr = d.last_run;
    const cur = m.current;
    const embStatus = m.pending === 0 && cur ? "Aktuell" : `${m.pending} ausstehend`;
    el.innerHTML = `<h1>Dashboard</h1>
      <div class="cards">
        <div class="card"><div class="label">Bilder</div><div class="value">${c.available}</div><div class="sub">${c.missing} nicht verfügbar · ${c.error} fehlerhaft</div></div>
        <div class="card"><div class="label">Bildquellen</div><div class="value">${c.sources}</div></div>
        <div class="card"><div class="label">Embeddings</div><div class="value">${esc(embStatus)}</div>
          <div class="sub">${cur ? cur.embedding_count + " Bilder · " : ""}${esc(m.resolved)}</div></div>
        <div class="card"><div class="label">Letzte Synchronisation</div><div class="value" style="font-size:16px">${esc(lr ? fmtTime(lr.finished_at || lr.started_at) : "noch nie")}</div>
          <div class="sub">${lr ? esc(lr.state) : ""}</div></div></div>
      ${m.semantic ? "" : `<p class="small" style="color:var(--warn)">⚠ Es ist kein semantisches Modell installiert – es wird der einfache Farb-Fallback genutzt. Siehe README (<code>pip install 'visual-atlas[clip]'</code>).</p>`}
      <div class="row" style="margin:18px 0"><button id="sync" ${c.sources ? "" : "disabled"}>Jetzt synchronisieren</button>
        ${c.sources ? "" : `<span class="muted">Füge zuerst eine <a href="#sources">Bildquelle</a> hinzu.</span>`}</div>
      <div id="prog">${progressHtml(d.sync)}</div>`;
    bindSyncControls($("#prog"));
    $("#sync").onclick = guard(() => startSync(null, j => $("#prog").innerHTML = progressHtml(j), () => draw()));
    return d;
  };
  const d = await draw();
  if (d.sync.running) watchSync(j => $("#prog") && ($("#prog").innerHTML = progressHtml(j)), () => draw());
};

views.sources = async (el) => {
  const draw = async () => {
    const list = await api("/sources");
    el.innerHTML = `<h1>Bildquellen</h1>
      <div class="panel"><div class="row"><input class="grow" type="text" id="p" placeholder="/pfad/zu/bildern">
        <button class="secondary" id="pick">Ordner wählen …</button><button id="add">Hinzufügen</button></div>
        <p class="small muted" style="margin:8px 0 0">Unterordner werden rekursiv durchsucht. Originale werden nie verändert, verschoben oder gelöscht.</p></div>
      <div id="prog"></div>
      <div class="panel">${list.length ? `<table><tr><th>Ordner</th><th>Bilder</th><th>Status</th><th>Letzte Sync</th><th></th></tr>
        ${list.map(s => `<tr><td>${esc(s.path)}</td><td>${s.image_count}${s.missing_count ? ` <span class="muted small">(+${s.missing_count} fehlend)</span>` : ""}${s.error_count ? ` <span class="err small">${s.error_count} fehlerhaft</span>` : ""}</td>
          <td>${s.reachable ? '<span class="badge ok">erreichbar</span>' : '<span class="badge err">nicht erreichbar</span>'}</td>
          <td class="muted">${esc(fmtTime(s.last_sync_at))}</td>
          <td style="text-align:right"><button class="secondary" data-sync="${s.id}">Synchronisieren</button>
          <button class="danger" data-rm="${s.id}" data-path="${esc(s.path)}">Entfernen</button></td></tr>`).join("")}</table>`
        : `<div class="empty">Noch keine Bildquellen.</div>`}</div>`;
    const add = guard(async () => { await api("/sources", { method: "POST", body: { path: $("#p").value.trim() } }); toast("Quelle hinzugefügt – jetzt synchronisieren."); draw(); });
    $("#add").onclick = add;
    $("#pick").onclick = async () => { const p = await pickFolder("Bildordner wählen"); if (p) { $("#p").value = p; add(); } };
    el.onclick = guard(async e => {
      const b = e.target.closest("button"); if (!b) return;
      if (b.dataset.sync) await startSync([+b.dataset.sync], j => $("#prog").innerHTML = progressHtml(j), () => draw());
      if (b.dataset.rm && confirm(`Quelle entfernen?\n${b.dataset.path}\n\nDie Bilddateien bleiben unangetastet; nur Index-Einträge und Thumbnails werden gelöscht.`)) {
        await api("/sources/" + b.dataset.rm, { method: "DELETE" }); draw();
      }
      if (b.dataset.act === "cancel") await api("/sync/cancel", { method: "POST" });
    });
    const j = await api("/sync/status");
    if (j.state !== "idle") $("#prog").innerHTML = progressHtml(j);
    if (j.running) watchSync(x => $("#prog") && ($("#prog").innerHTML = progressHtml(x)), () => draw());
  };
  await draw();
};

views.images = async (el) => {
  const yrs = await api("/years");
  const F = { year: "", q: "" }; let offset = 0, total = 0, loading = false, items = [];
  const PAGE = 120;
  el.innerHTML = `<h1>Bilder</h1><div class="filters">
    <input type="text" id="q" placeholder="Dateiname suchen …" style="max-width:240px">
    <label>Aufnahmejahr <select id="year"><option value="">Alle</option>
      ${yrs.years.map(y => `<option value="${y.year}">${y.year} (${y.count})</option>`).join("")}
      <option value="unknown">Unbekannt (${yrs.unknown})</option></select></label>
    <span class="muted" id="count"></span></div>
    <div class="grid" id="grid"></div><div id="sentinel" style="height:40px"></div>`;
  const grid = $("#grid");
  const load = async (reset) => {
    if (loading) return; loading = true;
    try {
      if (reset) { offset = 0; items = []; grid.innerHTML = ""; }
      const p = new URLSearchParams({ offset, limit: PAGE });
      if (F.year === "unknown") p.set("unknown_year", "true"); else if (F.year) p.set("year", F.year);
      if (F.q) p.set("q", F.q);
      const r = await api("/images?" + p); total = r.total;
      const base = items.length; items.push(...r.items); offset += r.items.length;
      grid.insertAdjacentHTML("beforeend", r.items.map((i, n) => `<div class="tile" tabindex="0" data-i="${base + n}">
        <div class="thumb"><img loading="lazy" decoding="async" alt="" src="/api/images/${i.id}/thumbnail"></div>
        <div class="meta"><div class="name" title="${esc(i.path)}">${esc(i.filename)}</div><div class="date">${esc(fmtDate(i.taken_at))}</div></div></div>`).join(""));
      $("#count").textContent = `${total} Bilder`;
      if (!total) grid.innerHTML = `<div class="empty" style="grid-column:1/-1">Keine Bilder gefunden.</div>`;
    } catch (e) { toast(e.message, true); } finally { loading = false; }
  };
  const io = new IntersectionObserver(es => { if (es[0].isIntersecting && offset < total) load(); }, { rootMargin: "800px" });
  io.observe($("#sentinel"));
  let t; $("#q").oninput = e => { clearTimeout(t); t = setTimeout(() => { F.q = e.target.value.trim(); load(true); }, 250); };
  $("#year").onchange = e => { F.year = e.target.value; load(true); };
  grid.onclick = grid.onkeydown = e => {
    if (e.type === "keydown" && e.key !== "Enter") return;
    const t = e.target.closest(".tile"); if (t) openLightbox(items, +t.dataset.i, () => offset < total ? load() : null);
  };
  views.images.cleanup = () => io.disconnect();
  await load(true);
};

let lb = { items: [], i: 0 };
function showLb() {
  const it = lb.items[lb.i]; if (!it) return;
  $("#lb-img").src = `/api/images/${it.id}/preview`;
  $("#lb-info").innerHTML = `${esc(it.filename)} · ${esc(fmtDate(it.taken_at))} · ${it.width}×${it.height} ${esc(it.format || "")}<br><span class="small muted">${esc(it.path)}</span>`;
}
function openLightbox(items, i, more) { lb = { items, i, more }; $("#lightbox").hidden = false; showLb(); }
const lbMove = d => { lb.i = Math.min(Math.max(lb.i + d, 0), lb.items.length - 1); showLb(); if (lb.i > lb.items.length - 10 && lb.more) lb.more(); };
$("#lb-close").onclick = () => $("#lightbox").hidden = true;
$("#lb-prev").onclick = () => lbMove(-1); $("#lb-next").onclick = () => lbMove(1);
$("#lightbox").onclick = e => { if (e.target.id === "lightbox") $("#lightbox").hidden = true; };
document.addEventListener("keydown", e => {
  if ($("#lightbox").hidden) return;
  if (e.key === "Escape") $("#lightbox").hidden = true; if (e.key === "ArrowLeft") lbMove(-1); if (e.key === "ArrowRight") lbMove(1);
});

views.settings = async (el) => {
  const s = await api("/settings"), u = s.usage, ms = s.model_status;
  const usedPct = u.total_bytes ? Math.round(100 * (u.total_bytes - u.free_bytes) / u.total_bytes) : 0;
  el.innerHTML = `<h1>Einstellungen</h1>
    <div class="panel"><h2 style="margin-top:0">Speicherort</h2>
      <div class="row"><code class="grow">${esc(s.storage_path)}</code></div>
      ${u.reachable ? "" : `<p class="err">Speicherort nicht erreichbar!</p>`}
      <p class="small muted">Frei: ${fmtBytes(u.free_bytes)} von ${fmtBytes(u.total_bytes)} (${usedPct}% belegt) · Anwendungsdaten: ${fmtBytes(u.used_bytes)}
        (Datenbank ${fmtBytes(u.sizes.database)}, Thumbnails ${fmtBytes(u.sizes.thumbnails)}, Vorschauen ${fmtBytes(u.sizes.previews)}, Modelle ${fmtBytes(u.sizes.models)})</p>
      <div class="row"><input class="grow" type="text" id="np" placeholder="Neuer Speicherort">
        <button class="secondary" id="pick">Ordner wählen …</button></div>
      <div class="row" style="margin-top:10px"><button id="migrate">Daten dorthin verschieben (kopieren)</button>
        <button class="secondary" id="link">Vorhandene Daten dort verknüpfen</button></div>
      <p class="small muted">„Kopieren“ legt eine verifizierte Kopie an; der alte Ordner bleibt unverändert bestehen und kann danach manuell gelöscht werden.
      „Verknüpfen“ nutzt bereits vorhandene Daten (z. B. nach manuellem Verschieben).</p></div>
    <div class="panel"><h2 style="margin-top:0">Embedding-Modell</h2>
      <p>Aktiv: <b>${esc(ms.resolved)}</b> ${ms.current ? `<span class="muted">(${esc(ms.current.name)}, Version ${esc(ms.current.version)}, ${ms.current.dim} Dim.)</span>` : '<span class="muted">(noch nicht geladen)</span>'}
        ${ms.semantic ? '<span class="badge ok">semantisch</span>' : '<span class="badge warn">Fallback, nicht semantisch</span>'}</p>
      <div class="row"><label>Modell <select id="model">
        ${["auto", "builtin-color", "open_clip:ViT-B-32:laion2b_s34b_b79k", "open_clip:ViT-B-16-SigLIP:webli"].map(m => `<option ${m === s.model ? "selected" : ""}>${esc(m)}</option>`).join("")}</select></label>
        <label>Gerät <select id="device">${["auto", "cpu", "cuda", "mps"].map(m => `<option ${m === s.device ? "selected" : ""}>${m}</option>`).join("")}</select></label>
        <label>Batchgröße <input type="number" id="bs" min="1" max="512" value="${s.batch_size}" style="width:80px"></label>
        <label>Worker <input type="number" id="wk" min="1" max="32" value="${s.workers}" style="width:70px"></label>
        <button id="save">Speichern</button></div>
      <p class="small muted">Bei Modellwechsel werden Embeddings des neuen Modells bei der nächsten Synchronisation erzeugt; vorhandene Embeddings anderer Modelle bleiben erhalten.</p>
      <table><tr><th>Modell</th><th>Version</th><th>Embeddings</th></tr>${ms.models.map(m => `<tr><td>${esc(m.id)}</td><td>${esc(m.version)}</td><td>${m.embedding_count}</td></tr>`).join("") || '<tr><td colspan="3" class="muted">Noch keine.</td></tr>'}</table>
      <div class="row" style="margin-top:12px"><button class="danger" id="rebuild">Embeddings des aktiven Modells neu erstellen</button></div></div>`;
  $("#pick").onclick = async () => { const p = await pickFolder("Neuen Speicherort wählen"); if (p) $("#np").value = p; };
  const setStorage = mode => guard(async () => {
    const path = $("#np").value.trim(); if (!path) return toast("Bitte einen Ordner angeben.", true);
    if (mode === "migrate" && !confirm("Daten verifiziert in den neuen Ordner kopieren?")) return;
    await api("/storage/set", { method: "POST", body: { path, mode } }); toast("Speicherort geändert."); route();
  });
  $("#migrate").onclick = setStorage("migrate"); $("#link").onclick = setStorage("link");
  $("#save").onclick = guard(async () => {
    await api("/settings", { method: "PUT", body: { model: $("#model").value, device: $("#device").value, batch_size: +$("#bs").value, workers: +$("#wk").value } });
    toast("Gespeichert."); route();
  });
  $("#rebuild").onclick = guard(async () => {
    if (!confirm("Alle Embeddings des aktiven Modells löschen und neu berechnen?")) return;
    await api("/embeddings/rebuild", { method: "POST", body: {} }); toast("Neuberechnung gestartet."); location.hash = "#dashboard";
  });
};

// ---------- Router ----------
let state = null;
async function route() {
  stopPolling(); views.images.cleanup?.();
  const el = $("#view");
  if (!state?.configured) { $("#nav").hidden = true; return views.setup(el); }
  $("#nav").hidden = false;
  const name = (location.hash.slice(1) in views) ? location.hash.slice(1) : "dashboard";
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.view === name));
  el.onclick = null;
  try { await views[name](el); } catch (e) { el.innerHTML = `<div class="panel err">${esc(e.message)}</div>`; }
}
async function boot() {
  try { state = await api("/state"); } catch (e) { $("#view").textContent = e.message; return; }
  if (!state.configured && state.location_error) toast(state.location_error + " Bitte Speicherort neu wählen oder Laufwerk verbinden.", true);
  route();
}
window.addEventListener("hashchange", route);
boot();
