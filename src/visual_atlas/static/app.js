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
      ${sessionInfo.admin ? `<div class="row" style="margin:18px 0"><button id="sync" ${c.sources ? "" : "disabled"}>Jetzt synchronisieren</button>
        ${c.sources ? "" : `<span class="muted">Füge zuerst eine <a href="#sources">Bildquelle</a> hinzu.</span>`}</div>` : ""}
      <div id="prog">${progressHtml(d.sync)}</div>`;
    bindSyncControls($("#prog"));
    if (sessionInfo.admin) {
      $("#sync").onclick = guard(() => startSync(null, j => $("#prog").innerHTML = progressHtml(j), () => draw()));
    }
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
      <div class="panel">${list.length ? `<table class="sources-table"><tr><th>Ordner</th><th>Bilder</th><th>Status</th><th>Letzte Sync</th><th></th></tr>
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
  let active = true, generation = 0, timer, io;
  views.images.cleanup = () => { active = false; generation++; clearTimeout(timer); io?.disconnect(); };
  let yrs;
  try { yrs = await api("/years"); } catch (e) { if (active) throw e; return; }
  if (!active) return;
  const F = { year: "", q: "", mode: "semantic", sort: "relevance", names: [], people: Object.create(null) };
  let offset = 0, total = 0, nextOffset = null, loading = null, items = [];
  const PAGE = 120;
  el.innerHTML = `<h1>Bilder</h1><div class="filters search-filters">
    <label class="search-query" for="q">Bilder durchsuchen
      <input type="text" id="q" placeholder="Suchbegriff eingeben …" autocomplete="off"></label>
    <label class="search-query" for="person-names">Personen (optional)
      <input type="text" id="person-names" placeholder="Namen, durch Komma getrennt" autocomplete="off"></label>
    <label>Suchmodus <select id="search-mode"><option value="semantic">Semantisch</option><option value="filename">Dateiname</option></select></label>
    <label>Aufnahmejahr <select id="year"><option value="">Alle</option>
      ${yrs.years.map(y => `<option value="${esc(y.year)}">${esc(y.year)} (${esc(y.count)})</option>`).join("")}
      <option value="unknown">Unbekannt (${esc(yrs.unknown)})</option></select></label>
    <label>Sortierung <select id="search-sort" disabled><option value="relevance">Relevanz</option><option value="newest">Neueste zuerst</option><option value="oldest">Älteste zuerst</option><option value="filename">Dateiname</option></select></label>
    </div><div id="search-people"></div>
    <p class="muted search-status" id="count" role="status" aria-live="polite"></p>
    <div class="grid" id="grid"></div><div id="sentinel" style="height:40px"></div>`;
  const grid = $("#grid", el), count = $("#count", el), sentinel = $("#sentinel", el);
  const people = $("#search-people", el), sort = $("#search-sort", el);
  const load = () => {
    if (loading) return loading;
    const request = generation, requestOffset = offset, search = !!F.q || F.names.length > 0;
    count.textContent = search ? "Suche läuft …" : "Bilder werden geladen …";
    const run = async () => {
      const p = new URLSearchParams({ offset: requestOffset, limit: PAGE });
      if (F.year === "unknown") p.set("unknown_year", "true"); else if (F.year) p.set("year", F.year);
      if (search) {
        p.set("q", F.q); p.set("mode", F.mode); p.set("sort", F.sort);
        F.names.forEach(name => {
          if (Object.hasOwn(F.people, name)) p.append("person_id", F.people[name]);
          else p.append("person_name", name);
        });
      }
      try {
        const r = await api((search ? "/search?" : "/images?") + p);
        if (!active || request !== generation) return;
        total = r.total;
        const base = items.length; items.push(...r.items);
        nextOffset = search ? r.next_offset : (requestOffset + r.items.length < total ? requestOffset + r.items.length : null);
        if (nextOffset != null && (nextOffset <= requestOffset || !r.items.length)) nextOffset = null;
        offset = nextOffset;
        grid.insertAdjacentHTML("beforeend", r.items.map((i, n) => `<div class="tile" tabindex="0" data-i="${base + n}">
          <div class="thumb"><img loading="lazy" decoding="async" alt="" src="/api/images/${encodeURIComponent(i.id)}/thumbnail"></div>
          <div class="meta"><div class="name" title="${esc(i.path)}">${esc(i.filename)}</div><div class="date">${esc(fmtDate(i.taken_at))}</div></div></div>`).join(""));
        count.textContent = r.status === "ok" || !search
          ? `${total ? `${total} ${total === 1 ? "Bild" : "Bilder"} gefunden.` : "Keine Bilder gefunden (0)."}${r.message ? " " + r.message : ""}`
          : (r.message || "Suche nicht verfügbar.");
        if (r.status === "ambiguous" && Array.isArray(r.people)) {
          people.className = "search-people";
          people.innerHTML = `<p>Bitte für jeden Namen eine Person auswählen:</p>${r.people.map((group, index) =>
            `<label>${esc(group.name)} <select data-person-group="${index}"><option value="">Bitte auswählen</option>${
              (group.candidates || []).map(candidate => `<option value="${esc(candidate.id)}">${esc(candidate.name)} (${esc(candidate.id)})</option>`).join("")
            }</select></label>`).join("")}<button type="button" class="secondary" id="apply-people">Auswahl übernehmen</button>`;
          $("#apply-people", people).onclick = () => {
            const selects = [...people.querySelectorAll("select")];
            if (selects.some(select => !select.value)) { count.textContent = "Bitte alle Personen auswählen."; return; }
            selects.forEach(select => { F.people[r.people[+select.dataset.personGroup].name] = select.value; });
            reset();
          };
        }
      } catch (e) {
        if (active && request === generation) {
          nextOffset = null;
          count.textContent = `Suche nicht verfügbar: ${e.message}`;
        }
      } finally {
        if (active && request === generation) {
          loading = null;
          if (nextOffset != null && sentinel.getBoundingClientRect().top < window.innerHeight + 800) load();
        }
      }
    };
    loading = run();
    return loading;
  };
  const reset = (delay = 0) => {
    generation++; clearTimeout(timer); loading = null; offset = 0; total = 0; nextOffset = null;
    items = []; grid.innerHTML = ""; people.innerHTML = "";
    $("#lightbox").hidden = true;
    sort.disabled = !F.q && !F.names.length;
    count.textContent = F.q || F.names.length ? "Suche läuft …" : "Bilder werden geladen …";
    if (delay) timer = setTimeout(load, delay); else load();
  };
  io = new IntersectionObserver(es => { if (es[0].isIntersecting && nextOffset != null) load(); }, { rootMargin: "800px" });
  io.observe(sentinel);
  $("#q", el).oninput = e => { F.q = e.target.value.trim(); reset(250); };
  $("#person-names", el).oninput = e => {
    F.names = [...new Set(e.target.value.split(",").map(name => name.trim()).filter(Boolean))];
    F.people = Object.create(null); reset(250);
  };
  $("#year", el).onchange = e => { F.year = e.target.value; reset(); };
  $("#search-mode", el).onchange = e => { F.mode = e.target.value; reset(); };
  sort.onchange = e => { F.sort = e.target.value; reset(); };
  grid.onclick = grid.onkeydown = e => {
    if (e.type === "keydown" && e.key !== "Enter") return;
    const t = e.target.closest(".tile"); if (t) openLightbox(items, +t.dataset.i, () => nextOffset != null ? load() : null);
  };
  await load();
};

views.clusters = async (el) => {
  const yrs = await api("/years");
  const filter = { year: "" };
  const PAGE_CLUSTERS = 100;
  const yearsQuery = () => filter.year === "unknown" ? "unknown_year=true"
    : filter.year ? `year=${encodeURIComponent(filter.year)}` : "";
  let diagnosticsEnabled = false;
  let mapRequest = 0, memberRequest = 0;
  let selected = null, memberItems = [], memberOffset = 0, memberTotal = 0, memberLoading = false;
  let detail = null;
  const loadMap = async (offset = 0) => {
    const requestId = ++mapRequest;
    memberRequest++;
    memberLoading = false;
    selected = null;
    if (detail) detail.innerHTML = "";
    const year = filter.year;
    const params = new URLSearchParams({ offset, limit: PAGE_CLUSTERS });
    const query = yearsQuery();
    if (query) new URLSearchParams(query).forEach((value, key) => params.set(key, value));
    if (diagnosticsEnabled && sessionInfo.local) params.set("diagnostics", "true");
    const data = await api("/clusters?" + params);
    if (requestId !== mapRequest || year !== filter.year) return;
    if (!data.semantic) {
      el.innerHTML = `<h1>Semantische Cluster</h1><div class="panel"><p class="err">${esc(data.reason)}</p>
        <p class="small muted">Das aktive Modell ist ein Farb-Fallback. Es werden keine semantischen Inseln angezeigt.</p>
        <a href="#settings">Auf dem Host ein lokales CLIP/SigLIP-Modell wählen</a></div>`;
      return;
    }
    el.innerHTML = `<div class="row"><h1 class="grow">Semantische Cluster</h1>
        ${sessionInfo.admin ? `<button class="secondary" id="cluster-rebuild">Layout neu berechnen</button>` : ""}</div>
      <div class="filters"><label>Aufnahmejahr <select id="cluster-year"><option value="">Alle</option>
        ${yrs.years.map(y => `<option value="${y.year}" ${filter.year === String(y.year) ? "selected" : ""}>${y.year} (${y.count})</option>`).join("")}
        <option value="unknown" ${filter.year === "unknown" ? "selected" : ""}>Unbekannt (${yrs.unknown})</option>
        </select></label>
        ${sessionInfo.admin ? `<div class="cluster-threshold">
          <label>Ausreißer-Zuordnung
            <select id="cluster-assignment-mode">
              <option value="adaptive" ${data.assignment_mode === "adaptive" ? "selected" : ""}>Adaptiv (empfohlen)</option>
              <option value="manual" ${data.assignment_mode === "manual" ? "selected" : ""}>Manueller Grenzwert</option>
              <option value="dbscan" ${data.assignment_mode === "dbscan" ? "selected" : ""}>Nur DBSCAN</option>
            </select>
          </label>
          <div id="cluster-manual-threshold" ${data.assignment_mode === "manual" ? "" : "hidden"}>
            <span class="small muted">großzügiger</span>
            <input id="cluster-threshold" type="range" min="0.50" max="0.98" step="0.01"
              value="${Number(data.manual_assignment_threshold ?? 0.92).toFixed(2)}">
            <span class="small muted">strenger</span>
            <output id="cluster-threshold-value">${Number(data.manual_assignment_threshold ?? 0.92).toFixed(2)}</output>
            <button class="secondary" id="cluster-threshold-reset">Manuellen Standardwert (0,92)</button>
          </div>
          <label class="small"><input id="cluster-diagnostics" type="checkbox" ${diagnosticsEnabled ? "checked" : ""}>
            Erweiterte lokale Diagnose</label>
        </div>` : ""}
        <span class="muted">${data.core_count} Kernbilder · ${data.assigned_count} nachträglich zugeordnet ·
          ${data.outlier_count} Ausreißer (vorher ${data.initial_outlier_count})</span></div>
      ${sessionInfo.admin ? `<section id="cluster-diagnostic-results"></section>` : ""}
      ${data.clusters.length || data.outlier_count ? `<div class="panel"><svg id="cluster-map" class="cluster-map" role="img"
        aria-label="Interaktive Karte semantischer Cluster" viewBox="0 0 10 7" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="cluster-selectors">${data.clusters.map(c => `<button class="secondary"
          data-select-cluster="${c.id}" title="${esc(c.name)}"
          aria-label="${esc(c.name)}, ${c.count} Bilder">${esc(c.name)} · ${c.count}</button>`).join("")}
          ${data.next_offset !== null ? `<button class="secondary" id="cluster-next">Weitere Inseln</button>` : ""}</div>
        <div class="row" style="margin-top:10px"><button class="secondary" id="cluster-zoom-in" aria-label="Vergrößern">+</button>
        <button class="secondary" id="cluster-zoom-out" aria-label="Verkleinern">−</button>
        <button class="secondary" id="cluster-reset">Ansicht zurücksetzen</button>
        <span class="small muted">Mit Maus oder Finger schwenken; Mausrad oder Pinch zoomt.</span></div></div>`
        : `<div class="empty">Noch keine gruppierbaren semantischen Embeddings vorhanden.</div>`}
      <p class="small muted">Die Anordnung basiert auf lokalen Bild-Embeddings. Nicht zugeordnete Ausreißer bleiben außerhalb der Inseln; das Layout bleibt bei Jahresfiltern stabil.</p>
      <section id="cluster-detail"></section>`;
    $("#cluster-year").onchange = e => { filter.year = e.target.value; loadMap(0); };
    const threshold = $("#cluster-threshold"), assignmentMode = $("#cluster-assignment-mode");
    const manualThreshold = $("#cluster-manual-threshold");
    if (threshold && assignmentMode) {
      const applyAssignment = guard(async (mode, value) => {
        const body = mode === "dbscan" ? { assignment_mode: mode }
          : { assignment_mode: mode, assignment_threshold: value };
        await api("/clusters/recalculate", { method: "POST", body });
        toast("Cluster-Zuordnung aktualisiert."); loadMap(0);
      });
      let thresholdTimer;
      const scheduleThreshold = value => {
        clearTimeout(thresholdTimer);
        thresholdTimer = setTimeout(() => applyAssignment("manual", value), 600);
      };
      threshold.oninput = () => {
        $("#cluster-threshold-value").textContent = Number(threshold.value).toFixed(2);
        scheduleThreshold(Number(threshold.value));
      };
      assignmentMode.onchange = () => {
        manualThreshold.hidden = assignmentMode.value !== "manual";
        applyAssignment(assignmentMode.value, Number(threshold.value));
      };
      $("#cluster-threshold-reset").onclick = () => {
        assignmentMode.value = "manual";
        manualThreshold.hidden = false;
        threshold.value = "0.92";
        $("#cluster-threshold-value").textContent = "0.92";
        applyAssignment("manual", 0.92);
      };
    }
    const diagnostics = $("#cluster-diagnostics");
    if (diagnostics) diagnostics.onchange = () => {
      diagnosticsEnabled = diagnostics.checked;
      loadMap(0);
    };
    const diagnosticData = data.diagnostics;
    if (diagnosticsEnabled && diagnosticData) {
      const distText = (label, distribution) => {
        const qs = distribution.quantiles;
        const summary = Object.keys(qs).length
          ? `p10 ${qs.p10.toFixed(2)} · p50 ${qs.p50.toFixed(2)} · p90 ${qs.p90.toFixed(2)}`
          : "keine Kandidaten";
        const histogram = distribution.histogram.counts.map((count, index) =>
          `${distribution.histogram.edges[index].toFixed(1)}–${distribution.histogram.edges[index + 1].toFixed(1)}: ${count}`).join(" · ");
        return `<p><b>${label}:</b> ${summary}<br><span class="small muted">Histogramm: ${histogram || "keine Kandidaten"}</span></p>`;
      };
      const reasons = diagnosticData.rejections;
      let explanation = "";
      if (data.assignment_mode === "dbscan" && diagnosticData.initial_outlier_count) {
        explanation = "Nur DBSCAN ist aktiv; die zweite Zuordnungsstufe ist ausgeschaltet.";
      } else if (diagnosticData.initial_outlier_count && !diagnosticData.assigned_count) {
        if (reasons.no_candidates === diagnosticData.initial_outlier_count) {
          explanation = "Es gab keine Kerncluster als Zuordnungsziel.";
        } else if (reasons.threshold) {
          explanation = "Alle geprüften Kandidaten lagen unter dem erforderlichen Ähnlichkeitsgrenzwert.";
        } else if (reasons.margin) {
          explanation = "Die besten Kandidaten waren nicht eindeutig genug (zu kleiner Abstand).";
        }
      }
      $("#cluster-diagnostic-results").innerHTML = `<div class="panel small">
        <b>Lokale Diagnose · ${diagnosticData.cluster_count} Cluster · ${diagnosticData.core_count} Kernbilder</b>
        <p>${diagnosticData.assigned_count} zugeordnet · ${diagnosticData.outlier_count} Ausreißer ·
          Ablehnungen: Grenzwert ${reasons.threshold}, Mehrdeutigkeit ${reasons.margin},
          keine Kandidaten ${reasons.no_candidates}</p>
        ${distText("Top-1-Ähnlichkeit", diagnosticData.top1)}
        ${distText("Top-2-Ähnlichkeit", diagnosticData.top2)}
        ${distText("Top-1/Top-2-Margin", diagnosticData.margins)}
        ${explanation ? `<p>${explanation}</p>` : ""}
        <p class="muted">Aggregierte lokale Statistik; keine Pfade, Bilder oder Rohvektoren.</p>
      </div>`;
    }
    const rebuild = $("#cluster-rebuild");
    if (rebuild) rebuild.onclick = guard(async () => {
        await api("/clusters/recalculate", { method: "POST" });
        toast("Cluster-Layout wurde neu berechnet."); loadMap(0);
      });
    const nextPage = $("#cluster-next");
    if (nextPage) nextPage.onclick = () => loadMap(data.next_offset);
    if (!data.clusters.length && !data.outlier_count) return;
    const svg = $("#cluster-map");
    const margin = 0.35;
    const minX = Math.min(...data.clusters.map(c => c.x - c.radius),
      ...data.outliers.map(p => p.x ?? 0), 0) - margin;
    const maxX = Math.max(...data.clusters.map(c => c.x + c.radius),
      ...data.outliers.map(p => p.x ?? 0), 1) + margin;
    const minY = Math.min(...data.clusters.map(c => c.y - c.radius),
      ...data.outliers.map(p => p.y ?? 0), 0) - margin;
    const maxY = Math.max(...data.clusters.map(c => c.y + c.radius),
      ...data.outliers.map(p => p.y ?? 0), 1) + margin;
    let box = { x: minX, y: minY, w: Math.max(1, maxX - minX), h: Math.max(1, maxY - minY) };
    const home = { ...box };
    const palette = ["#5798ff", "#ab7cff", "#39b99a", "#f0a45e", "#e278a6", "#58b8ca"];
    const islandPath = cluster => {
      const points = Array.from({ length: 12 }, (_, i) => {
        const angle = 2 * Math.PI * i / 12;
        const variation = (parseInt(cluster.id[i % cluster.id.length], 16) || 0) / 16;
        const radius = cluster.radius * (.82 + variation * .12);
        return [cluster.x + Math.cos(angle) * radius, cluster.y + Math.sin(angle) * radius];
      });
      const midpoint = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      let path = `M ${midpoint(points.at(-1), points[0]).join(" ")}`;
      points.forEach((point, i) => { path += ` Q ${point.join(" ")} ${midpoint(point, points[(i + 1) % points.length]).join(" ")}`; });
      return path + " Z";
    };
    svg.setAttribute("viewBox", `${box.x} ${box.y} ${box.w} ${box.h}`);
    svg.innerHTML = `<defs>${data.clusters.slice(0, 80).map(c => `<clipPath id="clip-${c.id}">
      <circle cx="${c.x}" cy="${c.y - c.radius * .12}" r="${c.radius * .39}"/></clipPath>`).join("")}</defs>
      <g id="cluster-layer">${data.clusters.map((c, i) => {
        const color = palette[i % palette.length], r = c.radius, representative = c.representatives[0];
        const shortName = c.name.length > 16 ? `${c.name.slice(0, 15)}…` : c.name;
        return `<g class="cluster-island" tabindex="0" role="button" data-cluster="${c.id}"
          aria-label="${esc(c.name)}, ${c.count} Bilder">
          <title>${esc(c.name)} · ${c.count} Bilder</title>
          <path d="${islandPath(c)}" fill="${color}" fill-opacity=".17" stroke="${color}" stroke-width=".035"/>
          <circle cx="${c.x}" cy="${c.y}" r="${r * .72}" fill="${color}" fill-opacity=".08"/>
          ${c.map_points.map(p => `<circle class="cluster-member-point" cx="${p[0]}" cy="${p[1]}" r=".018"/>`).join("")}
          ${representative && i < 80 ? `<image loading="lazy" href="/api/images/${representative}/thumbnail"
          x="${c.x - r * .39}" y="${c.y - r * .51}" width="${r * .78}" height="${r * .78}"
          preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-${c.id})"/>` : ""}
          <text class="cluster-svg-label" x="${c.x}" y="${c.y + r * .44}">${esc(shortName)}</text>
          <text class="cluster-svg-label" x="${c.x}" y="${c.y + r * .59}">${c.count} Bilder</text></g>`;
      }).join("")}${data.outliers.slice(0, 300).map(p => `<circle class="cluster-point" cx="${p.x}" cy="${p.y}" r=".025"/>`).join("")}
      </g>`;

    const setBox = next => { box = next; svg.setAttribute("viewBox", `${box.x} ${box.y} ${box.w} ${box.h}`); };
    const zoomAt = (factor, px = .5, py = .5) => {
      const w = box.w * factor, h = box.h * factor;
      setBox({ x: box.x + box.w * px * (1 - factor), y: box.y + box.h * py * (1 - factor), w, h });
    };
    $("#cluster-zoom-in").onclick = () => zoomAt(.8);
    $("#cluster-zoom-out").onclick = () => zoomAt(1.25);
    $("#cluster-reset").onclick = () => setBox({ ...home });
    svg.onwheel = e => {
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      zoomAt(e.deltaY < 0 ? .85 : 1.18, (e.clientX - rect.left) / rect.width,
        (e.clientY - rect.top) / rect.height);
    };
    const pointers = new Map();
    let gesture = null, dragged = false, suppressClick = false;
    const pointerDistance = values => Math.hypot(values[0].x - values[1].x, values[0].y - values[1].y);
    svg.onpointerdown = e => {
      const captureTarget = e.target.closest("[data-cluster]") || svg;
      captureTarget.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      dragged = false;
      const values = [...pointers.values()];
      gesture = values.length > 1
        ? { box: { ...box }, distance: pointerDistance(values), midpoint: { x: (values[0].x + values[1].x) / 2, y: (values[0].y + values[1].y) / 2 } }
        : { box: { ...box }, x: e.clientX, y: e.clientY };
    };
    svg.onpointermove = e => {
      if (!pointers.has(e.pointerId) || !gesture) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const values = [...pointers.values()], rect = svg.getBoundingClientRect();
      if (values.length > 1 && gesture.distance > 0) {
        const distance = pointerDistance(values), factor = gesture.distance / distance;
        const cx = gesture.midpoint.x, cy = gesture.midpoint.y;
        const px = (cx - rect.left) / rect.width, py = (cy - rect.top) / rect.height;
        const w = gesture.box.w * factor, h = gesture.box.h * factor;
        setBox({ x: gesture.box.x + gesture.box.w * px - w * px, y: gesture.box.y + gesture.box.h * py - h * py, w, h });
        dragged = true;
      } else if (values.length === 1) {
        const dx = (e.clientX - gesture.x) * gesture.box.w / rect.width;
        const dy = (e.clientY - gesture.y) * gesture.box.h / rect.height;
        setBox({ ...gesture.box, x: gesture.box.x - dx, y: gesture.box.y - dy });
        if (Math.abs(dx) + Math.abs(dy) > .02) dragged = true;
      }
    };
    const endPointer = e => {
      pointers.delete(e.pointerId);
      if (dragged) { suppressClick = true; setTimeout(() => { suppressClick = false; }, 180); }
      const remaining = [...pointers.values()];
      gesture = remaining.length ? { box: { ...box }, x: remaining[0].x, y: remaining[0].y } : null;
    };
    svg.onpointerup = endPointer; svg.onpointercancel = endPointer;
    detail = $("#cluster-detail");
    const renderMembers = () => {
      const selectedCluster = data.clusters.find(c => c.id === selected);
      detail.innerHTML = `<div class="row"><h2 class="grow">${esc(selectedCluster?.name || "Cluster")} · ${memberTotal} Bilder</h2>
        <button class="secondary" id="cluster-close">Schließen</button></div>
        <div class="grid" id="cluster-grid">${memberItems.map((item, i) => `<div class="tile" tabindex="0" data-member="${i}">
          <div class="thumb"><img loading="lazy" decoding="async" alt="" src="/api/images/${item.id}/thumbnail"></div>
          <div class="meta"><div class="name">${esc(item.filename)}</div><div class="date">${esc(fmtDate(item.taken_at))}</div></div></div>`).join("")}</div>
        ${memberOffset < memberTotal ? `<button class="secondary" id="cluster-more">Weitere Bilder laden</button>` : ""}
        <span class="small muted">${selectedCluster ? `${selectedCluster.count} im gewählten Jahr` : ""}</span>`;
      $("#cluster-close").onclick = () => { selected = null; detail.innerHTML = ""; };
      const more = $("#cluster-more");
      if (more) more.onclick = guard(loadMembers);
      const grid = $("#cluster-grid");
      if (grid) grid.onclick = grid.onkeydown = e => {
        if (e.type === "keydown" && e.key !== "Enter") return;
        const tile = e.target.closest(".tile");
        if (tile) openLightbox(memberItems, +tile.dataset.member, loadMembers);
      };
    };
    async function loadMembers(reset = false) {
      if ((memberLoading && !reset) || !selected) return;
      const clusterId = selected, year = filter.year, requestId = ++memberRequest;
      memberLoading = true;
      try {
        if (reset) { memberItems = []; memberOffset = 0; }
        const offset = reset ? 0 : memberOffset;
        const query = new URLSearchParams({ offset, limit: 100 });
        const yearQuery = yearsQuery();
        if (yearQuery) new URLSearchParams(yearQuery).forEach((value, key) => query.set(key, value));
        const result = await api(`/clusters/${clusterId}/images?${query}`);
        if (requestId !== memberRequest || clusterId !== selected || year !== filter.year) return;
        memberItems.push(...result.items); memberOffset += result.items.length; memberTotal = result.total;
        renderMembers();
      } finally {
        if (requestId === memberRequest) memberLoading = false;
      }
    }
    const selectCluster = guard(async clusterId => {
      selected = clusterId;
      await loadMembers(true);
    });
    svg.onclick = async e => {
      if (suppressClick) return;
      const island = e.target.closest("[data-cluster]");
      if (island) await selectCluster(island.dataset.cluster);
    };
    svg.onkeydown = e => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const island = e.target.closest("[data-cluster]");
      if (island) { e.preventDefault(); selectCluster(island.dataset.cluster); }
    };
    svg.closest(".panel").onclick = e => {
      const button = e.target.closest("[data-select-cluster]");
      if (button) selectCluster(button.dataset.selectCluster);
    };
  };
  await loadMap();
};

let lb = { items: [], i: 0 };
function showLb() {
  const it = lb.items[lb.i]; if (!it) return;
  $("#lb-img").src = `/api/images/${encodeURIComponent(it.id)}/preview`;
  $("#lb-img").alt = it.filename || "";
  $("#lb-info").innerHTML = `${esc(it.filename)} · ${esc(fmtDate(it.taken_at))} · ${esc(it.width)}×${esc(it.height)} ${esc(it.format || "")}<br><span class="small muted">${esc(it.path)}</span>`;
}
function openLightbox(items, i, more) { lb = { items, i, more }; $("#lightbox").hidden = false; showLb(); }
const lbMove = async d => {
  if (d > 0 && lb.i >= lb.items.length - 1 && lb.more) await lb.more();
  lb.i = Math.min(Math.max(lb.i + d, 0), lb.items.length - 1);
  showLb();
  if (lb.i > lb.items.length - 10 && lb.more) lb.more();
};
$("#lb-close").onclick = () => $("#lightbox").hidden = true;
$("#lb-prev").onclick = () => lbMove(-1); $("#lb-next").onclick = () => lbMove(1);
$("#lightbox").onclick = e => { if (e.target.id === "lightbox") $("#lightbox").hidden = true; };
let swipeStart = null;
$("#lightbox").onpointerdown = e => {
  if (e.target.id === "lb-img") swipeStart = { x: e.clientX, y: e.clientY };
};
$("#lightbox").onpointerup = e => {
  if (!swipeStart) return;
  const dx = e.clientX - swipeStart.x, dy = e.clientY - swipeStart.y;
  swipeStart = null;
  if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy)) lbMove(dx < 0 ? 1 : -1);
};
$("#lightbox").onpointercancel = () => { swipeStart = null; };
document.addEventListener("keydown", e => {
  if ($("#lightbox").hidden) return;
  if (e.key === "Escape") $("#lightbox").hidden = true; if (e.key === "ArrowLeft") lbMove(-1); if (e.key === "ArrowRight") lbMove(1);
});

views.settings = async (el) => {
  const [s, lan] = await Promise.all([api("/settings"), api("/lan")]), u = s.usage, ms = s.model_status;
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
  el.insertAdjacentHTML("beforeend", `<div class="panel"><h2 style="margin-top:0">Sicherer Heimnetz-Zugriff</h2>
    <p>${lan.password_configured ? '<span class="badge ok">Passwort eingerichtet</span>' : '<span class="badge warn">Nicht eingerichtet</span>'}
      · Servermodus: ${lan.enabled ? '<span class="badge ok">HTTPS-LAN aktiviert</span>' : "nur localhost"}</p>
    ${lan.enabled && lan.hosts.length ? `<p class="small">Erlaubte URL(s): ${lan.hosts.map(h => `<code>https://${esc(h)}</code>`).join(" · ")}</p>` : ""}
    <p class="small muted">LAN-Zugriff ist standardmäßig aus. Lege hier lokal ein starkes Passwort fest, richte ein vertrauenswürdiges TLS-Zertifikat ein und starte Visual Atlas danach ausdrücklich mit <code>--lan</code>. Ohne TLS/Passwort bleibt jeder Netzwerkzugriff gesperrt. Speicherort, Quellen, Modell und Embedding-Löschen bleiben lokal.</p>
    <div class="row"><input type="password" id="lan-password" autocomplete="new-password" class="grow"
      placeholder="Neues Passwort (mindestens 14 Zeichen)" minlength="14" maxlength="256">
      <button id="lan-save">Passwort festlegen</button>
      <button id="lan-clear" class="danger" ${lan.password_configured ? "" : "disabled"}>Passwort entfernen</button></div></div>`);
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
  $("#lan-save").onclick = guard(async () => {
    const password = $("#lan-password").value;
    if (password.length < 14) return toast("Das Passwort muss mindestens 14 Zeichen lang sein.", true);
    await api("/lan/password", { method: "POST", body: { password } });
    $("#lan-password").value = ""; toast("Passwort sicher gespeichert. LAN-Zugriff beim Neustart ausdrücklich aktivieren.");
    route();
  });
  $("#lan-clear").onclick = guard(async () => {
    if (!confirm("LAN-Passwort entfernen? Dadurch werden alle LAN-Sitzungen ungültig.")) return;
    await api("/lan/password", { method: "DELETE" }); toast("LAN-Passwort entfernt."); route();
  });
};

// ---------- Router ----------
let state = null;
let sessionInfo = { local: true, admin: true, lan_enabled: false };
async function route() {
  stopPolling(); views.images.cleanup?.();
  const el = $("#view");
  if (!state?.configured) { $("#nav").hidden = true; return views.setup(el); }
  $("#nav").hidden = false;
  let name = (location.hash.slice(1) in views) ? location.hash.slice(1) : "dashboard";
  if (!sessionInfo.admin && ["sources", "settings"].includes(name)) {
    location.hash = "#dashboard"; name = "dashboard";
  }
  document.querySelectorAll("[data-admin-only]").forEach(a => { a.hidden = !sessionInfo.admin; });
  $("#logout").hidden = !sessionInfo.lan_enabled || sessionInfo.local;
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.view === name));
  $("#nav").classList.remove("expanded"); $("#nav-toggle").setAttribute("aria-expanded", "false");
  $("#nav-toggle").setAttribute("aria-label", "Navigation öffnen");
  el.onclick = null;
  try { await views[name](el); } catch (e) { el.innerHTML = `<div class="panel err">${esc(e.message)}</div>`; }
}
function showLogin() {
  const el = $("#view");
  $("#nav").hidden = true;
  el.innerHTML = `<form class="panel login" id="login-form"><h1>Visual Atlas anmelden</h1>
    <p class="muted">Geschützter Zugriff im privaten Heimnetz. Der Host muss eingeschaltet und im selben WLAN/VPN erreichbar sein.</p>
    <label for="login-password">Passwort</label><input type="password" id="login-password" autocomplete="current-password" required>
    <button style="margin-top:12px">Anmelden</button></form>`;
  $("#login-form").onsubmit = async e => {
    e.preventDefault();
    try {
      await api("/login", { method: "POST", body: { password: $("#login-password").value } });
      await boot();
    } catch (error) { toast(error.message, true); }
  };
  $("#login-password").focus();
}
async function boot() {
  try {
    sessionInfo = await api("/session");
    if (sessionInfo.lan_enabled && !sessionInfo.authenticated && !sessionInfo.local) {
      state = null; showLogin(); return;
    }
    state = await api("/state");
  } catch (e) { $("#view").textContent = e.message; return; }
  if (!state.configured && state.location_error) toast(state.location_error + " Bitte Speicherort neu wählen oder Laufwerk verbinden.", true);
  route();
}
window.addEventListener("hashchange", route);
$("#nav-toggle").onclick = () => {
  const expanded = $("#nav").classList.toggle("expanded");
  $("#nav-toggle").setAttribute("aria-expanded", String(expanded));
  $("#nav-toggle").setAttribute("aria-label", expanded ? "Navigation schließen" : "Navigation öffnen");
};
$("#nav-links").onclick = e => { if (e.target.closest("a")) $("#nav").classList.remove("expanded"); };
$("#logout").onclick = guard(async () => { await api("/logout", { method: "POST", body: {} }); await boot(); });
boot();
