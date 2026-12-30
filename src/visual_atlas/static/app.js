"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtBytes = n => { if (n == null) return "–"; const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (n >= 1024 && i < 4) { n /= 1024; i++; } return (i ? n.toFixed(1) : n) + " " + u[i]; };
const fmtDate = s => s ? new Date(s.length <= 19 && !s.endsWith("Z") ? s : s).toLocaleDateString("de-DE", { year: "numeric", month: "short", day: "numeric" }) : "Datum unbekannt";
const fmtTime = s => s ? new Date(s + "Z").toLocaleString("de-DE") : "noch nie";

async function api(path, opts = {}) {
  const o = { method: opts.method || "GET", headers: {} };
  const personImages = /^\/images\/?\?/.test(path) &&
    new URLSearchParams(path.slice(path.indexOf("?") + 1).split("#", 1)[0]).has("person_id");
  if (/^\/(?:faces|people|search)(?:\/|\?|$)/.test(path) ||
      /^\/images\/[^/?]+\/faces(?:\?|$)/.test(path) || personImages) {
    o.cache = "no-store";
  }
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

const canManageFaces = () => sessionInfo.admin && sessionInfo.local;
const faceDownloadIsActive = job =>
  ["running", "cancelling", "cleaning", "loading"].includes(job?.state);
const faceNotice = `<p class="small muted face-notice">Gesichtserkennung ist freiwillig und standardmäßig aus.
  Gesichtsdaten sind sensibel und werden ausschließlich lokal verarbeitet. Vorschläge sind unsicher,
  keine festgestellten Identitäten; bitte prüfen und bestätigen oder unbekannt lassen.
  Originalbilder bleiben unverändert.</p>`;
function personOptions(persons, selected = "") {
  return persons.map(p => `<option value="${esc(p.id)}" ${String(p.id) === String(selected) ? "selected" : ""}>${esc(p.name || "Unbenannte Person")}</option>`).join("");
}
function personFilterHtml(persons, filter, prefix, searchView = false) {
  if (searchView || !persons.length) return "";
  return `<fieldset class="person-filter"><legend>Bestätigte Personen · über alle Cluster hinweg</legend>
    <label for="${prefix}-persons">Personen (Mehrfachauswahl)</label>
    <select id="${prefix}-persons" multiple aria-label="Personen für Bildfilter">${persons.map(p =>
      `<option value="${esc(p.id)}" ${filter.personIds.includes(String(p.id)) ? "selected" : ""}>${esc(p.name || "Unbenannte Person")}</option>`).join("")}</select>
    <label>Verknüpfung <select id="${prefix}-person-mode">
      <option value="and" ${filter.personMode === "and" ? "selected" : ""}>AND · alle Personen</option>
      <option value="or" ${filter.personMode === "or" ? "selected" : ""}>OR · mindestens eine</option>
    </select></label><button class="secondary" id="${prefix}-person-clear">Personenfilter löschen</button>
    <span class="small muted">Nur bestätigte Zuordnungen zählen, keine automatischen Vorschläge.</span></fieldset>`;
}
function bindPersonFilter(root, filter, prefix, reload) {
  const select = $(`#${prefix}-persons`, root);
  if (!select) return;
  select.onchange = () => { filter.personIds = Array.from(select.selectedOptions, o => o.value); reload(); };
  $(`#${prefix}-person-mode`, root).onchange = e => { filter.personMode = e.target.value; reload(); };
  $(`#${prefix}-person-clear`, root).onclick = () => {
    filter.personIds = [];
    Array.from(select.options).forEach(o => { o.selected = false; });
    reload();
  };
}
function appendPersonFilter(params, filter) {
  filter.personIds.forEach(id => params.append("person_id", id));
  if (filter.personIds.length) params.set("person_mode", filter.personMode);
}
async function faceContext() {
  if (!canManageFaces()) return { available: false, enabled: false, people: [] };
  try {
    const settings = await api("/faces/settings");
    try {
      const people = settings.enabled ? (await api("/people")).people : [];
      return { available: true, ...settings, people };
    } catch (e) {
      return { available: true, ...settings, people: [], error: e.message };
    }
  } catch (e) {
    return { available: false, enabled: false, people: [], error: e.message };
  }
}
const faceStateName = state => ({ confirmed: "Bestätigt", unknown: "Unbekannt", unreviewed: "Ungeprüft" }[state] || "Ungeprüft");
function faceCrop(face, image) {
  const box = face.box?.map(Number), width = Number(image.width), height = Number(image.height);
  if (!box || box.length !== 4 || !box.every(Number.isFinite) || box[2] <= 0 || box[3] <= 0 || !(width > 0 && height > 0)) return "";
  const scale = 96 / Math.max(box[2], box[3]);
  return `<div class="face-crop" aria-label="Gesichtsausschnitt"><img alt="Gesichtsausschnitt"
    src="/api/images/${encodeURIComponent(image.id)}/preview"
    style="width:${width * scale}px;height:${height * scale}px;left:${-box[0] * scale}px;top:${-box[1] * scale}px"></div>`;
}

async function pickFolder(title) {
  try { return (await api("/dialog/folder?title=" + encodeURIComponent(title), { method: "POST" })).path; }
  catch (e) { toast(e.message, true); return null; }
}

function faceModelSummary(faces) {
  return faces.yunet_available && faces.sface_available
    ? "Beide Modelle sind lokal vorhanden. Kein erneuter Download oder Import nötig."
    : "Für die Gesichtserkennung fehlen noch lokale Modelle. Fehlende Modelle kannst du manuell herunterladen.";
}
function faceModelControlsHtml(faces) {
  const kinds = ["yunet", "sface"];
  return `<h3>Lokale Modelle</h3>
    <p id="face-model-summary" class="small muted">${faceModelSummary(faces)}</p>
    <p class="small muted">Fehlende Modelle herunterladen: optional und nur, wenn du den Download ausdrücklich startest (OpenCV Zoo).
      Fotos, Gesichter und andere persönliche Daten werden nicht übertragen. Ein Download aktiviert die Gesichtserkennung nicht.</p>
    <div class="panel face-downloads">
      ${kinds.map(kind => {
        const label = kind === "yunet" ? "YuNet" : "SFace";
        const ready = !!faces[`${kind}_available`];
        return `<div class="row"><span class="grow"><b>${label} · ${kind === "yunet" ? "Gesichter finden" : "Gesichter vergleichen"}</b><br>
          <span class="small muted" id="face-${kind}-status">${ready ? "Lokales Modell vorhanden" : "Noch keine lokale Modell-Datei"}</span></span>
          <button type="button" class="secondary" id="face-${kind}-download" ${ready ? "hidden disabled" : ""}>${label} herunterladen</button></div>`;
      }).join("")}
      <div id="face-download-status" role="status" aria-live="polite"></div>
    </div>
    <details class="technical-details" id="face-model-advanced" ${faces.error && (!faces.yunet_available || !faces.sface_available) ? "open" : ""}>
      <summary>Erweitert: Modelle manuell auswählen und Modelldetails</summary>
      <p class="small muted">Wenn beide Modelle vorhanden sind, ist kein manueller Import nötig.</p>
      ${kinds.map(kind => {
        const model = faces.download_models?.[kind] || {};
        const label = kind === "yunet" ? "YuNet" : "SFace";
        return `<div class="row"><span class="grow"><b>${label}</b><br><span class="small muted">
          OpenCV Zoo · ${esc(model.version || "")} · ${esc(model.license || "")} · ${fmtBytes(model.size)} · ${esc(model.attribution || "")}
          </span><br><span class="small muted">OpenCV Zoo commit ${esc(model.commit || "")}</span></span>
          <button type="button" class="secondary" id="face-${kind}-import">ONNX-Datei auswählen …</button></div>`;
      }).join("")}
      <p class="small muted">Manueller Import bleibt verfügbar. Nur Modelle aus vertrauenswürdiger Quelle importieren;
        die Prüfsumme muss unabhängig bezogen werden. Sie allein belegt keine Herkunft. OpenCV lädt die Datei lokal;
        die Schnittstellenprüfung beweist weder Herkunft noch Sicherheit. Registrierte Importe können nach erneuter
        Prüfung automatisch erkannt werden; bestehende Modellpfade bleiben erhalten.
        Lizenz: YuNet MIT, SFace Apache-2.0 laut OpenCV-Zoo; Rechte und Trainerdaten selbst prüfen.</p>
    </details>`;
}
function applyFaceModelStatus(faces, root, busy) {
  const summary = $("#face-model-summary", root);
  if (summary) summary.textContent = faceModelSummary(faces);
  for (const kind of ["yunet", "sface"]) {
    const ready = !!faces[`${kind}_available`];
    const downloadButton = $(`#face-${kind}-download`, root);
    const importButton = $(`#face-${kind}-import`, root);
    const modelStatus = $(`#face-${kind}-status`, root);
    if (downloadButton) { downloadButton.disabled = busy || ready; downloadButton.hidden = ready; }
    if (importButton) importButton.disabled = busy;
    if (modelStatus) modelStatus.textContent = ready ? "Lokales Modell vorhanden" : "Noch keine lokale Modell-Datei";
  }
}
async function pickFaceModel(kind) {
  try {
    const label = kind === "yunet" ? "YuNet" : "SFace";
    if (!confirm(`Nur ein vertrauenswürdiges ${label}-Modell importieren. Bekannte OpenCV-Zoo-Modelle werden automatisch geprüft. Für andere Modelle wählen Sie anschließend eine SHA-256-Datei aus einem separaten Ordner, die Sie unabhängig aus einer vertrauenswürdigen Quelle bezogen haben. Keine mitgelieferte Prüfsummen-Sidecar-Datei verwenden. Eine Prüfsumme beweist weder Herkunft noch Lizenz; der manuelle Import löst keinen Download aus. Fortfahren?`)) return;
    const result = await api("/faces/models/import", { method: "POST", body: { kind, trusted: true } });
    if (result.cancelled) return;
    toast(kind === "yunet" ? "YuNet-Modell lokal importiert." : "SFace-Modell lokal importiert.");
  } catch (e) { toast(e.message, true); }
}

let faceDownloadPoller = null;
let faceDownloadGeneration = 0;
function stopFaceDownloadPolling() {
  faceDownloadGeneration++;
  clearTimeout(faceDownloadPoller);
  faceDownloadPoller = null;
}

let poller = null;
function stopPolling() { clearInterval(poller); poller = null; }

// ---------- Sync-Fortschritt ----------
const PHASES = { scanning: "Fotos suchen", importing: "Fotos übernehmen", embedding: "Suche vorbereiten", faces: "Gesichter indexieren" };
function dashboardModelLabel(model) {
  const resolved = String(model.resolved || "");
  const currentName = String(model.current?.name || "");
  if (/synthetic|demo-fixture/i.test(resolved) || /synthetische demo/i.test(currentName))
    return `Modell: ${currentName || "Synthetische Demo (kein echtes Modell)"}`;
  if (model.current?.backend === "open_clip" || resolved.startsWith("open_clip:"))
    return "Modell: Open CLIP";
  if (resolved === "builtin-color") return "Modell: Farb-Fallback";
  return `Modell: ${currentName || resolved || "unbekannt"}`;
}
const LAST_SYNC_STATES = {
  running: "Läuft",
  completed: "Abgeschlossen",
  cancelled: "Abgebrochen",
  failed: "Fehlgeschlagen",
  interrupted: "Unterbrochen",
};
const FACE_IMAGE_ERRORS = {
  unavailable: "Bild nicht mehr verfügbar",
  unreadable: "Bilddatei konnte nicht gelesen werden",
  changed: "Bildinhalt hat sich seit der Erfassung geändert",
  too_large: "Bild überschreitet die Größenbegrenzung",
  invalid_image: "Bildformat beschädigt oder nicht lesbar",
};
const FACE_STOP_REASONS = {
  configuration: "Bitte die lokalen Modelle, Einstellungen und Dateizugriffsrechte prüfen.",
  disabled: "Die Gesichtserkennung ist ausgeschaltet.",
  database: "Der lokale Index konnte nicht gelesen oder gespeichert werden.",
  analysis: "Die lokale Analyse konnte nicht sicher fortgesetzt werden. Bitte Modell und Einstellungen prüfen.",
};
function faceProgressHtml(faces) {
  if (!faces) return "";
  const title = { running: "Gesichter werden indexiert", completed: "Gesichtsindexierung abgeschlossen",
    partial: "Gesichtsindexierung mit Bildfehlern abgeschlossen", cancelled: "Gesichtsindexierung abgebrochen",
    failed: "Gesichtsindexierung nicht abgeschlossen" }[faces.status] || "Gesichtsindexierung";
  const errors = Object.entries(faces.errors || {});
  return `<section class="face-progress"><p><b>${esc(title)}</b></p>
    <div class="stats">
      <div><b>${esc(faces.indexed)}</b><span>Bilder indexiert</span></div>
      <div><b>${esc(faces.already_current)}</b><span>bereits aktuell</span></div>
      <div><b class="${faces.failed ? "err" : ""}">${esc(faces.failed)}</b><span>Bildfehler</span></div>
      <div><b>${esc(faces.retryable)}</b><span>erneut versuchen</span></div>
    </div>
    ${faces.total === 0 ? '<p class="small muted">Keine neuen Bilder zu indexieren.</p>' : ''}
    ${errors.length ? `<ul class="small">${errors.map(([reason, count]) => `<li>${esc(FACE_IMAGE_ERRORS[reason] || "Bilddatei konnte nicht verarbeitet werden")}: ${esc(count)}</li>`).join("")}</ul>` : ""}
    ${faces.retryable ? '<p class="small muted">Fehlgeschlagene Bilder werden beim nächsten Aktualisieren erneut geprüft, sofern sie verfügbar sind.</p>' : ""}
    ${faces.reason ? `<p class="err small">${esc(FACE_STOP_REASONS[faces.reason] || "Die Gesichtsindexierung konnte nicht sicher fortgesetzt werden.")}</p>` : ""}
  </section>`;
}
function lastSyncLabel(run) {
  if (!run) return "";
  if (run.state === "completed" && run.stats?.faces?.status === "partial") return "Abgeschlossen mit Gesichtsbildfehlern";
  return LAST_SYNC_STATES[run.state] || run.state;
}
function progressHtml(j) {
  if (!j || j.state === "idle") return "";
  const s = j.stats, phase = PHASES[j.phase] || "Schrittfortschritt";
  const knownTotal = Number.isFinite(j.total) && j.total > 0;
  const done = knownTotal ? Math.max(0, Math.min(j.done, j.total)) : 0;
  const sourceDone = Math.max(0, Math.min(j.sources_completed, j.source_total));
  const currentSource = j.running && ["scanning", "importing"].includes(j.phase) && j.source_index > 0;
  const stateTxt = j.state === "completed" && s.faces?.status === "partial" ? "Abgeschlossen mit Bildfehlern" :
    { running: PHASES[j.phase] || "Läuft", cancelling: "Wird abgebrochen …", completed: "Abgeschlossen", cancelled: "Abgebrochen", failed: "Fehlgeschlagen" }[j.state];
  return `<div class="panel"><div class="row"><b class="grow">${esc(stateTxt)}</b>
    ${j.running ? `<button class="secondary" data-act="cancel" ${j.state === "cancelling" ? "disabled" : ""}>Abbrechen</button>` : ""}</div>
    ${j.source_total > 1 ? `<div class="small muted">Quellen abgearbeitet: ${sourceDone}/${j.source_total}</div>
    <progress class="progress" style="width:100%" aria-label="Quellen abgearbeitet" value="${sourceDone}" max="${j.source_total}"></progress>
    ${currentSource ? `<div class="small muted">Aktuelle Quelle: ${j.source_index}/${j.source_total}</div>` : ""}` :
    j.source_total === 1 ? `<div class="small muted">Eine Quelle ausgewählt</div>` : ""}
    <div class="small muted">${esc(phase)}${knownTotal ? `: ${done}/${j.total}${["importing", "embedding", "faces"].includes(j.phase) ? " Bilder" : ""}` : j.phase === "faces" && s.faces?.total === 0 ? ": keine neuen Bilder" : ": Gesamtzahl nicht angegeben"}</div>
    ${knownTotal || j.running ? `<progress class="progress" style="width:100%" aria-label="${esc(phase)}" ${knownTotal ? `value="${done}" max="${j.total}"` : ""}></progress>` : ""}
    ${faceProgressHtml(s.faces)}
    <details class="sync-details"><summary>Weitere Details</summary>
    <div class="small muted">${esc(j.message)}</div>
    <div class="stats">
      <div><b>${s.found}</b><span>gefunden</span></div><div><b>${s.new}</b><span>neu</span></div>
      <div><b>${s.updated}</b><span>aktualisiert</span></div><div><b>${s.skipped}</b><span>übersprungen</span></div>
      <div><b class="${s.failed ? "err" : ""}">${s.failed}</b><span>fehlerhaft</span></div>
      <div><b>${s.moved}</b><span>verschoben</span></div><div><b>${s.missing}</b><span>nicht verfügbar</span></div>
      <div><b>${s.embedded}</b><span>eingebettet</span></div></div>
    ${s.unreachable.length ? `<p class="err small">Nicht erreichbar (nichts wurde als gelöscht markiert): ${s.unreachable.map(esc).join(", ")}</p>` : ""}
    ${s.warnings.map(w => `<p class="small muted">⚠ ${esc(w)}</p>`).join("")}</details></div>`;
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

let lastSuggestionPerson = "";
// An explicit, session-local review choice; confirmed identities never change.
let broaderFaceReview = false;
let refreshPersonSuggestions = null;
let refreshPersonStacks = null;
function namedStackHtml(item) {
  const photos = item.image_ids.map(id => `<img alt="" loading="lazy" src="/api/images/${encodeURIComponent(id)}/thumbnail">`).join("");
  return `<section class="stack-card" data-person="${esc(item.person_id)}"><button class="stack-button" data-person-action="suggestions">
    <span class="photo-stack">${photos || '<span class="stack-placeholder">Noch keine Fotos</span>'}</span>
    <strong>${esc(item.name)}</strong><span class="small muted">${esc(item.image_count)} bestätigte Fotos · Vorschläge prüfen</span></button>
    <button class="secondary" data-person-action="images">Bestätigte Fotos ansehen</button></section>`;
}
function unnamedStackHtml(group, index) {
  const unknown = group.kind === "unknown", count = group.face_count ?? group.faces.length;
  const sample = group.faces.slice(0, 3).map(item => faceCrop(item.face, item.image) ||
    `<img alt="" loading="lazy" src="/api/images/${encodeURIComponent(item.image.id)}/thumbnail">`).join("");
  return `<section class="stack-card"><button class="stack-button" data-stack-index="${index}" aria-expanded="false">
    <span class="photo-stack">${sample}</span>
    <strong>${unknown ? "Unbekannt gelassen" : `Unbenannt ${esc(group.ordinal || index + 1)}`}</strong>
    <span class="small muted">${esc(count)} ${count === 1 ? "Gesicht" : "Gesichter"} · ${unknown ? "manuell prüfen" : count > 1 ? "Möglicherweise dieselbe Person" : "Noch nicht zugeordnet"}</span>
    ${unknown ? "" : group.tier === "broader" ? '<span class="small muted">Erweiterter, besonders unsicherer Vorschlag</span>' : '<span class="small muted">unsicherer Vorschlag</span>'}</button>
    <div class="stack-review" hidden></div></section>`;
}
function unnamedStackReviewHtml(group, index) {
  const faces = group.reviewFaces || group.faces;
  return `<p class="small muted">Bitte jedes Gesicht selbst prüfen und einzeln einer Person zuordnen. Der Stapel ist kein Identitätsnachweis.</p>
    ${group.tier === "broader" ? '<p class="face-notice">Erweiterter Prüfstapel: Die Ähnlichkeit ist weniger eindeutig. Bitte jedes Foto einzeln besonders sorgfältig prüfen.</p>' : ""}
    <div class="stack-review-grid">${faces.map((item, n) => {
      const crop = faceCrop(item.face, item.image);
      return `<section class="stack-review-face">
        <div class="stack-review-button">${crop || `<img alt="" loading="lazy" src="/api/images/${encodeURIComponent(item.image.id)}/thumbnail">`}</div>
        ${crop ? `<form data-name-stack="${index}" data-name-face="${n}" class="face-name-form">
          <label>Name <input type="text" name="name" required maxlength="200" autocomplete="off" placeholder="Name eingeben" aria-label="Name für Gesicht ${n + 1}"></label>
          <button type="submit">Namen bestätigen</button></form>` : '<p class="small muted">Bitte das Gesicht im Bild prüfen.</p>'}
        <button class="secondary" type="button" data-review-stack="${index}" data-review-face="${n}">Bild ansehen / Zuordnung prüfen</button></section>`;
    }).join("")}</div>
    ${group.reviewNext != null ? `<button class="secondary" data-more-stack="${index}">Weitere Fotos im Stapel</button>` : ""}`;
}
function personSuggestionPageHtml(page) {
  const items = page.items || [];
  if (!page.references) return `<p class="muted">Zuerst ein ausreichend gut erkanntes Gesicht dieser Person selbst zuordnen.</p>`;
  return items.map(item => `<section class="person-card" data-suggestion-face="${esc(item.face.id)}" data-suggestion-broader="${item.tier === "broader"}">
    ${faceCrop(item.face, item.image) || `<img alt="Bild zur Prüfung" loading="lazy" src="/api/images/${encodeURIComponent(item.image.id)}/thumbnail">`}
    <p>${item.tier === "broader" ? "Besonders unsicherer Zusatzvorschlag" : item.tier === "tentative" ? "Zusätzlicher unsicherer Vorschlag" : "Unsicherer Vorschlag"} · Bild ${esc(item.image.id)}</p>
    ${item.tier === "broader" ? `<p class="face-notice">Ähnlich zu ${item.reference_count === 1 ? "einem bestätigten Beispielfoto" : `einem von ${esc(item.reference_count)} bestätigten Beispielfotos`}; erhöhte Verwechslungsgefahr. Bitte selbst genau prüfen.</p>` : item.tier === "tentative" ? `<p class="small muted">Ähnlich zu einem von ${esc(item.reference_count)} bestätigten Beispielfotos; bitte besonders sorgfältig prüfen.</p>` : ""}
    <div class="face-actions"><button data-suggestion-action="accept">Bestätigen</button>
      <button class="secondary" data-suggestion-action="reject">Nicht diese Person</button></div></section>`).join("") ||
    `<p class="muted">${page.next_after ? "In diesem Abschnitt keine eindeutigen Vorschläge. Weitere Bilder können geprüft werden." : "Keine weiteren eindeutigen Vorschläge gefunden."}</p>`;
}
// One candidate window at a time; stop on a handful of proposals, exhaustion,
// or a cancelled/stale view. The next batch will resume from the cursor.
async function scanPersonSuggestionPages({cursor, active, load, onPage, target = 5, through = ""}) {
  let found = 0;
  do {
    if (!active()) return;
    const page = await load(cursor);
    if (!active()) return;
    const next = page.next_after || "";
    if (next && next === cursor) throw new Error("Die Vorschlagssuche konnte nicht fortgesetzt werden.");
    found += (page.items || []).length;
    const continuing = Boolean(next && (found < target || (through && next < through)));
    onPage(page, next, continuing);
    cursor = next;
    if (!continuing) break;
  } while (active());
}
// Keep a visible review card (or the section itself) fixed relative to the
// viewport when a stack or suggestions grid changes above/around it.
function keepSuggestionPosition(section, mutate, preferred = null) {
  const visible = node => {
    if (!node?.isConnected) return false;
    const rect = node.getBoundingClientRect();
    return rect.bottom > 0 && rect.top < window.innerHeight;
  };
  const cards = () => section ? [...section.querySelectorAll("[data-suggestion-face]")] : [];
  const anchor = visible(preferred) ? preferred : cards().find(visible) || (visible(section) ? section : null);
  const id = anchor?.dataset?.suggestionFace;
  const y = anchor?.getBoundingClientRect().top;
  mutate();
  const current = anchor?.isConnected ? anchor : id ? cards().find(card => card.dataset.suggestionFace === id) : null;
  if (current && Number.isFinite(y)) {
    const delta = current.getBoundingClientRect().top - y;
    if (Math.abs(delta) > 1) window.scrollBy(0, delta);
  }
}
// A review panel for the single, currently filtered person in the confirmed
// photo gallery. It uses the same local suggestion/decision API as Personen.
function bindGalleryPersonSuggestions(section, isActive, onConfirmed) {
  const title = $("#gallery-suggestion-title", section);
  const results = $("#gallery-suggestion-items", section), status = $("#gallery-suggestion-status", section);
  const refresh = $("#gallery-suggestion-refresh", section), more = $("#gallery-suggestion-more", section);
  const stop = $("#gallery-suggestion-stop", section);
  let person = null, request = 0, cursor = "", examined = 0, displayed = [];
  let queue = Promise.resolve(), deciding = false, interrupted = false;
  const cards = () => [...results.querySelectorAll("[data-suggestion-face]")];
  const setFocus = (id, index, action = "accept") => {
    const current = cards();
    const card = current.find(c => c.dataset.suggestionFace === id) || current[Math.min(index, current.length - 1)];
    const button = card && ($(`[data-suggestion-action="${action}"]`, card) || $("button", card));
    (button || (more.hidden ? refresh : more))?.focus({preventScroll:true});
  };
  function scan(reset = false, preserve = false) {
    if (!person || !isActive()) return Promise.resolve();
    const token = ++request, selected = person.id, broader = broaderFaceReview;
    const valid = () => isActive() && section.isConnected && person?.id === selected && token === request;
    const previous = [...displayed], order = preserve ? previous.map(item => item.face.id) : [];
    const through = order.reduce((max, id) => id > max ? id : max, "");
    if (reset) {
      cursor = ""; examined = 0;
      if (!preserve) { displayed = []; results.innerHTML = ""; }
      else results.style.minHeight = `${results.getBoundingClientRect().height}px`;
    }
    interrupted = preserve;
    status.textContent = "Mögliche Gesichter werden lokal geprüft …";
    more.hidden = true; more.disabled = true; stop.hidden = false;
    queue = queue.catch(() => {}).then(async () => {
      if (!valid()) return;
      const collected = new Map(); let lastPage = null;
      try {
        await scanPersonSuggestionPages({
          cursor, active: valid, target: 5, through,
          load: after => api(`/people/${encodeURIComponent(selected)}/suggestions?limit=50&after=${encodeURIComponent(after)}${broader ? "&broader=true" : ""}`),
          onPage: (page, next, continuing) => {
            lastPage = page;
            for (const item of page.items || []) collected.set(item.face.id, item);
            if (!preserve) {
              const known = new Set(displayed.map(item => item.face.id));
              const additions = (page.items || []).filter(item => !known.has(item.face.id));
              if (!known.size && additions.length) results.innerHTML = "";
              displayed.push(...additions);
              if (additions.length) results.insertAdjacentHTML("beforeend", personSuggestionPageHtml({...page,items:additions}));
              else if (!continuing && !displayed.length) results.innerHTML = personSuggestionPageHtml(page);
            }
            cursor = next; examined += page.examined;
            status.textContent = `${preserve ? collected.size : displayed.length} Vorschläge · ${examined} Kandidaten geprüft${continuing ? " · Suche läuft …" : cursor ? " · weitere verfügbar" : " · Suche abgeschlossen"}`;
          }
        });
        if (!valid()) return;
        if (preserve && lastPage) {
          const retained = order.filter(id => collected.has(id));
          const retainedIds = new Set(retained);
          displayed = [...retained.map(id => collected.get(id)),
            ...Array.from(collected.values()).filter(item => !retainedIds.has(item.face.id))];
          const focused = document.activeElement?.closest?.("[data-suggestion-face]");
          const focusedIndex = cards().indexOf(focused);
          const focusedAction = document.activeElement?.dataset.suggestionAction;
          keepSuggestionPosition(section, () => {
            results.innerHTML = personSuggestionPageHtml({...lastPage,items:displayed});
            results.style.minHeight = "";
          }, focused);
          if (focused && focusedIndex >= 0) setFocus(focused.dataset.suggestionFace, focusedIndex, focusedAction);
        }
        interrupted = false; more.hidden = !cursor;
      } catch {
        if (valid()) {
          if (preserve) displayed = previous;
          results.style.minHeight = "";
          status.textContent = "Vorschläge nicht verfügbar. Bitte erneut prüfen.";
          more.hidden = !cursor;
        }
      } finally {
        if (valid()) { more.disabled = false; stop.hidden = true; }
      }
    });
    return queue;
  }
  refresh.onclick = () => scan(true, true);
  more.onclick = () => interrupted ? scan(true, true) : scan(false);
  stop.onclick = () => {
    request++; results.style.minHeight = ""; stop.hidden = true;
    more.hidden = false; more.disabled = false;
    status.textContent = `Suche gestoppt · ${displayed.length} Vorschläge`;
  };
  results.onclick = guard(async e => {
    const button = e.target.closest("[data-suggestion-action]");
    if (!button || button.disabled || deciding || !person || !isActive()) return;
    const card = button.closest("[data-suggestion-face]");
    const id = card.dataset.suggestionFace, selected = person.id;
    if (!displayed.some(item => item.face.id === id)) return;
    const accept = button.dataset.suggestionAction === "accept";
    const current = cards(), index = current.indexOf(card), next = current[index + 1] || current[index - 1];
    const valid = () => isActive() && section.isConnected && person?.id === selected;
    deciding = true; request++;
    card.querySelectorAll("button").forEach(b => b.disabled = true);
    try {
      await api(`/faces/${encodeURIComponent(id)}/suggestion/decision`, {
        method:"POST", body:{person_id:selected, accept,
          ...(card.dataset.suggestionBroader === "true" ? {broader:true} : {})}
      });
      toast(accept ? "Zuordnung bestätigt." : "Vorschlag abgelehnt.");
      if (!valid()) return;
      results.style.minHeight = `${results.getBoundingClientRect().height}px`;
      keepSuggestionPosition(section, () => {
        card.remove(); displayed = displayed.filter(item => item.face.id !== id);
      }, next);
      setFocus(next?.dataset.suggestionFace, index, button.dataset.suggestionAction);
      if (accept) void onConfirmed();
      void scan(true, true);
    } catch (error) {
      if (valid()) void scan(true, true);
      throw error;
    } finally {
      deciding = false; card.querySelectorAll("button").forEach(b => b.disabled = false);
    }
  });
  return {
    setPerson(nextPerson) {
      if (nextPerson?.id === person?.id) return;
      request++; person = nextPerson;
      section.hidden = !person; results.innerHTML = ""; results.style.minHeight = "";
      displayed = []; cursor = ""; examined = 0; interrupted = false;
      more.hidden = true; stop.hidden = true;
      if (person) {
        title.textContent = `Weitere mögliche Fotos von ${person.name}`;
        void scan(true);
      }
    },
    cancel() { request++; person = null; }
  };
}
views.persons = async (el) => {
  if (!canManageFaces()) { el.textContent = "Personenverwaltung ist nur lokal auf dem Host verfügbar."; return; }
  refreshPersonSuggestions = null;
  refreshPersonStacks = null;
  const context = await faceContext();
  el.innerHTML = `<h1>Personen</h1>${faceNotice}`;
  if (!context.available || !context.enabled) {
    el.insertAdjacentHTML("beforeend", `<div class="panel"><p>${esc(context.error || "Gesichtserkennung ist ausgeschaltet.")}</p>
      <a href="#settings">Lokale Gesichtseinstellungen öffnen</a></div>`);
    return;
  }
  const people = context.people;
  el.insertAdjacentHTML("beforeend", `<section id="person-stack-overview" class="panel">
    <label class="row"><input type="checkbox" id="broader-face-review" ${broaderFaceReview ? "checked" : ""}> Mehr unsichere Ähnlichkeitstreffer prüfen</label>
    <p class="small muted">Optional: mehr mögliche Stapel und Vorschläge, auch mit einem bestätigten Beispielfoto. Ähnlichkeit ist kein Identitätsnachweis; höhere Verwechslungsgefahr. Es wird nichts automatisch benannt oder zugeordnet.</p>
    <h2>Benannte Personen</h2><p class="small muted">Nur Fotos mit bestätigten Zuordnungen.</p>
    <div class="person-stack-grid" id="named-stacks"></div><p id="named-stack-status" class="small muted" role="status">Personen werden geladen …</p>
    <button class="secondary" id="named-stack-more" hidden>Weitere Personen</button>
    <h2>Noch nicht zugeordnete Gesichter</h2><p class="small muted">Ähnlich aussehende Gesichter werden über die gesamte lokale Sammlung hinweg unverbindlich gruppiert. Es können dieselbe oder unterschiedliche Personen sein; Vorschläge sind keine Zuordnungen.</p>
    <div class="person-stack-grid" id="unnamed-stacks"></div><p id="unnamed-stack-status" class="small muted" role="status">Gesichter werden geladen …</p>
    <button class="secondary" id="unnamed-stack-more" hidden>Weitere Stapel anzeigen</button></section>
    <details class="panel" id="person-management"><summary>Personen verwalten</summary><div class="panel"><form id="person-add" class="row">
    <label class="grow">Neue Person <input id="person-name" type="text" required maxlength="200" autocomplete="off"></label>
    <button>Person anlegen</button></form></div>
    <div class="person-cards">${people.map(p => `<section class="person-card" data-person="${esc(p.id)}">
      <h2>${esc(p.name)}</h2><label>Name <input type="text" class="person-name" value="${esc(p.name)}" maxlength="200"></label>
      <div class="face-actions"><button data-person-action="rename">Umbenennen</button>
      <button class="secondary" data-person-action="images">Bilder anzeigen</button>
      <button class="secondary" data-person-action="suggestions">Vorschläge prüfen</button></div>
      <div class="face-actions"><label>Zusammenführen mit <select class="person-target">
        <option value="">Zielperson wählen</option>${personOptions(people.filter(other => other.id !== p.id))}</select></label>
        <button class="secondary" data-person-action="merge" ${people.length < 2 ? "disabled" : ""}>Zusammenführen</button>
        <button class="danger" data-person-action="delete">Person löschen</button></div></section>`).join("") ||
      `<div class="panel muted">Noch keine Personen. Namen erst nach eigener Prüfung zuordnen.</div>`}</div></details>
    ${people.length ? `<section class="panel" id="person-suggestions"><h2>Weitere mögliche Gesichter</h2>
      <p class="small muted">Nur bestätigte Beispiele werden als Referenz verwendet. Ab zwei verschiedenen geeigneten Beispielfotos werden auch weitere, ausdrücklich unsichere Ähnlichkeitstreffer zur Prüfung vorgeschlagen. Prüfe jeden Vorschlag selbst. Abgelehnte Vorschläge dieser Person werden nicht erneut gezeigt. Falsche Zuordnungen kannst du unter „Bilder anzeigen“ im jeweiligen Bild korrigieren.</p>
      <div class="row"><label class="grow">Person <select id="suggestion-person">${personOptions(people, lastSuggestionPerson || people[0].id)}</select></label>
        <button class="secondary" id="suggestion-refresh">Neu prüfen</button>
        <button class="secondary" id="suggestion-stop" hidden>Suche stoppen</button></div>
      <div id="suggestion-items" class="person-cards"></div><p id="suggestion-status" class="small muted" role="status"></p>
      <button class="secondary" id="suggestion-more" hidden>Weitere Bilder prüfen</button></section>` : ""}
    <details class="panel" id="face-image-details"><summary>Alle indexierten Bilder zur Prüfung</summary><p class="small muted">Nach Aktivierung werden Gesichter bei der nächsten
      <a href="#dashboard">Synchronisation</a> lokal indexiert. Jedes Bild kann mehrere Gesichter enthalten.</p>
    <div class="grid" id="face-image-grid"></div><div class="row"><span id="face-image-count" class="muted"></span>
      <button class="secondary" id="face-image-more">Weitere Bilder laden</button></div></details>`);
  $("#person-add").onsubmit = guard(async e => {
    e.preventDefault();
    const name = $("#person-name").value.trim();
    if (!name) return toast("Bitte einen Namen eingeben.", true);
    await api("/people", { method: "POST", body: { name } });
    toast("Person angelegt."); await views.persons(el);
  });
  el.onclick = guard(async e => {
    const button = e.target.closest("[data-person-action]");
    if (!button || button.disabled) return;
    const card = button.closest("[data-person]"), id = card.dataset.person;
    const person = people.find(p => String(p.id) === id);
    const action = button.dataset.personAction;
    if (action === "images") {
      imagePersonFilter.personIds = [id]; imagePersonFilter.personMode = "and";
      location.hash = "#images"; return;
    }
    if (action === "suggestions") { refreshPersonSuggestions?.(id, true); return; }
    if (!person) return;
    if (action === "rename") {
      const name = $(".person-name", card).value.trim();
      if (!name) return toast("Bitte einen Namen eingeben.", true);
      await api("/people/" + encodeURIComponent(id), { method: "PATCH", body: { name } });
    } else if (action === "merge") {
      const target_id = $(".person-target", card).value;
      if (!target_id) return toast("Bitte eine Zielperson auswählen.", true);
      const target = people.find(p => String(p.id) === target_id);
      if (!confirm(`„${person.name}“ mit „${target?.name}“ zusammenführen?\nAlle bestätigten Zuordnungen werden übertragen. Dies ist nicht rückgängig zu machen.`)) return;
      await api(`/people/${encodeURIComponent(id)}/merge`, { method: "POST", body: { target_id } });
    } else if (action === "delete") {
      if (!confirm(`Person „${person.name}“ löschen?\nZugehörige Gesichtsdetektionen und Vektoren werden gelöscht; andere Gesichter bleiben erhalten. Originalbilder bleiben erhalten. Eine spätere Neuindexierung kann diese Gesichter erneut erkennen.`)) return;
      await api("/people/" + encodeURIComponent(id), { method: "DELETE" });
    } else return;
    toast("Personenverwaltung aktualisiert."); await views.persons(el);
  });
  const overview = $("#person-stack-overview", el);
  const namedGrid = $("#named-stacks", overview), unnamedGrid = $("#unnamed-stacks", overview);
  const namedStatus = $("#named-stack-status", overview), unnamedStatus = $("#unnamed-stack-status", overview);
  const namedMore = $("#named-stack-more", overview), unnamedMore = $("#unnamed-stack-more", overview);
  let namedOffset = 0, unnamedAfter = "", unnamedGroups = [], generation = 0;
  let namedBusy = false, unnamedBusy = false;
  async function loadNamed(reset = false) {
    if (namedBusy) return;
    const token = generation; namedBusy = true; namedMore.disabled = true;
    try {
      const offset = reset ? 0 : namedOffset;
      const page = await api(`/people/stacks?offset=${offset}&limit=30`);
      if (token !== generation || !overview.isConnected) return;
      keepSuggestionPosition($("#person-suggestions", el), () => {
        const html = page.items.map(namedStackHtml).join("");
        if (reset) namedGrid.innerHTML = html; else namedGrid.insertAdjacentHTML("beforeend", html);
        namedStatus.textContent = !offset && !page.items.length ? "Noch keine benannten Personen." : "";
        namedOffset = offset + page.items.length; namedMore.hidden = page.next_offset == null;
      });
    } catch { if (token === generation) namedStatus.textContent = "Benannte Personen konnten nicht geladen werden."; }
    finally { if (token === generation) { namedBusy = false; namedMore.disabled = false; } }
  }
  async function loadUnnamed(reset = false) {
    if (unnamedBusy) return;
    const token = generation; unnamedBusy = true; unnamedMore.disabled = true;
    unnamedStatus.textContent = "Gesichter werden lokal geprüft …";
    try {
      const after = reset ? "" : unnamedAfter;
      const page = await api(`/faces/unnamed-stacks?after=${encodeURIComponent(after)}&limit=100${broaderFaceReview ? "&broader=true" : ""}`);
      if (token !== generation || !overview.isConnected) return;
      if (page.status !== "ok") {
        keepSuggestionPosition($("#person-suggestions", el), () => {
          if (reset) { unnamedGrid.innerHTML = ""; unnamedGroups = []; unnamedAfter = ""; }
          unnamedStatus.textContent = page.message || "Die vollständige Gruppierung ist momentan nicht verfügbar.";
          unnamedMore.hidden = true;
        });
        return;
      }
      keepSuggestionPosition($("#person-suggestions", el), () => {
        if (reset) unnamedGroups = [];
        const offset = unnamedGroups.length; unnamedGroups.push(...page.items);
        const html = page.items.map((g, i) => unnamedStackHtml(g, offset + i)).join("");
        if (reset) unnamedGrid.innerHTML = html; else unnamedGrid.insertAdjacentHTML("beforeend", html);
        unnamedAfter = page.next_after || ""; unnamedMore.hidden = !unnamedAfter;
        unnamedStatus.textContent = unnamedGroups.length ? `${page.examined} Gesichter in der gesamten lokalen Sammlung berücksichtigt · ${unnamedGroups.length} von ${page.total_groups} Stapeln angezeigt.` : "Keine nicht zugeordneten Gesichter. Falls noch kein Gesichtsindex vorhanden ist, bitte Fotos aktualisieren.";
      });
    } catch { if (token === generation) unnamedStatus.textContent = "Gesichter konnten nicht geladen werden."; }
    finally { if (token === generation) { unnamedBusy = false; unnamedMore.disabled = false; } }
  }
  namedMore.onclick = () => loadNamed(); unnamedMore.onclick = () => loadUnnamed();
  async function loadUnnamedMembers(group, index, panel, reset = false) {
    if (group.reviewLoading) return;
    if (reset) { group.reviewFaces = []; group.reviewNext = 0; }
    const token = generation, offset = group.reviewNext;
    if (offset == null) return;
    group.reviewLoading = true;
    if (reset) panel.textContent = "Fotos im Stapel werden geladen …";
    const more = $("[data-more-stack]", panel); if (more) more.disabled = true;
    try {
      const page = await api(`/faces/unnamed-stacks/${encodeURIComponent(group.group_id)}/members?offset=${offset}&limit=30${broaderFaceReview ? "&broader=true" : ""}`);
      if (token !== generation || !panel.isConnected) return;
      if (page.status !== "ok" || page.total !== group.face_count) {
        panel.textContent = "Der Stapel hat sich geändert. Bitte die Personenübersicht erneut laden."; return;
      }
      group.reviewFaces.push(...page.items); group.reviewNext = page.next_offset;
      panel.innerHTML = unnamedStackReviewHtml(group, index);
    } catch { if (token === generation) panel.textContent = "Stapel konnte nicht geladen werden. Bitte erneut öffnen."; }
    finally { group.reviewLoading = false; if (more) more.disabled = false; }
  }
  unnamedGrid.onsubmit = guard(async e => {
    const form = e.target.closest("[data-name-stack]");
    if (!form) return;
    e.preventDefault();
    const item = unnamedGroups[Number(form.dataset.nameStack)]?.reviewFaces?.[Number(form.dataset.nameFace)];
    if (!item) return;
    const input = $("input[name=name]", form), button = $("button[type=submit]", form), name = input.value.trim();
    if (!name || button.disabled) return;
    button.disabled = true;
    const token = generation;
    try {
      const result = await api(`/faces/${encodeURIComponent(item.face.id)}/name`, {method:"POST",body:{name}});
      if (!overview.isConnected || token !== generation) return;
      lastSuggestionPerson = result.person_id;
      toast("Name bestätigt. Nur dieses Gesicht wurde zugeordnet.");
      refreshPersonSuggestions?.(result.person_id); refreshPersonStacks?.(result.person_id);
    } finally { button.disabled = false; }
  });
  unnamedGrid.onclick = guard(async e => {
    const more = e.target.closest("[data-more-stack]");
    if (more) {
      const index = Number(more.dataset.moreStack), group = unnamedGroups[index];
      if (group) await loadUnnamedMembers(group, index, more.closest(".stack-review"));
      return;
    }
    const review = e.target.closest("[data-review-stack]");
    if (review) {
      const item = unnamedGroups[Number(review.dataset.reviewStack)]?.reviewFaces?.[Number(review.dataset.reviewFace)];
      if (!item) return;
      const token = generation, image = await api(`/images/${encodeURIComponent(item.image.id)}`);
      if (!overview.isConnected || token !== generation) return;
      openLightbox([image], 0, null, review); await inspectFaces(image); return;
    }
    const button = e.target.closest("[data-stack-index]");
    if (!button) return;
    const index = Number(button.dataset.stackIndex), group = unnamedGroups[index];
    const panel = $(".stack-review", button.closest(".stack-card"));
    if (!group || !panel) return;
    panel.hidden = !panel.hidden; button.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) {
      if (group.reviewFaces?.length) panel.innerHTML = unnamedStackReviewHtml(group, index);
      else await loadUnnamedMembers(group, index, panel, true);
    }
  });
  refreshPersonStacks = (newPerson = "") => {
    if (!overview.isConnected) return;
    if (newPerson && !people.some(p => p.id === newPerson)) { void views.persons(el); return; }
    // Keep existing stacks in place until their updated page arrives, so
    // reviewing a face further down never collapses the page height.
    generation++; namedBusy = unnamedBusy = false;
    void loadNamed(true); void loadUnnamed(true);
  };
  const broaderControl = $("#broader-face-review", overview);
  if (broaderControl) broaderControl.onchange = () => {
    broaderFaceReview = broaderControl.checked;
    refreshPersonStacks?.();
    if (lastSuggestionPerson) refreshPersonSuggestions?.(lastSuggestionPerson, false, true);
  };
  void loadNamed(); void loadUnnamed();
  if (people.length) {
    const suggestions = $("#person-suggestions", el), select = $("#suggestion-person", suggestions);
    const results = $("#suggestion-items", suggestions), status = $("#suggestion-status", suggestions);
    const more = $("#suggestion-more", suggestions);
    const stop = $("#suggestion-stop", suggestions);
    let cursor = "", request = 0, examined = 0, shown = 0, queued = Promise.resolve(), deciding = false;
    let displayed = [], preserveInterrupted = false;
    const cards = () => [...results.querySelectorAll("[data-suggestion-face]")];
    const setFocus = (id, index = 0, action = "accept") => {
      const current = cards();
      const card = current.find(c => c.dataset.suggestionFace === id) || current[Math.min(index, current.length - 1)];
      const button = card && ($(`[data-suggestion-action="${action}"]`,card) || $("button",card));
      (button || (more.hidden ? $("#suggestion-refresh", suggestions) : more))?.focus({preventScroll:true});
    };
    function search(reset = false, preserve = false) {
      const token = ++request, person = select.value, broader = broaderFaceReview;
      preserveInterrupted = preserve;
      lastSuggestionPerson = person;
      const oldOrder = preserve ? displayed.map(item => item.face.id) : [];
      const through = oldOrder.reduce((max,id) => id > max ? id : max, "");
      const previous = [...displayed];
      if (reset) {
        cursor = ""; examined = 0; shown = 0;
        if (!preserve) { displayed = []; results.innerHTML = ""; results.style.minHeight = ""; }
        else results.style.minHeight = `${results.getBoundingClientRect().height}px`;
      }
      status.textContent = "Mögliche Gesichter werden lokal geprüft …";
      more.hidden = true; more.disabled = true; stop.hidden = false;
      const active = () => token === request && suggestions.isConnected;
      queued = queued.catch(() => {}).then(async () => {
        if (!active()) return;
        const collected = new Map(); let lastPage = null;
        try {
          await scanPersonSuggestionPages({cursor, active, target: 10, through,
            load: after => api(`/people/${encodeURIComponent(person)}/suggestions?limit=50&after=${encodeURIComponent(after)}${broader ? "&broader=true" : ""}`),
            onPage: (page, next, continuing) => {
              lastPage = page;
              const items = page.items || [];
              for (const item of items) collected.set(item.face.id,item);
              if (!preserve) {
                const prior = new Set(displayed.map(item=>item.face.id));
                const additions = items.filter(item=>!prior.has(item.face.id));
                if (!prior.size && additions.length) results.innerHTML = "";
                displayed.push(...additions);
                if (additions.length || (!continuing && !displayed.length)) {
                  if (!displayed.length) results.innerHTML = personSuggestionPageHtml(page);
                  else results.insertAdjacentHTML("beforeend", personSuggestionPageHtml({...page,items:additions}));
                }
              }
              shown = preserve ? collected.size : displayed.length;
              examined += page.examined; cursor = next;
              status.textContent = `${page.confirmed} bestätigte Gesichter · ${page.references} geeignete Beispielfotos · ${examined} Kandidaten geprüft · ${shown} Vorschläge${continuing ? " · Suche läuft …" : cursor ? " · weitere verfügbar" : " · Suche abgeschlossen"}`;
            }});
          if (!active()) return;
          if (preserve && lastPage) {
            // Old surviving candidates retain their familiar order. New
            // reference matches join after them; stale ones are removed.
            const old = oldOrder.filter(id=>collected.has(id));
            const oldSet = new Set(old);
            displayed = [...old.map(id=>collected.get(id)),...Array.from(collected.values()).filter(item=>!oldSet.has(item.face.id))];
            const activeCard = document.activeElement?.closest?.("[data-suggestion-face]");
            const activeIndex = cards().indexOf(activeCard), activeFace = activeCard?.dataset.suggestionFace;
            const activeAction = document.activeElement?.dataset.suggestionAction;
            keepSuggestionPosition(suggestions, () => {
              results.innerHTML = personSuggestionPageHtml({...lastPage,items:displayed});
              results.style.minHeight = "";
            }, activeCard);
            if (activeCard) setFocus(activeFace, activeIndex, activeAction);
          }
          more.hidden = !cursor; preserveInterrupted = false;
        } catch (e) {
          if (active()) {
            if (preserve) { displayed = previous; results.style.minHeight = ""; }
            status.textContent = "Vorschläge nicht verfügbar. Bitte später erneut prüfen.";
            more.hidden = !cursor;
          }
        } finally { if (active()) { more.disabled = false; stop.hidden = true; } }
      });
      return queued;
    }
    stop.onclick = () => {
      request++; results.style.minHeight = "";
      status.textContent = `Suche gestoppt · ${examined} Kandidaten geprüft · ${displayed.length} Vorschläge`;
      stop.hidden = true; more.hidden = false; more.disabled = false;
    };
    select.onchange = () => search(true);
    $("#suggestion-refresh", suggestions).onclick = () => search(true, true);
    more.onclick = () => preserveInterrupted ? search(true, true) : search(false);
    refreshPersonSuggestions = (person, reveal = false, modeChanged = false) => {
      if (!suggestions.isConnected || !people.some(p => p.id === person)) return;
      const same = select.value === person;
      select.value = person; void search(true, same && !modeChanged);
      if (reveal) {
        suggestions.scrollIntoView({block:"start",behavior:"instant"});
        select.focus({preventScroll:true});
      }
    };
    results.onclick = guard(async e => {
      const button = e.target.closest("[data-suggestion-action]");
      if (!button || button.disabled || deciding) return;
      const card = button.closest("[data-suggestion-face]"), person = select.value;
      const id = card.dataset.suggestionFace, accept = button.dataset.suggestionAction === "accept";
      const current = cards(), index = current.indexOf(card), next = current[index+1] || current[index-1];
      deciding = true; request++;
      card.querySelectorAll("button").forEach(b => b.disabled = true);
      try {
        await api(`/faces/${encodeURIComponent(id)}/suggestion/decision`, {
          method: "POST", body: { person_id: person, accept,
            ...(card.dataset.suggestionBroader === "true" ? { broader: true } : {}) } });
        toast(accept ? "Zuordnung bestätigt." : "Vorschlag abgelehnt.");
        if (suggestions.isConnected && select.value === person) {
          results.style.minHeight = `${results.getBoundingClientRect().height}px`;
          keepSuggestionPosition(suggestions, () => { card.remove(); displayed = displayed.filter(item=>item.face.id !== id); }, next);
          setFocus(next?.dataset.suggestionFace, index, button.dataset.suggestionAction);
          void search(true, true);
        }
        if (accept) refreshPersonStacks?.();
      } catch (error) {
        if (suggestions.isConnected && select.value === person) void search(true, true);
        throw error;
      } finally { deciding = false; card.querySelectorAll("button").forEach(b => b.disabled = false); }
    });
    void search(true);
  }
  let offset = 0, loading = false, entries = [];
  const load = guard(async () => {
    if (loading) return;
    loading = true; $("#face-image-more").disabled = true;
    try {
      const result = await api(`/faces/images?offset=${offset}&limit=60`);
      const base = entries.length;
      entries.push(...result.items); offset += result.items.length;
      $("#face-image-grid").insertAdjacentHTML("beforeend", result.items.map((item, n) =>
        `<button class="tile face-image" data-face-image="${base + n}" aria-label="Bild ${esc(item.image_id)}, ${esc(item.unreviewed_count)} ungeprüfte Gesichter">
        <div class="thumb"><img alt="" loading="lazy" src="/api/images/${encodeURIComponent(item.image_id)}/thumbnail"></div>
        <div class="meta">Bild ${esc(item.image_id)} · ${esc(item.face_count)} Gesichter<br>
        <span class="small muted">${esc(item.unreviewed_count)} ungeprüft</span></div></button>`).join(""));
      $("#face-image-count").textContent = `${result.total} indexierte Bilder`;
      $("#face-image-more").hidden = offset >= result.total;
      if (!result.total) $("#face-image-grid").innerHTML = `<div class="empty">Noch kein Gesichtsindex. Bitte zuerst synchronisieren.</div>`;
    } finally { loading = false; $("#face-image-more").disabled = false; }
  });
  $("#face-image-more").onclick = load;
  $("#face-image-grid").onclick = guard(async e => {
    const button = e.target.closest("[data-face-image]");
    if (!button) return;
    const item = entries[Number(button.dataset.faceImage)];
    const image = await api(`/images/${encodeURIComponent(item.image_id)}`);
    openLightbox([image], 0, null, button);
    await inspectFaces(image);
  });
  let allLoaded = false;
  $("#face-image-details").ontoggle = async e => {
    if (e.target.open && !allLoaded) { allLoaded = true; await load(); }
  };
};

views.setup = async (el) => {
  el.innerHTML = `<div class="setup panel"><h1>Willkommen bei Fotoatlas</h1>
    <p class="muted">Wähle, wo Fotoatlas seine Übersicht und Vorschaubilder speichert. Deine Originalfotos bleiben an ihrem bisherigen Ort und werden hier <b>nicht</b> kopiert.</p>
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
    const [d, preview] = await Promise.all([
      api("/dashboard"),
      api("/images?offset=0&limit=6&sort=added_desc").catch(() => ({ items: [] })),
    ]);
    const previewItems = preview.items || [];
    const c = d.counts, m = d.model, lr = d.last_run;
    const cur = m.current;
    const embStatus = m.pending === 0 && cur ? "Aktuell" : `${m.pending} ausstehend`;
    el.innerHTML = `<section class="welcome">
        <p class="welcome-eyebrow">Willkommen bei Fotoatlas</p>
        <h1>Deine Fotos, ganz einfach zu finden.</h1>
        <p class="welcome-copy">Stöbere durch deine Sammlung, suche nach einem Motiv oder entdecke deine Fotos nach Themen.</p>
        ${sessionInfo.admin && sessionInfo.local ? `<a class="btn add-photos" href="#sources">Fotos hinzufügen</a>` : ""}
      </section>
      <nav class="quick-links" aria-label="Schnellzugriff">
        <a class="quick-link" href="#images"><span class="quick-icon" aria-hidden="true">▧</span><strong>Fotos ansehen</strong><span>Deine Sammlung durchstöbern</span></a>
        <a class="quick-link" href="#search"><span class="quick-icon" aria-hidden="true">⌕</span><strong>Ein Foto suchen</strong><span>Finde Bilder nach Motiv oder Dateiname</span></a>
        <a class="quick-link" href="#clusters"><strong>Fotos nach Themen</strong>
          <span>Entdecke deine Fotos, automatisch nach ähnlichen Motiven gruppiert.</span>
          <span class="topic-preview-label">Beispiel</span>
          <svg class="topic-preview" viewBox="0 0 180 52" aria-hidden="true" focusable="false">
            <g fill="#e2ece4"><rect x="2" y="7" width="52" height="38" rx="10"/><rect x="64" y="7" width="52" height="38" rx="10"/><rect x="126" y="7" width="52" height="38" rx="10"/></g>
            <g fill="#6c947a"><circle cx="18" cy="21" r="6"/><circle cx="34" cy="29" r="7"/><circle cx="80" cy="29" r="7"/><circle cx="98" cy="20" r="6"/><circle cx="142" cy="20" r="6"/><circle cx="158" cy="29" r="7"/></g>
          </svg></a>
      </nav>
      <p class="home-summary">${c.available} ${c.available === 1 ? "Foto" : "Fotos"} in deiner Sammlung${c.sources ? ` aus ${c.sources} ${c.sources === 1 ? "Bildquelle" : "Bildquellen"}` : ""}.</p>
      ${previewItems.length ? `<section aria-labelledby="recent-photos-title">
        <div class="row"><h2 class="grow" id="recent-photos-title">Zuletzt hinzugefügt</h2><a href="#images">Alle Fotos ansehen</a></div>
        <div class="photo-preview-grid">${previewItems.map((photo, i) => `<button type="button" class="photo-preview" data-preview="${i}" aria-label="Foto ${esc(photo.filename)} öffnen">
          <img src="/api/images/${encodeURIComponent(photo.id)}/thumbnail" alt="" loading="lazy"></button>`).join("")}</div>
      </section>` : `<section class="empty-gallery" aria-labelledby="empty-photos-title">
        <h2 id="empty-photos-title">${c.available ? "Deine Fotos werden gerade vorbereitet." : "Dein Fotoatlas ist noch leer."}</h2>
        <p>${c.available ? "Sobald die Vorschaubilder bereit sind, erscheinen sie hier." : "Füge einen Bilderordner hinzu und starte die erste Synchronisierung, um deine Fotos hier zu sehen."}</p>
      </section>`}
      ${sessionInfo.admin ? `<div class="row" style="margin:22px 0"><button id="sync" ${c.sources ? "" : "disabled"}>Fotos aktualisieren</button>
        ${c.sources ? "" : `<span class="muted">Füge zuerst einen <a href="#sources">Bilderordner</a> hinzu.</span>`}</div>` : ""}
      <div id="prog">${progressHtml(d.sync)}
        ${sessionInfo.local && d.sync.state === "idle" && lr?.stats?.faces ? `<div class="panel">${faceProgressHtml(lr.stats.faces)}</div>` : ""}</div>
      <details class="technical-details">
        <summary>Technische Informationen zur Suche</summary>
        <p><b>Embeddings*:</b> ${esc(embStatus)} · ${cur ? cur.embedding_count + " Bilder · " : ""}${esc(dashboardModelLabel(m))}</p>
        <p class="small muted">*Embeddings sind komprimierte numerische Darstellungen von Bildern und Texten, mit denen die KI Ähnlichkeiten erkennen kann.</p>
        ${m.semantic ? "" : `<p class="small muted">Es wird der einfache Farb-Fallback genutzt. Für die semantische Suche siehe README (<code>pip install 'visual-atlas[clip]'</code>).</p>`}
        <p class="small muted">Letzte Synchronisation: ${esc(lr ? `${fmtTime(lr.finished_at || lr.started_at)} · ${lastSyncLabel(lr)}` : "noch nie")}</p>
      </details>`;
    bindSyncControls($("#prog"));
    el.onclick = e => {
      const preview = e.target.closest("[data-preview]");
      if (preview) openLightbox(previewItems, Number(preview.dataset.preview), null, preview);
      // Dashboard links explicitly mean all photos, not the last person's gallery.
      if (e.target.closest('a[href="#images"]')) {
        imagePersonFilter.personIds = []; imagePersonFilter.personMode = "and";
      }
    };
    if (sessionInfo.admin) {
      $("#sync").onclick = guard(() => startSync(null, j => $("#prog").innerHTML = progressHtml(j), () => draw()));
    }
    return d;
  };
  const d = await draw();
  if (d.sync.running) watchSync(j => $("#prog") && ($("#prog").innerHTML = progressHtml(j)), () => draw());
};

views.sources = async (el) => {
  const generation = routeGeneration;
  const isActive = () => generation === routeGeneration;
  let busy = false;
  const draw = async () => {
    const [list, j] = await Promise.all([api("/sources"), api("/sync/status")]);
    if (!isActive()) return;
    el.innerHTML = `<div class="row"><h1 class="grow">Bildquellen</h1>
      <button id="sync-all" data-sync-all ${!list.length || j.running ? "disabled" : ""}>Alle synchronisieren</button></div>
      <div class="panel"><div class="row"><input class="grow" type="text" id="p" placeholder="/pfad/zu/bildern">
        <label class="small">Art <select id="source-kind"><option value="local">Lokale Bilder auf diesem Gerät</option><option value="shared">NAS / geteilt (nur lesen)</option></select></label>
        <button class="secondary" id="pick">Ordner wählen …</button></div>
        <div class="row"><button id="add-sync" type="button" ${j.running ? "disabled" : ""}>Hinzufügen und synchronisieren</button>
          <button class="secondary" id="add" type="button" ${j.running ? "disabled" : ""}>Nur hinzufügen</button></div>
        <p id="add-status" role="status" aria-live="polite" class="small muted">${j.running ? "Eine Synchronisation läuft bereits. Danach kannst du weitere Ordner hinzufügen." : "Synchronisieren durchsucht nur den neu hinzugefügten Ordner."}</p>
        <label id="source-id-label" class="small" hidden>Gemeinsame Quellen-ID (optional, vom anderen Gerät übernehmen)
          <input type="text" id="source-id" maxlength="64" autocomplete="off" placeholder="Leer lassen: neue ID erzeugen"></label>
        <p class="small muted" style="margin:8px 0 0">Unterordner werden rekursiv durchsucht. Originale werden nie verändert, verschoben oder gelöscht.</p></div>
      <div id="prog">${progressHtml(j)}</div>
      <div class="panel">${list.length ? `<table class="sources-table"><tr><th>Ordner</th><th>Art</th><th>Bilder</th><th>Status</th><th>Letzte Sync</th><th></th></tr>
        ${list.map(s => `<tr><td>${esc(s.path)}</td><td>${s.source_type === "shared" || s.source_type === "nas" ? `NAS / geteilt · nur lesen<br><span class="small">Quellen-ID (kopieren): <code>${esc(s.source_id)}</code></span>` : "Lokal auf diesem Gerät"}</td><td>${s.image_count}${s.missing_count ? ` <span class="muted small">(+${s.missing_count} fehlend)</span>` : ""}${s.error_count ? ` <span class="err small">${s.error_count} fehlerhaft</span>` : ""}</td>
          <td>${s.reachable ? '<span class="badge ok">erreichbar</span>' : '<span class="badge err">nicht erreichbar</span>'}</td>
          <td class="muted">${esc(fmtTime(s.last_sync_at))}</td>
          <td style="text-align:right"><button class="secondary" data-sync="${s.id}" ${j.running ? "disabled" : ""}>Synchronisieren</button>
          <button class="danger" data-rm="${s.id}" data-path="${esc(s.path)}">Entfernen</button></td></tr>`).join("")}</table>`
        : `<div class="empty">Noch keine Bildquellen.</div>`}</div>`;
    const setBusy = value => {
      busy = value;
      if (!isActive()) return;
      for (const node of el.querySelectorAll("button[data-sync], button[data-sync-all], button[data-rm], #add, #add-sync, #pick")) {
        node.disabled = value || j.running;
      }
    };
    const add = synchronize => guard(async () => {
      if (!isActive() || busy || j.running || !sessionInfo.local || !sessionInfo.admin) return;
      const path = $("#p").value.trim();
      if (!path) return toast("Bitte zuerst einen Bilderordner wählen.", true);
      const source_type = $("#source-kind").value;
      const source_id = source_type === "shared" ? $("#source-id").value.trim() : "";
      if (source_id && !/^[A-Za-z0-9_-]{1,64}$/.test(source_id)) return toast("Quellen-ID: nur ASCII-Buchstaben, Ziffern, _ und - (maximal 64).", true);
      setBusy(true);
      $("#add-status").textContent = "Ordner wird hinzugefügt …";
      let added = false;
      try {
        const created = await api("/sources", { method: "POST", body: { path, source_type, source_id: source_id || null } });
        added = true;
        if (synchronize) {
          if (!Number.isInteger(created.id) || created.id <= 0) throw new Error("Die neue Quelle konnte nicht eindeutig erkannt werden.");
          if (isActive()) $("#add-status").textContent = "Synchronisation des neuen Ordners wird gestartet …";
          await api("/sync", { method: "POST", body: { source_ids: [created.id] } });
          toast("Neuer Ordner hinzugefügt und Synchronisation gestartet.");
        } else toast("Ordner hinzugefügt. Du kannst ihn später synchronisieren.");
      } catch (e) {
        if (added) toast("Ordner hinzugefügt, Synchronisation nicht bestätigt: " + e.message + " Prüfe den Fortschritt oder synchronisiere den Ordner später.", true);
        else {
          toast(e.message, true);
          if (isActive()) $("#add-status").textContent = "Ordner konnte nicht hinzugefügt werden.";
        }
      } finally {
        if (isActive() && added) {
          try { await draw(); busy = false; }
          catch (e) { setBusy(false); toast("Ordner hinzugefügt. Bitte öffne Bildquellen erneut, um den Status zu sehen.", true); }
        } else setBusy(false);
      }
    });
    $("#add").onclick = add(false);
    $("#add-sync").onclick = add(true);
    $("#source-kind").onchange = () => { $("#source-id-label").hidden = $("#source-kind").value !== "shared"; };
    $("#pick").onclick = async () => { const p = await pickFolder("Bildordner wählen"); if (p) $("#p").value = p; };
    el.onclick = guard(async e => {
      const b = e.target.closest("button"); if (!b || busy || !isActive()) return;
      if (b.dataset.syncAll !== undefined) await startSync(null, j => $("#prog").innerHTML = progressHtml(j), () => draw());
      if (b.dataset.sync) await startSync([+b.dataset.sync], j => $("#prog").innerHTML = progressHtml(j), () => draw());
      if (b.dataset.rm && confirm(`Quelle entfernen?\n${b.dataset.path}\n\nDie Bilddateien bleiben unangetastet; nur Index-Einträge und Thumbnails werden gelöscht.`)) {
        await api("/sources/" + b.dataset.rm, { method: "DELETE" }); draw();
      }
      if (b.dataset.act === "cancel") await api("/sync/cancel", { method: "POST" });
    });
    if (j.running) watchSync(x => isActive() && $("#prog") && ($("#prog").innerHTML = progressHtml(x)), () => isActive() && draw());
  };
  await draw();
};

const imagePersonFilter = { personIds: [], personMode: "and" };
views.images = async (el, searchView = false) => {
  const [yrs, faces] = await Promise.all([api("/years"), faceContext()]);
  if (!faces.enabled) imagePersonFilter.personIds = [];
  const sortOptions = ["date_desc", "date_asc", "added_desc", "added_asc"];
  const savedSort = localStorage.getItem("image-sort");
  const gallerySort = sortOptions.includes(savedSort) ? savedSort : "date_desc";
  const F = { year: "", q: "", mode: "semantic", sort: gallerySort, gallerySort,
    names: [], directName: "", people: Object.create(null),
    ...(searchView ? { personIds: [], personMode: "and" } : imagePersonFilter) };
  let active = true, generation = 0, timer, io, gallerySuggestions;
  views.images.cleanup = () => { active = false; generation++; clearTimeout(timer); io?.disconnect(); gallerySuggestions?.cancel(); };
  let offset = 0, total = 0, nextOffset = null, loading = null, items = [], replaceGallery = false;
  const PAGE = 120;
  el.innerHTML = `<h1>${searchView ? "Suche in deinen Fotos" : "Deine Fotos"}</h1>
    ${searchView ? `<p class="search-intro">Beschreibe ein Motiv oder suche nach einem Dateinamen.${faces.enabled && canManageFaces() ? " Du kannst auch einen bekannten Namen eingeben, z. B. Anna oder Wald mit Person Anna. Bestätigte Fotos und mögliche Vorschläge bleiben getrennt." : ""}</p>` : ""}
    <div class="filters search-filters">
    <label class="search-query" for="q">${searchView ? "Wonach suchst du?" : "Fotos durchsuchen"}
      <input type="text" id="q" placeholder="${searchView && faces.enabled && canManageFaces() ? "Zum Beispiel: Strand, Anna, Wald mit Person Anna …" : "Zum Beispiel: Strand, Geburtstag …"}" autocomplete="off"></label>
    ${!searchView && faces.enabled && canManageFaces() ? `<label class="search-query" for="person-names">Bestätigte Personen (optional)
      <input type="text" id="person-names" placeholder="Namen, durch Komma getrennt" autocomplete="off"></label>` : ""}
    <label>Ergebnisse <select id="search-mode"><option value="semantic">Ähnliche Motive</option><option value="filename">Dateiname</option></select></label>
    <label>Aufnahmejahr <select id="year"><option value="">Alle</option>
      ${yrs.years.map(y => `<option value="${esc(y.year)}">${esc(y.year)} (${esc(y.count)})</option>`).join("")}
      <option value="unknown">Unbekannt (${esc(yrs.unknown)})</option></select></label>
    <label>Sortierung <select id="sort">
      <option value="relevance" ${F.sort === "relevance" ? "selected" : ""}>Relevanz</option>
      <option value="filename" ${F.sort === "filename" ? "selected" : ""}>Dateiname</option>
      <option value="date_asc" ${F.sort === "date_asc" ? "selected" : ""}>Erstellungsdatum (aufsteigend)</option>
      <option value="date_desc" ${F.sort === "date_desc" ? "selected" : ""}>Erstellungsdatum (absteigend)</option>
      <option value="added_desc" ${F.sort === "added_desc" ? "selected" : ""}>Zuletzt hinzugefügt</option>
      <option value="added_asc" ${F.sort === "added_asc" ? "selected" : ""}>Zuerst hinzugefügt</option></select></label>
    <span class="small muted">${sessionInfo.local
      ? "Erstellungsdatum: Aufnahmedatum, sonst Dateiänderungsdatum."
      : "Erstellungsdatum: Aufnahmedatum; unbekannte Daten nach Dateiname."} Der Jahresfilter nutzt EXIF.</span>
    ${personFilterHtml(faces.people, F, "image", searchView)}</div>
    ${faces.error && !searchView ? `<p class="small err">Personenfilter nicht verfügbar: ${esc(faces.error)}</p>` : ""}
    <div id="search-people"></div>
    ${!searchView && faces.enabled && canManageFaces() ? `<section class="panel" id="gallery-person-suggestions" hidden>
      <h2 id="gallery-suggestion-title">Weitere mögliche Fotos</h2>
      <p class="small muted">Unbestätigte Ähnlichkeitsvorschläge aus der gesamten Sammlung. Bitte jedes Gesicht selbst prüfen; es wird nichts automatisch zugeordnet. Die Filter gelten weiterhin für die bestätigten Fotos darunter.</p>
      <div class="row"><button type="button" class="secondary" id="gallery-suggestion-refresh">Neu prüfen</button>
        <button type="button" class="secondary" id="gallery-suggestion-stop" hidden>Suche stoppen</button></div>
      <div class="person-cards" id="gallery-suggestion-items"></div>
      <p class="small muted" id="gallery-suggestion-status" role="status" aria-live="polite"></p>
      <button type="button" class="secondary" id="gallery-suggestion-more" hidden>Weitere Bilder prüfen</button>
    </section>` : ""}
    <p class="muted search-status" id="count" role="status" aria-live="polite"></p>
    <div class="search-result-columns"><div class="search-confirmed-results"><div id="confirmed-heading" hidden><h2>Bestätigte Fotos</h2></div>
    <div class="grid" id="grid"></div><div id="sentinel" style="height:40px"></div></div>
    ${searchView && faces.enabled && canManageFaces() ? `<section class="panel" id="possible-results" data-ranked="true" hidden>
      <h2>Wahrscheinliche und mögliche weitere Fotos</h2><p class="small muted">Nach Ähnlichkeit zum passendsten bestätigten Beispielfoto sortiert. „Wahrscheinlich“ bedeutet starke Ähnlichkeit, aber keine bestätigte Identität. Die Zuordnung wird erst nach deiner Bestätigung übernommen.</p>
      <div class="grid" id="possible-grid"></div><p class="small muted" id="possible-status" role="status"></p>
      <button class="secondary" id="possible-more" hidden>Weitere Fotos prüfen</button>
      <button class="secondary" id="possible-stop" hidden>Suche stoppen</button></section>` : ""}</div>`;
  const grid = $("#grid", el), count = $("#count", el), sentinel = $("#sentinel", el);
  const people = $("#search-people", el), sort = $("#sort", el);
  const possible = $("#possible-results", el), confirmedHeading = $("#confirmed-heading", el);
  if (!searchView && faces.enabled && canManageFaces()) {
    const section = $("#gallery-person-suggestions", el);
    if (section) gallerySuggestions = bindGalleryPersonSuggestions(section, () => active, () => reset(0, true));
  }
  function updateGalleryPerson() {
    if (!gallerySuggestions) return;
    const selected = F.personIds.length === 1 && !F.names.length && !/(?:^|\s)mit\s+person\s+/i.test(F.q)
      ? faces.people.find(p => String(p.id) === String(F.personIds[0])) : null;
    gallerySuggestions.setPerson(selected);
    confirmedHeading.hidden = !selected;
    if (selected) confirmedHeading.innerHTML = `<h2>Bestätigte Fotos von ${esc(selected.name)}</h2>`;
  }
  let possibleParams = null, possibleItems = [], possibleAfter = 0, possibleExamined = 0;
  let possibleRequest = 0, possibleQueued = Promise.resolve();
  const possibleGrid = possible && $("#possible-grid", possible);
  const possibleStatus = possible && $("#possible-status", possible);
  const possibleMore = possible && $("#possible-more", possible);
  const possibleStop = possible && $("#possible-stop", possible);
  function possibleSearch() {
    if (!possible || !possibleParams) return;
    const token = ++possibleRequest, searchGeneration = generation;
    const params = new URLSearchParams(possibleParams);
    const valid = () => active && generation === searchGeneration && token === possibleRequest && possible.isConnected;
    possible.hidden = false; possibleMore.hidden = true; possibleMore.disabled = true; possibleStop.hidden = false;
    possibleStatus.textContent = "Mögliche Fotos werden lokal geprüft …";
    possibleQueued = possibleQueued.catch(() => {}).then(async () => {
      let found = 0;
      try {
        do {
          if (!valid()) return;
          params.set("after", possibleAfter); params.set("limit", "50"); params.set("ranked", "true"); params.delete("offset");
          const page = await api("/faces/possible-search?" + params);
          if (!valid()) return;
          if (page.status !== "ok") { possibleStatus.textContent = "Mögliche Fotos nicht verfügbar. " + (page.message || ""); return; }
          if (page.next_after != null && page.next_after <= possibleAfter) throw new Error("Seitensuche nicht verfügbar");
          const base = possibleItems.length; possibleItems.push(...page.items); found += page.items.length;
          possibleExamined = page.examined; possibleAfter = page.next_after;
          possibleGrid.insertAdjacentHTML("beforeend", page.items.map((image, n) => `<button class="tile" data-possible-index="${base + n}">
            <div class="thumb"><img loading="lazy" alt="" src="/api/images/${encodeURIComponent(image.id)}/thumbnail"></div>
            <div class="meta"><span class="badge ${image.face_match_tier === "strong" ? "" : "warn"}">${image.face_match_tier === "strong" ? "Wahrscheinlicher Treffer" : "Möglicher Treffer"}</span><div class="name">${esc(image.filename)}</div></div></button>`).join(""));
          possibleStatus.textContent = `${possibleItems.length} unbestätigte Fotos · ${possibleExamined} Kandidaten geprüft${possibleAfter != null && found < 5 ? " · Suche läuft …" : possibleAfter != null ? " · weitere verfügbar" : " · Suche abgeschlossen"}`;
        } while (valid() && possibleAfter != null && found < 5);
      } catch { if (valid()) possibleStatus.textContent = "Mögliche Fotos konnten nicht geladen werden. Bitte erneut versuchen."; }
      finally { if (valid()) { possibleStop.hidden = true; possibleMore.hidden = possibleAfter == null; possibleMore.disabled = false; } }
    });
    return possibleQueued;
  }
  if (possible) {
    possibleMore.onclick = possibleSearch;
    possibleStop.onclick = () => { possibleRequest++; possibleStop.hidden = true; possibleMore.hidden = possibleAfter == null;
      possibleMore.disabled = false; possibleStatus.textContent = `Suche gestoppt · ${possibleExamined} Kandidaten geprüft`; };
    possibleGrid.onclick = guard(async e => {
      const button = e.target.closest("[data-possible-index]");
      if (!button) return;
      const index = Number(button.dataset.possibleIndex), item = possibleItems[index];
      if (!item) return;
      openLightbox(possibleItems, index, null, button); await inspectFaces(item);
    });
  }
  const load = () => {
    if (loading || !active) return loading;
    const request = generation, requestOffset = offset;
    const naturalPerson = F.q.match(/(?:^|\s)mit\s+person\s+(.+?)\s*$/i);
    const query = naturalPerson ? F.q.slice(0, naturalPerson.index).trim() : F.directName && F.mode === "semantic" ? "" : F.q;
    const names = [...new Set([...F.names, ...(naturalPerson ? [naturalPerson[1].trim()] : []), ...(F.directName && F.mode === "semantic" ? [F.directName] : [])])];
    const search = !!query || names.length > 0;
    const useSearch = search || F.personIds.length > 0;
    if (!replaceGallery) count.textContent = search ? "Suche läuft …" : "Bilder werden geladen …";
    const run = async () => {
      const p = new URLSearchParams({ offset: requestOffset, limit: PAGE });
      if (F.year === "unknown") p.set("unknown_year", "true"); else if (F.year) p.set("year", F.year);
      if (useSearch) {
        p.set("q", query); p.set("mode", F.mode); p.set("sort", F.sort);
        names.forEach(name => {
          if (Object.hasOwn(F.people, name)) p.append("person_id", F.people[name]);
          else p.append("person_name", name);
        });
        if (!searchView) appendPersonFilter(p, F);
        if (searchView && faces.enabled && canManageFaces() && F.mode === "semantic" && query && !names.length) p.set("auto_person", "true");
      } else {
        p.set("sort", F.sort === "relevance" || F.sort === "filename" ? F.gallerySort : F.sort);
      }
      try {
        const r = await api((useSearch ? "/search?" : "/images?") + p);
        if (!active || request !== generation) return;
        // Future pages and tentative search must use exactly the same person filter.
        if (searchView && r.person_query && p.has("auto_person")) {
          F.directName = r.person_query;
          p.set("q", "");
          p.delete("auto_person");
          p.append("person_name", F.directName);
        }
        if (replaceGallery && requestOffset === 0) {
          items = []; grid.innerHTML = ""; replaceGallery = false;
          grid.inert = false; grid.setAttribute("aria-busy","false");
        }
        total = r.total;
        const base = items.length; items.push(...r.items);
        nextOffset = useSearch ? r.next_offset :
          (requestOffset + r.items.length < total ? requestOffset + r.items.length : null);
        if (nextOffset != null && (nextOffset <= requestOffset || !r.items.length)) nextOffset = null;
        offset = nextOffset;
        grid.insertAdjacentHTML("beforeend", r.items.map((i, n) => `<div class="tile" tabindex="0" data-i="${base + n}">
          <div class="thumb"><img loading="lazy" decoding="async" alt="" src="/api/images/${encodeURIComponent(i.id)}/thumbnail"></div>
          <div class="meta"><div class="name" title="${esc(i.path)}">${esc(i.filename)}</div><div class="date">${esc(fmtDate(i.creation_at || i.taken_at))}</div></div></div>`).join(""));
        count.textContent = r.status === "ok" || !useSearch
          ? `${total ? `${total} ${total === 1 ? "Bild" : "Bilder"} gefunden.` : "Keine Bilder gefunden (0)."}${r.message ? " " + r.message : ""}`
          : (r.message || "Suche nicht verfügbar.");
        if (!total && !r.items.length) {
          const hasSearch = search || F.personIds.length > 0;
          grid.innerHTML = `<div class="empty-gallery">
            <h2>${hasSearch ? "Keine passenden Fotos gefunden." : "Noch keine Fotos in deiner Sammlung."}</h2>
            <p>${hasSearch ? "Versuche einen anderen Suchbegriff oder passe die Filter an." : "Füge einen Bilderordner hinzu und starte die Synchronisierung."}</p>
            ${!hasSearch && sessionInfo.admin ? `<a class="btn" href="#sources">Bilderordner hinzufügen</a>` : ""}
          </div>`;
        }
        if (searchView && possible && requestOffset === 0 && r.status === "ok" && (p.has("person_id") || p.has("person_name"))) {
          confirmedHeading.hidden = false;
          possibleParams = p;
          void possibleSearch();
        }
        if (r.status === "ambiguous" && Array.isArray(r.people)) {
          if (!searchView) F.names = [...new Set([...F.names, ...r.people.map(group => group.name)])];
          const nameInput = $("#person-names", el);
          if (nameInput) nameInput.value = F.names.join(", ");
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
          replaceGallery = false; grid.inert = false; grid.setAttribute("aria-busy","false");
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
  const reset = (delay = 0, keepGallery = false) => {
    generation++; clearTimeout(timer); loading = null; offset = 0; total = 0; nextOffset = null;
    // Do not collapse the confirmed-photo grid while a manual acceptance
    // refreshes the same filter. Replace it atomically when its page arrives.
    replaceGallery = keepGallery;
    grid.inert = keepGallery; grid.setAttribute("aria-busy", String(keepGallery));
    if (!keepGallery) { items = []; grid.innerHTML = ""; }
    people.innerHTML = "";
    possibleRequest++; possibleParams = null; possibleItems = []; possibleAfter = 0; possibleExamined = 0;
    if (possible) { possible.hidden = true; possibleGrid.innerHTML = ""; possibleStatus.textContent = ""; }
    confirmedHeading.hidden = true;
    updateGalleryPerson();
    $("#lightbox").hidden = true;
    if (!keepGallery) count.textContent = F.q || F.names.length || F.personIds.length
      ? "Suche läuft …" : "Bilder werden geladen …";
    if (delay) timer = setTimeout(load, delay); else return load();
  };
  io = new IntersectionObserver(es => { if (es[0].isIntersecting && nextOffset != null) load(); }, { rootMargin: "800px" });
  io.observe(sentinel);
  $("#q", el).oninput = e => {
    const hadQuery = !!F.q;
    F.q = e.target.value.trim();
    if (searchView) { F.names = []; F.directName = ""; F.people = Object.create(null); }
    if (!hadQuery && F.q) F.sort = "relevance";
    else if (hadQuery && !F.q) F.sort = F.gallerySort;
    sort.value = F.sort;
    reset(250);
  };
  const personNameInput = $("#person-names", el);
  if (personNameInput) personNameInput.oninput = e => {
    F.names = [...new Set(e.target.value.split(",").map(name => name.trim()).filter(Boolean))];
    F.people = Object.create(null); reset(250);
  };
  $("#year", el).onchange = e => { F.year = e.target.value; reset(); };
  $("#search-mode", el).onchange = e => { F.mode = e.target.value; if (searchView) { F.directName = ""; F.people = Object.create(null); } reset(); };
  if (!searchView) bindPersonFilter(el, F, "image", () => {
    imagePersonFilter.personIds = [...F.personIds]; imagePersonFilter.personMode = F.personMode;
    updatePrimaryNavigation("images"); reset();
  });
  $("#sort").onchange = e => {
    F.sort = e.target.value;
    if (sortOptions.includes(F.sort)) {
      F.gallerySort = F.sort;
      localStorage.setItem("image-sort", F.sort);
    }
    reset();
  };
  grid.onclick = e => {
    const t = e.target.closest(".tile");
    if (t) openLightbox(items, +t.dataset.i, () => nextOffset != null ? load() : null, t);
  };
  grid.onkeydown = e => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const t = e.target.closest(".tile");
    if (!t) return;
    e.preventDefault();
    openLightbox(items, +t.dataset.i, () => nextOffset != null ? load() : null, t);
  };
  updateGalleryPerson();
  await load();
};

views.search = async (el) => {
  await views.images(el, true);
  $("#q", el)?.focus?.();
};

function clusterReadableName(name, compact = false, limit = 20) {
  const plain = String(name || "Ähnliche Motive");
  const neutral = plain.match(/^Cluster (\d+)$/);
  const label = neutral ? (compact ? `Gruppe ${neutral[1]}` : `Ähnliche Motive · Gruppe ${neutral[1]}`) :
    (compact && plain.startsWith("Möglich: ") ? "? " + plain.slice(9) : plain);
  return compact && label.length > limit ? label.slice(0, limit - 1) + "…" : label;
}
views.clusters = async (el) => {
  let active = true;
  const generation = routeGeneration;
  const isActive = () => active && generation === routeGeneration;
  window.addEventListener("hashchange", () => { active = false; }, { once: true });
  const yrs = await api("/years");
  if (!isActive()) return;
  const filter = { year: "" };
  const yearsQuery = () => filter.year === "unknown" ? "unknown_year=true"
    : filter.year ? `year=${encodeURIComponent(filter.year)}` : "";
  let mapRequest = 0, memberRequest = 0;
  let selected = null, selectedMeta = null;
  let memberItems = [], memberOffset = 0, memberTotal = 0, memberLoading = false;
  let detail = null;
  const clearMembers = () => {
    memberRequest++;
    selected = null;
    memberLoading = false;
    if (detail) detail.innerHTML = "";
  };
  const yearSelect = () => `<label>Aufnahmejahr <select id="cluster-year"><option value="">Alle</option>
    ${yrs.years.map(y => `<option value="${y.year}" ${filter.year === String(y.year) ? "selected" : ""}>${y.year} (${y.count})</option>`).join("")}
    <option value="unknown" ${filter.year === "unknown" ? "selected" : ""}>Unbekannt (${yrs.unknown})</option>
    </select></label>`;
  const bindYear = focus => {
    const select = $("#cluster-year", el);
    select.onchange = e => { filter.year = e.target.value; loadMap(); };
    if (focus) select.focus();
  };
  const renderMapStatus = (message, failed = false) => {
    const focused = document.activeElement === $("#cluster-year", el);
    el.innerHTML = `<h1>Fotos nach Themen</h1><div class="filters">${yearSelect()}</div>
      <div class="panel" role="status"><p class="${failed ? "err" : "muted"}">${esc(message)}</p>
        ${failed ? `<button class="secondary" id="cluster-retry">Erneut versuchen</button>` : ""}</div>`;
    bindYear(focused);
    if (failed) $("#cluster-retry", el).onclick = () => loadMap();
  };
  const loadMap = async (offset = 0) => {
    const requestId = ++mapRequest;
    clearMembers();
    selectedMeta = null;
    const year = filter.year;
    renderMapStatus("Fotos nach Themen werden geladen …");
    const params = new URLSearchParams({ offset, limit: 1 });
    const query = yearsQuery();
    if (query) new URLSearchParams(query).forEach((value, key) => params.set(key, value));
    let data;
    try {
      data = await api("/clusters?" + params);
    } catch (error) {
      if (isActive() && requestId === mapRequest && year === filter.year)
        renderMapStatus(`Fotos nach Themen konnten nicht geladen werden: ${error.message}`, true);
      return;
    }
    if (!isActive() || requestId !== mapRequest || year !== filter.year) return;
    if (!data.semantic) {
      el.innerHTML = `<h1>Fotos nach Themen</h1><div class="panel">
        <p>Fotos nach Themen sind gerade nicht verfügbar. Du kannst deine Fotos weiterhin ansehen und durchsuchen.</p>
        <a href="#images">Fotos ansehen</a>
        <details class="technical-details"><summary>Weitere Informationen</summary><p class="small muted">${esc(data.reason)}</p></details></div>`;
      return;
    }
    const yearFocused = document.activeElement === $("#cluster-year", el);
    el.innerHTML = `<div class="row"><h1 class="grow">Fotos nach Themen</h1>
        ${sessionInfo.admin ? `<button class="secondary" id="cluster-rebuild">Layout neu berechnen</button>` : ""}</div>
      <p class="search-intro">Entdecke deine Fotos, automatisch nach ähnlichen Motiven gruppiert.</p>
      ${data.label_summary && data.cluster_total ? `<p class="small muted">${data.label_summary.automatic || 0} automatisch benannt · ${data.label_summary.tentative || 0} ${(data.label_summary.tentative || 0) === 1 ? "mögliches Thema" : "mögliche Themen"}</p>` : ""}
      ${data.label_summary?.tentative ? `<p class="small muted">Ein „?“ kennzeichnet ein vorsichtig vorgeschlagenes Oberthema, keinen eindeutigen Namen.</p>` : ""}
      ${data.label_summary?.unavailable ? `<p class="small muted">Für ${data.label_summary.unavailable} Gruppen ist das lokale Textmodell nicht verfügbar. Deine Fotos bleiben trotzdem gruppiert.</p>` : ""}
      ${data.label_summary?.uncertain || data.label_summary?.mixed ? `<p class="small muted">${(data.label_summary.uncertain || 0) + (data.label_summary.mixed || 0)} Gruppen haben noch keinen eindeutigen Namen. Neutrale Bezeichnungen vermeiden falsche Vermutungen.</p>` : ""}
      <div class="filters">${yearSelect()}
        <span class="muted">${data.core_count + data.assigned_count} Fotos in Themen · ${data.outlier_count} ohne Thema</span>
        ${sessionInfo.admin ? `<a href="#settings">Einstellungen der Themenkarte</a>` : ""}</div>
      <section id="cluster-hierarchy" class="panel" aria-label="Themenübersicht">
        <div class="row"><h2 class="grow">Themenkarte</h2>
          <span class="small muted">${data.cluster_total} Gruppen · ${data.core_count + data.assigned_count} Fotos · ${data.outlier_count} ohne Thema</span></div>
        <p class="small muted">Wähle ein Thema und dann eine Gruppe, um Fotos anzusehen. Fotos ohne passendes Thema bleiben am Rand der Karte.</p>
        <svg id="cluster-map" class="cluster-map" role="group"
          aria-label="Interaktive Themenkarte" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="row cluster-map-controls">
          <button class="secondary" id="cluster-zoom-in" aria-label="Vergrößern">+</button>
          <button class="secondary" id="cluster-zoom-out" aria-label="Verkleinern">−</button>
          <button class="secondary" id="cluster-reset">Alle Themen</button>
          <span id="cluster-level" class="small muted" aria-live="polite">Alle Themen</span>
          <button class="secondary" id="cluster-page-prev" hidden>Vorherige Untercluster</button>
          <button class="secondary" id="cluster-page-next" hidden>Weitere Untercluster</button>
          <span class="small muted">Mit Maus oder Finger schwenken; Mausrad oder Pinch zoomt.</span>
        </div>
        ${!data.metaclusters.length && !data.outlier_count ? `<p class="empty">Keine Themeninseln für diesen Filter vorhanden.</p>` : ""}
      </section>
      <section id="cluster-detail" aria-live="polite"></section>
      <details class="technical-details"><summary>Mehr zur Themenkarte</summary>
        <p class="small muted">Die Positionen zeigen eine visuelle Anordnung und keine exakte Nähe zwischen den Themen. Beim Öffnen eines Themas zeigen kleine Punkte bis zu 24 Fotos pro Untercluster. Bis zu 300 Fotos ohne passendes Thema werden am Kartenrand angezeigt.</p>
      </details>
      `;
    bindYear(yearFocused);
    const rebuild = $("#cluster-rebuild");
    if (rebuild) rebuild.onclick = guard(async () => {
      await api("/clusters/recalculate", { method: "POST" });
      toast("Cluster-Layout wurde neu berechnet."); loadMap();
    });
    const svg = $("#cluster-map");
    const palette = ["#5798ff", "#ab7cff", "#39b99a", "#f0a45e", "#e278a6", "#58b8ca"];
    // The overview contains only parent islands. Leaf geometry is fetched one page at a time.
    const maxThemeCount = data.metaclusters.reduce((max, theme) => Math.max(max, theme.count || 0), 1);
    const golden = Math.PI * (3 - Math.sqrt(5));
    // Area, rather than radius, grows with photo count; the base area
    // provides a readable, usable hit target even for very small groups.
    const normalizedRadius = (count, maximum, base) =>
      Math.sqrt(base ** 2 + (1 - base ** 2) * Math.max(0, Math.min(1, count / Math.max(1, maximum))));
    const layouts = data.metaclusters.map((theme, fallbackIndex) => {
      const index = Number.isInteger(theme.layout_index) ? theme.layout_index : fallbackIndex;
      // Older API responses can still be displayed on a deterministic spiral.
      const distance = 7 * Math.sqrt(index), angle = index * golden;
      return { theme, index,
        r: Number.isFinite(theme.layout_radius) && theme.layout_radius > 0
          ? theme.layout_radius : 5 * normalizedRadius(theme.count || 0, maxThemeCount, .36),
        x: Number.isFinite(theme.layout_x) ? theme.layout_x : distance * Math.cos(angle),
        y: Number.isFinite(theme.layout_y) ? theme.layout_y : distance * Math.sin(angle) };
    });
    const layoutById = new Map(layouts.map(item => [item.theme.id, item]));
    const minX = layouts.reduce((v, item) => Math.min(v, item.x - item.r), Infinity);
    const maxX = layouts.reduce((v, item) => Math.max(v, item.x + item.r), -Infinity);
    const minY = layouts.reduce((v, item) => Math.min(v, item.y - item.r), Infinity);
    const maxY = layouts.reduce((v, item) => Math.max(v, item.y + item.r), -Infinity);
    const outlierX = layouts.length ? maxX + 2.4 : 0;
    const outlierY = layouts.length ? minY + 2 : 0;
    const outlierRadius = Math.max(.6, Math.sqrt(data.outliers.length) * .17);
    const left = layouts.length ? minX : -outlierRadius;
    const top = Math.min(layouts.length ? minY : -outlierRadius, outlierY - outlierRadius - 1);
    const right = data.outlier_count ? outlierX + outlierRadius : layouts.length ? maxX : 5;
    const bottom = Math.max(layouts.length ? maxY : 5, outlierY + outlierRadius);
    const home = { x: left - .6, y: top - .6, w: Math.max(10, right - left + 1.2), h: Math.max(10, bottom - top + 1.2) };
    let box = { ...home }, themeRequest = 0, pageOffset = 0, nextOffset = null;
    const pageSize = 30;
    const projectedDots = (geometry, x, y, r, color, className = "cluster-image-point") => {
      const points = (geometry?.map_points || []).filter(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite));
      const sourceRadius = Number.isFinite(geometry?.radius) && geometry.radius > 0 ? geometry.radius : 1;
      const sourceX = Number.isFinite(geometry?.x) ? geometry.x : 0;
      const sourceY = Number.isFinite(geometry?.y) ? geometry.y : 0;
      return points.map(([px, py], j) => {
        const dx = (px - sourceX) / sourceRadius, dy = (py - sourceY) / sourceRadius;
        const scale = r * .8 / Math.max(1, Math.hypot(dx, dy));
        // A tiny deterministic spread makes collocated photos visible without
        // replacing their semantic projection by an artificial grid.
        const jitter = r * .035 * Math.sqrt(j + 1), a = j * golden;
        return `<circle class="${className}" cx="${x + dx * scale + Math.cos(a) * jitter}" cy="${y + dy * scale + Math.sin(a) * jitter}" r="${r * .045}" fill="${color}" aria-hidden="true" pointer-events="none"/>`;
      }).join("");
    };
    svg.innerHTML = `<defs>${layouts.map(({ index, x, y, r }) => `<clipPath id="theme-cover-${index}"><circle cx="${x}" cy="${y - r * .09}" r="${r * .36}"/></clipPath>`).join("")}</defs>` +
      layouts.map(({ theme, index, x, y, r }) => {
        const color = palette[index % palette.length];
        const representative = !filter.year && theme.children.find(child => child.representative)?.representative;
        return `<g class="cluster-theme" data-theme-group="${esc(theme.id)}">
          <g data-theme="${esc(theme.id)}" role="button" tabindex="0" aria-expanded="false"
            aria-label="${esc(clusterReadableName(theme.name))}, ${theme.cluster_count} Untercluster, ${theme.count} Bilder">
            <title>${esc(clusterReadableName(theme.name))} · ${theme.cluster_count} Untercluster · ${theme.count} Bilder</title>
            <circle class="cluster-theme-background" cx="${x}" cy="${y}" r="${r}" fill="${color}" fill-opacity=".16" stroke="${color}" stroke-width="${r * .02}"/>
            ${theme.preview ? projectedDots(theme.preview, x, y - r * .12, r * .7, color, "cluster-theme-point") : ""}
            ${!theme.preview && representative ? `<image class="cluster-theme-cover" data-src="/api/images/${encodeURIComponent(representative)}/thumbnail"
              x="${x - r * .36}" y="${y - r * .45}" width="${r * .72}" height="${r * .72}" preserveAspectRatio="xMidYMid slice" clip-path="url(#theme-cover-${index})"/>` : ""}
            <text class="cluster-theme-label" x="${x}" y="${y + r * .45}" style="font-size:${Math.max(.36, r * .104)}px">${esc(clusterReadableName(theme.name, true, Math.max(8, Math.floor(r * 4))))}</text>
            <text class="cluster-theme-label" x="${x}" y="${y + r * .68}" style="font-size:${Math.max(.26, r * .07)}px">${r < 3 ? `${theme.count} Bilder` : `${theme.cluster_count} Untercluster · ${theme.count} Bilder`}</text>
          </g><g class="cluster-leaves"></g></g>`;
      }).join("") + (data.outlier_count ? `<g aria-label="${data.outlier_count} Ausreißer">
        <text class="cluster-outlier-label" x="${outlierX - outlierRadius}" y="${outlierY - outlierRadius - .4}" style="font-size:.45px">${data.outlier_count} Ausreißer</text>
        ${data.outliers.map((point, i) => {
          const distance = .17 * Math.sqrt(i + .5), angle = i * golden;
          return `<circle class="cluster-point" cx="${outlierX + Math.cos(angle) * distance}" cy="${outlierY + Math.sin(angle) * distance}" r=".065"/>`;
        }).join("")}</g>` : "");
    const groupFor = id => [...svg.querySelectorAll("[data-theme-group]")].find(group => group.dataset.themeGroup === id);
    const setBox = (next, loadCovers = true) => {
      box = next; svg.setAttribute("viewBox", `${box.x} ${box.y} ${box.w} ${box.h}`);
      if (!loadCovers) return;
      const rect = svg.getBoundingClientRect();
      svg.querySelectorAll("[data-theme-group]").forEach(group => {
        const item = layoutById.get(group.dataset.themeGroup), image = group.querySelector(".cluster-theme-cover");
        if (image && item.x + item.r >= box.x && item.x - item.r <= box.x + box.w &&
            item.y + item.r >= box.y && item.y - item.r <= box.y + box.h &&
            item.r * 2 * rect.width / box.w >= 35 && !image.getAttribute("href"))
          image.setAttribute("href", image.dataset.src);
      });
    };
    const reduceMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? true;
    const canAnimate = () => !reduceMotion() && typeof window.requestAnimationFrame === "function";
    let cameraGeneration = 0;
    const cancelCamera = () => { cameraGeneration++; };
    const animateBox = (next, duration = 360) => {
      const ticket = ++cameraGeneration, from = { ...box };
      if (!canAnimate()) { setBox(next); return; }
      let started;
      const frame = now => {
        if (!isActive() || requestId !== mapRequest || ticket !== cameraGeneration) return;
        if (reduceMotion()) { setBox(next); return; }
        started ??= now;
        const t = Math.min(1, (now - started) / duration);
        const eased = t * t * (3 - 2 * t);
        const tween = Object.fromEntries(Object.keys(from).map(key =>
          [key, from[key] + (next[key] - from[key]) * eased]));
        // Do not repeatedly scan hundreds of thumbnail elements during a tween.
        setBox(t < 1 ? tween : next, t >= 1);
        if (t < 1) window.requestAnimationFrame(frame);
      };
      window.requestAnimationFrame(frame);
    };
    const zoomAt = (factor, px = .5, py = .5) => {
      cancelCamera();
      const w = box.w * factor, h = box.h * factor;
      if (w < .6 || h < .6 || w > home.w * 4 || h > home.h * 4) return;
      setBox({ x: box.x + box.w * px * (1 - factor), y: box.y + box.h * py * (1 - factor), w, h });
    };
    const pointerPosition = (clientX, clientY, reference = box) => {
      const rect = svg.getBoundingClientRect();
      const scale = Math.min(rect.width / reference.w, rect.height / reference.h);
      return { x: (clientX - rect.left - (rect.width - reference.w * scale) / 2) / scale,
        y: (clientY - rect.top - (rect.height - reference.h * scale) / 2) / scale, scale };
    };
    const updatePageControls = (status = "") => {
      $("#cluster-level").textContent = selectedMeta ? `${clusterReadableName(selectedMeta.name)} · ${status}` : "Alle Themen";
      const prev = $("#cluster-page-prev"), next = $("#cluster-page-next");
      prev.hidden = !selectedMeta || pageOffset === 0;
      next.hidden = !selectedMeta || nextOffset === null;
    };
    let collapsingGroup = null, collapseTimer = null;
    const resetGroup = group => {
      if (!group) return;
      const leaves = group.querySelector(".cluster-leaves");
      leaves.innerHTML = "";
      leaves.removeAttribute?.("aria-hidden");
      group.classList.remove("expanded", "collapsing");
      group.querySelector("[data-theme]")?.setAttribute("aria-expanded", "false");
    };
    const finishCollapse = () => {
      if (collapseTimer !== null) clearTimeout(collapseTimer);
      collapseTimer = null;
      resetGroup(collapsingGroup);
      collapsingGroup = null;
    };
    const clearTheme = () => {
      themeRequest++;
      finishCollapse();
      if (selectedMeta) resetGroup(groupFor(selectedMeta.id));
      selectedMeta = null; pageOffset = 0; nextOffset = null;
    };
    const showAll = () => {
      clearMembers();
      finishCollapse();
      const group = selectedMeta && groupFor(selectedMeta.id);
      const leaves = group?.querySelector(".cluster-leaves");
      if (canAnimate() && leaves?.innerHTML) {
        themeRequest++;
        selectedMeta = null; pageOffset = 0; nextOffset = null;
        collapsingGroup = group;
        // The retiring children are visible only for the reverse transition,
        // never as interactive or keyboard-accessible controls.
        leaves.setAttribute?.("aria-hidden", "true");
        leaves.querySelectorAll?.("[data-cluster]").forEach(node => {
          node.setAttribute("tabindex", "-1");
          // If the user goes back during the opening animation, start the
          // reverse from the current visual state, not the finished endpoint.
          const visual = window.getComputedStyle?.(node);
          if (visual && node.style) {
            node.style.setProperty("--leaf-exit-transform", visual.transform);
            node.style.setProperty("--leaf-exit-opacity", visual.opacity);
          }
        });
        group.querySelector("[data-theme]")?.setAttribute("aria-expanded", "false");
        group.classList.remove("expanded");
        group.classList.add("collapsing");
        collapseTimer = setTimeout(finishCollapse, 320);
      } else {
        clearTheme();
      }
      updatePageControls(); animateBox({ ...home });
    };
    const loadThemePage = async (offset, keyboard = false) => {
      const theme = selectedMeta, year = filter.year, request = ++themeRequest;
      clearMembers(); pageOffset = offset; nextOffset = null; updatePageControls("Untercluster werden geladen …");
      const group = groupFor(theme.id);
      group.querySelector(".cluster-leaves").innerHTML = "";
      const params = new URLSearchParams({ metacluster_id: theme.id, offset, limit: pageSize });
      const query = yearsQuery();
      if (query) new URLSearchParams(query).forEach((value, key) => params.set(key, value));
      try {
        const result = await api("/clusters?" + params);
        if (!isActive() || request !== themeRequest || theme !== selectedMeta || year !== filter.year) return;
        nextOffset = result.next_offset;
        const item = layoutById.get(theme.id), count = result.clusters.length;
        const fallbackR = item.r / 5 * Math.min(1.05, 2.5 / Math.sqrt(Math.max(1, count)));
        const semanticGeometry = count && result.clusters.every(c =>
          Number.isFinite(c.x) && Number.isFinite(c.y) && Number.isFinite(c.radius) && c.radius > 0);
        const centerX = semanticGeometry ? result.clusters.reduce((sum, c) => sum + c.x, 0) / count : 0;
        const centerY = semanticGeometry ? result.clusters.reduce((sum, c) => sum + c.y, 0) / count : 0;
        const maxLeafCount = result.clusters.reduce((max, c) => Math.max(max, c.count || 0), 1);
        const relativeRadii = result.clusters.map(c => normalizedRadius(c.count || 0, maxLeafCount, .25));
        // One common scaling factor keeps the count ordering even after a
        // year filter while ensuring every circle fits its previously packed
        // semantic leaf radius. Original centers are not moved.
        const leafScale = semanticGeometry ? Math.min(...result.clusters.map((c, i) =>
          c.radius / relativeRadii[i])) : 0;
        const displayRadii = relativeRadii.map(r => leafScale * r);
        const geometryScale = semanticGeometry ? item.r * .86 / Math.max(...result.clusters.map((c, i) =>
          Math.hypot(c.x - centerX, c.y - centerY) + displayRadii[i])) : 0;
        group.querySelector(".cluster-leaves").innerHTML = result.clusters.map((child, i) => {
          const angle = i * golden, distance = count === 1 ? 0 : item.r * .73 * Math.sqrt((i + .5) / count);
          const r = semanticGeometry ? displayRadii[i] * geometryScale : fallbackR * relativeRadii[i];
          const x = item.x + (semanticGeometry ? (child.x - centerX) * geometryScale : Math.cos(angle) * distance);
          const y = item.y + (semanticGeometry ? (child.y - centerY) * geometryScale : Math.sin(angle) * distance);
          const color = palette[(item.index + offset + i) % palette.length];
          const image = child.representatives?.[0];
          const dots = projectedDots(child, x, y, r, color);
          const small = r < item.r * .19;
          const nameSize = Math.max(r * .25, item.r * .047);
          const countSize = Math.max(r * .23, item.r * .04);
          return `<g class="cluster-leaf" tabindex="0" role="button" data-cluster="${esc(child.id)}"
            style="--leaf-origin-x:${x}px;--leaf-origin-y:${y}px;--leaf-shift-x:${item.x - x}px;--leaf-shift-y:${item.y - y}px"
            aria-label="${esc(clusterReadableName(child.name))}, ${child.count} Bilder"><title>${esc(clusterReadableName(child.name))} · ${child.count} Bilder</title>
            <circle cx="${x}" cy="${y}" r="${r}" fill="${color}" fill-opacity=".20" stroke="${color}" stroke-width="${r * .05}"/>
            ${dots}
            ${image ? `<image href="/api/images/${encodeURIComponent(image)}/thumbnail" x="${x - r * .25}" y="${y - r * .62}" width="${r * .5}" height="${r * .5}" preserveAspectRatio="xMidYMid slice"/>` : ""}
            <text class="cluster-svg-label" x="${x}" y="${small ? y + r + nameSize * 1.15 : y + r * .48}" style="font-size:${nameSize}px">${esc(clusterReadableName(child.name, true, 12))}</text>
            <text class="cluster-svg-label" x="${x}" y="${small ? y + r + nameSize * 1.15 + countSize * 1.15 : y + r * .78}" style="font-size:${countSize}px">${child.count} Bilder</text></g>`;
        }).join("");
        group.classList.add("expanded");
        group.querySelector("[data-theme]")?.setAttribute("aria-expanded", "true");
        updatePageControls(count ? `Untercluster ${offset + 1}–${offset + count} von ${result.cluster_total}` : "Keine Untercluster");
        if (keyboard) group.querySelector("[data-cluster]")?.focus();
      } catch (error) {
        if (!isActive() || request !== themeRequest || theme !== selectedMeta) return;
        updatePageControls("Untercluster konnten nicht geladen werden");
        toast(error.message, true);
      }
    };
    const showTheme = (id, keyboard = false) => {
      const item = layoutById.get(id);
      if (!item) return;
      clearMembers(); clearTheme(); selectedMeta = item.theme;
      animateBox({ x: item.x - item.r * 1.1, y: item.y - item.r * 1.1, w: item.r * 2.2, h: item.r * 2.2 });
      loadThemePage(0, keyboard);
    };
    setBox(box); updatePageControls();
    $("#cluster-zoom-in").onclick = () => zoomAt(.8);
    $("#cluster-zoom-out").onclick = () => zoomAt(1.25);
    $("#cluster-reset").onclick = showAll;
    $("#cluster-page-prev").onclick = () => loadThemePage(Math.max(0, pageOffset - pageSize), true);
    $("#cluster-page-next").onclick = () => { if (nextOffset !== null) loadThemePage(nextOffset, true); };
    svg.onwheel = e => {
      e.preventDefault();
      const point = pointerPosition(e.clientX, e.clientY);
      zoomAt(e.deltaY < 0 ? .85 : 1.18, point.x / box.w, point.y / box.h);
    };
    const pointers = new Map();
    let gesture = null, dragged = false, suppressClick = false, suppressTimer = null;
    const pointerDistance = values => Math.hypot(values[0].x - values[1].x, values[0].y - values[1].y);
    svg.onpointerdown = e => {
      cancelCamera();
      const captureTarget = e.target.closest("[data-cluster], [data-theme]") || svg;
      captureTarget.setPointerCapture(e.pointerId);
      if (!pointers.size) dragged = false;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const values = [...pointers.values()];
      // Even a pinch with no measurable movement is not a map click.
      if (values.length > 1) dragged = true;
      gesture = values.length > 1
        ? { box: { ...box }, distance: pointerDistance(values), midpoint: { x: (values[0].x + values[1].x) / 2, y: (values[0].y + values[1].y) / 2 } }
        : { box: { ...box }, x: e.clientX, y: e.clientY };
    };
    svg.onpointermove = e => {
      if (!pointers.has(e.pointerId) || !gesture) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const values = [...pointers.values()];
      if (values.length > 1 && gesture.distance > 0) {
        const distance = pointerDistance(values), factor = gesture.distance / distance;
        const cx = gesture.midpoint.x, cy = gesture.midpoint.y;
        const point = pointerPosition(cx, cy, gesture.box);
        const px = point.x / gesture.box.w, py = point.y / gesture.box.h;
        const w = gesture.box.w * factor, h = gesture.box.h * factor;
        setBox({ x: gesture.box.x + gesture.box.w * px - w * px, y: gesture.box.y + gesture.box.h * py - h * py, w, h });
        dragged = true;
      } else if (values.length === 1) {
        const scale = pointerPosition(gesture.x, gesture.y, gesture.box).scale;
        const dx = (e.clientX - gesture.x) / scale;
        const dy = (e.clientY - gesture.y) / scale;
        setBox({ ...gesture.box, x: gesture.box.x - dx, y: gesture.box.y - dy });
        if (Math.abs(dx) + Math.abs(dy) > .02) dragged = true;
      }
    };
    const endPointer = e => {
      pointers.delete(e.pointerId);
      if (dragged) {
        suppressClick = true;
        if (suppressTimer !== null) clearTimeout(suppressTimer);
        suppressTimer = setTimeout(() => { suppressClick = false; suppressTimer = null; }, 180);
      }
      const remaining = [...pointers.values()];
      gesture = remaining.length ? { box: { ...box }, x: remaining[0].x, y: remaining[0].y } : null;
    };
    svg.onpointerup = endPointer; svg.onpointercancel = endPointer;
    detail = $("#cluster-detail");
    const renderMembers = () => {
      const selectedCluster = data.metaclusters.flatMap(theme => theme.children)
        .find(cluster => cluster.id === selected);
      detail.innerHTML = `<div class="row"><button class="secondary" id="cluster-back-themes">Alle Themen</button>
        ${selectedMeta ? `<span class="muted" aria-current="location">${esc(clusterReadableName(selectedMeta.name))}</span>` : ""}
        <h2 class="grow" id="cluster-detail-title" tabindex="-1">${esc(clusterReadableName(selectedCluster?.name))} · ${memberTotal} Bilder</h2>
        <button class="secondary" id="cluster-close">Zurück zu Unterclustern</button></div>
        <div class="grid" id="cluster-grid">${memberItems.map((item, i) => `<div class="tile" tabindex="0" data-member="${i}">
          <div class="thumb"><img loading="lazy" decoding="async" alt="" src="/api/images/${item.id}/thumbnail"></div>
          <div class="meta"><div class="name">${esc(item.filename)}</div><div class="date">${esc(fmtDate(item.taken_at))}</div></div></div>`).join("")}</div>
        ${memberOffset < memberTotal ? `<button class="secondary" id="cluster-more">Weitere Bilder laden</button>` : ""}
        <span class="small muted">${selectedCluster ? `${selectedCluster.count} Bilder im gewählten Filter` : ""}</span>`;
      $("#cluster-close").onclick = () => {
        clearMembers();
        if (lastLeaf) lastLeaf.focus();
      };
      $("#cluster-back-themes").onclick = () => {
        showAll(); $("#cluster-reset").focus();
      };
      const more = $("#cluster-more");
      if (more) more.onclick = guard(loadMembers);
      const grid = $("#cluster-grid");
      if (grid) {
        grid.onclick = e => {
          const tile = e.target.closest(".tile");
          if (tile) openLightbox(memberItems, +tile.dataset.member, loadMembers, tile);
        };
        grid.onkeydown = e => {
          if (e.key !== "Enter" && e.key !== " ") return;
          const tile = e.target.closest(".tile");
          if (!tile) return;
          e.preventDefault();
          openLightbox(memberItems, +tile.dataset.member, loadMembers, tile);
        };
      }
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
        if (!isActive() || requestId !== memberRequest || clusterId !== selected || year !== filter.year) return;
        memberItems.push(...result.items); memberOffset += result.items.length; memberTotal = result.total;
        renderMembers();
      } finally {
        if (requestId === memberRequest) memberLoading = false;
      }
    }
    let lastLeaf = null;
    const selectCluster = guard(async (clusterId, target, keyboard) => {
      clearMembers();
      selected = clusterId;
      lastLeaf = target;
      selectedMeta = data.metaclusters.find(theme =>
        theme.children.some(child => child.id === clusterId)) || null;
      await loadMembers(true);
      if (isActive() && keyboard && selected === clusterId) $("#cluster-detail-title")?.focus();
    });
    const activate = async (target, keyboard = false) => {
      const leaf = target.closest("[data-cluster]");
      if (leaf) {
        if (selectedMeta?.children.some(child => child.id === leaf.dataset.cluster))
          await selectCluster(leaf.dataset.cluster, leaf, keyboard);
        return;
      }
      const theme = target.closest("[data-theme]");
      if (theme) showTheme(theme.dataset.theme, keyboard);
    };
    svg.onclick = e => {
      if (suppressClick) return;
      const leaf = e.target.closest("[data-cluster]");
      // Only a real pointer click on the map can dismiss an expanded island.
      // Keyboard/assistive-technology activation (detail=0) and child buttons
      // retain their explicit navigation behavior.
      const pointerClick = (e.detail > 0 || !!e.pointerType) &&
        Number.isFinite(e.clientX) && Number.isFinite(e.clientY);
      if (selectedMeta && !leaf && pointerClick) {
        const item = layoutById.get(selectedMeta.id);
        const point = pointerPosition(e.clientX, e.clientY);
        if (item && Math.hypot(box.x + point.x - item.x, box.y + point.y - item.y) > item.r) {
          const group = groupFor(selectedMeta.id);
          // Keep the keyboard focus out of children retiring in the reverse animation.
          if (group?.contains?.(document.activeElement))
            group.querySelector("[data-theme]")?.focus({ preventScroll: true });
          showAll();
        }
        // The unoccupied space inside this island should not reload its children.
        return;
      }
      return activate(e.target);
    };
    svg.onkeydown = e => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault(); activate(e.target, true);
    };

  };
  await loadMap();
};

let lb = { items: [], i: 0 };
let faceInspectionRequest = 0;
let lbReturnFocus = null;
function hideFaceInspector() {
  faceInspectionRequest++;
  $("#lb-faces").hidden = true; $("#lb-faces").innerHTML = "";
  $("#lightbox").classList.remove("inspecting");
}
function closeLightbox() {
  hideFaceInspector(); $("#lightbox").hidden = true;
  const target = lbReturnFocus; lbReturnFocus = null;
  if (target?.isConnected) target.focus();
}
async function inspectFaces(image) {
  if (!canManageFaces()) return;
  const request = ++faceInspectionRequest, panel = $("#lb-faces");
  panel.hidden = false; $("#lightbox").classList.add("inspecting");
  panel.textContent = "Gesichter werden geladen …";
  try {
    const context = await faceContext();
    if (request !== faceInspectionRequest) return;
    if (!context.available || !context.enabled) {
      panel.innerHTML = `<h2>Gesichtskorrektur</h2><p>${esc(context.error || "Gesichtserkennung ist ausgeschaltet.")}</p>
        <p class="small muted">Opt-in und explizite lokale Modellpfade unter Einstellungen erforderlich.</p>
        <button class="secondary" id="face-inspector-close">Schließen</button>`;
      $("#face-inspector-close").onclick = hideFaceInspector;
      return;
    }
    const result = await api(`/images/${encodeURIComponent(image.id)}/faces`);
    const suggestions = await Promise.all(result.faces.map(async face => {
      if (face.state !== "unreviewed") return null;
      try { return (await api(`/faces/${encodeURIComponent(face.id)}/suggestion${broaderFaceReview ? "?broader=true" : ""}`)).suggestion; }
      catch (e) { return { error: e.message }; }
    }));
    if (request !== faceInspectionRequest) return;
    panel.innerHTML = `<div class="row"><h2 class="grow">Gesichtskorrektur</h2>
      <button class="secondary" id="face-inspector-close">Schließen</button></div>${faceNotice}
      ${result.faces.map((face, n) => {
        const suggestion = suggestions[n], suggested = context.people.find(p => p.id === suggestion?.person_id);
        const assigned = context.people.find(p => p.id === face.person_id);
        return `<section class="person-card" data-face="${esc(face.id)}"><h2>Gesicht ${n + 1} · ${esc(faceStateName(face.state))}</h2>
          ${faceCrop(face, image)}
          <p>${assigned ? `Person: ${esc(assigned.name)}` : "Keine bestätigte Person"}</p>
          <p class="small muted">Erkennungsqualität: ${Number.isFinite(face.quality) ? Number(face.quality).toFixed(2) : "unbekannt"} ·
            Unsicherheit: ${Number.isFinite(face.uncertainty) ? Number(face.uncertainty).toFixed(2) : "unbekannt"}</p>
          ${suggested ? `<p class="face-notice">${suggestion.tier === "broader" ? "Besonders unsicherer Zusatzvorschlag" : suggestion.tier === "tentative" ? "Zusätzlicher unsicherer Vorschlag" : "Unsicherer Vorschlag"}: <b>${esc(suggested.name)}</b><br>
            <span class="small muted">Ähnlichkeit ${Number.isFinite(suggestion.similarity) ? Number(suggestion.similarity).toFixed(2) : "unbekannt"} – keine Identitätswahrscheinlichkeit.</span></p>
            <button data-face-action="confirm" data-suggested="${esc(suggested.id)}" data-broader="${suggestion.tier === "broader"}">Vorschlag bestätigen</button>
            <button class="secondary" data-face-action="reject" data-suggested="${esc(suggested.id)}" data-broader="${suggestion.tier === "broader"}">Nicht diese Person</button>` :
            `<p class="small muted">${esc(suggestion?.error ? "Vorschlag nicht verfügbar: " + suggestion.error : "Kein eindeutiger Vorschlag.")}</p>`}
          <div class="face-actions"><select class="face-person" aria-label="Person für Gesicht ${n + 1}">
            <option value="">Person wählen</option>${personOptions(context.people, face.person_id)}</select>
            <button data-face-action="assign">Zuordnen</button><button class="secondary" data-face-action="unknown">Unbekannt lassen</button></div>
          <div class="face-actions"><input class="face-new-name" type="text" maxlength="200" aria-label="Neue Person für Gesicht ${n + 1}" placeholder="Neue Person">
            <button class="secondary" data-face-action="create">Anlegen und zuordnen</button></div></section>`;
      }).join("") || `<p class="muted">Keine Gesichter indexiert. Nach Opt-in bitte synchronisieren; es werden keine Treffer erfunden.</p>`}`;
    $("#face-inspector-close").onclick = hideFaceInspector;
    panel.onclick = guard(async e => {
      const button = e.target.closest("[data-face-action]");
      if (!button || button.disabled) return;
      const card = button.closest("[data-face]"), id = card.dataset.face, action = button.dataset.faceAction;
      let person_id = ["confirm", "reject"].includes(action) ? button.dataset.suggested : $(".face-person", card).value;
      if (action === "create") {
        const name = $(".face-new-name", card).value.trim();
        if (!name) return toast("Bitte einen Namen eingeben.", true);
        person_id = (await api("/people", { method: "POST", body: { name } })).id;
      }
      if (action !== "unknown" && !person_id) return toast("Bitte eine Person auswählen.", true);
      button.disabled = true;
      try {
        if (action === "unknown") await api(`/faces/${encodeURIComponent(id)}/unknown`, { method: "POST" });
        else if (["confirm", "reject"].includes(action)) await api(`/faces/${encodeURIComponent(id)}/suggestion/decision`, {
          method: "POST", body: { person_id, accept: action === "confirm",
            ...(button.dataset.broader === "true" ? { broader: true } : {}) } });
        else await api(`/faces/${encodeURIComponent(id)}/assignment`, { method: "PUT", body: { person_id } });
        if (person_id && action !== "unknown") {
          lastSuggestionPerson = person_id;
          await refreshPersonSuggestions?.(person_id);
        }
        if (action !== "reject") refreshPersonStacks?.(action === "create" ? person_id : "");
        toast(action === "unknown" ? "Gesicht bleibt unbekannt." : action === "reject" ? "Vorschlag abgelehnt." : "Zuordnung bestätigt.");
        if (request === faceInspectionRequest) await inspectFaces(image);
      } finally { button.disabled = false; }
    });
  } catch (e) {
    if (request === faceInspectionRequest) {
      panel.innerHTML = `<h2>Gesichtskorrektur nicht verfügbar</h2><p class="err">${esc(e.message)}</p>
        <button class="secondary" id="face-inspector-close">Schließen</button>`;
      $("#face-inspector-close").onclick = hideFaceInspector;
    }
  }
}
function canRevealLocation() {
  return sessionInfo.local === true && sessionInfo.admin === true && sessionInfo.reveal_location === true;
}
function showLb() {
  hideFaceInspector();
  const it = lb.items[lb.i]; if (!it) return;
  $("#lb-img").src = `/api/images/${encodeURIComponent(it.id)}/preview`;
  $("#lb-img").alt = it.filename || "";
  $("#lb-info").innerHTML = `${esc(it.filename)} · ${esc(fmtDate(it.creation_at || it.taken_at))} · ${esc(it.width)}×${esc(it.height)} ${esc(it.format || "")}<br><span class="small muted">${esc(it.path)}</span>
    ${canRevealLocation() ? `<br><button type="button" class="secondary" id="lb-reveal-location">Speicherort öffnen</button>` : ""}
    ${canManageFaces() ? `<br><button class="secondary" id="lb-face-open">Gesichter prüfen / korrigieren</button>` : ""}`;
  const revealOpen = $("#lb-reveal-location");
  if (revealOpen && canRevealLocation()) revealOpen.onclick = guard(async () => {
    revealOpen.disabled = true;
    try {
      await api(`/images/${encodeURIComponent(it.id)}/reveal-location`, { method: "POST" });
      toast("Speicherort im Dateimanager geöffnet.");
    } finally { revealOpen.disabled = false; }
  });
  const faceOpen = $("#lb-face-open");
  if (faceOpen) faceOpen.onclick = () => inspectFaces(it);
}
function openLightbox(items, i, more, trigger = document.activeElement) {
  lb = { items, i, more }; lbReturnFocus = trigger;
  $("#lightbox").hidden = false; showLb(); $("#lb-close").focus();
}
const lbMove = async d => {
  if (d > 0 && lb.i >= lb.items.length - 1 && lb.more) await lb.more();
  lb.i = Math.min(Math.max(lb.i + d, 0), lb.items.length - 1);
  showLb();
  if (lb.i > lb.items.length - 10 && lb.more) lb.more();
};
$("#lb-close").onclick = closeLightbox;
$("#lb-prev").onclick = () => lbMove(-1); $("#lb-next").onclick = () => lbMove(1);
$("#lightbox").onclick = e => { if (e.target.id === "lightbox") closeLightbox(); };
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
  if (e.key === "Escape") closeLightbox();
  if (e.key === "Tab") {
    const dialog = $("#lightbox");
    const focusable = [...dialog.querySelectorAll("button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),[tabindex]:not([tabindex='-1'])")]
      .filter(node => !node.closest("[hidden]"));
    if (!focusable.length) { e.preventDefault(); return; }
    const first = focusable[0], last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    return;
  }
  if (e.target.closest("input,select,textarea,button")) return;
  if (e.key === "ArrowLeft") lbMove(-1); if (e.key === "ArrowRight") lbMove(1);
});

views.settings = async (el) => {
  const generation = routeGeneration;
  const [s, lan] = await Promise.all([api("/settings"), api("/lan")]), u = s.usage, ms = s.model_status;
  if (generation !== routeGeneration) return;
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
      <div class="row"><label style="display:flex;flex-wrap:wrap;gap:4px;max-width:100%">Modell <select id="model" style="max-width:100%">
        ${["auto", "builtin-color", "open_clip:ViT-B-32:laion2b_s34b_b79k", "open_clip:ViT-B-16-SigLIP:webli"].map(m => `<option ${m === s.model ? "selected" : ""}>${esc(m)}</option>`).join("")}</select></label>
        <label>Gerät <select id="device">${["auto", "cpu", "cuda", "mps"].map(m => `<option ${m === s.device ? "selected" : ""}>${m}</option>`).join("")}</select></label>
        <label>Batchgröße <input type="number" id="bs" min="1" max="512" value="${s.batch_size}" style="width:80px"></label>
        <label>Worker <input type="number" id="wk" min="1" max="32" value="${s.workers}" style="width:70px"></label>
        <button id="save">Speichern</button></div>
      <p class="small muted">Bei Modellwechsel werden Embeddings des neuen Modells bei der nächsten Synchronisation erzeugt; vorhandene Embeddings anderer Modelle bleiben erhalten.</p>
      <table><tr><th>Modell</th><th>Version</th><th>Embeddings</th></tr>${ms.models.map(m => `<tr><td>${esc(m.id)}</td><td>${esc(m.version)}</td><td>${m.embedding_count}</td></tr>`).join("") || '<tr><td colspan="3" class="muted">Noch keine.</td></tr>'}</table>
      <div class="row" style="margin-top:12px"><button class="danger" id="rebuild">Embeddings des aktiven Modells neu erstellen</button></div></div>`;
  el.insertAdjacentHTML("beforeend", `<div class="panel"><h2 style="margin-top:0">Gemeinsamer NAS-Cache (optional)</h2>
    <p class="small muted">Nur Bild-Embedding-Vektoren werden geteilt, keine Thumbnails.
      Der Cache ist standardmäßig schreibgeschützt; höchstens ein Gerät darf schreiben.
      Relative Dateinamen sind für Cache-Leser sichtbar. Gesichter, Personennamen,
      absolute private Pfade und Clusterlayouts werden nicht in den Cache geschrieben.</p>
    <div class="row"><input class="grow" type="text" id="shared-cache-path" value="${esc(s.shared_cache_path || "")}" placeholder="Optionaler Ordner auf der NAS-Freigabe">
      <label><input type="checkbox" id="shared-cache-writer" ${s.shared_cache_writer ? "checked" : ""}> Dieses Gerät darf schreiben</label>
      <button id="shared-cache-save" class="secondary">NAS-Cache speichern</button></div>
    <p class="small">Format: <code>fotoatlas.shared-cache</code>, Version 1 · Nur kompatible Datei-/Modell-/Preprocessing-/Dimensions-Hashes werden wiederverwendet.</p></div>`);
  el.insertAdjacentHTML("beforeend", `<details class="panel" id="cluster-settings"><summary>Cluster-Einstellungen und Diagnose</summary>
    ${sessionInfo.local ? `<label class="small"><input id="cluster-diagnostics" type="checkbox"> Erweiterte lokale Diagnose laden</label>` : ""}
    <div id="cluster-settings-content"></div></details>`);
  const clusterSettingsContent = $("#cluster-settings-content");
  let clusterSettingsRequest = 0;
  let clusterSettingsActive = true;
  window.addEventListener("hashchange", () => { clusterSettingsActive = false; clusterSettingsRequest++; }, { once: true });
  const loadClusterSettings = guard(async () => {
    const request = ++clusterSettingsRequest;
    const enabled = sessionInfo.local && $("#cluster-diagnostics")?.checked;
    const data = await api(`/clusters?limit=1${enabled ? "&diagnostics=true" : ""}`);
    if (!clusterSettingsActive || generation !== routeGeneration || request !== clusterSettingsRequest) return;
    const content = clusterSettingsContent;
    if (!content?.isConnected || !el.contains(content)) return;
    if (!data.semantic) { content.innerHTML = `<p>${esc(data.reason)}</p>`; return; }
    const diagnostics = data.diagnostics;
    const distribution = (label, values) => {
      const q = values.quantiles, h = values.histogram;
      const summary = Object.keys(q).length ? `p10 ${q.p10.toFixed(2)} · p50 ${q.p50.toFixed(2)} · p90 ${q.p90.toFixed(2)}` : "keine Kandidaten";
      const histogram = h.counts.map((count, i) => `${h.edges[i].toFixed(1)}–${h.edges[i + 1].toFixed(1)}: ${count}`).join(" · ");
      return `<p><b>${label}:</b> ${summary}<br><span class="muted">Histogramm: ${histogram || "keine Kandidaten"}</span></p>`;
    };
    const reasons = diagnostics?.rejections;
    const labelReasonNames = {
      dominant_motif:"Eindeutiges Motiv", compatible_motifs:"Zusammenpassende Motive",
      dominant_family:"Eindeutiges Oberthema", tentative_family:"Mögliches Oberthema",
      tentative_motif_pair:"Zwei mögliche Motive", contradictory_motifs:"Verschiedene Motive",
      insufficient_valid_images:"Zu wenige geeignete Bilder", invalid_or_missing_vectors:"Fehlende oder ungültige Bilddarstellungen",
      weak_similarity:"Zu geringe Modellähnlichkeit", ambiguous_similarity:"Motive kaum unterscheidbar",
      dispersed_evidence:"Hinweise auf zu viele verschiedene Motive",
      text_model_unavailable:"Lokales Textmodell nicht verfügbar", unknown:"Grund unbekannt"
    };
    const labelReasons = Object.entries(diagnostics?.label_reasons || {}).map(([key, count]) =>
      `<li>${esc(labelReasonNames[key] || "Anderer Grund")}: ${Number(count)}</li>`).join("");
    let explanation = "";
    if (diagnostics?.initial_outlier_count && data.assignment_mode === "dbscan")
      explanation = "Nur DBSCAN ist aktiv; die zweite Zuordnungsstufe ist ausgeschaltet.";
    else if (diagnostics?.initial_outlier_count && !diagnostics.assigned_count) {
      if (reasons.no_candidates === diagnostics.initial_outlier_count) explanation = "Es gab keine Kerncluster als Zuordnungsziel.";
      else if (reasons.threshold) explanation = "Alle geprüften Kandidaten lagen unter dem erforderlichen Ähnlichkeitsgrenzwert.";
      else if (reasons.margin) explanation = "Die besten Kandidaten waren nicht eindeutig genug (zu kleiner Abstand).";
    }
    content.innerHTML = `<p class="muted small">Änderungen berechnen die Cluster neu.</p>
      <div class="cluster-threshold"><label>Ausreißer-Zuordnung
        <select id="cluster-assignment-mode">
          <option value="adaptive" ${data.assignment_mode === "adaptive" ? "selected" : ""}>Adaptiv (empfohlen)</option>
          <option value="manual" ${data.assignment_mode === "manual" ? "selected" : ""}>Manueller Grenzwert</option>
          <option value="dbscan" ${data.assignment_mode === "dbscan" ? "selected" : ""}>Nur DBSCAN</option>
        </select></label>
        <div id="cluster-manual-threshold" ${data.assignment_mode === "manual" ? "" : "hidden"}>
          <span class="small muted">großzügiger</span>
          <input id="cluster-threshold" type="range" min="0.50" max="0.98" step="0.01" value="${Number(data.manual_assignment_threshold ?? .92).toFixed(2)}">
          <span class="small muted">strenger</span> <output id="cluster-threshold-value">${Number(data.manual_assignment_threshold ?? .92).toFixed(2)}</output>
          <button class="secondary" id="cluster-threshold-reset">Manuellen Standardwert (0,92)</button>
        </div><button id="cluster-assignment-save" class="secondary">Zuordnung anwenden</button></div>
      ${canManageFaces() ? `<div class="clustering-weights"><label for="cluster-person-weight">Themen ↔ bestätigte Personen
        <input id="cluster-person-weight" type="range" min="0" max="1" step="0.05" value="${Number(data.person_weight || 0)}">
        <output id="cluster-weight-value"></output></label><button class="secondary" id="cluster-weight-save">Gewichtung anwenden</button>
        <span class="small muted">Personenanteil nur nach Opt-in und Indexierung; nur bestätigte Zuordnungen. Fehlende Gesichter sind keine negative Evidenz.</span>
        <a href="#images">Personenfilter über alle Cluster in „Bilder“</a></div>` : ""}
      ${diagnostics ? `<div class="small"><h3>Lokale Diagnose</h3>
        <p>${diagnostics.cluster_count} Cluster · ${diagnostics.core_count} Kernbilder · ${diagnostics.assigned_count} zugeordnet · ${diagnostics.outlier_count} Ausreißer</p>
        <p>Ablehnungen: Grenzwert ${reasons.threshold}, Mehrdeutigkeit ${reasons.margin}, keine Kandidaten ${reasons.no_candidates}</p>
        ${distribution("Top-1-Ähnlichkeit", diagnostics.top1)}${distribution("Top-2-Ähnlichkeit", diagnostics.top2)}${distribution("Top-1/Top-2-Margin", diagnostics.margins)}
        ${explanation ? `<p>${explanation}</p>` : ""}
        ${labelReasons ? `<h3>Warum Gruppen Namen erhalten (oder nicht)</h3><ul>${labelReasons}</ul>` : ""}
        <p class="muted">Aggregierte lokale Statistik; keine Pfade, Bilder oder Rohvektoren.</p></div>` : ""}`;
    const mode = $("#cluster-assignment-mode"), threshold = $("#cluster-threshold");
    mode.onchange = () => { $("#cluster-manual-threshold").hidden = mode.value !== "manual"; };
    threshold.oninput = () => { $("#cluster-threshold-value").textContent = Number(threshold.value).toFixed(2); };
    $("#cluster-threshold-reset").onclick = () => {
      mode.value = "manual"; mode.onchange(); threshold.value = ".92"; threshold.oninput();
    };
    $("#cluster-assignment-save").onclick = guard(async () => {
      const body = mode.value === "dbscan" ? { assignment_mode: mode.value }
        : { assignment_mode: mode.value, assignment_threshold: Number(threshold.value) };
      await api("/clusters/recalculate", { method: "POST", body });
      toast("Cluster-Zuordnung aktualisiert."); await loadClusterSettings();
    });
    const weight = $("#cluster-person-weight");
    if (weight) {
      weight.oninput = () => {
        const pct = Math.round(Number(weight.value) * 100);
        $("#cluster-weight-value").textContent = `${100 - pct}% Themen · ${pct}% Personen`;
      };
      weight.oninput();
      $("#cluster-weight-save").onclick = guard(async () => {
        await api("/clusters/recalculate", { method: "POST", body: { person_weight: Number(weight.value) } });
        toast("Themen-/Personengewichtung aktualisiert."); await loadClusterSettings();
      });
    }
  });
  $("#cluster-settings").ontoggle = () => {
    if ($("#cluster-settings").open) loadClusterSettings();
    else clusterSettingsRequest++;
  };
  if (sessionInfo.local) $("#cluster-diagnostics").onchange = loadClusterSettings;
  $("#shared-cache-save").onclick = guard(async () => {
    await api("/settings", { method:"PUT", body:{
      shared_cache_path: $("#shared-cache-path").value.trim(),
      shared_cache_writer: $("#shared-cache-writer").checked
    }});
    toast("Gemeinsamer NAS-Cache gespeichert.");
  });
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
  if (canManageFaces()) {
    const faces = await faceContext();
    if (generation !== routeGeneration) return;
    el.insertAdjacentHTML("beforeend", `<section class="panel face-settings"><h2>Lokale Gesichtserkennung (Opt-in)</h2>${faceNotice}
      ${faces.error ? `<p class="err">Gesichtsfunktion nicht verfügbar: ${esc(faces.error)}</p>` : ""}
      <form id="face-settings-form">
        <label><input id="face-enabled" type="checkbox" ${faces.enabled ? "checked" : ""}>
          Gesichtserkennung ausdrücklich aktivieren</label>
        ${faceModelControlsHtml(faces)}
        <div class="row"><button ${faces.available ? "" : "disabled"}>Gesichtseinstellungen speichern</button>
          <a href="#persons">Personen und Vorschläge verwalten</a>
          <button type="button" class="danger" id="face-index-delete" ${faces.available ? "" : "disabled"}>Gesamten Gesichtsindex löschen</button></div>
      </form><p class="small muted">Index-Löschen entfernt Gesichter, Zuordnungen und Personen und schaltet die
        Funktion aus. Originalbilder und der Themenindex bleiben erhalten; Backups werden dadurch nicht gelöscht.</p></section>`);
    $("#face-settings-form").onsubmit = guard(async e => {
      e.preventDefault();
      const body = { enabled: $("#face-enabled").checked, yunet_path: faces.yunet_path || null,
        sface_path: faces.sface_path || null };
      if (body.enabled && (!body.yunet_path || !body.sface_path)) return toast("Bitte beide lokalen Modelle herunterladen oder unter „Erweitert“ manuell importieren.", true);
      await api("/faces/settings", { method: "PUT", body });
      toast(body.enabled ? "Lokal aktiviert. Jetzt synchronisieren, um Gesichter zu indexieren." : "Gesichtserkennung ausgeschaltet.");
      await route();
    });
    $("#face-yunet-import").onclick = async () => { await pickFaceModel("yunet"); await route(); };
    $("#face-sface-import").onclick = async () => { await pickFaceModel("sface"); await route(); };
    let currentFaceDownload = { state: "loading" };
    let currentFaceDownloadId = null;
    let faceDownloadRequestPending = false;
    let faceCancelRequestPending = false;
    let completionRefreshId = null;
    const applyFaceDownloadControls = (job, refreshing = false) => {
      const busy = faceDownloadIsActive(job) || refreshing || faceDownloadRequestPending;
      applyFaceModelStatus(faces, el, busy);
    };
    const renderFaceDownload = async job => {
      const status = $("#face-download-status", el);
      if (!status) return;
      if (currentFaceDownloadId && job.id && currentFaceDownloadId !== job.id) return;
      if (!currentFaceDownloadId && job.id) currentFaceDownloadId = job.id;
      currentFaceDownload = job;
      const active = faceDownloadIsActive(job);
      const processing = ["running", "cancelling"].includes(job.state);
      const refreshing = job.state === "completed";
      const received = Math.max(0, Number(job.received) || 0);
      const total = Math.max(0, Number(job.total) || 0);
      const percent = total ? Math.min(100, Math.round(received * 100 / total)) : 0;
      status.innerHTML = job.state === "idle" ? "" : `<div class="face-download-job">
        <p>${esc(job.message || "Downloadstatus unbekannt.")}</p>
        ${processing ? `<div class="progress" role="progressbar" aria-label="Modell-Download"
          aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}">
          <div style="width:${percent}%"></div></div>
          <p class="small muted">${job.phase === "verifying" ? "Prüfe Modell …" :
            job.phase === "committing" ? "Speichere geprüftes Modell …" :
              `${fmtBytes(received)} von ${fmtBytes(total)}`}</p>
          ${["downloading", "verifying"].includes(job.phase) ? `<button type="button" class="secondary"
            id="face-download-cancel" ${job.state === "cancelling" ? "disabled" : ""}>
            Abbrechen</button>` : ""}` : ""}
        ${job.state === "cleaning" ? `<p class="small muted">Das geprüfte Modell wird lokal abgeschlossen …</p>` : ""}
        ${["failed", "cancelled"].includes(job.state) ?
          `<button type="button" class="secondary" id="face-download-retry">Erneut versuchen</button>` : ""}
        </div>`;
      applyFaceDownloadControls(job, refreshing);
      if (job.state === "completed") {
        if (completionRefreshId === job.id) return;
        completionRefreshId = job.id || "completed";
        const generation = faceDownloadGeneration;
        try {
          const [latest, latestJob] = await Promise.all([
            api("/faces/settings"), api("/faces/models/download/status"),
          ]);
          if (generation !== faceDownloadGeneration || !el.isConnected ||
              (currentFaceDownloadId && job.id && currentFaceDownloadId !== job.id)) return;
          Object.assign(faces, latest);
          if (latestJob.id && latestJob.id !== job.id) {
            currentFaceDownloadId = latestJob.id;
            currentFaceDownload = latestJob;
            applyFaceDownloadControls(latestJob);
            if (faceDownloadIsActive(latestJob)) watchFaceDownload();
            return;
          }
          applyFaceDownloadControls(job);
        } catch (e) {
          if (generation === faceDownloadGeneration && el.isConnected) toast(e.message, true);
          applyFaceDownloadControls(job, true);
        }
      }
      const cancelButton = $("#face-download-cancel", el);
      if (cancelButton) cancelButton.onclick = guard(async () => {
        if (faceCancelRequestPending || !["running", "cancelling"].includes(currentFaceDownload.state)) return;
        faceCancelRequestPending = true;
        cancelButton.disabled = true;
        const generation = faceDownloadGeneration;
        try {
          const update = await api("/faces/models/download/cancel", {
            method: "POST", body: { job_id: currentFaceDownloadId },
          });
          if (generation !== faceDownloadGeneration || !el.isConnected) return;
          if (currentFaceDownloadId && update.id && update.id !== currentFaceDownloadId) return;
          await renderFaceDownload(update);
          if (faceDownloadIsActive(update)) watchFaceDownload();
        } finally { faceCancelRequestPending = false; }
      });
      const retryButton = $("#face-download-retry", el);
      if (retryButton) retryButton.onclick = () => startFaceDownload(job.kind);
    };
    const pollFaceDownload = async () => {
      const generation = faceDownloadGeneration;
      if (!el.isConnected) return;
      try {
        const job = await api("/faces/models/download/status");
        if (generation !== faceDownloadGeneration || !el.isConnected) return;
        if (currentFaceDownloadId && job.id && currentFaceDownloadId !== job.id) {
          if (faceDownloadIsActive(currentFaceDownload)) return;
          currentFaceDownloadId = job.id;
          completionRefreshId = null;
        }
        await renderFaceDownload(job);
        if (generation !== faceDownloadGeneration || !el.isConnected) return;
        if (faceDownloadIsActive(job)) {
          faceDownloadPoller = setTimeout(pollFaceDownload, 500);
        } else faceDownloadPoller = null;
      } catch (e) {
        if (generation !== faceDownloadGeneration || !el.isConnected) return;
        faceDownloadPoller = null;
        toast(e.message, true);
      }
    };
    const watchFaceDownload = () => {
      stopFaceDownloadPolling();
      faceDownloadPoller = setTimeout(pollFaceDownload, 250);
    };
    const startFaceDownload = async kind => {
      if (faceDownloadRequestPending || faceDownloadIsActive(currentFaceDownload) || faces[`${kind}_available`]) return;
      const generation = faceDownloadGeneration;
      faceDownloadRequestPending = true;
      applyFaceDownloadControls(currentFaceDownload);
      const model = faces.download_models?.[kind];
      const label = kind === "yunet" ? "YuNet" : "SFace";
      if (!model) {
        faceDownloadRequestPending = false;
        applyFaceDownloadControls(currentFaceDownload);
        return toast("Modellinformationen nicht verfügbar.", true);
      }
      const allowed = confirm(`Optionales ${label}-Modell von OpenCV Zoo herunterladen?\n
Version: ${model.version} · Lizenz: ${model.license} · Größe: ${fmtBytes(model.size)}\n
Dabei wird ausschließlich dieses Modell abgerufen. Es werden keine Fotos, Gesichter oder persönlichen
Daten übertragen. Der Anbieter sieht die Download-Anfrage. Gesichtserkennung wird nicht aktiviert.`);
      if (!allowed) {
        faceDownloadRequestPending = false;
        applyFaceDownloadControls(currentFaceDownload);
        return;
      }
      if (generation !== faceDownloadGeneration || !el.isConnected) {
        faceDownloadRequestPending = false;
        return;
      }
      try {
        const job = await api("/faces/models/download", {
          method: "POST", body: { kind, consent: true },
        });
        if (generation !== faceDownloadGeneration || !el.isConnected) return;
        currentFaceDownloadId = job.id || null;
        completionRefreshId = null;
        await renderFaceDownload(job);
        if (faceDownloadIsActive(job)) watchFaceDownload();
      } catch (e) {
        if (generation === faceDownloadGeneration && el.isConnected) toast(e.message, true);
      } finally {
        faceDownloadRequestPending = false;
        if (generation === faceDownloadGeneration && el.isConnected)
          applyFaceDownloadControls(currentFaceDownload);
      }
    };
    applyFaceDownloadControls(currentFaceDownload);
    $("#face-yunet-download").onclick = () => startFaceDownload("yunet");
    $("#face-sface-download").onclick = () => startFaceDownload("sface");
    pollFaceDownload();
    $("#face-index-delete").onclick = guard(async () => {
      if (!confirm("Gesamten Gesichtsindex mit allen Personen und Korrekturen unwiderruflich löschen?\nGesichtserkennung wird ausgeschaltet. Originalbilder bleiben erhalten.")) return;
      await api("/faces/index", { method: "DELETE" });
      imagePersonFilter.personIds = []; hideFaceInspector();
      toast("Gesichtsindex gelöscht und Gesichtserkennung ausgeschaltet."); await route();
    });
  }
};

// ---------- Router ----------
let state = null;
let sessionInfo = { local: true, admin: true, lan_enabled: false };
let routeGeneration = 0;
function primaryNavigationView(name) {
  // The standalone gallery remains available by deep link and for confirmed
  // person photos, despite no longer having a separate navigation tab.
  if (name === "images") return canManageFaces() && imagePersonFilter.personIds.length ? "persons" : "dashboard";
  return name;
}
function updatePrimaryNavigation(name) {
  const active = primaryNavigationView(name);
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.dataset.view === active));
}
async function route() {
  const generation = ++routeGeneration;
  stopFaceDownloadPolling();
  stopPolling(); views.images.cleanup?.();
  closeLightbox();
  const el = $("#view");
  if (!state?.configured) { $("#nav").hidden = true; return views.setup(el); }
  $("#nav").hidden = false;
  let name = (location.hash.slice(1) in views) ? location.hash.slice(1) : "dashboard";
  if (!sessionInfo.admin && ["sources", "settings"].includes(name)) {
    location.hash = "#clusters"; name = "clusters";
  }
  if (!canManageFaces() && name === "persons") { location.hash = "#dashboard"; name = "dashboard"; }
  document.querySelectorAll("[data-admin-only]").forEach(a => { a.hidden = !sessionInfo.admin; });
  document.querySelectorAll("[data-local-admin-only]").forEach(a => { a.hidden = !canManageFaces(); });
  $("#logout").hidden = !sessionInfo.lan_enabled || sessionInfo.local;
  updatePrimaryNavigation(name);
  $("#nav").classList.remove("expanded"); $("#nav-toggle").setAttribute("aria-expanded", "false");
  $("#nav-toggle").setAttribute("aria-label", "Navigation öffnen");
  el.onclick = null;
  try {
    await views[name](el);
    // The gallery may clear a stale person filter when face opt-in is off.
    if (generation === routeGeneration && name === "images") updatePrimaryNavigation(name);
  } catch (e) {
    if (generation === routeGeneration) el.innerHTML = `<div class="panel err">${esc(e.message)}</div>`;
  }
}
function showLogin() {
  const el = $("#view");
  $("#nav").hidden = true;
  el.innerHTML = `<form class="panel login" id="login-form"><h1>Fotoatlas anmelden</h1>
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
$("#nav-links").onclick = e => {
  if (!e.target.closest("a")) return;
  $("#nav").classList.remove("expanded");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
  $("#nav-toggle").setAttribute("aria-label", "Navigation öffnen");
};
document.addEventListener("keydown", e => {
  const nav = $("#nav");
  if (e.key !== "Escape" || !nav.classList.contains("expanded")) return;
  nav.classList.remove("expanded");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
  $("#nav-toggle").setAttribute("aria-label", "Navigation öffnen");
  $("#nav-toggle").focus();
});
$("#logout").onclick = guard(async () => { await api("/logout", { method: "POST", body: {} }); await boot(); });
boot();
