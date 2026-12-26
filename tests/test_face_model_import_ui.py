"""Synthetic, loopback-only browser smoke test; no real photos or weights."""
from __future__ import annotations

import http.server
import shutil
import subprocess
import threading
from pathlib import Path

import pytest


STATIC = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static"

CHILD = r"""<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="/style.css">
<div id="app"><main id="content"></main></div><div id="toast"></div>
<div id="lightbox"><button id="lb-close"></button><button id="lb-prev"></button><button id="lb-next"></button></div>
<button id="nav-toggle"></button><div id="nav-links"></div><button id="logout"></button>
<script>
let calls = [];
let confirmResult = true;
let confirmCalls = 0;
let downloadAttempts = 0;
let downloadStateSequence = [];
let nextJobId = 0;
let serverJob = {id:null,state:"idle",kind:null,received:0,total:0,phase:null,message:""};
let statusSequence = [];
let readyModels = {yunet:false,sface:false};
let settingsReads = 0;
let timerId = 0;
const timers = [];
window.setTimeout = (fn, delay) => {
  const timer = {id:++timerId,fn,delay,cancelled:false};
  timers.push(timer); return timer.id;
};
window.clearTimeout = id => { const timer = timers.find(t => t.id === id); if (timer) timer.cancelled = true; };
window.confirm = () => { confirmCalls++; return confirmResult; };
async function runTimer(delay) {
  const timer = timers.find(t => !t.cancelled && t.delay === delay);
  if (!timer) throw Error("Missing deterministic timer " + delay);
  timer.cancelled = true; timer.fn();
  for (let i=0;i<8;i++) await Promise.resolve();
}
async function waitFor(predicate, description) {
  for (let i=0;i<50;i++) {
    if (predicate()) return;
    await Promise.resolve();
  }
  throw Error("Timed out waiting for " + description);
}
window.fetch = async (path, opts = {}) => {
  const b = opts.body ? JSON.parse(opts.body) : null;
  calls.push({path, b});
  let data = {};
  if (path === "/api/sources" && !b) data = [{id:1,path:"/nas",source_type:"shared",source_id:"same-id",
      image_count:0,missing_count:0,error_count:0,reachable:true,last_sync_at:null}];
  if (path === "/api/sync/status") data = {running:false,state:"idle"};
  if (path.startsWith("/api/dialog/folder")) data = {path:"/chosen"};
  if (path === "/api/faces/models/import") data = {cancelled:true};
  if (path === "/api/faces/models/download/status") {
    data = statusSequence.length ? statusSequence.shift() : serverJob;
    serverJob = data;
  }
  if (path === "/api/faces/models/download" && b) {
    downloadAttempts++;
    const state = downloadStateSequence.shift() || (downloadAttempts === 1 ? "running" : "failed");
    serverJob = state === "running"
      ? {id:"job-" + (++nextJobId),state,kind:b.kind,received:32768,total:232589,phase:"downloading",message:"Download läuft"}
      : {id:"job-" + (++nextJobId),state,kind:b.kind,received:0,total:232589,message:"Download nicht möglich. Internetverbindung prüfen."};
    data = serverJob;
  }
  if (path === "/api/faces/models/download/cancel") {
    if (b?.job_id !== serverJob.id) return {ok:false,status:409,json:async()=>({error:{message:"Stale job"}})};
    serverJob = {id:b.job_id,state:"cancelling",kind:"yunet",received:32768,total:232589,message:"Abbruch läuft"};
    data = serverJob;
  }
  if (path === "/api/faces/settings") {
    settingsReads++;
    data = {enabled:!!window.faceBroken,yunet_available:readyModels.yunet,sface_available:readyModels.sface,
    download_models:{
      yunet:{version:"2023mar",license:"MIT",size:232589,attribution:"YuNet, Copyright 2020 Shiqi Yu",
        commit:"48b10fa505aeb51fbd127fc60a5c660040e823b7"},
      sface:{version:"2021dec",license:"Apache-2.0",size:38696353,attribution:"SFace, contributed by Yaoyao Zhong",
        commit:"48b10fa505aeb51fbd127fc60a5c660040e823b7"}}};
  }
  if (path === "/api/people" && window.faceBroken)
    return {ok:false,status:400,json:async()=>({error:{message:"Bitte Modelle erneut importieren."}})};
  if (path === "/api/lan") data = {password_configured:false};
  if (path === "/api/settings" && !b) data = {
    usage:{reachable:true,total_bytes:10,free_bytes:5,used_bytes:5,sizes:{}},
    model_status:{models:[],resolved:"test"}, storage_path:"/private", model:"auto",device:"auto",
    batch_size:4,workers:1,shared_cache_path:"/nas/cache",shared_cache_writer:false};
  return {ok:true,json:async()=>data};
};
</script><script src="/app.js"></script><script>
(async () => {
  const el = document.getElementById("content");
  await views.sources(el);
  const q = s => document.querySelector(s);
  if (!el.textContent.includes("same-id") || !q("#source-id-label").hidden) throw Error("source display");
  q("#source-kind").value = "shared"; q("#source-kind").onchange();
  if (q("#source-id-label").hidden) throw Error("source id hidden");
  await q("#pick").onclick();
  if (q("#p").value !== "/chosen" || calls.some(c => c.path === "/api/sources" && c.b)) throw Error("picker added source");
  q("#source-id").value = "bad[id";
  await q("#add").onclick();
  if (calls.some(c => c.path === "/api/sources" && c.b)) throw Error("invalid id sent");
  q("#source-id").value = "same-id";
  await q("#add").onclick();
  if (!calls.some(c => c.path === "/api/sources" && c.b?.source_id === "same-id")) throw Error("id not sent");
  q("#source-kind").value = "shared"; q("#source-kind").onchange();
  q("#source-id").value = ""; q("#p").value = "/new";
  await q("#add").onclick();
  if (!calls.some(c => c.path === "/api/sources" && c.b?.path === "/new" && c.b.source_id === null)) throw Error("generated id contract");
  const sourceOverflow = document.documentElement.scrollWidth > document.documentElement.clientWidth;
  await views.settings(el);
  await waitFor(() => !q("#face-yunet-download").disabled, "initial download status");
  if (!el.textContent.includes("keine Thumbnails") || !el.textContent.includes("Modell")) throw Error("settings text");
  if (!el.textContent.includes("Modelle herunterladen") || !el.textContent.includes("OpenCV Zoo commit") ||
      !el.textContent.includes("Apache-2.0")) throw Error("download provenance missing");
  if (calls.some(c => c.path === "/api/faces/models/download" && c.b)) throw Error("download without consent");
  confirmResult = false;
  await q("#face-yunet-download").onclick();
  if (calls.some(c => c.path === "/api/faces/models/download" && c.b)) throw Error("download consent declined");
  confirmResult = true;
  await q("#face-yunet-download").onclick();
  const download = calls.find(c => c.path === "/api/faces/models/download");
  if (!download || JSON.stringify(download.b) !== JSON.stringify({kind:"yunet",consent:true}) ||
      !q('[role="progressbar"]') || !q("#face-download-cancel")) throw Error("download progress contract");
  await q("#face-download-cancel").onclick();
  statusSequence = [
    {...serverJob,state:"cleaning",phase:"cleanup",message:"Cleanup"},
    {...serverJob,state:"cancelled",phase:null,message:"Download abgebrochen"},
  ];
  await runTimer(250);
  if (!el.textContent.includes("lokal abgeschlossen") || q("#face-download-cancel") ||
      q("#face-download-retry") || !q("#face-yunet-import").disabled)
    throw Error("cancel cleanup state did not keep controls locked");
  await runTimer(500);
  if (!calls.some(c => c.path === "/api/faces/models/download/cancel") ||
      !el.textContent.includes("Erneut versuchen") || q("#face-yunet-import").disabled)
    throw Error("download cancel/retry");
  const confirmsBeforeRetry = confirmCalls;
  confirmResult = false;
  await q("#face-download-retry").onclick();
  if (confirmCalls !== confirmsBeforeRetry + 1 || downloadAttempts !== 1)
    throw Error(`cancelled retry consent: confirms ${confirmCalls}/${confirmsBeforeRetry + 1}, downloads ${downloadAttempts}`);
  confirmResult = true;
  await q("#face-download-retry").onclick();
  if (calls.filter(c => c.path === "/api/faces/models/download" && c.b).length !== 2)
    throw Error("download retry missing");
  if (!el.textContent.includes("Internetverbindung prüfen") || !q("#face-download-retry"))
    throw Error("download failure guidance missing");
  const attemptsBeforeCleanup = downloadAttempts;
  const settingsBeforeCompletion = settingsReads;
  readyModels.yunet = true;
  downloadStateSequence.push("running");
  const firstTap = q("#face-yunet-download").onclick();
  const secondTap = q("#face-yunet-download").onclick();
  await Promise.all([firstTap,secondTap]);
  if (downloadAttempts !== attemptsBeforeCleanup + 1) throw Error("double tap started multiple jobs");
  if (!q("#face-yunet-download").disabled || !q("#face-sface-download").disabled ||
      !q("#face-yunet-import").disabled || !q("#face-sface-import").disabled)
    throw Error("controls not disabled while running");
  const completedJob = {...serverJob,state:"completed",phase:null,received:232589};
  statusSequence = [
    {...serverJob,state:"cleaning",phase:"cleanup",message:"Cleanup"},
    completedJob,
  ];
  await runTimer(250);
  if (!el.textContent.includes("lokal abgeschlossen") || !q("#face-yunet-download").disabled ||
      !q("#face-sface-download").disabled || !q("#face-yunet-import").disabled ||
      !q("#face-sface-import").disabled || q("#face-download-cancel"))
    throw Error("cleaning state did not keep controls locked");
  await runTimer(500);
  if (settingsReads <= settingsBeforeCompletion || !q("#face-yunet-download").disabled ||
      q("#face-sface-download").disabled || !el.textContent.includes("Lokales Modell vorhanden"))
    throw Error("completed status did not refresh model selection");
  const attemptsBeforeFailure = downloadAttempts;
  downloadStateSequence.push("running");
  await q("#face-sface-download").onclick();
  statusSequence = [
    {...serverJob,state:"cleaning",phase:"cleanup",message:"Cleanup"},
    {...serverJob,state:"failed",phase:null,message:"Download fehlgeschlagen"},
  ];
  await runTimer(250);
  if (!el.textContent.includes("lokal abgeschlossen") || q("#face-download-cancel") ||
      q("#face-download-retry") || !q("#face-sface-import").disabled)
    throw Error("failed cleanup state did not keep controls locked");
  await runTimer(500);
  if (q("#face-sface-import").disabled || !q("#face-download-retry"))
    throw Error("failed terminal state did not unlock and offer retry");
  const confirmsBeforeFailedRetry = confirmCalls;
  confirmResult = false;
  await q("#face-download-retry").onclick();
  if (confirmCalls !== confirmsBeforeFailedRetry + 1 || downloadAttempts !== attemptsBeforeFailure + 1)
    throw Error(`failed retry consent: confirms ${confirmCalls}/${confirmsBeforeFailedRetry + 1}, downloads ${downloadAttempts}/${attemptsBeforeFailure}`);
  confirmResult = true;
  const retryCount = calls.filter(c => c.path === "/api/faces/models/download" && c.b).length;
  await Promise.all([q("#face-download-retry").onclick(), q("#face-download-retry").onclick()]);
  if (calls.filter(c => c.path === "/api/faces/models/download" && c.b).length !== retryCount + 1)
    throw Error("double tap retry was not guarded");
  q("#shared-cache-path").value = " ";
  await q("#shared-cache-save").onclick();
  if (!calls.some(c => c.path === "/api/settings" && c.b?.shared_cache_path === "")) throw Error("cache clear");
  window.confirm = () => false;
  await pickFaceModel("yunet");
  if (calls.some(c => c.path === "/api/faces/models/import")) throw Error("cancelled confirmation imported");
  window.confirm = () => true;
  await pickFaceModel("yunet");
  if (!calls.some(c => c.path === "/api/faces/models/import" && c.b?.trusted === true &&
      !("path" in c.b) && !("expected_sha256" in c.b))) throw Error("import contract");
  window.faceBroken = true;
  await views.settings(el);
  await waitFor(() => !q("#face-yunet-import").disabled, "legacy recovery status");
  if (!el.textContent.includes("Bitte Modelle erneut importieren.") || q("#face-yunet-import").disabled ||
      q("#face-settings-form button:not([type])").disabled) throw Error("legacy recovery unavailable");
  const settingsOverflow = document.documentElement.scrollWidth > document.documentElement.clientWidth;
  parent.postMessage({width:innerWidth,sourceOverflow,settingsOverflow,
    scrollbarWidth:innerWidth-document.documentElement.clientWidth,
    overflow:document.documentElement.scrollWidth-document.documentElement.clientWidth,
    offenders:Array.from(el.querySelectorAll("*")).filter(x => x.getBoundingClientRect().right > document.documentElement.clientWidth).map(x => [x.id || x.tagName, Math.round(x.getBoundingClientRect().right)]).slice(0,20)}, "*");
})().catch(e => parent.postMessage({error:String(e)}, "*"));
</script>"""

PARENT = r"""<!doctype html><body><pre id="result">waiting</pre><script>
const results = [];
onmessage = e => {
  results.push(e.data);
  if (results.length === 3) document.querySelector("#result").textContent = JSON.stringify(results);
};
for (const width of [1280,390,320]) {
  const frame = document.createElement("iframe");
  frame.style.cssText = `width:${width}px;height:900px;border:0`;
  frame.src = "/child"; document.body.append(frame);
}
</script></body>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/child":
            content = CHILD
        elif self.path == "/app.js":
            content = (STATIC / "app.js").read_text().removesuffix("boot();\n")
        elif self.path == "/style.css":
            content = (STATIC / "style.css").read_text()
        else:
            content = PARENT
        self.send_response(200)
        self.send_header("Content-Type", "text/css" if self.path == "/style.css" else
                         "application/javascript" if self.path == "/app.js" else "text/html")
        self.end_headers()
        self.wfile.write(content.encode())

    def log_message(self, *_args):
        pass


@pytest.mark.skipif(not shutil.which("chromium"), reason="Chromium not installed")
def test_synthetic_settings_at_desktop_and_mobile_widths(tmp_path):
    import html
    import json
    import re

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run([
            "chromium", "--headless", "--no-sandbox", "--disable-gpu",
            "--disable-background-networking", "--no-proxy-server",
            f"--user-data-dir={tmp_path / 'profile'}", "--window-size=1400,1000",
            "--virtual-time-budget=8000", "--dump-dom",
            f"http://127.0.0.1:{server.server_port}/",
        ], capture_output=True, text=True, timeout=60, check=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    match = re.search(r'<pre id="result">(.*?)</pre>', result.stdout)
    assert match, result.stdout
    rows = json.loads(html.unescape(match.group(1)))
    assert all("error" not in row for row in rows), rows
    assert sorted(row["width"] for row in rows) == [320, 390, 1280], rows
    assert all(not row["sourceOverflow"] and not row["settingsOverflow"] for row in rows), rows
