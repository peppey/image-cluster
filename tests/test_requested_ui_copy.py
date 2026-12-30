"""Regression tests for the requested desktop UI copy changes."""

from pathlib import Path
import http.server
import html
import json
import re
import shutil
import subprocess
import threading

import pytest


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "src/visual_atlas/static/app.js"
INDEX_HTML = ROOT / "src/visual_atlas/static/index.html"


pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for UI checks")


def run_ui_script(assertions):
    script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const elements = new Map();
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    innerHTML:"", textContent:"", value:"", hidden:false, dataset:{},
    classList:{add(){},remove(){},toggle(){}}, setAttribute(){}, focus(){},
    insertAdjacentHTML(html){this.innerHTML += html;},
    querySelector:element, querySelectorAll:()=>[],
    getBoundingClientRect:()=>({top:5000}),
  });
  return elements.get(selector);
}
global.document = {querySelector:element,querySelectorAll:()=>[],addEventListener(){}};
global.window = {innerHeight:100,addEventListener(){}};
global.location = {hash:""};
global.localStorage = {getItem:()=>null,setItem(){}};
global.IntersectionObserver = class {constructor(){} observe(){} disconnect(){}};
const source = fs.readFileSync(process.argv[1],"utf8").replace(/\nboot\(\);\s*$/, "\n");
vm.runInThisContext(source);
(async () => {
""" + assertions + r"""
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        ["node", "-e", script, str(APP_JS)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_privacy_and_face_notice_copy_is_narrowly_updated():
    nav = INDEX_HTML.read_text(encoding="utf-8")
    assert '<div class="privacy">Alles läuft lokal.<br>Bilder verlassen diesen Rechner nie.</div>' in nav
    assert "🔒" not in nav
    run_ui_script(r"""
assert(faceNotice.includes("Gesichtserkennung ist freiwillig und standardmäßig aus"));
assert(faceNotice.includes("Gesichtsdaten sind sensibel und werden ausschließlich lokal verarbeitet"));
assert(faceNotice.includes("Vorschläge sind unsicher"));
assert(faceNotice.includes("Originalbilder bleiben unverändert"));
assert(!faceNotice.includes("Rohvektoren"));
""")


def test_dashboard_model_identity_counts_explanation_and_sync_statuses():
    run_ui_script(r"""
const view = element("#view");
const counts = {available:7,missing:1,error:2,sources:3};
const render = async (model, state="completed") => {
  fetch = async path => ({ok:true,json:async()=>({
    counts, model, last_run:{state,started_at:"2026-01-02T03:04:05",finished_at:"2026-01-02T03:04:06"},
    sync:{state:"idle",running:false},
  })});
  await views.dashboard(view);
  return view.innerHTML;
};
const openClip = {resolved:"open_clip:ViT-B-32:laion",pending:0,semantic:true,
  current:{backend:"open_clip",name:"ViT-B-32",embedding_count:7}};
let html = await render(openClip);
assert(html.includes("Embeddings*"));
assert(html.includes("7 Bilder · Modell: Open CLIP"));
assert(!html.includes("open_clip:ViT-B-32:laion"));
assert(html.includes("*Embeddings sind komprimierte numerische Darstellungen von Bildern und Texten, mit denen die KI Ähnlichkeiten erkennen kann."));
assert(html.includes("Abgeschlossen"));
assert(html.includes("7"));
html = await render({resolved:"builtin-color",pending:4,semantic:false,current:null});
assert(html.includes("Modell: Farb-Fallback"));
assert(html.includes("4 ausstehend"));
html = await render({resolved:"open_clip:demo:synthetic-fixture",pending:0,semantic:true,
  current:{backend:"open_clip",name:"Synthetische Demo-Fixture (kein ML)",embedding_count:7}});
assert(html.includes("Modell: Synthetische Demo-Fixture (kein ML)"));
for (const [state,label] of [["cancelled","Abgebrochen"],["failed","Fehlgeschlagen"],
  ["interrupted","Unterbrochen"],["running","Läuft"]]) {
  html = await render(openClip,state);
  assert(html.includes(label), `${state} should be translated to ${label}`);
}
""")


def test_date_hint_matches_local_fallback_and_remote_exif_sorting():
    run_ui_script(r"""
const requests = [];
fetch = async path => {
  requests.push(path);
  const data = path === "/api/years" ? {years:[],unknown:0}
    : path.startsWith("/api/images?") ? {total:0,items:[],status:"ok"} : {};
  return {ok:true,json:async()=>data};
};
sessionInfo = {local:true,admin:false};
await views.images(element("#view"));
assert(element("#view").innerHTML.includes(
  "Erstellungsdatum: Aufnahmedatum, sonst Dateiänderungsdatum."));
assert(element("#view").innerHTML.includes("Erstellungsdatum (aufsteigend)"));
assert(element("#view").innerHTML.includes("Erstellungsdatum (absteigend)"));
assert(element("#view").innerHTML.includes("Zuletzt hinzugefügt"));
assert(requests.some(path=>path.startsWith("/api/images?") && path.includes("sort=date_desc")));

sessionInfo = {local:false,admin:false};
await views.images(element("#view"));
assert(element("#view").innerHTML.includes(
  "Erstellungsdatum: Aufnahmedatum; unbekannte Daten nach Dateiname."));
assert(!element("#view").innerHTML.includes(
  "Erstellungsdatum: Aufnahmedatum, sonst Dateiänderungsdatum."));
assert(element("#view").innerHTML.includes("Der Jahresfilter nutzt EXIF."));
""")


def test_primary_navigation_and_first_run_use_friendly_photo_language():
    nav = INDEX_HTML.read_text(encoding="utf-8")
    for label, route in [
        ("Start", "dashboard"), ("Suche", "search"), ("Fotos nach Themen", "clusters"),
        ("Einstellungen", "settings"),
    ]:
        assert f'href="#{route}" data-view="{route}"' in nav
        assert f">{label}</a>" in nav
    assert "data-view=\"search\"" in nav
    assert 'data-view="images"' not in nav
    assert '>Fotos</a>' not in nav
    run_ui_script(r"""
const view = element("#view");
let previewRequests = 0, photoCount = 0;
fetch = async path => ({ok:true,json:async()=> {
  if (path === "/api/images?offset=0&limit=6&sort=added_desc") {
    previewRequests++;
    return {items:photoCount ? [{id:1,filename:"foto.png"}] : []};
  }
  if (path === "/api/dashboard") return {
    counts:{available:photoCount,missing:0,error:0,sources:photoCount},
    model:{pending:0,semantic:false,resolved:"builtin-color",current:null},
    last_run:null,sync:{state:"idle",running:false},
  };
  if (path === "/api/years") return {years:[],unknown:0};
  if (path === "/api/images?offset=0&limit=120&sort=date_desc") return {total:0,items:[],status:"ok"};
  return {};
}});
await views.dashboard(view);
assert(view.innerHTML.includes("Deine Fotos, ganz einfach zu finden."));
assert(view.innerHTML.includes("Ein Foto suchen"));
assert(view.innerHTML.includes('href="#images"'));
assert(view.innerHTML.includes("Fotos nach Themen"));
assert(view.innerHTML.includes("Dein Fotoatlas ist noch leer."));
assert(view.innerHTML.includes("Fotos hinzufügen"));
assert(view.innerHTML.includes('<details class="technical-details">'));
assert(view.innerHTML.includes("Embeddings*"));
assert(!view.innerHTML.includes('<details class="technical-details" open'));
photoCount = 1;
await views.dashboard(view);
assert.equal(previewRequests, 2);
assert(view.innerHTML.includes("Zuletzt hinzugefügt"));
assert(view.innerHTML.includes("foto.png"));

sessionInfo = {local:false,admin:false};
await views.search(view);
assert(view.innerHTML.includes("Suche in deinen Fotos"));
assert(view.innerHTML.includes("Wonach suchst du?"));
assert(view.innerHTML.includes("Ähnliche Motive"));
assert(view.innerHTML.includes("Zum Beispiel: Strand, Geburtstag"));
""")


def test_gallery_deep_link_and_confirmed_person_navigation_remain_available():
    run_ui_script(r"""
const links = ["dashboard","search","persons","clusters"].map(view=>({dataset:{view},active:false,
  classList:{toggle(name,on){if(name==="active") links.find(a=>a.dataset.view===view).active=on}}}));
document.querySelectorAll = selector => selector==="#nav a" ? links : [];
const requests=[];
const galleryResults=element("#gallery-suggestion-items");
galleryResults.style={}; galleryResults.getBoundingClientRect=()=>({top:0,bottom:0,height:0});
element("#gallery-person-suggestions").isConnected=true;
fetch=async path=>{
  requests.push(path);
  const data = path==="/api/years"?{years:[],unknown:0}:path==="/api/faces/settings"?{enabled:true}:
    path==="/api/people"?{people:[{id:"p1",name:"Synthetic"}]}:
    path.startsWith("/api/people/p1/suggestions?")?{items:[],references:1,examined:0,next_after:null}:
    path.startsWith("/api/search?")||path.startsWith("/api/images?")?{total:0,items:[],status:"ok",next_offset:null}:{};
  return {ok:true,json:async()=>data};
};
sessionInfo={local:true,admin:true}; state={configured:true};
imagePersonFilter.personIds=["p1"]; location.hash="#images";
await route();
assert(location.hash==="#images" && element("#view").innerHTML.includes("Deine Fotos"));
assert.equal(links.find(a=>a.active)?.dataset.view,"persons");
assert(requests.some(p=>p.startsWith("/api/search?")&&p.includes("person_id=p1")));
assert(!requests.some(p=>p.startsWith("/api/faces/possible-search")));
assert(requests.some(p=>p.startsWith("/api/people/p1/suggestions?")));
imagePersonFilter.personIds=[];
await route();
assert.equal(links.find(a=>a.active)?.dataset.view,"dashboard");
assert(requests.some(p=>p.startsWith("/api/images?")));
location.hash="#search"; await route();
assert.equal(links.find(a=>a.active)?.dataset.view,"search");
assert(element("#view").innerHTML.includes("Suche in deinen Fotos"));
""")


def test_dashboard_preview_and_add_photos_behave_with_synthetic_data():
    run_ui_script(r"""
const view = element("#view"), requests = [];
const photos = [
  {id:41,filename:"neu.png",width:20,height:30,format:"PNG"},
  {id:42,filename:"älter.png",width:40,height:50,format:"PNG"},
];
let items = [], sourceCount = 0;
fetch = async (path, opts={}) => {
  requests.push({path, method:opts.method});
  if (path === "/api/images?offset=0&limit=6&sort=added_desc")
    return {ok:true,json:async()=>({items})};
  if (path === "/api/dashboard") return {ok:true,json:async()=>({
    counts:{available:items.length,missing:0,error:0,sources:sourceCount},
    model:{resolved:"builtin-color",pending:0,semantic:false,current:null},
    last_run:null,sync:{state:"idle",running:false},
  })};
  throw Error("Unexpected request: " + path);
};
sessionInfo = {local:true,admin:true};
await views.dashboard(view);
assert(view.innerHTML.includes('href="#sources"'));
assert(view.innerHTML.includes("Fotos hinzufügen"));
assert(!requests.some(r => r.method === "POST"));
items = photos; sourceCount = 1;
await views.dashboard(view);
assert.equal(requests.filter(r=>r.path.includes("sort=added_desc")).length, 2);
assert(view.innerHTML.includes("Fotos hinzufügen"));
assert(view.innerHTML.includes("Entdecke deine Fotos, automatisch nach ähnlichen Motiven gruppiert."));
const trigger = {dataset:{preview:"1"},isConnected:true,focus(){this.focused=true;}};
view.onclick({target:{closest: selector => selector === "[data-preview]" ? trigger : null}});
assert.equal(element("#lightbox").hidden, false);
assert.equal(element("#lb-img").src, "/api/images/42/preview");
assert(element("#lb-info").innerHTML.includes("älter.png"));
closeLightbox();
assert.equal(trigger.focused, true);
assert(!requests.some(r => r.method === "POST"));
sessionInfo = {local:false,admin:false};
await views.dashboard(view);
assert(!view.innerHTML.includes("Fotos hinzufügen"));
""")


DASHBOARD_BROWSER = r"""<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="/style.css">
<div id="app"><nav id="nav" hidden><div id="nav-links"></div></nav><main id="view"></main></div>
<button id="nav-toggle"></button><button id="logout"></button><div id="toast"></div>
<div id="lightbox" hidden><button id="lb-close"></button><button id="lb-prev"></button>
<img id="lb-img"><button id="lb-next"></button><div id="lb-info"></div><section id="lb-faces" hidden></section></div>
<script>
let calls = [], photos = [], sourceCount = 0;
const fixture = [
  {id:41,filename:"neu.png",width:20,height:30,format:"PNG"},
  {id:42,filename:"älter.png",width:40,height:50,format:"PNG"},
];
window.fetch = async (path, opts={}) => {
  calls.push({path,method:opts.method || "GET"});
  let data;
  if (path === "/api/dashboard") data = {
    counts:{available:photos.length,missing:0,error:0,sources:sourceCount},
    model:{resolved:"builtin-color",pending:0,semantic:false,current:null},
    last_run:null,sync:{state:"idle",running:false},
  };
  else if (path === "/api/images?offset=0&limit=6&sort=added_desc") data = {items:photos};
  else if (path === "/api/sources") data = [];
  else if (path === "/api/sync/status") data = {state:"idle",running:false};
  else throw Error("Unexpected request: " + path);
  return {ok:true,json:async()=>data};
};
</script><script src="/app.js"></script><script>
(async () => {
  const q = s => document.querySelector(s), root = q("#view");
  const check = (condition, message) => { if (!condition) throw Error(message); };
  state = {configured:true}; sessionInfo = {local:true,admin:true,lan_enabled:false};
  await views.dashboard(root);
  check(q(".empty-gallery") && q(".add-photos"), "empty dashboard action");
  photos = fixture; sourceCount = 1;
  await views.dashboard(root);
  check(q(".add-photos") && q(".photo-preview-grid").children.length === 2, "filled dashboard");
  check(q(".topic-preview") && root.textContent.includes("Entdecke deine Fotos, automatisch nach ähnlichen Motiven gruppiert."), "topic preview");
  const selected = root.querySelectorAll(".photo-preview")[1];
  selected.focus(); selected.click();
  check(!q("#lightbox").hidden && q("#lb-img").getAttribute("src") === "/api/images/42/preview", "selected preview");
  q("#lb-close").click();
  check(q("#lightbox").hidden && document.activeElement === selected, "focus restoration");
  const overflow = document.documentElement.scrollWidth > document.documentElement.clientWidth;
  q(".add-photos").click();
  for (let i=0; i<100 && !q("#source-kind"); i++) await new Promise(resolve => setTimeout(resolve,10));
  check(location.hash === "#sources" && q("#source-kind") && q("#pick"), "existing source selection");
  check(!calls.some(call => call.method !== "GET"), "unexpected write or folder dialog");
  check(calls.filter(call => call.path.includes("sort=added_desc")).length === 2, "recent sort");
  sessionInfo = {local:false,admin:false,lan_enabled:true};
  await views.dashboard(root);
  check(!q(".add-photos"), "remote add action");
  parent.postMessage({width:innerWidth,overflow}, "*");
})().catch(error => parent.postMessage({width:innerWidth,error:String(error)}, "*"));
</script>"""

DASHBOARD_PARENT = r"""<!doctype html><pre id="result">waiting</pre><script>
const results = [];
onmessage = event => {
  results.push(event.data);
  if (results.length === 3) document.querySelector("#result").textContent = JSON.stringify(results);
};
for (const width of [1280,390,320]) {
  const frame = document.createElement("iframe");
  frame.style.cssText = `width:${width}px;height:900px;border:0`;
  frame.src = "/dashboard"; document.body.append(frame);
}
</script>"""


class DashboardFixtureHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/dashboard":
            content, content_type = DASHBOARD_BROWSER, "text/html"
        elif self.path == "/app.js":
            content, content_type = APP_JS.read_text(encoding="utf-8").removesuffix("boot();\n"), "application/javascript"
        elif self.path == "/style.css":
            content, content_type = (APP_JS.parent / "style.css").read_text(encoding="utf-8"), "text/css"
        elif self.path.startswith("/api/images/"):
            content, content_type = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40" fill="#789"/></svg>', "image/svg+xml"
        else:
            content, content_type = DASHBOARD_PARENT, "text/html"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(content.encode())

    def log_message(self, *_args):
        pass


@pytest.mark.skipif(not shutil.which("chromium"), reason="Chromium not installed")
def test_synthetic_dashboard_actions_in_browser(tmp_path):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DashboardFixtureHandler)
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
    assert all(not row["overflow"] for row in rows), rows


def test_main_search_direct_name_and_ambiguity_keep_possible_results_separate():
    run_ui_script(r"""
const view = element("#view"), requests = [];
sessionInfo = {local:true,admin:true};
imagePersonFilter.personIds = ["old-gallery-filter"];
const people = element("#search-people");
const possible = element("#possible-results");
possible.isConnected = true;
const possibleGrid = element("#possible-grid");
possibleGrid.insertAdjacentHTML = (position,html) => { possibleGrid.innerHTML += html; };
const found = {id:11,filename:"confirmed.jpg"};
const result = {total:1,items:[found],status:"ok",next_offset:null};
let ambiguous = false;
fetch = async path => {
  const url = new URL(path,"http://testserver"), p = url.searchParams;
  requests.push(url);
  if (url.pathname === "/api/years") return {ok:true,json:async()=>({years:[],unknown:0})};
  if (url.pathname === "/api/faces/settings") return {ok:true,json:async()=>({enabled:true})};
  if (url.pathname === "/api/people") return {ok:true,json:async()=>({people:[{id:"p1",name:"Anna"}]})};
  if (url.pathname === "/api/images") return {ok:true,json:async()=>({total:0,items:[]})};
  if (url.pathname === "/api/search") {
    if (p.get("auto_person") === "true" && p.get("q") === "Anna") {
      const data = ambiguous ? {person_query:"Anna",status:"ambiguous",items:[],total:0,next_offset:null,
        people:[{name:"Anna",candidates:[{id:"p1",name:"Anna"},{id:"p2",name:"Anna"}]}]} : {...result,person_query:"Anna"};
      return {ok:true,json:async()=>data};
    }
    return {ok:true,json:async()=>result};
  }
  if (url.pathname === "/api/faces/possible-search") return {ok:true,json:async()=>({status:"ok",
    items:[{id:12,filename:"candidate.jpg",face_match_tier:"strong",face_similarity:0.93},
      {id:13,filename:"possible.jpg",face_match_tier:"tentative",face_similarity:0.80}],examined:2,next_after:null})};
  throw Error(path);
};
const delay = () => new Promise(resolve=>setTimeout(resolve,330));
await views.search(view);
assert(!view.innerHTML.includes("Personen (optional)"));
assert(!view.innerHTML.includes("Personenfilter löschen"));
assert(!view.innerHTML.includes('id="image-person-mode"'));
assert(view.innerHTML.includes("Wald mit Person Anna"));
assert(!requests.some(r=>r.searchParams.has("person_id")));
element("#q").oninput({target:{value:"Anna"}}); await delay();
let search = requests.filter(r=>r.pathname==="/api/search").at(-1);
assert.equal(search.searchParams.get("q"),"Anna");
assert.equal(search.searchParams.get("auto_person"),"true");
let tentative = requests.filter(r=>r.pathname==="/api/faces/possible-search").at(-1);
assert.equal(tentative.searchParams.get("q"),"");
assert.equal(tentative.searchParams.get("person_name"),"Anna");
assert(!tentative.searchParams.has("auto_person"));
assert.equal(element("#confirmed-heading").hidden,false);
assert.equal(tentative.searchParams.get("ranked"),"true");
assert(possibleGrid.innerHTML.includes("Wahrscheinlicher Treffer"));
assert(possibleGrid.innerHTML.includes("Möglicher Treffer"));
assert(possibleGrid.innerHTML.indexOf("candidate.jpg")<possibleGrid.innerHTML.indexOf("possible.jpg"));
assert(!possibleGrid.innerHTML.includes("93%"));
assert(possibleGrid.innerHTML.includes("candidate.jpg"));
assert(!possibleGrid.innerHTML.includes("confirmed.jpg"));
element("#q").oninput({target:{value:"Wald mit Person Anna"}}); await delay();
search = requests.filter(r=>r.pathname==="/api/search").at(-1);
assert.equal(search.searchParams.get("q"),"Wald");
assert.equal(search.searchParams.get("person_name"),"Anna");
tentative = requests.filter(r=>r.pathname==="/api/faces/possible-search").at(-1);
assert.equal(tentative.searchParams.get("q"),"Wald");
assert.equal(tentative.searchParams.get("person_name"),"Anna");
ambiguous = true;
const before = requests.filter(r=>r.pathname==="/api/faces/possible-search").length;
element("#q").oninput({target:{value:"Anna"}}); await delay();
assert(people.innerHTML.includes("Bitte für jeden Namen eine Person auswählen"));
assert.equal(requests.filter(r=>r.pathname==="/api/faces/possible-search").length,before);
people.querySelectorAll = () => [{value:"p2",dataset:{personGroup:"0"}}];
element("#apply-people").onclick(); await delay();
search = requests.filter(r=>r.pathname==="/api/search").at(-1);
assert.equal(search.searchParams.get("q"),"");
assert.equal(search.searchParams.get("person_id"),"p2");
tentative = requests.filter(r=>r.pathname==="/api/faces/possible-search").at(-1);
assert.equal(tentative.searchParams.get("person_id"),"p2");
element("#search-mode").onchange({target:{value:"filename"}}); await delay();
search = requests.filter(r=>r.pathname==="/api/search").at(-1);
assert.equal(search.searchParams.get("q"),"Anna");
assert.equal(search.searchParams.get("mode"),"filename");
assert(!search.searchParams.has("person_id") && !search.searchParams.has("auto_person"));
assert(element("#confirmed-heading").hidden);
views.images.cleanup();
""")
