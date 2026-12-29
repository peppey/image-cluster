"""Regression tests for the requested desktop UI copy changes."""

from pathlib import Path
import shutil
import subprocess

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
    classList:{add(){},remove(){},toggle(){}}, setAttribute(){},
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
        ("Fotos", "images"), ("Suche", "search"), ("Themenkarte", "clusters"),
        ("Einstellungen", "settings"),
    ]:
        assert f'href="#{route}" data-view="{route}"' in nav
        assert f">{label}</a>" in nav
    assert "data-view=\"search\"" in nav
    run_ui_script(r"""
const view = element("#view");
let previewRequests = 0, photoCount = 0;
fetch = async path => ({ok:true,json:async()=> {
  if (path === "/api/images?offset=0&limit=6&sort=date_desc") {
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
assert(view.innerHTML.includes("Themen entdecken"));
assert(view.innerHTML.includes("Dein Fotoatlas ist noch leer."));
assert(view.innerHTML.includes("Bilderordner hinzufügen"));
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
