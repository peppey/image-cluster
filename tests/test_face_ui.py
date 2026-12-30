"""Synthetic UI checks; no images, face models or browser dependencies."""

from pathlib import Path
import shutil
import subprocess
import unittest


STATIC = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static"


@unittest.skipUnless(shutil.which("node"), "Node.js is needed for UI checks")
class FaceUITests(unittest.TestCase):
    def run_js(self, assertions):
        script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const elements = new Map();
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    hidden: true, innerHTML: "", textContent: "", value: "", dataset: {},
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute() {}, querySelector: element, querySelectorAll: () => [],
  });
  return elements.get(selector);
}
global.document = { querySelector: element, querySelectorAll: () => [],
  addEventListener() {} };
global.window = { addEventListener() {} };
global.location = { hash: "" };
global.fetch = async () => { throw Error("Unexpected HTTP request"); };
let source = fs.readFileSync(process.argv[1], "utf8");
source = source.replace(/\nboot\(\);\s*$/, "\n");
vm.runInThisContext(source);
"""
        result = subprocess.run(
            ["node", "-e", script + assertions, str(STATIC / "app.js")],
            capture_output=True, text=True, cwd=STATIC.parents[2], check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_model_controls_show_ready_status_and_advanced_import(self):
        self.run_js(r"""
const allReady = {yunet_available:true,sface_available:true,download_models:{
  yunet:{version:"v1",license:"MIT",size:100,attribution:"Fixture",commit:"xyz"},
  sface:{version:"v2",license:"Apache-2.0",size:200,attribution:"Fixture",commit:"abc"}}};
const html = faceModelControlsHtml(allReady);
const [standard,advanced] = html.split('<details class="technical-details" id="face-model-advanced"');
assert(standard.includes("Beide Modelle sind lokal vorhanden"));
assert(!standard.includes("ONNX-Datei auswählen"));
assert(standard.includes('id="face-yunet-download" hidden disabled'));
assert(standard.includes('id="face-sface-download" hidden disabled'));
assert(!advanced.startsWith(' open'));
assert(advanced.includes("ONNX-Datei auswählen"));
assert(advanced.includes("Prüfsumme muss unabhängig bezogen werden"));
assert(advanced.includes("Apache-2.0") && advanced.includes("OpenCV Zoo commit"));
const missing = {...allReady,sface_available:false};
const missingHtml = faceModelControlsHtml(missing);
assert(missingHtml.includes("fehlen noch lokale Modelle"));
assert(missingHtml.includes('id="face-yunet-download" hidden disabled'));
assert(!missingHtml.includes('id="face-sface-download" hidden disabled'));
assert(faceModelControlsHtml({...missing,error:"Model missing"}).includes('id="face-model-advanced" open'));
assert(!faceModelControlsHtml({...allReady,error:"Other error"}).includes('id="face-model-advanced" open'));
// Status transitions are pure local DOM updates, with no fetch/consent side effects.
applyFaceModelStatus(missing, document, true);
assert(element("#face-sface-download").disabled && !element("#face-sface-download").hidden);
assert(element("#face-yunet-import").disabled && element("#face-sface-import").disabled);
applyFaceModelStatus(missing, document, false);
assert(!element("#face-sface-download").disabled);
assert(element("#face-yunet-download").disabled && element("#face-yunet-download").hidden);
applyFaceModelStatus(allReady, document, false);
assert(element("#face-sface-download").disabled && element("#face-sface-download").hidden);
assert(!element("#face-yunet-import").disabled && !element("#face-sface-import").disabled);
assert(element("#face-model-summary").textContent.includes("Beide Modelle"));
assert(element("#face-sface-status").textContent === "Lokales Modell vorhanden");
""")

    def test_manual_model_import_requires_explicit_consent(self):
        self.run_js(r"""
(async()=>{
  let requests=[];
  fetch=async (path,opts)=>{requests.push([path,JSON.parse(opts.body)]);return {ok:true,json:async()=>({cancelled:true})}};
  global.confirm=()=>false;
  await pickFaceModel("yunet"); assert.equal(requests.length,0);
  global.confirm=()=>true;
  await pickFaceModel("yunet");
  assert.deepEqual(requests,[["/api/faces/models/import",{kind:"yunet",trusted:true}]]);
})().catch(e=>{console.error(e);process.exitCode=1});
""")

    def test_suggestion_scan_continues_empty_page_then_stops_and_cancels(self):
        self.run_js(r"""
(async () => {
  const requests = [], statuses = [];
  const pages = {
    "": {items:[],examined:50,next_after:"cursor1"},
    "cursor1": {items:[{face:{id:"1"}}],examined:50,next_after:"cursor2"},
    "cursor2": {items:[1,2,3,4],examined:50,next_after:"cursor3"},
  };
  await scanPersonSuggestionPages({cursor:"",active:()=>true,
    load:async cursor => { requests.push(cursor); return pages[cursor]; },
    onPage:(page,next,continuing) => statuses.push([page.items.length,next,continuing])});
  assert.deepEqual(requests,["","cursor1","cursor2"]);
  assert.deepEqual(statuses,[[0,"cursor1",true],[1,"cursor2",true],[4,"cursor3",false]]);
  // Continue the remaining page explicitly. Never show a stale response or fetch
  // another page after switching person, cancelling or leaving the view.
  let active = true, rendered = false;
  await scanPersonSuggestionPages({cursor:"cursor3",active:()=>active,
    load:async cursor => { assert.equal(cursor,"cursor3"); active=false; return {items:[1],next_after:"cursor4"}; },
    onPage:()=>rendered=true});
  assert.equal(rendered,false);
  let emptyCalls = 0;
  await scanPersonSuggestionPages({cursor:"",active:()=>true,
    load:async () => ({items:[],examined:0,next_after:null}),
    onPage:(page,next,continuing)=>{ emptyCalls++; assert.equal(continuing,false); }});
  assert.equal(emptyCalls,1);
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_person_stack_markup_and_review_are_distinct(self):
        self.run_js(r"""
const named = namedStackHtml({person_id:"p",name:"<script>",image_count:2,image_ids:[1,2]});
assert(named.includes("2 bestätigte Fotos")); assert(named.includes("&lt;script&gt;"));
assert(named.includes('data-person-action="images"'));
const item = {face:{id:"x",box:[0,0,10,10]},image:{id:5,width:20,height:20}};
const group = {kind:"tentative",faces:[item,item]};
const tentative = unnamedStackHtml(group,0);
assert(tentative.includes("Möglicherweise dieselbe Person"));
assert(tentative.includes("unsicherer Vorschlag"));
assert(!tentative.includes("bestätigte Fotos"));
const broader = {...group,tier:"broader"};
assert(unnamedStackHtml(broader,0).includes("besonders unsicherer Vorschlag"));
assert(unnamedStackReviewHtml(broader,0).includes("Erweiterter Prüfstapel"));
const broadSuggestion = personSuggestionPageHtml({references:1,items:[{...item,tier:"broader",reference_count:1}]});
assert(broadSuggestion.includes("Besonders unsicherer Zusatzvorschlag"));
assert(broadSuggestion.includes("einem bestätigten Beispielfoto"));
assert(broadSuggestion.includes('data-suggestion-broader="true"'));

const detail = unnamedStackReviewHtml(group,0);
assert(detail.includes("einzeln")); assert(detail.includes("kein Identitätsnachweis"));
assert(detail.includes("Namen bestätigen")); assert(detail.includes("Bild ansehen / Zuordnung prüfen"));
assert(detail.includes('data-name-face="0"'));
const noCrop = unnamedStackReviewHtml({faces:[{face:{id:"x",box:[0,0,10,10]},image:{id:5}}]},0);
assert(!noCrop.includes("Namen bestätigen") && noCrop.includes("Bild ansehen"));
assert(unnamedStackHtml({kind:"unknown",faces:[item]},1).includes("Unbekannt gelassen"));
const globalFixture = {kind:"tentative",ordinal:7,face_count:125,group_id:"opaque",faces:[item],reviewFaces:[item,item],reviewNext:30};
const globalCard = unnamedStackHtml(globalFixture,0);
assert(globalCard.includes("Unbenannt 7") && globalCard.includes("125 Gesichter"));
assert(unnamedStackReviewHtml(globalFixture,0).includes("Weitere Fotos im Stapel"));
assert(unnamedStackReviewHtml(globalFixture,0).includes('data-review-face="1"'));
""")

    def test_main_search_has_no_person_filter_but_gallery_retains_it(self):
        self.run_js(r"""
const people = [{id:"p",name:"A"}];
const filter = {personIds:["p"],personMode:"and"};
assert.equal(personFilterHtml(people,filter,"image",true),"");
const html = personFilterHtml(people,filter,"image",false);
assert(html.includes("Personen (Mehrfachauswahl)"));
assert(html.includes("über alle Cluster hinweg"));
assert(html.includes("Personenfilter löschen"));
assert(html.includes('value="p" selected'));
""")

    def test_person_names_and_ids_are_escaped(self):
        self.run_js(r"""
const malicious = {id: '"><img src=x onerror=alert(1)>', name: '<script>"&\'</script>'};
const html = personOptions([malicious]);
assert(!html.includes("<img"));
assert(!html.includes("<script>"));
assert(html.includes("&lt;script&gt;"));
assert(html.includes("&quot;"));
assert(html.includes("&#39;"));
const filter = personFilterHtml([malicious], {personIds: [], personMode: "or"}, "test");
assert(!filter.includes("<script>"));
assert(filter.includes('value="or" selected'));
assert(filter.includes("über alle Cluster"));
assert.equal(personFilterHtml([], {personIds: [], personMode: "and"}, "test"), "");
""")

    def test_person_management_is_local_admin_only(self):
        self.run_js(r"""
sessionInfo = {local: true, admin: true}; assert.equal(canManageFaces(), true);
sessionInfo = {local: false, admin: true}; assert.equal(canManageFaces(), false);
sessionInfo = {local: true, admin: false}; assert.equal(canManageFaces(), false);
assert(faceNotice.includes("standardmäßig aus"));
assert(faceNotice.includes("unsicher"));
assert(faceNotice.includes("Originalbilder bleiben unverändert"));
assert(!faceNotice.includes("Rohvektoren"));
""")

    def test_multiple_person_selection_and_clear(self):
        self.run_js(r"""
const selectionFilter = {personIds: [], personMode: "and"};
let reloads = 0;
element("#test-persons").selectedOptions = [{value: "2"}, {value: "3"}];
element("#test-persons").options = [{selected: true}, {selected: true}];
bindPersonFilter(document, selectionFilter, "test", () => reloads++);
element("#test-persons").onchange();
assert.deepEqual(selectionFilter.personIds, ["2", "3"]);
element("#test-person-mode").onchange({target: {value: "or"}});
assert.equal(selectionFilter.personMode, "or");
element("#test-person-clear").onclick();
assert.deepEqual(selectionFilter.personIds, []);
assert(element("#test-persons").options.every(o => !o.selected));
assert.equal(reloads, 3);
""")

    def test_filter_http_contract_and_unavailable_opt_in(self):
        self.run_js(r"""
(async () => {
  const params = new URLSearchParams({year: "2024"});
  appendPersonFilter(params, {personIds: ["p1", "p2"], personMode: "or"});
  assert.deepEqual(params.getAll("person_id"), ["p1", "p2"]);
  assert.equal(params.get("person_mode"), "or");
  let requests = [];
  fetch = async path => {
    requests.push(path);
    return {ok:true,json:async()=>({enabled:false,yunet_path:null,sface_path:null})};
  };
  sessionInfo = {local:true,admin:true};
  const disabled = await faceContext();
  assert.equal(disabled.enabled, false);
  assert.deepEqual(disabled.people, []);
  assert.deepEqual(requests, ["/api/faces/settings"]);
  sessionInfo = {local:false,admin:true};
  await faceContext();
  assert.equal(requests.length, 1);
  sessionInfo = {local:true,admin:true};
  fetch = async () => ({ok:false,status:404,json:async()=>({error:{message:"API fehlt"}})});
  const missing = await faceContext();
  assert.equal(missing.available, false);
  assert.equal(missing.error, "API fehlt");
  assert.equal(missing.enabled, false);
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_sensitive_metadata_requests_never_use_browser_cache(self):
        self.run_js(r"""
(async () => {
  const requests = [];
  fetch = async (path, opts) => {
    requests.push({path, opts});
    return {ok:true,json:async()=>({})};
  };
  for (const path of ["/faces/settings", "/faces/images?offset=0",
      "/faces/f1/suggestion", "/people", "/people?p=1",
      "/people/p1/faces", "/images/7/faces", "/images/7/faces?offset=0"]) {
    await api(path);
    assert.equal(requests.at(-1).opts.cache, "no-store", path);
  }
  await api("/faces/f1/assignment", {method:"PUT", body:{person_id:"p1"}});
  assert.equal(requests.at(-1).opts.cache, "no-store");
  assert.equal(requests.at(-1).opts.method, "PUT");
  assert.deepEqual(JSON.parse(requests.at(-1).opts.body), {person_id:"p1"});
  for (const path of ["/dashboard", "/images/7/thumbnail", "/images?offset=0",
      "/peopleish", "/faces-extra"]) {
    await api(path);
    assert.equal(requests.at(-1).opts.cache, undefined, path);
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
""")

    def test_inspector_confirmation_and_unknown_contract(self):
        self.run_js(r"""
(async () => {
  sessionInfo = {local:true,admin:true};
  const requests = [];
  const responses = {
    "/api/faces/settings": {enabled:true},
    "/api/people": {people:[{id:"p1",name:'<img src=x onerror="bad">'}]},
    "/api/images/7/faces": {faces:[{id:"face/7",image_id:7,box:[0,0,20,20],
      state:"unreviewed",person_id:null,quality:.8,uncertainty:.2,vector:"PRIVATE_SENTINEL"}]},
    "/api/faces/face%2F7/suggestion": {suggestion:{person_id:"p1",similarity:.9,margin:.1}},
  };
  fetch = async (path, opts) => {
    requests.push({path,opts});
    return {ok:true,json:async()=>responses[path] || {ok:true}};
  };
  const fixture = {id:7,width:100,height:100};
  await inspectFaces(fixture);
  const panel = element("#lb-faces");
  assert(panel.innerHTML.includes("Vorschlag bestätigen"));
  assert(panel.innerHTML.includes("&lt;img"));
  assert(!panel.innerHTML.includes("PRIVATE_SENTINEL"));
  const card = {dataset:{face:"face/7"},querySelector:element};
  const button = {disabled:false,dataset:{faceAction:"confirm",suggested:"p1"},
    closest:() => card};
  await panel.onclick({target:{closest:() => button}});
  const assignment = requests.find(r => r.opts.method === "POST" && r.path.endsWith("/suggestion/decision"));
  assert.equal(assignment.path, "/api/faces/face%2F7/suggestion/decision");
  assert.deepEqual(JSON.parse(assignment.opts.body), {person_id:"p1",accept:true});
  button.dataset.faceAction = "reject";
  await panel.onclick({target:{closest:() => button}});
  assert(requests.some(r => r.path === "/api/faces/face%2F7/suggestion/decision" && JSON.parse(r.opts.body).accept === false));
  button.dataset.faceAction = "unknown";
  await panel.onclick({target:{closest:() => button}});
  assert(requests.some(r => r.path === "/api/faces/face%2F7/unknown" && r.opts.method === "POST"));
  hideFaceInspector();
  assert.equal(panel.hidden, true);
})().catch(e => { console.error(e); process.exitCode = 1; });
""")


if __name__ == "__main__":
    unittest.main()
