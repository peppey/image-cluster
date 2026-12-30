from pathlib import Path
import shutil
import subprocess
import unittest


APP_JS = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static" / "app.js"


@unittest.skipUnless(shutil.which("node"), "Node.js is needed for UI checks")
class ClusterUITests(unittest.TestCase):
    def test_settings_diagnostics_are_opt_in_and_ignore_stale_fetches(self):
        script = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const elements = new Map(), listeners = {};
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    innerHTML:"", value:"", checked:false, open:false, hidden:false, textContent:"", isConnected:true,
    classList:{add(){},remove(){},toggle(){}},
    insertAdjacentHTML(where, html){ this.appended = (this.appended || "") + html; },
    contains(){return true;},
    setAttribute(){}, querySelector:element, querySelectorAll:()=>[],
  });
  return elements.get(selector);
}
global.document = {querySelector:element,querySelectorAll:()=>[],addEventListener(){}};
global.window = {addEventListener(name,fn){listeners[name]=fn;}};
global.location = {hash:""};
const calls = [];
let pending, delay = false, releaseFaces;
const response = data => ({ok:true,json:async()=>data});
global.fetch = async path => {
  calls.push(path);
  if (path === "/api/settings") return response({
    storage_path:"x",usage:{total_bytes:1,free_bytes:1,used_bytes:0,reachable:true,
      sizes:{database:0,thumbnails:0,previews:0,models:0}},
    model_status:{resolved:"test",models:[],semantic:true},model:"auto",device:"cpu",batch_size:1,workers:1,
  });
  if (path === "/api/lan") return response({password_configured:false,enabled:false,hosts:[]});
  if (path === "/api/faces/settings") return await new Promise(resolve => { releaseFaces = resolve; });
  if (path.startsWith("/api/clusters?")) {
    if (delay) return await new Promise(resolve => { pending = resolve; });
    const distribution = {quantiles:{},histogram:{edges:[0,1],counts:[]}};
    return response({semantic:true,assignment_mode:"adaptive",manual_assignment_threshold:.92,
      ...(path.includes("diagnostics=true") ? {diagnostics:{cluster_count:5,core_count:20,assigned_count:0,outlier_count:0,
        rejections:{threshold:0,margin:0,no_candidates:0},top1:distribution,top2:distribution,margins:distribution,
        label_reasons:{tentative_motif_pair:2,ambiguous_similarity:3}}} : {})});
  }
  throw Error(path);
};
vm.runInThisContext(fs.readFileSync(process.argv[1],"utf8").replace(/\nboot\(\);\s*$/, "\n"));
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  sessionInfo = {local:true,admin:false};
  await views.settings(element("#view"));
  element("#cluster-settings").open = true;
  element("#cluster-settings").ontoggle(); await tick();
  assert(calls.includes("/api/clusters?limit=1"));
  assert(!calls.some(path => path.includes("diagnostics=true")));
  element("#cluster-diagnostics").checked = true;
  element("#cluster-diagnostics").onchange(); await tick();
  assert(calls.includes("/api/clusters?limit=1&diagnostics=true"));
  assert(element("#cluster-settings-content").innerHTML.includes("Zwei mögliche Motive: 2"));
  assert(element("#cluster-settings-content").innerHTML.includes("Motive kaum unterscheidbar: 3"));
  delay = true;
  element("#cluster-diagnostics").onchange();
  assert(pending);
  const content = element("#cluster-settings-content");
  content.innerHTML = "new view";
  state = {configured:true}; location.hash = "#dashboard";
  views.dashboard = async root => { root.innerHTML = "dashboard"; };
  await route();
  pending(response({semantic:true,assignment_mode:"manual"})); await tick();
  assert.equal(content.innerHTML, "new view");

  sessionInfo = {local:true,admin:true};
  const pendingSettings = views.settings(element("#view")); await tick();
  assert(releaseFaces);
  views.dashboard = async root => { root.innerHTML = "dashboard"; root.appended = ""; };
  await route();
  releaseFaces(response({enabled:false}));
  await pendingSettings;
  assert.equal(element("#view").innerHTML, "dashboard");
  assert.equal(element("#view").appended, "");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script, str(APP_JS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_map_paging_navigation_filters_and_stale_responses(self):
        script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const elements = new Map(), groups = new Map(), listeners = {};
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    hidden: false, innerHTML: "", textContent: "", value: "", dataset: {},
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute(name, value) { this[name] = value; }, getAttribute(name) { return this[name]; },
    focus() { this.focused = true; }, scrollIntoView() {},
    getBoundingClientRect: () => ({left:0,top:0,width:800,height:500}),
    querySelector: element, querySelectorAll: () => [],
  });
  return elements.get(selector);
}
const svg = element("#cluster-map");
Object.defineProperty(svg, "innerHTML", {
  get() { return this.markup || ""; },
  set(value) {
    this.markup = value; groups.clear();
    for (const match of value.matchAll(/data-theme-group="([^"]+)"/g)) {
      const leaf = {innerHTML:"", focus() { this.focused = true; }};
      groups.set(match[1], {
        dataset:{themeGroup:match[1]}, classList:{add(){},remove(){}},
        querySelector(selector) {
          if (selector === ".cluster-leaves") return leaf;
          if (selector === "[data-cluster]") return leaf;
          return null;
        },
      });
    }
  },
});
svg.querySelectorAll = selector => selector === "[data-theme-group]" ? [...groups.values()] : [];
global.document = { querySelector: element, querySelectorAll: () => [], addEventListener() {} };
global.window = { addEventListener(name, fn) { listeners[name] = fn; } };
global.location = { hash: "" };
const children = Array.from({length: 505}, (_, i) =>
  ({id:`leaf-${i}`,name:`Motiv ${i}`,count:2,representative:i + 1}));
const small = [{id:"small-leaf", name:"Klein", count:1, representative:777}];
const data = {
  semantic:true, clusters:[], metaclusters:[
    {id:"large",name:"Groß",count:1010,cluster_count:505,children,layout_index:3,layout_total:10},
    {id:"small",name:"Klein",count:1,cluster_count:1,children:small,layout_index:7,layout_total:10,preview:{x:1,y:2,radius:.5,map_points:[[1,2]]}},
  ], outliers:[{x:1,y:1}],outlier_count:1,initial_outlier_count:1,
  assigned_count:0,core_count:1011,cluster_total:506,next_offset:1,
  label_summary:{automatic:502,tentative:1,uncertain:1,mixed:1,unavailable:1},
};
let overview = data;
const requests = [];
let delayPage = false, releasePage, delayMember = false, releaseMember, delayYears = false, releaseYears;
let delayOverview = false, releaseOverview, failOverview = false;
const response = data => ({ok:true,json:async()=>data});
global.fetch = async path => {
  requests.push(path);
  if (path === "/api/years") {
    if (delayYears) return await new Promise(resolve => { releaseYears = resolve; });
    return response({years:[{year:2020,count:2}],unknown:1});
  }
  if (path.startsWith("/api/clusters?")) {
    const q = new URL(path, "http://example.test").searchParams;
    if (!q.has("metacluster_id")) {
      if (delayOverview) {
        delayOverview = false;
        return await new Promise(resolve => { releaseOverview = resolve; });
      }
      if (failOverview) {
        failOverview = false;
        return {ok:false,json:async()=>({error:{message:"Filter fehlgeschlagen"}})};
      }
      return response(q.has("year") || q.has("unknown_year")
        ? {...overview, metaclusters:[overview.metaclusters[0]]} : overview);
    }
    if (delayPage && q.get("metacluster_id") === "large") {
      delayPage = false;
      return await new Promise(resolve => { releasePage = resolve; });
    }
    const items = q.get("metacluster_id") === "large" ? children : small;
    const offset = Number(q.get("offset")), limit = Number(q.get("limit"));
    const clusters = items.slice(offset, offset + limit).map((c, i) => ({
      ...c, x:offset+i*2, y:i%3, radius:.5, map_points:[[offset+i*2-.2, i%3+.1],[offset+i*2+.2, i%3-.1]], representatives: [q.has("year") || q.has("unknown_year") ? 9000 : c.representative]
    }));
    return response({...data, metaclusters:[], clusters, cluster_total:items.length,
      next_offset:offset + clusters.length < items.length ? offset + clusters.length : null});
  }
  if (path.includes("/images?")) {
    if (delayMember) { delayMember = false; return await new Promise(resolve => { releaseMember = resolve; }); }
    return response({total:1,items:[{id:42,filename:"photo.jpg",taken_at:null}]});
  }
  throw Error("Unexpected request " + path);
};
let source = fs.readFileSync(process.argv[1], "utf8").replace(/\nboot\(\);\s*$/, "\n");
vm.runInThisContext(source);
const tick = () => new Promise(resolve => setImmediate(resolve));
const target = (kind, id) => ({closest: selector =>
  selector === `[data-${kind}]` ? {dataset:{[kind]:id},focus(){}} : null});
const activate = (kind, id) => svg.onclick({target:target(kind, id)});
(async () => {
  sessionInfo = {local:false,admin:false};
  await views.clusters(element("#view"));
  assert(svg.innerHTML.includes("1 Ausreißer"));
  assert(element("#view").innerHTML.includes("das lokale Textmodell nicht verfügbar"));
  assert(element("#view").innerHTML.includes("2 Gruppen haben noch keinen eindeutigen Namen"));
  assert(element("#view").innerHTML.includes("1 mögliches Thema"));
  assert(clusterReadableName("Möglich: Draußen und Natur",true,12).startsWith("? Draußen"));
  assert.equal(clusterReadableName("Cluster 4"),"Ähnliche Motive · Gruppe 4");
  assert(svg.innerHTML.includes('data-theme="large"'));
  const position = svg.innerHTML.match(/data-theme-group="large"[\s\S]*?<circle class="cluster-theme-background" cx="([^"]+)" cy="([^"]+)"/).slice(1);
  assert(!svg.innerHTML.includes('data-cluster="leaf-'));
  assert(svg.innerHTML.includes('class="cluster-theme-point"'));
  assert.equal(requests.filter(path => path.includes("metacluster_id")).length, 0);

  svg.onkeydown({key:"Enter", target:target("theme","large"), preventDefault(){}});
  await tick();
  assert(element("#cluster-level").textContent.includes("1–30 von 505"));
  assert(groups.get("large").querySelector(".cluster-leaves").innerHTML.includes('data-cluster="leaf-29"'));
  assert(!groups.get("large").querySelector(".cluster-leaves").innerHTML.includes('data-cluster="leaf-30"'));
  assert(groups.get("large").querySelector(".cluster-leaves").innerHTML.includes("2 Bilder"));
  assert.equal((groups.get("large").querySelector(".cluster-leaves").innerHTML.match(/class="cluster-image-point"/g) || []).length, 60);
  assert.equal(groups.get("small").querySelector(".cluster-leaves").innerHTML, "");
  for (let i = 0; i < 16; i++) { element("#cluster-page-next").onclick(); await tick(); }
  assert(element("#cluster-level").textContent.includes("481–505 von 505"));
  assert(groups.get("large").querySelector(".cluster-leaves").innerHTML.includes('data-cluster="leaf-504"'));
  assert(element("#cluster-page-next").hidden);
  element("#cluster-page-prev").onclick(); await tick();
  assert(element("#cluster-level").textContent.includes("451–480"));

  await activate("cluster", "leaf-450");
  assert(element("#cluster-detail").innerHTML.includes("photo.jpg"));
  assert(requests.some(path => path.includes("/clusters/leaf-450/images?")));
  element("#cluster-close").onclick();
  assert.equal(element("#cluster-detail").innerHTML, "");

  delayMember = true;
  const pending = activate("cluster", "leaf-450");
  assert(releaseMember);
  activate("theme", "small"); await tick();
  releaseMember(response({total:1,items:[{id:9,filename:"stale.jpg"}]}));
  await pending;
  assert.equal(element("#cluster-detail").innerHTML, "");
  assert(element("#cluster-level").textContent.includes("Klein"));

  delayPage = true;
  activate("theme", "large");
  assert(releasePage);
  element("#cluster-reset").onclick();
  releasePage(response({...data,clusters:[{...children[0],representatives:[1]}],next_offset:null}));
  await tick();
  assert.equal(groups.get("large").querySelector(".cluster-leaves").innerHTML, "");
  assert.equal(element("#cluster-level").textContent, "Alle Themen");

  delayOverview = true;
  element("#cluster-year").onchange({target:{value:"2020"}});
  assert(element("#view").innerHTML.includes("Fotos nach Themen werden geladen"));
  assert(!element("#view").innerHTML.includes('id="cluster-map"'));
  element("#cluster-year").onchange({target:{value:"unknown"}}); await tick();
  assert(svg.innerHTML.includes('data-theme="large"'));
  releaseOverview({ok:false,json:async()=>({error:{message:"stale failure"}})}); await tick();
  assert(!element("#view").innerHTML.includes("stale failure"));
  delayOverview = true;
  element("#cluster-year").onchange({target:{value:"2020"}});
  element("#cluster-year").onchange({target:{value:"unknown"}}); await tick();
  releaseOverview(response({...data,metaclusters:[],outlier_count:0})); await tick();
  assert(svg.innerHTML.includes('data-theme="large"'));

  failOverview = true;
  element("#cluster-year").onchange({target:{value:"2020"}}); await tick();
  assert(element("#view").innerHTML.includes("Filter fehlgeschlagen"));
  assert(!element("#view").innerHTML.includes('id="cluster-map"'));
  assert(element("#view").innerHTML.includes("Erneut versuchen"));
  element("#cluster-retry").onclick(); await tick();
  assert(!svg.innerHTML.includes('data-src="/api/images/'));
  assert.deepEqual(svg.innerHTML.match(/data-theme-group="large"[\s\S]*?<circle class="cluster-theme-background" cx="([^"]+)" cy="([^"]+)"/).slice(1), position);
  activate("theme", "large"); await tick();
  assert(requests.some(path => path.includes("metacluster_id=large") && path.includes("year=2020")));
  assert(groups.get("large").querySelector(".cluster-leaves").innerHTML.includes("/api/images/9000/thumbnail"));
  await activate("cluster", "leaf-0");
  assert(requests.some(path => path.includes("/clusters/leaf-0/images?") && path.includes("year=2020")));

  element("#cluster-year").onchange({target:{value:"unknown"}}); await tick();
  activate("theme", "large"); await tick();
  assert(requests.some(path => path.includes("metacluster_id=large") && path.includes("unknown_year=true")));
  delayPage = true;
  activate("theme", "large"); listeners.hashchange();
  releasePage(response({...data,clusters:[{...children[0],representatives:[1]}],next_offset:null}));
  await tick();
  assert.equal(groups.get("large").querySelector(".cluster-leaves").innerHTML, "");
  overview = {...data, metaclusters:[], clusters:[], cluster_total:0};
  await views.clusters(element("#view"));
  assert(svg.innerHTML.includes("1 Ausreißer"));
  assert.equal(groups.size, 0);
  overview = {semantic:false,reason:"Kein Modell"};
  await views.clusters(element("#view"));
  assert(element("#view").innerHTML.includes("Kein Modell"));
  state = {configured:true}; location.hash = "#clusters"; delayYears = true;
  const staleRoute = route(); await tick();
  assert(releaseYears);
  location.hash = "#dashboard";
  views.dashboard = async root => { root.innerHTML = "dashboard"; };
  await route();
  releaseYears({ok:false,json:async()=>({error:{message:"stale failure"}})});
  await staleRoute;
  assert.equal(element("#view").innerHTML, "dashboard");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script, str(APP_JS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
