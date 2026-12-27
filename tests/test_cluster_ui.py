from pathlib import Path
import shutil
import subprocess
import unittest


APP_JS = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static" / "app.js"


@unittest.skipUnless(shutil.which("node"), "Node.js is needed for UI checks")
class ClusterUITests(unittest.TestCase):
    def test_theme_leaf_photo_navigation_and_empty_outlier_state(self):
        script = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const elements = new Map();
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    hidden: false, innerHTML: "", textContent: "", value: "", dataset: {},
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute() {}, scrollIntoView() {},
    getBoundingClientRect: () => ({left:0,top:0,width:800,height:500}),
    closest: () => element("#map-panel"),
    querySelector: element, querySelectorAll: () => [],
  });
  return elements.get(selector);
}
global.document = { querySelector: element, querySelectorAll: () => [], addEventListener() {} };
global.window = { addEventListener() {} };
global.location = { hash: "" };
const themeData = {
  semantic:true, clusters:[
    {id:"leaf-1",name:"Essen",count:3,x:0,y:0,radius:.5,representatives:[42],map_points:[]},
    {id:"leaf-2",name:"Kuchen",count:3,x:1,y:0,radius:.5,representatives:[43],map_points:[]},
  ],
  metaclusters:[
    {id:"theme-1",name:"Essen",count:3,cluster_count:1,
      children:[{id:"leaf-1",name:"Essen",count:3,representative:42}]},
    {id:"theme-2",name:"Kuchen",count:3,cluster_count:1,
      children:[{id:"leaf-2",name:"Kuchen",count:3,representative:43}]},
  ],
  outliers:[{x:1,y:1}],outlier_count:1,initial_outlier_count:1,
  assigned_count:0,core_count:3,cluster_total:1,next_offset:null,
  assignment_mode:"adaptive",assignment_threshold:null,manual_assignment_threshold:.92,
  person_weight:0
};
const requests = [];
let delayLeaf = false, releaseLeaf;
global.fetch = async path => {
  requests.push(path);
  if (path === "/api/years") return {ok:true,json:async()=>({years:[],unknown:0})};
  if (path.startsWith("/api/clusters/leaf-1/images?")) {
    if (delayLeaf) return await new Promise(resolve => { releaseLeaf = resolve; });
    return {ok:true,json:async()=>({total:3,items:[{id:42,filename:"fixture.jpg",taken_at:null}]})};
  }
  if (path.startsWith("/api/clusters/leaf-2/images?"))
    return {ok:true,json:async()=>({total:3,items:[{id:43,filename:"second.jpg",taken_at:null}]})};
  if (path.startsWith("/api/clusters?"))
    return {ok:true,json:async()=>themeData};
  throw Error("Unexpected request " + path);
};
let source = fs.readFileSync(process.argv[1], "utf8");
source = source.replace(/\nboot\(\);\s*$/, "\n");
vm.runInThisContext(source);
(async () => {
  sessionInfo = {local:false,admin:false};
  await views.clusters(element("#view"));
  const hierarchy = element("#cluster-hierarchy");
  assert(hierarchy.innerHTML.includes("Themeninseln"));
  assert(hierarchy.innerHTML.includes("1 Ausreißer"));
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-1"}} : null}});
  assert(hierarchy.innerHTML.includes("1 Untercluster"));
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme-leaf]" ? {dataset:{themeLeaf:"leaf-1"}} : null}});
  assert(requests.some(path => path.startsWith("/api/clusters/leaf-1/images?")));
  assert(element("#cluster-detail").innerHTML.includes("fixture.jpg"));
  element("#cluster-close").onclick();
  assert(hierarchy.innerHTML.includes("1 Untercluster"));
  await hierarchy.onclick({target:{closest:selector =>
    selector === "#theme-back" ? {} : null}});
  assert(hierarchy.innerHTML.includes("Themeninseln"));
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-1"}} : null}});
  await element("#cluster-map").onclick({target:{closest:selector =>
    selector === "[data-cluster]" ? {dataset:{cluster:"leaf-2"}} : null}});
  assert(hierarchy.innerHTML.includes("Kuchen"));
  assert(element("#cluster-detail").innerHTML.includes("second.jpg"));

  await hierarchy.onclick({target:{closest:selector =>
    selector === "#theme-back" ? {} : null}});
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-1"}} : null}});
  delayLeaf = true;
  const pending = hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme-leaf]" ? {dataset:{themeLeaf:"leaf-1"}} : null}});
  assert(releaseLeaf);
  await hierarchy.onclick({target:{closest:selector =>
    selector === "#theme-back" ? {} : null}});
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-2"}} : null}});
  releaseLeaf({ok:true,json:async()=>({total:1,items:[{id:42,filename:"stale.jpg"}]})});
  await pending;
  assert(hierarchy.innerHTML.includes("Kuchen"));
  assert.equal(element("#cluster-detail").innerHTML, "");
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme-leaf]" ? {dataset:{themeLeaf:"leaf-2"}} : null}});
  assert(element("#cluster-detail").innerHTML.includes("second.jpg"));

  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-1"}} : null}});
  const pendingDirectSwitch = hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme-leaf]" ? {dataset:{themeLeaf:"leaf-1"}} : null}});
  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-2"}} : null}});
  releaseLeaf({ok:true,json:async()=>({total:1,items:[{id:42,filename:"stale-direct.jpg"}]})});
  await pendingDirectSwitch;
  assert(hierarchy.innerHTML.includes("Kuchen"));
  assert.equal(element("#cluster-detail").innerHTML, "");

  await hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme]" ? {dataset:{theme:"theme-1"}} : null}});
  const pendingBack = hierarchy.onclick({target:{closest:selector =>
    selector === "[data-theme-leaf]" ? {dataset:{themeLeaf:"leaf-1"}} : null}});
  await hierarchy.onclick({target:{closest:selector =>
    selector === "#theme-back" ? {} : null}});
  releaseLeaf({ok:true,json:async()=>({total:1,items:[{id:42,filename:"stale-back.jpg"}]})});
  await pendingBack;
  assert(hierarchy.innerHTML.includes("Themeninseln"));
  assert.equal(element("#cluster-detail").innerHTML, "");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script, str(APP_JS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
