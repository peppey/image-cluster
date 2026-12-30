"""Real, isolated browser checks of semantic theme split/join animation."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest


STATIC = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static"
CHROME = (shutil.which("chromium") or shutil.which("google-chrome") or
          ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
           if Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").is_file() else None))

FIXTURE = r"""
const leaf = (id,name,x,y,radius,count) => ({id,name,x,y,radius,count,
  representatives:[],map_points:[[x-radius*.2,y],[x+radius*.2,y]]});
const children = [leaf("a","Wald",-2,1,.9,12),leaf("b","Wiesen",2,-1,.7,9)];
const other = [leaf("c","Berge",0,0,.7,5)];
const themes = [
  {id:"nature",name:"Natur",count:21,cluster_count:2,children,layout_x:-5,layout_y:-6,layout_index:0},
  {id:"mountains",name:"Berge",count:5,cluster_count:1,children:other,layout_x:8,layout_y:6,layout_index:1}
];
const overview = {semantic:true,metaclusters:themes,outliers:[],outlier_count:0,
  core_count:26,assigned_count:0,cluster_total:3};
window.fetch = async path => ({ok:true,json:async()=>path==="/api/years"?
  {years:[{year:2020,count:26}],unknown:0} : path.includes("metacluster_id")?
  {clusters:path.includes("nature")?children:other,cluster_total:path.includes("nature")?2:1,next_offset:null}
  :overview});
const check = (condition,message) => {if(!condition) throw Error(message);};
const tick = () => new Promise(resolve=>setTimeout(resolve,0));
const frames = [];
window.requestAnimationFrame = fn => {frames.push(fn); return frames.length;};
const advance = now => frames.splice(0).forEach(fn=>fn(now));
const center = circle => new DOMPoint(Number(circle.getAttribute("cx")),
  Number(circle.getAttribute("cy"))).matrixTransform(circle.getCTM());
const distance = (a,b) => Math.hypot(a.x-b.x,a.y-b.y);
const key = node => node.dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
const animation = (node,name) => {
  getComputedStyle(node).animationName;
  return node.getAnimations().find(a=>a.animationName===name);
};
(async()=>{
  sessionInfo.admin=false;
  await views.clusters(document.querySelector("#view"));
  const svg=document.querySelector("#cluster-map");
  const home=svg.getAttribute("viewBox");
  const group=svg.querySelector('[data-theme-group="nature"]');
  const parent=group.querySelector("[data-theme]");
  const parentCircle=group.querySelector(".cluster-theme-background");
  const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
  check(reduced===EXPECT_REDUCED,"unexpected reduced-motion setting");
  key(parent); await tick();
  const leaves=[...group.querySelectorAll("[data-cluster]")];
  check(leaves.length===2,"child count");
  check(leaves.every(l=>l.getAttribute("tabindex")==="0"),"children keyboard access");
  check(parent.getAttribute("aria-expanded")==="true","parent expanded");
  check(leaves[0].querySelector("circle").getAttribute("fill")!==leaves[1].querySelector("circle").getAttribute("fill"),"distinct colors");
  if(reduced){
    check(frames.length===0,"reduced camera normally immediate");
    check(svg.getAttribute("viewBox")!==home,"reduced zoom final");
    check(!animation(leaves[0],"cluster-split"),"reduced CSS animation must be absent");
  } else {
    check(frames.length===1,"animated camera queued");
    advance(0); check(svg.getAttribute("viewBox")===home,"camera starts at home");
    advance(180); const mid=svg.getAttribute("viewBox");
    check(mid!==home,"camera has intermediate position");
    advance(360); check(svg.getAttribute("viewBox")!==mid,"camera reaches final position");
    const a=leaves.map(l=>animation(l,"cluster-split"));
    check(a.every(Boolean),"real CSS split animations");
    a.forEach(x=>{x.pause();x.currentTime=0;});
    check(leaves.every(l=>distance(center(l.querySelector("circle")),center(parentCircle))<1),
      "subclusters originate at parent center");
    a.forEach(x=>{x.currentTime=360;});
    check(distance(center(leaves[0].querySelector("circle")),center(leaves[1].querySelector("circle")))>10,
      "subclusters separate at semantic endpoint");
    a.forEach(x=>x.finish());
  }
  document.querySelector("#cluster-reset").click();
  check(parent.getAttribute("aria-expanded")==="false","parent collapsed");
  check(document.querySelector("#cluster-level").textContent==="Alle Themen","overview immediately announced");
  if(reduced){
    check(group.querySelectorAll("[data-cluster]").length===0,"reduced collapse immediate");
    check(svg.getAttribute("viewBox")===home,"reduced camera home");
  } else {
    check(group.classList.contains("collapsing"),"reverse class");
    check(group.querySelector(".cluster-leaves").getAttribute("aria-hidden")==="true","reverse accessibility");
    check(leaves.every(l=>l.getAttribute("tabindex")==="-1"),"retiring children cannot receive Tab");
    const join=leaves.map(l=>animation(l,"cluster-join"));
    check(join.every(Boolean),"real CSS reverse animations");
    join.forEach(x=>{x.pause();x.currentTime=300;});
    check(leaves.every(l=>distance(center(l.querySelector("circle")),center(parentCircle))<1),
      "reverse joins at parent center");
    advance(500); advance(680); advance(860);
    check(svg.getAttribute("viewBox")===home,"camera returns home");
    await new Promise(resolve=>setTimeout(resolve,350));
    check(group.querySelectorAll("[data-cluster]").length===0,"retired children removed");
  }
  // Start a second opening during the first theme's reverse transition.
  key(parent); await tick();
  const earlyLeaf=group.querySelector("[data-cluster]");
  let earlyCenter;
  if(!reduced){
    const opening=animation(earlyLeaf,"cluster-split");
    opening.pause(); opening.currentTime=120;
    earlyCenter=center(earlyLeaf.querySelector("circle"));
  }
  document.querySelector("#cluster-reset").click();
  if(!reduced){
    const closing=animation(earlyLeaf,"cluster-join");
    closing.pause(); closing.currentTime=0;
    check(distance(earlyCenter,center(earlyLeaf.querySelector("circle")))<1,
      "interrupted split reverses from its current visual position");
  }
  key(svg.querySelector('[data-theme="mountains"]')); await tick();
  await new Promise(resolve=>setTimeout(resolve,350));
  check(svg.querySelectorAll('[data-theme-group="mountains"] [data-cluster]').length===1,
    "rapid navigation retains the new children");
  check(group.querySelectorAll("[data-cluster]").length===0,"no stale children");
  document.querySelector("#result").textContent="PASS";
})().catch(err=>document.querySelector("#result").textContent="FAIL: "+err.message);
"""


@pytest.mark.skipif(CHROME is None, reason="Chrome/Chromium not installed")
@pytest.mark.parametrize("reduced", [False, True])
def test_cluster_split_and_join_in_real_browser(tmp_path, reduced):
    # All API data is synthetic and served by the in-page fixture. No HTTP
    # connections or personal browser profiles are needed.
    for name in ("style.css", "fotoatlas.svg"):
        shutil.copyfile(STATIC / name, tmp_path / name)
    source = (STATIC / "app.js").read_text(encoding="utf-8").removesuffix("boot();\n")
    (tmp_path / "app.js").write_text(source, encoding="utf-8")
    (tmp_path / "fixture.js").write_text(
        FIXTURE.replace("EXPECT_REDUCED", "true" if reduced else "false"),
        encoding="utf-8",
    )
    html = (STATIC / "index.html").read_text(encoding="utf-8").replace(
        '<script src="app.js"></script>',
        '<pre id="result">PENDING</pre><script src="app.js"></script><script src="fixture.js"></script>',
    )
    page = tmp_path / "index.html"
    page.write_text(html, encoding="utf-8")
    args = [CHROME, "--headless", "--no-sandbox", "--disable-gpu",
            "--disable-background-networking", "--disable-default-apps", "--no-first-run",
            "--disable-sync", "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp_path / 'profile'}", "--window-size=1280,900",
            "--virtual-time-budget=2000", "--dump-dom"]
    if reduced:
        args.append("--force-prefers-reduced-motion")
    result = subprocess.run([*args, page.as_uri()], capture_output=True, text=True,
                            timeout=45, check=True)
    match = re.search(r'<pre id="result">([^<]+)</pre>', result.stdout)
    assert match and match.group(1) == "PASS", (match.group(1) if match else result.stdout)
