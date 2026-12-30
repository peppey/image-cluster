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
// Deliberately reverse the old geometry-size ordering: the visible count,
 // not an old unfiltered radius, must determine the resulting circle area.
const children = [leaf("a","Wald",-2,1,.9,200),leaf("b","Wiesen",2,-1,2.0,5)];
const other = [leaf("c","Berge",0,0,.7,5)];
const themes = [
  {id:"nature",name:"Natur",count:205,cluster_count:2,children,layout_x:-5,layout_y:-6,layout_index:0},
  {id:"mountains",name:"Berge",count:5,cluster_count:1,children:other,layout_x:8,layout_y:6,layout_index:1}
];
const overview = {semantic:true,metaclusters:themes,outliers:[],outlier_count:0,
  core_count:210,assigned_count:0,cluster_total:3};
window.fetch = async path => ({ok:true,json:async()=>path==="/api/years"?
  {years:[{year:2020,count:26}],unknown:0} : path.includes("/images?")?
  {items:[{id:1,filename:"fixture.jpg"}],total:1} : path.includes("metacluster_id")?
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
  const otherCircle=svg.querySelector('[data-theme-group="mountains"] .cluster-theme-background');
  check(Number(parentCircle.getAttribute("r")) > 2 * Number(otherCircle.getAttribute("r")),
    "larger main cluster has larger displayed radius");
  const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
  check(reduced===EXPECT_REDUCED,"unexpected reduced-motion setting");
  key(parent); await tick();
  const leaves=[...group.querySelectorAll("[data-cluster]")];
  check(leaves.length===2,"child count");
  const leafCircles=leaves.map(l=>l.querySelector("circle"));
  const r1=Number(leafCircles[0].getAttribute("r")),r2=Number(leafCircles[1].getAttribute("r"));
  const xy=c=>[Number(c.getAttribute("cx")),Number(c.getAttribute("cy"))];
  const axy=xy(leafCircles[0]),bxy=xy(leafCircles[1]);
  check(r1>2*r2,"visible image count, not old radius, determines child size");
  check(Math.hypot(axy[0]-bxy[0],axy[1]-bxy[1])>=r1+r2,"child circles do not overlap");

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
  const screenPoint = circle => new DOMPoint(Number(circle.getAttribute("cx")),
    Number(circle.getAttribute("cy"))).matrixTransform(circle.getScreenCTM());
  const outside = () => {
    const rect=svg.getBoundingClientRect();
    return {x:rect.left+3,y:rect.top+3};
  };
  let clickCount = 0;
  const clickAt = (point, detail=1) => {
    clickCount++;
    const target=document.elementFromPoint(point.x,point.y);
    check(target && svg.contains(target),"synthetic pointer "+clickCount+" lies on the actual map: "+point.x+","+point.y+" hit "+target?.tagName);
    target.dispatchEvent(new MouseEvent("click",{bubbles:true,detail,clientX:point.x,clientY:point.y}));
  };
  // Clicking unoccupied space inside the selected island is a no-op, and a
  // true child hit opens its image gallery rather than returning.
  clickAt(screenPoint(parentCircle)); await tick();
  check(parent.getAttribute("aria-expanded")==="true","inside click keeps island");
  clickAt(screenPoint(leaves[0].querySelector("circle"))); await tick();
  check(document.querySelector("#cluster-detail").textContent.includes("fixture.jpg"),"child click opens gallery");
  document.querySelector("#cluster-close").click();
  check(parent.getAttribute("aria-expanded")==="true","gallery close keeps island");
  clickAt(outside(),0);
  check(parent.getAttribute("aria-expanded")==="true","keyboard-style click doesn't dismiss");

  document.querySelector("#cluster-zoom-in").click();
  svg.dispatchEvent(new WheelEvent("wheel",{bubbles:true,deltaY:-10,
    clientX:outside().x,clientY:outside().y}));
  check(parent.getAttribute("aria-expanded")==="true","map zoom controls and wheel keep island");

  // Programmatically dispatched pointer events do not establish native
  // pointer capture; stub just that browser API for this gesture fixture.
  svg.setPointerCapture=()=>{};
  const pointer=(type,id,x,y)=>svg.dispatchEvent(new PointerEvent(type,{
    bubbles:true,pointerId:id,clientX:x,clientY:y,pointerType:"touch"}));
  const edge=outside();
  pointer("pointerdown",1,edge.x,edge.y);
  pointer("pointermove",1,edge.x+30,edge.y+22);
  pointer("pointerup",1,edge.x+30,edge.y+22);
  clickAt(outside());
  check(parent.getAttribute("aria-expanded")==="true","drag release doesn't dismiss");
  await new Promise(resolve=>setTimeout(resolve,200));
  pointer("pointerdown",1,edge.x,edge.y);
  pointer("pointerdown",2,edge.x+40,edge.y+40);
  pointer("pointerup",2,edge.x+40,edge.y+40);
  pointer("pointerup",1,edge.x,edge.y);
  clickAt(outside());
  check(parent.getAttribute("aria-expanded")==="true","pinch release doesn't dismiss");
  await new Promise(resolve=>setTimeout(resolve,200));

  clickAt(outside());
  check(parent.getAttribute("aria-expanded")==="false","outside click collapses parent");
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
  if(!reduced){advance(1200);advance(1560);}
  // Make both islands visible; a pointer hit on a different main island is
  // outside the selected island, not a simultaneous open of another theme.
  for(let i=0;i<15;i++){
    const p=screenPoint(parentCircle);
    if(svg.contains(document.elementFromPoint(p.x,p.y))) break;
    document.querySelector("#cluster-zoom-out").click();
  }
  clickAt(screenPoint(parentCircle)); await tick();
  check(document.querySelector("#cluster-level").textContent==="Alle Themen",
    "click another main island returns to overview");
  check(parent.getAttribute("aria-expanded")==="false","other island was not opened");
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
    # The fixture validates SVG geometry and Web Animations, not GPU pixels.
    # Avoid a macOS compositor teardown watchdog after the DOM has passed.
    args = [CHROME, "--headless", "--no-sandbox", "--disable-gpu",
            "--disable-gpu-compositing", "--disable-software-rasterizer",
            "--disable-background-networking", "--disable-default-apps", "--no-first-run",
            "--disable-sync", "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp_path / 'profile'}", "--window-size=1280,900",
            "--virtual-time-budget=3000", "--dump-dom"]
    if reduced:
        args.append("--force-prefers-reduced-motion")
    for attempt in range(2):
        run_args = [f"--user-data-dir={tmp_path / f'profile-{attempt}'}"
                    if arg.startswith("--user-data-dir=") else arg for arg in args]
        result = subprocess.run([*run_args, page.as_uri()], capture_output=True, text=True,
                                timeout=45, check=False)
        match = re.search(r'<pre id="result">([^<]+)</pre>', result.stdout)
        # A rare macOS headless teardown watchdog can exit after the DOM
        # test already passed. Retry this infrastructure error once in a
        # fresh profile; do not retry failed assertions or other errors.
        if (attempt == 0 and result.returncode == 2 and match and match.group(1) == "PASS"
                and "Teardown watchdog expired" in result.stderr):
            continue
        result.check_returncode()
        assert match and match.group(1) == "PASS", (match.group(1) if match else result.stdout)
        break
