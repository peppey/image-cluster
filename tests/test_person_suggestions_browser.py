"""Real browser scroll/focus regression; all content and API responses synthetic."""
from pathlib import Path
import shutil
import subprocess
import pytest
from test_cluster_animation_browser import CHROME

STATIC = Path(__file__).resolve().parents[1] / "src" / "visual_atlas" / "static"
FIXTURE = r'''
const check = (v,m) => {if(!v) throw Error(m)};
const tick = () => new Promise(resolve=>setTimeout(resolve,0));
const wait = async predicate => {for(let n=0;n<100;n++){if(predicate()) return; await tick()} throw Error("fixture timeout")};
const people = [{id:"a",name:"Synthetic A"},{id:"b",name:"Synthetic B"}];
const item = id => ({face:{id,box:[1,1,16,16]},image:{id:Number(id.slice(1))+100,width:50,height:50},tier:"tentative",reference_count:2});
const all = {a:[item("a01"),item("a02")],b:Array.from({length:18},(_,i)=>item("b"+String(i+1).padStart(2,"0")))};
const decisions = []; let accepted = 0;
const respond = data => ({ok:true,json:async()=>data});
window.fetch = async (path,opts={}) => {
  const url = new URL(path,"https://fixture.invalid"), route=url.pathname;
  if(route==="/api/faces/settings") return respond({enabled:true});
  if(route==="/api/people") return respond({people});
  if(route==="/api/people/stacks") return respond({items:people.map(p=>({person_id:p.id,name:p.name,image_count:p.id==="b"?accepted+2:1,image_ids:[1]})),next_offset:null});
  if(route==="/api/faces/unnamed-stacks") {
    // Confirmation shrinks the above-the-fold stack overview. This used to
    // synchronously clear all rows, clamping the scroll position to the top.
    await new Promise(resolve=>setTimeout(resolve,20));
    const items=Array.from({length:50-accepted*7},(_,i)=>({group_id:"u"+i,kind:"tentative",ordinal:i+1,face_count:1,faces:[item("u01")]}));
    return respond({items,status:"ok",examined:items.length,total_groups:items.length,next_after:null});
  }
  if(route.endsWith("/suggestions")) {
    const person=route.split("/")[3]; await new Promise(resolve=>setTimeout(resolve,30));
    const items=all[person].filter(i=>!decisions.some(d=>d.id===i.face.id));
    return respond({items,references:2,confirmed:accepted+2,examined:items.length,next_after:null});
  }
  if(route.endsWith("/suggestion/decision")) {
    const id=route.split("/")[3], body=JSON.parse(opts.body);
    check(body.person_id==="b","selected person retained in decision");
    check(!decisions.some(d=>d.id===id),"no duplicate action");
    decisions.push({id,accept:body.accept}); if(body.accept) accepted++;
    await new Promise(resolve=>setTimeout(resolve,10)); return respond({ok:true});
  }
  throw Error("unexpected API "+route);
};
(async()=>{
  sessionInfo={local:true,admin:true};
  await views.persons(document.querySelector("#view"));
  await wait(()=>document.querySelector('[data-person="b"] [data-person-action="suggestions"]'));
  const stack=document.querySelector('[data-person="b"] [data-person-action="suggestions"]');
  check(stack.closest('[data-person]').querySelector('[data-person-action="images"]'),"confirmed gallery distinct action");
  stack.click();
  const section=document.querySelector("#person-suggestions"), select=document.querySelector("#suggestion-person");
  await wait(()=>section.querySelectorAll("[data-suggestion-face]").length===18);
  check(select.value==="b","named stack selects correct person's suggestions");
  check(!section.querySelector('[data-suggestion-face="a01"]'),"other person's candidates not shown");
  const card=id=>section.querySelector(`[data-suggestion-face="${id}"]`);
  const visible=id=>{const r=card(id).getBoundingClientRect();return r.top<window.innerHeight && r.bottom>0};
  const action=(id,type)=>card(id)?.querySelector(`[data-suggestion-action="${type}"]`);
  // Mid-grid click; verify both immediate and eventual position/focus.
  const first=action("b07","accept"); first.scrollIntoView({block:"center",behavior:"instant"}); first.focus({preventScroll:true});
  const initialY=window.scrollY;
  check(initialY>500,"fixture actually scrolled down");
  first.click();
  await wait(()=>!card("b07") && document.activeElement?.closest("[data-suggestion-face]")?.dataset.suggestionFace==="b08");
  check(window.scrollY>500 && section.getBoundingClientRect().bottom>0,"confirm does not return to top immediately");
  await wait(()=>document.querySelector("#suggestion-status").textContent.includes("Suche abgeschlossen") && section.querySelectorAll("[data-suggestion-face]").length===17);
  check(document.activeElement?.closest("[data-suggestion-face]")?.dataset.suggestionFace==="b08","focus retained on next candidate after refresh");
  check(window.scrollY>500 && select.value==="b" && visible("b08"),"confirm retains visible next candidate/person after stack refresh");
  action("b08","reject").click();
  await wait(()=>!card("b08") && document.activeElement?.closest("[data-suggestion-face]")?.dataset.suggestionFace==="b09");
  await wait(()=>document.querySelector("#suggestion-status").textContent.includes("Suche abgeschlossen") && section.querySelectorAll("[data-suggestion-face]").length===16);
  check(window.scrollY>500 && select.value==="b" && visible("b09"),"reject retains visible next candidate/person");
  check(decisions.length===2 && decisions[0].accept && !decisions[1].accept,"only explicit decisions submitted");
  document.querySelector("#suggestion-refresh").click(); await wait(()=>document.querySelector("#suggestion-status").textContent.includes("Suche abgeschlossen"));
  check(window.scrollY>500 && select.value==="b","manual refresh retains review view/person");
  document.querySelector("#result").textContent="PASS";
})().catch(error=>{document.querySelector("#result").textContent="FAIL "+error.stack});
'''

@pytest.mark.skipif(CHROME is None, reason="Chrome/Chromium not installed")
def test_person_stack_review_keeps_scroll_and_focus(tmp_path):
    shutil.copyfile(STATIC/"style.css",tmp_path/"style.css")
    shutil.copyfile(STATIC/"fotoatlas.svg",tmp_path/"fotoatlas.svg")
    (tmp_path/"app.js").write_text((STATIC/"app.js").read_text().removesuffix("boot();\n"))
    (tmp_path/"fixture.js").write_text(FIXTURE)
    html=(STATIC/"index.html").read_text().replace('<script src="app.js"></script>', '<pre id="result">PENDING</pre><script src="app.js"></script><script src="fixture.js"></script>')
    page=tmp_path/"index.html"; page.write_text(html)
    result=subprocess.run([CHROME,"--headless","--no-sandbox","--disable-gpu","--disable-background-networking",
      "--disable-default-apps","--no-first-run","--disable-sync","--no-proxy-server","--host-resolver-rules=MAP * ~NOTFOUND",
      f"--user-data-dir={tmp_path/'profile'}","--window-size=1280,900","--virtual-time-budget=3000","--dump-dom",page.as_uri()],
      capture_output=True,text=True,timeout=45,check=True)
    assert '<pre id="result">PASS</pre>' in result.stdout, result.stdout[-3000:]
