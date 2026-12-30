"""Synthetic person gallery review UI: no browser or real photos."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed")
def test_confirmed_person_gallery_can_confirm_more_without_leaving_or_resetting_filters():
    script = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const elements = new Map(), requests = [], scrolls = [], focuses = [];
const rect = {top:20,bottom:80,height:60};
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    innerHTML:"", textContent:"", value:"", hidden:true, disabled:false, style:{}, dataset:{}, isConnected:true,
    classList:{add(){},remove(){},toggle(){}}, setAttribute(){},
    querySelector:element,querySelectorAll:()=>[],
    insertAdjacentHTML(position,html){this.innerHTML += html;},
    getBoundingClientRect:()=>({...rect}),
    focus(opts){focuses.push([selector,opts]);global.document.activeElement=this;},
  });
  return elements.get(selector);
}
global.document={querySelector:element,querySelectorAll:()=>[],addEventListener(){},activeElement:null};
global.window={innerHeight:100,addEventListener(){},scrollBy(x,y){scrolls.push(y)}};
global.location={hash:"#images"};
global.localStorage={getItem:()=>null,setItem(){}};
global.IntersectionObserver=class{observe(){}disconnect(){}};
element("#sentinel").getBoundingClientRect=()=>({top:5000});
const result=element("#gallery-suggestion-items");
let html="", cards=[];
function makeCard(id, broader) {
  const card={dataset:{suggestionFace:id,suggestionBroader:broader},isConnected:true,
    getBoundingClientRect:()=>({...rect}),
    remove(){this.isConnected=false;cards=cards.filter(x=>x!==this);},
    querySelector(sel){return sel.includes("reject")?reject:accept},
    querySelectorAll:()=>[accept,reject]};
  function createButton(action){
    return {dataset:{suggestionAction:action},disabled:false,
      closest(sel){return sel==="[data-suggestion-face]"?card:this},
      focus(opts){focuses.push([id+":"+action,opts]);document.activeElement=this;}};
  }
  const accept=createButton("accept"),reject=createButton("reject");
  return card;
}
Object.defineProperty(result,"innerHTML",{get(){return html},set(value){
  for(const old of cards) old.isConnected=false;
  html=value;cards=[...String(value).matchAll(/data-suggestion-face="([^"]+)" data-suggestion-broader="([^"]+)"/g)]
    .map(match=>makeCard(match[1],match[2]));
}});
result.querySelectorAll=()=>cards;
let confirmed=[{id:1,filename:"confirmed.jpg"}], pending=["f2","f3"], failDecision=false, gate=null, galleryGate=null;
const pendingItem=id=>({face:{id,box:[1,1,6,6]},image:{id:Number(id.slice(1)),width:20,height:20},tier:id==="f3"?"broader":"tentative",reference_count:1});
global.fetch=async (path,opts={})=>{
  const url=new URL(path,"http://testserver"),p=url.searchParams;
  requests.push({path:url.pathname,params:Object.fromEntries(p),method:opts.method,body:opts.body&&JSON.parse(opts.body)});
  let data;
  if(url.pathname==="/api/years") data={years:[{year:2025,count:4}],unknown:0};
  else if(url.pathname==="/api/faces/settings") data={enabled:true};
  else if(url.pathname==="/api/people") data={people:[{id:"p1",name:"Anna"},{id:"p2",name:"Bert"}]};
  else if(url.pathname==="/api/images") data={total:0,items:[]};
  else if(url.pathname==="/api/search") { if(galleryGate) await galleryGate; data={total:confirmed.length,items:confirmed,status:"ok",next_offset:null}; }
  else if(url.pathname.endsWith("/suggestions")) data={references:1,confirmed:confirmed.length,examined:3,next_after:null,
    items:url.pathname.includes("/p1/")?pending.map(pendingItem):[]};
  else if(url.pathname.endsWith("/suggestion/decision")){
    if(gate) await gate;
    if(failDecision) return {ok:false,status:409,json:async()=>({error:{message:"Vorschlag nicht mehr verfügbar"}})};
    const id=url.pathname.split("/")[3];
    pending=pending.filter(x=>x!==id);
    if(JSON.parse(opts.body).accept) confirmed.push({id:Number(id.slice(1)),filename:"neu.jpg"});
    data={ok:true};
  } else throw Error(path);
  return {ok:true,json:async()=>data};
};
vm.runInThisContext(fs.readFileSync(process.argv[1],"utf8").replace(/\nboot\(\);\s*$/,"\n"));
const tick=()=>new Promise(resolve=>setTimeout(resolve,25));
(async()=>{
  sessionInfo={local:true,admin:true};imagePersonFilter.personIds=["p1"];broaderFaceReview=true;
  const root=element("#view");
  await views.images(root);await tick();
  assert(root.innerHTML.includes("Unbestätigte Ähnlichkeitsvorschläge"));
  assert(root.innerHTML.includes("gesamten Sammlung"));
  assert.equal(element("#gallery-suggestion-title").textContent,"Weitere mögliche Fotos von Anna");
  assert(element("#confirmed-heading").innerHTML.includes("Bestätigte Fotos von Anna"));
  assert.equal(element("#gallery-person-suggestions").hidden,false);
  assert(result.innerHTML.includes("Unsicherer Vorschlag")||result.innerHTML.includes("unsicherer Vorschlag"));
  assert.equal(cards.length,2);
  assert(requests.some(r=>r.path==="/api/people/p1/suggestions"&&r.params.broader==="true"));
  // Confirmed gallery filter settings persist after a manual acceptance.
  element("#year").onchange({target:{value:"2025"}});
  element("#search-mode").onchange({target:{value:"filename"}});
  element("#q").oninput({target:{value:"neu"}});await new Promise(r=>setTimeout(r,300));
  element("#sort").onchange({target:{value:"date_asc"}});await tick();
  const card=cards[0],button=card.querySelector("accept");
  let release;gate=new Promise(r=>release=r);
  const a=result.onclick({target:button}), b=result.onclick({target:button});
  await b;
  assert.equal(requests.filter(r=>r.path.endsWith("/suggestion/decision")).length,1);
  const previousHtml=element("#grid").innerHTML;
  let releaseGallery;galleryGate=new Promise(r=>releaseGallery=r);
  release();gate=null;await a;await tick();
  assert.equal(element("#grid").innerHTML,previousHtml);
  assert.equal(element("#grid").inert,true);
  releaseGallery();galleryGate=null;await tick();
  assert.equal(element("#grid").inert,false);
  const decision=requests.filter(r=>r.path.endsWith("/suggestion/decision"))[0];
  assert.deepEqual(decision.body,{person_id:"p1",accept:true});
  const search=requests.filter(r=>r.path==="/api/search").at(-1);
  assert.equal(search.params.person_id,"p1");
  assert.equal(search.params.year,"2025");
  assert.equal(search.params.mode,"filename");
  assert.equal(search.params.q,"neu");
  assert.equal(search.params.sort,"date_asc");
  assert.equal(location.hash,"#images");
  assert(element("#count").textContent.includes("2 Bilder"));
  assert.equal(cards.length,1);
  assert.equal(cards[0].dataset.suggestionFace,"f3");
  assert(focuses.some(([,opts])=>opts?.preventScroll===true));
  assert.deepEqual(scrolls,[]);
  // Rejection removes the proposal without refreshing/adding confirmed photos.
  const before=requests.filter(r=>r.path==="/api/search").length;
  const reject=cards[0].querySelector("reject");
  await result.onclick({target:reject});await tick();
  assert.deepEqual(requests.filter(r=>r.path.endsWith("/suggestion/decision")).at(-1).body,{person_id:"p1",accept:false,broader:true});
  assert.equal(requests.filter(r=>r.path==="/api/search").length,before);
  assert.equal(cards.length,0);
  assert(element("#count").textContent.includes("2 Bilder"));
  // Failed/stale decision does not report a confirmed result.
  pending=["f2"]; await element("#gallery-suggestion-refresh").onclick();await tick();
  failDecision=true;const pre=requests.filter(r=>r.path==="/api/search").length;
  await result.onclick({target:cards[0].querySelector("accept")});await tick();failDecision=false;
  assert.equal(requests.filter(r=>r.path==="/api/search").length,pre);
  assert(element("#toast").textContent.includes("nicht mehr verfügbar"));
  // Choosing another person cancels prior work; no stale identity is assigned.
  element("#image-persons").selectedOptions=[{value:"p2"}];
  element("#image-persons").onchange();await tick();
  assert.equal(element("#gallery-suggestion-title").textContent,"Weitere mögliche Fotos von Bert");
  assert(requests.some(r=>r.path==="/api/people/p2/suggestions"));
  assert.equal(location.hash,"#images");
  assert.equal(cards.length,0);
  views.images.cleanup();
  sessionInfo={local:false,admin:false};
  await views.images(root);
  assert(!root.innerHTML.includes('id="gallery-person-suggestions"'));
  clearTimeout(toastTimer);
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
    js = Path(__file__).resolve().parents[1] / "src/visual_atlas/static/app.js"
    result = subprocess.run(["node", "-e", script, str(js)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
