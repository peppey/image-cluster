"""Synthetic source-add interaction checks against the actual UI handler."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed")
def test_add_choices_progress_failures_and_duplicate_click():
    script = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const elements = new Map(), requests = [], writes = [];
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    innerHTML:"", textContent:"", value:"", dataset:{}, disabled:false, hidden:false,
    classList:{add(){},remove(){},toggle(){}}, setAttribute(){},
    querySelector:element, querySelectorAll:()=>Array.from(elements.values())
  });
  return elements.get(selector);
}
global.document={querySelector:element,querySelectorAll:()=>[],addEventListener(){}};
global.window={addEventListener(){}};
global.location={hash:"#sources"};
global.confirm=()=>true;
let status={state:"idle",running:false}, folder="", failAdd=false, failSync=false;
let addGate=null, nextId=10, pendingCallback;
const list=[];
function response(data,ok=true) {return {ok,status:ok?200:409,json:async()=>data}}
global.fetch=async (path,opts)=>{
  requests.push([path,opts.method,opts.body && JSON.parse(opts.body)]);
  if (path==="/api/sources" && opts.method==="GET") return response(list);
  if (path==="/api/sync/status") return response(status);
  if (path==="/api/sources" && opts.method==="POST") {
    if(addGate) await addGate;
    if(failAdd) return response({error:{message:"Ordner nicht erreichbar"}},false);
    const id=++nextId, body=JSON.parse(opts.body); list.push({id,path:body.path,image_count:0,reachable:true});
    return response({id});
  }
  if(path==="/api/sync" && opts.method==="POST") {
    if(failSync) return response({error:{message:"Es läuft bereits eine Synchronisation."}},false);
    status={state:"running",running:true,phase:"scanning",source_total:1,sources_completed:0,source_index:1,done:0,total:0,
      stats:{found:0,new:0,updated:0,skipped:0,failed:0,moved:0,missing:0,embedded:0,unreachable:[],warnings:[]}};
    return response(status);
  }
  throw Error(path);
};
vm.runInThisContext(fs.readFileSync(process.argv[1],"utf8").replace(/\nboot\(\);\s*$/,"\n"));
watchSync=(render,done)=>{pendingCallback=render;};
(async()=>{
  const root=element("#view");
  sessionInfo={local:true,admin:true};
  const prepare=()=>{element("#p").value="/synthetic/new";element("#source-kind").value="local";};
  await views.sources(root); prepare();
  assert(root.innerHTML.includes("Hinzufügen und synchronisieren"));
  assert(root.innerHTML.includes("Nur hinzufügen"));
  await element("#add").onclick();
  assert.equal(requests.filter(r=>r[0]==="/api/sync").length,0);
  assert(element("#toast").textContent.includes("später synchronisieren"));
  // Two rapid taps: only one add request and then only one sync, with returned source ID.
  prepare(); let release; addGate=new Promise(r=>release=r);
  const a=element("#add-sync").onclick();
  const b=element("#add").onclick(); await b;
  assert(element("#add-sync").disabled);
  assert(element("#add-status").textContent.includes("hinzugefügt"));
  release(); await a; addGate=null;
  assert.deepEqual(requests.filter(r=>r[0]==="/api/sync"),[["/api/sync","POST",{source_ids:[12]}]]);
  assert(root.innerHTML.includes("Eine Quelle ausgewählt"));
  assert(root.innerHTML.includes("Synchronisation läuft bereits"));
  assert(typeof pendingCallback==="function");
  // failed add never requests a sync; failed sync does not pretend the folder wasn't added.
  status={state:"idle",running:false}; await views.sources(root); prepare();
  failAdd=true; await element("#add-sync").onclick(); failAdd=false;
  assert(element("#toast").textContent.includes("nicht erreichbar"));
  assert.equal(requests.filter(r=>r[0]==="/api/sync").length,1);
  prepare(); failSync=true; await element("#add-sync").onclick(); failSync=false;
  assert(element("#toast").textContent.includes("Ordner hinzugefügt, Synchronisation nicht bestätigt"));
  assert.equal(list.length,3);
  assert.deepEqual(requests.filter(r=>r[0]==="/api/sync").at(-1)[2],{source_ids:[13]});
  clearTimeout(toastTimer);
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
    js = Path(__file__).resolve().parents[1] / "src/visual_atlas/static/app.js"
    result = subprocess.run(["node", "-e", script, str(js)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
