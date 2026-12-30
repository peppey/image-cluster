"""Run the actual picture detail button handler in a synthetic DOM."""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed")
def test_picture_detail_native_button_keyboard_and_error():
    script = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const elements = new Map(), requests = [], listeners = {};
function element(selector) {
  if (!elements.has(selector)) elements.set(selector, {
    hidden: true, innerHTML: "", textContent: "", disabled: false,
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute() {}, querySelector: element, querySelectorAll: () => [], focus() {},
  });
  return elements.get(selector);
}
global.document = { querySelector: element, querySelectorAll: () => [],
  addEventListener(name, fn) { listeners[name] = fn; } };
global.window = { addEventListener() {} };
global.location = { hash: "" };
let failure = false;
global.fetch = async (path, opts) => {
  requests.push([path, opts]);
  return {ok: !failure, status: 400, json: async () => ({error:{message:"Datei nicht verfügbar"}})};
};
vm.runInThisContext(fs.readFileSync(process.argv[1], "utf8").replace(/\nboot\(\);\s*$/, "\n"));
(async () => {
  lb = {items:[{id:17, filename:"Bild.jpg", path:"/synthetic/Bild.jpg", width:40, height:30}], i:0};
  sessionInfo = {local:true, admin:true, reveal_location:true};
  showLb();
  assert(element("#lb-info").innerHTML.includes('<button type="button" class="secondary" id="lb-reveal-location">Speicherort öffnen</button>'));
  const button = element("#lb-reveal-location");
  // Native HTML button provides Enter/Space activation. Confirm global lightbox key handler
  // does not reinterpret a key intended for that button.
  element("#lightbox").hidden = false;
  listeners.keydown({ key:"Enter", target: {closest:() => button} });
  await button.onclick();
  assert.equal(requests[0][0], "/api/images/17/reveal-location");
  assert.equal(requests[0][1].method, "POST");
  assert.equal(requests[0][1].body, undefined);
  assert(!button.disabled);
  failure = true;
  await button.onclick();
  assert.equal(element("#toast").textContent, "Datei nicht verfügbar");
  assert(!button.disabled);
  for (const session of [{local:false, admin:true, reveal_location:true},
      {local:true, admin:false, reveal_location:true}, {local:true, admin:true}]) {
    sessionInfo = session;
    showLb();
    assert(!element("#lb-info").innerHTML.includes("lb-reveal-location"));
  }
  clearTimeout(toastTimer);
})().catch(err => {console.error(err); process.exitCode = 1;});
"""
    js = Path(__file__).resolve().parents[1] / "src/visual_atlas/static/app.js"
    result = subprocess.run(["node", "-e", script, str(js)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
