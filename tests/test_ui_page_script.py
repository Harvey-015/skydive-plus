"""The panel page's own script, run by node against a stand-in for the browser."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "skydive_plus" / "ui" / "static" / "index.html"

BROWSER = """
const els = {};
const element = () => ({dataset: {}, value: "", replaceChildren() {}});
globalThis.document = {getElementById: (id) => els[id] ??= element(), querySelectorAll: () => [],
                       createElement: element, activeElement: null};
globalThis.setInterval = globalThis.setTimeout = () => 0;
let server = {mode: "sync", selection: {arm: "franka", scene: "tabletop_pick"}};
globalThis.fetch = async (url) => ({ok: true, json: async () => url === "/api/options" ? {} : structuredClone(server)});
"""

CHECK = """
(async () => {
  const seen = [], look = () => seen.push(["run-mode", "mod-arm", "mod-scene"].map(id => $(id).value));
  await loadOptions();
  await poll(); look();                                        // shows what the server uses
  $("run-mode").value = "realtime"; $("mod-arm").value = "ur5e";   // filled in by a program: no focus
  await poll(); await poll(); look();                          // not sent yet: kept
  server = {mode: "realtime", selection: {arm: "ur5e", scene: "tabletop_pick"}};
  await poll(); look();                                        // sent
  server = {mode: "sync", selection: {arm: "piper", scene: "tabletop_sort"}};
  await poll(); look();                                        // changed elsewhere: followed
  console.log(JSON.stringify(seen));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_refresh_keeps_choices_that_are_not_sent_yet(tmp_path):
    script = re.search(r"<script>(.*)</script>", PAGE.read_text(encoding="utf-8"), re.S).group(1)
    js = tmp_path / "page.js"
    js.write_text(BROWSER + script + CHECK, encoding="utf-8")
    out = subprocess.run(["node", str(js)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [["sync", "franka", "tabletop_pick"], ["realtime", "ur5e", "tabletop_pick"],
                                      ["realtime", "ur5e", "tabletop_pick"], ["sync", "piper", "tabletop_sort"]]
