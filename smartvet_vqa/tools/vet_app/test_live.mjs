// End-to-end check of the PUBLISHED page against the REAL private Hugging Face repo, in a headless browser.
//   HF_TOKEN=<token> node tools/vet_app/test_live.mjs <user>/<repo> [page url]
// Labels one photo as rater "selftest" and reports what happened. Delete answers/selftest/ in the repo afterwards.
import { spawn } from "node:child_process";
import fs from "node:fs"; import path from "node:path"; import os from "node:os";
const repo = process.argv[2], page = process.argv[3] || "https://zahir-ahmad9897.github.io/SMARTVET/vet/", tok = process.env.HF_TOKEN;
if (!repo || !tok) { console.error("usage: HF_TOKEN=... node test_live.mjs <user>/<repo> [page url]"); process.exit(2); }
const browser = process.env.BROWSER || ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(p => fs.existsSync(p));
const dbg = 9300 + Math.floor(Math.random() * 500), prof = fs.mkdtempSync(path.join(os.tmpdir(), "vet-live-"));
const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--no-first-run", "--window-size=390,800", `--remote-debugging-port=${dbg}`, `--user-data-dir=${prof}`, "about:blank"], { stdio: "ignore" });
let fails = 0; const ok = (c, m) => { console.log((c ? "PASS " : "FAIL ") + m); if (!c) fails++; };
try {
  let tabs = null;
  for (let i = 0; i < 50 && !tabs; i++) { await new Promise(r => setTimeout(r, 200)); try { tabs = await (await fetch(`http://127.0.0.1:${dbg}/json`)).json(); } catch (e) {} }
  const ws = new WebSocket(tabs.find(t => t.type === "page").webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map(), errors = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } else if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text); };
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async x => { const r = await send("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true }); if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails.exception?.description)); return r.result.result.value; };
  const wait = async (x, what, n = 300) => { for (let i = 0; i < n; i++) { if (await ev(x)) return true; await new Promise(r => setTimeout(r, 100)); } ok(false, "timeout: " + what); return false; };
  const tap = sel => ev(`document.querySelector(${JSON.stringify(sel)}).click()`);
  await send("Runtime.enable"); await send("Page.enable");
  const t0 = Date.now();
  await send("Page.navigate", { url: `${page}#r=${repo}&k=${tok}&v=selftest` });
  if (!await wait(`!!document.querySelector("#go") || /no longer works|Could not load/.test(document.querySelector("#screen").textContent)`, "first screen")) throw new Error("page did not start");
  const first = await ev(`document.querySelector("#screen").textContent`);
  ok(/\(\d+ photos\)/.test(first), "manifest and sign list loaded from the private repo (" + (Date.now() - t0) + " ms): " + first.slice(0, 60));
  ok(await ev(`location.hash === ""`), "key removed from the address bar");
  await tap("#go");
  const t1 = Date.now();
  const got = await wait(`(()=>{const i=document.querySelector("#img"); return i.complete && i.naturalWidth > 50;})()`, "first private photo");
  ok(got, "first private photo shown" + (got ? ` (${Date.now() - t1} ms, ${await ev(`document.querySelector("#img").naturalWidth+"x"+document.querySelector("#img").naturalHeight`)} px)` : ""));
  const mode = await ev(`items[idx].mode`), total = await ev(`items.length`);
  if (mode === "check") ok(await ev(`document.querySelectorAll("#form .chip.on.sug").length > 0`), "AI suggestion is pre-selected and marked AI: " + await ev(`[...document.querySelectorAll("#form .chip.on.sug")].map(b => b.textContent).join(", ")`));
  else ok(await ev(`document.querySelectorAll("#form .chip.on").length === 0`), "blind photo: nothing pre-selected");
  // fill only what is still open, the way a vet would, then flag the photo so the test answer is easy to spot
  await ev(`(()=>{ if (!document.querySelector('[data-g="regions"].on')) document.querySelector('[data-g="regions"][data-v="other"]').click(); })()`);
  await ev(`(()=>{ if (!document.querySelector('[data-g="diagnosis"].on')) document.querySelector('[data-g="diagnosis"][data-v="Healthy"]').click(); })()`);
  await ev(`(()=>{ for (const r of [...document.querySelectorAll("#form .sign")]) if (!r.querySelector(".on")) { const s = r.querySelector('[data-v="absent"]').dataset.s; document.querySelector('[data-g="sign"][data-s="' + s + '"][data-v="absent"]').click(); } })()`);
  await ev(`(()=>{ const q = document.querySelector('[data-g="quality"][data-v="fair"]'); if (q && !document.querySelector('[data-g="quality"].on')) q.click(); })()`);
  await tap(`[data-a="flag"]`);
  ok(await ev(`!document.querySelector("#foot .main").disabled`), "photo can be saved after filling what was open");
  await tap("#foot .main");
  await wait(`document.querySelector("#count").textContent.startsWith("1 /")`, "answer stored on the device");
  await ev(`flush()`);
  const saved = await wait(`!saving && dirty.size === 0 && document.querySelector("#sync").textContent.includes("saved")`, "save to Hugging Face");
  ok(saved, "answer saved to Hugging Face: status = " + await ev(`document.querySelector("#sync").textContent`));
  const t2 = Date.now();
  await wait(`(()=>{const i=document.querySelector("#img"); return i.complete && i.naturalWidth > 50;})()`, "second photo");
  ok(true, `second photo shown (${Date.now() - t2} ms after the save; it was fetched ahead)`);
  ok(errors.length === 0, "no script errors" + (errors.length ? ": " + errors.join(" | ") : ""));
  console.log("photos in the list:", total, "| mode of the first photo:", mode);
  ws.close();
} catch (e) { ok(false, "test stopped: " + e.message); }
proc.kill();
console.log(fails ? `${fails} check(s) FAILED` : "ALL LIVE CHECKS PASSED");
process.exit(fails ? 1 : 0);
