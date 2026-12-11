// Smoke test of the vet page in a real headless browser (Edge or Chrome), with made-up photos and a fake Hugging Face.
//   node tools/vet_app/test_smoke.mjs            (set BROWSER=<path to msedge.exe / chrome> if it is not found)
// Checks: the key leaves the address bar, part 1 (blind) cannot be saved until every answer is tapped, reject,
// AI-suggested photos (pre-selected, editable, open answers still required), and the save request sent to Hugging Face.
// Second part (rater vetB, link with &b=2, small batch settings): only the batch photos are shown, Skip, the skipped list.
import { spawn } from "node:child_process";
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import os from "node:os";
import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const browser = process.env.BROWSER || ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(p => fs.existsSync(p));
if (!browser) { console.error("no browser found; set BROWSER"); process.exit(2); }
const cfg = fs.readFileSync(path.join(here, "config.json"), "utf8");
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const manifest = JSON.stringify({ version: 3, items: [
  { n: 0, id: "a", img: "img/a.jpg", mode: "blind" }, { n: 1, id: "b", img: "img/b.jpg", mode: "blind" },
  { n: 2, id: "c", img: "img/c.jpg", mode: "check", ai: { diagnosis: "LSD", regions: ["skin"], quality: "", signs: { skin_nodules: "present", skin_crusts_scabs: "absent", skin_ulcer_necrosis: "absent", hair_loss: "absent" } } },
  { n: 3, id: "d", img: "img/d.jpg", mode: "check", ai: { diagnosis: "FMD", regions: ["mouth"], quality: "good", signs: { mouth_vesicles: "present", mouth_erosions: "present", drooling_saliva: "absent", nasal_discharge: "absent" } } }] });
const server = http.createServer((q, s) => {
  const u = q.url.split("?")[0];
  if (u === "/pack/config.json") return s.end(cfg);
  if (u === "/pack2/config.json") return s.end(JSON.stringify({ ...JSON.parse(cfg), batch: { size: 3, shared: 1, shared_pool: 2 } }));
  if (u === "/pack/manifest.json" || u === "/pack2/manifest.json") return s.end(manifest);
  if (u.startsWith("/pack/img/") || u.startsWith("/pack2/img/")) { s.setHeader("Content-Type", "image/png"); return s.end(png); }
  const f = path.join(here, u.replace(/^\/app\//, "") || "index.html");
  if (u.startsWith("/app/") && fs.existsSync(f)) { s.setHeader("Content-Type", f.endsWith(".html") ? "text/html" : f.endsWith(".js") ? "text/javascript" : "application/octet-stream"); return s.end(fs.readFileSync(f)); }
  s.statusCode = 404; s.end("no");
});
await new Promise(r => server.listen(0, "127.0.0.1", r));
const port = server.address().port, dbg = 9300 + Math.floor(Math.random() * 500);
const prof = fs.mkdtempSync(path.join(os.tmpdir(), "vet-smoke-"));
const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${dbg}`, `--user-data-dir=${prof}`, "about:blank"], { stdio: "ignore" });
let fails = 0; const ok = (c, m) => { console.log((c ? "PASS " : "FAIL ") + m); if (!c) fails++; };
try {
  let tabs = null;
  for (let i = 0; i < 50 && !tabs; i++) { await new Promise(r => setTimeout(r, 200)); try { tabs = await (await fetch(`http://127.0.0.1:${dbg}/json`)).json(); } catch (e) {} }
  const ws = new WebSocket(tabs.find(t => t.type === "page").webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map(), errors = [];
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } else if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text); };
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async x => { const r = await send("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true }); if (r.result.exceptionDetails) throw new Error(x + " -> " + JSON.stringify(r.result.exceptionDetails.exception?.description)); return r.result.result.value; };
  const wait = async (x, what) => { for (let i = 0; i < 60; i++) { if (await ev(x)) return true; await new Promise(r => setTimeout(r, 100)); } ok(false, "timeout: " + what); return false; };
  const tap = sel => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)}); if(!e) throw new Error("missing ${sel.replace(/"/g, "'")}"); e.click(); return true;})()`);
  const main = () => ev(`(()=>{const b=document.querySelector("#foot .main"); return b ? (b.disabled?"off:":"on:")+b.textContent : "none";})()`);
  await send("Runtime.enable"); await send("Page.enable");
  await send("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.__commits = []; const of = window.fetch.bind(window);
    window.fetch = (u, o) => { u = String(u);
      if (u.startsWith("https://huggingface.co/api/datasets/t/r2/commit/main")) { window.__commits.push({ body: o.body, auth: o.headers.Authorization }); return Promise.resolve(new Response("{}", { status: 200 })); }
      if (u.startsWith("https://huggingface.co/api/datasets/t/r2/tree/")) return Promise.resolve(new Response("[]", { status: 404 }));
      if (u.startsWith("https://huggingface.co/datasets/t/r2/resolve/main/")) return of(u.replace("https://huggingface.co/datasets/t/r2/resolve/main/", location.origin + "/pack2/"), { cache: "no-store" });
      if (u.startsWith("https://huggingface.co/api/datasets/t/r/commit/main")) { window.__commits.push({ body: o.body, auth: o.headers.Authorization }); return Promise.resolve(new Response("{}", { status: 200 })); }
      if (u.startsWith("https://huggingface.co/api/datasets/t/r/tree/")) return Promise.resolve(new Response("[]", { status: 404 }));
      if (u.startsWith("https://huggingface.co/datasets/t/r/resolve/main/")) return of(u.replace("https://huggingface.co/datasets/t/r/resolve/main/", location.origin + "/pack/"), { cache: "no-store" });
      return of(u, o); };` });
  await send("Page.navigate", { url: `http://127.0.0.1:${port}/app/index.html#r=t/r&k=hf_TESTKEY&v=vetA` });
  await wait(`!!document.querySelector("#go")`, "part 1 intro");
  ok(await ev(`location.hash === "" && !location.href.includes("hf_TESTKEY")`), "key removed from the address bar");
  ok((await ev(`document.querySelector("#screen").textContent`)).includes("No AI answer is shown"), "part 1 intro says no AI is shown");
  await tap("#go"); await wait(`!document.querySelector("#form").classList.contains("hide")`, "form shown");
  ok(!(await ev(`document.querySelector("#form").textContent`)).includes("AI answer"), "blind photo shows no AI answer");
  ok((await main()).startsWith("off:"), "save is disabled before any answer");
  ok(await ev(`document.querySelectorAll("#form .chip.on").length === 0`), "nothing is pre-selected");
  await tap(`[data-g="regions"][data-v="skin"]`); await tap(`[data-g="diagnosis"][data-v="LSD"]`);
  ok((await main()).includes("5 signs"), "asks for the 5 skin signs only");
  for (const s of ["skin_nodules", "skin_crusts_scabs", "skin_ulcer_necrosis", "hair_loss", "swollen_lymph_nodes"]) await tap(`[data-g="sign"][data-s="${s}"][data-v="${s === "skin_nodules" ? "present" : "absent"}"]`);
  ok((await main()).includes("photo quality"), "still asks for the photo quality");
  await tap(`[data-g="quality"][data-v="fair"]`);
  ok((await main()).startsWith("on:"), "save is enabled when everything is answered");
  await tap("#foot .main"); await wait(`document.querySelector("#count").textContent.startsWith("1 /")`, "first photo saved");
  await tap(`[data-g="reject"][data-v="not_cattle"]`); ok((await main()).includes("not usable"), "reject enables save"); await tap("#foot .main");
  await wait(`!!document.querySelector("#go")`, "AI review intro");
  ok((await ev(`document.querySelector("#screen").textContent`)).includes("wrong on purpose"), "intro says that some suggestions are wrong on purpose");
  await tap("#go"); await wait(`!!document.querySelector("#form .note")`, "AI photo shown");
  ok(await ev(`document.querySelector('[data-g="diagnosis"][data-v="LSD"]').className.includes("on") && document.querySelector('[data-g="diagnosis"][data-v="LSD"]').className.includes("sug")`), "AI diagnosis is pre-selected and marked AI");
  ok(await ev(`document.querySelector('[data-g="sign"][data-s="skin_nodules"][data-v="present"]').className.includes("on")`), "AI signs are pre-selected");
  ok((await main()).includes("1 sign"), "a sign the AI left open must still be tapped");
  await tap(`[data-g="sign"][data-s="swollen_lymph_nodes"][data-v="absent"]`);
  ok((await main()).includes("photo quality"), "photo quality is not pre-filled when the AI has none");
  await tap(`[data-g="quality"][data-v="fair"]`); await tap("#foot .main");
  await wait(`document.querySelector("#count").textContent.startsWith("3 /")`, "accepted suggestion saved");
  ok((await main()).startsWith("on:"), "a complete AI suggestion can be saved with one tap");
  await tap(`[data-g="diagnosis"][data-v="Healthy"]`); await tap("#foot .main");
  await wait(`document.querySelector("#screen").textContent.includes("All photos are done")`, "end screen");
  await ev(`flush()`); await wait(`window.__commits.length > 0 && !saving`, "save request sent");
  const d = await ev(`(()=>{ const c = window.__commits[window.__commits.length-1]; const lines = c.body.split("\\n").map(JSON.parse);
    const f = lines.find(l => l.key === "file"); return { auth: c.auth, path: f.value.path, ans: JSON.parse(atob(f.value.content)), sync: document.querySelector("#sync").textContent }; })()`);
  ok(d.auth === "Bearer hf_TESTKEY", "save request carries the key");
  ok(d.path === "answers/vetA/c000.json", "answers go to answers/<rater>/c000.json");
  ok(d.ans.a.action === "labelled" && d.ans.a.signs.skin_nodules === "present" && d.ans.a.regions[0] === "skin" && d.ans.a.mv === 3, "blind answer stored");
  ok(d.ans.b.action === "rejected" && d.ans.b.reject === "not_cattle" && !d.ans.b.diagnosis, "rejected photo stored without labels");
  ok(d.ans.c.action === "confirmed" && d.ans.c.diagnosis === "LSD" && d.ans.c.quality === "fair" && d.ans.c.signs.swollen_lymph_nodes === "absent", "accepted AI suggestion stored as confirmed, plus the answers the vet added");
  ok(d.ans.d.action === "edited" && d.ans.d.diagnosis === "Healthy" && d.ans.d.signs.mouth_vesicles === "present", "changed AI suggestion stored as edited");
  ok(d.sync.includes("saved"), "status shows saved");
  // ---- batch 2 of size 3 with 1 shared photo: shared = a, own photos of batch 2 = d  ->  the vet sees a and d only
  await send("Page.navigate", { url: `http://127.0.0.1:${port}/app/index.html?part=2#r=t/r2&k=hf_TESTKEY&v=vetB&b=2` });
  await wait(`!!document.querySelector("#go")`, "batch: intro");
  ok((await ev(`document.querySelector("#screen").textContent`)).includes("Skip"), "intro explains Skip");
  ok(await ev(`document.querySelector("#count").textContent === "0 / 2" && items.map(x => x.id).join("") === "ad"`), "batch 2 shows the shared photo and its own photo only (0 / 2)");
  await tap("#go"); await wait(`!document.querySelector("#form").classList.contains("hide")`, "batch: form shown");
  ok((await main()).startsWith("off:"), "batch: save is disabled before any answer");
  await tap(`#foot [data-a="skip"]`); await wait(`!!document.querySelector("#go")`, "skip moves to the next photo");
  ok(await ev(`document.querySelector("#count").textContent === "0 / 2"`), "a skipped photo is not counted as answered");
  await ev(`flush()`); await wait(`window.__commits.length > 0 && !saving`, "skip sent");
  const k1 = await ev(`JSON.parse(atob(window.__commits[window.__commits.length-1].body.split("\\n").map(JSON.parse).find(l => l.key === "file").value.content))`);
  ok(k1.a.action === "skipped" && !k1.a.diagnosis && k1.a.b === 2, "skipped photo stored as skipped, without labels, with the batch number");
  await tap("#go"); await wait(`!!document.querySelector("#form .note")`, "batch: AI photo shown");
  await tap("#foot .main");
  await wait(`document.querySelector("#screen").textContent.includes("Skipped photos: 1")`, "end screen lists the skipped photo");
  await tap("#sk"); await wait(`document.querySelector("#part").textContent.includes("skipped")`, "skipped photo opens again");
  ok(await ev(`document.querySelectorAll("#form .chip.on").length === 0`), "skipped photo opens empty");
  await tap(`[data-g="reject"][data-v="unreadable"]`); await tap("#foot .main");
  await wait(`document.querySelector("#screen").textContent.includes("No more skipped photos")`, "skipped list is empty after the answer");
  ok(await ev(`document.querySelector("#count").textContent === "2 / 2"`), "both photos of the batch are answered (2 / 2)");
  await ev(`flush()`); await wait(`!saving && dirty.size === 0`, "batch answers sent");
  const k2 = await ev(`(()=>{ const c = window.__commits[window.__commits.length-1]; const f = c.body.split("\\n").map(JSON.parse).find(l => l.key === "file"); return { path: f.value.path, ans: JSON.parse(atob(f.value.content)) }; })()`);
  ok(k2.path === "answers/vetB/c000.json" && k2.ans.a.action === "rejected" && k2.ans.d.action === "confirmed" && k2.ans.d.b === 2, "batch answers stored under the second vet");
  ok(errors.length === 0, "no script errors" + (errors.length ? ": " + errors.join(" | ") : ""));
  fs.writeFileSync(path.join(prof, "answers.json"), JSON.stringify(d.ans));
  if (process.env.KEEP) { fs.mkdirSync(process.env.KEEP + "/answers/vetA", { recursive: true }); fs.writeFileSync(process.env.KEEP + "/answers/vetA/c000.json", JSON.stringify(d.ans)); fs.writeFileSync(process.env.KEEP + "/config.json", cfg); fs.writeFileSync(process.env.KEEP + "/manifest.json", manifest); }
  ws.close();
} catch (e) { ok(false, "test crashed: " + e.message); }
proc.kill(); server.close();
console.log(fails ? `${fails} check(s) FAILED` : "ALL CHECKS PASSED");
process.exit(fails ? 1 : 0);
