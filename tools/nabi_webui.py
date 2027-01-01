"""The chat page of tools/nabi_serve.py, served at / and /ui.

One self-contained document: no other files, no external hosts, so it works without a network. It uses
/v1/chat/completions and /metrics?format=json of the server it came from. Model output only
ever becomes text nodes, and the Content-Security-Policy allows just the one script and style below.
An API key is kept in sessionStorage, that is until the tab is closed.
"""
import base64
import hashlib

STYLE = r"""
:root {
  color-scheme: dark;
  --page: #111111; --surface: #191919; --raised: #232323; --line: #383838;
  --ink: #f2f2f0; --muted: #a9a8a3; --accent: #3987e5; --track: #1f3553; --good: #35a853; --bad: #ff8a80;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { height: 100%; margin: 0; }
body { display: flex; flex-direction: column; background: var(--page); color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
button, input, textarea { font: inherit; color: inherit; }
button { background: var(--raised); border: 1px solid var(--line); border-radius: 8px; padding: 6px 12px; cursor: pointer; }
button:hover { border-color: var(--muted); }
button:disabled { opacity: .5; cursor: default; }
button.primary { background: #1f65b8; border-color: #1f65b8; color: #fff; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
a { color: var(--accent); }

#bar { display: flex; flex-wrap: wrap; gap: 8px 28px; align-items: flex-start; padding: 10px 18px;
  background: var(--surface); border-bottom: 1px solid var(--line); }
#brand { min-width: 150px; max-width: 260px; }
#brand b { display: block; font-size: 17px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tile { min-width: 104px; }
.label, .note { color: var(--muted); font-size: 12px; }
.value { font-size: 19px; font-weight: 600; line-height: 1.3; }
.meter { width: 130px; height: 6px; margin: 4px 0; border-radius: 3px; background: var(--track); overflow: hidden; }
.meter div { height: 100%; width: 0; border-radius: 3px; background: var(--accent); }
#dot { display: inline-block; width: 8px; height: 8px; margin-right: 6px; border-radius: 50%; background: var(--muted); }
#dot.ok { background: var(--good); }
#dot.down { background: var(--bad); }
#actions { margin-left: auto; display: flex; gap: 8px; }

#keyrow { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 18px; background: var(--raised); }
#keyrow input { flex: 1; min-width: 180px; max-width: 420px; }
input[type=password], textarea { background: var(--page); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }

main { flex: 1; min-height: 0; display: flex; }
#chat { flex: 1; min-width: 0; display: flex; flex-direction: column; }
#log { flex: 1; overflow-y: auto; padding: 20px 18px; }
#log > * { max-width: 820px; margin: 0 auto 16px; }
#empty { color: var(--muted); text-align: center; padding-top: 12vh; }
.user { background: var(--raised); border-radius: 12px; padding: 10px 14px; }
.who { color: var(--muted); font-size: 12px; margin-bottom: 2px; }
.text { white-space: pre-wrap; overflow-wrap: anywhere; }
.error { color: var(--bad); }
code { font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.text code { background: var(--raised); border-radius: 4px; padding: 1px 4px; }
.block { position: relative; margin: 8px 0; white-space: normal; }
pre { margin: 0; padding: 12px 70px 12px 12px; overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; }
pre code, .text pre code { background: none; padding: 0; }
.block button { position: absolute; top: 6px; right: 6px; padding: 2px 8px; font-size: 12px; }
details.think { margin: 4px 0 10px; border-left: 2px solid var(--line); padding-left: 12px; color: var(--muted); }
details.think summary { cursor: pointer; }

#form { padding: 12px 18px 16px; border-top: 1px solid var(--line); background: var(--surface); }
#form > * { max-width: 820px; margin: 0 auto; }
#row { display: flex; gap: 8px; align-items: flex-end; }
#input { flex: 1; min-width: 0; resize: none; max-height: 200px; }
#settings { display: flex; flex-wrap: wrap; gap: 6px 20px; align-items: center; margin-bottom: 10px; font-size: 13px; }
#settings label { display: flex; gap: 8px; align-items: center; }
input[type=range], input[type=checkbox] { accent-color: var(--accent); }
#clear { margin-left: auto; padding: 3px 10px; }

#connect { width: 430px; overflow-y: auto; padding: 16px 18px; background: var(--surface); border-left: 1px solid var(--line); }
#connect h2 { margin: 0 0 8px; font-size: 17px; }
#connect h3 { margin: 18px 0 4px; font-size: 14px; }
#connect p { margin: 4px 0; font-size: 13px; color: var(--muted); }
@media (max-width: 860px) {
  #bar { gap: 6px 18px; padding: 8px 12px; }
  main { position: relative; }
  #connect { position: absolute; inset: 0; width: auto; border: 0; }
}
@media (max-width: 560px) {
  #bar { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 12px; }
  #brand, .tile { min-width: 0; }
  #actions { grid-area: 1 / 2; align-self: center; }
  #connect-button { font-size: 13px; padding: 6px 8px; }
  .tile { line-height: 1.3; overflow-wrap: anywhere; }
  .value { font-size: 17px; }
  .meter { max-width: 100%; }
}
"""

SCRIPT = r"""
"use strict";
const $ = id => document.getElementById(id);

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

/* ---- API key ---- */

let key = "";
try { key = sessionStorage.getItem("nabi-key") || ""; } catch (e) { /* storage is off: keep it in memory */ }

function setKey(value) {
  key = value;
  try {
    if (key) sessionStorage.setItem("nabi-key", key);
    else sessionStorage.removeItem("nabi-key");
  } catch (e) { /* as above */ }
}

function headers(more) {
  return key ? { ...more, Authorization: "Bearer " + key } : { ...more };
}

function askForKey() {
  setKey("");
  state("down", "needs the API key");
  if (!$("keyrow").hidden) return;
  $("keyrow").hidden = false;
  $("key").focus();
}

$("keyrow").addEventListener("submit", event => {
  event.preventDefault();
  setKey($("key").value.trim());
  $("key").value = "";
  $("keyrow").hidden = true;
  poll();
});

/* ---- text: only ever text nodes ---- */

async function copy(text, button) {
  let ok = false;
  try {
    await navigator.clipboard.writeText(text);
    ok = true;
  } catch (e) {  // plain http on another machine has no clipboard API
    const area = el("textarea");
    area.value = text;
    document.body.append(area);
    area.select();
    try { ok = document.execCommand("copy"); } catch (e) { /* clipboard unavailable */ }
    finally { area.remove(); }
  }
  button.textContent = ok ? "Copied" : "Failed";
  setTimeout(() => { button.textContent = "Copy"; }, 1200);
}

function codeBlock(text) {
  const box = el("div", "block"), pre = el("pre"), button = el("button", "", "Copy");
  pre.append(el("code", "", text));
  button.type = "button";
  button.addEventListener("click", () => copy(text, button));
  box.append(pre, button);
  return box;
}

/* Fenced code, `code` and **bold**. Everything else stays as the model wrote it. */
function render(target, text) {
  const parts = document.createDocumentFragment();
  let plain = [], code = null;
  const flush = () => {
    const s = plain.join("\n");
    plain = [];
    for (const piece of s.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
      if (/^`[^`]+`$/.test(piece)) parts.append(el("code", "", piece.slice(1, -1)));
      else if (/^\*\*[^*]+\*\*$/.test(piece)) parts.append(el("strong", "", piece.slice(2, -2)));
      else if (piece) parts.append(document.createTextNode(piece));
    }
  };
  for (const line of text.split("\n")) {
    if (code === null && /^\s*```[^`]*$/.test(line)) {
      flush();
      code = [];
    } else if (code !== null && /^\s*```\s*$/.test(line)) {
      parts.append(codeBlock(code.join("\n")));
      code = null;
    } else (code === null ? plain : code).push(line);
  }
  if (code !== null) parts.append(codeBlock(code.join("\n")));
  flush();
  target.replaceChildren(parts);
}

/* ---- telemetry ---- */

const show = (id, text) => { $(id).textContent = text; };
const seconds = s => s === null || s === undefined ? "–" : s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(2) + " s";
const count = n => n.toLocaleString("en-US");
const bytes = n => n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : Math.round(n / 1e6) + " MB";
let timer = 0, model = "";
let temperatureChanged = false, thinkingChanged = false;

function state(className, text) {
  $("dot").className = className;
  show("state", text);
}

function telemetry(m) {
  const busy = m.queue.active > 0;
  state("ok", m.backend + (busy ? " · generating" : " · idle") + (m.queue.depth ? " · " + m.queue.depth + " waiting" : ""));
  show("speed", m.tokens_per_second ? m.tokens_per_second.toFixed(1) + " tok/s" : "–");
  show("speed-note", busy ? "now" : m.tokens_per_second ? "last reply" : "no reply yet");
  show("ttft", seconds(m.ttft_seconds.last));
  show("ttft-note", "median " + seconds(m.ttft_seconds.p50));
  const kv = m.kv_tokens, percent = kv.capacity ? 100 * kv.used / kv.capacity : 0;
  show("kv", percent.toFixed(percent < 10 ? 1 : 0) + "%");
  show("kv-note", count(kv.used) + " of " + count(kv.capacity) + " tokens");
  $("kv-fill").style.width = percent + "%";
  $("kv-meter").setAttribute("aria-valuenow", percent.toFixed(1));
  const prefix = m.prefix_cache;
  show("prefix", prefix.lookups ? (100 * prefix.hit_rate).toFixed(0) + "%" : "–");
  show("prefix-note", prefix.lookups
    ? count(prefix.hits) + " hit · " + count(prefix.misses) + " miss · " + count(prefix.tokens_reused) + " tokens reused"
    : "no prompts yet");
  const pro = m.pro_kv;
  $("pro-kv-tile").hidden = !pro?.enabled;
  if (pro?.enabled) {
    const last = pro.restore_seconds.last;
    show("pro-kv-restore", last !== null && last < 0.001 ? "<1 ms" : seconds(last));
    show("pro-kv-note", pro.lookups
      ? (100 * pro.hit_rate).toFixed(1) + "% hits · " + count(pro.hits) + "/" + count(pro.lookups)
      : "no lookups yet");
  }
  const memory = m.memory_bytes;
  show("memory", bytes(memory.vram || memory.ram || memory.process_rss));
  show("memory-note", memory.vram ? "VRAM, engine" : memory.ram ? "RAM, engine" : "RAM, process");
  const gpus = m.gpu || [];
  $("gpu-tile").hidden = !gpus.length;
  if (gpus.length) {
    const g = gpus[0], notes = [];
    show("gpu", g.utilization_percent === null ? "–" : g.utilization_percent + "%");
    if (g.power_watts !== null) notes.push(Math.round(g.power_watts) + " W");
    if (g.temperature_c !== null) notes.push(g.temperature_c + " °C");
    if (g.memory_used_mib !== null && g.memory_total_mib !== null)
      notes.push((g.memory_used_mib / 1024).toFixed(1) + "/" + (g.memory_total_mib / 1024).toFixed(1) + " GiB");
    show("gpu-label", g.name + (gpus.length > 1 ? " +" + (gpus.length - 1) : ""));
    show("gpu-note", notes.join(" · "));
  }
  if (m.model !== model) {
    model = m.model;
    show("model", model);
    $("temperature").value = m.defaults.temperature;
    show("temperature-value", $("temperature").value);
    $("thinking").disabled = m.defaults.thinking === null;
    $("thinking").checked = Boolean(m.defaults.thinking);
    temperatureChanged = thinkingChanged = false;
    connect();
  }
}

async function poll() {
  clearTimeout(timer);
  try {
    if (!document.hidden) {
      const r = await fetch("/metrics?format=json", { headers: headers(), signal: AbortSignal.timeout(10000) });
      if (r.status === 401) {
        askForKey();
        return;  // goes on when there is a new key
      }
      if (!r.ok) throw new Error(r.status);
      telemetry(await r.json());
    }
  } catch (e) {
    state("down", "no connection");
  }
  clearTimeout(timer);
  timer = setTimeout(poll, 1500);
}

/* ---- chat ---- */

let history = [], running = null;

function addMessage(who, className) {
  $("empty").hidden = true;
  const box = el("div", className), text = el("div", "text");
  box.append(el("div", "who", who), text);
  $("log").append(box);
  return { box, text };
}

/* Follow the end, unless the reader has scrolled up. */
function follow(change) {
  const log = $("log"), atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  change();
  if (atEnd) log.scrollTop = log.scrollHeight;
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      if (!block.startsWith("data: ")) continue;  // a keep-alive comment
      const data = block.slice(6);
      if (data === "[DONE]") return;
      yield JSON.parse(data);
    }
  }
}

async function send(question) {
  const mine = history, controller = new AbortController();
  running = controller;
  $("send").hidden = true;
  $("stop").hidden = false;
  mine.push({ role: "user", content: question });
  const asked = addMessage("You", "user"), answer = addMessage(model || "Assistant", "assistant");
  asked.text.textContent = question;
  $("log").scrollTop = $("log").scrollHeight;
  const drawer = el("details", "think"), title = el("summary", "", "Thinking…"), thought = el("div", "text");
  drawer.append(title, thought);
  drawer.open = true;
  let touched = false, content = "", reasoning = "", note = "", failed = false, frame = 0;
  title.addEventListener("click", () => { touched = true; });

  const draw = () => {
    frame = 0;
    follow(() => {
      if (reasoning && !drawer.isConnected) answer.text.before(drawer);
      thought.textContent = reasoning;
      if (content && title.textContent !== "Thoughts") {
        title.textContent = "Thoughts";
        if (!touched) drawer.open = false;
      }
      render(answer.text, content);
    });
  };

  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", signal: controller.signal, headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ model, messages: mine, stream: true,
                             temperature: temperatureChanged ? Number($("temperature").value) : undefined,
                             enable_thinking: thinkingChanged ? $("thinking").checked : undefined }),
    });
    if (!r.ok) {
      if (r.status === 401) askForKey();
      const body = await r.json().catch(() => null);
      throw new Error(body && body.error && body.error.message || "HTTP " + r.status);
    }
    let ended = false;
    for await (const chunk of events(r)) {
      if (chunk.error) throw new Error(chunk.error.message);
      const choice = chunk.choices[0];
      if (!choice) continue;
      reasoning += choice.delta.reasoning_content || "";
      content += choice.delta.content || "";
      if (choice.finish_reason) ended = true;
      if (choice.finish_reason === "length") note = "Cut off: the token limit or the end of the context was reached.";
      if (!frame) frame = requestAnimationFrame(draw);
    }
    if (!ended) throw new Error("the connection was lost");
  } catch (e) {
    failed = !controller.signal.aborted;
    note = failed ? "Error: " + e.message : "Stopped.";
  }
  cancelAnimationFrame(frame);
  draw();
  title.textContent = "Thoughts";
  if (note) follow(() => answer.box.append(el("div", failed ? "note error" : "note", note)));
  if (content) mine.push({ role: "assistant", content });
  else {  // no answer: the question must not stay in the conversation, and can be sent again
    mine.pop();
    if (mine === history && !$("input").value) {
      $("input").value = question;
      grow();
    }
  }
  if (running === controller) {
    running = null;
    $("send").hidden = false;
    $("stop").hidden = true;
  }
}

function grow() {
  const input = $("input");
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight + 2, 200) + "px";
}

$("form").addEventListener("submit", event => {
  event.preventDefault();
  const question = $("input").value.trim();
  if (!question || running) return;
  $("input").value = "";
  grow();
  send(question);
});
$("input").addEventListener("input", grow);
$("input").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});
$("stop").addEventListener("click", () => { if (running) running.abort(); });
$("clear").addEventListener("click", () => {
  history = [];  // before the abort, so that a running reply does not come back
  if (running) running.abort();
  $("log").replaceChildren($("empty"));
  $("empty").hidden = false;
  $("input").focus();
});
$("temperature").addEventListener("input", () => {
  temperatureChanged = true;
  show("temperature-value", $("temperature").value);
});
$("thinking").addEventListener("change", () => { thinkingChanged = true; });

/* ---- connect your tools ---- */

function connect() {
  const base = location.origin, v1 = base + "/v1", name = JSON.stringify(model || "nabi");
  const apiKey = key ? "YOUR_NABI_API_KEY" : "not-needed", box = $("recipes");
  box.replaceChildren();
  const section = (title, texts, ...blocks) => {
    box.append(el("h3", "", title), ...texts.map(t => el("p", "", t)), ...blocks.map(codeBlock));
  };
  section("OpenAI-compatible URL", ["API key: " + (key ? "the server's key." : "none is set; if a client insists, enter anything.")], v1);
  section("Ollama-compatible URL", [], base);
  section("Open WebUI", ["Admin Settings → Connections. Add the first URL under OpenAI API, or the second under Ollama API.",
    "Open WebUI in Docker cannot reach 127.0.0.1 of this machine unless the container uses --network=host."], v1, base);
  section("Cursor", ["Settings → Models: turn on Override OpenAI Base URL and add the model by name.",
    "Cursor sends requests through its own servers, so it needs a public HTTPS address of this server, protected by an API key. A localhost URL does not work."],
    v1, model || "nabi");
  section("Continue", ["In config.yaml:"],
    "name: NaBi\nversion: 0.0.1\nschema: v1\nmodels:\n  - name: NaBi\n    provider: openai\n    model: " + name +
    "\n    apiBase: " + v1 + "\n    apiKey: " + apiKey + "\n    roles: [chat, edit]");
  section("Cline", ["API Provider: OpenAI Compatible, with this Base URL and model ID. Or choose Ollama, with the Ollama URL."], v1, model || "nabi");
  section("Python", ["With the openai package:"],
    "from openai import OpenAI\n\nclient = OpenAI(base_url=" + JSON.stringify(v1) + ", api_key=" + JSON.stringify(apiKey) +
    ")\nreply = client.chat.completions.create(\n    model=" + name +
    ",\n    messages=[{\"role\": \"user\", \"content\": \"Hello\"}],\n)\nprint(reply.choices[0].message.content)");
}

$("connect-button").addEventListener("click", () => {
  const panel = $("connect");
  panel.hidden = !panel.hidden;
  $("connect-button").setAttribute("aria-expanded", String(!panel.hidden));
  if (!panel.hidden) connect();
});
$("connect-close").addEventListener("click", () => $("connect-button").click());

document.addEventListener("visibilitychange", () => { if (!document.hidden && $("keyrow").hidden) poll(); });
poll();
"""

BODY = r"""
<header id="bar" aria-label="Live proof telemetry">
  <div id="brand"><b id="model">NaBi</b><span class="note"><span id="dot"></span><span id="state">connecting</span></span></div>
  <div class="tile"><div class="label">Speed</div><div class="value" id="speed">–</div><div class="note" id="speed-note"></div></div>
  <div class="tile"><div class="label">Time to first token</div><div class="value" id="ttft">–</div><div class="note" id="ttft-note"></div></div>
  <div class="tile"><div class="label">KV cache</div><div class="value" id="kv">–</div>
    <div class="meter" id="kv-meter" role="meter" aria-label="KV cache in use" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div id="kv-fill"></div></div>
    <div class="note" id="kv-note"></div></div>
  <div class="tile" title="Prompts that reused the KV cache of earlier turns, since startup">
    <div class="label">Prefix cache</div><div class="value" id="prefix">–</div><div class="note" id="prefix-note"></div></div>
  <div class="tile" id="pro-kv-tile" hidden title="Last successful vault restore and hit rate since startup">
    <div class="label">PRO-KV restore</div><div class="value" id="pro-kv-restore">–</div>
    <div class="note" id="pro-kv-note"></div></div>
  <div class="tile"><div class="label">Memory</div><div class="value" id="memory">–</div><div class="note" id="memory-note"></div></div>
  <div class="tile" id="gpu-tile" hidden><div class="label" id="gpu-label">GPU</div><div class="value" id="gpu">–</div><div class="note" id="gpu-note"></div></div>
  <div id="actions"><button type="button" id="connect-button" aria-expanded="false" aria-controls="connect">Connect Your Tools</button></div>
</header>
<form id="keyrow" hidden>
  <label for="key">This server needs its API key</label>
  <input id="key" type="password" autocomplete="off" pattern="[!-~]+" required>
  <button class="primary">Use key</button>
</form>
<main>
  <section id="chat" aria-label="Chat">
    <div id="log"><div id="empty">Ask something. This chat uses the model on this server.</div></div>
    <form id="form">
      <div id="settings">
        <label>Temperature <input id="temperature" type="range" min="0" max="2" step="0.01" value="0.6"><output id="temperature-value">0.6</output></label>
        <label><input id="thinking" type="checkbox" checked> Thinking</label>
        <button type="button" id="clear">Clear chat</button>
      </div>
      <div id="row">
        <textarea id="input" rows="1" aria-label="Message" placeholder="Message (Shift+Enter for a new line)" autofocus></textarea>
        <button class="primary" id="send">Send</button>
        <button type="button" id="stop" hidden>Stop</button>
      </div>
    </form>
  </section>
  <aside id="connect" aria-label="Connect Your Tools" hidden>
    <h2>Connect Your Tools</h2>
    <button type="button" id="connect-close">Close</button>
    <div id="recipes"></div>
  </aside>
</main>
"""


def source(text):
    """The CSP source that allows exactly this inline text."""
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


CSP = (f"default-src 'none'; script-src {source(SCRIPT)}; style-src {source(STYLE)}; connect-src 'self'; img-src data:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

PAGE = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NaBi</title>
<link rel="icon" href="data:,">
<style>{STYLE}</style>
</head>
<body>{BODY}<script>{SCRIPT}</script>
</body>
</html>
"""
