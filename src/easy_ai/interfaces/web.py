"""单页 Web UI：聊天 + 最近 trace。不打包前端工程，一个字符串搞定。

它是调试面板，不是产品界面：
- 不走流式（够用，且避免页面里再写一套 SSE 解析）；
- trace 只读最近 N 条，链接到 ``/v1/traces``；
- 不做鉴权逻辑，token 由用户在输入框填，存在 sessionStorage。
"""
from __future__ import annotations

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>peasy-ai</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif; margin: 0; padding: 24px; max-width: 920px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .muted { opacity: .65; font-size: 12px; }
  fieldset { border: 1px solid rgba(127,127,127,.35); border-radius: 8px; margin: 16px 0; padding: 12px; }
  legend { font-size: 12px; opacity: .7; padding: 0 6px; }
  textarea { width: 100%; min-height: 84px; font: inherit; padding: 8px; box-sizing: border-box; }
  input, button { font: inherit; padding: 6px 10px; }
  button { cursor: pointer; }
  pre { white-space: pre-wrap; word-break: break-word; background: rgba(127,127,127,.12); padding: 10px; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid rgba(127,127,127,.25); }
</style>
</head>
<body>
<h1>peasy-ai</h1>
<div class="muted">本地调试面板 · <a href="/v1/models">/v1/models</a> · <a href="/v1/traces">/v1/traces</a> · <a href="/health">/health</a></div>

<fieldset>
  <legend>聊天（POST /v1/chat/completions）</legend>
  <input id="token" placeholder="Bearer token（未启用鉴权可留空）" style="width:100%;box-sizing:border-box;margin-bottom:8px">
  <textarea id="prompt">用一句话解释什么是契约优先。</textarea>
  <div style="margin-top:8px"><button id="send">发送</button></div>
  <pre id="reply">（未发送）</pre>
</fieldset>

<fieldset>
  <legend>最近 trace</legend>
  <table><thead><tr><th>trace</th><th>span</th><th>kind</th><th>ms</th></tr></thead><tbody id="traces"></tbody></table>
</fieldset>

<script>
const $ = (id) => document.getElementById(id);
function headers() {
  const token = $("token").value.trim();
  return token ? { "Content-Type": "application/json", "Authorization": "Bearer " + token }
               : { "Content-Type": "application/json" };
}
$("send").onclick = async () => {
  $("reply").textContent = "…";
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST", headers: headers(),
      body: JSON.stringify({ model: "", messages: [{ role: "user", content: $("prompt").value }] })
    });
    const data = await res.json();
    $("reply").textContent = res.ok
      ? (data.choices?.[0]?.message?.content || JSON.stringify(data))
      : JSON.stringify(data, null, 2);
  } catch (err) {
    $("reply").textContent = "请求失败：" + err;
  }
};
async function loadTraces() {
  try {
    const res = await fetch("/v1/traces?limit=20", { headers: headers() });
    const data = await res.json();
    const rows = (data.spans || []).map(s =>
      `<tr><td>${(s.trace_id||"").slice(0,8)}</td><td>${s.name||""}</td><td>${s.kind||""}</td><td>${s.duration_ms??""}</td></tr>`
    ).join("");
    $("traces").innerHTML = rows || `<tr><td colspan="4" class="muted">暂无 span（features.telemetry=false）</td></tr>`;
  } catch (err) {
    $("traces").innerHTML = `<tr><td colspan="4">读取失败：${err}</td></tr>`;
  }
}
loadTraces();
</script>
</body>
</html>
"""


def index_html() -> str:
    return INDEX_HTML


__all__ = ["INDEX_HTML", "index_html"]
