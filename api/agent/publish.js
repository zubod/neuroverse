import { createHmac, timingSafeEqual } from "node:crypto";
import vm from "node:vm";

const COOKIE = "nv_agent_session";
const BRANCH = "agent/self-improvement";
const FILE_PATH = "experiments/agent-experiment.js";
const MAX_BYTES = 16 * 1024;

function send(res, status, body) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(body));
}
function safeEqual(a, b) {
  const left = Buffer.from(String(a));
  const right = Buffer.from(String(b));
  return left.length === right.length && timingSafeEqual(left, right);
}
function signature(payload, secret) {
  return createHmac("sha256", secret).update(payload).digest("base64url");
}
function isAuthenticated(req, secret) {
  const raw = req.headers.cookie || "";
  const item = raw.split(";").map(x => x.trim()).find(x => x.startsWith(COOKIE + "="));
  if (!item) return false;
  let value = "";
  try { value = decodeURIComponent(item.slice(COOKIE.length + 1)); } catch { return false; }
  const dot = value.lastIndexOf(".");
  if (dot < 1) return false;
  const payload = value.slice(0, dot);
  if (!safeEqual(value.slice(dot + 1), signature(payload, secret))) return false;
  const expires = Number(payload);
  return Number.isSafeInteger(expires) && expires > Math.floor(Date.now() / 1000);
}
function sameOrigin(req) {
  const origin = req.headers.origin;
  const host = req.headers.host;
  if (!origin || !host) return false;
  try {
    const parsed = new URL(origin);
    return parsed.host === host && parsed.protocol === "https:";
  } catch { return false; }
}
function validateAndRun(source) {
  if (typeof source !== "string" || Buffer.byteLength(source, "utf8") < 20 || Buffer.byteLength(source, "utf8") > MAX_BYTES) {
    throw new Error("Код должен занимать от 20 байт до 16 КБ.");
  }
  if (/<\/?script\b|\b(import|require|process|globalThis|global|module|exports|fetch|XMLHttpRequest|WebSocket|localStorage|sessionStorage|document|window|eval|Function|setTimeout|setInterval|Worker|WebAssembly)\b/i.test(source)) {
    throw new Error("Код содержит запрещённую конструкцию.");
  }
  if (!/^\s*export\s+function\s+assessImprovement\s*\(/m.test(source)) {
    throw new Error("Нужна экспортируемая функция assessImprovement(input = {}).");
  }
  if (/^\s*export\s+(?!function\s+assessImprovement\b)/m.test(source) || /^\s*import\s/m.test(source)) {
    throw new Error("Разрешён только один экспорт assessImprovement; импорты запрещены.");
  }
  const executable = source.replace(/^\s*export\s+(?=function\s+assessImprovement\b)/m, "");
  const sandbox = Object.create(null);
  vm.runInNewContext(executable, sandbox, { timeout: 100 });
  const result = vm.runInNewContext("assessImprovement({goal:'self-improvement', memory:[]})", sandbox, { timeout: 100 });
  if (!result || result.status !== "ready-for-review" || !Array.isArray(result.checks) || typeof result.recommendation !== "string") {
    throw new Error("Тест assessImprovement не прошёл: ожидался ready-for-review, checks и recommendation.");
  }
  const json = JSON.stringify(result);
  if (!json || json.length > 8000) throw new Error("Результат теста некорректен или слишком велик.");
  return result;
}
export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return send(res, 405, { ok: false, error: "Method not allowed." });
  }
  if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
  const authSecret = process.env.AGENT_PUBLISH_SECRET;
  const githubToken = process.env.GH_AUTO_PUBLISH_TOKEN;
  if (!authSecret || !githubToken) return send(res, 503, { ok: false, error: "Server secrets are not configured." });
  if (!isAuthenticated(req, authSecret)) return send(res, 401, { ok: false, error: "Authentication required." });
  try {
    const source = req.body && req.body.code;
    const testResult = validateAndRun(source);
    const apiUrl = "https://api.github.com/repos/zubod/neuroverse/contents/" + FILE_PATH;
    const headers = {
      "Accept": "application/vnd.github+json",
      "Authorization": "Bearer " + githubToken,
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "NEUROVERSE-Agent-Publisher"
    };
    const existing = await fetch(apiUrl + "?ref=" + encodeURIComponent(BRANCH), { headers });
    let sha;
    if (existing.status === 200) {
      sha = (await existing.json()).sha;
    } else if (existing.status !== 404) {
      const detail = await existing.text();
      return send(res, 502, { ok: false, error: "GitHub read failed.", detail: detail.slice(0, 300) });
    }
    const body = {
      message: "NEURO CORE: save tested experiment",
      content: Buffer.from(source, "utf8").toString("base64"),
      branch: BRANCH
    };
    if (sha) body.sha = sha;
    const saved = await fetch(apiUrl, {
      method: "PUT",
      headers: { ...headers, "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    const data = await saved.json().catch(() => ({}));
    if (!saved.ok) return send(res, 502, { ok: false, error: "GitHub write failed.", detail: data.message || saved.statusText });
    return send(res, 200, {
      ok: true, branch: BRANCH, path: FILE_PATH,
      commit: data.commit && data.commit.sha,
      url: data.content && data.content.html_url,
      test: testResult
    });
  } catch (error) {
    return send(res, 400, { ok: false, error: error && error.message ? error.message : "Validation failed." });
  }
}