import { createHash, createHmac, timingSafeEqual } from "node:crypto";
import vm from "node:vm";

const COOKIE = "nv_agent_session";
const OWNER = "zubod";
const REPO = "neuroverse";
const TARGET_BRANCH = "main";
const INDEX_PATH = "index.html";
const BACKUP_DIR = "backups/self-repair";
const MAX_HTML_BYTES = 180 * 1024;
const MAX_PATCHES = 8;

function send(res, status, body) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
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
function validateHtml(html) {
  if (typeof html !== "string" || Buffer.byteLength(html, "utf8") < 1000 || Buffer.byteLength(html, "utf8") > MAX_HTML_BYTES) {
    throw new Error("Кандидат index.html должен занимать от 1 КБ до 180 КБ.");
  }
  if (!/<!doctype html/i.test(html) || !/<html\b/i.test(html) || !/<\/html\s*>/i.test(html)) {
    throw new Error("Кандидат не является полным HTML-документом.");
  }
  for (const marker of ["NEUROVERSE", "NEURO CORE", "id=\"corePage\""]) {
    if (!html.includes(marker)) throw new Error("Не найден обязательный маркер приложения: " + marker);
  }
  const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi)];
  if (!scripts.length) throw new Error("В документе не найден встроенный JavaScript.");
  for (const match of scripts) {
    const attrs = match[1] || "";
    const source = match[2] || "";
    if (/\bsrc\s*=/i.test(attrs) || /\btype\s*=\s*["']module["']/i.test(attrs)) continue;
    new vm.Script(source, { filename: "index.html:inline-script" });
  }
  return { html: "valid", inlineScripts: scripts.length, syntax: "valid" };
}
function githubHeaders(token) {
  return {
    "Accept": "application/vnd.github+json",
    "Authorization": "Bearer " + token,
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "NEUROVERSE-Self-Repair"
  };
}
async function githubJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.message || response.statusText || "GitHub API error");
    error.status = response.status;
    throw error;
  }
  return data;
}
async function getMainIndex(headers) {
  const url = "https://api.github.com/repos/" + OWNER + "/" + REPO + "/contents/" + INDEX_PATH + "?ref=" + TARGET_BRANCH;
  const data = await githubJson(url, { headers });
  const html = Buffer.from(data.content || "", "base64").toString("utf8");
  if (!html) throw new Error("GitHub вернул пустой основной index.html.");
  return { html, sha: data.sha };
}
async function putFile(path, content, message, headers, sha) {
  const url = "https://api.github.com/repos/" + OWNER + "/" + REPO + "/contents/" + path;
  const body = {
    message,
    content: Buffer.from(content, "utf8").toString("base64"),
    branch: TARGET_BRANCH
  };
  if (sha) body.sha = sha;
  return githubJson(url, {
    method: "PUT",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
}
function applyPatches(source, patches) {
  if (!Array.isArray(patches) || patches.length < 1 || patches.length > MAX_PATCHES) {
    throw new Error("Допустимо от 1 до " + MAX_PATCHES + " точечных изменений за один цикл.");
  }
  let output = source;
  for (let i = 0; i < patches.length; i++) {
    const patch = patches[i];
    if (!patch || typeof patch.search !== "string" || typeof patch.replace !== "string") {
      throw new Error("Изменение #" + (i + 1) + " должно содержать строки search и replace.");
    }
    if (!patch.search.length || patch.search.length > 6000 || patch.replace.length > 6000) {
      throw new Error("Размер фрагмента изменения #" + (i + 1) + " вне допустимых границ.");
    }
    const first = output.indexOf(patch.search);
    if (first < 0 || output.indexOf(patch.search, first + patch.search.length) >= 0) {
      throw new Error("Фрагмент поиска #" + (i + 1) + " должен встречаться ровно один раз.");
    }
    output = output.slice(0, first) + patch.replace + output.slice(first + patch.search.length);
    if (Buffer.byteLength(output, "utf8") > MAX_HTML_BYTES) throw new Error("Размер итогового HTML превышает лимит.");
  }
  return output;
}
async function getBackup(path, headers) {
  if (typeof path !== "string" || !path.startsWith(BACKUP_DIR + "/") || !/^[a-zA-Z0-9._/-]+\\.html$/.test(path) || path.includes("..")) {
    throw new Error("Недопустимый путь резервной копии.");
  }
  const url = "https://api.github.com/repos/" + OWNER + "/" + REPO + "/contents/" + path + "?ref=" + TARGET_BRANCH;
  const data = await githubJson(url, { headers });
  const html = Buffer.from(data.content || "", "base64").toString("utf8");
  validateHtml(html);
  return { html, path, sha: data.sha };
}
export default async function handler(req, res) {
  if (!["GET", "POST"].includes(req.method)) {
    res.setHeader("Allow", "GET, POST");
    return send(res, 405, { ok: false, error: "Method not allowed." });
  }
  const authSecret = process.env.AGENT_PUBLISH_SECRET;
  const githubToken = process.env.GH_AUTO_PUBLISH_TOKEN;
  if (!authSecret || authSecret.length < 32 || !githubToken) {
    return send(res, 503, { ok: false, error: "Server secrets are not configured. No repository changes were made." });
  }
  if (!isAuthenticated(req, authSecret)) return send(res, 401, { ok: false, error: "Authentication required." });
  try {
    const headers = githubHeaders(githubToken);
    if (req.method === "GET") {
      const action = req.query && req.query.action;
      if (action === "backups") {
        const url = "https://api.github.com/repos/" + OWNER + "/" + REPO + "/contents/" + BACKUP_DIR + "?ref=" + TARGET_BRANCH;
        const entries = await githubJson(url, { headers });
        const backups = Array.isArray(entries) ? entries
          .filter(item => item && item.type === "file" && typeof item.path === "string" && item.path.startsWith(BACKUP_DIR + "/") && /^[a-zA-Z0-9._/-]+\\.html$/.test(item.path) && !item.path.includes(".."))
          .map(item => ({ path: item.path, name: item.name, size: item.size, sha: item.sha }))
          .sort((a, b) => b.name.localeCompare(a.name))
          .slice(0, 100) : [];
        return send(res, 200, { ok: true, branch: TARGET_BRANCH, backups });
      }
      const current = await getMainIndex(headers);
      return send(res, 200, { ok: true, branch: TARGET_BRANCH, path: INDEX_PATH, sha: current.sha, source: current.html });
    }
    if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
    const body = req.body || {};
    if (!["validate", "restore"].includes(body.action)) {
      return send(res, 400, {
        ok: false,
        error: "Недопустимое действие. Автоматическая публикация патча в main отключена; разрешены только validate и явно запрошенный restore."
      });
    }
    if (typeof body.expectedSha !== "string" || !/^[a-f0-9]{40}$/i.test(body.expectedSha)) {
      return send(res, 400, { ok: false, error: "Требуется SHA исходного index.html для защиты от конкурентной записи." });
    }
    const current = await getMainIndex(headers);
    if (current.sha !== body.expectedSha) {
      return send(res, 409, { ok: false, error: "Основной index.html изменился после чтения. Кандидат отклонён; обнови исходник и повтори цикл.", currentSha: current.sha });
    }
    let candidate;
    let operation = "patch";
    if (body.action === "restore") {
      const backup = await getBackup(body.backupPath, headers);
      candidate = backup.html;
      operation = "restore";
    } else {
      candidate = applyPatches(current.html, body.patches);
    }
    const validation = validateHtml(candidate);
    if (body.action === "validate") {
      const candidateSha = createHash("sha256").update(candidate, "utf8").digest("hex");
      return send(res, 200, {
        ok: true,
        operation: "validate",
        branch: TARGET_BRANCH,
        path: INDEX_PATH,
        baseSha: current.sha,
        candidateSha,
        validation,
        published: false,
        backupCreated: false
      });
    }
    const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    const backupPath = BACKUP_DIR + "/index-" + timestamp + "-" + current.sha.slice(0, 12) + ".html";
    const backup = await putFile(
      backupPath,
      current.html,
      "NEUROVERSE: backup main index before " + operation,
      headers
    );
    const saved = await putFile(
      INDEX_PATH,
      candidate,
      operation === "restore" ? "NEUROVERSE: restore main index from verified backup" : "NEUROVERSE: apply verified self-repair to main",
      headers,
      current.sha
    );
    return send(res, 200, {
      ok: true,
      operation,
      branch: TARGET_BRANCH,
      path: INDEX_PATH,
      commit: saved.commit && saved.commit.sha,
      backupPath,
      backupCommit: backup.commit && backup.commit.sha,
      previousBlobSha: current.sha,
      validation
    });
  } catch (error) {
    const status = error.status === 409 ? 409 : error.status && error.status >= 400 && error.status < 500 ? 400 : 502;
    return send(res, status, {
      ok: false,
      error: error && error.message ? error.message : "Self-repair publish failed.",
      note: "Если резервная копия уже была создана, она остаётся в backups/self-repair. Основной файл обновляется только после её сохранения."
    });
  }
}
