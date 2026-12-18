import { createHmac, timingSafeEqual } from "node:crypto";

const COOKIE = "nv_agent_session";
const MAX_AGE = 8 * 60 * 60;

function send(res, status, body, extra = {}) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  for (const [key, value] of Object.entries(extra)) res.setHeader(key, value);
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

function cookieValue(req) {
  const raw = req.headers.cookie || "";
  const item = raw.split(";").map(x => x.trim()).find(x => x.startsWith(COOKIE + "="));
  return item ? decodeURIComponent(item.slice(COOKIE.length + 1)) : "";
}

function validSession(req, secret) {
  const value = cookieValue(req);
  const dot = value.lastIndexOf(".");
  if (dot < 1) return false;
  const payload = value.slice(0, dot);
  const supplied = value.slice(dot + 1);
  const expected = signature(payload, secret);
  if (!safeEqual(supplied, expected)) return false;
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
  } catch {
    return false;
  }
}

export default function handler(req, res) {
  const secret = process.env.AGENT_PUBLISH_SECRET;
  if (!secret || secret.length < 32) return send(res, 503, { ok: false, error: "Auth is not configured." });

  if (req.method === "GET") {
    return send(res, 200, { ok: true, authenticated: validSession(req, secret) });
  }

  if (req.method === "POST") {
    if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
    const supplied = req.body && typeof req.body.secret === "string" ? req.body.secret : "";
    if (!safeEqual(supplied, secret)) return send(res, 401, { ok: false, error: "Invalid secret." });
    const expires = Math.floor(Date.now() / 1000) + MAX_AGE;
    const payload = String(expires);
    const value = payload + "." + signature(payload, secret);
    res.setHeader("Set-Cookie", COOKIE + "=" + encodeURIComponent(value) + "; HttpOnly; Secure; SameSite=Strict; Path=/api/agent; Max-Age=" + MAX_AGE);
    return send(res, 200, { ok: true, authenticated: true, expiresAt: expires });
  }

  if (req.method === "DELETE") {
    if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
    res.setHeader("Set-Cookie", COOKIE + "=; HttpOnly; Secure; SameSite=Strict; Path=/api/agent; Max-Age=0");
    return send(res, 200, { ok: true, authenticated: false });
  }

  res.setHeader("Allow", "GET, POST, DELETE");
  return send(res, 405, { ok: false, error: "Method not allowed." });
}
