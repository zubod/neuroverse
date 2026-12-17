const WINDOW_MS = 60_000;
const LIMIT = 3;
const requests = new Map();

function send(res, status, body) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(body));
}
function sameOrigin(req) {
  const origin = req.headers.origin;
  const host = req.headers.host;
  if (!origin || !host) return false;
  try { const u = new URL(origin); return u.host === host && u.protocol === "https:"; }
  catch { return false; }
}
function allowed(req, res) {
  const key = String(req.headers["x-forwarded-for"] || req.socket?.remoteAddress || "unknown").split(",")[0].trim();
  const now = Date.now();
  const recent = (requests.get(key) || []).filter(t => now - t < WINDOW_MS);
  if (recent.length >= LIMIT) { send(res, 429, { ok: false, error: "Слишком много генераций. Подожди минуту." }); return false; }
  recent.push(now); requests.set(key, recent);
  if (requests.size > 2000) for (const [k, v] of requests) if (!v.some(t => now - t < WINDOW_MS)) requests.delete(k);
  return true;
}
export default async function handler(req, res) {
  if (req.method !== "POST") { res.setHeader("Allow", "POST"); return send(res, 405, { ok: false, error: "Method not allowed." }); }
  if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) return send(res, 503, { ok: false, error: "Генерация изображений не подключена. Добавь OPENAI_API_KEY в Vercel." });
  if (!allowed(req, res)) return;
  const prompt = req.body && req.body.prompt;
  if (typeof prompt !== "string" || !prompt.trim() || prompt.length > 1800) return send(res, 400, { ok: false, error: "Опиши изображение (до 1800 символов)." });
  try {
    const upstream = await fetch("https://api.openai.com/v1/images/generations", {
      method: "POST",
      headers: { "Authorization": "Bearer " + apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: process.env.OPENAI_IMAGE_MODEL || "gpt-image-2.5-flare",
        prompt: prompt.trim(),
        size: "1024x1024",
        quality: "medium",
        n: 1
      })
    });
    const data = await upstream.json().catch(() => ({}));
    if (!upstream.ok) {
      const message = data.error && data.error.message;
      console.error("OpenAI image error", upstream.status, message || "unknown");
      return send(res, upstream.status === 429 ? 429 : 502, { ok: false, error: upstream.status === 401 ? "OpenAI API отклонил ключ. Проверь OPENAI_API_KEY." : upstream.status === 429 ? "Лимит или баланс OpenAI API исчерпан." : "Не удалось создать изображение. Проверь доступ к модели генерации изображений и верификацию организации OpenAI." });
    }
    const item = data.data && data.data[0];
    if (!item || !item.b64_json) return send(res, 502, { ok: false, error: "Модель не вернула изображение." });
    return send(res, 200, { ok: true, image: item.b64_json, format: "png" });
  } catch (error) {
    console.error("Image route failed", error);
    return send(res, 502, { ok: false, error: "Сервер не смог связаться с генератором изображений." });
  }
}
