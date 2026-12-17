const WINDOW_MS = 60_000;
const LIMIT = 12;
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
  if (recent.length >= LIMIT) { send(res, 429, { ok: false, error: "Слишком много запросов. Подожди минуту и попробуй снова." }); return false; }
  recent.push(now); requests.set(key, recent);
  if (requests.size > 2000) for (const [k, v] of requests) if (!v.some(t => now - t < WINDOW_MS)) requests.delete(k);
  return true;
}
function outputText(data) {
  if (typeof data.output_text === "string" && data.output_text) return data.output_text;
  const parts = [];
  for (const item of data.output || []) for (const part of item.content || []) if (part.type === "output_text" && part.text) parts.push(part.text);
  return parts.join("\n").trim();
}
export default async function handler(req, res) {
  const apiKey = process.env.OPENAI_API_KEY;
  if (req.method === "GET") return send(res, 200, { ok: true, configured: Boolean(apiKey) });
  if (req.method !== "POST") { res.setHeader("Allow", "GET, POST"); return send(res, 405, { ok: false, error: "Method not allowed." }); }
  if (!sameOrigin(req)) return send(res, 403, { ok: false, error: "Origin rejected." });
  if (!apiKey) return send(res, 503, { ok: false, error: "ИИ пока не подключён. Добавь OPENAI_API_KEY в переменные окружения Vercel." });
  if (!allowed(req, res)) return;
  const messages = req.body && req.body.messages;
  if (!Array.isArray(messages) || messages.length < 1 || messages.length > 16) return send(res, 400, { ok: false, error: "Некорректная история диалога." });
  const clean = [];
  for (const m of messages) {
    if (!m || !["user", "assistant"].includes(m.role) || typeof m.content !== "string" || !m.content.trim() || m.content.length > 4000) {
      return send(res, 400, { ok: false, error: "Сообщение пустое или превышает лимит 4000 символов." });
    }
    clean.push({ role: m.role, content: m.content.trim() });
  }
  if (clean[clean.length - 1].role !== "user") return send(res, 400, { ok: false, error: "Последнее сообщение должно быть от пользователя." });
  try {
    const upstream = await fetch("https://api.openai.com/v1/responses", {
      method: "POST",
      headers: { "Authorization": "Bearer " + apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: process.env.OPENAI_CHAT_MODEL || "gpt-6.3-astra",
        instructions: "Ты — ИИ-помощник NEUROVERSE. Отвечай на языке пользователя, по умолчанию на русском. Будь полезным, точным и дружелюбным. Не утверждай, что выполнил действия вне доступных инструментов. Если не уверен — прямо скажи об этом.",
        input: clean,
        max_output_tokens: 1400,
        store: false
      })
    });
    const data = await upstream.json().catch(() => ({}));
    if (!upstream.ok) {
      const message = data.error && data.error.message;
      console.error("OpenAI chat error", upstream.status, message || "unknown");
      return send(res, upstream.status === 429 ? 429 : 502, { ok: false, error: upstream.status === 401 ? "OpenAI API отклонил ключ. Проверь OPENAI_API_KEY." : upstream.status === 429 ? "Лимит или баланс OpenAI API исчерпан. Проверь биллинг и лимиты." : "Не удалось получить ответ от модели. Проверь настройки API." });
    }
    const answer = outputText(data);
    if (!answer) return send(res, 502, { ok: false, error: "Модель не вернула текстовый ответ." });
    return send(res, 200, { ok: true, answer });
  } catch (error) {
    console.error("Chat route failed", error);
    return send(res, 502, { ok: false, error: "Сервер не смог связаться с ИИ. Попробуй ещё раз." });
  }
}
