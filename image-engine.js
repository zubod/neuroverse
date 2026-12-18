const MODEL_ID = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
const $ = (id) => document.getElementById(id);
const state = $("imageEngineState");
const status = $("imageEngineStatus");
const loadButton = $("imageLoadModel");
const generateButton = $("imageGenerate");
const promptInput = $("imagePrompt");
const ratioSelect = $("imageRatio");
const gallery = $("imageGallery");
const galleryCount = $("imageGalleryCount");
const progress = $("imageEngineProgressBar");
const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 1 && matchMedia("(max-width: 900px)").matches);

let pipeline = null;
let loading = false;
let generating = false;
let generatedCount = 0;
let mobileCooldownUntil = 0;
const objectUrls = [];

function setStatus(message, percent = null) {
  status.textContent = message;
  if (percent !== null) progress.style.width = Math.max(0, Math.min(100, percent)) + "%";
}
function setReady(ready) {
  generateButton.disabled = !ready || generating || (isMobile && Date.now() < mobileCooldownUntil);
  loadButton.disabled = loading || generating;
  state.textContent = isMobile ? "МОБИЛЬНЫЙ · FREE" : ready ? "МОДЕЛЬ ГОТОВА" : loading ? "ЗАГРУЗКА МОДЕЛИ…" : "WEBGPU · ОЖИДАНИЕ";
  state.style.color = ready || isMobile ? "#9be7e9" : "#f2c879";
}
function addGalleryImage(source, prompt, seed, remote = false) {
  if (!remote) objectUrls.push(source);
  if (generatedCount === 0) gallery.replaceChildren();
  generatedCount += 1;
  galleryCount.textContent = generatedCount + " ФОТО";
  const card = document.createElement("article");
  card.style.cssText = "background:#0b1524;border:1px solid #25384e;border-radius:14px;padding:10px;display:grid;gap:9px";
  const image = document.createElement("img");
  image.src = source;
  image.alt = "Изображение, созданное в NEUROVERSE";
  image.loading = "lazy";
  image.style.cssText = "width:100%;height:auto;display:block;border-radius:10px";
  const caption = document.createElement("div");
  caption.style.cssText = "font-size:12px;color:#c4d2e3;overflow-wrap:anywhere";
  caption.textContent = prompt;
  const meta = document.createElement("small");
  meta.style.color = "#91a2ba";
  meta.textContent = remote ? "Бесплатный мобильный режим · внешний сервис" : "Seed: " + seed + " · локальная генерация";
  const action = document.createElement("button");
  action.className = "action primary";
  action.type = "button";
  action.textContent = remote ? "Открыть оригинал" : "Скачать PNG";
  action.addEventListener("click", () => {
    if (remote) {
      window.open(source, "_blank", "noopener");
      return;
    }
    const link = document.createElement("a");
    link.href = source;
    link.download = "neuroverse-photo-" + seed + ".png";
    link.click();
  });
  card.append(image, caption, meta, action);
  gallery.prepend(card);
}
function getDimensions() {
  let [width, height] = ratioSelect.value.split("x").map(Number);
  if (isMobile) {
    const factor = Math.min(768 / Math.max(width, height), 1);
    width = Math.max(1, Math.round(width * factor));
    height = Math.max(1, Math.round(height * factor));
  }
  return [width, height];
}
function startMobileCooldown() {
  mobileCooldownUntil = Date.now() + 45000;
  try { localStorage.setItem("nv_image_mobile_cooldown", String(mobileCooldownUntil)); } catch {}
  generateButton.disabled = true;
  const tick = () => {
    const remaining = Math.max(0, Math.ceil((mobileCooldownUntil - Date.now()) / 1000));
    if (remaining > 0) {
      setStatus("Бесплатный лимит: следующая генерация будет доступна через " + remaining + " сек. Не закрывай страницу, пока загружается изображение.");
      setTimeout(tick, 1000);
    } else {
      generateButton.disabled = generating;
      setStatus("Можно создавать следующее изображение. Бесплатный режим ограничен одним запросом примерно за 45 секунд на IP.");
    }
  };
  tick();
}
async function generateMobile() {
  const prompt = promptInput.value.trim();
  if (!prompt) {
    setStatus("Сначала опиши фотографию.");
    promptInput.focus();
    return;
  }
  if (Date.now() < mobileCooldownUntil) {
    setStatus("Подожди окончания бесплатного лимита.");
    return;
  }
  generating = true;
  generateButton.disabled = true;
  loadButton.hidden = true;
  const [width, height] = getDimensions();
  const url = "https://image.pollinations.ai/prompt/" + encodeURIComponent(
    "Photorealistic professional photograph, " + prompt + ", natural realistic lighting, authentic textures, true-to-life colors"
  ) + "?width=" + width + "&height=" + height;
  startMobileCooldown();
  setStatus("Отправляю запрос бесплатному генератору. На изображении будет водяной знак сервиса…");
  const probe = new Image();
  probe.onload = () => {
    addGalleryImage(url, prompt, "free", true);
    generating = false;
    setStatus("Готово! Изображение создано бесплатным мобильным сервисом. Качество ограничено 768 × 768, присутствует водяной знак.");
    generateButton.disabled = Date.now() < mobileCooldownUntil;
  };
  probe.onerror = () => {
    generating = false;
    setStatus("Сервис не вернул изображение. Возможно, достигнут лимит (примерно 1 запрос за 45 секунд на IP) или сервис временно недоступен. Попробуй позже.");
    generateButton.disabled = Date.now() < mobileCooldownUntil;
  };
  probe.src = url;
}
async function loadModel() {
  if (pipeline || loading) return;
  if (!("gpu" in navigator)) {
    setStatus("WebGPU не обнаружен. На этом устройстве доступен бесплатный мобильный режим.");
    state.textContent = "WEBGPU НЕДОСТУПЕН";
    return;
  }
  loading = true;
  setReady(false);
  setStatus("Проверяю совместимость видеокарты с моделью…", 3);
  try {
    const { DiffusionPipeline, Generator } = await import("https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1");
    const availability = await DiffusionPipeline.checkAvailability(MODEL_ID);
    if (!availability.ok) throw new Error(availability.reason || "Это устройство не поддерживает выбранную модель.");
    setStatus("Совместимость подтверждена. Загружаю модель; потребуется около 3,9 ГБ трафика…", 8);
    pipeline = await DiffusionPipeline.from_pretrained(MODEL_ID);
    window.__neuroImageGenerator = { Generator };
    setStatus("Модель загружена. Генерация выполняется локально на твоём устройстве.", 100);
    setReady(true);
  } catch (error) {
    pipeline = null;
    setStatus("Не удалось загрузить модель: " + (error?.message || String(error)) + ". Проверь WebGPU, память и подключение.");
    state.textContent = "ОШИБКА ЗАГРУЗКИ";
  } finally {
    loading = false;
    loadButton.disabled = false;
    if (pipeline) setReady(true);
  }
}
async function generateLocal() {
  if (!pipeline || generating) return;
  const prompt = promptInput.value.trim();
  if (!prompt) {
    setStatus("Сначала опиши фотографию.");
    promptInput.focus();
    return;
  }
  generating = true;
  setReady(true);
  generateButton.disabled = true;
  loadButton.disabled = true;
  const [width, height] = getDimensions();
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  const photoPrompt = "Photorealistic professional photograph. " + prompt +
    ". Natural realistic lighting, authentic skin and material textures, physically plausible details, true-to-life colors, professional photography, sharp subject, high dynamic range. Avoid illustration, painting, CGI, 3D render, plastic skin, oversmoothing.";
  setStatus("Создаю изображение на GPU устройства. Не закрывай вкладку…", 100);
  try {
    const { Generator } = window.__neuroImageGenerator;
    const { images } = await pipeline({
      prompt: photoPrompt, width, height, num_inference_steps: 4,
      generator: new Generator().manual_seed(seed)
    });
    if (!images?.[0]) throw new Error("Модель не вернула изображение.");
    const blob = await images[0].toBlob();
    addGalleryImage(URL.createObjectURL(blob), prompt, seed);
    setStatus("Готово! Фото создано локально и не отправлялось на сервер NEUROVERSE.");
  } catch (error) {
    setStatus("Ошибка генерации: " + (error?.message || String(error)) + ". Попробуй более короткое описание или перезапусти вкладку.");
  } finally {
    generating = false;
    setReady(Boolean(pipeline));
  }
}
if (isMobile) {
  loadButton.hidden = true;
  generateButton.disabled = false;
  state.textContent = "МОБИЛЬНЫЙ · FREE";
  state.style.color = "#9be7e9";
  $("imageEngineProgress").hidden = true;
  $("imageEngineInfo").textContent = "На iPhone и Android модель не скачивается. Используется бесплатный внешний генератор без API-ключа: до 768 × 768, с водяным знаком, примерно 1 изображение за 45 секунд на IP. Запрос отправляется внешнему сервису Pollinations; не указывай в описании личные или конфиденциальные данные.";
  try {
    const saved = Number(localStorage.getItem("nv_image_mobile_cooldown") || 0);
    if (saved > Date.now()) {
      mobileCooldownUntil = saved;
      startMobileCooldown();
    } else {
      setStatus("Готово к работе. Бесплатная генерация без загрузки модели и без регистрации.");
    }
  } catch {
    setStatus("Готово к работе. Бесплатная генерация без загрузки модели и без регистрации.");
  }
  state.textContent = "МОБИЛЬНЫЙ · FREE";
} else {
  if ("gpu" in navigator) {
    setStatus("WebGPU обнаружен. Нажми «Загрузить модель», чтобы скачать веса модели на устройство.");
  } else {
    setStatus("WebGPU не обнаружен. Можно открыть NEUROVERSE на iPhone или Android и использовать бесплатный мобильный режим.");
    state.textContent = "WEBGPU НЕДОСТУПЕН";
  }
}
loadButton.addEventListener("click", loadModel);
generateButton.addEventListener("click", () => isMobile ? generateMobile() : generateLocal());
window.addEventListener("pagehide", () => {
  for (const url of objectUrls) URL.revokeObjectURL(url);
  if (pipeline?.dispose) pipeline.dispose().catch(() => {});
});
