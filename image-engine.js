import { DiffusionPipeline, Generator } from "https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1";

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

let pipeline = null;
let loading = false;
let generating = false;
let generatedCount = 0;
const objectUrls = [];

function setStatus(message, percent = null) {
  status.textContent = message;
  if (percent !== null) progress.style.width = Math.max(0, Math.min(100, percent)) + "%";
}
function setReady(ready) {
  generateButton.disabled = !ready || generating;
  loadButton.disabled = loading || generating;
  state.textContent = ready ? "МОДЕЛЬ ГОТОВА" : loading ? "ЗАГРУЗКА МОДЕЛИ…" : "WEBGPU · ОЖИДАНИЕ";
  state.style.color = ready ? "#9be7e9" : "#f2c879";
}
function addGalleryImage(blob, prompt, seed) {
  const url = URL.createObjectURL(blob);
  objectUrls.push(url);
  if (generatedCount === 0) gallery.replaceChildren();
  generatedCount += 1;
  galleryCount.textContent = generatedCount + (generatedCount === 1 ? " ФОТО" : " ФОТО");
  const card = document.createElement("article");
  card.style.cssText = "background:#0b1524;border:1px solid #25384e;border-radius:14px;padding:10px;display:grid;gap:9px";
  const image = document.createElement("img");
  image.src = url;
  image.alt = "Фотография, созданная локально в NEUROVERSE";
  image.loading = "lazy";
  image.style.cssText = "width:100%;height:auto;display:block;border-radius:10px";
  const caption = document.createElement("div");
  caption.style.cssText = "font-size:12px;color:#c4d2e3;overflow-wrap:anywhere";
  caption.textContent = prompt;
  const meta = document.createElement("small");
  meta.style.color = "#91a2ba";
  meta.textContent = "Seed: " + seed + " · локальная генерация";
  const download = document.createElement("button");
  download.className = "action primary";
  download.type = "button";
  download.textContent = "Скачать PNG";
  download.addEventListener("click", () => {
    const link = document.createElement("a");
    link.href = url;
    link.download = "neuroverse-photo-" + seed + ".png";
    link.click();
  });
  card.append(image, caption, meta, download);
  gallery.prepend(card);
}
async function loadModel() {
  if (pipeline || loading) return;
  if (!("gpu" in navigator)) {
    setStatus("WebGPU не обнаружен. Открой сайт в актуальном Chrome или Edge на устройстве с совместимой видеокартой.");
    state.textContent = "WEBGPU НЕДОСТУПЕН";
    return;
  }
  loading = true;
  setReady(false);
  setStatus("Проверяю совместимость видеокарты с моделью…", 3);
  try {
    const availability = await DiffusionPipeline.checkAvailability(MODEL_ID);
    if (!availability.ok) throw new Error(availability.reason || "Это устройство не поддерживает выбранную модель.");
    setStatus("Совместимость подтверждена. Загружаю модель и компоненты в кэш браузера. Первый запуск может занять время и потребовать около 3,9 ГБ трафика…", 8);
    pipeline = await DiffusionPipeline.from_pretrained(MODEL_ID);
    setStatus("Модель загружена. Генерация выполняется локально на твоём устройстве.", 100);
    setReady(true);
  } catch (error) {
    pipeline = null;
    setStatus("Не удалось загрузить модель: " + (error?.message || String(error)) + ". Проверь WebGPU, свободную память и подключение к Hugging Face.");
    state.textContent = "ОШИБКА ЗАГРУЗКИ";
  } finally {
    loading = false;
    loadButton.disabled = false;
    if (pipeline) setReady(true);
  }
}
async function generate() {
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
  const [width, height] = ratioSelect.value.split("x").map(Number);
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  const photoPrompt = "Photorealistic professional photograph. " + prompt +
    ". Natural realistic lighting, authentic skin and material textures, physically plausible details, true-to-life colors, professional photography, sharp subject, high dynamic range. Avoid illustration, painting, CGI, 3D render, plastic skin, oversmoothing.";
  setStatus("Создаю изображение на GPU устройства. Не закрывай вкладку…", 100);
  try {
    const { images } = await pipeline({
      prompt: photoPrompt,
      width,
      height,
      num_inference_steps: 4,
      generator: new Generator().manual_seed(seed)
    });
    if (!images?.[0]) throw new Error("Модель не вернула изображение.");
    const blob = await images[0].toBlob();
    addGalleryImage(blob, prompt, seed);
    setStatus("Готово! Фото создано локально. Оно не отправлялось на сервер NEUROVERSE.");
  } catch (error) {
    setStatus("Ошибка генерации: " + (error?.message || String(error)) + ". Попробуй более короткое описание или перезапусти вкладку.");
  } finally {
    generating = false;
    setReady(Boolean(pipeline));
  }
}
loadButton.addEventListener("click", loadModel);
generateButton.addEventListener("click", generate);
if ("gpu" in navigator) {
  setStatus("WebGPU обнаружен. Нажми «Загрузить модель», чтобы скачать веса модели на устройство.");
} else {
  setStatus("WebGPU не обнаружен. Для локальной генерации нужен актуальный Chrome или Edge и совместимая видеокарта.");
  state.textContent = "WEBGPU НЕДОСТУПЕН";
}
window.addEventListener("pagehide", () => {
  for (const url of objectUrls) URL.revokeObjectURL(url);
  if (pipeline?.dispose) pipeline.dispose().catch(() => {});
});
