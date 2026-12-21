import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

let pipe = null;
let loading = null;
let opfsRoot = null;
let requestCounter = 0;

function send(type, data) {
  self.postMessage(Object.assign({ type: type }, data || {}));
}
function hashText(value) {
  let h = 2166136261;
  for (let i = 0; i < value.length; i++) {
    h ^= value.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16);
}
function cacheName(url) {
  let base = 'resource.bin';
  try {
    const parsed = new URL(url);
    base = parsed.pathname.split('/').pop() || base;
  } catch (_) {}
  base = base.replace(/[^a-zA-Z0-9._-]/g, '_').slice(-72);
  return 'nv_' + hashText(url) + '_' + base;
}
async function writeTextFile(dir, name, value) {
  const fh = await dir.getFileHandle(name, { create: true });
  const writable = await fh.createWritable({ keepExistingData: false });
  try {
    await writable.write(new TextEncoder().encode(value));
    await writable.close();
  } catch (error) {
    try { await writable.abort(); } catch (_) {}
    throw error;
  }
}
async function opfsStep(name, action) {
  send('stage', { stage: 'opfs_' + name, status: 'started' });
  try {
    const result = await action();
    send('stage', { stage: 'opfs_' + name, status: 'complete' });
    return result;
  } catch (error) {
    send('stage', { stage: 'opfs_' + name, status: 'error' });
    const detail = String(error && (error.name + ': ' + error.message) || error);
    throw new Error('OPFS ' + name + ' failed: ' + detail);
  }
}
async function readTextFile(dir, name) {
  try {
    const fh = await dir.getFileHandle(name);
    return await (await fh.getFile()).text();
  } catch (_) {
    return null;
  }
}
async function ensureOpfsFile(url) {
  const name = cacheName(url);
  const markerName = name + '.complete';
  const fileHandle = await opfsRoot.getFileHandle(name, { create: true });
  const existingMarker = await readTextFile(opfsRoot, markerName);
  if (existingMarker) {
    const existingFile = await fileHandle.getFile();
    if (Number(existingMarker) === existingFile.size && existingFile.size > 0) {
      send('opfs_cached', { file: name, bytes: existingFile.size });
      return fileHandle;
    }
  }

  send('opfs_download_start', { file: name, url: String(url).slice(-180) });
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error('OPFS download failed (' + response.status + ') for ' + url);
  if (!response.body || !response.body.getReader) throw new Error('Streaming response body is unavailable for ' + url);

  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const writable = await fileHandle.createWritable({ keepExistingData: false });
  let offset = 0;
  try {
    try { await opfsRoot.removeEntry(markerName); } catch (_) {}
    for (;;) {
      const result = await reader.read();
      if (result.done) break;
      const chunk = result.value;
      await writable.write(chunk);
      offset += chunk.byteLength;
      send('opfs_download_progress', { file: name, loaded: offset, total: total });
    }
    await writable.close();
  } catch (error) {
    try { await reader.cancel(); } catch (_) {}
    try { await writable.abort(); } catch (_) {}
    throw error;
  }
  if (!offset) throw new Error('Downloaded file is empty: ' + url);
  await writeTextFile(opfsRoot, markerName, String(offset));
  send('opfs_download_complete', { file: name, bytes: offset, total: total });
  return fileHandle;
}
function makeOpfsCache() {
  return {
    async match(request) {
      const url = typeof request === 'string' ? request : request.url;
      const handle = await ensureOpfsFile(url);
      const file = await handle.getFile();
      return new Response(file, { headers: { 'content-length': String(file.size) } });
    },
    async put() {
      // The resource is already persisted in OPFS by match(); do not make a second copy.
    }
  };
}
async function configureWasm() {
  const ort = env.backends && env.backends.onnx;
  const wasm = ort && ort.wasm;
  if (!wasm) throw new Error('ONNX Runtime WASM backend configuration is unavailable.');
  wasm.numThreads = 1;
  const version = ort.versions && ort.versions.web || 'unknown';
  const jspiAvailable = typeof WebAssembly !== 'undefined' &&
    typeof WebAssembly.Suspending === 'function' &&
    typeof WebAssembly.promising === 'function';
  let jspiEnabled = false;
  let jspiVerified = false;
  let jspiError = '';
  let wasmPaths = wasm.wasmPaths || null;
  if (jspiAvailable && version !== 'unknown') {
    const prefix = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + version + '/dist/';
    const paths = {
      mjs: prefix + 'ort-wasm-simd-threaded.jspi.mjs',
      wasm: prefix + 'ort-wasm-simd-threaded.jspi.wasm'
    };
    try {
      const checks = await Promise.all([
        fetch(paths.mjs, { method: 'HEAD', cache: 'no-store' }),
        fetch(paths.wasm, { method: 'HEAD', cache: 'no-store' })
      ]);
      jspiVerified = checks.every(function (r) { return r.ok; });
      if (!jspiVerified) throw new Error('JSPI assets returned HTTP ' + checks.map(function (r) { return r.status; }).join('/'));
      wasm.wasmPaths = paths;
      wasmPaths = paths;
      jspiEnabled = true;
    } catch (error) {
      jspiError = String(error && error.message || error).slice(0, 240);
      jspiEnabled = false;
    }
  }
  return {
    ortVersion: version,
    jspiAvailable: jspiAvailable,
    jspiEnabled: jspiEnabled,
    jspiAssetsVerified: jspiVerified,
    jspiError: jspiError,
    wasmThreads: wasm.numThreads,
    wasmPaths: wasmPaths,
    sessionOptions: {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'basic',
      enableCpuMemArena: false,
      enableMemPattern: false,
      executionMode: 'sequential'
    }
  };
}
async function loadModel() {
  if (pipe) return;
  if (loading) return loading;
  loading = (async function () {
    send('stage', { stage: 'opfs_preflight', status: 'started' });
    if (!navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
      throw new Error('OPFS is not supported in this browser; safe streaming cache cannot be used.');
    }
    opfsRoot = await opfsStep('get_directory', function () { return navigator.storage.getDirectory(); });
    const probeName = 'nv_opfs_probe_' + Date.now();
    try {
      const probe = await opfsStep('create_probe', function () { return opfsRoot.getFileHandle(probeName, { create: true }); });
      const writable = await opfsStep('create_writable', function () { return probe.createWritable({ keepExistingData: false }); });
      await opfsStep('write_probe', async function () {
        await writable.write(new Uint8Array([78, 86, 79, 80]));
        await writable.close();
      });
      await opfsStep('verify_probe', async function () {
        const bytes = new Uint8Array(await (await probe.getFile()).arrayBuffer());
        if (bytes.length !== 4 || bytes[0] !== 78 || bytes[1] !== 86 || bytes[2] !== 79 || bytes[3] !== 80) {
          throw new Error('OPFS probe read-back did not match the written bytes.');
        }
      });
    } finally {
      await opfsStep('cleanup_probe', async function () { try { await opfsRoot.removeEntry(probeName); } catch (_) {} });
    }
    send('stage', { stage: 'opfs_preflight', status: 'complete' });

    env.useBrowserCache = false;
    env.useCustomCache = true;
    env.customCache = makeOpfsCache();
    env.useWasmCache = true;
    const wasmDiagnostics = await configureWasm();
    send('wasm_configured', { diagnostics: wasmDiagnostics });

    send('stage', { stage: 'pipeline_create', status: 'started' });
    const result = await pipeline('text-generation', 'onnx-community/Qwen2.5-0.5B-Instruct', {
      device: 'wasm',
      dtype: 'q4f16',
      session_options: {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'basic',
        enableCpuMemArena: false,
        enableMemPattern: false,
        executionMode: 'sequential',
        logSeverityLevel: 3
      },
      progress_callback: function (event) {
        if (event && typeof event === 'object') send('model_progress', {
          status: String(event.status || ''),
          file: String(event.file || ''),
          progress: Number(event.progress) || 0,
          loaded: Number(event.loaded) || 0,
          total: Number(event.total) || 0
        });
      }
    });
    if (typeof result !== 'function') throw new Error('Transformers.js did not return a generation pipeline.');
    pipe = result;
    send('stage', { stage: 'pipeline_create', status: 'complete' });
    return;
  })();
  try {
    await loading;
  } finally {
    loading = null;
  }
}
self.onmessage = async function (event) {
  const data = event.data || {};
  const id = data.id;
  try {
    if (data.type === 'load') {
      await loadModel();
      send('response', { id: id, ok: true, result: { ready: true } });
    } else if (data.type === 'generate') {
      await loadModel();
      const output = await pipe(data.input, data.options || {});
      send('response', { id: id, ok: true, result: output });
    } else if (data.type === 'inspect') {
      if (!navigator.storage || !navigator.storage.getDirectory) {
        send('response', { id: id, ok: true, result: { available: false } });
      } else {
        const root = await navigator.storage.getDirectory();
        const entries = [];
        for await (const [name, handle] of root.entries()) {
          if (name.startsWith('nv_') && !name.includes('probe')) {
            let size = 0;
            try { if (handle.kind === 'file') size = (await handle.getFile()).size; } catch (_) {}
            entries.push({ name: name, kind: handle.kind, size: size });
          }
        }
        send('response', { id: id, ok: true, result: { available: true, entries: entries.slice(0, 80) } });
      }
    }
  } catch (error) {
    send('response', { id: id, ok: false, error: String(error && error.message || error), stack: String(error && error.stack || '').slice(0, 1600) });
  }
};
