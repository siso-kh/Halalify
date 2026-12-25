// Native adapter — the offline Android app (Capacitor WebView).
// Calls the OfflineSeparator Capacitor plugin. No fetch, no server.
//
// Plugin contract (Kotlin, Phase 2/3):
//   pickFiles({ multiple }) -> { files: [{ uploadId, name, size, path }] }   native picker, file copied on device
//   beginUpload({ name, size }) -> { uploadId }                              fallback for JS blobs
//   uploadChunk({ uploadId, offset, data }) -> { received }                  data = base64 of the chunk
//   startJob({ uploadId, url, fileName, preset, model, format, backend, trimStart, trimEnd }) -> { id, ... }
//   getJob({ id }) -> snapshot (same fields as the web /api/jobs/:id payload)
//   runSelfTest({ model }), getSelfTest(), shareSelfTest()                 on-device engine self-test + log
//   getLaunchCommand() -> { open_job, self_test }                           intent that launched the app
//   cancelJob({ id }), deleteJob({ id })
//   saveOutput({ id }) -> { path }        writes to Music/VoiceIso via MediaStore
//   saveZip({ jobIds }) -> { path }       one ZIP with every finished output
//   shareOutput({ id })                   opens the system share sheet
//   getModels() -> { models: [...] }      same row shape as /api/models

const CHUNK_BYTES = 256 * 1024;

function plugin() {
  const p = window.Capacitor && window.Capacitor.Plugins && window.Capacitor.Plugins.OfflineSeparator;
  if (!p) throw new Error("The offline engine is not installed in this build.");
  return p;
}

function toSrc(path) {
  if (!path) return "";
  if (window.Capacitor && typeof window.Capacitor.convertFileSrc === "function") {
    try { return window.Capacitor.convertFileSrc(path); } catch (_) {}
  }
  return path;
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.onload = () => {
      const s = String(reader.result || "");
      resolve(s.slice(s.indexOf(",") + 1));
    };
    reader.readAsDataURL(blob);
  });
}

async function uploadChunks(fileObj, onProgress) {
  const started = await plugin().beginUpload({ name: fileObj.name, size: fileObj.size });
  const uploadId = started.uploadId;
  let offset = 0;
  while (offset < fileObj.size) {
    const blob = fileObj.slice(offset, offset + CHUNK_BYTES);
    const data = await blobToBase64(blob);
    const info = await plugin().uploadChunk({ uploadId, offset, data });
    if (info && typeof info.received === "number" && info.received > offset) offset = info.received;
    else offset += blob.size;
    if (onProgress) onProgress(Math.min(99, (offset / fileObj.size) * 100));
  }
  return uploadId;
}

export const nativeApi = {
  kind: "native",
  caps: { link: false, copyLink: false, zip: true },

  async getModels() {
    const res = await plugin().getModels();
    return (res && res.models) || [];
  },

  async startJob({ file, url, trimStart, trimEnd, settings, onProgress }) {
    let uploadId = null;
    // Native picker files already have an uploadId; a plain File (if any) uses chunk upload.
    if (file) uploadId = file.uploadId || await uploadChunks(file, onProgress);
    return plugin().startJob({
      uploadId,
      url: url || null,
      fileName: file ? file.name : null,
      preset: settings.preset,
      model: settings.model,
      format: settings.format,
      backend: settings.backend,
      trimStart: trimStart == null ? null : trimStart,
      trimEnd: trimEnd == null ? null : trimEnd,
    });
  },

  async getJob(id) {
    try {
      return await plugin().getJob({ id });
    } catch (err) {
      const msg = (err && err.message) || "job not found";
      const e = new Error(msg);
      if (/not found|missing|unknown/i.test(msg)) e.status = 404;
      throw e;
    }
  },

  async cancelJob(id) {
    await plugin().cancelJob({ id });
  },

  async deleteJob(id) {
    await plugin().deleteJob({ id });
  },

  // Native picker: the app copies the file and returns { uploadId, name, size, path }.
  async pickFile(multiple) {
    const res = await plugin().pickFiles({ multiple: !!multiple });
    return { files: (res && res.files) || [] };
  },

  fileUrl(path) {
    return toSrc(path);
  },

  async runSelfTest(model) {
    return plugin().runSelfTest({ model: model || "all" });
  },

  async getSelfTest() {
    return plugin().getSelfTest();
  },

  async shareSelfTest() {
    return plugin().shareSelfTest();
  },

  async getLaunchCommand() {
    return plugin().getLaunchCommand();
  },

  async saveZip(jobIds) {
    return plugin().saveZip({ jobIds });
  },

  inputUrl(snap) {
    return toSrc(snap.input_url || snap.input_path || "");
  },

  outputUrl(snap) {
    return toSrc(snap.output_url || snap.output_path || "");
  },

  // No browser download in the app: the button calls saveOutput instead.
  downloadUrl() {
    return null;
  },

  async saveOutput(snap) {
    return plugin().saveOutput({ id: snap.id });
  },

  async shareOutput(snap) {
    return plugin().shareOutput({ id: snap.id });
  },
};

export default nativeApi;
