// Web adapter — the current behaviour against webapp/server.py.
// Interface (both adapters keep this shape):
//   kind, caps
//   getModels() -> [{ id, name, available, license, weights_bytes, ... }]
//   startJob({ file, url, trimStart, trimEnd, settings, onProgress }) -> job payload { id, ... }
//   getJob(id) -> snapshot
//   cancelJob(id), deleteJob(id)
//   saveZip(jobIds)
//   inputUrl(snap), outputUrl(snap), downloadUrl(snap)
//   saveOutput(snap), shareOutput(snap)

const CHUNK_BYTES = 256 * 1024;

async function uploadChunks(fileObj, onProgress) {
  const startRes = await fetch("/api/uploads", { method: "POST" });
  if (!startRes.ok) throw new Error(`upload failed (${startRes.status})`);
  const startJson = await startRes.json();
  const uploadId = startJson.upload_id;
  let offset = 0;
  while (offset < fileObj.size) {
    const blob = fileObj.slice(offset, offset + CHUNK_BYTES);
    let done = false;
    let lastError = null;
    for (let attempt = 0; attempt < 5 && !done; attempt++) {
      try {
        const res = await fetch(`/api/uploads/${uploadId}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Chunk-Offset": String(offset),
          },
          body: blob,
        });
        if (res.status === 409) {
          const info = await res.json().catch(() => ({}));
          if (typeof info.size === "number" && info.size > offset && info.size <= fileObj.size) {
            offset = info.size;
            done = true;
            break;
          }
        }
        if (!res.ok) throw new Error(`upload failed (${res.status})`);
        const info = await res.json();
        if (info.received !== offset + blob.size) throw new Error("upload mismatch");
        offset = info.received;
        done = true;
      } catch (err) {
        lastError = err;
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
      }
    }
    if (!done) throw lastError || new Error("upload failed");
    const pct = Math.min(99, (offset / fileObj.size) * 100);
    if (onProgress) onProgress(pct);
  }
  return uploadId;
}

export const webApi = {
  kind: "web",
  caps: { link: true, copyLink: true, zip: true },

  async getModels() {
    const r = await fetch("/api/models");
    if (!r.ok) throw new Error(`could not list models (${r.status})`);
    const json = await r.json();
    return json.models || [];
  },

  async startJob({ file, url, trimStart, trimEnd, settings, onProgress }) {
    const body = new FormData();
    if (file) body.append("filename", file.name);
    if (trimStart != null) body.append("trim_start", String(trimStart));
    if (trimEnd != null) body.append("trim_end", String(trimEnd));
    body.append("preset", settings.preset);
    body.append("model", settings.model);
    body.append("format", settings.format);
    body.append("backend", settings.backend);
    if (url) body.append("url", url);
    if (file) {
      const uploadId = await uploadChunks(file, onProgress);
      body.append("upload_id", uploadId);
    }
    const res = await fetch("/api/jobs", { method: "POST", body });
    let payload = {};
    try { payload = await res.json(); } catch (_) {}
    if (res.status !== 202) {
      const err = new Error(payload.error || `upload failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return payload;
  },

  async getJob(id) {
    const r = await fetch(`/api/jobs/${id}`);
    if (!r.ok) {
      const err = new Error(`job not found (${r.status})`);
      err.status = r.status;
      throw err;
    }
    return r.json();
  },

  async cancelJob(id) {
    await fetch(`/api/jobs/${id}/cancel`, { method: "POST" });
  },

  async deleteJob(id) {
    await fetch(`/api/jobs/${id}`, { method: "DELETE" });
  },

  async saveZip(jobIds) {
    const a = document.createElement("a");
    a.href = `/api/zip?jobs=${jobIds.join(",")}`;
    a.download = "batch-cleaned.zip";
    document.body.appendChild(a);
    a.click();
    a.remove();
  },

  inputUrl(snap) {
    return `${snap.input_url}`;
  },

  outputUrl(snap) {
    return `${snap.output_url}?v=${Date.now()}`;
  },

  downloadUrl(snap) {
    return `${snap.output_url}&download=1`;
  },

  async saveOutput(snap) {
    const a = document.createElement("a");
    a.href = this.downloadUrl(snap);
    a.download = snap.output_name || "cleaned";
    document.body.appendChild(a);
    a.click();
    a.remove();
  },

  async shareOutput() {
    return false;
  },
};

export default webApi;
