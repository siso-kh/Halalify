import { api } from "./api.js";

(() => {
  const $ = (id) => document.getElementById(id);
  const native = api.kind === "native";
  document.documentElement.classList.toggle("native-app", native);

  function errText(err, fallback) {
    return err instanceof Error && err.message ? err.message : fallback;
  }
  // Trim window for the job, only when the trim strip is shown and the handles moved.
  function currentTrim() {
    if (trimBuffer && trimSection && !trimSection.classList.contains("hidden")) {
      return {
        start: trimStart > 0 ? trimStart : null,
        end: trimEnd < trimBuffer.duration - 0.01 ? trimEnd : null,
      };
    }
    return { start: null, end: null };
  }

  // ---------- theme ----------
  const themeToggle = $("themeToggle");
  const root = document.documentElement;
  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    try { localStorage.setItem("voiceiso.theme", theme); } catch (_) {}
  }
  function initialTheme() {
    try {
      const saved = localStorage.getItem("voiceiso.theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return "dark";
  }
  applyTheme(initialTheme());
  themeToggle.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    drawViz();
    drawTrim();
    toast("Theme: " + next, "info");
  });

  // ---------- helpers ----------
  const drop = $("drop"), picker = $("picker"), pickBtn = $("pickBtn");
  const pickerName = $("pickerName");
  const dropPrompt = $("dropPrompt"), fileLine = $("fileLine");
  const fileName = $("fileName"), fileMeta = $("fileMeta");
  const modelSelect = $("model"), presetSelect = $("preset"), formatSelect = $("format");
  const backendSelect = $("backend");
  const go = $("go"), reset = $("reset"), hint = $("hint"), errorBox = $("errorBox");
  const runCard = $("runCard"), resultCard = $("resultCard");
  const stateEl = $("state"), timing = $("timing"), bar = $("bar"), runStats = $("runStats");
  const resultStats = $("resultStats");
  const origAudio = $("origAudio"), outAudio = $("outAudio"), download = $("download");
  const copyLink = $("copyLink");
  const tabOrig = $("tabOrig"), tabClean = $("tabClean");
  const playerBox = document.querySelector("#resultCard .player");
  const cancelBtn = $("cancelBtn");
  const urlInput = $("urlInput");
  const recentList = $("recentList"), recentEmpty = $("recentEmpty"), clearRecent = $("clearRecent");

  // ---------- comparison tool (feature 2) ----------
  const compareCard = $("compareCard");
  const cmpPreset = $("cmpPreset"), cmpModel = $("cmpModel"), cmpFormat = $("cmpFormat"), cmpBackend = $("cmpBackend");
  const cmpGo = $("cmpGo"), cmpHint = $("cmpHint"), cmpError = $("cmpError");
  const cmpProgress = $("cmpProgress"), cmpState = $("cmpState"), cmpTiming = $("cmpTiming"), cmpBar = $("cmpBar"), cmpRunStats = $("cmpRunStats");
  const cmpResults = $("cmpResults");
  const cmpAudioA = $("cmpAudioA"), cmpAudioB = $("cmpAudioB"), cmpAudioOrig = $("cmpAudioOrig");
  const cmpStatsA = $("cmpStatsA"), cmpStatsB = $("cmpStatsB");
  const cmpCanvasA = $("cmpCanvasA"), cmpCanvasB = $("cmpCanvasB");
  let jobA = null;
  let cmpPoll = null;

  // ---------- batch processing (feature 3) ----------
  const batchCard = $("batchCard");
  const batchPicker = $("batchPicker"), batchPickBtn = $("batchPickBtn"), batchPickerName = $("batchPickerName");
  const batchFileList = $("batchFileList");
  const batchPreset = $("batchPreset"), batchModel = $("batchModel"), batchFormat = $("batchFormat"), batchBackend = $("batchBackend");
  const batchGo = $("batchGo"), batchZip = $("batchZip"), batchHint = $("batchHint"), batchError = $("batchError");
  const batchProgress = $("batchProgress");
  let batchFiles = [];
  let batchJobIds = [];

  // Offline app: only WAV is produced on the device (no MP3 encoder is bundled yet).
  if (native) {
    for (const sel of [formatSelect, cmpFormat, batchFormat]) {
      if (!sel) continue;
      for (const opt of [...sel.options]) if (opt.value !== "wav") opt.remove();
    }
  }

  // ---------- drag-to-trim (feature 4) ----------
  const trimSection = $("trimSection");
  const trimCanvas = $("trimCanvas");
  const trimStartLabel = $("trimStartLabel");
  const trimEndLabel = $("trimEndLabel");
  const trimDurLabel = $("trimDurLabel");
  let trimBuffer = null;
  let trimStart = 0;
  let trimEnd = 0;
  let trimDragging = null; // 'start' | 'end'
  let trimCtx = trimCanvas ? trimCanvas.getContext("2d") : null;

  // ---------- DSP quick preview (feature 5) ----------
  const previewBtn = $("previewBtn");
  const previewResult = $("previewResult");
  const previewAudio = $("previewAudio");
  const previewHint = $("previewHint");

  let file = null;
  let poll = null;
  let job = null;
  let started = 0;
  let activeTab = "orig";

  function fmtBytes(n) {
    if (n == null) return "";
    if (n < 1024) return n + " B";
    if (n < 1048576) return (n / 1024).toFixed(0) + " KB";
    return (n / 1048576).toFixed(1) + " MB";
  }

  // ---------- settings persistence ----------
  const SETTINGS_KEY = "voiceiso.settings";
  function loadSettings() {
    try {
      const s = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      if (s.preset) presetSelect.value = s.preset;
      if (s.format) formatSelect.value = s.format;
      if (s.backend) backendSelect.value = s.backend;
    } catch (_) {}
  }
  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        preset: presetSelect.value,
        format: formatSelect.value,
        backend: backendSelect.value,
        model: modelSelect.value,
      }));
    } catch (_) {}
  }
  [presetSelect, formatSelect, backendSelect, modelSelect].forEach((el) => {
    el.addEventListener("change", saveSettings);
  });
  loadSettings();

  // ---------- toast ----------
  const toastHost = $("toastHost");
  function toast(message, kind = "info") {
    const t = document.createElement("div");
    t.className = "toast" + (kind === "success" ? " success" : kind === "error" ? " error" : "");
    t.textContent = message;
    toastHost.appendChild(t);
    setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity 300ms"; }, 2600);
    setTimeout(() => t.remove(), 3000);
  }

  // ---------- errors ----------
  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.add("visible");
  }
  function hideError() { errorBox.classList.remove("visible"); errorBox.textContent = ""; }

  function errorHint(message) {
    const m = (message || "").toLowerCase();
    if (m.includes("too large") || m.includes("larger than")) return "Try a shorter file or a lower bitrate.";
    if (m.includes("not an audio") || m.includes("file type")) return "Supported: MP3, WAV, M4A, FLAC, OGG, MP4, MOV, WEBM.";
    if (m.includes("could not reach") || m.includes("network")) return "Check your connection and retry.";
    if (m.includes("cancelled")) return "Job was cancelled.";
    if (m.includes("no separator") || m.includes("weights")) return "The separator model is missing or did not load.";
    return "Retry, or try a different preset/model.";
  }

  // ---------- models ----------
  function modelLabel(m) {
    // short, user-facing label: drop internal codes like (C1) and the stem suffix
    const name = String(m.name || "")
      .replace(/\s*\(C\d+\)\s*/g, " ")
      .replace(/,\s*vocals stem\s*/i, " ")
      .replace(/\s{2,}/g, " ")
      .trim();
    // keep the label short for phones; the size goes in the option title
    const licence = m.license && m.weights_bytes ? ` · ${m.license}` : "";
    return `${name}${licence}` + (m.available ? "" : " (unavailable)");
  }
  api.getModels()
    .then((models) => {
      modelSelect.innerHTML = "";
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = modelLabel(m);
        opt.disabled = !m.available;
        opt.title = m.available ? `${m.name}${m.weights_bytes ? ` · ${(m.weights_bytes / 1048576).toFixed(0)} MB` : ""}` : (m.unavailable_reason || "not available here");
        modelSelect.appendChild(opt);
      }
      // populate comparison model select with the same list
      if (cmpModel) {
        cmpModel.innerHTML = "";
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = modelLabel(m);
          opt.disabled = !m.available;
          cmpModel.appendChild(opt);
        }
        const cpref = cmpModel.querySelector('option[value="htdemucs"]:not([disabled])')
          || cmpModel.querySelector("option:not([disabled])");
        if (cpref) cpref.selected = true;
      }
      if (batchModel) {
        batchModel.innerHTML = "";
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = modelLabel(m);
          opt.disabled = !m.available;
          batchModel.appendChild(opt);
        }
        const bpref = batchModel.querySelector('option[value="htdemucs"]:not([disabled])')
          || batchModel.querySelector("option:not([disabled])");
        if (bpref) bpref.selected = true;
      }
      const preferred = modelSelect.querySelector('option[value="htdemucs"]:not([disabled])')
        || modelSelect.querySelector("option:not([disabled])");
      if (preferred) preferred.selected = true;
      try {
        const s = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
        if (s.model) {
          const o = modelSelect.querySelector(`option[value="${s.model}"]`);
          if (o && !o.disabled) o.selected = true;
        }
      } catch (_) {}
      const usable = models.filter((m) => m.available);
      if (!usable.length) {
        hint.textContent = "No separator works on this phone. The model file or the engine is missing.";
        go.disabled = true;
      }
      saveSettings();
    })
    .catch(() => { hint.textContent = "Could not load the list of separators."; });

  // ---------- file selection ----------
  function pick(f) {
    if (!f) return;
    file = f;
    hideError();
    try {
      const src = f.nativePath && api.fileUrl ? api.fileUrl(f.nativePath) : URL.createObjectURL(f);
      loadTrimBuffer(src);
    } catch (_) {}
    dropPrompt.classList.add("hidden");
    fileLine.classList.add("visible");
    fileName.textContent = f.name;
    fileMeta.textContent = fmtBytes(f.size);
    if (pickerName) pickerName.textContent = f.name;
    go.disabled = false;
    reset.classList.remove("hidden");
    hint.textContent = "";
    urlInput.value = "";
    if (previewResult) previewResult.classList.add("hidden");
    if (previewAudio) previewAudio.src = "";
    if (previewHint) previewHint.textContent = "DSP quick preview — removes steady noise, not music.";
  }

  // Offline app: use the native Android picker. The app copies the chosen file at once and
  // returns an uploadId, so jobs keep running when the WebView is closed.
  async function pickNativeFile() {
    try {
      if (pickBtn && !pickBtn.disabled) { pickBtn.disabled = true; pickBtn.textContent = "Preparing file…"; }
      const res = await api.pickFile(false);
      const f = res && res.files && res.files[0];
      if (f) pick({ name: f.name, size: f.size, uploadId: f.uploadId, nativePath: f.path });
    } catch (err) {
      const msg = errText(err, "Could not open the file picker.");
      toast(msg, "error");
    } finally {
      if (pickBtn) { pickBtn.disabled = false; pickBtn.textContent = "Choose a file"; }
    }
  }
  function chooseFile() {
    if (native) pickNativeFile();
    else picker.click();
  }

  picker.addEventListener("change", () => pick(picker.files[0]));
  if (pickBtn) pickBtn.addEventListener("click", () => chooseFile());
  // Tap anywhere on the drop area to open the file picker (the button already does this).
  drop.addEventListener("click", (e) => {
    if (e.target && e.target.closest && e.target.closest("#pickBtn")) return;
    chooseFile();
  });
  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("hover"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("hover"); })
  );
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));
  urlInput.addEventListener("change", () => { const v = urlInput.value.trim(); if (v) loadTrimBuffer(v); });

  function resetAll() {
    if (poll) { clearInterval(poll); poll = null; }
    // New file: do not leave the old job running in the background on the engine.
    if (job && job.id && (job.state === "queued" || job.state === "running")) {
      try { Promise.resolve(api.cancelJob(job.id)).catch(() => {}); } catch (_) {}
    }
    file = null;
    picker.value = "";
    if (pickerName) pickerName.textContent = "No file chosen";
    dropPrompt.classList.remove("hidden");
    fileLine.classList.remove("visible");
    go.disabled = true;
    reset.classList.add("hidden");
    runCard.classList.add("hidden");
    resultCard.classList.add("hidden");
    hideError();
    job = null;
    origAudio.src = "";
    outAudio.src = "";
    urlInput.value = "";
    if (trimSection) trimSection.classList.add("hidden");
    trimBuffer = null;
    if (previewResult) previewResult.classList.add("hidden");
    if (previewAudio) previewAudio.src = "";
    if (previewHint) previewHint.textContent = "DSP quick preview — removes steady noise, not music.";
    if (location.hash.startsWith("#job=")) history.replaceState(null, "", location.pathname);
  }
  reset.addEventListener("click", resetAll);

  // ---------- run ----------
  go.addEventListener("click", async () => {
    const urlVal = urlInput.value.trim();
    if (!file && !urlVal) return;

    hideError();
    go.disabled = true;
    go.textContent = native ? "Starting…" : "Uploading…";
    runCard.classList.remove("hidden");
    resultCard.classList.add("hidden");
    stateEl.textContent = "uploading";
    stateEl.className = "state";
    bar.value = 0;
    timing.textContent = "";
    runStats.textContent = "";
    resultStats.textContent = "";

    try {
      const trim = currentTrim();
      const payload = await api.startJob({
        file,
        url: urlVal || "",
        trimStart: trim.start,
        trimEnd: trim.end,
        settings: {
          preset: presetSelect.value,
          model: modelSelect.value,
          format: formatSelect.value,
          backend: backendSelect.value,
        },
        onProgress: (pct) => {
          bar.value = pct;
          timing.textContent = `upload ${Math.round(pct)}%`;
        },
      });
      go.textContent = "Clean this file";
      job = payload;
      started = performance.now();
      stateEl.textContent = "queued";
      bar.value = 0;
      timing.textContent = "";
      location.hash = "job=" + job.id;
      addRecent(job.id);
      poll = setInterval(tick, 700);
      tick();
    } catch (err) {
      go.textContent = "Clean this file";
      go.disabled = false;
      const msg = err instanceof Error && err.message ? err.message : "Could not start the job.";
      showError(msg + "\n" + errorHint(msg));
      stateEl.textContent = "failed";
      stateEl.className = "state error";
      toast(msg, "error");
    }
  });

  cancelBtn.addEventListener("click", async () => {
    if (!job || !job.id) return;
    try { await api.cancelJob(job.id); } catch (_) {}
    toast("Cancelled", "info");
  });

  async function tick() {
    if (!job) return;
    let snap;
    try {
      snap = await api.getJob(job.id);
    } catch (_) { return; }
    if (!snap || snap.error) return;
    job = snap;

    bar.value = snap.percent || (snap.state === "queued" ? 0 : bar.value);
    const secs = ((performance.now() - started) / 1000).toFixed(0);
    timing.textContent = `${secs}s`;

    if (snap.state === "queued") {
      stateEl.textContent = "waiting for the engine";
      stateEl.className = "state";
      runStats.innerHTML = snap.waiting_for
        ? `the engine is busy with <b>${escapeHtml(snap.waiting_for)}</b>`
        : "another job is still running";
    } else if (snap.state === "running") {
      const stage = snap.stage || "cleaning";
      stateEl.textContent = snap.percent > 0 ? `${stage} — ${snap.percent.toFixed(0)}%` : `${stage}…`;
      stateEl.className = "state";
      runStats.innerHTML = [
        `processed <b>${snap.processed_s.toFixed(1)}s</b> of <b>${(snap.duration_s || 0).toFixed(1)}s</b>`,
        `model <b>${snap.model}</b>`,
        `preset <b>${snap.preset}</b>`,
      ].join(" · ");
    } else if (snap.state === "done") {
      clearInterval(poll); poll = null;
      stateEl.textContent = "done";
      stateEl.className = "state";
      bar.value = 100;
      showResult(snap);
      toast("Cleaning done", "success");
    } else if (snap.state === "error") {
      clearInterval(poll); poll = null;
      stateEl.textContent = "failed";
      stateEl.className = "state error";
      const msg = snap.message || "the run failed";
      showError(msg + "\n" + errorHint(msg));
      go.disabled = false;
      toast(msg, "error");
    }
    renderRecent();
  }

  // ---------- A/B player ----------
  function setActiveTab(which) {
    activeTab = which;
    const playing = !(origAudio.paused && outAudio.paused);
    const t = which === "orig" ? outAudio.currentTime : origAudio.currentTime;
    if (which === "orig") {
      outAudio.classList.add("hidden");
      origAudio.classList.remove("hidden");
      playerBox.classList.add("active");
      try { origAudio.currentTime = t; } catch (_) {}
      if (playing) { outAudio.pause(); origAudio.play().catch(()=>{}); }
    } else {
      origAudio.classList.add("hidden");
      outAudio.classList.remove("hidden");
      playerBox.classList.add("active");
      try { outAudio.currentTime = t; } catch (_) {}
      if (playing) { origAudio.pause(); outAudio.play().catch(()=>{}); }
    }
    tabOrig.setAttribute("aria-selected", which === "orig" ? "true" : "false");
    tabClean.setAttribute("aria-selected", which === "clean" ? "true" : "false");
  }
  tabOrig.addEventListener("click", () => setActiveTab("orig"));
  tabClean.addEventListener("click", () => setActiveTab("clean"));

  function showResult(snap) {
    resultCard.classList.remove("hidden");
    runCard.classList.add("hidden");
    jobA = snap;
    if (compareCard) compareCard.classList.remove("hidden");
    const s = snap.summary || {};
    origAudio.src = api.inputUrl(snap);
    outAudio.src = api.outputUrl(snap);
    const dl = api.downloadUrl(snap);
    download.href = dl || "#";
    download.setAttribute("download", snap.output_name || "cleaned");
    const bits = [];
    if (s.rtf != null) bits.push(`speed <b>${s.rtf.toFixed(2)}× realtime</b>`);
    if (s.chunks != null) bits.push(`chunks <b>${s.chunks}</b>`);
    if (snap.output_bytes != null) bits.push(`size <b>${fmtBytes(snap.output_bytes)}</b>`);
    if (s.duration_s != null) bits.push(`length <b>${Number(s.duration_s).toFixed(2)}s</b>`);
    bits.push(`preset <b>${snap.preset}</b> v${s.preset_version ?? "?"}`);
    bits.push(`model <b>${snap.model}</b>`);
    resultStats.innerHTML = bits.join(" · ");
    go.disabled = false;
    stateEl.textContent = "done";
    runStats.innerHTML = "";
    setActiveTab("orig");
    loadVizBuffers(snap);
  }

  // ---------- visualization (feature 1) ----------
  const vizCanvas = $("vizCanvas");
  const vizWaveBtn = $("vizWave");
  const vizSpecBtn = $("vizSpec");
  let vizMode = "wave";
  let vizBuffers = { orig: null, clean: null };
  let vizCtx = vizCanvas ? vizCanvas.getContext("2d") : null;

  function setVizMode(mode) {
    vizMode = mode;
    if (vizWaveBtn) {
      vizWaveBtn.classList.toggle("active", mode === "wave");
      vizWaveBtn.setAttribute("aria-selected", mode === "wave" ? "true" : "false");
    }
    if (vizSpecBtn) {
      vizSpecBtn.classList.toggle("active", mode === "spec");
      vizSpecBtn.setAttribute("aria-selected", mode === "spec" ? "true" : "false");
    }
    drawViz();
  }
  if (vizWaveBtn) vizWaveBtn.addEventListener("click", () => setVizMode("wave"));
  if (vizSpecBtn) vizSpecBtn.addEventListener("click", () => setVizMode("spec"));

  async function decodeAudio(url) {
    try {
      const res = await fetch(url);
      const ab = await res.arrayBuffer();
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const buf = await ctx.decodeAudioData(ab);
      ctx.close();
      return buf;
    } catch (e) { return null; }
  }

  function drawWaveform(ctx, w, h, orig, clean, cleanColor = "#a78bfa") {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "rgba(0,0,0,0)";
    const mid = h / 2;
    // grid
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
    function draw(buf, color) {
      if (!buf) return;
      const data = buf.getChannelData(0);
      const step = Math.ceil(data.length / w);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let x = 0; x < w; x++) {
        let min = 1, max = -1;
        for (let i = 0; i < step; i++) {
          const v = data[x * step + i] || 0;
          if (v < min) min = v;
          if (v > max) max = v;
        }
        const yMin = mid + min * (mid - 4);
        const yMax = mid + max * (mid - 4);
        ctx.moveTo(x + 0.5, yMin);
        ctx.lineTo(x + 0.5, yMax);
      }
      ctx.stroke();
    }
    draw(orig, "#ff6b6b");
    draw(clean, cleanColor);
  }

  // in-place radix-2 FFT (re, im arrays, length power of 2)
  function fft(re, im) {
    const n = re.length;
    // bit reversal
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len;
      const wRe = Math.cos(ang), wIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let curRe = 1, curIm = 0;
        for (let j = 0; j < len / 2; j++) {
          const uRe = re[i + j], uIm = im[i + j];
          const vRe = re[i + j + len / 2] * curRe - im[i + j + len / 2] * curIm;
          const vIm = re[i + j + len / 2] * curIm + im[i + j + len / 2] * curRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + len / 2] = uRe - vRe;
          im[i + j + len / 2] = uIm - vIm;
          const nRe = curRe * wRe - curIm * wIm;
          curIm = curRe * wIm + curIm * wRe;
          curRe = nRe;
        }
      }
    }
  }

  function drawSpectrogram(ctx, w, h, buf) {
    ctx.clearRect(0, 0, w, h);
    if (!buf) return;
    const src = buf.getChannelData(0);
    // downsample to ~8 kHz
    const factor = Math.max(1, Math.round(buf.sampleRate / 8000));
    const data = new Float32Array(Math.floor(src.length / factor));
    for (let i = 0; i < data.length; i++) data[i] = src[i * factor];
    const sr = buf.sampleRate / factor;
    const fftSize = 256;
    const hop = 128;
    const bins = fftSize / 2;
    const frames = Math.floor((data.length - fftSize) / hop) + 1;
    if (frames < 1) return;
    const frameW = w / frames;
    const binH = h / bins;
    const re = new Float32Array(fftSize);
    const im = new Float32Array(fftSize);
    const win = new Float32Array(fftSize);
    for (let n = 0; n < fftSize; n++) win[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / (fftSize - 1));
    for (let f = 0; f < frames; f++) {
      const start = f * hop;
      for (let n = 0; n < fftSize; n++) {
        re[n] = (data[start + n] || 0) * win[n];
        im[n] = 0;
      }
      fft(re, im);
      for (let b = 0; b < bins; b++) {
        const mag = Math.hypot(re[b], im[b]);
        const db = 20 * Math.log10(mag + 1e-6);
        const t = Math.max(0, Math.min(1, (db + 70) / 70));
        const r = Math.round(255 * Math.min(1, t * 2));
        const g = Math.round(255 * Math.min(1, Math.max(0, t * 2 - 0.5)));
        const b_ = Math.round(255 * Math.max(0, 1 - t * 1.5));
        ctx.fillStyle = `rgb(${r},${g},${b_})`;
        const y = h - (b + 1) * binH;
        ctx.fillRect(f * frameW, y, Math.ceil(frameW) + 1, binH + 1);
      }
    }
  }

  // size a canvas backing store to its CSS size × device pixel ratio, so lines stay sharp
  function prepCanvas(canvas, cssHeight) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || canvas.getBoundingClientRect().width;
    if (!cssW) return;
    const targetW = Math.max(1, Math.floor(cssW * dpr));
    const targetH = Math.max(1, Math.floor(cssHeight * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
  }

  function drawViz() {
    if (!vizCtx || !vizCanvas || !vizCanvas.clientWidth) return;
    prepCanvas(vizCanvas, 160);
    const W = vizCanvas.width, H = vizCanvas.height;
    if (vizMode === "wave") {
      drawWaveform(vizCtx, W, H, vizBuffers.orig, vizBuffers.clean);
    } else {
      // spectrogram of cleaned (or original if no clean)
      drawSpectrogram(vizCtx, W, H, vizBuffers.clean || vizBuffers.orig);
    }
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { drawViz(); drawTrim(); }, 120);
  });

  async function loadVizBuffers(snap) {
    vizBuffers = { orig: null, clean: null };
    if (snap && snap.input_url) vizBuffers.orig = await decodeAudio(api.inputUrl(snap));
    if (snap && snap.output_url) vizBuffers.clean = await decodeAudio(api.outputUrl(snap));
    drawViz();
  }

  // ---------- comparison run ----------
  function showCmpError(msg) {
    if (!cmpError) return;
    cmpError.textContent = msg;
    cmpError.classList.add("visible");
  }
  function hideCmpError() {
    if (!cmpError) return;
    cmpError.classList.remove("visible");
    cmpError.textContent = "";
  }

  async function runComparison() {
    hideCmpError();
    const urlVal = urlInput.value.trim();
    if (!file && !urlVal) {
      showCmpError("Re-upload the file (or paste a URL) to run a comparison.");
      return;
    }
    cmpGo.disabled = true;
    cmpGo.textContent = "Uploading…";
    cmpProgress.classList.remove("hidden");
    cmpResults.classList.add("hidden");
    cmpState.textContent = "uploading";
    cmpBar.value = 0;
    cmpTiming.textContent = "";
    cmpRunStats.textContent = "";

    try {
      const trim = currentTrim();
      cmpGo.textContent = "Running…";
      const cmpJob = await api.startJob({
        file,
        url: urlVal || "",
        trimStart: trim.start,
        trimEnd: trim.end,
        settings: {
          preset: cmpPreset.value,
          model: cmpModel.value,
          format: cmpFormat.value,
          backend: cmpBackend.value,
        },
        onProgress: (pct) => { cmpBar.value = pct; },
      });
      // poll
      const startedAt = performance.now();
      await new Promise((resolve, reject) => {
        const iv = setInterval(async () => {
          try {
            const snap = await api.getJob(cmpJob.id).catch(() => null);
            if (!snap || snap.error) return;
            cmpState.textContent = snap.state === "running" ? `cleaning — ${snap.percent.toFixed(0)}%` : snap.state;
            cmpBar.value = snap.percent || (snap.state === "queued" ? 0 : cmpBar.value);
            const secs = ((performance.now() - startedAt) / 1000).toFixed(0);
            cmpTiming.textContent = `${secs}s`;
            if (snap.state === "done") {
              clearInterval(iv);
              resolve(snap);
            } else if (snap.state === "error") {
              clearInterval(iv);
              reject(new Error(snap.message || "the run failed"));
            }
          } catch (_) {}
        }, 700);
      }).then(async (snapB) => {
        // render comparison
        if (!jobA) { throw new Error("no baseline run"); }
        cmpAudioOrig.src = api.inputUrl(jobA);
        cmpAudioA.src = api.outputUrl(jobA);
        cmpAudioB.src = api.outputUrl(snapB);
        const bitsA = [];
        const sa = jobA.summary || {};
        if (sa.rtf != null) bitsA.push(`speed <b>${sa.rtf.toFixed(2)}× realtime</b>`);
        if (sa.chunks != null) bitsA.push(`chunks <b>${sa.chunks}</b>`);
        if (jobA.output_bytes != null) bitsA.push(`size <b>${fmtBytes(jobA.output_bytes)}</b>`);
        if (sa.duration_s != null) bitsA.push(`length <b>${Number(sa.duration_s).toFixed(2)}s</b>`);
        bitsA.push(`preset <b>${jobA.preset}</b>`);
        bitsA.push(`model <b>${jobA.model}</b>`);
        cmpStatsA.innerHTML = bitsA.join(" · ");
        const bitsB = [];
        const sb = snapB.summary || {};
        if (sb.rtf != null) bitsB.push(`speed <b>${sb.rtf.toFixed(2)}× realtime</b>`);
        if (sb.chunks != null) bitsB.push(`chunks <b>${sb.chunks}</b>`);
        if (snapB.output_bytes != null) bitsB.push(`size <b>${fmtBytes(snapB.output_bytes)}</b>`);
        if (sb.duration_s != null) bitsB.push(`length <b>${Number(sb.duration_s).toFixed(2)}s</b>`);
        bitsB.push(`preset <b>${snapB.preset}</b>`);
        bitsB.push(`model <b>${snapB.model}</b>`);
        cmpStatsB.innerHTML = bitsB.join(" · ");

        cmpResults.classList.remove("hidden");
        // draw waveforms
        prepCanvas(cmpCanvasA, 120);
        prepCanvas(cmpCanvasB, 120);
        const ctxA = cmpCanvasA.getContext("2d");
        const ctxB = cmpCanvasB.getContext("2d");
        const origBuf = await decodeAudio(api.inputUrl(jobA));
        const aBuf = await decodeAudio(api.outputUrl(jobA));
        const bBuf = await decodeAudio(api.outputUrl(snapB));
        drawWaveform(ctxA, cmpCanvasA.width, cmpCanvasA.height, origBuf, aBuf, "#a78bfa");
        drawWaveform(ctxB, cmpCanvasB.width, cmpCanvasB.height, origBuf, bBuf, "#60a5fa");
        toast("Comparison ready", "success");
      });
    } catch (err) {
      const msg = err instanceof Error && err.message ? err.message : "Comparison failed.";
      showCmpError(msg + "\n" + errorHint(msg));
      cmpState.textContent = "failed";
      cmpState.className = "state error";
      toast(msg, "error");
    } finally {
      cmpGo.disabled = false;
      cmpGo.textContent = "Run comparison";
    }
  }

  if (cmpGo) cmpGo.addEventListener("click", runComparison);

  copyLink.addEventListener("click", async () => {
    if (native) {
      if (!jobA) return;
      try { await api.shareOutput(jobA); } catch (err) { toast(errText(err, "Could not share the result."), "error"); }
      return;
    }
    try {
      await navigator.clipboard.writeText(location.href);
      toast("Link copied", "success");
    } catch (_) {
      toast("Copy failed", "error");
    }
  });
  if (native) {
    copyLink.textContent = "Share result";
    download.textContent = "Save to Music";
  }
  download.addEventListener("click", async (e) => {
    if (!native || !jobA) return;
    e.preventDefault();
    try {
      await api.saveOutput(jobA);
      toast("Saved to Music/VoiceIso", "success");
    } catch (err) {
      toast(errText(err, "Could not save the result."), "error");
    }
  });

  // ---------- batch logic ----------
  function showBatchError(msg) {
    if (!batchError) return;
    batchError.textContent = msg;
    batchError.classList.add("visible");
  }
  function hideBatchError() {
    if (!batchError) return;
    batchError.classList.remove("visible");
    batchError.textContent = "";
  }

  function renderBatchFileList() {
    if (!batchFileList) return;
    batchFileList.innerHTML = "";
    if (!batchFiles.length) {
      if (batchPickerName) batchPickerName.textContent = "No files chosen";
      return;
    }
    if (batchPickerName) batchPickerName.textContent = `${batchFiles.length} file(s) chosen`;
    batchFiles.forEach((f, i) => {
      const li = document.createElement("li");
      li.className = "recent-item";
      li.innerHTML = `<div class="ri-main"><div class="ri-name">${escapeHtml(f.name)}</div><div class="ri-meta">${fmtBytes(f.size)}</div></div>`;
      batchFileList.appendChild(li);
    });
  }

  if (batchPickBtn) batchPickBtn.addEventListener("click", async () => {
    if (!native) { if (batchPicker) batchPicker.click(); return; }
    try {
      if (batchPickBtn.disabled) return;
      batchPickBtn.disabled = true;
      const res = await api.pickFile(true);
      const files = (res && res.files) || [];
      batchFiles = files.map((f) => ({ name: f.name, size: f.size, uploadId: f.uploadId, nativePath: f.path }));
      renderBatchFileList();
    } catch (err) {
      showBatchError(errText(err, "Could not open the file picker."));
    } finally {
      batchPickBtn.disabled = false;
    }
  });
  if (batchPicker) batchPicker.addEventListener("change", () => {
    batchFiles = Array.from(batchPicker.files || []);
    renderBatchFileList();
  });

  async function runBatch() {
    hideBatchError();
    if (!batchFiles.length) {
      showBatchError("Choose at least one file.");
      return;
    }
    batchGo.disabled = true;
    batchZip.disabled = true;
    batchJobIds = [];
    if (batchProgress) { batchProgress.classList.remove("hidden"); batchProgress.innerHTML = ""; }
    if (batchHint) batchHint.textContent = "Uploading…";

    try {
      // create jobs sequentially
      for (const f of batchFiles) {
        const created = await api.startJob({
          file: f,
          trimStart: null,
          trimEnd: null,
          settings: {
            preset: batchPreset.value,
            model: batchModel.value,
            format: batchFormat.value,
            backend: batchBackend.value,
          },
        });
        const jobId = created.id;
        batchJobIds.push(jobId);
        addRecent(jobId);
        const line = document.createElement("div");
        line.className = "batch-line";
        line.id = `batch-${jobId}`;
        line.innerHTML = `${escapeHtml(f.name)} — <span class="bl-state">queued</span>`;
        if (batchProgress) batchProgress.appendChild(line);
      }
      if (batchHint) batchHint.textContent = "Processing…";

      // poll all until done
      await new Promise((resolve) => {
        const iv = setInterval(async () => {
          let allDone = true;
          for (const jid of batchJobIds) {
            try {
              const snap = await api.getJob(jid).catch(() => null);
              if (!snap) { allDone = false; continue; }
              const el = document.getElementById(`batch-${jid}`);
              const st = el ? el.querySelector(".bl-state") : null;
              if (snap.state === "done") {
                if (st) st.textContent = "done";
              } else if (snap.state === "error") {
                if (st) st.textContent = "failed";
              } else {
                allDone = false;
                if (st) st.textContent = `${snap.state} ${Math.round(snap.percent || 0)}%`;
              }
            } catch (_) { allDone = false; }
          }
          if (allDone) { clearInterval(iv); resolve(); }
        }, 1000);
      });

      batchZip.disabled = false;
      if (batchHint) batchHint.textContent = "All done — download ZIP";
      toast("Batch done", "success");
    } catch (err) {
      const msg = err instanceof Error && err.message ? err.message : "Batch failed.";
      showBatchError(msg + "\n" + errorHint(msg));
      if (batchHint) batchHint.textContent = "failed";
      toast(msg, "error");
    } finally {
      batchGo.disabled = false;
    }
  }

  if (native && batchZip) batchZip.textContent = "Save ZIP";
  if (batchGo) batchGo.addEventListener("click", runBatch);
  if (batchZip) batchZip.addEventListener("click", async () => {
    if (!batchJobIds.length) return;
    try {
      await api.saveZip(batchJobIds);
      if (native) toast("Batch ZIP saved", "success");
    } catch (err) {
      toast(errText(err, "Could not save the ZIP."), "error");
    }
  });

  // ---------- trim logic ----------
  function drawTrim() {
    if (!trimCtx || !trimCanvas || !trimBuffer) return;
    const w = trimCanvas.width, h = trimCanvas.height;
    const dpr = window.devicePixelRatio || 1;
    if (trimCanvas.clientWidth && trimCanvas.width !== Math.floor(trimCanvas.clientWidth * dpr)) {
      trimCanvas.width = Math.floor(trimCanvas.clientWidth * dpr);
      trimCanvas.height = Math.floor(80 * dpr);
    }
    const W = trimCanvas.width, H = trimCanvas.height;
    trimCtx.clearRect(0, 0, W, H);
    const data = trimBuffer.getChannelData(0);
    const dur = trimBuffer.duration;
    const mid = H / 2;
    const step = Math.ceil(data.length / W);
    const light = document.documentElement.getAttribute("data-theme") === "light";
    // waveform
    trimCtx.strokeStyle = light ? "rgba(15,23,42,0.55)" : "rgba(255,255,255,0.35)";
    trimCtx.lineWidth = 1;
    trimCtx.beginPath();
    for (let x = 0; x < W; x++) {
      let min = 1, max = -1;
      for (let i = 0; i < step; i++) {
        const v = data[x * step + i] || 0;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yMin = mid + min * (mid - 2);
      const yMax = mid + max * (mid - 2);
      trimCtx.moveTo(x + 0.5, yMin);
      trimCtx.lineTo(x + 0.5, yMax);
    }
    trimCtx.stroke();
    // shaded selected region
    const xStart = (trimStart / dur) * W;
    const xEnd = (trimEnd / dur) * W;
    trimCtx.fillStyle = light ? "rgba(124, 58, 237, 0.12)" : "rgba(167, 139, 250, 0.16)";
    trimCtx.fillRect(xStart, 0, xEnd - xStart, H);
    // handles
    function handle(x, color) {
      trimCtx.strokeStyle = color;
      trimCtx.lineWidth = 2;
      trimCtx.beginPath();
      trimCtx.moveTo(x, 0);
      trimCtx.lineTo(x, H);
      trimCtx.stroke();
    }
    handle(xStart, light ? "#dc2626" : "#ff6b6b");
    handle(xEnd, light ? "#7c3aed" : "#a78bfa");
    if (trimStartLabel) trimStartLabel.textContent = trimStart.toFixed(2);
    if (trimEndLabel) trimEndLabel.textContent = trimEnd.toFixed(2);
    if (trimDurLabel) trimDurLabel.textContent = (trimEnd - trimStart).toFixed(2);
  }

  async function loadTrimBuffer(url) {
    const buf = await decodeAudio(url);
    if (!buf) return;
    trimBuffer = buf;
    trimStart = 0;
    trimEnd = buf.duration;
    if (trimSection) trimSection.classList.remove("hidden");
    drawTrim();
  }

  // redraw when the optional trim panel is opened
  if (trimSection) trimSection.addEventListener("toggle", () => drawTrim());

  // pointer drag on trim canvas
  if (trimCanvas) {
    trimCanvas.addEventListener("pointerdown", (e) => {
      if (!trimBuffer) return;
      const rect = trimCanvas.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (trimCanvas.width / rect.width);
      const dur = trimBuffer.duration;
      const W = trimCanvas.width;
      const xs = (trimStart / dur) * W;
      const xe = (trimEnd / dur) * W;
      if (Math.abs(x - xs) < 8) trimDragging = "start";
      else if (Math.abs(x - xe) < 8) trimDragging = "end";
      else trimDragging = null;
    });
    trimCanvas.addEventListener("pointermove", (e) => {
      if (!trimDragging || !trimBuffer) return;
      const rect = trimCanvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(trimCanvas.width, (e.clientX - rect.left) * (trimCanvas.width / rect.width)));
      const dur = trimBuffer.duration;
      const W = trimCanvas.width;
      const t = (x / W) * dur;
      if (trimDragging === "start") trimStart = Math.max(0, Math.min(t, trimEnd - 0.1));
      else trimEnd = Math.min(dur, Math.max(t, trimStart + 0.1));
      drawTrim();
    });
    window.addEventListener("pointerup", () => { trimDragging = null; });
  }

  // hook into file pick: show trim after selection
  const origPick = pick;
  // wrap pick by overriding: we'll call loadTrimBuffer in pick via monkey patch below

  // ---------- DSP quick preview logic ----------
  async function runPreview() {
    const urlVal = urlInput.value.trim();
    if (!file && !urlVal) { toast("Choose a file first", "error"); return; }
    if (previewBtn) previewBtn.disabled = true;
    if (previewHint) previewHint.textContent = "Running DSP…";
    if (previewResult) previewResult.classList.remove("hidden");
    try {
      const trim = currentTrim();
      const created = await api.startJob({
        file,
        url: urlVal || "",
        trimStart: trim.start,
        trimEnd: trim.end,
        settings: { preset: presetSelect.value, model: "dsp-baseline", format: "wav", backend: "torch" },
        onProgress: (pct) => {
          if (previewHint) previewHint.textContent = `Running DSP… ${Math.round(pct)}%`;
        },
      });
      const jobId = created.id;
      // poll
      await new Promise((resolve, reject) => {
        const iv = setInterval(async () => {
          const snap = await api.getJob(jobId).catch(() => null);
          if (!snap) return;
          if (snap.state === "done") {
            clearInterval(iv);
            if (previewAudio) previewAudio.src = api.outputUrl(snap);
            if (previewHint) previewHint.textContent = "DSP quick preview ready.";
            resolve();
          } else if (snap.state === "error") {
            clearInterval(iv);
            reject(new Error(snap.message || "preview failed"));
          }
        }, 700);
      });
    } catch (err) {
      const msg = err instanceof Error && err.message ? err.message : "Preview failed.";
      if (previewHint) previewHint.textContent = msg;
      toast(msg, "error");
    } finally {
      if (previewBtn) previewBtn.disabled = false;
    }
  }

  if (previewBtn) previewBtn.addEventListener("click", runPreview);

  // ---------- recent jobs ----------
  const RECENT_KEY = "voiceiso.recent";
  function getRecent() {
    try { return (JSON.parse(localStorage.getItem(RECENT_KEY) || "[]") || []).slice(0, 5); } catch (_) { return []; }
  }
  function setRecent(list) {
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 5))); } catch (_) {}
  }
  function addRecent(id) {
    const list = getRecent().filter((x) => x !== id);
    list.unshift(id);
    setRecent(list);
    renderRecent();
  }
  async function removeRecent(id) {
    setRecent(getRecent().filter((x) => x !== id));
    try { await api.deleteJob(id); } catch (_) {}
    renderRecent();
  }
  let renderRecentPending = false;
  let renderRecentRunning = false;
  async function renderRecent() {
    if (renderRecentRunning) { renderRecentPending = true; return; }
    renderRecentRunning = true;
    try {
    const ids = getRecent();
    recentList.innerHTML = "";
    if (!ids.length) { recentEmpty.classList.remove("hidden"); return; }
    recentEmpty.classList.add("hidden");
    for (const id of ids) {
      let snap = null;
      try {
        snap = await api.getJob(id);
      } catch (_) {}
      const li = document.createElement("li");
      li.className = "recent-item";
      const name = snap ? (snap.source_name || id) : id;
      const state = snap ? snap.state : "gone";
      const pillClass = state === "done" ? "done" : state === "error" ? "error" : (state === "running" || state === "queued") ? "running" : "";
      const meta = snap
        ? `${snap.preset} · ${snap.model} · ${snap.percent?.toFixed(0) ?? 0}%`
        : "expired";
      li.innerHTML = `
        <div class="ri-main">
          <div class="ri-name">${escapeHtml(name)}</div>
          <div class="ri-meta">${escapeHtml(meta)}</div>
        </div>
        <span class="state-pill ${pillClass}">${escapeHtml(state)}</span>
        <div class="ri-actions">
          <button data-act="open" data-id="${id}">Open</button>
          <button data-act="del" data-id="${id}">Delete</button>
        </div>`;
      recentList.appendChild(li);
    }
    recentList.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        const id = b.getAttribute("data-id");
        if (b.getAttribute("data-act") === "open") loadJob(id);
        else removeRecent(id);
      });
    });
    } finally {
      renderRecentRunning = false;
      if (renderRecentPending) { renderRecentPending = false; renderRecent(); }
    }
  }
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  async function loadJob(id) {
    try {
      if (poll) { clearInterval(poll); poll = null; }
      let snap;
      try {
        snap = await api.getJob(id);
      } catch (err) {
        if (err && err.status === 404) {
          toast("Job not found", "error");
          removeRecent(id);
        } else {
          toast("Could not load job", "error");
        }
        return;
      }
      job = snap;
      started = performance.now();
      runCard.classList.remove("hidden");
      stateEl.textContent = snap.state;
      stateEl.className = "state" + (snap.state === "error" ? " error" : "");
      bar.value = snap.percent || 0;
      timing.textContent = "";
      if (snap.state === "done") {
        showResult(snap);
      } else if (snap.state === "error") {
        showError((snap.message || "the run failed") + "\n" + errorHint(snap.message));
      } else {
        poll = setInterval(tick, 700);
        tick();
      }
      location.hash = "job=" + id;
    } catch (_) { toast("Could not load job", "error"); }
  }

  clearRecent.addEventListener("click", () => {
    setRecent([]);
    renderRecent();
    toast("Recent jobs cleared", "info");
  });

  // ---------- URL hash re-attach ----------
  function checkHash() {
    const m = location.hash.match(/job=([0-9a-f]{12})/);
    if (m) loadJob(m[1]);
  }
  window.addEventListener("hashchange", checkHash);

  // ---------- keyboard shortcuts ----------
  const shortcuts = $("shortcuts");
  function toggleShortcuts(show) {
    shortcuts.classList.toggle("hidden", !show);
  }
  $("shortcutsBtn").addEventListener("click", () => toggleShortcuts(true));
  $("closeShortcuts").addEventListener("click", () => toggleShortcuts(false));
  shortcuts.addEventListener("click", (e) => { if (e.target === shortcuts) toggleShortcuts(false); });
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "?") { e.preventDefault(); toggleShortcuts(true); }
    else if (e.key === "t" || e.key === "T") {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      drawViz();
      drawTrim();
    } else if (e.key === "Escape") {
      if (!shortcuts.classList.contains("hidden")) toggleShortcuts(false);
      else if (job && (job.state === "running" || job.state === "queued")) cancelBtn.click();
    } else if (e.key === " ") {
      const a = activeTab === "orig" ? origAudio : outAudio;
      if (resultCard.classList.contains("hidden")) return;
      e.preventDefault();
      if (a.paused) a.play().catch(()=>{}); else a.pause();
    } else if (e.key === "Enter" && document.activeElement === drop) {
      e.preventDefault(); chooseFile();
    }
  });

  // ---------- self-test (diagnostics, app only) ----------
  const diag = $("diag"), selfTestGo = $("selfTestGo"), selfTestShare = $("selfTestShare");
  const selfTestHint = $("selfTestHint"), selfTestSteps = $("selfTestSteps");
  let selfTestPoll = null;

  function renderSelfTest(st) {
    if (!st || !selfTestSteps) return;
    const steps = st.steps || [];
    selfTestSteps.innerHTML = steps.map((s) => {
      const mark = s.status === "pass" ? "✓" : s.status === "fail" ? "✗" : s.status === "running" ? "…" : s.status === "skip" ? "–" : "·";
      const ms = s.ms ? ` · ${s.ms} ms` : "";
      const detail = s.detail ? `<div class="st-detail">${escapeHtml(s.detail)}</div>` : "";
      return `<li class="st-item st-${escapeHtml(s.status)}"><span class="st-mark" aria-hidden="true">${mark}</span>` +
        `<div class="st-body"><div class="st-name">${escapeHtml(s.name)}${ms}</div>${detail}</div>` +
        `<span class="st-status">${escapeHtml(s.status)}</span></li>`;
    }).join("");
    if (selfTestHint) {
      if (st.running) {
        const done = steps.filter((s) => s.status === "pass" || s.status === "fail" || s.status === "skip").length;
        selfTestHint.textContent = `Running self-test… ${Number(st.elapsed_s || 0).toFixed(0)}s (step ${Math.min(done + 1, steps.length)} of ${steps.length})`;
      } else if (st.finished) {
        selfTestHint.textContent = (st.passed ? "All steps passed" : "Self-test failed — open the ✗ step") + ` · ${Number(st.elapsed_s || 0).toFixed(0)}s`;
      } else {
        selfTestHint.textContent = "Not run yet. It takes about 15–60 s, mostly the htdemucs model load.";
      }
    }
    if (selfTestShare) selfTestShare.disabled = !(st.log_available || st.finished);
  }

  async function refreshSelfTest() {
    if (!native || !api.getSelfTest) return null;
    let st = null;
    try { st = await api.getSelfTest(); } catch (_) { return null; }
    renderSelfTest(st);
    if (st && st.running) {
      if (!selfTestPoll) selfTestPoll = setInterval(refreshSelfTest, 700);
    } else if (selfTestPoll) {
      clearInterval(selfTestPoll); selfTestPoll = null;
    }
    return st;
  }

  if (selfTestGo) selfTestGo.addEventListener("click", async () => {
    if (!native || !api.runSelfTest) return;
    selfTestGo.disabled = true;
    if (selfTestHint) selfTestHint.textContent = "Starting self-test…";
    try {
      const st = await api.runSelfTest("all");
      renderSelfTest(st);
      if (!selfTestPoll) selfTestPoll = setInterval(refreshSelfTest, 700);
    } catch (err) {
      if (selfTestHint) selfTestHint.textContent = errText(err, "Could not start the self-test.");
    } finally {
      selfTestGo.disabled = false;
    }
  });
  if (selfTestShare) selfTestShare.addEventListener("click", async () => {
    if (!native || !api.shareSelfTest) return;
    try { await api.shareSelfTest(); } catch (err) { toast(errText(err, "Could not share the log."), "error"); }
  });

  // ---------- init ----------
  renderRecent();
  checkHash();
  if (native) {
    (async () => {
      try {
        const cmd = api.getLaunchCommand ? await api.getLaunchCommand() : null;
        if (cmd && cmd.open_job) loadJob(cmd.open_job);
        if (cmd && cmd.self_test && diag) diag.open = true;
      } catch (_) {}
      const st = await refreshSelfTest();
      if (st && st.running && diag) diag.open = true;
    })();
  }
})();
