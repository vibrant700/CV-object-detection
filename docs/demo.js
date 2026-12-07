const get = (id) => document.getElementById(id);
const monitor = document.querySelector(".monitor");
const stage = get("stage");
const video = get("video");
const overlay = get("overlay");
const graphics = overlay.getContext("2d");
const frame = document.createElement("canvas");
const capture = frame.getContext("2d", { alpha: false, willReadFrequently: true });
const tabs = [...document.querySelectorAll(".source-tab")];
const sampleList = get("sample-list");
const previewTitle = get("preview-title");
const fileInput = get("file-input");
const cameraAction = get("camera-action");
const playback = get("playback");
const centerPlay = get("center-play");
const progress = get("progress");
const notice = get("source-notice");
const detectionError = get("detection-error");

const SAMPLE_TITLES = {
  "four_people_watchTV.mp4": "客厅观赛",
  "mixed_six_video.mp4": "多场景合集",
};

let mode = "sample";
let samples = [];
let selectedSample = 0;
let selectedFile = null;
let fileUrl = null;
let stream = null;
let cameraRequest = 0;
let openingCamera = false;
let ready = false;
let infoError = "";
let maxWidth = 480;
let revision = 0;
let lastFrameTime = -1;
let boxes = [];
let busy = false;
let completionTimes = [];
let worker = null;
let requestId = 0;
let pendingMeta = null;

function notifySource(message = "", isError = false) {
  notice.textContent = message;
  notice.classList.toggle("failed", isError);
}

function showEmpty(message) {
  get("empty-message").textContent = message;
  get("stage-empty").hidden = false;
}

function formatTime(seconds) {
  const s = Math.floor(Number.isFinite(seconds) ? seconds : 0);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function setPlaybackButton(label, icon, disabled) {
  playback.setAttribute("aria-label", label);
  playback.title = label;
  playback.firstElementChild.className = `${icon}-icon`;
  playback.disabled = disabled;
}

function updateTransport() {
  const hasMedia = !!video.videoWidth;
  const playing = hasMedia && !video.paused && !video.ended;
  const cameraOn = mode === "camera" && !!stream;
  const running = (mode === "camera" ? cameraOn : playing) && hasMedia;
  monitor.classList.toggle("running", running);
  centerPlay.hidden = !hasMedia || mode === "camera" || playing;
  cameraAction.disabled = openingCamera;
  cameraAction.textContent = openingCamera ? "正在打开…" : cameraOn ? "关闭摄像头" : "打开摄像头";

  if (mode === "camera") {
    get("source-status").textContent = running ? "实时检测" : openingCamera ? "等待授权" : "待开启";
    setPlaybackButton(cameraOn ? "关闭摄像头" : "打开摄像头", cameraOn ? "stop" : "play", openingCamera);
    progress.disabled = true;
    progress.value = 0;
    get("timecode").textContent = running ? formatTime(video.currentTime) : "00:00";
  } else {
    get("source-status").textContent = hasMedia
      ? playing ? (mode === "sample" ? "播放中" : "实时检测") : video.ended ? "播放结束" : "已暂停"
      : "等待画面";
    setPlaybackButton(playing ? "暂停视频" : video.ended ? "重播视频" : "播放视频", playing ? "pause" : "play", !hasMedia);
    progress.disabled = !Number.isFinite(video.duration) || video.duration <= 0;
    progress.value = progress.disabled ? 0 : Math.round(video.currentTime / video.duration * 1000);
    get("timecode").textContent = `${formatTime(video.currentTime)} / ${formatTime(video.duration)}`;
  }
  if (!running) {
    completionTimes = [];
    get("detection-fps").textContent = "—";
  }
}

function drawBoxes() {
  if (mode === "sample") return;
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  const pw = Math.round(width * dpr);
  const ph = Math.round(height * dpr);
  if (overlay.width !== pw || overlay.height !== ph) {
    overlay.width = pw;
    overlay.height = ph;
  }
  graphics.setTransform(dpr, 0, 0, dpr, 0, 0);
  graphics.clearRect(0, 0, width, height);
  if (!video.videoWidth || !boxes.length) return;

  const fit = Math.min(width / video.videoWidth, height / video.videoHeight);
  const iw = video.videoWidth * fit;
  const ih = video.videoHeight * fit;
  const left = (width - iw) / 2;
  const top = (height - ih) / 2;

  graphics.save();
  graphics.beginPath();
  graphics.rect(left, top, iw, ih);
  graphics.clip();
  for (const box of boxes) {
    const x = left + box.x * iw;
    const y = top + box.y * ih;
    const w = box.width * iw;
    const h = box.height * ih;
    const b = Math.min(w / 3, h / 3, 15);
    graphics.lineWidth = 3;
    graphics.strokeStyle = "#004d60";
    graphics.strokeRect(x, y, w, h);
    graphics.lineWidth = 1.5;
    graphics.strokeStyle = "#defafe";
    graphics.strokeRect(x, y, w, h);
    graphics.beginPath();
    graphics.moveTo(x, y + b); graphics.lineTo(x, y); graphics.lineTo(x + b, y);
    graphics.moveTo(x + w - b, y); graphics.lineTo(x + w, y); graphics.lineTo(x + w, y + b);
    graphics.moveTo(x + w, y + h - b); graphics.lineTo(x + w, y + h); graphics.lineTo(x + w - b, y + h);
    graphics.moveTo(x + b, y + h); graphics.lineTo(x, y + h); graphics.lineTo(x, y + h - b);
    graphics.lineWidth = 5; graphics.strokeStyle = "#004d60"; graphics.stroke();
    graphics.lineWidth = 3; graphics.strokeStyle = "#defafe"; graphics.stroke();
  }
  graphics.restore();
}

function clearDetection() {
  revision += 1;
  boxes = [];
  lastFrameTime = -1;
  completionTimes = [];
  pendingMeta = null;
  if (worker) worker.postMessage({ type: "reset" });
  get("face-count").textContent = "—";
  get("latency").textContent = "—";
  get("detection-fps").textContent = "—";
  detectionError.hidden = mode === "sample" || !infoError;
  if (infoError) detectionError.textContent = infoError;
  drawBoxes();
}

function resetMedia() {
  cameraRequest += 1;
  openingCamera = false;
  video.pause();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  video.removeAttribute("src");
  video.removeAttribute("poster");
  video.load();
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = null;
  clearDetection();
  updateTransport();
}

function loadSample() {
  resetMedia();
  const sample = samples[selectedSample];
  previewTitle.textContent = sample?.title || "示例视频";
  [...sampleList.children].forEach((btn, idx) => {
    if (btn instanceof HTMLButtonElement) btn.setAttribute("aria-pressed", String(idx === selectedSample));
  });
  if (!sample) {
    showEmpty(infoError ? "无法加载示例视频" : ready ? "暂无示例视频，可切换到上传或摄像头" : "正在加载示例视频");
    return;
  }
  showEmpty("正在加载示例视频");
  video.muted = false;
  video.poster = sample.posterUrl;
  video.src = sample.url;
  video.load();
}

function renderSampleList() {
  if (!samples.length) {
    const p = document.createElement("p");
    p.className = "sample-list-message";
    p.textContent = "暂无示例视频";
    sampleList.replaceChildren(p);
    return;
  }
  sampleList.replaceChildren(...samples.map((sample, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-card";
    btn.setAttribute("aria-pressed", String(idx === selectedSample));
    const img = document.createElement("img");
    img.className = "sample-thumbnail";
    img.alt = "";
    img.src = sample.posterUrl;
    const span = document.createElement("span");
    span.className = "sample-name";
    span.textContent = sample.title;
    btn.append(img, span);
    btn.addEventListener("click", () => {
      if (selectedSample !== idx || video.error) {
        selectedSample = idx;
        notifySource();
        loadSample();
      }
      if (video.paused) void togglePlayback();
    });
    return btn;
  }));
}

function loadUpload() {
  resetMedia();
  previewTitle.textContent = selectedFile?.name || "上传视频";
  notifySource();
  showEmpty(selectedFile ? "正在读取本地视频" : "选择要检测的视频");
  if (!selectedFile) return;
  fileUrl = URL.createObjectURL(selectedFile);
  video.muted = false;
  video.src = fileUrl;
  video.load();
}

function updateSourcePanels() {
  for (const tab of tabs) {
    const selected = tab.dataset.mode === mode;
    tab.setAttribute("aria-pressed", String(selected));
    get(`${tab.dataset.mode}-panel`).hidden = !selected;
  }
  const showingSample = mode === "sample";
  overlay.hidden = showingSample;
  get("live-results").hidden = showingSample;
}

function changeMode(next) {
  if (mode === next) return;
  mode = next;
  notifySource();
  updateSourcePanels();
  if (mode === "sample") loadSample();
  else if (mode === "upload") loadUpload();
  else {
    resetMedia();
    previewTitle.textContent = "电脑摄像头";
    showEmpty("打开摄像头开始实时检测");
  }
}

async function toggleCamera() {
  if (stream) {
    resetMedia();
    notifySource();
    showEmpty("打开摄像头开始实时检测");
    return;
  }
  if (openingCamera) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    notifySource("当前页面无法使用摄像头，请通过 HTTPS 或本机地址打开。", true);
    return;
  }

  const req = ++cameraRequest;
  openingCamera = true;
  updateTransport();
  notifySource("请在浏览器中允许访问摄像头。");
  try {
    const incoming = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    });
    if (req !== cameraRequest) {
      incoming.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = incoming;
    stream.getVideoTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        if (stream !== incoming) return;
        resetMedia();
        showEmpty("摄像头已断开");
        notifySource("请重新打开摄像头。", true);
      });
    });
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    if (req === cameraRequest) notifySource();
  } catch (error) {
    if (req !== cameraRequest) return;
    resetMedia();
    showEmpty("无法打开摄像头");
    notifySource(
      error.name === "NotAllowedError" ? "请允许浏览器访问摄像头后重试。"
        : error.name === "NotFoundError" ? "没有找到可用的摄像头。"
        : "请检查摄像头连接，或关闭正在占用摄像头的应用。",
      true
    );
  } finally {
    if (req === cameraRequest) {
      openingCamera = false;
      updateTransport();
    }
  }
}

async function togglePlayback() {
  if (mode === "camera") return toggleCamera();
  if (!video.paused) {
    video.pause();
    return;
  }
  if (video.ended) video.currentTime = 0;
  try {
    await video.play();
  } catch (error) {
    if (error.name !== "AbortError") {
      notifySource(mode === "sample" ? "无法播放此示例，请选择其他视频。" : "无法播放此视频，请尝试其他文件。", true);
    }
  }
}

function detectFrame() {
  if (!worker || !ready || busy) return;
  busy = true;
  const currentRevision = revision;
  const mediaTime = video.currentTime;
  lastFrameTime = mediaTime;

  const ratio = Math.min(1, maxWidth / Math.max(video.videoWidth, video.videoHeight));
  const tw = Math.max(1, Math.round(video.videoWidth * ratio));
  const th = Math.max(1, Math.round(video.videoHeight * ratio));
  if (frame.width !== tw || frame.height !== th) {
    frame.width = tw;
    frame.height = th;
  }

  capture.drawImage(video, 0, 0, frame.width, frame.height);
  const imageData = capture.getImageData(0, 0, frame.width, frame.height);
  const id = ++requestId;
  pendingMeta = { id, currentRevision, mediaTime };
  worker.postMessage(
    { type: "detect", id, width: frame.width, height: frame.height, buffer: imageData.data.buffer },
    [imageData.data.buffer]
  );
}

function handleWorkerResult(msg) {
  const meta = pendingMeta;
  pendingMeta = null;
  busy = false;
  if (meta && meta.id === msg.id && meta.currentRevision === revision) {
    detectionError.hidden = true;
    get("latency").textContent = msg.latencyMs.toFixed(0);
    if (!video.paused || Math.abs(video.currentTime - meta.mediaTime) <= 0.035) {
      boxes = msg.boxes;
      get("face-count").textContent = String(boxes.length);
      drawBoxes();
    }
    if (!video.paused && !video.ended) {
      const now = performance.now();
      completionTimes.push(now);
      completionTimes = completionTimes.filter((t) => now - t <= 2000);
      if (completionTimes.length > 1) {
        get("detection-fps").textContent = ((completionTimes.length - 1) * 1000 / (now - completionTimes[0])).toFixed(1);
      }
    }
  }
  if (mode !== "sample" && ready && video.readyState >= 2 && !video.seeking && video.currentTime !== lastFrameTime) {
    queueMicrotask(detectFrame);
  }
}

function tick() {
  if (mode !== "sample" && ready && !busy && video.readyState >= 2 && !video.seeking && video.currentTime !== lastFrameTime) {
    detectFrame();
  }
  requestAnimationFrame(tick);
}

// 顶栏吉祥物眼睛跟随鼠标
(() => {
  const mascots = document.querySelectorAll(".mascot");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let pointer = null;
  let raf = 0;
  const update = () => {
    raf = 0;
    for (const m of mascots) {
      const b = m.getBoundingClientRect();
      if (!pointer || reduced.matches || !b.width) {
        m.style.removeProperty("--eye-x");
        m.style.removeProperty("--eye-y");
        continue;
      }
      const x = pointer.clientX - (b.left + b.width * 0.48);
      const y = pointer.clientY - (b.top + b.height * 0.39);
      const d = Math.max(Math.hypot(x, y), b.width / 2);
      m.style.setProperty("--eye-x", `${(x / d * 3.2).toFixed(2)}px`);
      m.style.setProperty("--eye-y", `${(y / d * 4.1).toFixed(2)}px`);
    }
  };
  const queue = () => { if (!raf) raf = requestAnimationFrame(update); };
  const reset = () => { pointer = null; queue(); };
  window.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse" || reduced.matches) return;
    pointer = e;
    queue();
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", reset);
  window.addEventListener("blur", reset);
  reduced.addEventListener("change", reset);
})();

for (const tab of tabs) tab.addEventListener("click", () => changeMode(tab.dataset.mode));
fileInput.addEventListener("change", () => {
  if (!fileInput.files.length) return;
  selectedFile = fileInput.files[0];
  if (mode === "upload") loadUpload();
});
cameraAction.addEventListener("click", toggleCamera);
playback.addEventListener("click", togglePlayback);
centerPlay.addEventListener("click", togglePlayback);
progress.addEventListener("input", () => { video.currentTime = Number(progress.value) / 1000 * video.duration; });
get("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await monitor.requestFullscreen();
  } catch {
    notifySource("当前浏览器未能进入全屏。", true);
  }
});
document.addEventListener("fullscreenchange", () => {
  const full = document.fullscreenElement === monitor;
  const label = full ? "退出全屏" : "全屏";
  const btn = get("fullscreen");
  btn.setAttribute("aria-label", label);
  btn.title = label;
  btn.querySelector("use").setAttribute("href", full ? "#i-collapse" : "#i-expand");
});

new ResizeObserver(drawBoxes).observe(stage);
for (const ev of ["loadedmetadata", "play", "pause", "ended", "timeupdate", "durationchange", "emptied"]) {
  video.addEventListener(ev, updateTransport);
}
video.addEventListener("loadeddata", () => {
  get("stage-empty").hidden = true;
  updateTransport();
  drawBoxes();
});
video.addEventListener("seeking", clearDetection);
video.addEventListener("error", () => {
  clearDetection();
  updateTransport();
  showEmpty("视频无法播放");
  notifySource(mode === "sample" ? "请尝试其他示例视频。" : "请尝试使用浏览器支持的 MP4 或 WebM 视频。", true);
});
window.addEventListener("pagehide", resetMedia);

async function loadInfo() {
  try {
    const response = await fetch("config.json");
    if (!response.ok) throw new Error("无法加载演示配置。");
    const info = await response.json();
    samples = (info.samples || []).map((s) => ({
      ...s,
      title: SAMPLE_TITLES[s.name] || s.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "),
    }));
    maxWidth = info.maxWidth || 480;

    worker = new Worker("vj_worker.js");
    const readyPromise = new Promise((resolve, reject) => {
      worker.onmessage = (event) => {
        const msg = event.data;
        if (msg.type === "ready") resolve(msg);
        else if (msg.type === "error") reject(new Error(msg.message));
        else if (msg.type === "result") handleWorkerResult(msg);
      };
      worker.onerror = (err) => reject(new Error(err.message || "检测引擎加载失败"));
    });

    worker.postMessage({
      type: "init",
      modelUrl: new URL(info.modelUrl, window.location.href).href,
      detector: info.detector,
    });
    const initInfo = await readyPromise;

    const status = get("model-status");
    status.classList.add("ready");
    status.title = `${initInfo.model} · ${initInfo.stages} 层级联 · 浏览器本地推理`;
    get("model-name").textContent = `Viola–Jones ${initInfo.stages} 层级联模型`;
    get("model-origin").hidden = false;
    renderSampleList();
    ready = true;
    updateSourcePanels();
    if (mode === "sample") loadSample();
  } catch (error) {
    infoError = error.message || "模型初始化失败。";
    get("model-status").classList.add("failed");
    get("model-name").textContent = "模型未就绪";
    get("model-origin").hidden = true;
    renderSampleList();
    updateSourcePanels();
    if (mode === "sample") loadSample();
  }
}

updateSourcePanels();
updateTransport();
void loadInfo();
requestAnimationFrame(tick);
