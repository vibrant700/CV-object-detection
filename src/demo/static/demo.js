const get = (id) => document.getElementById(id);
const monitor = document.querySelector(".monitor");
const stage = get("stage");
const video = get("video");
const overlay = get("overlay");
const graphics = overlay.getContext("2d");
const frame = document.createElement("canvas");
const capture = frame.getContext("2d", { alpha: false });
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
let maxWidth = 640;
let revision = 0;
let lastFrameTime = -1;
let boxes = [];
let busy = false;
let retryAt = 0;
let completionTimes = [];

function notifySource(message = "", isError = false) {
  notice.textContent = message;
  notice.classList.toggle("failed", isError);
}

function showEmpty(message) {
  get("empty-message").textContent = message;
  get("stage-empty").hidden = false;
}

function setPlaybackButton(label, icon, disabled) {
  playback.setAttribute("aria-label", label);
  playback.title = label;
  playback.firstElementChild.className = `${icon}-icon`;
  playback.disabled = disabled;
}

function formatTime(seconds) {
  const fullSeconds = Math.floor(Number.isFinite(seconds) ? seconds : 0);
  return `${String(Math.floor(fullSeconds / 60)).padStart(2, "0")}:${String(fullSeconds % 60).padStart(2, "0")}`;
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
  const scale = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * scale);
  const pixelsHigh = Math.round(height * scale);
  if (overlay.width !== pixelsWide || overlay.height !== pixelsHigh) {
    overlay.width = pixelsWide;
    overlay.height = pixelsHigh;
  }
  graphics.setTransform(scale, 0, 0, scale, 0, 0);
  graphics.clearRect(0, 0, width, height);
  if (!video.videoWidth || !boxes.length) return;

  const fit = Math.min(width / video.videoWidth, height / video.videoHeight);
  const imageWidth = video.videoWidth * fit;
  const imageHeight = video.videoHeight * fit;
  const left = (width - imageWidth) / 2;
  const top = (height - imageHeight) / 2;
  graphics.save();
  graphics.beginPath();
  graphics.rect(left, top, imageWidth, imageHeight);
  graphics.clip();

  for (const box of boxes) {
    const x = left + box.x * imageWidth;
    const y = top + box.y * imageHeight;
    const w = box.width * imageWidth;
    const h = box.height * imageHeight;
    const bracket = Math.min(w / 3, h / 3, 15);
    graphics.lineWidth = 3;
    graphics.strokeStyle = "#004d60";
    graphics.strokeRect(x, y, w, h);
    graphics.lineWidth = 1.5;
    graphics.strokeStyle = "#defafe";
    graphics.strokeRect(x, y, w, h);
    graphics.beginPath();
    graphics.moveTo(x, y + bracket);
    graphics.lineTo(x, y);
    graphics.lineTo(x + bracket, y);
    graphics.moveTo(x + w - bracket, y);
    graphics.lineTo(x + w, y);
    graphics.lineTo(x + w, y + bracket);
    graphics.moveTo(x + w, y + h - bracket);
    graphics.lineTo(x + w, y + h);
    graphics.lineTo(x + w - bracket, y + h);
    graphics.moveTo(x + bracket, y + h);
    graphics.lineTo(x, y + h);
    graphics.lineTo(x, y + h - bracket);
    graphics.lineWidth = 5;
    graphics.strokeStyle = "#004d60";
    graphics.stroke();
    graphics.lineWidth = 3;
    graphics.strokeStyle = "#defafe";
    graphics.stroke();
  }
  graphics.restore();
}

function clearDetection() {
  revision += 1;
  boxes = [];
  lastFrameTime = -1;
  retryAt = 0;
  completionTimes = [];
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
  if (stream) stream.getTracks().forEach((track) => track.stop());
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
  [...sampleList.children].forEach((button, index) => {
    if (button instanceof HTMLButtonElement) button.setAttribute("aria-pressed", String(index === selectedSample));
  });
  if (!sample) {
    const message = infoError ? "无法加载示例视频"
      : ready ? "还没有示例视频，可切换到上传或摄像头"
      : "正在加载示例视频";
    showEmpty(message);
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
    const message = document.createElement("p");
    message.className = "sample-list-message";
    message.textContent = "暂无示例视频";
    sampleList.replaceChildren(message);
    return;
  }
  sampleList.replaceChildren(...samples.map((sample, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample-card";
    button.setAttribute("aria-pressed", String(index === selectedSample));
    const image = document.createElement("img");
    image.className = "sample-thumbnail";
    image.alt = "";
    image.src = sample.posterUrl;
    const label = document.createElement("span");
    label.className = "sample-name";
    label.textContent = sample.title;
    button.append(image, label);
    button.addEventListener("click", () => {
      if (selectedSample !== index || video.error) {
        selectedSample = index;
        notifySource();
        loadSample();
      }
      if (video.paused) void togglePlayback();
    });
    return button;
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
  if (mode === "upload") loadUpload();
  if (mode === "camera") {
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
    notifySource("当前页面无法使用摄像头，请通过本机地址打开页面。", true);
    return;
  }

  const request = ++cameraRequest;
  openingCamera = true;
  updateTransport();
  notifySource("请在浏览器中允许访问摄像头。");
  try {
    const incoming = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    });
    if (request !== cameraRequest) {
      incoming.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = incoming;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (stream !== incoming) return;
        resetMedia();
        showEmpty("摄像头已断开");
        notifySource("请重新打开摄像头。", true);
      });
    }
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    if (request === cameraRequest) notifySource();
  } catch (error) {
    if (request !== cameraRequest) return;
    resetMedia();
    showEmpty("无法打开摄像头");
    const message = error.name === "NotAllowedError" ? "请允许浏览器访问摄像头后重试。"
      : error.name === "NotFoundError" ? "没有找到可用的摄像头。"
      : "请检查摄像头连接，或关闭正在占用摄像头的应用。";
    notifySource(message, true);
  } finally {
    if (request === cameraRequest) {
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

async function detectFrame() {
  busy = true;
  const currentRevision = revision;
  const mediaTime = video.currentTime;
  lastFrameTime = mediaTime;
  const ratio = Math.min(1, maxWidth / Math.max(video.videoWidth, video.videoHeight));
  const targetW = Math.max(1, Math.round(video.videoWidth * ratio));
  const targetH = Math.max(1, Math.round(video.videoHeight * ratio));
  if (frame.width !== targetW || frame.height !== targetH) {
    frame.width = targetW;
    frame.height = targetH;
  }

  try {
    capture.drawImage(video, 0, 0, frame.width, frame.height);
    const jpeg = await new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", .7));
    if (!jpeg || currentRevision !== revision) return;
    const response = await fetch("/api/detect", { method: "POST", body: jpeg });
    if (currentRevision !== revision) return;
    if (response.status === 429) {
      retryAt = performance.now() + 100;
      lastFrameTime = -1;
      return;
    }
    const result = await response.json();
    if (currentRevision !== revision) return;
    if (!response.ok) throw new Error(result.error || "检测失败。");
    detectionError.hidden = true;
    get("latency").textContent = result.latencyMs.toFixed(0);

    if (video.paused && Math.abs(video.currentTime - mediaTime) > .035) return;
    boxes = result.boxes;
    get("face-count").textContent = String(boxes.length);
    drawBoxes();

    if (!video.paused && !video.ended) {
      const now = performance.now();
      completionTimes.push(now);
      completionTimes = completionTimes.filter((time) => now - time <= 2000);
      if (completionTimes.length > 1) {
        const fps = (completionTimes.length - 1) * 1000 / (now - completionTimes[0]);
        get("detection-fps").textContent = fps.toFixed(1);
      }
    }
  } catch (error) {
    if (currentRevision !== revision) return;
    detectionError.textContent = error instanceof TypeError ? "连接不到检测服务，正在重试。" : error.message;
    detectionError.hidden = false;
    boxes = [];
    get("face-count").textContent = "—";
    get("detection-fps").textContent = "—";
    get("latency").textContent = "—";
    completionTimes = [];
    drawBoxes();
    lastFrameTime = -1;
    retryAt = performance.now() + 1000;
  } finally {
    busy = false;
    if (
      mode !== "sample" &&
      ready &&
      performance.now() >= retryAt &&
      video.readyState >= 2 &&
      !video.seeking &&
      video.currentTime !== lastFrameTime
    ) {
      queueMicrotask(detectFrame);
    }
  }
}

function tick(now) {
  if (mode !== "sample" && ready && !busy && now >= retryAt && video.readyState >= 2 && !video.seeking && video.currentTime !== lastFrameTime) {
    void detectFrame();
  }
  requestAnimationFrame(tick);
}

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
  const fullscreen = document.fullscreenElement === monitor;
  const label = fullscreen ? "退出全屏" : "全屏";
  const button = get("fullscreen");
  button.setAttribute("aria-label", label);
  button.title = label;
  button.querySelector("use").setAttribute("href", fullscreen ? "#i-collapse" : "#i-expand");
});

new ResizeObserver(drawBoxes).observe(stage);
for (const event of ["loadedmetadata", "play", "pause", "ended", "timeupdate", "durationchange", "emptied"]) {
  video.addEventListener(event, updateTransport);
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
window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  if (mode === "sample") loadSample();
  if (mode === "upload") loadUpload();
  if (mode === "camera") showEmpty("打开摄像头开始实时检测");
});

async function loadInfo() {
  try {
    const response = await fetch("/api/info");
    const info = await response.json();
    if (!response.ok) throw new Error(info.error || "无法加载检测模型。");
    const names = {
      "four_people_watchTV.mp4": "客厅观赛",
      "mixed_six_video.mp4": "多场景合集",
    };
    samples = info.samples.map((sample) => ({
      ...sample,
      title: names[sample.name] || sample.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " "),
    }));
    maxWidth = info.maxWidth;
    const homeTrained = info.model === "model2.npz";
    const modelStatus = get("model-status");
    modelStatus.classList.add("ready");
    modelStatus.title = `${info.model} · ${info.stages} 层级联`;
    get("model-name").textContent = homeTrained ? `Viola–Jones ${info.stages} 层级联模型` : info.model;
    get("model-origin").hidden = !homeTrained;
    renderSampleList();
    ready = true;
    updateSourcePanels();
    if (mode === "sample") loadSample();
  } catch (error) {
    infoError = error instanceof TypeError ? "无法连接检测服务。" : error.message;
    get("model-status").classList.add("failed");
    get("model-name").textContent = "服务未就绪";
    const message = document.createElement("p");
    message.className = "sample-list-message";
    message.textContent = "无法加载示例";
    sampleList.replaceChildren(message);
    if (mode === "sample") showEmpty("无法加载示例视频");
    detectionError.textContent = infoError;
    detectionError.hidden = mode === "sample";
  }
}

updateSourcePanels();
updateTransport();
void loadInfo();
requestAnimationFrame(tick);
