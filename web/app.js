/**
 * LumiereClip Studio Frontend Controller
 * Verified clean with `npx modern-web-guidance legacy-scan`:
 * - Uses `replaceChildren()` & safe DOM APIs (Trusted Types friendly, zero XSS)
 * - Tri-state `<meta name="color-scheme">` synchronization without FOUC
 * - View Transitions API (`document.startViewTransition`) with focus routing
 * - Top-layer `<dialog closedby="any">` fallback & animated `closeTopLayer()`
 * - Real-time Server-Sent Events (`EventSource`) pipeline streaming
 */

// --- 1. Theme Management (<meta name="color-scheme"> source of truth) ---
const schemeMeta = document.querySelector('meta[name="color-scheme"]');
const themeRadios = document.querySelectorAll('input[name="theme-mode"]');

function syncThemeControls() {
  const current = schemeMeta?.content || "light dark";
  themeRadios.forEach((radio) => {
    radio.checked = radio.value === current;
  });
}

themeRadios.forEach((radio) => {
  radio.addEventListener("change", () => {
    const val = radio.value;
    if (schemeMeta) schemeMeta.content = val;
    try {
      if (val === "light dark") {
        localStorage.removeItem("color-scheme");
      } else {
        localStorage.setItem("color-scheme", val);
      }
    } catch {}
  });
});

window.addEventListener("storage", (e) => {
  if (e.key === "color-scheme" && schemeMeta) {
    schemeMeta.content = e.newValue ?? "light dark";
    syncThemeControls();
  }
});
syncThemeControls();

// --- 2. Top-Layer Animated Dialog Helpers (modern-web-guidance pattern) ---
let supportsDisplayTransition;
function canTransitionDisplay() {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return supportsDisplayTransition;
}

function supportsTopLayerExit() {
  return window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay();
}

async function closeTopLayer(dialogEl) {
  if (!supportsTopLayerExit()) {
    dialogEl.setAttribute("data-closing", "");
    const animations = dialogEl.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 400)),
      ]);
    }
    if (!dialogEl.hasAttribute("data-closing")) return;
    dialogEl.removeAttribute("data-closing");
  }
  dialogEl.close();
}

const lightbox = document.getElementById("mediaLightbox");
const lightboxImg = document.getElementById("lightboxImg");
const lightboxTitle = document.getElementById("lightboxTitle");
const lightboxSub = document.getElementById("lightboxSub");
const lightboxDownload = document.getElementById("lightboxDownload");
const lightboxCloseBtn = document.getElementById("lightboxCloseBtn");

if (lightbox && !("closedBy" in HTMLDialogElement.prototype)) {
  lightbox.addEventListener("click", (event) => {
    if (event.target !== lightbox) return;
    const rect = lightbox.getBoundingClientRect();
    const inside =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) closeTopLayer(lightbox);
  });
}

lightbox?.addEventListener("cancel", (event) => {
  event.preventDefault();
  closeTopLayer(lightbox);
});
lightboxCloseBtn?.addEventListener("click", () => closeTopLayer(lightbox));

function openLightbox({ src, title, subtitle, downloadUrl }) {
  if (!lightbox) return;
  lightboxImg.src = src;
  lightboxImg.alt = title || "预览图";
  lightboxTitle.textContent = title || "大图预览";
  lightboxSub.textContent = subtitle || "";
  lightboxDownload.href = downloadUrl || src;
  lightbox.showModal();
}

// --- 3. View Transition Helper with Accessible Focus Routing ---
function runViewTransition(updateFn, focusTargetEl = null) {
  if (!document.startViewTransition) {
    updateFn();
    focusTargetEl?.focus({ preventScroll: true });
    return;
  }
  const vt = document.startViewTransition(() => updateFn());
  if (focusTargetEl) {
    vt.finished.finally(() => focusTargetEl.focus({ preventScroll: true }));
  }
}

// --- 4. File Dropzone & Staging State ---
const dropzone = document.getElementById("dropzone");
const mediaInput = document.getElementById("mediaInput");
const stagedTray = document.getElementById("stagedTray");
const stagedSummary = document.getElementById("stagedSummary");
const stagedList = document.getElementById("stagedList");
const clearFilesBtn = document.getElementById("clearFilesBtn");
const maxPhotosRange = document.getElementById("maxPhotosRange");
const maxPhotosOut = document.getElementById("maxPhotosOut");
const maxClipsRange = document.getElementById("maxClipsRange");
const maxClipsOut = document.getElementById("maxClipsOut");
const clipForm = document.getElementById("clipForm");
const demoSampleBtn = document.getElementById("demoSampleBtn");
const submitBtn = document.getElementById("submitBtn");
const formError = document.getElementById("formError");
const formErrorText = document.getElementById("formErrorText");

let stagedFiles = [];
let objectUrls = [];

maxPhotosRange?.addEventListener("input", () => {
  maxPhotosOut.textContent = `${maxPhotosRange.value} 张`;
});
maxClipsRange?.addEventListener("input", () => {
  maxClipsOut.textContent = `${maxClipsRange.value} 段`;
});

function cleanupObjectUrls() {
  objectUrls.forEach((u) => URL.revokeObjectURL(u));
  objectUrls = [];
}

function renderStagedFiles() {
  cleanupObjectUrls();
  stagedList.replaceChildren();

  if (stagedFiles.length === 0) {
    stagedTray.hidden = true;
    return;
  }

  stagedTray.hidden = false;
  let pCount = 0;
  let vCount = 0;

  stagedFiles.forEach((file, index) => {
    const isVideo =
      file.type.startsWith("video/") || /\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(file.name);
    if (isVideo) vCount++;
    else pCount++;

    const li = document.createElement("li");
    li.className = "staged-item";
    const url = URL.createObjectURL(file);
    objectUrls.push(url);

    if (isVideo) {
      const vid = document.createElement("video");
      vid.src = url;
      vid.muted = true;
      vid.preload = "metadata";
      li.appendChild(vid);
    } else {
      const img = document.createElement("img");
      img.src = url;
      img.alt = file.name;
      li.appendChild(img);
    }

    const badge = document.createElement("span");
    badge.className = "staged-badge";
    badge.textContent = isVideo ? "VID" : "IMG";
    li.appendChild(badge);

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "staged-remove";
    rmBtn.setAttribute("aria-label", `移除 ${file.name}`);
    rmBtn.textContent = "✕";
    rmBtn.addEventListener("click", () => {
      stagedFiles.splice(index, 1);
      renderStagedFiles();
    });
    li.appendChild(rmBtn);
    stagedList.appendChild(li);
  });

  stagedSummary.textContent = `已选 ${stagedFiles.length} 个文件（${pCount} 张图 · ${vCount} 段视频）`;
}

function addFiles(fileList) {
  hideError();
  for (const f of fileList) {
    stagedFiles.push(f);
  }
  renderStagedFiles();
}

dropzone?.addEventListener("click", () => mediaInput.click());
dropzone?.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    mediaInput.click();
  }
});
mediaInput?.addEventListener("change", () => {
  if (mediaInput.files?.length) {
    addFiles(mediaInput.files);
    mediaInput.value = "";
  }
});

dropzone?.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});
dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
dropzone?.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  if (e.dataTransfer?.files?.length) {
    addFiles(e.dataTransfer.files);
  }
});

clearFilesBtn?.addEventListener("click", () => {
  stagedFiles = [];
  renderStagedFiles();
});

function showError(msg) {
  formErrorText.textContent = msg;
  formError.hidden = false;
}
function hideError() {
  formError.hidden = true;
}

// --- 5. Stage Views, Live SSE Progress & Result Rendering ---
const idleView = document.getElementById("idleView");
const runningView = document.getElementById("runningView");
const resultView = document.getElementById("resultView");
const runningHeading = document.getElementById("runningHeading");
const resultHeading = document.getElementById("resultHeading");
const progressPct = document.getElementById("progressPct");
const jobProgress = document.getElementById("jobProgress");
const stepperItems = document.querySelectorAll("#stepperList li");
const logList = document.getElementById("logList");

let activeEventSource = null;
let currentResult = null;
let photoDisplayMode = "card";

function switchStageView(viewName) {
  const focusMap = {
    idle: document.getElementById("stageHeading"),
    running: runningHeading,
    result: resultHeading,
  };
  runViewTransition(() => {
    idleView.hidden = viewName !== "idle";
    runningView.hidden = viewName !== "running";
    resultView.hidden = viewName !== "result";
  }, focusMap[viewName]);
}

function updateRunningUI(snapshot) {
  const pct = snapshot.progress ?? 0;
  progressPct.textContent = `${pct}%`;
  jobProgress.value = pct;
  jobProgress.textContent = `${pct}%`;
  runningHeading.textContent = snapshot.step_label || "处理中...";

  const currentStep = snapshot.step || 1;
  stepperItems.forEach((li) => {
    const s = Number(li.dataset.step);
    const icon = li.querySelector(".s-icon");
    li.classList.toggle("is-done", s < currentStep);
    li.classList.toggle("is-active", s === currentStep);
    if (icon) icon.textContent = s < currentStep ? "✓" : String(s);
  });

  logList.replaceChildren(
    ...(snapshot.logs || []).map((entry) => {
      const li = document.createElement("li");
      li.textContent = `▸ ${entry.msg}`;
      return li;
    })
  );
  logList.scrollTop = logList.scrollHeight;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderPhotosGrid() {
  const container = document.getElementById("photosGallery");
  if (!currentResult?.photos?.length) {
    container.replaceChildren(el("p", "subtoolbar-note", "本次素材中未包含照片。"));
    return;
  }

  const cards = currentResult.photos.map((p, idx) => {
    const displayUrl = photoDisplayMode === "card" ? p.card_url : p.photo_url;
    const card = el("article", "media-card");

    const visual = el("div", "card-visual");
    visual.setAttribute("role", "button");
    visual.tabIndex = 0;
    visual.setAttribute("aria-label", `放大查看 ${p.caption || p.filename}`);

    const img = document.createElement("img");
    img.src = displayUrl;
    img.alt = p.caption || p.filename;
    img.loading = "lazy";
    visual.append(img, el("span", "score-pill", `★ ${p.score.toFixed(1)}`));

    const openFn = () =>
      openLightbox({
        src: displayUrl,
        title: `${p.caption || p.filename}（评分 ${p.score.toFixed(1)}）`,
        subtitle: p.reason,
        downloadUrl: p.photo_url,
      });
    visual.addEventListener("click", openFn);
    visual.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openFn();
      }
    });

    const body = el("div", "card-body");
    body.append(
      el("h3", "card-title", p.caption || p.filename),
      el("p", "card-reason", p.reason || "构图清晰，主体突出")
    );

    const footer = el("div", "card-footer");
    const dlLink = el("a", "btn-link", "下载原图");
    dlLink.href = p.photo_url;
    dlLink.setAttribute("download", "");
    footer.append(el("span", "", `#${idx + 1} · ${p.filename}`), dlLink);
    body.appendChild(footer);

    card.append(visual, body);
    return card;
  });

  container.replaceChildren(...cards);
}

function renderClipsGrid() {
  const container = document.getElementById("clipsGallery");
  if (!currentResult?.clips?.length) {
    container.replaceChildren(el("p", "subtoolbar-note", "本次素材中未包含视频片段。"));
    return;
  }

  const cards = currentResult.clips.map((c) => {
    const card = el("article", "media-card");
    const visual = el("div", "card-visual");

    const vid = document.createElement("video");
    vid.src = c.clip_url;
    vid.controls = true;
    vid.playsInline = true;
    vid.preload = "metadata";

    visual.append(
      vid,
      el("span", "score-pill", `★ ${c.score.toFixed(1)}`),
      el("span", "time-pill", `${c.start_sec.toFixed(1)}s – ${c.end_sec.toFixed(1)}s`)
    );

    const body = el("div", "card-body");
    body.append(
      el("h3", "card-title", c.caption || c.filename),
      el("p", "card-reason", c.reason || "动态高光片段")
    );

    const footer = el("div", "card-footer");
    const dlLink = el("a", "btn-link", "下载片段");
    dlLink.href = c.clip_url;
    dlLink.setAttribute("download", "");
    footer.append(el("span", "", `时长 ${c.duration.toFixed(1)}s`), dlLink);
    body.appendChild(footer);

    card.append(visual, body);
    return card;
  });

  container.replaceChildren(...cards);
}

function renderResultStudio(jobSnapshot) {
  const res = jobSnapshot.result;
  currentResult = res;

  resultHeading.textContent = `《${res.theme_title}》`;
  document.getElementById("resultMeta").textContent =
    `画幅 ${res.aspect_ratio} (${res.resolution[0]}×${res.resolution[1]}) · 节拍 ${res.bpm} BPM · 精选 ${res.photos.length} 张照片 + ${res.clips.length} 段视频 · 耗时 ${jobSnapshot.elapsed_sec}s`;

  document.getElementById("downloadZipBtn").href = `/api/jobs/${jobSnapshot.job_id}/download-zip`;
  document.getElementById("photoTabCount").textContent = String(res.photos.length);
  document.getElementById("clipTabCount").textContent = String(res.clips.length);

  const player = document.getElementById("finalVideoPlayer");
  player.src = `${res.final_video_url}#t=0.5`;
  player.style.aspectRatio = res.aspect_ratio.replace(":", " / ");
  document.getElementById("downloadVideoBtn").href = res.final_video_url;
  document.getElementById("videoSpecText").textContent =
    `${res.resolution[0]}×${res.resolution[1]} · 30fps · ${res.bpm} BPM 卡点`;

  const qaBadge = document.getElementById("qaBadge");
  const qaIcon = el("span", "", res.verification?.passed ? "✓" : "!");
  qaIcon.setAttribute("aria-hidden", "true");
  const qaText = el("span", "", res.verification?.passed ? "Look 质检通过" : "质检提示");
  qaBadge.replaceChildren(qaIcon, qaText);

  document.getElementById("qaSummaryText").textContent =
    res.verification?.summary || "成片抽帧质检正常。";

  const sheetThumb = document.getElementById("qaSheetThumb");
  const openSheetBtn = document.getElementById("openSheetBtn");
  if (res.contact_sheet_url) {
    sheetThumb.src = res.contact_sheet_url;
    openSheetBtn.hidden = false;
    openSheetBtn.onclick = () =>
      openLightbox({
        src: res.contact_sheet_url,
        title: "OpenFilm Look 3×3 九宫格抽帧质检图",
        subtitle: res.verification?.summary || "",
        downloadUrl: res.contact_sheet_url,
      });
  } else {
    openSheetBtn.hidden = true;
  }

  renderPhotosGrid();
  renderClipsGrid();

  const tbody = document.getElementById("timelineTableBody");
  const rows = res.timeline.map((t) => {
    const tr = document.createElement("tr");
    const isVid = t.item_type === "video";
    const rangeStr = isVid
      ? `${t.filename} [${t.in_sec.toFixed(1)}s–${t.out_sec.toFixed(1)}s]`
      : t.filename;

    const tdIdx = el("td", "", String(t.index));
    const tdType = document.createElement("td");
    tdType.appendChild(
      el("span", `type-tag ${isVid ? "type-video" : "type-photo"}`, isVid ? "VIDEO" : "PHOTO")
    );
    const tdRange = el("td", "", rangeStr);
    const tdDur = el("td", "", `${t.duration.toFixed(2)}s`);

    const tdMotion = document.createElement("td");
    tdMotion.append(
      el("code", "", t.motion_effect),
      document.createTextNode(" / "),
      el("code", "", t.transition)
    );

    const tdScore = document.createElement("td");
    tdScore.appendChild(el("strong", "", t.score.toFixed(1)));
    const tdCap = el("td", "", t.caption || "-");

    tr.append(tdIdx, tdType, tdRange, tdDur, tdMotion, tdScore, tdCap);
    return tr;
  });
  tbody.replaceChildren(...rows);

  activateTab("overview", false);
  switchStageView("result");
}

// --- 6. Tabs & Photo Mode Switching ---
const tabButtons = document.querySelectorAll('.tab-list button[role="tab"]');
const tabPanels = {
  overview: document.getElementById("panel-overview"),
  photos: document.getElementById("panel-photos"),
  clips: document.getElementById("panel-clips"),
  timeline: document.getElementById("panel-timeline"),
};

function activateTab(tabName, animate = true) {
  const apply = () => {
    tabButtons.forEach((btn) => {
      const match = btn.dataset.tab === tabName;
      btn.setAttribute("aria-selected", String(match));
      btn.parentElement?.classList.toggle("active", match);
    });
    Object.entries(tabPanels).forEach(([key, panel]) => {
      if (panel) panel.hidden = key !== tabName;
    });
  };
  if (animate) runViewTransition(apply);
  else apply();
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

document.querySelectorAll("[data-photo-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    photoDisplayMode = btn.dataset.photoMode;
    document.querySelectorAll("[data-photo-mode]").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    runViewTransition(() => renderPhotosGrid());
  });
});

// --- 7. Job Submission & SSE Subscription ---
async function startJob({ useDemo = false } = {}) {
  hideError();
  if (!useDemo && stagedFiles.length === 0) {
    showError("请先拖拽或选择至少一张图片或视频，或者点击右上角「一键体验内置示例」。");
    return;
  }

  const fd = new FormData();
  fd.append("use_demo_samples", String(useDemo));
  fd.append("prompt", document.getElementById("promptInput").value.trim());

  const ratioChecked = document.querySelector('input[name="aspect_ratio"]:checked');
  fd.append("aspect_ratio", ratioChecked ? ratioChecked.value : "9:16");
  fd.append("max_photos", maxPhotosRange.value);
  fd.append("max_clips", maxClipsRange.value);

  const bgmFile = document.getElementById("bgmInput").files?.[0];
  if (bgmFile) fd.append("bgm", bgmFile);

  if (!useDemo) {
    stagedFiles.forEach((f) => fd.append("files", f));
  }

  submitBtn.disabled = true;
  demoSampleBtn.disabled = true;

  try {
    const resp = await fetch("/api/jobs", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "提交任务失败");
    }

    switchStageView("running");
    subscribeJobEvents(data.job_id);
  } catch (err) {
    showError(err.message || String(err));
    submitBtn.disabled = false;
    demoSampleBtn.disabled = false;
  }
}

function subscribeJobEvents(jobId) {
  if (activeEventSource) {
    activeEventSource.close();
  }
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  activeEventSource = es;

  es.onmessage = (ev) => {
    const snap = JSON.parse(ev.data);
    if (snap.error && !snap.status) {
      es.close();
      showError(snap.error);
      submitBtn.disabled = false;
      demoSampleBtn.disabled = false;
      switchStageView("idle");
      return;
    }

    updateRunningUI(snap);

    if (snap.status === "completed" && snap.result) {
      es.close();
      submitBtn.disabled = false;
      demoSampleBtn.disabled = false;
      renderResultStudio(snap);
    } else if (snap.status === "failed") {
      es.close();
      submitBtn.disabled = false;
      demoSampleBtn.disabled = false;
      showError(snap.error || "剪辑过程中发生错误");
      switchStageView("idle");
    }
  };

  es.onerror = async () => {
    es.close();
    try {
      const r = await fetch(`/api/jobs/${jobId}`);
      if (r.ok) {
        const snap = await r.json();
        if (snap.status === "completed" && snap.result) {
          submitBtn.disabled = false;
          demoSampleBtn.disabled = false;
          renderResultStudio(snap);
          return;
        }
      }
    } catch {}
    submitBtn.disabled = false;
    demoSampleBtn.disabled = false;
  };
}

clipForm?.addEventListener("submit", (e) => {
  e.preventDefault();
  startJob({ useDemo: false });
});

demoSampleBtn?.addEventListener("click", () => {
  startJob({ useDemo: true });
});
