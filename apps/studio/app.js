const PRESETS = {
  cyberpunk:
    "A cinematic tracking shot through a rain-soaked Tokyo neon alley at midnight, glowing reflections shimmering across wet asphalt, soft jazz drifting from an open doorway as raindrops patter steadily on umbrellas, 35mm anamorphic lens.",
  coffee:
    "Extreme macro slow-motion shot of rich dark espresso pouring into a chilled glass of swirling milk, delicate crema ribbons blooming upward, crisp porcelain clink and gentle cafe hum in the background, warm studio backlighting.",
  ocean:
    "Dramatic aerial drone shot swooping toward a solitary stone lighthouse on a jagged sea cliff during a twilight storm, towering waves crashing with deep ocean roar and howling coastal wind, golden beam cutting through mist.",
  forest:
    "Peaceful steadicam glide along a mossy stone path through a misty bamboo forest at sunrise, golden sunbeams piercing emerald leaves, gentle wind rustling tall stalks and distant songbirds chirping.",
  space:
    "Cinematic orbital view from low Earth orbit as the sun rises over the curved blue horizon, atmospheric glow illuminating swirling clouds below, subtle deep ambient hum of a spacecraft cabin, IMAX 70mm clarity.",
};

const QUALITY_PRESETS = {
  draft: { res: "256x384", twoStage: false, fastStage2: true, ctx: "256" },
  balanced: { res: "256x384", twoStage: true, fastStage2: true, ctx: "256" },
  cinema: { res: "512x768", twoStage: true, fastStage2: false, ctx: "1024" },
};

const els = {
  gpuBadge: document.getElementById("gpu-badge"),
  naxBadge: document.getElementById("nax-badge"),
  memBadge: document.getElementById("mem-badge"),
  cacheBadge: document.getElementById("cache-badge"),
  evictCacheBtn: document.getElementById("evict-cache-btn"),
  modelsPill: document.getElementById("models-pill"),
  prompt: document.getElementById("prompt-input"),
  resSelect: document.getElementById("res-select"),
  framesSelect: document.getElementById("frames-select"),
  ctxSelect: document.getElementById("ctx-select"),
  seedInput: document.getElementById("seed-input"),
  seedRandom: document.getElementById("seed-random"),
  twoStage: document.getElementById("two-stage-toggle"),
  fastStage2: document.getElementById("fast-stage2-toggle"),
  audioToggle: document.getElementById("audio-toggle"),
  finalResPreview: document.getElementById("final-res-preview"),
  genBtn: document.getElementById("generate-btn"),
  genBtnLabel: document.getElementById("generate-btn-label"),
  errorBanner: document.getElementById("error-banner"),
  emptyState: document.getElementById("empty-state"),
  videoPlayer: document.getElementById("video-player"),
  progressOverlay: document.getElementById("progress-overlay"),
  progressFill: document.getElementById("progress-bar-fill"),
  progressMsg: document.getElementById("progress-msg"),
  progressStats: document.getElementById("progress-stats"),
  videoMetaBar: document.getElementById("video-meta-bar"),
  metaPrompt: document.getElementById("meta-prompt"),
  metaPills: document.getElementById("meta-pills"),
  reuseSeedBtn: document.getElementById("reuse-seed-btn"),
  downloadMp4Btn: document.getElementById("download-mp4-btn"),
  historyCount: document.getElementById("history-count"),
  historyList: document.getElementById("history-list"),
  modelsList: document.getElementById("models-list"),
  downloadModelsBtn: document.getElementById("download-models-btn"),
};

let currentVideo = null;
let isGenerating = false;

function formatGiB(bytes) {
  return (bytes / (1024 ** 3)).toFixed(2) + " GiB";
}

function updateFinalResPreview() {
  const [h, w] = els.resSelect.value.split("x").map(Number);
  const mult = els.twoStage.checked ? 2 : 1;
  const f = Number(els.framesSelect.value);
  els.fastStage2.disabled = !els.twoStage.checked;
  const s2Label = els.twoStage.checked
    ? els.fastStage2.checked
      ? "2-step S2"
      : "3-step S2"
    : "1-stage";
  els.finalResPreview.textContent = `${w * mult} × ${h * mult} · ${f}f · ${s2Label} · ctx ${els.ctxSelect.value}`;
}

function applyQualityPreset(name) {
  const p = QUALITY_PRESETS[name];
  if (!p) return;
  els.resSelect.value = p.res;
  els.twoStage.checked = p.twoStage;
  els.fastStage2.checked = p.fastStage2;
  els.ctxSelect.value = p.ctx;
  document.querySelectorAll(".q-preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.qpreset === name);
  });
  updateFinalResPreview();
}

function showError(msg) {
  if (!msg) {
    els.errorBanner.classList.add("hidden");
    els.errorBanner.textContent = "";
  } else {
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.tab === name);
  });
  document.querySelectorAll(".tab-content").forEach((c) => {
    c.classList.toggle("active", c.id === `tab-${name}`);
  });
}

async function fetchInfo() {
  try {
    const res = await fetch("/api/info");
    const info = await res.json();
    els.gpuBadge.textContent = info.device_name;
    els.naxBadge.textContent = info.supports_nax ? "Metal 4 NAX" : "Metal 3 SIMD";
    els.naxBadge.className = "badge " + (info.supports_nax ? "badge-ok" : "badge-warn");
    const allocGiB = (info.current_allocated_mib / 1024).toFixed(1);
    const maxGiB = (info.max_working_set_mib / 1024).toFixed(1);
    els.memBadge.textContent = `GPU ${allocGiB} / ${maxGiB} GiB`;
    if (info.cache) {
      const loaded = [
        info.cache.gemma_loaded,
        info.cache.dit_loaded,
        info.cache.video_vae_loaded,
        info.cache.audio_vae_loaded,
        info.cache.upscaler_loaded,
      ].filter(Boolean).length;
      els.cacheBadge.textContent =
        loaded > 0 ? `Warm ${loaded}/5 (${info.cache.policy})` : `Cold (${info.cache.policy})`;
      els.cacheBadge.className = "badge " + (loaded > 0 ? "badge-ok" : "");
      els.evictCacheBtn.disabled = loaded === 0 || isGenerating;
    }
  } catch (e) {
    console.error("fetchInfo failed", e);
  }
}

async function fetchModels() {
  try {
    const res = await fetch("/api/models");
    const models = await res.json();
    const readyCount = models.filter((m) => m.ready).length;
    els.modelsPill.textContent = `Models ${readyCount}/${models.length}`;
    els.modelsPill.className =
      "badge badge-btn " + (readyCount === models.length ? "badge-ok" : "badge-warn");
    els.downloadModelsBtn.disabled = readyCount === models.length;
    els.downloadModelsBtn.textContent =
      readyCount === models.length ? "All 8-bit Weights Ready" : "Download Missing Weights";

    els.modelsList.innerHTML = models
      .map((m) => {
        const pct = Math.min(100, (m.actual_bytes / Math.max(1, m.expected_bytes)) * 100);
        return `
          <div class="model-item">
            <div class="model-item-top">
              <span class="model-label">${m.label}</span>
              <span class="badge ${m.ready ? "badge-ok" : "badge-warn"}">${
                m.ready ? "Ready" : pct.toFixed(0) + "%"
              }</span>
            </div>
            <div class="progress-bar-wrap">
              <div class="progress-bar-fill" style="width:${pct.toFixed(1)}%"></div>
            </div>
            <div class="model-size">${formatGiB(m.actual_bytes)} / ${formatGiB(m.expected_bytes)}</div>
          </div>
        `;
      })
      .join("");
  } catch (e) {
    console.error("fetchModels failed", e);
  }
}

function selectVideo(meta) {
  currentVideo = meta;
  els.emptyState.classList.add("hidden");
  els.videoPlayer.classList.remove("hidden");
  els.videoMetaBar.classList.remove("hidden");

  const src = `/media/${encodeURIComponent(meta.filename)}`;
  els.videoPlayer.src = src;
  els.videoPlayer.play().catch(() => {});

  els.metaPrompt.textContent = meta.prompt;
  els.metaPills.innerHTML = [
    `${meta.width}×${meta.height}`,
    `${meta.num_frames}f @ ${meta.frame_rate}fps`,
    `seed ${meta.seed}`,
    `${meta.generation_secs.toFixed(1)}s`,
    meta.enable_audio ? "48kHz Stereo" : "Silent",
    meta.metal4_nax ? "Metal 4 NAX" : "Metal 3",
  ]
    .map((p) => `<span class="badge">${p}</span>`)
    .join("");
  els.downloadMp4Btn.href = src;
  els.downloadMp4Btn.download = meta.filename;

  document.querySelectorAll(".history-card").forEach((card) => {
    card.classList.toggle("selected", card.dataset.file === meta.filename);
  });
}

async function fetchHistory(autoSelectFirst = false) {
  try {
    const res = await fetch("/api/outputs");
    const items = await res.json();
    els.historyCount.textContent = String(items.length);

    if (items.length === 0) {
      els.historyList.innerHTML =
        `<div class="hint" style="padding:12px;text-align:center;">No videos generated yet.</div>`;
      return;
    }

    els.historyList.innerHTML = items
      .map(
        (m) => `
        <div class="history-card ${currentVideo && currentVideo.filename === m.filename ? "selected" : ""}" data-file="${m.filename}">
          <div class="history-card-top">
            <span class="history-meta">${m.width}×${m.height} · ${m.num_frames}f · ${m.generation_secs.toFixed(1)}s</span>
            <button class="del-btn" data-del="${m.filename}" title="Delete">✕</button>
          </div>
          <div class="history-prompt">${escapeHtml(m.prompt)}</div>
          <div class="history-meta">seed ${m.seed} · ${m.enable_audio ? "AV" : "Video"}</div>
        </div>
      `
      )
      .join("");

    els.historyList.querySelectorAll(".history-card").forEach((card) => {
      card.addEventListener("click", (ev) => {
        if (ev.target.closest(".del-btn")) return;
        const found = items.find((i) => i.filename === card.dataset.file);
        if (found) selectVideo(found);
      });
    });

    els.historyList.querySelectorAll(".del-btn").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await fetch(`/api/outputs/${encodeURIComponent(btn.dataset.del)}`, { method: "DELETE" });
        await fetchHistory(false);
      });
    });

    if (autoSelectFirst && !currentVideo && items.length > 0) {
      selectVideo(items[0]);
    }
  } catch (e) {
    console.error("fetchHistory failed", e);
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function updateStagePills(stage) {
  const order = {
    stage_a_gemma: 0,
    stage_b_dit_s1: 1,
    stage_b_upscale: 1,
    stage_b_dit_s2: 1,
    stage_c_decode: 2,
    stage_c_mux: 2,
    done: 3,
  };
  const activeIdx = order[stage] ?? 0;
  document.querySelectorAll(".stage-pill").forEach((pill, i) => {
    pill.classList.toggle("done", i < activeIdx);
    pill.classList.toggle("active", i === activeIdx);
  });
}

async function startGeneration() {
  if (isGenerating) return;
  const prompt = els.prompt.value.trim();
  if (!prompt) {
    showError("Please enter a prompt.");
    return;
  }
  showError(null);
  isGenerating = true;
  els.genBtn.disabled = true;
  els.genBtnLabel.textContent = "Generating…";
  els.progressOverlay.classList.remove("hidden");
  els.progressFill.style.width = "2%";
  els.progressMsg.textContent = "Starting Three-Stage Metal 4 NAX pipeline…";
  updateStagePills("stage_a_gemma");

  const [h, w] = els.resSelect.value.split("x").map(Number);
  const payload = {
    prompt,
    stage1_height: h,
    stage1_width: w,
    num_frames: Number(els.framesSelect.value),
    frame_rate: 24.0,
    seed: Number(els.seedInput.value) || 0,
    two_stage: els.twoStage.checked,
    fast_stage2: els.fastStage2.checked,
    text_context_len: Number(els.ctxSelect.value) || 1024,
    enable_audio: els.audioToggle.checked,
  };

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    if (!res.ok) {
      throw new Error(body.error || `HTTP ${res.status}`);
    }

    const es = new EventSource(`/api/jobs/${encodeURIComponent(body.job_id)}/events`);
    es.addEventListener("progress", (ev) => {
      const p = JSON.parse(ev.data);
      els.progressFill.style.width = `${p.progress_pct.toFixed(1)}%`;
      els.progressMsg.textContent = p.message;
      els.progressStats.textContent = `${p.progress_pct.toFixed(0)}% · ${p.elapsed_secs.toFixed(1)}s · ${(p.gpu_allocated_mib / 1024).toFixed(1)} GiB`;
      updateStagePills(p.stage);
    });
    es.addEventListener("complete", async (ev) => {
      es.close();
      const meta = JSON.parse(ev.data);
      finishGeneration();
      await fetchHistory(false);
      selectVideo(meta);
    });
    es.addEventListener("job_error", (ev) => {
      es.close();
      const err = JSON.parse(ev.data);
      finishGeneration();
      showError(err.error || "Generation failed.");
    });
    es.onerror = () => {
      es.close();
      finishGeneration();
    };
  } catch (err) {
    finishGeneration();
    showError(String(err.message || err));
  }
}

function finishGeneration() {
  isGenerating = false;
  els.genBtn.disabled = false;
  els.genBtnLabel.textContent = "Generate Video";
  els.progressOverlay.classList.add("hidden");
  fetchInfo();
}

// Event wiring
document.querySelectorAll(".preset-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.prompt.value = PRESETS[btn.dataset.preset] || "";
  });
});
document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => switchTab(t.dataset.tab));
});
els.modelsPill.addEventListener("click", () => switchTab("models"));
document.querySelectorAll(".q-preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyQualityPreset(btn.dataset.qpreset));
});
els.evictCacheBtn.addEventListener("click", async () => {
  els.evictCacheBtn.disabled = true;
  try {
    const res = await fetch("/api/cache/evict", { method: "POST" });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      showError(body.error || `Evict failed (HTTP ${res.status})`);
    } else {
      showError(null);
      await fetchInfo();
    }
  } catch (e) {
    showError(String(e));
  } finally {
    els.evictCacheBtn.disabled = false;
  }
});
els.resSelect.addEventListener("change", updateFinalResPreview);
els.framesSelect.addEventListener("change", updateFinalResPreview);
els.ctxSelect.addEventListener("change", updateFinalResPreview);
els.twoStage.addEventListener("change", updateFinalResPreview);
els.fastStage2.addEventListener("change", updateFinalResPreview);
els.seedRandom.addEventListener("click", () => {
  els.seedInput.value = String(Math.floor(Math.random() * 1_000_000));
});
els.reuseSeedBtn.addEventListener("click", () => {
  if (currentVideo) {
    els.seedInput.value = String(currentVideo.seed);
    els.prompt.value = currentVideo.prompt;
  }
});
els.genBtn.addEventListener("click", startGeneration);
els.prompt.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    startGeneration();
  }
});
els.downloadModelsBtn.addEventListener("click", async () => {
  els.downloadModelsBtn.disabled = true;
  els.downloadModelsBtn.textContent = "Downloading in background…";
  try {
    await fetch("/api/models/download", { method: "POST" });
  } catch (e) {
    showError(String(e));
  }
});

// Initial bootstrap & periodic hardware/model polling
updateFinalResPreview();
fetchInfo();
fetchModels();
fetchHistory(true);
setInterval(fetchInfo, 4000);
setInterval(fetchModels, 5000);
