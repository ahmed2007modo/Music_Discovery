/* ==========================================================================
   DJOID RAVE PLAYER — Application Logic
   - Existing discovery/recommendation/transition/feedback features preserved
   - New Web Audio API player: Sonic Core visualizer, waveform, EQ, crossfader,
     vinyl mode, beat-reactive background, mouse follower, energy reactor
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------
  // API helper (unchanged contract)
  // ------------------------------------------------------------------
  const API = "/api/v1";
  const state = {
    songs: [],
    playlists: [],
    seedId: null,
    details: {},
    lastRecommendations: [],
    lastTransition: null,
    modelStatus: null,
    // Player state
    audioCtx: null,
    masterGain: null,
    analyser: null,
    sourceA: null,
    sourceB: null,
    gainA: null,
    gainB: null,
    eqBass: null,
    eqMid: null,
    eqTreble: null,
    bufferA: null,
    bufferB: null,
    trackAId: null,
    trackBId: null,
    isPlaying: false,
    isVinyl: false,
    isScratching: false,
    shuffle: false,
    repeat: false,
    volume: 0.8,
    crossfader: 0.5, // 0 = A only, 1 = B only
    currentTime: 0,
    duration: 0,
    startTime: 0,
    pausedTime: 0,
    animationFrame: null,
    visualizerEnabled: true,
    lastRenderTime: 0,
    beatEnergy: 0,
    energyHistory: [],
    queue: [],
    queueIndex: -1,
  };

  // ------------------------------------------------------------------
  // DOM elements
  // ------------------------------------------------------------------
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  let toastTimer = null;
  function toast(msg, isError = false) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3500);
  }

  function esc(v) {
    return String(v ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function fmt(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "—";
  }

  async function api(path, opts = {}) {
    const res = await fetch(API + path, {
      ...opts,
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const b = await res.json();
        if (b && b.detail) detail = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail);
      } catch (_) {}
      throw new Error(detail);
    }
    if (res.status === 204) return null;
    return res.json();
  }

  // ------------------------------------------------------------------
  // Audio Engine — Web Audio API
  // ------------------------------------------------------------------
  const audioEngine = (() => {
    let initialized = false;

    async function init() {
      if (state.audioCtx) return state.audioCtx;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioCtx();

      // Master gain
      state.masterGain = state.audioCtx.createGain();
      state.masterGain.gain.value = state.volume;

      // Analyser for visualization
      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 2048;
      state.analyser.smoothingTimeConstant = 0.4;

      // EQ: Bass (lowshelf), Mid (peaking), Treble (highshelf)
      state.eqBass = state.audioCtx.createBiquadFilter();
      state.eqBass.type = "lowshelf";
      state.eqBass.frequency.value = 320;
      state.eqBass.gain.value = 0;

      state.eqMid = state.audioCtx.createBiquadFilter();
      state.eqMid.type = "peaking";
      state.eqMid.frequency.value = 1000;
      state.eqMid.Q.value = 1;
      state.eqMid.gain.value = 0;

      state.eqTreble = state.audioCtx.createBiquadFilter();
      state.eqTreble.type = "highshelf";
      state.eqTreble.frequency.value = 3200;
      state.eqTreble.gain.value = 0;

      // Crossfader gains
      state.gainA = state.audioCtx.createGain();
      state.gainB = state.audioCtx.createGain();

      // Graph: sources → EQ → track gain → master → analyser → destination
      state.eqBass.connect(state.eqMid);
      state.eqMid.connect(state.eqTreble);
      state.eqTreble.connect(state.masterGain);
      state.masterGain.connect(state.analyser);
      state.analyser.connect(state.audioCtx.destination);

      // Connect track gains into the EQ chain input
      state.gainA.connect(state.eqBass);
      state.gainB.connect(state.eqBass);

      updateCrossfader(state.crossfader);
      updateVolume(state.volume);

      if (state.audioCtx.state === "suspended") {
        await state.audioCtx.resume();
      }
      initialized = true;
      return state.audioCtx;
    }

    function updateVolume(v) {
      state.volume = Math.max(0, Math.min(1, v));
      if (state.masterGain) state.masterGain.gain.value = state.volume;
      $("#volumeSlider").value = state.volume;
    }

    function updateCrossfader(x) {
      state.crossfader = Math.max(0, Math.min(1, x));
      // Constant power crossfade
      const angle = state.crossfader * (Math.PI / 2);
      const gainA = Math.cos(angle);
      const gainB = Math.sin(angle);
      if (state.gainA) state.gainA.gain.value = gainA;
      if (state.gainB) state.gainB.gain.value = gainB;
      $("#crossfader").value = (state.crossfader * 100).toFixed(0);
    }

    async function loadBuffer(url) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to load audio: ${res.status}`);
      const ab = await res.arrayBuffer();
      return state.audioCtx.decodeAudioData(ab);
    }

    async function loadTrack(songId, track = "A") {
      const song = state.songs.find((s) => s.song_id === songId) || state.details[songId];
      if (!song || !song.audio_url) throw new Error("No audio URL for song");

      const buffer = await loadBuffer(song.audio_url);
      if (track === "A") {
        state.bufferA = buffer;
        state.trackAId = songId;
      } else {
        state.bufferB = buffer;
        state.trackBId = songId;
      }
      return { song, buffer };
    }

    function createSource(buffer, gainNode) {
      const src = state.audioCtx.createBufferSource();
      src.buffer = buffer;
      src.connect(gainNode);
      return src;
    }

    function play() {
      if (!state.audioCtx) return;
      if (state.audioCtx.state === "suspended") {
        state.audioCtx.resume();
      }

      const now = state.audioCtx.currentTime;

      if (state.sourceA) {
        state.sourceA.stop();
        state.sourceA.disconnect();
      }
      if (state.sourceB) {
        state.sourceB.stop();
        state.sourceB.disconnect();
      }

      state.isPlaying = true;
      state.startTime = now - state.pausedTime;

      // Play Track A
      if (state.bufferA) {
        state.sourceA = createSource(state.bufferA, state.gainA);
        state.sourceA.loop = state.repeat;
        state.sourceA.start(0, state.pausedTime % state.bufferA.duration);
      }
      // Play Track B if loaded and crossfader favors it
      if (state.bufferB && state.crossfader > 0.05) {
        state.sourceB = createSource(state.bufferB, state.gainB);
        state.sourceB.loop = state.repeat;
        state.sourceB.start(0, state.pausedTime % state.bufferB.duration);
      }

      state.duration = state.bufferA ? state.bufferA.duration : 0;
      updateUI();
      requestAnimationFrame(loop);
    }

    function pause() {
      if (!state.isPlaying) return;
      if (state.sourceA) {
        try { state.sourceA.stop(); } catch (_) {}
        state.sourceA.disconnect();
        state.sourceA = null;
      }
      if (state.sourceB) {
        try { state.sourceB.stop(); } catch (_) {}
        state.sourceB.disconnect();
        state.sourceB = null;
      }
      state.pausedTime = state.audioCtx.currentTime - state.startTime;
      state.isPlaying = false;
      updateUI();
      cancelAnimationFrame(state.animationFrame);
    }

    function togglePlay() {
      if (!state.audioCtx) {
        toast("Initialize audio first", true);
        return;
      }
      if (!state.bufferA) {
        toast("No track loaded", true);
        return;
      }
      if (state.isPlaying) pause(); else play();
    }

    function stop() {
      pause();
      state.pausedTime = 0;
      state.currentTime = 0;
      updateUI();
    }

    function seek(seconds) {
      if (!state.bufferA) return;
      seconds = Math.max(0, Math.min(state.bufferA.duration, seconds));
      const wasPlaying = state.isPlaying;
      if (wasPlaying) pause();
      state.pausedTime = seconds;
      if (wasPlaying) play();
    }

    function getCurrentTime() {
      if (!state.isPlaying) return state.pausedTime;
      return state.audioCtx.currentTime - state.startTime;
    }

    function nextTrack() {
      if (state.queue.length === 0) return;
      if (state.shuffle) {
        state.queueIndex = Math.floor(Math.random() * state.queue.length);
      } else {
        state.queueIndex = (state.queueIndex + 1) % state.queue.length;
      }
      const id = state.queue[state.queueIndex];
      loadAndPlay(id);
    }

    function prevTrack() {
      if (state.queue.length === 0) return;
      state.queueIndex = (state.queueIndex - 1 + state.queue.length) % state.queue.length;
      const id = state.queue[state.queueIndex];
      loadAndPlay(id);
    }

    async function loadAndPlay(songId) {
      if (!state.audioCtx) await init();
      try {
        await loadTrack(songId, "A");
        // Load next track as B if available
        const nextIdx = state.queueIndex >= 0 ? state.queueIndex + 1 : 0;
        if (state.queue[nextIdx] && state.queue[nextIdx] !== songId) {
          await loadTrack(state.queue[nextIdx], "B");
        } else {
          state.bufferB = null;
          state.trackBId = null;
        }
        updateTrackInfo();
        renderWaveform();
        play();
      } catch (e) {
        toast(`Failed to load track: ${e.message}`, true);
      }
    }

    function setEQ(band, value) {
      if (!state.audioCtx) return;
      const v = parseFloat(value);
      if (band === "bass") state.eqBass.gain.value = v;
      if (band === "mid") state.eqMid.gain.value = v;
      if (band === "treble") state.eqTreble.gain.value = v;
    }

    function getAnalyser() { return state.analyser; }
    function getAudioCtx() { return state.audioCtx; }

    function loop() {
      if (!state.isPlaying) return;
      state.animationFrame = requestAnimationFrame(loop);
      updateUI();
      updateVisualizer();
    }

    return { init, updateVolume, updateCrossfader, loadTrack, play, pause, togglePlay, stop,
             seek, getCurrentTime, nextTrack, prevTrack, loadAndPlay, setEQ, getAnalyser,
             getAudioCtx, loop };
  })();

  // ------------------------------------------------------------------
  // Visualizer — Sonic Core (Canvas, real audio data)
  // ------------------------------------------------------------------
  const visualizer = (() => {
    const canvas = $("#visualizerCanvas");
    const ctx = canvas.getContext("2d", { alpha: false });
    let width, height;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.scale(dpr, dpr);
    }
    window.addEventListener("resize", resize);
    resize();

    const analyser = audioEngine.getAnalyser();
    const freqData = new Uint8Array(analyser.frequencyBinCount);
    const timeData = new Uint8Array(analyser.frequencyBinCount);

    let beatEnergy = 0;
    let energyHistory = [];

    function draw() {
      if (!state.visualizerEnabled || !state.analyser) {
        state.animationFrame = requestAnimationFrame(draw);
        return;
      }

      analyser.getByteFrequencyData(freqData);
      analyser.getByteTimeDomainData(timeData);

      ctx.clearRect(0, 0, width, height);

      const cx = width / 2;
      const cy = height / 2;
      const radius = Math.min(width, height) * 0.32;

      // Compute beat energy from bass frequencies (first 30 bins)
      let bassSum = 0;
      for (let i = 0; i < 30; i++) bassSum += freqData[i];
      const bassAvg = bassSum / 30;
      beatEnergy = bassAvg / 255;

      energyHistory.push(beatEnergy);
      if (energyHistory.length > 10) energyHistory.shift();
      const avgEnergy = energyHistory.reduce((a, b) => a + b, 0) / energyHistory.length;
      state.beatEnergy = avgEnergy;

      // Beat-reactive background
      const raveBg = $("#raveBg");
      if (raveBg) {
        const intensity = 0.05 + avgEnergy * 0.3;
        raveBg.style.background = `
          radial-gradient(circle at 20% 30%, rgba(183, 255, 53, ${0.1 + intensity}), transparent 40%),
          radial-gradient(circle at 80% 70%, rgba(0, 243, 255, ${0.04 + intensity * 0.6}), transparent 40%),
          radial-gradient(circle at 50% 50%, rgba(255, 49, 49, ${0.03 + intensity * 0.8}), transparent 50%)
        `;
        if (avgEnergy > 0.4) raveBg.classList.add("beat-active");
        else raveBg.classList.remove("beat-active");
      }

      // Energy Reactor
      const reactorBar = $("#reactorBar");
      const reactorVal = $("#reactorValue");
      if (reactorBar) reactorBar.style.width = `${Math.round(avgEnergy * 100)}%`;
      if (reactorVal) reactorVal.textContent = avgEnergy.toFixed(2);

      // Draw Sonic Core: circular frequency spectrum
      const lineWidth = 2;
      const barCount = 64;
      const step = (Math.PI * 2) / barCount;
      const maxRadius = radius * (0.5 + avgEnergy * 0.5);

      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";
      ctx.beginPath();

      for (let i = 0; i < barCount; i++) {
        const freqVal = freqData[Math.floor((i / barCount) * freqData.length)] / 255;
        const timeVal = (timeData[i] / 255 - 0.5) * 2;
        const r = radius + freqVal * maxRadius * 0.6 + timeVal * radius * 0.15;
        const angle = i * step - Math.PI / 2;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();

      // Gradient stroke
      const grad = ctx.createLinearGradient(0, 0, width, height);
      grad.addColorStop(0, "#B7FF35");
      grad.addColorStop(0.5, "#00F3FF");
      grad.addColorStop(1, "#FF3131");
      ctx.strokeStyle = grad;
      ctx.shadowColor = "#B7FF35";
      ctx.shadowBlur = avgEnergy > 0.3 ? 20 : 10;
      ctx.globalAlpha = 0.9;
      ctx.stroke();
      ctx.shadowBlur = 0;

      // Center dot pulse
      const pulse = 1 + Math.sin(Date.now() * 0.01) * 0.2 + avgEnergy * 0.5;
      ctx.fillStyle = "#B7FF35";
      ctx.beginPath();
      ctx.arc(cx, cy, 4 + pulse * 3, 0, Math.PI * 2);
      ctx.fill();

      // Outer ring
      ctx.strokeStyle = "rgba(183, 255, 53, 0.2)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * (0.9 + avgEnergy * 0.2), 0, Math.PI * 2);
      ctx.stroke();

      state.animationFrame = requestAnimationFrame(draw);
    }

    function start() { cancelAnimationFrame(state.animationFrame); state.animationFrame = requestAnimationFrame(draw); }
    function stop() { cancelAnimationFrame(state.animationFrame); }

    return { draw, start, stop };
  })();

  // ------------------------------------------------------------------
  // Waveform renderer (Canvas, from AudioBuffer)
  // ------------------------------------------------------------------
  const waveform = (() => {
    const canvas = $("#waveformCanvas");
    const overlay = $("#waveformOverlay");
    const section = $("#waveformSection");
    let width, height;
    let buffer = null;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
      draw();
    }
    window.addEventListener("resize", resize);

    function setBuffer(buf) {
      buffer = buf;
      draw();
    }

    function draw() {
      if (!canvas || !buffer) {
        if (ctx) {
          ctx.clearRect(0, 0, width || 300, height || 110);
        }
        return;
      }
      const dpr = window.devicePixelRatio || 1;
      const cw = canvas.width / dpr;
      const ch = canvas.height / dpr;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, cw, ch);

      const data = buffer.getChannelData(0);
      const step = Math.ceil(data.length / cw);
      const amp = ch / 2;

      ctx.strokeStyle = "#B7FF35";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let x = 0; x < cw; x++) {
        const i = Math.floor(x * step);
        const v = data[i] * amp;
        if (x === 0) ctx.moveTo(x, ch / 2);
        ctx.lineTo(x, ch / 2 + v);
      }
      ctx.stroke();

      // Mirror bottom
      ctx.beginPath();
      for (let x = 0; x < cw; x++) {
        const i = Math.floor(x * step);
        const v = data[i] * amp;
        if (x === 0) ctx.moveTo(x, ch / 2);
        ctx.lineTo(x, ch / 2 - v);
      }
      ctx.stroke();

      // Playhead
      if (state.bufferA) {
        const cur = audioEngine.getCurrentTime();
        const pct = Math.max(0, Math.min(1, cur / state.bufferA.duration));
        const px = pct * cw;
        ctx.strokeStyle = "#FF3131";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, ch);
        ctx.stroke();

        // Update overlay
        if (overlay) {
          overlay.style.width = `${pct * 100}%`;
        }
      }
    }

    function onClick(e) {
      if (!buffer) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const pct = x / rect.width;
      const time = pct * buffer.duration;
      audioEngine.seek(time);
      draw();
    }

    function onMove(e) {
      if (!buffer) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const pct = Math.max(0, Math.min(1, x / rect.width));
      if (overlay) overlay.style.width = `${pct * 100}%`;
      overlay.style.opacity = "0.6";
    }

    function onLeave() {
      if (overlay) {
        overlay.style.opacity = "0";
        overlay.style.width = `${(audioEngine.getCurrentTime() / (state.bufferA?.duration || 1)) * 100}%`;
      }
    }

    canvas.addEventListener("click", onClick);
    canvas.addEventListener("mousemove", onMove);
    canvas.addEventListener("mouseleave", onLeave);

    return { resize, setBuffer, draw };
  })();

  // ------------------------------------------------------------------
  // UI updater
  // ------------------------------------------------------------------
  function updateUI() {
    const btnPlay = $("#btnPlay");
    const btnStatus = $("#playerStatus");
    if (btnPlay) {
      btnPlay.textContent = state.isPlaying ? "⏸" : "▶";
      btnPlay.classList.toggle("playing", state.isPlaying);
    }
    if (btnStatus) {
      btnStatus.textContent = state.isPlaying ? "Playing" : "Inactive";
      btnStatus.classList.toggle("active", state.isPlaying);
    }

    // Vinyl spin
    const disc = $("#vinylDisc");
    if (disc) {
      disc.classList.toggle("spinning", state.isPlaying && state.isVinyl);
    }
    const needle = $("#vinylNeedle");
    if (needle) {
      needle.classList.toggle("scratching", state.isScratching);
    }

    // Waveform playhead
    waveform.draw();

    // Time
    const cur = audioEngine.getCurrentTime();
    if (state.bufferA && cur > state.bufferA.duration - 0.5 && !state.repeat && !state.isPlaying) {
      // Track ended
    }
  }

  function updateTrackInfo() {
    const song = state.songs.find((s) => s.song_id === state.trackAId) || state.details[state.trackAId];
    if (!song) return;
    $("#trackTitle").textContent = song.title || "—";
    $("#trackArtist").textContent = song.artist || "—";
    $("#trackBpm").textContent = fmt(song.bpm, 0);
    $("#trackGenre").textContent = (song.genres && song.genres.length) ? song.genres[0] : "—";
    // Energy from catalog features
    if (song.features && song.features.energy != null) {
      $("#trackEnergy").textContent = fmt(song.features.energy);
    } else if (song.energy != null) {
      $("#trackEnergy").textContent = fmt(song.energy);
    } else {
      $("#trackEnergy").textContent = "—";
    }
  }

  // ------------------------------------------------------------------
  // Player controls wiring
  // ------------------------------------------------------------------
  function wirePlayer() {
    const btnInit = $("#btnInitAudio");
    const btnPlay = $("#btnPlay");
    const btnPrev = $("#btnPrev");
    const btnNext = $("#btnNext");
    const btnShuffle = $("#btnShuffle");
    const btnRepeat = $("#btnRepeat");
    const btnVinyl = $("#btnVinylMode");
    const btnScratch = $("#btnScratch");
    const volSlider = $("#volumeSlider");
    const xfade = $("#crossfader");
    const eqBass = $("#eqBass");
    const eqMid = $("#eqMid");
    const eqTreble = $("#eqTreble");
    const vinylMode = $("#vinylMode");
    const scratchPad = $("#scratchPad");

    btnInit.addEventListener("click", async () => {
      try {
        await audioEngine.init();
        btnInit.classList.add("active");
        btnInit.textContent = "AUDIO LIVE";
        toast("Web Audio API initialized");
      } catch (e) {
        toast(`Audio init failed: ${e.message}`, true);
      }
    });

    btnPlay.addEventListener("click", audioEngine.togglePlay);
    btnPrev.addEventListener("click", () => { audioEngine.prevTrack(); });
    btnNext.addEventListener("click", () => { audioEngine.nextTrack(); });

    btnShuffle.addEventListener("click", () => {
      state.shuffle = !state.shuffle;
      btnShuffle.classList.toggle("toggled", state.shuffle);
    });

    btnRepeat.addEventListener("click", () => {
      state.repeat = !state.repeat;
      btnRepeat.classList.toggle("toggled", state.repeat);
    });

    volSlider.addEventListener("input", (e) => audioEngine.updateVolume(e.target.value));

    xfade.addEventListener("input", (e) => audioEngine.updateCrossfader(e.target.value / 100));

    eqBass.addEventListener("input", (e) => audioEngine.setEQ("bass", e.target.value));
    eqMid.addEventListener("input", (e) => audioEngine.setEQ("mid", e.target.value));
    eqTreble.addEventListener("input", (e) => audioEngine.setEQ("treble", e.target.value));

    btnVinyl.addEventListener("click", () => {
      state.isVinyl = !state.isVinyl;
      btnVinyl.classList.toggle("active", state.isVinyl);
      vinylMode.hidden = !state.isVinyl;
      updateUI();
    });

    // Scratch pad
    let scratchStartX = 0;
    let scratchStartTime = 0;
    scratchPad.addEventListener("mousedown", (e) => {
      if (!state.isPlaying || !state.bufferA) return;
      state.isScratching = true;
      scratchStartX = e.clientX;
      scratchStartTime = audioEngine.getCurrentTime();
      audioEngine.pause();
    });
    window.addEventListener("mousemove", (e) => {
      if (!state.isScratching) return;
      const dx = e.clientX - scratchStartX;
      const newTime = scratchStartTime + dx * 0.001;
      audioEngine.seek(Math.max(0, Math.min(state.bufferA.duration, newTime)));
      // Pitch effect visual
      const needle = $("#vinylNeedle");
      if (needle) needle.style.transform = `rotate(${Math.sin(dx * 0.05) * 15}deg)`;
    });
    window.addEventListener("mouseup", () => {
      if (state.isScratching) {
        state.isScratching = false;
        const needle = $("#vinylNeedle");
        if (needle) needle.style.transform = "rotate(0deg)";
        audioEngine.play();
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
      if (e.code === "Space") { e.preventDefault(); audioEngine.togglePlay(); }
      if (e.code === "ArrowLeft") { e.preventDefault(); audioEngine.prevTrack(); }
      if (e.code === "ArrowRight") { e.preventDefault(); audioEngine.nextTrack(); }
      if (e.code === "KeyV") { btnVinyl.click(); }
      if (e.code === "KeyM") { btnInit.click(); }
    });
  }

  // ------------------------------------------------------------------
  // Existing features (preserved, adapted to new theme)
  // ------------------------------------------------------------------
  function populateSeedSelect(filter = "") {
    const select = $("#seed-select");
    if (!select) return;
    const term = filter.trim().toLowerCase();
    const items = state.songs.filter((s) =>
      `${s.title} ${s.artist} ${s.genres.join(" ")}`.toLowerCase().includes(term)
    );
    if (!items.length) { select.innerHTML = '<option value="">No matches</option>'; return; }
    select.innerHTML = items.map(s =>
      `<option value="${esc(s.song_id)}">${esc(s.title)} — ${esc(s.artist)}</option>`
    ).join("");
    if (!items.some((s) => s.song_id === state.seedId)) state.seedId = items[0].song_id;
    select.value = state.seedId;
  }

  function sourceBadge(source) {
    if (source === "user") return '<span class="chip user">upload</span>';
    if (source === "public_domain") return '<span class="chip synth">public domain</span>';
    return '<span class="chip synth">original synth</span>';
  }

  function renderSeedDetail(song) {
    const key = song.key ? `${song.key.tonic} ${song.key.mode} (${song.key.camelot})` : "not set";
    const badge = sourceBadge(song.source);
    let segments = "";
    if (song.segments) {
      segments = `
        <div style="display:flex;gap:0.5rem;margin-top:0.6rem;">
          <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
            <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Intro</span>
            <strong>${fmt(song.segments.intro.bpm, 0)} BPM</strong>
          </div>
          <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
            <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Middle</span>
            <strong>${fmt(song.segments.middle.bpm, 0)} BPM</strong>
          </div>
          <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
            <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Outro</span>
            <strong>${fmt(song.segments.outro.bpm, 0)} BPM</strong>
          </div>
        </div>`;
    }
    $("#seed-detail").innerHTML = `
      <h3>${esc(song.title)} ${badge}</h3>
      <p class="muted">${esc(song.artist)} · ${esc(song.album)}</p>
      <div class="chips">
        ${song.genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("")}
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.5rem;margin-top:0.7rem;">
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
          <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">BPM</span>
          <strong style="color:var(--acid-lime);">${fmt(song.bpm, 0)}</strong>
        </div>
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
          <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Energy</span>
          <strong>${fmt(song.energy)}</strong>
        </div>
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;">
          <span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Key</span>
          <strong>${esc(key)}</strong>
        </div>
      </div>
      ${segments}`;
  }

  async function selectSeed(songId) {
    if (!songId) return;
    state.seedId = songId;
    let detail = state.details[songId];
    if (!detail) {
      try { detail = await api(`/songs/${songId}`); state.details[songId] = detail; }
      catch (e) { detail = state.songs.find((s) => s.song_id === songId); }
    }
    if (detail) renderSeedDetail(detail);
  }

  async function getRecommendations() {
    if (!state.seedId) { toast("Pick a seed song first.", true); return; }
    const btn = $("#recommend-btn");
    btn.disabled = true; btn.textContent = "Ranking…";
    try {
      const result = await api("/recommendations", {
        method: "POST",
        body: JSON.stringify({
          song_id: state.seedId,
          limit: Number($("#limit").value),
          playlist_id: $("#playlist-scope").value || undefined,
          preferences: {
            tempo: $("#pref-tempo").value,
            energy: $("#pref-energy").value,
            vibe: $("#pref-vibe").value,
            transition: $("#pref-transition").value,
            discovery: $("#pref-discovery").value,
          },
        }),
      });
      renderResults(result);
    } catch (e) { toast(e.message, true); }
    finally { btn.disabled = false; btn.textContent = "Get Recommendations"; }
  }

  function renderResults(result) {
    const heading = $("#results-heading");
    heading.hidden = false;
    state.lastRecommendations = result.recommendations || [];
    const container = $("#results");
    if (!result.recommendations.length) {
      container.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No candidates found. Try another seed.</p>';
      populateTransitionSelects();
      return;
    }
    container.innerHTML = result.recommendations.map(renderResultCard).join("");
    $$(".transition-to-btn", container).forEach((btn) => {
      btn.addEventListener("click", () => {
        const to = btn.dataset.songId;
        const from = state.seedId;
        $("#transition-to").value = to;
        $("#transition-from").value = from;
        generateTransition();
      });
    });
    populateTransitionSelects(result.seed.song_id);
  }

  function renderResultCard(rec) {
    const percent = Math.round(rec.final_score * 100);
    const factors = rec.explanation.factors.map((f) =>
      `<div class="factor">
        <span class="name">${esc(f.name)}</span>
        <span class="bar"><i style="width:${Math.round(f.score * 100)}%"></i></span>
        <span class="val">${fmt(f.score)}</span>
      </div><p class="factor-detail">${esc(f.detail)}</p>`
    ).join("");
    const caveats = rec.explanation.caveats.map((c) => `<p class="caveat">${esc(c)}</p>`).join("");
    const player = rec.audio_url ? `<audio class="mini-player" controls preload="none" src="${esc(rec.audio_url)}"></audio>` : "";
    return `
      <article class="result-card">
        <div class="rank">#${rec.rank}</div>
        <div class="result-main">
          <div class="result-head">
            <h3>${esc(rec.title)}</h3>
            <span class="muted">${esc(rec.artist)} · ${esc(rec.album)}</span>
            <span class="score">${fmt(rec.final_score)}</span>
          </div>
          <div class="score-bar"><i style="width:${percent}%"></i></div>
          ${player}
          <div class="chips">
            <span class="chip">graph ${fmt(rec.graph_score)}</span>
            <span class="chip">transition ${fmt(rec.transition_score)}</span>
            <span class="chip">similarity ${fmt(rec.musical_similarity_score)}</span>
            <span class="chip">instruments ${fmt(rec.instrument_score)}</span>
          </div>
          <details class="why">
            <summary>Why this track</summary>
            <p class="summary-text">${esc(rec.explanation.summary)}</p>
            ${factors}
            ${caveats}
          </details>
          <div class="transition-inline">
            <button class="ghost transition-to-btn" type="button" data-song-id="${esc(rec.song_id)}">Load in Player</button>
          </div>
        </div>
      </article>`;
  }

  // ------------------------------------------------------------------
  // Library, upload, playlists (preserved)
  // ------------------------------------------------------------------
  function renderPlaylists() {
    const list = $("#playlist-list");
    if (!list) return;
    if (!state.playlists.length) {
      list.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No playlists yet. Create one above.</p>';
      return;
    }
    list.innerHTML = state.playlists.map((playlist) => {
      const songs = playlist.songs.length
        ? `<ol>${playlist.songs.map((song) => `
            <li>
              <span><strong>${esc(song.title)}</strong> <span class="by">${esc(song.artist)}</span></span>
              ${song.has_audio ? `<audio class="mini-player inline" controls preload="none" src="${esc(song.audio_url)}"></audio>` : ""}
              <button class="ghost" type="button" data-seed="${esc(song.song_id)}" style="margin-left:auto;">Recommend →</button>
            </li>`).join("")}</ol>`
        : '<p class="hint">Empty playlist.</p>';
      return `
        <article class="playlist">
          <div class="playlist-head">
            <h3>${esc(playlist.name)}</h3>
            <span class="count">${playlist.songs.length} song${playlist.songs.length === 1 ? "" : "s"}</span>
            <span class="chip">${esc(playlist.playlist_id)}</span>
          </div>
          ${songs}
        </article>`;
    }).join("");
    $$("#playlist-list [data-seed]").forEach((button) => {
      button.addEventListener("click", () => useSeed(button.dataset.seed));
    });
  }

  function renderLibrary() {
    const grid = $("#library-grid");
    const term = $("#library-search").value.trim().toLowerCase();
    const items = state.songs.filter((s) =>
      `${s.title} ${s.artist} ${s.genres.join(" ")}`.toLowerCase().includes(term)
    );
    if (!items.length) { grid.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No songs match.</p>'; return; }
    grid.innerHTML = items.map((song) => {
      const badge = sourceBadge(song.source);
      const key = song.key ? song.key.camelot : "—";
      const firstGenre = (song.genres && song.genres.length) ? song.genres[0] : "—";
      const player = song.audio_url ? `<audio class="mini-player" controls preload="none" src="${esc(song.audio_url)}"></audio>` : "";
      return `
        <article class="song-card">
          <button class="song-card-body" data-id="${esc(song.song_id)}" type="button">
            <h3>${esc(song.title)}</h3>
            <p class="by">${esc(song.artist)}</p>
            <div class="chips">${badge}<span class="chip">${esc(firstGenre)}</span></div>
            <div class="meta">
              <span class="chip">${fmt(song.bpm, 0)} BPM</span>
              <span class="chip">energy ${fmt(song.energy)}</span>
              <span class="chip">${esc(key)}</span>
            </div>
          </button>
          ${player}
        </article>`;
    }).join("");
    $$(".song-card-body", grid).forEach((card) => {
      card.addEventListener("click", async () => {
        const id = card.dataset.id;
        state.seedId = id;
        await selectSeed(id);
        // Load into player
        try {
          await audioEngine.loadAndPlay(id);
        } catch (e) {
          // Audio not initialized yet
          toast("Initialize audio first, then click again", true);
        }
      });
    });
  }

  function useSeed(songId) {
    state.seedId = songId;
    switchTab("discover");
    $("#seed-search").value = "";
    populateSeedSelect();
    const select = $("#seed-select");
    if ([...select.options].some((o) => o.value === songId)) select.value = songId;
    selectSeed(songId);
  }

  function populateSongSelect() {
    const select = $("#add-song-select");
    if (!select) return;
    select.innerHTML = state.songs.map((s) =>
      `<option value="${esc(s.song_id)}">${esc(s.title)} — ${esc(s.artist)}</option>`
    ).join("");
  }

  function populatePlaylistSelect() {
    const options = state.playlists.length
      ? state.playlists.map((p) => `<option value="${esc(p.playlist_id)}">${esc(p.name)} (${p.songs.length})</option>`).join("")
      : '<option value="">No playlists yet</option>';
    $("#add-playlist-select").innerHTML = options;
    $("#upload-playlist").innerHTML = '<option value="">— none —</option>' + options;
  }

  function populatePlaylistScope() {
    const select = $("#playlist-scope");
    if (!select) return;
    const current = select.value;
    const options = state.playlists.length
      ? state.playlists.map((p) => `<option value="${esc(p.playlist_id)}">${esc(p.name)} (${p.songs.length})</option>`).join("")
      : "";
    select.innerHTML = '<option value="">All songs</option>' + options;
    if ([...select.options].some((o) => o.value === current)) select.value = current;
  }

  function populateTransitionSelects(defaultFrom = null) {
    const fromSel = $("#transition-from");
    const toSel = $("#transition-to");
    if (!fromSel || !toSel) return;
    const allOptions = state.songs.map((s) => `<option value="${esc(s.song_id)}">${esc(s.title)} ? ${esc(s.artist)}</option>`).join("");
    fromSel.innerHTML = allOptions;
    toSel.innerHTML = allOptions;
    const fromId = defaultFrom || state.seedId || (state.songs[0] && state.songs[0].song_id);
    if (fromId) fromSel.value = fromId;
    const toId = state.lastRecommendations.find((r) => r.song_id !== fromSel.value)?.song_id
      || state.songs.find((s) => s.song_id !== fromSel.value)?.song_id;
    if (toId) toSel.value = toId;
  }

  async function refreshDjAnalysis() {
    const box = $("#dj-analysis");
    const fromId = $("#transition-from")?.value;
    const toId = $("#transition-to")?.value;
    if (!box || !fromId || !toId) return;
    const byId = Object.fromEntries(state.songs.map((s) => [s.song_id, s]));
    box.textContent = "Measuring audio…";
    try {
      const [fromAnalysis, toAnalysis] = await Promise.all([
        api(`/audio/analyze/${encodeURIComponent(fromId)}`).catch(() => null),
        api(`/audio/analyze/${encodeURIComponent(toId)}`).catch(() => null),
      ]);
      let compatibility = null;
      if (fromAnalysis && toAnalysis) {
        compatibility = await api(
          `/audio/analyze/${encodeURIComponent(fromId)}/compatibility/${encodeURIComponent(toId)}`
        ).catch(() => null);
      }
      const factors = compatibility
        ? Object.entries(compatibility.factors || {}).map(([k, v]) => `<span class="chip">${esc(k)} ${fmt(v)}</span>`).join("")
        : "";
      box.innerHTML = `
        <div style="display:flex;flex-direction:column;gap:0.8rem;">
          <div style="border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.7rem 0.9rem;background:rgba(17,23,19,0.3);">
            <strong style="color:var(--acid-lime);font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;">Track A: ${esc(byId[fromId]?.title || fromId)}</strong>
            <div style="display:flex;gap:0.5rem;margin-top:0.3rem;">
              <span class="chip">BPM ${fmt(fromAnalysis?.bpm, 1)}</span>
              <span class="chip">key ${esc(fromAnalysis?.key_camelot || "n/a")}</span>
              <span class="chip">beat conf ${fmt(fromAnalysis?.beat_confidence)}</span>
            </div>
          </div>
          <div style="border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.7rem 0.9rem;background:rgba(17,23,19,0.3);">
            <strong style="color:var(--acid-lime);font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;">Track B: ${esc(byId[toId]?.title || toId)}</strong>
            <div style="display:flex;gap:0.5rem;margin-top:0.3rem;">
              <span class="chip">BPM ${fmt(toAnalysis?.bpm, 1)}</span>
              <span class="chip">key ${esc(toAnalysis?.key_camelot || "n/a")}</span>
              <span class="chip">beat conf ${fmt(toAnalysis?.beat_confidence)}</span>
            </div>
          </div>
        </div>
        ${compatibility ? `<div class="dj-compat"><strong>Outro→Intro compatibility ${fmt(compatibility.score)}</strong>
          <div class="chips">${factors}</div>
          ${(compatibility.warnings || []).map((w) => `<p class="caveat" style="margin:0.2rem 0 0;">${esc(w)}</p>`).join("")}
        </div>` : '<p class="hint" style="margin:0.3rem 0 0;">Real compatibility requires measured audio on both tracks.</p>'}`;
    } catch (e) {
      box.innerHTML = `<p class="caveat">${esc(e.message)}</p>`;
    }
  }

  async function refreshModelStatus() {
    const box = $("#dj-model-status");
    if (!box) return;
    try {
      state.modelStatus = await api("/mix-model/status");
      const d = state.modelStatus.dataset;
      const metrics = state.modelStatus.metrics || {};
      box.textContent = `Mix decision: ${state.modelStatus.fallback_active ? "rule-based fallback" : "trained ML model"} | ${d.valid_examples}/${d.min_examples_required} feedback examples`;
    } catch (_) {}
  }

  async function trainDjModel() {
    const btn = $("#dj-train-btn");
    const status = $("#transition-status");
    if (!btn) return;
    btn.disabled = true; status.textContent = "Training…";
    try {
      const result = await api("/mix-model/train", { method: "POST" });
      status.textContent = `Trained ${result.version} (MAE ${fmt(result.metrics.quality_mae)}).`;
      toast(status.textContent);
      await refreshModelStatus();
    } catch (e) {
      status.textContent = "Training not ready.";
      toast(e.message, true);
    } finally { btn.disabled = false; }
  }

  // ------------------------------------------------------------------
  // Transition render (preserved)
  // ------------------------------------------------------------------
  async function generateTransition() {
    const fromId = $("#transition-from").value;
    const toId = $("#transition-to").value;
    const status = $("#transition-status");
    const out = $("#transition-result");
    const btn = $("#transition-btn");
    if (!fromId || !toId) { toast("Pick two songs first.", true); return; }
    if (fromId === toId) { toast("Pick two different songs.", true); return; }
    btn.disabled = true; btn.textContent = "Rendering…";
    status.textContent = "Analyzing audio, planning, rendering WAV…";
    out.innerHTML = '<p class="muted" style="margin:0;">Working — real audio analysis and rendering.</p>';
    try {
      const result = await api("/transitions", {
        method: "POST",
        body: JSON.stringify({ from_song_id: fromId, to_song_id: toId, render: true, analyze: true }),
      });
      state.lastTransition = result;
      renderTransitionResult(result);
      status.textContent = result.rendered ? "Transition audio ready." : "Plan ready.";
      await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
    } catch (e) {
      out.innerHTML = `<p class="caveat">${esc(e.message)}</p>`;
      status.textContent = "Transition failed.";
      toast(e.message, true);
    } finally { btn.disabled = false; btn.textContent = "Render Transition Audio"; }
  }

  function renderTransitionResult(plan) {
    const out = $("#transition-result");
    const reasons = (plan.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
    const warnings = (plan.warnings || []).map((w) => `<p class="caveat">${esc(w)}</p>`).join("");
    const renderNotes = (plan.render_notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
    const player = plan.audio_url
      ? `<audio class="mini-player transition-player" controls preload="none" src="${esc(plan.audio_url)}"></audio>`
      : '<p class="hint">No rendered audio available.</p>';
    const decisionChip = plan.decision_source === "ml_model"
      ? `<span class="chip user">ML model ${esc(plan.model_version || "")}</span>`
      : '<span class="chip synth">rule-based fallback</span>';
    out.innerHTML = `
      <div style="padding:0.75rem;">
        <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.5rem;">
          ${decisionChip}
          <span class="chip">technique: ${esc(plan.technique)}</span>
          <span class="chip">overlap ${fmt(plan.overlap_sec, 2)}s</span>
        </div>
        ${player}
        <details class="why" open style="margin-top:0.6rem;">
          <summary>Transition plan</summary>
          <p class="summary-text" style="margin:0.4rem 0;"><strong>${esc(plan.from_title)}</strong> → <strong>${esc(plan.to_title)}</strong> (${fmt(plan.compatibility_score)} compatibility)</p>
          <ul class="why-list" style="margin:0.4rem 0 0;padding-left:1rem;font-size:0.78rem;">${reasons}</ul>
          ${renderNotes ? `<ul class="why-list" style="margin:0.4rem 0 0;font-size:0.78rem;">${renderNotes}</ul>` : ""}
          ${warnings}
        </details>
        <div class="dj-feedback" style="margin-top:0.7rem;">
          <h3>Rate this transition</h3>
          <div class="field-row" style="margin-bottom:0.5rem;">
            ${ratingField("quality", "Quality")}
            ${ratingField("smoothness", "Smoothness")}
          </div>
          <div class="field-row" style="margin-bottom:0.5rem;">
            ${ratingField("beat_alignment", "Beat Alignment")}
            ${ratingField("energy_progression", "Energy")}
          </div>
          <div class="field-row" style="margin-bottom:0.5rem;">
            <label class="check"><input type="checkbox" name="vocals_clash" /> Vocals clash</label>
            <label class="check"><input type="checkbox" name="would_use" checked /> I would use this</label>
          </div>
          <label class="field"><span>Notes</span><input name="notes" type="text" maxlength="1000" placeholder="What worked?" /></label>
          <button class="ghost" type="submit" style="width:auto;">Save feedback</button>
          <span class="hint dj-feedback-status"></span>
        </div>
      </div>`;
    const form = out.querySelector("form");
    if (form) form.addEventListener("submit", (e) => submitTransitionFeedback(e, plan.transition_id));
  }

  function ratingField(name, labelText) {
    return `<label class="field" style="flex:1;">
      <span>${esc(labelText)}</span>
      <select name="${name}">
        <option value="5">5 — excellent</option>
        <option value="4">4 — good</option>
        <option value="3" selected>3 — okay</option>
        <option value="2">2 — rough</option>
        <option value="1">1 — bad</option>
      </select>
    </label>`;
  }

  async function submitTransitionFeedback(e, transitionId) {
    e.preventDefault();
    const form = e.target;
    const data = new FormData(form);
    const payload = {
      quality: Number(data.get("quality")),
      smoothness: Number(data.get("smoothness")),
      beat_alignment: Number(data.get("beat_alignment")),
      energy_progression: Number(data.get("energy_progression")),
      vocals_clash: data.has("vocals_clash"),
      would_use: data.has("would_use"),
      notes: String(data.get("notes") || ""),
    };
    const statusEl = form.querySelector(".dj-feedback-status");
    statusEl.textContent = "Saving…";
    try {
      await api(`/transitions/${encodeURIComponent(transitionId)}/feedback`, {
        method: "POST", body: JSON.stringify(payload),
      });
      statusEl.textContent = "Feedback saved as training example.";
      toast("Feedback saved.");
      await refreshModelStatus();
    } catch (err) {
      statusEl.textContent = err.message;
      toast(err.message, true);
    }
  }

  // ------------------------------------------------------------------
  // Upload, playlists, DJ set (preserved)
  // ------------------------------------------------------------------
  async function refreshAll() {
    const [songs, playlists] = await Promise.all([api("/songs"), api("/playlists")]);
    state.songs = songs;
    state.playlists = playlists;
    state.details = {};
    populateSeedSelect($("#seed-search").value);
    populateSongSelect();
    populatePlaylistSelect();
    populatePlaylistScope();
    renderLibrary();
    populateTransitionSelects();
    await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
  }

  async function init() {
    try {
      const [songs, playlists] = await Promise.all([api("/songs"), api("/playlists")]);
      state.songs = songs;
      state.playlists = playlists;
      populateSeedSelect();
      populateSongSelect();
      populatePlaylistSelect();
      populatePlaylistScope();
      renderLibrary();
      renderPlaylists();
      populateTransitionSelects();
      await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
    } catch (e) { toast(`Could not load library: ${e.message}`, true); }
  }

  // Tab switching
  function switchTab(name) {
    $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
    if (name === "discover") populateSeedSelect();
    if (name === "library") renderLibrary();
  }

  // ------------------------------------------------------------------
  // Mouse follower + parallax
  // ------------------------------------------------------------------
  (function initMouseEffects() {
    const follower = $("#mouseFollower");
    if (!follower) return;
    window.addEventListener("mousemove", (e) => {
      follower.style.left = e.clientX + "px";
      follower.style.top = e.clientY + "px";
    });
    document.body.addEventListener("mousedown", () => follower.classList.add("active"));
    document.body.addEventListener("mouseup", () => follower.classList.remove("active"));
  })();

  // ------------------------------------------------------------------
  // Event bindings
  // ------------------------------------------------------------------
  window.addEventListener("DOMContentLoaded", () => {
    $$(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

    $("#seed-search").addEventListener("input", (e) => {
      populateSeedSelect(e.target.value);
      if (state.seedId) selectSeed(state.seedId);
    });
    $("#seed-select").addEventListener("change", (e) => selectSeed(e.target.value));
    $("#playlist-scope").addEventListener("change", () => {
      const h = $("#playlist-scope-hint");
      if (h) h.hidden = $("#playlist-scope").value === "";
    });
    $("#recommend-btn").addEventListener("click", getRecommendations);

    $("#upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const form = e.target;
      const data = new FormData(form);
      const payload = {
        title: String(data.get("title") ?? "").trim(),
        singer: String(data.get("singer") ?? "").trim(),
        genres: String(data.get("genres") ?? "").split(",").map((g) => g.trim()).filter(Boolean),
        collaborations: String(data.get("collaborations") ?? "").split(",").map((g) => g.trim()).filter(Boolean),
        production_team: String(data.get("production_team") ?? "").split(",").map((g) => g.trim()).filter(Boolean),
        instruments: String(data.get("instruments") ?? "").split(",").map((g) => g.trim()).filter(Boolean),
      };
      const album = String(data.get("album") ?? "").trim(); if (album) payload.album = album;
      const key = String(data.get("key") ?? "").trim(); if (key) payload.key = key;
      const pid = String(data.get("playlist_id") ?? ""); if (pid) payload.playlist_id = pid;
      ["bpm", "energy", "danceability", "valence", "acousticness", "instrumentalness", "duration_sec"]
        .forEach((n) => { const v = String(data.get(n) ?? "").trim(); if (v) { const nv = Number(v); if (Number.isFinite(nv)) payload[n] = nv; } });
      const file = form.querySelector('input[name="audio"]').files?.[0] || null;
      const btn = form.querySelector('button[type="submit"]');
      btn.disabled = true; btn.textContent = "Uploading…";
      try {
        let song = await api("/songs", { method: "POST", body: JSON.stringify(payload) });
        if (file) {
          btn.textContent = "Uploading audio…";
          const query = new URLSearchParams({ filename: file.name });
          await api(`/songs/${encodeURIComponent(song.song_id)}/audio?${query}`, {
            method: "PUT", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file,
          });
          song = await api(`/songs/${encodeURIComponent(song.song_id)}`);
        }
        state.details[song.song_id] = song;
        form.reset();
        await refreshAll();
        toast(`Added “${song.title}”${file ? " with audio" : ""}.`);
      } catch (err) { toast(err.message, true); }
      finally { btn.disabled = false; btn.textContent = "Upload Song"; }
    });

    $("#playlist-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = String(new FormData(e.target).get("name") ?? "").trim();
      try {
        await api("/playlists", { method: "POST", body: JSON.stringify({ name }) });
        e.target.reset();
        await refreshAll();
        switchTab("playlists");
      } catch (err) { toast(err.message, true); }
    });

    $("#add-song-btn").addEventListener("click", async () => {
      const pid = $("#add-playlist-select").value;
      const sid = $("#add-song-select").value;
      if (!pid) { toast("Create a playlist first.", true); return; }
      if (!sid) { toast("Pick a song to add.", true); return; }
      try {
        await api(`/playlists/${encodeURIComponent(pid)}/songs`, { method: "POST", body: JSON.stringify({ song_id: sid }) });
        await refreshAll();
        toast("Added to playlist.");
      } catch (err) { toast(err.message, true); }
    });

    $("#library-search").addEventListener("input", renderLibrary);

    // DJ Set upload (simplified)
    $("#djset-upload-btn").addEventListener("click", async () => {
      const files = [...($("#djset-files").files || [])];
      if (!files[0]) { toast("Pick audio files first.", true); return; }
      for (const file of files) {
        try {
          const query = new URLSearchParams({ filename: file.name });
          await api("/dj-set/upload?" + query, {
            method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file,
          });
        } catch (err) { toast(`Failed: ${file.name}`, true); }
      }
      await refreshAll();
      toast(`Uploaded ${files.length} file(s).`);
    });

    $("#transition-btn").addEventListener("click", generateTransition);
    $("#dj-train-btn").addEventListener("click", trainDjModel);
    $("#transition-from").addEventListener("change", refreshDjAnalysis);
    $("#transition-to").addEventListener("change", refreshDjAnalysis);

    wirePlayer();
    init();
  });

})();