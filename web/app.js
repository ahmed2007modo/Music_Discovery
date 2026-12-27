/* ==========================================================================
   DJOID RAVE PLAYER — Application Logic
   - Existing discovery/recommendation/transition/feedback features preserved
   - New Web Audio API player: Sonic Core visualizer, waveform, EQ, crossfader,
     vinyl mode, beat-reactive background, mouse follower, energy reactor
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------
  // Safe DOM helpers
  // ------------------------------------------------------------------
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  function val(sel) {
    const el = $(sel);
    return el ? el.value : "";
  }

  function numVal(sel, def = 0) {
    const el = $(sel);
    if (!el) return def;
    const n = Number(el.value);
    return Number.isFinite(n) ? n : def;
  }

  let toastTimer = null;
  function toast(msg, isError = false) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 4000);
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

  const API = "/api/v1";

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
  // State
  // ------------------------------------------------------------------
  const state = {
    songs: [], playlists: [], seedId: null, details: {},
    lastRecommendations: [], lastTransition: null, modelStatus: null,
    // Player
    audioCtx: null, masterGain: null, analyser: null,
    sourceA: null, sourceB: null, gainA: null, gainB: null,
    eqBass: null, eqMid: null, eqTreble: null,
    bufferA: null, bufferB: null, trackAId: null, trackBId: null,
    isPlaying: false, isVinyl: false, isScratching: false,
    shuffle: false, repeat: false, volume: 0.8, crossfader: 0.5,
    startTime: 0, pausedTime: 0, animationFrame: null,
    visualizerEnabled: true, beatEnergy: 0, energyHistory: [],
    queue: [], queueIndex: -1, audioReady: false,
  };

  // ------------------------------------------------------------------
  // Audio Engine — Web Audio API
  // ------------------------------------------------------------------
  const audioEngine = (() => {
    async function init() {
      if (state.audioCtx) return state.audioCtx;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) throw new Error("Web Audio API not supported in this browser");
      state.audioCtx = new AudioCtx();

      state.masterGain = state.audioCtx.createGain();
      state.masterGain.gain.value = state.volume;

      state.analyser = state.audioCtx.createAnalyser();
      state.analyser.fftSize = 2048;
      state.analyser.smoothingTimeConstant = 0.3;

      state.eqBass = state.audioCtx.createBiquadFilter();
      state.eqBass.type = "lowshelf"; state.eqBass.frequency.value = 320; state.eqBass.gain.value = 0;
      state.eqMid = state.audioCtx.createBiquadFilter();
      state.eqMid.type = "peaking"; state.eqMid.frequency.value = 1000; state.eqMid.Q.value = 1; state.eqMid.gain.value = 0;
      state.eqTreble = state.audioCtx.createBiquadFilter();
      state.eqTreble.type = "highshelf"; state.eqTreble.frequency.value = 3200; state.eqTreble.gain.value = 0;

      state.gainA = state.audioCtx.createGain();
      state.gainB = state.audioCtx.createGain();

      state.eqBass.connect(state.eqMid);
      state.eqMid.connect(state.eqTreble);
      state.eqTreble.connect(state.masterGain);
      state.masterGain.connect(state.analyser);
      state.analyser.connect(state.audioCtx.destination);
      state.gainA.connect(state.eqBass);
      state.gainB.connect(state.eqBass);

      updateCrossfader(state.crossfader);
      updateVolume(state.volume);

      if (state.audioCtx.state === "suspended") await state.audioCtx.resume();
      state.audioReady = true;
      return state.audioCtx;
    }

    function updateVolume(v) {
      state.volume = Math.max(0, Math.min(1, Number(v)));
      if (state.masterGain) state.masterGain.gain.value = state.volume;
      const el = $("#volumeSlider"); if (el) el.value = state.volume;
    }

    function updateCrossfader(x) {
      state.crossfader = Math.max(0, Math.min(1, Number(x)));
      const angle = state.crossfader * (Math.PI / 2);
      if (state.gainA) state.gainA.gain.value = Math.cos(angle);
      if (state.gainB) state.gainB.gain.value = Math.sin(angle);
      const el = $("#crossfader"); if (el) el.value = (state.crossfader * 100).toFixed(0);
    }

    async function loadBuffer(url) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} loading audio`);
      const ab = await res.arrayBuffer();
      return state.audioCtx.decodeAudioData(ab);
    }

    async function loadTrack(songId, track = "A") {
      if (!state.audioReady) await init();
      const song = state.songs.find((s) => s.song_id === songId) || state.details[songId];
      if (!song || !song.audio_url) throw new Error("No audio URL for this song");
      const buffer = await loadBuffer(song.audio_url);
      if (track === "A") { state.bufferA = buffer; state.trackAId = songId; }
      else { state.bufferB = buffer; state.trackBId = songId; }
      return { song, buffer };
    }

    function createSource(buffer, gainNode) {
      const src = state.audioCtx.createBufferSource();
      src.buffer = buffer;
      src.connect(gainNode);
      return src;
    }

    function play() {
      if (!state.audioCtx) { toast("Audio engine not initialized — click ACTIVATE AUDIO", true); return false; }
      if (!state.bufferA) { toast("No track loaded — pick a song first", true); return false; }
      if (state.audioCtx.state === "suspended") state.audioCtx.resume();

      // Stop existing sources
      if (state.sourceA) { try { state.sourceA.stop(0); } catch (_) {} state.sourceA.disconnect(); state.sourceA = null; }
      if (state.sourceB) { try { state.sourceB.stop(0); } catch (_) {} state.sourceB.disconnect(); state.sourceB = null; }

      state.isPlaying = true;
      state.startTime = state.audioCtx.currentTime - state.pausedTime;

      // Play Track A
      state.sourceA = createSource(state.bufferA, state.gainA);
      state.sourceA.loop = state.repeat;
      state.sourceA.start(0, state.pausedTime % state.bufferA.duration);

      // Play Track B if crossfader favors it
      if (state.bufferB && state.crossfader > 0.05) {
        state.sourceB = createSource(state.bufferB, state.gainB);
        state.sourceB.loop = state.repeat;
        state.sourceB.start(0, state.pausedTime % state.bufferB.duration);
      }

      state.duration = state.bufferA ? state.bufferA.duration : 0;
      updateUI();
      requestAnimationFrame(loop);
      toast("Playing: " + (state.trackAId ? "track loaded" : ""));
      return true;
    }

    function pause() {
      if (!state.isPlaying) return;
      if (state.sourceA) { try { state.sourceA.stop(0); } catch (_) {} state.sourceA.disconnect(); state.sourceA = null; }
      if (state.sourceB) { try { state.sourceB.stop(0); } catch (_) {} state.sourceB.disconnect(); state.sourceB = null; }
      state.pausedTime = state.audioCtx.currentTime - state.startTime;
      state.isPlaying = false;
      updateUI();
      cancelAnimationFrame(state.animationFrame);
    }

    function togglePlay() {
      if (!state.audioReady) {
        audioEngine.init().then(() => {
          state.audioReady = true;
          visualizer.start();
          const btn = $("#btnInitAudio"); if (btn) { btn.classList.add("active"); btn.textContent = "AUDIO LIVE"; }
          if (state.bufferA) play(); else toast("Initialize audio done — now load a track and press Play");
        }).catch(e => toast(`Audio init failed: ${e.message}`, true));
        return;
      }
      if (state.isPlaying) pause(); else play();
    }

    function stop() { pause(); state.pausedTime = 0; updateUI(); }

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
      if (state.shuffle) state.queueIndex = Math.floor(Math.random() * state.queue.length);
      else state.queueIndex = (state.queueIndex + 1) % state.queue.length;
      loadAndPlay(state.queue[state.queueIndex]);
    }

    function prevTrack() {
      if (state.queue.length === 0) return;
      state.queueIndex = (state.queueIndex - 1 + state.queue.length) % state.queue.length;
      loadAndPlay(state.queue[state.queueIndex]);
    }

    async function loadAndPlay(songId) {
      if (!state.audioReady) {
        try { await audioEngine.init(); state.audioReady = true; visualizer.start(); const btn = $("#btnInitAudio"); if (btn) { btn.classList.add("active"); btn.textContent = "AUDIO LIVE"; } }
        catch (e) { toast(`Audio init failed: ${e.message}`, true); return; }
      }
      try {
        await loadTrack(songId, "A");
        const nextIdx = state.queueIndex >= 0 ? state.queueIndex + 1 : 0;
        if (state.queue[nextIdx] && state.queue[nextIdx] !== songId) {
          await loadTrack(state.queue[nextIdx], "B");
        } else { state.bufferB = null; state.trackBId = null; }
        updateTrackInfo();
        waveform.setBuffer(state.bufferA);
        // Auto-play after load
        play();
      } catch (e) { toast(`Failed to load track: ${e.message}`, true); console.error(e); }
    }

    function setEQ(band, value) {
      if (!state.audioCtx) return;
      const v = parseFloat(value);
      if (band === "bass") state.eqBass.gain.value = v;
      if (band === "mid") state.eqMid.gain.value = v;
      if (band === "treble") state.eqTreble.gain.value = v;
    }

    function getAnalyser() { return state.analyser; }

    function loop() {
      if (!state.isPlaying) return;
      state.animationFrame = requestAnimationFrame(loop);
      updateUI();
    }

    return { init, updateVolume, updateCrossfader, loadTrack, play, pause, togglePlay, stop,
             seek, getCurrentTime, nextTrack, prevTrack, loadAndPlay, setEQ, getAnalyser, loop };
  })();




  // ------------------------------------------------------------------
  // Visualizer — Sonic Core (real audio data from AnalyserNode)
  // Runs its own animation loop whenever audio context is initialized
  // ------------------------------------------------------------------
  const visualizer = (() => {
    const canvas = $("#visualizerCanvas");
    if (!canvas) return { start() {}, stop() {} };
    const ctx = canvas.getContext("2d", { alpha: false });
    let w = 0, h = 0;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const r = canvas.getBoundingClientRect();
      w = r.width; h = r.height;
      canvas.width = Math.max(1, w * dpr); canvas.height = Math.max(1, h * dpr);
      ctx.scale(dpr, dpr);
    }
    window.addEventListener("resize", resize);
    resize();

    const analyser = audioEngine.getAnalyser();
    let freqData = null, timeData = null;
    if (analyser) {
      freqData = new Uint8Array(analyser.frequencyBinCount);
      timeData = new Uint8Array(analyser.frequencyBinCount);
    }

    function draw() {
      if (!state.visualizerEnabled) {
        state.animationFrame = requestAnimationFrame(draw);
        return;
      }
      ctx.clearRect(0, 0, w, h);

      const cx = w / 2, cy = h / 2;
      const radius = Math.min(w, h) * 0.3;
      let avgEnergy = 0;

      if (state.analyser && freqData && timeData) {
        state.analyser.getByteFrequencyData(freqData);
        state.analyser.getByteTimeDomainData(timeData);

        let bassSum = 0;
        for (let i = 0; i < 30; i++) bassSum += freqData[i];
        const beatEnergy = bassSum / 30 / 255;
        state.energyHistory.push(beatEnergy);
        if (state.energyHistory.length > 10) state.energyHistory.shift();
        avgEnergy = state.energyHistory.reduce((a, b) => a + b, 0) / state.energyHistory.length;
        state.beatEnergy = avgEnergy;

        // Beat-reactive background
        const raveBg = $("#raveBg");
        if (raveBg) {
          const int = 0.05 + avgEnergy * 0.3;
          raveBg.style.background = `radial-gradient(circle at 20% 30%, rgba(183,255,53,${0.1 + int}), transparent 40%), radial-gradient(circle at 80% 70%, rgba(0,243,255,${0.04 + int * 0.6}), transparent 40%), radial-gradient(circle at 50% 50%, rgba(255,49,49,${0.03 + int * 0.8}), transparent 50%)`;
          if (avgEnergy > 0.4) raveBg.classList.add("beat-active");
          else raveBg.classList.remove("beat-active");
        }

        // Energy Reactor
        const rb = $("#reactorBar"), rv = $("#reactorValue");
        if (rb) rb.style.width = `${Math.round(avgEnergy * 100)}%`;
        if (rv) rv.textContent = avgEnergy.toFixed(2);
      }

      // Draw Sonic Core — always renders, reacts to audio when available
      const barCount = 64, step = (Math.PI * 2) / barCount;
      const maxRadius = radius * (0.5 + avgEnergy * 0.5);
      ctx.lineWidth = 2; ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < barCount; i++) {
        const fv = freqData ? freqData[Math.floor((i / barCount) * freqData.length)] / 255 : 0.3;
        const tv = timeData ? (timeData[i] / 255 - 0.5) * 2 : 0;
        const r = radius + fv * maxRadius * 0.6 + tv * radius * 0.15;
        const a = i * step - Math.PI / 2;
        const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, "#B7FF35"); grad.addColorStop(0.5, "#00F3FF"); grad.addColorStop(1, "#FF3131");
      ctx.strokeStyle = grad; ctx.shadowColor = "#B7FF35";
      ctx.shadowBlur = avgEnergy > 0.3 ? 20 : 10;
      ctx.globalAlpha = 0.9; ctx.stroke();
      ctx.shadowBlur = 0;

      const pulse = 1 + Math.sin(Date.now() * 0.01) * 0.2 + avgEnergy * 0.5;
      ctx.fillStyle = "#B7FF35";
      ctx.beginPath(); ctx.arc(cx, cy, 4 + pulse * 3, 0, Math.PI * 2); ctx.fill();

      ctx.strokeStyle = "rgba(183,255,53,0.2)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(cx, cy, radius * (0.9 + avgEnergy * 0.2), 0, Math.PI * 2); ctx.stroke();

      state.animationFrame = requestAnimationFrame(draw);
    }

    function start() { cancelAnimationFrame(state.animationFrame); state.animationFrame = requestAnimationFrame(draw); }
    function stop() { cancelAnimationFrame(state.animationFrame); }
    return { start, stop };
  })();

  // ------------------------------------------------------------------
  // Waveform (real AudioBuffer data)
  // ------------------------------------------------------------------
  const waveform = (() => {
    const canvas = $("#waveformCanvas");
    const overlay = $("#waveformOverlay");
    if (!canvas) return { setBuffer() {}, draw() {}, resize() {} };
    const ctx = canvas.getContext("2d");
    let w = 0, h = 0, buffer = null;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const r = canvas.getBoundingClientRect();
      w = r.width; h = r.height;
      canvas.width = Math.max(1, w * dpr); canvas.height = Math.max(1, h * dpr);
      canvas.style.width = w + "px"; canvas.style.height = h + "px";
      draw();
    }
    window.addEventListener("resize", resize);

    function setBuffer(buf) { buffer = buf; draw(); }

    function draw() {
      if (!buffer || !ctx) { if (ctx) ctx.clearRect(0, 0, w || 300, h || 110); return; }
      const dpr = window.devicePixelRatio || 1;
      const cw = canvas.width / dpr, ch = canvas.height / dpr;
      ctx.clearRect(0, 0, cw, ch);
      const data = buffer.getChannelData(0);
      const step = Math.ceil(data.length / cw);
      const amp = ch / 2;
      ctx.strokeStyle = "#B7FF35"; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let x = 0; x < cw; x++) {
        const v = data[Math.floor(x * step)] * amp;
        if (x === 0) ctx.moveTo(x, ch / 2);
        ctx.lineTo(x, ch / 2 + v);
      }
      ctx.stroke();
      ctx.beginPath();
      for (let x = 0; x < cw; x++) {
        const v = data[Math.floor(x * step)] * amp;
        if (x === 0) ctx.moveTo(x, ch / 2);
        ctx.lineTo(x, ch / 2 - v);
      }
      ctx.stroke();
      if (state.bufferA) {
        const cur = audioEngine.getCurrentTime();
        const pct = Math.max(0, Math.min(1, cur / state.bufferA.duration));
        const px = pct * cw;
        ctx.strokeStyle = "#FF3131"; ctx.lineWidth = 2; ctx.beginPath();
        ctx.moveTo(px, 0); ctx.lineTo(px, ch); ctx.stroke();
        if (overlay) { overlay.style.width = `${pct * 100}%`; }
      }
    }

    function onClick(e) {
      if (!buffer) return;
      const r = canvas.getBoundingClientRect();
      const pct = (e.clientX - r.left) / r.width;
      audioEngine.seek(pct * buffer.duration);
      draw();
    }
    function onMove(e) {
      if (!buffer || !overlay) return;
      const r = canvas.getBoundingClientRect();
      const pct = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      overlay.style.width = `${pct * 100}%`; overlay.style.opacity = "0.6";
    }
    function onLeave() {
      if (!overlay) return;
      overlay.style.opacity = "0";
      if (state.bufferA) {
        const pct = audioEngine.getCurrentTime() / state.bufferA.duration;
        overlay.style.width = `${Math.max(0, Math.min(1, pct)) * 100}%`;
      }
    }

    canvas.addEventListener("click", onClick);
    canvas.addEventListener("mousemove", onMove);
    canvas.addEventListener("mouseleave", onLeave);

    return { setBuffer, draw, resize };
  })();

  // ------------------------------------------------------------------
  // UI
  // ------------------------------------------------------------------
  function updateUI() {
    const btnPlay = $("#btnPlay");
    const btnStatus = $("#playerStatus");
    if (btnPlay) {
      btnPlay.textContent = state.isPlaying ? "⏸" : "▶";
      btnPlay.classList.toggle("playing", state.isPlaying);
      btnPlay.disabled = !state.bufferA && !state.audioReady;
    }
    if (btnStatus) {
      btnStatus.textContent = state.isPlaying ? "Playing" : (state.bufferA ? "Ready" : "No track");
      btnStatus.classList.toggle("active", state.isPlaying);
    }
    waveform.draw();
    const disc = $("#vinylDisc"); if (disc) disc.classList.toggle("spinning", state.isPlaying && state.isVinyl);
    const needle = $("#vinylNeedle"); if (needle) needle.classList.toggle("scratching", state.isScratching);
  }

  function updateTrackInfo() {
    const song = state.songs.find((s) => s.song_id === state.trackAId) || state.details[state.trackAId];
    if (!song) return;
    const t = $("#trackTitle"); if (t) t.textContent = song.title || "—";
    const a = $("#trackArtist"); if (a) a.textContent = song.artist || "—";
    const b = $("#trackBpm"); if (b) b.textContent = fmt(song.bpm, 0);
    const g = $("#trackGenre"); if (g) g.textContent = (song.genres && song.genres.length) ? song.genres[0] : "—";
    const e = $("#trackEnergy");
    if (e) {
      const en = song.features && song.features.energy != null ? song.features.energy : song.energy;
      e.textContent = en != null ? fmt(en) : "—";
    }
  }

  // ------------------------------------------------------------------
  // Player wiring
  // ------------------------------------------------------------------
  function wirePlayer() {
    const els = {
      btnInit: $("#btnInitAudio"), btnPlay: $("#btnPlay"), btnPrev: $("#btnPrev"),
      btnNext: $("#btnNext"), btnShuffle: $("#btnShuffle"), btnRepeat: $("#btnRepeat"),
      btnVinyl: $("#btnVinylMode"), btnScratch: $("#btnScratch"),
      volSlider: $("#volumeSlider"), xfade: $("#crossfader"),
      eqBass: $("#eqBass"), eqMid: $("#eqMid"), eqTreble: $("#eqTreble"),
      vinylMode: $("#vinylMode"), scratchPad: $("#scratchPad"),
    };

    if (els.btnInit) els.btnInit.addEventListener("click", async () => {
      try {
        await audioEngine.init();
        state.audioReady = true;
        els.btnInit.classList.add("active");
        els.btnInit.textContent = "AUDIO LIVE";
        toast("Web Audio API initialized — load a track and press Play");
      } catch (e) { toast(`Audio init failed: ${e.message}`, true); }
    });
    if (els.btnPlay) els.btnPlay.addEventListener("click", audioEngine.togglePlay);
    if (els.btnPrev) els.btnPrev.addEventListener("click", () => audioEngine.prevTrack());
    if (els.btnNext) els.btnNext.addEventListener("click", () => audioEngine.nextTrack());
    if (els.btnShuffle) els.btnShuffle.addEventListener("click", () => { state.shuffle = !state.shuffle; els.btnShuffle.classList.toggle("toggled", state.shuffle); });
    if (els.btnRepeat) els.btnRepeat.addEventListener("click", () => { state.repeat = !state.repeat; els.btnRepeat.classList.toggle("toggled", state.repeat); });
    if (els.volSlider) els.volSlider.addEventListener("input", (e) => audioEngine.updateVolume(e.target.value));
    if (els.xfade) els.xfade.addEventListener("input", (e) => audioEngine.updateCrossfader(e.target.value / 100));
    if (els.eqBass) els.eqBass.addEventListener("input", (e) => audioEngine.setEQ("bass", e.target.value));
    if (els.eqMid) els.eqMid.addEventListener("input", (e) => audioEngine.setEQ("mid", e.target.value));
    if (els.eqTreble) els.eqTreble.addEventListener("input", (e) => audioEngine.setEQ("treble", e.target.value));
    if (els.btnVinyl) els.btnVinyl.addEventListener("click", () => {
      state.isVinyl = !state.isVinyl;
      els.btnVinyl.classList.toggle("active", state.isVinyl);
      if (els.vinylMode) els.vinylMode.hidden = !state.isVinyl;
      updateUI();
    });
    if (els.btnScratch) els.btnScratch.addEventListener("click", () => {
      state.isScratching = !state.isScratching;
      els.btnScratch.classList.toggle("active", state.isScratching);
      const needle = $("#vinylNeedle"); if (needle) needle.classList.toggle("scratching", state.isScratching);
    });

    // Scratch pad
    let sx = 0, st = 0;
    if (els.scratchPad) {
      els.scratchPad.addEventListener("mousedown", (e) => {
        if (!state.isPlaying || !state.bufferA) return;
        state.isScratching = true; sx = e.clientX; st = audioEngine.getCurrentTime();
        audioEngine.pause();
      });
    }
    window.addEventListener("mousemove", (e) => {
      if (!state.isScratching) return;
      const dx = e.clientX - sx;
      const nt = st + dx * 0.001;
      audioEngine.seek(Math.max(0, Math.min(state.bufferA ? state.bufferA.duration : 0, nt)));
      const needle = $("#vinylNeedle"); if (needle) needle.style.transform = `rotate(${Math.sin(dx * 0.05) * 15}deg)`;
    });
    window.addEventListener("mouseup", () => {
      if (state.isScratching) {
        state.isScratching = false;
        const needle = $("#vinylNeedle"); if (needle) needle.style.transform = "rotate(0deg)";
        audioEngine.play();
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
      if (e.code === "Space") { e.preventDefault(); audioEngine.togglePlay(); }
      if (e.code === "ArrowLeft") { e.preventDefault(); audioEngine.prevTrack(); }
      if (e.code === "ArrowRight") { e.preventDefault(); audioEngine.nextTrack(); }
      if (e.code === "KeyV") { if (els.btnVinyl) els.btnVinyl.click(); }
      if (e.code === "KeyM") { if (els.btnInit) els.btnInit.click(); }
    });
  }

  // ------------------------------------------------------------------
  // Existing features (preserved)
  // ------------------------------------------------------------------
  function populateSeedSelect(filter = "") {
    const select = $("#seed-select"); if (!select) return;
    const term = filter.trim().toLowerCase();
    const items = state.songs.filter((s) => `${s.title} ${s.artist} ${s.genres.join(" ")}`.toLowerCase().includes(term));
    if (!items.length) { select.innerHTML = '<option value="">No matches</option>'; return; }
    select.innerHTML = items.map(s => `<option value="${esc(s.song_id)}">${esc(s.title)} — ${esc(s.artist)}</option>`).join("");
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
      segments = `<div style="display:flex;gap:0.5rem;margin-top:0.6rem;">
        <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Intro</span><strong style="color:var(--acid-lime);">${fmt(song.segments.intro.bpm, 0)}</strong> BPM</div>
        <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Middle</span><strong style="color:var(--acid-lime);">${fmt(song.segments.middle.bpm, 0)}</strong> BPM</div>
        <div style="flex:1;background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Outro</span><strong style="color:var(--acid-lime);">${fmt(song.segments.outro.bpm, 0)}</strong> BPM</div></div>`;
    }
    const el = $("#seed-detail"); if (!el) return;
    el.innerHTML = `<h3>${esc(song.title)} ${badge}</h3><p class="muted">${esc(song.artist)} · ${esc(song.album)}</p>
      <div class="chips">${song.genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("")}</div>
      <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.5rem;margin-top:0.7rem;">
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">BPM</span><strong style="color:var(--acid-lime);">${fmt(song.bpm, 0)}</strong></div>
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Energy</span><strong>${fmt(song.energy)}</strong></div>
        <div style="background:var(--deep-forest-2);border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.5rem 0.6rem;"><span style="display:block;color:var(--muted-grey);font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;">Key</span><strong>${esc(key)}</strong></div>
      </div>${segments}`;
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
    const btn = $("#recommend-btn"); if (!btn) return;
    btn.disabled = true; btn.textContent = "Ranking…";
    try {
      const result = await api("/recommendations", {
        method: "POST",
        body: JSON.stringify({
          song_id: state.seedId,
          limit: numVal("#limit", 5),
          playlist_id: val("#playlist-scope") || undefined,
          preferences: {
            tempo: val("#pref-tempo") || "any",
            energy: val("#pref-energy") || "any",
            vibe: val("#pref-vibe") || "any",
            transition: val("#pref-transition") || "any",
            discovery: val("#pref-discovery") || "any",
          },
        }),
      });
      renderResults(result);
    } catch (e) { toast(e.message, true); }
    finally { btn.disabled = false; btn.textContent = "Get Recommendations"; }
  }

  function renderResults(result) {
    const heading = $("#results-heading"); if (heading) heading.hidden = false;
    state.lastRecommendations = result.recommendations || [];
    const container = $("#results"); if (!container) return;
    if (!result.recommendations || !result.recommendations.length) {
      container.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No candidates found.</p>';
      populateTransitionSelects(); return;
    }
    container.innerHTML = result.recommendations.map(renderResultCard).join("");
    $$(".transition-to-btn", container).forEach((btn) => {
      btn.addEventListener("click", () => {
        const to = btn.dataset.songId; const from = state.seedId;
        const ts = $("#transition-to"); const fs = $("#transition-from");
        if (ts) ts.value = to; if (fs) fs.value = from; generateTransition();
      });
    });
    populateTransitionSelects(result.seed && result.seed.song_id ? result.seed.song_id : state.seedId);
  }

  function renderResultCard(rec) {
    const score = rec && rec.final_score != null ? rec.final_score : 0;
    const percent = Math.round(score * 100);
    const expl = rec && rec.explanation ? rec.explanation : { factors: [], caveats: [], summary: "" };
    const factors = (expl.factors || []).map((f) =>
      `<div class="factor"><span class="name">${esc(f.name)}</span><span class="bar"><i style="width:${Math.round((f.score || 0) * 100)}%"></i></span><span class="val">${fmt(f.score)}</span></div><p class="factor-detail">${esc(f.detail || "")}</p>`).join("");
    const caveats = (expl.caveats || []).map((c) => `<p class="caveat">${esc(c)}</p>`).join("");
    const player = rec && rec.audio_url ? `<audio class="mini-player" controls preload="none" src="${esc(rec.audio_url)}"></audio>` : "";
    return `<article class="result-card"><div class="rank">#${rec && rec.rank != null ? rec.rank : "?"}</div><div class="result-main">
      <div class="result-head"><h3>${esc(rec && rec.title)}</h3><span class="muted">${esc(rec && rec.artist)} · ${esc(rec && rec.album)}</span><span class="score">${fmt(score)}</span></div>
      <div class="score-bar"><i style="width:${percent}%"></i></div>${player}
      <div class="chips"><span class="chip">graph ${fmt(rec && rec.graph_score)}</span><span class="chip">transition ${fmt(rec && rec.transition_score)}</span><span class="chip">similarity ${fmt(rec && rec.musical_similarity_score)}</span><span class="chip">instruments ${fmt(rec && rec.instrument_score)}</span></div>
      <details class="why"><summary>Why this track</summary><p class="summary-text">${esc(expl.summary)}</p>${factors}${caveats}</details>
      <div class="transition-inline"><button class="ghost transition-to-btn" type="button" data-song-id="${esc(rec && rec.song_id)}">Load in Player</button></div>
    </div></article>`;
  }

  function renderLibrary() {
    const grid = $("#library-grid"); if (!grid) return;
    const term = ($("#library-search").value || "").trim().toLowerCase();
    let items = [];
    try {
      items = state.songs.filter((s) => {
        const g = Array.isArray(s.genres) ? s.genres.join(" ") : "";
        return `${s.title || ""} ${s.artist || ""} ${g}`.toLowerCase().includes(term);
      });
    } catch (e) {
      items = state.songs.slice();
    }
    if (!items.length) { grid.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No songs in library. Add songs via Upload or DJ Set Upload.</p>'; return; }
    grid.innerHTML = items.map((song) => {
      const badge = sourceBadge(song.source);
      const key = song.key ? song.key.camelot : "—";
      const fg = Array.isArray(song.genres) && song.genres.length ? song.genres[0] : "—";
      const player = song.audio_url ? `<audio class="mini-player" controls preload="none" src="${esc(song.audio_url)}"></audio>` : "";
      return `<article class="song-card"><button class="song-card-body" data-id="${esc(song.song_id)}" type="button"><h3>${esc(song.title)}</h3><p class="by">${esc(song.artist)}</p><div class="chips">${badge}<span class="chip">${esc(fg)}</span></div><div class="meta"><span class="chip">${fmt(song.bpm, 0)} BPM</span><span class="chip">energy ${fmt(song.energy)}</span><span class="chip">${esc(key)}</span></div></button>${player}</article>`;
    }).join("");
    $$(".song-card-body", grid).forEach((card) => {
      card.addEventListener("click", async () => {
        const id = card.dataset.id; state.seedId = id;
        await selectSeed(id);
        try { await audioEngine.loadAndPlay(id); } catch (e) { toast("Initialize audio first, then click again", true); }
      });
    });
  }

  function renderPlaylists() {
    const list = $("#playlist-list"); if (!list) return;
    if (!state.playlists.length) { list.innerHTML = '<p class="empty" style="color:var(--muted-grey);border:1px dashed rgba(119,127,121,0.2);border-radius:8px;padding:1.4rem;text-align:center;">No playlists yet.</p>'; return; }
    list.innerHTML = state.playlists.map((playlist) => {
      const songs = playlist.songs.length
        ? `<ol>${playlist.songs.map((song) => `<li><span><strong>${esc(song.title)}</strong> <span class="by">${esc(song.artist)}</span></span>${song.audio_url ? `<audio class="mini-player inline" controls preload="none" src="${esc(song.audio_url)}"></audio>` : ""}<button class="ghost" type="button" data-seed="${esc(song.song_id)}" style="margin-left:auto;">Recommend →</button></li>`).join("")}</ol>`
        : '<p class="hint">Empty playlist.</p>';
      return `<article class="playlist"><div class="playlist-head"><h3>${esc(playlist.name)}</h3><span class="count">${playlist.songs.length} song${playlist.songs.length === 1 ? "" : "s"}</span><span class="chip">${esc(playlist.playlist_id)}</span></div>${songs}</article>`;
    }).join("");
    $$("#playlist-list [data-seed]").forEach((b) => b.addEventListener("click", () => useSeed(b.dataset.seed)));
  }

  function useSeed(songId) {
    state.seedId = songId; switchTab("discover");
    $("#seed-search").value = ""; populateSeedSelect();
    const sel = $("#seed-select"); if ([...sel.options].some((o) => o.value === songId)) sel.value = songId;
    selectSeed(songId);
  }

  // ------------------------------------------------------------------
  // Track B selection
  // ------------------------------------------------------------------
  function populateTrackBSelect() {
    const sel = $("#trackBSelect"); if (!sel) return;
    const current = sel.value;
    sel.innerHTML = '<option value="">— none —</option>' + state.songs.map((s) =>
      `<option value="${esc(s.song_id)}">${esc(s.title)} — ${esc(s.artist)}</option>`
    ).join("");
    if ([...sel.options].some((o) => o.value === current)) sel.value = current;
  }

  async function loadTrackB(songId) {
    if (!songId) { state.bufferB = null; state.trackBId = null; const el = $("#trackBArtist"); if (el) el.textContent = "No Track B loaded"; return; }
    if (!state.audioReady) {
      try { await audioEngine.init(); state.audioReady = true; const btn = $("#btnInitAudio"); if (btn) { btn.classList.add("active"); btn.textContent = "AUDIO LIVE"; } }
      catch (e) { toast(`Audio init failed: ${e.message}`, true); return; }
    }
    try {
      await audioEngine.loadTrack(songId, "B");
      updateTrackInfo();
      toast("Track B loaded — use crossfader to mix");
    } catch (e) { toast(`Failed to load Track B: ${e.message}`, true); }
  }

  function updateTrackInfo() {
    const songA = state.songs.find((s) => s.song_id === state.trackAId) || state.details[state.trackAId];
    if (!songA) return;
    const t = $("#trackTitle"); if (t) t.textContent = songA.title || "—";
    const a = $("#trackArtist"); if (a) a.textContent = songA.artist || "—";
    const b = $("#trackBpm"); if (b) b.textContent = fmt(songA.bpm, 0);
    const g = $("#trackGenre"); if (g) g.textContent = (songA.genres && songA.genres.length) ? songA.genres[0] : "—";
    const e = $("#trackEnergy");
    if (e) {
      const en = songA.features && songA.features.energy != null ? songA.features.energy : songA.energy;
      e.textContent = en != null ? fmt(en) : "—";
    }
    // Track B info
    const songB = state.songs.find((s) => s.song_id === state.trackBId) || state.details[state.trackBId];
    const ba = $("#trackBArtist"); if (ba) ba.textContent = songB ? `${songB.title} — ${songB.artist}` : "No Track B loaded";
  }

  function populateSongSelect() {
    const sel = $("#add-song-select"); if (!sel) return;
    sel.innerHTML = state.songs.map((s) => `<option value="${esc(s.song_id)}">${esc(s.title)} — ${esc(s.artist)}</option>`).join("");
  }

  function populatePlaylistSelect() {
    const opts = state.playlists.length ? state.playlists.map((p) => `<option value="${esc(p.playlist_id)}">${esc(p.name)} (${p.songs.length})</option>`).join("") : '<option value="">No playlists yet</option>';
    $("#add-playlist-select").innerHTML = opts;
    $("#upload-playlist").innerHTML = '<option value="">— none —</option>' + opts;
  }

  function populatePlaylistScope() {
    const sel = $("#playlist-scope"); if (!sel) return;
    const cur = sel.value;
    const opts = state.playlists.length ? state.playlists.map((p) => `<option value="${esc(p.playlist_id)}">${esc(p.name)} (${p.songs.length})</option>`).join("") : "";
    sel.innerHTML = '<option value="">All songs</option>' + opts;
    if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  }

  function populateTransitionSelects(defaultFrom = null) {
    const fs = $("#transition-from"); const ts = $("#transition-to"); if (!fs || !ts) return;
    const opts = state.songs.map((s) => `<option value="${esc(s.song_id)}">${esc(s.title)} ? ${esc(s.artist)}</option>`).join("");
    fs.innerHTML = opts; ts.innerHTML = opts;
    const fid = defaultFrom || state.seedId || (state.songs[0] && state.songs[0].song_id); if (fid) fs.value = fid;
    const tid = (state.lastRecommendations.find((r) => r.song_id !== fs.value) || state.songs.find((s) => s.song_id !== fs.value))?.song_id; if (tid) ts.value = tid;
  }

  async function refreshDjAnalysis() {
    const box = $("#dj-analysis"); const fs = $("#transition-from"); const ts = $("#transition-to");
    if (!box || !fs || !ts) return;
    const byId = Object.fromEntries(state.songs.map((s) => [s.song_id, s]));
    box.textContent = "Measuring audio…";
    try {
      const [fa, ta] = await Promise.all([api(`/audio/analyze/${encodeURIComponent(fs.value)}`).catch(() => null), api(`/audio/analyze/${encodeURIComponent(ts.value)}`).catch(() => null)]);
      let comp = null;
      if (fa && ta) comp = await api(`/audio/analyze/${encodeURIComponent(fs.value)}/compatibility/${encodeURIComponent(ts.value)}`).catch(() => null);
      const fac = comp ? Object.entries(comp.factors || {}).map(([k, v]) => `<span class="chip">${esc(k)} ${fmt(v)}</span>`).join("") : "";
      box.innerHTML = `<div style="display:flex;flex-direction:column;gap:0.8rem;"><div style="border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.7rem 0.9rem;background:rgba(17,23,19,0.3);"><strong style="color:var(--acid-lime);font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;">Track A</strong><div style="display:flex;gap:0.5rem;margin-top:0.3rem;"><span class="chip">BPM ${fmt(fa?.bpm, 1)}</span><span class="chip">key ${esc(fa?.key_camelot || "n/a")}</span><span class="chip">beat ${fmt(fa?.beat_confidence)}</span></div></div><div style="border:1px solid rgba(119,127,121,0.15);border-radius:6px;padding:0.7rem 0.9rem;background:rgba(17,23,19,0.3);"><strong style="color:var(--acid-lime);font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;">Track B</strong><div style="display:flex;gap:0.5rem;margin-top:0.3rem;"><span class="chip">BPM ${fmt(ta?.bpm, 1)}</span><span class="chip">key ${esc(ta?.key_camelot || "n/a")}</span><span class="chip">beat ${fmt(ta?.beat_confidence)}</span></div></div></div>${comp ? `<div class="dj-compat"><strong>Outro→Intro compatibility ${fmt(comp.score)}</strong><div class="chips">${fac}</div>${(comp.warnings || []).map((w) => `<p class="caveat" style="margin:0.2rem 0 0;">${esc(w)}</p>`).join("")}</div>` : '<p class="hint" style="margin:0.3rem 0 0;">Real compatibility requires measured audio on both tracks.</p>'}`;
    } catch (e) { box.innerHTML = `<p class="caveat">${esc(e.message)}</p>`; }
  }

  async function refreshModelStatus() {
    const box = $("#dj-model-status"); if (!box) return;
    try {
      state.modelStatus = await api("/mix-model/status");
      const d = state.modelStatus.dataset; const m = state.modelStatus.metrics || {};
      box.textContent = `Mix: ${state.modelStatus.fallback_active ? "rule-based" : "ML model"} | ${d.valid_examples}/${d.min_examples_required} examples`;
    } catch (_) {}
  }

  async function trainDjModel() {
    const btn = $("#dj-train-btn"); const st = $("#transition-status"); if (!btn) return;
    btn.disabled = true; st.textContent = "Training…";
    try { const r = await api("/mix-model/train", { method: "POST" }); st.textContent = `Trained ${r.version} (MAE ${fmt(r.metrics.quality_mae)}).`; toast(st.textContent); await refreshModelStatus(); }
    catch (e) { st.textContent = "Training not ready."; toast(e.message, true); }
    finally { btn.disabled = false; }
  }

  async function generateTransition() {
    const fs = $("#transition-from"); const ts = $("#transition-to"); const st = $("#transition-status"); const out = $("#transition-result"); const btn = $("#transition-btn");
    if (!fs || !ts) return;
    const fromId = fs.value; const toId = ts.value;
    if (!fromId || !toId) { toast("Pick two songs first.", true); return; }
    if (fromId === toId) { toast("Pick two different songs.", true); return; }
    btn.disabled = true; btn.textContent = "Rendering…"; st.textContent = "Analyzing, planning, rendering…";
    out.innerHTML = '<p class="muted" style="margin:0;">Working — real audio analysis and rendering.</p>';
    try {
      const r = await api("/transitions", { method: "POST", body: JSON.stringify({ from_song_id: fromId, to_song_id: toId, render: true, analyze: true }) });
      state.lastTransition = r; renderTransitionResult(r);
      st.textContent = r.rendered ? "Transition audio ready." : "Plan ready.";
      await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
    } catch (e) { out.innerHTML = `<p class="caveat">${esc(e.message)}</p>`; st.textContent = "Failed."; toast(e.message, true); }
    finally { btn.disabled = false; btn.textContent = "Render Transition Audio"; }
  }

  function renderTransitionResult(plan) {
    const out = $("#transition-result"); if (!out) return;
    const reasons = (plan.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
    const warnings = (plan.warnings || []).map((w) => `<p class="caveat">${esc(w)}</p>`).join("");
    const notes = (plan.render_notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
    const player = plan.audio_url ? `<audio class="mini-player transition-player" controls preload="none" src="${esc(plan.audio_url)}"></audio>` : '<p class="hint">No rendered audio.</p>';
    const chip = plan.decision_source === "ml_model" ? `<span class="chip user">ML ${esc(plan.model_version || "")}</span>` : '<span class="chip synth">fallback</span>';
    out.innerHTML = `<div style="padding:0.75rem;"><div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.5rem;">${chip}<span class="chip">${esc(plan.technique)}</span><span class="chip">overlap ${fmt(plan.overlap_sec, 2)}s</span></div>${player}<details class="why" open style="margin-top:0.6rem;"><summary>Transition plan</summary><p class="summary-text" style="margin:0.4rem 0;"><strong>${esc(plan.from_title)}</strong> → <strong>${esc(plan.to_title)}</strong> (${fmt(plan.compatibility_score)} compat)</p><ul class="why-list" style="margin:0.4rem 0 0;font-size:0.78rem;">${reasons}</ul>${notes ? `<ul class="why-list" style="margin:0.4rem 0 0;font-size:0.78rem;">${notes}</ul>` : ""}${warnings}</details><div class="dj-feedback" style="margin-top:0.7rem;"><h3>Rate this transition</h3><div class="field-row" style="margin-bottom:0.5rem;">${ratingField("quality","Quality")}${ratingField("smoothness","Smoothness")}</div><div class="field-row" style="margin-bottom:0.5rem;">${ratingField("beat_alignment","Beat")}${ratingField("energy_progression","Energy")}</div><div class="field-row" style="margin-bottom:0.5rem;"><label class="check"><input type="checkbox" name="vocals_clash" /> Vocals clash</label><label class="check"><input type="checkbox" name="would_use" checked /> I would use this</label></div><label class="field"><span>Notes</span><input name="notes" type="text" maxlength="1000" placeholder="What worked?" /></label><button class="ghost" type="submit" style="width:auto;">Save feedback</button><span class="hint dj-feedback-status"></span></div></div>`;
    const form = out.querySelector("form"); if (form) form.addEventListener("submit", (e) => submitTransitionFeedback(e, plan.transition_id));
  }

  function ratingField(name, label) {
    return `<label class="field" style="flex:1;"><span>${esc(label)}</span><select name="${name}"><option value="5">5</option><option value="4">4</option><option value="3" selected>3</option><option value="2">2</option><option value="1">1</option></select></label>`;
  }

  async function submitTransitionFeedback(e, tid) {
    e.preventDefault();
    const d = new FormData(e.target); const p = { quality: Number(d.get("quality")), smoothness: Number(d.get("smoothness")), beat_alignment: Number(d.get("beat_alignment")), energy_progression: Number(d.get("energy_progression")), vocals_clash: d.has("vocals_clash"), would_use: d.has("would_use"), notes: String(d.get("notes") || "") };
    const se = e.target.querySelector(".dj-feedback-status"); se.textContent = "Saving…";
    try { await api(`/transitions/${encodeURIComponent(tid)}/feedback`, { method: "POST", body: JSON.stringify(p) }); se.textContent = "Saved."; toast("Feedback saved."); await refreshModelStatus(); } catch (err) { se.textContent = err.message; toast(err.message, true); }
  }

  async function refreshAll() {
    const [s, p] = await Promise.all([api("/songs"), api("/playlists")]);
    state.songs = s; state.playlists = p; state.details = {};
    populateSeedSelect(val("#seed-search")); populateSongSelect(); populatePlaylistSelect(); populatePlaylistScope();
    populateTrackBSelect();
    renderLibrary(); renderPlaylists(); populateTransitionSelects();
    await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
  }

  async function init() {
    try { await refreshAll(); } catch (e) { toast(`Load failed: ${e.message}`, true); }
  }

  function switchTab(name) {
    $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
    if (name === "discover") populateSeedSelect();
    if (name === "library") renderLibrary();
  }

  // ------------------------------------------------------------------
  // Mouse follower
  // ------------------------------------------------------------------
  (() => {
    const f = $("#mouseFollower"); if (!f) return;
    window.addEventListener("mousemove", (e) => { f.style.left = e.clientX + "px"; f.style.top = e.clientY + "px"; });
    document.body.addEventListener("mousedown", () => f.classList.add("active"));
    document.body.addEventListener("mouseup", () => f.classList.remove("active"));
  })();

  // ------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------
  window.addEventListener("DOMContentLoaded", () => {
    try {
      $$(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

      const ss = $("#seed-search"); if (ss) ss.addEventListener("input", (e) => { populateSeedSelect(e.target.value); if (state.seedId) selectSeed(state.seedId); });
      const ssel = $("#seed-select"); if (ssel) ssel.addEventListener("change", (e) => selectSeed(e.target.value));
      const ps = $("#playlist-scope"); if (ps) ps.addEventListener("change", () => { const h = $("#playlist-scope-hint"); if (h) h.hidden = ps.value === ""; });
      const rb = $("#recommend-btn"); if (rb) rb.addEventListener("click", getRecommendations);

      const uf = $("#upload-form"); if (uf) uf.addEventListener("submit", async (e) => {
        e.preventDefault(); const fd = new FormData(uf);
        const payload = { title: String(fd.get("title") ?? "").trim(), singer: String(fd.get("singer") ?? "").trim(), genres: String(fd.get("genres") ?? "").split(",").map(g => g.trim()).filter(Boolean), collaborations: String(fd.get("collaborations") ?? "").split(",").map(g => g.trim()).filter(Boolean), production_team: String(fd.get("production_team") ?? "").split(",").map(g => g.trim()).filter(Boolean), instruments: String(fd.get("instruments") ?? "").split(",").map(g => g.trim()).filter(Boolean) };
        const al = String(fd.get("album") ?? "").trim(); if (al) payload.album = al;
        const ky = String(fd.get("key") ?? "").trim(); if (ky) payload.key = ky;
        const pid = String(fd.get("playlist_id") ?? ""); if (pid) payload.playlist_id = pid;
        ["bpm","energy","danceability","valence","acousticness","instrumentalness","duration_sec"].forEach(n => { const v = String(fd.get(n) ?? "").trim(); if (v) { const nv = Number(v); if (Number.isFinite(nv)) payload[n] = nv; } });
        const file = uf.querySelector('input[name="audio"]').files?.[0] || null;
        const btn = uf.querySelector('button[type="submit"]'); btn.disabled = true; btn.textContent = "Uploading…";
        try { let song = await api("/songs", { method: "POST", body: JSON.stringify(payload) }); if (file) { btn.textContent = "Uploading audio…"; await api(`/songs/${encodeURIComponent(song.song_id)}/audio?${new URLSearchParams({ filename: file.name })}`, { method: "PUT", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file }); song = await api(`/songs/${encodeURIComponent(song.song_id)}`); } state.details[song.song_id] = song; uf.reset(); await refreshAll(); toast(`Added “${song.title}”${file ? " with audio" : ""}.`); } catch (err) { toast(err.message, true); } finally { btn.disabled = false; btn.textContent = "Upload Song"; }
      });

      const pf = $("#playlist-form"); if (pf) pf.addEventListener("submit", async (e) => {
        e.preventDefault(); const nm = String(new FormData(pf).get("name") ?? "").trim();
        try { await api("/playlists", { method: "POST", body: JSON.stringify({ name: nm }) }); pf.reset(); await refreshAll(); switchTab("playlists"); } catch (err) { toast(err.message, true); }
      });

      const asb = $("#add-song-btn"); if (asb) asb.addEventListener("click", async () => {
        const pid = $("#add-playlist-select").value; const sid = $("#add-song-select").value;
        if (!pid) { toast("Create a playlist first.", true); return; } if (!sid) { toast("Pick a song.", true); return; }
        try { await api(`/playlists/${encodeURIComponent(pid)}/songs`, { method: "POST", body: JSON.stringify({ song_id: sid }) }); await refreshAll(); toast("Added."); } catch (err) { toast(err.message, true); }
      });

      const ls = $("#library-search"); if (ls) ls.addEventListener("input", renderLibrary);

      const djsu = $("#djset-upload-btn"); if (djsu) djsu.addEventListener("click", async () => {
        const files = [...($("#djset-files").files || [])]; if (!files[0]) { toast("Pick files first.", true); return; }
        for (const file of files) { try { await api("/dj-set/upload?" + new URLSearchParams({ filename: file.name }), { method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file }); } catch (err) { toast(`Failed: ${file.name}`, true); } }
        await refreshAll(); toast(`Uploaded ${files.length}.`);
      });

      const tb = $("#transition-btn"); if (tb) tb.addEventListener("click", generateTransition);
      const dtb = $("#dj-train-btn"); if (dtb) dtb.addEventListener("click", trainDjModel);
      const tf = $("#transition-from"); if (tf) tf.addEventListener("change", refreshDjAnalysis);
      const tt = $("#transition-to"); if (tt) tt.addEventListener("change", refreshDjAnalysis);

      const tbSel = $("#trackBSelect"); if (tbSel) tbSel.addEventListener("change", (e) => loadTrackB(e.target.value));

      wirePlayer();
      init();
    } catch (e) {
      toast(`UI init error: ${e.message}`, true);
      console.error(e);
    }
  });

})();