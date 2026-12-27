/* Music Discovery Graph — dependency-free frontend. */
(() => {
  "use strict";

  const API = "/api/v1";
  const state = {
    songs: [],
    playlists: [],
    seedId: null,
    details: {},
    lastRecommendations: [],
    lastTransition: null,
    modelStatus: null,
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  const FACTOR_LABELS = {
    graph: "Graph",
    transition: "Transition",
    musical_similarity: "Musical similarity",
    instrument: "Instruments",
    novelty: "Novelty",
    preference: "Preference",
  };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  }

  function label(name) {
    return FACTOR_LABELS[name] || String(name).replace(/_/g, " ");
  }

  function fmt(value, digits = 2) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "—";
  }

  async function api(path, options = {}) {
    const response = await fetch(API + path, {
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        if (body && body.detail) {
          detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        }
      } catch (_) { /* ignore non-JSON error bodies */ }
      throw new Error(detail);
    }
    if (response.status === 204) return null;
    return response.json();
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const element = $("#toast");
    element.textContent = message;
    element.classList.toggle("error", isError);
    element.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => element.classList.remove("show"), 3800);
  }

  // ------------------------------------------------------------------
  // Tabs
  // ------------------------------------------------------------------
  function switchTab(name) {
    $$(".tab").forEach((button) => {
      button.classList.toggle("active", button.dataset.tab === name);
    });
    $$(".panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${name}`);
    });
  }

  $$(".tab").forEach((button) => {
    button.addEventListener("click", () => switchTab(button.dataset.tab));
  });

  // ------------------------------------------------------------------
  // Discover
  // ------------------------------------------------------------------
  let seedRequest = 0;

  function populateSeedSelect(filter = "") {
    const select = $("#seed-select");
    if (!select) return;
    const term = filter.trim().toLowerCase();
    const items = state.songs.filter((song) => {
      if (!term) return true;
      return `${song.title} ${song.artist} ${song.genres.join(" ")}`
        .toLowerCase()
        .includes(term);
    });

    if (!items.length) {
      select.innerHTML = '<option value="">No matches</option>';
      return;
    }

    select.innerHTML = items
      .map((song) => {
        const suffix = song.source === "user" ? " · upload" : "";
        return `<option value="${esc(song.song_id)}">${esc(song.title)} — ${esc(song.artist)}${suffix}</option>`;
      })
      .join("");

    if (!items.some((song) => song.song_id === state.seedId)) {
      state.seedId = items[0].song_id;
    }
    select.value = state.seedId;
  }

  async function selectSeed(songId) {
    if (!songId) return;
    state.seedId = songId;
    const token = ++seedRequest;

    let detail = state.details[songId];
    if (!detail) {
      try {
        detail = await api(`/songs/${songId}`);
        state.details[songId] = detail;
      } catch (error) {
        detail = state.songs.find((song) => song.song_id === songId);
      }
    }
    if (token !== seedRequest || !detail) return;
    renderSeedDetail(detail);
  }

  function sourceBadge(source) {
    if (source === "user") return '<span class="chip user">upload</span>';
    if (source === "public_domain") return '<span class="chip synth">public domain</span>';
    return '<span class="chip synth">original synth</span>';
  }

  function renderSeedDetail(song) {
    const key = song.key
      ? `${song.key.tonic} ${song.key.mode} (${song.key.camelot})`
      : "not set";
    const badge = sourceBadge(song.source);

    let segments = "";
    if (song.segments) {
      segments = `
        <div class="kv">
          <div><span>Intro</span><strong>${fmt(song.segments.intro.bpm, 0)} BPM · ${fmt(song.segments.intro.energy)} e</strong></div>
          <div><span>Middle</span><strong>${fmt(song.segments.middle.bpm, 0)} BPM · ${fmt(song.segments.middle.energy)} e</strong></div>
          <div><span>Outro</span><strong>${fmt(song.segments.outro.bpm, 0)} BPM · ${fmt(song.segments.outro.energy)} e</strong></div>
          <div><span>Energy</span><strong>${fmt(song.energy)}</strong></div>
        </div>`;
    }

    const producers = Array.isArray(song.producers) && song.producers.length
      ? `<p class="hint">Producers: ${esc(song.producers.join(", "))}${song.label ? ` · Label: ${esc(song.label)}` : ""}</p>`
      : "";

    const player = song.audio_url
      ? `<audio class="mini-player" controls preload="none" src="${esc(song.audio_url)}"></audio>`
      : "";

    $("#seed-detail").innerHTML = `
      <h3>${esc(song.title)} ${badge}</h3>
      <p class="muted">${esc(song.artist)} · ${esc(song.album)}</p>
      ${player}
      <div class="chips">
        ${song.genres.map((genre) => `<span class="chip">${esc(genre)}</span>`).join("")}
      </div>
      <div class="kv">
        <div><span>BPM</span><strong>${fmt(song.bpm, 0)}</strong></div>
        <div><span>Energy</span><strong>${fmt(song.energy)}</strong></div>
        <div><span>Key</span><strong>${esc(key)}</strong></div>
        <div><span>Duration</span><strong>${song.duration_sec ? `${song.duration_sec}s` : "—"}</strong></div>
      </div>
      ${producers}
      ${segments}`;
  }

  async function getRecommendations() {
    const button = $("#recommend-btn");
    if (!state.seedId) {
      toast("Pick a seed song first.", true);
      return;
    }

    button.disabled = true;
    button.textContent = "Ranking…";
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
    } catch (error) {
      toast(error.message, true);
    } finally {
      button.disabled = false;
      button.textContent = "Get recommendations";
    }
  }

  function renderResults(result) {
    const heading = $("#results-heading");
    heading.hidden = false;
    state.lastRecommendations = result.recommendations || [];

    const weights = Object.entries(result.weights_used)
      .filter(([, value]) => value > 0)
      .map(([name, value]) => `<span class="chip">${esc(label(name))} ${Math.round(value * 100)}%</span>`)
      .join("");

    const playlistScope = $("#playlist-scope").value;
    const scopeChip = playlistScope
      ? `<span class="chip">playlist: ${esc(
          state.playlists.find((p) => p.playlist_id === playlistScope)?.name ||
            playlistScope
        )}</span>`
      : "";

    heading.innerHTML = `
      <div>
        <h2>Recommendations for ${esc(result.seed.title)}</h2>
        <p class="muted">Profile: ${esc(result.meta.intent_profile)} · ${result.meta.candidate_count} candidates · ${esc(result.meta.data_source)} data ${scopeChip}</p>
      </div>
      <div class="chips">${weights}</div>`;

    const container = $("#results");
    if (!result.recommendations.length) {
      container.innerHTML = '<p class="empty">No candidates found. Try another seed.</p>';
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
    const factors = rec.explanation.factors.map((factor) => `
      <div class="factor">
        <span class="name">${esc(label(factor.name))}</span>
        <span class="bar"><i style="width:${Math.round(factor.score * 100)}%"></i></span>
        <span class="val">${fmt(factor.score)}</span>
      </div>
      <p class="factor-detail">${esc(factor.detail)}</p>`).join("");

    const caveats = rec.explanation.caveats
      .map((caveat) => `<p class="caveat">${esc(caveat)}</p>`)
      .join("");

    const preference = rec.preference_score == null
      ? ""
      : `<span class="chip">preference ${fmt(rec.preference_score)}</span>`;

    const player = rec.audio_url
      ? `<audio class="mini-player" controls preload="none" src="${esc(rec.audio_url)}"></audio>`
      : "";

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
            ${preference}
          </div>
          <details class="why">
            <summary>Why this song</summary>
            <p class="summary-text">${esc(rec.explanation.summary)}</p>
            ${factors}
            ${caveats}
          </details>
          <div class="transition-inline">
            <button class="ghost transition-to-btn" type="button" data-song-id="${esc(rec.song_id)}">Generate transition from seed</button>
          </div>
        </div>
      </article>`;
  }

  // ------------------------------------------------------------------
  // Library
  // ------------------------------------------------------------------
  function renderLibrary() {
    const grid = $("#library-grid");
    const term = $("#library-search").value.trim().toLowerCase();
    const items = state.songs.filter((song) => {
      if (!term) return true;
      return `${song.title} ${song.artist} ${song.genres.join(" ")}`
        .toLowerCase()
        .includes(term);
    });

    if (!items.length) {
      grid.innerHTML = '<p class="empty">No songs match that search.</p>';
      return;
    }

    grid.innerHTML = items.map((song) => {
      const badge = sourceBadge(song.source);
      const key = song.key ? song.key.camelot : "—";
      const player = song.has_audio
        ? `<audio class="mini-player" controls preload="none" src="${esc(song.audio_url)}"></audio>`
        : "";
      return `
        <article class="song-card">
          <button class="song-card-body" data-id="${esc(song.song_id)}" type="button">
            <h3>${esc(song.title)}</h3>
            <p class="by">${esc(song.artist)}</p>
            <div class="chips">
              ${badge}
              ${song.genres.slice(0, 3).map((genre) => `<span class="chip">${esc(genre)}</span>`).join("")}
            </div>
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
      card.addEventListener("click", () => useSeed(card.dataset.id));
    });
  }

  function useSeed(songId) {
    state.seedId = songId;
    switchTab("discover");
    $("#seed-search").value = "";
    populateSeedSelect();
    const select = $("#seed-select");
    if ([...select.options].some((option) => option.value === songId)) {
      select.value = songId;
    }
    selectSeed(songId);
  }

  $("#seed-search").addEventListener("input", (event) => {
    populateSeedSelect(event.target.value);
    if (state.seedId) selectSeed(state.seedId);
  });

  $("#seed-select").addEventListener("change", (event) => {
    selectSeed(event.target.value);
  });
  $("#playlist-scope").addEventListener("change", () => {
    const hint = $("#playlist-scope-hint");
    if (hint) hint.hidden = $("#playlist-scope").value === "";
  });

  $("#recommend-btn").addEventListener("click", getRecommendations);
  const tbtn = $("#transition-btn");
  if (tbtn) tbtn.addEventListener("click", generateTransition);
  const djTrainBtn = $("#dj-train-btn");
  if (djTrainBtn) djTrainBtn.addEventListener("click", trainDjModel);
  for (const selector of ["#transition-from", "#transition-to"]) {
    const element = $(selector);
    if (element) element.addEventListener("change", refreshDjAnalysis);
  }
  const djResult = $("#transition-result");
  if (djResult) {
    djResult.addEventListener("submit", submitTransitionFeedback);
  }

  $("#library-search").addEventListener("input", renderLibrary);

  // ------------------------------------------------------------------
  // Upload
  // ------------------------------------------------------------------
  function splitList(value) {
    return String(value ?? "")
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function optionalNumber(data, name) {
    const raw = String(data.get(name) ?? "").trim();
    if (raw === "") return undefined;
    const value = Number(raw);
    return Number.isFinite(value) ? value : undefined;
  }

  $("#upload-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.target;
    const data = new FormData(form);

    const payload = {
      title: String(data.get("title") ?? "").trim(),
      singer: String(data.get("singer") ?? "").trim(),
      genres: splitList(data.get("genres")),
      collaborations: splitList(data.get("collaborations")),
      production_team: splitList(data.get("production_team")),
      instruments: splitList(data.get("instruments")),
    };

    const album = String(data.get("album") ?? "").trim();
    if (album) payload.album = album;
    const key = String(data.get("key") ?? "").trim();
    if (key) payload.key = key;
    const playlistId = String(data.get("playlist_id") ?? "");
    if (playlistId) payload.playlist_id = playlistId;

    ["bpm", "energy", "danceability", "valence", "acousticness", "instrumentalness", "duration_sec"]
      .forEach((name) => {
        const value = optionalNumber(data, name);
        if (value !== undefined) payload[name] = value;
      });

    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    button.textContent = "Uploading…";

    const fileField = data.get("audio");
    const file = fileField instanceof File && fileField.size > 0 ? fileField : null;

    try {
      let song = await api("/songs", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      let audioWarning = null;
      if (file) {
        button.textContent = "Uploading audio…";
        try {
          const query = new URLSearchParams({ filename: file.name });
          const formData = new FormData();
          formData.append("file", file);
          const response = await fetch(
            `/api/v1/songs/${encodeURIComponent(song.song_id)}/audio?${query}`,
            { method: "PUT", body: formData }
          );
          if (!response.ok) {
            const body = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(body.detail || `Upload failed (${response.status})`);
          }
          song = await api(`/songs/${encodeURIComponent(song.song_id)}`);
        } catch (error) {
          audioWarning = error.message;
        }
      }

      state.details[song.song_id] = song;
      form.reset();
      await refreshAll();
      renderUploadResult(song);
      if (audioWarning) {
        toast(`Song saved, but the audio file failed: ${audioWarning}`, true);
      } else {
        toast(`Added “${song.title}”${file ? " with audio" : ""}.`);
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      button.disabled = false;
      button.textContent = "Upload song";
    }
  });

  // ------------------------------------------------------------------
  // DJ Set bulk upload
  // ------------------------------------------------------------------
  $("#djset-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = [...($("#djset-files").files || [])];
    const givenName = String($("#djset-filename").value || "").trim() || null;
    const analyze = $("#djset-analyze").checked;
    const btn = $("#djset-upload-btn");
    const progress = $("#djset-progress");
    const bar = $("#djset-progress .progress-bar");
    const text = $("#djset-progress-text");
    const result = $("#djset-result");

    const toUpload = files.length > 0 ? files : [$("#djset-files").files[0]];
    if (!toUpload[0]) {
      toast("Pick one or more audio files (or a ZIP) first.", true);
      return;
    }

    result.innerHTML = "";
    progress.hidden = false;
    btn.disabled = true;
    btn.textContent = "Uploading…";

    try {
      const results = [];
      let uploaded = 0;

      for (let i = 0; i < toUpload.length; i++) {
        const file = toUpload[i];
        const name = files.length > 0 ? file.name : (givenName || file.name);
        bar.style.width = `${Math.round(((i) / toUpload.length) * 100)}%`;
        text.textContent = `Uploading ${esc(name)} (${i + 1}/${toUpload.length})...`;
        const res = await uploadDjSetTrack(file, name, analyze);
        results.push(res);
        if (res.status === "ok") uploaded++;
      }

      bar.style.width = "100%";
      text.textContent = `Done: ${uploaded} track(s) uploaded.`;

      const ok = results.filter((r) => r.status === "ok");
      const err = results.filter((r) => r.status === "error");
      let html = `<h3>DJ Set upload complete — ${uploaded} of ${results.length} track(s)</h3>`;
      if (ok.length) {
        html += `<ul>` + ok.map((r) => {
          const analysis = r.analysis ? ` | BPM ${fmt(r.analysis.bpm, 1)} key ${r.analysis.key_camelot}` : "";
          return `<li><strong>${esc(r.title)}</strong> (${esc(r.song_id)})${analysis}</li>`;
        }).join("") + `</ul>`;
      }
      if (err.length) {
        html += `<p class="error">Failed: ${err.map((r) => `${esc(r.filename)}: ${esc(r.error)}`).join("; ")}</p>`;
      }
      result.innerHTML = html;
      await refreshAll();
      toast(`DJ Set: ${uploaded} track(s) uploaded.`);
    } catch (error) {
      toast(error.message, true);
    } finally {
      progress.hidden = true;
      btn.disabled = false;
      btn.textContent = "Upload DJ Set";
    }
  });

  async function uploadDjSetTrack(file, name, analyze) {
    const query = new URLSearchParams({ filename: name });
    if (analyze) query.set("analyze", "true");
    return api(`/dj-set/upload?${query}`, {
      method: "POST",
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    });
  }

  function renderUploadResult(song) {
    const key = song.key ? song.key.camelot : "no key";
    const player = song.audio_url
      ? `<audio class="mini-player" controls preload="none" src="${esc(song.audio_url)}"></audio>`
      : '<p class="hint">No audio file attached — metadata only.</p>';
    $("#upload-result").innerHTML = `
      <div class="success">
        <p><strong>${esc(song.title)}</strong> added by ${esc(song.artist)}.</p>
        <p class="muted">${esc(song.genres.join(", "))} · ${fmt(song.bpm, 0)} BPM · ${esc(key)} · ${esc(song.label)}</p>
        ${player}
        <button class="ghost" type="button" data-seed="${esc(song.song_id)}">Get recommendations →</button>
      </div>`;
    $("#upload-result [data-seed]").addEventListener("click", () => useSeed(song.song_id));
  }

  // ------------------------------------------------------------------
  // Playlists
  // ------------------------------------------------------------------
  $("#playlist-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.target;
    const name = String(new FormData(form).get("name") ?? "").trim();
    try {
      const playlist = await api("/playlists", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      form.reset();
      await refreshAll();
      toast(`Playlist “${playlist.name}” created.`);
      switchTab("playlists");
    } catch (error) {
      toast(error.message, true);
    }
  });

  $("#add-song-btn").addEventListener("click", async () => {
    const playlistId = $("#add-playlist-select").value;
    const songId = $("#add-song-select").value;
    if (!playlistId) {
      toast("Create a playlist first.", true);
      return;
    }
    if (!songId) {
      toast("Pick a song to add.", true);
      return;
    }
    try {
      await api(`/playlists/${encodeURIComponent(playlistId)}/songs`, {
        method: "POST",
        body: JSON.stringify({ song_id: songId }),
      });
      await refreshAll();
      toast("Added to playlist.");
    } catch (error) {
      toast(error.message, true);
    }
  });

  function renderPlaylists() {
    const list = $("#playlist-list");
    if (!state.playlists.length) {
      list.innerHTML = '<p class="empty">No playlists yet. Create one above, then add songs — or upload a song directly into it.</p>';
      return;
    }

    list.innerHTML = state.playlists.map((playlist) => {
      const songs = playlist.songs.length
        ? `<ol>${playlist.songs.map((song) => `
            <li>
              <span><strong>${esc(song.title)}</strong> <span class="by">${esc(song.artist)}</span></span>
              ${song.has_audio ? `<audio class="mini-player inline" controls preload="none" src="${esc(song.audio_url)}"></audio>` : ""}
              <button class="ghost" type="button" data-seed="${esc(song.song_id)}">Recommend →</button>
            </li>`).join("")}</ol>`
        : '<p class="hint">Empty playlist.</p>';

      return `
        <article class="card playlist">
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

  // ------------------------------------------------------------------
  // Selects / refresh / init
  // ------------------------------------------------------------------
  function populateSongSelect() {
    const select = $("#add-song-select");
    select.innerHTML = state.songs
      .map((song) => `<option value="${esc(song.song_id)}">${esc(song.title)} — ${esc(song.artist)}</option>`)
      .join("");
  }

  function populatePlaylistSelect() {
    const options = state.playlists.length
      ? state.playlists
          .map((playlist) => `<option value="${esc(playlist.playlist_id)}">${esc(playlist.name)} (${playlist.songs.length})</option>`)
          .join("")
      : '<option value="">No playlists yet</option>';

    const uploadSelect = $("#upload-playlist");
    const current = uploadSelect.value;
    uploadSelect.innerHTML = '<option value="">— none —</option>' + options;
    if ([...uploadSelect.options].some((option) => option.value === current)) {
      uploadSelect.value = current;
    }

    $("#add-playlist-select").innerHTML = options;
  }

  function populatePlaylistScope() {
    const select = $("#playlist-scope");
    if (!select) return;
    const current = select.value;
    const options = state.playlists.length
      ? state.playlists
          .map(
            (playlist) =>
              `<option value="${esc(playlist.playlist_id)}">${esc(playlist.name)} (${playlist.songs.length})</option>`
          )
          .join("")
      : "";
    select.innerHTML = '<option value="">All songs</option>' + options;
    if ([...select.options].some((option) => option.value === current)) {
      select.value = current;
    }
    const hint = $("#playlist-scope-hint");
    if (hint) hint.hidden = select.value === "";
  }

  function populateTransitionSelects(defaultFrom = null) {
    const fromSel = $("#transition-from");
    const toSel = $("#transition-to");
    if (!fromSel || !toSel) return;
    const audioSongs = state.songs.filter((song) => song.has_audio);
    const allOptions = state.songs.map((song) => {
      const suffix = song.has_audio ? "" : " (no audio)";
      return `<option value="${esc(song.song_id)}">${esc(song.title)} ? ${esc(song.artist)}${suffix}</option>`;
    }).join("");
    fromSel.innerHTML = allOptions;
    toSel.innerHTML = allOptions;

    const fromId = defaultFrom || state.seedId || (audioSongs[0] && audioSongs[0].song_id) || (state.songs[0] && state.songs[0].song_id);
    if (fromId) fromSel.value = fromId;

    const rec = state.lastRecommendations.find((r) => r.song_id !== fromSel.value && r.has_audio)
      || state.lastRecommendations.find((r) => r.song_id !== fromSel.value)
      || audioSongs.find((s) => s.song_id !== fromSel.value)
      || state.songs.find((s) => s.song_id !== fromSel.value);
    if (rec) toSel.value = rec.song_id;
  }

  function analysisBadge(analysis, song) {
    if (analysis && analysis.available) {
      return '<span class="chip user">real audio analysis</span>';
    }
    if (analysis) {
      return '<span class="chip synth">partial audio analysis</span>';
    }
    return song && song.has_audio
      ? '<span class="chip synth">audio available, not yet analyzed</span>'
      : '<span class="chip synth">catalog / user metadata only</span>';
  }

  function analysisCard(labelText, analysis, song) {
    if (!analysis) {
      return `<div class="dj-analysis-side">
        <strong>${esc(labelText)}</strong>
        ${analysisBadge(null, song)}
        <p class="hint">No real audio measurement cached yet; click Analyze Audio to measure this song.</p>
      </div>`;
    }
    const warnings = (analysis.warnings || []).map((w) => `<p class="caveat">${esc(w)}</p>`).join("");
    return `<div class="dj-analysis-side">
      <strong>${esc(labelText)}</strong> ${analysisBadge(analysis, song)}
      <div class="chips">
        <span class="chip">BPM ${fmt(analysis.bpm, 1)}</span>
        <span class="chip">key ${esc(analysis.key_camelot || "n/a")}</span>
        <span class="chip">beat conf ${fmt(analysis.beat_confidence)}</span>
        <span class="chip">outro ${fmt(analysis.outro_rms_dbfs, 1)} dBFS</span>
        <span class="chip">loudness ${fmt(analysis.loudness_lufs, 1)} LUFS</span>
        <span class="chip">SR ${esc(analysis.sample_rate)} Hz / ${esc(analysis.channels)}ch</span>
      </div>
      ${warnings}
    </div>`;
  }

  async function refreshDjAnalysis() {
    const box = $("#dj-analysis");
    const badge = $("#dj-source-badge");
    const fromId = $("#transition-from") && $("#transition-from").value;
    const toId = $("#transition-to") && $("#transition-to").value;
    if (!box || !fromId || !toId) return;
    const byId = Object.fromEntries(state.songs.map((s) => [s.song_id, s]));
    box.textContent = "Measuring / loading real audio analysis…";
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
        ? Object.entries(compatibility.factors || {})
            .map(([k, v]) => `<span class="chip">${esc(k)} ${fmt(v)}</span>`)
            .join("")
        : "";
      box.innerHTML = `
        <div class="dj-analysis-grid">
          ${analysisCard(esc(byId[fromId]?.title || fromId), fromAnalysis, byId[fromId])}
          ${analysisCard(esc(byId[toId]?.title || toId), toAnalysis, byId[toId])}
        </div>
        ${compatibility ? `<div class="dj-compat"><strong>Measured outro→intro compatibility ${fmt(compatibility.score)}</strong>
          <div class="chips">${factors}</div>
          ${(compatibility.warnings || []).map((w) => `<p class="caveat">${esc(w)}</p>`).join("")}
        </div>` : '<p class="hint">Real compatibility requires measured audio on both tracks.</p>'}`;
      if (badge) {
        badge.textContent = compatibility ? "real audio analysis" : "metadata fallback";
        badge.className = compatibility ? "chip user" : "chip synth";
      }
    } catch (error) {
      box.innerHTML = `<p class="caveat">${esc(error.message)}</p>`;
    }
  }

  async function refreshModelStatus() {
    const box = $("#dj-model-status");
    if (!box) return;
    try {
      state.modelStatus = await api("/mix-model/status");
      const d = state.modelStatus.dataset;
      const metrics = state.modelStatus.metrics || {};
      const metricText = state.modelStatus.trained
        ? ` | version ${esc(state.modelStatus.active_version)}, validation MAE ${fmt(metrics.quality_mae)}`
        : "";
      box.textContent = `Mixing decision: ${state.modelStatus.fallback_active ? "rule-based fallback" : "trained ML model"}${metricText} | ${d.valid_examples}/${d.min_examples_required} valid feedback examples`;
    } catch (_) { /* status is informational */ }
  }

  async function trainDjModel() {
    const btn = $("#dj-train-btn");
    const status = $("#transition-status");
    if (!btn) return;
    btn.disabled = true;
    status.textContent = "Training and evaluating Scikit-learn models…";
    try {
      const result = await api("/mix-model/train", { method: "POST" });
      status.textContent = `Trained ${result.version} (quality MAE ${fmt(result.metrics.quality_mae)}).`;
      toast(status.textContent);
      await refreshModelStatus();
    } catch (error) {
      status.textContent = "Training not ready.";
      toast(error.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function ratingField(name, labelText) {
    return `<label class="field"><span>${esc(labelText)}</span>
      <select name="${name}">
        <option value="5">5 — excellent</option>
        <option value="4">4 — good</option>
        <option value="3" selected>3 — okay</option>
        <option value="2">2 — rough</option>
        <option value="1">1 — bad</option>
      </select></label>`;
  }

  function renderFeedbackForm(plan) {
    if (!plan.transition_id || !plan.rendered) {
      return '<p class="hint">Feedback is available after a playable transition is rendered.</p>';
    }
    return `<form class="dj-feedback" data-transition-id="${esc(plan.transition_id)}">
      <h3>Rate this transition</h3>
      <div class="field-row">
        ${ratingField("quality", "Overall quality")}
        ${ratingField("smoothness", "Smoothness")}
      </div>
      <div class="field-row">
        ${ratingField("beat_alignment", "Beat alignment")}
        ${ratingField("energy_progression", "Energy progression")}
      </div>
      <div class="field-row">
        <label class="check"><input type="checkbox" name="vocals_clash" /> Vocals clash</label>
        <label class="check"><input type="checkbox" name="would_use" checked /> I would use this transition</label>
      </div>
      <label class="field"><span>Notes (optional)</span>
        <input name="notes" type="text" maxlength="1000" placeholder="What worked or didn't?" /></label>
      <button class="ghost" type="submit">Save feedback for training</button>
      <span class="hint dj-feedback-status"></span>
    </form>`;
  }

  async function submitTransitionFeedback(event) {
    const form = event.target.closest("form.dj-feedback");
    if (!form) return;
    event.preventDefault();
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
    const statusEl = $(".dj-feedback-status", form);
    const id = form.dataset.transitionId;
    statusEl.textContent = "Saving feedback…";
    try {
      await api(`/transitions/${encodeURIComponent(id)}/feedback`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      statusEl.textContent = "Feedback saved as a training example.";
      toast("Feedback saved. Train the model once enough examples exist.");
      await refreshModelStatus();
    } catch (error) {
      statusEl.textContent = error.message;
      toast(error.message, true);
    }
  }

  async function generateTransition() {
    const fromId = $("#transition-from").value;
    const toId = $("#transition-to").value;
    const status = $("#transition-status");
    const out = $("#transition-result");
    const btn = $("#transition-btn");
    if (!fromId || !toId) {
      toast("Pick two songs first.", true);
      return;
    }
    if (fromId === toId) {
      toast("Pick two different songs.", true);
      return;
    }
    btn.disabled = true;
    btn.textContent = "Analyzing & rendering…";
    status.textContent = "Measuring audio features, planning transition, rendering WAV…";
    out.innerHTML = '<p class="muted">Working — this performs real audio analysis and rendering.</p>';
    try {
      const result = await api("/transitions", {
        method: "POST",
        body: JSON.stringify({ from_song_id: fromId, to_song_id: toId, render: true, analyze: true }),
      });
      state.lastTransition = result;
      renderTransitionResult(result);
      status.textContent = result.rendered ? "Transition audio ready." : "Plan ready (audio not rendered).";
      await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
    } catch (error) {
      out.innerHTML = `<p class="caveat">${esc(error.message)}</p>`;
      status.textContent = "Transition failed (no silent fallback).";
      toast(error.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Generate transition audio";
    }
  }

  function renderTransitionResult(plan) {
    const out = $("#transition-result");
    const reasons = (plan.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
    const warnings = (plan.warnings || []).map((w) => `<p class="caveat">${esc(w)}</p>`).join("");
    const renderNotes = (plan.render_notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
    const player = plan.audio_url
      ? `<audio class="mini-player transition-player" controls preload="none" src="${esc(plan.audio_url)}"></audio>`
      : `<p class="hint">No rendered audio file available.</p>`;
    const gain = plan.volume_automation && plan.volume_automation.to_gain_db !== undefined
      ? `${Number(plan.volume_automation.to_gain_db).toFixed(2)} dB`
      : "n/a";
    const decisionChip = plan.decision_source === "ml_model"
      ? `<span class="chip user">ML model ${esc(plan.model_version || "")}</span>`
      : '<span class="chip synth">rule-based fallback</span>';
    const analysisChip = plan.audio_analysis_available
      ? '<span class="chip user">measured outro/intro audio</span>'
      : '<span class="chip synth">catalog / user metadata</span>';
    out.innerHTML = `
      <div class="transition-meta">
        <div class="chips">
          ${decisionChip}
          ${analysisChip}
          <span class="chip">technique: ${esc(plan.technique)}</span>
          <span class="chip">overlap ${fmt(plan.overlap_sec, 2)}s</span>
          <span class="chip">start @ ${fmt(plan.transition_start_sec, 2)}s</span>
          <span class="chip">tempo factor ${fmt(plan.tempo_factor, 4)}x</span>
          <span class="chip">key ${plan.key_score == null ? "n/a" : fmt(plan.key_score)}</span>
          <span class="chip">vocals ${esc(plan.vocal_overlap_risk)} (estimate)</span>
          <span class="chip">bass clash ${esc(plan.bass_clash_risk)}</span>
          <span class="chip">next gain ${esc(gain)}</span>
          ${plan.predicted_quality != null ? `<span class="chip">predicted quality ${fmt(plan.predicted_quality, 2)}/5</span>` : ""}
          ${plan.model_confidence != null ? `<span class="chip">would-use prob ${fmt(plan.model_confidence)}</span>` : ""}
        </div>
        ${player}
        <details class="why" open>
          <summary>Transition plan</summary>
          <p class="summary-text"><strong>${esc(plan.from_title)}</strong> → <strong>${esc(plan.to_title)}</strong> (${fmt(plan.compatibility_score)} compatibility)</p>
          <ul class="why-list">${reasons}</ul>
          ${renderNotes ? `<ul class="why-list">${renderNotes}</ul>` : ""}
          ${warnings}
        </details>
        ${renderFeedbackForm(plan)}
      </div>`;
  }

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
    renderPlaylists();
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

      const preferred = songs.find((song) => song.song_id === "s003") || songs[0];
      if (preferred) {
        state.seedId = preferred.song_id;
        $("#seed-select").value = preferred.song_id;
        selectSeed(preferred.song_id);
        populateTransitionSelects(preferred.song_id);
      }
      await Promise.all([refreshDjAnalysis(), refreshModelStatus()]);
    } catch (error) {
      toast(`Could not load the library: ${error.message}`, true);
    }
  }

  init();
})();
