const $ = (id) => document.getElementById(id);
const TRUCK_COLORS = ["#16845b", "#4774b8", "#d58a35", "#8e5bb5", "#c0463a", "#2c8c99", "#7a8a82", "#b08a1e"];
let selectedFile = null;
let selectedImageUrl = null;
let previewObjectUrl = null;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[c]));
}
function showError(id, message) {
  $(id).innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
  $(id).classList.remove("hidden");
}
async function getJson(url, options) {
  const response = await fetch(url, options);
  let data = {};
  try { data = await response.json(); } catch (e) { /* not JSON */ }
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

/* ---------- navigation ---------- */
const TITLES = { dashboard: "Overview", plan: "Collection plan", bins: "Bin inspector", classification: "Waste classifier", assistant: "Assistant" };
function showSection(section) {
  document.querySelectorAll(".page-section").forEach((el) => el.classList.add("hidden"));
  $(section).classList.remove("hidden");
  document.querySelectorAll(".nav-link").forEach((el) => el.classList.toggle("active", el.dataset.section === section));
  $("pageTitle").textContent = TITLES[section];
  if (section === "assistant") checkChat();
}
document.querySelectorAll(".nav-link").forEach((btn) => btn.addEventListener("click", () => showSection(btn.dataset.section)));
document.querySelectorAll("[data-go]").forEach((btn) => btn.addEventListener("click", () => showSection(btn.dataset.go)));

/* ---------- server status ---------- */
async function checkServer() {
  try {
    const data = await getJson("/api/health");
    const ok = data.cnn_loaded && data.bin_models_loaded && data.dataset_loaded;
    $("serverStatus").textContent = ok ? "Online" : "Check models";
    $("binCount").textContent = data.bin_count || "—";
    $("photoCount").textContent = data.photos_linked || "0";
    const warning = $("healthWarning");
    if (data.error || !data.cnn_loaded) {
      warning.innerHTML = `<strong>Some parts are not available</strong><p>${escapeHtml(data.error || "The CNN is not loaded.")}</p>`;
      warning.classList.remove("hidden");
    } else {
      warning.classList.add("hidden");
    }
  } catch (e) {
    $("serverStatus").textContent = "Offline";
  }
}
checkServer();

/* ---------- bin list ---------- */
async function loadBins() {
  try {
    const data = await getJson("/api/bins");
    const options = data.bins.map((id) => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join("");
    $("binId").innerHTML = options;
    $("assignBin").innerHTML = `<option value="">Do not assign</option>${options}`;
  } catch (e) {
    $("binId").innerHTML = "<option>Models unavailable</option>";
  }
}
loadBins();

/* ---------- collection plan ---------- */
function renderMap(trucks) {
  const pts = trucks.flatMap((t) => t.stops);
  if (!pts.length) return "";
  const W = 640, H = 420, pad = 26;
  const lats = pts.map((p) => p.lat), lons = pts.map((p) => p.lon);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats), minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const cosLat = Math.cos(((minLat + maxLat) / 2) * Math.PI / 180);
  const wk = Math.max((maxLon - minLon) * cosLat, 1e-9), hk = Math.max(maxLat - minLat, 1e-9);
  const scale = Math.min((W - 2 * pad) / wk, (H - 2 * pad) / hk);
  const offX = (W - wk * scale) / 2, offY = (H - hk * scale) / 2;
  const sx = (lon) => (offX + (lon - minLon) * cosLat * scale).toFixed(1);
  const sy = (lat) => (H - offY - (lat - minLat) * scale).toFixed(1);
  const lines = trucks.map((t, i) => {
    const color = TRUCK_COLORS[i % TRUCK_COLORS.length];
    const path = t.stops.map((s) => `${sx(s.lon)},${sy(s.lat)}`).join(" ");
    const dots = t.stops.map((s) => {
      const label = `${s.bin_id}: ${s.fill_now}% now, ${s.predicted_fill}% forecast${s.waste_type ? ", " + s.waste_type : ""}`;
      return `<circle cx="${sx(s.lon)}" cy="${sy(s.lat)}" r="${s.early ? 4.6 : 3.4}" fill="${color}" ${s.early ? 'stroke="#111" stroke-width="1.6"' : ""}><title>${escapeHtml(label)}</title></circle>`;
    }).join("");
    return `<polyline points="${path}" fill="none" stroke="${color}" stroke-width="1.8" stroke-opacity=".75"/>${dots}`;
  }).join("");
  const legend = trucks.map((t, i) => `<span><i style="background:${TRUCK_COLORS[i % TRUCK_COLORS.length]}"></i>Truck ${t.truck}</span>`).join("");
  return `<div class="map-card"><h3>Truck routes</h3>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Routes of the trucks over the simulated bin positions">${lines}</svg>
    <div class="map-legend">${legend}<span><i class="ring"></i>Collected early (Agent 2 forecast)</span></div>
    <p class="result-footnote">Positions are simulated; hover a dot for details.</p></div>`;
}

function truckCard(t, index) {
  const color = TRUCK_COLORS[index % TRUCK_COLORS.length];
  const chips = Object.entries(t.waste_load).sort((a, b) => b[1] - a[1]).map(([name, n]) => `<span class="chip">${escapeHtml(name)} <b>${n}</b></span>`).join("");
  const rows = t.stops.map((s) => {
    const waste = s.waste_type
      ? `${escapeHtml(s.waste_type)} <small>${(s.confidence * 100).toFixed(0)}%</small>${s.needs_review ? ' <span class="flag" title="Low confidence: check by hand">⚠ check</span>' : ""}`
      : "—";
    return `<tr><td>${s.order}</td><td><strong>${escapeHtml(s.bin_id)}</strong></td>
      <td>${s.fill_now.toFixed(1)}% → ${s.predicted_fill.toFixed(1)}%${s.early ? ' <span class="tag-early">early</span>' : ""}</td>
      <td>${waste}</td><td>${escapeHtml(s.dataset_category || "—")}</td><td>${s.hazard_detected ? "⚠" : ""}</td></tr>`;
  }).join("");
  return `<details class="truck-card" ${index === 0 ? "open" : ""}>
    <summary><span class="swatch" style="background:${color}"></span><strong>Truck ${t.truck}</strong>
      <span>${t.bin_count} bins · ${t.optimized_km.toFixed(2)} km</span><small>nearest-neighbor ${t.nearest_km.toFixed(2)} km</small></summary>
    <div class="load-chips"><span class="chip-label">Load</span>${chips}${t.review_count ? `<span class="chip warn">${t.review_count} to check</span>` : ""}</div>
    <div class="table-wrap"><table class="stops"><thead><tr><th>#</th><th>Bin</th><th>Fill now → forecast</th><th>Waste (CNN)</th><th>Dataset category</th><th>Hazard</th></tr></thead><tbody>${rows}</tbody></table></div>
  </details>`;
}

function renderPlan(d) {
  const classified = d.trucks.reduce((n, t) => n + t.stops.filter((s) => s.waste_type).length, 0);
  // sorted by count: the server sends the keys in alphabetical order
  const top = Object.entries(d.waste_mix).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${escapeHtml(k)} ${v}`).join(" · ") || "—";
  const warning = d.waste_error ? `<div class="notice warning"><strong>Agent 3 is not part of this plan</strong><p>${escapeHtml(d.waste_error)}</p></div>` : "";
  const empty = d.selected_count === 0 ? "<p>No bins are forecast to be full at this horizon, so no collection is needed.</p>" : "";
  return `${warning}
    <div class="pipeline-strip">
      <div><small>AGENT 2</small><strong>${d.bins_total}</strong><span>bins forecast at +${d.horizon_minutes} min</span></div>
      <i>→</i>
      <div><small>AGENT 1 · TREE</small><strong>${d.selected_count}</strong><span>bins selected</span></div>
      <i>→</i>
      <div><small>AGENT 3</small><strong>${classified}</strong><span>photos read</span></div>
      <i>→</i>
      <div><small>AGENT 1 · ROUTING</small><strong>${d.trucks.length}</strong><span>truck routes</span></div>
    </div>
    <div class="stats-grid four">
      <article class="stat-card"><span>BINS TO COLLECT</span><strong>${d.selected_count} <em>of ${d.bins_total}</em></strong><small>${d.forecast_extra} collected early because of the Agent 2 forecast</small></article>
      <article class="stat-card"><span>TOTAL DISTANCE</span><strong>${d.optimized_total_km.toFixed(2)} km</strong><small>nearest-neighbor ${d.nearest_total_km.toFixed(2)} km · saved ${d.saved_percent}%</small></article>
      <article class="stat-card"><span>WASTE MIX (CNN)</span><strong class="small-strong">${top}</strong><small>${classified} of ${d.selected_count} bins classified</small></article>
      <article class="stat-card"><span>CHECK BY HAND</span><strong>${d.review_count}</strong><small>CNN confidence below 60%</small></article>
    </div>
    ${empty}${renderMap(d.trucks)}
    <div class="section-heading"><div><p class="eyebrow">ROUTES AND LOADS</p><h3>Trucks</h3></div></div>
    ${d.trucks.map(truckCard).join("")}
    <p class="result-footnote">${escapeHtml(d.routing_note)}</p>
    <p class="result-footnote">${escapeHtml(d.waste_note)}</p>`;
}

$("planBtn").addEventListener("click", async () => {
  const btn = $("planBtn"), note = $("planProgress");
  btn.disabled = true;
  btn.textContent = "Building plan...";
  note.textContent = "Agent 2 forecasts, Agent 1 selects bins, Agent 3 reads the photos (the first run can take a minute), then Agent 1 plans the routes.";
  note.classList.remove("hidden");
  $("planResult").classList.add("hidden");
  try {
    const horizon = encodeURIComponent($("planHorizon").value);
    const data = await getJson(`/api/plan?horizon=${horizon}&trucks=${encodeURIComponent($("planTrucks").value)}`);
    $("planResult").innerHTML = renderPlan(data);
    $("planResult").classList.remove("hidden");
    checkServer();
  } catch (err) {
    showError("planResult", err.message);
  } finally {
    note.classList.add("hidden");
    btn.disabled = false;
    btn.innerHTML = "Build collection plan <span>→</span>";
  }
});

/* ---------- bin inspector ---------- */
function binCard(d) {
  const waste = d.waste_type
    ? `<strong>${escapeHtml(d.waste_type)}</strong> <small>${(d.confidence * 100).toFixed(0)}% confidence · ${escapeHtml(d.waste_source)}</small>${d.needs_review ? ' <span class="flag">⚠ check by hand</span>' : ""}`
    : "<strong>Not classified</strong> <small>the CNN is unavailable or the bin has no photo</small>";
  const photo = d.photo_url ? `<img class="bin-photo" src="${d.photo_url}?t=${Date.now()}" alt="Photo of ${escapeHtml(d.bin_id)}">` : '<div class="bin-photo none">No photo</div>';
  const route = d.route ? `Truck ${d.route.truck}, stop ${d.route.stop} of ${d.route.of}` : "Not in the plan at this horizon";
  const own = d.waste_source === "uploaded photo";
  return `<h3>${escapeHtml(d.bin_id)} · all three agents</h3>
    <p class="result-context">Latest dataset reading: ${escapeHtml(d.timestamp)} · Forecast: +${d.horizon_minutes} min</p>
    <div class="bin-top">${photo}<div class="bin-side">
      <div class="agent-block"><small>AGENT 3 · WASTE TYPE</small><div>${waste}</div>
        <div class="preview-actions"><button class="inline-button" id="useOwnPhoto" type="button">Use my own photo</button>${own ? '<button class="inline-button" id="useDatasetPhoto" type="button">Back to dataset photo</button>' : ""}</div>
        <small>Dataset category: ${escapeHtml(d.dataset_category || "—")}</small></div>
      <div class="agent-block"><small>AGENT 1 · DECISION</small><div><strong>${escapeHtml(d.controller_label)}</strong> <small>${escapeHtml(d.reason)}</small></div>
        <small>Route: ${escapeHtml(route)}</small></div></div></div>
    <div class="result-grid">
      <div class="result-metric"><small>CURRENT FILL</small><strong>${d.fill_now.toFixed(1)}%</strong></div>
      <div class="result-metric"><small>AGENT 2 · FORECAST FILL</small><strong>${d.predicted_fill.toFixed(1)}%</strong></div>
      <div class="result-metric"><small>FILL RATE</small><strong>${d.slope_per_min.toFixed(2)}%/min</strong></div>
      <div class="result-metric"><small>WEIGHT</small><strong>${d.weight.toFixed(1)} kg</strong></div>
      <div class="result-metric"><small>TREE ON CURRENT STATE</small><strong>${escapeHtml(d.agent1_label)}</strong><small>Class ${d.agent1_decision}</small></div>
      <div class="result-metric"><small>TREE WITH FORECAST</small><strong>${escapeHtml(d.controller_label)}</strong><small>Class ${d.controller_decision}</small></div>
    </div>
    <p class="result-context">Hazard: ${d.hazard_detected ? "Detected" : "Not detected"} · Source collection flag: ${d.collection_required ? "Required" : "Not required"} · ${d.minutes_to_full === null ? "Time to full: not estimated (the bin is not filling)" : `Estimated time to full: ${d.minutes_to_full} min`}</p>`;
}

async function inspectBin() {
  const btn = $("predictBtn");
  btn.disabled = true;
  btn.textContent = "Reading...";
  try {
    const d = await getJson(`/api/bin/${encodeURIComponent($("binId").value)}?horizon=${encodeURIComponent($("horizon").value)}`);
    $("binResult").innerHTML = binCard(d);
    $("binResult").classList.remove("hidden");
    $("useOwnPhoto").addEventListener("click", pickOwnPhoto);
    const back = $("useDatasetPhoto");
    if (back) back.addEventListener("click", async () => {
      try { await getJson(`/api/bin/${encodeURIComponent(d.bin_id)}/photo`, { method: "DELETE" }); inspectBin(); }
      catch (err) { showError("binResult", err.message); }
    });
  } catch (err) {
    showError("binResult", err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "Inspect bin <span>→</span>";
  }
}
$("predictBtn").addEventListener("click", inspectBin);

function pickOwnPhoto() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "image/*";
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return;
    if (file.size > 8 * 1024 * 1024) return showError("binResult", "Image is larger than 8 MB.");
    const form = new FormData();
    form.append("image", file);
    form.append("bin_id", $("binId").value);
    try {
      await getJson("/api/classify", { method: "POST", body: form });
      inspectBin();
    } catch (err) {
      showError("binResult", err.message);
    }
  });
  input.click();
}

/* ---------- waste classifier ---------- */
const dropZone = $("dropZone");
$("browseBtn").addEventListener("click", () => $("imageInput").click());
$("changeImage").addEventListener("click", () => $("imageInput").click());
dropZone.addEventListener("click", (e) => { if (e.target.id !== "browseBtn") $("imageInput").click(); });
["dragenter", "dragover"].forEach((ev) => dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) => dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("dragging"); }));
dropZone.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) setImage(e.dataTransfer.files[0]); });
$("imageInput").addEventListener("change", (e) => { if (e.target.files[0]) setImage(e.target.files[0]); });
$("loadUrlBtn").addEventListener("click", loadImageUrl);
$("imageUrl").addEventListener("keydown", (e) => { if (e.key === "Enter") loadImageUrl(); });
$("clearImage").addEventListener("click", clearSelectedImage);

function showPreview(source, name) {
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = source.startsWith("blob:") ? source : null;
  $("previewImage").src = source;
  $("fileName").textContent = name;
  $("previewWrap").classList.remove("hidden");
  dropZone.classList.add("hidden");
  $("classifyBtn").disabled = false;
  $("classifyResult").classList.add("hidden");
}
function setImage(file) {
  if (!file.type.startsWith("image/")) return showError("classifyResult", "Please select an image file.");
  if (file.size > 8 * 1024 * 1024) return showError("classifyResult", "Image is larger than 8 MB.");
  selectedFile = file;
  selectedImageUrl = null;
  $("imageUrl").value = "";
  showPreview(URL.createObjectURL(file), file.name);
}
function loadImageUrl() {
  const url = $("imageUrl").value.trim();
  if (!url) return showError("classifyResult", "Please paste an image URL.");
  let parsed;
  try { parsed = new URL(url); } catch (e) { return showError("classifyResult", "Please enter a valid URL."); }
  if (!["http:", "https:"].includes(parsed.protocol)) return showError("classifyResult", "Only http:// and https:// image URLs are accepted.");
  selectedFile = null;
  selectedImageUrl = url;
  showPreview(url, url);
}
function clearSelectedImage() {
  selectedFile = null;
  selectedImageUrl = null;
  $("imageInput").value = "";
  $("imageUrl").value = "";
  $("previewImage").removeAttribute("src");
  $("previewWrap").classList.add("hidden");
  dropZone.classList.remove("hidden");
  $("classifyBtn").disabled = true;
  $("classifyResult").classList.add("hidden");
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = null;
}
$("classifyBtn").addEventListener("click", async () => {
  if (!selectedFile && !selectedImageUrl) return;
  const btn = $("classifyBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  const form = new FormData();
  if (selectedFile) form.append("image", selectedFile); else form.append("image_url", selectedImageUrl);
  if ($("assignBin").value) form.append("bin_id", $("assignBin").value);
  try {
    const data = await getJson("/api/classify", { method: "POST", body: form });
    const assigned = data.assigned_to ? `<p class="result-footnote">Assigned to <strong>${escapeHtml(data.assigned_to)}</strong>: the collection plan now uses this photo for that bin.</p>` : "";
    $("classifyResult").innerHTML = `<h3>Classification result</h3>
      <div class="result-main"><div><small>DETECTED WASTE TYPE</small><br><strong>${escapeHtml(data.class_name)}</strong></div><div class="confidence">${(data.confidence * 100).toFixed(2)}% confidence</div></div>
      <h3 style="margin-top:22px">Class probabilities</h3>
      ${data.probabilities.map((p) => `<div class="prob-row"><span>${escapeHtml(p.class_name)}</span><div class="bar"><i style="width:${p.probability * 100}%"></i></div><b>${(p.probability * 100).toFixed(1)}%</b></div>`).join("")}${assigned}`;
    $("classifyResult").classList.remove("hidden");
  } catch (err) {
    showError("classifyResult", err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "Analyze image <span>→</span>";
  }
});

/* ---------- assistant (local Llama through Ollama) ---------- */
const SUGGESTIONS = ["Summarize the current plan", "Why was BIN_009 collected?", "What does the prediction horizon mean?",
  "Which trucks carry hazard bins?", "How do the three agents work together?", "What are the limits of this project?"];
let chatHistory = [];
let chatBusy = false;
let chatOnline = false;

function chatSettings() {
  return { horizon: Number($("planHorizon").value || 8), trucks: Number($("planTrucks").value || 4) };
}
function updateChatContext() {
  const s = chatSettings();
  $("chatContext").textContent = `Answers use: horizon ${s.horizon} min · ${s.trucks} trucks (set on the Collection plan page).`;
}
function setChatEnabled(on) {
  $("chatInput").disabled = !on;
  $("chatSend").disabled = !on || chatBusy;
}
async function checkChat() {
  updateChatContext();
  $("chatStatus").textContent = "Checking Ollama...";
  try {
    const st = await getJson("/api/chat/status");
    chatOnline = st.online && st.models.length > 0;
    $("chatDot").classList.toggle("off", !chatOnline);
    $("chatSetup").classList.toggle("hidden", chatOnline);
    $("chatModelWrap").classList.toggle("hidden", !chatOnline);
    if (chatOnline) {
      const current = $("chatModel").value;
      $("chatModel").innerHTML = st.models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
      $("chatModel").value = st.models.includes(current) ? current : st.default;
      $("chatStatus").textContent = `Ollama online · ${st.models.length} model${st.models.length > 1 ? "s" : ""}`;
    } else {
      $("chatStatus").textContent = st.error || "Ollama is not available.";
    }
  } catch (e) {
    chatOnline = false;
    $("chatDot").classList.add("off");
    $("chatSetup").classList.remove("hidden");
    $("chatStatus").textContent = "Could not reach the application server.";
  }
  setChatEnabled(chatOnline);
}
function addBubble(role, text) {
  const b = document.createElement("div");
  b.className = `bubble ${role}`;
  b.textContent = text;
  $("chatLog").appendChild(b);
  $("chatLog").scrollTop = $("chatLog").scrollHeight;
  return b;
}
async function sendChat(text) {
  text = (text || $("chatInput").value).trim();
  if (!text || chatBusy || !chatOnline) return;
  chatBusy = true;
  setChatEnabled(true);
  $("chatInput").value = "";
  $("chatSuggestions").classList.add("hidden");
  addBubble("user", text);
  const bubble = addBubble("assistant", "");
  bubble.classList.add("typing");
  let answer = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history: chatHistory, model: $("chatModel").value, ...chatSettings() }),
    });
    if (!res.ok) {
      let err = {};
      try { err = await res.json(); } catch (e) { /* not JSON */ }
      throw new Error(err.error || `Request failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const msg = JSON.parse(line);
        if (msg.error) throw new Error(msg.error);
        if (msg.delta) {
          answer += msg.delta;
          bubble.textContent = answer;
          bubble.classList.remove("typing");
          $("chatLog").scrollTop = $("chatLog").scrollHeight;
        }
      }
    }
    if (!answer) bubble.textContent = "(The model returned an empty answer. Try asking again.)";
    chatHistory.push({ role: "user", content: text }, { role: "assistant", content: answer });
    chatHistory = chatHistory.slice(-6);
  } catch (err) {
    bubble.classList.remove("typing");
    bubble.classList.add("error-bubble");
    bubble.textContent = answer ? `${answer}\n\n[${err.message}]` : err.message;
    if (/not running|No Llama/i.test(err.message)) checkChat();
  } finally {
    bubble.classList.remove("typing");
    chatBusy = false;
    setChatEnabled(chatOnline);
    $("chatInput").focus();
  }
}
$("chatSuggestions").innerHTML = SUGGESTIONS.map((q) => `<button type="button" class="chip-button">${escapeHtml(q)}</button>`).join("");
$("chatSuggestions").addEventListener("click", (e) => { if (e.target.matches(".chip-button")) sendChat(e.target.textContent); });
$("chatSend").addEventListener("click", () => sendChat());
$("chatInput").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } });
$("chatRecheck").addEventListener("click", checkChat);
$("chatClear").addEventListener("click", () => {
  chatHistory = [];
  $("chatLog").innerHTML = '<div class="chat-hint">Try one of these:</div>';
  $("chatSuggestions").classList.remove("hidden");
});
