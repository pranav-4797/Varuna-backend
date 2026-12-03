import { LANGS, SPEECH, BUILTIN } from "./i18n.js";
import { Scene } from "./scene.js";

const CFG = window.VARUNA_CONFIG;
const API = CFG.API_BASE.replace(/\/$/, "");
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = { get: (k, d = null) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };

const S = { lang: store.get("v_lang", "en"), strings: BUILTIN.en, pos: null, tab: "home", trip: null, sosId: null, sosType: "other", photo: null, audio: null, verdict: store.get("v_verdict"), lastText: "" };
const DEMO_POS = { lat: 16.99, lon: 73.3 }; // Ratnagiri harbour, demo only

/* ---------------- i18n ---------------- */
const t = (k) => S.strings[k] ?? BUILTIN.en[k] ?? k;
async function setLang(l) {
  S.lang = l; store.set("v_lang", l);
  let strings = BUILTIN[l];
  if (!strings) {
    strings = store.get("v_i18n_" + l);
    if (!strings) {
      try { const r = await fetch(`${API}/public/i18n/${l}`); const j = await r.json(); if (j.ai_translated) { strings = j.strings; store.set("v_i18n_" + l, strings); } } catch {}
    }
  }
  S.strings = strings || BUILTIN.en;
  document.documentElement.lang = l;
  document.querySelectorAll("[data-i18n]").forEach((e) => (e.textContent = t(e.dataset.i18n)));
  document.querySelectorAll("[data-i18n-ph]").forEach((e) => (e.placeholder = t(e.dataset.i18nPh)));
  renderVerdict(); $("#langSel").value = l;
}

/* ---------------- auth ---------------- */
let fbAuth = null, devUser = store.get("v_dev_user");
async function token() {
  if (CFG.DEV_AUTH && devUser) return "dev:" + devUser;
  if (fbAuth?.currentUser) return fbAuth.currentUser.getIdToken();
  return null;
}
async function api(path, opts = {}) {
  const h = { ...(opts.headers || {}) }; const tk = await token(); if (tk) h.Authorization = "Bearer " + tk;
  if (opts.json) { h["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(API + path, { ...opts, headers: h });
  if (!r.ok) { const e = new Error(`${r.status}`); e.status = r.status; try { e.detail = (await r.json()).detail; } catch {} throw e; }
  return r.json();
}
async function initAuth() {
  const langs = $("#loginLangs"); langs.innerHTML = "";
  for (const [k, v] of Object.entries(LANGS)) { const b = document.createElement("button"); b.className = "chip" + (k === S.lang ? " on" : ""); b.textContent = v; b.onclick = async () => { await setLang(k); initAuthLangs(); }; langs.append(b); }
  if (CFG.DEV_AUTH) $("#devForm").hidden = false;
  if (CFG.FIREBASE?.apiKey) {
    const [{ initializeApp }, A] = await Promise.all([import("https://www.gstatic.com/firebasejs/10.14.1/firebase-app.js"), import("https://www.gstatic.com/firebasejs/10.14.1/firebase-auth.js")]);
    fbAuth = A.getAuth(initializeApp(CFG.FIREBASE));
    $("#googleBtn").onclick = () => A.signInWithPopup(fbAuth, new A.GoogleAuthProvider()).catch((e) => ($("#loginErr").textContent = e.message));
    await new Promise((res) => A.onAuthStateChanged(fbAuth, (u) => { if (u) start(); else showLogin(); res(); }));
  } else { $("#googleBtn").hidden = true; devUser ? start() : showLogin(); }
  $("#devForm").onsubmit = (e) => { e.preventDefault(); const n = $("#devName").value.trim().replace(/[^\w-]/g, "").slice(0, 32); if (!n) return; devUser = n; store.set("v_dev_user", n); start(); };
}
const initAuthLangs = () => document.querySelectorAll("#loginLangs .chip").forEach((c) => c.classList.toggle("on", c.textContent === LANGS[S.lang]));
function showLogin() { $("#login").hidden = false; $("#app").hidden = true; loginScene = loginScene || new Scene($("#sceneLogin")); loginScene.set({ verdict: "GO", wave: 0.6, gust: 14, limit: { caution: 1.5, unsafe: 2.5 } }); loginScene.start(); }

/* ---------------- location ---------------- */
function getPos(timeout = 8000) {
  return new Promise((res) => {
    if (!navigator.geolocation) return res(null);
    navigator.geolocation.getCurrentPosition((p) => res({ lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy }), () => res(null), { enableHighAccuracy: true, timeout, maximumAge: 15000 });
  });
}
function watchPos() {
  if (!navigator.geolocation) return;
  navigator.geolocation.watchPosition((p) => { S.pos = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy }; onPos(); }, () => {}, { enableHighAccuracy: true, maximumAge: 10000 });
}
let lastShare = 0;
function onPos() {
  $("#locInfo").textContent = `📍 ${S.pos.lat.toFixed(3)}, ${S.pos.lon.toFixed(3)}${S.pos.demo ? " (demo location)" : ""}`;
  boundaryGuard();
  if (S.trip?.share_position && Date.now() - lastShare > 120000) { lastShare = Date.now(); api("/fisher/position", { method: "POST", json: { lat: S.pos.lat, lon: S.pos.lon } }).catch(() => {}); }
  if (userMarker) userMarker.setLatLng([S.pos.lat, S.pos.lon]);
}

/* ---------------- verdict + ask ---------------- */
const KEY = { GO: "go", CAUTION: "caution", NO_GO: "no_go", UNKNOWN: "unknown" };
const FIELD = { // [i18n key, unit, decimals]
  primary_swell_height_m: ["swell", "m"], wind_speed_kmh: ["wind", "km/h"], surface_current_mps: ["current", "m/s"],
  tide_level_m: ["tide", "m"], sst_celsius: ["sea_temp", "°C"], visibility_km: ["visibility", "km"],
};
let scene = null, loginScene = null;

// Zone-banded limit bar: green | amber | red, with a pin at the live value. Limits come from the server
// (the same thresholds that decide the verdict), so the picture can never disagree with the label.
function limitBar(nameKey, value, unit, lim) {
  const max = lim.unsafe * 1.3, pct = (x) => Math.max(0, Math.min(100, (x / max) * 100));
  return `<div class="lim"><div class="lh"><b>${esc(t(nameKey))}</b><span>${value == null ? "–" : esc(value)} <small>${unit}</small></span></div>
    <div class="track"><i class="seg" style="left:0;width:${pct(lim.caution)}%;background:var(--go)"></i><i class="seg" style="left:${pct(lim.caution)}%;width:${pct(lim.unsafe) - pct(lim.caution)}%;background:var(--amb)"></i><i class="seg" style="left:${pct(lim.unsafe)}%;right:0;background:var(--red)"></i>${value == null ? "" : `<span class="pin" style="left:${pct(value)}%"></span>`}</div>
    <div class="ticks"><span style="left:${pct(lim.caution)}%">${lim.caution}</span><span style="left:${pct(lim.unsafe)}%">${lim.unsafe} ${esc(t("limit"))}</span></div></div>`;
}

function renderVerdict() {
  const v = S.verdict, k = v ? v.verdict : "UNKNOWN", d = v?.data || {}, lim = v?.limits;
  const wave = d.wave_height_m?.value ?? null, gust = d.wind_gust_kmh?.value ?? null;
  $("#verdict").dataset.v = k; $("#vLabel").textContent = v ? t(KEY[k]) : "…"; $("#vHead").textContent = v?.headline || "";
  document.querySelector('meta[name="theme-color"]').content = { GO: "#B9E6DE", CAUTION: "#F2D08F", NO_GO: "#9CA9B0", UNKNOWN: "#D2DBDF" }[k];
  scene?.set({ verdict: k, wave: wave == null ? null : +wave, gust: gust ?? 12, limit: lim?.wave_height_m || null });
  const src = [...new Set(Object.values(d).map((x) => x.source))].join(", ");
  $("#stamp").textContent = v ? `${t("updated")} ${new Date(v.generated_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}${src ? " · " + src : ""}${v.cached ? " · " + t("offline") : ""}` : "";
  $("#gauges").innerHTML = lim && (wave != null || gust != null) ? [
    wave != null || gust != null ? limitBar("waves", wave, "m", lim.wave_height_m) : "",
    gust != null ? limitBar("gusts", gust, "km/h", lim.wind_gust_kmh) : "",
  ].join("") : "";
  $("#readings").innerHTML = Object.entries(FIELD).filter(([f]) => d[f]).map(([f, [key, unit]]) => `<div><dt>${esc(t(key))}</dt><dd>${esc(d[f].value)} <small>${unit}</small></dd></div>`).join("");
  $("#reasonList").innerHTML = (v?.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  if (!navigator.onLine) { $("#banner").hidden = false; $("#banner").className = "banner"; $("#banner").textContent = t("offline"); }
}

async function loadFishZone() {
  if (!S.pos) return;
  try {
    const z = await api(`/fisher/pfz-nearest?lat=${S.pos.lat}&lon=${S.pos.lon}`);
    if (z.status !== "live" || z.distance_from_reference_km == null) { $("#fishRow").hidden = true; return; }
    $("#fishRow").hidden = false; $("#fishDist").textContent = `${t("fish_zone")}: ${Math.round(z.distance_from_reference_km)} km`;
    $("#fishSub").textContent = z.sst_at_zone_celsius != null ? `${z.sst_at_zone_celsius} °C · INCOIS` : "INCOIS";
    $("#needle").style.transform = `rotate(${z.bearing_deg || 0}deg)`;
  } catch { $("#fishRow").hidden = true; }
}

async function ask(query) {
  if (!S.pos) { $("#askStatus").textContent = "Waiting for GPS…"; return; }
  $("#askStatus").textContent = "…"; $("#narrCard").hidden = true;
  try {
    const res = await fetch(`${API}/fisher/ask/stream`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer " + (await token()) }, body: JSON.stringify({ query, lat: S.pos.lat, lon: S.pos.lon, language: S.lang }) });
    if (!res.ok) throw new Error(res.status);
    const rd = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await rd.read(); if (done) break; buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf("\n\n")) >= 0) { handleEvt(buf.slice(0, i)); buf = buf.slice(i + 2); }
    }
  } catch (e) {
    S.verdict = store.get("v_verdict"); if (S.verdict) S.verdict.cached = true; renderVerdict();
    $("#askStatus").textContent = navigator.onLine ? "Could not reach Varuna. Try again." : t("offline");
  }
}
function handleEvt(raw) {
  const ev = /event: (.*)/.exec(raw)?.[1]; const data = JSON.parse(/data: (.*)/s.exec(raw)?.[1] || "{}");
  if (ev === "verdict") { S.verdict = data; store.set("v_verdict", data); renderVerdict(); $("#askStatus").textContent = "…"; }
  if (ev === "tool") $("#askStatus").textContent = "Checking live data…";
  if (ev === "narrative") { S.lastText = data.text; $("#narr").textContent = data.text; $("#narrCard").hidden = false; $("#askStatus").textContent = data.generated_by === "gemini" ? "" : "AI explanation unavailable. Showing basic advice."; speak(data.text, data.language); }
}
function speak(text, lang) {
  if (!("speechSynthesis" in window) || !text) return;
  speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(text); u.lang = SPEECH[lang || S.lang] || "en-IN"; speechSynthesis.speak(u);
}

/* ---------------- recording ---------------- */
async function record(btn, onDone) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const mr = new MediaRecorder(stream); const chunks = [];
  mr.ondataavailable = (e) => chunks.push(e.data);
  mr.onstop = () => { stream.getTracks().forEach((x) => x.stop()); btn.classList.remove("rec"); $("#micTxt") && ($("#micTxt").textContent = t("speak")); onDone(new Blob(chunks, { type: mr.mimeType || "audio/webm" })); };
  mr.start(); btn.classList.add("rec"); return mr;
}
let rec = null;
$("#micBtn")?.addEventListener("click", async () => {
  if (rec) { rec.stop(); rec = null; return; }
  try {
    $("#askStatus").textContent = t("listening"); $("#micTxt").textContent = t("listening");
    rec = await record($("#micBtn"), async (blob) => {
      $("#askStatus").textContent = "…";
      try { const fd = new FormData(); fd.append("audio", blob, "speech.webm"); const { text } = await api("/fisher/transcribe", { method: "POST", body: fd }); $("#askInput").value = text; ask(text); }
      catch { $("#askStatus").textContent = "Could not understand audio. Please type."; }
    });
    setTimeout(() => { if (rec) { rec.stop(); rec = null; } }, 15000);
  } catch { $("#askStatus").textContent = "Microphone not allowed."; }
});
$("#kbBtn").addEventListener("click", () => { $("#askForm").hidden = !$("#askForm").hidden; if (!$("#askForm").hidden) $("#askInput").focus(); });
$("#askForm").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#askInput").value.trim(); if (q) ask(q); });
$("#speakBtn").addEventListener("click", () => speak(S.lastText));

/* ---------------- boundary guard (client-side, works offline) ---------------- */
let bounds = store.get("v_bounds"); const warned = {};
async function loadBounds() { try { bounds = await (await fetch(API + "/public/boundaries")).json(); store.set("v_bounds", bounds); } catch {} }
const R = 111.32;
function segKm(lat, lon, a, b) { const px = (lon - a[0]) * R * Math.cos(lat * Math.PI / 180), py = (lat - a[1]) * R, qx = (b[0] - a[0]) * R * Math.cos((a[1] + b[1]) / 2 * Math.PI / 180), qy = (b[1] - a[1]) * R, l2 = qx * qx + qy * qy; const tt = l2 ? Math.max(0, Math.min(1, (px * qx + py * qy) / l2)) : 0; return Math.hypot(px - tt * qx, py - tt * qy); }
function inRing(lat, lon, r) { let c = false; for (let i = 0, j = r.length - 1; i < r.length; j = i++) if ((r[i][1] > lat) !== (r[j][1] > lat) && lon < (r[j][0] - r[i][0]) * (lat - r[i][1]) / (r[j][1] - r[i][1] + 1e-12) + r[i][0]) c = !c; return c; }
function nearest(lat, lon) {
  let best = { km: 1e9, name: "", type: "" };
  for (const f of bounds?.features || []) {
    const g = f.geometry, n = f.properties.name, ty = f.properties.zone_type; let km = 1e9;
    if (g.type === "LineString") for (let i = 0; i < g.coordinates.length - 1; i++) km = Math.min(km, segKm(lat, lon, g.coordinates[i], g.coordinates[i + 1]));
    else if (g.type === "Polygon") { const r = g.coordinates[0]; km = inRing(lat, lon, r) ? 0 : Math.min(...r.map((p, i) => segKm(lat, lon, p, r[(i + 1) % r.length]))); }
    if (km < best.km) best = { km, name: n, type: ty };
  } return best;
}
function boundaryGuard() {
  if (!bounds || !S.pos) return; const n = nearest(S.pos.lat, S.pos.lon);
  const lvl = [2, 5, 10].find((x) => n.km <= x); if (n.type !== "IMBL" && n.km > 0) return;
  if (!lvl && n.km > 0) { $("#banner").hidden = navigator.onLine; return; }
  const key = n.name + (n.km === 0 ? 0 : lvl);
  $("#banner").hidden = false; $("#banner").className = "banner red"; $("#banner").textContent = `${t("boundary_near")} (${n.km === 0 ? "inside zone" : "~" + n.km.toFixed(1) + " km"})`;
  if (!warned[key]) { warned[key] = 1; navigator.vibrate?.([300, 120, 300]); beep(); }
}
function beep() { try { const a = new AudioContext(), o = a.createOscillator(); o.frequency.value = 880; o.connect(a.destination); o.start(); setTimeout(() => { o.stop(); a.close(); }, 350); } catch {} }

/* ---------------- map ---------------- */
let map = null, userMarker = null;
async function initMap() {
  if (map || !window.L) return; map = L.map("map").setView([S.pos?.lat ?? 16.99, S.pos?.lon ?? 73.3], 8);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "© OpenStreetMap", maxZoom: 14 }).addTo(map);
  if (S.pos) userMarker = L.circleMarker([S.pos.lat, S.pos.lon], { radius: 9, color: "#fff", weight: 3, fillColor: "#0ea5e9", fillOpacity: 1 }).addTo(map);
  if (bounds) L.geoJSON(bounds, { style: (f) => f.properties.zone_type === "IMBL" ? { color: "#ef4444", dashArray: "6 6", weight: 3 } : { color: "#f59e0b", weight: 2, fillOpacity: 0.12 } }).addTo(map);
  try {
    const p = await (await fetch(API + "/api/pfz/live")).json();
    const lines = p.pfz_lines; const layer = L.geoJSON(Array.isArray(lines) ? { type: "FeatureCollection", features: lines.map((g) => (g.type === "Feature" ? g : { type: "Feature", geometry: g.geometry || g, properties: {} })) } : lines, { style: { color: "#22d3ee", weight: 4 } }).addTo(map);
    $("#pfzStatus").textContent = `INCOIS PFZ forecast ${p.forecast_date || ""}${p.valid_upto ? " · valid to " + p.valid_upto : ""}`; if (layer.getBounds().isValid() && !S.pos) map.fitBounds(layer.getBounds());
  } catch { $("#pfzStatus").textContent = "PFZ lines unavailable right now."; }
}

/* ---------------- trip ---------------- */
let tick = null; let hours = 6;
function buildHourChips() { $("#hourChips").innerHTML = ""; [2, 4, 6, 8, 12, 24].forEach((h) => { const b = document.createElement("button"); b.type = "button"; b.className = "chip" + (h === hours ? " on" : ""); b.textContent = `${h} ${t("hours")}`; b.onclick = () => { hours = h; buildHourChips(); }; $("#hourChips").append(b); }); }
async function loadTrip() {
  try { S.trip = (await api("/fisher/trips/active")).trip; } catch {}
  $("#tripActive").hidden = !S.trip; $("#tripForm").hidden = !!S.trip; clearInterval(tick);
  if (S.trip) { $("#retBy").textContent = new Date(S.trip.expected_return * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); const f = () => { const s = Math.round(S.trip.expected_return - Date.now() / 1000), a = Math.abs(s), hh = String(Math.floor(a / 3600)).padStart(2, "0"), mm = String(Math.floor(a % 3600 / 60)).padStart(2, "0"), ss = String(a % 60).padStart(2, "0"); $("#countdown").textContent = (s < 0 ? "-" : "") + `${hh}:${mm}:${ss}`; $("#countdown").classList.toggle("late", s < 0); const tot = S.trip.expected_return - S.trip.started_at, frac = Math.max(0, Math.min(1, s / tot)); const arc = $("#ringArc"); arc.style.strokeDashoffset = 603 * (1 - frac); arc.style.stroke = s < 0 ? "#D6382B" : s < 900 ? "#E8A317" : "#12A150"; }; f(); tick = setInterval(f, 1000); }
}
$("#tripForm").addEventListener("submit", async (e) => {
  e.preventDefault(); if (!S.pos) return alert("Waiting for GPS");
  S.trip = await api("/fisher/trips", { method: "POST", json: { hours, vessel_name: $("#tVessel").value, crew: +$("#tCrew").value || 1, lat: S.pos.lat, lon: S.pos.lon, share_position: $("#tShare").checked } }); loadTrip();
});
$("#backBtn").addEventListener("click", async () => { await api(`/fisher/trips/${S.trip.id}/return`, { method: "POST" }); S.trip = null; loadTrip(); });
$("#extBtn").addEventListener("click", async () => { S.trip = await api(`/fisher/trips/${S.trip.id}/extend`, { method: "POST", json: { hours: 1 } }); loadTrip(); });

/* ---------------- bulletins ---------------- */
let seen = store.get("v_seen", 0);
async function loadBulletins() {
  try {
    const { bulletins } = await (await fetch(`${API}/public/bulletins?lang=${S.lang}`)).json();
    $("#bulletins").innerHTML = bulletins.length ? bulletins.map((b) => `<article class="card bul"><h3>${esc(b.title)}</h3><p>${esc(b.body)}</p><div class="fine">${esc(b.org)} ${b.region ? "· " + esc(b.region) : ""} · ${new Date(b.created_at * 1000).toLocaleString()}${b.ai_translated ? " · AI-translated" : ""}</div></article>`).join("") : `<p class="fine">No advisories.</p>`;
    const fresh = bulletins.filter((b) => b.created_at > seen).length; $("#alertBadge").hidden = !fresh || S.tab === "alerts"; $("#alertBadge").textContent = fresh;
    if (S.tab === "alerts" && bulletins[0]) { seen = bulletins[0].created_at; store.set("v_seen", seen); }
  } catch {}
}

/* ---------------- SOS ---------------- */
const SOS_TYPES = { other: "Other", sinking_or_capsize: "Sinking", engine_failure: "Engine", fire: "Fire", medical: "Medical", lost_or_adrift: "Lost / drifting", collision: "Collision" };
const sosBtn = $("#sosBtn"); let holdT = null;
const startHold = (e) => { e.preventDefault(); sosBtn.classList.add("holding"); holdT = setTimeout(fireSOS, 1200); };
const endHold = () => { clearTimeout(holdT); sosBtn.classList.remove("holding"); };
["pointerdown"].forEach((ev) => sosBtn.addEventListener(ev, startHold));
["pointerup", "pointerleave", "pointercancel"].forEach((ev) => sosBtn.addEventListener(ev, endHold));
sosBtn.addEventListener("keydown", (e) => { if (e.key === "Enter") fireSOS(); });

async function sendSOS(payload) {
  const fd = new FormData(); Object.entries(payload).forEach(([k, v]) => v != null && fd.append(k, v)); return api("/fisher/sos", { method: "POST", body: fd });
}
async function fireSOS() {
  navigator.vibrate?.(400); endHold(); openSheet();
  const pos = S.pos || (await getPos(5000)) || DEMO_POS;
  const payload = { lat: pos.lat, lon: pos.lon, sos_type: "other", language: S.lang, accuracy_m: pos.acc, vessel_name: S.trip?.vessel_name || "" };
  try { const r = await sendSOS(payload); S.sosId = r.id; $("#sosState").textContent = "✓ Received by Varuna. Add details below if you can."; }
  catch { store.set("v_pending_sos", payload); $("#sosState").textContent = "No signal. Your SOS is saved and will send automatically when you are connected."; retryPending(); }
}
let retryT = null;
function retryPending() { clearInterval(retryT); retryT = setInterval(async () => { const p = store.get("v_pending_sos"); if (!p) return clearInterval(retryT); try { const r = await sendSOS(p); S.sosId = r.id; localStorage.removeItem("v_pending_sos"); $("#sosState").textContent = "✓ Received by Varuna."; } catch {} }, 5000); }
function openSheet() {
  $("#sosSheet").hidden = false; S.photo = S.audio = null; $("#sosAttach").textContent = ""; $("#sosNote").value = "";
  $("#sosTypes").innerHTML = ""; Object.entries(SOS_TYPES).forEach(([k, v]) => { const b = document.createElement("button"); b.className = "chip" + (k === S.sosType ? " on" : ""); b.textContent = v; b.onclick = () => { S.sosType = k; [...$("#sosTypes").children].forEach((c) => c.classList.toggle("on", c === b)); }; $("#sosTypes").append(b); });
}
async function shrink(file) { const bmp = await createImageBitmap(file); const s = Math.min(1, 1280 / Math.max(bmp.width, bmp.height)); const c = document.createElement("canvas"); c.width = bmp.width * s; c.height = bmp.height * s; c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height); return new Promise((r) => c.toBlob(r, "image/jpeg", 0.7)); }
$("#sosPhoto").addEventListener("change", async (e) => { const f = e.target.files[0]; if (f) { S.photo = await shrink(f); $("#sosAttach").textContent = "📷 Photo attached"; } });
let sosRec = null;
$("#sosRec").addEventListener("click", async () => { if (sosRec) { sosRec.stop(); sosRec = null; return; } try { sosRec = await record($("#sosRec"), (b) => { S.audio = b; $("#sosAttach").textContent += " 🎙️ Voice note attached"; }); } catch { $("#sosAttach").textContent = "Microphone not allowed."; } });
$("#sosDetails").addEventListener("click", async () => {
  if (!S.sosId) return ($("#sosState").textContent = "Still sending…");
  const fd = new FormData(); fd.append("sos_type", S.sosType); fd.append("note", $("#sosNote").value); if ($("#sosPeople").value) fd.append("people_on_board", $("#sosPeople").value);
  if (S.photo) fd.append("photo", S.photo, "photo.jpg"); if (S.audio) fd.append("audio", S.audio, "note.webm");
  try { await api(`/fisher/sos/${S.sosId}/details`, { method: "POST", body: fd }); $("#sosState").textContent = "✓ Details sent to the Coast Guard."; } catch { $("#sosState").textContent = "Could not send details. Try again."; }
});
$("#sosSafe").addEventListener("click", async () => { if (S.sosId) await api(`/fisher/sos/${S.sosId}/cancel`, { method: "POST" }).catch(() => {}); localStorage.removeItem("v_pending_sos"); $("#sosSheet").hidden = true; });
$("#sosClose").addEventListener("click", () => ($("#sosSheet").hidden = true));

/* ---------------- nav + boot ---------------- */
document.querySelectorAll(".nav button").forEach((b) => b.addEventListener("click", () => {
  S.tab = b.dataset.tab; document.body.dataset.tab = S.tab; document.querySelectorAll(".nav button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tab").forEach((x) => (x.hidden = x.id !== "tab-" + S.tab));
  if (S.tab === "map") { initMap(); setTimeout(() => map?.invalidateSize(), 50); } if (S.tab === "trip") loadTrip(); if (S.tab === "alerts") loadBulletins();
}));
$("#langSel").innerHTML = Object.entries(LANGS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
$("#langSel").addEventListener("change", async (e) => { await setLang(e.target.value); loadBulletins(); if (S.pos) ask("Is it safe to go out to sea today?"); });
window.addEventListener("online", renderVerdict); window.addEventListener("offline", renderVerdict);

async function start() {
  $("#login").hidden = true; $("#app").hidden = false; document.body.dataset.tab = "home"; loginScene?.stop(); scene = scene || new Scene($("#scene")); scene.start(); await setLang(S.lang); buildHourChips(); renderVerdict();
  loadBounds(); loadBulletins(); setInterval(loadBulletins, 60000); if (store.get("v_pending_sos")) retryPending();
  S.pos = await getPos(); if (!S.pos) { S.pos = { ...DEMO_POS, demo: true }; $("#banner").hidden = false; $("#banner").className = "banner"; $("#banner").textContent = "GPS not available. Showing demo location (Ratnagiri)."; }
  onPos(); watchPos(); loadFishZone(); ask("Is it safe to go out to sea today?");
}
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
setLang(S.lang).then(initAuth);
