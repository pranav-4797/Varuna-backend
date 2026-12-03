const CFG = window.VARUNA_CONFIG, API = CFG.API_BASE.replace(/\/$/, "");
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let fbAuth = null, devUser = localStorage.getItem("c_dev") || "", map, layers = {}, selected = null, me = null;

async function token() { if (CFG.DEV_AUTH && devUser) return "dev:" + devUser; return fbAuth?.currentUser ? fbAuth.currentUser.getIdToken() : null; }
async function api(path, o = {}) {
  const h = { ...(o.headers || {}) }; const tk = await token(); if (tk) h.Authorization = "Bearer " + tk;
  if (o.json) { h["Content-Type"] = "application/json"; o.body = JSON.stringify(o.json); }
  const r = await fetch(API + path, { ...o, headers: h });
  if (!r.ok) { const e = new Error(r.status); e.status = r.status; try { e.detail = (await r.json()).detail; } catch {} throw e; }
  return r.json();
}

/* ---------- gate ---------- */
async function boot() {
  if (CFG.DEV_AUTH) $("#devForm").hidden = false;
  $("#devForm").onsubmit = (e) => { e.preventDefault(); devUser = $("#devName").value.trim().replace(/[^\w-]/g, ""); if (devUser) { localStorage.setItem("c_dev", devUser); check(); } };
  if (CFG.FIREBASE?.apiKey) {
    const [{ initializeApp }, A] = await Promise.all([import("https://www.gstatic.com/firebasejs/10.14.1/firebase-app.js"), import("https://www.gstatic.com/firebasejs/10.14.1/firebase-auth.js")]);
    fbAuth = A.getAuth(initializeApp(CFG.FIREBASE));
    $("#googleBtn").onclick = () => A.signInWithPopup(fbAuth, new A.GoogleAuthProvider()).catch((e) => ($("#gateErr").textContent = e.message));
    A.onAuthStateChanged(fbAuth, (u) => u && check());
  } else { $("#googleBtn").hidden = true; if (devUser) check(); }
}
async function check() {
  try { me = await api("/auth/me"); } catch (e) { $("#gateErr").textContent = "Cannot reach server."; return; }
  if (me.role === "authority" || me.role === "admin") return enter();
  $("#inviteForm").hidden = false; $("#gateMsg").textContent = `Signed in as ${me.email || me.uid}. This account is not authorised for Command.`;
}
$("#inviteForm").onsubmit = async (e) => { e.preventDefault(); try { await api("/auth/redeem-invite", { method: "POST", json: { code: $("#inviteCode").value } }); check(); } catch { $("#gateErr").textContent = "Invalid invite code."; } };

/* ---------- map ---------- */
function initMap() {
  map = L.map("map").setView([16.5, 73.2], 7);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "© OpenStreetMap", maxZoom: 14 }).addTo(map);
  ["sos", "od", "vs", "br", "sim"].forEach((k) => (layers[k] = L.layerGroup().addTo(map)));
  fetch(API + "/public/boundaries").then((r) => r.json()).then((g) => L.geoJSON(g, { style: (f) => f.properties.zone_type === "IMBL" ? { color: "#ef4444", dashArray: "6 6", weight: 2 } : { color: "#f59e0b", weight: 1, fillOpacity: 0.1 } }).bindTooltip((l) => l.feature.properties.name).addTo(map));
}
const dotIcon = (c, r = 9) => L.divIcon({ className: "", html: `<div style="width:${r * 2}px;height:${r * 2}px;border-radius:50%;background:${c};border:2px solid #fff;box-shadow:0 0 0 4px ${c}55"></div>`, iconSize: [r * 2, r * 2] });

/* ---------- render ---------- */
const age = (ts) => { const m = Math.round((Date.now() / 1000 - ts) / 60); return m < 60 ? `${m} min ago` : `${Math.floor(m / 60)} h ${m % 60} min ago`; };
const TYPE = { medical: "Medical", sinking_or_capsize: "Sinking / capsize", engine_failure: "Engine failure", fire: "Fire", collision: "Collision", lost_or_adrift: "Lost / adrift", weather_distress: "Weather distress", detention_or_boundary: "Detention / boundary", other: "Other", unclear: "Unclear" };
const photoCache = {};
async function photoUrl(id) { if (photoCache[id]) return photoCache[id]; const r = await fetch(`${API}/command/sos/${id}/photo`, { headers: { Authorization: "Bearer " + (await token()) } }); if (!r.ok) return ""; return (photoCache[id] = URL.createObjectURL(await r.blob())); }

function sosCard(s) {
  const tri = s.triage || {}, tr = tri.status === "triaged";
  const typ = TYPE[tr ? tri.incident_type : s.sos_type] || s.sos_type;
  return `<div class="card ${esc(s.severity)} ${selected === s.id ? "sel" : ""}" data-id="${s.id}">
    <div class="row sp"><span><span class="tag sev-${esc(s.severity)}">${esc(s.severity).toUpperCase()}</span> <b>${esc(typ)}</b></span><span class="mute">${age(s.created_at)}</span></div>
    <div class="sum">${esc(tr ? tri.summary_english : s.note || "No details yet: position only")}</div>
    ${s.has_photo ? `<img data-photo="${s.id}" alt="SOS photo">` : ""}
    <div class="mute">${esc(s.vessel_name || "Vessel not named")} · ${esc(s.reporter)} · ${s.people_on_board ?? "?"} on board · ${s.lat.toFixed(3)}, ${s.lon.toFixed(3)}${s.accuracy_m ? " (±" + Math.round(s.accuracy_m) + " m)" : ""}</div>
    ${tr ? `<div class="mute"><span class="tag ai">AI triage · advisory</span> confidence ${esc(tri.confidence)}${tri.visible_hazard && tri.visible_hazard !== "not stated" ? " · hazard: " + esc(tri.visible_hazard) : ""}${tri.transcript_english ? `<br>Voice note (${esc(tri.language_detected || "?")}): “${esc(tri.transcript_english)}”` : ""}</div>` : `<div class="mute"><span class="tag">${tri.status === "pending" ? "AI triage running…" : "Not triaged: treat as unverified"}</span></div>`}
    <div class="row"><span class="tag">${esc(s.status)}${s.assignee ? " → " + esc(s.assignee) : ""}</span></div>
    <div class="acts"><input placeholder="Assign to (unit / name)" data-as="${s.id}"><button class="btn sm" data-a="acknowledge" data-id="${s.id}">Acknowledge</button><button class="btn sm" data-a="assign" data-id="${s.id}">Assign</button><button class="btn sm" data-a="resolve" data-id="${s.id}">Resolve</button></div>
  </div>`;
}

async function refresh() {
  try {
    const [ov, sos, od, vs, au] = await Promise.all([api("/command/overview"), api("/command/sos"), api("/command/trips/overdue"), api("/command/vessels"), api("/command/audit?limit=8")]);
    $("#kSos b").textContent = ov.open_sos; $("#kSos").classList.toggle("hot", ov.open_sos > 0);
    $("#kOd b").textContent = ov.overdue; $("#kOd").classList.toggle("warn2", ov.overdue > 0);
    $("#kBr b").textContent = ov.breaches; $("#kVs b").textContent = ov.vessels_sharing;
    $("#aiState").textContent = ov.ai_available ? "Gemini online" : "Gemini offline: no AI triage"; $("#aiState").className = "pill " + (ov.ai_available ? "ok" : "");
    const sel = document.activeElement?.dataset?.as; const typed = sel ? document.activeElement.value : null;
    $("#sosList").innerHTML = sos.sos.length ? sos.sos.map(sosCard).join("") : `<p class="mute">No active SOS.</p>`;
    if (sel) { const el = document.querySelector(`[data-as="${sel}"]`); if (el) { el.value = typed; el.focus(); } }
    document.querySelectorAll("img[data-photo]").forEach(async (i) => (i.src = await photoUrl(i.dataset.photo)));
    $("#odList").innerHTML = od.trips.length ? od.trips.map((t) => `<div class="card high"><div class="row sp"><b>${esc(t.vessel_name || "Unnamed boat")}</b><span class="tag sev-high">${t.overdue_minutes} min overdue</span></div><div class="mute">${esc(t.who)} · crew ${t.crew} · departed ${age(t.started_at)}</div><div class="mute">From ${t.departure.lat.toFixed(3)}, ${t.departure.lon.toFixed(3)}${t.note ? " · " + esc(t.note) : ""}</div></div>`).join("") : `<p class="mute">None overdue.</p>`;
    $("#brList").innerHTML = vs.breaches.length ? vs.breaches.map((b) => `<div class="card medium"><b>${esc(b.vessel_name || b.who)}</b><div class="mute">${b.distance_km === 0 ? "Inside" : "~" + b.distance_km + " km from"} ${esc(b.zone)}</div><div class="mute">${esc(b.wording)}</div></div>`).join("") : `<p class="mute">None.</p>`;
    $("#auditList").innerHTML = au.audit.map((a) => `<div>${new Date(a.ts * 1000).toLocaleTimeString()} · ${esc(a.email || a.uid)} · ${esc(a.action)} ${esc(a.target)}</div>`).join("") || "—";
    plot(sos.sos, od.trips, vs);
  } catch (e) { if (e.status === 401 || e.status === 403) location.reload(); }
}
function plot(sos, od, vs) {
  Object.values(layers).filter((l) => l !== layers.sim).forEach((l) => l.clearLayers());
  sos.forEach((s) => L.marker([s.lat, s.lon], { icon: dotIcon("#ef4444", 11) }).bindPopup(`<b>${esc(s.severity)}</b> ${esc(s.sos_type)}<br>${esc(s.vessel_name)}`).on("click", () => focus(s.id)).addTo(layers.sos));
  od.forEach((t) => L.marker([t.departure.lat, t.departure.lon], { icon: dotIcon("#f59e0b") }).bindPopup(`Overdue: ${esc(t.vessel_name)} (${t.overdue_minutes} min). Last known = departure point.`).addTo(layers.od));
  vs.vessels.forEach((v) => L.marker([v.lat, v.lon], { icon: dotIcon("#38bdf8", 7) }).bindPopup(`${esc(v.vessel_name || v.who)}<br>${age(v.ts)}`).addTo(layers.vs));
  vs.breaches.forEach((b) => L.circle([b.lat, b.lon], { radius: 5000, color: "#facc15", weight: 2, fillOpacity: 0.1 }).bindPopup("Requires verification").addTo(layers.br));
  if (!plot.done && sos.length) { plot.done = 1; map.setView([sos[0].lat, sos[0].lon], 9); }
}
function focus(id) { selected = id; document.querySelector(`[data-id="${id}"]`)?.scrollIntoView({ block: "nearest" }); }

$("#sosList").addEventListener("click", async (e) => {
  const card = e.target.closest(".card"); if (card && !e.target.closest("button,input")) { selected = card.dataset.id; refresh(); return; }
  const b = e.target.closest("button[data-a]"); if (!b) return;
  const assignee = document.querySelector(`[data-as="${b.dataset.id}"]`).value;
  if (b.dataset.a === "assign" && !assignee.trim()) return alert("Enter who the case is assigned to.");
  b.disabled = true; await api(`/command/sos/${b.dataset.id}/action`, { method: "POST", json: { action: b.dataset.a, assignee } }); refresh();
});
$("#bulForm").onsubmit = async (e) => { e.preventDefault(); const r = await api("/command/bulletins", { method: "POST", json: { title: $("#bTitle").value, body: $("#bBody").value, region: $("#bRegion").value } }); $("#bMsg").textContent = "Published in English now. Translations are being generated by Gemini."; e.target.reset(); refresh(); };
$("#briefBtn").onclick = () => $("#briefDlg").showModal();
$("#briefGo").onclick = async () => { $("#briefOut").textContent = "Generating…"; try { const r = await api(`/command/brief?hours=${$("#briefHrs").value}&lang=${$("#briefLang").value}`, { method: "POST" }); $("#briefOut").textContent = r.brief + `\n\n[${r.generated_by === "gemini" ? "Written by Gemini from the event log. Verify before acting." : "Basic summary (AI unavailable)"}]`; } catch { $("#briefOut").textContent = "Could not generate brief."; } };
$("#simBtn").onclick = async () => {
  try { await api("/sar/demo", { method: "POST", json: {} }); const g = await api("/sar/viz"); layers.sim.clearLayers();
    L.geoJSON(g, { pointToLayer: (f, ll) => L.marker(ll, { icon: dotIcon("#7c3aed", 8) }), onEachFeature: (f, l) => l.bindPopup(`<span class="tag sim">SIMULATED</span><br>${esc(JSON.stringify(f.properties).slice(0, 300))}<br>Unknown ≠ illegal. Requires verification.`) }).addTo(layers.sim); map.fitBounds(layers.sim.getBounds().pad(0.3));
  } catch { alert("Radar demo unavailable."); }
};

function enter() { $("#gate").hidden = true; $("#app").hidden = false; $("#whoAmI").textContent = `${me.name || me.uid} · ${me.role}`; initMap(); refresh(); setInterval(refresh, 8000); }
boot();
