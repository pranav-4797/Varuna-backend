// Offline shell: cache app files; network-first for API with no caching of private data.
const CACHE = "varuna-fisher-v2";
const SHELL = ["/", "/index.html", "/styles.css", "/app.js", "/i18n.js", "/scene.js", "/fonts/mukta-latin-600-normal.woff2", "/fonts/mukta-latin-800-normal.woff2", "/fonts/mukta-devanagari-600-normal.woff2", "/fonts/mukta-devanagari-800-normal.woff2", "/manifest.webmanifest", "/icon.svg"];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin || u.pathname === "/config.js") return;
  e.respondWith(fetch(e.request).then(r => { const c = r.clone(); caches.open(CACHE).then(x => x.put(e.request, c)); return r; })
    .catch(() => caches.match(e.request).then(r => r || caches.match("/index.html"))));
});
