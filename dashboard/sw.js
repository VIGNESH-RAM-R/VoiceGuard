// Lets the dashboard open without the web server. Change the name to drop old caches.
const CACHE = "voiceguard-v3";
// CSS and JavaScript are inside index.html; Chart.js comes from the CDN
const CHART = "https://cdn.jsdelivr.net/npm/chart.js@4";
const SHELL = ["./", "index.html", "manifest.json", "icon-192.png", "icon-512.png", "favicon.ico"]
  .map(path => new URL(path, self.location).href);

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(SHELL.map(url => new Request(url, { cache: "reload" })));
    await cache.add(CHART).catch(() => {});      // no internet: the cards still work
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    for (const name of await caches.keys())
      if (name.startsWith("voiceguard-") && name !== CACHE) await caches.delete(name);
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;

  // Live numbers: always from the network, never stored or served from the cache
  if (new URL(request.url).pathname.endsWith("/session_summary.json")) {
    event.respondWith(fetch(request, { cache: "no-store" }));
    return;
  }
  if (!SHELL.includes(request.url) && request.url !== CHART) return;

  // App files: newest from the network, cached copy when it cannot be reached
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const response = await fetch(request, { cache: "no-cache" });
      if (response.ok) await cache.put(request, response.clone());
      return response;
    } catch (error) {
      const cached = await cache.match(request.url);
      if (cached) return cached;
      throw error;
    }
  })());
});
