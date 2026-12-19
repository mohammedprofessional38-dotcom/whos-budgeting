/* Offline support: the app's own files are saved on the device the first time it opens.
   Each launch shows the saved copy straight away and checks for a new VERSION; when one is found,
   app.js switches to it by itself. Change VERSION whenever the app's files change. */
const VERSION = "wbpro-20";
const FILES = ["./", "index.html", "app.js", "theme.js", "model.json", "manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "icons/apple-touch-icon.png", "icons/favicon-32.png",
  "fonts/alegreya-sans-latin-4d22d5.woff2", "fonts/alegreya-sans-latin-634389.woff2", "fonts/alegreya-sans-latin-ext-3ed042.woff2", "fonts/alegreya-sans-latin-ext-59dba5.woff2", "fonts/alegreya-sans-latin-ext-a10220.woff2", "fonts/alegreya-sans-latin-f8d8d1.woff2", "fonts/noto-kufi-arabic-arabic-0eac78.woff2", "fonts/noto-kufi-arabic-latin-8bb3f6.woff2", "fonts/noto-kufi-arabic-latin-ext-2ce9d6.woff2"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(FILES.map(f => new Request(f, {cache: "reload"})))).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== VERSION).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) return;   // the app never loads anything from other sites
  const key = req.mode === "navigate" ? "index.html" : req;
  const work = caches.open(VERSION).then(async cache => {
    const saved = await cache.match(key, {ignoreSearch: req.mode === "navigate"});
    // only the page itself is re-checked each launch; the model, icons and fonts are fetched once (new VERSION = fresh copies)
    const fresh = saved && req.mode !== "navigate" ? Promise.resolve(null) : fetch(req).then(res => { if (res.ok || res.type === "opaque") cache.put(key, res.clone()); return res; }).catch(() => null);
    return {saved, fresh};
  });
  e.respondWith(work.then(async ({saved, fresh}) => saved || (await fresh) || new Response("You're offline and this hasn't been saved yet.", {status: 503})));
  e.waitUntil(work.then(({fresh}) => fresh));   // keep the update going after the saved copy is shown
});
