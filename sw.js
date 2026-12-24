// Network first (so updates show at once), cached copy when offline.
const C='patinascan-3',CDN='https://cdn.jsdelivr.net/npm/';
const FILES=['./','index.html','project.json','rf.js','manifest.json','logo.png','icon180.png','icon512.png','pos.txt','idx.txt','col.txt','dmg.txt'];
const EXT=['@fontsource/ibm-plex-sans@5/400.css','@fontsource/ibm-plex-sans@5/600.css','@fontsource/ibm-plex-sans-arabic@5/400.css','@fontsource/ibm-plex-sans-arabic@5/600.css'];
self.addEventListener('install',e=>{self.skipWaiting();e.waitUntil(caches.open(C).then(async c=>{
  const html=await (await fetch('index.html',{cache:'no-cache'})).text();
  const scripts=html.match(/https:\/\/cdn[^"]+\.js/g)||[];
  await Promise.all(FILES.map(f=>c.add(f)));
  await Promise.allSettled([...scripts,...EXT.map(f=>CDN+f)].map(u=>fetch(u,{mode:u.endsWith('.js')?'no-cors':'cors'}).then(r=>c.put(u,r))))}))});
self.addEventListener('activate',e=>e.waitUntil(clients.claim()));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||/server\.json$|^\/(jobs|health)/.test(u.pathname))return;e.respondWith(fetch(e.request).then(r=>{
  if(r.ok||r.type==='opaque'){const copy=r.clone();caches.open(C).then(c=>c.put(e.request,copy))}return r}).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(r=>r||Response.error())))});
