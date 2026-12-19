/* one line-icon set (lucide shapes), one size and stroke */
const svgI = p => `<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${p}</svg>`;
const IC = {x:svgI('<path d="M18 6 6 18M6 6l12 12"/>'), plus:svgI('<path d="M12 5v14M5 12h14"/>'),
  left:svgI('<path d="m15 18-6-6 6-6"/>'), right:svgI('<path d="m9 18 6-6-6-6"/>'),
  ok:svgI('<path d="M5 12.5 10 17.5 19 7"/>'), back:svgI('<path d="M10 5a2 2 0 0 0-1.34.52l-6.33 5.74a1 1 0 0 0 0 1.48l6.33 5.74A2 2 0 0 0 10 19h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2z"/><path d="m12 9 6 6M18 9l-6 6"/>'),
  repeat:svgI('<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>')};
/* ================= settings ================= */
const DEFAULT_CATS = [
  {id:"food", name:"Food & drinks", color:"#C06326"},
  {id:"transport", name:"Transport", color:"#6FA8DC"},
  {id:"school", name:"Books & school", color:"#9C8CE0"},
  {id:"fun", name:"Fun & outings", color:"#E07A9A"},
  {id:"subs", name:"Subscriptions", color:"#5FC4B8"},
  {id:"shopping", name:"Shopping & clothes", color:"#D9C26A"},
  {id:"bills", name:"Bills & phone", color:"#8FA3B8"},
  {id:"health", name:"Health & care", color:"#7CC48A"},
  {id:"other", name:"Other", color:"#A39FB5"},
];
const PALETTE = ["#C06326","#E07A9A","#C97BD6","#9C8CE0","#6FA8DC","#5FC4B8","#7CC48A","#D9C26A","#E0866A","#B89A7A"];
const USER_COLORS = ["#C06326","#5C7FD6","#3E9C8A","#B0578F"];
const MAX_USERS = 4, CURRENCY = "SAR";
const $ = s => document.querySelector(s);
/* how wide a thin scrollbar is in this browser (about 10px in Brave and Chrome, 0 where scrollbars float over the page),
   so the purchase list can tuck it into the card's padding and its amounts line up with the other cards */
{ const t = document.createElement("div"); t.style.cssText = "position:absolute;top:-99px;width:60px;height:60px;overflow:scroll;scrollbar-width:thin";
  document.documentElement.appendChild(t); document.documentElement.style.setProperty("--sbw", (t.offsetWidth - t.clientWidth) + "px"); t.remove(); }
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const money = n => Math.round(n * 100) / 100 === Math.round(n) ? Math.round(n).toLocaleString("en") : n.toLocaleString("en", {minimumFractionDigits:2, maximumFractionDigits:2});
const iso = t => "\u2068" + t + "\u2069";   // keeps an Arabic name from scrambling an English sentence
const uid = () => crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random());
const store = {
  get(k, d){ try { const v = JSON.parse(localStorage.getItem(k)); return v ?? d; } catch(e){ return d; } },
  set(k, v){ try { localStorage.setItem(k, JSON.stringify(v)); } catch(e){ toast("Couldn't save. The browser's storage may be full or blocked.", false); } },
};

/* ================= text features: same as textfeat.py in the notebook ================= */
const AR_DIGITS = {"٠":"0","١":"1","٢":"2","٣":"3","٤":"4","٥":"5","٦":"6","٧":"7","٨":"8","٩":"9","۰":"0","۱":"1","۲":"2","۳":"3","۴":"4","۵":"5","۶":"6","۷":"7","۸":"8","۹":"9"};
const AR_LETTERS = {"أ":"ا","إ":"ا","آ":"ا","ٱ":"ا","ة":"ه","ى":"ي","ؤ":"و","ئ":"ي"};
function normalize(text){
  let t = String(text).toLowerCase().replace(/[٠-٩۰-۹]/g, d => AR_DIGITS[d]);
  t = t.replace(/[ً-ْـ]/g, "").replace(/[أإآٱةىؤئ]/g, c => AR_LETTERS[c]);
  t = t.replace(/\d+(?:[.,]\d+)?/g, " ");
  t = t.replace(/\b(sar|sr|riyals?|rial)\b|ريال|ر\.س|﷼/g, " ");
  t = t.replace(/[^\p{L}\p{N}_\s]/gu, " ").replace(/[\p{Nd}_]/gu, " ");
  return t.split(/\s+/).filter(Boolean).join(" ");
}
function fnv1a(s){
  let h = 0x811C9DC5;
  for (const ch of s){ h ^= ch.codePointAt(0); h = Math.imul(h, 0x01000193) >>> 0; }
  return h >>> 0;
}
function features(norm, buckets, ngrams){
  const x = new Float32Array(buckets);
  for (const word of norm.split(" ").filter(Boolean)){
    const w = [..." " + word + " "];
    for (const n of ngrams) for (let i = 0; i + n <= w.length; i++){
      const g = w.slice(i, i + n).join("");
      if (g !== " ") x[fnv1a(g) % buckets] += 1;
    }
  }
  for (let i = 0; i < buckets; i++) if (x[i]) x[i] = Math.log1p(x[i]);
  return x;
}
let MODEL = null;
function modelProbs(norm){
  let h = features(norm, MODEL.buckets, MODEL.ngrams);
  MODEL.layers.forEach((L, li) => {
    const n = L.b.length, out = Float64Array.from(L.b);
    for (let i = 0; i < h.length; i++){ const x = h[i]; if (!x) continue; const row = i * n; for (let j = 0; j < n; j++) out[j] += x * L.W[row + j]; }
    if (li < MODEL.layers.length - 1) h = out.map(v => Math.max(0, v));
    else { const m = Math.max(...out), e = out.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); h = e.map(v => v / s); }
  });
  return h;
}

/* until model.json is trained, a small keyword list keeps the app usable */
const KEYWORDS = {
  food:["shawarma","coffee","starbucks","jahez","hunger","burger","pizza","lunch","dinner","breakfast","juice","water","karak","tea","kfc","mcdonald","snack","canteen","cafe","شاورما","قهوه","جاهز","برقر","بيتزا","غدا","عشا","فطور","عصير","كرك","شاي","مطعم","كافيه","موي"],
  transport:["uber","careem","taxi","fuel","gas","petrol","bus","metro","parking","bolt","jeeny","اوبر","كريم","تاكسي","بنزين","باص","مترو","مواقف","جيني"],
  school:["print","book","textbook","notebook","pen","calculator","jarir","stationery","lab","usb","photocopy","طباع","كتاب","دفتر","اقلام","قلم","حاسبه","جرير","تصوير","مكتب"],
  fun:["cinema","movie","bowling","game","concert","karting","arcade","billiard","escape","ticket","سينما","فلم","بولينغ","لعبه","حفله","تذاكر","بلياردو","طلعه"],
  subs:["netflix","spotify","shahid","icloud","youtube","premium","subscription","chatgpt","anghami","gamepass","disney","canva","نتفلكس","سبوتيفاي","شاهد","اشتراك","انغامي"],
  shopping:["shoes","hoodie","shein","shirt","jeans","watch","noon","amazon","clothes","thobe","shemagh","bag","جزمه","هودي","شي","تيشيرت","ساعه","نون","امازون","ملابس","ثوب","شماغ"],
  bills:["stc","mobily","zain","recharge","internet","bill","electricity","rent","data","شحن","رصيد","موبايلي","زين","فاتوره","نت","كهربا","ايجار","باقه"],
  health:["pharmacy","panadol","haircut","perfume","shampoo","nahdi","dentist","doctor","vitamin","gym","skincare","صيدليه","بنادول","حلاقه","عطر","شامبو","النهدي","دكتور","فيتامين","نادي"],
};
function keywordGuess(norm){
  const words = norm.split(" "), score = {};
  for (const [cat, keys] of Object.entries(KEYWORDS)) for (const k of keys)
    if (words.some(w => w === k || (k.length >= 4 && w.startsWith(k)))) score[cat] = (score[cat] || 0) + 1;
  return Object.keys(score).sort((a, b) => score[b] - score[a]);
}

/* ================= users & PIN ================= */
let users = (Array.isArray(store.get("sb:users", [])) ? store.get("sb:users", []) : []).filter(u => u && typeof u === "object"
  && /^[A-Za-z0-9_-]{1,64}$/.test(u.id) && typeof u.name === "string" && u.name.trim() && typeof u.pin === "string" && typeof u.salt === "string")
  .slice(0, 4).map(u => ({...u, name:u.name.slice(0, 40), color:/^#[0-9a-fA-F]{6}$/.test(u.color) ? u.color : "#C06326"})), me = null, data = null;
async function hashPin(pin, salt){
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(salt + ":" + pin));
  return [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, "0")).join("");
}
function blankData(){ return {budget:0, purchases:[], goals:[], savings:[], cats:[], rules:{phrase:{}, token:{}}, recurring:[], limits:{}, asked:{}, recapSeen:""}; }
function saveData(){ stamp(); store.set("sb:data:" + me.id, data); }

/* ===== safety: everything read from a file (or from storage) is checked before the app uses it =====
   ids and colours are written into the page as they are, so only safe shapes get through;
   wrong types, impossible dates and huge lists are dropped instead of breaking the app */
const ID_RE = /^[A-Za-z0-9_-]{1,64}$/, COLOR_RE = /^#[0-9a-fA-F]{6}$/, DAY_RE = /^\d{4}-\d{2}-\d{2}$/, MON_RE = /^\d{4}-\d{2}$/;
const BAD_KEYS = new Set(["__proto__", "constructor", "prototype"]);
function cleanData(src){
  const o = src && typeof src === "object" ? src : {}, d = blankData();
  const num = (v, lo, hi) => { v = typeof v === "number" || typeof v === "string" ? +v : NaN; return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : null; };
  const str = (v, n) => (typeof v === "string" ? v : typeof v === "number" ? String(v) : "").slice(0, n);
  const id = v => typeof v === "string" && ID_RE.test(v) ? v : null;
  const t = v => num(v, 0, 8.64e15) || 0;
  const day = v => typeof v === "string" && DAY_RE.test(v) && !isNaN(new Date(v + "T12:00")) ? v : null;
  const list = (a, max) => Array.isArray(a) ? a.filter(x => x && typeof x === "object" && !Array.isArray(x)).slice(0, max) : [];
  const map = (m, keyOk, val) => { const out = {}; if (m && typeof m === "object") for (const [k, v] of Object.entries(m)) { if (BAD_KEYS.has(k) || !keyOk(k)) continue; const x = val(v); if (x != null) out[k] = x; } return out; };
  const minMonth = monthKey(new Date(new Date().getFullYear() - 3, new Date().getMonth(), 1)), curMonth = monthKey(new Date());
  d.budget = num(o.budget, 0, 1e9) || 0;
  d.cats = list(o.cats, 200).map(c => ({id:id(c.id), name:str(c.name, 40).trim(), color:COLOR_RE.test(c.color) ? c.color : PALETTE[0], u:t(c.u)})).filter(c => c.id && c.name);
  d.purchases = list(o.purchases, 50000).map(p => { const x = {id:id(p.id) || uid(), text:str(p.text, 200), amount:num(p.amount, 0, 1e9), cat:id(p.cat) || "other", date:day(p.date), u:t(p.u)};
    if (id(p.recur)) x.recur = p.recur; if (p.muted) x.muted = true; return x; }).filter(p => p.amount != null && p.date);
  d.goals = list(o.goals, 200).map(g => ({id:id(g.id) || uid(), name:str(g.name, 40).trim(), target:num(g.target, 1, 1e9), u:t(g.u)})).filter(g => g.name && g.target);
  d.savings = list(o.savings, 20000).map(x => { const y = {goal:id(x.goal), amount:num(x.amount, -1e9, 1e9), date:day(x.date), u:t(x.u)}; if (id(x.id)) y.id = x.id; return y; }).filter(x => x.goal && x.amount != null && x.date);
  d.recurring = list(o.recurring, 500).map(r => { const la = typeof r.lastAdded === "string" && MON_RE.test(r.lastAdded) ? r.lastAdded : curMonth;
    const x = {id:id(r.id) || uid(), text:str(r.text, 200), amount:num(r.amount, 0, 1e9), cat:id(r.cat) || "other", day:Math.round(num(r.day, 1, 31) || 1),
      lastAdded:la < minMonth ? minMonth : la > curMonth ? curMonth : la, u:t(r.u)};   // never back-fills more than 3 years
    if (r.stopped) x.stopped = true; return x; }).filter(r => r.amount != null);
  d.limits = map(o.limits, k => ID_RE.test(k), v => num(v, 0, 1e9));
  d.rules = {phrase:map(o.rules?.phrase, k => k.length <= 120, v => id(v)), token:map(o.rules?.token, k => k.length <= 60, v => id(v))};
  d.asked = map(o.asked, k => k.length <= 120, v => t(v) || null);
  d.gone = map(o.gone, k => ID_RE.test(k), v => t(v) || null);
  d.recapSeen = typeof o.recapSeen === "string" && MON_RE.test(o.recapSeen) ? o.recapSeen : "";
  d.su = t(o.su);
  return d;
}

/* ===== sync between devices: every save stamps what changed, so a transfer file can be merged item by item ===== */
const COLL = ["purchases", "goals", "savings", "recurring", "cats"], SCAL = ["budget", "limits", "rules", "recapSeen"];
let snap = null;   // what was last saved, to see what changed
const strip = o => { const {u, ...r} = o; return JSON.stringify(r); };
function snapshot(d){ const s = {scal:JSON.stringify(SCAL.map(k => d[k]))}; for (const k of COLL) s[k] = new Map(d[k].map(x => [x.id, strip(x)])); return s; }
function stamp(){
  const now = Date.now(); data.gone ||= {};
  for (const k of COLL){
    const old = snap ? snap[k] : new Map(), ids = new Set();
    for (const x of data[k]){ x.id ||= uid(); ids.add(x.id); delete data.gone[x.id]; if (old.get(x.id) !== strip(x)) x.u = now; }
    for (const id of old.keys()) if (!ids.has(id)) data.gone[id] = now;
  }
  const sc = JSON.stringify(SCAL.map(k => data[k])); if (!snap || snap.scal !== sc) data.su = now;
  snap = snapshot(data);
}
/* a = this device's data, b = the other device's. Newest edit wins; a deletion wins over older edits. */
function mergeData(a, b){
  b = JSON.parse(JSON.stringify(b)); a = JSON.parse(JSON.stringify(a));
  // the same custom category made on both devices: use this device's id for it
  const byName = new Map(a.cats.map(c => [c.name.toLowerCase(), c.id])), remap = {};
  for (const c of b.cats || []) { const id = byName.get(c.name.toLowerCase()); if (id && id !== c.id) remap[c.id] = id; }
  if (Object.keys(remap).length){
    b.cats = b.cats.filter(c => !remap[c.id]);
    for (const x of [...(b.purchases || []), ...(b.recurring || [])]) if (remap[x.cat]) x.cat = remap[x.cat];
    for (const k of ["phrase", "token"]) for (const w in b.rules?.[k] || {}) if (remap[b.rules[k][w]]) b.rules[k][w] = remap[b.rules[k][w]];
    for (const id in b.limits || {}) if (remap[id]){ b.limits[remap[id]] = b.limits[id]; delete b.limits[id]; }
  }
  const gone = {...a.gone}; for (const [id, t] of Object.entries(b.gone || {})) gone[id] = Math.max(gone[id] || 0, t);
  const out = {...a, gone}, n = {added:0, changed:0, removed:0};
  for (const k of COLL){
    const m = new Map(a[k].map(x => [x.id, x]));
    for (const x of b[k] || []){
      if (!x.id || (gone[x.id] || 0) >= (x.u || 0) && gone[x.id]) continue;
      const y = m.get(x.id);
      if (!y){ m.set(x.id, x); if (k === "purchases") n.added++; }
      else if ((x.u || 0) > (y.u || 0)){ if (k === "recurring") x.lastAdded = [x.lastAdded, y.lastAdded].sort().pop(); m.set(x.id, x); if (k === "purchases" && strip(x) !== strip(y)) n.changed++; }
      else if (k === "recurring") y.lastAdded = [x.lastAdded, y.lastAdded].sort().pop();
    }
    for (const [id, x] of m) if (gone[id] && gone[id] >= (x.u || 0)){ m.delete(id); if (k === "purchases") n.removed++; }
    out[k] = [...m.values()];
  }
  // a monthly essential added by both devices in the same month counts once
  const seen = new Set(), before = out.purchases.length;
  out.purchases = out.purchases.filter(p => { if (!p.recur) return true; const key = p.recur + p.date.slice(0, 7); if (seen.has(key)) return false; seen.add(key); return true; });
  n.added -= Math.min(n.added, before - out.purchases.length);
  const newer = (b.su || 0) > (a.su || 0) ? b : a, older = newer === a ? b : a;
  out.budget = newer.budget ?? older.budget ?? 0; out.limits = {...(newer.limits || {})};
  out.rules = {phrase:{...older.rules?.phrase, ...newer.rules?.phrase}, token:{...older.rules?.token, ...newer.rules?.token}};
  out.asked = {...a.asked}; for (const [k, t] of Object.entries(b.asked || {})) out.asked[k] = Math.max(out.asked[k] || 0, t);
  out.recapSeen = [a.recapSeen || "", b.recapSeen || ""].sort().pop(); out.su = Math.max(a.su || 0, b.su || 0);
  // ponytail: deletion marks are kept for a year, then forgotten; a file older than that could bring a deleted item back
  const yearAgo = Date.now() - 365 * 864e5; for (const id in out.gone) if (out.gone[id] < yearAgo) delete out.gone[id];
  return {data:out, n};
}

function drawUsers(){
  $("#users").innerHTML = users.map(u => `<div class="user-wrap"><button class="user" data-id="${u.id}"><span class="avatar" style="background:${u.color};--c:${u.color}">${esc([...u.name][0].toUpperCase())}</span>${esc(u.name)}</button>
    <button class="rm-user" data-rm="${u.id}" aria-label="Remove ${esc(u.name)}" title="Remove ${esc(u.name)}">${IC.x}</button></div>`).join("")
    + (users.length < MAX_USERS ? `<button class="user add" id="newUser"><span class="avatar">${IC.plus}</span>Add a person</button>` : "");
}
$("#users").onclick = e => {
  const rm = e.target.closest("[data-rm]");
  if (rm){ const u = users.find(x => x.id === rm.dataset.rm); return pinDialog(u, {remove:true, onOk:() => removeUser(u)}); }
  const b = e.target.closest(".user"); if (!b) return;
  if (b.id === "newUser") return newUserDialog();
  pinDialog(users.find(u => u.id === b.dataset.id));
};
function newUserDialog(){
  openDlg(`<div class="d-head"><h2>Add a person</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="nuForm" autocomplete="off">
      <label for="nuName">Name</label><input type="text" id="nuName" maxlength="20" required>
      <div class="row2">
        <div><label for="nuPin">PIN (4 to 6 digits)</label><input type="password" id="nuPin" inputmode="numeric" maxlength="6"></div>
        <div><label for="nuPin2">PIN again</label><input type="password" id="nuPin2" inputmode="numeric" maxlength="6"></div>
      </div>
      <label for="nuBudget">Monthly budget (${CURRENCY}), optional</label><input type="number" id="nuBudget" min="0" step="1" placeholder="e.g. 3000">
      <p class="muted" style="font-size:15px;margin:16px 0 0">Everything is saved only on this device. If you forget your PIN, your data can't be recovered.</p>
      <div class="error" id="nuErr" role="alert"></div>
      <div class="actions"><button class="primary" type="submit">Create</button></div>
    </form>`);
  $("#nuName").focus();
  $("#nuForm").onsubmit = async e => {
    e.preventDefault();
    const name = $("#nuName").value.trim(), pin = $("#nuPin").value, pin2 = $("#nuPin2").value;
    if (!name) return $("#nuErr").textContent = "Enter a name.";
    if (users.some(u => u.name.toLowerCase() === name.toLowerCase())) return $("#nuErr").textContent = "Someone already uses that name.";
    if (!/^\d{4,6}$/.test(pin)) return $("#nuErr").textContent = "The PIN must be 4 to 6 digits.";
    if (pin !== pin2) return $("#nuErr").textContent = "The two PINs don't match.";
    const salt = uid(), u = {id:uid(), name, salt, pin:await hashPin(pin, salt), color:USER_COLORS.find(c => !users.some(x => x.color === c)) || USER_COLORS[0]};
    users.push(u); store.set("sb:users", users);
    const d = blankData(); d.budget = Math.max(0, +$("#nuBudget").value || 0);
    store.set("sb:data:" + u.id, d);
    closeDlg(); drawUsers(); enter(u);
  };
}
/* PIN pad. By default it unlocks the account; with {remove:true} the right PIN confirms deleting it */
/* after 5 wrong PINs in a row the pad waits 30 s, then 1, 2, 4 ... up to 15 minutes; kept across reloads */
const pinLock = {
  all(){ const v = store.get("sb:pinlock", {}); return v && typeof v === "object" ? v : {}; },
  left(id){ const r = this.all()[id]; return r ? Math.max(0, Math.ceil(((+r.until || 0) - Date.now()) / 1000)) : 0; },
  fail(id){ const a = this.all(), r = a[id] || {n:0, until:0}; r.n = (+r.n || 0) + 1;
    if (r.n >= 5) r.until = Date.now() + Math.min(900, 30 * 2 ** (r.n - 5)) * 1000; a[id] = r; store.set("sb:pinlock", a); },
  ok(id){ const a = this.all(); delete a[id]; store.set("sb:pinlock", a); },
};
const waitText = s => s >= 60 ? `${Math.ceil(s / 60)} min` : `${s} s`;
function pinDialog(u, opt = {}){
  let pin = "";
  const onOk = opt.onOk || (() => enter(u));
  openDlg(`<div class="d-head"><span class="avatar" style="width:40px;height:40px;font-size:17px;background:${u.color};--c:${u.color}">${esc([...u.name][0].toUpperCase())}</span><h2>${opt.remove ? `Remove ${esc(u.name)}?` : esc(u.name)}</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    ${opt.remove ? `<p class="pin-warn">This permanently deletes ${esc(u.name)}'s purchases, goals and categories from this device. It can't be undone.</p>` : ""}
    <p class="muted" style="text-align:center;margin:16px 0 0">${opt.remove ? `Enter ${esc(u.name)}'s PIN to confirm` : "Enter your PIN"}</p>
    <div class="pin-dots" id="dots" role="status" aria-label="No digits entered"></div><p class="pin-warn" id="pinWait" role="alert" hidden></p>
    <div class="pad" id="pad">${[1,2,3,4,5,6,7,8,9].map(n => `<button data-k="${n}">${n}</button>`).join("")}<button data-k="ok" class="pad-ok" aria-label="Unlock">${IC.ok}</button><button data-k="0">0</button><button data-k="back" aria-label="Delete">${IC.back}</button></div>`);
  /* one dot per digit typed, never a row of empty slots, so the PIN's length stays secret.
     a new dot fades and grows in; a deleted one fades out; the rest glide to stay centred */
  const dots = () => {
    const box = $("#dots"); if (!box) return;
    const live = [...box.querySelectorAll("i:not(.out)")], fresh = [];
    while (live.length < pin.length){ const d = document.createElement("i"); box.append(d); live.push(d); fresh.push(d); }
    while (live.length > pin.length){ const d = live.pop(); d.classList.remove("on"); d.classList.add("out");
      const gone = () => d.remove(); d.addEventListener("transitionend", gone, {once:true}); setTimeout(gone, 400); }
    live.forEach((d, i) => d.style.setProperty("--x", (i - (live.length - 1) / 2) * 24 + "px"));
    if (fresh.length) box.getBoundingClientRect();   // let new dots start small and clear, at their own spot
    live.forEach(d => d.classList.add("on"));
    box.setAttribute("aria-label", pin.length ? `${pin.length} digit${pin.length > 1 ? "s" : ""} entered` : "No digits entered");
  };
  const shake = () => { const d = $("#dots"); d.classList.remove("shake"); void d.offsetWidth; d.classList.add("shake"); };
  let timer = 0;
  const showWait = () => { const s = pinLock.left(u.id), w = $("#pinWait"); if (!w) return clearInterval(timer);
    w.hidden = !s; w.textContent = s ? `Too many wrong PINs. Try again in ${waitText(s)}.` : ""; if (!s) clearInterval(timer); };
  const startWait = () => { clearInterval(timer); showWait(); timer = setInterval(showWait, 1000); };
  if (pinLock.left(u.id)) startWait();
  const press = async k => {
    if (pinLock.left(u.id)){ pin = ""; dots(); return startWait(); }
    if (k === "back"){ pin = pin.slice(0, -1); return dots(); }
    if (k !== "ok"){ if (pin.length < 6){ pin += k; dots(); } return; }
    if (pin.length < 4) return shake();   // too short to be anyone's PIN: not counted as a wrong try
    const tried = pin;
    if (await hashPin(tried, u.salt) === u.pin){ pinLock.ok(u.id); clearInterval(timer); closeDlg(); onOk(); }
    else { pinLock.fail(u.id); if (pinLock.left(u.id)) startWait(); shake(); pin = ""; setTimeout(dots, 300); }
  };
  $("#pad").onclick = e => { const k = e.target.closest("button")?.dataset.k; if (k) press(k); };
  $("#dlg").onkeydown = e => { if (/^\d$/.test(e.key)){ e.preventDefault(); press(e.key); } else if (e.key === "Backspace"){ e.preventDefault(); press("back"); } else if (e.key === "Enter"){ e.preventDefault(); press("ok"); } };   // preventDefault: the digit must not land in the purchase box after unlocking
}
function removeUser(u){
  localStorage.removeItem("sb:data:" + u.id); localStorage.removeItem("sb:badges:" + u.id); pinLock.ok(u.id);
  users = users.filter(x => x.id !== u.id); store.set("sb:users", users);
  if (me && me.id === u.id) $("#lock").click(); else drawUsers();
  toast(`Removed ${iso(u.name)}.`, false);
}
function enter(u){
  clearToast(); me = u; data = cleanData(store.get("sb:data:" + u.id, blankData()));
  data.savings.forEach(s => s.id ||= uid()); snap = snapshot(data);
  view = monthKey(new Date()); filter = null;
  $("#login").hidden = true; $("#app").hidden = false;
  $("#hello").textContent = `Hi, ${u.name}`;
  dateForView();
  const added = catchUp();
  for (const k in charts) delete charts[k];   // a fresh sign-in grows the charts again
  $("#stockCard").innerHTML = $("#paceCard").innerHTML = "";   // the next person gets their own name tag and numbers
  goPage("budget", true);
  render(); if (!matchMedia("(pointer:coarse)").matches) $("#qText").focus();
  if (added.length){
    const n = {}; added.forEach(t => n[t] = (n[t] || 0) + 1);
    toast(`Added your monthly payments: ${Object.entries(n).map(([t, k]) => k > 1 ? `${iso(t)} (${k} months)` : iso(t)).join(", ")}`, false);
  }
  // one popup after another: last month's recap, then "still using it?" checks
  const prev = addMonths(monthKey(new Date()), -1);
  popups = [];
  if (data.recapSeen !== prev && data.purchases.some(p => p.date.startsWith(prev))) popups.push(() => { data.recapSeen = prev; saveData(); recapDialog(prev, true); });
  staleSubs().forEach(sub => popups.push(() => subCheck(sub)));
  setTimeout(nextPopup, 500);
}
let popups = [];
function nextPopup(){ if (!me || $("#dlg").open) return; const f = popups.shift(); if (f) f(); }   // one at a time; the dialog's close event calls the next
$("#lock").onclick = () => { popups = []; clearToast(); me = data = snap = null; $("#app").hidden = true; $("#login").hidden = false;
  // nothing of theirs stays in the page: every card the app fills, the lists, the last window and what was being typed
  document.querySelectorAll('#app [id$="Card"], #items, #donut, #goals, #pockets, #recurring, #guess, #dlgBody').forEach(el => el.innerHTML = "");
  $("#qText").value = ""; $("#hello").textContent = "";
  drawUsers(); };

/* ================= categories & guessing ================= */
const cats = () => [...DEFAULT_CATS.filter(c => c.id !== "other"), ...data.cats, DEFAULT_CATS.at(-1)];
const cat = id => cats().find(c => c.id === id) || DEFAULT_CATS.at(-1);

function parseEntry(raw){
  const t = raw.replace(/[٠-٩۰-۹]/g, d => AR_DIGITS[d]);
  const nums = [...t.matchAll(/\d+(?:[.,]\d{1,2})?/g)];
  const amount = nums.length ? parseFloat(nums.at(-1)[0].replace(",", ".")) : null;
  let text = nums.length ? t.slice(0, nums.at(-1).index) + t.slice(nums.at(-1).index + nums.at(-1)[0].length) : t;
  text = text.replace(/\b(sar|sr|riyals?|rial)\b|ريال|ر\.س|﷼/gi, " ").replace(/\s+/g, " ").trim();
  return {text, amount};
}
/* order: your own corrections > the trained model > keyword list. Returns up to 3 category ids, best first. */
function guess(text){
  const norm = normalize(text);
  if (!norm) return {ids:[], how:""};
  const ids = [], push = id => { if (id && !ids.includes(id) && cats().some(c => c.id === id)) ids.push(id); };
  push(data.rules.phrase[norm]);
  // ponytail: word rules are only saved for custom categories (the model can't know them); move to per-word weights if they misfire
  for (const w of norm.split(" ")) push(data.rules.token[w]);
  const how = ids.length ? "you" : MODEL ? "model" : "keywords";
  if (MODEL){
    const p = modelProbs(norm);
    MODEL.categories.map((c, i) => [c, p[i]]).sort((a, b) => b[1] - a[1]).forEach(([c]) => push(c));
  } else keywordGuess(norm).forEach(push);
  push("other");
  return {ids:ids.slice(0, 3), how};
}
function learn(text, catId){
  const norm = normalize(text); if (!norm) return;
  data.rules.phrase[norm] = catId;
  if (data.cats.some(c => c.id === catId)) for (const w of norm.split(" ")) if ([...w].length >= 3) data.rules.token[w] = catId;
}

/* quick add */
let chosen = null, lastGuess = [];
function drawGuess(){
  const {text, amount} = parseEntry($("#qText").value);
  const g = guess(text);
  lastGuess = g.ids;
  if (chosen && !cats().some(c => c.id === chosen)) chosen = null;
  const pick = chosen || lastGuess[0], shown = chosen && !lastGuess.includes(chosen) ? [...lastGuess, chosen] : lastGuess;
  if (!text){ $("#guess").innerHTML = `<span class="lbl">Type what you bought and how much. The category fills in by itself.</span>`; return; }
  $("#guess").innerHTML = (amount != null ? `<span class="pill amount-pill num">${money(amount)} ${CURRENCY}</span>` : `<span class="lbl" style="color:var(--warn)">Add the amount, e.g. 15</span>`)
    + `<span class="lbl">${g.how === "you" ? "From your past choices:" : "Looks like"}</span>`
    + shown.map(id => { const c = cat(id); return `<button type="button" class="pill${id === pick ? " chosen" : ""}" data-cat="${id}" style="--c:${c.color}" aria-pressed="${id === pick}"><i class="dot" style="background:${c.color}"></i>${esc(c.name)}</button>`; }).join("")
    + `<button type="button" class="link" id="morePick">Other…</button>`;
}
$("#qText").oninput = drawGuess;
$("#guess").onclick = e => {
  const b = e.target.closest("[data-cat]");
  if (b){ chosen = b.dataset.cat; drawGuess(); $("#qText").focus(); return; }
  if (e.target.id === "morePick") catMenu(e.target, id => { chosen = id; drawGuess(); $("#qText").focus(); });
};
$("#quickForm").onsubmit = e => {
  e.preventDefault();
  const {text, amount} = parseEntry($("#qText").value);
  if (!text) return $("#qText").focus();
  if (amount == null || !(amount > 0)) return toast("Add how much it cost, e.g. “shawarma 15”.", false);
  const catId = chosen || lastGuess[0] || "other";
  if (chosen && chosen !== lastGuess[0]) learn(text, chosen);         // the student corrected the guess
  const date = $("#qDate").value || isoDay(new Date());
  const purchase = {id:uid(), text, amount, cat:catId, date};
  if ($("#qRepeat").checked){
    const r = {id:uid(), text, amount, cat:catId, day:+date.slice(8), lastAdded:date.slice(0, 7)};
    data.recurring.push(r); purchase.recur = r.id;
  }
  data.purchases.push(purchase);
  catchUp(); saveData();
  $("#qRepeat").checked = false;
  $("#qText").value = ""; chosen = null;
  view = date.slice(0, 7); render();
  document.querySelector(`.item[data-id]`)?.classList.add("flash");
  const L = data.limits[catId], c = cat(catId);
  const tot = data.purchases.filter(p => p.cat === catId && p.date.startsWith(date.slice(0, 7))).reduce((a, p) => a + p.amount, 0), before = tot - amount;
  if (L && tot > L) toast(`The ${c.name} pocket is empty. ${money(tot - Math.max(L, before))} ${CURRENCY} of this came from your free money.`, false);
  else if (L && before < .8 * L && tot >= .8 * L) toast(`Heads up: ${money(L - tot)} ${CURRENCY} left in your ${c.name} pocket this month.`, false);
  else toast(`Added ${iso(text)}: ${money(amount)} ${CURRENCY}, ${c.name}${purchase.recur ? ", every month" : ""}`, false);
};

/* category picker menu (used by quick add and by each purchase) */
function catMenu(anchor, onPick){
  document.querySelector(".menu")?.remove();
  const m = document.createElement("div"); m.className = "menu"; m.setAttribute("role", "menu");
  m.innerHTML = cats().map(c => `<button role="menuitem" data-id="${c.id}"><i class="dot" style="background:${c.color}"></i>${esc(c.name)}</button>`).join("")
    + `<button role="menuitem" data-id="__new"><i class="dot" style="border:1.5px dashed var(--muted)"></i>New category…</button>`;
  const host = anchor.closest(".item, .guess");
  host.style.position = "relative"; host.appendChild(m);
  m.style.top = (anchor.offsetTop + anchor.offsetHeight + 6) + "px"; m.style.left = Math.max(0, anchor.offsetLeft - 4) + "px";
  m.onclick = e => { const id = e.target.closest("button")?.dataset.id; if (!id) return; m.remove(); id === "__new" ? newCatDialog(onPick) : onPick(id); };
  m.querySelector("button").focus();
}
document.addEventListener("click", e => { if (!e.target.closest(".menu, #morePick, .item .pill")) document.querySelector(".menu")?.remove(); });
document.addEventListener("keydown", e => { if (e.key === "Escape") document.querySelector(".menu")?.remove(); });

/* ================= month view ================= */
let view, filter = null;
const isoDay = d => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
const monthKey = d => isoDay(d).slice(0, 7);
const addMonths = (k, n) => { const d = new Date(k + "-15T12:00"); d.setMonth(d.getMonth() + n); return monthKey(d); };
const daysInMonth = k => new Date(+k.slice(0, 4), +k.slice(5), 0).getDate();
const ordinal = n => n + ([, "st", "nd", "rd"][(n % 100 >> 3 ^ 1) && n % 10] || "th");
const monthLabel = k => new Date(k + "-15T12:00").toLocaleDateString("en", {month:"long", year:"numeric"});
/* the date box follows the month on screen, so a purchase lands in the month you're looking at */
function dateForView(){
  const now = new Date(), today = isoDay(now);
  setDate(view === monthKey(now) ? today : `${view}-${String(Math.min(now.getDate(), daysInMonth(view))).padStart(2, "0")}`);
}
$("#prevM").onclick = () => { view = addMonths(view, -1); filter = null; dateForView(); render(); };
/* our own calendar, so it matches the app (the browser's date picker can't be styled) */
let calMonth;
function setDate(v){
  const t = isoDay(new Date()), y = isoDay(new Date(Date.now() - 864e5));
  $("#qDate").value = v;
  $("#dateLbl").textContent = v === t ? "Today" : v === y ? "Yesterday"
    : new Date(v + "T12:00").toLocaleDateString("en", {day:"numeric", month:"short", ...(v.slice(0, 4) !== t.slice(0, 4) && {year:"numeric"})});
}
function pickDate(v){ setDate(v); const m = v.slice(0, 7); if (m !== view){ view = m; filter = null; render(); } }   // picking a date shows that month
function drawCal(){
  const today = isoDay(new Date()), sel = $("#qDate").value, pad = new Date(calMonth + "-01T12:00").getDay();
  let cells = "<span></span>".repeat(pad);
  for (let d = 1; d <= daysInMonth(calMonth); d++){
    const v = `${calMonth}-${String(d).padStart(2, "0")}`;
    cells += `<button type="button" data-d="${v}" class="${v === sel ? "sel" : ""} ${v === today ? "today" : ""}" ${v > today ? "disabled" : ""}
      aria-label="${new Date(v + "T12:00").toLocaleDateString("en", {weekday:"long", day:"numeric", month:"long"})}"${v === sel ? ' aria-pressed="true"' : ""}>${d}</button>`;
  }
  $("#cal").innerHTML = `<div class="cal-head"><button type="button" data-step="-1" aria-label="Previous month">${IC.left}</button><span>${monthLabel(calMonth)}</span>
      <button type="button" data-step="1" aria-label="Next month" ${calMonth >= monthKey(new Date()) ? "disabled" : ""}>${IC.right}</button></div>
    <div class="cal-week" aria-hidden="true">${["Su","Mo","Tu","We","Th","Fr","Sa"].map(x => `<span>${x}</span>`).join("")}</div>
    <div class="cal-grid">${cells}</div>
    <div class="cal-foot"><button type="button" class="link" data-d="${today}">Today</button></div>`;
}
function closeCal(){ $("#cal").hidden = true; $("#dateBtn").setAttribute("aria-expanded", "false"); }
$("#dateBtn").onclick = () => {
  if (!$("#cal").hidden) return closeCal();
  calMonth = $("#qDate").value.slice(0, 7); drawCal();
  $("#cal").hidden = false; $("#dateBtn").setAttribute("aria-expanded", "true");
  ($("#cal .sel") || $("#cal .cal-grid button:not([disabled])")).focus();
};
$("#cal").onclick = e => {
  e.stopPropagation();   // the redraw below removes the clicked button, which would look like a click outside
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  if (b.dataset.step){ calMonth = addMonths(calMonth, +b.dataset.step); drawCal(); return; }
  pickDate(b.dataset.d); closeCal(); $("#dateBtn").focus();
};
document.addEventListener("click", e => { if (!e.target.closest(".datepick")) closeCal(); });
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("#cal").hidden){ closeCal(); $("#dateBtn").focus(); } });
$("#nextM").onclick = () => { view = addMonths(view, 1); filter = null; dateForView(); render(); };

/* percentages that always add up to exactly 100 (largest remainder) */
function percents(values){
  const total = values.reduce((a, b) => a + b, 0); if (!total) return values.map(() => 0);
  const raw = values.map(v => v / total * 100), floor = raw.map(Math.floor);
  let left = 100 - floor.reduce((a, b) => a + b, 0);
  raw.map((r, i) => [r - floor[i], i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0){ floor[i]++; left--; } });
  return floor;
}

/* essentials still to come this month: their money is set aside but not spent yet */
const upcoming = () => { const cur = monthKey(new Date()); return data.recurring.filter(r => !r.stopped && r.lastAdded < cur); };
function render(){
  catchUp();   // an essential whose day arrived while the app was open becomes a real expense now
  $("#monthName").textContent = monthLabel(view);
  $("#nextM").disabled = view >= monthKey(new Date());
  const list = data.purchases.filter(p => p.date.startsWith(view));
  const spent = list.reduce((a, p) => a + p.amount, 0);
  const saved = data.savings.filter(s => s.date.startsWith(view)).reduce((a, s) => a + s.amount, 0);
  const soonList = view === monthKey(new Date()) ? upcoming() : [], sum = (a, f) => a.reduce((x, y) => x + f(y), 0);
  /* pockets (stored as data.limits): money set aside for one category. Its purchases and upcoming
     essentials come out of the pocket; anything beyond the pocket comes from free money */
  const pk = pockets().map(([id, amt]) => {
    const used = sum(list.filter(p => p.cat === id), p => p.amount), soon = sum(soonList.filter(r => r.cat === id), r => r.amount);
    return {id, amt, used, soon, over:Math.max(0, used + soon - amt)};
  });
  const inPocket = id => pk.some(x => x.id === id);
  const outside = sum(list.filter(p => !inPocket(p.cat)), p => p.amount) + sum(pk, x => x.over);
  const soon = sum(soonList.filter(r => !inPocket(r.cat)), r => r.amount);
  const flex = sum(list.filter(p => !p.recur && !inPocket(p.cat)), p => p.amount);   // everyday spending from free money, for the forecast
  // in a finished month, money a pocket never used is still yours: only what it actually paid for counts as gone
  drawLeft(outside, saved, flex, list.length, soon, sum(pk, x => view === monthKey(new Date()) ? x.amt : Math.min(x.amt, x.used))); drawPockets(pk); drawDonut(list, spent); drawItems(list); drawGoals(); drawRecurring(); drawGuess(); drawStock(); drawPace(); drawPerf();
}
const pockets = () => Object.entries(data.limits).filter(([id, v]) => v > 0 && cats().some(c => c.id === id));
function drawLeft(spent, saved, flex, count, soon, pocketed){
  const B = data.budget, left = B - pocketed - spent - saved - soon, now = new Date(), isNow = view === monthKey(now);
  const daysIn = new Date(+view.slice(0, 4), +view.slice(5), 0).getDate(), daysLeft = isNow ? daysIn - now.getDate() + 1 : 0;
  const el = $("#leftCard");
  el.classList.toggle("over", B > 0 && left < 0);
  if (!B){ el.innerHTML = `<h2 id="lTitle">This month</h2><div class="big num">${money(spent)} <small>${CURRENCY} spent</small></div>
    <p class="muted">Set a monthly budget to see how much you can still spend.</p><button class="primary" id="setBudget">Set budget</button>`; }
  else {
    const pct = v => Math.max(0, Math.min(100, v / B * 100));
    const pPock = pct(pocketed), pSpent = Math.min(100 - pPock, pct(spent)), pSaved = Math.min(100 - pPock - pSpent, pct(saved)), pSoon = Math.min(100 - pPock - pSpent - pSaved, pct(soon));
    const free = pocketed > 0;
    el.innerHTML = `<h2 id="lTitle">${left >= 0 ? (isNow ? (free ? "Free to spend" : "You can still spend") : (free ? "Free money left over" : "Left over")) : "Over budget by"} <button class="link act" id="setBudget">Budget ${money(B)}</button></h2>
      <div class="big num">${money(Math.abs(left))} <small>${CURRENCY}</small>${left < 0 ? "!" : ""}</div>
      <div class="bar" role="img" aria-label="${Math.round(pPock)}% in pockets, ${Math.round(pSpent)}% spent, ${Math.round(pSaved)}% saved, ${Math.round(pSoon)}% set aside for essentials"><span class="pocketed" style="width:${pPock}%"></span><span style="width:${pSpent}%;background:var(--accent)"></span><span style="width:${pSaved}%;background:var(--good)"></span><span class="soon" style="width:${pSoon}%"></span></div>
      <div class="left-meta">${free ? `<span>In pockets <b class="num">${money(pocketed)}</b></span>` : ""}<span>${free ? "Spent from free money" : "Spent"} <b class="num">${money(spent)}</b></span><span>Put in goals <b class="num">${money(saved)}</b></span>${soon ? `<span>Essentials coming up <b class="num">${money(soon)}</b></span>` : ""}
      ${isNow && left > 0 ? `<span>About <b class="num">${money(Math.floor(left / daysLeft))}</b> a day for ${daysLeft} day${daysLeft === 1 ? "" : "s"}</span>` : ""}</div>
      ${forecast(left, flex, daysIn, isNow)}`;
  }
  if (!isNow && count) el.insertAdjacentHTML("beforeend", `<p style="margin:16px 0 0"><button class="ghost" id="seeRecap">See ${monthLabel(view).split(" ")[0]}'s recap</button></p>`);
  $("#seeRecap") && ($("#seeRecap").onclick = () => recapDialog(view, false));
  $("#setBudget").onclick = budgetDialog;
}
/* "Will I make it?": day-to-day spending pace so far, carried to the end of the month */
function forecast(left, flex, daysIn, isNow){
  const today = new Date().getDate();
  if (!isNow || today < 3 || flex <= 0 || left <= 0) return "";
  const rate = flex / today, end = left - rate * (daysIn - today);
  if (end < 0) return `<p class="forecast bad">At this pace, your money runs out around the <b>${ordinal(Math.min(daysIn, today + Math.floor(left / rate)))}</b>.</p>`;
  return `<p class="forecast">At this pace, you'll finish the month with about <b class="num">${money(Math.round(end))} ${CURRENCY}</b> left.</p>`;
}
/* the pie is a ring seen at a gentle angle. Every slice is a solid piece: a top, an outer wall at the front,
   an inner wall at the back and two cut sides, which only show when the slice is pulled out */
let pieN = 0;
function drawDonut(list, spent){
  const by = {}; list.forEach(p => by[p.cat] = (by[p.cat] || 0) + p.amount);
  const rows = Object.entries(by).sort((a, b) => b[1] - a[1]);
  if (!rows.length){ $("#donut").innerHTML = `<p class="empty">No purchases in ${monthLabel(view)} yet. Add one above and it shows up here.</p>`; return; }
  const pct = percents(rows.map(r => r[1])), uid = ++pieN;
  const cx = 130, cy = 88, R = 100, r = 50, k = .74, D = 12, PI = Math.PI;
  const pt = (a, rad, dy = 0) => `${(cx + rad * Math.cos(a)).toFixed(2)} ${(cy + rad * k * Math.sin(a) + dy).toFixed(2)}`;
  const arc = (a0, a1, rad, dy, back) => { const m = (a0 + a1) / 2, f = back ? 0 : 1;   // split in two, so a whole circle still draws
    return `A ${rad} ${rad * k} 0 0 ${f} ${pt(m, rad, dy)} A ${rad} ${rad * k} 0 0 ${f} ${pt(a1, rad, dy)}`; };
  const wall = (a0, a1, rad) => `M ${pt(a0, rad)} ${arc(a0, a1, rad, 0)} L ${pt(a1, rad, D)} ${arc(a1, a0, rad, D, true)} Z`;
  const cut = a => `M ${pt(a, r)} L ${pt(a, R)} L ${pt(a, R, D)} L ${pt(a, r, D)} Z`;
  const clip = (a0, a1, lo, hi) => { const b0 = Math.max(a0, lo), b1 = Math.min(a1, hi); return b1 > b0 ? [[b0, b1]] : []; };
  const mix = (c, p) => `color-mix(in srgb,${c} ${p}%,#000)`;
  let a = -PI / 2;
  const parts = rows.map(([id, v], i) => {
    const a0 = a, a1 = a + v / spent * 2 * PI, mid = (a0 + a1) / 2, c = cat(id).color; a = a1;
    const top = `M ${pt(a0, R)} ${arc(a0, a1, R, 0)} L ${pt(a1, r)} ${arc(a1, a0, r, 0, true)} Z`;
    const inner = [...clip(a0, a1, -PI / 2, 0), ...clip(a0, a1, PI, 1.5 * PI)].map(([x, y]) => `<path class="wall" d="${wall(x, y, r)}" fill="${mix(c, 66)}"/>`).join("");
    const outer = clip(a0, a1, 0, PI).map(([x, y]) => `<path class="wall" d="${wall(x, y, R)}" fill="url(#pw${uid}-${i})"/>`).join("");
    // a cut side faces the viewer when it points towards the front: the start on the left half, the end on the right half
    const cuts = rows.length < 2 ? "" : [[a0, Math.cos(a0) < 0, 0], [a1, Math.cos(a1) > 0, 1]].filter(x => x[1]).map(([x, , e]) => `<path class="wall cut" data-e="${e}" d="${cut(x)}" fill="${mix(c, 72)}"/>`).join("");
    const cls = `slice${filter && filter !== id ? " dim" : ""}${filter === id ? " hl" : ""}`;
    return {depth:Math.sin(mid), svg:`<g class="${cls}" data-cat="${id}" data-i="${i}" data-d="${Math.sin(mid).toFixed(3)}" style="--ex:${(Math.cos(mid) * 9).toFixed(1)}px;--ey:${(Math.sin(mid) * 9 * k - 5).toFixed(1)}px"><title>${esc(cat(id).name)}</title>
      <defs><linearGradient id="pw${uid}-${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${mix(c, 78)}"/><stop offset="1" stop-color="${mix(c, 60)}"/></linearGradient></defs>
      ${inner}${outer}${cuts}<path class="top" d="${top}" fill="${c}"/></g>`};
  });
  const slices = parts.sort((x, y) => x.depth - y.depth).map(x => x.svg).join("");   // back to front
  $("#donut").innerHTML = `<div class="donut-wrap">
    <svg class="donut" viewBox="0 0 260 210" role="img" aria-label="Spending by category">
      <defs><radialGradient id="pieShine${uid}" cx=".35" cy=".15" r=".85"><stop offset="0" stop-color="#fff" stop-opacity=".25"/><stop offset=".55" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>
      <ellipse cx="${cx}" cy="${cy + D + 6}" rx="${R}" ry="${R * k * .9}" fill="rgba(0,0,0,.3)" style="filter:blur(8px)"/>
      ${slices}
      <path class="pie-shine" d="M ${pt(-PI / 2, R)} ${arc(-PI / 2, 1.5 * PI, R, 0)} L ${pt(1.5 * PI, r)} ${arc(1.5 * PI, -PI / 2, r, 0, true)} Z" fill="url(#pieShine${uid})" pointer-events="none"/>
      <text x="${cx}" y="${cy + R * k + D + 34}" font-size="22" font-weight="500" class="num">${money(spent)} <tspan font-size="13" style="fill:var(--muted)">${CURRENCY} spent</tspan></text></svg>
    <ul class="legend">${rows.map(([id, v], i) => `<li><button data-cat="${id}" class="${filter === id ? "on" : ""}"><i class="dot" style="background:${cat(id).color}"></i><span>${esc(cat(id).name)}</span>${limitCell(id, v)}<span class="pct num">${pct[i]}%</span></button></li>`).join("")}</ul></div>`;
  pieHover(hoverCat);
}
function limitCell(id, v){
  const L = data.limits[id];
  if (!L) return `<span class="num">${money(v)}</span>`;
  return `<span class="num ${v >= L ? "overl" : v >= .8 * L ? "near" : ""}">${money(v)}<span class="lim"> / ${money(L)}</span></span>`;
}
$("#donut").onclick = e => { const id = e.target.closest("[data-cat]")?.dataset.cat; if (!id) return; filter = filter === id ? null : id; render(); };
$("#donut").onmouseover = e => { const id = e.target.closest("[data-cat]")?.dataset.cat; if (id === hoverCat) return; hoverCat = id;
  pieHover(id); };
/* slices never move in the page, so they glide out and back without a jump. A slice's cut sides sit inside the solid ring,
   so they only show while there is a gap: on the lifted slice, and on the neighbours facing it. They fade with the motion */
function pieHover(id){
  const all = [...document.querySelectorAll(".donut .slice")]; if (!all.length) return;
  const n = all.length, at = {}; all.forEach(s => at[s.dataset.i] = s);
  const on = s => s.dataset.cat === id || s.dataset.cat === filter, open = new Set();
  all.forEach(s => { s.classList.toggle("hl", on(s)); if (!on(s)) return;
    const i = +s.dataset.i;
    s.querySelectorAll(".cut").forEach(c => open.add(c));
    at[(i + n - 1) % n]?.querySelectorAll('.cut[data-e="1"]').forEach(c => open.add(c));   // the slice before shows its end side
    at[(i + 1) % n]?.querySelectorAll('.cut[data-e="0"]').forEach(c => open.add(c)); });   // the slice after shows its start side
  document.querySelectorAll(".donut .cut").forEach(c => c.classList.toggle("open", open.has(c)));
}
let hoverCat = null;
$("#donut").onmouseleave = () => { hoverCat = null; pieHover(null); };
$("#clearFilter").onclick = () => { filter = null; render(); };

function drawItems(list){
  $("#clearFilter").hidden = !filter;
  $("#iTitleText").textContent = filter ? cat(filter).name : "Purchases";
  const shown = list.filter(p => !filter || p.cat === filter).sort((a, b) => b.date.localeCompare(a.date) || 0);
  if (!shown.length){ $("#items").innerHTML = `<p class="empty">Nothing here yet.</p>`; return; }
  const days = {}; shown.forEach(p => (days[p.date] ||= []).push(p));
  const today = isoDay(new Date()), yest = isoDay(new Date(Date.now() - 864e5));
  $("#items").innerHTML = Object.entries(days).map(([d, ps]) => `<div class="day">${d === today ? "Today" : d === yest ? "Yesterday" : new Date(d + "T12:00").toLocaleDateString("en", {weekday:"long", day:"numeric", month:"short"})}</div>
    <ul class="items">${ps.slice().reverse().map(p => { const c = cat(p.cat); return `<li class="item" data-id="${p.id}">
      <button class="pill" data-edit="${p.id}" style="--c:${c.color}" aria-label="Category: ${esc(c.name)}. Change"><i class="dot" style="background:${c.color}"></i>${esc(c.name)}</button>
      <span class="txt"><bdi>${esc(p.text)}</bdi>${p.recur ? `<span class="rec-mark" title="Repeats every month">${IC.repeat}monthly</span>` : ""}</span><span class="amt num">${money(p.amount)}</span>
      ${p.recur ? "<span></span>" : `<button class="link rep" data-rep="${p.id}" title="Add this every month" aria-label="Add ${esc(p.text)} every month">${IC.repeat}</button>`}
      <button class="link del" data-del="${p.id}" aria-label="Delete ${esc(p.text)}">${IC.x}</button></li>`; }).join("")}</ul>`).join("");
}
$("#items").onclick = e => {
  const ed = e.target.closest("[data-edit]"), del = e.target.closest("[data-del]"), rp = e.target.closest("[data-rep]");
  if (rp){   // turn an expense you already entered into a monthly essential
    const p = data.purchases.find(x => x.id === rp.dataset.rep);
    const r = {id:uid(), text:p.text, amount:p.amount, cat:p.cat, day:+p.date.slice(8), lastAdded:p.date.slice(0, 7)};
    data.recurring.push(r); p.recur = r.id;
    const added = catchUp(); saveData(); render();
    toast(`${iso(p.text)} will be added every month on the ${ordinal(r.day)}${added.length ? ", starting with this month" : ""}. Change it under Monthly essentials.`, true,
      () => { data.recurring = data.recurring.filter(x => x !== r); data.purchases = data.purchases.filter(x => x === p || x.recur !== r.id); delete p.recur; saveData(); render(); });
    return;
  }
  if (ed){ const p = data.purchases.find(x => x.id === ed.dataset.edit);
    catMenu(ed, id => { p.cat = id; learn(p.text, id); saveData(); render(); toast(`Got it. “${iso(p.text)}” goes to ${cat(id).name} from now on.`, false); }); }
  if (del){ const i = data.purchases.findIndex(x => x.id === del.dataset.del), [p] = data.purchases.splice(i, 1);
    saveData(); render(); toast(`Deleted ${iso(p.text)}`, true, () => { data.purchases.splice(i, 0, p); saveData(); render(); }); }
};

/* ================= the two pages ================= */
let page = "budget";
const TREND = `<svg class="ic up" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/></svg>`;
function drawPageBtn(){
  const b = $("#pageBtn"), perf = page === "perf";
  b.className = "tab-btn" + (perf ? " back" : "");
  b.innerHTML = perf ? `${IC.left}Budget` : `${TREND}Performance${IC.right}`;
  b.setAttribute("aria-label", perf ? "Back to your budget" : "Go to Performance");
  document.querySelectorAll(".page-dots i").forEach((d, i) => d.classList.toggle("on", (i === 1) === perf));
}
function startPage(to){   // everything that changes when the page changes, apart from the slide itself
  const perf = to === "perf"; page = to;
  if (perf){   // the charts grow again each time you open Performance; the other cards are kept current by render()
    for (const k in charts) delete charts[k];
    $("#stockCard").innerHTML = $("#paceCard").innerHTML = "";
    requestAnimationFrame(() => requestAnimationFrame(() => { if (page === "perf"){ drawStock(); drawPace(); } }));
  }
  drawPageBtn();
}
function goPage(to, instant){
  if (to === page && !instant) return;
  try { swipe.stop(); } catch(_){}   // the button takes over from a swipe still moving
  const pages = $("#pages"), perf = to === "perf"; page = to;
  if (perf){   // the charts grow again each time you open Performance; the other cards are kept current by render()
    for (const k in charts) delete charts[k];
    $("#stockCard").innerHTML = $("#paceCard").innerHTML = "";
    // let the slide start first, then build the two charts, so the switch never hitches
    requestAnimationFrame(() => requestAnimationFrame(() => { if (page === "perf"){ drawStock(); drawPace(); } }));
  }
  $("#pagePerf").classList.remove("away"); $("#pageBudget").classList.remove("away");
  pages.style.transition = instant ? "none" : ""; pages.style.transform = "";
  pages.classList.toggle("at-perf", perf);
  if (!instant) scrollTo({top:0, behavior:matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
  clearTimeout(goPage.t); goPage.t = setTimeout(() => $(perf ? "#pageBudget" : "#pagePerf").classList.add("away"), instant ? 0 : 520);
  drawPageBtn();
}
$("#pageBtn").onclick = () => goPage(page === "perf" ? "budget" : "perf");
/* every button sinks the instant you touch it and springs back when you let go. Small buttons sink a bit more
   than wide rows, so they all look like the same push. Uses Web Animations, so the buttons' own hover fades keep working */
(() => {
  if (!Element.prototype.animate) return;
  let held = null;
  const release = () => { if (!held) return; const [el, s, hold] = held; held = null;
    const now = parseFloat(getComputedStyle(el).transform.split("(")[1]) || s;   // spring back from wherever the press got to
    hold.cancel(); el.animate([{transform:`scale(${now})`}, {transform:"scale(1)"}], {duration:380, easing:"cubic-bezier(.3,1.45,.5,1)"}); };
  document.addEventListener("pointerdown", e => {
    if (calm() || e.button > 0) return;
    const el = e.target.closest("button:not(:disabled)"); if (!el || el.closest(".pad")) return;   // the PIN pad already has its own press
    const w = el.offsetWidth, s = 1 - Math.min(.05, 4 / Math.max(w, 1));
    release(); held = [el, s, el.animate([{transform:"scale(1)"}, {transform:`scale(${s})`}], {duration:90, easing:"ease-out", fill:"forwards"})];
  }, {passive:true});
  ["pointerup", "pointercancel", "dragstart"].forEach(t => document.addEventListener(t, release, {passive:true}));
  document.addEventListener("pointerout", e => { if (held && e.target === held[0] && !held[0].contains(e.relatedTarget)) release(); }, {passive:true});
})();
/* on a phone: swipe left for Performance, right to come back.
   The pages stay glued to your finger, the speed you let go at decides where they land (not only the distance),
   that speed carries into the slide, and you can catch the pages again while they're still moving. */
const swipe = (() => {
  const pages = $("#pages"), W = () => $("#pager").clientWidth;
  // a spring in Apple's terms: damping 1 = settles without bounce, response = how quickly it gets there (seconds)
  const sp = {x:0, v:0, to:0, damping:1, response:.38, raf:0, done:null};
  const set = x => { sp.x = x; pages.style.transform = `translateX(${x}px)`; };
  const step = last => now => {
    const dt = Math.min(.032, (now - last) / 1000), k = (2 * Math.PI / sp.response) ** 2, c = 4 * Math.PI * sp.damping / sp.response;
    for (let i = 0; i < 4; i++){ sp.v += (-k * (sp.x - sp.to) - c * sp.v) * dt / 4; sp.x += sp.v * dt / 4; }
    set(sp.x);
    if (Math.abs(sp.v) < 4 && Math.abs(sp.x - sp.to) < .5){ sp.raf = 0; const d = sp.done; sp.done = null; d && d(); return; }
    sp.raf = requestAnimationFrame(step(now));
  };
  const stop = () => { cancelAnimationFrame(sp.raf); sp.raf = 0; sp.done = null; };
  const go = (to, v, done) => { stop(); sp.to = to; sp.v = v; sp.done = done; sp.damping = Math.abs(v) > 700 ? .86 : 1;   // a real flick gets a hint of bounce
    sp.raf = requestAnimationFrame(t => { sp.raf = requestAnimationFrame(step(t)); }); };
  const now = () => { const m = getComputedStyle(pages).transform; return m && m !== "none" ? new DOMMatrixReadOnly(m).m41 : 0; };   // where the pages are on screen right now
  const rubber = (o, d) => o * d * .55 / (d + .55 * Math.abs(o));   // the further past the end, the less it follows
  let x0 = 0, y0 = 0, base = 0, mode = "", hist = [];
  $("#pager").addEventListener("touchstart", e => {
    if (e.touches.length !== 1 || e.target.closest("input, .cal, .menu, dialog")) return mode = "off";
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; mode = ""; hist = [];
    if (sp.raf){ stop(); base = sp.x; mode = "x"; hist = [[x0, performance.now()]]; }   // caught mid-slide: hold it right where it is
  }, {passive:true});
  $("#pager").addEventListener("touchmove", e => {
    if (mode === "off") return;
    const cx = e.touches[0].clientX, mx = cx - x0, my = e.touches[0].clientY - y0;
    if (!mode){ if (Math.abs(mx) < 10 && Math.abs(my) < 10) return;
      mode = Math.abs(mx) > Math.abs(my) * 1.2 ? "x" : "off"; if (mode !== "x") return;
      clearTimeout(goPage.t); $("#pagePerf").classList.remove("away"); $("#pageBudget").classList.remove("away");
      base = now() - mx + (mx > 0 ? 10 : -10);   // start from where the pages really are, without a jump past the 10px threshold
      pages.style.transition = "none"; }
    if (mode !== "x") return;
    const t = performance.now(); hist.push([cx, t]); hist = hist.filter(h => t - h[1] < 100);
    let off = base + mx; const min = -W();
    if (off > 0) off = rubber(off, W()); else if (off < min) off = min + rubber(off - min, W());
    set(off);
  }, {passive:true});
  const end = () => {
    if (mode !== "x") return; mode = "";
    const a = hist[0], b = hist[hist.length - 1], v = a && b && b[1] > a[1] ? (b[0] - a[0]) / (b[1] - a[1]) * 1000 : 0;
    const land = sp.x + (v / 1000) * .998 / (1 - .998);   // Apple's momentum projection: where this flick would coast to
    const to = Math.abs(land) < Math.abs(land + W()) ? "budget" : "perf";
    if (to !== page) startPage(to);
    go(to === "perf" ? -W() : 0, v, () => { pages.style.transition = "none"; pages.style.transform = ""; pages.classList.toggle("at-perf", page === "perf");
      requestAnimationFrame(() => pages.style.transition = ""); $(page === "perf" ? "#pageBudget" : "#pagePerf").classList.add("away"); });
  };
  $("#pager").addEventListener("touchend", end); $("#pager").addEventListener("touchcancel", end);
  // the button takes over from a swipe in progress: the CSS slide starts from where the pages are
  return {stop:() => { if (sp.raf){ const x = sp.x; stop(); pages.style.transition = "none"; pages.style.transform = `translateX(${x}px)`; pages.offsetWidth; } }};
})();

/* ================= stock-style charts ================= */
/* a smooth line through the points (Catmull-Rom turned into curves) */
function smoothPath(pts){
  let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++){
    const [x0, y0] = pts[i - 1] || pts[i], [x1, y1] = pts[i], [x2, y2] = pts[i + 1], [x3, y3] = pts[i + 2] || pts[i + 1];
    d += ` C ${(x1 + (x2 - x0) / 6).toFixed(1)} ${(y1 + (y2 - y0) / 6).toFixed(1)} ${(x2 - (x3 - x1) / 6).toFixed(1)} ${(y2 - (y3 - y1) / 6).toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  }
  return d;
}
const charts = {};   // what each chart shows right now, so a change can glide instead of jumping
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
/* a chart starts flat on the bottom and grows into place the first time it's on screen */
const chartSeen = "IntersectionObserver" in window ? new IntersectionObserver(es => es.forEach(e => {
  const c = charts[e.target.id]; if (e.isIntersecting && c?.waiting){ c.waiting = false; c.play(); }
}), {threshold:.3}) : null;
function lineChart(host, {series, ref, color, label, key, marks = []}){
  const st = charts[host.id] ||= {};
  const W = Math.max(280, Math.round(host.clientWidth || 560)), H = 210, P = {l:8, r:52, t:16, b:24}, B = H - P.b;
  const same = st.ys && st.ys.length === series.length && st.W === W;
  if (st.key === key && st.W === W) return;
  st.key = key; st.W = W;
  const all = series.concat(ref || []), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * .12 || 10;
  const n = Math.max(series.length, ref ? ref.length : 0) - 1;
  const X = i => P.l + i / n * (W - P.l - P.r), Y = y => P.t + (1 - (y - lo + pad) / (hi - lo + 2 * pad)) * (B - P.t);
  const target = series.map(Y), gid = host.id + "g";
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">
    <defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" style="stop-color:${color};stop-opacity:.32"/><stop offset="1" style="stop-color:${color};stop-opacity:0"/></linearGradient></defs>
    <g class="grid">${[0, .5, 1].map(f => { const t = lo - pad + f * (hi - lo + 2 * pad); return `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${W - P.r + 8}" y="${Y(t) + 4}" class="num">${money(Math.round(t))}</text>`; }).join("")}</g>
    ${ref ? `<path d="${smoothPath(ref.map((y, i) => [X(i), Y(y)]))}" fill="none" style="stroke:var(--faint)" stroke-width="1.5" stroke-dasharray="4 5"/>` : ""}
    <path class="area" fill="url(#${gid})"/>
    <path class="ln" style="stroke:${color}"/><path class="ln-glow" style="stroke:${color};filter:drop-shadow(0 0 6px ${color})"/>
    <g class="marks">${marks.map(() => `<circle r="3.5" style="fill:var(--danger);stroke:var(--surface)" stroke-width="1.5"/>`).join("")}</g>
    <g class="end"><circle class="ping" r="5" style="fill:${color}"/><circle r="4.5" style="fill:${color};stroke:var(--surface)" stroke-width="2"/></g>
    <g class="cross"><line class="cl" y1="${P.t}" y2="${B}" style="stroke:var(--muted)" stroke-dasharray="3 4"/><circle class="cd" r="5" style="fill:${color};stroke:var(--surface)" stroke-width="2"/></g></svg>
    <div class="tip"></div>`;
  const svg = host.querySelector("svg"), dots = [...svg.querySelectorAll(".marks circle")], line = svg.querySelector(".ln"), area = svg.querySelector(".area"), end = svg.querySelector(".end"), last = series.length - 1;
  const glow = svg.querySelector(".ln-glow");
  const draw = (ys, still) => { const d = smoothPath(ys.map((y, i) => [X(i), y]));
    line.setAttribute("d", d); glow.classList.toggle("on", !!still); if (still) glow.setAttribute("d", d); area.setAttribute("d", `${d} L ${X(last)} ${B} L ${X(0)} ${B} Z`);
    end.setAttribute("transform", `translate(${X(last)} ${ys[last]})`);
    dots.forEach((c, j) => { c.setAttribute("cx", X(marks[j])); c.setAttribute("cy", ys[marks[j]]); }); st.ys = ys; };
  const from = same ? st.ys.slice() : target.map(() => B);
  st.play = () => {   // each point rises in turn from left to right, then settles
    cancelAnimationFrame(st.raf);
    const t0 = performance.now(), dur = same ? 700 : 1400, wave = same ? 0 : 500;
    const step = t => { let done = true;
      const ys = target.map((y, i) => { const p = Math.min(1, Math.max(0, (t - t0 - i / Math.max(1, last) * wave) / (dur - wave)));
        if (p < 1) done = false; return from[i] + (y - from[i]) * (1 - Math.pow(1 - p, 3)); });
      draw(ys, done); if (!done) st.raf = requestAnimationFrame(step); };
    st.raf = requestAnimationFrame(step);
  };
  if (calm() || st.instant){ st.instant = false; draw(target, true); }
  else if (same || !chartSeen){ draw(from); st.play(); }
  else { draw(from); st.waiting = true; chartSeen.unobserve(host); chartSeen.observe(host); }
  const tip = host.querySelector(".tip"), cl = svg.querySelector(".cl"), cd = svg.querySelector(".cd");
  host.onmousemove = e => { const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * W;
    const i = Math.max(0, Math.min(last, Math.round((x - P.l) / (W - P.l - P.r) * n))), px = X(i), py = st.ys[i];
    cl.setAttribute("x1", px); cl.setAttribute("x2", px); cd.setAttribute("cx", px); cd.setAttribute("cy", py);
    tip.style.left = px / W * 100 + "%"; tip.style.top = py / H * b.height + "px"; tip.innerHTML = label(i); };
}
let resizeT; addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(() => { if (!me) return; for (const k in charts) charts[k].instant = true; render(); }, 150); });
/* numbers count up to their new value */
function countTo(el, to, suffix = ""){
  if (!el) return;
  const from = el._v ?? 0; el._v = to;
  if (calm()) return el.innerHTML = money(Math.round(to)) + suffix;
  const t0 = performance.now(), sign = v => v < 0 ? "−" : "";
  let shown;
  const step = t => { const p = Math.min(1, (t - t0) / 1100), v = Math.round(from + (to - from) * (1 - Math.pow(1 - p, 3)));
    if (v !== shown){ shown = v; el.innerHTML = sign(v) + money(Math.abs(v)) + suffix; } if (p < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
const ARROW = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>`;

/* Overspending is money a pocket didn't have. You can't spend more than all your money, but when the food pocket
   is empty on the 20th and lunch still costs 25, that 25 comes out of the free money: that part is overspent.
   Returns {date: [{cat, over}]} */
function overspends(){
  const used = {}, out = {};
  [...data.purchases].sort((a, b) => a.date.localeCompare(b.date)).forEach(p => {
    const L = data.limits[p.cat]; if (!(L > 0)) return;
    const k = p.cat + p.date.slice(0, 7), before = used[k] || 0, after = used[k] = before + p.amount;
    const over = after - Math.max(L, before);
    if (over > 0) (out[p.date] ||= []).push({cat:p.cat, over});
  });
  return out;
}

/* "You are the stock": every day you earn your daily amount (budget ÷ days in the month) and spend what you bought.
   Quiet days push the line up, big purchases dip it */
let stockRange = 180;
function drawStock(){
  const el = $("#stockCard");
  if (!data.budget || !data.purchases.length){
    delete charts.stockChart;
    el.innerHTML = `<h2 id="sTitle">Money kept</h2><p class="empty">${!data.budget ? "Set a monthly budget and this becomes your own stock chart. Quiet days push it up, big purchases dip it." : "Add a few purchases and your line starts here."}</p>`;
    return;
  }
  const today = isoDay(new Date()), byDay = {};
  let first = today; data.purchases.forEach(p => { byDay[p.date] = (byDay[p.date] || 0) + p.amount; if (p.date < first) first = p.date; });
  const days = []; let v = 0;
  for (let d = new Date(first + "T12:00"); isoDay(d) <= today; d.setDate(d.getDate() + 1)){
    const k = isoDay(d), allow = data.budget / daysInMonth(k.slice(0, 7)), spent = byDay[k] || 0;
    v += allow - spent; days.push({k, allow, spent, v});
  }
  if (days.length < 2) days.unshift({k:"", allow:0, spent:0, v:0});
  const ranges = [[30, "1M"], [90, "3M"], [180, "6M"], [99999, "All"]].filter(([r], i, a) => r < days.length || r === 99999);
  if (!ranges.some(([r]) => r === stockRange)) stockRange = 99999;
  const s = days.slice(-Math.min(stockRange, days.length)), a = s[0].v, z = s.at(-1).v, good = z >= a;
  const top = Math.max(...days.map(d => d.v)), newHigh = days.length > 7 && z > 0 && z >= top - .5;
  // the little scoreboard
  const months = {}; days.forEach(d => { if (d.k) months[d.k.slice(0, 7)] = (months[d.k.slice(0, 7)] || 0) + d.allow - d.spent; });
  const best = Object.entries(months).sort((x, y) => y[1] - x[1])[0];
  const cur = monthKey(new Date()), os = overspends(), osSum = k => (os[k] || []).reduce((t, x) => t + x.over, 0);
  const overNow = days.filter(d => d.k.startsWith(cur)).reduce((t, d) => t + osSum(d.k), 0);
  let run = 0, longest = 0; days.forEach(d => { if (!d.k) return; run = os[d.k] ? 0 : run + 1; longest = Math.max(longest, run); });   // run ends as the current streak
  const tag = [...(me.name.replace(/[^\p{L}\p{N}]+/gu, "") || me.name)].slice(0, 4).join("").toUpperCase();
  const span = stockRange >= days.length ? "since you started" : stockRange === 30 ? "in the last month" : `in ${stockRange / 30} months`;
  if (!el.querySelector("#keptBig")) el.innerHTML = `<h2 id="sTitle">Money kept <span class="tick">${esc(tag)}</span><span id="highBadge"></span><span class="ranges" id="ranges"></span></h2>
    <div class="price"><span class="big num" id="keptBig">0</span><span class="chg" id="keptChg"></span></div>
    <div class="chart" id="stockChart"></div><div class="stats" id="stockStats"></div>`;
  $("#ranges").innerHTML = ranges.map(([r, l]) => `<button data-r="${r}" class="${r === stockRange ? "on" : ""}">${l}</button>`).join("");
  $("#highBadge").innerHTML = newHigh ? `<span class="badge">New high!</span>` : "";
  countTo($("#keptBig"), z, ` <small>${CURRENCY}</small>`);
  $("#keptChg").className = "chg " + (good ? "up" : "down");
  $("#keptChg").innerHTML = `${ARROW}<span class="num">${good ? "+" : "−"}${money(Math.round(Math.abs(z - a)))}${Math.abs(a) >= 200 ? ` (${Math.abs((z - a) / a * 100).toFixed(1)}%)` : ""} ${span}</span>`;
  $("#stockStats").innerHTML = `<div><span>Best month</span><b class="num">${best ? `${best[1] >= 0 ? "+" : "−"}${money(Math.round(Math.abs(best[1])))}` : "–"}</b> <span style="display:inline">${best ? monthLabel(best[0]).split(" ")[0] : ""}</span></div>
    <div><span>Overspent this month</span><b class="num${overNow ? " over-glow" : ""}" style="${overNow ? "color:var(--danger)" : ""}">${overNow ? `${money(Math.round(overNow))} ${CURRENCY}!` : "Nothing"}</b></div>
    <div><span>Days without overspending</span><b class="num">${run} day${run === 1 ? "" : "s"}</b>${longest > run ? ` <span style="display:inline">best ${longest}</span>` : run > 6 ? ` <span style="display:inline;color:var(--good)">best yet</span>` : ""}</div>`;
  const marks = s.map((d, i) => os[d.k] ? i : -1).filter(i => i >= 0);   // a small red dot on each day a pocket ran dry
  lineChart($("#stockChart"), {series:s.map(d => d.v), marks, color:good ? "var(--good)" : "var(--warn)", key:stockRange + "|" + s.map(d => Math.round(d.v)).join(",") + "|" + marks.join(","),
    label:i => s[i].k ? `${new Date(s[i].k + "T12:00").toLocaleDateString("en", {day:"numeric", month:"short"})}<br><b class="num">${money(Math.round(s[i].v))} ${CURRENCY}</b> · spent ${money(s[i].spent)}`
      + (os[s[i].k] || []).map(x => `<br><span class="over-glow" style="color:var(--danger)">${esc(cat(x.cat).name)} pocket was empty: ${money(Math.round(x.over))} from free money!</span>`).join("") : "Start"});
}
$("#stockCard").onclick = e => { const b = e.target.closest("[data-r]"); if (!b) return; stockRange = +b.dataset.r; drawStock(); };

/* this month vs an even pace through the budget */
function drawPace(){
  const el = $("#paceCard"), cur = monthKey(new Date()), dim = daysInMonth(view), upto = view === cur ? new Date().getDate() : view < cur ? dim : 0;
  if (!data.budget || !upto){ el.hidden = true; delete charts.paceChart; return; }
  el.hidden = false;
  const byDay = Array(dim).fill(0); data.purchases.filter(p => p.date.startsWith(view)).forEach(p => byDay[+p.date.slice(8) - 1] += p.amount);
  let c = 0; const spent = [0, ...byDay.slice(0, upto).map(x => c += x)], recs = data.recurring || [], fixed = recs.reduce((a, r) => a + r.amount, 0),
    // fair pace: monthly essentials count on the day they're due, the rest of the budget spreads evenly
    pace = Array.from({length:dim + 1}, (_, i) => recs.reduce((a, r) => a + (i >= Math.min(r.day, dim) ? r.amount : 0), 0) + Math.max(0, data.budget - fixed) / dim * i);
  const diff = pace[upto] - c, ok = diff >= 0, mName = monthLabel(view).split(" ")[0];
  if (!el.querySelector("#paceAmt")) el.innerHTML = `<h2 id="paceTitle"></h2>
    <div class="pace-head"><b class="num" id="paceAmt">0</b><span class="chg" id="paceChg"></span></div>
    <div class="chart" id="paceChart"></div>
    <div class="chart-legend"><span><i style="background:var(--glow)"></i>What you've spent</span><span><i style="background:var(--faint)"></i>Even pace for your budget</span></div>`;
  $("#paceTitle").textContent = view === cur ? `${mName} so far` : `${mName} against your pace`;
  countTo($("#paceAmt"), Math.abs(diff), ` ${CURRENCY}`);
  $("#paceChg").className = "chg " + (ok ? "up" : "down");
  $("#paceChg").innerHTML = `${ARROW}${ok ? "under pace" : "over pace"}`;
  lineChart($("#paceChart"), {series:spent, ref:pace, color:"var(--glow)", key:view + "|" + spent.map(Math.round).join(","),
    label:i => i ? `${mName} ${i}<br><b class="num">${money(Math.round(spent[i]))} ${CURRENCY}</b> · pace ${money(Math.round(pace[i]))}` : `${mName} starts`});
}

/* ================= Performance: report, calendar, forecast, records, achievements, movers ================= */
const monthsBetween = (a, b) => (+b.slice(0, 4) - +a.slice(0, 4)) * 12 + (+b.slice(5) - +a.slice(5));
const shortMonth = m => new Date(m + "-15T12:00").toLocaleDateString("en", {month:"short"});
const shortDay = k => new Date(k + "T12:00").toLocaleDateString("en", {day:"numeric", month:"short"});
/* everything the Performance cards share, worked out once per draw */
function perfContext(){
  const os = overspends(), cur = monthKey(new Date()), today = isoDay(new Date());
  const firstDay = data.purchases.reduce((a, p) => p.date < a ? p.date : a, today);
  const months = []; if (data.purchases.length) for (let m = firstDay.slice(0, 7); m < cur; m = addMonths(m, 1)) months.push(m);
  const facts = {};
  const factsFor = m => facts[m] ||= (() => {
    const list = data.purchases.filter(p => p.date.startsWith(m)), byCat = {};
    list.forEach(p => byCat[p.cat] = (byCat[p.cat] || 0) + p.amount);
    const spent = list.reduce((a, p) => a + p.amount, 0), saved = data.savings.filter(x => x.date.startsWith(m)).reduce((a, x) => a + x.amount, 0);
    let over = 0; for (const [d, l] of Object.entries(os)) if (d.startsWith(m)) over += l.reduce((a, x) => a + x.over, 0);
    return {m, list, byCat, spent, saved, over, kept:(data.budget || 0) - spent};
  })();
  // every finished month gets a report: what you kept, against the average of the three months before it
  const reports = {};
  months.forEach((m, i) => { const F = factsFor(m), prev = months.slice(Math.max(0, i - 3), i).map(factsFor);
    const est = prev.length ? prev.reduce((a, x) => a + x.kept, 0) / prev.length : 0;
    reports[m] = {F, est, n:prev.length, beat:F.kept >= est}; });
  // the same day-by-day line as Money kept, for streaks and the running total
  const byDay = {}; data.purchases.forEach(p => byDay[p.date] = (byDay[p.date] || 0) + p.amount);
  let v = 0, run = 0, longest = 0, longestEnd = null;
  if (data.purchases.length) for (let d = new Date(firstDay + "T12:00"); isoDay(d) <= today; d.setDate(d.getDate() + 1)){
    const k = isoDay(d); v += (data.budget || 0) / daysInMonth(k.slice(0, 7)) - (byDay[k] || 0);
    run = os[k] ? 0 : run + 1; if (run > longest){ longest = run; longestEnd = k; } }
  return {os, cur, today, firstDay, months, factsFor, reports, byDay, kept:v, run, longest, longestEnd};
}
function drawPerf(){ if (!me) return; const P = perfContext(); drawReport(P); drawHeat(P); drawForecast(P); drawBadges(P); drawRecords(P); drawMovers(P); }

/* ---- the monthly report: a month gets a proper ending, like a company's quarterly results ---- */
let reportMonth = null;
function drawReport(P){
  const el = $("#reportCard");
  if (!data.budget || !P.months.length){ el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  const months = P.months, m = months.includes(reportMonth) ? reportMonth : months.includes(view) ? view : months.at(-1);
  const R = P.reports[m], F = R.F, i = months.indexOf(m), last = i ? P.factsFor(months[i - 1]) : null;
  const name = monthLabel(m).split(" ")[0], lastName = last ? monthLabel(months[i - 1]).split(" ")[0] : "";
  let bestCat = null;   // the category that dropped the most since the month before
  if (last) for (const id in last.byCat){ const d = last.byCat[id] - (F.byCat[id] || 0); if (d > 0 && (!bestCat || d > bestCat.d)) bestCat = {id, d, pct:Math.round(d / last.byCat[id] * 100)}; }
  const big = F.list.filter(p => !p.recur).reduce((a, p) => !a || p.amount > a.amount ? p : a, null), diff = last ? F.kept - last.kept : 0;
  el.innerHTML = `<h2 id="repTitle">${name} report <span class="stamp ${R.beat ? "beat" : "missed"}">${R.beat ? "Beat" : "Missed"}</span></h2>
    <div class="price"><span class="big num" id="repBig">0</span>${last ? `<span class="chg ${diff >= 0 ? "up" : "down"}">${ARROW}<span class="num">${diff >= 0 ? "+" : "−"}${money(Math.round(Math.abs(diff)))} vs ${lastName}</span></span>` : ""}</div>
    <p class="rep-line">${R.n ? `${R.beat ? "Beat" : "Missed"} your ${R.n === 1 ? "last month" : `${R.n}-month average`} of <b class="num">${money(Math.round(R.est))} ${CURRENCY}</b> by <b class="num">${money(Math.round(Math.abs(F.kept - R.est)))}</b>` : "Your first month in the app. Every report after this one is measured against how you did before."}</p>
    <div class="stats">
      <div><span>Spent</span><b class="num">${money(Math.round(F.spent))}</b> <span style="display:inline">of ${money(data.budget)}</span></div>
      <div><span>Put in goals</span><b class="num">${money(F.saved)}</b></div>
      <div><span>Overspent</span><b class="num${F.over ? " over-glow" : ""}" style="${F.over ? "color:var(--danger)" : ""}">${F.over ? `${money(Math.round(F.over))} ${CURRENCY}!` : "Nothing"}</b></div>
      ${bestCat ? `<div><span>Best category</span><b>${esc(cat(bestCat.id).name)}</b> <span style="display:inline">${bestCat.pct}% under ${lastName}</span></div>` : ""}
      ${big ? `<div><span>Biggest purchase</span><b dir="auto">${esc(big.text)}</b> <span style="display:inline" class="num">${money(big.amount)}</span></div>` : ""}
    </div>
    ${months.length > 1 ? `<div class="rep-months" aria-label="Past reports">${months.slice(-12).map(x => `<button data-rep="${x}" class="${x === m ? "on" : ""}" aria-label="${monthLabel(x)}: ${P.reports[x].beat ? "beat" : "missed"}"><i class="${P.reports[x].beat ? "beat" : "missed"}"></i>${shortMonth(x)}</button>`).join("")}</div>` : ""}`;
  countTo($("#repBig"), F.kept, ` <small>${CURRENCY} kept</small>`);
}
$("#reportCard").onclick = e => { const b = e.target.closest("[data-rep]"); if (!b) return; reportMonth = b.dataset.rep; drawReport(perfContext()); };

/* ---- spending calendar: quiet days stay dark, heavy days burn ember ---- */
let heatDay = null;
function drawHeat(P){
  const el = $("#calCard"), m = view, dim = daysInMonth(m), pad = new Date(m + "-01T12:00").getDay(), day = d => `${m}-${String(d).padStart(2, "0")}`;
  const by = Array(dim + 1).fill(0), daily = Array(dim + 1).fill(0);
  data.purchases.filter(p => p.date.startsWith(m)).forEach(p => { const d = +p.date.slice(8); by[d] += p.amount; if (!p.recur) daily[d] += p.amount; });
  // the scale tops out at your busiest everyday day, so rent day doesn't make every other day look empty
  const cap = Math.max(1, ...daily.slice(1));
  const lvl = d => by[d] ? Math.max(1, Math.min(4, Math.ceil(Math.min(by[d], cap) / cap * 4))) : 0;
  const upto = m < P.cur ? dim : m === P.cur ? new Date().getDate() : 0;
  const wd = Array(7).fill(0), wn = Array(7).fill(0);
  for (let d = 1; d <= upto; d++){ const w = (pad + d - 1) % 7; wd[w] += daily[d]; wn[w]++; }
  const avg = wd.map((x, i) => wn[i] ? x / wn[i] : 0), top = avg.indexOf(Math.max(...avg));
  const WD = ["Sundays", "Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays"];
  if (heatDay && !heatDay.startsWith(m)) heatDay = null;
  const sel = heatDay || (m === P.cur ? P.today : null);
  el.innerHTML = `<h2 id="calTitle">${monthLabel(m).split(" ")[0]} by day</h2>
    <div class="heat">${"SMTWTFS".split("").map(x => `<span class="wd" aria-hidden="true">${x}</span>`).join("")}${"<span></span>".repeat(pad)}${Array.from({length:dim}, (_, i) => {
      const d = i + 1, k = day(d), fut = d > upto;
      return `<button data-day="${k}" style="--i:${i}" class="l${lvl(d)}${k === P.today ? " today" : ""}${k === sel ? " sel" : ""}${fut ? " future" : ""}"${fut ? " disabled" : ""} aria-label="${shortDay(k)}: ${money(Math.round(by[d]))} ${CURRENCY}${P.os[k] ? ", a pocket ran dry" : ""}"><span>${d}</span>${by[d] ? `<span class="amt num">${money(Math.round(by[d]))}</span>` : ""}${P.os[k] ? `<i class="dry"></i>` : ""}</button>`; }).join("")}</div>
    <div class="heat-legend">Less <i class="l0"></i><i class="l1"></i><i class="l2"></i><i class="l3"></i><i class="l4"></i> More<span class="dry-key"><i class="dry"></i>Pocket ran dry</span></div>
    ${upto >= 7 && avg[top] > 0 ? `<p class="insight">${WD[top]} cost you the most: about <b class="num">${money(Math.round(avg[top]))} ${CURRENCY}</b> a day</p>` : ""}
    <div class="day-detail" id="dayDetail"></div>`;
  heatDetail(sel, P);
}
function heatDetail(k, P){
  const box = $("#dayDetail"); if (!box) return;
  if (!k){ box.innerHTML = `<p class="muted" style="margin:0;font-size:14px;text-align:center">Tap a day to see what you bought.</p>`; return; }
  const list = data.purchases.filter(p => p.date === k), tot = list.reduce((a, p) => a + p.amount, 0);
  box.innerHTML = `<h3><span>${new Date(k + "T12:00").toLocaleDateString("en", {weekday:"long", day:"numeric", month:"long"})}</span><span class="num">${money(tot)} ${CURRENCY}</span></h3>
    ${list.length ? `<ul>${list.map(p => `<li><span><i class="dot" style="background:${cat(p.cat).color}"></i><span dir="auto">${esc(p.text)}</span></span><span class="num">${money(p.amount)}</span></li>`).join("")}</ul>` : `<p class="muted" style="margin:0;font-size:14px">Nothing bought. A quiet day.</p>`}
    ${(P.os[k] || []).map(x => `<p class="over-glow" style="color:var(--danger);margin:8px 0 0;font-size:14px">${esc(cat(x.cat).name)} pocket was empty: ${money(Math.round(x.over))} from free money!</p>`).join("")}`;
}
$("#calCard").onclick = e => { const b = e.target.closest("[data-day]"); if (!b || b.disabled) return; heatDay = b.dataset.day;
  document.querySelectorAll("#calCard .heat .sel").forEach(x => x.classList.remove("sel")); b.classList.add("sel"); heatDetail(heatDay, perfContext()); };

/* ---- goal forecast: at your recent pace, which month you get there ---- */
function drawForecast(P){
  const el = $("#forecastCard"), cur = P.cur;
  if (!data.goals.length){ el.innerHTML = `<h2 id="fcTitle">Goal forecast</h2><p class="empty">Add a savings goal on the Budget page and this shows when you'll reach it.</p>`; return; }
  el.innerHTML = `<h2 id="fcTitle">Goal forecast</h2>` + data.goals.map(g => {
    const mine = data.savings.filter(x => x.goal === g.id).sort((a, b) => a.date.localeCompare(b.date)), s = mine.reduce((a, x) => a + x.amount, 0), t = g.target;
    const head = `<div class="fc-top"><b dir="auto">${esc(g.name)}</b><span class="muted num">${money(s)} / ${money(t)} ${CURRENCY}</span></div>`;
    if (s >= t){ let c = 0; const when = mine.find(x => (c += x.amount) >= t); return `<div class="fc">${head}<p><span class="stamp beat">Reached!</span> You got there in ${monthLabel(when.date.slice(0, 7))}.</p></div>`; }
    if (!mine.length) return `<div class="fc">${head}<p class="muted">Put some money in and the forecast shows up here.</p></div>`;
    const start = mine[0].date.slice(0, 7), win = monthsBetween(start, cur) >= 2 ? addMonths(cur, -2) : start;   // the pace of the last three months
    const rate = mine.filter(x => x.date.slice(0, 7) >= win).reduce((a, x) => a + x.amount, 0) / (monthsBetween(win, cur) + 1);
    if (!(rate > 0)) return `<div class="fc">${head}<p class="muted">Nothing added in the last three months, so there's no pace to forecast from yet.</p></div>`;
    const need = Math.ceil((t - s) / rate), eta = addMonths(cur, need), faster = Math.ceil((t - s) / (rate + 100)), eta2 = addMonths(cur, faster);
    // what you've put in so far, then a dotted line up to the month you get there
    // drawn at the card's real width, so the text stays readable on a phone
    const W = Math.round(Math.min(560, Math.max(280, (el.clientWidth || 600) - 40))), H = 150, L = 8, RT = W < 400 ? 56 : 84, T = 18, B = H - 28, ci = monthsBetween(start, cur), N = monthsBetween(start, eta) + 1;
    const X = i => L + i / N * (W - L - RT), Y = v => T + (1 - v / t) * (B - T);
    let c = 0; const pts = [[X(0), Y(0)]];
    for (let i = 0; i <= ci; i++){ const mk = addMonths(start, i); c += mine.filter(x => x.date.startsWith(mk)).reduce((a, x) => a + x.amount, 0); pts.push([X(i + 1), Y(c)]); }
    const f = n => n.toFixed(1), act = "M " + pts.map(([x, y]) => `${f(x)} ${f(y)}`).join(" L "), [ex, ey] = pts.at(-1);
    return `<div class="fc">${head}
      <svg viewBox="0 0 ${W} ${H}" aria-hidden="true">
        <line class="goal-line" x1="${L}" x2="${f(X(N))}" y1="${f(Y(t))}" y2="${f(Y(t))}"/><text x="${f(X(N) + 10)}" y="${f(Y(t) + 4)}">${money(t)}</text>
        <line class="base" x1="${L}" x2="${f(X(N))}" y1="${B}" y2="${B}"/>
        <path class="proj" d="M ${f(ex)} ${f(ey)} L ${f(X(N))} ${f(Y(t))}"/>
        <path class="act" pathLength="1" d="${act}"/>
        <circle class="now" cx="${f(ex)}" cy="${f(ey)}" r="4"/>
        <circle class="eta" cx="${f(X(N))}" cy="${f(Y(t))}" r="5"/>
        <text x="${L}" y="${H - 8}">${shortMonth(start)}</text>
        <text class="eta-l" x="${f(X(N))}" y="${H - 8}" text-anchor="middle">${shortMonth(eta)} ${eta.slice(0, 4)}</text>
      </svg>
      <p>At about <b class="num">${money(Math.round(rate))} ${CURRENCY}</b> a month, you'll have it in <b>${monthLabel(eta)}</b>.</p>
      ${faster < need ? `<p class="muted">Put in 100 more a month and it's ${monthLabel(eta2)}.</p>` : ""}</div>`;
  }).join("");
}

/* ---- records: personal bests ---- */
function drawRecords(P){
  const el = $("#recordsCard");
  if (!data.purchases.length){ el.innerHTML = `<h2 id="recTitle">Records</h2><p class="empty">Your personal bests show up here once you've logged a few purchases.</p>`; return; }
  const fresh = k => k && (new Date(P.today + "T12:00") - new Date(k + "T12:00")) / 864e5 <= 30;   // set in the last month
  const everyday = data.purchases.filter(p => !p.recur);   // rent and the other monthly essentials aren't records
  const big = everyday.reduce((a, p) => !a || p.amount > a.amount ? p : a, null);
  const dayTot = {}; everyday.forEach(p => dayTot[p.date] = (dayTot[p.date] || 0) + p.amount);
  const bigDay = Object.entries(dayTot).sort((a, b) => b[1] - a[1])[0];
  let cheap = null;   // the cheapest full week, Sunday to Saturday
  const thisWeek = new Date(P.today + "T12:00"); thisWeek.setDate(thisWeek.getDate() - thisWeek.getDay());
  const d = new Date(P.firstDay + "T12:00"); d.setDate(d.getDate() + (7 - d.getDay()) % 7);
  for (; d < thisWeek; d.setDate(d.getDate() + 7)){
    let sum = 0; for (let j = 0; j < 7; j++){ const x = new Date(d); x.setDate(x.getDate() + j); sum += P.byDay[isoDay(x)] || 0; }
    if (!cheap || sum < cheap.s) cheap = {k:isoDay(d), s:sum}; }
  const best = P.months.map(m => P.reports[m].F).sort((a, b) => b.kept - a.kept)[0];
  const usual = {}; everyday.forEach(p => { const k = p.text.trim().toLowerCase(); (usual[k] ||= {t:p.text, n:0}).n++; });
  const fav = Object.values(usual).sort((a, b) => b.n - a.n)[0];
  const tiles = [
    big && ["Biggest purchase", `${money(big.amount)} ${CURRENCY}`, `${esc(big.text)} · ${shortDay(big.date)}`, big.date],
    bigDay && ["Most in one day", `${money(Math.round(bigDay[1]))} ${CURRENCY}`, shortDay(bigDay[0]), bigDay[0]],
    cheap && ["Cheapest week", `${money(Math.round(cheap.s))} ${CURRENCY}`, `Week of ${shortDay(cheap.k)}`, null],
    best && data.budget && ["Best month", `${best.kept >= 0 ? "+" : "−"}${money(Math.round(Math.abs(best.kept)))} ${CURRENCY}`, `kept in ${monthLabel(best.m)}`, null],
    P.longest && ["Longest streak", `${P.longest} day${P.longest === 1 ? "" : "s"}`, P.run === P.longest ? "Still going" : "Without overspending", P.longestEnd],
    fav && fav.n > 1 && ["Usual buy", esc(fav.t), `${fav.n} times`, null],
  ].filter(Boolean);
  el.innerHTML = `<h2 id="recTitle">Records</h2><div class="recs">${tiles.map(([l, v, sub, k]) => `<div>${fresh(k) ? `<i class="new">New!</i>` : ""}<span>${l}</span><b class="num" dir="auto">${v}</b><small dir="auto">${sub}</small></div>`).join("")}</div>`;
}

/* ---- achievements: worked out from your data, so they can't get out of step with it ---- */
const BADGE_IC = {
  pen:svgI('<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>'),
  star:svgI('<path d="M11.525 2.295a.53.53 0 0 1 .95 0l2.31 4.679a2.123 2.123 0 0 0 1.595 1.16l5.166.756a.53.53 0 0 1 .294.904l-3.736 3.638a2.123 2.123 0 0 0-.611 1.878l.882 5.14a.53.53 0 0 1-.771.56l-4.618-2.428a2.122 2.122 0 0 0-1.973 0L6.396 21.01a.53.53 0 0 1-.77-.56l.881-5.139a2.122 2.122 0 0 0-.611-1.879L2.16 9.795a.53.53 0 0 1 .294-.906l5.165-.755a2.122 2.122 0 0 0 1.597-1.16z"/>'),
  flame:svgI('<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.07-2.14-.22-4.050 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.15.43-2.29 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>'),
  wallet:svgI('<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>'),
  calendar:svgI('<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/><path d="m9 16 2 2 4-4"/>'),
  shield:svgI('<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>'),
  cup:svgI('<path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/><path d="M6 2v2M10 2v2M14 2v2"/>'),
  trend:svgI('<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>'),
  flag:svgI('<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><path d="M4 22v-7"/>'),
  trophy:svgI('<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>'),
  coins:svgI('<circle cx="8" cy="8" r="6"/><path d="M18.09 10.37A6 6 0 1 1 10.34 18"/><path d="M7 6h1v4"/>'),
};
function badgeList(P){
  const fin = P.months.map(m => P.reports[m]), full = R => R.F.list.length >= 10;   // a month you actually used the app in
  let row = 0, bestRow = 0; fin.forEach(R => { row = data.budget && full(R) && R.F.spent <= data.budget ? row + 1 : 0; bestRow = Math.max(bestRow, row); });
  const goalPct = Math.max(0, ...data.goals.map(g => data.savings.filter(x => x.goal === g.id).reduce((a, x) => a + x.amount, 0) / g.target));
  const n = data.purchases.length, kept = Math.max(0, P.kept);
  return [
    ["first", "pen", "First step", "Log your first purchase", n >= 1],
    ["log100", "star", "Regular", "Log 100 purchases", n >= 100, n, 100],
    ["week", "flame", "7 days in a row", "A week without overspending", P.longest >= 7, P.longest, 7],
    ["month30", "flame", "30 days in a row", "A month of days without overspending", P.longest >= 30, P.longest, 30],
    ["under", "wallet", "Under budget", "Finish a month under your budget", bestRow >= 1],
    ["three", "calendar", "Three in a row", "Three months under budget in a row", bestRow >= 3, bestRow, 3],
    ["clean", "shield", "Clean month", "A whole month with nothing overspent", fin.some(R => full(R) && !R.F.over)],
    ["food", "cup", "Food survived", "Food pocket lasts the whole month", data.limits.food > 0 && fin.some(R => full(R) && (R.F.byCat.food || 0) <= data.limits.food)],
    ["beat", "trend", "Beat yourself", "Beat your average in a monthly report", fin.some(R => R.n && R.beat)],
    ["half", "flag", "Halfway there", "Get halfway to a savings goal", goalPct >= .5, Math.round(goalPct * 100), 50],
    ["goal", "trophy", "Goal reached!", "Reach a savings goal", goalPct >= 1],
    ["k1000", "coins", "Kept 1,000", `Keep 1,000 ${CURRENCY} in total`, kept >= 1000, Math.round(kept), 1000],
    ["k10000", "coins", "Kept 10,000", `Keep 10,000 ${CURRENCY} in total`, kept >= 10000, Math.round(kept), 10000],
  ].map(([id, ic, name, hint, done, have, need]) => ({id, ic, name, hint, done:!!done, have, need}));
}
const freshBadges = new Set();
function drawBadges(P){
  const el = $("#badgesCard"), list = badgeList(P), key = "sb:badges:" + me.id, known = store.get(key, null), got = list.filter(b => b.done).map(b => b.id);
  if (known){   // the first time, everything you already earned just shows quietly
    const now = got.filter(id => !known.includes(id));
    if (now.length){ now.forEach(id => freshBadges.add(id));
      const names = list.filter(b => now.includes(b.id)).map(b => b.name.replace(/!$/, ""));
      const say = () => $("#toast").classList.contains("show") && undoFn ? setTimeout(say, 1500)   // never push away an Undo
        : toast(now.length === 1 ? `Achievement unlocked: ${names[0]}!` : `${now.length} achievements unlocked!`, false);
      setTimeout(say, 1200); } }
  store.set(key, got);
  el.innerHTML = `<h2 id="bdTitle">Achievements <span class="muted num" style="font-weight:400">${got.length} of ${list.length}</span></h2>
    <div class="badges">${list.map((b, i) => `<div class="bdg${b.done ? "" : " locked"}${freshBadges.has(b.id) && b.done ? " fresh" : ""}" style="--i:${i}"><span class="ico">${BADGE_IC[b.ic]}</span><b>${b.name}</b><small>${b.hint}</small>${!b.done && b.need ? `<span class="prog" role="img" aria-label="${money(Math.min(b.have, b.need))} of ${money(b.need)}"><i style="width:${Math.min(100, b.have / b.need * 100)}%"></i></span><small class="num">${money(Math.min(b.have, b.need))} / ${money(b.need)}</small>` : ""}</div>`).join("")}</div>`;
}

/* ---- top movers: which categories went up or down since last month ---- */
function drawMovers(P){
  const el = $("#moversCard"), m = view, prev = addMonths(m, -1), upto = m === P.cur ? new Date().getDate() : 31;
  const tot = mk => { const o = {}; data.purchases.filter(p => p.date.startsWith(mk) && +p.date.slice(8) <= upto).forEach(p => o[p.cat] = (o[p.cat] || 0) + p.amount); return o; };
  const a = tot(m), b = tot(prev);
  if (!Object.keys(a).length || !Object.keys(b).length){ el.innerHTML = `<h2 id="mvTitle">Top movers</h2><p class="empty">With two months of purchases, this shows which categories went up or down.</p>`; return; }
  const rows = [...new Set([...Object.keys(a), ...Object.keys(b)])].map(id => ({id, now:a[id] || 0, was:b[id] || 0}))
    .map(r => ({...r, d:r.now - r.was})).filter(r => Math.round(r.d)).sort((x, y) => Math.abs(y.d) - Math.abs(x.d)).slice(0, 6);
  el.innerHTML = `<h2 id="mvTitle">Top movers <span class="muted" style="font-weight:400;font-size:14px">vs ${monthLabel(prev).split(" ")[0]}${m === P.cur ? ", same days" : ""}</span></h2>
    <ul class="movers">${rows.map(r => `<li><i class="dot" style="background:${cat(r.id).color}"></i><span>${esc(cat(r.id).name)}</span><span class="num muted">${money(Math.round(r.now))}</span>
      <span class="chg ${r.d < 0 ? "fall" : "rise"}">${ARROW}<span class="num">${r.was ? `${Math.round(Math.abs(r.d) / r.was * 100)}%` : "new"}</span></span></li>`).join("")}</ul>`;
}

/* ================= goals ================= */
function drawGoals(){   // goals belong to no month: always shown, with what was added in the month on screen
  if (!data.goals.length){ $("#goals").innerHTML = `<p class="empty">Saving for something? A laptop, a trip, a gift. Add a goal and watch it fill up.</p>`; return; }
  const mName = monthLabel(view).split(" ")[0];
  $("#goals").innerHTML = data.goals.map(g => {
    const mine = data.savings.filter(x => x.goal === g.id), s = mine.reduce((a, x) => a + x.amount, 0), p = Math.min(100, s / g.target * 100);
    const thisMonth = mine.filter(x => x.date.startsWith(view)).reduce((a, x) => a + x.amount, 0);
    return `<div class="goal${p >= 100 ? " reached" : ""}"><div class="goal-top"><b dir="auto">${esc(g.name)}</b><span class="muted num">${money(s)} / ${money(g.target)} ${CURRENCY}</span></div>
      <div class="bar" role="img" aria-label="${Math.round(p)}% saved"><span style="width:${p}%"></span></div>
      ${thisMonth ? `<p class="goal-month num">+${money(thisMonth)} ${CURRENCY} in ${mName}</p>` : ""}
      <div class="goal-actions">${p >= 100 ? `<span class="reached-tag">Goal reached!</span>` : `<input type="number" min="1" step="1" placeholder="Amount" aria-label="Amount to add to ${esc(g.name)}" data-amt="${g.id}"><button class="ghost" data-add="${g.id}">Add money</button>`}
      <button class="link" data-rm="${g.id}" style="margin-left:auto">Remove</button></div></div>`; }).join("");
}
$("#goals").onclick = e => {
  const add = e.target.closest("[data-add]"), rm = e.target.closest("[data-rm]");
  if (add){
    const g = data.goals.find(x => x.id === add.dataset.add), inp = document.querySelector(`[data-amt="${g.id}"]`);
    const have = data.savings.filter(x => x.goal === g.id).reduce((a, x) => a + x.amount, 0), need = g.target - have;
    let v = +inp.value; if (!(v > 0)) return inp.focus();
    v = Math.min(v, need);                                   // never more than what's missing
    const date = $("#qDate").value || isoDay(new Date());    // counts in the month on screen, like a purchase
    data.savings.push({goal:g.id, amount:v, date}); saveData(); render();
    toast(have + v >= g.target ? `Goal reached: ${iso(g.name)}!` : `Added ${money(v)} ${CURRENCY} to ${iso(g.name)} from ${monthLabel(date.slice(0, 7)).split(" ")[0]}'s free money.`, false);
  }
  if (rm){   // the money already put in stays counted in the months it was added, so past months don't change
    const gi = data.goals.findIndex(x => x.id === rm.dataset.rm), [g] = data.goals.splice(gi, 1);
    saveData(); render();
    toast(`Removed ${iso(g.name)}. Money you put in stays counted in the months you added it.`, true, () => { data.goals.splice(gi, 0, g); saveData(); render(); });
  }
};
$("#goals").onkeydown = e => { if (e.key === "Enter" && e.target.dataset.amt) document.querySelector(`[data-add="${e.target.dataset.amt}"]`).click(); };
$("#addGoal").onclick = () => {
  openDlg(`<div class="d-head"><h2>New savings goal</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="gForm"><label for="gName">What are you saving for?</label><input type="text" id="gName" dir="auto" placeholder="e.g. New laptop" maxlength="40">
    <label for="gTarget">How much does it cost? (${CURRENCY})</label><input type="number" id="gTarget" min="1" step="1">
    <div class="error" id="gErr" role="alert"></div><div class="actions"><button class="primary" type="submit">Add goal</button></div></form>`);
  $("#gName").focus();
  $("#gForm").onsubmit = e => { e.preventDefault(); const name = $("#gName").value.trim(), t = +$("#gTarget").value;
    if (!name) return $("#gErr").textContent = "Give the goal a name."; if (!(t > 0)) return $("#gErr").textContent = "Enter the cost.";
    data.goals.push({id:uid(), name, target:t}); saveData(); closeDlg(); render(); };
};

/* ================= monthly payments ================= */
/* adds each active monthly payment for every month since it was last added, once its day has come */
function catchUp(){
  const now = new Date(), cur = monthKey(now), added = [];
  for (const r of data.recurring){
    if (r.stopped) continue;
    for (let m = addMonths(r.lastAdded, 1); m <= cur; m = addMonths(m, 1)){
      const day = Math.min(r.day, daysInMonth(m));
      if (m === cur && now.getDate() < day) break;
      data.purchases.push({id:uid(), text:r.text, amount:r.amount, cat:r.cat, date:`${m}-${String(day).padStart(2, "0")}`, recur:r.id});
      r.lastAdded = m; added.push(r.text);
    }
  }
  if (added.length) saveData();
  return added;
}
function drawRecurring(){
  const cur = monthKey(new Date());
  if (view < cur){   // a past month: what was actually paid then
    const paid = data.purchases.filter(p => p.recur && p.date.startsWith(view));
    $("#recurring").innerHTML = paid.length ? `<p class="muted" style="font-size:15px;margin:0 4px 8px">Paid in ${monthLabel(view)}</p><ul class="items">${paid.map(p => { const c = cat(p.cat); return `<li class="item"><i class="dot" style="background:${c.color}"></i>
        <span class="txt"><bdi>${esc(p.text)}</bdi> <span class="muted" style="font-size:14px">paid on the ${ordinal(+p.date.slice(8))}</span></span><span class="amt num">${money(p.amount)}</span><span></span><span></span></li>`; }).join("")}</ul>`
      : `<p class="empty">No monthly essentials were paid in ${monthLabel(view)}. Your current ones are in this month's view.</p>`;
    return;
  }
  const act = data.recurring.filter(r => !r.stopped);
  if (!act.length){ $("#recurring").innerHTML = `<p class="empty">Your regular costs, like food money, rent, a phone plan or Netflix, can be added for you each month. Tick “Every month” when adding one, or use the repeat button next to a purchase.</p>`; return; }
  $("#recurring").innerHTML = `<ul class="items">${act.map(r => { const c = cat(r.cat), paid = r.lastAdded >= cur; return `<li class="item"><i class="dot" style="background:${c.color}"></i>
    <span class="txt"><bdi>${esc(r.text)}</bdi> <span class="muted" style="font-size:14px">${paid ? `paid on the ${ordinal(Math.min(r.day, daysInMonth(cur)))}` : `due on the ${ordinal(r.day)}`}</span></span><span class="amt num">${money(r.amount)}</span>
    <button class="link" data-redit="${r.id}" aria-label="Edit ${esc(r.text)}">Edit</button>
    <button class="link" data-stop="${r.id}" aria-label="Stop ${esc(r.text)}">Stop</button></li>`; }).join("")}</ul>
    <p class="muted" style="font-size:15px;margin:12px 4px 0">Together <b class="num" style="color:var(--ink);font-weight:500">${money(act.reduce((a, r) => a + r.amount, 0))} ${CURRENCY}</b> a month</p>`;
}
$("#recurring").onclick = e => {
  const ed = e.target.closest("[data-redit]"); if (ed) return editRecurring(data.recurring.find(x => x.id === ed.dataset.redit));
  const b = e.target.closest("[data-stop]"); if (!b) return;
  const r = data.recurring.find(x => x.id === b.dataset.stop), due = r.lastAdded < monthKey(new Date());
  r.stopped = true; saveData(); render();
  toast(due ? `Stopped ${iso(r.text)}. Its ${money(r.amount)} ${CURRENCY} is back in this month's budget.`
            : `Stopped ${iso(r.text)}. This month's payment stays, since it was already paid.`, true, () => { r.stopped = false; saveData(); render(); });
};

function editRecurring(r){
  let pick = r.cat;
  openDlg(`<div class="d-head"><h2>Edit monthly essential</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="rForm" autocomplete="off">
      <label for="rName">Name</label><input type="text" id="rName" dir="auto" maxlength="40" value="${esc(r.text)}">
      <div class="row2">
        <div><label for="rAmt">Amount (${CURRENCY})</label><input type="number" id="rAmt" min="1" step="any" value="${r.amount}"></div>
        <div><label for="rDay">Day of the month</label><input type="number" id="rDay" min="1" max="28" step="1" value="${Math.min(r.day, 28)}"></div>
      </div>
      <p class="muted" style="font-size:14px;margin:8px 0 0">Day 1 means it's there as soon as a new month starts.</p>
      <label>Category</label><div class="swatches" id="rCats">${cats().map(c => `<button type="button" class="swatch" data-c="${c.id}" aria-pressed="${c.id === pick}"><i style="background:${c.color}"></i>${esc(c.name)}</button>`).join("")}</div>
      <p class="muted" style="font-size:14px;margin:12px 0 0">Changes apply from the next time it's added. Past months stay as they were.</p>
      <div class="error" id="rErr" role="alert"></div>
      <div class="actions"><button class="primary" type="submit">Save</button></div>
    </form>`);
  $("#rCats").onclick = e => { const b = e.target.closest("[data-c]"); if (!b) return; pick = b.dataset.c; document.querySelectorAll("#rCats [data-c]").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.c === pick))); };
  $("#rForm").onsubmit = e => {
    e.preventDefault();
    const text = $("#rName").value.trim(), amount = +$("#rAmt").value, day = Math.round(+$("#rDay").value);
    if (!text) return $("#rErr").textContent = "Give it a name.";
    if (!(amount > 0)) return $("#rErr").textContent = "Enter the amount.";
    if (!(day >= 1 && day <= 28)) return $("#rErr").textContent = "Pick a day from 1 to 28, so it works in every month.";
    Object.assign(r, {text, amount, day, cat:pick}); catchUp(); saveData(); closeDlg(); render(); toast(`Saved. ${iso(text)}: ${money(amount)} ${CURRENCY} on the ${ordinal(day)} of each month.`, false);
  };
}

/* "Still using it?" after 6 months: a subscription paid in 6+ different months, still paid lately, not asked in the last 6 months */
function staleSubs(){
  const groups = {}, cur = monthKey(new Date()), recent = [cur, addMonths(cur, -1)];
  data.purchases.filter(p => p.cat === "subs").sort((a, b) => a.date.localeCompare(b.date)).forEach(p => {
    const n = normalize(p.text); if (!n) return;
    const g = groups[n] ||= {norm:n, text:p.text, months:new Set()};
    g.months.add(p.date.slice(0, 7)); g.amount = p.amount;
  });
  return Object.values(groups).filter(g => g.months.size >= 6 && recent.some(m => g.months.has(m)) && !(Date.now() - (data.asked[g.norm] || 0) < 180 * 864e5));
}
function subCheck(s){
  openDlg(`<div class="d-head"><h2>Still using ${esc(s.text)}?</h2><button class="x" aria-label="Ask me later">${IC.x}</button></div>
    <p>You've paid for <b dir="auto">${esc(s.text)}</b> in ${s.months.size} different months, about <b class="num">${money(s.amount)} ${CURRENCY}</b> a month. That's <b class="num">${money(s.amount * 12)} ${CURRENCY}</b> a year.</p>
    <p class="muted">If you don't use it anymore, cancelling it frees that money for your goals.</p>
    <div class="actions"><button class="primary" id="subKeep">Yes, I still use it</button><button class="ghost" id="subStop">No, stop it</button></div>`);
  $("#subKeep").onclick = () => { data.asked[s.norm] = Date.now(); saveData(); closeDlg(); };
  $("#subStop").onclick = () => {
    data.asked[s.norm] = Date.now();
    const recs = data.recurring.filter(r => !r.stopped && normalize(r.text) === s.norm); recs.forEach(r => r.stopped = true);
    saveData(); closeDlg(); render();
    toast(`Done. That's ${money(s.amount)} ${CURRENCY} a month back. Remember to cancel it in ${iso(s.text)} itself too.`, false);
  };
}

/* ================= monthly recap ================= */
function recapDialog(m, auto){
  const sum = a => a.reduce((x, p) => x + p.amount, 0), byCat = a => a.reduce((o, p) => (o[p.cat] = (o[p.cat] || 0) + p.amount, o), {});
  const ps = data.purchases.filter(p => p.date.startsWith(m)), prev = addMonths(m, -1), pp = data.purchases.filter(p => p.date.startsWith(prev));
  const total = sum(ps), saved = data.savings.filter(s => s.date.startsWith(m)).reduce((a, s) => a + s.amount, 0), bc = byCat(ps), pc = byCat(pp);
  const rows = Object.entries(bc).sort((a, b) => b[1] - a[1]), name = k => monthLabel(k).split(" ")[0];
  const lines = [];
  if (data.budget) lines.push(total <= data.budget ? `You stayed within your budget, with <b class="num">${money(data.budget - total)} ${CURRENCY}</b> to spare.` : `You went <b class="num">${money(total - data.budget)} ${CURRENCY}</b> over your budget.`);
  if (rows.length) lines.push(`Your biggest category was <b>${esc(cat(rows[0][0]).name)}</b>, at <b class="num">${money(rows[0][1])} ${CURRENCY}</b>.`);
  const change = Object.keys({...bc, ...pc}).map(c => [c, bc[c] || 0, pc[c] || 0]).filter(([, a, b]) => b >= 20 && Math.abs(a - b) >= 20)
    .map(([c, a, b]) => [c, (a - b) / b]).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]))[0];
  if (change) lines.push(`You spent <b>${Math.round(Math.abs(change[1]) * 100)}% ${change[1] > 0 ? "more" : "less"}</b> on ${esc(cat(change[0]).name)} than in ${name(prev)}.`);
  if (pp.length){ const d = total - sum(pp); if (Math.abs(d) >= 1) lines.push(`Overall, that's <b class="num">${money(Math.abs(d))} ${CURRENCY} ${d > 0 ? "more" : "less"}</b> than ${name(prev)}.`); }
  if (saved) lines.push(`You put <b class="num">${money(saved)} ${CURRENCY}</b> toward your goals. Nice.`);
  const max = rows.length ? rows[0][1] : 1;
  openDlg(`<div class="d-head"><h2>${auto ? `Your ${name(m)} recap` : `${monthLabel(m)} recap`}</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <p class="recap-total num">${money(total)} <span class="muted" style="font-size:20px;font-weight:400">${CURRENCY} spent on ${ps.length} purchase${ps.length === 1 ? "" : "s"}</span></p>
    ${rows.slice(0, 5).map(([c, v]) => `<div class="rbar"><span>${esc(cat(c).name)}</span><span class="track"><span style="width:${v / max * 100}%;background:${cat(c).color}"></span></span><span class="num" style="text-align:right">${money(v)}</span></div>`).join("")}
    <ul class="recap-lines">${lines.map(l => `<li>${l}</li>`).join("")}</ul>
    <div class="actions"><button class="primary" id="recapOk">${auto ? "Start the new month" : "Close"}</button></div>`);
  $("#recapOk").onclick = closeDlg;
}

/* ================= category limits ================= */
function drawPockets(pk){
  if (!pk.length){
    $("#pockets").innerHTML = `<p class="empty">Split your budget into pockets, like 400 for food and 300 for transport. Food purchases then come out of the food pocket, not your whole budget.</p>`;
    return;
  }
  $("#pockets").innerHTML = pk.map(x => { const c = cat(x.id), leftIn = x.amt - x.used - x.soon;
    const pU = Math.min(100, x.used / x.amt * 100), pS = Math.min(100 - pU, x.soon / x.amt * 100);
    return `<div class="pocket${x.over ? " over" : ""}"><div class="pocket-top"><i class="dot" style="background:${c.color}"></i><b>${esc(c.name)}</b>
      <span class="muted num">${x.over ? `Over by ${money(x.over)}, taken from free money!` : `${money(leftIn)} left of ${money(x.amt)}`}</span></div>
      <div class="bar" role="img" aria-label="${Math.round(pU)}% used"><span style="width:${pU}%;background:${c.color}"></span><span class="soon" style="width:${pS}%"></span></div></div>`; }).join("")
    + (pk.some(x => x.soon) ? `<p class="muted" style="font-size:14px;margin:8px 0 0">Striped: monthly essentials still to come.</p>` : "");
}
function pocketsDialog(){
  if (!data.budget){ toast("Set a monthly budget first, then split it into pockets.", false); return budgetDialog(); }
  openDlg(`<div class="d-head"><h2>Pockets</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <p class="muted" style="font-size:15px;margin:8px 0 0">Set aside part of your ${money(data.budget)} ${CURRENCY} budget for a category. Its purchases come out of that pocket instead of your free money. If a pocket runs out, the rest comes from free money. Leave a category empty for no pocket.</p>
    <form id="limForm"><ul class="lim-list">${cats().map(c => `<li><i class="dot" style="background:${c.color}"></i><label for="lim_${c.id}" style="margin:0;flex:1;color:var(--ink);font-size:16px">${esc(c.name)}</label>
      <input type="number" id="lim_${c.id}" data-cat="${c.id}" min="0" step="1" placeholder="No pocket" value="${data.limits[c.id] || ""}"></li>`).join("")}</ul>
    <div class="lim-new"><input type="text" id="newPocketName" dir="auto" maxlength="24" placeholder="New pocket, e.g. Gym" aria-label="New pocket name" enterkeyhint="next">
      <input type="number" id="newPocketAmt" min="0" step="1" inputmode="numeric" placeholder="Amount" aria-label="New pocket amount" enterkeyhint="done">
      <button type="button" class="ghost" id="newPocketAdd">${IC.plus}Add</button></div>
    <p class="free-left" id="freeLeft" aria-live="polite"></p>
    <div class="error" id="limErr" role="alert"></div>
    <div class="actions"><button class="primary" type="submit">Save pockets</button></div></form>`);
  // new pockets wait in the list until you save, so Cancel or closing leaves nothing behind
  const fresh = [];
  const taken = () => [...cats().map(c => c.color), ...fresh.map(f => f.color)];
  const addFresh = () => {
    const name = $("#newPocketName").value.trim(), amt = Math.max(0, Math.round(+$("#newPocketAmt").value || 0));
    if (!name){ $("#limErr").textContent = "Give the new pocket a name."; return $("#newPocketName").focus(); }
    if ([...cats().map(c => c.name), ...fresh.map(f => f.name)].some(n => n.toLowerCase() === name.toLowerCase()))
      { $("#limErr").textContent = `There's already a pocket called ${name}.`; return $("#newPocketName").focus(); }
    const f = {key:"__new" + fresh.length, name, color:PALETTE.find(c => !taken().includes(c)) || PALETTE[fresh.length % PALETTE.length]};
    fresh.push(f); $("#limErr").textContent = "";
    $(".lim-list").insertAdjacentHTML("beforeend", `<li class="fresh"><i class="dot" style="background:${f.color}"></i><label for="lim_${f.key}" style="margin:0;flex:1;color:var(--ink);font-size:16px">${esc(name)} <span class="muted" style="font-size:13px">new</span></label>
      <input type="number" id="lim_${f.key}" data-cat="${f.key}" min="0" step="1" placeholder="No pocket" value="${amt || ""}"></li>`);
    $("#newPocketName").value = $("#newPocketAmt").value = ""; $("#newPocketName").focus(); show();
  };
  $("#newPocketAdd").onclick = addFresh;
  // Enter in the name jumps to the amount; Enter in the amount adds the pocket (instead of saving the whole form)
  $("#newPocketName").onkeydown = e => { if (e.key === "Enter"){ e.preventDefault(); $("#newPocketAmt").focus(); } };
  $("#newPocketAmt").onkeydown = e => { if (e.key === "Enter"){ e.preventDefault(); addFresh(); } };
  const total = () => [...document.querySelectorAll("#limForm [data-cat]")].reduce((a, i) => a + Math.max(0, +i.value || 0), 0);
  const show = () => { const f = data.budget - total();
    $("#freeLeft").className = "free-left" + (f < 0 ? " bad" : "");
    $("#freeLeft").innerHTML = f >= 0 ? `In pockets <b class="num">${money(total())}</b>, free money <b class="num">${money(f)} ${CURRENCY}</b>` : `Pockets are <b class="num">${money(-f)} ${CURRENCY}</b> more than your budget!`; };
  show(); $("#limForm").oninput = show;
  $("#limForm").onsubmit = e => { e.preventDefault();
    if ($("#newPocketName").value.trim()){ addFresh(); if ($("#limErr").textContent) return; }   // typed a new pocket but didn't press Add
    if (total() > data.budget) return $("#limErr").textContent = `Your pockets add up to more than your ${money(data.budget)} ${CURRENCY} budget. Lower one, or raise the budget.`;
    const ids = {};
    fresh.forEach(f => { const c = {id:"c_" + uid().slice(0, 8), name:f.name, color:f.color}; data.cats.push(c); ids[f.key] = c.id; });
    data.limits = {};
    document.querySelectorAll("#limForm [data-cat]").forEach(i => { if (+i.value > 0) data.limits[ids[i.dataset.cat] || i.dataset.cat] = +i.value; });
    saveData(); closeDlg(); render(); toast(Object.keys(data.limits).length ? "Pockets saved." : "Pockets removed.", false); };
}
$("#setPockets").onclick = pocketsDialog;

/* ================= example data, for demos ================= */
function exampleData(){
  /* a student living on 3000 SAR a month: rent share, phone and subscriptions come off first, the rest is daily life.
     It is the person's own account, so their name stays; only the spending is made up.
     Mostly a good story: pockets stay inside their limits, and food runs past its 400 pocket in just two months */
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, pick = a => a[Math.floor(rnd() * a.length)];
  const POOL = {
    food:[["shawarma",12,20],["starbucks",18,28],["كرك",2,4],["jahez dinner",30,60],["غدا الجامعة",15,25],["lunch with friends",25,45]],
    transport:[["uber to uni",15,30],["بنزين",40,70],["careem",18,35]],
    school:[["printing",3,12],["jarir notebook",10,25],["calculator",40,70]],
    fun:[["cinema",45,70],["bowling with friends",40,60],["karting",80,120]],
    shopping:[["hoodie",90,160],["shein order",80,200],["shoes",150,260]],
    health:[["pharmacy",15,40],["haircut",25,40],["perfume",120,250]]};
  const PER_MONTH = {food:[17, 23], transport:[7, 10], school:[1, 4], fun:[2, 4], shopping:[1, 2], health:[2, 3]};
  const d = blankData(), now = new Date(), cur = monthKey(now), start = addMonths(cur, -7);
  d.budget = 3000; d.limits = {food:400, transport:300, fun:200, shopping:300};
  d.recurring = [{id:uid(), text:"Dorm rent share", amount:900, cat:"bills", day:1, lastAdded:addMonths(start, -1)},
                 {id:uid(), text:"STC recharge", amount:50, cat:"bills", day:1, lastAdded:addMonths(start, -1)},
                 {id:uid(), text:"Netflix", amount:35, cat:"subs", day:5, lastAdded:addMonths(start, -1)},
                 {id:uid(), text:"Spotify", amount:22, cat:"subs", day:12, lastAdded:addMonths(start, -1)}];
  const SPILL = [addMonths(start, 2), addMonths(start, 5)];   // the two months food runs dry
  for (let m = start; m <= cur; m = addMonths(m, 1)){
    const dim = daysInMonth(m), last = m === cur ? now.getDate() : dim, from = d.purchases.length;
    for (const [c, [lo, hi]] of Object.entries(PER_MONTH)){
      const n = Math.round((lo + Math.floor(rnd() * (hi - lo + 1))) * last / dim);
      for (let i = 0; i < n; i++){
        const [t, a, z] = pick(POOL[c]), day = 1 + Math.floor(rnd() * last);
        d.purchases.push({id:uid(), text:t, amount:Math.round(a + rnd() * (z - a)), cat:c, date:`${m}-${String(day).padStart(2, "0")}`});
      }
    }
    // in a good month every pocket keeps a little left: drop the latest buys until it fits
    for (const [c, lim] of Object.entries(d.limits)){
      if (c === "food" && SPILL.includes(m)) continue;
      const mine = d.purchases.slice(from).filter(p => p.cat === c).sort((x, y) => y.date.localeCompare(x.date));
      let total = mine.reduce((t, p) => t + p.amount, 0);
      for (const p of mine){ if (total <= lim * .9) break; total -= p.amount; d.purchases.splice(d.purchases.indexOf(p), 1); }
    }
  }
  const g = {id:uid(), name:"New laptop", target:3500}; d.goals = [g];
  for (let m = addMonths(cur, -5); m <= cur; m = addMonths(m, 1)) d.savings.push({goal:g.id, amount:300, date:`${m}-02`});
  return d;
}

/* ================= dialogs ================= */
function openDlg(html){
  $("#dlgBody").innerHTML = html; $("#dlg").onkeydown = null;
  if (!$("#dlg").open) $("#dlg").showModal();
  else $("#dlgBody").querySelector("button, input")?.focus();   // replacing an open dialog: keep focus (and typing) inside it
}
function closeDlg(){ $("#dlg").close(); }
/* full screen on a computer: Alt+Enter turns it on and off (F11 works too; Esc leaves it).
   Caught before anything else, so Alt+Enter in the purchase box doesn't also add a purchase */
addEventListener("keydown", e => {
  if (!(e.altKey && e.key === "Enter") || e.ctrlKey || e.metaKey || e.repeat) return;
  e.preventDefault(); e.stopPropagation();
  const el = document.documentElement;
  if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
  else (el.requestFullscreen || el.webkitRequestFullscreen)?.call(el)?.catch?.(() => toast("Full screen isn't available here.", false));
}, true);
/* the Android app's Back button: close what's open first, then go back to Budget; false lets the app close */
window.androidBack = () => {
  if ($("#dlg").open){ closeDlg(); return true; }
  const menu = document.querySelector(".menu"); if (menu){ menu.remove(); return true; }
  if ($("#cal") && !$("#cal").hidden){ closeCal(); return true; }
  if (page === "perf"){ goPage("budget"); return true; }
  return false;
};
$("#dlg").addEventListener("click", e => { if (e.target.id === "dlg" || e.target.closest(".x")) closeDlg(); });
$("#dlg").addEventListener("close", () => { if (popups.length) setTimeout(nextPopup, 300); });

function budgetDialog(){
  openDlg(`<div class="d-head"><h2>Monthly budget</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="bForm"><label for="bVal">How much can you spend each month? (${CURRENCY})</label><input type="number" id="bVal" min="0" step="1" value="${data.budget || ""}">
    <p class="muted" style="font-size:15px">Your allowance, stipend or salary minus fixed costs works well.</p>
    <div class="actions"><button class="primary" type="submit">Save</button></div></form>`);
  $("#bVal").focus();
  $("#bForm").onsubmit = e => { e.preventDefault(); data.budget = Math.max(0, +$("#bVal").value || 0); saveData(); closeDlg(); render(); };
}
function newCatDialog(onDone){
  let color = PALETTE.find(c => !cats().some(x => x.color === c)) || PALETTE[0];
  openDlg(`<div class="d-head"><h2>New category</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="cForm"><label for="cName">Name</label><input type="text" id="cName" dir="auto" maxlength="24" placeholder="e.g. Gym, Gifts, Car">
    <label>Colour</label><div class="colors" id="cColors">${PALETTE.map(c => `<button type="button" style="--c:${c}" data-c="${c}" aria-label="Colour ${c}" aria-pressed="${c === color}"></button>`).join("")}
      <input type="color" id="cPick" value="${color}" aria-label="Pick any colour"></div>
    <p class="muted" style="font-size:15px">The app learns this category from you: move a purchase into it once, and similar ones go there next time.</p>
    <div class="error" id="cErr" role="alert"></div><div class="actions"><button class="primary" type="submit">Create</button></div></form>`);
  $("#cName").focus();
  const mark = () => document.querySelectorAll("#cColors [data-c]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.c === color)));
  $("#cColors").onclick = e => { const b = e.target.closest("[data-c]"); if (b){ color = b.dataset.c; $("#cPick").value = color; mark(); } };
  $("#cPick").oninput = e => { color = e.target.value; mark(); };
  $("#cForm").onsubmit = e => { e.preventDefault(); const name = $("#cName").value.trim();
    if (!name) return $("#cErr").textContent = "Give it a name.";
    if (cats().some(c => c.name.toLowerCase() === name.toLowerCase())) return $("#cErr").textContent = "That category already exists.";
    const c = {id:"c_" + uid().slice(0, 8), name, color}; data.cats.push(c); saveData(); closeDlg(); render(); onDone && onDone(c.id); };
}

/* settings */
const THEME = [
  {key:"look", title:"Theme", hint:"Dark and Light keep the screen in greys, so only your categories carry colour. OG is the original midnight blue and lamp orange.",
    options:[["dark","Dark","#0E0E0E"],["light","Light","#F3F3F3"],["og","OG","linear-gradient(135deg,#010423 50%,#C06326 50%)"]]},
  {key:"night", title:"OG background", options:[["midnight","Midnight","#010423"],["indigo","Indigo","#1B2141"]]},
  {key:"lamp", title:"OG lamp light", hint:"Buttons, the clock and the glow use this colour.", options:[["ember","Ember","#C06326"],["amber","Amber","#FFC46A"]]},
];
const root = document.documentElement;
/* the new colours spread out from where you clicked, like a drop of ink: a wobbly edge that creeps as it grows */
function inkWipe(apply, x, y){
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return apply();
  const t = document.startViewTransition(apply);
  t.ready.then(() => {
    const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y)) * 1.25, N = 90;
    const waves = Array.from({length:7}, (_, i) => [Math.random() * 6.3, 2 + i * 2 + Math.floor(Math.random() * 3), .6 + Math.random() * .8]);
    const blob = (f, wob, drift) => "polygon(" + Array.from({length:N}, (_, i) => {
      const a = i / N * 2 * Math.PI; let n = 0; for (const [ph, fr, amp] of waves) n += amp * Math.sin(a * fr + ph + drift * fr * .15);
      const rr = Math.max(0, far * f * (1 + wob * n / 4));
      return `${(x + rr * Math.cos(a)).toFixed(1)}px ${(y + rr * Math.sin(a)).toFixed(1)}px`; }).join(",") + ")";
    const steps = 30, frames = [];
    for (let i = 0; i <= steps; i++){ const p = i / steps, f = 1 - Math.pow(1 - p, 2.4);   // fast at first, then it soaks in slowly
      frames.push({clipPath:blob(f, .28 * (1 - p) + .04, p * 6)}); }
    root.animate(frames, {duration:950, easing:"linear", pseudoElement:"::view-transition-new(root)"});
  }).catch(() => {});
}
function settingsDialog(){
  openDlg(`<div class="d-head"><h2>Settings</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    ${THEME.filter(g => root.dataset.look === "og" || !["night", "lamp"].includes(g.key)).map(g => `<h3>${g.title}</h3><div class="swatches">${g.options.map(([v, l, c]) => `<button class="swatch" data-k="${g.key}" data-v="${v}" aria-pressed="${root.dataset[g.key] === v}">${g.key === "font" ? `<span class="aa" style="font-style:${c}">Aa</span>` : `<i style="background:${c}"></i>`}${l}</button>`).join("")}</div>${g.hint ? `<p class="muted" style="font-size:14px;margin:8px 0 0">${g.hint}</p>` : ""}`).join("")}
    <h3>Your categories</h3>
    <ul class="cat-list">${data.cats.map(c => `<li><i class="dot" style="background:${c.color}"></i>${esc(c.name)}<button class="link" data-rmcat="${c.id}">Remove</button></li>`).join("") || `<li class="muted" style="font-size:15px">None yet.</li>`}</ul>
    <button class="ghost" id="sNewCat" style="margin-top:8px">${IC.plus}New category</button>
    ${installHelp()}
    <h3>Phone and computer</h3>
    <p class="muted" style="font-size:15px;margin:0 0 8px">Use the app on your phone and your computer? Make a transfer file on one and add it on the other. Your purchases, goals and essentials are combined, and nothing is counted twice.</p>
    <div class="actions" style="margin-top:0"><button class="ghost" id="sSend">Make transfer file</button><label class="ghost">Add transfer file<input type="file" id="sMerge" accept=".json,application/json" hidden></label></div>
    <h3>Backup</h3>
    <p class="muted" style="font-size:15px;margin:0 0 8px">Some school computers clear the browser when you sign out. Save a backup file to your USB or drive, and load it back here. Loading a backup replaces this account's data.</p>
    <div class="actions" style="margin-top:0"><button class="ghost" id="sExport">Save backup</button><label class="ghost">Load backup<input type="file" id="sImport" accept=".json,application/json" hidden></label></div>
    <h3>Category model</h3>
    <p class="muted" style="font-size:15px;margin:0 0 8px">${MODEL ? `Using the trained model (${MODEL.categories.length} categories).` : "No trained model loaded yet, so a simple keyword list sorts your purchases. Put <b>model.json</b> next to this page, or load it here."}</p>
    <label class="ghost">Load model.json<input type="file" id="sModel" accept=".json,application/json" hidden></label>
    <h3>Clear data</h3>
    <p class="muted" style="font-size:15px;margin:0 0 8px">Remove ${esc(me.name)}'s purchases and goal money from one month, a few months or a whole year. Other people's data isn't touched.</p>
    <button class="ghost" id="sClearData">Clear data</button>
    <h3>Account</h3>
    <div class="actions" style="margin-top:0"><button class="ghost" id="sPin">Change PIN</button><button class="ghost" id="sDelete" style="color:var(--danger)">Delete this account</button></div>
    <h3>Presentation</h3>
    <p class="muted" style="font-size:15px;margin:0 0 8px">Fills this account with 8 months of made-up spending, so you can show the recap, the forecast and the “still using it?” check. It replaces this account's data. Remove example data empties the account again, so you can start fresh.</p>
    <div class="actions" style="margin-top:0"><button class="ghost" id="sDemo">Fill with example data</button><button class="ghost" id="sNoDemo">Remove example data</button></div>`);
  $("#dlgBody").onclick = e => {
    const s = e.target.closest(".swatch");
    if (s && root.dataset[s.dataset.k] !== s.dataset.v){ const b = s.getBoundingClientRect();
      inkWipe(() => { root.dataset[s.dataset.k] = s.dataset.v;
        if (s.dataset.k === "look"){ root.dataset.palette = s.dataset.v === "og" ? "lamp" : "mono"; root.dataset.theme = s.dataset.v === "light" ? "light" : "dark"; }
        store.set("sb:settings", {look:root.dataset.look, night:root.dataset.night, lamp:root.dataset.lamp}); barColor(); settingsDialog(); },
        e.clientX || b.left + b.width / 2, e.clientY || b.top + b.height / 2); }
    const rc = e.target.closest("[data-rmcat]");
    if (rc){ const id = rc.dataset.rmcat; data.cats = data.cats.filter(c => c.id !== id);
      data.purchases.forEach(p => { if (p.cat === id) p.cat = "other"; });
      for (const k of ["phrase", "token"]) for (const w in data.rules[k]) if (data.rules[k][w] === id) delete data.rules[k][w];
      saveData(); render(); settingsDialog(); }
  };
  $("#sNewCat").onclick = () => newCatDialog(() => settingsDialog());
  $("#sExport").onclick = () => saveFile(`budget-backup-${me.name}-${isoDay(new Date())}.json`, {app:"student-budget", version:1, name:me.name, data});
  if ($("#sInstall")) $("#sInstall").onclick = installApp;
  $("#sSend").onclick = () => saveFile(`budget-transfer-${me.name}-${isoDay(new Date())}.json`, {app:"student-budget", kind:"transfer", version:2, name:me.name, made:Date.now(), data});
  $("#sMerge").onchange = async e => { const f = e.target.files[0]; e.target.value = ""; if (f) mergeFile(f); };
  $("#sImport").onchange = async e => {
    try { const b = JSON.parse(await e.target.files[0].text()); e.target.value = "";
      if (b.app !== "student-budget" || !b.data?.purchases) throw 0;
      const before = data; data = cleanData(b.data);
      try { render(); } catch(err){ data = before; render(); throw err; }
      saveData(); closeDlg(); toast(`Backup loaded: ${data.purchases.length} purchases.`, false);
    } catch(err){ toast("That file isn't a backup from this app.", false); }
  };
  $("#sModel").onchange = async e => {
    try { setModel(JSON.parse(await e.target.files[0].text())); settingsDialog(); render(); toast("Model loaded.", false); }
    catch(err){ toast("That file isn't a model.json from the notebook.", false); }
  };
  $("#sPin").onclick = changePinDialog;
  $("#sDemo").onclick = () => {
    openDlg(`<div class="d-head"><h2>Replace ${esc(me.name)}'s data with examples?</h2><button class="x" aria-label="Close">${IC.x}</button></div>
      <p>Your current purchases, goals and categories will be replaced. Save a backup first if you want to keep them.</p>
      <div class="actions"><button class="primary" id="yesDemo">Fill with examples</button><button class="ghost" id="noDemo">Cancel</button></div>`);
    $("#noDemo").onclick = settingsDialog;
    $("#yesDemo").onclick = () => { data = exampleData(); saveData(); closeDlg(); enter(me); };
  };
  $("#sDelete").onclick = () => { const u = me; pinDialog(u, {remove:true, onOk:() => removeUser(u)}); };
  $("#sClearData").onclick = () => clearDataDialog();
  $("#sNoDemo").onclick = () => {
    openDlg(`<div class="d-head"><h2>Empty ${esc(me.name)}'s account?</h2><button class="x" aria-label="Close">${IC.x}</button></div>
      <p>This clears everything in this account: purchases, goals, monthly essentials, pockets, your own categories and the budget. Your name and PIN stay. You can undo it for a few seconds afterwards.</p>
      <div class="actions"><button class="primary" id="yesWipe">Clear everything</button><button class="ghost" id="noWipe">Cancel</button></div>`);
    $("#noWipe").onclick = settingsDialog;
    $("#yesWipe").onclick = () => {
      const before = data; data = blankData(); data.gone = {...before.gone};   // deletions are remembered, so a transfer file can't bring them back
      filter = null; saveData(); closeDlg(); render();
      toast("Cleared. The account is empty.", true, () => { data = before; saveData(); render(); });
    };
  };
}

/* clear one user's purchases and goal money for a month, several months or a whole year */
function clearDataDialog(mode = "one", picked = null){
  const months = [...new Set([...data.purchases, ...data.savings].map(x => x.date.slice(0, 7)))].sort().reverse();
  if (!months.length) return openDlg(`<div class="d-head"><h2>Clear data</h2><button class="x" aria-label="Close">${IC.x}</button></div><p class="muted">There's nothing to clear yet.</p>`);
  const years = [...new Set(months.map(m => m.slice(0, 4)))];
  picked ||= new Set(mode === "year" ? [years[0]] : [months.includes(view) ? view : months[0]]);
  const chosen = mode === "year" ? months.filter(m => picked.has(m.slice(0, 4))) : months.filter(m => picked.has(m));
  const inPick = x => chosen.includes(x.date.slice(0, 7));
  const ps = data.purchases.filter(inPick), sv = data.savings.filter(inPick);
  const what = mode === "one" ? `<label for="cdMonth">Month</label><select id="cdMonth">${months.map(m => `<option value="${m}" ${picked.has(m) ? "selected" : ""}>${monthLabel(m)}</option>`).join("")}</select>`
    : mode === "several" ? `<p class="muted" style="font-size:15px;margin:16px 0 12px">Tap the months to clear.</p>${years.map(y => `<p class="year-lbl">${y}</p><div class="swatches">${months.filter(m => m.startsWith(y)).reverse().map(m => `<button type="button" class="swatch" data-m="${m}" aria-pressed="${picked.has(m)}">${monthLabel(m).split(" ")[0]}</button>`).join("")}</div>`).join("")}`
    : `<p class="muted" style="font-size:15px;margin:16px 0 12px">Pick the year to clear.</p><div class="swatches">${years.map(y => `<button type="button" class="swatch" data-y="${y}" aria-pressed="${picked.has(y)}">${y}</button>`).join("")}</div>`;
  openDlg(`<div class="d-head"><h2>Clear ${esc(me.name)}'s data</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <div class="swatches" style="margin-top:16px">${[["one", "One month"], ["several", "Several months"], ["year", "A whole year"]].map(([k, l]) => `<button type="button" class="swatch" data-mode="${k}" aria-pressed="${mode === k}">${l}</button>`).join("")}</div>
    ${what}
    <p class="clear-sum">${chosen.length ? `This removes <b class="num">${ps.length}</b> purchase${ps.length === 1 ? "" : "s"} (<b class="num">${money(ps.reduce((a, p) => a + p.amount, 0))} ${CURRENCY}</b>)${sv.length ? ` and <b class="num">${money(sv.reduce((a, x) => a + x.amount, 0))} ${CURRENCY}</b> of goal money` : ""} from ${mode === "year" ? [...picked][0] : chosen.length === 1 ? monthLabel(chosen[0]) : `${chosen.length} months`}. Your goals, monthly essentials, pockets and budget stay.` : "Pick at least one month."}</p>
    <div class="actions"><button class="primary" id="cdGo" ${chosen.length && (ps.length || sv.length) ? "" : "disabled"}>Clear</button><button class="ghost" id="cdBack">Cancel</button></div>`);
  $("#dlgBody").onclick = e => {
    const b = e.target.closest("[data-mode], [data-m], [data-y]"); if (!b) return;
    if (b.dataset.mode) return clearDataDialog(b.dataset.mode);
    const k = b.dataset.m || b.dataset.y; picked.has(k) ? picked.delete(k) : picked.add(k);
    if (b.dataset.y && picked.size > 1) picked = new Set([k]);   // one year at a time
    clearDataDialog(mode, picked);
  };
  $("#cdMonth")?.addEventListener("change", e => clearDataDialog("one", new Set([e.target.value])));
  $("#cdBack").onclick = settingsDialog;
  $("#cdGo").onclick = () => {
    const keepP = data.purchases, keepS = data.savings;
    data.purchases = keepP.filter(x => !inPick(x)); data.savings = keepS.filter(x => !inPick(x));
    filter = null; saveData(); closeDlg(); render();
    toast(`Cleared ${ps.length} purchase${ps.length === 1 ? "" : "s"} from ${mode === "year" ? [...picked][0] : chosen.length === 1 ? monthLabel(chosen[0]) : `${chosen.length} months`}.`, true,
      () => { data.purchases = keepP; data.savings = keepS; saveData(); render(); });
  };
}
$("#openSettings").onclick = settingsDialog;
/* on a phone the share sheet (save to Files, AirDrop, WhatsApp, email); on a computer a normal download */
async function saveFile(name, obj){
  const text = JSON.stringify(obj);
  if (window.AndroidApp?.saveFile){ AndroidApp.saveFile(name, text); return; }   // the Android app asks where to save it
  const file = new File([text], name, {type:"application/json"});
  if (matchMedia("(pointer:coarse)").matches && navigator.canShare?.({files:[file]})){
    try { await navigator.share({files:[file], title:name}); return; } catch(e){ if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a"); a.href = URL.createObjectURL(file); a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
async function mergeFile(f){
  let b;
  try { b = JSON.parse(await f.text()); if (b.app !== "student-budget" || !Array.isArray(b.data?.purchases)) throw 0; }
  catch(e){ return toast("That file isn't a transfer file from this app.", false); }
  const {data:merged, n} = mergeData(data, cleanData(b.data));
  const when = b.made ? new Date(b.made).toLocaleString([], {day:"numeric", month:"short", hour:"2-digit", minute:"2-digit"}) : "";
  const parts = [n.added && `adds ${n.added} purchase${n.added === 1 ? "" : "s"}`, n.changed && `updates ${n.changed}`, n.removed && `removes ${n.removed} you deleted on the other device`].filter(Boolean);
  openDlg(`<div class="d-head"><h2>Add this transfer file?</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <p>From <b>${esc(b.name || "another device")}</b>${when ? `, made ${esc(when)}` : ""}.</p>
    ${b.name && b.name.toLowerCase() !== me.name.toLowerCase() ? `<p class="pin-warn">This file is from ${esc(b.name)}, but you're signed in as ${esc(me.name)}. It will be added to ${esc(me.name)}'s data.</p>` : ""}
    <p>${parts.length ? `This ${parts.join(", ")}. Goals, essentials and categories are combined too.` : "Everything in this file is already here, apart from any settings changes."}</p>
    <div class="actions"><button class="primary" id="mYes">Add it</button><button class="ghost" id="mNo">Cancel</button></div>`);
  $("#mNo").onclick = closeDlg;
  $("#mYes").onclick = () => { const before = data; data = merged;
    try { render(); } catch(err){ data = before; render(); closeDlg(); return toast("Something in that file can't be read, so nothing was changed.", false); }
    saveData(); closeDlg();
    toast(parts.length ? `Done: ${parts.join(", ")}.` : "Done. Nothing new to add.", true, () => { data = before; saveData(); render(); }); };
}
/* on a computer, a transfer file can also be dropped onto the window */
addEventListener("dragover", e => { if (me && e.dataTransfer?.types.includes("Files")) e.preventDefault(); });
addEventListener("drop", e => { if (!me) return; const f = e.dataTransfer?.files[0]; if (f){ e.preventDefault(); if (/\.json$/i.test(f.name)) mergeFile(f); else toast("Drop a transfer file (.json) here.", false); } });
function changePinDialog(){
  openDlg(`<div class="d-head"><h2>Change PIN</h2><button class="x" aria-label="Close">${IC.x}</button></div>
    <form id="pForm" autocomplete="off"><label for="pOld">Current PIN</label><input type="password" id="pOld" inputmode="numeric" maxlength="6">
    <div class="row2"><div><label for="pNew">New PIN (4 to 6 digits)</label><input type="password" id="pNew" inputmode="numeric" maxlength="6"></div>
    <div><label for="pNew2">New PIN again</label><input type="password" id="pNew2" inputmode="numeric" maxlength="6"></div></div>
    <div class="error" id="pErr" role="alert"></div><div class="actions"><button class="primary" type="submit">Save</button></div></form>`);
  $("#pOld").focus();
  $("#pForm").onsubmit = async e => { e.preventDefault();
    if (pinLock.left(me.id)) return $("#pErr").textContent = `Too many wrong PINs. Try again in ${waitText(pinLock.left(me.id))}.`;
    if (await hashPin($("#pOld").value, me.salt) !== me.pin){ pinLock.fail(me.id); return $("#pErr").textContent = "The current PIN is wrong."; }
    pinLock.ok(me.id);
    if (!/^\d{4,6}$/.test($("#pNew").value)) return $("#pErr").textContent = "The new PIN must be 4 to 6 digits.";
    if ($("#pNew").value !== $("#pNew2").value) return $("#pErr").textContent = "The new PINs don't match.";
    me.salt = uid(); me.pin = await hashPin($("#pNew").value, me.salt); store.set("sb:users", users); closeDlg(); toast("PIN changed.", false); };
}

/* toast */
let toastTimer, undoFn = null;
let undoOwner = null;
function toast(msg, canUndo, fn){
  $("#toastMsg").textContent = msg; $("#undo").hidden = !canUndo; undoFn = fn || null; undoOwner = me?.id || null; $("#toast").classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { $("#toast").classList.remove("show"); undoFn = null; }, canUndo ? 6000 : 3500);
}
$("#undo").onclick = () => { if (undoFn && me?.id === undoOwner) undoFn(); undoFn = null; $("#toast").classList.remove("show"); };   // never someone else's Undo
function clearToast(){ clearTimeout(toastTimer); undoFn = undoOwner = null; $("#toast").classList.remove("show"); $("#toastMsg").textContent = ""; }

/* ================= start ================= */
function setModel(m){
  if (!m || !Array.isArray(m.layers) || !Array.isArray(m.categories) || !m.buckets) throw new Error("bad model");
  if (!m.categories.every(c => typeof c === "string" && ID_RE.test(c)) || !Number.isInteger(m.buckets) || m.buckets < 1 || m.buckets > 1e6
      || !Array.isArray(m.ngrams) || !m.ngrams.every(Number.isInteger)) throw new Error("bad model");
  m.layers.forEach(L => { L.W = Float32Array.from(L.W); });
  MODEL = m;
}
function tick(){ $("#clock").textContent = new Date().toLocaleTimeString([], {hour:"2-digit", minute:"2-digit"}); }
tick(); setInterval(tick, 20000);
drawUsers();
/* model.json is optional: on localhost (start.bat) it loads by itself; opened as a file, load it from Settings */
/* the iPhone status bar and Android title bar take the page's background colour */
function barColor(){ document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue("--bg").trim(); }
barColor();
// offline copy for the website; the Android app already has every file inside it, so it skips this
/* ---------- always the newest version ----------
   updateViaCache "none" makes the browser fetch sw.js fresh on every check. When a new version takes over:
   on the sign-in screen the page reloads at once; while someone is signed in it waits until they lock. */
let updateReady = false;
if ("serviceWorker" in navigator && location.protocol !== "file:" && location.hostname !== "appassets.androidplatform.net"){
  const hadOld = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.register("sw.js", {updateViaCache: "none"}).then(reg => {
    document.addEventListener("visibilitychange", () => { if (!document.hidden) reg.update().catch(() => {}); });   // a window left open still gets updates
  }).catch(() => {});
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!hadOld || updateReady) return;   // the very first install has nothing to swap
    updateReady = true;
    if (!me && !$("#dlg").open) location.reload();
    else if (me) toast("A new version is ready. It switches on when you lock the app.", false);
  });
  $("#lock").addEventListener("click", () => { if (updateReady) location.reload(); });
  $("#dlg").addEventListener("close", () => { if (updateReady && !me) location.reload(); });
}

/* ---------- install: its own window, plus a Desktop and Start menu shortcut ----------
   Chrome, Edge and Brave offer this; it installs from whichever browser opened the page and always opens
   the live site, so the shortcut never goes stale. */
let installEvt = null;
const installed = () => matchMedia("(display-mode: standalone)").matches || matchMedia("(display-mode: window-controls-overlay)").matches || navigator.standalone === true;
const onIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const inAndroidApp = location.hostname === "appassets.androidplatform.net";
const installUI = () => { $("#installBtn").hidden = !installEvt || installed(); const s = $("#sInstall"); if (s) s.hidden = !installEvt || installed(); };
addEventListener("beforeinstallprompt", e => { e.preventDefault(); installEvt = e; installUI(); });
addEventListener("appinstalled", () => { installEvt = null; installUI(); toast("Installed. Open it from your Desktop or Start menu.", false); });
async function installApp(){
  const e = installEvt; if (!e) return;
  installEvt = null; installUI();   // a prompt works once; the browser offers a fresh one if this is dismissed
  e.prompt(); await e.userChoice.catch(() => {});
}
$("#installBtn").onclick = installApp;
function installHelp(){
  if (inAndroidApp) return "";
  const text = installed() ? "You're using the installed app. It opens in its own window and updates itself."
    : onIOS ? "On iPhone or iPad, open this page in Safari, tap Share, then Add to Home Screen. It then opens like an app and updates itself."
    : "Install it to get its own window and a shortcut on your Desktop and Start menu. It always opens the newest version." + (installEvt ? "" : " If there's no Install button here, open this page in Chrome, Edge or Brave and choose Install from the browser's menu.");
  return `<h3>Install</h3><p class="muted" style="font-size:15px;margin:0 0 8px">${text}</p>
    <div class="actions" style="margin-top:0"><button class="ghost" id="sInstall"${installEvt && !installed() ? "" : " hidden"}>Install on this device</button></div>`;
}
navigator.storage?.persist?.().catch(() => {});   // ask the browser not to clear this app's data when space is low
fetch("model.json").then(r => r.ok ? r.json() : Promise.reject()).then(m => { setModel(m); if (data) render(); }).catch(() => {});
