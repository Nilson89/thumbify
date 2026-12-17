// thumbify Oberfläche: ohne Framework, fragt den lokalen Server regelmäßig ab.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = async (url, opt = {}) => {
  const r = await fetch(url, opt.body && !(opt.body instanceof FormData)
    ? { ...opt, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opt.body) } : opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.fehler || data.detail || r.statusText);
  return data;
};
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const media = (p) => "/media/" + p.split("/").map(encodeURIComponent).join("/");
const zeige = (fehler) => alertBox(fehler.message || fehler);
function alertBox(text, farbe = "rot") {
  const d = document.createElement("div");
  d.className = "karte"; d.style.cssText = "position:fixed;top:80px;right:24px;z-index:30;max-width:420px"; d.style.borderColor = `var(--${farbe})`;
  d.textContent = text; document.body.append(d); setTimeout(() => d.remove(), 6000);
}

const state = { set: null, lora: null, jobs: [] };

// ---------------------------------------------------------------- Tabs
$$("nav button").forEach((b) => b.onclick = () => {
  $$("nav button").forEach((x) => x.classList.toggle("aktiv", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("aktiv", t.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "training") ladeLoras();
  if (b.dataset.tab === "thumbs") { ladeLoras(); ladeThumbs(); }
});

// ---------------------------------------------------------------- Grafikkarte
async function ladeStatus() {
  try {
    const s = await api("/api/status");
    const g = s.gpu;
    $("#gpu-name").textContent = g.name || "Grafikkarte";
    if (g.belegt_gb != null) {
      const ges = g.gesamt_gb || 32;
      $("#gpu-mem").style.width = Math.min(100, 100 * g.belegt_gb / ges) + "%";
      $("#gpu-mem-txt").textContent = `${g.belegt_gb.toFixed(1)} / ${ges} GB` + (g.ausgelagert_gb > 2 ? ` (+${g.ausgelagert_gb} im RAM!)` : "");
      $("#gpu-load-txt").textContent = `Auslastung ${g.auslastung ?? "–"} %`;
    }
    const fehlt = Object.entries(s.modelle).filter(([, ok]) => !ok).map(([k]) => k);
    if (fehlt.length && !state.modellHinweis) { state.modellHinweis = true; alertBox("Es fehlen Modelldateien: " + fehlt.join(", ") + ". Bitte install.bat ausführen."); }
  } catch (_) { /* Server startet noch */ }
}

// ---------------------------------------------------------------- Jobs
async function ladeJobs() {
  const jobs = await api("/api/jobs").catch(() => []);
  const vorher = state.jobs;
  state.jobs = jobs;
  const sichtbar = jobs.filter((j) => j.status === "laeuft" || j.status === "wartet" || (Date.now() / 1000 - (j.finished || 0) < 30));
  $("#jobs").innerHTML = sichtbar.map((j) => `
    <div class="job ${j.status}">
      <div><b>${esc(j.title)}</b></div>
      <div class="fortschritt"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div>
      <div class="status">${esc(j.status === "fehler" ? j.error : j.status === "laeuft" ? j.step : j.status)}</div>
      <div>${j.status === "laeuft" || j.status === "wartet" ? `<button data-abbruch="${j.id}">Abbrechen</button>` : ""}</div>
    </div>`).join("");
  $("#jobs").hidden = !sichtbar.length;
  $$("[data-abbruch]").forEach((b) => b.onclick = () => api(`/api/jobs/${b.dataset.abbruch}/abbrechen`, { method: "POST" }));
  // fertig gewordene Jobs: passende Ansicht neu laden
  for (const j of jobs) {
    const alt = vorher.find((v) => v.id === j.id);
    if (!alt || alt.status === j.status) continue;
    if (j.status === "fertig") {
      if (j.kind === "captions" && state.set) ladeSet(state.set);
      if (j.kind === "thumbnail") ladeThumbs();
    }
    // ein Training auch nach Fehler oder Abbrechen neu laden, dann steht dort gleich „Fortsetzen“
    if (j.kind === "training" && j.status !== "laeuft") ladeLoras();
  }
  if (state.lora) zeigeTraining();
  if (state.set) captionLive();
}

// ---------------------------------------------------------------- Foto-Sets
async function ladeSets() {
  const sets = await api("/api/sets");
  $("#set-liste").innerHTML = sets.map((s) => `
    <li data-set="${esc(s.name)}" class="${s.name === state.set ? "aktiv" : ""}">
      <span>${s.ampel ? `<span class="punkt ${s.ampel}"></span> ` : ""}${esc(s.name)}</span><small>${s.bilder} Fotos</small>
    </li>`).join("") || `<li class="klein">Noch kein Set</li>`;
  $$("#set-liste [data-set]").forEach((li) => li.onclick = () => ladeSet(li.dataset.set));
  $("#train-set").innerHTML = sets.map((s) => `<option>${esc(s.name)}</option>`).join("");
}

$("#set-neu").onsubmit = async (e) => {
  e.preventDefault();
  const name = e.target.name.value.trim();
  try { await api("/api/sets", { method: "POST", body: { name } }); e.target.reset(); await ladeSets(); ladeSet(name); } catch (x) { zeige(x); }
};

async function ladeSet(name) {
  state.set = name;
  const s = await api(`/api/sets/${encodeURIComponent(name)}`);
  $("#set-leer").hidden = true; $("#set-ansicht").hidden = false;
  $("#set-titel").textContent = `${s.name} · ${s.bilder.length} Fotos`;
  if (s.meta.trigger) { $("#caption-form").trigger.value = s.meta.trigger; $("#caption-form").klasse.value = s.meta.klasse || "man"; }
  const probleme = {};
  (s.check?.bilder || []).forEach((b) => probleme[b.bild] = b.probleme);
  $("#foto-raster").innerHTML = s.bilder.map((b) => `
    <div class="foto ${probleme[b]?.length ? "problem" : ""}">
      <img src="${media(`sets/${s.name}/bilder/${b}`)}?v=${Date.now() % 100000}" loading="lazy" data-gross>
      <div class="marken">${(probleme[b] || []).map((p) => `<span class="marke">${esc(p)}</span>`).join("")}</div>
      <button class="weg" data-weg="${esc(b)}" title="Foto entfernen">×</button>
      <textarea data-caption="${esc(b)}" placeholder="noch keine Beschreibung">${esc(s.captions[b])}</textarea>
    </div>`).join("");
  $$("[data-weg]").forEach((x) => x.onclick = async () => { await api(`/api/sets/${encodeURIComponent(name)}/fotos/${encodeURIComponent(x.dataset.weg)}`, { method: "DELETE" }); ladeSet(name); ladeSets(); });
  $$("[data-caption]").forEach((t) => t.onchange = () => api(`/api/sets/${encodeURIComponent(name)}/captions/${encodeURIComponent(t.dataset.caption)}`, { method: "PUT", body: { text: t.value } }));
  zeigeBewertung(s.check);
  ladeSets();
}

function zeigeBewertung(c) {
  const el = $("#bewertung");
  if (!c) { el.hidden = true; return; }
  const s = c.set, txt = { gruen: "Gut", gelb: "Geht", rot: "Zu schwach" }[s.ampel];
  const pct = (v) => v == null ? "–" : Math.round(v * 100) + " %";
  el.hidden = false;
  el.innerHTML = `
    <div class="ampel"><span class="punkt ${s.ampel}" style="width:22px;height:22px"></span><br>${txt}<small>Set-Bewertung</small></div>
    <div>
      <div class="messwerte">
        <div class="messwert"><b>${s.brauchbar} / ${s.bilder}</b><span>brauchbare Fotos</span></div>
        <div class="messwert"><b>${pct(s.vielfalt_kleidung)}</b><span>Vielfalt Kleidung</span></div>
        <div class="messwert"><b>${pct(s.vielfalt_hintergrund)}</b><span>Vielfalt Hintergrund</span></div>
        <div class="messwert"><b>${pct(s.anteil_seitlich)}</b><span>seitliche Ansichten</span></div>
      </div>
      ${s.hinweise.length ? `<ul class="hinweise">${s.hinweise.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>` : `<div class="klein">Das Set ist bereit fürs Training.</div>`}
    </div>`;
}

$("#upload").onchange = async (e) => {
  const fd = new FormData();
  [...e.target.files].forEach((f) => fd.append("fotos", f));
  fd.append("zuschneiden", $("#zuschneiden").checked);
  $("#set-titel").textContent += " · lade hoch …";
  try { await api(`/api/sets/${encodeURIComponent(state.set)}/fotos`, { method: "POST", body: fd }); } catch (x) { zeige(x); }
  e.target.value = ""; ladeSet(state.set);
};

$("#pruefen").onclick = async (e) => {
  e.target.disabled = true; e.target.textContent = "prüfe …";
  try { await api(`/api/sets/${encodeURIComponent(state.set)}/pruefen`, { method: "POST" }); await ladeSet(state.set); } catch (x) { zeige(x); }
  e.target.disabled = false; e.target.textContent = "Set prüfen";
};

$("#caption-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = e.target;
  try { await api(`/api/sets/${encodeURIComponent(state.set)}/captions`, { method: "POST", body: { trigger: f.trigger.value, klasse: f.klasse.value, nur_fehlende: f.nur_fehlende.checked } }); ladeJobs(); } catch (x) { zeige(x); }
};

function captionLive() {
  const j = state.jobs.find((x) => x.kind === "captions" && x.status === "laeuft");
  if (j && j.info.letzte && j.info.done !== state.capDone) { state.capDone = j.info.done; ladeSet(state.set); }
}

// ---------------------------------------------------------------- LoRAs / Training
async function ladeLoras() {
  const ls = await api("/api/loras");
  $("#lora-liste").innerHTML = ls.map((l) => `
    <li data-lora="${esc(l.name)}" class="${l.name === state.lora ? "aktiv" : ""}"><span>${esc(l.name)}</span><small>${esc(l.status)}</small></li>`).join("") || `<li class="klein">Noch kein LoRA</li>`;
  $$("[data-lora]").forEach((li) => li.onclick = () => { state.lora = li.dataset.lora; ladeLoras(); zeigeLora(); });
  const fertig = ls.filter((l) => l.gewaehlt);
  const sel = $("#thumb-lora"), alt = sel.value;
  sel.innerHTML = fertig.map((l) => `<option>${esc(l.name)}</option>`).join("") || `<option value="">erst ein LoRA trainieren</option>`;
  if (alt) sel.value = alt;
  if (state.lora) zeigeLora();
}

$("#train-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    await api("/api/loras", { method: "POST", body: { name: f.name.value.trim(), set: f.set.value, schritte: +f.schritte.value } });
    state.lora = f.name.value.trim(); f.name.value = ""; ladeLoras(); ladeJobs();
  } catch (x) { zeige(x); }
};

async function zeigeLora() {
  const l = await api(`/api/loras/${encodeURIComponent(state.lora)}`).catch(() => null);
  if (!l) return;
  $("#lora-leer").hidden = true; $("#lora-ansicht").hidden = false;
  $("#lora-titel").textContent = `${l.name} · Triggerwort „${l.trigger}“ · Set ${l.set}`;
  $("#lora-status").textContent = l.status === "fertig" ? `fertig${l.dauer_min ? ` in ${l.dauer_min} min` : ""}` : l.status;
  $("#lora-fortsetzen").hidden = l.fortsetzen_ab == null;
  $("#lora-fortsetzen").innerHTML = l.fortsetzen_ab
    ? `Das Training wurde bei Schritt ${l.fortsetzen_ab} oder kurz danach unterbrochen. <button id="fortsetzen">Ab Schritt ${l.fortsetzen_ab} fortsetzen</button>`
    : `Das Training wurde unterbrochen und hat keinen gespeicherten Stand zum Fortsetzen. <button id="fortsetzen">Mit denselben Bildern neu starten</button>`;
  const fb = $("#fortsetzen");
  if (fb) fb.onclick = async () => { try { await api(`/api/loras/${encodeURIComponent(l.name)}/fortsetzen`, { method: "POST" }); ladeJobs(); zeigeLora(); } catch (x) { zeige(x); } };
  zeigeTraining();
  const base = `loras/${l.name}/`;
  $("#lora-vergleich").innerHTML = l.checkpoints.length ? `<h3>Zwischenstände im Vergleich</h3>
    <p class="klein">Gleiche Prompts und Seeds für jeden Stand. Ähnlichkeit: wie sehr die Gesichter deinen Fotos gleichen (echte Fotos liegen bei etwa 0,9, ab 0,36 gilt es als dieselbe Person).</p>` +
    l.checkpoints.map((c) => `
      <div class="karte stand ${c.datei === l.empfohlen ? "empfohlen" : ""}">
        <div class="stand-kopf"><span class="wert">${c.aehnlichkeit.toFixed(2)}</span><span>Schritt ${c.schritt}</span>
          ${c.datei === l.empfohlen ? `<span class="pille">empfohlen</span>` : ""}
          <span style="margin-left:auto"></span>
          ${c.datei === l.gewaehlt ? `<span class="pille" style="background:var(--akzent);color:#1a1a1a">in Benutzung</span>` : `<button data-waehle="${esc(c.datei)}">Diesen Stand nutzen</button>`}
        </div>
        <div class="bilderreihe">${c.bilder.map((b) => `<img src="${media(base + b)}" loading="lazy" data-gross>`).join("")}</div>
      </div>`).join("") : "";
  $$("[data-waehle]").forEach((b) => b.onclick = async () => { await api(`/api/loras/${encodeURIComponent(l.name)}/auswahl`, { method: "POST", body: { datei: b.dataset.waehle } }); zeigeLora(); ladeLoras(); });
}

function zeigeTraining() {
  const j = state.jobs.find((x) => x.kind === "training" && x.title.includes(`LoRA ${state.lora} `) && (x.status === "laeuft" || x.status === "wartet"));
  $("#lora-training").hidden = !j;
  if (!j) return;
  const i = j.info;
  $("#train-bar").style.width = (j.progress * 100).toFixed(1) + "%";
  $("#train-zahlen").innerHTML = `
    <div class="messwert"><b>${esc(j.step)}</b><span>Phase</span></div>
    <div class="messwert"><b>${i.step ?? "–"} / ${i.total ?? "–"}</b><span>Schritte</span></div>
    <div class="messwert"><b>${i.s_per_step ? i.s_per_step.toFixed(2) + " s" : "–"}</b><span>pro Schritt</span></div>
    <div class="messwert"><b>${esc(i.eta || "–")}</b><span>Restzeit</span></div>
    <div class="messwert"><b>${i.loss != null ? i.loss.toFixed(4) : "–"}</b><span>Loss (Fehler, sinkt)</span></div>`;
  zeichneLoss(i.verlauf || []);
}

function zeichneLoss(v) {
  const c = $("#loss"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (v.length < 2) return;
  const xs = v.map((p) => p[0]), ys = v.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  g.strokeStyle = "#ff8a1f"; g.lineWidth = 2; g.beginPath();
  v.forEach(([x, y], k) => {
    const px = 10 + (c.width - 20) * (x - x0) / Math.max(1, x1 - x0), py = 10 + (c.height - 20) * (1 - (y - y0) / Math.max(1e-6, y1 - y0));
    k ? g.lineTo(px, py) : g.moveTo(px, py);
  });
  g.stroke();
}

// ---------------------------------------------------------------- Thumbnails
const IDEEN = [
  ["Geschockt mit Grafikkarte", "close-up, shocked expression, mouth wide open, holding a glowing red graphics card next to his face, dark background, orange rim light, high contrast"],
  ["Zeigt auf dich, gelb", "head and shoulders, pointing at the viewer, excited, plain bright yellow background, studio lighting, subject on the right side, empty space on the left"],
  ["Nachdenklich, Fragezeichen", "thinking, hand on chin, looking up at a floating glowing question mark, plain teal background, subject on the right side"],
  ["Überrascht mit Mikro", "close-up, surprised, holding a podcast microphone, vivid orange and blue background, sharp focus"],
];
$("#vorschlaege").innerHTML = IDEEN.map(([t]) => `<button type="button">${esc(t)}</button>`).join("");
$$("#vorschlaege button").forEach((b, k) => b.onclick = () => $("#thumb-form").idee.value = IDEEN[k][1]);
$("#thumb-form").staerke.oninput = (e) => e.target.nextElementSibling.value = (+e.target.value).toFixed(2);

$("#thumb-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    await api("/api/thumbs", { method: "POST", body: { lora: f.lora.value, idee: f.idee.value, varianten: +f.varianten.value,
      modus: f.modus.value, seed: f.seed.value ? +f.seed.value : null, staerke: +f.staerke.value } });
    ladeJobs();
  } catch (x) { zeige(x); }
};

const url = (t, b) => media(`thumbs/${t.id}/${b}`) + (t.texte?.[b] ? `?v=${t.texte[b].stand}` : "");
async function ladeThumbs() {
  const ts = await api("/api/thumbs");
  $("#thumb-galerie").innerHTML = ts.map((t) => `
    <div class="thumb-gruppe">
      <p class="klein"><b>${esc(t.idee)}</b> · ${esc(t.lora)} · ${t.modus === "final" ? "Final" : "Vorschau"} · ${t.erstellt}${t.dauer_s ? ` · ${t.dauer_s} s` : ""}</p>
      <div class="galerie">${t.bilder.map((b, k) => `<div class="bild"><img src="${url(t, b)}" loading="lazy" data-gross data-info="Seed ${t.seeds[k] ?? ""}">
        ${t.checks?.[b] ? musterKnopf(t.checks[b], `data-thumb="${esc(t.id)}" data-bild="${esc(b)}" data-k="${k}"`) : ""}
        <div class="bild-knoepfe"><button data-text="${esc(t.id)}" data-bild="${esc(b)}">${t.texte?.[b] ? "Text bearbeiten" : "Text"}</button><a href="${url(t, b)}" download="${esc(b)}">Speichern</a></div></div>`).join("")}</div>
    </div>`).join("") || `<div class="leer">Noch keine Thumbnails.</div>`;
  $$("[data-thumb]").forEach((el) => el.onclick = () => {
    const t = ts.find((x) => x.id === el.dataset.thumb);
    zeigeCheck(t.checks[el.dataset.bild], url(t, el.dataset.bild), { thumb: t, seed: t.seeds[+el.dataset.k], bild: el.dataset.bild });
  });
  $$("[data-text]").forEach((el) => el.onclick = () => oeffneText(ts.find((x) => x.id === el.dataset.text), el.dataset.bild));
  ladeEigene();
}

// ---------------------------------------------------------------- Thumbnail-Check
function musterKnopf(c, attr) {
  const farbe = c.erfuellt === c.gesamt ? "gruen" : c.erfuellt >= c.gesamt - 2 ? "gelb" : "rot";
  return `<button class="muster-knopf" ${attr} title="Thumbnail-Check öffnen"><span class="punkt ${farbe}"></span>${c.erfuellt}/${c.gesamt} Muster</button>`;
}

function zeigeCheck(c, src, ctx = {}) {
  $("#check-img").src = src; $("#check-mini1").src = src; $("#check-mini2").src = src;
  $("#check-titel").textContent = `${c.erfuellt} von ${c.gesamt} typischen Mustern erfüllt`;
  const icon = { passt: "✓", hinweis: "!", info: "i" };
  const rang = { hinweis: 0, passt: 1, info: 2 };  // Hinweise zuerst
  $("#check-muster").innerHTML = [...c.muster].sort((a, b) => rang[a.status] - rang[b.status]).map((m) => `
    <li class="${m.status}"><span class="icon">${icon[m.status]}</span>
      <div><b>${esc(m.titel)}</b><span class="wert">${esc(m.wert)}</span>
        <div class="tipp">${esc(m.tipp)}</div>
        ${ctx.thumb ? (m.bausteine || []).map((p) => `<button class="baustein" data-baustein="${esc(p)}">„${esc(p)}“ in die Idee übernehmen</button>`).join("") : ""}
      </div></li>`).join("");
  const kopie = ctx.bild && !ctx.bild.includes("_aufbereitet") && !ctx.thumb.texte?.[ctx.bild];
  $("#check-aktionen").innerHTML = ctx.thumb ? `<button class="zweit" id="check-seed">Idee und Seed ${ctx.seed} übernehmen</button>` +
    (kopie ? `<button class="zweit" id="check-auf" title="Hellt auf, spreizt den Kontrast, macht Farben etwas kräftiger und schärft leicht nach. Das Original bleibt.">Aufhellen und schärfen (als Kopie)</button>` : "") : "";
  $("#check-aktionen").insertAdjacentHTML("afterbegin", `<button id="check-umfeld">Auf der Startseite ansehen</button>`);
  $("#check-umfeld").onclick = () => oeffneUmfeld(src, ctx);
  if (kopie) $("#check-auf").onclick = async (e) => {
    e.target.disabled = true; e.target.textContent = "wird aufbereitet …";
    try {
      const r = await api(`/api/thumbs/${ctx.thumb.id}/aufbereiten`, { method: "POST", body: { bild: ctx.bild } });
      await ladeThumbs();
      zeigeCheck(r.check, media(`thumbs/${ctx.thumb.id}/${r.bild}`), { ...ctx, bild: r.bild });
    } catch (x) { zeige(x); e.target.disabled = false; }
  };
  if (ctx.thumb) {
    const f = $("#thumb-form");
    const uebernehmen = () => { f.idee.value = ctx.thumb.idee; f.seed.value = ctx.seed; f.lora.value = ctx.thumb.lora; };
    $("#check-seed").onclick = () => { uebernehmen(); $("#check").hidden = true; f.idee.focus(); };
    $$("[data-baustein]").forEach((b) => b.onclick = () => {
      if (!f.idee.value.includes(ctx.thumb.idee.trim())) uebernehmen();
      if (!f.idee.value.includes(b.dataset.baustein)) f.idee.value = f.idee.value.trim().replace(/,$/, "") + ", " + b.dataset.baustein;
      b.disabled = true; b.textContent = "übernommen";
    });
  }
  $("#check").hidden = false;
}
$("#check").addEventListener("click", (e) => { if (e.target.id === "check" || e.target.closest(".check-zu")) $("#check").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { $("#check").hidden = true; $("#gross").hidden = true; } });

async function ladeEigene() {
  const cs = await api("/api/thumbcheck").catch(() => []);
  $("#eigen-liste").innerHTML = cs.slice(0, 8).map((c, k) => `
    <div class="eigen" data-eigen="${k}"><img src="${media(c.datei)}" loading="lazy">${musterKnopf(c, "")}</div>`).join("");
  $$("[data-eigen]").forEach((el) => el.onclick = () => { const c = cs[+el.dataset.eigen]; zeigeCheck(c, media(c.datei), { eigene: cs.slice(0, 8).map((x) => media(x.datei)) }); });
}

$("#eigen-upload").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("bild", f);
  fd.append("lora", $("#thumb-lora").value || "");
  try { const c = await api("/api/thumbcheck", { method: "POST", body: fd }); await ladeEigene(); zeigeCheck(c, media(c.datei)); } catch (x) { zeige(x); }
  e.target.value = "";
};

// ---------------------------------------------------------------- Großansicht
document.addEventListener("click", (e) => {
  if (e.target.matches("[data-gross]")) {
    $("#gross img").src = e.target.src;
    $("#gross .gross-info").textContent = e.target.dataset.info || "";
    $("#gross").hidden = false;
  } else if (e.target.closest("#gross")) $("#gross").hidden = true;
});

ladeStatus(); ladeSets(); ladeJobs();
setInterval(ladeStatus, 3000);
setInterval(ladeJobs, 2000);
