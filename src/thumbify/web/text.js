// Text-Editor: Textebenen auf ein Thumbnail legen. Gezeichnet wird auf einem Canvas in voller Bildgröße,
// gespeichert wird genau dieses Bild. Die Ebenen bleiben in thumb.json und lassen sich später ändern.
const STANDARD = { text: "DEIN TEXT", familie: "Impact", schnitt: "Regular", groesse: 170, farbe: "#ffffff", zeilen: 1.05, ausrichtung: "center", drehung: 0,
  rand: true, randFarbe: "#000000", randBreite: 10, box: false, boxFarbe: "#e30613", boxDeckung: 100, boxAbstand: 30, boxRadius: 12 };
const STIL = Object.keys(STANDARD).filter((k) => k !== "text");
const ed = { thumb: null, basis: null, ziel: null, img: null, ebenen: [], aktiv: -1, schriften: null, geladen: new Map(), entwuerfe: new Map(), zug: null, linien: [], lauf: 0 };
const leinwand = $("#text-canvas"), mini = $("#text-mini"), tf = $("#text-form");

// ---------------------------------------------------------------- Schriften
const schnittVon = (e) => {
  const f = ed.schriften.find((x) => x.familie === e.familie);
  return f && (f.schnitte.find((s) => s.name === e.schnitt) || f.schnitte.find((s) => s.name === "Regular") || f.schnitte[0]);
};
function ladeSchrift(s) {
  if (!ed.geladen.has(s.id)) {
    // Einzelne alte Schriften lehnt der Browser als Datei ab, dann über den Namen aus dem System
    const f = ed.schriften.find((x) => x.schnitte.includes(s)).familie, namen = [`${f} ${s.name}`, ...(s.name === "Regular" ? [f] : [])];
    const ff = new FontFace("tf-" + s.id, [`url(/api/schriften/${s.id})`, ...namen.map((n) => `local("${n.replace(/["\\]/g, "")}")`)].join(", "), { weight: s.bereich || "400" });
    ed.geladen.set(s.id, ff.load().then((x) => { document.fonts.add(x); return true; }).catch(() => false));
  }
  return ed.geladen.get(s.id);
}
async function ladeEbenenSchriften() {
  const ok = await Promise.all(ed.ebenen.map((e) => { const s = schnittVon(e); return s ? ladeSchrift(s) : false; }));
  const fehlt = [...new Set(ed.ebenen.filter((_, k) => !ok[k]).map((e) => e.familie))];
  $("#text-schrift-fehlt").textContent = fehlt.length ? `Diese Schrift lässt sich nicht laden: ${fehlt.join(", ")}. Gezeigt wird eine Ersatzschrift.` : "";
}
const fontCss = (e) => { const s = schnittVon(e); return `${s?.gewicht || 400} ${e.groesse}px ${s ? `"tf-${s.id}", ` : ""}sans-serif`; };

// ---------------------------------------------------------------- Zeichnen
// Maße einer Ebene relativ zu ihrer Mitte (e.x, e.y), ohne Drehung
function masse(g, e) {
  g.font = fontCss(e); g.textAlign = "left"; g.textBaseline = "alphabetic";
  const zeilen = e.text.split("\n"), ms = zeilen.map((z) => g.measureText(z || " "));
  const abstand = e.groesse * e.zeilen, links = ms.map((m) => -m.actualBoundingBoxLeft), breiten = ms.map((m, k) => zeilen[k].trim() ? m.actualBoundingBoxLeft + m.actualBoundingBoxRight : 0);
  const b = Math.max(...breiten, 1), oben = ms[0].actualBoundingBoxAscent || e.groesse * 0.7, unten = ms.at(-1).actualBoundingBoxDescent;
  const h = Math.max(oben + abstand * (zeilen.length - 1) + unten, 1);
  const frei = { left: 0, center: 0.5, right: 1 }[e.ausrichtung];
  const pos = zeilen.map((z, k) => ({ z, x: -b / 2 + (b - breiten[k]) * frei - links[k], y: -h / 2 + oben + abstand * k }));
  const extra = Math.max(e.box ? e.boxAbstand : 0, e.rand ? e.randBreite : 0);
  return { b, h, pos, B: b + 2 * extra, H: h + 2 * extra };
}
function zeichne(g, auswahl) {
  const { width: W, height: H } = g.canvas;
  g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1; g.clearRect(0, 0, W, H); g.drawImage(ed.img, 0, 0, W, H);
  ed.ebenen.forEach((e, k) => {
    if (!e.text.trim()) return;
    const m = masse(g, e);
    g.save(); g.translate(e.x, e.y); g.rotate(e.drehung * Math.PI / 180);
    if (e.box) {
      const p = e.boxAbstand, w = m.b + 2 * p, h = m.h + 2 * p;
      g.globalAlpha = e.boxDeckung / 100; g.fillStyle = e.boxFarbe; g.beginPath(); g.roundRect(-w / 2, -h / 2, w, h, Math.min(e.boxRadius, w / 2, h / 2)); g.fill(); g.globalAlpha = 1;
    }
    if (e.rand && e.randBreite > 0) {
      g.lineJoin = "round"; g.strokeStyle = e.randFarbe; g.lineWidth = 2 * e.randBreite;
      m.pos.forEach((p) => g.strokeText(p.z, p.x, p.y));
    }
    g.fillStyle = e.farbe; m.pos.forEach((p) => g.fillText(p.z, p.x, p.y));
    if (auswahl && k === ed.aktiv) {
      g.strokeStyle = "#ff8a1f"; g.lineWidth = 3; g.setLineDash([12, 8]); g.strokeRect(-m.B / 2, -m.H / 2, m.B, m.H); g.setLineDash([]);
      g.fillStyle = "#ff8a1f"; g.fillRect(m.B / 2 - 13, m.H / 2 - 13, 26, 26);
    }
    g.restore();
  });
}
// Sichtbarer Umriss einer Ebene im Bild (Box oder Schrift, ohne Rand), auch gedreht
function umriss(g, e) {
  const m = masse(g, e), p = e.box ? e.boxAbstand : 0, r = e.drehung * Math.PI / 180, c = Math.abs(Math.cos(r)), s = Math.abs(Math.sin(r));
  const w = m.b + 2 * p, h = m.h + 2 * p;
  return { bw: (w * c + h * s) / 2, bh: (w * s + h * c) / 2 };
}
// Einrasten beim Verschieben: linke/rechte Kante und Mitte (bzw. oben/unten/Mitte) an anderen Ebenen und an der Bildmitte.
// Merkt sich die Hilfslinien in ed.linien.
function einrasten(g, e) {
  const { width: W, height: H } = g.canvas, nah = 8 * W / leinwand.getBoundingClientRect().width, u = umriss(g, e);
  const andere = ed.ebenen.filter((a) => a !== e && a.text.trim()).map((a) => ({ a, ...umriss(g, a) }));
  ed.linien = [];
  for (const [k, halb, mitte, quer, qHalb, qEnde] of [["x", "bw", W / 2, "y", "bh", H], ["y", "bh", H / 2, "x", "bw", W]]) {
    const ziele = [{ pos: mitte, art: "mitte", bild: true }];
    andere.forEach((o) => ziele.push({ pos: o.a[k], art: "mitte", o }, { pos: o.a[k] - o[halb], art: "kante", o }, { pos: o.a[k] + o[halb], art: "kante", o }));
    let best = null;
    for (const z of ziele) for (const d of z.art === "mitte" ? [0] : [-u[halb], u[halb]]) {
      const weg = z.pos - (e[k] + d);
      if (Math.abs(weg) <= nah && (!best || Math.abs(weg) < Math.abs(best.weg))) best = { weg };
    }
    if (!best) continue;
    e[k] += best.weg;
    // alle Linien zeigen, die jetzt genau passen
    for (const z of ziele) if ((z.art === "mitte" ? [0] : [-u[halb], u[halb]]).some((d) => Math.abs(z.pos - (e[k] + d)) < 0.5)) ed.linien.push({ k, quer, qHalb, qEnde, ...z });
  }
}
function zeichneLinien(g) {
  const e = ed.ebenen[ed.aktiv];
  if (!e || !ed.linien.length) return;
  const u = umriss(g, e);
  g.save(); g.lineWidth = 3;
  for (const l of ed.linien) {
    const von = l.bild ? 0 : Math.min(e[l.quer] - u[l.qHalb], l.o.a[l.quer] - l.o[l.qHalb]) - 24, bis = l.bild ? l.qEnde : Math.max(e[l.quer] + u[l.qHalb], l.o.a[l.quer] + l.o[l.qHalb]) + 24;
    g.strokeStyle = l.bild ? "#ff3df2" : "#22e0ff"; g.beginPath();
    if (l.k === "x") { g.moveTo(l.pos, von); g.lineTo(l.pos, bis); } else { g.moveTo(von, l.pos); g.lineTo(bis, l.pos); }
    g.stroke();
  }
  g.restore();
}
// Anzeige der Videolänge: YouTube legt sie unten rechts über das Bild (nur Hilfe, wird nicht gespeichert)
const laenge = (W, H) => ({ x: W * 0.885, y: H * 0.885, w: W * 0.1, h: H * 0.085 });
function aktualisiere() {
  if (!ed.img) return;
  const g = leinwand.getContext("2d"), W = leinwand.width, H = leinwand.height;
  zeichne(g, false);
  const mg = mini.getContext("2d"); mg.imageSmoothingQuality = "high"; mg.drawImage(leinwand, 0, 0, mini.width, mini.height);
  zeichne(g, true);
  const l = laenge(W, H);
  g.fillStyle = "rgba(0,0,0,.75)"; g.beginPath(); g.roundRect(l.x, l.y, l.w, l.h, 10); g.fill();
  g.fillStyle = "#fff"; g.font = `600 ${l.h * 0.62}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("12:34", l.x + l.w / 2, l.y + l.h / 2);
  zeichneLinien(g);
  hinweise(g, W, H);
}
function hinweise(g, W, H) {
  const e = ed.ebenen[ed.aktiv], out = [];
  if (e && e.text.trim()) {
    const m = masse(g, e), r = e.drehung * Math.PI / 180, c = Math.abs(Math.cos(r)), s = Math.abs(Math.sin(r));
    const bw = (m.B * c + m.H * s) / 2, bh = (m.B * s + m.H * c) / 2, l = laenge(W, H);
    if (e.x + bw > l.x && e.y + bh > l.y && e.x - bw < l.x + l.w && e.y - bh < l.y + l.h) out.push("Der Text liegt unter der Videolänge, die YouTube unten rechts einblendet.");
    if (e.x - bw < 0 || e.y - bh < 0 || e.x + bw > W || e.y + bh > H) out.push("Der Text ragt über den Bildrand.");
    if (e.groesse * 0.7 * 94 / H < 7) out.push("In der kleinsten Ansicht ist dieser Text kaum lesbar. Größer oder weniger Wörter probieren.");
  }
  $("#text-hinweise").innerHTML = out.map((t) => `<li>${esc(t)}</li>`).join("");
}

// ---------------------------------------------------------------- Bedienfelder
function fuelleFamilien() {
  const q = $("#text-suche").value.trim().toLowerCase(), e = ed.ebenen[ed.aktiv];
  const treffer = ed.schriften.filter((f) => !q || f.familie.toLowerCase().includes(q));
  tf.familie.innerHTML = treffer.map((f) => `<option ${f.familie === e?.familie ? "selected" : ""}>${esc(f.familie)}</option>`).join("");
}
function fuelleSchnitte() {
  const e = ed.ebenen[ed.aktiv], f = ed.schriften.find((x) => x.familie === e.familie), s = schnittVon(e);
  tf.schnitt.innerHTML = f ? f.schnitte.map((x) => `<option ${x === s ? "selected" : ""}>${esc(x.name)}</option>`).join("") : `<option>${esc(e.schnitt)}</option>`;
}
function zeigeEbenen() {
  $("#text-ebenen").innerHTML = ed.ebenen.map((e, k) => `<li class="${k === ed.aktiv ? "aktiv" : ""}" data-ebene="${k}"><span>${esc(e.text.replace(/\n/g, " ").slice(0, 26) || "(leer)")}</span>
    <span class="ebene-knoepfe"><button type="button" class="zweit" data-hoch="${k}" title="Eine Ebene nach vorn" ${k === ed.ebenen.length - 1 ? "disabled" : ""}>↑</button><button type="button" class="zweit" data-kopie="${k}" title="Duplizieren">⧉</button><button type="button" class="zweit" data-weg="${k}" title="Löschen">×</button></span></li>`).reverse().join("");
}
function waehle(k) {
  ed.aktiv = k;
  zeigeEbenen();
  const e = ed.ebenen[k];
  tf.hidden = !e;
  if (e) {
    for (const el of tf.elements) {
      if (!(el.name in e) || el.name === "familie" || el.name === "schnitt") continue;
      if (el.type === "checkbox") el.checked = e[el.name]; else el.value = e[el.name];
    }
    fuelleFamilien(); fuelleSchnitte(); zeigeWerte();
  }
  aktualisiere();
}
function zeigeWerte() {
  const e = ed.ebenen[ed.aktiv];
  $$("output[data-fuer]", tf).forEach((o) => o.value = e[o.dataset.fuer] + (o.dataset.einheit || ""));
  $("#rand-felder").hidden = !e.rand; $("#box-felder").hidden = !e.box;
}
async function neueSchriftZeichnen() { const n = ++ed.lauf; await ladeEbenenSchriften(); if (n === ed.lauf) aktualisiere(); }
tf.addEventListener("input", (ev) => {
  const el = ev.target, e = ed.ebenen[ed.aktiv];
  if (!e || !el.name) return;
  e[el.name] = el.type === "checkbox" ? el.checked : el.type === "range" ? +el.value : el.value;
  if (el.name === "familie") { e.schnitt = schnittVon(e).name; fuelleSchnitte(); }
  if (el.name === "text") zeigeEbenen();
  zeigeWerte();
  if (el.name === "familie" || el.name === "schnitt") neueSchriftZeichnen(); else aktualisiere();
});
tf.onsubmit = (e) => e.preventDefault();
$("#text-suche").oninput = fuelleFamilien;

function neueEbene(vorlage) {
  const W = leinwand.width, H = leinwand.height;
  let stil = {};
  try { stil = JSON.parse(localStorage.getItem("thumbify-textstil") || "{}"); } catch (_) { /* Standard nutzen */ }
  const e = vorlage ? { ...vorlage, x: vorlage.x + 40, y: vorlage.y + 40 } : { ...STANDARD, ...stil, x: W * 0.3, y: H * (0.25 + 0.25 * (ed.ebenen.length % 3)) };
  if (!ed.schriften.some((f) => f.familie === e.familie) && !vorlage) { e.familie = ed.schriften[0]?.familie || "sans-serif"; e.schnitt = "Regular"; }
  ed.ebenen.push(e); waehle(ed.ebenen.length - 1); neueSchriftZeichnen();
  tf.text.focus(); tf.text.select();
}
$("#text-neu").onclick = () => neueEbene();
$("#text-ebenen").onclick = (ev) => {
  const d = ev.target.dataset;
  if (d.weg) { ed.ebenen.splice(+d.weg, 1); waehle(Math.min(ed.aktiv, ed.ebenen.length - 1)); }
  else if (d.kopie) neueEbene(ed.ebenen[+d.kopie]);
  else if (d.hoch) { const k = +d.hoch; [ed.ebenen[k], ed.ebenen[k + 1]] = [ed.ebenen[k + 1], ed.ebenen[k]]; waehle(k + 1); }
  else { const li = ev.target.closest("[data-ebene]"); if (li) waehle(+li.dataset.ebene); }
};

// ---------------------------------------------------------------- Maus und Tastatur auf dem Bild
const punkt = (ev) => { const r = leinwand.getBoundingClientRect(); return { x: (ev.clientX - r.left) * leinwand.width / r.width, y: (ev.clientY - r.top) * leinwand.height / r.height }; };
const lokal = (e, p) => { const r = -e.drehung * Math.PI / 180, dx = p.x - e.x, dy = p.y - e.y; return { x: dx * Math.cos(r) - dy * Math.sin(r), y: dx * Math.sin(r) + dy * Math.cos(r) }; };
leinwand.onpointerdown = (ev) => {
  const p = punkt(ev), g = leinwand.getContext("2d"), a = ed.ebenen[ed.aktiv];
  if (a && a.text.trim()) {
    const m = masse(g, a), q = lokal(a, p);
    if (Math.hypot(q.x - m.B / 2, q.y - m.H / 2) < 34) ed.zug = { art: "groesse", start: Math.hypot(q.x, q.y), groesse: a.groesse };
  }
  if (!ed.zug) {
    let k = ed.ebenen.length - 1;
    for (; k >= 0; k--) { const e = ed.ebenen[k]; if (!e.text.trim()) continue; const m = masse(g, e), q = lokal(e, p); if (Math.abs(q.x) <= m.B / 2 && Math.abs(q.y) <= m.H / 2) break; }
    if (k !== ed.aktiv) waehle(k);
    if (k >= 0) ed.zug = { art: "schieben", dx: ed.ebenen[k].x - p.x, dy: ed.ebenen[k].y - p.y };
  }
  if (ed.zug) leinwand.setPointerCapture(ev.pointerId);
};
leinwand.onpointermove = (ev) => {
  if (!ed.zug) return;
  const p = punkt(ev), e = ed.ebenen[ed.aktiv];
  if (ed.zug.art === "schieben") { 
    e.x = Math.round(p.x + ed.zug.dx); e.y = Math.round(p.y + ed.zug.dy); ed.linien = [];
    if (!ev.altKey && e.text.trim()) einrasten(leinwand.getContext("2d"), e);
  }
  else { const q = lokal(e, p); e.groesse = Math.round(Math.max(+tf.groesse.min, Math.min(+tf.groesse.max, ed.zug.groesse * Math.hypot(q.x, q.y) / Math.max(ed.zug.start, 1)))); tf.groesse.value = e.groesse; zeigeWerte(); }
  aktualisiere();
};
leinwand.onpointerup = leinwand.onpointercancel = () => { ed.zug = null; ed.linien = []; aktualisiere(); };
leinwand.ondblclick = () => { if (ed.aktiv >= 0) { tf.text.focus(); tf.text.select(); } };
leinwand.onkeydown = (ev) => {
  const e = ed.ebenen[ed.aktiv], s = ev.shiftKey ? 20 : 2, r = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s] }[ev.key];
  if (e && r) { ev.preventDefault(); e.x += r[0]; e.y += r[1]; aktualisiere(); }
};

// ---------------------------------------------------------------- Öffnen, Schließen, Speichern
const entwurfId = () => `${ed.thumb.id}/${ed.ziel || ed.basis}`;
async function oeffneText(thumb, bild) {
  try {
    ed.schriften ||= await api("/api/schriften");
    const alt = thumb.texte?.[bild], basis = alt ? alt.basis : bild;
    const img = new Image(); img.src = media(`thumbs/${thumb.id}/${basis}`); await img.decode();
    Object.assign(ed, { thumb, basis, ziel: alt ? bild : null, img, aktiv: -1, zug: null, linien: [] });
    leinwand.width = img.naturalWidth; leinwand.height = img.naturalHeight;
    mini.width = 336; mini.height = Math.round(336 * leinwand.height / leinwand.width);
    // nicht gespeicherte Änderungen aus dieser Sitzung gehen vor
    ed.ebenen = ed.entwuerfe.get(entwurfId()) || (alt ? alt.ebenen.map((e) => ({ ...STANDARD, ...e })) : []);
    $("#text-suche").value = "";
    $("#text-speichern").textContent = alt ? "Änderungen speichern" : "Speichern";
    $("#text-variante").hidden = !alt;
    $("#check").hidden = true; $("#text-editor").hidden = false;
    if (ed.ebenen.length) { waehle(ed.ebenen.length - 1); await neueSchriftZeichnen(); } else neueEbene();
  } catch (x) { zeige(x); }
}
function schliesseText() {
  ed.entwuerfe.set(entwurfId(), ed.ebenen);
  $("#text-editor").hidden = true;
}
$("#text-zu").onclick = schliesseText;
async function speichereText(neu) {
  const ebenen = ed.ebenen.filter((e) => e.text.trim());
  if (!ebenen.length) return alertBox("Es gibt noch keinen Text zum Speichern.");
  const knoepfe = [$("#text-speichern"), $("#text-variante")];
  knoepfe.forEach((b) => b.disabled = true);
  try {
    await ladeEbenenSchriften();
    const c = document.createElement("canvas"); c.width = leinwand.width; c.height = leinwand.height;
    zeichne(c.getContext("2d"), false);
    const fd = new FormData();
    fd.append("png", await new Promise((ok) => c.toBlob(ok, "image/png")), "text.png");
    fd.append("basis", ed.basis); fd.append("ebenen", JSON.stringify(ebenen)); fd.append("ziel", neu ? "" : ed.ziel || "");
    const r = await api(`/api/thumbs/${ed.thumb.id}/text`, { method: "POST", body: fd });
    const a = ed.ebenen[ed.aktiv] || ebenen.at(-1);
    localStorage.setItem("thumbify-textstil", JSON.stringify(Object.fromEntries(STIL.map((k) => [k, a[k]]))));
    ed.entwuerfe.delete(entwurfId());
    $("#text-editor").hidden = true;
    await ladeThumbs();
  } catch (x) { zeige(x); }
  knoepfe.forEach((b) => b.disabled = false);
}
$("#text-speichern").onclick = () => speichereText(false);
$("#text-variante").onclick = () => speichereText(true);
