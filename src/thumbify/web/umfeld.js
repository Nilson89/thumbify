// Startseiten-Ansicht: zeigt das eigene Thumbnail zwischen anderen Videos (Startseite, Vorschlagsliste, Handy).
const U = { bilder: [], k: 0, sammlungen: [], reihe: [], platz: 0, laedt: false };
const uMerk = (() => { try { return JSON.parse(localStorage.getItem("thumbify-umfeld") || "{}"); } catch (_) { return {}; } })();
const uSpeichern = () => localStorage.setItem("thumbify-umfeld", JSON.stringify(uMerk));
const PLATZHALTER = Array.from({ length: 24 }, (_, k) => ({ id: "", farbe: `linear-gradient(${k * 47 % 180}deg, hsl(${k * 67 % 360} 45% 38%), hsl(${(k * 67 + 50) % 360} 50% 58%))`,
  titel: ["Beispielvideo mit einem mittellangen Titel", "Kurzer Titel", "Ein ziemlich langer Beispieltitel, der in der Ansicht über zwei Zeilen läuft und abgeschnitten wird"][k % 3],
  kanal: `Beispielkanal ${k + 1}`, dauer: `${k % 17 + 3}:${String(k * 13 % 60).padStart(2, "0")}`, alter: `vor ${k % 6 + 2} Tagen` }));

// ---------------------------------------------------------------- Links aus der Zwischenablage
const VIDEO = /(?:youtube\.com)?\/watch\?(?:[^"'\s]*?&)?v=([\w-]{11})/, ALLE = /(?:youtube\.com\/watch\?(?:[^"'\s]*?&)?v=|youtu\.be\/)([\w-]{11})/g;
const DAUER = /^(?:\d{1,2}:)?\d{1,2}:\d{2}$/;
const ALTER = /\bvor \d+ (?:Sek|Min|Std|Stunde|Tag|Woche|Monat|Jahr)[a-zä]*\.?|\b\d+ (?:second|minute|hour|day|week|month|year)s? ago\b/i;
const AUFRUFE = /[\d.,]+\s?(?:Tsd\.?|Mio\.?|Mrd\.?|[KMB])?\s(?:Aufrufe|views)\b/i;
function leseVideos(html, text) {
  const videos = new Map();
  if (html) {
    const doc = new DOMParser().parseFromString(html, "text/html");  // führt nichts aus und lädt nichts nach
    doc.querySelectorAll("script, style").forEach((x) => x.remove());
    let akt = null;
    // Reihenfolge im Dokument: Link mit Bild und Laufzeit, Link mit Titel, dann Kanal, Aufrufe und Alter
    const lauf = doc.createTreeWalker(doc.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    while (lauf.nextNode()) {
      const n = lauf.currentNode;
      if (n.nodeType === 1) {
        if (n.tagName !== "A") continue;
        const href = n.getAttribute("href") || "", id = href.match(VIDEO)?.[1];
        if (id) { if (!videos.has(id)) videos.set(id, { id, titel: "", dauer: "", text: "" }); akt = videos.get(id); const t = n.textContent.trim().replace(/\s+/g, " "); if (!DAUER.test(t) && t.length > akt.titel.length) akt.titel = t; }
        else if (/\/shorts\//.test(href)) akt = null;
      } else if (akt) {
        const t = n.data.trim();
        if (!akt.dauer && DAUER.test(t)) akt.dauer = t;
        if (t && akt.text.length < 600) akt.text += " " + t;
      }
    }
  }
  if (!videos.size) for (const m of (text || "").matchAll(ALLE)) videos.set(m[1], { id: m[1], titel: "", dauer: "", text: "" });
  return [...videos.values()].map((v) => ({ id: v.id, titel: v.titel, dauer: v.dauer, alter: v.text.match(ALTER)?.[0] || "", aufrufe: v.text.match(AUFRUFE)?.[0] || "" }));
}

// ---------------------------------------------------------------- Anzeige
const uMischen = (a) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const uAktiv = () => U.sammlungen.find((s) => s.name === uMerk.sammlung);
function uNeu() {
  const s = uAktiv(), vids = s ? s.videos.map((v) => ({ ...v, src: media(`sammlungen/${s.name}/${v.datei}`) })) : [];
  U.reihe = uMischen(vids);
  if (U.reihe.length < 11) U.reihe.push(...uMischen(PLATZHALTER).slice(0, 11 - U.reihe.length));  // kleine Sammlung auffüllen
  // immer im ersten sichtbaren Bereich, aber möglichst nicht am selben Platz wie eben
  const max = { start: 8, liste: 7, handy: 3 }[$("#u-ansicht").value], alt = U.platz;
  do U.platz = Math.floor(Math.random() * max); while (U.platz === alt);
  uZeichne();
}
function uKarte(v) {
  const farbe = `hsl(${[...(v.kanal || "x")].reduce((a, c) => a + c.charCodeAt(0) * 7, 0) % 360} 45% 42%)`;
  return `<div class="u-video"><div class="u-bild"${v.farbe ? ` style="background:${v.farbe}"` : ""}>${v.src ? `<img src="${esc(v.src)}" alt="" ${v.eigen ? `id="u-eigen"` : ""}>` : ""}${v.dauer ? `<span class="u-dauer">${esc(v.dauer)}</span>` : ""}</div>
    <div class="u-info"><div class="u-avatar" style="background:${farbe}">${esc((v.kanal || "?")[0].toUpperCase())}</div><div><div class="u-name"${v.eigen ? ` id="u-eigen-titel"` : ""}>${esc(v.titel)}</div>
    <div class="u-meta"><span${v.eigen ? ` id="u-eigen-kanal"` : ""}>${esc(v.kanal)}</span><br>${esc([v.aufrufe, v.alter].filter(Boolean).join(" · "))}</div></div></div>
    ${v.id ? `<button type="button" class="u-weg" data-uweg="${esc(v.id)}" title="Aus der Sammlung entfernen">×</button>` : ""}</div>`;
}
const uTitel = () => uMerk.titel || "Dein Videotitel steht hier", uKanal = () => uMerk.kanal || "Dein Kanal";
function uZeichne() {
  const a = $("#u-ansicht").value, oben = $("#u-seite").scrollTop, vids = [...U.reihe];
  vids.splice(U.platz, 0, { eigen: true, src: U.bilder[U.k], titel: uTitel(), kanal: uKanal(), dauer: "12:34", alter: "vor 2 Stunden" });
  const karten = vids.map(uKarte).join("");
  $("#u-seite").innerHTML = a === "start" ? `<div class="u-kopf"><div></div></div><div class="u-start"><div class="u-menue">${"<i></i>".repeat(12)}</div><div class="u-raster">${karten}</div></div>`
    : a === "liste" ? `<div class="u-liste"><div><div class="u-player"></div></div><div class="u-reihe">${karten}</div></div>`
    : `<div class="u-handy"><div class="u-kopf"><div></div></div><div class="u-reihe">${karten}</div></div>`;
  $("#u-seite").scrollTop = oben;
  uLeiste();
}
function uLeiste() {
  $("#umfeld").className = "umfeld " + (uMerk.hell ? "hell" : "dunkel");
  $("#u-modus").textContent = uMerk.hell ? "Light Mode" : "Dark Mode";
  $("#u-nummer").textContent = `Fassung ${U.k + 1} von ${U.bilder.length}`;
  $("#u-zurueck").disabled = $("#u-vor").disabled = U.bilder.length < 2;
  $("#u-sammlung").innerHTML = `<option value="">Platzhalter</option>` + U.sammlungen.map((s) => `<option value="${esc(s.name)}" ${s.name === uMerk.sammlung ? "selected" : ""}>${esc(s.name)} (${s.videos.length})</option>`).join("");
}
function uFassung(d) {
  if (U.bilder.length < 2) return;
  U.k = (U.k + d + U.bilder.length) % U.bilder.length;
  $("#u-eigen").src = U.bilder[U.k];  // nur das Bild tauschen, alles andere bleibt stehen
  uLeiste();
}
async function uLaden() {
  U.sammlungen = await api("/api/sammlungen");
  if (!uAktiv()) uMerk.sammlung = U.sammlungen[0]?.name || "";
}
async function oeffneUmfeld(src, ctx = {}) {
  try {
    U.bilder = ctx.thumb ? ctx.thumb.bilder.map((b) => url(ctx.thumb, b)) : ctx.eigene || [src];
    if (!U.bilder.includes(src)) U.bilder.unshift(src);
    U.k = U.bilder.indexOf(src);
    await uLaden();
    $("#u-ansicht").value = uMerk.ansicht || "start"; $("#u-titel").value = uMerk.titel || ""; $("#u-kanal").value = uMerk.kanal || "";
    $("#u-dialog").hidden = true; $("#umfeld").hidden = false;
    document.activeElement?.blur();
    uNeu();
  } catch (x) { zeige(x); }
}

// ---------------------------------------------------------------- Bedienung
$("#u-zu").onclick = () => $("#umfeld").hidden = true;
$("#u-ansicht").onchange = (e) => { uMerk.ansicht = e.target.value; uSpeichern(); $("#u-seite").scrollTop = 0; uNeu(); e.target.blur(); };
$("#u-modus").onclick = () => { uMerk.hell = !uMerk.hell; uSpeichern(); uLeiste(); };
$("#u-sammlung").onchange = (e) => { uMerk.sammlung = e.target.value; uSpeichern(); uNeu(); e.target.blur(); };
$("#u-titel").oninput = (e) => { uMerk.titel = e.target.value; uSpeichern(); $("#u-eigen-titel").textContent = uTitel(); };
$("#u-kanal").oninput = (e) => { uMerk.kanal = e.target.value; uSpeichern(); $("#u-eigen-kanal").textContent = uKanal(); };
$("#u-mischen").onclick = () => { $("#u-seite").scrollTop = 0; uNeu(); };
$("#u-zurueck").onclick = () => uFassung(-1);
$("#u-vor").onclick = () => uFassung(1);
$("#u-seite").onclick = async (e) => {
  const id = e.target.dataset.uweg;
  if (!id) return;
  try {
    await api(`/api/sammlungen/${encodeURIComponent(uMerk.sammlung)}/videos/${encodeURIComponent(id)}`, { method: "DELETE" });
    const k = U.reihe.findIndex((v) => v.id === id);
    U.reihe.splice(k, 1); if (k < U.platz) U.platz--;
    await uLaden(); uZeichne();
  } catch (x) { zeige(x); }
};
document.addEventListener("keydown", (e) => {
  if ($("#umfeld").hidden) return;
  if (e.key === "Escape") { if ($("#u-dialog").hidden) $("#umfeld").hidden = true; else $("#u-dialog").hidden = true; e.stopImmediatePropagation(); }
  else if (!e.target.matches("input, select, textarea") && $("#u-dialog").hidden && (e.key === "ArrowLeft" || e.key === "ArrowRight")) { e.preventDefault(); uFassung(e.key === "ArrowLeft" ? -1 : 1); }
}, true);

// ---------------------------------------------------------------- Vergleichsvideos einfügen
const ABLAGE = $("#u-ablage").innerHTML;
$("#u-einfuegen").onclick = () => {
  $("#u-name").value = uMerk.sammlung || "Startseite"; $("#u-ablage").innerHTML = ABLAGE;
  $("#u-loeschen-zeile").hidden = !uAktiv(); $("#u-loeschen").textContent = `Sammlung „${uMerk.sammlung}“ löschen`; delete $("#u-loeschen").dataset.sicher;
  $("#u-dialog").hidden = false; $("#u-ablage").focus();
};
$("#u-dialog-zu").onclick = () => $("#u-dialog").hidden = true;
async function uHolen(text, anfrage) {
  if (U.laedt) return;
  U.laedt = true; $("#u-ablage").textContent = text;
  try {
    const r = await anfrage($("#u-name").value.trim() || "Startseite");
    uMerk.sammlung = r.name; uSpeichern();
    await uLaden(); $("#u-dialog").hidden = true; $("#u-seite").scrollTop = 0; uNeu();
    alertBox(`${r.neu} Videos übernommen${r.fehlgeschlagen ? `, ${r.fehlgeschlagen} nicht ladbar` : ""}. Einzelne entfernst du mit dem × am Bild.`, "gruen");
  } catch (x) { $("#u-ablage").innerHTML = ABLAGE; zeige(x); }
  U.laedt = false;
}
document.addEventListener("paste", (e) => {
  if ($("#umfeld").hidden) return;
  const d = e.clipboardData, dateien = [...d.files].filter((f) => f.type.startsWith("image/")), videos = leseVideos(d.getData("text/html"), d.getData("text/plain"));
  if ($("#u-dialog").hidden || (!videos.length && !dateien.length)) {
    if (!$("#u-dialog").hidden && !e.target.matches("input")) alertBox("In der Zwischenablage sind keine YouTube-Videos. Auf der YouTube-Seite erst Strg + A, dann Strg + C drücken.");
    return;  // normales Einfügen, zum Beispiel in das Titelfeld
  }
  e.preventDefault();
  if (videos.length) uHolen(`${Math.min(videos.length, 60)} Videos gefunden, Thumbnails werden geladen …`, (name) => api("/api/sammlungen", { method: "POST", body: { name, videos } }));
  else uBilder(dateien);
});
function uBilder(dateien) {
  const fd = new FormData(); dateien.forEach((f) => fd.append("bilder", f));
  uHolen("Bilder werden übernommen …", (name) => api(`/api/sammlungen/${encodeURIComponent(name)}/bilder`, { method: "POST", body: fd }));
}
$("#u-dialog").ondragover = (e) => { e.preventDefault(); $("#u-ablage").classList.add("drueber"); };
$("#u-dialog").ondragleave = () => $("#u-ablage").classList.remove("drueber");
$("#u-dialog").ondrop = (e) => {
  e.preventDefault(); $("#u-ablage").classList.remove("drueber");
  const b = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
  if (b.length) uBilder(b);
};
$("#u-loeschen").onclick = async (e) => {
  if (!e.target.dataset.sicher) { e.target.dataset.sicher = 1; e.target.textContent = "Wirklich löschen? Noch einmal klicken"; return; }
  try { await api(`/api/sammlungen/${encodeURIComponent(uMerk.sammlung)}`, { method: "DELETE" }); uMerk.sammlung = ""; await uLaden(); uSpeichern(); $("#u-dialog").hidden = true; uNeu(); } catch (x) { zeige(x); }
};
