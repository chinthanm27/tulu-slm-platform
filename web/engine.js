/* Tulu in the browser: the same translator, OCR and script converter as app.py, without a server.
 *
 * The website calls api(url, body) exactly as it would call the Python server; this engine answers
 * those calls locally. Models run with ONNX Runtime Web (loaded on first use).
 * Works in the browser (window.TuluEngine) and in Node for testing (module.exports).
 */
(function (root) {
  "use strict";

  const SPECIALS = ["<pad>", "<s>", "</s>", "<unk>", "<2en>", "<2kn>", "<2tcy>"];
  const PAD = 0, BOS = 1, EOS = 2;
  const MAX_LEN = 100, BEAM = 4, LEN_PENALTY = 0.8;
  const H = 32, MAX_W = 640;

  function createEngine(opts) {
    const base = opts.base || "models/";
    const fetchJSON = opts.fetchJSON;      // url -> object
    const fetchBytes = opts.fetchBytes;    // url -> Uint8Array
    const getOrt = opts.getOrt;            // () -> Promise<ort>
    const E = { onStatus: () => {} };

    // ------------------------------------------------------------------ scripts
    const KN_START = 0x0C80, KN_END = 0x0CFF, ML_START = 0x0D00, ML_END = 0x0D7F, OFFSET = ML_START - KN_START;
    const TG_START = 0x11380, TG_END = 0x113FF;
    const CONJOINER = 0x113D0, VIRAMA = 0x113CE, LOOPED_VIRAMA = 0x113CF, REPHA = 0x113D1, GEMINATION = 0x113D2;
    const KN_VIRAMA = 0x0CCD, ZWNJ = 0x200C, ZWJ = 0x200D;
    let K2T = null, T2K = null, KN_CONS = null, SURYA = null;

    async function loadScripts() {
      if (K2T) return;
      const m = await fetchJSON(base + "scripts.json");
      K2T = new Map(m.k2t.map(([a, b]) => [a, b]));
      T2K = new Map(m.t2k.map(([a, b]) => [a, b]));
      KN_CONS = new Set(m.kn_cons);
      SURYA = new Set(m.surya);
    }

    const cps = s => Array.from(s, c => c.codePointAt(0));
    const fromCps = a => String.fromCodePoint(...a);

    function kannadaToLipi(t) { return fromCps(cps(t).map(c => (c >= KN_START && c <= KN_END) ? c + OFFSET : c)); }
    function lipiToKannada(t) { return fromCps(cps(t).map(c => (c >= ML_START && c <= ML_END) ? c - OFFSET : c)); }

    function detectScript(text) {
      let kn = 0, ml = 0, lat = 0, tg = 0;
      for (const c of cps(text)) {
        if (c >= KN_START && c <= KN_END) kn++;
        else if (c >= ML_START && c <= ML_END) ml++;
        else if (c >= TG_START && c <= TG_END) tg++;
        else if (c < 128 && /[A-Za-z]/.test(String.fromCharCode(c))) lat++;
      }
      // same tie order as Python's max() over (count, name) tuples
      const best = [[kn, "kannada"], [ml, "lipi"], [tg, "tigalari"], [lat, "latin"]]
        .reduce((a, b) => (b[0] > a[0] || (b[0] === a[0] && b[1] > a[1])) ? b : a);
      return best[0] > 0 ? best[1] : "unknown";
    }

    function kannadaToTigalari(text) {
      const t = cps(text), out = [];
      let i = 0;
      while (i < t.length) {
        const c = t[i];
        if (c === KN_VIRAMA) {
          let j = i + 1;
          while (j < t.length && t[j] === ZWJ) j++;
          const nxt = j < t.length ? t[j] : null, prev = i ? t[i - 1] : null;
          if (KN_CONS.has(nxt)) out.push(CONJOINER);
          else if (nxt === ZWNJ) { out.push(VIRAMA); j++; }
          else out.push(SURYA.has(prev) ? LOOPED_VIRAMA : VIRAMA);
          i = j;
          continue;
        }
        if (c === ZWJ || c === 0x0CBC) { i++; continue; }
        out.push(K2T.has(c) ? K2T.get(c) : c);
        i++;
      }
      return fromCps(out);
    }

    function tigalariToKannada(text) {
      // the public site has no corpus word list, so long e/o fall back to the short vowel
      const out = [];
      for (const c of cps(text)) {
        if (c === REPHA) out.push("ರ್");
        else if (c === GEMINATION && out.length) { const last = out[out.length - 1]; out.push("್" + Array.from(last).pop()); }
        else if (T2K.has(c)) out.push(String.fromCodePoint(T2K.get(c)));
        else out.push(String.fromCodePoint(c));
      }
      return out.join("");
    }

    function toKannada(text) {
      const sc = detectScript(text);
      if (sc === "lipi") return lipiToKannada(text);
      if (sc === "tigalari") return tigalariToKannada(text);
      return text;
    }
    const allScripts = kn => ({ kannada_script: kn, tulu_lipi: kannadaToLipi(kn), tigalari: kannadaToTigalari(kn) });

    function clean(text) {
      if (text == null) return "";
      let s = String(text).normalize("NFC").replace(/[‌‍﻿]/g, "");
      s = s.trim().replace(/^"+|"+$/g, "").trim();
      return s.replace(/\s+/g, " ");
    }
    // Python: re.sub(r"[^\w\s]", "", clean(text).lower()).strip()  (\w = letters, numbers, underscore)
    const normKey = text => clean(text).toLowerCase().replace(/[^\p{L}\p{N}_\s]/gu, "").trim();

    // ------------------------------------------------------------------ tokenizer (BPE + Metaspace)
    let tok = null;
    async function loadTokenizer() {
      if (tok) return tok;
      const j = await fetchJSON(base + "translator_tokenizer.json");
      const vocab = new Map(Object.entries(j.model.vocab));
      const idToTok = [];
      for (const [t, id] of vocab) idToTok[id] = t;
      for (const a of j.added_tokens || []) { vocab.set(a.content, a.id); idToTok[a.id] = a.content; }
      const ranks = new Map();
      j.model.merges.forEach((m, r) => ranks.set(Array.isArray(m) ? m[0] + " " + m[1] : m, r));
      tok = { vocab, idToTok, ranks, unk: vocab.get("<unk>"), cache: new Map(), specials: new Set(SPECIALS) };
      return tok;
    }

    function bpeWord(word) {
      if (tok.cache.has(word)) return tok.cache.get(word);
      let parts = Array.from(word);
      while (parts.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = tok.ranks.get(parts[i] + " " + parts[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
        }
        if (best < 0) break;
        const a = parts[best], b = parts[best + 1], merged = [];
        // merge every occurrence of this pair, left to right
        for (let i = 0; i < parts.length; i++) {
          if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { merged.push(a + b); i++; }
          else merged.push(parts[i]);
        }
        parts = merged;
      }
      const ids = parts.map(p => tok.vocab.has(p) ? tok.vocab.get(p) : tok.unk);
      tok.cache.set(word, ids);
      return ids;
    }

    function encode(text) {
      let s = text.normalize("NFC").replace(/ /g, "▁");
      if (!s.startsWith("▁")) s = "▁" + s;
      const words = s.split(/(?=▁)/u);
      return words.flatMap(w => bpeWord(w));
    }

    function decode(ids) {
      const toks = ids.map(i => tok.idToTok[i]).filter(t => t !== undefined && !tok.specials.has(t));
      const s = toks.map(t => t.replace(/▁/g, " ")).join("");
      return s.startsWith(" ") ? s.slice(1) : s;
    }

    // ------------------------------------------------------------------ models
    let ort = null, enc = null, dec = null, ocrSess = null, charset = null;
    async function ensureOrt() { if (!ort) ort = await getOrt(); return ort; }
    async function session(file) {
      await ensureOrt();
      return ort.InferenceSession.create(await fetchBytes(base + file), { executionProviders: opts.providers || ["wasm"] });
    }
    let trLoading = null;
    function loadTranslator() {
      if (!trLoading) trLoading = (async () => {
        E.onStatus("Loading the Tulu translation model (about 40 MB, only the first time)…");
        await loadTokenizer();
        [enc, dec] = await Promise.all([session("translator_encoder.onnx"), session("translator_decoder.onnx")]);
        E.onStatus("");
      })().catch(e => { trLoading = null; E.onStatus(""); throw e; });
      return trLoading;
    }
    let ocrLoading = null;
    function loadOCR() {
      if (!ocrLoading) ocrLoading = (async () => {
        E.onStatus("Loading the text recognition model (about 12 MB, only the first time)…");
        charset = await fetchJSON(base + "ocr_charset.json");
        ocrSess = await session("ocr.onnx");
        E.onStatus("");
      })().catch(e => { ocrLoading = null; E.onStatus(""); throw e; });
      return ocrLoading;
    }

    const i64 = a => BigInt64Array.from(a, x => BigInt(x));

    async function beamSearch(ids) {
      const S = ids.length;
      const memT = (await enc.run({ src: new ort.Tensor("int64", i64(ids), [1, S]) })).mem;
      const d = memT.dims[2], mem = memT.data;
      let beams = [[[BOS], 0]];
      const done = [];
      for (let step = 0; step < MAX_LEN; step++) {
        const B = beams.length, T = beams[0][0].length;
        const tgt = new ort.Tensor("int64", i64(beams.flatMap(b => b[0])), [B, T]);
        const memB = new Float32Array(B * S * d);
        for (let b = 0; b < B; b++) memB.set(mem, b * S * d);
        const logp = (await dec.run({ tgt, mem: new ort.Tensor("float32", memB, [B, S, d]) })).logp;
        const V = logp.dims[1], L = logp.data;
        const cand = [];
        for (let b = 0; b < B; b++) {
          // top-k of this row
          const top = [];
          for (let v = 0; v < V; v++) {
            const x = L[b * V + v];
            if (top.length < BEAM) { top.push([x, v]); top.sort((p, q) => q[0] - p[0]); }
            else if (x > top[BEAM - 1][0]) { top[BEAM - 1] = [x, v]; top.sort((p, q) => q[0] - p[0]); }
          }
          for (const [x, v] of top) cand.push([beams[b][0].concat(v), beams[b][1] + x]);
        }
        cand.sort((p, q) => q[1] - p[1]);
        beams = [];
        for (const [seq, score] of cand) {
          if (seq[seq.length - 1] === EOS) done.push([seq, score / Math.pow(seq.length, LEN_PENALTY)]);
          else beams.push([seq, score]);
          if (beams.length === BEAM) break;
        }
        if (done.length >= BEAM || !beams.length) break;
      }
      const pool = done.length ? done : beams.map(([s, sc]) => [s, sc / Math.pow(s.length, LEN_PENALTY)]);
      const best = pool.reduce((a, b) => b[1] > a[1] ? b : a)[0];
      return best.filter(t => t !== BOS && t !== EOS);
    }

    // ------------------------------------------------------------------ translator
    // ------------------------------------------------------------------ Tulu typed in English letters (port of romanize.py)
    const R_CONS = [["ksh",["ಕ್ಷ"]],["chh",["ಛ"]],["ch",["ಚ"]],["kh",["ಖ"]],["gh",["ಘ"]],["jh",["ಝ"]],
      ["th",["ತ","ಥ"]],["dh",["ದ","ಧ"]],["ph",["ಫ"]],["bh",["ಭ"]],["sh",["ಶ","ಷ"]],
      ["ng",["ಂಗ","ಙ"]],["k",["ಕ"]],["c",["ಕ"]],["q",["ಕ"]],["g",["ಗ"]],["j",["ಜ"]],["z",["ಜ"]],
      ["t",["ತ","ಟ"]],["d",["ದ","ಡ"]],["n",["ನ","ಣ"]],["p",["ಪ"]],["f",["ಫ"]],["b",["ಬ"]],
      ["m",["ಮ"]],["y",["ಯ"]],["r",["ರ"]],["l",["ಲ","ಳ"]],["v",["ವ"]],["w",["ವ"]],
      ["s",["ಸ"]],["h",["ಹ"]],["x",["ಕ್ಸ"]]];
    const R_VOW = [["aa",["ಆ"],["ಾ"]],["ai",["ಐ"],["ೈ"]],["au",["ಔ"],["ೌ"]],["ee",["ಈ","ಏ"],["ೀ","ೇ"]],
      ["ii",["ಈ"],["ೀ"]],["oo",["ಊ","ಓ"],["ೂ","ೋ"]],["uu",["ಊ"],["ೂ"]],["ou",["ಔ"],["ೌ"]],
      ["a",["ಅ","ಆ"],["","ಾ"]],["i",["ಇ","ಈ"],["ಿ","ೀ"]],["u",["ಉ","ಊ"],["ು","ೂ"]],
      ["e",["ಎ","ಏ"],["ೆ","ೇ"]],["o",["ಒ","ಓ"],["ೊ","ೋ"]]];
    const R_CONS_MAP = new Map(R_CONS), R_VOW_MAP = new Map(R_VOW.map(([k, i, g]) => [k, [i, g]]));
    const R_ENGLISH_SHORT = new Set(["hi","hey","hello","ok","okay","yes","no","bye","a","i"]);
    const R_ORDER = 4, R_MAX = 512;
    let charLM = null;
    async function loadCharLM() {
      if (charLM) return charLM;
      const m = await fetchJSON(base + "tulu_chars.json");
      for (const lm of Object.values(m)) for (const d of Object.values(lm)) {
        let t = 0; for (const v of Object.values(d)) t += v; d._total = t;
      }
      return (charLM = m);
    }
    function rUnits(word) {
      const w = word.toLowerCase(), out = []; let i = 0;
      outer: while (i < w.length) {
        for (const [k] of R_VOW) if (w.startsWith(k, i)) { out.push(["V", k]); i += k.length; continue outer; }
        for (const [k] of R_CONS) if (w.startsWith(k, i)) { out.push(["C", k]); i += k.length; continue outer; }
        i++;
      }
      return out;
    }
    function spellings(word, shortVowels = false) {
      const units = rUnits(word), choices = [];
      units.forEach(([kind, key], j) => {
        const prev = j ? units[j - 1][0] : null, nxt = j + 1 < units.length ? units[j + 1][0] : null;
        if (kind === "V") {
          const [ind, sig] = R_VOW_MAP.get(key), o = prev === "C" ? sig : ind;
          choices.push(shortVowels && ["a", "i", "u"].includes(key) ? o.slice(0, 1) : o);
        }
        else {
          let o = R_CONS_MAP.get(key);
          if (nxt !== "V") { o = o.map(x => x + "್"); if ((key === "n" || key === "m") && nxt === "C") o = o.concat(["ಂ"]); }
          choices.push(o);
        }
      });
      const out = [];                                  // same order as itertools.product
      const idx = choices.map(() => 0);
      if (choices.some(c => !c.length)) return out;
      while (out.length < R_MAX) {
        out.push(choices.map((c, k) => c[idx[k]]).join(""));
        let k = choices.length - 1;
        while (k >= 0 && ++idx[k] === choices[k].length) { idx[k] = 0; k--; }
        if (k < 0) break;
      }
      return out;
    }
    function wordLogprob(word, which = "kn") {
      const lm = charLM[which], s = "^".repeat(R_ORDER - 1) + word + "$", ch = [...s];
      let lp = 0;
      for (let i = R_ORDER - 1; i < ch.length; i++) {
        const c = ch[i]; let pen = 0, hit = false;
        for (let k = R_ORDER - 1; k >= 0; k--) {
          const d = lm[ch.slice(i - k, i).join("")];
          if (d && Object.prototype.hasOwnProperty.call(d, c) && c !== "_total") { lp += pen + Math.log(d[c] / d._total); hit = true; break; }
          pen += Math.log(0.4);
        }
        if (!hit) lp += pen + Math.log(1e-6);
      }
      return lp;
    }
    function wordToKannada(word) {
      let c = spellings(word);
      if (word.slice(0, 1).toLowerCase() === "y" && ["e", "a"].includes(word.slice(1, 2).toLowerCase())) c = c.concat(spellings(word.slice(1)));
      if (!c.length) return word;
      let best = c[0], bs = wordLogprob(c[0]);
      for (let i = 1; i < c.length; i++) { const v = wordLogprob(c[i]); if (v > bs) { bs = v; best = c[i]; } }
      return best;
    }
    const romanToKannada = text => text.replace(/[A-Za-z]+/g, w => wordToKannada(w));
    function isRomanTulu(text) {
      const words = (text.match(/[A-Za-z]+/g) || []).map(w => w.toLowerCase());
      if (!words.length || words.every(w => R_ENGLISH_SHORT.has(w)) || /[^\x00-\x7F]/.test(text)) return false;
      let tl = 0, en = 0;
      for (const w of words) { tl += wordLogprob(w, "tl"); en += wordLogprob(w, "en"); }
      return tl > en;
    }

    // ------------------------------------------------------------------ names (port of romanize.py)
    const STAND_INS = [["Neville", "ನೆವಿಲ್ಲೆ"], ["Dobby", "ಡಾಬಿ"]];
    let enWords = null;
    async function loadEnglishWords() {
      if (!enWords) enWords = new Set(await fetchJSON(base + "english_words.json"));
      return enWords;
    }
    function bestBy(c) {
      let best = c[0], bs = wordLogprob(c[0]);
      for (let i = 1; i < c.length; i++) { const v = wordLogprob(c[i]); if (v > bs) { bs = v; best = c[i]; } }
      return best;
    }
    function nameToKannada(word) {
      const w = word.toLowerCase().replace(/(?<=[^aeiou])y$/, "i");
      let c = spellings(w, true);
      for (const [key, must] of [["ee", "ೀ"], ["oo", "ೂ"], ["esh", "ೇಶ"]])
        if (w.includes(key)) { const k = c.filter(x => x.includes(must)); if (k.length) c = k; }
      if (w.endsWith("i")) { const k = c.filter(x => x.endsWith("ಿ")); if (k.length) c = k; }
      return c.length ? bestBy(c) : word;
    }
    function findNames(text) {
      const seen = [];
      for (const w of text.match(/[A-Za-z]+/g) || [])
        if (!seen.includes(w) && w.length > 1 && !enWords.has(w.toLowerCase()) && !R_ENGLISH_SHORT.has(w.toLowerCase())) seen.push(w);
      return seen;
    }
    const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    function protectNames(text) {
      const swaps = [], names = findNames(text);
      for (let i = 0; i < Math.min(STAND_INS.length, names.length); i++) {
        text = text.replace(new RegExp("\\b" + reEsc(names[i]) + "\\b", "g"), STAND_INS[i][0]);
        swaps.push([STAND_INS[i][1], nameToKannada(names[i]), names[i]]);
      }
      return [text, swaps];
    }
    function restoreNames(text, swaps) {
      swaps.forEach(([standKn, nameKn, name], i) => { text = text.split(standKn).join(nameKn).split(STAND_INS[i][0]).join(name); });
      return swaps.length ? text.replace(/[“”]/g, "") : text;
    }
    async function translateWithNames(text, src, tgt) {
      await loadEnglishWords();
      const words = text.match(/[A-Za-z]+/g) || [], found = findNames(text);
      if (!found.length) return null;
      if (words.length === 1) {
        const name = nameToKannada(words[0]);
        return { source_lang: "en", target_lang: tgt, translation: name, methods: ["name"],
                 ...(tgt === "tcy" ? allScripts(name) : { kannada_script: name }) };
      }
      const [prot, swaps] = protectNames(text);
      const res = await translate(prot, src, tgt, false);
      if (res.translation === undefined) return res;
      res.translation = restoreNames(res.translation, swaps);
      if (tgt === "tcy") Object.assign(res, allScripts(res.translation)); else res.kannada_script = res.translation;
      if (res.pivot !== undefined) res.pivot = restoreNames(res.pivot, swaps);
      res.methods = res.methods.concat(["name"]);
      return res;
    }

    let fixes = null;
    async function loadFixes() {
      if (fixes) return;
      fixes = new Map();
      const rows = await fetchJSON(base + "corrections.json");
      const k = (s, t, key) => s + "|" + t + "|" + key;
      for (const r of rows) {
        fixes.set(k(r.src, r.tgt, normKey(r.src_text)), r.translation);
        const rev = k(r.tgt, r.src, normKey(r.translation));
        if (!fixes.has(rev)) fixes.set(rev, r.src_text);
      }
    }

    async function one(sent, src, tgt) {
      const key = src + "|" + tgt + "|" + normKey(sent);
      if (fixes.has(key)) return [fixes.get(key), "your correction"];
      await loadTranslator();
      const ids = [tok.vocab.get(`<2${tgt}>`)].concat(encode(sent).slice(0, MAX_LEN - 2), [EOS]);
      return [decode(await beamSearch(ids)), "neural"];
    }

    async function translate(text, src, tgt, names = true) {
      await Promise.all([loadScripts(), loadFixes()]);
      text = clean(text);
      if (!text) return { error: "empty text" };
      if (names && ["en", "auto"].includes(src) && ["kn", "tcy"].includes(tgt) && detectScript(text) === "latin") {
        await loadCharLM();
        if (!isRomanTulu(text)) { const r = await translateWithNames(text, src, tgt); if (r) return r; }
      }
      let readAs = null;
      if (["en", "auto", "tcy"].includes(src)) {
        await loadCharLM();
        if (isRomanTulu(text)) {                         // Tulu typed in English letters
          text = readAs = romanToKannada(text); src = "tcy";
          if (tgt === "tcy") return { source_lang: "tcy", target_lang: "tcy", translation: text,
                                      methods: ["read as Tulu"], read_as: readAs, ...allScripts(text) };
        }
      }
      if (src === "auto") src = detectScript(text) === "latin" ? "en" : "tcy";
      if (src === "tcy") text = toKannada(text);
      if (src === tgt) return { error: "source and target are the same" };
      if (src !== "tcy" && tgt !== "tcy") {             // en <-> kn: pivot through Tulu
        const mid = await translate(text, src, "tcy");
        const res = await translate(mid.kannada_script, "tcy", tgt);
        res.pivot = mid.kannada_script;
        return res;
      }
      const parts = text.split(/(?<=[.!?।])\s+/u).filter(p => p.trim());
      const outs = [], methods = [];
      for (const p of parts) { const [o, m] = await one(p, src, tgt); outs.push(o); methods.push(m); }
      const result = outs.join(" ");
      const res = { source_lang: src, target_lang: tgt, translation: result, methods: readAs ? methods.concat(["read as Tulu"]) : methods };
      if (readAs) res.read_as = readAs;
      if (tgt === "tcy") Object.assign(res, allScripts(result));
      else res.kannada_script = result;
      return res;
    }

    // ------------------------------------------------------------------ OCR (port of ocr.py)
    // gray: {w, h, data: Uint8Array}
    function resizeArea(src, nw, nh) {
      // area averaging when shrinking, bilinear when enlarging (as cv2.INTER_AREA does)
      const { w, h, data } = src, out = new Float32Array(nw * nh);
      const sx = w / nw, sy = h / nh;
      if (sx >= 1 && sy >= 1) {
        for (let y = 0; y < nh; y++) {
          const y0 = y * sy, y1 = y0 + sy;
          for (let x = 0; x < nw; x++) {
            const x0 = x * sx, x1 = x0 + sx;
            let acc = 0, area = 0;
            for (let yy = Math.floor(y0); yy < Math.min(h, Math.ceil(y1)); yy++) {
              const wy = Math.min(y1, yy + 1) - Math.max(y0, yy);
              for (let xx = Math.floor(x0); xx < Math.min(w, Math.ceil(x1)); xx++) {
                const wx = Math.min(x1, xx + 1) - Math.max(x0, xx), a = wx * wy;
                acc += data[yy * w + xx] * a; area += a;
              }
            }
            out[y * nw + x] = acc / area;
          }
        }
      } else {
        for (let y = 0; y < nh; y++) {
          let fy = (y + 0.5) * sy - 0.5; fy = Math.max(0, Math.min(h - 1, fy));
          const y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), dy = fy - y0;
          for (let x = 0; x < nw; x++) {
            let fx = (x + 0.5) * sx - 0.5; fx = Math.max(0, Math.min(w - 1, fx));
            const x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), dx = fx - x0;
            out[y * nw + x] = (data[y0 * w + x0] * (1 - dx) + data[y0 * w + x1] * dx) * (1 - dy)
                            + (data[y1 * w + x0] * (1 - dx) + data[y1 * w + x1] * dx) * dy;
          }
        }
      }
      return out;
    }
    const roundU8 = f => Uint8Array.from(f, v => Math.max(0, Math.min(255, Math.round(v))));

    function blur3(g) {
      // cv2.GaussianBlur(ksize=3, sigma=0) uses the kernel [1, 2, 1] / 4 with reflect-101 borders
      const { w, h, data } = g, tmp = new Float32Array(w * h), out = new Uint8Array(w * h);
      const rx = x => x < 0 ? -x : x >= w ? 2 * w - 2 - x : x, ry = y => y < 0 ? -y : y >= h ? 2 * h - 2 - y : y;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
        tmp[y * w + x] = (data[y * w + rx(x - 1)] + 2 * data[y * w + x] + data[y * w + rx(x + 1)]) / 4;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
        out[y * w + x] = Math.round((tmp[ry(y - 1) * w + x] + 2 * tmp[y * w + x] + tmp[ry(y + 1) * w + x]) / 4);
      return out;
    }

    function otsu(px) {
      const hist = new Float64Array(256);
      for (const v of px) hist[v]++;
      const N = px.length;
      let sum = 0; for (let i = 0; i < 256; i++) sum += i * hist[i];
      let sumB = 0, wB = 0, best = 0, thr = 0;
      for (let t = 0; t < 256; t++) {
        wB += hist[t]; if (!wB) continue;
        const wF = N - wB; if (!wF) break;
        sumB += t * hist[t];
        const mB = sumB / wB, mF = (sum - sumB) / wF, between = wB * wF * (mB - mF) ** 2;
        if (between > best) { best = between; thr = t; }
      }
      return thr;
    }

    function crop(g, x0, y0, x1, y1) {
      const w = x1 - x0, h = y1 - y0, data = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) data.set(g.data.subarray((y0 + y) * g.w + x0, (y0 + y) * g.w + x1), y * w);
      return { w, h, data };
    }

    function segmentLines(g) {
      const { w, h } = g, b = blur3(g), t = otsu(b), bw = new Uint8Array(w * h);
      for (let i = 0; i < b.length; i++) bw[i] = b[i] > t ? 0 : 1;      // THRESH_BINARY_INV: ink = 1
      const thr = Math.max(1, 0.01 * w);
      const on = [];
      for (let y = 0; y < h; y++) { let s = 0; for (let x = 0; x < w; x++) s += bw[y * w + x]; on.push(s > thr); }
      const lines = []; let start = null;
      on.concat([false]).forEach((v, y) => {
        if (v && start === null) start = y;
        else if (!v && start !== null) { if (y - start >= 6) lines.push([start, y]); start = null; }
      });
      const merged = [];
      for (const l of lines) {
        const last = merged[merged.length - 1], lh = l[1] - l[0];
        if (last && l[0] - last[1] < 0.25 * lh && lh < 0.6 * (last[1] - last[0])) last[1] = l[1];
        else if (last && (last[1] - last[0]) < 0.4 * lh && l[0] - last[1] < 0.25 * lh) last[1] = l[1];
        else merged.push([l[0], l[1]]);
      }
      const crops = [];
      for (const [y0, y1] of merged) {
        let first = -1, lastc = -1;
        for (let x = 0; x < w; x++) {
          let s = 0; for (let y = y0; y < y1; y++) s += bw[y * w + x];
          if (s) { if (first < 0) first = x; lastc = x; }
        }
        if (first < 0) continue;
        const pad = Math.max(2, Math.floor((y1 - y0) / 6));
        const ya = Math.max(0, y0 - pad), yb = Math.min(h, y1 + pad);
        const xa = Math.max(0, first - pad), xb = Math.min(w, lastc + pad + 1);
        crops.push(crop(g, xa, ya, xb, yb));
      }
      return crops;
    }

    async function recognizeGray(g) {
      await Promise.all([loadScripts(), loadOCR()]);
      let mean = 0; for (const v of g.data) mean += v; mean /= g.data.length;
      if (mean < 110) g = { ...g, data: g.data.map(v => 255 - v) };
      if (Math.max(g.w, g.h) > 2400) {
        const s = 2400 / Math.max(g.w, g.h), nw = Math.round(g.w * s), nh = Math.round(g.h * s);
        g = { w: nw, h: nh, data: roundU8(resizeArea(g, nw, nh)) };
      }
      let crops = segmentLines(g);
      if (!crops.length) crops = [g];
      const lines = [];
      for (const c of crops) {
        const nw = Math.max(8, Math.min(MAX_W * 3, Math.round(c.w * H / Math.max(c.h, 1))));
        if (nw < 8) continue;
        const r = roundU8(resizeArea(c, nw, H));
        const x = Float32Array.from(r, v => 1 - v / 255);
        const out = (await ocrSess.run({ image: new ort.Tensor("float32", x, [1, 1, H, nw]) })).logp;
        const T = out.dims[1], C = out.dims[2], L = out.data;
        let prev = 0, conf = 0; const chars = [];
        for (let t = 0; t < T; t++) {
          let bi = 0, bv = -Infinity;
          for (let k = 0; k < C; k++) if (L[t * C + k] > bv) { bv = L[t * C + k]; bi = k; }
          conf += Math.exp(bv);
          if (bi !== prev && bi !== 0) chars.push(charset[bi - 1]);
          prev = bi;
        }
        lines.push({ text: chars.join(""), confidence: Math.round(conf / T * 1000) / 1000 });
      }
      const text = lines.filter(l => l.text.trim()).map(l => l.text).join("\n");
      const script = detectScript(text);
      const kn = text.split("\n").map(toKannada).join("\n");
      return { lines, text, script, ...allScripts(kn) };
    }

    // ------------------------------------------------------------------ the api() the page calls
    async function api(url, body) {
      if (url === "/api/status") return { public: true, translator: { browser: true }, ocr: { browser: true } };
      if (url === "/api/translate") {
        if (!["auto", "en", "kn", "tcy"].includes(body.src) || !["en", "kn", "tcy"].includes(body.tgt))
          throw new Error("language must be en, kn or tcy");
        if (body.text.length > 3000) throw new Error("text too long (max 3000 characters)");
        return translate(body.text, body.src, body.tgt);
      }
      if (url === "/api/convert") {
        await loadScripts();
        const scripts = allScripts(toKannada(body.text));
        return { detected: detectScript(body.text), ...scripts };
      }
      if (url === "/api/ocr") {
        if (!opts.imageToGray) throw new Error("image reading is not available here");
        const f = body.get ? body.get("file") : body;
        if (f.size > 15 * 1024 * 1024) throw new Error("image too large (max 15 MB)");
        return recognizeGray(await opts.imageToGray(f));
      }
      if (url === "/api/correct") throw new Error("corrections are disabled on the public site");
      if (url === "/api/ask") throw new Error("Ask needs the AI server. It works when you run the app on your computer (python app.py) with an Anthropic API key.");
      throw new Error("unknown request " + url);
    }

    Object.assign(E, { api, translate, recognizeGray, encode, decode, loadTokenizer, loadScripts,
                       kannadaToTigalari, tigalariToKannada, detectScript, normKey, clean,
                       loadCharLM, romanToKannada, isRomanTulu, loadEnglishWords, nameToKannada });
    return E;
  }

  // ------------------------------------------------------------------ browser wiring
  if (typeof window !== "undefined") {
    const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
    let ortPromise = null;
    const getOrt = () => ortPromise || (ortPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = ORT_URL + "ort.min.js";
      s.onload = () => { window.ort.env.wasm.wasmPaths = ORT_URL; resolve(window.ort); };
      s.onerror = () => { ortPromise = null; reject(new Error("Could not load the model runtime. Check your internet connection.")); };
      document.head.appendChild(s);
    }));
    async function imageToGray(file) {
      const bmp = await createImageBitmap(file);
      const c = document.createElement("canvas");
      c.width = bmp.width; c.height = bmp.height;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);   // transparent PNGs: white paper
      ctx.drawImage(bmp, 0, 0);
      const px = ctx.getImageData(0, 0, c.width, c.height).data, g = new Uint8Array(c.width * c.height);
      for (let i = 0; i < g.length; i++) g[i] = Math.round(0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]);
      return { w: c.width, h: c.height, data: g };
    }
    const ok = r => { if (!r.ok) throw new Error("Could not download " + r.url); return r; };
    root.TuluEngine = createEngine({
      base: "models/",
      fetchJSON: url => fetch(url).then(ok).then(r => r.json()),
      fetchBytes: url => fetch(url).then(ok).then(r => r.arrayBuffer()).then(b => new Uint8Array(b)),
      getOrt, imageToGray,
    });
  }
  if (typeof module !== "undefined") module.exports = { createEngine };
})(typeof window !== "undefined" ? window : globalThis);
