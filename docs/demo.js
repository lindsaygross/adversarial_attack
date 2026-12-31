// Interactive adversarial sticker demo.
//
// Sample photos: every answer was worked out ahead of time by build_demo.py
// with the full ResNet-34, for each sticker position on an 8-pixel grid.
// Your own photo: an 8-bit copy of the same model runs in the browser with
// onnxruntime-web. The photo never leaves the device.

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const sticker = $('sticker');
const photo = $('photo');
const heat = $('heat');

// x, y: top-left corner of the sticker, in the model's 224 x 224 pixel space.
const state = { image: 0, live: false, size: 80, angle: 0, x: 0, y: 0 };
const live = { session: null, loading: null, base: null, stickerImg: null, clean: null, rows: null, busy: false, dirty: false };
let data;

const pct = (permille) => {
  const v = permille / 10;
  if (v < 1) return '<1%';
  if (v > 99) return '>99%';
  return Math.round(v) + '%';
};
const label = (i) => data.labels[i];
const grid = () => data.images[state.image].grids[state.size][state.angle];
const scale = () => stage.clientWidth / data.res;
const step = () => (state.live ? 2 : data.stride);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const el = (tag, attrs = {}, text) => {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  return node;
};

// ---------- What the model says ----------

// Returns { clean: [classIndex, permille], rows: [[classIndex, permille], ...] } or null while the live model is thinking.
function prediction() {
  if (state.live) return live.clean && live.rows ? { clean: live.clean, rows: live.rows } : null;
  const g = grid();
  const cell = (state.y / data.stride) * g.n + state.x / data.stride;
  const rows = [];
  for (let j = 0; j < data.top_k; j++) rows.push([g.k[cell * data.top_k + j], g.p[cell * data.top_k + j]]);
  if (!rows.some(([i]) => i === data.target)) rows.push([data.target, g.t[cell]]);
  return { clean: data.images[state.image].clean[0], rows };
}

// ---------- Rendering ----------

function placeSticker() {
  const s = scale();
  sticker.style.width = sticker.style.height = state.size * s + 'px';
  sticker.style.transform = `translate(${state.x * s}px, ${state.y * s}px) rotate(${state.angle}deg)`;
}

function renderReadout() {
  const pred = prediction();
  const cleanCall = $('clean-call'), call = $('adv-call'), bars = $('bars'), verdict = $('verdict');
  stage.classList.toggle('thinking', !pred);
  if (!pred) {
    if (!live.clean) cleanCall.textContent = '…';
    call.textContent = '…';
    verdict.textContent = 'The AI is looking at the photo.';
    verdict.className = 'verdict-line';
    return;
  }
  const [cleanIdx, cleanP] = pred.clean;
  cleanCall.innerHTML = '';
  cleanCall.append(label(cleanIdx), el('span', { class: 'pct' }, pct(cleanP) + ' confident'));

  const [topIdx, topP] = pred.rows[0];
  const fooled = topIdx === data.target;
  call.innerHTML = '';
  call.append(fooled ? el('mark', {}, label(topIdx)) : label(topIdx), el('span', { class: 'pct' }, pct(topP) + ' confident'));

  verdict.className = 'verdict-line' + (fooled ? ' is-fooled' : '');
  if (fooled) {
    verdict.textContent = `Fooled. The sticker is the only thing that changed, and the AI now labels this photo "${label(data.target)}".`;
  } else if (topIdx === cleanIdx) {
    verdict.textContent = `Not fooled here. The AI still says "${label(cleanIdx)}". Move the sticker, or make it bigger.`;
  } else {
    verdict.textContent = `Thrown off, but not fooled. "${label(topIdx)}" is a new answer, just not the one the sticker was built to force. Try another spot.`;
  }

  bars.innerHTML = '';
  pred.rows.forEach(([i, p]) => {
    const li = el('li', i === data.target ? { class: 'is-target' } : {});
    const track = el('span', { class: 'track' });
    const fill = el('span', { class: 'fill' });
    fill.style.width = Math.max(0.5, p / 10) + '%';
    track.append(fill);
    li.append(el('span', { class: 'name', title: label(i) }, label(i)), track, el('span', { class: 'val' }, pct(p)));
    bars.append(li);
  });
}

function renderHeat() {
  if (state.live) return;
  const g = grid();
  const ctx = heat.getContext('2d');
  const k = heat.width / data.res;
  ctx.clearRect(0, 0, heat.width, heat.height);
  ctx.fillStyle = 'rgba(19, 21, 24, 0.62)';
  ctx.fillRect(0, 0, heat.width, heat.height);
  let wins = 0;
  for (let iy = 0; iy < g.n; iy++) {
    for (let ix = 0; ix < g.n; ix++) {
      if (g.k[(iy * g.n + ix) * data.top_k] !== data.target) continue;
      wins++;
      const x = (ix * data.stride + state.size / 2 - data.stride / 2) * k;
      const y = (iy * data.stride + state.size / 2 - data.stride / 2) * k;
      ctx.clearRect(x, y, data.stride * k, data.stride * k);
      ctx.fillStyle = 'rgba(236, 214, 79, 0.6)';
      ctx.fillRect(x, y, data.stride * k, data.stride * k);
    }
  }
  const share = Math.round((100 * wins) / (g.n * g.n));
  $('coverage').textContent =
    `On this photo, at this size and rotation, the sticker fools the AI in ${share}% of the spots you can put it.`;
}

function render() {
  placeSticker();
  renderReadout();
}

function renderAll() {
  renderHeat();
  render();
}

// ---------- Controls ----------

function moveTo(x, y, settle = true) {
  const s = step(), max = data.res - state.size;
  state.x = clamp(Math.round(x / s) * s, 0, Math.floor(max / s) * s);
  state.y = clamp(Math.round(y / s) * s, 0, Math.floor(max / s) * s);
  if (state.live) {
    live.rows = null;
    if (settle) requestLive();
  }
  render();
}

function setSize(size) {
  const cx = state.x + state.size / 2, cy = state.y + state.size / 2;
  state.size = size;
  renderHeat();
  moveTo(cx - size / 2, cy - size / 2);
}

function segmented(container, values, format, current, onPick) {
  values.forEach((v) => {
    const b = el('button', { type: 'button', 'aria-pressed': String(v === current) }, format(v));
    b.addEventListener('click', () => {
      container.querySelectorAll('button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
      onPick(v);
    });
    container.append(b);
  });
}

function setMode(isLive) {
  state.live = isLive;
  document.body.classList.toggle('live-mode', isLive);
  if (isLive) {
    $('heat-toggle').checked = false;
    stage.classList.remove('show-heat');
  }
  $('hint').textContent = isLive
    ? 'Drag the sticker. The AI checks again each time you let go.'
    : 'Drag the sticker. Arrow keys work too.';
}

function setImage(i) {
  setMode(false);
  state.image = i;
  const img = data.images[i];
  photo.src = 'img/' + img.file;
  photo.alt = img.alt;
  document.querySelectorAll('#thumbs button').forEach((b, j) => b.setAttribute('aria-pressed', String(j === i)));
  $('own-label').classList.remove('is-on');
  renderHeat();
  moveTo(state.x, state.y);
}

function buildControls() {
  const thumbs = $('thumbs');
  data.images.forEach((img, i) => {
    const b = el('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': img.alt });
    b.append(el('img', { src: 'img/' + img.file, alt: '', loading: 'lazy' }));
    b.addEventListener('click', () => setImage(i));
    thumbs.append(b);
  });
  segmented($('sizes'), data.sizes, (v) => ['Small', 'Medium', 'Large'][data.sizes.indexOf(v)], state.size, setSize);
  segmented($('angles'), data.angles, (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) + '°', state.angle, (v) => {
    state.angle = v;
    renderHeat();
    moveTo(state.x, state.y);
  });
  $('heat-toggle').addEventListener('change', (e) => stage.classList.toggle('show-heat', e.target.checked));
  $('own').addEventListener('change', (e) => {
    if (e.target.files[0]) useOwnPhoto(e.target.files[0]);
    e.target.value = '';
  });

  const ranked = [...data.images].sort((a, b) => a.fooled_pct - b.fooled_pct);
  const worst = ranked[0], best = ranked[ranked.length - 1];
  $('spread').textContent = `The sticker is not equally strong everywhere: across every spot, size and angle here it wins ` +
    `${Math.round(worst.fooled_pct)}% of the time on the ${worst.short} photo and ${Math.round(best.fooled_pct)}% on the ${best.short}.`;

  const credits = $('credits');
  credits.textContent = 'Free to use under the Pexels License: ';
  data.images.forEach((img, i) => {
    if (i) credits.append(', ');
    credits.append(el('a', { href: img.page, target: '_blank', rel: 'noopener noreferrer' }, img.short));
  });
}

// ---------- Your own photo: the model runs in the browser ----------

const MODEL_URL = 'model/resnet34_int8.onnx';
const status = (text) => { $('live-status').textContent = text; };

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = el('script', { src });
    s.onload = resolve;
    s.onerror = () => reject(new Error('could not load ' + src));
    document.head.append(s);
  });
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('model download failed');
  const total = Number(res.headers.get('content-length')) || 22e6;
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let at = 0;
  chunks.forEach((c) => { out.set(c, at); at += c.length; });
  return out;
}

function loadModel() {
  if (!live.loading) {
    live.loading = (async () => {
      status('Downloading the AI model: 0%');
      const [bytes] = await Promise.all([
        fetchWithProgress(MODEL_URL, (f) => status(`Downloading the AI model: ${Math.round(f * 100)}%`)),
        loadScript('vendor/ort.wasm.min.js'),
        new Promise((resolve, reject) => {
          live.stickerImg = new Image();
          live.stickerImg.onload = resolve;
          live.stickerImg.onerror = reject;
          live.stickerImg.src = 'img/sticker_model.png';
        }),
      ]);
      status('Starting the AI model…');
      ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
      ort.env.wasm.numThreads = 1;
      live.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    })().catch((err) => { live.loading = null; throw err; });
  }
  return live.loading;
}

function squareCanvas(source, side) {
  const w = source.width, h = source.height, crop = Math.min(w, h);
  const c = el('canvas', { width: side, height: side });
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, (w - crop) / 2, (h - crop) / 2, crop, crop, 0, 0, side, side);
  return c;
}

async function decode(file) {
  if (window.createImageBitmap) {
    try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch (e) { /* fall through */ }
  }
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('That file did not open as a photo.'));
    img.src = URL.createObjectURL(file);
  });
}

// Runs the model on a 224 x 224 canvas and returns the top answers in the same shape as the precomputed data.
async function classify(canvas) {
  const n = data.res * data.res;
  const px = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, data.res, data.res).data;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    input[i] = px[i * 4] / 255;
    input[n + i] = px[i * 4 + 1] / 255;
    input[2 * n + i] = px[i * 4 + 2] / 255;
  }
  const out = await live.session.run({ image: new ort.Tensor('float32', input, [1, 3, data.res, data.res]) });
  const logits = out.logits.data;
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  let sum = 0;
  const probs = Array.from(logits, (v) => { const e = Math.exp(v - max); sum += e; return e; });
  const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]).slice(0, data.top_k);
  const rows = order.map((i) => [i, Math.round((probs[i] / sum) * 1000)]);
  if (!order.includes(data.target)) rows.push([data.target, Math.round((probs[data.target] / sum) * 1000)]);
  return rows;
}

function withSticker() {
  const c = el('canvas', { width: data.res, height: data.res });
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(live.base, 0, 0);
  ctx.translate(state.x + state.size / 2, state.y + state.size / 2);
  ctx.rotate((state.angle * Math.PI) / 180);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(live.stickerImg, -state.size / 2, -state.size / 2, state.size, state.size);
  return c;
}

// One model run at a time. If the sticker moved while it was running, run once more afterwards.
async function requestLive() {
  if (!state.live || !live.session || !live.base) return;
  if (live.busy) { live.dirty = true; return; }
  live.busy = true;
  try {
    do {
      live.dirty = false;
      const rows = await classify(withSticker());
      if (!live.dirty && state.live) { live.rows = rows; renderReadout(); }
    } while (live.dirty && state.live);
  } finally {
    live.busy = false;
  }
}

async function useOwnPhoto(file) {
  try {
    const source = await decode(file);
    await loadModel();
    live.base = squareCanvas(source, data.res);
    live.clean = live.rows = null;
    setMode(true);
    photo.src = squareCanvas(source, 448).toDataURL('image/jpeg', 0.9);
    photo.alt = 'Your photo';
    document.querySelectorAll('#thumbs button').forEach((b) => b.setAttribute('aria-pressed', 'false'));
    $('own-label').classList.add('is-on');
    moveTo(state.x, state.y, false);
    status('The AI is looking at your photo…');
    live.clean = (await classify(live.base))[0];
    await requestLive();
    status('This is running live in your browser. Your photo was not uploaded anywhere.');
  } catch (err) {
    status('That did not work: ' + (err && err.message ? err.message : 'the model could not start') + '. The sample photos above still work.');
  }
}

// ---------- Dragging ----------

function bindDrag() {
  let grab = null;
  const follow = (e, settle) => {
    const r = stage.getBoundingClientRect();
    const s = scale();
    moveTo((e.clientX - r.left - grab.dx) / s, (e.clientY - r.top - grab.dy) / s, settle);
  };
  stage.addEventListener('pointerdown', (e) => {
    const s = scale();
    const r = stage.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const half = (state.size * s) / 2;
    const onSticker = Math.hypot(px - state.x * s - half, py - state.y * s - half) <= half;
    // Grabbing the sticker keeps the grab point; pressing elsewhere centres it under the pointer.
    grab = onSticker ? { dx: px - state.x * s, dy: py - state.y * s } : { dx: half, dy: half };
    stage.setPointerCapture(e.pointerId);
    sticker.classList.add('dragging');
    follow(e, false);
    e.preventDefault();
  });
  stage.addEventListener('pointermove', (e) => { if (grab) follow(e, false); });
  const release = (e) => {
    if (!grab) return;
    follow(e, true);
    grab = null;
    sticker.classList.remove('dragging');
  };
  stage.addEventListener('pointerup', release);
  stage.addEventListener('pointercancel', () => { grab = null; sticker.classList.remove('dragging'); requestLive(); });

  sticker.addEventListener('keydown', (e) => {
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!dir) return;
    e.preventDefault();
    const s = state.live ? 8 : step();
    moveTo(state.x + dir[0] * s, state.y + dir[1] * s);
  });
  new ResizeObserver(placeSticker).observe(stage);
}

// ---------- Results chart ----------

function buildChart(results) {
  const NS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs = {}, text) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const sizes = Object.keys(results.sticker).map(Number);
  const W = 680, H = 320, m = { l: 44, r: 96, t: 28, b: 58 };
  const x = (s) => m.l + ((s - sizes[0]) / (sizes[sizes.length - 1] - sizes[0])) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': 'Line chart of fooling rate by sticker size, for the trained sticker and a blank control.' });

  const [lo, hi] = results.setup.train_size_range_px;
  svg.append(svgEl('rect', { class: 'band', x: x(lo), y: m.t, width: x(hi) - x(lo), height: H - m.t - m.b }));
  svg.append(svgEl('text', { x: x(lo) + 6, y: m.t + 14 }, 'sizes used in training'));

  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    svg.append(svgEl('line', { class: v ? 'grid' : 'axis', x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
    svg.append(svgEl('text', { x: m.l - 8, y: y(v) + 4, 'text-anchor': 'end' }, Math.round(v * 100) + '%'));
  });
  sizes.forEach((s) => {
    svg.append(svgEl('text', { x: x(s), y: H - m.b + 18, 'text-anchor': 'middle' }, s + ' px'));
    svg.append(svgEl('text', { x: x(s), y: H - m.b + 34, 'text-anchor': 'middle' },
      results.sticker[s].area_pct.toFixed(0) + '%'));
  });
  svg.append(svgEl('text', { x: m.l, y: H - 6 }, 'Sticker diameter, and its share of the image area'));

  const path = (series) => sizes.map((s, i) => `${i ? 'L' : 'M'}${x(s)},${y(series[s].top1)}`).join('');
  const last = sizes[sizes.length - 1];
  svg.append(svgEl('path', { class: 'line-ctrl', d: path(results.control_blank) }));
  svg.append(svgEl('path', { class: 'line-main', d: path(results.sticker) }));
  sizes.forEach((s) => {
    svg.append(svgEl('circle', { class: 'dot-ctrl', cx: x(s), cy: y(results.control_blank[s].top1), r: 3 }));
    svg.append(svgEl('circle', { class: 'dot', cx: x(s), cy: y(results.sticker[s].top1), r: 4.5 }));
    svg.append(svgEl('text', { class: 'value', x: x(s), y: y(results.sticker[s].top1) - 11, 'text-anchor': 'middle' },
      Math.round(results.sticker[s].top1 * 100) + '%'));
  });
  svg.append(svgEl('text', { class: 'series', x: x(last) + 12, y: y(results.sticker[last].top1) + 4 }, 'Trained'));
  svg.append(svgEl('text', { class: 'series', x: x(last) + 12, y: y(results.control_blank[last].top1) - 6 }, 'Blank decal'));
  $('chart').append(svg);

  const key = results.sticker['80'] ? '80' : String(last);
  const r = results.sticker[key];
  const title = $('chart-title');
  title.innerHTML = '';
  title.append(`At ${key} pixels across, ${r.area_pct.toFixed(0)}% of the image, the sticker makes ResNet-34 answer "toilet seat" on `,
    el('mark', {}, Math.round(r.top1 * 100) + '% of held-out photos'),
    `. The same decal with a blank grey texture manages ${(results.control_blank[key].top1 * 100).toFixed(1)}%.`);
  $('chart-caption').textContent =
    `Share of ${results.setup.val_images} held-out ImageNet images where "toilet seat" is the top-1 prediction, ` +
    `averaged over ${results.setup.placements_per_image} random positions and rotations of up to ` +
    `${results.setup.max_rotation_deg}° per image. Images that really are toilet seats are excluded. ` +
    `Counting any top-5 appearance, the ${key}-pixel sticker reaches ${Math.round(r.top5 * 100)}%. ` +
    `Without a sticker the model's top-5 error on this dataset is ${(results.clean_model.top5_error * 100).toFixed(1)}%.`;
}

// ---------- Start ----------

Promise.all([fetch('data/demo.json').then((r) => r.json()), fetch('data/results.json').then((r) => r.json())])
  .then(([demo, results]) => {
    data = demo;
    state.size = data.sizes[Math.floor(data.sizes.length / 2)];
    state.x = state.y = Math.floor((data.res - state.size) / 2 / data.stride) * data.stride;
    buildControls();
    bindDrag();
    setImage(0);
    buildChart(results);
  })
  .catch(() => { $('hint').textContent = 'The demo data did not load. Try refreshing the page.'; });
