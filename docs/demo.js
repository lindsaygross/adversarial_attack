// Interactive adversarial sticker demo.
// Every prediction shown here was computed ahead of time by build_demo.py with
// the real ResNet-34. This file only looks results up and draws them.

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const sticker = $('sticker');
const photo = $('photo');
const heat = $('heat');

const state = { image: 0, size: 72, angle: 0, ix: 0, iy: 0 };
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
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const el = (tag, attrs = {}, text) => {
  const node = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  return node;
};

// ---------- Rendering ----------

function placeSticker() {
  const s = scale();
  sticker.style.width = sticker.style.height = state.size * s + 'px';
  sticker.style.transform =
    `translate(${state.ix * data.stride * s}px, ${state.iy * data.stride * s}px) rotate(${state.angle}deg)`;
}

function renderReadout() {
  const img = data.images[state.image];
  const [cleanIdx, cleanP] = img.clean[0];
  $('clean-call').innerHTML = '';
  $('clean-call').append(label(cleanIdx), el('span', { class: 'pct' }, pct(cleanP)));

  const g = grid();
  const cell = state.iy * g.n + state.ix;
  const rows = [];
  for (let j = 0; j < data.top_k; j++) rows.push([g.k[cell * data.top_k + j], g.p[cell * data.top_k + j]]);
  if (!rows.some(([i]) => i === data.target)) rows.push([data.target, g.t[cell]]);

  const [topIdx, topP] = rows[0];
  const call = $('adv-call');
  call.innerHTML = '';
  call.append(topIdx === data.target ? el('mark', {}, label(topIdx)) : label(topIdx), el('span', { class: 'pct' }, pct(topP)));

  const bars = $('bars');
  bars.innerHTML = '';
  rows.forEach(([i, p]) => {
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
    `On this photo, at this size and rotation, "${label(data.target)}" is the top answer at ${share}% of positions.`;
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

function moveTo(ix, iy) {
  const n = grid().n;
  state.ix = clamp(ix, 0, n - 1);
  state.iy = clamp(iy, 0, n - 1);
  render();
}

function setSize(size) {
  const cx = state.ix * data.stride + state.size / 2;
  const cy = state.iy * data.stride + state.size / 2;
  state.size = size;
  const n = grid().n;
  state.ix = clamp(Math.round((cx - size / 2) / data.stride), 0, n - 1);
  state.iy = clamp(Math.round((cy - size / 2) / data.stride), 0, n - 1);
  renderAll();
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

function setImage(i) {
  state.image = i;
  const img = data.images[i];
  photo.src = 'img/' + img.file;
  photo.alt = img.alt;
  document.querySelectorAll('#thumbs button').forEach((b, j) => b.setAttribute('aria-pressed', String(j === i)));
  renderAll();
}

function buildControls() {
  const thumbs = $('thumbs');
  data.images.forEach((img, i) => {
    const b = el('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': img.alt });
    b.append(el('img', { src: 'img/' + img.file, alt: '', loading: 'lazy' }));
    b.addEventListener('click', () => setImage(i));
    thumbs.append(b);
  });
  segmented($('sizes'), data.sizes, (v) => v + ' px', state.size, setSize);
  const ranked = [...data.images].sort((a, b) => a.fooled_pct - b.fooled_pct);
  const worst = ranked[0], best = ranked[ranked.length - 1];
  $('spread').textContent = `It is not equally strong everywhere: across every placement here it wins ` +
    `${Math.round(worst.fooled_pct)}% of the time on the ${worst.short} photo and ${Math.round(best.fooled_pct)}% on the ${best.short}.`;
  segmented($('angles'), data.angles, (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) + '°', state.angle, (v) => {
    state.angle = v;
    renderAll();
  });
  $('heat-toggle').addEventListener('change', (e) => stage.classList.toggle('show-heat', e.target.checked));

  const credits = $('credits');
  credits.textContent = 'Free to use under the Pexels License: ';
  data.images.forEach((img, i) => {
    if (i) credits.append(', ');
    credits.append(el('a', { href: img.page, target: '_blank', rel: 'noopener noreferrer' }, img.short));
  });
}

// ---------- Dragging ----------

function bindDrag() {
  let grab = null;
  const toCell = (clientX, clientY) => {
    const r = stage.getBoundingClientRect();
    const s = scale();
    moveTo(Math.round((clientX - r.left - grab.dx) / s / data.stride),
           Math.round((clientY - r.top - grab.dy) / s / data.stride));
  };
  stage.addEventListener('pointerdown', (e) => {
    const s = scale();
    const r = stage.getBoundingClientRect();
    const left = state.ix * data.stride * s;
    const top = state.iy * data.stride * s;
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    const half = (state.size * s) / 2;
    const onSticker = Math.hypot(px - left - half, py - top - half) <= half;
    // Grabbing the sticker keeps the grab point; pressing elsewhere centres it under the pointer.
    grab = onSticker ? { dx: px - left, dy: py - top } : { dx: half, dy: half };
    stage.setPointerCapture(e.pointerId);
    sticker.classList.add('dragging');
    toCell(e.clientX, e.clientY);
    e.preventDefault();
  });
  stage.addEventListener('pointermove', (e) => { if (grab) toCell(e.clientX, e.clientY); });
  const release = () => { grab = null; sticker.classList.remove('dragging'); };
  stage.addEventListener('pointerup', release);
  stage.addEventListener('pointercancel', release);

  sticker.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!step) return;
    e.preventDefault();
    moveTo(state.ix + step[0], state.iy + step[1]);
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
    const n = grid().n;
    state.ix = state.iy = Math.floor(n / 2);
    buildControls();
    bindDrag();
    setImage(0);
    buildChart(results);
  })
  .catch(() => { $('hint').textContent = 'The demo data did not load. Try refreshing the page.'; });
