const {pages, models, version} = snapshot;
const stems = Object.keys(pages);
const arms = [...new Set(Object.values(pages).flatMap(p => Object.keys(p.arms)))];
const $ = id => document.getElementById(id);
const grid = document.querySelector('main');
const names = {eynollah:'Eynollah', heron:'Heron', ds:'DS', dl:'DL', v8:'V8', historic:'Historic'};
const descriptions = {
  H1a:'Full page', H1b:'2×2 · 80%', H1c:'2×2 · 70%', H1d:'2×2 · 60%',
  H1e:'2×2 · 55%', H1f:'2×2 · halves', H1g:'3×3 · 50%', H1h:'3×3 · 45%',
  H1i:'3×3 · 40%', H1j:'3×3 · thirds', H2a2:'2 columns', H2a3:'3 columns',
  H2b2:'2 rows', H2b3:'3 rows', H2c23:'2×3', H2c32:'3×2', H2d:'H1e + center',
  H2e:'Offset grids', H2f:'Cross · 60%', H3a:'Full page', H3b:'Split halves', H3c:'2 columns',
  H3d:'3 columns', H3e:'2×2', H3f:'3×2', H3g:'3×3', H3h:'Bottom 22%'
};
function describe(arm) {
  const note = arm.startsWith('H3i') ? `Blocks + ${arm.slice(3)}%` : descriptions[arm];
  return note ? `${arm} · ${note}` : arm;
}
for (const stem of stems) $('page').add(new Option(stem, stem));
for (const model of models) {
  for (const id of ['model','ref']) $(id).add(new Option(names[model], model));
}
for (const arm of arms) {
  for (const id of ['arm','refArm']) $(id).add(new Option(describe(arm), arm));
}
if (arms.includes('H2f')) $('arm').value = 'H2f';
$('refArm').value = 'H1a';
let mode = 'pages';

// Unsupported classes must not look like a successful run with zero detections.
function supports(model, layer) {
  if (layer === 'all') return true;
  if (model === 'eynollah') return ['text','line'].includes(layer);
  if (model === 'historic') return ['picture','headline','advertisement'].includes(layer);
  return ['text','picture','table','other'].includes(layer);
}
function side(stem, model, arm) {
  const page = pages[stem], ids = page.arms[arm] || [], files = page.have[model];
  const available = ids.filter(id => files[id]);
  let issue = '';
  if (!page.arms[arm]) issue = 'not planned';
  else if (!supports(model, $('layer').value)) issue = 'unsupported layer';
  else if (!available.length) issue = 'missing';
  else if (available.length !== ids.length) issue = `partial ${available.length}/${ids.length}`;
  return {stem, model, arm, ids, files, available, issue, name:`${names[model]} ${arm}`};
}
function reference({stem, model, arm}) {
  const ref = $('ref').value, geometry = $('refArm').value;
  if (ref === 'none') return null;
  if (ref === 'deployed') return side(stem, 'eynollah', pages[stem].baseline);
  return side(stem, ref === 'same' ? model : ref, geometry === 'same' ? arm : geometry);
}

// Share in-flight loads (especially a fixed comparator), but retain only a few
// recently used chunks. A script hands its data to its own load handler.
const chunks = new Map();
function load(path) {
  if (!chunks.has(path)) {
    const script = document.createElement('script');
    script.src = `${path}?v=${version}`;
    const promise = new Promise((resolve, reject) => {
      script.onload = script.onerror = () => {
        script.remove();
        if (script.data) resolve(script.data);
        else {
          chunks.delete(path);
          reject(new Error(`Could not load ${path}`));
        }
      };
    });
    if (chunks.size >= 12) chunks.delete(chunks.keys().next().value);
    chunks.set(path, promise);
    document.head.append(script);
  }
  return chunks.get(path);
}
async function detections({stem, model, files, available}, layer) {
  const owners = [...new Set(available.map(id => files[id]))];
  const parts = await Promise.all(owners.map(arm => load(`viewer/${model}/${encodeURIComponent(stem)}/${arm}.js`)));
  const windows = Object.assign({}, ...parts);
  const shapes = [];
  for (const id of available) {
    for (const d of windows[id]) {
      if (layer === 'all' ? d.kind !== 'line' : d.kind === layer) shapes.push(d);
    }
  }
  return shapes;
}

// The scans never enter the canvas: file:// image origins cannot taint the masks.
const colors = {
  new:[0,163,106,156], lost:[224,26,85,160], common:[44,98,201,75],
  candidate:[125,61,205,124], raw:[39,14,82,230], edges:[215,114,0,255]
};
function rgb(color) { return `rgb(${color.slice(0,3)})`; }
function rect(box, sx, sy) {
  const [l,t,r,b] = box;
  return [Math.round(l*sx), Math.round(t*sy), Math.round(r*sx), Math.round(b*sy)];
}
function shape(ctx, d, sx, sy) {
  ctx.beginPath();
  if (d.polygon?.length >= 3) {
    for (const [x,y] of d.polygon) ctx.lineTo(x*sx, y*sy);
    ctx.closePath();
  } else {
    const [l,t,r,b] = rect(d.box, sx, sy);
    ctx.rect(l,t,r-l,b-t);
  }
}
function mask(ctx, items, sx, sy) {
  const {width, height} = ctx.canvas;
  ctx.clearRect(0,0,width,height);
  for (const d of items) {
    shape(ctx, d, sx, sy);
    ctx.fill();
  }
  return ctx.getImageData(0,0,width,height);
}
// h_run encodes the source rect in the ID, even for windows not run yet.
function windows(side, sx, sy, ids = side.ids) {
  const {rects} = pages[side.stem];
  return ids.map(id => rect(rects[id] || id.split('-').map(Number), sx, sy));
}
function footprint(side, width, height, sx, sy) {
  const area = new Uint8Array(width*height);
  for (const [l,t,r,b] of windows(side, sx, sy, side.available)) {
    for (let y=t; y<b; y++) area.fill(1, y*width+l, y*width+r);
  }
  return area;
}
function compare(ctx, sx, sy, a, b, left, right, onlyDiff) {
  const {width, height} = ctx.canvas;
  const image = mask(ctx, left, sx, sy), pixels = image.data;
  const other = right && mask(ctx, right, sx, sy).data;
  const area = footprint(a, width, height, sx, sy);
  const base = right && footprint(b, width, height, sx, sy);
  const palette = [null, other ? colors.new : colors.candidate, colors.lost, onlyDiff ? null : colors.common];
  const counts = [0,0,0,0];
  let total = 0;
  for (let i=0, p=0; i<area.length; i++, p+=4) {
    const bits = (pixels[p+3] >= 128 ? 1 : 0) | (other && other[p+3] >= 128 ? 2 : 0);
    pixels[p+3] = 0;
    if (!area[i] || (base && !base[i])) continue;
    total++;
    counts[bits]++;
    const c = palette[bits];
    if (c) {
      pixels[p] = c[0]; pixels[p+1] = c[1]; pixels[p+2] = c[2]; pixels[p+3] = c[3];
    }
  }
  ctx.putImageData(image,0,0);
  if (!total) return 'No shared window area';
  const pct = n => `${(100*counts[n]/total).toFixed(2)}%`;
  const scope = total < area.length ? ` · ${(100*total/area.length).toFixed(1)}% of page in scope` : '';
  return (other ? `New ${pct(1)} · Lost ${pct(2)} · Common ${pct(3)}` : `Candidate ${pct(1)}`) + scope;
}
function boundaries(ctx, a, sx, sy) {
  for (const [l,t,r,b] of windows(a, sx, sy)) {
    ctx.lineWidth = 4; ctx.strokeStyle = '#ffffffb3'; ctx.strokeRect(l,t,r-l,b-t);
    ctx.lineWidth = 2.5; ctx.strokeStyle = rgb(colors.edges); ctx.setLineDash([10,5]);
    ctx.strokeRect(l,t,r-l,b-t); ctx.setLineDash([]);
  }
}
function outlines(ctx, items, sx, sy, paper, size) {
  ctx.strokeStyle = rgb(colors.raw);
  ctx.lineWidth = 1.6;
  for (const d of items) {
    shape(ctx, d, sx, sy);
    ctx.stroke();
  }
  paper.onmousemove = e => {
    const bounds = paper.getBoundingClientRect();
    const x = (e.clientX-bounds.left)*size[0]/bounds.width;
    const y = (e.clientY-bounds.top)*size[1]/bounds.height;
    paper.title = items.filter(({box:[l,t,r,b]}) => l<=x && x<r && t<=y && y<b)
      .map(d => `${d.label} ${d.score == null ? '' : d.score.toFixed(3)} [${d.box}]`).join('\n');
  };
}

function status(a, b) {
  return [a.issue && `Candidate ${a.issue}`, b?.issue && `Comparator ${b.issue}`].filter(Boolean).join(' · ');
}
async function mount(tile) {
  const {a, b} = tile.selection, size = pages[a.stem].size;
  const paper = tile.querySelector('.paper'), stats = tile.querySelector('.stats');
  const scan = new Image();
  scan.alt = a.stem;
  scan.onerror = () => { paper.dataset.error = 'Preview unavailable'; };
  scan.src = tile.querySelector('a').href;
  paper.append(scan);
  const diff = $('diff').checked && b;
  const paired = b && !a.issue && !b.issue;
  const layer = $('layer').value;
  const show = $('overlay').checked && a.available.length && supports(a.model,layer) && (!diff || paired);
  if (!show && !$('edges').checked) return;
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 1400/Math.max(...size));
  canvas.width = Math.round(size[0]*scale);
  canvas.height = Math.round(size[1]*scale);
  const sx = canvas.width/size[0], sy = canvas.height/size[1];
  const ctx = canvas.getContext('2d', {willReadFrequently:true});
  paper.append(canvas);
  if (show) {
    const issue = status(a,b);
    try {
      const [left,right] = await Promise.all([detections(a,layer), paired ? detections(b,layer) : null]);
      if (!canvas.isConnected) return;
      const result = compare(ctx,sx,sy,a,b,left,right,diff);
      const n = right ? `${left.length} vs ${right.length}` : left.length;
      stats.textContent = [issue, result, `${n} detections`].filter(Boolean).join(' · ');
      if ($('raw').checked && !diff) outlines(ctx,left,sx,sy,paper,size);
    } catch (error) {
      if (!canvas.isConnected) return;
      stats.textContent = `Overlay unavailable · ${error.message}`;
      stats.classList.add('warn');
    }
  }
  if ($('edges').checked) boundaries(ctx,a,sx,sy);
}
function unmount(tile) {
  const paper = tile.querySelector('.paper');
  const canvas = paper.querySelector('canvas');
  if (canvas) canvas.width = 0;
  paper.replaceChildren();
  paper.onmousemove = null;
  paper.removeAttribute('title');
}
const visible = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (!target.isConnected) continue;
    if (isIntersecting) mount(target);
    else unmount(target);
  }
}, {rootMargin:'220px 0px'});

function card(a) {
  const {stem, model, arm} = a, b = reference(a);
  const tile = $('tile').content.firstElementChild.cloneNode(true);
  tile.selection = {a,b};
  tile.querySelector('h2').textContent = mode === 'pages' ? stem : mode === 'models' ? names[model] : describe(arm);
  const issue = status(a,b), stats = tile.querySelector('.stats');
  stats.textContent = issue || 'Ready';
  stats.classList.toggle('warn', !!issue);
  tile.querySelector('.meta').textContent = `${a.name}${b ? ` vs ${b.name}` : ''} · ${a.available.length}/${a.ids.length} windows`;
  tile.querySelector('.paper').style.aspectRatio = pages[stem].size.join('/');
  tile.querySelector('a').href = `../corpus60/preview/${encodeURIComponent(stem)}.jpg`;
  for (const button of tile.querySelectorAll('button')) {
    button.hidden = button.dataset.mode === mode;
    button.onclick = () => {
      $('page').value = stem;
      $('model').value = model;
      $('arm').value = arm;
      changeMode(button.dataset.mode);
    };
  }
  grid.append(tile);
  visible.observe(tile);
  return !issue;
}
function legend(unpaired) {
  const show = $('overlay').checked, paired = $('ref').value !== 'none';
  const diff = paired && $('diff').checked;
  $('diff').disabled = !show || !paired;
  $('raw').disabled = !show || diff;
  $('legend').replaceChildren();
  function swatch(color, text) {
    const item = document.createElement('span');
    item.style.setProperty('--color', rgb(color));
    item.textContent = text;
    $('legend').append(item);
  }
  if (show && paired) {
    swatch(colors.new, 'New'); swatch(colors.lost, 'Lost');
  }
  if (show && !diff) {
    if (paired) swatch(colors.common, 'Common');
    if (!paired || unpaired) swatch(colors.candidate, paired ? 'Unpaired' : 'Candidate');
    if ($('raw').checked) swatch(colors.raw, 'Raw');
  }
  if ($('edges').checked) swatch(colors.edges, 'Windows');
}
function render() {
  visible.disconnect();
  for (const tile of grid.children) unmount(tile);
  grid.replaceChildren();
  for (const button of document.querySelectorAll('nav button')) {
    button.setAttribute('aria-pressed', button.dataset.mode === mode);
  }
  $('model').disabled = mode === 'models';
  $('arm').disabled = mode === 'arms';
  $('refArm').disabled = ['deployed','none'].includes($('ref').value);
  const stem = $('page').value, model = $('model').value, arm = $('arm').value;
  $('automatic').textContent = $('ref').value === 'none' ? '—' :
    mode === 'pages' ? 'H1a / H3b · per page' : describe(pages[stem].baseline);
  const list = mode === 'pages' ? stems.map(s => side(s,model,arm)) :
    mode === 'models' ? models.map(m => side(stem,m,arm)) :
    Object.keys(pages[stem].arms).map(g => side(stem,model,g));
  let ready = 0;
  for (const a of list) if (card(a)) ready++;
  $('summary').textContent = `${ready}/${list.length} ready`;
  legend(ready < list.length);
}
function selectPage() {
  if (mode === 'pages') grid.children[$('page').selectedIndex].scrollIntoView();
  else { render(); window.scrollTo(0,0); }
}
function changeMode(value) {
  mode = value;
  render();
  if (mode === 'pages') selectPage();
  else window.scrollTo(0,0);
}
for (const button of document.querySelectorAll('nav button')) button.onclick = () => changeMode(button.dataset.mode);
for (const id of ['model','arm','layer','ref','refArm','diff','overlay','edges','raw']) $(id).onchange = render;
$('page').onchange = selectPage;
for (const [id,delta] of [['prev',-1],['next',1]]) {
  $(id).onclick = () => {
    $('page').selectedIndex = ($('page').selectedIndex + delta + stems.length) % stems.length;
    selectPage();
  };
}
$('size').onchange = () => {
  const top = document.querySelector('header').getBoundingClientRect().bottom;
  const inView = tile => {
    const box = tile.getBoundingClientRect();
    return box.bottom > top && box.top < innerHeight;
  };
  const selected = mode === 'pages' && grid.children[$('page').selectedIndex];
  const focus = selected && inView(selected) ? selected : [...grid.children].find(inView);
  grid.style.setProperty('--cols', $('size').value);
  focus?.scrollIntoView();
};
new ResizeObserver(([entry]) => grid.style.setProperty('--top', `${entry.target.offsetHeight+10}px`))
  .observe(document.querySelector('header'));
render();
