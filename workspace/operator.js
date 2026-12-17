// All user text is rendered as text. Browser mouse events supply the stroke samples.
const $ = id => document.getElementById(id);
const events = [], controls = {}, board = $('board'), ctx = board.getContext('2d');
let generation = 0, mode = 'idle', plan = [], position = 0, scene = {}, paths = {}, palette;
let active = 'Canvas', dragging = false, samples = [], candidate = null, verifiedLog = [], source = '';
let priorCount = 0;
function restore([state, recent, enabled]) {
  $('keep').checked = enabled;
  verifiedLog = recent.map(s => s.title);
  priorCount = recent.length;
  for (const key of Object.keys(controls)) controls[key].value = state[key];
  scene = state.canvas;
  paths = {};
  for (const [name,obj] of Object.entries(scene)) paths[name] = obj.points;
  redraw(); update();
  if (enabled) showStatus('Restored your saved draft and context. Ready for a new request.');
}
ctx.scale(2,2);
function setup([state, colors]) {
  palette = colors;
  for (const field of Object.keys(state)) {
    if (field === 'canvas') continue;
    if (['Tasks','Notes'].includes(field)) controls[field] = $(field).querySelector('textarea');
    else {
      const label = document.createElement('label');
      label.textContent = field;
      const input = document.createElement('input');
      input.readOnly = true;
      label.append(input);
      document.querySelector('.fields').append(label);
      controls[field] = input;
    }
    controls[field].value = state[field];
  }
  for (const app of document.querySelectorAll('article')) {
    const tab = document.createElement('button');
    tab.textContent = app.id;
    tab.id = 'tab'+app.id;
    tab.onclick = () => showApp(app.id);
    document.querySelector('nav').append(tab);
  }
  showApp('Canvas');
  redraw();
  update();
  privacy();
}
function showApp(name) {
  active = name;
  for (const el of document.querySelectorAll('article')) {
    el.hidden = el.id !== name;
    $('tab'+el.id).classList.toggle('on', !el.hidden);
  }
}
function snapshot() {
  const state = {canvas:scene};
  for (const [name, el] of Object.entries(controls)) state[name] = el.value;
  return state;
}
function stroke(points, color) {
  if (!points.length) return;
  ctx.beginPath();
  ctx.lineWidth = 4;
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.strokeStyle = palette[color];
  points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.stroke();
}
function redraw() {
  ctx.clearRect(0,0,640,400);
  for (const [key, item] of Object.entries(scene)) {
    if (candidate && candidate.key === key) continue;
    stroke(paths[key], item.color);
  }
  if (candidate) stroke(samples, candidate.color);
  $('objects').textContent = Object.keys(scene).join('  ·  ') || 'Draw a house, tree or star. Use Mistral for custom line art.';
}
function coords(e) {
  const b = board.getBoundingClientRect();
  return [(e.clientX-b.left)*640/b.width,(e.clientY-b.top)*400/b.height];
}
board.onpointerdown = e => {
  if (!candidate || mode !== 'running') return;
  dragging = true;
  samples = [coords(e)];
  board.setPointerCapture(e.pointerId);
  $('pointer').classList.add('down');
};
board.onpointermove = e => {
  if (dragging && candidate) { samples.push(coords(e)); redraw(); }
};
board.onpointerup = () => { dragging = false; $('pointer').classList.remove('down'); };
board.onpointercancel = () => { if (dragging) pause(); };
function discardStroke() {
  candidate = null;
  dragging = false;
  samples = [];
  $('pointer').classList.remove('down');
  $('pointer').style.display = 'none';
  redraw();
}
function showStatus(text) { $('status').textContent = text; }
function list(id, items, index) {
  $(id).replaceChildren(...items.map((item,i) => {
    const li = document.createElement('li');
    li.className = i < index ? 'done' : i === index ? 'current' : '';
    li.textContent = (i < index ? '✓ ' : (i+1)+'. ') + item;
    return li;
  }));
  const current = $(id).querySelector('.current');
  if (current) $(id).scrollTop = current.offsetTop - $(id).firstChild.offsetTop;
}
function update() {
  const run = mode === 'running', idle = mode === 'idle', stopped = mode === 'stopped';
  $('preview').disabled = !idle;
  $('listen').disabled = !idle && mode !== 'voice';
  $('listen').textContent = mode === 'voice' ? 'Done' : 'Speak';
  document.body.classList.toggle('operating', run);
  $('undo').disabled = !idle || verifiedLog.length <= priorCount;
  $('forecastBox').hidden = !['paused','review'].includes(mode) || !$('forecast').childElementCount;
  $('keep').disabled = $('export').disabled = !idle;
  $('run').disabled = !['review','paused'].includes(mode);
  $('run').textContent = mode === 'paused' ? 'Resume' : 'Run plan';
  $('pause').disabled = !run;
  $('cancel').disabled = idle || stopped;
  for (const id of ['speech','route','key']) $(id).disabled = !idle;
  $('request').disabled = run || stopped || mode === 'voice';
  for (const b of document.querySelectorAll('.examples button,nav button')) b.disabled = run || stopped;
  $('count').textContent = plan.length ? position+' / '+plan.length : '';
  list('plan', plan, position);
  list('memory', verifiedLog.slice(-12).reverse(), Infinity);
  $('badge').textContent = stopped ? 'Stopped' : run ? 'Operating · '+active :
    $('keep').checked ? 'Local memory on' : 'Session memory on';
}
function cancel(message='Cancelled. Verified steps are kept.') {
  if (mode === 'stopped') return;
  generation++;
  for (let i=events.length-1;i>=0;i--) {
    if (events[i].kind === 'keep') events[i].generation = generation;
    else events.splice(i,1);
  }
  mode = 'idle';
  plan = [];
  position = 0;
  discardStroke(); showStatus(message); update();
}
function pause() {
  if (mode !== 'running') return;
  generation++;
  mode = 'paused';
  discardStroke(); showStatus('Paused. Review the remaining steps before resuming.'); update();
}
function stop() {
  cancel();
  mode = 'stopped'; showStatus('Stopped. Close and reopen AakashDive to start again.'); update();
}
function ask(kind) {
  if (mode !== 'idle') return;
  generation++;
  mode = kind === 'voice' ? 'voice' : 'planning';
  events.push({kind, generation, text:$('request').value, route:$('route').value,
               speech:$('speech').value, key:$('key').value});
  showStatus(mode === 'voice' ? 'Wait for Listening…' : 'Preparing a plan…'); update();
}
function review([token,titles,provider,forecast]) {
  if (token !== generation || mode !== 'planning') return;
  $('forecast').replaceChildren();
  for (const obj of Object.values(forecast || {})) {
    const line = document.createElementNS('http://www.w3.org/2000/svg','polyline');
    line.setAttribute('stroke',palette[obj.color]);
    line.setAttribute('stroke-width','6');
    line.setAttribute('fill','none');
    line.setAttribute('points',obj.points.map(p=>p.join(',')).join(' '));
    $('forecast').append(line);
  }
  source = provider;
  plan = titles; position = 0; mode = 'review';
  showStatus(source+' · Check all '+plan.length+' steps. Run only if they match your request.');
  update();
}
function valid(token) {
  return mode === 'running' && token === generation && document.hasFocus() && !document.hidden;
}
function begin([token,app,key,color]) {
  if (!valid(token)) return false;
  showApp(app);
  $('badge').textContent = 'Operating · '+app;
  const el = app === 'Canvas' ? board : controls[key];
  if (!el || !el.isConnected || !el.getClientRects().length) return false;
  el.scrollIntoView({block:'nearest',behavior:'instant'});
  if (app === 'Canvas') candidate = {key,color};
  showStatus('Working · '+plan[position]); update();
  const r = el.getBoundingClientRect();
  return [r.left,r.top,r.width,r.height];
}
function pointer([token,x,y]) {
  if (!valid(token)) return false;
  expectedMouse = [x,y];
  const el = $('pointer');
  el.style.display = 'block';
  el.style.transform = 'translate('+x+'px,'+y+'px)';
  return true;
}
function commit([token,key,value,expected,before,undo]) {
  if (!valid(token) || !same(snapshot(),before)) return false;
  if (candidate) {
    if (candidate.key !== key || dragging) return false;
    if (value === null && undo) {
      delete scene[key]; delete paths[key];
    } else {
      if (!samples.length || samples.length !== expected.length ||
          samples.some(([x,y],i) => Math.hypot(x-expected[i][0],y-expected[i][1]) > 4)) return false;
      paths[key] = samples.slice();
      scene[key] = value;
    }
  } else {
    if (document.activeElement !== controls[key]) return false;
    controls[key].value = value;
    controls[key].dispatchEvent(new Event('input',{bubbles:true}));
  }
  discardStroke();
  position++;
  if (undo) verifiedLog.pop(); else verifiedLog.push(plan[position-1]);
  if (position === plan.length) {
    mode = 'idle'; $('request').value = '';
    showStatus('Verified '+position+' steps · '+source+'. Ready for a follow-up.');
  }
  update();
  return true;
}
function same(a,b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  return Object.keys(a).length === Object.keys(b).length && Object.keys(a).every(k => same(a[k],b[k]));
}
function privacy() {
  $('privacy').textContent = ($('route').value === 'local' ? 'Local planning. ' :
    'Cloud planning sends the request, six recent steps and canvas to Mistral. ') +
    ($('speech').value === 'cloud' ? 'Speak uploads audio to Mistral. ' : 'Audio stays local. ') +
    ($('route').value === 'local' && $('speech').value === 'local' ? '' : 'API charges may apply.');
}
$('speech').onchange = $('route').onchange = privacy;
$('preview').onclick = () => ask('plan');
$('keep').onchange = () => {
  events.push({kind:'keep',generation, enabled:$('keep').checked});
  update();
};
$('export').onclick = () => events.push({kind:'export', generation});
$('undo').onclick = () => ask('undo');
$('listen').onclick = () => mode === 'voice' ? events.push({kind:'finish',generation}) : ask('voice');
$('pause').onclick = pause;
$('cancel').onclick = () => cancel();
$('stop').onclick = stop;
$('run').onclick = () => {
  if (!['review','paused'].includes(mode)) return;
  mode = 'running'; events.push({kind:'run',generation}); update();
};
$('request').oninput = () => cancel('Command changed. Preview a new plan.');
$('request').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask('plan'); }
};
for (const b of document.querySelectorAll('.examples button')) b.onclick = () => {
  cancel('Preview the example or edit the request.');
  $('request').value = b.textContent;
};
window.addEventListener('blur', () => {
  if (mode === 'running') pause();
  else if (mode !== 'idle') cancel('Window lost focus. Preview again.');
});
window.addEventListener('keydown', e => {
  if (e.key === 'Escape') stop();
  else if (mode === 'running') pause();
},true);
document.addEventListener('pointerdown', e => {
  if (mode === 'running' && e.target !== board && !Object.values(controls).includes(e.target)
      && !['pause','stop','cancel'].includes(e.target.id)) pause();
},true);
let expectedMouse = null;
document.addEventListener('pointermove', e => {
  if (mode === 'running' && expectedMouse &&
      Math.hypot(e.clientX-expectedMouse[0],e.clientY-expectedMouse[1]) > 4) pause();
},true);
