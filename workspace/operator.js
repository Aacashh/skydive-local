// All user text is rendered as text. Browser mouse events supply the stroke samples.
const $ = id => document.getElementById(id);
const events = [], controls = {}, board = $('board'), ctx = board.getContext('2d');
let generation = 0, mode = 'idle', plan = [], position = 0, scene = {}, paths = {}, palette;
let active = 'Canvas', dragging = false, samples = [], candidate = null, verifiedLog = [], source = '';
let priorCount = 0;
let readyFirst = false, runningFirst = false, sheetOn = true;
function taskSheet() {
  const sheet = $('sheet');
  sheet.hidden = !sheetOn || !plan.length;
  sheet.replaceChildren();
  if (sheet.hidden) return;
  const groups = new Map();
  plan.forEach((title,i) => {
    const name = /^(Shipping|Billing)/.test(title) ? 'Addresses' :
      title.startsWith('Add task') ? 'Tasks' : title.startsWith('Add note') ? 'Notes' :
      title.startsWith('Undo') ? 'Undo' : 'Canvas';
    const g = groups.get(name) || [0,0];
    g[1]++; if (i < position) g[0]++;
    groups.set(name,g);
  });
  for (const [name,[done,total]] of groups) {
    const row = document.createElement('div'), count = document.createElement('small');
    row.textContent = name;
    count.textContent = done === total ? '✓ Done' : done+' of '+total;
    row.append(count); sheet.append(row);
  }
  const bar = document.createElement('progress');
  bar.max = plan.length; bar.value = position; sheet.append(bar);
}
$('sheetToggle').onclick = () => {
  sheetOn = !sheetOn;
  $('sheetToggle').setAttribute('aria-pressed',String(sheetOn));taskSheet();
};
function clarify([token,message,options]) {
  if (token !== generation || mode === 'stopped') return;
  const origin = expectedMouse || [window.innerWidth*.32,window.innerHeight*.46];
  cancel(message);
  const b = $('bubble');
  $('question').textContent = message;
  $('answers').replaceChildren();
  for (const [label, text] of Object.entries(options).concat([['Edit request',null]])) {
    const choice = document.createElement('button');
    choice.textContent = label;
    choice.onclick = () => {
      b.hidden = true;
      if (text) { $('request').value = text; ask('plan'); }
      else { $('pointer').style.display='none'; $('request').focus(); }
    };
    $('answers').append(choice);
  }
  b.hidden = false;
  const [x,y] = origin, w=b.offsetWidth, h=b.offsetHeight;
  const avoid = Array.from(document.querySelectorAll('button,input,textarea,select,#status'))
    .filter(el=>el.getClientRects().length).map(el=>el.getBoundingClientRect());
  const choices = [[x+48,y+10],[x-w-20,y+10],[x-w/2,y-h-20],[x-w/2,y+55]];
  const ranked = choices.map(([left,top]) => {
    left=Math.max(8,Math.min(left,innerWidth-w-8));
    top=Math.max(8,Math.min(top,innerHeight-h-8));
    const penalty=avoid.reduce((sum,r)=>sum+
      Math.max(0, Math.min(left+w,r.right)-Math.max(left,r.left))*
      Math.max(0,Math.min(top+h,r.bottom)-Math.max(top,r.top)),0);
    return {left,top,penalty};
  }).sort((a,b)=>a.penalty-b.penalty);
  b.style.left=ranked[0].left+'px';b.style.top=ranked[0].top+'px';
  $('pointer').style.display='block';
  $('pointer').style.transform='translate('+origin[0]+'px,'+origin[1]+'px)';
}
function streamed([token,titles,eligible]) {
  if (mode !== 'planning' || token !== generation || runningFirst) return;
  plan=titles;readyFirst=eligible;
  showStatus(eligible ? 'Still planning. You can approve the first step alone or wait for the full plan.' :
    'Receiving the drawing. I’ll show the preview when it’s complete.');
  update();
}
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
  $('first').hidden = !readyFirst;
  $('run').disabled = !['review','paused'].includes(mode);
  $('run').textContent = mode === 'paused' ? 'Resume' : 'Run plan';
  $('pause').disabled = !run;
  $('cancel').disabled = idle || stopped;
  for (const id of ['speech','route','key']) $(id).disabled = !idle;
  $('request').disabled = run || stopped || mode === 'voice';
  for (const b of document.querySelectorAll('.examples button,nav button')) b.disabled = run || stopped;
  $('count').textContent = plan.length ? position+' / '+plan.length : '';
  list('plan', plan, position);
  taskSheet();
  list('memory', verifiedLog.slice(-12).reverse(), Infinity);
  $('badge').textContent = stopped ? 'Stopped' : run ? 'Operating · '+active :
    $('keep').checked ? 'Local memory on' : 'Session memory on';
}
function cancel(message='Cancelled. Verified steps are kept.') {
  if (mode === 'stopped') return;
  readyFirst=runningFirst=false;
  $('bubble').hidden=true;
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
  $('bubble').hidden=true;
  $('pointer').style.display='none';
  readyFirst=runningFirst=false;
  plan=[];position=0;
  generation++;
  mode = kind === 'voice' ? 'voice' : 'planning';
  events.push({kind, generation, text:$('request').value, route:$('route').value,
               speech:$('speech').value, key:$('key').value});
  showStatus(mode === 'voice' ? 'Wait for Listening…' : 'Preparing a plan…'); update();
}
function review([token,titles,provider,forecast]) {
  if (token !== generation || mode !== 'planning') return;
  readyFirst=runningFirst=false;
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
  return true;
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
  const tilt = expectedMouse ? Math.max(-12,Math.min(12,(x-expectedMouse[0])*.32)) : 0;
  expectedMouse = [x,y];
  const el = $('pointer');
  el.style.display = 'block';
  el.style.transform = 'translate('+x+'px,'+y+'px) rotate('+tilt+'deg)';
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
  if (expectedMouse) {
    const ring = document.createElement('span');
    ring.className='pop';ring.style.left=(expectedMouse[0]-13)+'px';ring.style.top=(expectedMouse[1]-13)+'px';
    document.body.append(ring);setTimeout(()=>ring.remove(),520);
  }
  discardStroke();
  position++;
  if (undo) verifiedLog.pop(); else verifiedLog.push(plan[position-1]);
  if (runningFirst) {
    mode='planning'; showStatus('First edit verified. Waiting for the remaining steps…');
  } else if (position === plan.length) {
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
$('first').onclick = () => {
  if (mode === 'planning' && readyFirst) {
    mode='running';runningFirst=true;readyFirst=false;plan=plan.slice(0,1);
    events.push({kind:'first',generation});update();return;
  }
};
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
