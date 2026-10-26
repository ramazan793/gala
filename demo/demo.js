/* GALA live demo: one window, three hosts. Each host's WebGL2 viewer (agora/, flex/, dyna/) runs in an
   iframe that is rebuilt for every selection; this page picks its URL, shows a still and the download size
   until the visitor starts it, and talks to it through postMessage: pause and visibility in, download
   progress, ready, fps and errors out. Framed in the project page (?embed=1) it reports its height. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var params = new URLSearchParams(location.search);
  var embed = params.get('embed') === '1';
  var hud = params.get('hud') === '1';
  var touch = window.matchMedia('(pointer: coarse)').matches;
  var phoneUA = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);   // the viewers' own test (AGORA loads int8 bases there)

  // what the page says about each host; the identities, clips and sizes come from demo.json (tools/build_demo.py)
  var METHODS = {
    agora: {
      name: 'AGORA', cam: 'tracked', camLabel: 'Clip camera',
      motion: 'chips', motionLabels: { obama: 'Speech', magnus_wild: 'In the wild', gaia: 'Expressive' },
      host: '154 ms', gala: '5.5 ms', speedup: '×28', cols: 3,
    },
    flex: {
      name: 'FlexAvatar', cam: 'tracked', camLabel: 'Clip camera',
      motion: 'thumbs', host: '234 ms', gala: '4.4 ms', speedup: '×53', cols: 4,
    },
    dyna: {
      name: 'DynaAvatar', cam: 'free', camLabel: 'Capture camera',
      motion: null, people: [1, 5], host: '42.9 s', gala: '16.1 ms', speedup: '×2,659', cols: 3,
      note: 'GALA time with the skinning.',
    },
  };
  var ORDER = ['agora', 'flex', 'dyna'];

  var data = null;
  var m = ORDER.indexOf(params.get('m')) >= 0 ? params.get('m') : 'flex';
  var sel = {};                 // per host: { id, seq, cam, n }
  var optedIn = false;          // after the first start, every new selection starts by itself
  var paused = false;
  var visible = true;
  var frame = null;             // the viewer's iframe
  var total = 0;                // bytes the current selection downloads
  var hintTimer = 0;

  var stage = $('stage');
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.demo__tabs .tab'));

  function h(tag, attrs, kids) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') e.textContent = attrs[k];
      else if (k === 'on') e.addEventListener('click', attrs[k]);
      else if (attrs[k] !== null && attrs[k] !== undefined && attrs[k] !== false) e.setAttribute(k, attrs[k]);
    });
    (kids || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }
  var mb = function (b) { return (b / 1e6).toFixed(b < 9.5e6 ? 1 : 0) + ' MB'; };

  // ── the selection: its persons, its viewer URL, its download, its still ──
  // an identity drives its own clip, or (FlexAvatar's Ava256 subjects) the clip its viewer drives it with
  function ownSeq(k, id) { var o = data[k].own_seq; return (o && o[id]) || id; }
  function persons(s) {
    var ids = data[m].ids;
    if (m !== 'dyna' || s.n === 1) return [s.id];
    var k = ids.indexOf(s.id), out = [];
    for (var i = 0; i < Math.min(s.n, ids.length); i++) out.push(ids[(k + i) % ids.length]);
    return out;
  }
  function viewerUrl(s) {
    var q = new URLSearchParams();
    var p = persons(s);
    if (p.length > 1) q.set('ids', p.join(','));
    else q.set('id', s.id);
    if (s.seq && s.seq !== ownSeq(m, s.id)) q.set('seq', s.seq);
    if (s.cam !== METHODS[m].cam) q.set('cam', s.cam);
    if (hud) q.set('hud', '1');
    return m + '/index.html?' + q.toString();
  }
  function bytesOf(s) {
    var b = data[m].bytes;
    var n = (phoneUA && b.shared_mobile) || b.shared;
    persons(s).forEach(function (id) {
      var seq = m === 'dyna' ? id : s.seq;
      n += b.ids[id] + (b.seqs[seq] || 0) + ((b.id_seq && b.id_seq[id] && b.id_seq[id][seq]) || 0);
    });
    return n;
  }
  function stillOf(s) {
    return m + '/stills/' + (persons(s).length > 1 ? 'crowd_' : '') + encodeURIComponent(s.id) + '.jpg';
  }
  var thumbOf = function (id) { return m + '/thumbs/' + encodeURIComponent(id) + '.jpg'; };

  // ── the controls for the current host ──
  function seg(root, options, value, onPick) {
    root.textContent = '';
    options.forEach(function (o) {
      root.appendChild(h('button', {
        type: 'button', 'class': 'chip' + (o.value === value ? ' is-on' : ''), 'aria-pressed': o.value === value ? 'true' : 'false',
        text: o.label, on: function () { if (o.value !== value) onPick(o.value); },
      }));
    });
  }
  function thumbs(root, ids, value, onPick, own) {
    root.textContent = '';
    ids.forEach(function (id, i) {
      var img = h('img', { src: thumbOf(id), alt: '', loading: 'lazy', decoding: 'async' });
      img.onerror = function () { img.style.visibility = 'hidden'; };
      root.appendChild(h('button', {
        type: 'button', 'class': 'thumb' + (id === value ? ' is-on' : ''), 'aria-pressed': id === value ? 'true' : 'false',
        'aria-label': (own !== undefined ? 'Motion of person ' : 'Identity ') + (i + 1), 'data-own': id === own ? '' : null,
        title: id === own ? 'Its own clip' : null, on: function () { if (id !== value) onPick(id); },
      }, [img]));
    });
  }

  function renderSide() {
    var M = METHODS[m], D = data[m], s = sel[m];
    var idsRoot = $('ids');
    idsRoot.style.setProperty('--cols', M.cols);
    thumbs(idsRoot, D.ids, s.id, function (id) {
      var own = s.seq === ownSeq(m, s.id);
      s.id = id;
      if (M.motion === 'thumbs' && own) s.seq = ownSeq(m, id);   // a clip that was its own stays its own
      if (m === 'dyna') s.seq = id;
      update();
    });

    $('ctlMotion').hidden = !M.motion;
    var motion = $('motion');
    if (M.motion === 'chips') {
      $('motionTitle').textContent = 'Motion';
      motion.className = 'chips';
      seg(motion, D.seqs.map(function (q) { return { value: q, label: M.motionLabels[q] || q }; }), s.seq,
        function (q) { s.seq = q; update(); });
    } else if (M.motion === 'thumbs') {
      $('motionTitle').innerHTML = 'Motion from <small>any person’s clip</small>';
      motion.className = 'thumbs thumbs--small';
      thumbs(motion, D.seqs, s.seq, function (q) { s.seq = q; update(); }, ownSeq(m, s.id));
    }

    $('ctlPeople').hidden = !M.people;
    if (M.people) seg($('people'), M.people.map(function (n) { return { value: n, label: n === 1 ? '1' : n + ' at once' }; }), s.n,
      function (n) { s.n = n; update(); });
    seg($('cam'), [{ value: 'tracked', label: M.camLabel }, { value: 'free', label: 'Orbit' }], s.cam,
      function (c) { s.cam = c; update(); });

    var sp = $('speed');
    sp.textContent = '';
    sp.appendChild(h('p', { 'class': 'speed__cap', text: 'CPU time per animation step, from the paper' }));
    sp.appendChild(h('div', { 'class': 'speed__rows' }, [
      h('span', { 'class': 'c-host', text: M.name }), h('b', { 'class': 'c-host', text: M.host }),
      h('em', { text: M.speedup }),
      h('span', { 'class': 'c-gala', text: '+ GALA' }), h('b', { 'class': 'c-gala', text: M.gala }),
    ]));
    if (M.note) sp.appendChild(h('p', { 'class': 'speed__note', text: M.note }));
  }

  function renderTabs() {
    tabs.forEach(function (t) {
      var on = t.dataset.m === m;
      t.classList.toggle('is-active', on);
      t.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    stage.dataset.m = m;
  }

  // ── the stage: still → loading → live (or error) ──
  function setPhase(p) { stage.dataset.phase = p; reportHeight(); }

  function dropFrame() {
    if (!frame) return;
    try { frame.src = 'about:blank'; } catch (_) {}
    frame.remove();
    frame = null;
  }

  function showStill() {
    var s = sel[m];
    var poster = $('poster');
    poster.classList.remove('is-missing');
    poster.onerror = function () { poster.classList.add('is-missing'); };
    poster.src = stillOf(s);
    $('runMeta').textContent = mb(total) + ' download · runs on your GPU';
  }

  function webgl2() {
    try {
      var c = document.createElement('canvas');
      var gl = c.getContext('webgl2');
      if (gl) { var ext = gl.getExtension('WEBGL_lose_context'); if (ext) ext.loseContext(); }
      return !!gl;
    } catch (_) { return false; }
  }

  function start() {
    dropFrame();
    clearTimeout(hintTimer);
    $('hint').classList.remove('is-on');
    if (!webgl2()) { fail('This browser has no WebGL2, which the live demo needs.'); return; }
    paused = false;
    stage.classList.remove('is-paused');
    setPhase('loading');
    progress(0);
    var s = sel[m];
    frame = h('iframe', {
      'class': 'screen__frame', src: viewerUrl(s), title: METHODS[m].name + ' with GALA, live', allow: 'fullscreen',
    });
    stage.insertBefore(frame, stage.firstChild);
    $('open').href = viewerUrl(s);
  }

  function progress(bytes) {
    var f = total ? Math.min(1, bytes / total) : 0;
    $('loadBar').style.width = (100 * f).toFixed(1) + '%';
    $('loadText').textContent = f >= 0.995 ? 'Starting…' : 'Downloading ' + (bytes / 1e6).toFixed(0) + ' / ' + mb(total);
  }

  function goLive() {
    setPhase('live');
    tell({ type: 'visible', visible: visible });
    tell({ type: 'pause', paused: paused });
    $('fpsText').textContent = 'live';
    var s = sel[m];
    if (s.cam === 'free') {
      $('hint').textContent = touch ? 'Drag to orbit, pinch to zoom' : 'Drag to orbit, ctrl + scroll to zoom';
      $('hint').classList.add('is-on');
      hintTimer = setTimeout(function () { $('hint').classList.remove('is-on'); }, 6000);
    }
  }

  function fail(why) {
    dropFrame();
    setPhase('error');
    $('errText').textContent = why + ' Here is ' + METHODS[m].name + ' with GALA recorded on an iPhone 15 instead.';
    var v = $('errVideo');
    v.poster = '../static/img/posters/phone_' + m + '.jpg';
    v.src = '../static/video/phone_' + m + '.mp4';
    var p = v.play();
    if (p && p.catch) p.catch(function () {});
  }

  function tell(msg) {
    if (!frame || !frame.contentWindow) return;
    msg.gala = 1;
    frame.contentWindow.postMessage(msg, location.origin);
  }

  window.addEventListener('message', function (e) {
    if (e.origin !== location.origin || !frame || e.source !== frame.contentWindow || !e.data || !e.data.gala) return;
    var d = e.data;
    if (d.type === 'progress' && stage.dataset.phase === 'loading') progress(d.bytes);
    else if (d.type === 'ready') goLive();
    else if (d.type === 'stats' && !paused) $('fpsText').textContent = d.fps + ' fps';
    else if (d.type === 'error') fail('The live demo stopped in this browser (' + String(d.message).slice(0, 160) + ').');
  });

  // ── a new host or a new selection ──
  function update() {
    var s = sel[m];
    total = bytesOf(s);
    renderTabs();
    renderSide();
    var v = $('errVideo');
    v.pause();
    v.removeAttribute('src');
    if (optedIn) { showStill(); start(); }
    else { dropFrame(); setPhase('poster'); showStill(); }
  }

  tabs.forEach(function (t) {
    t.addEventListener('click', function () { if (t.dataset.m !== m) { m = t.dataset.m; update(); } });
  });
  $('run').addEventListener('click', function () { optedIn = true; start(); });
  $('pause').addEventListener('click', function () {
    paused = !paused;
    stage.classList.toggle('is-paused', paused);
    $('pause').setAttribute('aria-label', paused ? 'Play' : 'Pause');
    $('pause').title = paused ? 'Play' : 'Pause';
    $('fpsText').textContent = paused ? 'paused' : 'live';
    tell({ type: 'pause', paused: paused });
  });

  // full screen where the browser allows it on an element, else a new tab with the viewer alone
  var canFull = !!(document.fullscreenEnabled || document.webkitFullscreenEnabled);
  $('full').hidden = !canFull;
  $('open').hidden = canFull;
  $('full').addEventListener('click', function () {
    var fs = document.fullscreenElement || document.webkitFullscreenElement;
    if (fs) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    else (stage.requestFullscreen || stage.webkitRequestFullscreen).call(stage);
  });

  // off screen, the viewer stops drawing (and its clock)
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) {
      visible = es[es.length - 1].isIntersecting;
      tell({ type: 'visible', visible: visible });
    }, { threshold: 0 }).observe(stage);
  }

  // framed: the project page sizes the frame to this page
  function reportHeight() {
    if (!embed || window.parent === window) return;
    window.parent.postMessage({ galaDemo: 1, height: document.documentElement.scrollHeight }, location.origin);
  }
  if (embed && 'ResizeObserver' in window) new ResizeObserver(reportHeight).observe(document.body);
  window.addEventListener('load', reportHeight);

  fetch('demo.json').then(function (r) { return r.json(); }).then(function (d) {
    data = d;
    ORDER.forEach(function (k) {
      var ids = d[k].ids;
      sel[k] = { id: ids[0], seq: k === 'agora' ? d[k].seqs[0] : ownSeq(k, ids[0]), cam: METHODS[k].cam, n: 1 };
    });
    update();
  }).catch(function (err) {
    $('runMeta').textContent = 'The demo could not load its index (' + err + ').';
  });
})();
