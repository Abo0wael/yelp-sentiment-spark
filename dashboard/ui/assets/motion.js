/* Motion runtime for the Yelp Sentiment dashboard, direction 02 "The Meridian".
   design/creative-direction-02.md · design/pinterest-reference-02-analysis.md
   - IntersectionObserver reveals (.rv word masks, .reveal, .reveal-bars) and count-ups
   - one scroll loop (rAF-batched, passive) for every scroll-linked effect:
       [data-scrub] collapse into the ring · [data-depth-scene] three-plane parallax ·
       [data-paper] fade through grey · [data-bright] headings · [data-scrollx] giant type ·
       the progress dome
   - [data-steps] scroll steps (timeline reel, phases) · [data-hl] moving highlight / raised column
   - [data-geo] tile map with a year scrubber · [data-deck] shuffle deck · [data-tabs] stepper
   - page curtain on navigation · result pop-up (Try It, 2 s, unchanged)
   Streamlit swaps DOM on reruns, so a MutationObserver re-scans new nodes. Every effect
   degrades to static, readable content when this script does not run. */
(() => {
  if (window.__ysMotion) { window.__ysMotion.scan(); return; }

  const root = document.documentElement;
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  root.classList.add('motion');
  if (reduce) root.classList.add('reduce');
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
  const fmtInt = v => Math.round(v).toLocaleString('en-US');
  const fmtPct = (v, d) => (v * 100).toFixed(d === undefined ? 1 : d) + '%';

  /* ---------- count-up ---------- */
  const fmt = (v, dec) => v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
  const easeOutExpo = t => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t));
  function countUp(node) {
    const to = parseFloat(node.dataset.count);
    const dec = parseInt(node.dataset.dec || '0', 10);
    const from = node.dataset.from !== undefined ? parseFloat(node.dataset.from) : to * 0.5;
    const dur = parseInt(node.dataset.dur || '1800', 10);
    const out = node.querySelector('.cnum') || node;
    if (reduce || !isFinite(to)) { out.textContent = fmt(to, dec); return; }
    const t0 = performance.now();
    const step = now => {
      const t = Math.min(1, (now - t0) / dur);
      out.textContent = fmt(from + (to - from) * easeOutExpo(t), dec);
      if (t < 1) requestAnimationFrame(step);
    };
    out.textContent = fmt(from, dec);
    requestAnimationFrame(step);
  }

  /* ---------- in-view reveals ---------- */
  const io = new IntersectionObserver(entries => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      const t = e.target;
      t.classList.add('in');
      if (t.dataset.count !== undefined) countUp(t);
      t.querySelectorAll('[data-count]').forEach(c => { if (!c.classList.contains('in')) { c.classList.add('in'); countUp(c); } });
      io.unobserve(t);
    }
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 });

  /* ---------- scroll steps (timeline reel, phases) ---------- */
  function activate(container, index) {
    if (container._active === index) return;
    container._active = index;
    const steps = container.querySelectorAll('[data-step]');
    container.style.setProperty('--step', index);
    container.style.setProperty('--prog', steps.length > 1 ? (index / (steps.length - 1)).toFixed(3) : 1);
    steps.forEach(s => {
      const k = +s.dataset.step;
      s.classList.toggle('cur', k === index);
      s.classList.toggle('past', k < index);
    });
    container.querySelectorAll('[data-s]').forEach(p => {
      const k = +p.dataset.s;
      p.classList.toggle('on', k <= index);
      p.classList.toggle('cur', k === index);
    });
  }
  function setupSteps(container) {
    container.dataset.live = '1';
    activate(container, 0);
    const stepIO = new IntersectionObserver(entries => {
      for (const e of entries) if (e.isIntersecting) activate(container, +e.target.dataset.step);
    }, { rootMargin: '-42% 0px -48% 0px', threshold: 0 });
    container.querySelectorAll('[data-step]').forEach(s => stepIO.observe(s));
  }

  /* ---------- the scroll loop ---------- */
  const scrollers = new Set(), scrubs = new Set(), scenes = new Set(), brights = new Set();
  let papers = [];
  let dome = null, frameQueued = false;
  const mainEl = () => document.querySelector('[data-testid="stMain"]');

  function measureScrub(s) {
    const core = s.querySelector('.collapse-core'), num = s.querySelector('.collapse-num');
    if (!core || !num) return;
    const se = Math.min(1, (core.offsetWidth * 0.6) / Math.max(1, num.offsetWidth));
    s.style.setProperty('--se', se.toFixed(3));
    s.style.setProperty('--unit-y', (num.offsetHeight * se / 2 + 14).toFixed(0) + 'px');
  }

  function frame() {
    frameQueued = false;
    const vh = window.innerHeight, wide = window.innerWidth > 860;

    scrollers.forEach(n => {
      if (!n.isConnected) { scrollers.delete(n); return; }
      const r = n.getBoundingClientRect();
      if (r.bottom < -50 || r.top > vh + 50) return;
      const p = clamp((vh - r.top) / (vh + r.height), 0, 1);
      const track = n.firstElementChild;
      const travel = Math.max(0, track.scrollWidth - n.clientWidth * 0.6);
      track.style.transform = `translate3d(${(-p * travel).toFixed(1)}px,0,0)`;
    });

    scrubs.forEach(s => {
      if (!s.isConnected) { scrubs.delete(s); return; }
      const r = s.getBoundingClientRect();
      const total = Math.max(1, s.offsetHeight - vh);
      const p = clamp(-r.top / total, 0, 1);
      s.style.setProperty('--p', p.toFixed(4));
      if (p > 0.82) s.classList.add('landed'); else if (p < 0.5) s.classList.remove('landed');
    });

    scenes.forEach(sc => {
      if (!sc.isConnected) { scenes.delete(sc); return; }
      const r = sc.getBoundingClientRect();
      if (r.bottom < -100 || r.top > vh + 100) return;
      const off = (r.top + r.height / 2) - vh / 2;
      sc.querySelectorAll('[data-depth]').forEach(c => {
        const f = wide ? { 1: -0.2, 2: -0.09, 3: 0.03 }[c.dataset.depth] || 0 : 0;
        c.style.setProperty('--py', (off * f).toFixed(1) + 'px');
      });
    });

    let paper = 0;
    papers = papers.filter(p => p.isConnected);
    papers.forEach(p => {
      const r = p.getBoundingClientRect();
      const cov = (Math.min(r.bottom, vh) - Math.max(r.top, 0)) / vh;
      paper = Math.max(paper, smooth(0.45, 0.9, cov));
    });
    root.style.setProperty('--paper', paper.toFixed(3));

    brights.forEach(b => {
      if (!b.isConnected) { brights.delete(b); return; }
      const r = b.getBoundingClientRect();
      b.style.setProperty('--b', smooth(0, 1, (vh - r.top) / (vh * 0.42)).toFixed(3));
    });

    const m = mainEl();
    if (dome && m) {
      const max = m.scrollHeight - m.clientHeight;
      dome.style.setProperty('--sp', max > 0 ? (m.scrollTop / max).toFixed(4) : 0);
    }
  }
  const queueFrame = () => { if (!frameQueued) { frameQueued = true; requestAnimationFrame(frame); } };
  document.addEventListener('scroll', () => { if (!reduce) queueFrame(); else if (dome) queueFrame(); }, { capture: true, passive: true });
  window.addEventListener('resize', () => { scrubs.forEach(measureScrub); queueFrame(); placeAllHighlights(); });

  /* ---------- moving highlight; in a table it raises the whole column ---------- */
  function placeHighlight(container, item, instant) {
    const bar = container.querySelector(':scope > .hl-bar, .hl-bar');
    if (!bar || !item) return;
    const c = container.getBoundingClientRect();
    const r = item.getBoundingClientRect();
    if (instant) bar.style.transition = 'none';
    if (container.dataset.hl === 'col') {
      bar.style.top = '0px'; bar.style.left = '0px'; bar.style.height = container.clientHeight + 'px';
      bar.style.width = r.width + 'px'; bar.style.transform = `translateX(${r.left - c.left - container.clientLeft}px)`;
      const idx = item.cellIndex;
      container.querySelectorAll('.lift').forEach(x => x.classList.remove('lift'));
      if (idx !== undefined) container.querySelectorAll('tr').forEach(tr => { const cell = tr.children[idx]; if (cell) cell.classList.add('lift'); });
    } else {
      bar.style.left = '0px'; bar.style.width = container.clientWidth + 'px';
      bar.style.height = r.height + 'px'; bar.style.transform = `translateY(${r.top - c.top - container.clientTop}px)`;
    }
    if (instant) { bar.getBoundingClientRect(); bar.style.transition = ''; }
    container.classList.add('ready');
  }
  function defaultItem(container) {
    return container.querySelector('[data-hl-default]') || null;
  }
  function placeAllHighlights() {
    document.querySelectorAll('[data-hl]').forEach(c => {
      const d = defaultItem(c);
      if (d) placeHighlight(c, d, true); else { c.classList.remove('ready'); c.querySelectorAll('.lift').forEach(x => x.classList.remove('lift')); }
    });
  }
  function setupHighlight(container) {
    if (!container.querySelector('.hl-bar')) {
      const bar = el('div', 'hl-bar');
      container.prepend(bar);
    }
    const d = defaultItem(container);
    if (d) requestAnimationFrame(() => placeHighlight(container, d, true));
    // fonts and late layout change column widths: re-place the resting highlight when the box resizes
    if (window.ResizeObserver) new ResizeObserver(() => {
      if (container.matches(':hover')) return;
      const d3 = defaultItem(container);
      if (d3) placeHighlight(container, d3, true);
    }).observe(container);
    container.addEventListener('pointerover', e => {
      const item = e.target.closest('[data-hl-item]');
      if (item && container.contains(item)) placeHighlight(container, item, false);
    });
    container.addEventListener('pointerleave', () => {
      const d2 = defaultItem(container);
      if (d2) placeHighlight(container, d2, false);
      else { container.classList.remove('ready'); container.querySelectorAll('.lift').forEach(x => x.classList.remove('lift')); }
    });
  }

  /* ---------- stepper (pipeline stages) ---------- */
  function setupTabs(container) {
    const select = i => {
      container.querySelectorAll('[data-tab]').forEach(b => b.setAttribute('aria-selected', String(+b.dataset.tab === i)));
      container.querySelectorAll('[data-panel]').forEach(p => p.classList.toggle('on', +p.dataset.panel === i));
      const nav = container.querySelector('[data-hl]');
      const btn = container.querySelector(`[data-tab="${i}"]`);
      if (nav && btn) { nav.querySelectorAll('[data-hl-default]').forEach(x => x.removeAttribute('data-hl-default')); btn.setAttribute('data-hl-default', ''); placeHighlight(nav, btn, false); }
    };
    container.addEventListener('click', e => {
      const b = e.target.closest('[data-tab]');
      if (b) select(+b.dataset.tab);
    });
    container.addEventListener('keydown', e => {
      const b = e.target.closest('[data-tab]');
      if (!b || !['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight'].includes(e.key)) return;
      const tabs = [...container.querySelectorAll('[data-tab]')];
      const i = tabs.indexOf(b) + (e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : -1);
      const next = tabs[(i + tabs.length) % tabs.length];
      next.focus(); select(+next.dataset.tab); e.preventDefault();
    });
  }

  /* ---------- shuffle deck (reference 02, 2.9) ---------- */
  function setupDeck(deck) {
    deck.dataset.deckInit = '1';
    const cards = [...deck.querySelectorAll('.deck-card')];
    const pos = deck.querySelector('.deck-pos');
    let order = cards.map((_, i) => i), busy = false;
    const paint = () => {
      order.forEach((ci, j) => { cards[ci].dataset.pos = j; cards[ci].setAttribute('aria-hidden', j === 0 ? 'false' : 'true'); });
      if (pos) pos.textContent = `${order[0] + 1} of ${cards.length}`;
    };
    const next = () => {
      if (busy) return;
      const top = cards[order[0]];
      if (reduce) { order.push(order.shift()); paint(); return; }
      busy = true;
      top.classList.add('leave');
      setTimeout(() => { order.push(order.shift()); top.classList.remove('leave'); paint(); busy = false; }, 330);
    };
    const prev = () => { if (busy) return; order.unshift(order.pop()); paint(); };
    deck.addEventListener('click', e => {
      const b = e.target.closest('[data-dir]');
      if (b) { (+b.dataset.dir > 0 ? next : prev)(); return; }
      if (e.target.closest('.deck-card[data-pos="0"]')) next();
    });
    deck.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') { next(); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { prev(); e.preventDefault(); }
    });
    paint();
  }

  /* ---------- tile map × year (Overview) ---------- */
  function setupGeo(box) {
    box.dataset.geoInit = '1';
    let data;
    try { data = JSON.parse(box.dataset.geo); } catch (err) { return; }
    const years = data.years, allIdx = years.length;
    const tiles = [...box.querySelectorAll('.tile')];
    const detail = box.querySelector('.geo-detail');
    const range = box.querySelector('.geo-range');
    const out = box.querySelector('.geo-year');
    const play = box.querySelector('.geo-play');
    let idx = allIdx, selected = null, preview = null, timer = 0;

    const totals = obj => Object.values(obj).reduce((a, v) => [a[0] + v[0], a[1] + v[1]], [0, 0]);
    const at = (obj, i) => (i === allIdx ? totals(obj) : (obj[String(years[i])] || [0, 0]));
    const label = i => (i === allIdx ? 'All years' : String(years[i]));

    function paintTiles() {
      const n = at(data.nat, idx), nat = n[1] / Math.max(1, n[0]);
      tiles.forEach(t => {
        const s = data.states[t.dataset.st];
        if (!s) return;
        const [rv, ps] = at(s.y, idx);
        const share = rv ? ps / rv : 0, delta = share - nat;
        const thin = rv < data.min;
        t.classList.toggle('thin', thin);
        t.classList.toggle('pos', delta >= 0);
        t.classList.toggle('neg', delta < 0);
        t.style.setProperty('--k', thin ? 0 : Math.min(1, Math.abs(delta) / data.range).toFixed(2));
        t.querySelector('.tile-v').textContent = rv ? fmtPct(share, 0) : 'none';
        t.setAttribute('aria-label', `${s.name}, ${label(idx)}: ` + (rv ? `${fmtPct(share)} positive, ${fmtInt(rv)} reviews` : 'no reviews'));
      });
    }
    function paintDetail() {
      const code = preview || selected;
      detail.replaceChildren();
      const n = at(data.nat, idx), nat = n[1] / Math.max(1, n[0]);
      if (!code) {
        detail.append(el('div', 'gd-k', label(idx)), el('div', 'gd-name', 'All states'));
        const st = el('div', 'gd-stats');
        const a = el('div'); a.append(el('b', '', fmtPct(nat)), el('span', '', 'positive'));
        const b = el('div'); b.append(el('b', '', fmtInt(n[0])), el('span', '', 'reviews'));
        st.append(a, b);
        detail.append(st, el('p', 'small', 'Select a state for its numbers and its largest cities.'));
      } else {
        const s = data.states[code];
        const [rv, ps] = at(s.y, idx);
        const share = rv ? ps / rv : 0, diff = (share - nat) * 100;
        detail.append(el('div', 'gd-k', `${label(idx)} · ${code}`), el('div', 'gd-name', s.name));
        const st = el('div', 'gd-stats');
        const a = el('div'); a.append(el('b', '', rv ? fmtPct(share) : 'n/a'), el('span', '', 'positive'));
        const b = el('div'); b.append(el('b', '', fmtInt(rv)), el('span', '', 'reviews'));
        st.append(a, b);
        const note = rv < data.min ? `Fewer than ${data.min} reviews in ${label(idx).toLowerCase()}: too few to compare.`
          : `${Math.abs(diff).toFixed(1)} points ${diff >= 0 ? 'above' : 'below'} all states in ${label(idx).toLowerCase()} (${fmtPct(nat)}).`;
        detail.append(st, el('p', 'small', note));
        if (s.cities && s.cities.length) {
          detail.append(el('div', 'gd-k', 'Largest cities, all years'));
          const ul = el('ul', 'gd-cities');
          s.cities.forEach(c => {
            const li = el('li');
            const dot = el('span', 'dotk'); dot.style.setProperty('--c', c[2] >= nat ? 'var(--pos)' : 'var(--neg)');
            const share = el('b', '', fmtPct(c[2])); share.prepend(dot); dot.style.marginRight = '8px';
            li.append(el('span', '', c[0]), el('span', '', fmtInt(c[1])), share);
            ul.append(li);
          });
          detail.append(ul);
        }
      }
      if (!reduce) { detail.classList.remove('swap'); void detail.offsetWidth; detail.classList.add('swap'); }
    }
    function setIdx(i) {
      idx = i; range.value = String(i);
      out.textContent = label(i); range.setAttribute('aria-valuetext', label(i));
      paintTiles(); paintDetail();
    }
    function stop() { clearInterval(timer); timer = 0; play.classList.remove('playing'); play.setAttribute('aria-label', 'Play through the years'); }
    range.addEventListener('input', () => { stop(); setIdx(+range.value); });
    play.addEventListener('click', () => {
      if (timer) { stop(); return; }
      play.classList.add('playing'); play.setAttribute('aria-label', 'Pause');
      if (idx >= allIdx - 1) setIdx(0);
      timer = setInterval(() => {
        if (!box.isConnected) { stop(); return; }
        if (idx >= allIdx - 1) { stop(); setIdx(allIdx); return; }
        setIdx(idx + 1);
      }, 700);
    });
    tiles.forEach(t => {
      t.addEventListener('click', () => {
        selected = selected === t.dataset.st ? null : t.dataset.st;
        tiles.forEach(x => x.classList.toggle('sel', x.dataset.st === selected));
        preview = null; paintDetail();
      });
      t.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') { preview = t.dataset.st; paintDetail(); } });
      t.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') { preview = null; paintDetail(); } });
    });
    setIdx(allIdx);
  }

  /* ---------- pointer light + lit surfaces ---------- */
  const light = el('div', 'ys-cursor');
  document.body.appendChild(light);
  let mx = -1e4, my = -1e4, lx = mx, ly = my, raf = 0, target = null;
  function lightFrame() {
    raf = 0;
    lx += (mx - lx) * 0.16; ly += (my - ly) * 0.16;
    light.style.transform = `translate3d(${lx.toFixed(1)}px,${ly.toFixed(1)}px,0)`;
    const group = target && target.closest ? target.closest('.lit-group') : null;
    if (group) {
      group.querySelectorAll('.lit').forEach(n => {
        const r = n.getBoundingClientRect();
        n.style.setProperty('--lx', (mx - r.left).toFixed(0) + 'px');
        n.style.setProperty('--ly', (my - r.top).toFixed(0) + 'px');
      });
    }
    if (Math.abs(mx - lx) > 0.5 || Math.abs(my - ly) > 0.5) raf = requestAnimationFrame(lightFrame);
  }
  if (!reduce) {
    window.addEventListener('pointermove', e => {
      if (e.pointerType !== 'mouse') return;
      if (mx < -9000) { lx = e.clientX; ly = e.clientY; }
      mx = e.clientX; my = e.clientY; target = e.target;
      light.classList.add('on');
      if (!raf) raf = requestAnimationFrame(lightFrame);
    }, { passive: true });
    document.addEventListener('pointerleave', () => light.classList.remove('on'));
  }

  /* ---------- progress dome + page curtain ---------- */
  dome = el('div', 'ys-dome'); dome.setAttribute('aria-hidden', 'true');
  dome.append(el('i'), el('b'));
  document.body.appendChild(dome);

  const curtain = el('div', 'ys-curtain'); curtain.setAttribute('aria-hidden', 'true');
  const curtainLabel = el('b');
  curtain.append(curtainLabel);
  document.body.appendChild(curtain);
  let lastSlug = null, coverAt = 0, covering = false, safety = 0;
  function lift() {
    if (!covering) return;
    covering = false; clearTimeout(safety);
    const wait = Math.max(0, 360 - (performance.now() - coverAt));
    setTimeout(() => {
      curtain.className = 'ys-curtain lift';
      setTimeout(() => { if (!covering) curtain.className = 'ys-curtain'; }, 620);
    }, wait);
  }
  document.addEventListener('click', e => {
    if (reduce) return;
    const a = e.target.closest('.st-key-nav a, [class*="st-key-cta-"] a');
    if (!a || a.closest('[class*="-on"]') || e.metaKey || e.ctrlKey || e.shiftKey) return;
    curtainLabel.textContent = (a.innerText || '').trim();
    covering = true; coverAt = performance.now();
    curtain.className = 'ys-curtain cover';
    clearTimeout(safety); safety = setTimeout(lift, 1800);
  }, true);
  function watchPage() {
    const pg = document.querySelector('[class*="st-key-page-"]');
    const m = pg && pg.className.match(/st-key-page-([a-z-]+)/);
    const slug = m ? m[1] : null;
    if (slug && slug !== lastSlug) {
      if (lastSlug !== null && covering) lift();
      lastSlug = slug;
    }
  }

  /* ---------- inline SVG ----------
     Streamlit sanitizes st.html with DOMPurify: svg elements are removed, and so is
     any element whose text contains a less-than sign followed by a letter. SVG
     therefore arrives base64-encoded in data-svg and is decoded here (UTF-8). */
  const decode = b64 => new TextDecoder().decode(Uint8Array.from(atob(b64), c => c.charCodeAt(0)));
  function hydrateSvg() {
    document.querySelectorAll('[data-svg]:not([data-done])').forEach(s => {
      s.dataset.done = '1';
      try { s.innerHTML = decode(s.dataset.svg); } catch (err) { return; }
      const steps = s.closest('[data-steps][data-live]');
      if (steps) { const k = steps._active; steps._active = -1; activate(steps, k); }
      const scrub = s.closest('[data-scrub]');
      if (scrub) requestAnimationFrame(() => measureScrub(scrub));
    });
  }

  /* ---------- result pop-up (Try It) ----------
     Python renders a hidden .pop-src only after a successful, fresh analysis. It is copied
     into a fixed layer outside Streamlit's tree (so reruns cannot remove it mid-animation),
     shown for exactly POP_VISIBLE_MS, then animated out. One timer only: a new analysis or a
     new result removes the previous pop-up immediately, so results never overlap. */
  const POP_VISIBLE_MS = 2000;
  let popLayer = null, popBackdrop = null, popEl = null, popTimer = 0;
  function popLayerEl() {
    if (!popLayer || !popLayer.isConnected) {
      // The backdrop is a sibling behind the pop-up, never its parent, so its blur cannot touch it.
      popBackdrop = document.createElement('div');
      popBackdrop.className = 'ys-pop-backdrop';
      popBackdrop.setAttribute('aria-hidden', 'true');
      popBackdrop.addEventListener('click', () => dismissPop(false));
      popLayer = document.createElement('div');
      popLayer.className = 'ys-pop-layer';
      popLayer.setAttribute('role', 'status');
      popLayer.setAttribute('aria-live', 'polite');
      popLayer.addEventListener('click', e => { if (e.target.closest('.pop')) dismissPop(false); });
      document.body.appendChild(popBackdrop);
      document.body.appendChild(popLayer);
    }
    return popLayer;
  }
  function dismissPop(instant, keepBackdrop) {
    clearTimeout(popTimer);
    popTimer = 0;
    if (popBackdrop && !keepBackdrop) popBackdrop.classList.remove('on');
    const el = popEl;
    popEl = null;
    if (!el) return;
    if (instant) { el.remove(); return; }
    el.classList.add('out');
    el.addEventListener('animationend', () => el.remove(), { once: true });
    setTimeout(() => el.remove(), 700);   // in case animationend never fires
  }
  function showPop() {
    const fresh = [...document.querySelectorAll('[data-pop]:not([data-shown])')];
    if (!fresh.length) return;
    fresh.forEach(s => { s.dataset.shown = '1'; });
    const source = fresh[fresh.length - 1].querySelector('.pop');
    if (!source) return;
    dismissPop(true, true);   // replace any previous pop-up at once; keep the blur continuous
    const el = source.cloneNode(true);
    popLayerEl().appendChild(el);
    popBackdrop.classList.add('on');
    el.querySelectorAll('[data-count]').forEach(c => { c.classList.add('in'); countUp(c); });
    popEl = el;
    popTimer = setTimeout(() => dismissPop(false), POP_VISIBLE_MS);
  }
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && popEl) dismissPop(false); });

  /* ---------- a fresh analysis: bring its loading card into view ---------- */
  function followRun() {
    const sk = document.querySelector('.skel:not([data-seen]), [data-fresh]:not([data-seen])');
    if (!sk) return;
    if (sk.classList.contains('skel')) dismissPop(true);   // a new analysis started: clear the old verdict
    document.querySelectorAll('.skel, [data-fresh]').forEach(s => { s.dataset.seen = '1'; });
    const r = sk.getBoundingClientRect();
    if (r.top > window.innerHeight - 160) sk.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'center' });
  }

  /* ---------- scanning ---------- */
  function scan() {
    hydrateSvg();
    watchPage();
    followRun();
    showPop();
    document.querySelectorAll('.rv:not(.in), .reveal:not(.in), .reveal-bars:not(.in), [data-count]:not(.in)').forEach(n => {
      if (n.dataset.io) return;
      n.dataset.io = '1';
      io.observe(n);
    });
    document.querySelectorAll('[data-steps]:not([data-live])').forEach(setupSteps);
    document.querySelectorAll('[data-hl]:not([data-hl-init])').forEach(c => { c.dataset.hlInit = '1'; setupHighlight(c); });
    document.querySelectorAll('[data-tabs]:not([data-tabs-init])').forEach(c => { c.dataset.tabsInit = '1'; setupTabs(c); });
    document.querySelectorAll('[data-deck]:not([data-deck-init])').forEach(setupDeck);
    document.querySelectorAll('[data-geo]:not([data-geo-init])').forEach(setupGeo);
    if (!reduce) {
      document.querySelectorAll('[data-scrollx]').forEach(n => scrollers.add(n));
      document.querySelectorAll('[data-scrub]').forEach(n => { if (!scrubs.has(n)) { scrubs.add(n); measureScrub(n); } });
      document.querySelectorAll('[data-depth-scene]').forEach(n => scenes.add(n));
      document.querySelectorAll('[data-bright]').forEach(n => brights.add(n));
      papers = [...document.querySelectorAll('[data-paper]')];
    }
    queueFrame();
  }
  let scanQueued = false;
  const mo = new MutationObserver(() => {
    if (scanQueued) return;
    scanQueued = true;
    requestAnimationFrame(() => { scanQueued = false; scan(); });
  });
  mo.observe(document.body, { childList: true, subtree: true });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { scrubs.forEach(measureScrub); placeAllHighlights(); queueFrame(); });

  window.__ysMotion = { scan };
  scan();
})();
