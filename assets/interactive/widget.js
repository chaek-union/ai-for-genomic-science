/*
 * Shared runtime helper for inline interactive textbook widgets on chaek.org.
 * Zero external CDN dependencies. Mirrors assets/animations/player.js for EN/KO
 * auto-detection and seamless iframe auto-resizing, plus deterministic ?still=1
 * mode for headless Chromium 2x fallback PNG captures.
 */
(() => {
  'use strict'

  const NARROW_DEFAULT = 560

  const COLORS = Object.freeze({
    bg: '#ffffff',
    panel: '#f4f7f7',
    surface: '#e9eeee',
    border: '#d8e2e2',
    borderStrong: '#bacaca',
    ink: '#26383a',
    muted: '#5a6f72',
    primary: '#2d6a6a',
    teal: '#2d6a6a',
    coral: '#d66a54',
    amber: '#d69614',
    mark: '#ffcd48',
    blue: '#5c7eb2',
    green: '#3a8e80',
    purple: '#9670a8',
  })

  const BASES = Object.freeze({
    A: '#3a8e80',
    C: '#5c7eb2',
    G: '#d69614',
    T: '#d66a54',
  })

  function queryParams() {
    return new URLSearchParams(window.location.search)
  }

  /** Detect EN vs KO from ?lang=, then parent .book-content h1 Hangul presence, defaulting to 'en'. */
  function detectLang(explicitLang) {
    if (explicitLang === 'ko' || explicitLang === 'en') return explicitLang
    const asked = queryParams().get('lang')
    if (asked === 'ko' || asked === 'en') return asked
    try {
      const title = window.parent !== window && window.parent.document.querySelector('.book-content h1')
      if (title && title.textContent) {
        return /[가-힣]/.test(title.textContent) ? 'ko' : 'en'
      }
    } catch {
      /* Cross-origin parent iframe */
    }
    return 'en'
  }

  function isStill() {
    const stillParam = queryParams().get('still')
    if (stillParam === '1' || stillParam === 'true') return true
    if (stillParam === '0' || stillParam === 'false') return false
    try {
      return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches
    } catch {
      return false
    }
  }

  function isStandalone() {
    try {
      return window.parent === window
    } catch {
      return false
    }
  }

  /** Deterministic Mulberry32 PRNG (identical to assets/animations/player.js). */
  function seeded(seed) {
    let a = seed | 0
    return () => {
      a = (a + 0x6d2b79f5) | 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
  }

  function clamp(v, lo = 0, hi = 1) {
    return Math.max(lo, Math.min(hi, v))
  }

  function fmt(v, digits = 2) {
    const n = Number(v)
    if (!Number.isFinite(n)) return '—'
    const fixed = Math.abs(n).toFixed(digits)
    if (Number(fixed) === 0) return fixed
    return n < 0 ? `\u2212${fixed}` : fixed
  }

  function hiDpiCanvas(canvas, cssWidth, cssHeight) {
    const parentW = canvas.parentElement ? canvas.parentElement.clientWidth : 0
    const width = Math.max(200, Math.floor(cssWidth || parentW || canvas.clientWidth || 680))
    const height = Math.max(80, Math.round(cssHeight || 260))
    const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1))
    canvas.style.width = '100%'
    canvas.style.height = `${height}px`
    const targetW = Math.round(width * dpr)
    const targetH = Math.round(height * dpr)
    if (canvas.width !== targetW) canvas.width = targetW
    if (canvas.height !== targetH) canvas.height = targetH
    const ctx = canvas.getContext('2d')
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    return { ctx, width, height, dpr }
  }

  let activeLang = detectLang()
  let activeFit = () => {}
  let activeSetLang = (next) => {
    if (next === 'ko' || next === 'en') activeLang = next
  }

  /** Bilingual text helper: L(korean, english) — matches assets/animations/player.js parameter order. */
  function L(ko, en) {
    return activeLang === 'en' ? en : ko
  }

  /** Sync declarative [data-ko][data-en] attributes inside container (default: document). */
  function syncText(container = document) {
    if (!container || !container.querySelectorAll) return
    const key = activeLang === 'ko' ? 'ko' : 'en'
    container.querySelectorAll('[data-ko][data-en]').forEach((el) => {
      const val = el.dataset[key]
      if (val !== undefined && el.textContent !== val) {
        el.textContent = val
      }
    })
    container.querySelectorAll('[data-ko-html][data-en-html]').forEach((el) => {
      const val = el.dataset[`${key}Html`]
      if (val !== undefined && el.innerHTML !== val) {
        el.innerHTML = val
      }
    })
    container.querySelectorAll('[data-ko-aria][data-en-aria]').forEach((el) => {
      const val = el.dataset[`${key}Aria`]
      if (val !== undefined) {
        el.setAttribute('aria-label', val)
      }
    })
    container.querySelectorAll('[data-ko-title][data-en-title]').forEach((el) => {
      const val = el.dataset[`${key}Title`]
      if (val !== undefined) {
        el.setAttribute('title', val)
      }
    })
  }

  function mountLangToggle(rootEl, getLang, onSelect) {
    const existing = document.querySelector('.cw-lang-toggle')
    if (existing) existing.remove()

    const wrap = document.createElement('div')
    wrap.className = 'cw-lang-toggle'
    wrap.setAttribute('role', 'group')
    wrap.setAttribute('aria-label', 'Language')

    const makeBtn = (code, label) => {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = 'cw-lang-btn'
      btn.dataset.lang = code
      btn.textContent = label
      btn.addEventListener('click', () => onSelect(code))
      return btn
    }

    const enBtn = makeBtn('en', 'EN')
    const koBtn = makeBtn('ko', 'KO')
    wrap.append(enBtn, koBtn)

    const updateButtons = () => {
      const cur = getLang()
      enBtn.classList.toggle('is-active', cur === 'en')
      enBtn.setAttribute('aria-pressed', String(cur === 'en'))
      koBtn.classList.toggle('is-active', cur === 'ko')
      koBtn.setAttribute('aria-pressed', String(cur === 'ko'))
    }

    const headerRight = rootEl.querySelector('.cw-header-right')
    const header = rootEl.querySelector('.cw-header')
    if (headerRight) {
      headerRight.append(wrap)
    } else if (header) {
      header.append(wrap)
    } else {
      wrap.classList.add('cw-lang-floating')
      rootEl.prepend(wrap)
    }

    updateButtons()
    return updateButtons
  }

  function init(options = {}) {
    const {
      lang: explicitLang,
      onLang,
      render,
      root: rootSelector,
      narrowWidth = NARROW_DEFAULT,
    } = options

    activeLang = detectLang(explicitLang)
    const still = isStill()
    const standalone = isStandalone()

    const ctx = {
      lang: activeLang,
      still,
      standalone,
      narrow: false,
      width: 0,
      COLORS,
      BASES,
      L: (ko, en) => (ctx.lang === 'en' ? en : ko),
      syncText: (c) => syncText(c || document),
      fit: () => activeFit(),
      setLang: (next) => activeSetLang(next),
    }

    const start = () => {
      const html = document.documentElement
      html.lang = activeLang
      html.classList.toggle('cw-still', still)
      html.classList.toggle('cw-standalone', standalone)

      const rootEl =
        (typeof rootSelector === 'string' ? document.querySelector(rootSelector) : rootSelector) ||
        document.querySelector('.cw-card') ||
        document.body.firstElementChild ||
        document.body

      let updateToggle = null
      let lastWidth = 0
      let fitScheduled = false

      const measureWidth = () => {
        const w = rootEl.clientWidth || document.documentElement.clientWidth || window.innerWidth || 736
        ctx.width = Math.round(w)
        ctx.narrow = ctx.width < narrowWidth
        html.classList.toggle('cw-narrow', ctx.narrow)
        return ctx.width
      }

      const fitNow = () => {
        fitScheduled = false
        const rect = rootEl.getBoundingClientRect()
        const bodyStyle = window.getComputedStyle(document.body)
        const vPad = (parseFloat(bodyStyle.paddingTop) || 0) + (parseFloat(bodyStyle.paddingBottom) || 0)
        const height = Math.ceil(rect.height + vPad)
        if (height <= 0) return
        try {
          const host = window.frameElement
          if (host) {
            const target = `${height}px`
            if (host.style.height !== target) host.style.height = target
          }
        } catch {
          try {
            window.parent.postMessage({ type: 'chaek-widget-resize', height }, '*')
          } catch {
            /* ignore */
          }
        }
      }

      const fit = () => {
        if (fitScheduled) return
        fitScheduled = true
        requestAnimationFrame(fitNow)
      }

      activeFit = fit

      const applyLang = (next, isInitial = false) => {
        if (next !== 'ko' && next !== 'en') return
        if (!isInitial && next === ctx.lang) return
        activeLang = next
        ctx.lang = next
        html.lang = next
        if (updateToggle) updateToggle()
        syncText(document)
        if (typeof onLang === 'function') onLang(next, ctx)
        if (typeof render === 'function') render(ctx)
        fit()
      }

      activeSetLang = (next) => applyLang(next, false)

      if (standalone && !still) {
        updateToggle = mountLangToggle(rootEl, () => ctx.lang, (code) => applyLang(code, false))
      }

      lastWidth = measureWidth()
      applyLang(activeLang, true)
      fitNow()

      if (typeof ResizeObserver !== 'undefined') {
        const ro = new ResizeObserver(() => {
          const nextW = measureWidth()
          if (Math.abs(nextW - lastWidth) >= 2) {
            lastWidth = nextW
            if (typeof render === 'function') render(ctx)
          }
          fit()
        })
        ro.observe(rootEl)
      }

      window.addEventListener('resize', () => {
        const nextW = measureWidth()
        if (Math.abs(nextW - lastWidth) >= 2) {
          lastWidth = nextW
          if (typeof render === 'function') render(ctx)
        }
        fit()
      })

      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(() => {
          if (typeof render === 'function') render(ctx)
          fit()
        })
      }

      window.__chaekWidgetReady = true
    }

    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', start, { once: true })
    } else {
      start()
    }

    return ctx
  }

  window.ChaekWidget = {
    COLORS,
    BASES,
    NARROW_WIDTH: NARROW_DEFAULT,
    detectLang,
    isStill,
    isStandalone,
    getLang: () => activeLang,
    setLang: (next) => activeSetLang(next),
    L,
    syncText,
    fit: () => activeFit(),
    resize: () => activeFit(),
    hiDpiCanvas,
    seeded,
    clamp,
    fmt,
    init,
  }
})()
