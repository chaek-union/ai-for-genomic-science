# Inline Interactive Widgets (`assets/interactive/`)

This directory holds self-contained, bilingual (EN/KO), light-themed interactive widgets embedded inline inside chapter prose on `chaek.org`. Every widget renders cleanly at both desktop (`736px`) and mobile (`350px`) widths, auto-resizes its `<iframe>`, requires zero external CDNs, and provides a paired `2x` static fallback `.png` for Pandoc/XeLaTeX PDF builds and no-JS environments.

## Directory Layout

| File | Role |
|---|---|
| `widget.css` | Shared light `chaek.org` textbook palette, responsive layout tokens, controls, base-color classes, and `?still=1` rules |
| `widget.js` | Shared runtime helper (`ChaekWidget`): EN/KO auto-detection, standalone language toggle, `ResizeObserver` iframe auto-sizing, deterministic `?still=1` mode, HiDPI canvas helper, and seeded PRNG |
| `chNN-<slug>.html` | Individual chapter widget (zero-padded 2-digit chapter prefix, kebab-case slug, e.g., `ch10-spliceai-architecture.html`) |
| `chNN-<slug>.png` | Crisp `2x` static fallback PNG captured from `chNN-<slug>.html?still=1&lang=en` at `736px` width for Pandoc PDF embedding |

## Color Tokens

All widgets share the `chaek.org` light textbook palette (defined in `widget.css` and exposed via `ChaekWidget.COLORS` and `ChaekWidget.BASES`):

- Surfaces & ink: `--cw-bg` (`#ffffff`), `--cw-panel` (`#f4f7f7`), `--cw-surface` (`#e9eeee`), `--cw-border` (`#d8e2e2`), `--cw-ink` (`#26383a`), `--cw-muted` (`#5a6f72`)
- Accents: `--cw-primary` (`#2d6a6a`), `--cw-coral` (`#d66a54`), `--cw-amber` (`#d69614`), `--cw-blue` (`#5c7eb2`), `--cw-green` (`#3a8e80`), `--cw-purple` (`#9670a8`), `--cw-mark` (`#ffcd48`)
- DNA bases (matching `assets/animations/`): `A` `#3a8e80`, `C` `#5c7eb2`, `G` `#d69614`, `T` `#d66a54`

## Minimal Widget Template

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interactive Widget Title</title>
<link rel="stylesheet" href="widget.css">
</head>
<body>
<div class="cw-card">
  <div class="cw-header">
    <div class="cw-header-text">
      <h3 class="cw-title" data-ko="한국어 제목" data-en="English Title">English Title</h3>
      <p class="cw-subtitle" data-ko="한 줄 안내 문구" data-en="One-line prompt for exploration"></p>
    </div>
    <div class="cw-header-right">
      <span class="cw-badge" data-ko="모의 데이터" data-en="Simulated data">Simulated data</span>
    </div>
  </div>

  <div class="cw-controls">
    <label class="cw-control">
      <span class="cw-control-head">
        <span class="cw-label" data-ko="매개변수" data-en="Parameter">Parameter</span>
        <span class="cw-value" id="param-val">0.50</span>
      </span>
      <input type="range" id="param" min="0" max="1" step="0.05" value="0.50">
    </label>
  </div>

  <div class="cw-stage">
    <canvas id="plot" role="img"></canvas>
  </div>

  <div class="cw-note" id="insight"></div>
</div>

<script src="widget.js"></script>
<script>
(() => {
  const slider = document.getElementById('param')
  const valEl = document.getElementById('param-val')
  const canvas = document.getElementById('plot')
  const insight = document.getElementById('insight')

  function draw(ctx) {
    const L = ctx.L // Note: L(korean, english) — Korean first, English second
    const v = Number(slider.value)
    valEl.textContent = ChaekWidget.fmt(v, 2)
    const { ctx: pen, width, height } = ChaekWidget.hiDpiCanvas(canvas, 0, ctx.narrow ? 200 : 240)
    pen.clearRect(0, 0, width, height)
    pen.fillStyle = ChaekWidget.COLORS.primary
    pen.fillRect(16, 40, Math.max(8, (width - 32) * v), height - 80)
    insight.textContent = L(`현재 값: ${v.toFixed(2)}`, `Current value: ${v.toFixed(2)}`)
    ctx.fit()
  }

  const cw = ChaekWidget.init({ render: draw })
  slider.addEventListener('input', () => draw(cw))
})()
</script>
</body>
</html>
```

## Runtime API (`ChaekWidget`)

- `ChaekWidget.init({ lang?, onLang?, render?, root?, narrowWidth? })`: initializes EN/KO detection (`?lang=` -> parent `.book-content h1` Hangul check -> `'en'`), sets `?still=1` and `prefers-reduced-motion: reduce` handling, mounts the subtle top-right EN/KO toggle when opened standalone (hidden when embedded or `?still=1`), syncs `[data-ko][data-en]` elements, attaches `ResizeObserver` to update `window.frameElement.style.height`, and invokes `onLang` + `render`.
- `ChaekWidget.L(ko, en)` / `ctx.L(ko, en)`: returns `en` when active language is `'en'`, `ko` when `'ko'` (same argument order as `assets/animations/player.js`).
- `ChaekWidget.hiDpiCanvas(canvas, cssWidth, cssHeight)`: sizes a `<canvas>` at full `devicePixelRatio` with zero horizontal overflow and returns `{ ctx, width, height, dpr }`.
- `ChaekWidget.seeded(seed)`: deterministic Mulberry32 PRNG so simulated widgets produce reproducible `?still=1` fallback PNGs.
- `ChaekWidget.fmt(value, digits)`: formats numbers with Unicode minus (`−`, U+2212).

## Chapter Markdown Embed Block

Embed widgets inline where the concept is taught, with mandatory blank lines above and below the fallback image inside `<iframe>` (required by `chaek-org` Pandoc PDF builds) and an upright prose paragraph outside `<iframe>`. Never assign a `Figure N-M` number to an interactive widget.

```markdown
<iframe src="../assets/interactive/chNN-<slug>.html" title="Concise descriptive title" loading="lazy" style="display:block;width:100%;height:480px;margin:1.5em 0 1em;border:0">

![Concise plain-text description](../assets/interactive/chNN-<slug>.png)

</iframe>

Upright explanatory paragraph guiding the reader on what parameters to vary and what biological principle to observe.
```

## Generating Fallback PNGs

Render every `chNN-<slug>.png` at `736px` viewport width and `deviceScaleFactor: 2` from `chNN-<slug>.html?still=1&lang=en` using headless Chromium / Playwright (never launch GUI browsers). Verify both `736px` and `350px` viewports in `?lang=en` and `?lang=ko` with zero JS console errors and zero horizontal overflow.
