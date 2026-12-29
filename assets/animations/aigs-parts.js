/*
 * 이 책의 애니메이션이 함께 쓰는 그림 부품. 본문 그림과 같은 양식이다.
 * 흰 바탕, 가는 검은 외곽선, 검은 글자를 쓰고 색 하나에 뜻 하나를 둔다.
 *   CELL 유전자, 단백질, 건강한 세포   VAR 변이, 손상   MODEL 모델이 계산한 것   NEU 배경과 도구
 * NOW는 지금 보거나 계산하는 부분에만 쓴다.
 *
 * 장면 HTML은 player.js, aigs-art.js, aigs-parts.js를 차례로 읽고 paint 안에서
 * const k = aigsParts(pen, time, view)를 부른다. aigs-art.js에는 벡터 소재의 경로가 있다.
 */
window.aigsParts = (pen, time, view) => {
  const { clamp, mix, seeded } = motion
  const TAU = Math.PI * 2
  const { C, FONT, rgba, blend, light } = aigsParts
  const shown = (a) => a > 0.004

  /** alpha를 곱한 채로 draw를 부른다 */
  function faded(a, draw) {
    if (!shown(a)) return
    pen.save()
    pen.globalAlpha *= Math.min(1, a)
    draw()
    pen.restore()
  }
  /** (x, y)로 옮기고 s배로 키우고 turn만큼 돌린 자리에서 그린다 */
  function placed(x, y, s, draw, turn = 0) {
    pen.save()
    pen.translate(x, y)
    if (turn) pen.rotate(turn)
    pen.scale(s, s)
    draw()
    pen.restore()
  }
  function fill(color, line = 0.9, stroke = '#000') {
    if (color) {
      pen.fillStyle = color
      pen.fill()
    }
    if (line) {
      pen.strokeStyle = stroke
      pen.lineWidth = line
      pen.stroke()
    }
  }
  function disc(x, y, r, color, line = 0.9, stroke) {
    pen.beginPath()
    pen.arc(x, y, r, 0, TAU)
    fill(color, line, stroke)
  }
  function oval(x, y, rx, ry, color, line = 0.9, turn = 0) {
    pen.beginPath()
    pen.ellipse(x, y, rx, ry, turn, 0, TAU)
    fill(color, line)
  }
  function box(x, y, w, h, r, color, line = 0.9, stroke) {
    pen.beginPath()
    pen.roundRect(x, y, w, h, r)
    fill(color, line, stroke)
  }
  function path(points, color, width) {
    pen.strokeStyle = color
    pen.lineWidth = width
    pen.beginPath()
    points.forEach((p, i) => pen[i ? 'lineTo' : 'moveTo'](p[0], p[1]))
    pen.stroke()
  }
  /** 검은 외곽선이 있는 굵은 선 */
  function tube(points, color, width, line = 0.9) {
    pen.save()
    pen.lineJoin = 'round'
    pen.lineCap = 'round'
    path(points, '#000', width + 2 * line)
    path(points, color, width)
    pen.restore()
  }

  function say(text, x, y, a = 1, { size = 12, weight = 400, align = 'left', color = '#000', halo = 0, style = '' } = {}) {
    faded(a, () => {
      pen.font = `${style} ${weight} ${size}px ${FONT}${view.font}`
      pen.textAlign = align
      if (halo) {
        pen.strokeStyle = '#fff'
        pen.lineWidth = halo
        pen.lineJoin = 'round'
        pen.strokeText(text, x, y)
      }
      pen.fillStyle = color
      pen.fillText(text, x, y)
    })
  }

  /** 벡터 소재. 너비 w로 (x, y)에 가운데를 맞춘다. line은 작게 그릴 때 외곽선에 더하는 굵기다 */
  function art(name, x, y, w, { turn = 0, flip = 1, line = 0 } = {}) {
    const a = window.AIGS_ART[name]
    if (!a.ready) a.ready = a.paths.map(([color, d]) => [color, new Path2D(d)])
    const s = w / a.w
    pen.save()
    pen.translate(x, y)
    if (turn) pen.rotate(turn)
    pen.scale(s * flip, s)
    pen.translate(-a.w / 2, -a.h / 2)
    for (const [color, d] of a.ready) {
      const black = color === '#000000'
      pen.fillStyle = pen.strokeStyle = color
      pen.lineWidth = black ? line / s : 0.35 // 색이 맞닿은 틈을 메운다
      pen.fill(d)
      if (pen.lineWidth && (!black || line)) pen.stroke(d)
    }
    pen.restore()
    return (w * a.h) / a.w
  }

  /**
   * 이중나선. y는 축, amp는 반지름, turn은 한 바퀴의 길이다.
   * tone(x)는 그 자리의 색이고, open이 [가운데, 반너비]이면 그 사이가 끊긴다.
   */
  function helix(x0, x1, y, { amp = 9, turn = 52, wide = 3.6, tone = () => C.DNA, open = null, start = 0 } = {}) {
    const step = 1.5
    const wave = (x) => Math.sin(((x - x0) / turn) * TAU + start)
    const slope = (x) => Math.cos(((x - x0) / turn) * TAU + start)
    const cut = (x) => open && open[1] > 0.4 && Math.abs(x - open[0]) < open[1]
    pen.save()
    pen.lineCap = 'butt'
    const strands = (front) => {
      // 같은 색으로 이어지는 토막마다 검은 선을 먼저 긋고 색을 얹는다
      for (const side of [1, -1]) {
        let run = []
        const flush = () => {
          if (run.length > 1) {
            const pts = run.map((x) => [x, y + amp * side * wave(x)])
            path(pts, '#000', wide + 1.6)
            let from = 0
            for (let i = 1; i <= run.length; i++) {
              if (i < run.length && tone(run[i]) === tone(run[from])) continue
              const bit = pts.slice(Math.max(0, from - 1), i)
              if (bit.length > 1) path(bit, front ? tone(run[from]) : light(tone(run[from]), -0.12), wide)
              from = i
            }
          }
          run = []
        }
        for (let x = x0; x <= x1; x += step) {
          if (!cut(x) && side * slope(x) > 0 === front) run.push(x)
          else {
            if (run.length && !cut(x)) run.push(x)
            flush()
          }
        }
        flush()
      }
    }
    strands(false)
    for (let x = x0 + turn / 20; x <= x1; x += turn / 10) {
      const a = (amp - wide * 0.4) * wave(x)
      if (cut(x) || Math.abs(a) < amp * 0.3) continue
      path([[x, y - a], [x, y + a]], '#000', 1.9)
      path([[x, y - a], [x, y + a]], light(tone(x), 0.35), 0.9)
    }
    strands(true)
    pen.restore()
  }

  /** mRNA 한 가닥. (x, y)가 가운데다 */
  function mrna(x, y, turn, a, { long = 9, wide = 1.8, color = C.CELL, line = 0.6 } = {}) {
    if (!shown(a)) return
    const pts = []
    const u = Math.cos(turn)
    const v = Math.sin(turn)
    for (let i = 0; i <= 12; i++) {
      const q = (i / 12 - 0.5) * long
      const z = 0.17 * long * Math.sin((i / 12) * 1.9 * Math.PI)
      pts.push([x + q * u - z * v, y + q * v + z * u])
    }
    faded(a, () => tube(pts, color, wide, line))
  }

  /** 접힌 단백질 한 분자 */
  function protein(x, y, r, color, a = 1, seed = 0) {
    faded(a, () => {
      pen.beginPath()
      for (let i = 0; i <= 24; i++) {
        const t = (i / 24) * TAU
        const q = r * (1 + 0.09 * Math.sin(5 * t + seed) + 0.08 * Math.sin(2 * t + 2 * seed))
        pen[i ? 'lineTo' : 'moveTo'](x + q * Math.cos(t), y + q * Math.sin(t))
      }
      pen.closePath()
      fill(color, 0.8)
      disc(x - r * 0.3, y - r * 0.32, r * 0.26, 'rgba(255,255,255,0.65)', 0)
    })
  }

  /** 사람의 상반신. (x, y)는 어깨 아래 가운데, h는 높이다 */
  function person(x, y, h, color) {
    const s = h / 30
    placed(x, y, s, () => {
      pen.beginPath()
      pen.moveTo(-11, 0)
      pen.bezierCurveTo(-11, -9, -7, -12.6, 0, -12.6)
      pen.bezierCurveTo(7, -12.6, 11, -9, 11, 0)
      pen.closePath()
      fill(color, 0.9 / s)
      disc(0, -21, 7.2, color, 0.9 / s)
    })
  }

  /** 모서리를 둥글린 다각형 */
  function rounded(points) {
    const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
    pen.beginPath()
    points.forEach((p, i) => {
      const next = points[(i + 1) % points.length]
      if (i === 0) pen.moveTo(...mid(points[points.length - 1], p))
      pen.quadraticCurveTo(...p, ...mid(p, next))
    })
    pen.closePath()
  }

  /** 끝에 화살촉이 있는 선 */
  function arrow(x0, y0, x1, y1, { width = 1.1, head = 6 } = {}) {
    const t = Math.atan2(y1 - y0, x1 - x0)
    const at = (d, s) => [x1 - d * Math.cos(t) - s * Math.sin(t), y1 - d * Math.sin(t) + s * Math.cos(t)]
    path([[x0, y0], at(head * 0.8, 0)], '#000', width)
    pen.beginPath()
    pen.moveTo(x1, y1)
    pen.lineTo(...at(head, head * 0.4))
    pen.lineTo(...at(head, -head * 0.4))
    pen.closePath()
    fill('#000', 0)
  }

  /** from에서 to로 계속 나아가는 분자. rate(태어난 시각)가 진하기다 */
  function stream({ every, life, rate, route, draw }) {
    for (let i = Math.floor((time - life) / every); i * every <= time; i++) {
      const born = i * every
      const u = (time - born) / life
      if (u <= 0 || u >= 1) continue
      const a = rate(born) * Math.min(1, 8 * u, 8 * (1 - u))
      if (a <= 0.01) continue
      const [p, q, bow = 0] = route(((i % 97) + 97) % 97)
      const e = u * u * (3 - 2 * u)
      draw(mix(p[0], q[0], e) + bow * Math.sin(Math.PI * e), mix(p[1], q[1], e), a, i)
    }
  }

  return { pen, C, TAU, clamp, mix, seeded, rgba, blend, light, faded, placed, fill, disc, oval, box, path, tube, say, art, helix, mrna, protein, person, rounded, arrow, stream }
}

/* 색과 색 계산. 색은 모두 #rrggbb로 다룬다 */
{
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16))
  const hex = (c) => `#${c.map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, '0')).join('')}`
  const blend = (a, b, t) => hex(rgb(a).map((v, i) => v + (rgb(b)[i] - v) * t))
  Object.assign(aigsParts, {
    C: {
      VAR: '#E64B35', MODEL: '#3C5488', ENH: '#E69F00', CELL: '#00A087', NEU: '#CFCFCF', NOW: '#FFD84D', DNA: '#DDE1E7',
      pale: { VAR: '#FADED9', MODEL: '#DCE6F5', ENH: '#FBF0D9', CELL: '#D8F0EA', NEU: '#EFEFEF' },
      mid: { VAR: '#F19C8F', MODEL: '#94A1BE', ENH: '#F2CA73', CELL: '#73CABD' },
    },
    FONT: 'Helvetica, Arial, ',
    rgba: (h, a) => `rgba(${rgb(h).join(',')},${a})`,
    blend,
    /** t가 양수이면 흰색 쪽으로, 음수이면 검은색 쪽으로 섞는다 */
    light: (h, t) => blend(h, t > 0 ? '#ffffff' : '#000000', Math.abs(t)),
  })
}
