/*
 * C++로 그린 입체 그림을 conceptAnimation에 잇는다. player.js와 aigs-parts.js 뒤에 읽는다.
 *
 * 장면마다 WebAssembly 파일 하나가 이 브라우저 안에서 그 시각의 입체 그림을 계산한다. 이 파일은 그 그림을 화면에 놓고,
 * 장면의 words(pen, time, view, k, at, P)가 글자와 선을 얹는다. at은 C++가 넘기는 표(글자 자리와 셈 결과)다.
 * 느린 기기에서는 움직이는 동안 해상도를 낮추고, 멈추면 다시 또렷하게 그린다.
 * C++ 원본과 엔진은 원고 저장소의 solid-cpp/와 각 장의 <장면>-cpp/에 있다.
 */
window.solidAnimation = async ({ wasm, picture, describe, sizes, words, caption, setup, needs, ...rest }) => {
  const { mix } = motion
  try {
    const file = await fetch(wasm)
    const { instance } = await WebAssembly.instantiate(await file.arrayBuffer(), { env: Math })
    const cpp = instance.exports
    cpp.init()
    const at = new Float32Array(cpp.memory.buffer, cpp.info(), 1024)
    const sheet = document.createElement('canvas')
    const sheetPen = sheet.getContext('2d')
    let P
    let quality = 1
    let cost = 0
    let sharpen = 0
    let last = -1
    function solid(pen, time, view, full) {
      const most = Math.min(pen.canvas.width / P.W, view.narrow ? 2.3 : 2.2)
      const scale = Math.max(Math.min(1, most), most * (full ? 1 : quality))
      const [w, h] = [Math.round(P.W * scale), Math.round(P.H * scale)]
      const from = performance.now()
      cpp.frame(time, w, h, scale, view.narrow ? 1 : 0)
      if (sheet.width !== w || sheet.height !== h) Object.assign(sheet, { width: w, height: h })
      sheetPen.putImageData(new ImageData(new Uint8ClampedArray(cpp.memory.buffer, cpp.pixels(), 4 * w * h), w, h), 0, 0)
      if (!full) {
        cost = mix(cost, performance.now() - from, 0.2)
        if (cost > 22 && quality > 0.45) [quality, cost] = [quality * 0.85, 13]
      }
      pen.globalAlpha = 1
      pen.imageSmoothingQuality = 'high'
      pen.drawImage(sheet, 0, 0, P.W, P.H)
      pen.save()
      words(pen, time, view, aigsParts(pen, time, view), at, P)
      pen.restore()
    }
    conceptAnimation({
      ...rest,
      size: ({ narrow }) => sizes[narrow ? 1 : 0],
      setup(view) {
        const [W, H] = sizes[view.narrow ? 1 : 0]
        P = { W, H, narrow: view.narrow, ...(setup ? setup(view) : {}) }
        if (needs) for (const [i, v] of Object.entries(needs())) at[i] = v // 장면이 C++에 넘기는 값
      },
      paint(pen, time, view) {
        solid(pen, time, view, Math.abs(time - last) > 0.2 || time === last)
        last = time
        clearTimeout(sharpen)
        if (quality < 1) sharpen = setTimeout(() => solid(pen, time, view, true), 250)
      },
      caption: (time, view) => caption(time, view, at),
    })
  } catch (error) {
    // WebAssembly를 쓸 수 없는 화면에서는 완성 그림을 보여 준다
    console.warn(error)
    document.body.style.margin = 0
    document.body.innerHTML = `<img src="${picture}" alt="${describe}" style="display:block;width:100%">`
  }
}
