/*
 * C++ 장면의 기운 면에 글자와 선을 얹는다. solid.js 뒤에 읽는다.
 * C++의 face(i, 가운데, 가로, 세로)가 at[i..i+5]에 적은 자리를 쓴다. draw 안에서는 가운데가 (0, 0)이고
 * 가로 벡터의 길이가 w, 세로 벡터의 길이가 h다. 예: onFace(pen, at, 40, 10, 10, () => pen.fillText('A', 0, 0))
 */
window.onFace = (pen, at, i, w, h, draw) => {
  pen.save()
  pen.transform(at[i + 2] / w, at[i + 3] / w, at[i + 4] / h, at[i + 5] / h, at[i], at[i + 1])
  pen.textAlign = 'center'
  pen.textBaseline = 'middle'
  draw()
  pen.restore()
}
