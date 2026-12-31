# 개념 애니메이션

본문의 개념을 움직이는 그림으로 설명한다. 그림은 브라우저가 코드로 그리므로 영상 파일이 없다.

| 파일 | 하는 일 |
|---|---|
| `player.js` | 재생, 시간 막대, 언어, 높이 맞춤을 맡는 공용 코드 |
| `aigs-parts.js` | 장면이 함께 쓰는 그림 부품(색, 글자, DNA, mRNA, 단백질, 사람). 본문 그림과 같은 양식이다 |
| `aigs-art.js` | 벡터 소재(세포, 면역세포, Cas9, RNA 중합효소, 여덟 채널 피펫)의 경로. 손으로 고치지 않는다 |
| `aigs-art-molecules.js`, `aigs-art-animals.js`, `aigs-art-organs.js`, `aigs-art-devices.js`, `aigs-art-primates.js`, `aigs-art-cells.js` | 벡터 소재를 주제별로 나눈 묶음. 장면은 쓰는 묶음만 불러온다. 원고 저장소의 `scripts/build_animation_art.py`가 만들며 손으로 고치지 않는다 |
| `<장면>.html` | 장면 하나의 그림과 설명 문구 |
| `bending-boundary.wasm` | 3장 `bending-boundary`의 신경망 학습과 입체 그림을 맡는 C++ 프로그램. 원고 저장소의 `part1/chapter3/bending-boundary-cpp/`에서 만들며, 다시 만들면 장면 HTML에 있는 주소의 `?v=`를 올린다 |
| `solid.js` | C++ 장면이 함께 쓰는 코드. 장면의 wasm을 불러와 `player.js`에 잇고, 느린 기기에서는 해상도를 낮추며, 불러오지 못하면 완성 그림을 보인다 |
| `overfitting-boundary.wasm`, `atac-peak.wasm`, `droplet-barcoding.wasm`, `devo-delay-vs-redirection.wasm`, `tumor-spheroid.wasm` | 3, 5, 18, 24, 25장 장면의 입체 그림을 맡는 C++ 프로그램. 원고 저장소의 공용 엔진 `solid-cpp/`와 장별 `<장면>-cpp/`에서 만들며, 다시 만들면 장면 HTML에 있는 주소의 `?v=`를 올린다 |
| `<장면>.png` | 장면의 완성 그림. PDF와 자바스크립트가 없는 화면에 쓴다 |

## 장면을 더하는 방법

1. 이미 있는 장면을 본보기로 새 장면을 만든다. 첫 줄은 `<html lang="en">`으로 쓴다. `conceptAnimation({...})`에 넘기는 값의 뜻은 `player.js` 첫머리에 있다.
2. 화면 글자와 설명은 `L(한국어, 영어)`로 함께 적는다. 좁은 화면의 배치는 `view.narrow`로 나눈다.
3. 완성 그림을 같은 이름의 PNG로 저장한다. 화면 캡처 대신 `showAt(끝 시각)`을 부른 뒤 캔버스의 `toDataURL()`로 저장하고, 저장한 그림을 열어 본다.
4. 본문에서 설명하는 문단 바로 뒤에 아래 블록을 넣는다. 안쪽 그림의 위아래 빈 줄은 PDF 변환에 필요하므로 지우지 않는다.

```html
<iframe src="../assets/animations/장면.html" title="장면 설명" loading="lazy" style="display:block;width:100%;height:470px;margin:1.5em 0 1em;border:0">

![장면 설명](../assets/animations/장면.png)

</iframe>
```

한 장에 여러 개를 넣어도 된다. 각 애니메이션은 화면에 보일 때만 따로 재생된다.

이미 공개한 파일을 고치면 주소 끝의 `?v=2` 같은 판 번호를 올린다. 서버와 브라우저가 이전 파일을 몇 시간 동안 보관하기 때문이다. `player.js`는 장면 HTML에서, 장면 HTML은 본문의 iframe에서 올린다.

## 장면을 만드는 기준

- 개념을 형태와 움직임으로 보여 준다. 화면의 글자는 이름표 몇 개로 줄이고 설명은 그림 아래 한두 문장에 맡긴다.
- 상자와 화살표를 차례로 켜는 도식은 애니메이션으로 만들지 않는다. 정지 그림으로 충분하다.
- 그림은 시각(`time`)만으로 정해지게 짠다. 그래야 시간 막대로 되돌아갈 수 있다.
