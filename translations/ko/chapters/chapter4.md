# 4장. 신경망 아키텍처

해 질 녘 산골짜기 앞에 사진작가 세 명이 서 있는 장면을 떠올려 봅시다. 첫 번째 사진작가는 접사 렌즈를 앞쪽 야생화에 바짝 대고 꽃잎의 모든 잎맥과 수술의 질감, 이슬방울의 곡선을 선명하게 담아냅니다. 두 번째 사진작가는 능선을 향해 망원 렌즈를 들어 앞쪽 꽃은 프레임 밖에 두고 지평선을 가로질러 남쪽으로 날아가는 기러기 떼를 추적합니다. 세 번째 사진작가는 어안 렌즈를 장착해 산과 초원, 새, 꽃 그리고 하늘이 하나의 넓은 시야에 압축되도록 뒤로 물러나 담습니다. 같은 자리에 서 있어도 각 렌즈가 서로 다른 공간 규모와 질문에 대응하므로 세 작가는 각기 다른 사진을 얻습니다. 유전체 데이터에서도 똑같은 선택이 필요합니다. 200염기쌍(bp) 조절 서열(regulatory sequence) 안의 8염기 전사인자 결합 motif(transcription factor binding motif, 전사인자가 인식하는 특징적인 서열 패턴)에는 국소 검출기(local detector)가 필요하고 T세포 활성화 과정의 유전자 발현 시계열(time course)에는 각 시점이 이전 상태에 어떻게 의존하는지 추적하는 순차 기억(sequential memory)이 필요하며 0.5메가염기(Mb)에 걸쳐 있는 인핸서(enhancer)와 프로모터(promoter) 접촉에는 멀리 떨어진 유전체 위치를 직접 연결하는 전역 시야가 필요합니다. 신경망 아키텍처(neural network architecture)를 선택한다는 것은 합성곱(convolutional), 순환(recurrent), 어텐션(attention) 기반 또는 상태 공간(state-space)이라는 모델의 귀납적 편향(inductive bias)을 생물학적 서열이나 신호의 물리적 구조에 맞추는 일입니다.

---

## 생물학적 과제

생물학적 측정 데이터는 단순한 완전 연결층(fully-connected layer)으로는 다루기 어려운 세 가지 구조적 특성을 보입니다. 첫째, 조절 DNA, RNA 및 단백질에는 서열을 따라 위치가 이동해도 생물학적 의미가 변하지 않는 국소 공간 패턴, 즉 전사인자 결합 부위(transcription factor binding site), splice motif 및 구조적 domain(structural domain)이 들어 있는 반면 완전 연결층은 모든 좌표에 별도 가중치를 부여해 공간적 국소성(spatial locality)을 잃어버립니다. 둘째, 시간에 따라 추적한 유전자 발현(longitudinal gene expression), 세포 내 신호전달 경로(intracellular signaling pathway) 및 분화 궤적(differentiation trajectory)은 시간 순서에 의존해 시점 `t`의 발현이 `t − 1`, `t − 2` 및 그 이전의 사건에 좌우됩니다. 셋째, 유전자 조절은 긴 유전체 거리에 걸쳐 작동합니다. 원거리 인핸서(distal enhancer)가 수십에서 수백 킬로염기 떨어진 프로모터를 활성화하고 alternative splicing(하나의 유전자에서 여러 전사산물 조합을 생성하는 스플라이싱)이 긴 인트론(intron)으로 떨어진 *cis*-요소(*cis*-element)들을 통합하며 3차원 chromatin loop가 멀리 떨어진 유전체 영역들을 물리적으로 가깝게 끌어당깁니다. 원-핫 인코딩(one-hot encoding)된 1,000-bp DNA 구간(window; `4,000`개 값)을 완전 연결 은닉층에 그대로 넣으면 매개변수(parameter) 수가 수백만 개로 폭증하고 인접 위치 관계와 서열 순서를 무시하며 재사용 가능한 생물학적 특성을 학습하지 못한 채 고정된 학습 좌표만 암기하게 됩니다. 특화된 아키텍처는 서열의 구조적 특성(sequence geometry)을 모델 구조 안에 직접 내장합니다([Eraslan et al. 2019, Nature Reviews Genetics](https://doi.org/10.1038/s41576-019-0122-6); [Zou et al. 2019, Nature Genetics](https://doi.org/10.1038/s41588-018-0295-5)).

---

## 국소 패턴을 위한 convolutional neural network (CNN)

> *생물학적 비유:* 합성곱 층은 병리학자가 조직 슬라이드를 시야 단위로 훑어보는 것과 마찬가지로 표본 어디에 특성이 놓여 있든 동일한 패턴 검출기를 전체 서열 위로 이동시키며 DNA를 스캔합니다.

### 가중치 공유와 재사용 가능한 motif 검출기

`GATAAG`와 같은 결합 motif는 조절 요소의 10번, 150번 또는 800번 위치에 존재하더라도 기능할 수 있습니다. **convolutional neural network**(CNN) 모델은 학습 가능한 가중치(weight)로 이루어진 소형 행렬인 **필터**(filter) 또는 **커널**(kernel)을 학습해 그 동일한 검출기를 서열의 모든 좌표 위로 미끄러뜨리며 스캔합니다(**그림4-1a**). 이러한 **가중치 공유**(weight sharing)는 평행 이동 등변성(translation equivariance)을 바탕으로 motif가 서열의 어느 위치에 나타나더라도 동일한 필터로 검출할 수 있게 하며 매개변수 수를 수십 배에서 수천 배까지 크게 줄여 줍니다. 가중치 공유가 없다면 1,000-bp 구간(window)에는 위치별 필터가 1,000배만큼 필요해져 학습 좌표에 빠르게 과적합(overfitting)되고 학습에서 접하지 못한 위치에 놓인 motif를 인식하지 못하게 됩니다.

### 합성곱의 작동 원리

원-핫 인코딩된 DNA에서 8-bp 합성곱 필터는 `8 × 4` 학습 가중치 표(여덟 개 열마다 각 염기 `A`, `C`, `G`, `T`에 대응하는 가중치 하나씩)와 스칼라 편향항(bias) `b`를 가집니다. 서열 `ATCGATAAGCCGTAGATAAGTCAC`의 1번 위치에서 필터는 `ATCGATAA` 위에 놓여 해당 염기들이 선택한 가중치 여덟 개를 합산하고 편향항(`−2.0`)을 더한 뒤 ReLU(rectified linear unit, `max(0, score)`)를 통과시킵니다. 한 염기씩 이동해 2번 위치(`TCGATAAG`), 3번 위치(`CGATAAGC`), 4번 위치(`GATAAGCC`), 5번 위치(`ATAAGCCG`) 등으로 계속 진행하면 시작 좌표마다 활성화 점수(activation score) 하나를 기록하는 1D **특성 맵**(feature map)이 만들어집니다(**표4-1**).

**표 4-1. 8-bp GATA 필터를 DNA 서열을 따라 이동시켜 생성한 1차원 특성 맵 활성화 값.**

| 필터 시작 위치 | 8-bp DNA 구간(window) | 활성화된 특성 맵 점수 |
|-----------------------|-----------------|-----------------------------|
| 1 | `ATCGATAA` | `0.0` |
| 2 | `TCGATAAG` | `0.0` |
| 3 | `CGATAAGC` | `0.0` |
| 4 | `GATAAGCC` | `8.5` |
| 5 | `ATAAGCCG` | `0.0` |
| 6 | `TAAGCCGT` | `0.0` |

8-bp 필터를 4번 위치(`GATAAGCC`)에서 5번 위치(`ATAAGCCG`)로 단 한 염기만 옮겨도 핵심 motif와 필터 열의 정렬이 어긋나므로 ReLU를 거친 점수는 4번 위치의 `8.5`에서 5번 위치의 `0.0`으로 바로 떨어집니다. 같은 필터가 15번 위치의 두 번째 `GATAAG` motif(`GATAAGTC`)에 도달하면 정확히 동일한 가중치만으로 점수가 다시 `8.6`으로 치솟습니다.

<iframe src="../assets/animations/motif-filter.html" title="하나의 필터가 DNA를 스캔하여 GATAAG motif를 찾는 과정" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![하나의 필터가 DNA를 스캔하여 GATAAG motif를 찾는 과정](../assets/animations/motif-filter.png)

</iframe>

열이 8개인 필터 하나가 위에서 살펴본 24개 염기(앞쪽 14개 염기 구간 포함)를 따라 이동합니다. 각 열에서 DNA 염기가 가중치 하나를 선택합니다. 여덟 개 가중치를 더하고 편향항(`−2.0`)을 더한 뒤 ReLU가 음수 결과를 0으로 바꿉니다. 점수는 `GATAAG`가 시작되는 4번 위치와 15번 위치에 필터가 놓일 때만 올라갑니다. 같은 가중치가 두 motif를 모두 찾아냅니다. 가중치는 예시이며 점수는 그 값으로 계산한 결과입니다.

### GATA motif 검출 예제

앞쪽 12개 염기에 번호를 명시적으로 매기면 6염기 motif(`GATAAG`가 4–9번 위치에 걸쳐 존재)의 정확한 좌표가 드러납니다(**표4-2**).

**표 4-2. 12-bp 예제 서열 내 6-bp GATAAG motif의 염기 좌표.**

| 위치 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|----------|---|---|---|---|---|---|---|---|---|----|----|----|
| 염기 | `A` | `T` | `C` | `G` | `A` | `T` | `A` | `A` | `G` | `C` | `C` | `G` |
| motif | – | – | – | `G` | `A` | `T` | `A` | `A` | `G` | – | – | – |

8-bp 필터가 4번 위치(`GATAAGCC` 구간)에서 시작하면 motif 열 여섯 개가 모두 양의 가중치를 선택해 합이 `10.5`가 되며 여기에 편향항 `−2.0`을 더해 활성화 점수 `8.5`를 얻습니다. 반면 주변의 motif와 필터가 일치하지 않는 배치는 0 아래로 떨어져 ReLU에서 출력이 `0.0`으로 제한됩니다. 레이블이 부여된 ChIP-seq이나 ATAC-seq 데이터로 학습할 때 역전파(backpropagation)는 사전에 알려진 위치 가중치 행렬(position weight matrix, PWM)을 제공하지 않아도 서열 데이터로부터 이러한 필터 행렬을 자동으로 학습합니다.

### 다중 필터, 최대 풀링 및 계층적 신경망 구조

실전 유전체 분석용 CNN은 단일 합성곱 층 안에서 수십에서 수백 개의 필터를 병렬로 실행해 각 필터가 `GATA`, `TATA`, `CCAAT`, `CTCF` 또는 CpG가 풍부한 패턴에 특화되도록 하고 필터마다 특성 맵 하나씩을 생성합니다. 합성곱과 ReLU 바로 뒤에는 **최대 풀링**(max pooling)이 각 구간(bin)에서 최대 활성화 값만 남겨 국소 서열 구간(window)을 요약함으로써 서열 표현을 짧게 줄이고 작은 위치 이동에 대한 허용력을 높입니다. 예컨대 `[0.0, 0.0, 0.0, 8.5, 0.0, 0.0]`에 구간 크기(window size) `2`의 최대 풀링을 적용하면 `[0.0, 8.5, 0.0]`이 됩니다. 여러 합성곱 층과 풀링 층을 쌓으면 국소 motif가 고차원 motif 조합 규칙으로 구성됩니다. 1층 필터는 개별 motif를 인식하고 2층 필터는 인접한 motif들과 간격 제약(spacing constraint; 예: `GATA`와 `CCAAT`의 짝)을 결합하며 더 깊은 층은 각 뉴런이 바라보는 유효 서열 구간(window)을 넓히면서 완전한 *cis*-조절 모듈(*cis*-regulatory module)을 요약합니다.

### 표준 유전체 분석용 CNN 설계도

전형적인 2층 1D 유전체 분석용 CNN은 `1,000 × 4` 원-핫 DNA 구간(window)을 두 개의 합성곱-풀링 블록을 거쳐 1차원 벡터로 변환한 특성 벡터(flattened feature vector)로 만든 뒤 완전 연결 예측 헤드(dense prediction head)에 전달합니다. 커널 너비가 `8`인 필터 128개를 사용하는 1층에서는 각 필터가 `8 × 4 = 32`개의 가중치와 편향항 1개를 사용하므로 총 `8 × 4 × 128 = 4,096`개의 가중치와 편향항 128개(`4,224`개 매개변수)가 1,000-bp 서열 전체의 가능한 필터 시작 위치(패딩 미적용 시 993개 위치)에서 재사용됩니다. 이는 4,000개 입력에 유닛 128개를 두는 단순 완전 연결층이 요구하는 `512,128`개 매개변수의 극히 일부에 불과합니다. 필터 수, 커널 너비 및 풀링 구간 크기는 중간 텐서 차원 구조(tensor shape), 공유 매개변수 수 그리고 한 뉴런의 예측에 영향을 미치는 입력 서열 좌표 범위인 **수용장**(receptive field)을 함께 결정합니다.

<iframe src="../assets/interactive/ch04-cnn-pipeline.html" title="1,000-bp 유전체 분석용 1D CNN 아키텍처 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:501px;margin:1.5em 0 1em;border:0">

![텐서 차원 구조, Conv1 공유 매개변수 수 및 수용장 확장을 보여 주는 1D CNN 층 파이프라인 인터랙티브 화면](../assets/interactive/ch04-cnn-pipeline.png)

</iframe>

`One-Hot DNA`에서 연속된 합성곱과 풀링 단계(`Pool(2) → FC`)를 거쳐 텐서 차원 구조가 변하는 과정을 따라가 보면 연속된 합성곱과 풀링을 거치면서 수용장이 점진적으로 넓어지고 가중치 공유를 통해 1층 매개변수 수는 완전 연결층 대비 100배 이상 줄어듦을 확인할 수 있습니다.

> *선택 심화: 수학*
>
> 서열 좌표 `i`에서 커널 너비가 `K`인 1D 합성곱은 다음 식을 계산합니다.
>
> `y(i) = ReLU( Σⱼ₌₀..ₖ₋₁ w(j) · x(i + j) + b )`
>
> 여기서 `w(j)`는 필터 열 `j`의 학습된 4원소 염기 가중치 벡터이고 `x(i + j)`는 위치 `i + j`의 원-핫 염기 벡터이며 `b`는 공유 편향항입니다.

### 유전체 분석용 CNN 사례: DeepSEA

DeepSEA는 다층 CNN이 1,000-bp DNA 구간(window, 중앙 200-bp bin 점수화)으로부터 염색질 특성을 직접 예측하고 비코딩 유전변이(non-coding variant)의 조절 영향을 *in silico*로 점수화할 수 있음을 입증했습니다([Zhou & Troyanskaya 2015, Nature Methods](https://doi.org/10.1038/nmeth.3547)). 공공 기능 유전체학(functional genomics) 컨소시엄 데이터로 학습된 DeepSEA는 919개 염색질 프로파일(chromatin profile)을 동시에 예측하며 여기에는 전사인자 160종을 포괄하는 전사인자 결합 프로파일 690개, DNase I 과민성 부위(DNase I hypersensitive site, DHS) 프로파일 125개 및 히스톤 변형(histone modification) 프로파일 104개가 포함됩니다.

> *유전체 서열 모델의 토대가 된 주요 공공 후성유전체 컨소시엄*
>
> ENCODE(Encyclopedia of DNA Elements)는 10,000건을 넘는 ChIP-seq, DNase-seq, ATAC-seq 및 RNA-seq 실험으로 인간 세포주와 조직의 기능 요소를 목록화했습니다. Roadmap Epigenomics는 DNA 메틸화(DNA methylation), 히스톤 표지(histone mark) 및 조직 특이적 염색질 상태(chromatin state)에 초점을 맞추어 111개 인간 reference epigenome 지도를 작성했습니다([Roadmap Epigenomics Consortium 2015, Nature](https://doi.org/10.1038/nature14248)). FANTOM은 캡 기반 유전자 발현 분석(Cap Analysis of Gene Expression, CAGE)을 통해 인간 표본 975개와 생쥐 표본 399개에서 genome 전체의 전사 개시 부위(transcription start site)와 인핸서를 매핑했습니다([FANTOM Consortium 2014, Nature](https://doi.org/10.1038/nature13182)).

### CNN의 적합 영역과 한계

CNN은 국소 공간 구조가 지배적인 DNA, RNA 및 단백질 motif 검출, ChIP-seq 피크 예측(peak prediction), 스플라이싱 분류(splicing classification) 및 세포 현미경 영상 분석에서 뛰어난 성능을 보입니다. 반면 표준 고정 커널 CNN은 전체 시계열의 과거 정보가 출력을 좌우하는 가변 길이 시계열 데이터, dilated convolution(커널 요소 사이에 간격을 두어 수용장을 넓히는 확장 합성곱)이나 어텐션으로 확장하지 않으면 다루기 어려운 수십 킬로염기 규모의 장거리 조절 상호작용(long-range regulatory interaction) 그리고 과적합되기 쉬운 매우 작은 학습 데이터셋에서는 한계를 보입니다.

---

## 순차 데이터를 위한 순환 신경망(RNN)

> *생물학적 비유:* RNN은 분자 서열이나 시계열 데이터를 한 단계씩 차례로 읽으면서 새로운 관측이 들어올 때마다 내부 요약을 갱신합니다.

### 순차 데이터의 시간적 의존성

0, 6, 12, 18시간에 측정한 값(`[2.3, 4.1, 7.8, 6.2]`, 실제 관측값 `5.5`)으로부터 24시간 시점의 유전자 발현량을 예측하려는 상황을 가정해 봅시다. 24시간 시점의 값은 18시간 시점 하나만이 아니라 발현량이 꾸준히 상승한 뒤 정점을 찍고 하락세로 돌아섰다는 전체 궤적에 좌우됩니다. 표준 고정 구간(window) CNN은 정적인 조각만 들여다볼 뿐 임의의 시간 구간에 걸쳐 변화하는 상태를 유지하지 못합니다. 다만 네 시점으로 이루어진 매우 짧은 궤적에서는 과적합을 막기 위해 소형 순환 층이나 전통적인 회귀 모델(classical regression model)이 여전히 필요합니다.

### 은닉 상태와 순환 상태 갱신

**순환 신경망**(recurrent neural network, RNN)은 순서가 있는 시간 단계를 따라 변화하는 내부 *은닉 상태(hidden state)* 벡터 `h(t)`를 앞으로 전달하며 매 단계마다 동일한 공유 가중치 행렬을 사용해 현재 입력 `x(t)`와 이전 상태 `h(t − 1)`을 결합합니다. `[2.3, 4.1, 7.8, 6.2]`를 차례로 거치면 은닉 상태는 0시간에 `2.3`을 받아들이고 6시간에 상승 추세(`2.3 → 4.1`)를 기록하며 12시간에 이어지는 상승(`2.3 → 4.1 → 7.8`)을 인식한 뒤 18시간에 정점 후 하락 전환(`7.8 → 6.2`)을 포착해 24시간 시점에 `5.5`에 가까운 예측값을 내놓습니다. 새로운 측정값이 들어올 때마다 `h(t)`를 갱신하는 개념은 2장의 순차적 베이즈 갱신(sequential Bayesian updating)과 닮아 있습니다. 이 4시점 궤적을 시간축을 따라 전개해 보면(unrolled RNN) 공유 가중치가 순차 문맥을 어떻게 누적하는지 그리고 기본 RNN(vanilla RNN)의 기억이 장단기 메모리(long short-term memory, LSTM) 셀과 달리 어느 지점에서 감쇠하기 시작하는지 확인할 수 있습니다.

<iframe src="../assets/interactive/ch04-rnn-unrolling.html" title="RNN 은닉 상태 전개와 장거리 기억 감쇠 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:565px;margin:1.5em 0 1em;border:0">

![0, 6, 12, 18시간 유전자 발현을 추적하는 시간축 전개 RNN과 RNN 대 LSTM 기억 감쇠 지표를 보여 주는 인터랙티브 화면](../assets/interactive/ch04-rnn-unrolling.png)

</iframe>

단계 `t = 1`부터 `t = 4`까지 공유 가중치가 상승-정점-하락 궤적을 따라 `h(t)`를 갱신하지만 더 긴 서열에서는 매 단계 반복되는 곱셈 감쇠(`0.8²⁰ = 1.2%`) 때문에 LSTM 셀의 게이트로 제어되는 기억(gated memory)으로 보호하지 않는 한 기본 RNN의 초기 신호가 빠르게 사라집니다.

> *선택 심화: 수학*
>
> 각 단계 `t`에서 기본 RNN은 은닉 상태와 출력을 다음 식으로 갱신합니다.
>
> `h(t) = tanh( W_x · x(t) + W_h · h(t − 1) + b )`
> `output(t) = W_o · h(t)`
>
> 여기서 `W_x`, `W_h`, `W_o`는 모든 시간 단계에서 공유됩니다.

### 서열 단계를 거치는 기울기 소실

동일한 순환 가중치 행렬과 `tanh` 도함수를 반복해서 곱하면 시간을 거슬러 역전파되는 기울기가 지수적으로 감쇠하는 *기울기 소실(vanishing gradient) 문제*가 발생합니다. 실제로 기본 RNN은 대략 10에서 20단계에 걸쳐서만 유용한 신호를 유지하므로 수백 염기 떨어진 스플라이스 부위(splice site)를 연결하거나 긴 궤적에 걸친 다단계 세포 분화 신호를 포착할 수 없습니다.

---

## 장단기 메모리(LSTM) 신경망

> *생물학적 비유:* LSTM은 무관한 배경 잡음은 걸러 내면서 중요한 초기 항원 신호를 수많은 세포 분열에 걸쳐 보존하는 면역 기억(immunological memory)처럼 작동합니다.

### LSTM의 게이트 기반 기억 제어

**장단기 메모리**(LSTM) 신경망은 빠르게 변하는 활성 출력(*은닉 상태* `h`)을 보호된 장기 기억 통로인 *셀 상태* `C`(cell state)와 분리하고 이 통로를 `0`과 `1` 사이의 학습된 시그모이드 게이트(sigmoid gate) 세 개로 조절함으로써 짧은 구간에서도 발생하는 기억 소실 문제를 해결합니다(**그림4-1b**).

- *망각 게이트(forget gate)* `f(t)`는 기존 셀 상태를 얼마나 유지할지 결정합니다(`1`은 기억을 온전히 보존하고 `0`은 지웁니다).
- *입력 게이트(input gate)* `i(t)`는 현재 염기나 시점이 셀 상태에 새 정보를 기록할지 조절합니다(`0`은 무관한 입력을 차단하고 `1`은 중요한 사건을 저장합니다).
- *출력 게이트(output gate)* `o(t)`는 저장된 셀 상태 신호 가운데 어떤 것을 단계 `t`의 활성 은닉 상태로 내보낼지 선택합니다.

> *선택 심화: 수학*
>
> 이전 은닉 상태 `h(t − 1)`과 입력 `x(t)`가 주어지면 세 게이트와 셀 상태는 다음 식으로 갱신됩니다.
>
> ```
> f(t) = σ( W_f · [h(t − 1), x(t)] + b_f )
> i(t) = σ( W_i · [h(t − 1), x(t)] + b_i )
> o(t) = σ( W_o · [h(t − 1), x(t)] + b_o )
> C(t) = f(t) ⊙ C(t − 1) + i(t) ⊙ tanh( W_c · [h(t − 1), x(t)] + b_c )
> ```
>
> 여기서 `σ`는 시그모이드 함수이고 `⊙`는 원소별 곱셈(element-wise multiplication)을 뜻합니다.

### 인트론을 가로지르는 스플라이스 공여 부위 기억

pre-mRNA 전사산물(transcript)에 대응하는 DNA 서열을 스캔해 100번 위치의 5′ 스플라이스 공여 부위(5′ splice donor, `GT`; RNA에서는 GU)와 430염기 인트론 너머 530번 위치의 3′ 스플라이스 수용 부위(3′ splice acceptor, `AG`)를 짝짓는 상황을 살펴봅시다.

- 1–99번 위치(엑손, exon): 셀 상태가 엑손 문맥을 기록하고 출력은 비스플라이스 부위로 예측합니다.
- 100번 위치(`GT` 공여 부위): 입력 게이트가 열려(`input ≈ 1.0`) `GT` donor signature(공여 부위를 특징짓는 서열 정보)를 셀 상태에 기록하고 출력은 공여 부위를 예측합니다.
- 101–529번 위치(인트론): 정보가 적은 인트론 염기가 기억을 덮어쓰지 않도록 입력 게이트는 닫히고(`input ≈ 0`) 망각 게이트는 1에 가깝게 유지됩니다(`forget ≈ 0.999`). 430염기 동안 단계마다 `0.999`를 유지하면 `0.999⁴³⁰ ≈ 65%`에 해당하는 저장된 `GT` 신호가 보존됩니다(반면 염기당 `0.8`로 감쇠하는 기본 RNN은 겨우 20염기만 지나도 `0.8²⁰ ≈ 1.2%`만 남고 430염기 뒤에는 사실상 0이 됩니다).
- 530번 위치(`AG` 수용 부위): 셀 상태가 여전히 430염기 상류의 `GT` 공여 단서 약 65%를 간직하고 있으므로 입력 게이트와 출력 게이트를 열어 `AG`를 기억 속 `GT`와 짝지어 기능성 스플라이스 수용 부위로 판정합니다.

이와 같은 게이트 기반 기억 유지 원리는 초기 사이토카인 펄스(cytokine pulse)나 전사인자 유도(transcription factor induction)가 수많은 중간 시점을 넘어 몇 시간 또는 며칠 뒤의 하류 유전자 발현을 좌우하는 시간에 따른 세포 분화 과정 및 면역 활성화 시계열에도 동일하게 적용됩니다.

### 셀 상태를 통한 기울기 흐름

셀 상태가 덧셈 방식(`f(t) ⊙ C(t − 1) + ...`)으로 갱신되므로 `f(t)`가 1에 가깝게 유지될 때 역전파되는 오차 신호의 기울기 흐름(gradient flow)은 0으로 쪼그라들지 않고 거의 막힘없는 통로를 따라 530번 위치에서 100번 위치까지 거슬러 올라갑니다.

<iframe src="../assets/animations/memory-gates.html" title="RNN은 GT 공여 부위를 잊어버리지만 LSTM은 이를 기억하는 과정" loading="lazy" style="display:block;width:100%;height:599px;margin:1.5em 0 1em;border:0">

![RNN은 GT 공여 부위를 잊어버리지만 LSTM은 이를 기억하는 과정](../assets/animations/memory-gates.png)

</iframe>

두 신경망은 100번 위치의 GT 공여 부위부터 530번 위치의 AG 수용 부위까지 동일한 유전자를 읽습니다. 글자의 높이는 해당 염기 정보가 기억 속에 얼마나 남아 있는지를 나타냅니다. RNN은 매 염기마다 전체 기억에 0.8을 곱하므로 약 20염기만 지나도 GT가 사라집니다. LSTM은 인트론 구간 동안 입력 게이트를 닫고 망각 게이트를 0.999로 유지하므로 AG에 도달했을 때도 GT 신호의 65%가 남아 있습니다. 학습 중 AG에서 역전파되는 오차 신호도 같은 비율로 줄어들며 이 모의 예제에서는 기본 RNN의 신호가 사실상 소실되는 반면 LSTM에서는 GT 위치까지 유의미한 신호가 도달합니다. 서열은 모의 서열이고 수치는 예시입니다.

### dilated convolution 대안: SpliceAI

장거리 스플라이싱 예측에 반드시 순환 구조만 써야 하는 것은 아닙니다. SpliceAI([Jaganathan et al. 2019, Cell](https://doi.org/10.1016/j.cell.2018.12.015))는 매개변수 수를 늘리지 않고 수용장을 넓히기 위해 필터 가중치 사이에 고정된 간격을 두는 점진적 **dilated convolution**으로 구성된 깊은 잔차 층(residual layer) 32개를 사용해 10,000염기(10 kb)의 양쪽 주변 서열(flanking sequence)로부터 각 염기 위치가 스플라이스 공여 부위 또는 수용 부위에 해당할 확률을 단일 염기 해상도(1 bp)에서 예측합니다. SpliceAI는 10 kb 전반에 걸쳐 멀리 떨어진 엑손 및 인트론 스플라이싱 인핸서(splicing enhancer)를 병렬로 포착함으로써 canonical `GT–AG` 이염기 서열(canonical dinucleotide)에서 멀리 벗어난 위치에서 cryptic splicing(평소 사용되지 않던 스플라이스 부위가 활성화되어 일어나는 스플라이싱)을 유발하는 변이까지 찾아냅니다.

### 양방향 LSTM과 아키텍처별 절충 관계

많은 분자 서열은 상류 문맥과 하류 문맥 모두에 의존합니다. 특정 아미노산 잔기가 α-helix 또는 β-sheet 구조에 속할 가능성을 예측하려면 N-말단과 C-말단 방향의 인접 잔기를 함께 보아야 하며 스플라이스 부위나 폴리아데닐화(polyadenylation) 인식 역시 상류 엑손 신호와 하류 인트론 요소를 통합합니다. **양방향 LSTM**(bidirectional LSTM)은 왼쪽에서 오른쪽으로 진행하는 순환 경로 하나와 오른쪽에서 왼쪽으로 진행하는 두 번째 경로를 함께 실행해 모든 위치에서 두 은닉 상태를 이어 붙여 상류와 하류 서열 문맥을 결합합니다. RNN과 LSTM은 순차 시계열, 가변 길이 궤적 및 수백 단계까지의 중거리 서열에 적합하지만 단계마다 직렬로 계산해야 하므로 GPU 병렬화가 제한되며 수 킬로염기 이상으로 길어지면 여전히 성능이 저하됩니다.

---

## 트랜스포머와 셀프 어텐션

> *생물학적 비유:* 셀프 어텐션은 접근 가능한 모든 염색질 영역을 동시에 살피는 조절 복합체처럼 작동해 50 kb 떨어진 원거리 인핸서를 500 bp 옆의 인접 motif만큼이나 직접 연결합니다.

### 직렬 순환의 한계

게이트를 갖춘 LSTM조차 유전체 규모 입력에서는 세 가지 구조적 제약에 부딪힙니다. 1,000개 위치를 처리하려면 1,000번의 직렬 단계가 필요해 병렬 GPU 하드웨어를 충분히 활용하지 못하고 수천 염기를 넘어가면 기억이 여전히 희석되며 순환 은닉 상태는 멀리 떨어진 유전체 위치 사이의 명시적인 쌍별 관련성 가중치(pairwise relevance weight) 없이 과거 신호를 단일 벡터 하나에 섞어 버립니다. 트랜스포머(Transformer; [Vaswani et al. 2017, NeurIPS](https://arxiv.org/abs/1706.03762))는 모든 서열 위치 쌍에 대해 정규화된 관련성 가중치(`softmax(QKᵀ / √d)`)를 동시에 계산하는 **셀프 어텐션**(self-attention)으로 순환 구조 자체를 없앴습니다(**그림4-1c**).

### 쿼리–키–값 어텐션 계산

셀프 어텐션은 모든 위치가 다른 모든 위치에 동시에 주의를 기울여 합이 `1.0`이 되는 정규화된 관련성 가중치를 계산하도록 합니다. 800번 위치에 프로모터, 500번 위치에 `GATA` 부위를 지닌 활성 인핸서, 300번 위치에 코딩 엑손이 놓여 있다고 가정해 봅시다. 각 위치는 자신의 특성을 알리는 *키*(Key; 500번 위치는 "GATA motif를 가진 인핸서", 300번 위치는 "코딩 서열"), 자신이 찾는 조절 문맥을 명시하는 *쿼리*(Query; 800번 위치는 "활성 인핸서") 그리고 자신의 내용 벡터를 담은 *값*(Value)을 생성합니다. 800번 위치의 쿼리를 모든 키와 스케일링된 내적(scaled dot product)으로 비교한 뒤 `softmax`를 적용하면 예를 들어 500번 위치에 `0.70`(70%), 300번 위치에 `0.05`(5%), 나머지 좌표에 `0.25`(25%)가 배분되는 정규화된 어텐션 가중치가 산출됩니다. 이에 따라 800번 위치는 501–799번 위치를 차례로 거치지 않고도 500번 위치의 원거리 인핸서에 해당하는 값(Value) 벡터를 `0.70`의 가중치로 반영하여 자신의 표현을 갱신합니다.

> *선택 심화: 수학*
>
> 쿼리(`Q`), 키(`K`), 값(`V`) 행렬과 헤드당 차원 `d`가 주어지면 다음 식을 계산합니다.
>
> ```
> score(Q, K) = Q Kᵀ / √d
> α           = softmax(score)     (모든 키에 대한 가중치의 합 = 1.0)
> output      = α V
> ```
>
> `√d`로 나누어 주면 내적 크기가 적절히 유지되어 `softmax` 기울기가 포화되지 않습니다.

이 1,000-bp 유전체 영역 전체에서 1D CNN, dilated CNN, 기본 RNN, LSTM, 트랜스포머 및 선택적 상태 공간 모델(selective state-space model, SSM)이라는 여섯 주요 아키텍처 계열은 서로 뚜렷이 다른 수용장과 정보 전달 양상을 보입니다.

<iframe src="../assets/interactive/ch04-receptive-field.html" title="유전체 아키텍처별 수용장과 셀프 어텐션 범위 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:592px;margin:1.5em 0 1em;border:0">

![CNN, dilated CNN, RNN, LSTM, 트랜스포머 및 선택적 SSM의 수용장과 어텐션 범위를 비교하는 유전체 영역 인터랙티브 화면](../assets/interactive/ch04-receptive-field.png)

</iframe>

800번 염기 위치의 프로모터를 쿼리(Query)로 설정하면 이 여섯 아키텍처 계열은 동일한 서열 위에서 국소 CNN 구간(window), 희소 확장 범위, 감쇠하는 직렬 순환, 정규화된 `0.70 / 0.05 / 0.25` 트랜스포머 셀프 어텐션 그리고 선형 시간(linear time) 선택적 상태 공간 기억 유지를 뚜렷이 대비합니다.

### 어텐션 시각화와 멀티헤드 어텐션

학습된 어텐션 가중치를 살펴보면 800번 위치의 프로모터에서 500번 위치의 인핸서로 향하는 `0.70` 가중치(구간 전체 가중치의 합은 `1.0`)처럼 특정 locus의 표현을 갱신할 때 모델이 어떤 원거리 좌표에 상대적으로 높은 가중치를 부여하는지 파악할 수 있습니다. 조절 DNA에는 인핸서-프로모터 짝짓기, 전사인자 공동 결합(transcription factor co-binding), 스플라이스 부위 짝짓기 및 chromatin loop anchor처럼 여러 관계가 동시에 새겨져 있으므로 트랜스포머는 병렬 어텐션 헤드를 여러 개 실행해 각 헤드가 서로 다른 생물학적 의존성에 특화되면서 GPU에서 완전히 병렬 학습되도록 하는 **멀티헤드 어텐션**(multi-head attention)을 사용합니다.

### 유전체 서열 분석용 트랜스포머 사례: Enformer

Enformer는 합성곱 다운샘플링(convolutional downsampling)과 트랜스포머 셀프 어텐션을 결합해 긴 유전체 구간에 걸친 조절 활성을 예측했습니다([Avsec et al. 2021, Nature Methods](https://doi.org/10.1038/s41592-021-01252-x)). 196,608 bp(약 197 kb) 길이의 DNA 서열에 순수 염기 수준 셀프 어텐션을 적용하면 헤드당 약 400억 개 원소를 담은 `L × L` 행렬을 만들어야 해 실용적인 GPU 메모리를 초과합니다. Enformer의 초기 합성곱 인코더 블록(convolutional encoder stem)은 먼저 국소 motif 특성을 추출하고 서열 길이를 128배 축소해 128 bp 단위 구간(bin) 약 1,536개로 변환함으로써 어텐션 연산 비용을 16,000배 이상 줄입니다. 그다음 트랜스포머 층을 통해 장거리 상호작용을 전파해 전사 개시 부위로부터 최대 약 100 kb의 수용장을 확보하고 중앙 114,688 bp에 걸친 128-bp 해상도 896개 구간(bin)에서 CAGE 유전자 발현, DNase/ATAC chromatin accessibility(염색질이 전사인자나 효소에 열려 접근 가능한 정도), 전사인자 결합 및 히스톤 변형을 포괄하는 인간 5,313개와 생쥐 1,643개 기능 유전체 트랙(functional genomic track)을 예측합니다. 수십 킬로염기 떨어진 원거리 인핸서에 주의를 기울임으로써 Enformer는 CRISPRi 및 염색질 접촉(chromatin contact) 벤치마크와 일치하는 방향으로 인핸서-유전자 조절 연결 후보의 우선순위 선정(enhancer-gene prioritization) 성능을 개선했습니다. 그렇더라도 프로모터와 원거리 유전체 영역(예: 49 kb 떨어진 후보 인핸서) 사이의 강한 어텐션은 어디까지나 계산 모델에 기반한 가설에 불과하므로 CRISPRi를 이용한 후보 인핸서의 활성 억제(silencing)나 CRISPR 결실 후 RNA-seq 또는 qRT-PCR로 기능을 검증하고 Hi-C, Micro-C 또는 Capture-C로 물리적 3차원 염색질 근접성을 확인하는 직접적인 실험 검증이 필요합니다.

후속 평가는 서열 기반 발현 예측(sequence-to-expression prediction) 트랜스포머의 중요한 한계를 드러냈습니다. Enformer는 참조 서열에서 Spearman 상관계수 `0.57`, 개인별 genome(personalized genome)에서 `0.55`로 서로 다른 유전자 사이의 발현 차이는 정확하게 순위 매기지만 같은 유전자에 대해 서로 다른 개인 간 발현 차이를 예측할 때는 상관계수가 0 부근에 머물며 효과 방향을 잘못 예측하는 경우가 잦습니다([Huang et al. 2023, Nature Genetics](https://doi.org/10.1038/s41588-023-01574-w)). 주로 각 locus에서 관찰되는 변이가 제한적인 단일 reference genome(참조 genome)으로 학습했기 때문에 모델이 여러 유전자에 공통적으로 적용되는 조절 서열의 조합 규칙(regulatory grammar)을 학습하는 데에는 강하지만 개인별 genome에서 나타나는 미세한 eQTL(expression quantitative trait locus, 유전자 발현량과 통계적으로 연관된 유전체 locus) 효과 예측에는 취약하게 남습니다.

### 트랜스포머의 적합 영역과 한계

트랜스포머는 대규모 학습 데이터셋과 충분한 GPU 연산 자원이 주어졌을 때 원거리 의존성이 존재하는 긴 유전체 구간(window; 수 킬로염기에서 수백 킬로염기)에서 강점을 보입니다. 그러나 표준 모든 위치 쌍에 대한 셀프 어텐션(all-pairs self-attention)은 메모리와 실행 시간이 이차적으로(quadratically, `O(L²)`) 늘어나 서열 길이 `L`이 길어질수록 부담이 급증하므로 메가염기 구간(window)의 단일 염기 해상도에서는 순수 토큰 수준 트랜스포머를 적용하기 어렵고 소규모 데이터셋(10,000개 미만)이나 CNN으로 충분한 짧은 국소 motif 과제에서는 지나치게 많은 데이터를 요구합니다.

---

## 다중 해상도 하이브리드와 sub-quadratic 아키텍처 (2023–2026)

2021년 이후 유전체 딥러닝은 **그림4-1d**에 개략적으로 요약되고 3부와 4부에서 심층적으로 다루는 세 가지 상호 보완적 아키텍처 방향으로 Enformer를 넘어 발전해 왔습니다.

### U-Net과 트랜스포머 다중 해상도 하이브리드

Enformer의 128-bp 출력 구간(bin)은 스플라이스 접합부(splice junction)나 좁은 전사인자 결합 footprint(transcription factor footprint) 같은 단일 염기 수준의 생물학적 현상을 흐릿하게 만듭니다. Borzoi는 스킵 연결(skip connection)을 사용해 넓은 전역 문맥과 정밀한 공간 해상도를 결합하는 다중 해상도(multi-resolution) 인코더-디코더(encoder-decoder) 아키텍처인 **U-Net 하이브리드**(U-Net hybrid)로 이 한계를 해결했습니다. Enformer 방식의 합성곱 다운샘플링과 트랜스포머 어텐션 블록 8개에 U-Net 업샘플링 디코더(upsampling decoder)를 짝지어 입력 DNA 서열의 범위를 524 kb로 확장하고 32-bp 출력 해상도에서 세포 유형 특이적 RNA-seq coverage(유전체 위치별 RNA-seq read의 매핑량을 나타내는 신호)를 직접 예측했습니다(학습에서 제외한 held-out 평가 데이터의 유전자 수준 Pearson 상관계수 `R = 0.87`; [Linder et al. 2025, Nature Genetics](https://doi.org/10.1038/s41588-024-02053-6)). AlphaGenome은 이 U-Net과 트랜스포머 결합 설계를 1 Mb 구간(검증된 인핸서-유전자 쌍 471개 중 465개, 즉 99% 포괄)의 단일 염기 해상도까지 끌어올렸습니다. 합성곱 U-Net 인코더가 2D 염색질 접촉 표현(chromatin-contact representation)과 짝지어진 128-bp 트랜스포머 블록 스택으로 정보를 보내고 U-Net 디코더가 11개 기능 유전체학 데이터 유형(functional modality)에 걸친 인간 5,930개와 생쥐 1,128개 트랙에서 1-bp 예측을 복원하며 트랙 예측 과제 24개 중 22개와 유전변이 영향 벤치마크 26개 중 25개에서 최고 정확도를 달성했습니다(세포 유형 특이적 발현 log fold change에서 Borzoi 대비 +14.7%, eQTL 효과 방향 예측 정확도에서 +25.5% 향상; [Avsec et al. 2026, Nature](https://doi.org/10.1038/s41586-025-10014-0)).

### sub-quadratic 장거리 문맥 모델: 상태 공간과 long convolution

모든 위치 쌍을 계산하는 셀프 어텐션(dense self-attention)의 이차 비용(`O(L²)`) 없이 100만 개 단일 염기 토큰(token)을 직접 읽기 위해 최신 서열 모델의 핵심 아키텍처(백본)는 어텐션을 선형 시간 또는 sub-quadratic(이차보다 낮은 계산 복잡도) 연산자로 대체하거나 교차 배치합니다. Mamba는 입력 의존적 매개변수(`Δ, B, C`)로 순환 게이트를 일반화하면서 100만(1M) 토큰 DNA 문맥까지 선형(`O(L)`)으로 확장하는 입력 게이트 기반 선형 시간 서열 아키텍처인 **선택적 상태 공간 모델**(SSM)을 도입했습니다([Gu & Dao 2023, arXiv](https://doi.org/10.48550/arxiv.2312.00752)). HyenaDNA는 암묵적 long convolution(implicit long convolution)을 사용해 100만 개 단일 염기 토큰에 도달했으며 그 문맥 길이에서 트랜스포머보다 160배 빠르게 실행됩니다([Nguyen et al. 2023, NeurIPS](https://doi.org/10.52202/075280-1872)). Caduceus는 Mamba를 양방향 선택적 상태 공간 층(BiMamba / MambaDNA, 최대 131 kb 단일 염기 문맥)으로 확장하고 이중 가닥 DNA 대칭성이 아키텍처 자체로 보장되도록 명시적 역상보 등변성(reverse-complement equivariance, DNA 입력 서열을 역상보 서열로 변환했을 때 모델 출력도 이에 대응해 변환되는 성질)을 내장했습니다([Schiff et al. 2024, ICML](https://arxiv.org/abs/2403.03234)). genome 규모에서 국소 합성곱 하이브리드와 희소 어텐션(sparse attention)을 결합한 Evo(매개변수 7B 규모의 StripedHyena, 131 kb 단일 염기 문맥; [Nguyen et al. 2024, Science](https://doi.org/10.1126/science.ado9336))와 생물의 모든 역(domain)에서 수집한 9조 염기쌍으로 사전학습(pretraining)되어 100만(1M) 토큰 문맥을 처리하는 Evo 2(매개변수 7B 및 40B 규모의 StripedHyena 2 모델, 40B/1M 규모에서 최적화된 트랜스포머보다 최대 3배 빠른 속도 달성; [Brixi et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10176-5))는 전장 genome 서열 모델링과 생성형 설계(generative design)를 실증했습니다.

### 멀티모달 유전체 파운데이션 모델

세 번째 흐름은 DNA 서열을 전사체학(transcriptomics), 후성유전체학(epigenomics), 조직학적 영상(histology imaging) 및 의생명 텍스트와 융합합니다. 최근 조사에서는 단일모달(unimodal) 41개와 멀티모달(multimodal) 50개로 이루어진 유전체 분석용 트랜스포머 91개를 정리했으며 이는 확장 단일모달, 통합 멀티오믹스(multi-omics) 그리고 오믹스(omics)와 영상 또는 텍스트 결합 계층을 아우릅니다([Khan et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02918-6)). 또한 학계의 연구 로드맵은 멀티모달 파운데이션 모델(foundation model)을 서열, 세포 상태 및 perturbation(유전자나 세포 상태에 의도적 변화를 가하는 조작) 결과를 연결하고 모델 예측과 실험적 검증을 반복하는 lab-in-the-loop 연구 과정 안에 배치하고 있습니다([Cui et al. 2025, Nature](https://doi.org/10.1038/s41586-025-08710-y)).

![CNN, 양방향 LSTM, 트랜스포머 및 다중 해상도 하이브리드 유전체 아키텍처의 구조 비교](../assets/figures/ch04_fig01_architecture_blueprints.png)

**그림 4-1. 네 가지 유전체 딥러닝 아키텍처의 구조 비교.** (a) 1D CNN은 8-bp 공유 커널(`GATAAGCC`)로 DNA(`ATCGATAAGCCG`)를 스캔한 뒤 최대 풀링을 적용해 국소 motif 특성 맵을 생성합니다(`O(L·k)`). (b) 양방향 LSTM은 정방향 및 역방향 은닉 상태와 게이트로 제어되는 셀 상태의 장거리 정보 전달 경로를 통해 인트론 너머의 5′ 공여 신호와 3′ 수용 신호를 연결합니다(`O(L)` 직렬). (c) 트랜스포머 셀프 어텐션은 원거리 조절 요소 전반에서 정규화된 쌍별 가중치(인핸서–프로모터 `0.70`, 코딩–프로모터 `0.05`, 배경 `0.25`; 정확한 합 `1.00`)를 계산합니다(`O(L²)`). (d) 131 kb–1 Mb 규모의 현대 다중 해상도 U-Net + 트랜스포머 하이브리드(Borzoi, AlphaGenome)와 sub-quadratic 선택적 SSM(Mamba, Caduceus) 및 long convolution 기반 Hyena(HyenaDNA, Evo, Evo 2) 백본을 보여 줍니다.

---

## 생물학 과제를 위한 아키텍처 선택

### 선택 기준

생물학 문제에 알맞은 아키텍처를 고르려면 네 가지 속성을 고려해야 합니다. 첫째는 데이터의 구조적 특성(data geometry)입니다. 국소 서열 motif는 CNN에, 시간 순서는 RNN과 LSTM에, 원거리 쌍별 의존성은 트랜스포머에, 메가염기 단일 염기 문맥은 U-Net 하이브리드나 SSM 및 long convolution 모델에, 공간적 또는 순차적 구조가 없는 표 형식 특성은 완전 연결층이나 트리 앙상블(tree ensemble)에 적합합니다. 둘째는 50 bp 미만, 50–500단계, 10 kb–1 Mb로 구분되는 상호작용 범위(**그림4-2**)이고 셋째는 약 10,000개 미만에서는 소형 CNN이나 LSTM이 더 잘 일반화되며 트랜스포머는 대규모 학습 데이터셋을 요구하는 학습 표본 크기이며 넷째는 CNN의 motif 필터와 simplex 보정 saliency(simplex-corrected saliency, DNA 원-핫 표현의 simplex 제약을 반영해 보정한 입력 중요도)나 트랜스포머의 어텐션 지도와 perturbation 기반 탐색 분석(perturbation probe) 같은 해석 가능성(interpretability) 요구입니다. 대표적 유전체 문제와 잘 맞는 아키텍처 계열의 대응은 **표4-3**에 정리되어 있습니다.

**표 4-3. 대표적인 유전체 과제별 권장 신경망 아키텍처.**

| 유전체 과제 | 권장 아키텍처 | 주요 근거 |
|--------------|--------------------------|-------------------|
| 전사인자 motif 발굴 (<1 kb) | 1D CNN | 가중치 공유를 통한 국소 평행 이동 등변 motif 필터 |
| 스플라이스 부위 예측 (10 kb 범위) | dilated 잔차 CNN (SpliceAI) 또는 양방향 LSTM | 인트론을 가로질러 상류와 하류의 스플라이싱 인핸서 포착 |
| 발현 표 기반 세포 유형 분류 | 완전 연결 MLP(multilayer perceptron) 또는 트리 앙상블 | 표 형식으로 구성된 유전자별 발현 카운트에는 고유한 1D 공간적 순서가 없음 |
| 유전자 발현 시계열 예측 | LSTM | 순서가 있는 시점 전반에 걸친 순차 기억 |
| 원거리 인핸서-프로모터 조절 (100 kb–1 Mb) | CNN + 트랜스포머 / U-Net 하이브리드 (Enformer, Borzoi, AlphaGenome) | CNN으로 국소 motif를 압축하고 어텐션으로 원거리 요소를 연결한 뒤 스킵 연결로 고해상도 복원 |
| 단일 염기 해상도의 장거리 genome 서열 모델링 (1 Mb) | 선택적 SSM / Hyena 하이브리드 (Mamba, Caduceus, Evo 2) | 필요에 따라 적용할 수 있는 역상보 등변성과 sub-quadratic 확장성 |
| 세포 현미경 영상의 영역 분할(segmentation) | 2D CNN (U-Net) | 다중 스케일 공간 영상 계층 구조 |
| 단백질 잔기 접촉(protein residue contact) 및 거대분자 모델링(macromolecular modeling) | 어텐션 / Pairformer + 확산 모델(diffusion model; AlphaFold 2/3) | 모든 쌍 사이의 장거리 3D 기하학적 상호작용 |

![2015년부터 2026년까지 유전체 서열 모델 10종의 입력 문맥 길이 대 출력 해상도](../assets/figures/ch04_fig02_context_resolution.png)

**그림 4-2. 유전체 서열 모델 10종의 입력 문맥 길이 대 출력 해상도의 정량적 분포 (2015–2026).** 모델들은 지터(jitter) 없이 정확한 로그 척도 좌표에 놓여 있으며(`131 kb, 1 bp`와 `1 Mb, 1 bp`에 함께 위치한 모델들은 동심원 형태의 아키텍처 계열 표식과 직접 지시선으로 구분) `<1 kb` 국소 motif, `10 kb` 인트론 내 스플라이싱 조절 주변 서열 범위 및 `100 kb–1 Mb` 인핸서–프로모터 범위(실험적으로 검증된 인핸서–프로모터 쌍의 99%, 즉 465/471개가 위치하는 구간)라는 조절 영역을 배경으로 함께 표시되어 있습니다.

### 하이브리드 아키텍처와 간결성

현대 유전체학에서 하이브리드 설계가 주류를 이루는 이유는 각 모듈이 서로 다른 규모 병목을 해결하기 때문입니다. 초기 합성곱 블록(convolutional stem)은 가중치 공유로 국소 motif를 추출하고(919개 염색질 프로파일을 다루는 DeepSEA처럼) 서열 길이를 다운샘플링해 이차 셀프 어텐션이 197 kb에서 1 Mb까지 계산 가능하도록 만듭니다. dilated 잔차 블록(10 kb 범위의 SpliceAI)과 게이트 기반 LSTM은 기본 RNN이 기울기 신호를 잃어버리는 중거리 인트론 및 시간 구간을 이어 주며 U-Net 스킵 연결(524 kb / 32 bp의 Borzoi, 1 Mb / 1 bp의 AlphaGenome)은 다운샘플링된 표현으로부터 높은 출력 해상도를 복원하고 선형 시간 선택적 상태 공간 및 long convolution 연산자(Mamba, HyenaDNA, Caduceus, Evo, Evo 2)는 메가염기 문맥 전반에서 단일 염기 정밀도(single-nucleotide precision)로 서열을 효율적으로 처리합니다(**그림4-1**과 **그림4-2**). 모든 아키텍처는 생물학적 구조에 관한 고유한 귀납적 편향을 담고 있으며 더 큰 모델일수록 데이터가 부족한 과제에서 과적합에 취약하고 개인별 genome에서의 eQTL 예측 한계를 피하기 어려우므로 트랜스포머나 하이브리드 모델로 확장하기 전에 소규모 baseline CNN이나 LSTM으로 시작하는 편이 정확도, 가용 연산 자원 및 생물학적 해석 가능성 사이의 균형을 잘 맞춥니다(**표4-3**).
