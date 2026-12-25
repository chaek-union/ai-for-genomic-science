# 15장. 염기 해상도 유전체 예측을 위한 다중 해상도 U-Net 하이브리드

조절 유전체는 서로 양립하기 어려운 두 가지 길이 척도에서 동시에 작동합니다. Pre-mRNA 스플라이싱은 정확한 1-bp 좌표에 달려 있어 canonical `GT` 스플라이스 공여 부위가 한 염기만 이동하거나 인트론 깊숙한 곳의 `AG` 수용 부위가 해독틀(reading frame)과 어긋나게 활성화되면 해독틀이 바뀔 수 있으며 전사인자 결합 footprint 역시 6 bp에서 20 bp 길이의 경계가 뚜렷한 motif에 걸쳐 나타납니다. 반면 원거리 인핸서(distal enhancer), 사일런서(silencer), 수렴형(convergent) CTCF 인슐레이터(insulator)는 내부 염색질 간 접촉 빈도가 상대적으로 높은 3차원 구조 영역인 TAD(topologically associating domain) 안에서 100 kb에서 1 Mb에 걸쳐 소통합니다. 13장과 14장에서는 토큰화(tokenization)와 트랜스포머 인코더가 수십 킬로염기 안에서 국소 조절 구문과 비교유전체학적 제약(comparative constraint)을 모델링하는 방식을 살펴보았으나 모든 위치 쌍에 대한 dense self-attention은 메가염기 규모에서 이차 계산 복잡도의 벽에 부딪힙니다. 1 Mb(*L* = 1,048,576 bp)에 걸쳐 모든 뉴클레오타이드를 서로 비교하려면 약 10¹²쌍의 상호작용이 필요하며 float32 정밀도 기준 어텐션 헤드당 4테라바이트를 넘습니다. 10장의 Enformer처럼 DNA를 128-bp bin으로 영구 압축하면 어텐션 쌍이 128² = 16,384× 줄어들지만 영구적인 풀링은 엑손과 인트론의 경계, 폴리아데닐화 부위(polyadenylation site), single-nucleotide variant (SNV)의 효과를 128-bp 블록 전체로 흐려 놓습니다.

**다중 해상도 U-Net**(multi-resolution U-Net) 하이브리드는 셀프 어텐션을 포기하지 않고도 이 해상도와 문맥 길이의 딜레마를 풀어냅니다. 스트라이드 합성곱(strided convolution) 기반의 다운샘플링(downsampling) 피라미드, 압축된 병목(bottleneck) 트랜스포머, 그리고 **skip connection**(인코더의 특성을 동일 해상도의 디코더 단계로 직접 전달하는 연결)이 결합된 대칭 업샘플링(upsampling) 디코더를 하나로 엮어 유전체 U-Net은 메가염기 규모의 원거리 신호를 통합한 뒤 1-bp 예측을 복원합니다. Borzoi, SegmentNT, AlphaGenome Atlas, SUCCEED, NTv3로 이어지는 발전을 따라가면 U-Net 하이브리드가 왜 현대 염기 해상도 유전체 모델링의 중심축이 되었는지 분명해지며 동시에 입력 창 경계에서의 예측값 변동(window-edge drift), 24-nt 위상 진동(phase oscillation), 다운샘플링 흐림 현상, 바이트 쌍 인코딩(byte-pair encoding, BPE) 붕괴가 풀링 없는 상태 공간 모델(state-space model)이 전면에 나서는 16장의 경계를 어떻게 규정하는지도 드러납니다.

---

## 유전체학에서의 다중 해상도 U-Net 원리

원래 조직 문맥을 유지하면서 세포 경계를 정밀하게 추적하는 2차원 의생명 현미경 영상 분할을 위해 고안된 **U-Net**([Ronneberger, Fischer & Brox 2015, MICCAI](https://doi.org/10.1007/978-3-319-24574-4_28))은 1차원 DNA 서열에 자연스럽게 대응합니다. 유전체 예측 역시 원거리 인핸서와 프로모터의 연결을 포착하는 50-kb에서 1-Mb 시야와 스플라이스 접합부 및 DNase footprint(단백질 결합으로 DNase 절단에서 보호되는 영역)를 식별하는 1-bp 정밀도를 함께 요구하며 유전체 U-Net 하이브리드는 공간 해상도를 따라 "U"자 경로를 그리는 세 단계의 연계 연산으로 계산을 조직합니다(**그림15-1a**).

하강하는 인코더 경로에서 길이 *L*의 염기 해상도 DNA 서열은 원핫(one-hot) 채널이나 학습된 단일 뉴클레오타이드 임베딩 형태로 *S*개의 **다운샘플링** 단계를 거칩니다. 각 단계는 잔차 합성곱(residual convolution)으로 점차 넓은 motif를 추출한 뒤 서열 길이를 절반으로 줄이고 채널 수를 늘리는 stride-2 풀링을 적용합니다. 일곱 단계(*S* = 7)를 거치면 공간 bin 크기가 1 bp → 2 bp → 4 bp → 8 bp → 16 bp → 32 bp → 64 bp → 128 bp로 단계적으로 커집니다. 이때 각 반감 단계가 미세 위치 인덱스를 버리기 전에 인코더는 풀링 직전의 특성 맵(feature map)을 메모리에 저장해 정확한 motif 좌표가 사라지지 않도록 보존합니다.

"U"자의 바닥에는 **병목** 트랜스포머가 자리합니다. 1-Mb 입력(*L* = 1,048,576 bp)에서 일곱 번의 stride-2 단계는 서열 길이를 2⁷ = 128× 압축해 `L / 128 = 8,192`개 토큰(보통 1,536채널)으로 줄여 주며 이차 셀프 어텐션의 쌍 수를 128² = 16,384× 절감합니다. 이어서 회전 위치 임베딩(Rotary Position Embeddings, RoPE)을 갖춘 멀티헤드(multi-head) 또는 멀티쿼리(multi-query) 트랜스포머 층이 원거리 인핸서, 인슐레이터, 프로모터 사이에 조절 신호를 직접 교환합니다.

상승하는 디코더 경로에서는 전치 합성곱(transposed convolution)이나 보간법과 점별 합성곱(pointwise convolution)으로 구현된 *S*개의 대칭 **업샘플링** 단계가 특성 맵의 길이를 늘리면서 공간 해상도를 128 bp → 64 bp → … → 1 bp로 복원합니다. 그러나 단순 업샘플링만으로는 성긴 128-bp 벡터가 계단 모양 블록으로 늘어날 뿐이어서 원거리 인핸서가 프로모터를 활성화한다는 사실은 알아도 어느 한 염기가 canonical `GT` 공여 부위인지는 알지 못합니다. 측면의 **skip connection**이 각 인코더 단계를 동일 해상도의 디코더 단계에 직접 연결하여(**그림15-1a**) 저장해 둔 motif의 세부 위치 및 배열 정보와 메가염기 규모 문맥을 반영한 업샘플링된 신호를 융합함으로써 선명한 1-bp 출력을 복원합니다. 대표적인 네 가지 U-Net 하이브리드가 이 설계 공간을 보여 줍니다(**그림15-1b**). Borzoi는 524 kb 입력에서 업샘플링을 32 bp에서 멈추고 SegmentNT는 6-mer 토큰 위에 2단계 U-Net을 올려 최대 50 kb를 다루며 AlphaGenome과 NTv3는 1 Mb 전체에서 7단계 단일 뉴클레오타이드 피라미드(1 bp → 128 bp → 1 bp)를 완주합니다.

> **[선택 심화: 수학]**
>
> *1차원 유전체 U-Net의 텐서 차원, 병목 압축 및 skip connection 융합*
>
> 길이 `L = 1,048,576` bp(`2^20` bp)인 DNA 서열이 *S*단계 1차원 U-Net(*S* = 7)에 들어가 초기 합성곱 블록(stem)을 거쳐 초기 텐서 `E_0`(크기 `(L, C_0)`)를 만든다고 합시다. 각 stride-2 단계 `s = 1, …, S`는 길이를 절반으로 줄이면서 채널을 넓힙니다.
>
> `L_s = L / 2^s`: `L_0 = 1,048,576` (1 bp) → `L_1 = 524,288` (2 bp) → `L_2 = 262,144` (4 bp) → … → `L_7 = 8,192` (128 bp)
>
> 1-bp 밀집 어텐션(헤드당 `L × L`쌍)과 병목 어텐션(`L_7 × L_7`)을 비교하면 이차 압축 비율이 정확히 계산됩니다.
>
> `Compression ratio = L^2 / (L / 2^S)^2 = (2^S)^2 = 128^2 = 16,384×`
>
> 단정밀도 부동소수점(float32, 점수당 4바이트)에서 어텐션 헤드 하나의 어텐션 점수 행렬 메모리는 1 bp 기준 `1,048,576^2 × 4 ≈ 4.40 TB`에서 128 bp 기준 `8,192^2 × 4 ≈ 268 MB`로 줄어듭니다. 병목 트랜스포머가 출력 `U_S`(크기 `(L_S, C_S)`)를 내놓으면 각 디코더 단계 `s = S − 1, …, 0`은 전치 합성곱(`TransConv`)으로 길이를 두 배로 늘리고 같은 해상도의 인코더 skip connection 텐서 `E_s`를 합칩니다.
>
> `U_s = ConvBlock_s(TransConv_s(U_{s+1}) + W_s E_s)`
>
> 여기서 `W_s`는 채널 차원을 맞추는 1×1 투영(또는 채널 연결(concatenation) 뒤 1×1 융합)이며 최종 텐서 `U_0`는 크기 `(L, C_out)`으로 1-Mb 문맥에 조건화된 1-bp 정밀도를 복원합니다.

아래 애니메이션은 원거리 인핸서가 1-bp 해상도로 표시된 `GT` 스플라이스 공여 부위보다 상류에 놓인 모의 64염기 구간에서 이 순환 과정을 보여 줍니다. 세 번의 stride-2 단계가 64염기를 8개 bin으로 압축하는 동안 미세 특성은 skip connection 경로에 저장되며 병목 어텐션은 이 축소 예시 구간에서 어텐션 쌍을 64× 줄여 실제 128-bp 모델의 16,384× 절감 원리를 반영합니다. 단순 업샘플링만 적용하면 접합부가 8염기 블록으로 번지지만 skip connection 특성을 더하면 정확한 1-bp `GT` 봉우리가 복원되며 화면의 모든 신호는 설명용 모의 값입니다.

<iframe src="../assets/animations/unet-multiscale-dna.html" title="1차원 유전체 U-Net의 다운샘플링, 병목 어텐션 및 skip connection 복원" loading="lazy" style="display:block;width:100%;height:652px;margin:1.5em 0 1em;border:0">

![64염기 예시 구간을 8개 bin으로 압축해 어텐션 쌍을 64배 줄이고 실제 128-bp 모델의 16,384배 절감과 skip connection 기반 1-bp 스플라이스 공여 정밀도 복원을 보여 주는 1차원 유전체 U-Net](../assets/animations/unet-multiscale-dna.png)

</iframe>

![1차원 유전체 U-Net 아키텍처 청사진과 대표 모델 네 종의 다중 해상도 프로필](../assets/figures/ch15_fig01_unet_genomic_hybrids_overview.png)

**그림 15-1. 유전체학의 다중 해상도 U-Net 원리와 네 하이브리드 계열의 아키텍처 프로필.** (a) 1-Mb 단일 뉴클레오타이드 입력(*L* = 1,048,576 bp)을 일곱 개의 stride-2 다운샘플링 단계(1 bp → 128 bp)로 8,192토큰 RoPE 트랜스포머 병목(어텐션 쌍 128² = 16,384× 감소)에 압축한 뒤 skip connection(`+`)을 결합한 일곱 개의 전치 합성곱 업샘플링 단계로 1-bp 트랙을 복원하는 일반 1차원 유전체 U-Net입니다. (b) SegmentNT(3–50 kb 6-mer → 2단계 U-Net → 1-bp 14범주 분할), Borzoi(524 kb → 128-bp 트랜스포머 → 32-bp RNA-seq 디코더), AlphaGenome(1 Mb → 128-bp 트랜스포머 → 1-bp 멀티모달 디코더 및 2차원 접촉), NTv3(1 Mb → 128-bp RoPE 트랜스포머 → 1-bp 사전학습 및 사후학습 디코더)의 해상도 피라미드를 비교합니다.

---

## SegmentNT와 Borzoi: 미세 유전체 구조의 복원

기능 유전체학을 위한 지도학습 모델 Borzoi와 파운데이션 모델 기반 유전체 주석화 모델 SegmentNT라는 두 초기 U-Net 하이브리드는 skip connection 기반 디코더가 미세 유전자 구조를 어떻게 풀어내는지 입증하는 동시에 문맥 길이와 염기 수준 정밀도 사이의 뚜렷한 절충 관계를 드러냈습니다.

10장에서 **Borzoi**의 RNA-seq, CRISPRi, GTEx eQTL 벤치마크를 살펴보았으며([Linder et al. 2025, Nature Genetics](https://doi.org/10.1038/s41588-024-02053-6)) 아키텍처 관점에서 Borzoi는 부분 U-Net 디코더를 도입해 Enformer와 갈라섰습니다. Enformer는 128-bp bin에서 출력을 멈추어 엑손 경계와 절단 부위가 흐려졌습니다. Borzoi는 524,288-bp 입력을 128-bp bin으로 압축해 여덟 개의 트랜스포머 블록을 통과시킨 뒤 skip connection이 결합된 두 단계의 업샘플링(128 bp → 64 bp → 32 bp)을 붙여 32-bp 해상도를 복원했습니다(**그림15-1b**). 이 32-bp 디코더는 연속적인 RNA-seq coverage, alternative splicing, 폴리아데닐화를 단일 모델에 통합했지만 canonical `GT`–`AG` 이염기 서열과 좁은 motif는 여전히 각 32-bp bin 안에서 수십 개의 인접 염기와 한데 묶여 있었습니다.

**SegmentNT**([Almeida et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02881-2))는 유전체 주석화를 **다중 레이블 의미론적 분할**(multi-label semantic segmentation)로 재정식화하여 U-Net 복원을 1-bp 해상도까지 밀어 올렸습니다. 모든 염기에서 14개의 중첩 가능한 유전자 및 조절 범주인 단백질 코딩 유전자, lncRNA, 5′ 비번역 영역(5′ UTR), 3′ UTR, 엑손, 인트론, 스플라이스 수용 부위, 스플라이스 공여 부위, 폴리아데닐화 신호, 조직 간 공통적으로 나타나는(tissue-invariant) 및 조직 특이적(tissue-specific) 프로모터와 인핸서, CTCF 결합 부위에 대해 범주별 독립적인 이진 마스크(binary mask)를 예측합니다. 독립 마스크 덕분에 3′ UTR 엑손 안의 폴리아데닐화 신호나 인트론 내부의 인핸서처럼 같은 좌표에 겹치는 생물학적 주석을 동시에 표현할 수 있습니다.

SegmentNT는 사전학습된 Nucleotide Transformer(NT) 6-mer 인코더 위에 2단계 1차원 U-Net 헤드를 결합합니다(**그림15-1b**). *N*개 뉴클레오타이드를 1,024차원의 비중첩 6-mer 토큰 `L ≈ N / 6`개로 변환하면 skip connection을 갖춘 두 개의 stride-2 블록이 `(L, 1,024) → (L / 2, 2,048) → (L / 4, 4,096) → (L / 2, 2,048) → (L, 6 × 14 × 2)` 경로를 거쳐 각 6-mer를 14범주에 걸친 여섯 개 염기 자리로 풀어냅니다. 스플라이스 부위와 폴리아데닐화 신호는 1,000염기 중 하나보다 드물기 때문에 SegmentNT는 쉽게 분류되는 배경 염기의 손실 기여도를 낮추고 드물게 나타나는 경계 위치에 학습 기울기를 집중시키는 **focal loss**로 end-to-end 학습합니다(Almeida et al. 2025).

RoPE 재조정(rescaling)으로 3 kb(예측 42,000개)와 10 kb(140,000개)를 거쳐 30 kb까지 단계적으로 학습한 30-kb SegmentNT 모델은 추론 시 **50 kb**까지 확장되어 한 번의 순전파(single-pass)에서 1-bp 예측 **700,000개**를 산출했으며 평균 Matthews correlation coefficient (MCC) 0.47로 정점에 달했습니다(30 kb 0.45, 3 kb 0.37; RoPE 재조정 없이 10-kb 체크포인트로 100 kb를 추론하면 0.26에서 0.07로 급락). 3 kb에서 사전학습된 563M 인코더를 동일한 구조의 무작위 초기화 모델로 교체하면 MCC가 0.37에서 0.16으로 크게 감소했고 단독 원핫 U-Net은 0.07–0.11에 머물러 사전학습이 약 2배 높은 MCC와 약 7배 빠른 수렴을 제공함이 확인되었습니다. 동일한 분할 헤드 안에서 다른 백본을 교체해 보니 아키텍처 상보성이 선명히 드러났습니다. SegmentNT(30 kb, MCC 0.45)는 엑손, 인트론, UTR, 스플라이스 부위, 폴리(A) 신호 같은 정확한 염기 위치 예측이 필요한 유전자 구조에서 SegmentEnformer(196 kb, 0.36)와 SegmentBorzoi(524 kb, 0.38)를 앞섰고 반대로 Enformer와 Borzoi는 프로모터, 인핸서, lncRNA, CTCF 부위 같은 원거리 조절 범주에서 우세했습니다. **학습에 사용되지 않은 동식물 20종**(동물 15종, 식물 5종) 평가에서 인간과 동물 5종으로 다종 파인튜닝을 수행하자 학습에서 제외한 동물 10종(인간과 계통적으로 가까운 종 0.64 대 0.62, 먼 종 0.57 대 0.49)과 *Arabidopsis thaliana* 및 *Zea mays*를 포함한 학습에 사용되지 않은 식물 5종(0.45 대 0.34) 모두에서 제로샷(zero-shot) MCC가 상승해 *A. thaliana*를 제외한 모든 종에서 고전적 *ab initio* 예측기 AUGUSTUS를 능가했습니다(Almeida et al. 2025). 다만 2단계 U-Net 아래에 6-mer 토큰을 유지한 설계는 이 장의 후반부에서 다룰 주기적 편향의 씨앗이 되었습니다.

---

## AlphaGenome Atlas와 SUCCEED: 전장 유전체 점수화와 서로 다른 입력 길이 규모 간 전이

7단계 단일 뉴클레오타이드 U-Net(1 bp → 128 bp → 1 bp)을 1-Mb 구간으로 확장하면서 단일 locus 추론을 넘어선 두 가지 새로운 지평이 열렸습니다. 10장에서는 AlphaGenome의 멀티모달 트랙과 2차원 접촉 헤드 및 단일세포 발현 상태를 반영하는 AlphaGenome 2의 feature-wise linear modulation (FiLM) 조건화를 이미 다루었습니다. 여기서는 집단 규모와 서로 다른 입력 길이 규모로 영역을 넓힌 2026년 두 연구인 **AlphaGenome Atlas**의 전장 인간 변이 점수화와 **SUCCEED**의 지도학습 후성유전체 사전학습을 살펴봅니다.

**AlphaGenome Atlas**([Cheng et al. 2026, medRxiv](https://doi.org/10.64898/2026.09.16.26363192))는 hg38 참조 서열에서 가능한 **약 90억 개 SNV**와 gnomAD, UK Biobank, *All of Us*에서 관측된 **1억 개 초과 indel**을 대상으로 전장 유전체 *in silico* mutagenesis (ISM)를 수행해 1-Mb U-Net을 전장 카탈로그로 전환했습니다(변이당 약 27,000개의 실험별 스칼라 예측). 인간 참조 유전체 hg38을 1-Mb 문맥 중앙의 비중첩 128-bp 구간으로 분할해 타일당 최대 384개 치환에 걸쳐 reference 서열에 대한 모델 활성값(reference activation)을 캐시에 저장하고 길이가 변하는 indel에는 입력 위치를 이동시켜 세 차례 추론한 뒤 활성값을 이어 붙이는 활성값 이어 붙이기(activation stitching)를 적용해 좌표 이동 artifact를 제거했습니다. 이러한 멀티모달 변화량을 통합하기 위해 Cheng et al. (2026)은 96개 trinucleotide context와 indel 길이에 맞춰 균형을 잡은 gnomAD v4.1 allele 빈도 대리 레이블(proxy label; FAF95 < 0.001 대 ≥ 0.001)과 염색체 비중복 분할(chromosome-disjoint splits)로 선형 층과 하이퍼네트워크(hypernetwork)를 결합한 **AlphaGenome Variant Impact**(AVI) 앙상블을 학습했습니다. AVI는 AlphaGenome 모달리티 10개 군(ATAC, DNase, ChIP-TF, ChIP-Histone, CAGE, PRO-cap, RNA-seq, 폴리아데닐화, 접촉 지도, 통합 스플라이싱), 단백질 코딩 지표 4개(AlphaMissense 및 loss-of-function 지표 3종), 진화적 보존 트랙 2개(PhastCons 470종, Zoonomia Cactus 241종), indel 유형 지표 2개 등 총 18개 특성을 통합합니다.

변이의 기능적 결과(variant consequence)에 따라 층화한 ClinVar 벤치마크는 AVI의 가장 큰 이득이 어디서 나오는지 분명히 보여 주었습니다(**그림15-2b**). AVI는 **인트론** SNV에서 정밀도-재현율 곡선 아래 면적(area under the precision-recall curve, AUPRC) 0.76으로 GPN-Star-V(0.44)를 크게 앞섰고 **synonymous variant**에서 0.57 대 CADD v1.7 0.35, **3′ UTR** SNV에서 0.50 대 GPN-Star-M 0.18, **단백질 서열을 변화시키는**(protein-altering) SNV에서 0.90 대 GPN-Star-V 0.86을 기록했으며 **5′ UTR** 변이에서만 GPN-Star-V(0.27)가 AVI(0.26)를 근소하게 앞섰습니다. 통합 포화 유전체 편집(saturation genome editing, SGE) 스크리닝에서도 AVI는 SNV에서 CADD v1.7을 앞섰고(0.668 대 0.647) indel을 포함하자 격차를 더 벌렸습니다(0.759 대 0.653).

AVI의 Table S2 특성 제거 실험(feature ablation) 결과(**그림15-2c**)는 U-Net 서열 모델과 진화 유전체학 사이의 필수적인 상보성을 입증합니다. **AlphaGenome 특성만 단독으로** 남기면 네 벤치마크 모두에서 AUPRC가 크게 하락했습니다(ClinVar −54.88%, SGE −47.15%, TraitGym 멘델 형질 −38.95%, TraitGym 복합 형질 −27.73%). 진화적 보존을 제거하면 비코딩 우선순위 결정이 크게 무너졌고(멘델 −37.96%, 복합 −26.25%) 반대로 AlphaGenome 특성을 제거하면 조절 벤치마크가 뚜렷하게 하락했습니다(ncVar −17.61%, 복합 −17.27%, SGE −8.29%). 단백질 특성을 제거하면 코딩 비중이 높은 벤치마크가 손상된 반면(ClinVar −17.27%, SGE −23.76%) 순수 비코딩 점수는 소폭 상승했습니다(복합 +1.13%, 멘델 +0.77%). 염기 해상도 U-Net은 진화적 보존 정보만으로는 포착하기 어려운 스플라이싱 및 *cis*-조절 신호를 제공하지만 최고의 변이 우선순위 결정을 위해서는 계통유전학적 제약(phylogenetic constraint)과 단백질 사전 정보가 여전히 필요합니다.

임상과 바이오뱅크 사례는 그 실질적 가치를 입증했습니다. 유전적 원인이 규명된 GREGoR 희귀질환 사례 112건에서 AVI는 상위 50개 변이 내 재현율(top-50 recall)을 CADD v1.7의 두 배 이상으로 끌어올렸습니다(29.5% 대 12.5%, gnomAD AF < 0.001 기준 74.3% 대 61%). 유전적 원인이 규명되지 않은 proband 한 명에서는 AVI가 *DNM1*의 인트론 깊숙한 곳에서 발생한 *de novo* 치환(`chr9:128225994:G>A`, `c.1335+1605G>A`)을 전장 유전체 1위로 올렸으며(**AVI PHRED 24.7**, 스플라이싱 기여도 69%, splicing attribution) 이 변이가 뇌 특이적 cryptic 스플라이스 수용 부위를 활성화해 엑손 10a에 13개 아미노산을 in-frame으로 덧붙이면서 혈액에서의 발현은 거의 없을 것으로 예측했습니다. 후속 265-nt *DNM1* 미니유전자(minigene) 스크리닝에서 엑손 확장 인트론 변이 12건이 검증되었으며 AVI 스플라이싱 기여도와 AlphaGenome 통합 스플라이싱 모두 AUPRC 0.943에 도달해 SpliceAI(0.940) 및 Pangolin(0.939)과 맞먹었고 CADD v1.7(0.289)과 GPN-Star-V(0.348)를 압도했습니다. UK Biobank 참여자 54,189명의 혈장 단백질 2,028종 분석에서는 Atlas로 선별한 희귀 비코딩 변이들을 묶어 수행한 집합 검정(aggregate test)이 조건부 독립 연관(conditionally independent association)을 22% 늘렸으며 기존 희귀 pQTL로 설명되지 않는 신규 신호의 73%(241건 중 177건)를 발굴했습니다. *PLA2G7* locus에서는 미선별 526개 변이 검정이 연구 전체 유의성 기준(study-wide significance threshold)에 못 미쳤지만(*p* = 1.10 × 10⁻⁸) 상위 1% AVI 필터링이 단 4개 변이로 압축해 강한 burden 연관(β = −1.73 SD, *p* = 1.74 × 10⁻¹³)을 이끌어 내어 33개 변이의 JARVIS 상위 1% 필터(*p* = 3.59 × 10⁻¹¹)를 앞섰으며 그중 15-bp G-풍부 구간 내 추정 SP/KLF motif와 겹치는 SNV 3개가 대식세포 CAGE 활성을 낮추는 것으로 예측된 반면 그 사이에 위치한 4-bp 삽입 변이는 효과가 미미했습니다(Cheng et al. 2026).

이와 나란히 **SUCCEED**([Sun et al. 2026, Nature Communications](https://doi.org/10.1038/s41467-026-73129-6))는 계층적 인코더를 오직 대규모 지도학습 후성유전체 트랙만으로 사전학습했을 때 서로 다른 길이 규모와 3차원 염색질 접힘으로 전이되는지 검증했습니다. SUCCEED는 1차원 초기 합성곱 블록, stride-2 잔차 블록 스택(residual tower), 적응형 풀링(adaptive pooling), RoPE/RMSNorm/SwiGLU grouped-query 트랜스포머로 구성된 인코더를 131,072 bp(128-bp bin) 입력 위에서 **6,389개 인간 ENCODE 트랙**(DNase-seq, ATAC-seq, 전사인자 및 히스톤 ChIP-seq)으로 사전학습한 뒤 모듈형 디코더(modular decoder)와 결합합니다. 131-kb 사전학습 인코더를 **131 kb, 524 kb, 1 Mb, 2 Mb**로 파인튜닝하자 처음부터 학습한 *de novo* 모델보다 높은 성능을 보였으며 더 빠르게 수렴했고 서로 다른 세포 유형 간 후성유전체 예측에서도 EPCOT과 자기지도 DNA 언어 모델을 앞섰습니다(예: K562 H3K27ac 0.81 대 Sei 0.77 및 Enformer 0.75). 20만 read(0.2 million reads) 수준의 적혈구계 세포(erythroid cell) ATAC-seq 데이터에서는 사전학습이 peak calling AUPRC를 두 배 이상 높였고(0.38 대 0.17) 단일세포 scATAC-seq을 약 300세포 수준으로 개선했습니다. **2-Mb 3차원 Hi-C 접촉 예측**(2,097,152-bp 입력)으로 파인튜닝한 SUCCEED는 insulation 점수 상관에서 C.Origami를 크게 앞섰고(10번 염색체 *p* = 8.46 × 10⁻⁵⁷, 15번 염색체 *p* = 1.37 × 10⁻²²) CTCF ChIP-seq 입력 없이 ATAC-seq과 서열만으로도 높은 정확도를 유지했으며 생쥐 배아 Hi-C로도 제로샷 전이되었습니다.

---

## NTv3: 자기지도 사전학습과 다종 사후학습의 통합

수조 개 비레이블 뉴클레오타이드로 사전학습한 자기지도 DNA 언어 모델(13–14장)과 지도학습 서열-기능 모델(Borzoi, AlphaGenome, SUCCEED)은 **NTv3**([Boshar et al. 2025, bioRxiv](https://doi.org/10.64898/2025.12.22.695963))가 두 패러다임을 단일 1-Mb 단일 뉴클레오타이드 U-Net 안에 통합하기 전까지 대체로 별도의 트랙에서 발전했습니다.

NTv3는 **8M**(2층, 차원 256), **100M**(6층, 차원 768), **650M**(12층, 차원 1,536, 헤드 24개) 체크포인트로 확장되며 NT-v1/v2와 SegmentNT의 6-mer 토크나이저를 직접 단일 뉴클레오타이드 입력으로 교체했습니다. 너비 15의 초기 합성곱 블록이 **7단계 잔차 합성곱 다운샘플링**(주 경로 커널 5, 잔차 커널 1, 2× 평균 풀링)으로 이어져 1 Mb(1,048,576 bp)를 128-bp 병목 bin(8,192토큰, 1,536채널)으로 압축합니다. 중앙의 pre-LayerNorm 및 Swish-GLU 기반 **RoPE 트랜스포머** 본체가 메가염기 문맥을 혼합한 뒤 **skip connection을 갖춘 7단계 대칭 전치 합성곱 업샘플링**이 1-bp 정밀도를 복원합니다(**그림15-1b**; **표15-1**). 마스크드 언어 모델링, 종별 기능 트랙, 유전체 주석 헤드가 1-bp 출력에 직접 연결되며 종 정보는 0으로 초기화된 적응형 층 정규화(adaptive layer normalization, AdaLN)와 스케일링된 잔차 경로로 주입됩니다. 네트워크 깊이에 따른 ablation 실험에서는 32-bp 해상도의 잠재 표현을 사용하는 5단계 모델이 마스크 손실은 낮추었지만 훨씬 높은 어텐션 비용 대비 downstream task의 성능 향상이 비슷하거나 소폭에 그쳐 128-bp 해상도의 잠재 표현을 사용하는 7단계 모델이 실용적 최적점으로 확인되었습니다(Boshar et al. 2025).

학습은 연계된 두 단계와 선택적 생성 적응 단계로 진행됩니다. **1단계**(사전학습)에서는 **OpenGenome2의 약 8–9조 뉴클레오타이드**(원본 8.84조, 필터링 후 약 8조)에 걸쳐 단일 뉴클레오타이드 마스크드 언어 모델링을 수행합니다. 먼저 1–8 kb 구간에서 10.5조 토큰을 학습하고(650M 기준 H100 GPU 6,736시간, GPU 32장으로 9일 미만) 이어 약 500억(50B) 토큰 규모의 문맥 확장 단계 일곱 번을 거쳐 창 길이를 16 kb에서 1 Mb까지 두 배씩 늘립니다. **2단계**(사후학습)에서는 100M과 650M 체크포인트를 **24종 15,889개 기능 트랙**에 공동 적응시킵니다. 여기에는 트랙 보유 9종(인간 7,362, 생쥐 2,450, *Drosophila* 180, *Arabidopsis* 1,899, 벼 1,392, 옥수수 921, 밀 776, 콩 590, 목화 319)과 주석 전용 15종, 인간의 유전체 주석 범주 21개와 여러 종에 걸쳐 적용되는 주석 범주 15개가 포함되며 각 창의 중앙 37.5% 구간에서 다항분포 기반 프로파일 형태 손실(multinomial shape loss), Poisson 기반 신호 크기 손실(Poisson scale loss), 주석 예측을 위한 focal loss(focal annotation loss), 마스크드 언어 모델링(masked language modeling, MLM) 손실을 함께 최적화해 16–131 kb(1.2조 토큰)와 1 Mb(540억 토큰)로 학습합니다(Boshar et al. 2025).

포유류와 작물 전반의 벤치마크는 통합 학습이 단일 패러다임 기준 모델을 앞섬을 보여 줍니다(**그림15-2a**). 공유 1-bp 인간 DNase-seq 프로파일에서 사후학습된 NTv3 650M은 피어슨 상관계수(Pearson correlation coefficient, PCC) **0.753**(HepG2)과 **0.755**(IMR-90)에 도달해 염기 해상도 지도학습 모델인 **ChromBPNet**(0.704와 0.717)을 앞섰습니다. 식물 유전체에서는 NTv3 650M(사후학습)이 32 kb에서 **옥수수 발현 R² = 0.75**를 달성해 **AgroNT-1B**(0.54)를 크게 넘어섰으며 8M 사전학습 NTv3조차 6 kb에서 0.57에 도달했고 단백질 존재량(protein abundance) 예측은 262 kb에서 R² = 0.46을 기록했습니다. 524 kb 미만에서 성능이 떨어지는 Borzoi와 달리 NTv3는 8 kb에서 1 Mb까지 안정적으로 유지되고 30-kb 주석화에서 SegmentNT와 AUGUSTUS를 앞서며 사전학습 및 사후학습에 포함되지 않은 assay(PRO-cap, eCLIP, Ribo-seq)의 데이터와 학습에 사용되지 않은 종(토마토, 소)으로도 전이됩니다. 모델의 학습 정보를 분석하는 probing에서는 *HBE1* locus의 HS1–HS5 인핸서의 기능적 충분성에 따른 순위(enhancer-sufficiency hierarchy; HS2 > HS1 > HS4 > HS3 > HS5; Spearman ρ = 0.900, *p* = 0.037)를 복원했고 GTEx 전혈 eQTL에서 병원성과 비병원성 변이를 분리했으며(*p* < 0.001, *n* = 3,792) *APOL4* `rs9610445`에서 RNA-seq 예측 신호가 약 1/16 수준으로 감소하고 스플라이스 공여 부위가 소실되며 약 32 kb 떨어진 어텐션이 변화하는 양상을 포착했습니다(Boshar et al. 2025).

1-bp 마스크 디코더를 보존한 덕분에 **3단계: 제어 가능한 *de novo* 인핸서 생성**도 가능했습니다. Boshar et al. (2025)은 사후학습된 NTv3를 *Drosophila* S2 UMI-STARR-seq 데이터(DSCP와 RpS12 핵심 프로모터에 짝지은 249-bp 후보 요소 242,026개)에서 **마스크드 확산 언어 모델**(Masked Diffusion Language Model, MDLM)로 파인튜닝했습니다. 인핸서 활성을 5분위 그룹(quintile)으로 나누어 AdaLN의 조건으로 사용하고 **classifier-free guidance** (CFG, γ = 2.0, 50회 디노이징 단계, 특이성을 높이기 위한 대체 프로모터 음성 조건화 병행)를 적용하자 BLAST 서열 유사성 분석에서 학습 서열을 단순히 재현한 흔적 없이 자연 GC 및 k-mer 조성을 따르는 합성 인핸서가 생성되었습니다. *Drosophila* S2 세포에서 설계 서열 600종을 wet lab UMI-STARR-seq로 검증한 결과 활성 5분위 그룹 계층화와 평균 프로모터 특이성(promoter specificity) **2.14×**(DSCP) 및 **4.37×**(RpS12)가 확인되어 동일 연산 예산의 DeepSTARR 오라클 선별 무작위 서열을 앞섰습니다. **표15-1**은 다섯 다중 해상도 계열의 핵심 특성을 종합합니다.

![NTv3 다종 사후학습 성능과 AlphaGenome Atlas AVI 변이 벤치마크 및 특성 제거 실험 결과](../assets/figures/ch15_fig02_ntv3_atlas_avi_evaluation.png)

**그림 15-2. 통합 U-Net 사후학습(NTv3)과 전장 유전체 변이 점수화(AlphaGenome Atlas AVI)의 정량 평가.** (a) 사후학습 NTv3 650M 벤치마크(Boshar et al. 2025): 상단, ChromBPNet 대비 1-bp 인간 DNase-seq PCC(HepG2 0.753 대 0.704, IMR-90 0.755 대 0.717); 하단, 옥수수 유전자 발현(32 kb R² = 0.75 대 AgroNT-1B 0.54). (b) 변이의 기능적 결과별 AlphaGenome Atlas AVI 대 최고 대조 모델 ClinVar SNV AUPRC(Cheng et al. 2026): Intronic(0.76 대 GPN-Star-V 0.44), Synonymous(0.57 대 CADD v1.7 0.35), 3′ UTR(0.50 대 GPN-Star-M 0.18), Protein-altering(0.90 대 GPN-Star-V 0.86), 5′ UTR(0.26 대 GPN-Star-V 0.27). (c) 18특성 기준선 대비 AVI Table S2 특성 제거 실험(feature ablation) AUPRC 변화율: AlphaGenome 특성 단독(ClinVar −54.88%, SGE −47.15%, TraitGym 멘델 −38.95%, 복합 −27.73%), 보존 제거(멘델 −37.96%, 복합 −26.25%), AlphaGenome 제거(ncVar −17.61%, 복합 −17.27%, SGE −8.29%), 단백질 제거(복합 +1.13%, 멘델 +0.77%).

**표 15-1. 다중 해상도 U-Net 및 계층적 서열-기능 유전체 아키텍처 비교.**

| 모델 | 입력 토큰화 | 최대 문맥 | 병목 및 출력 해상도 | 학습 패러다임 | 핵심 범위 및 벤치마크 역할 |
|---|---|---|---|---|---|
| SegmentNT (Almeida et al. 2025) | 비중첩 6-mer | 50 kb (30 kb 학습) | 24-nt U-Net 병목 → 1 bp | 사전학습 NT 인코더 + focal loss U-Net 헤드 | 14범주 염기 해상도 분할, 학습에 사용되지 않은 동식물 20종 |
| Borzoi (Linder et al. 2025) | 단일 뉴클레오타이드 원핫 | 524 kb | 128-bp 트랜스포머 → 32 bp | 지도학습 다중 트랙(인간 7,611트랙) | 유전자 전체 길이에 걸친 RNA-seq coverage, 스플라이싱, 폴리아데닐화, eQTL |
| AlphaGenome (Avsec et al. 2026; Cheng et al. 2026) | 단일 뉴클레오타이드 원핫 | 1 Mb | 128-bp 트랜스포머 → 1 bp (+ 2D) | 지도학습 멀티모달 + 교사-학생 증류(teacher–student distillation) | 11개 모달리티 + 2차원 접촉, Atlas 약 90억 SNV / 1억+ indel ISM 및 AVI |
| NTv3 (Boshar et al. 2025) | 단일 뉴클레오타이드 임베딩 | 1 Mb | 128-bp RoPE 트랜스포머 → 1 bp | OpenGenome2 (약 8–9조 nt MLM) + 24종 15,889트랙 사후학습 | 통합 8M–650M U-Net, DNase PCC 0.753/0.755, 옥수수 R² 0.75, MDLM 인핸서 |
| SUCCEED (Sun et al. 2026) | 단일 뉴클레오타이드 원핫 | 131 kb–2 Mb | 128-bp–2,048-bp RoPE 인코더 + 과제 디코더 | 지도학습 후성유전체 사전학습(ENCODE 6,389트랙) | 131 kb–2 Mb 입력 길이 규모 간 전이, ATAC 잡음 제거, 2-Mb 3차원 Hi-C 접촉 |

---

## 유전체 U-Net의 구조적 함정: 경계 편향, 위상 진동 및 토큰화 붕괴

스트라이드 다운샘플링은 메가염기 셀프 어텐션을 계산 가능하게 만들지만 뉴클레오타이드의 상대적 위치가 풀링 경계를 넘으면 모델의 예측이 달라질 수 있습니다. 2025년부터 2026년 사이의 세 건의 독립적인 체계적 검증은 중앙 크롭(central cropping), 오프셋 평균화(offset averaging), 단일 뉴클레오타이드 토큰화를 지키지 않으면 변이 점수를 은밀히 왜곡하는 유전체 U-Net 및 스트라이드 풀링 고유의 구조적 위험을 드러냈습니다(**그림15-3**).

첫째, [Ebbert et al. (2026, Nucleic Acids Research)](https://doi.org/10.1093/nar/gkag704)은 인간 유전자 10개에 걸쳐 2,120,483개 창(최대 24,576 nt, 총 100억 염기 초과)으로 SegmentNT를 체계적으로 검증해 두 가지 광범위한 좌표 편향을 발견했습니다. 24,576-nt *APOE* 창의 중앙에서는 SegmentNT가 canonical 엑손과 인트론을 정교하게 구분했습니다(ROC 곡선 아래 면적, AUROC 0.9990, 정확도 98.3%, 엑손 확률 중앙값 0.993 대 인트론 0.023). 그러나 창 양끝에 가까워지면 **입력 창 경계 불안정성**(window-edge instability)으로 예측 확률의 신뢰성이 저하되며 비대칭 안정화 거리가 나타났습니다. *APOE* 850번 염기(엑손 2)의 6염기 이동 평균은 5′ 시작점에서 0.90 이상에 도달하는 데 **678 nt**(0.95 이상 1,152 nt)가 걸렸고 3′ 끝에서는 0.95 이상으로 안정화되는 데 **2,203 nt**(0.90 이상 78 nt)가 필요했습니다(**그림15-3a**). 따라서 Enformer의 가장자리 절단이나 NTv3의 중앙 37.5% 손실 구간처럼 실무 U-Net 파이프라인은 양끝 경계 예측을 버리고 중앙 크롭만 사용합니다.

안정화된 창 중앙부에서도 Ebbert et al. (2026)은 **24-nt 위상 진동**(phase oscillation)을 밝혀냈습니다(**그림15-3a**). 24,576-nt 입력 창의 위치를 한 염기씩 이동시켜 동일한 *APOE* 850번 염기가 창 내부의 서로 다른 상대적 위치에 놓이도록 하자 인트론 예측 확률이 불과 세 염기 이동 사이에 **7.9%에서 31.0% 범위**까지 반복 진동했고 엑손 확률도 두 염기 이동 사이에 **93.8%에서 97.8% 범위**로 흔들렸습니다. 6염기 간격으로 표집하면 6-mer 내부 위치는 맞춰지지만 4토큰 주기의 파동이 남았고 24염기 간격으로 표집하면 동일한 위상의 위치만 비교하게 되어 관측된 주기성이 완전히 사라졌습니다. **비중첩 6-mer 토큰화**(6 nt)와 **2단계 stride-2 U-Net 풀링**(4×)이 결합하면서 DNA 위에 고정된 **6 × 4 = 24-nt 격자**가 생겨나 10개 유전자에서 시험한 30개 염기 모두에 통계적으로 유의한 위상 진동을 일으켰습니다(분산분석, analysis of variance, ANOVA *p* < 0.001). 오프셋 평균화나 단일 뉴클레오타이드 백본 없이 임의의 창 위치에서 변이를 평가하면 입력 창 내부의 상대 좌표를 24로 나눈 나머지 값(coordinate modulo 24)만으로 점수가 달라질 수 있습니다.

둘째, **ConvNova** ablation 실험([Yu et al. 2025, arXiv](https://doi.org/10.48550/arXiv.2502.18538))은 1-bp 정렬이 보호되지 않으면 스트라이드 다운샘플링 자체만으로도 개별 염기의 위치와 정렬에 민감한 예측 과제가 손상됨을 보여 주었습니다. 매개변수를 1.7M으로 맞춘 모델에서 dilated convolution을 스트라이드 다운샘플링으로 교체하자 H3(81.62 → 65.20), H3K4me1(56.37 → 34.88), H3K9ac(68.98 → 48.81), Promoter All(96.99 → 93.69)이 모두 떨어졌고 **Splice Sites All**은 96.45(dilated convolution)에서 45.65(다운샘플링)로 무너졌습니다(**그림15-3b**). Dilated convolution은 10장의 SpliceAI처럼 끊김 없는 1-bp 격자 위에서 수용장을 넓히지만 충분한 skip connection 복원이 없는 풀링은 canonical `GT`/`AG` 정렬을 흐려 놓습니다.

셋째, 12장에서 별도의 사전학습 대 무작위 초기화 대조 평가를 소개한 [Karpinsky et al. (2026, arXiv)](https://doi.org/10.48550/arXiv.2606.30140)은 28개 GUE 데이터셋 전체에서 합성곱 U-Net과 가변 길이 서브워드의 급격한 충돌을 드러냈습니다(**그림15-3b**). 합성곱 U-Net에서 단일 뉴클레오타이드 입력을 바이트 쌍 인코딩(BPE)으로 바꾸자 28과업 GUE 평균이 **57.82에서 34.45**로 떨어지고 **스플라이스 부위 예측이 86.16에서 22.91**(−63.25)로 붕괴했으며 TATA 프로모터(84.91 → 22.44)와 생쥐 전사인자 결합(59.03 → 23.83)도 급락해 세부 염기 위치에 덜 민감한 바이러스 분류(65.99 → 68.07, +2.08)에서만 소폭 상승했습니다. 고정 stride U-Net 풀링은 인접 토큰 사이의 서열 좌표 간격이 일정하다고 가정하므로 가변 길이 BPE 병합이 풀링 블록 경계 전반의 염기 좌표를 왜곡해 skip connection 정렬을 깨뜨립니다. AlphaGenome과 NTv3 같은 단일 뉴클레오타이드 U-Net은 고정 k-mer 격자와 BPE 좌표 왜곡을 모두 피합니다.

아래 애니메이션은 두 설계 방식을 대조합니다. 전반부에서는 6-mer 토큰과 두 단계의 stride-2 풀링이 창 위에 24-nt 격자를 형성하고 엑손 염기를 오프셋 0에서 23 nt로 옮길 때 SegmentNT의 관측 범위 7.9%–31.0%에 맞춘 모의 24-nt 인트론 진동 곡선이 나타납니다. 후반부에서는 NTv3 같은 단일 뉴클레오타이드 U-Net이 고정 k-mer 격자를 없애고 비레이블 다종 유전체에서 사전학습한 다중 해상도 가중치를 24종 15,889개 기능 트랙에 대한 사후학습에 1-bp 해상도로 직접 적응시킵니다.

<iframe src="../assets/animations/unet-phase-and-posttraining.html" title="SegmentNT의 24-nt 위상 진동과 NTv3 2단계 단일 뉴클레오타이드 U-Net 학습의 대조" loading="lazy" style="display:block;width:100%;height:575px;margin:1.5em 0 1em;border:0">

![SegmentNT의 6-mer 및 4배 U-Net 풀링에서 비롯된 모의 24-nt 위상 진동과 NTv3의 단일 뉴클레오타이드 사전학습 및 24종 15,889트랙 사후학습의 비교](../assets/animations/unet-phase-and-posttraining.png)

</iframe>

![SegmentNT 창 경계 불안정성과 24-nt 위상 진동 및 ConvNova 다운샘플링과 U-Net BPE ablation 비교](../assets/figures/ch15_fig03_unet_phase_oscillation_ablation.png)

**그림 15-3. 유전체 U-Net의 스트라이드 풀링, k-mer 격자 및 BPE 토큰화의 구조적 함정.** (a) 24,576-nt 창에서 *APOE*를 대상으로 한 SegmentNT 체계적 검증(Ebbert et al. 2026): 상단, 입력 창 중앙부의 예측 성능(AUROC 0.9990) 대 *APOE* 850번 염기 안정화에 678–2,203 nt가 필요한 비대칭 경계 구간; 하단, 인트론 확률 7.9%–31.0%와 엑손 확률 93.8%–97.8%를 흔드는 24-nt 위상 진동(6-mer × 4× U-Net = 24 nt). (b) Ablation 덤벨 플롯(dumbbell plot): 상단, dilated convolution(96.45) 대비 스트라이드 다운샘플링(45.65)에서 무너지는 ConvNova 1.7M 스플라이스 부위 점수(Yu et al. 2025); 하단, 단일 뉴클레오타이드 입력 대비 BPE 적용 시 28과업 전체(57.82 → 34.45)와 스플라이스 부위(86.16 → 22.91)가 붕괴하고 바이러스 분류(+2.08)만 상승한 U-Net GUE 결과(Karpinsky et al. 2026).

다중 해상도 U-Net 하이브리드는 128-bp 병목 표현을 사용해 dense attention에서 비교하는 위치 쌍의 수를 16,384배 줄이고 skip connection으로 정확한 염기 좌표를 복원함으로써 1 Mb와 1 bp의 역설을 돌파했습니다. 이 청사진은 Borzoi의 32-bp RNA-seq 트랙, SegmentNT의 종간 분할, AlphaGenome Atlas의 90억(9B) SNV 카탈로그와 *DNM1* 및 *PLA2G7* 발견, SUCCEED의 2-Mb 규모로의 Hi-C 전이, 그리고 NTv3의 통합 사전학습과 24종 사후학습 및 인핸서 확산 생성을 가능하게 했습니다. 그러나 모든 U-Net 하이브리드는 스트라이드 압축을 전제로 병목의 이차 어텐션을 유지하므로 입력 창 경계에서의 예측값 변동, 위상 진동, 풀링 흐림을 막기 위해 단일 뉴클레오타이드 입력, 중앙 크롭, 고성능 skip connection 경로가 필수적입니다. 다운샘플링 병목 자체를 없애려면 이차 셀프 어텐션을 고속 푸리에 변환(Fast Fourier Transform) 기반 long convolution, 선택적 상태 공간 모델, 양방향 역상보 등변 BiMamba 블록, 희소 어텐션 멀티 하이브리드 같은 sub-quadratic 연산자로 대체해 `O(L log L)` 또는 `O(L)` 시간에 단일 뉴클레오타이드 해상도로 최대 1 Mb를 직접 읽어야 하며 이것이 16장의 주제입니다.
