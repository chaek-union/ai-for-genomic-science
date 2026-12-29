# 10장. 유전체학을 위한 트랜스포머 기반 모델

인간 β-globin locus에서 locus control region(LCR, 유전자군의 발현을 조절하는 영역)은 *HBB* 유전자보다 50–60 kb 상류에 놓여 있지만 이 원거리 조절 요소 안의 single-nucleotide variant(단일 뉴클레오타이드 변이, SNV)와 결실(deletion)은 단백질 코딩 엑손(coding exon)을 단 하나도 건드리지 않고 β-글로빈 전사(transcription)를 심각하게 떨어뜨려 베타 지중해빈혈(β-thalassemia)을 일으킵니다. 9장에서 살펴본 convolutional neural network (CNN)은 유효 수용장(effective receptive field)이 수십 킬로염기 안에 묶여 있어 이러한 장거리 조절 관계를 모델링하기 어렵습니다. DeepSEA는 1-kb 서열 구간(window) 안의 국소 염색질(chromatin) 변화만 보고하고 Basenji2는 dilated convolution 블록을 통해 약 32–40 kb에 걸쳐 정보를 전파하므로 그보다 먼 인핸서(enhancer)–프로모터(promoter) 연결에는 닿지 못합니다. 포유류 genome 전반에서 기능을 하는 인핸서(functional enhancer)는 표적 프로모터에서 수십에서 수백 킬로염기 떨어져 작동하는 경우가 흔하며 발생 과정의 인핸서(developmental enhancer)는 1 Mb 넘게 떨어져 작용하기도 합니다. 넓은 유전체 window 전반에서 서열 간 직접 소통을 구현하려는 요구가 유전체학을 원래 기계 번역을 위해 도입된 트랜스포머(transformer) 아키텍처로 이끌었습니다([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762), NeurIPS). 셀프 어텐션(self-attention)은 단일 층 안에서 서열의 모든 위치를 다른 모든 위치와 직접 비교합니다. 국소 motif 추출을 위한 초기 합성곱 블록(convolutional stem)과 트랜스포머 셀프 어텐션을 결합하면서 Enformer(196,608 bp)에서 Borzoi(524 kb)를 거쳐 AlphaGenome(1 Mb)의 메가염기 규모 멀티모달 예측(multimodal prediction)으로 이어지는 급속한 발전이 열렸습니다. 이와 나란히 진행된 벤치마크 연구들은 원거리 인핸서 민감도와 개인 genome 예측의 결정적인 한계를 드러냈습니다. 진정한 어텐션 모델과 나란히 대규모 염색질 서열 분류용 Sei와 10-kb dilated convolution 스플라이싱(splicing) 예측용 SpliceAI 같은 비트랜스포머 서열 아키텍처를 대조해 보면 국소 dilated 모델이 여전히 경쟁력을 유지하는 영역이 분명해지며 조직 정보를 반영하는 tissue-aware 모델과 트랜스포머 기반의 차세대 스플라이싱 모델(Pangolin, AbSplice, SpliceTransformer, SpliceAI2)은 남아 있는 임상 진단 격차를 좁혀 나가고 있습니다.

---

## 장거리 상호작용의 생물학적 역할

진핵생물 genome은 코헤신 압출(cohesin extrusion)과 CTCF 경계 요소(CTCF boundary element)가 조율하는 3차원 염색질 루프와 위상 연관 도메인(topologically associating domain, TAD)으로 접혀 선형 거리로 멀리 떨어진 원거리 인핸서를 표적 유전자 프로모터와 물리적으로 가깝게 끌어당깁니다. 기능적 perturbation(특정 생물학적 요소를 조작해 영향을 평가하는 실험) 지도는 이러한 접촉의 경험적 거리 분포를 보여 줍니다. K562 세포의 CRISPR 간섭(CRISPR interference, CRISPRi) 스크리닝에서 고신뢰 상류 인핸서–유전자 쌍의 인핸서와 전사 시작점(transcription start site, TSS) 사이 거리 중앙값은 24.1 kb로 측정되었습니다([Gasperini et al. 2019](https://doi.org/10.1016/j.cell.2018.11.029)). 상호보완적인 Flow-FISH CRISPRi 벤치마크에서는 기능을 하는 원거리 조절 요소의 84%가 표적 프로모터로부터 100 kb 이내에 놓여 있었습니다([Fulco et al. 2019](https://doi.org/10.1038/s41588-019-0538-0)). 초기 ENCODE 5C 염색체 입체 구조 분석(chromosome conformation analysis)에서도 분석 대상 locus들 전반에서 약 120 kb 상류 쪽으로 치우친 비대칭 염색질 루프 형성 경향이 관찰되었으며([Sanyal et al. 2012](https://doi.org/10.1038/nature11279)) *SHH* 사지 인핸서 같은 대표적인 발생 과정의 인핸서는 약 1 Mb에 걸쳐 작용합니다(**그림10-1**). 장거리 서열 의존성은 pre-mRNA 스플라이싱도 지배합니다. 인간 단백질 코딩 유전자의 길이 중앙값은 약 27 kb(평균 약 66 kb)이며 *DMD*(디스트로핀) 같은 대규모 locus는 79개 엑손에 걸쳐 2.2 Mb에 달합니다. 멘델 유전 질환(Mendelian disorder) 전반에서 병원성 mutation의 약 10–15%가 정상적인 스플라이싱을 교란하며 ClinVar 병원성 인트론(intron) 유전변이(variant) 중에서는 57–64%, 병원성 synonymous variant(아미노산 서열을 바꾸지 않는 변이) 중에서는 56–58%까지 치솟습니다([You et al. 2024](https://doi.org/10.1038/s41467-024-53088-6)). 스플라이스 부위(splice site)의 인식에는 인트론 전반에 수천 염기 떨어져 흩어져 있는 분기점(branchpoint), 스플라이싱 활성 인자(splicing activator)를 동원해 엑손 포함(exon inclusion)을 촉진하는 *cis*-작용 RNA motif인 **엑손 스플라이싱 인핸서**(exonic splicing enhancer, ESE), RNA 결합 단백질(RNA-binding protein)을 통해 비정상적인 exon definition(스플라이싱 과정에서 엑손의 경계를 인식하는 기전)을 억제하는 **인트론 스플라이싱 사일런서**(intronic splicing silencer, ISS), 평소 스플라이소좀(spliceosome)이 무시하지만 유전변이가 활성화하면 비정상 스플라이싱이나 pseudoexon(정상적으로는 인트론에 속하지만 비정상적 스플라이싱으로 mRNA에 포함되는 서열) 포함을 유발할 수 있는 잠재 GT/AG 유사 서열인 경쟁 **cryptic splice site**(정상 조건에서는 거의 사용되지 않지만 변이 등으로 활성화될 수 있는 스플라이스 부위)의 신호가 종합적으로 관여합니다. 따라서 전사와 스플라이싱을 다루는 서열 모델은 1-kb 국소 서열 구간(window)을 훨씬 넘어서는 조절 신호를 종합해야 합니다.

![프로모터에서 24.1 kb, 50–60 kb, 1 Mb 떨어진 인핸서들, 네 모델이 닿는 거리 66, 98, 262, 524 kb의 막대](../assets/figures/ch10_fig01_distances_and_reach.png)

**그림 10-1. 짧은 모델이 닿지 못하는 원거리 인핸서.** 호는 프로모터와 인핸서를 잇습니다. 각각 CRISPRi로 측정한 거리의 중앙값, β-globin locus, *SHH*의 인핸서입니다. 막대는 모델 입력 창의 절반으로, 프로모터에서 한쪽으로 닿는 거리입니다. Basenji2 막대의 연한 부분은 모델이 서열을 읽지만 신호가 프로모터까지 닿지 않는 곳입니다. 거리 축은 로그 눈금입니다.

---

## CNN의 수용장 한계

모든 합성곱 층에는 단일 출력 위치에 영향을 미칠 수 있는 연속 입력 뉴클레오타이드 범위를 규정하는 수용장이 있습니다. 커널(kernel) 너비 *k* = 3, 스트라이드(stride) 1인 표준 합성곱을 쌓으면 1층 뒤 3 bp, 2층 뒤 5 bp, 3층 뒤 7 bp로 층당 (*k* − 1) = 2 bp씩만 수용장이 느리게 늘어납니다. 따라서 pooling이나 dilation 없이 100,000 bp를 포괄하려면 약 50,000개 층이 필요해 기울기 소실(vanishing gradient)과 막대한 메모리 비용으로 학습이 불가능합니다. DeepSEA의 1,000-bp window는 국소 특성을 pooling해 중앙 200-bp bin만 점수화하므로 1-kb 범위 바깥의 조절 서열은 전혀 보지 못합니다. Basenji와 Basenji2는 128× 최대 풀링(max pooling) 다운샘플링(downsampling)과 적층 dilated convolution을 결합해 입력을 131,072 bp로 넓히고 유효 수용장을 약 32–40 kb까지 확장했습니다(9장). 이 범위는 근거리 인핸서와 24.1-kb CRISPRi 중앙값 부근의 많은 상류 쌍을 포착하지만 50–500 kb 떨어진 원거리 인핸서와 메가염기 규모의 발생 루프는 여전히 CNN의 유효 도달 범위 바깥에 남습니다. β-글로빈 유전자군에서 LCR은 *HBB* 프로모터의 50–60 kb 상류에 위치하며 *HBB* 전사를 줄여 베타 지중해빈혈을 일으키는 조절 유전변이를 품고 있습니다. 수용장이 20–35 kb인 합성곱 모델은 LCR의 서열 변화를 *HBB* 전사 시작점으로 직접 전달할 수 없습니다. 2.2-Mb 크기의 *DMD* 유전자에서는 79개 엑손이 수십에서 수백 킬로염기 너비의 인트론으로 나뉘어 있으며 그 안에 엑손 스플라이싱 인핸서, 인트론 스플라이싱 사일런서, cryptic splice site가 산재합니다. 인접 엑손에서 수십 킬로염기 떨어진 deep-intronic(인트론 내부 깊숙한 영역에 위치한) 염기 치환이 짧은 window 필터의 범위 바깥에서 pseudoexon을 활성화하거나 하류 엑손의 exon definition 과정을 바꿀 수 있습니다. 9장의 dilation rate를 두 배씩 증가시키는 방식(*d* = 1, 2, 4, 8 → 3, 7, 15, 31 bp)에 비해 dilation rate의 증가 밑수를 3으로 키워 *d* = 1, 3, 9, 27에서 너비 3 수용장을 3 → 9 → 27 → 81 bp로 넓히는 식으로 dilation rate를 빠르게 증가시키는 방식은 SpliceAI가 보여 주었듯 약 10 kb까지는 잘 작동하지만 dilation 간격이 너무 넓어지면 중간 서열 신호가 희석됩니다. 수백 킬로염기에 걸친 쌍별 소통을 해결하려면 단 한 층 안에서 임의의 유전체 bin이 다른 모든 bin과 직접 상호작용할 수 있는 아키텍처가 필요했습니다.

---

## 유전체 서열을 위한 트랜스포머 아키텍처

기계 번역을 위해 도입된 트랜스포머([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762))는 순차적 순환 연산(sequential recurrence)과 고정 국소 커널을 입력 서열의 모든 위치 쌍에 대한 병렬 셀프 어텐션으로 대체합니다. 자연어에서 셀프 어텐션은 중간의 모든 단어를 거쳐 상태를 전달하지 않고도 긴 삽입절로 떨어진 주어와 동사를 직접 연결합니다. 유전체 DNA에서도 똑같은 연산 덕분에 프로모터 bin이 수십에서 수백 킬로염기 떨어진 인핸서 bin, 스플라이스 접합부(splice junction), CTCF 인슐레이터(insulator)에 한 단계 만에 질의할 수 있습니다. 커널 내부의 상대적 위치마다 동일한 가중치를 적용하는 합성곱 필터와 달리 셀프 어텐션은 각 위치 쌍을 차지하는 서열 특성에 따라 동적 정보 전달 경로를 계산합니다. 각 서열 위치(또는 다운샘플링된 유전체 bin)는 학습된 선형 가중치 행렬(linear weight matrix)에 의해 세 가지 **쿼리–키–값**(Query–Key–Value, QKV) 벡터로 투영됩니다. **쿼리**(Query, *Q*)는 그 위치가 찾는 조절 신호를, **키**(Key, *K*)는 그 위치가 드러내는 조절 기능상의 특성을 인코딩하며 **값**(Value, *V*)은 일치할 때 전달할 수치 특성 표현을 담습니다. 프로모터 TATA 박스(위치 1), 중립 인트론 DNA(neutral intronic DNA, 위치 2), 원거리 GATA 인핸서(위치 3)로 이루어진 단순한 세 위치로 구성된 유전체 영역을 떠올려 봅시다. 위치 1의 쿼리(Q₁)와 모든 키(K₁, K₂, K₃) 사이의 내적(dot product)을 계산하면 중간 거리와 무관하게 모든 위치의 적합도가 동시에 측정됩니다. 이 스케일링 전 내적값을 `1 / √d_k`로 스케일링한 뒤 소프트맥스(softmax) 함수에 통과시키면 적합도 점수가 모든 키에 대한 합이 1이 되는 0 이상 1 이하의 **어텐션 가중치**(attention weight)로 변환됩니다. 예를 들어 프로모터 자신에 0.20, 중립 인트론 DNA에 0.10, 원거리 GATA 인핸서에 0.70이 배정될 수 있습니다. 각 위치의 값 벡터에 어텐션 가중치를 곱해 더하면(0.20 V₁ + 0.10 V₂ + 0.70 V₃) 원거리 인핸서 특성이 직접 반영된 갱신 프로모터 표현이 얻어집니다. 서로 다른 부분공간(subspace)에서 병렬 어텐션 투영을 수행하는 **멀티헤드 셀프 어텐션**(multi-head self-attention)을 실행하면 개별 헤드가 인핸서–프로모터 소통, CTCF 경계의 insulation 효과, 엑손–인트론 조율 같은 서로 다른 유전체 관계에 동시에 특화한 뒤 출력을 이어 붙여 위치별 순전파 신경망(position-wise feedforward network)으로 넘길 수 있습니다.

아래 애니메이션은 β-globin locus에서 두 접근법을 나란히 실행합니다. LCR은 *HBB* 프로모터에서 약 54 kb 떨어져 있습니다. 합성곱 층에서는 각 위치가 이웃만 읽으므로 LCR의 신호가 층마다 옆으로 조금씩만 퍼져 프로모터에 끝내 닿지 못합니다. 반면 어텐션 층에서는 프로모터의 쿼리가 모든 위치의 키와 비교되어 LCR이 가장 큰 가중치를 받고 그 값이 단 한 단계 만에 도착합니다. 따라서 LCR 서열을 뒤섞으면 어텐션 기반 예측만 변합니다. 여기 쓰인 특성과 가중치는 시뮬레이션 값입니다. 인핸서에 도달할 수 있다고 해서 학습된 모델이 이를 반드시 활용한다는 보장은 없으므로 각 예측은 여전히 검증되어야 합니다.

<iframe src="../assets/animations/enhancer-attention.html?v=2" title="β-globin locus를 읽는 합성곱 층과 어텐션 층의 비교" loading="lazy" style="display:block;width:100%;height:611px;margin:1.5em 0 1em;border:0">

![β-globin locus를 읽는 합성곱 층과 어텐션 층의 비교로 어텐션만 54 kb 떨어진 LCR과 HBB 프로모터를 연결함](../assets/animations/enhancer-attention.png)

</iframe>

<iframe src="../assets/interactive/ch10-attention-explorer.html" title="대화형 유전체 셀프 어텐션 행렬 탐색기" loading="lazy" style="display:block;width:100%;height:710px;margin:1.5em 0 1em;border:0">

![GATA와 AP-1 교차 어텐션, 프로모터 TATA–Inr motif 간 연계, CTCF 경계의 insulation 효과를 보여 주는 대화형 20위치 유전체 셀프 어텐션 행렬](../assets/interactive/ch10-attention-explorer.png)

</iframe>

인핸서, 핵심 프로모터(core promoter), CTCF 경계 구성 전반에서 각 쿼리 위치는 20개 키 위치 전체에 걸쳐 합이 1.00이 되도록 소프트맥스 정규화된 어텐션 가중치를 분배합니다. 여기에 상대 거리 감쇠(relative distance decay)를 더하면 Transformer-XL 위치 편향(positional bias)이 모사되어 가까운 짝을 완만하게 선호하면서도 원거리 motif 교차 어텐션(cross-attention)을 유지합니다.

> **[선택 심화: 수학]**
>
> *scaled dot-product attention*
>
> `Attention(Q, K, V) = softmax((Q × K^T) / √d_k) × V`
>
> 여기서 `Q`(크기 `L × d_k`), `K`(크기 `L × d_k`), `V`(크기 `L × d_v`)는 *L*개 서열 bin에 걸친 쿼리, 키, 값 행렬이며 `√d_k`로 나누어 내적 분산을 안정적으로 유지함으로써 소프트맥스 기울기가 포화되지 않도록 합니다.
>
> *멀티헤드 어텐션*
>
> `MultiHead(Q, K, V) = Concat(head_1, …, head_h) × W^O`, 여기서 `head_i = Attention(Q × W_i^Q, K × W_i^K, V × W_i^V)`입니다.
>
> *위치 인코딩*
>
> 위치 정보가 없는 기본 셀프 어텐션은 순열 등변(permutation-equivariant) 성질을 가지므로 입력 서열의 순서 자체를 구별하지 못합니다. 따라서 트랜스포머는 위치 인코딩(positional encoding)으로 위치 정보를 주입합니다. 초기 자연어 처리 트랜스포머는 입력 임베딩(embedding)에 절대 사인–코사인 인코딩을 더했습니다.
>
> `PE(pos, 2i) = sin(pos / 10000^(2i/d))`, `PE(pos, 2i+1) = cos(pos / 10000^(2i/d))`
>
> 유전체 조절은 유전체 window를 어디서 잘라내든 일정하게 유지되는 인핸서와 프로모터 사이의 상대 거리에 좌우됩니다. 따라서 Enformer는 절대 좌표 인덱스와 무관하게 상대 유전체 거리를 보존하고 표준 사인–코사인 인코딩보다 유전체 트랙 전반에서 뛰어난 성능을 내는 192개의 맞춤 기저 함수(basis function: 대칭 및 비대칭 형태의 지수 감쇠인 exponential decay, 중앙 마스크인 central mask, 감마 함수인 gamma function)로 구성된 Transformer-XL **상대 위치 인코딩**(relative positional encoding)을 사용합니다([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x)).

---

## Enformer: 유전자 발현을 위한 하이브리드 CNN–트랜스포머 모델링

약 200,000 bp의 개별 뉴클레오타이드에 직접 이차 복잡도 O(L²) 셀프 어텐션을 적용하면 층당 4 × 10¹⁰개의 쌍별 어텐션 점수가 필요해 GPU 메모리가 부족해집니다. 장거리 서열 정보를 활용하여 유전자 발현과 염색질 특성을 예측하는 하이브리드 CNN–트랜스포머 모델인 **Enformer**([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x))는 초기 합성곱 다운샘플링 블록(convolutional stem)과 깊은 멀티헤드 트랜스포머 블록을 결합해 이 병목을 해결했습니다. 어텐션 풀링(attention pooling)을 갖춘 일곱 개의 합성곱 블록은 단순 최대 풀링보다 motif 위치 정보의 보존 정도를 더 잘 유지하면서 196,608-bp 입력을 128배 축소해 11개 트랜스포머 블록으로 처리 가능한 1,536개 공간 bin(bin당 128 bp, 1,536채널)으로 압축합니다. 각 트랜스포머 블록은 맞춤 지수, 중앙 마스크, 감마 기저 함수를 쓰는 Transformer-XL 상대 위치 인코딩을 갖춘 8개의 병렬 어텐션 헤드를 실행해 거리 의존적 인핸서 감쇠와 DNA 가닥 방향에 따른 비대칭적 효과를 포착합니다. cropping layer는 경계에서 발생하는 인위적 오차(boundary artifact)를 피하기 위해 양쪽 가장자리에서 320개 bin씩을 제거하고 114,688 bp를 포괄하는 중앙 896개 128-bp bin에 걸쳐 정량적 푸아송(Poisson) 예측값을 출력합니다. Basenji2와 마찬가지로 Enformer는 인간(5,313개 트랙: 전사인자 ChIP 2,131개, 히스톤 ChIP 1,860개, DNase/ATAC 684개, CAGE 638개)과 생쥐(1,643개 트랙) genome 데이터를 별도의 종별 출력 헤드(output head)로 공동 학습해 학습 중 조절 서열 다양성을 두 배로 늘렸습니다. 후보 유전변이를 점수화할 때는 해당 변이 위치를 중심으로 구성한 196,608-bp reference allele(참조 서열에 해당하는 allele) 서열과 alternate allele(참조 서열과 다른 allele) 서열을 각각 입력하여 5,313개 인간 트랙의 예측값을 비교함으로써 국소 염색질 변화와 최대 약 100 kb 떨어진 원거리 CAGE 전사 시작점 신호 변화를 함께 정량화합니다. 학습에서 제외한 평가용(held-out) 인간 단백질 코딩 유전자에서 Enformer는 평균 CAGE 유전자 발현 상관계수를 Basenji2의 0.81에서 0.85로 끌어올려 약 0.94인 반복 실험 간 일치도가 제시하는 성능 상한까지 남은 격차의 약 3분의 1을 좁혔으며 히스톤 ChIP, 전사인자(transcription factor, TF) ChIP, chromatin accessibility 트랙 전반에서도 평가 성능을 개선했습니다([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x)). 기울기(gradient) 기반 기여도 분석은 Enformer가 Basenji2보다 약 5배 먼 최대 100 kb 떨어진 프로모터 외부 서열 특성을 활용함을 확인했으며 H3K27ac 및 CRISPRi perturbation 지도와 일치하는 원거리 인핸서와 TAD 경계의 insulation에 관여하는 CTCF 경계 motif를 부각했습니다. 다만 서열 어텐션이 직접적인 물리적 Hi-C 접촉 매핑이나 기능적 perturbation을 대체하지는 못합니다.

<iframe src="../assets/interactive/ch10-enformer-architecture.html" title="대화형 Enformer 196,608-bp 하이브리드 CNN–트랜스포머 아키텍처 탐색기" loading="lazy" style="display:block;width:100%;height:722px;margin:1.5em 0 1em;border:0">

![128× 합성곱 다운샘플링, 11개 트랜스포머 블록, 양쪽 가장자리를 제거해 중앙 896개 bin을 유지하는 cropping 과정, 인간 및 생쥐 이중 출력 헤드를 보여 주는 Enformer 196,608-bp 하이브리드 CNN–트랜스포머 파이프라인](../assets/interactive/ch10-enformer-architecture.png)

</iframe>

Enformer의 다섯 가지 아키텍처 단계를 거치면서 128× 합성곱 다운샘플링은 쌍별 어텐션 상호작용을 16,384× 압축하고 양쪽 가장자리 320개 bin을 제거해 중앙 114,688-bp 예측 구간을 유지하며 인간(5,313개 트랙)과 생쥐(1,643개 트랙)의 분리된 헤드가 염색질과 CAGE 모달리티를 나누어 예측합니다.

---

## Enformer 이후의 서열-기능 모델과 개인 genome 예측의 한계

### Borzoi, AlphaGenome, AlphaGenome 2

2024년에서 2026년 사이의 세 차례 아키텍처 발전은 서열-기능 트랜스포머를 Enformer의 197-kb 입력 문맥 구간(context window), 128-bp bin 해상도, CAGE 전용 발현 출력 너머로 확장했습니다(**그림10-2**). 524-kb CNN–트랜스포머–U-Net 모델인 **Borzoi**([Linder et al. 2025](https://doi.org/10.1038/s41588-024-02053-6))는 8개 트랜스포머 블록을 32-bp 공간 해상도를 복원하는 U-Net 업샘플링(upsampling) 디코더와 결합해 CAGE, DNase, ATAC, ChIP 프로파일과 함께 ENCODE 및 GTEx RNA-seq coverage를 통합한 7,611개 인간 트랙으로 학습했습니다. 유전자 전반에 걸친 RNA-seq coverage를 예측함으로써 Borzoi는 전사 수준, alternative splicing(하나의 유전자에서 서로 다른 엑손 조합으로 여러 mRNA가 생성되는 과정), 선택적 폴리아데닐화(alternative polyadenylation)를 단일 신경망 안에 통합했습니다. Borzoi는 유전자 발현에서 Enformer를 앞섰고(Pearson R = 0.87) CRISPRi 인핸서–유전자 연결을 262 kb까지 확장했으며 fine-mapping된 GTEx eQTL(expression quantitative trait locus, 유전자 발현량과 연관된 locus) 유전변이 분류(AUROC 0.794 대 0.747)와 효과 크기(effect size) 순위 상관(rank correlation, Spearman 0.334 대 0.227; **그림10-3**)을 개선했습니다. 또한 폴리아데닐화 QTL(polyadenylation QTL, paQTL AUPRC 0.64–0.74)과 접합부 인접 sQTL에서도 강한 예측력을 보였으나 조직 간 alternative splicing은 여전히 까다로웠습니다([Linder et al. 2025](https://doi.org/10.1038/s41588-024-02053-6)). **AlphaGenome**([Avsec et al. 2026](https://doi.org/10.1038/s41586-025-10014-0))은 U-Net 인코더–디코더(encoder–decoder), 서열 병렬 트랜스포머 본체(transformer trunk), 전용 2차원 쌍별 접촉 지도 헤드를 결합해 단일 염기쌍 해상도의 진정한 1-Mb 서열-기능 모델링을 달성했습니다(**그림10-2b**). AlphaGenome은 5,930개 인간 트랙과 1,128개 생쥐 트랙 전반에서 RNA-seq, CAGE, PRO-cap, DNase, ATAC, 스플라이스 부위, 스플라이스 부위 사용률, 스플라이스 접합부, 히스톤 ChIP, TF ChIP, 2차원 염색질 접촉 지도의 11개 실험 모달리티를 공동 예측하며 교사-학생 지식 증류(teacher-to-student distillation)를 적용해 1-Mb 멀티모달 유전변이 점수 전체를 H100 GPU에서 1초 이내에 산출합니다. AlphaGenome은 24개 유전체 트랙 벤치마크 중 22개와 26개 유전변이 영향 벤치마크 중 25개에서 최고 정확도를 기록했고 fine-mapping된 GTEx eQTL 효과 방향 예측의 AUROC를 Borzoi의 0.75에서 0.80으로 끌어올렸으며(부호 정확도 90%에서 재현율 41% 대 19%; **그림10-3**) eQTL Spearman 상관을 0.39에서 0.49로 높이고 7개 스플라이싱 벤치마크 중 6개를 선도했습니다. 또한 *TAL1* −7.5 kb(hg38 `chr1:47,239,296:C>ACG`) 같은 체세포 발암성 삽입(somatic oncogenic insertion)을 접근성, 히스톤 표지(histone mark), 전사, 염색질 접촉 전반에서 동시에 규명했습니다([Avsec et al. 2026](https://doi.org/10.1038/s41586-025-10014-0)). 이 설계를 단일세포(single-cell) 상태와 관측되지 않은 세포 상태 및 조건으로 확장한 **AlphaGenome 2**([Gayoso et al. 2026](https://doi.org/10.64898/2026.11.11.765857), preprint)는 scRNA-seq 오토인코더(autoencoder)를 통한 제로샷(zero-shot) 기반 유전자 발현 정보 조건화와 함께 3,977개 단일세포 RNA/ATAC pseudobulk(여러 단일세포의 데이터를 집계한 데이터) 및 CpG 메틸화(CpG methylation)를 통합한 FiLM(Feature-wise Linear Modulation) 조건화 1-Mb U-Net 및 멀티쿼리 RoPE 트랜스포머를 도입했습니다. 이 조건화는 GTEx 조직 간 로그 fold change(배수 변화) 상관을 0.61에서 0.71로 높이고 정밀도(precision) 90%에서의 TenK10K 단일세포 eQTL 재현율(recall)을 16%에서 30%로 끌어올렸으며 ENCODE-rE2G CRISPRi 인핸서–유전자 AUPRC를 전체 거리에서 0.73에서 0.78로, 100–2,500 kb 거리에서 0.48에서 0.62로 높였습니다([Gayoso et al. 2026](https://doi.org/10.64898/2026.11.11.765857)). 그러나 1-Mb 입력 문맥 길이(context length)에서도 단일 window는 *DMD*(79개 엑손, 2.2 Mb; **그림10-2a**) 같은 인간 genome의 대규모 locus 절반도 채 덮지 못하므로 초장거리 유전체 구조는 여전히 단일 순전파(forward pass)의 범위를 넘어섭니다.

![엑손 79개가 있는 DMD 유전자, 27 kb 유전자, 세 입력 창을 한 축척으로 그린 그림과 1,024 bp를 128, 32, 1 bp 구간으로 나타낸 신호](../assets/figures/ch10_fig02_context_and_bins.png)

**그림 10-2. Enformer에서 AlphaGenome으로 갈수록 넓어지는 창과 작아지는 구간.** (a) *DMD* 및 중앙값 길이의 유전자와 같은 축척으로 그린 입력 창입니다. 가장 긴 창도 *DMD*의 절반을 덮지 못합니다. (b) 엑손 세 개에 걸친 RNA coverage를 각 모델의 구간으로 나타냈습니다. 단일 염기에서만 엑손의 경계가 뚜렷합니다. (a)의 엑손 위치는 모식적이며 (b)의 신호는 시뮬레이션입니다.

![발현 변이에 대한 네 가지 지표에서 Enformer와 Borzoi, Borzoi와 AlphaGenome을 비교한 점의 쌍](../assets/figures/ch10_fig03_eqtl_benchmarks.png)

**그림 10-3. 새 모델일수록 정확해지는 발현 변이 예측.** 선은 fine-mapping된 같은 GTEx eQTL로 시험한 두 모델을 잇습니다. Enformer와 Borzoi의 쌍, Borzoi와 AlphaGenome의 쌍은 서로 다른 연구에서 나왔으므로 다른 쌍의 점끼리는 비교할 수 없습니다. 맨 위 줄은 변이가 원인 eQTL인지 짝지은 대조 변이인지를 가려내는 성능입니다. 맨 아래 줄은 부호 정확도 90%에서의 재현율입니다.

### 원거리 인핸서 예측 효과의 감쇠, 세포 유형 특이성 및 개인 genome 예측의 한계

Enformer에서 AlphaGenome으로의 급속한 확장과 동시에 네 건의 벤치마크 연구는 reference genome으로 학습된 서열-발현 모델(sequence-to-expression model)의 깊은 구조적 한계를 드러냈습니다. 첫째, 체계적인 서열 문맥 ablation 실험은 Enformer에서 원거리 인핸서의 예측 효과가 심각하게 감쇠하는 현상을 밝혀냈습니다. Enformer의 유전자 발현 예측 설명력(explained variance, R²) 중 약 3분의 2가 프로모터 주변의 1-kb 서열 window에서 기인하는 반면 196-kb 입력의 원거리 3분의 2는 약 1%만 기여했습니다([Karollus et al. 2023](https://doi.org/10.1186/s13059-023-02899-9); **그림10-4a**). CRISPRi로 검증된 522개 인핸서 전반에서 Enformer의 예측 효과 크기는 대략 1/거리 비율로 감쇠해 실험 측정치인 약 20% 감소에 비해 중앙값 약 4%의 발현 감소만 예측했습니다. 이 편향은 거리가 멀어질수록 실제 인핸서가 인접 서열에서 차지하는 비율이 극도로 작아져 심화하는 인핸서 클래스 불균형(class imbalance)에 뿌리를 두고 있습니다. 둘째, 층화(stratification)된 chromatin accessibility 평가에서는 뚜렷한 세포 유형 특이성 사각지대가 드러났습니다. Enformer의 Pearson R 중앙값은 300개 이상 프로파일에서 널리 공유되는 open chromatin peak의 0.76에서 가장 세포 유형 특이적인 peak의 0.10까지 급락했으며(Sei AUROC도 0.99에서 0.75로, eQTL 효과 방향 AUROC도 0.77에서 0.59로 하락) 바로 이 영역에서 복합 형질의 GWAS 유전력(heritability)이 14–49배의 enrichment를 보였습니다([Kathail et al. 2024](https://doi.org/10.1186/s13059-024-03335-2); **그림10-5**). 셋째, 두 건의 독립적인 개인 genome 벤치마크는 유전자 간 발현량 차이를 예측하는 능력과 유전적 차이에 따른 개인 간 발현량 변화를 예측하는 능력 사이의 극명한 괴리를 드러냈습니다. 839명의 ROSMAP 인간 대뇌 피질 전장 genome과 RNA-seq 쌍을 평가한 결과 Enformer는 유전자 간 상관관계(r = 0.58)는 준수했으나 6,825개 유전자 전반의 개인 간 평균 상관계수는 r = 0.01로 무너졌고 예측 결과가 통계적으로 신뢰할 만한 유전자 598개 중 195개(33%)에서는 부호가 뒤집혔습니다(실제 발현과 역상관). 반면 단순 선형 모델인 PrediXcan은 921개 유전자에서 부호 반전 없이 평균 r = 0.26에 도달했습니다([Sasse et al. 2023](https://doi.org/10.1038/s41588-023-01524-6); **그림10-6**). 421개 Geuvadis 림프아구양 세포주(lymphoblastoid cell line, 3,259개 eGene)에 대한 병행 평가에서도 Enformer, Basenji2, ExPecto, Xpresso 모두 0.32–0.55의 탄탄한 유전자 간 Spearman 상관에도 불구하고 개인 간 상관은 0을 중심으로 대칭적인 양의 꼬리와 음의 꼬리를 보였습니다([Huang et al. 2023](https://doi.org/10.1038/s41588-023-01574-w)). reference genome으로 학습된 모델은 프로모터 인접 발현 변화를 유발하는 SNV가 발현 크기를 바꾼다는 사실은 종종 포착하지만 변화 방향의 부호를 틀리게 부여하는 경우가 많습니다. 행에 유전자를 두고 열에 사람을 둔 발현 표를 떠올려 보겠습니다. 열 하나를 고릅니다. 모델은 한 사람이 만드는 RNA 양에 따라 서로 다른 유전자의 순위를 매길 수 있습니까? 이번에는 행 하나를 고릅니다. 모델은 같은 유전자의 발현량에 따라 사람들의 순위를 매길 수 있습니까? 각 유전자의 평균을 항상 내놓는 예측기는 첫 번째 질문에서는 좋은 성적을 낼 수 있지만 한 행의 모든 사람에게 똑같은 예측을 합니다. 그러면 예측값의 분산이 0이므로 사람 사이 측정값과의 유전자 내 상관(within-gene correlation)은 정의되지 않습니다. 개인 유전체로 Enformer를 미세 조정(fine-tuning)하면 미세 조정에 포함된 유전자에서는 새로운 사람에 대한 예측이 좋아졌습니다. 미세 조정에서 제외된 유전자로는 이 향상이 이어지지 않았습니다([Drusinsky et al. 2026](https://doi.org/10.1186/s13059-025-03926-7), [Rastogi et al. 2026](https://doi.org/10.1186/s13059-026-04091-1), **그림10-7**). 한 연구팀은 개인의 유전체와 발현 자료를 짝지어 Enformer를 미세 조정해 Variformer를 만들었습니다([Drusinsky et al. 2026](https://doi.org/10.1186/s13059-025-03926-7)). 변이의 효과 방향을 확인하려면 한 allele을 다른 allele로 바꿀 때 예측 발현량이 높아지는지 낮아지는지를 봅니다. 그 부호를 유전형과 발현 자료에 맞춘 엘라스틱넷 회귀(elastic net regression)의 계수 부호와 비교합니다. 이 비교에서 기준으로 삼는 값은 통계적으로 추정한 효과입니다. 발현과 noncoding variant의 평가는 무엇을 제외했는지와 목표가 방향 예측인지 크기 예측인지를 밝혀야 합니다([Kathail et al. 2026](https://doi.org/10.1038/s41588-026-02769-7)).

![바깥 부분과 1 kb 프로모터를 표시한 Enformer의 입력 창, 각 부분의 몫, 인핸서를 억제한 뒤의 발현을 나타낸 막대](../assets/figures/ch10_fig04_weak_distant_enhancers.png)

**그림 10-4. 프로모터에 기대고 원거리 인핸서를 과소평가하는 Enformer.** (a) 196 kb 창, 그리고 1 kb 프로모터만으로 얻는 설명력과 양쪽 바깥 부분의 설명력입니다. 가운데 부분의 몫은 표시하지 않았습니다. (b) 검증된 인핸서 522개를 하나씩 억제했을 때 발현 변화의 중앙값입니다. 모델이 예측한 감소는 CRISPRi 측정값보다 훨씬 작습니다.

![공유 피크와 특이적 피크에서 측정하고 예측한 여섯 세포 유형의 접근성, 두 종류의 피크를 비교한 막대 세 쌍](../assets/figures/ch10_fig05_shared_and_specific_peaks.png)

**그림 10-5. 소수의 세포 유형에만 있는 피크에서 떨어지는 정확도.** (a) 한 피크는 모든 세포 유형에서 열려 있고 다른 피크는 세포 유형 4에서만 열려 있습니다. 모델은 공유 피크를 잘 예측하지만 특이적 피크는 모든 세포 유형에 퍼뜨려 예측합니다. (b) 공유 피크와 세포 유형 특이적 피크에서의 정확도입니다. 흰 점선은 무작위 추측 수준인 AUROC 0.5입니다. (a)의 트랙은 시뮬레이션입니다.

![열 하나와 행 하나에 테두리를 두른 유전자와 사람의 표, 각각의 산점도, 195개와 403개로 나뉜 유전자 598개의 띠](../assets/figures/ch10_fig06_across_genes_and_people.png)

**그림 10-6. 유전자의 순위는 맞히지만 사람의 순위는 맞히지 못하는 모델.** (a) 여러 사람(열)에서 여러 유전자(행)의 발현량입니다. 테두리는 한 사람과 한 유전자를 표시합니다. (b) Enformer는 한 사람의 유전자들 사이에서는 순위를 잘 매기지만(r = 0.58) 한 유전자를 두고 사람들 사이에서는 그러지 못합니다(유전자 6,825개의 평균 r = 0.01). (c) 예측이 통계적으로 신뢰할 만한 유전자 598개 가운데 195개는 방향이 틀렸습니다. 표와 점은 시뮬레이션입니다.

![Enformer 60.2%와 Variformer 97.4%의 막대, 미세 조정에 쓴 유전자와 제외한 유전자에서 조정 전후 상관을 나타낸 막대](../assets/figures/ch10_fig07_fine_tuning.png)

**그림 10-7. 새 유전자로는 이어지지 않는 미세 조정의 효과.** (a) elastic net 가중치가 0.05보다 큰 변이 가운데 예측한 부호가 elastic net과 일치한 비율입니다. Variformer(남색)는 Enformer(회색)를 미세 조정한 모델입니다([Drusinsky et al. 2026](https://doi.org/10.1186/s13059-025-03926-7)). elastic net도 유전형과 발현 데이터에서 얻은 통계적 추정값입니다. (b) 다른 연구에서 개인 간 상관의 평균은 미세 조정에 쓴 유전자에서 0.06에서 0.28로 올랐지만 제외한 유전자에서는 오르지 않았습니다([Rastogi et al. 2026](https://doi.org/10.1186/s13059-026-04091-1)). 제외한 유전자는 값 없이 나타냈습니다.

---

## 대조적인 비트랜스포머 조절 모델: Sei

비트랜스포머 이중 경로 잔차(residual) dilated CNN 및 B-스플라인(B-spline) 모델인 **Sei**([Chen et al. 2022](https://doi.org/10.1038/s41588-022-01102-2))는 트랜스포머 블록과 어텐션 층이 전혀 없이도 예측 가능한 방대한 염색질 프로파일의 다양성을 달성하므로 Enformer와 유익한 아키텍처 대조를 이룹니다. Sei는 4,096-bp DNA 입력을 이중 경로 선형 및 비선형 잔차 합성곱 인코더와 잔차 dilated convolution 층에 통과시킨 뒤 어텐션 가중치 없이 공간 특성을 매끄럽게 집약하는 256 × 16 B-스플라인 공간 기저 투영 층과 완전 연결(fully connected) 출력 헤드로 처리합니다. 전사인자 결합 프로파일 9,471개, 히스톤 변형(histone modification) 프로파일 10,064개, chromatin accessibility 프로파일 2,372개를 합친 21,907개 실험 염색질 프로파일에서 학습되어 평균 AUROC 0.972와 AUPRC 0.409에 도달한 Sei는 인간 genome의 97.4% 이상을 덮는 3,000만 개 genome tile(분할된 genome 구간)을 루뱅 군집화(Louvain clustering)하여 수천 개의 상관된 예측을 해석 가능한 40개 서열 클래스(sequence class)로 사상합니다([Chen et al. 2022](https://doi.org/10.1038/s41588-022-01102-2)). 프로모터(P), 인핸서(E1–E12), CTCF, TF, 폴리콤(PC), 이질염색질(heterochromatin, HET), 전사(TN), 저신호(L) 계열로 묶인 Sei의 서열 클래스는 ChromHMM 후성유전체(epigenome) 분할과는 별개로 학습된 서열 문법(sequence grammar)을 직접 요약하는 주석 역할을 합니다. 유전변이 점수화는 reference allele과 alternate allele 사이의 40개 서열 클래스 변화 벡터(shift vector)를 계산해 [Chen et al. 2022](https://doi.org/10.1038/s41588-022-01102-2)의 실제 질환 mutation에서 검증된 간결하고 방향성 있는 조절 요약을 제공합니다. 사지 기형 *SHH* 인핸서 mutation `chr7:156,583,949 G>C`는 E1 인핸서 클래스 점수의 선택적 감소를 유발하고 *XIST* 조절 유전변이 `chrX:73,072,592 G>C`는 CTCF 클래스 점수의 뚜렷한 증가를 보입니다. 마찬가지로 체세포 *TERT* 프로모터 mutation `chr5:1,295,161 T>G`는 강한 프로모터(P) 클래스 점수 증가를 이끌고 적혈구계(erythroid lineage) 관련 변이 *HBM* `chr16:209,709 T>C`는 E12 적아구(erythroblast) 인핸서 클래스 점수 증가를 보입니다. Sei와 Enformer의 비교는 핵심 설계 절충점을 부각합니다. B-스플라인 pooling을 갖춘 간결한 dilated CNN은 낮은 추론 비용(inference cost)으로 21,907개 국소 프로파일에 걸친 폭넓은 후성유전체 적용 범위를 달성하는 반면 하이브리드 트랜스포머는 수백 킬로염기에 걸친 장거리 인핸서–프로모터 소통에 모델의 표현 및 연산 능력을 할당합니다. Sei에는 쿼리–키 경로 지정 층이 없으므로 Sei의 예측을 셀프 어텐션 가중치 탓으로 돌리면 모델의 실제 계산 원리를 잘못 서술하는 셈이 됩니다.

<iframe src="../assets/interactive/ch10-sei-architecture.html" title="대화형 Sei 4,096-bp 비트랜스포머 아키텍처와 40개 서열 클래스 유전변이 탐색기" loading="lazy" style="display:block;width:100%;height:714px;margin:1.5em 0 1em;border:0">

![검증된 SHH, XIST, TERT, HBM의 서열 클래스 점수 변화와 연결된 Sei 4,096-bp 비트랜스포머 이중 경로 dilated CNN 및 B-스플라인 아키텍처](../assets/interactive/ch10-sei-architecture.png)

</iframe>

어텐션이 없는 Sei 아키텍처에서는 256 × 16 B-스플라인 공간 기저 층이 21,907개 염색질 트랙에 걸쳐 국소 dilated 특성을 집약하고 *SHH*, *XIST*, *TERT*, *HBM*의 검증된 질환 mutation을 서열 클래스 계열 전반의 간결한 방향성 변화로 투영합니다.

---

## 스플라이싱 예측: SpliceAI와 차세대 모델

### 정확한 SpliceAI-10k dilated 잔차 아키텍처

pre-mRNA 스플라이싱은 엑손 경계에서 수천 뉴클레오타이드 떨어진 곳에 분포하는 canonical GT–AG 이염기 서열(dinucleotide), 폴리피리미딘 구간(polypyrimidine tract), 분기점, 엑손 스플라이싱 인핸서(ESE), 인트론 스플라이싱 사일런서(ISS)의 안내를 받아 단일 뉴클레오타이드 정밀도로 인트론을 제거하고 엑손을 잇습니다. **SpliceAI**([Jaganathan et al. 2019](https://doi.org/10.1016/j.cell.2018.12.015))는 트랜스포머나 어텐션 층 없이 정교하게 구성된 dilated 잔차 CNN만으로 예측 대상 염기의 양쪽에서 각각 5,000 nt씩, 총 10,000 nt의 주변 pre-mRNA 서열(±5,000 nt)에서 직접 스플라이스 부위를 예측할 수 있음을 입증했습니다. 전체 SpliceAI-10k 모델은 정확히 32개의 dilated convolution 층을 16개 잔차 블록(residual block)으로 조직해 각 4개 블록씩 4단계로 배치하며 각 블록은 32개 필터의 합성곱 층 두 개로 이루어지고 네 번째 블록마다 1×1 스킵 연결이 출력 스트림에 합산됩니다. 1단계는 커널 너비 *W* = 11, dilation rate *AR* = 1인 4개 블록(80 nt 추가), 2단계는 *W* = 11, *AR* = 4인 4개 블록(320 nt 추가), 3단계는 *W* = 21, *AR* = 10인 4개 블록(1,600 nt 추가), 4단계는 *W* = 41, *AR* = 25인 4개 블록(8,000 nt 추가)으로 이루어집니다. 16개 잔차 블록 전체(단계당 4개 블록, 총 8개 합성곱 층)에 걸쳐 수용장 증가분을 합산하면(`∑ 2(W − 1)D = 80 + 320 + 1,600 + 8,000`) 예측 대상 염기를 제외한 양측 주변 서열 길이(flanking context)가 정확히 10,000 nt가 되며 독립적으로 학습된 5개 모델의 앙상블(ensemble)이 예측 분산을 줄입니다. *AR* = 1과 *AR* = 4인 초기 단계는 국소 공여 및 수용 consensus motif, 분기점, ESE를 탐지합니다. *AR* = 10과 *AR* = 25인 깊은 단계는 멀리 떨어진 인트론에 걸친 exon definition을 통합합니다. 출력 헤드는 모든 뉴클레오타이드 위치에서 스플라이스 수용 부위(splice acceptor), 스플라이스 공여 부위(splice donor), 해당 없음이라는 상호 배타적 세 가지 소프트맥스 확률을 내보냅니다.

<iframe src="../assets/interactive/ch10-spliceai-architecture.html" title="대화형 SpliceAI-10k 4단계 dilated 잔차 CNN 아키텍처와 소프트맥스 탐색기" loading="lazy" style="display:block;width:100%;height:966px;margin:1.5em 0 1em;border:0">

![1×1 스킵 연결과 3클래스 소프트맥스 출력으로 주변 서열 범위를 80 nt에서 10,000 nt까지 확장하는 SpliceAI-10k 4단계 dilated 잔차 아키텍처](../assets/interactive/ch10-spliceai-architecture.png)

</iframe>

1단계에서 4단계로 진행하며 SpliceAI-10k의 양측 주변 서열 수용 범위는 엑손과 인트론 전반에서 80 nt, 400 nt, 2,000 nt, 10,000 nt(`±5,000 nt`)로 확장되며 네 번째 잔차 블록마다 합산되는 1×1 스킵 연결이 3클래스 소프트맥스로 들어가 참조 pre-mRNA와 deep-intronic 유전변이 사이의 변화로부터 `P(acceptor)`, `P(donor)`, `P(neither)` 및 네 가지 델타 점수(delta score)를 산출합니다.

### 델타 점수, cryptic splicing 및 현실적 임상 벤치마크

유전변이를 평가하기 위해 SpliceAI는 주변 위치(기본 탐색 범위인 search window ±50 nt, ±500 nt 이상으로 확장 가능)에서 reference allele과 alternate allele을 반영한 서열 각각에 대해 스플라이스 공여 부위 및 수용 부위일 확률을 계산해 수용 부위 소실(`Δ_AL`), 수용 부위 획득(`Δ_AG`), 공여 부위 소실(`Δ_DL`), 공여 부위 획득(`Δ_DG`)의 네 가지 델타 점수를 보고합니다(**그림10-8**). 개발자 경험 기준은 최대 Δ 점수를 고재현율(≥0.2), 표준(≥0.5), 높은 정밀도(≥0.8) 구간으로 나눕니다. SpliceAI를 엄밀히 평가하려면 세 가지 서로 다른 벤치마크 상황을 구분해야 합니다. 학습에서 제외한 평가용 GENCODE 참조 전사산물(1, 3, 5, 7, 9번 염색체의 1,652개 유전자와 14,289개 공여–수용 쌍)에서 SpliceAI-10k는 0.98 AUPRC와 95% top-*k* 정확도(실제 스플라이스 부위 수와 동일한 상위 *k*개 예측 부위를 선택해 정밀도와 재현율이 같아질 때의 정확도)를 달성해 MaxEntScan 같은 국소 motif 도구를 크게 앞섰습니다([Jaganathan et al. 2019](https://doi.org/10.1016/j.cell.2018.12.015)). 그러나 스플라이싱에 대한 유전변이 영향을 예측하는 일은 canonical 참조 접합부를 찾는 것보다 훨씬 어렵습니다. 27,733개 유전변이를 다룬 MFASS 실험 스플라이싱 분석([Chong et al. 2019](https://doi.org/10.1016/j.molcel.2018.10.037))에서 SpliceAI의 AUPRC는 0.47이었습니다([Zeng & Li 2022](https://doi.org/10.1186/s13059-022-02664-4); **그림10-9b**). SpliceAI 연구([Jaganathan et al. 2019](https://doi.org/10.1016/j.cell.2018.12.015))에서는 RNA 측정값으로도 모델의 예측을 평가했습니다. GTEx RNA-seq에서 관찰된 전사체의 30% 이상에 비정상 스플라이싱 산물(aberrant splice isoform)이 나타난 변이만 보면 Δ ≥ 0.5에서 민감도(sensitivity)는 엑손 근처에서 71%였고 인트론 깊은 곳에서는 41%였습니다. 같은 기준값에서 예측된 잠재적 스플라이스 부위에 영향을 주는 변이(cryptic splice variant)의 RNA-seq 확인 비율은 필수 GT 또는 AG 스플라이스 부위를 파괴하는 변이에서 확인된 비율의 약 4분의 3이었습니다. 연구팀은 별도로 자폐 스펙트럼 장애(autism spectrum disorder) 환자 28명 중 21명(75%)의 림프모세포주(lymphoblastoid cell line)에서 예측된 비정상 스플라이싱을 확인했습니다. synonymous variant는 아미노산을 바꾸지 않으면서도 RNA 가공(RNA processing)을 바꿀 수 있습니다. 한 예가 엑손 11의 마지막 뉴클레오타이드를 바꾸는 *CFTR* `c.1584G>A` (`p.Glu528=`)입니다. 한 연구팀은 이 변이를 가진 환자에게서 유래한 오가노이드(organoid)에서 엑손 11이 빠진 전사체를 관찰했습니다([Bampi et al. 2020](https://doi.org/10.3390/life11010014); **그림10-10**). 이 관찰만으로는 이 변이가 환자의 질환을 일으켰다고 확정할 수 없습니다. 사전 계산된 SpliceAI 점수는 VEP 플러그인, dbNSFP 계열 자원, 임상 주석 워크플로를 통해 일상적으로 통합되지만(ClinVar 자체는 모든 항목에 SpliceAI 점수를 기본 저장하지 않습니다) 항상 전사산물 발현, 집단 내 변이 빈도, RNA 근거와 함께 평가해야 합니다.

![스플라이싱 신호를 표시한 pre-mRNA, 그리고 엑손 끝과 cryptic 부위에서 reference allele과 alternate allele의 공여 부위 점수](../assets/figures/ch10_fig08_splice_signals.png)

**그림 10-8. 약해지거나 새로 생기는 스플라이스 부위로 매기는 SpliceAI의 변이 점수.** (a) 스플라이싱을 이끄는 신호로 공여 부위 GT, 분지점 A, 피리미딘 구간, 수용 부위 AG, 엑손 스플라이싱 인핸서(ESE), 인트론 스플라이싱 사일런서(ISS)입니다. (b) 변이(빨간색)가 엑손 끝의 공여 부위 점수를 낮추고 cryptic 부위의 점수를 높입니다. 가장 큰 감소가 공여 부위 소실이고 가장 큰 증가가 공여 부위 획득입니다. 점수는 예시입니다.

![100건 중 12건, 약 36건, 약 60건이 맞은 띠와 SpliceAI 0.47, Pangolin 0.56의 AUPRC 막대](../assets/figures/ch10_fig09_splicing_benchmarks.png)

**그림 10-9. 조직 데이터로 높아지는 스플라이싱 예측의 정밀도.** (a) GTEx에서 재현율이 20%일 때 조직 특이적 비정상 스플라이싱으로 예측한 100건 가운데 맞은 것(초록색)입니다. AbSplice-DNA는 조직마다 쓰는 스플라이스 부위의 지도를 더하고 AbSplice-RNA는 접근 가능한 조직의 RNA-seq까지 더합니다. (b) MFASS 분석의 AUPRC입니다. 다른 시험이므로 (a)의 값과 비교할 수 없습니다.

![엑손 11 끝의 코돈이 GAG 또는 GAA인 CFTR의 엑손 10, 11, 12와 엑손 11이 있거나 없는 mRNA](../assets/figures/ch10_fig10_silent_change_skips_an_exon.png)

**그림 10-10. 엑손을 없앨 수 있는 침묵 변이.** *CFTR*의 변이 `c.1584G>A`는 GAG를 GAA로 바꿉니다. 두 코돈 모두 글루탐산을 뜻하지만 바뀐 염기(빨간색)는 엑손 11의 마지막 염기로 공여 부위 바로 옆에 있습니다. 한 환자에서 얻은 오가노이드에서 엑손 11이 빠진 전사체가 관찰되었습니다. 이 관찰만으로 변이가 질환의 원인이라고 할 수는 없습니다.

아래 애니메이션은 cryptic splice site 활성화를 따라갑니다. SpliceAI는 양쪽 5,000 nt 서열을 바탕으로 pre-mRNA의 모든 위치에 점수를 매깁니다. 인트론 깊숙한 곳에서 단일 C>T 변화가 GC를 GT로 바꾸면 그 위치가 공여 부위로 높은 점수를 받게 됩니다. 그보다 47 nt 앞에 이미 존재하던 AG 역시 수용 부위로 점수가 매겨집니다. 세포가 두 부위를 모두 사용하면 그 사이의 47 nt가 pseudoexon으로 mRNA에 남습니다. 47은 3의 배수가 아니므로 다음 엑손의 해독틀(reading frame)이 밀려 곧바로 종결 코돈(stop codon)에 도달합니다. 서열과 점수는 시뮬레이션 값입니다.

<iframe src="../assets/animations/cryptic-splice-site.html?v=2" title="deep-intronic 유전변이가 공여 부위를 만들어 pseudoexon을 추가하는 과정" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![인트론 깊숙한 곳의 C>T 유전변이가 공여 부위를 생성해 mRNA에 47 nt pseudoexon을 삽입하고 해독틀을 이동시켜 조기 종결 코돈을 만드는 과정](../assets/animations/cryptic-splice-site.png)

</iframe>

### tissue-aware 모델과 트랜스포머 후속 모델: Pangolin, AbSplice, SpliceTransformer, SpliceAI2

2019년 이후 네 가지 주요 스플라이싱 발전은 SpliceAI의 조직 비특이적 스플라이스 부위 분류 출력, 스플라이싱에 영향을 미치는 유전변이 예측의 제한적인 정밀도, 10-kb 입력 문맥 구간(window) 한계를 극복했습니다. **Pangolin**([Zeng & Li 2022](https://doi.org/10.1186/s13059-022-02664-4))은 SpliceAI의 dilated CNN을 네 종 포유류의 네 조직(심장, 간, 뇌, 고환)에 걸쳐 학습하도록 개조해 스플라이스 부위 확률과 정량적 스플라이스 사용률을 함께 예측했습니다. Pangolin은 평가용 염색체(top-1 정확도 79% 대 75%, AUPRC 0.85 대 0.77), 27,733개 유전변이 MFASS 벤치마크(AUPRC 0.56 대 0.47; **그림10-9b**), MaPSy(r = 0.61 대 0.50), ClinVar 확장 스플라이스 영역(0.90 대 0.87)에서 모두 SpliceAI를 앞섰습니다. 49개 조직과 880만 개 희귀 유전변이를 포괄하는 16,213개 GTEx RNA-seq 표본을 벤치마크한 조직 특이적 비정상 스플라이싱 예측기 **AbSplice**([Wagner et al. 2023](https://doi.org/10.1038/s41588-023-01373-3))는 별도의 조정 없이 기본 설정으로 사용한 SpliceAI가 조직 특이적 비정상 스플라이싱에서 재현율 20% 기준 정밀도 12%(AUPRC 5%)에 불과함을 드러냈습니다. SpliceAI 및 MMSplice에 SpliceMap(발현되는 스플라이스 부위와 참조 사용률 `Ψ_ref`의 조직 특이적 목록)을 결합한 AbSplice-DNA는 정밀도를 3배 높였고 임상적으로 접근 가능한 조직의 RNA-seq을 추가한 AbSplice-RNA는 재현율 20%에서 정밀도를 약 60%까지 끌어올렸습니다(**그림10-9a**). 스플라이싱에 진정한 트랜스포머 어텐션을 도입한 **SpliceTransformer**(SpTransformer; [You et al. 2024](https://doi.org/10.1038/s41467-024-53088-6))는 9,000-nt 입력 위에서 CNN 인코더와 8층 Sinkhorn 트랜스포머를 결합해 15개 GTEx 조직의 스플라이스 클래스와 사용률을 예측했습니다(약 85% top-*k* 정확도, 91% AUPRC). 이 연구는 자폐(autism), 조현병(schizophrenia), 양극성 장애(bipolar disorder)에서 뇌 특이적 스플라이싱의 enrichment를 보고했으며 당뇨병성 신증(diabetic nephropathy)에서 신장 RNA-seq 예측 12건 중 10건(83%)을 검증했습니다. 가장 최근의 **SpliceAI2**([Jaganathan et al. 2026](https://doi.org/10.64898/2026.10.08.757673))는 포유류 10종, 314,745개 벌크 RNA-seq 표본, ENCODE 롱리드(long-read) 전사산물로 학습되어 196,608-bp 서열을 읽는 20블록 MetaFormer를 도입했습니다. 이를 통해 147개 RNA 결합 단백질에 조건화된 정량적 스플라이스 부위 사용률, 쌍별 1,024 × 1,024 접합부 행렬, 비터비 복호화(Viterbi-decoded) 전체 전사산물을 예측하며 GTEx sQTL(AUROC 0.76), cryptic GT/AG 스플라이스 부위 활성화(AUPRC 0.77), UK Biobank 혈장 단백질체(plasma proteome, r = −0.504)에서 SpliceAI, Pangolin, AlphaGenome을 모두 앞섰습니다. 모델이 한층 강력해졌는데도 독립적인 임상 검증은 여전히 남아 있는 운영상 주의점을 강조합니다. 최적 SpliceAI 판정 임계값(cutoff)은 개발자 기본값보다 낮은 경우가 많고 엑손 유전변이 예측은 인트론 예측보다 뒤처지며(중앙값 AUPRC 0.419 대 0.773) 유전자의 18.0%에서 표준 주석에 포함되지 않은 alternative splice site를 사용하는 전사산물이 발현됩니다([Smith & Kitzman 2023](https://doi.org/10.1186/s13059-023-03144-z)). 또한 deep-intronic pseudoexon은 기본 50-bp 탐색 범위(search window)에서는 자주 놓치게 됩니다([Pitsava et al. 2025](https://doi.org/10.1016/j.gim.2025.101574)).

---

## 어텐션이 포착하는 조절 패턴과 해석 가능성의 한계

트랜스포머 층 내부의 어텐션 가중치는 각 쿼리 bin이 모든 키 bin으로부터 정보를 얼마나 집약하는지를 0–1 척도로 정량화하므로 장거리 서열 의존성을 시각적으로 점검할 수 있게 합니다. β-globin locus에서 *HBB* 프로모터 bin의 예시 어텐션 프로파일은 국소 영역에 0.15, 약 50 kb 상류의 원거리 LCR에 0.78, 중립 유전자 간 영역(intergenic region)이나 하류 영역에 최소 가중치(0.02–0.05)를 배정하여 LCR을 예측된 프로모터 전사 활성의 주요 서열 동인으로 지목할 수 있습니다. 전장 유전체 분석 전반에서 진정한 트랜스포머 모델 내부의 어텐션과 입력 기울기 기여도(gradient attribution) 패턴은 세 부류의 조절 문법을 포착합니다. Enformer와 Borzoi 같은 전사 트랜스포머에서 어텐션은 CRISPRi perturbation 스크리닝과 일치하는 원거리 인핸서 motif를 부각하고 TAD 경계를 표시하는 CTCF motif를 가로지르는 정보 흐름의 감소를 반영합니다. 어텐션 층이 없는 dilated CNN인 초기 SpliceAI와 달리 SpliceTransformer([You et al. 2024](https://doi.org/10.1038/s41467-024-53088-6))와 AlphaGenome([Avsec et al. 2026](https://doi.org/10.1038/s41586-025-10014-0)) 같은 트랜스포머 기반 스플라이싱 모델에서는 셀프 어텐션이 엑손 인핸서와 인트론 사일런서를 추적하면서 인트론을 가로질러 공여 부위와 수용 부위를 직접 연결합니다. 활성 인핸서 내부에서는 어텐션 헤드가 AP-1과 ETS 같은 협동 전사인자 motif를 짝지어 생화학적으로 규명된 단백질–단백질 결합 관계와 일치하는 패턴을 보입니다. 그러나 시각적 매력에도 불구하고 어텐션 가중치의 크기는 인과적 물리 상호작용의 필요조건도 충분조건도 아닙니다(**그림10-11**). 원거리 서열 bin과 프로모터 bin 사이의 높은 어텐션은 모델이 학습 손실을 줄이려고 그 bin에서 수치 특성을 끌어왔다는 뜻일 뿐이며 실제 염색질 루프 없이도 상관된 서열 조성, 공유 GC 함량, 간접적인 통계적 대리 지표를 반영할 수 있습니다. 반대로 서열 ablation 실험은 Enformer가 그럴듯한 국소 어텐션을 보이면서도 실제 원거리 인핸서 효과 크기를 크게 과소평가할 수 있음을 입증했습니다([Karollus et al. 2023](https://doi.org/10.1186/s13059-023-02899-9)). 잔차 경로와 멀티헤드를 지닌 다층 트랜스포머에서는 모든 층을 거치며 값이 섞이므로 단일 층 어텐션 히트맵(heatmap)만으로는 뉴클레오타이드에서 출력까지의 완전한 인과 경로를 포착하기 어렵습니다. 따라서 엄밀한 유전체 해석 가능성(interpretability)은 어텐션 시각화를 perturbation 기반 기여도 분석인 *in silico* mutagenesis나 기울기 × 입력(gradient × input)과 결합하고 도출된 연결을 Hi-C 접촉, CRISPRi 스크리닝, eQTL colocalization(연관 신호들이 동일한 원인 변이를 공유하는지 평가하는 분석), 환자 RNA-seq으로 검증해야 할 반증 가능한 가설로 다룹니다.

![어텐션 가중치가 0.78과 0.15로 같은 두 locus로, 하나는 물리적 루프가 있고 하나는 없으며 요소를 결실시킨 뒤의 발현이 다른 그림](../assets/figures/ch10_fig11_attention_is_not_contact.png)

**그림 10-11. 물리적 접촉이 있을 때도 없을 때도 같을 수 있는 어텐션.** 가상의 두 locus입니다. 두 곳 모두 프로모터(초록색)가 어텐션의 대부분을 원거리 요소(주황색)에 주고 일부를 가까운 서열에 줍니다. 왼쪽에서는 둘이 맞닿아 있어 그 요소를 결실시키면 발현이 줄어듭니다. 오른쪽에서는 요소의 서열이 프로모터와 비슷할 뿐이어서 결실시켜도 거의 달라지지 않습니다. 어텐션으로는 두 경우를 구별할 수 없지만 perturbation으로는 구별할 수 있습니다.

---

## 사례 연구: Enformer를 이용한 인핸서–프로모터 우선순위화

Enformer의 서열 단독 기여도 점수는 각 locus마다 세포 유형 특이적 Hi-C나 H3K27ac 지도를 새로 만들지 않고도 트랜스포머가 실제 인핸서–유전자 연결을 우선순위화(prioritization)할 수 있는지 검증하는 데 쓰였습니다([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x)). 이 벤치마크는 Flow-FISH 스크리닝([Fulco et al. 2019](https://doi.org/10.1038/s41588-019-0538-0))과 단일세포 RNA-seq 스크리닝([Gasperini et al. 2019](https://doi.org/10.1016/j.cell.2018.11.029))이라는 두 K562 CRISPRi 인핸서 perturbation 데이터셋에 대해 Enformer를 평가하고 서열 단독 기울기 기여도를 실험적 H3K27ac, DNase-seq, Hi-C 접촉 빈도에 의존하는 활동-접촉(Activity-by-Contact, ABC) 모델과 비교했습니다. Enformer는 검증된 CRISPRi 인핸서–유전자 쌍을 미검증 후보보다 훨씬 높은 순위에 배치했고 최대 약 100 kb까지의 거리 구간 전반에서 Basenji2를 앞섰습니다. 근거리에서 중거리 인핸서에서는 서열 단독 기여도가 주석 기반 ABC 점수의 우선순위화 정확도에 근접했습니다. TAD 경계 주변의 어텐션 패턴 역시 서로 마주 보는 방향의 CTCF motif를 가로지르는 정보 흐름의 감쇠를 반영했으며 경쟁하는 프로모터들 사이에 놓인 인핸서의 기여도 가중치는 여러 프로모터에 분산되었으며 이는 인핸서 공유 모델과 일치하는 패턴이었습니다. 후속 서열 ablation 실험은 여기에 필수적인 정량적 단서를 덧붙였습니다([Karollus et al. 2023](https://doi.org/10.1186/s13059-023-02899-9)). Enformer가 근거리 인핸서의 순위는 정확히 매기지만 예측 효과 크기는 거리에 따라 가파르게 감쇠해 검증된 522개 CRISPRi 인핸서에서 실험 측정치인 약 20%에 비해 중앙값 약 4%의 감소만 예측했고 196-kb window의 원거리 3분의 2는 모델이 설명하는 발현 변동의 약 1%만 차지했습니다(**그림10-4**). 262 kb까지 확장한 Borzoi, 1 Mb를 다루는 AlphaGenome, 100–2,500 kb 거리에서 ENCODE-rE2G CRISPRi AUPRC를 0.48에서 0.62로 높인 AlphaGenome 2 같은 최신 멀티모달 모델이 이 거리 감쇠를 부분적으로 줄였지만 서열 단독 인핸서 우선순위화는 여전히 실험적 염색질 접촉이나 perturbation 자료와 결합할 때 가장 좋은 성능을 발휘합니다.

---

## 사례 연구: genome 시퀀싱, SpliceAI, RNA-seq을 이용한 deep-intronic pseudoexon 진단

deep-intronic 스플라이싱 mutation의 실제 임상 진단은 서열 모델의 진단력과 기본 설정에만 의존할 때의 위험을 함께 보여 줍니다. 이전의 유전자 패널이나 exome 시퀀싱으로 진단되지 못한 희귀 멘델 유전 질환 의심 환자 353가족(참여자 754명)의 임상 유전체 코호트에서 숏리드(short-read) genome 시퀀싱과 RNA-seq 및 스플라이싱 분석을 결합하자 canonical 엑손 경계에서 멀리 떨어진 곳에서 비정상적인 pseudoexon을 만드는 진단으로 이어진 deep-intronic 유전변이 다섯 건이 밝혀졌습니다([Pitsava et al. 2025](https://doi.org/10.1016/j.gim.2025.101574)). 젤웨거 스펙트럼 장애(Zellweger spectrum disorder)의 *PEX1*(`c.1359+601A>G`), *ARID1B*(`c.3235+700C>G`), *CRPPA*(`c.789+973C>G`), *DBT*(`c.1282-4218G>A`) 같은 유전자에 걸친 이 검증된 병원성 deep-intronic 유전변이들은 인트론 내부 600 bp에서 4,200 bp 이상 깊이에 놓여 표준 exome capture 대상 영역 바깥에 완전히 벗어나 있었습니다(**그림10-12a**). 각 유전변이는 인접한 cryptic splice site와 짝을 이루는 cryptic 공여 또는 수용 신호를 새로 만들거나 강화함으로써(앞서 모델링한 cryptic splice site 활성화 기전) 성숙 mRNA에 해독틀을 변화시키는 pseudoexon이 포함되도록 유도했습니다. 환자 RNA-seq을 통해 이러한 비정상적인 pseudoexon 포함이 직접 확인되었으며 이는 조기 번역 종결(premature termination)과 기능성 단백질의 소실로 이어지는 것으로 해석되었습니다. 이 코호트는 SpliceAI를 실행하는 임상 생물정보학 워크플로에 중요한 운영상 경고를 남겼습니다. 진단으로 이어진 다섯 건의 deep-intronic pseudoexon 유전변이 모두가 통상적인 높은 신뢰도를 위한 판정 임계값 아래의 "불확정" SpliceAI 델타 점수(수용 부위 획득 0.16–0.43, 공여 부위 획득 0.19–0.55)를 보였으며 ±50-bp 탐색 범위(search window)로 제한된 표준 사전 계산 SpliceAI 표에서는 점수가 0.00 가까이 나와 완전히 놓쳤을 것입니다([Pitsava et al. 2025](https://doi.org/10.1016/j.gim.2025.101574)). 기본 분석에서 놓쳤을 이러한 진단 관련 변이를 생물정보학적 분석으로 찾아내려면 pseudoexon 전체 길이만큼 떨어진 짝 cryptic splice site를 모델이 탐지할 수 있도록 SpliceAI 탐색 범위(search window)를 최소 ±500 bp로 확장하고(**그림10-12b**) 환자의 표현형(phenotype)이 후보 유전자와 관련된 질환의 알려진 임상 표현형과 잘 일치할 때는 중간 점수 유전변이도 유지하며 RNA-seq이나 minigene assay(변이 등의 스플라이싱 영향을 평가하는 실험)로 비정상 스플라이스 접합부를 직접 검증해야 했습니다.

![가장 가까운 엑손에서 601, 700, 973, 4,218 염기 떨어진 변이 네 개, 50 염기와 500 염기의 탐색 범위를 표시한 pseudoexon](../assets/figures/ch10_fig12_deep_intronic_variants.png)

**그림 10-12. 더 넓은 탐색 범위가 필요한 deep-intronic 변이.** (a) 진단된 변이 가운데 네 개와 가장 가까운 엑손 사이의 거리입니다. 가장 가까운 엑손은 모두 왼쪽에 그렸지만 *DBT*에서는 변이의 하류에 있습니다. (b) 변이(빨간색)가 공여 부위(GT)를 만들어 pseudoexon이 생깁니다. 양쪽 50 염기를 탐색하면 짝이 되는 수용 부위(AG)를 놓치고 500 염기를 탐색하면 찾습니다. (b)의 pseudoexon은 예시입니다.

전사 조절과 pre-mRNA 스플라이싱 모두에서 모델 아키텍처를 생물학적 규모 및 검증 문맥에 맞추는 일이 임상적 유용성을 좌우합니다. Enformer에서 Borzoi, AlphaGenome, AlphaGenome 2로 이어진 하이브리드 CNN–트랜스포머는 dilated convolution의 32–40 kb 수용장 한계를 넘어 최대 1 Mb에 걸쳐 원거리 motif, RNA-seq coverage, 스플라이싱, 3차원 접촉을 통합하지만 reference genome으로 학습된 서열 모델은 여전히 원거리 인핸서 예측 효과의 감쇠, 세포 유형 특이적 열린 영역에서의 급격한 성능 저하, 학습에 포함되지 않은 유전자에서의 개인 간 발현 변이 예측 일반화 한계를 지닙니다. 한편 21,907개 국소 염색질 프로파일을 다루는 Sei와 ±5,000-nt pre-mRNA 주변 서열 구간(window)을 다루는 SpliceAI 같은 어텐션 없는 dilated 아키텍처는 간결한 모델로 다양한 국소 특성을 예측하는 능력이나 단일 뉴클레오타이드 스플라이싱 민감도가 필요할 때 여전히 핵심 도구로 쓰이며 tissue-aware 모델과 트랜스포머 후속 모델(Pangolin, AbSplice, SpliceTransformer, SpliceAI2)이 유전변이 영향 예측의 정밀도 격차를 꾸준히 좁히고 있습니다. 접근 가능한 조직의 RNA-seq으로 정밀도를 5배 높인 AbSplice([Wagner et al. 2023](https://doi.org/10.1038/s41588-023-01373-3); **그림10-9a**)와 [Pitsava et al. 2025](https://doi.org/10.1016/j.gim.2025.101574)의 deep-intronic pseudoexon 진단이 입증하듯 서열-기능 모델은 perturbation 지도, 코호트 유전학, 직접 전사체 검증과 결합할 때 가장 높은 진단 가치를 발휘합니다.
