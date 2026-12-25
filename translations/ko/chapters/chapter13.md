# 13장. DNA 토큰화: 단일 뉴클레오타이드, k-mer, BPE와 학습 가능한 표현

인간 genome 하나는 약 32억 염기쌍에 이르고 그중 약 98%가 비코딩(non-coding) 영역이며 개인마다 200개 이상의 세포 유형에서 활성인 수백만 개의 후보 조절 요소에 걸쳐 400만–500만 개의 유전변이를 지닙니다. 어느 single-nucleotide variant (SNV)가 전사 조절을 바꾸는지 판단하려면 각 염기를 국소 서열 문맥 속에서 읽어야 합니다. 똑같은 삼염기 서열 `CAG`라도 프로모터 안에서는 전사인자(transcription factor, TF) 결합 motif의 핵심 서열을 이루고 50 kb 떨어진 원거리 인핸서 안에서는 보조인자를 모집하며 유전자 간 반복 서열 안에서는 중립적으로 놓일 수 있습니다. 전장 유전체 연관 분석(genome-wide association study, GWAS)은 linkage disequilibrium으로 얽힌 수천 개의 상관된 비코딩 변이를 일상적으로 제시합니다. 진화적 보존성 기반 필터링으로 후보 15,000개를 3,000개로 좁히더라도 변이당 미화 500달러로 실험 검증을 수행하면 미화 150만 달러가 들며 그래도 세포 유형 특이적 효과나 발달 시기 특이적 효과는 놓치기 쉽습니다. DNA 언어 모델(DNA language model)은 11장의 트랜스포머와 12장의 자기지도 사전학습 원리를 genome 서열에 직접 적용합니다([Simon, Swanson & Zou 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02354-y); [Consens et al. 2025, Nature Machine Intelligence](https://doi.org/10.1038/s42256-025-01007-9)). 그러나 어텐션 점수, 합성곱, 상태 갱신을 단 한 번이라도 계산하기 전에 모든 모델은 먼저 **DNA 토큰화**(DNA tokenization) 문제, 즉 분절되지 않은 네 종류의 염기로 이루어진 고분자(`A`, `C`, `G`, `T`)를 이산 입력 기호로 바꾸는 과제를 해결해야 합니다([Testagrose et al. 2025, Computational and Structural Biotechnology Journal](https://doi.org/10.1016/j.csbj.2025.07.038); [Veiner et al. 2026, Molecular Systems Biology](https://doi.org/10.1038/s44320-025-00184-4)).

영어 텍스트와 달리 DNA에는 코돈, 스플라이스 접합부(splice junction), 프로모터, 반복 서열을 구분하는 공백이 없습니다. 모든 토크나이저는 서열 압축(더 긴 문맥 길이와 서열 길이의 제곱에 비례하는 낮은 어텐션 연산 비용)과 단일 염기 좌표 정밀도(정확한 SNV 점수화와 스플라이스 경계 정확도) 사이의 균형을 맞춥니다. 이 장에서는 단일 뉴클레오타이드 스트림, 고정 중첩 및 비중첩 k-mer(염기 수준 주변확률 기반 디코딩 포함), 학습 서열 데이터의 빈도 기반 **바이트 쌍 인코딩**(byte-pair encoding, BPE), 그리고 2025–2026년의 학습 가능한, motif 유도형, 패치 기반, 압축 기반 토크나이저까지 다섯 가지 DNA 토큰화 패러다임을 살핀 뒤 통제된 구성 요소 제거 실험(ablation study) 결과를 실용적인 선택 지침으로 종합해 14장부터 17장까지의 모델 아키텍처 논의를 준비합니다.

---

## DNA 토큰화 전략의 분류 체계

Genomic DNA는 중첩된 공간 척도에 걸쳐 조절 신호를 부호화합니다. 2-bp canonical 스플라이스 이염기(`GT`–`AG`), 3-bp 코딩 삼염기, 6–20-bp 전사인자 결합 motif, 핵심 프로모터 요소(`TATAAA`), 폴리(A) 첨가 신호(`AATAAA`), kb 규모의 산재 반복 서열(interspersed repeat)이 공존합니다. 다섯 가지 주요 설계 계열이 원시 뉴클레오타이드 문자열을 이산 토큰으로 분할합니다(**그림13-1a**).

1. **단일 뉴클레오타이드 토큰화**(single-nucleotide tokenization, *k* = 1)는 각 염기를 독립 토큰(4개 염기와 불확정 염기 기호 및 제어 기호)으로 매핑해 전체 토큰 서열의 길이가 가장 길어지는 대신 정확한 1-bp 좌표를 보존합니다.
2. **중첩 k-mer**(overlapping k-mer) 토큰화는 폭 *k*의 구간을 stride 1로 밀며(`ACGTAA`, `CGTAAC`, `GTAACG`, …) 고정된 토큰 분할 경계에 의한 서열 단절 없이 국소 6염기 서열(hexamer)을 포착하지만 내부 염기를 *k*번 반복하고 어휘 크기를 4ᵏ으로 확장합니다(**표13-1**).
3. **비중첩 k-mer**(non-overlapping k-mer) 토큰화는 stride *k*(주로 *k* = 6)로 이동해 길이를 *k*배 압축하고 서열 길이의 제곱에 비례하는 셀프 어텐션 prefill 비용을 최대 *k*²배(6-mer 기준 36×) 줄이지만 indel에 따른 토큰 분할 경계 이동과 토큰 내 염기별 확률 결합 위험이 따르며 최근에는 **염기 수준으로 분해된 지도학습**(factorized nucleotide-level supervision, FNS)으로 이 한계를 해소합니다.
4. **바이트 쌍 인코딩**(byte-pair encoding, BPE)은 서열 데이터에서 자주 인접하는 쌍을 반복 병합해 평균 약 4–9 bp의 가변 길이 서브워드로 변환함으로써 고정 *k*-염기 격자 없이 중첩 중복을 없앱니다.
5. **학습 가능한, motif 유도형, 압축 기반 토크나이저**(learnable, motif-guided, and compression-based tokenizer)는 고정된 토큰 매핑 테이블 대신 선별하고 정리한 조절 motif(DNAMotifTokenizer), 미분 가능한 경계 라우팅(DNAChunker), 국소 토큰 병합(MergeDNA), 고정 16-bp 벡터 패치(GenoJEPA), 롤링 해시 전장 유전체 파싱(PFPTok)을 활용합니다.

다섯 패러다임을 함께 비교하면 압축률과 서열 분할 단위(granularity) 사이의 뚜렷한 절충 경계가 드러납니다(**그림13-1b**). 압축률은 단일 뉴클레오타이드의 1 bp/token에서 450 kb 입력에 대한 Prefix-Free Parsing의 약 9,700 bp/token까지 확장됩니다. 고정 k-mer에서 *k*를 1에서 12로 늘리면 어휘 크기가 4에서 16,777,216으로 불어나(**표13-1**) 대다수 긴 올리고머(oligomer)가 미관측 상태로 남는 반면 과도한 서브워드나 해시 압축은 엑손-인트론 경계를 가로질러 병합하거나 서열이 상당히 달라진 haplotype에서 어휘에 없는 토큰(out-of-vocabulary token, OOV token)을 만들어 낼 수 있습니다.

![다섯 가지 DNA 토큰화 전략과 서열 압축 대 단일 염기 경계 보존 사이의 정량적 절충 관계 개요](../assets/figures/ch13_fig01_tokenization_taxonomy_overview.png)

**그림 13-1. DNA 토큰화 전략의 분류 체계와 압축률 및 서열 분할 단위(granularity) 절충 관계.** (a) 공통 24-bp 유전체 구간을 다섯 가지 주요 DNA 토큰화 계열로 나란히 분할한 도식입니다. 단일 뉴클레오타이드(*k* = 1; GPN-MSA, HyenaDNA, Caduceus, Evo 2, NTv3), 중첩 6-mer(stride 1; DNABERT), 비중첩 6-mer(stride 6과 2026년 FNS 염기 수준 주변확률 기반 디코딩; NT-v2, GENERator-v2, CARBON), 데이터 빈도 기반 BPE(DNABERT-2, GROVER, GENA-LM, DNAGrinder), 그리고 학습 가능한 토크나이저 또는 압축 기반 토크나이저(DNAChunker, MergeDNA, PFPTok)를 대비했습니다. (b) 패러다임별 압축 비율(로그 척도 bp/token, 1 bp/token에서 450 kb ETGP 입력의 PFPTok 약 9,700 bp/token까지)과 단일 염기 좌표 및 스플라이스 경계 보존 사이의 정량적 절충 관계입니다.

**표 13-1. DNA k-mer 어휘 크기, 서열 분할 단위(granularity) 및 계산 자원 요구량(computational footprint)의 확장.**

| 토큰화 단위(*k*-mer 폭) | 어휘 크기(4ᵏ) | 서열 분할 단위(granularity) | 계산 자원 요구량 |
|---|---:|---|---|
| 단일 뉴클레오타이드(*k* = 1) | 4 | 정확한 1-bp 해상도, 경계 이동 없음 | 토큰 서열 가장 김 |
| 3-mer (*k* = 3) | 64 | 코돈 규모, 대다수 TF motif보다 짧음 | 낮음 |
| 6-mer (*k* = 6) | 4,096 | 핵심 6염기 motif 포착 | 중간 |
| 9-mer (*k* = 9) | 262,144 | 희귀 올리고머의 제한적인 관측 범위 | 높음 |
| 12-mer (*k* = 12) | 16,777,216 | 대다수 12-mer 미관측 | 감당 불가 |

---

## 단일 뉴클레오타이드 토큰화와 염기쌍 정밀도

단일 뉴클레오타이드 토큰화(`k = 1`)는 네 가지 canonical 염기(`A`, `C`, `G`, `T`)에 불확정 염기 기호(ambiguity symbol, `N`)와 소수의 제어 토큰(`[PAD]`, `[MASK]`, `[CLS]`, `[SEP]`)만 더해 DNA를 부호화합니다. 어휘 항목이 열 개 안팎에 불과하므로 큰 어휘에서 일부 토큰이 드물게 관측되는 토큰 희소성(token sparsity) 문제가 해소되고 표준 염기 서열(A, C, G, T, N 기준)에서 희귀 haplotype, 체세포 재배열(somatic rearrangement), 미생물 genome까지 `[UNK]` 오류 없이 표현합니다. 초기 트랜스포머는 서열 길이 부담 때문에 문자 단위 입력을 피했지만 GPN과 GPN-MSA(14장), 다중 해상도 U-Net 모델 NTv3(15장), 긴 합성곱과 상태 공간 모델(state-space model) 계열인 HyenaDNA, Caduceus, Evo 1, Evo 2(16장), 인간 pangenome 모델 Genos(17장) 등 다수의 최신 유전체 모델이 다시 1-bp 토큰화로 수렴했습니다.

세 가지 생물학적 강점이 이러한 수렴을 설명합니다. 첫째, 1-bp 토큰화는 변이 상황에서도 염기 수준의 정렬 안정성을 보장합니다. SNV는 이웃 토큰을 건드리지 않고 토큰 하나만 바꾸며 1-bp indel은 양쪽 인접 토큰 자체를 유지한 채 하류 인덱스만 1만큼 이동시킵니다. 둘째, canonical `GT`–`AG` 스플라이스 부위, 인트론 분기점(intronic branchpoint), 개시 코돈(start codon), 전사 개시 부위(transcription start site, TSS)가 엑손-인트론 경계를 가로지르는 여러 염기를 묶은 토큰에 합쳐지지 않고 독립된 위치를 지킵니다. 셋째, 단일 염기는 역상보 변환(뒤집기 시 `A ↔ T`, `C ↔ G`)에서 정확한 대칭을 따르므로 역상보 등변성(reverse-complement equivariance; 16장의 Caduceus) 구현과 깔끔한 양가닥 평균 변이 점수화가 가능합니다.

그 대가는 서열 길이입니다. 이차 `O(L²)` 셀프 어텐션에서 50 kb 구간은 50,000개 토큰과 헤드당 2.5 × 10⁹개 쌍 비교 점수를 요구하며 이는 비중첩 6-mer보다 36× 많은 쌍입니다. 다중 해상도 U-Net 안에서도 단일 염기 입력은 큰 활성값 메모리(activation memory)를 소모합니다. 450 kb 인간 인핸서-표적 유전자 입력에서 NTv3-100M을 파인튜닝하면 패딩된 토큰 450,048개가 생성되어 배치 크기 1에서 최대 VRAM 65.0 GB를 쓰며 그중 약 63 GB가 활성값 메모리입니다([Testagrose et al. 2026, Genome Biology](https://doi.org/10.1186/s13059-026-04363-w)). 또한 개별 염기는 단독으로 최대 2비트 정보만 담으므로 초기 층들이 장거리 조절을 모델링하기 전에 여러 층을 거쳐 국소 motif 표현을 구성해야 합니다. 따라서 단일 뉴클레오타이드 스트림은 합성곱 U-Net 다운샘플링(15장)이나 선형 및 sub-quadratic 연산자(16장)와 결합할 때 가장 큰 효과를 발휘합니다.

---

## 고정 k-mer 토큰화와 염기 수준으로 분해된 지도학습

고정 k-mer 토큰화는 연속된 염기를 균일한 길이의 올리고머로 묶으며 서로 반대되는 연산 및 생물학 병목을 지닌 중첩 방식과 비중첩 방식으로 나뉩니다.

중첩 k-mer 토큰화는 폭 *k*의 구간을 stride 1로 밀어 *L* − *k* + 1개 토큰을 생성하므로 모든 내부 염기가 인접한 *k*개 토큰에 반복 등장합니다. **DNABERT**는 인간 genome의 512토큰 구간에서 중첩 k-mer(*k* = 3, 4, 5 또는 6, 어휘 크기 4ᵏ + 5로 6-mer 기준 4,101개)를 채택했습니다([Ji et al. 2021, Bioinformatics](https://doi.org/10.1093/bioinformatics/btab083)). Stride 1 이동은 고정된 토큰 분할 경계에 의해 국소 서열이 끊기는 문제를 피하지만 중첩 6-mer 하나만 마스킹하면 양옆 이웃(`ACGTAA`와 `GTAACG`가 `CGTAAC`를 자명하게 결정)을 통해 여섯 염기가 모두 누출됩니다. DNABERT는 **연속 구간 마스킹**(contiguous span masking)으로 *k*개의 연속된 중첩 토큰을 함께 숨겨(처음 100,000 단계 동안 토큰의 약 15%, 마지막 20,000 단계는 20%) 인코더가 양쪽 문맥만으로 중심 염기를 추론하도록 이 정보 누출 경로를 차단했습니다(Ji et al. 2021). 그러나 중첩 k-mer는 서열을 전혀 압축하지 못해 512 bp가 여전히 507개 토큰을 만들면서 어휘 크기만 1,000배 키웁니다.

<iframe src="../assets/interactive/ch13-span-masking.html" title="DNABERT 연속 6토큰 구간 마스킹과 단일 토큰 중첩 유출을 비교하는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:484px;margin:1.5em 0 1em;border:0">

![이웃 토큰에서 염기 여섯 개가 모두 노출되는 단일 토큰 중첩 6-mer 마스킹과 중심 뉴클레오타이드를 숨기는 DNABERT 연속 6토큰 구간 마스킹의 대화형 비교](../assets/interactive/ch13-span-masking.png)

</iframe>

단일 토큰 마스킹과 연속 6토큰 구간 마스킹을 대비하면 토큰 중첩에 따른 정보 누출 메커니즘이 분명해집니다. 중첩 6-mer 하나만 마스킹하면 여섯 염기가 인접 토큰에 모두 노출되지만 연속된 중첩 토큰 여섯 개를 함께 마스킹하면 중심 뉴클레오타이드가 완전히 가려집니다.

비중첩 k-mer 토큰화는 stride *k*로 이동해 중복을 없앱니다. **Nucleotide Transformer** v1과 v2(stride 6, 어휘 4,104; NT-v1은 1,000토큰 = 6 kb, NT-v2는 2,048토큰 = 12 kb; [Dalla-Torre et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-024-02523-z))와 자기회귀 모델 **GENERator**([Wu et al. 2025, arXiv](https://doi.org/10.48550/arxiv.2502.07272))가 채택한 비중첩 6-mer는 서열 길이를 6× 줄이고 이차 어텐션 prefill 비용을 최대 36× 낮춥니다. 대신 두 가지 약점이 따릅니다. 첫째는 **토큰 분할 경계 이동 민감성**(frame-shift sensitivity)으로 1-bp indel 하나가 그 뒤의 모든 6-mer 경계(대부분의 토큰 ID 포함)를 이동시킵니다. 둘째는 **토큰 내 염기별 확률 결합**(base-level probability entanglement)으로 표준 4,096범주 교차 엔트로피는 `ATAAGT`를 정답 `GTAAGT`와 비교할 때도 일부 일치에 대한 부분 정답을 인정하지 않고 여섯 염기 모두 틀린 경우와 동일하게 오답 처리하며 1번 자리의 병원성 `G>A` 치환 신호를 인접 다섯 염기와 하나의 확률 안에 뒤섞습니다.

<iframe src="../assets/interactive/ch13-tokenization-explorer.html" title="1-bp indel 토큰 경계 이동 전환 기능을 갖춘 4가지 DNA 토큰화 전략 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:750px;margin:1.5em 0 1em;border:0">

![1-bp 삽입 시 경계 이동 전환 기능으로 단일 뉴클레오타이드, 비중첩 6-mer, 중첩 6-mer, BPE 토큰을 비교하는 대화형 DNA 토큰화 탐색기](../assets/interactive/ch13-tokenization-explorer.png)

</iframe>

네 가지 방식으로 프로모터와 스플라이스 공여부 서열(splice-donor sequence)을 비교하면 경계 이동의 절충 관계가 뚜렷하게 드러납니다. 1-bp 삽입이 일어나면 비중첩 6-mer에서는 그 뒤의 모든 토큰 경계가 어긋나는 반면 단일 뉴클레오타이드 토큰화는 정확한 단일 염기 정렬을 유지합니다.

2026년에 **GENERator-v2**([Qin et al. 2026, bioRxiv](https://doi.org/10.64898/2026.01.27.702015))와 **CARBON**(Ben-Allal et al. 2026)은 **염기 수준으로 분해된 지도학습**(factorized nucleotide-level supervision, FNS)을 통해 6× 압축을 지키면서도 토큰 내 염기별 확률 결합 문제를 해결했습니다. 4,096범주 6-mer 출력 헤드를 그대로 둔 채 FNS는 염기 `b`를 자리 `j`에 지닌 1,024개 토큰 전체에 걸쳐 6-mer 확률을 합산해 염기별 교차 엔트로피(cross-entropy, CE) 기울기를 제공하고 일부 염기만 맞힌 예측도 학습에 반영(partial credit)합니다. GENERator-v2는 FNS에 *k*개 오프셋 전체를 순회하는 토큰 분할 시작 위치를 바꾸는 데이터 증강(phase-shift augmentation)과 약 1:5 **유전자 중심 압축**(gene-centric compression, GCP; 98 kb 문맥에서 RefSeq에 주석된 유전자와 조절 구간을 유지)을 결합했습니다. 추론 단계에서 주변확률 기반 디코딩(marginal decoding)을 적용하면 이미 사전학습된 NT-multi-2.5B의 ClinVar AUPRC조차 0.535에서 0.630으로 상승하며 GENERator-v2-3B는 절반의 매개변수로 단일 뉴클레오타이드 모델 Evo 2-7B와 동등한 ClinVar 0.942 AUPRC를 달성합니다(Qin et al. 2026; 17장). CARBON은 Llama 3 백본(3B와 8B, 추론 시 786 kb 도달)에 **단계적 CE → FNS** 일정을 적용해 처음 100B 토큰 동안 표준 6-mer 교차 엔트로피로 토큰 내부 염기 간 의존관계를 먼저 학습한 뒤 FNS로 전환함으로써 처음부터 FNS만 쓸 때 나타나는 토큰 내부 염기 간 결합 의존성 학습의 약화 없이 세밀한 염기 수준 기울기를 얻었습니다(Ben-Allal et al. 2026).

> **[선택 심화: 수학]**
>
> *염기 수준으로 분해된 지도학습(FNS)과 주변확률 기반 변이 디코딩(marginal variant decoding)*
>
> 비중첩 *k*-mer 어휘 `V = {A, C, G, T}^k`(`|V| = 4,096`, `k = 6` 기준)에서 모델은 로짓 `z ∈ R^|V|`과 확률 `p(v) = softmax(z)_v`을 출력합니다. 토큰 내부 자리 `j ∈ {1, …, k}`와 염기 `b ∈ {A, C, G, T}`에 대해 FNS는 전체 *k*-mer 어휘 가운데 `4^(k−1)`개 토큰(`1,024`개 6-mer, `k = 6` 기준)에 해당하는, 염기 `b`를 위치 `j`에 지닌 모든 토큰의 확률을 합산합니다.
>
> `P(b_j) = ∑_{v: v_j = b} p(v)`
>
> 정답 *k*-mer `y = (y_1, …, y_k)`가 주어지면 학습은 모든 자리에 걸친 염기별 음의 로그 우도 합 `L_FNS = −∑_{j=1}^k log P(y_j)`을 최소화합니다. 추론 시 치환 `ref → alt`을 자리 `j`에서 점수화할 때도 같은 주변확률을 써서 단일 염기 확률을 나머지 *k* − 1개 이웃 자리와 분리합니다(`LLR_j = log P(alt_j) − log P(ref_j)`).

<iframe src="../assets/animations/fns-marginal-decoding.html" title="6-mer 확률을 단일 염기 해상도로 주변화하는 염기 수준으로 분해된 지도학습(FNS)" loading="lazy" style="display:block;width:100%;height:591px;margin:1.5em 0 1em;border:0">

![스플라이스 공여 6-mer의 비중첩 확률 분포를 단일 염기 확률과 로그 우도비로 주변화해 산출하는 염기 수준으로 분해된 지도학습 개념도](../assets/animations/fns-marginal-decoding.png)

</iframe>

이 18-bp 예시 엑손-인트론 경계 서열에서 단일 뉴클레오타이드 토큰화는 13번 위치의 스플라이스 공여 `G`를 독립시키지만 비중첩 6-mer는 이를 자리 `j = 1`에 해당하는 `GTAAGT` 토큰 안에 묶습니다. 표준 6-mer 소프트맥스는 1번 자리의 `G>A` 치환 신호를 인접한 인트론 다섯 염기와 하나의 로짓 안에 뒤섞습니다. 예시 6-mer 확률 분포에서 `j = 1`에 각 염기를 지닌 모든 6-mer 확률을 합산하면 6× 압축을 유지하면서도 깔끔한 4염기 주변확률(marginal probability) 분포와 단일 염기 로그 우도비(log-likelihood ratio, LLR)를 산출할 수 있습니다.

---

## 바이트 쌍 인코딩과 서브워드 DNA 어휘

중첩 k-mer의 중복과 비중첩 k-mer의 경직된 stride-*k* 격자를 모두 피하기 위해 후속 인코더들은 11장에서 다룬 **바이트 쌍 인코딩**(byte-pair encoding, BPE)을 도입했습니다. 단일 뉴클레오타이드(`A`, `C`, `G`, `T`, `N`)에서 출발해 BPE는 유전체 데이터에서 인접한 토큰 쌍의 빈도를 세고 가장 자주 나오는 쌍을 새 어휘 기호로 병합하는 과정을 목표 어휘 크기에 이를 때까지 반복합니다. 자주 나타나는 올리고머와 반복 부분서열은 하나의 다염기 토큰으로 합쳐져 보통 DNA를 4×에서 6×(토큰당 약 5 bp) 압축하며 희귀 서열은 `[UNK]` 오류 없이 더 짧은 서브워드로 분해됩니다.

<iframe src="../assets/animations/dna-tokens.html" title="같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교](../assets/animations/dna-tokens.png)

</iframe>

이 애니메이션은 24염기 서열 하나를 두 방식으로 자릅니다. 6-mer 서열 구간은 모든 위치에서 토큰 하나를 만들므로 대다수 염기가 여섯 토큰에 반복됩니다. BPE는 단일 염기에서 출발해 모의 서열 12개에서 가장 자주 함께 나오는 인접 토큰 쌍을 세어 병합한 뒤 다시 셉니다. 이 서열들에 여러 번 배치된 `ACGTAA`가 하나의 토큰이 되면서 24염기를 표현하는 데 19개 대신 10개 토큰만 필요합니다.

네 개의 주요 인코더 계열이 BPE 어휘 크기와 토큰 빈도 분포의 균형이 유전체 모델에 미치는 영향을 검증했습니다. **DNABERT-2**는 135종(324.9억 염기)에서 학습한 4,096토큰 BPE 어휘로 중첩 6-mer를 대체해 연산량을 3–4× 줄였습니다([Zhou et al. 2024, ICLR](https://arxiv.org/abs/2306.15006)). 토큰 빈도 분포의 편향을 완화하기 위해 **GROVER**는 인간 genome(hg19)에 맞춘 균형 잡힌 601토큰 BPE 어휘(토큰당 약 4.1 bp, 510토큰 구간 약 2.1 kb)를 조율했습니다([Sanabria et al. 2024, Nature Machine Intelligence](https://doi.org/10.1038/s42256-024-00872-0)). 동시에 GROVER는 핵심 대조 실험을 보고했습니다. GROVER 토큰 위에 단순 TF-IDF bag-of-tokens 분류기만 얹어도 Nucleotide Transformer 프로모터 분류에서 이미 87% MCC를 기록하므로 조절 서열 문법(regulatory syntax)을 직접 검증하지 않으면 토큰 빈도 분포만으로 벤치마크 점수의 상당 부분이 설명될 수 있음을 보여 주었습니다. 반대 방향으로 어휘를 확장한 **GENA-LM**은 T2T-CHM13, 1000 Genomes 변이, 다종 genome으로 32,000토큰 BPE 어휘(토큰당 약 9 bp, 4.5–36 kb 구간)를 구축했고([Fishman et al. 2024, Nucleic Acids Research](https://doi.org/10.1093/nar/gkae1310)) **DNAGrinder**는 반복 서열을 필터링하고 유전변이로 데이터 증강을 수행한 12 kb 서열 구간에 메모리 효율형 ME-BPE(4,096토큰, 토큰당 약 5 bp)를 적용했습니다([Zhao et al. 2024, arXiv](https://arxiv.org/abs/2409.15697); 14장).

2024년부터 2026년 사이의 체계적 검증 연구는 정적 빈도 기반 DNA BPE의 세 가지 근본 결함을 드러냈습니다. 첫째, 통계적 병합은 생물학적 motif와 거의 일치하지 않습니다. DNABERT-2의 4,096개 BPE 토큰 가운데 JASPAR 2024 CORE 척추동물 결합 부위와 대응하는 비율은 1.54%에 불과합니다([Lindsey et al. 2025, Bioinformatics](https://doi.org/10.1093/bioinformatics/btaf456)). 둘째, BPE 어휘 크기를 키워도 성능 개선 폭이 감소합니다. 어휘 크기를 1,024, 2,048, 4,096토큰으로 단계적으로 늘린 비교 실험에서 어휘들은 포함 관계를 이루는 반면 새로 추가된 토큰은 섀넌 엔트로피가 유의하게 높아지며(Wilcoxon 검정) downstream task에서 간결한 1,024토큰 모델을 앞서지 못했습니다(Zhou et al. 2025). 셋째, 국소 문맥을 보지 않는 전역 병합은 canonical `CAG|GT` 스플라이스 경계를 가로질러 한 토큰으로 합치고 1-bp 치환이나 indel 뒤에 예측 불가능하게 쪼개지며 `(CAG)₁₀` 같은 tandem repeat 구간을 비정상적인 초대형 토큰으로 흡수합니다(Ben-Allal et al. 2026).

---

## 학습 가능한, motif 유도형, 압축 기반 토크나이저

염색체를 따라 정보 밀도는 극심하게 달라집니다. 인간 DNA에서 단백질을 암호화하는 비율은 약 2%이고 강한 evolutionary constraint를 받는 염기는 약 3.3%인 반면 약 50%는 반복 서열로 이루어져 있습니다. 정적 k-mer와 빈도 기반 BPE는 보존된 스플라이스 접합부와 low-complexity repeat(저복잡도 반복 서열)에 똑같은 서열 분할 단위(granularity)를 배정합니다. 2025–2026년에 등장한 다섯 가지 토큰화 전략은 motif 사전, 미분 가능한 청킹, 국소 토큰 병합, 연속 벡터 패치, 결정론적 전장 유전체 압축으로 이 제약을 넘어섰습니다.

**DNAMotifTokenizer**는 통계적 병합 대신 선별하고 정리한 motif를 사용해 879개의 비중복 JASPAR 2024 CORE 척추동물 위치 가중 행렬(position weight matrix, PWM; ≤12 bp 및 역상보 포함)을 901개 토큰(motif 827개, 3-mer 64개, 단일 염기 5개, 특수 토큰 5개)으로 이진화했습니다(Zhou et al. 2025). 왼쪽에서 오른쪽으로 greedy 탐색(greedy scanning; 4–12-bp 구간, 0–2-bp 오프셋 허용)을 수행해 motif가 일치하면 온전한 motif 토큰을 출력하고 그 외 구간은 3-mer로 대체합니다. 부동소수점 연산량(FLOPs)을 동일하게 맞춘 12층 BERT 평가에서 다섯 개 벤치마크 모음(GUE, NT-18, DART-Eval, Genomic Benchmarks, SCREEN) 전반에 걸쳐 BPE와 대등하거나 앞섰고 종간 일반화(효모 0.4662 MCC, 생쥐 0.5509 MCC GUE)도 보였으나 주석이 없는 motif는 사전에 포함되지 않아 여전히 3-mer 대체에 의존합니다.

**DNAChunker**([Kim et al. 2026, arXiv](https://doi.org/10.48550/arXiv.2601.03019))는 8,192-bp 인간 구간으로 학습하는 172M 매개변수 양방향 마스크드 언어 모델 안에서 분절 자체를 end-to-end 방식으로 학습함으로써 정적 어휘를 없앴습니다. 두 단계의 계층적 인코더가 염기 위에 양방향 Mamba 층을 실행하고 투영된 쿼리와 키 벡터의 코사인 비유사도로 인접 위치 `t − 1`과 `t` 사이의 경계 확률 `p_t = 0.5(1 − cos(q_t, k_{t−1}))`을 계산합니다. 압축률 제어 손실 함수(ratio loss)가 평균 압축률을 유도하는 동안 **마스크 보호**(mask protection)가 모든 `[MASK]` 위치 바로 앞뒤에 경계를 강제해 정보 누출을 차단합니다. 중앙의 8개 트랜스포머 블록이 청크 평균 위치 기반 RoPE로 압축 세그먼트를 처리한 뒤 2단계 디코더가 확률 기반 게이팅을 적용한 순방향 및 역방향 순환 연산(probability-gated recurrence; `SCAN→`, `SCAN←`)으로 1-bp 표현을 복원합니다. 주석 레이블 없이도 DNAChunker는 보존된 엑손, 프로모터, phyloP 점수가 높은 genome 구간(예: *H3C13*)에는 짧은 청크를 배정하고 SINE 반복에는 긴 청크를 배정하며 indel이 발생한 경우에도 BPE보다 높은 분절 안정성을 유지합니다. 또한 1.2B 매개변수 GENERator의 13% 규모로 Nucleotide Transformer 18개 데이터셋 중 10개에서 최고 성능(히스톤 표지 평균 +14.2% 향상 포함)을 기록했습니다(Kim et al. 2026).

**MergeDNA**([Li et al. 2026, AAAI](https://doi.org/10.1609/aaai.v40i1.37032))는 380M 매개변수 오토인코더 안에서 상향식으로 동적 토큰화(dynamic tokenization)를 구현합니다. 4층과 16-bp 국소 어텐션 창으로 구성되며 유사한 인접 쌍을 soft merging 방식으로 병합하는 미분 가능한 **토큰 병합**(Token Merging, ToMe)을 갖춘 선형 시간 **국소 인코더**(Local Encoder)가 압축 토큰 `Z_L`과 모든 염기-토큰 병합 이력을 기록하는 이진 **소스 행렬**(source matrix) `S ∈ {0, 1}^{L×N}`을 출력합니다. 20층 전체 어텐션 **잠재 인코더**(Latent Encoder)가 전역 문맥을 모델링하고 대칭 **국소 디코더**(Local Decoder)가 `Z̃_N = Sᵀ Ẑ_L` 연산으로 병합된 토큰을 염기 수준 표현으로 되돌립니다. 병합 토큰 복원(Merged Token Reconstruction, MTR), 잠재 MTR(`λ = 0.25`), 그리고 토큰 마스크를 `S`로 염기에 투영하는 적응형 마스크 토큰 모델링(Adaptive Masked Token Modeling, AMTM)을 함께 사전학습한 결과 MergeDNA는 영역별로 서로 다른 토큰 길이 분포를 학습해(BPE의 일률적인 약 6-bp 정점과 달리) 스플라이스 부위 `k = 4` bp, 프로모터 `k = 7` bp, 인핸서 `k = 9` bp에서 정점을 보였으며 SpliceAI 스플라이싱 예측에서 기존 SpliceAI(63.2)를 크게 앞서는 평균 AUROC 69.8(백분율 척도)을 기록했습니다(Li et al. 2026).

<iframe src="../assets/animations/bpe-vs-learnable-chunking.html" title="스플라이스 경계를 가로질러 병합하는 정적 BPE와 학습 가능한 적응 청킹의 비교" loading="lazy" style="display:block;width:100%;height:636px;margin:1.5em 0 1em;border:0">

![스플라이스 접합부를 가로질러 염기를 합치는 정적 빈도 기반 BPE와 보존 motif에는 짧은 토큰을, 반복 구간에는 긴 청크를 배치하는 문맥 적응형 학습 토크나이저의 비교](../assets/animations/bpe-vs-learnable-chunking.png)

</iframe>

이 36-bp 예시 구간은 스플라이스 접합부와 `TATAAA` 프로모터 옆에 반복 구간을 나란히 배치해 Kim et al. (2026)과 Li et al. (2026)이 보고한 염색체 전반의 경향을 반영합니다. 정적 BPE는 문맥 없이 빈번한 쌍을 합치므로 `CAG|GT` 경계를 가로질러 병합하고 반복 구간을 중간 크기 토큰으로 쪼갭니다. 반면 DNAChunker는 보존 motif에서 경계 확률 `p_t = 0.5(1 − cos(q_t, k_{t−1}))`을 높여 짧은 토큰을 지키고 반복 구간에서는 낮춰 긴 청크를 만들며 MergeDNA 역시 국소 창 ToMe 병합과 소스 행렬 `S`로 국소 서열 분할 단위(granularity)를 조절합니다.

두 가지 추가 설계는 토큰 사전 자체를 버립니다. **GenoJEPA**([Wang et al. 2026, bioRxiv](https://doi.org/10.64898/2026.04.02.716255))는 각 염기를 16차원으로 임베딩한 뒤 비중첩 **16-bp 패치**로 자르고 평탄화한 패치를 트랜스포머 입력(`D_hidden = 512`)으로 선형 투영해 어휘 희소성 없이 서열 길이를 16× 줄이면서 패치 내부의 염기 순서를 그대로 보존합니다(14장). 염색체 척도에서는 **PFPTok**([Testagrose et al. 2026, Genome Biology](https://doi.org/10.1186/s13059-026-04363-w))이 pangenome 인덱싱의 **Prefix-Free Parsing** (PFP)을 적용해 폭 *w*의 Karp–Rabin 롤링 해시가 법 *p*로 0이 되는 트리거 문자열마다 서열을 서로 중첩되는 가변 길이 phrase(해시 조건에 따라 분할된 서열 구간)로 분할하고 사전순 정렬 딕셔너리로 인덱싱합니다. 4.5-Mb *Mycobacterium tuberculosis* (MTB) 전장 genome에서 PFPTok(`w = 2,000, p = 4,096`)은 genome당 평균 학습 1,149.30토큰과 테스트 1,141.88토큰으로 압축해(단일 실행에 4시간 이상 걸리고 623,092토큰을 만들며 genome 추가 시 64 GB RAM을 초과한 BPE와 대조) 세균 전장 유전체를 표준 12층 BERT 분류기에 직접 입력할 수 있게 했습니다. 450 kb 인간 DNALongBench ETGP 구간(`w = 100, p = 4,096`)에서 PFPTok+BERT는 AUROC 0.9496을 기록해 HyenaDNA(0.9338)와 Caduceus(0.9044)를 앞섰지만 유전적 다형성이 존재하는 조직별 eQTL 데이터에서는 희귀 allele로 인해 phrase의 정확한 서열 일치가 깨지면서 `[UNK]` 비율이 ETGP의 2.14%에서 10.62%–20.15%로 상승했습니다(Testagrose et al. 2026).

---

## 통제된 토큰화 ablation 실험과 실용적 선택 지침

초기 유전체 언어 모델 비교는 토크나이저 선택을 모델 규모, 아키텍처, 사전학습 데이터와 함께 섞어 평가했습니다. 2024년부터 2026년 사이의 통제된 ablation 실험은 토큰화 변수만 독립적으로 분리해 모든 생물학적 과제 유형에서 일관되게 승리하는 단일 방식은 없음을 입증했습니다(**그림13-2**).

동일한 Mamba 백본과 일치된 난수 시드로 44개 과제를 비교한 ablation 실험은 과제에 따른 뚜렷한 역전을 드러냈습니다([Lindsey et al. 2025, Bioinformatics](https://doi.org/10.1093/bioinformatics/btaf456); **그림13-2a**). 단일 뉴클레오타이드 토큰화는 스플라이스 부위 검출에서 +0.2235 MCC(*p* < 10⁻⁴), 프로모터 예측에서 +0.0289 MCC(*p* < 10⁻⁴)만큼 BPE를 앞섰고 후성유전학적 과제 및 생물 분류학적 과제에서도 소폭 우위를 보였으며 코딩, 인핸서, 전사인자 과제에서는 대등했습니다. BPE가 우위를 보인 영역은 SARS-CoV-2 바이러스 계통 분류뿐이었습니다(+0.0726 MCC, *p* < 2 × 10⁻⁴, 즉 단일 뉴클레오타이드 빼기 BPE 기준 −0.0726). 공개 인코더들의 스플라이스 부위 비교에서도 고정 해상도인 DNABERT(0.931 MCC)와 Nucleotide Transformer(0.941 MCC)가 선두를 지킨 반면 BPE 기반 DNABERT-2는 0.096 MCC 하락했습니다.

인코더와 디코더 전반의 통제된 트랜스포머 비교는 최적 토큰화가 공간 정밀도와 사전학습 목적함수 모두에 좌우됨을 보여 줍니다(**그림13-2b**). 28개 데이터셋 GUE 벤치마크에서는 DNABERT-2가 중첩 6-mer를 4,096토큰 BPE로 교체해 3–4× 적은 연산으로 평균 점수를 60.92에서 65.33으로 끌어올리고 28개 중 21개 과제를 이겼으며(Zhou et al. 2024) GROVER의 601토큰 인간 BPE는 다음 6-mer 정확도를 2.0%로 높여 DNABERT-2(0.6%)와 고정 k-mer(≤0.4%)를 앞섰습니다(Sanabria et al. 2024). 그러나 부동소수점 연산량(FLOPs)을 동일하게 맞춘 12층 BERT의 다섯 벤치마크 모음 비교에서는 BPE가 다섯 모음 중 네 곳과 500 bp 이상 서열에서 우세했음에도 Nucleotide Transformer 스플라이스 공여 부위 예측에서는 중첩 3-mer가 BPE를 압도했습니다(0.9776 vs 0.6612 MCC; Zhou et al. 2025). 3B 생성 모델 규모(OpenGenome2 진핵생물 genome 서열 구간에서 동일 Llama 3 디코더로 50B 토큰 학습)에서는 CARBON의 비중첩 6-mer가 Sequence Recovery(43.25% vs BPE-32k 21.68% 및 BPE-50k 23.48%)와 *BRCA2* AUROC(75.04% vs 63.40% 및 66.51%) 모두에서 BPE를 크게 앞섰습니다(Ben-Allal et al. 2026). 삼염기 반복 확장(triplet expansion) 판별에서 BPE가 보인 유일한 우위는 `(CAG)₁₀` 반복을 비정상적인 긴 토큰 두 개로 합쳐 버린 토큰화 artifact에서 비롯되었습니다.

효율성과 구성요소 ablation 실험은 압축 토크나이저와 학습 가능한 청킹의 이득을 분리해 보여 줍니다(**그림13-2c**). 배치 크기 1로 맞춘 450,000-bp DNALongBench ETGP 입력에서 PFPTok+BERT는 창당 평균 46.3토큰으로 압축해 단일 염기 NTv3-100M(450,048토큰) 대비 에폭 시간을 12.7×(39.1 vs 495.1 s/epoch), 최대 GPU 메모리를 36×(1.8 vs 65.0 GB VRAM) 줄였습니다(Testagrose et al. 2026). 이 450 kb 인간 분류 비교는 4.5-Mb MTB 전장 유전체 설정(1,149.30 vs BPE 623,092토큰)과 별개 척도로 구분해야 합니다. 8과제 Genomic Benchmarks에서 MergeDNA의 동일 매개변수 ablation 실험은 국소 인코더 도입에 +0.39, MTR 추가에 +1.03, 적응형 MTM 추가에 +1.57의 정확도 향상을 확인했으며 최종 90.87% top-1 정확도에 도달했습니다(Li et al. 2026).

토큰화는 백본 아키텍처와도 강하게 상호작용합니다. 가변 길이 BPE를 다중 해상도 U-Net과 결합하면 풀링 층 사이의 공간 정렬이 무너져 스플라이스 부위 성능이 급격히 붕괴하고(Karpinsky et al. 2026) 고정 6-mer 토큰을 4× U-Net 풀링과 짝지으면 슬라이딩 창에서 24-nt 주기로 예측 확률이 진동하는 현상(periodic probability oscillation)이 발생하며(Ebbert et al. 2026) 이 상호작용은 15장에서 자세히 분석합니다. **표13-2**는 각 토크나이저를 표적 생물학 과제와 백본에 대응시킨 선택 지침입니다.

![Mamba, BERT, Llama 3 디코더, PFPTok 압축 효율, MergeDNA 학습 가능한 구성요소 전반의 통제된 토큰화 ablation 실험](../assets/figures/ch13_fig02_tokenization_ablations_nextgen.png)

**그림 13-2. 통제된 DNA 토큰화 ablation 실험과 최신 토크나이저 벤치마크.** (a) 44개 과제에 대한 동일 시드 Mamba ablation 결과를 단일 뉴클레오타이드 빼기 BPE MCC로 표시했습니다(Lindsey et al. 2025). 스플라이스 부위(+0.2235, *p* < 10⁻⁴)와 프로모터(+0.0289, *p* < 10⁻⁴)의 단일 뉴클레오타이드 우위와 SARS-CoV-2 바이러스 분류의 BPE 우위(−0.0726, *p* < 2 × 10⁻⁴)가 대조됩니다. (b) 인코더와 디코더 통제 비교입니다. CARBON 3B(50B 토큰)의 6-mer 대 BPE-32k 및 BPE-50k(Sequence Recovery 43.25 vs 21.68 및 23.48, *BRCA2* AUROC 75.04 vs 63.40 및 66.51; Ben-Allal et al. 2026)와 함께 DNAMotifTokenizer NT 스플라이스 공여 부위(3-mer 0.9776 vs BPE 0.6612; Zhou et al. 2025), DNABERT-2 GUE(BPE 65.33 vs 6-mer 60.92; Zhou et al. 2024), GROVER 다음 6-mer 정확도(2.0% vs 0.6% 및 ≤0.4%; Sanabria et al. 2024)를 분리 축 패널로 제시했습니다. (c) 효율성과 학습 가능한 토크나이저 ablation 결과입니다. 배치 크기 1의 450,000-bp ETGP에서 PFPTok+BERT 대 NTv3-100M(46.3 vs 450,048토큰, 39.1 vs 495.1 s/epoch, 1.8 vs 65.0 GB VRAM; 4.5-Mb MTB 전장 유전체 1,149.30 vs BPE 623,092토큰은 별도 주석; Testagrose et al. 2026)과 8과제 Genomic Benchmarks에서 MergeDNA의 누적 이득(+0.39 국소 인코더, +1.03 MTR, +1.57 적응형 MTM으로 90.87% 달성; Li et al. 2026)을 실었습니다.

**표 13-2. 생물학 과제와 신경망 백본에 맞춘 실용적 DNA 토크나이저 선택 지침.**

| 표적 생물학 과제 또는 유형 | 권장 토크나이저 | 대표 압축률 | 주요 절충 또는 실패 양상 | 대표 모델 |
|---|---|---|---|---|
| 임상 SNV, indel, 스플라이스 접합부, 역상보 등변성 | 단일 뉴클레오타이드(*k* = 1) | 1 bp/token | 토큰 서열 가장 김, 높은 이차 어텐션 및 활성값 VRAM | GPN-MSA, HyenaDNA, Caduceus, Evo 2, NTv3 |
| 장문맥 생성 모델링과 확장 가능한 제로샷 VEP | 비중첩 6-mer + FNS | 6 bp/token | Indel에 따른 토큰 경계 이동, FNS 주변화(marginalization) 및 phase-shift augmentation 필요 | GENERator-v2, CARBON, NT-v2 |
| 단거리에서 kb 규모의 전역 분류(GUE, 바이러스 계통, BERT 인코더) | 빈도 균형 BPE(601–4,096토큰) | ~4–6 bp/token | 경계 가로지른 스플라이스 병합, JASPAR 1.54% 일치, U-Net 풀링 비호환 | DNABERT-2, GROVER, GENA-LM, DNAGrinder |
| 보존 motif와 풍부한 반복 서열이 혼재하는 구간 | 학습 가능한 적응 청킹 또는 국소 토큰 병합 | ~4–9 bp/token(적응형) | 추가 라우팅 및 병합 연산, 다종 사전학습 체크포인트 적음 | DNAChunker, MergeDNA |
| 메모리 용량이 제한적인 GPU에서의 세균 전장 genome 기반 항미생물제 내성(antimicrobial resistance, AMR) 예측 또는 450 kb+ 분류 | Prefix-Free Parsing (PFPTok) | ~900–9,700 bp/token | 유전적 다형성이 높은 인간 haplotype에서 `[UNK]` 비율 상승(10.62%–20.15%) | PFPTok+BERT |
| 다종 구간에 대한 고정 토큰 어휘를 사용하지 않는 인코더 사전학습 | 고정 비중첩 염기 패치 | 16 bp/token | 고정 패치 경계, 1-bp 단위 자기회귀 디코딩(autoregressive decoding)보다 잠재 공간 표현 학습용 | GenoJEPA |

DNA 토큰화는 중립적인 전처리 단계가 아니라 모든 유전체 파운데이션 모델에 새겨지는 첫 번째 귀납 편향(inductive bias)입니다. 단일 뉴클레오타이드 스트림은 정확한 염기 좌표와 가닥 대칭을 지키고 FNS를 결합한 비중첩 6-mer는 6× 압축과 1-bp 변이 점수화를 양립시키며 정적 BPE는 스플라이스 경계를 흐리는 대신 전역 분류를 가속하고 학습 가능한 방식 및 Prefix-Free 방식은 이질적인 염색체에 맞춰 해상도를 조절합니다. 입력 토큰화의 원리를 정리한 데 이어 14장에서는 여섯 가지 주요 유전체 언어 모델 아키텍처 계열을 조망하고 DNABERT에서 변이 인식 및 JEPA 모델에 이르는 트랜스포머 인코더의 진화와 서열 정렬 기반 조건화(alignment conditioning)가 비코딩 변이 해석을 어떻게 바꾸는지 살펴봅니다.
