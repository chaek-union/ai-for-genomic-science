# 13장. DNA 언어 모델

인간 genome 하나는 약 32억 염기쌍에 이르고 그중 약 98%가 단백질을 암호화하지 않는 비코딩(non-coding) 영역이며 개인마다 200개 이상의 세포 유형에서 활성인 수백만 개의 후보 조절 요소(regulatory element)에 걸쳐 400만–500만 개의 유전변이(variant)를 지닙니다. 어느 single-nucleotide variant (SNV)가 전사 조절(transcriptional regulation)을 바꾸는지 해석하려면 각 염기를 주변 서열 문맥 속에서 읽어야 합니다. 똑같은 삼염기 서열(trinucleotide) `CAG`라도 프로모터(promoter) 안에서는 전사인자(transcription factor, TF) 결합 motif(binding motif)의 축이 되고 50 kb 떨어진 원거리 인핸서(distal enhancer) 안에서는 보조인자(cofactor)를 불러들이며 유전자 간 반복 서열(intergenic repeat) 안에서는 중립적으로 놓일 수 있습니다. 대규모 전장 유전체 연관 분석(genome-wide association study, GWAS)은 linkage disequilibrium (LD)으로 얽힌 수천 개의 서로 상관된 비코딩 변이를 일상적으로 제시합니다. 진화적 보존(evolutionary conservation) 필터링으로 후보 15,000개를 3,000개로 좁히더라도 변이당 약 미화 500달러로 실험 검증을 수행하면 미화 150만 달러가 들고 그래도 세포 유형 특이적(cell-type-specific) 효과나 발달 시기 특이적 효과는 놓치기 쉽습니다. DNA 언어 모델(DNA language model)은 11장의 트랜스포머(transformer) 연산 구조와 12장의 자기지도 사전학습(self-supervised pretraining) 원리를 단일 종 및 다종 genome 서열에 직접 적용합니다([Simon, Swanson & Zou 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02354-y)). 이 모델들은 수작업으로 만든 위치 가중 행렬(position weight matrix) 없이 수십억 개의 비레이블 뉴클레오타이드로부터 문맥에 따른 서열의 통계적 패턴을 직접 학습합니다. 2023년부터 2026년 사이의 벤치마크 연구는 토큰화(tokenization) 선택, 사전학습 데이터(pretraining corpus)의 다양성, 다종 multiple sequence alignment (MSA) 조건화가 DNA 언어 모델이 고전적 보존 점수(conservation score)를 실질적으로 뛰어넘는지 가르는 핵심 요인임을 입증했습니다. 1세대 DNABERT에서 DNABERT-2, Nucleotide Transformer v1/v2, SegmentNT, GROVER, GENA-LM, SpeciesLM, 그리고 MSA 조건부 GPN-MSA와 GPN-Star 계열에 이르기까지 표준화된 벤치마크 모음에서 인코더 전용 아키텍처(encoder-only architecture)를 비교하면 서브워드(subword) 압축이 유리한 영역과 단일 염기 해상도(single-base granularity)가 여전히 필수적인 영역이 선명하게 드러납니다.

---

## DNA 서열의 토큰화 방식별 trade-off

genomic DNA는 네 가지 뉴클레오타이드(`A`, `C`, `G`, `T`)를 조합해 전사인자 결합 부위(transcription factor binding site, 보통 6–20 bp), canonical 이염기 서열(dinucleotide) 스플라이스 신호(`GT`–`AG`), 핵심 프로모터 요소(`TATAAA`), 폴리(A) 첨가 신호(polyadenylation signal, `AATAAA`)를 이루며 기능 단위 사이에 공백 구분자가 없습니다. 가공되지 않은 뉴클레오타이드 문자열을 트랜스포머용 이산 입력 토큰(discrete input token)으로 바꾸는 데는 서열 길이, 토큰 어휘의 희소성(vocabulary sparsity), 단일 염기 해상도의 균형을 달리하는 네 가지 설계 전략이 쓰입니다. 단일 뉴클레오타이드 토큰화(single-nucleotide tokenization)는 각 염기를 독립 토큰으로 표현해(어휘 크기인 vocabulary size 4 + 특수 토큰) 토큰 서열이 길어지는 대신 변이 점수화와 스플라이스 접합부(splice junction)에 필요한 정확한 단일 염기 좌표를 보존하며 GPN, GPN-MSA, HyenaDNA, Caduceus, Evo 1/2, AIDO.DNA, NTv3가 이 방식을 채택했습니다. 중첩 k-mer(overlapping k-mer) 토큰화는 폭 *k*의 서열 구간을 이동 간격(stride) 1로 밀며(`ACGTAA`, `CGTAAC`, `GTAACG`, …) 국소 motif 조각을 묶지만 모든 내부 염기를 인접한 *k*개 토큰에 중복 포함시키고 k-mer 폭이 커질수록 어휘 크기가 4ᵏ으로 지수적으로 팽창합니다(**표13-1**). 비중첩 k-mer(non-overlapping k-mer) 토큰화는 stride *k*로 이동해(Nucleotide Transformer에서 채택) 서열 길이를 *k*배 줄이지만 염기 하나만 삽입(insertion)되거나 결실(deletion)되어도 그 뒤의 모든 토큰 경계가 어긋날 위험이 있습니다. 데이터 기반 **바이트 쌍 인코딩**(byte-pair encoding, BPE)은 단일 뉴클레오타이드에서 출발해 유전체 서열 데이터에서 자주 인접하는 쌍을 가변 길이 서브워드 토큰으로 반복 병합함으로써 흔한 motif는 단일 토큰으로 압축하고 희귀 서열은 더 작은 조각으로 나눕니다. 2024년과 2025년의 통제 벤치마크는 k-mer나 서브워드 토큰화가 단일 뉴클레오타이드 입력보다 언제나 우월하다는 초기 가정을 뒤집었습니다(**그림13-1a**). 28개 데이터셋으로 이루어진 GUE(Genome Understanding Evaluation) 벤치마크에서는 어휘 크기가 4,101인 중첩 6-mer 토큰화 방식을 어휘 크기가 4,096인 BPE 어휘로 교체하자 중첩 토큰 중복이 제거되면서 연산 비용이 3–4배 줄고 평균 점수가 60.92에서 65.33으로 올라 28개 중 21개 데이터셋에서 승리했습니다([Zhou et al. 2024, ICLR](https://arxiv.org/abs/2306.15006)). 인간 genome에서 BPE 어휘 균형을 조율한 GROVER(601개 토큰) 역시 다음 6-mer 예측 정확도를 2.0%로 높여 DNABERT-2의 4,096토큰 BPE(0.6%)와 고정 k-mer 방식(≤0.4%)을 앞섰습니다([Sanabria et al. 2024, Nature Machine Intelligence](https://doi.org/10.1038/s42256-024-00872-0)). 그러나 동일한 Mamba 백본(backbone)과 동일한 난수 시드(matched-seed)를 사용해 44개 유전체 분석 과제에서 토큰화 방식의 영향을 비교한 ablation study에서는 과제에 따른 뚜렷한 역전이 나타났습니다(**그림13-1a**). 단일 뉴클레오타이드 토큰화는 스플라이스 부위(splice site) 예측에서 매슈 상관계수(Matthews correlation coefficient, MCC) +0.2235(*p* < 10⁻⁴), 프로모터 예측에서 +0.0289 MCC(*p* < 10⁻⁴)만큼 BPE를 앞선 반면 BPE는 바이러스 계통 분류에서만 우위를 보였습니다(+0.0726 MCC, *p* < 2 × 10⁻⁴, 즉 단일 뉴클레오타이드 빼기 BPE 기준 −0.0726; Lindsey et al. 2025, Bioinformatics). 독립적인 토큰화 비교 연구에서도 NT splice donor site 분류에서 3-mer 토큰화가 0.9776에 도달한 데 비해 BPE는 0.6612에 머물러 정확한 경계 위치를 식별하는 효과가 확인되었습니다(Zhou et al. 2025, preprint). 서브워드 병합은 동일한 길이의 DNA 서열을 더 적은 토큰으로 표현해 전역 서열 분류(global sequence classification) 과제를 가속하는 반면 단일 염기 토큰화는 병합 토큰이 정확한 엑손(exon)–인트론(intron) 경계를 가로지르거나 단일 염기 치환(single-base substitution)에 따라 예측 불가능하게 쪼개지는 현상을 막아 줍니다.

**표 13-1. DNA k-mer 어휘 크기, 서열 입도 및 연산 부담의 확장.**

| 토큰화 단위(*k*-mer 폭) | 어휘 크기(4ᵏ) | 서열 입도 | 연산 부담 |
|---|---:|---|---|
| 단일 뉴클레오타이드(*k* = 1) | 4 | 정확한 1-bp 해상도, 경계 이동 없음 | 토큰 서열 가장 김 |
| 3-mer (*k* = 3) | 64 | 코돈(codon) 규모, 대다수 TF motif보다 짧음 | 낮음 |
| 6-mer (*k* = 6) | 4,096 | 핵심 6염기 motif 포착 | 중간 |
| 9-mer (*k* = 9) | 262,144 | 드문 올리고머(oligomer) 서열에 대한 제한적인 coverage | 높음 |
| 12-mer (*k* = 12) | 16,777,216 | 대다수 12-mer 미관측 | 감당 불가 |

<iframe src="../assets/interactive/ch13-tokenization-explorer.html" title="1-bp indel 프레임 이동 전환 기능을 갖춘 4가지 DNA 토큰화 전략 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:750px;margin:1.5em 0 1em;border:0">

![1-bp 삽입 시 경계 이동 전환 기능으로 단일 뉴클레오타이드, 비중첩 6-mer, 중첩 6-mer, BPE 토큰을 비교하는 대화형 DNA 토큰화 탐색기](../assets/interactive/ch13-tokenization-explorer.png)

</iframe>

네 가지 방식으로 프로모터와 스플라이스 공여 서열을 비교하면 경계 이동의 절충 관계가 뚜렷하게 드러납니다. 1-bp 삽입이 일어나면 비중첩 6-mer에서는 그 뒤의 모든 토큰 경계가 어긋나는 반면 단일 뉴클레오타이드 토큰화는 정확한 단일 염기 정렬을 유지합니다.

---

## DNABERT와 양방향 마스크드 언어 모델링

**DNABERT**는 11장에서 소개한 양방향 BERT 인코더를 유전체에 적용해 마스크드 언어 모델링(masked language modeling, MLM)으로 널리 채택된 첫 모델입니다([Ji et al. 2021, Bioinformatics](https://doi.org/10.1093/bioinformatics/btab083)). 아키텍처는 BERT-Base와 같아 12개 트랜스포머 인코더 층, 768차원 은닉 상태(hidden state), 12개 어텐션 헤드(attention head), 약 8,900만 개 매개변수(parameter)로 구성되며 인간 reference genome(GRCh38/hg38)에서 A, C, G, T로 명확히 지정된 염기(non-ambiguous base) 27.5억 개로부터 최대 512개의 중첩 k-mer 토큰(*k* = 3, 4, 5 또는 6, 어휘 크기 4ᵏ + 5로 6-mer 기준 4,101개 토큰)으로 사전학습했습니다. 중첩 6-mer에 표준 단일 토큰 마스킹을 그대로 적용하면 즉각적인 정보 누출(information leakage)이 일어납니다. 가운데 토큰 `CGTAAC`(`ACGTAA`와 `GTAACG` 사이)만 숨기면 양옆에 겹치는 다섯 염기가 빠진 6-mer를 생물학 문법 학습 없이도 자명하게 결정해 버리기 때문입니다. DNABERT는 **연속 구간 마스킹**(contiguous span masking)으로 이 지름길을 차단했습니다. 중첩 *k*-mer에서 *k*개 길이의 연속 구간을 한꺼번에 숨기고 처음 100,000 학습 단계 동안 토큰의 약 15%를, 마지막 20,000 단계에서는 마스킹 비율(masking rate)을 20%로 높여 인코더가 양쪽 인접 문맥만으로 숨겨진 구간을 복원하도록 했습니다(Ji et al. 2021). 수십억 개의 마스크 구간에서 교차 엔트로피 손실(cross-entropy loss)을 최소화한 결과 DNABERT는 실험 레이블 없이도 국소 motif 동시 출현(motif co-occurrence), 뉴클레오타이드 위치 선호도, 코딩 주기성(coding periodicity), 조절 경계(regulatory boundary)를 학습했습니다. 사전학습된 DNABERT의 활성값(activation)을 분석하면 레이블 데이터를 이용한 파인튜닝(fine-tuning) 이전에도 비지도 마스크 복원(unsupervised masked reconstruction)만으로 genome 서열이 기능 축을 따라 조직된다는 점이 확인됩니다. 2차원 투영(two-dimensional projection)에서 프로모터, canonical 스플라이스 부위, 반복 요소(repetitive element), 진화적으로 보존된 motif가 뚜렷한 군집으로 분리되고 어텐션 헤드가 CTCF motif 같은 알려진 전사인자 결합 부위를 강조합니다(Ji et al. 2021). 경량 분류 헤드(classification head)를 붙여 파인튜닝한 DNABERT는 소규모 레이블 데이터로도 근위 프로모터(proximal promoter) 검출, ChIP-seq 전사인자 결합, 스플라이스 부위 인식에서 높은 정확도를 보였으며 변이 점수화에서는 *MYO7A* 부근 CTCF 부위를 파괴하는 4-bp 결실과 *SUMF1* 부근 YY1 motif를 바꾸는 단일 뉴클레오타이드 치환 같은 기능성 조절 mutation을 포착했습니다(Ji et al. 2021). 이런 성과에도 512토큰 상한, 중첩 k-mer의 연산 부담, 단일 인간 종 학습 데이터셋이라는 제약이 2세대 인코더 아키텍처의 빠른 등장을 이끌었습니다.

<iframe src="../assets/interactive/ch13-span-masking.html" title="DNABERT 연속 6토큰 구간 마스킹과 단일 토큰 중첩 유출을 비교하는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:484px;margin:1.5em 0 1em;border:0">

![이웃 토큰에서 염기 여섯 개가 모두 노출되는 단일 토큰 중첩 6-mer 마스킹과 중심 뉴클레오타이드를 숨기는 DNABERT 연속 6토큰 구간 마스킹의 대화형 비교](../assets/interactive/ch13-span-masking.png)

</iframe>

단일 토큰 마스킹과 연속 6토큰 구간 마스킹을 대비하면 중첩 유출 기제가 분명해집니다. 중첩 6-mer 하나만 마스킹하면 그 여섯 염기가 인접 토큰에 모두 노출되지만 연속된 중첩 토큰 여섯 개를 함께 마스킹하면 중심 뉴클레오타이드가 완전히 가려집니다.

<iframe src="../assets/animations/masked-dna.html" title="양쪽 이웃 염기로부터 숨겨진 여섯 염기를 예측하는 두 개의 새 DNA 서열" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![양쪽 이웃 염기로부터 숨겨진 여섯 염기를 예측하는 두 개의 새 DNA 서열](../assets/animations/masked-dna.png)

</iframe>

이 애니메이션은 모의 서열로 소형 1층 모델을 학습시키므로 화면의 모든 확률은 실제로 계산된 값입니다. 6-mer 하나의 길이에 해당하는 인접 여섯 염기가 숨겨져 있습니다. 모델은 양쪽 염기로부터 숨겨진 염기를 추측하고 정답을 확인해 가중치(weight)를 조정합니다. 1,000개 서열을 거친 뒤에는 누구도 motif 레이블을 주지 않았는데도 이웃 서열에 따라 `TATAAA` 또는 `AATAAA`를 채워 넣습니다. DNABERT는 트랜스포머와 인간 genome으로 바로 이런 연습을 통해 학습합니다.

> **[선택 심화: 수학]**
>
> *DNA 인코더의 셀프 어텐션과 멀티헤드 라우팅(self-attention and multi-head routing)*
>
> 토큰 임베딩(embedding) 서열 `e_1, e_2, …, e_L`(BERT-Base 인코더 기준 차원 `d = 768`)이 주어지면 각 어텐션 헤드는 토큰을 Query, Key, Value 표현(`Q_i = W_Q × e_i`, `K_j = W_K × e_j`, `V_j = W_V × e_j`)으로 투영해 모든 유전체 위치 쌍 사이의 스케일링된 적합도 점수(scaled compatibility score)를 계산합니다.
>
> `score_ij = (Q_i ⋅ K_j) / √d_k`,   `attention_ij = exp(score_ij) / ∑_m exp(score_im)`
>
> 각 위치의 Value 벡터에 정규화 가중치를 곱해 더하면 문맥이 통합된 출력 `output_i = ∑_j attention_ij × V_j`를 얻습니다. *h*개의 병렬 헤드(DNABERT에서는 12개)를 실행하면 서로 다른 투영 부분공간(projection subspace)이 motif, GC 조성(GC composition), 스플라이스 경계, 국소 반복 서열을 동시에 추적한 뒤 `MultiHead(Q, K, V) = Concat(head_1, …, head_h) × W_O`로 결합합니다. 엑손–인트론 경계의 splice donor 서열 `GT`와 인접 엑손 인핸서 사이의 높은 어텐션은 서열 의존성에 대한 검증 가능한 가설을 제시하지만 어텐션 가중치만으로 물리적 단백질 결합이나 3차원 염색질 루프 형성(chromatin looping)이 입증되지는 않습니다(11장).

<iframe src="../assets/interactive/ch13-ctcf-attention.html" title="단일 뉴클레오타이드 mutation에 따른 CTCF motif 셀프 어텐션 히트맵(heatmap) 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:788px;margin:1.5em 0 1em;border:0">

![20-bp DNA 구간에서 온전한 CTCF 핵심 motif에 집중된 어텐션과 핵심부 mutation 시 분산되는 양상을 보여 주는 20×20 대화형 셀프 어텐션 히트맵](../assets/interactive/ch13-ctcf-attention.png)

</iframe>

20-bp CTCF 구간에서 개별 염기를 인위적으로 치환해 보면 보존된 핵심 motif(위치 5–12) 내부의 치환은 셀프 어텐션 가중치를 분산시키는 반면 중립적인 주변부 치환은 motif 중심의 어텐션을 대체로 유지한다는 점이 드러납니다.

---

## 2세대 BERT 계열 DNA 언어 모델

### DNABERT-2와 Nucleotide Transformer v1, v2 및 SegmentNT

2세대 인코더 모델은 두 가지 보완적인 확장 전략으로 초기 DNABERT의 연산량, 문맥 길이, 종 다양성 한계를 돌파했습니다(**그림13-1b–c**). **DNABERT-2**는 매개변수 117M의 간결한 인코더를 유지하면서 중첩 6-mer를 4,096토큰 BPE 어휘로 교체해 6배 토큰 중복 없이 입력당 수 kb를 포괄했습니다(Zhou et al. 2024). 아키텍처 측면에서 DNABERT-2는 512개 위치로 제한된 위치 임베딩을 학습 서열 길이 너머로 외삽(extrapolation)하는 거리에 따른 선형 페널티 방식인 **선형 편향 어텐션**(Attention with Linear Biases, ALiBi)으로 바꾸고 FlashAttention과 게이팅이 적용된 GEGLU 피드포워드 층(gated feedforward layer)을 도입해 주요 분류군에 걸친 135종(324.9억 염기, 총 학습 토큰 2,620억 개)으로 사전학습했습니다. 28개 데이터셋의 GUE 벤치마크(**그림13-1b**)에서 DNABERT-2는 평균 66.80을 기록해 21배 적은 매개변수(117M 대 2,537M)와 약 92배 적은 사전학습 GPU 시간으로 25억 매개변수 Nucleotide Transformer 다종 체크포인트(checkpoint, 66.93)와 맞먹는 성능을 냈습니다. 또한 DNABERT-6(60.51)보다 3.25배 높은 연산 효율로 28개 중 23개 데이터셋을 약 6점 차로 앞섰습니다(상대 FLOPs, 즉 부동소수점 연산 횟수: DNABERT-2 1.00×, DNABERT-6 3.25×, NT-2.5B-multi 19.44×; Zhou et al. 2024). 이와 나란히 **Nucleotide Transformer** 계열은 매개변수 규모, 인간 집단 다양성, 계통학적 다양성(phylogenetic breadth)을 체계적으로 변화시켰습니다([Dalla-Torre et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-024-02523-z)). 1세대 **NT-v1** 모델은 DNA를 비중첩 6-mer(stride 6, 어휘 4,104, 1,000토큰 = 6 kb)로 토큰화해 `500M-human-ref`(실제 매개변수 480M, 3.2B nt), `500M-1000G`(실제 매개변수 480M)와 `2.5B-1000G`(매개변수 2,537M, 1000 Genomes Project 인간 genome 3,202개, 20.5조 nt), 그리고 `2.5B-multispecies`(매개변수 2,537M, 850종, 174B nt)라는 네 가지 체크포인트를 구축했습니다. 통제된 GUE 비교에서는 단순 인간 집단 규모나 매개변수 수보다 계통학적 다양성의 영향이 훨씬 컸습니다. 평균 점수가 `NT-500M-human` 55.43, `NT-500M-1000G` 58.23, `NT-2.5B-1000G` 61.41에서 `NT-2.5B-multispecies` 66.93으로 상승했습니다(Zhou et al. 2024; Dalla-Torre et al. 2025). 2세대 **NT-v2** 체크포인트(다종 50M, 100M, 250M, 500M)는 회전 위치 임베딩(Rotary Position Embeddings, RoPE), bias 항이 없는(bias-free) SwiGLU 블록, 2,048토큰(12 kb) 입력 문맥 구간을 도입했으며 NT-2.5B보다 매개변수가 10배 적은 NT-v2-250M이 NT-18 최고 평균 MCC(0.769 대 BPNet 0.665; **그림13-1b**)를 달성했습니다(Dalla-Torre et al. 2025). Nucleotide Transformer 인코더에 1차원 U-Net 디코더를 결합한 **SegmentNT**는 최대 50 kb 범위에서 단일 뉴클레오타이드 해상도로 14개 유전체 요소 범주인 엑손, 인트론, 스플라이스 부위, 프로모터, 인핸서, 비번역 영역(untranslated region, UTR) 등을 동시에 700,000개 예측해 주석화(annotation)하고 미학습 동식물 20종으로 일반화했습니다([Almeida et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02700-8)).

<iframe src="../assets/animations/dna-tokens.html" title="같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교](../assets/animations/dna-tokens.png)

</iframe>

이 애니메이션은 24염기 서열 하나를 두 방식으로 자릅니다. 6-mer 서열 구간(window)은 모든 위치에서 토큰 하나를 만들므로 대다수 염기가 여섯 토큰에 반복됩니다. BPE는 단일 염기에서 출발해 모의 서열 12개에서 가장 자주 함께 나오는 인접 토큰 쌍을 세어 병합한 뒤 다시 셉니다. 이 서열들에 여러 번 배치된 `ACGTAA`가 하나의 토큰이 되면서 24염기를 표현하는 데 19개 대신 10개 토큰만 필요합니다.

### GROVER, GENA-LM, ModernGENA 및 SpeciesLM

네 가지 보완적 인코더 설계는 DNABERT-2와 Nucleotide Transformer를 넘어 어휘 구성, 문맥 길이, 분류군 조건화를 정교화했습니다. **GROVER**(Genome Rules Obtained Via Extracted Representations)는 빈도 균형을 맞춘 601토큰 BPE 어휘, 평균 약 2.1 kb 길이의 510토큰 입력 문맥 구간(context window), 2.2% 마스킹 비율로 인간 genome 서열(hg19)만으로 12층 BERT 인코더를 학습했습니다(Sanabria et al. 2024). GROVER는 Prom300 프로모터 벤치마크에서 99.6% MCC, CTCF 결합에서 60% MCC에 도달하는 동시에 중요한 대조 실험을 투명하게 보고했습니다. 단순한 TF-IDF(term frequency–inverse document frequency) bag-of-tokens 기준 모델(baseline)만으로도 NT 프로모터 분류에서 이미 87% MCC를 얻는다는 것입니다. 따라서 기준 모델로 서열 구문 학습 여부를 명시적으로 검증하지 않으면 서열 조성을 반영하는 k-mer 빈도만으로 벤치마크 정확도의 상당 부분이 설명될 수 있습니다. GROVER는 Hi-C 접촉 행렬(contact matrix) 없이 1차원 DNA 서열만으로 사전학습하므로 3차원 인핸서–프로모터 분석에는 외부 염색질 접촉(chromatin contact) 데이터나 perturbation 데이터를 결합해야 합니다. **GENA-LM**(110M과 336M BERT 및 BigBird sparse attention 모델)은 32,000토큰 BPE 어휘를 사용해 telomere-to-telomere(T2T) T2T-CHM13 assembly를 기반으로 1000 Genomes의 단일 염기 다형성(single-nucleotide polymorphism, SNP) 정보와 다종 서열 데이터를 추가한 사전학습 데이터(480B에서 1,072B bp)로 학습해 한 번의 모델 실행에서 처리하는 문맥 길이를 4.5 kb에서 36 kb로 넓혔고 순환 메모리 트랜스포머(Recurrent Memory Transformer, RMT)로 더 확장했습니다([Fishman et al. 2024, Nucleic Acids Research](https://doi.org/10.1093/nar/gkae1310)). 후속 모델 **ModernGENA**는 RoPE와 FlashAttention을 갖춘 ModernBERT 아키텍처(매개변수 135M과 377M)를 443종 척추동물 RefSeq 조립 서열(353.6B bp)로 사전학습해 NT-18 MCC가 무작위 초기화(random initialization) 0.420에서 사전학습 후 0.671로 크게 오르는 뚜렷한 사전학습 이득을 확인했습니다(Aspidova et al. 2026, preprint). 먼 분류군 사이에서 종 특이적 코돈과 motif 규칙이 흐려지는 현상을 막기 위해 **SpeciesLM**은 1,500개 진균 genome(806종)의 마스크드 언어 모델링 입력 앞에 명시적 종 토큰을 붙여 서열 정렬이 무너지는 학습에서 제외한 생물종(held-out species)에서도 진화적으로 보존된 3′ UTR 조절 motif를 복원했습니다([Karollus et al. 2024, Genome Biology](https://doi.org/10.1186/s13059-024-03221-x); **그림13-1c**). 이와 나란히 작물과 식물 유전체에 특화된 모델도 발전해 옥수수 발현 예측에서 R² = 0.54를 기록한 AgroNT(Boshar et al. 2025, preprint)와 PlantCaduceus 등이 개발되었습니다([Benegas et al. 2025, Trends in Genetics](https://doi.org/10.1016/j.tig.2024.11.013)).

![DNA 토큰화 방식 비교 실험, BERT 계열 효율성 frontier, 사전학습 데이터 다양성](../assets/figures/ch13_fig01_dna_lm_landscape_tokenization.png)

**그림 13-1. DNA 토큰화 방식 비교 실험, BERT 계열 효율성 frontier 및 사전학습 데이터 다양성.** (a) 44개 과제에 대한 동일 시드 Mamba 토큰화 ablation study(단일 뉴클레오타이드 빼기 BPE MCC; Lindsey et al. 2025)로 스플라이스 부위(+0.2235, *p* < 10⁻⁴)와 프로모터(+0.0289, *p* < 10⁻⁴)의 단일 뉴클레오타이드 우위 대 바이러스 분류의 BPE 우위(−0.0726)를 보여 주며 DNABERT-2의 GUE BPE 대 6-mer 비교(65.33 vs 60.92, 3–4× 낮은 연산으로 21/28 데이터셋 우위; Zhou et al. 2024)와 GROVER 다음 6-mer 정확도(2.0% vs DNABERT-2 0.6% 및 k-mer ≤0.4%; Sanabria et al. 2024)를 함께 실었습니다. (b) BERT 계열 모델의 GUE 매개변수–연산–정확도 효율성 frontier(efficiency frontier: DNABERT-6 89M / 60.51 / 3.25× FLOPs, NT-500M-human 480M / 55.43, NT-500M-1000G 480M / 58.23, NT-2.5B-1000G 2,537M / 61.41, NT-2.5B-multi 2,537M / 66.93 / 19.44× FLOPs, DNABERT-2 117M / 66.80 / 1.00× FLOPs로 NT-2.5B-multi보다 매개변수 21× 적음)와 NT-v2-250M(0.769 MCC) 대 BPNet(0.665)을 비교한 별도 NT-18 측면 패널입니다(Dalla-Torre et al. 2025). (c) 단일 reference genome에서 집단 전장 유전체 시퀀싱(whole-genome sequencing, WGS), 비정렬 다종 서열 데이터, 전장 genome MSA로 이어지는 4단계 사전학습 데이터 구성의 단계별 확장입니다.

---

## MSA 조건부 DNA 언어 모델: GPN, GPN-MSA 및 GPN-Star

정렬 없는 다종 인코더를 학습시키면 네트워크가 약 50%의 반복 DNA 속에 존재하는 약 3.3%의 evolutionary constraint를 받는 염기(constrained base)로부터 orthology 관계를 암묵적으로 다시 학습해야 합니다(12장). **Genomic Pretrained Network**(GPN) 계열은 직접적인 비교 유전체학(comparative genomics) 경로를 택했습니다(**그림13-2a**). 초기 GPN은 *Arabidopsis thaliana*와 배추목(Brassicales) 식물 genome 7종에서 25블록 dilated convolution 기반 단일 뉴클레오타이드 MLM을 학습해 하위 0.1% 제로샷(zero-shot) 로그 우도비가 집단 내 희귀 변이에 대해 5.5배 enrichment를 보이고 하위 1% 점수를 linkage disequilibrium과 결합하면 AraGWAS 형질 연관 신호에 대해 10.3배 enrichment를 달성함을 입증했습니다([Benegas et al. 2023, PNAS](https://doi.org/10.1073/pnas.2311219120)). 이 원리를 인간 임상 유전학(clinical genetics)으로 확장한 **GPN-MSA**는 86M 매개변수 12층 RoFormer를 100종 전장 genome MSA(whole-genome alignment, WGA) 중 비인간 척추동물 89종과 열 단위로 짝지은 128-bp 인간 구간에 직접 조건화했습니다. 이때 모델이 거의 동일한 인간 염기를 손쉽게 베끼지 못하도록 가장 가까운 영장류 10종은 의도적으로 제외했습니다([Benegas et al. 2025, Nature Biotechnology](https://doi.org/10.1038/s41587-024-02511-w)). 인간 표적 열만 마스킹한 GPN-MSA는 A100 GPU 4장으로 약 3.5시간 만에 학습을 마쳤고 가능한 모든 인간 SNV 약 90억 개에 대해 양방향 가닥에서 계산한 점수의 평균(strand-averaged) 제로샷 **로그 우도비**(log-likelihood ratio, LLR)를 계산했습니다. 이는 `log P(alt | context) − log P(ref | context)`로 정의되어 주어진 서열 문맥에서 alternate allele이 reference allele에 비해 학습된 서열 패턴에 얼마나 부합하는지 상대적으로 정량화합니다. 그 결과 ClinVar, OMIM, gnomAD 전반에서 NT-2.5B와 HyenaDNA를 앞섰고 *SHH* 사지 인핸서 변이 `rs606231231`이나 *F7* 조절 변이 `rs1367115848` 같은 대표적 비코딩 병원성 allele을 정확히 점수화했습니다(Benegas et al. 2025). 비교 깊이를 더 확장한 **GPN-Star**는 척추동물(V), 포유류(M), 영장류(P) 전장 genome MSA에 계통군(clade)별 pooling을 적용한 교차 어텐션(cross-attention)과 중립적 진화 부위를 기준으로 보정(calibration)한 점수(`cLLR`)를 도입한 200M 매개변수 계통 관계를 반영하는(phylogeny-aware) 트랜스포머로 ClinVar missense variant에서 단백질 모델 ESM-1b와 대등하고 OMIM, HGMD, GWAS 비코딩 벤치마크를 선도하며 UK Biobank DeepRVAT 희귀 변이 유전자 발견을 383개에서 402개 유전자로 늘렸습니다(Ye et al. 2026, Nature). 113개 멘델 유전 형질(Mendelian trait)과 83개 복합 형질(complex trait)로 구성되고 무작위 기준 성능이 0.10 AUPRC(area under the precision–recall curve)인 인간 비코딩 변이 벤치마크 **TraitGym**의 체계적 평가는 DNA 언어 모델이 고전적 보존 점수를 앞서는지에 관한 널리 퍼진 오해를 정리했습니다(**그림13-2b**; Benegas et al. 2025, preprint). 비정렬 DNA 언어 모델은 멘델 비코딩 SNV에서 제로샷 점수가 NT-2.5B-multi 0.188, AIDO.DNA-7B 0.173, HyenaDNA-160k 0.165, Caduceus 0.135에 그쳤으며 영역 특화 모델인 SpeciesLM(0.327)과 GPN-Promoter(0.422)조차 phyloP 같은 전통적 보존 점수나 CADD 같은 통합 변이 유해성 점수에 크게 못 미쳤습니다. 이 양상은 메틸화 QTL(methylation QTL, meQTL)에서 GERP(0.717)가 제로샷 NT(0.708)를 근소하게 앞서고 ClinVar에서 CADD(0.997)가 NT(0.975)를 앞선 Dalla-Torre et al. (2025)의 결과와도 맞물립니다. 반면 MSA 조건부 GPN-MSA는 TraitGym 멘델 유전 형질에서 0.694 AUPRC, 복합 형질에서 0.212를 기록해(NT-2.5B-multi 0.136, SpeciesLM 0.135, HyenaDNA-160k 0.118, Caduceus 0.117, GPN-Promoter 0.112, AIDO.DNA-7B 0.109 대비) 전장 genome MSA와 국소 서열 문법을 결합하는 접근법이 인간 비코딩 SNV에서 정렬 열별 보존 점수와 훨씬 큰 규모의 비정렬 인코더를 모두 능가할 수 있음을 보여 주었습니다(Benegas et al. 2025).

![MSA 조건부 GPN-MSA와 GPN-Star 아키텍처 및 TraitGym 제로샷 비코딩 벤치마크](../assets/figures/ch13_fig02_gpn_msa_alignment_vs_unaligned.png)

**그림 13-2. MSA 조건부 DNA 언어 모델과 TraitGym 제로샷 비코딩 벤치마크.** (a) GPN-MSA(86M 12층 RoFormer, 가장 가까운 영장류 10종을 제외한 100종 WGA 중 비인간 척추동물 89종과 짝지은 128-bp 구간, A100 GPU 4장으로 약 3.5시간 학습해 양방향 가닥 평균 `LLR = log P(alt) − log P(ref)`로 인간 SNV 약 90억 개 전체를 점수화; Benegas et al. 2025)와 계통 관계를 반영한 확장판 GPN-Star(척추동물, 포유류, 영장류 MSA와 중립 보정 `cLLR`을 갖춘 200M 매개변수 모델로 UK Biobank DeepRVAT 발견을 383개에서 402개 유전자로 확대; Ye et al. 2026)의 아키텍처입니다. (b) 113개 멘델 유전 형질과 83개 복합 형질에 대한 TraitGym 제로샷 비코딩 변이 영향 AUPRC(기준 성능 0.10; Benegas et al. 2025)로 MSA 조건부 GPN-MSA(0.694 / 0.212)를 영역 특화 GPN-Promoter(0.422 / 0.112) 및 SpeciesLM(0.327 / 0.135), 비정렬 전장 genome 모델 NT-2.5B-multi(0.188 / 0.136), AIDO.DNA-7B(0.173 / 0.109), HyenaDNA-160k(0.165 / 0.118), Caduceus(0.135 / 0.117)와 비교했습니다.

<iframe src="../assets/interactive/ch13-variant-scoring.html" title="SNV와 indel을 비교하는 대화형 DNA 언어 모델 변이 점수화 파이프라인" loading="lazy" style="display:block;width:100%;height:652px;margin:1.5em 0 1em;border:0">

![SNV용 단일 마스크 MLM LLR 점수화와 BRCA1 c.5266dupC 프레임시프트(frameshift) indel용 causal 모델 기반 전체 입력 서열 우도 점수화를 대비하는 대화형 DNA 언어 모델 변이 점수화 파이프라인](../assets/interactive/ch13-variant-scoring.png)

</iframe>

단일 뉴클레오타이드 치환과 *BRCA1* `c.5266dupC` 같은 길이 변화 프레임시프트 삽입 및 결실(insertion and deletion, indel)을 대조해 보면 SNV는 GPN-MSA처럼 단일 통과 양방향 `[MASK]` 점수화가 가능한 반면 단일 위치 마스킹을 적용하기 어려운 삽입과 결실은 Evo 2(14장) 같은 자기회귀(autoregressive) causal 모델에서 reference allele 서열과 alternate allele 서열 각각의 전체 입력 서열 우도를 계산해야 하는 이유가 명확해집니다.

---

## 모델 비교와 실제 분석 워크플로

인코더 기반 DNA 언어 모델을 선택할 때는 토큰화 방식, 문맥 길이, 진화적 학습 데이터를 표적 생물학 과제에 맞추어야 합니다(**표13-2**). 모든 벤치마크를 지배하는 단일 체크포인트는 없습니다. 다종 서브워드 인코더는 파인튜닝 분류 모음(GUE와 NT-18)을 선도하고 MSA 조건부 인코더는 제로샷 인간 SNV 우선순위 결정(prioritization: TraitGym과 ClinVar)을 선도하며 U-Net 디코더(SegmentNT)는 50 kb 범위의 염기 해상도 주석화를 지원합니다. 실제 Python 분석 워크플로에서는 HuggingFace `transformers` 라이브러리로 사전학습 체크포인트를 불러와 임베딩을 추출하거나 특정 염색체를 학습에서 제외한 데이터셋(chromosome-held-out dataset)으로 지도학습 파인튜닝(supervised fine-tuning)을 수행합니다. 이때 체크포인트를 불러오는 과정에서 사용자 정의 모듈 플래그와 소프트웨어 의존성을 주의해야 합니다. Nucleotide Transformer v2나 ModernGENA처럼 표준 HuggingFace 아키텍처에 기반한 모델은 최신 PyTorch 버전에서 매끄럽게 불러와지지만 `zhihan1996/DNABERT-2-117M`처럼 사용자 정의 어텐션 코드를 담은 모델은 `trust_remote_code=True` 설정이 필요하고 사용자 정의 설정에서 튜플 출력 `(hidden_states, ...)`을 반환하며 고정된 Triton이나 FlashAttention 버전 호환성 제약을 만날 수 있습니다(Aspidova et al. 2026). 변이 점수화에서는 reference allele과 alternate allele 서열을 동일한 인접 좌표 안에 변이가 중앙에 오도록 배치하고 정방향(forward)과 역상보(reverse complement) 가닥 양쪽에서 점수를 매기며 paralog(유전자 중복으로 분화된 상동 유전자)나 반복 요소에 존재하는 유사 서열로 인한 정보 누출 위험을 줄이도록 학습과 테스트 간 염색체가 중복되지 않는 데이터 분할(chromosome-disjoint test split)로 검증해야 합니다. 임베딩 기반 탐색 분석(exploratory analysis)은 서열 수준 풀링 벡터(pooled vector)에 cosine similarity(코사인 유사도)나 UMAP(Uniform Manifold Approximation and Projection) 시각화를 결합하며 파인튜닝 분류기는 후속 분석에서의 우선순위 결정을 위해 보정된 확률(calibrated probability)이나 reference allele과 alternate allele 간 점수 차이를 출력합니다.

**표 13-2. 아키텍처, 토큰화, 문맥 길이에 따른 인코더 기반 DNA 언어 모델 비교.**

| 모델 | 연도 | 매개변수 | 토큰화 | 사전학습 데이터 | 문맥 길이 | 핵심 강점 |
|---|---|---|---|---|---|---|
| DNABERT | 2021 | 약 89M | 중첩 3–6-mer (4,101) | 인간 hg38 (2.75B bp) | 512토큰(약 517 bp) | 선구적 DNA BERT 인코더, motif 어텐션 |
| DNABERT-2 | 2024 | 117M | BPE (4,096) | 135종(32.49B bp) | 가변(ALiBi 외삽) | 높은 GUE 효율(1× FLOPs에서 66.80) |
| NT-v1 | 2025 | 500M–2.5B | 비중첩 6-mer (4,104) | 인간 / 1000G 3,202명 / 850종 | 1,000토큰(6 kb) | 대규모 다종 스케일링 연구 |
| NT-v2 | 2025 | 50M–500M | 비중첩 6-mer (4,104) | 850종(174B nt) | 2,048토큰(12 kb) | RoPE + SwiGLU, NT-v2-250M NT-18 MCC 0.769 |
| SegmentNT | 2025 | NT + 1D U-Net | 비중첩 6-mer → 1 bp | 다종 + 14개 주석 | 최대 50 kb | 미학습 20종 염기 해상도 주석화 |
| GROVER | 2024 | 약 86M (12층) | 빈도 균형 BPE (601) | 인간 hg19 | 510토큰(약 2.1 kb) | 최적 인간 BPE 어휘, TF-IDF 기준 모델 검증 |
| GENA-LM | 2024 | 110M–336M | BPE (32,000) | T2T-CHM13 + 1000G + 다종 | 4.5–36 kb (BigBird/RMT) | 희소/메모리 어텐션 기반 장구간 인코더 |
| ModernGENA | 2026 | 135M–377M | BPE | 443종 척추동물 RefSeq (353.6B bp) | ModernBERT + RoPE/Flash | 원활한 HuggingFace 호환성, 강한 NT-18 이득 |
| SpeciesLM | 2024 | 인코더 MLM | 종 조건부 k-mer | 1,500개 진균 genome(806종) | 근위 조절 영역 | 학습에서 제외한 종의 비정렬 motif 복원 |
| GPN-MSA | 2025 | 86M | 단일 뉴클레오타이드 | 100종 척추동물 WGA (비인간 89종) | 128 bp MSA | 제로샷 인간 SNV 선도(TraitGym 0.694) |
| GPN-Star | 2026 | 200M | 단일 뉴클레오타이드 | V/M/P 계통학적 WGA | 계통군별 pooling MSA | 계통 관계를 반영한 cLLR, DeepRVAT 383 → 402 유전자 |

```python
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

model_name = "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

sequence = "ACGTAACGGTACGTATATAAAAGGCCTAGCTAG"
inputs = tokenizer(sequence, return_tensors="pt", truncation=True)

with torch.no_grad():
    outputs = model(**inputs)
    # Extract token embeddings; custom modules such as DNABERT-2 may return outputs[0]
    embeddings = outputs.last_hidden_state
    pooled = embeddings.mean(dim=1)  # Sequence-level representation

# For supervised fine-tuning on labeled regulatory sequences:
classifier = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    trust_remote_code=True,
)
```

---

## 실증 사례 연구: 비코딩 변이 우선순위 결정과 종간 motif 발견

### 멘델 유전 및 복합 형질의 비코딩 변이 우선순위 결정

복합 신경발달장애(neurodevelopmental disorder)와 멘델 유전 질환에서 희귀 및 흔한 비코딩 변이를 해석할 때는 exome의 코딩 영역에서 얻은 연구 결과와 GWAS에서 확인된 비코딩 연관 영역을 세심하게 구별해야 합니다. 자폐스펙트럼장애(autism spectrum disorder, ASD)에서는 35,584명을 대상으로 한 전장 엑솜 시퀀싱(whole-exome sequencing)이 주로 단백질 서열을 변화시키는 희귀 mutation의 분석을 통해 위험 유전자(risk gene) 102개를 규명한 반면([Satterstrom et al. 2020, Cell](https://doi.org/10.1016/j.cell.2019.12.036)) 환자 18,381명과 대조군 27,969명의 전장 유전체 연관 분석에서는 genome-wide significance 기준을 충족한 비코딩 연관 영역 5개와 다중 형질 분석을 통한 추가 연관 영역 7개가 확인되었습니다([Grove et al. 2019, Nature Genetics](https://doi.org/10.1038/s41588-019-0344-8)). 비코딩 연관 블록(linkage block)이나 환자 전장 genome 내부에서 원인 조절 allele을 짚어내는 지점이 바로 DNA 언어 모델이 임상 및 통계 유전학(statistical genetics) 워크플로에 들어오는 자리입니다. 파인튜닝된 프로모터와 조절 평가에서 DNABERT는 *MYO7A* 부근 CTCF motif를 없애는 4-bp 결실과 *SUMF1* 부근 YY1 motif를 파괴하는 단일 뉴클레오타이드 치환처럼 전사인자 결합을 깨뜨리는 기능성 비코딩 mutation을 상위로 우선순위화했습니다(Ji et al. 2021). TraitGym의 멘델 비코딩 형질 113개로 전장 genome 제로샷 우선순위 결정을 확장했을 때(**그림13-2b**) MSA 조건부 GPN-MSA는 0.694 AUPRC를 달성해 비정렬 NT-2.5B-multi(0.188)나 HyenaDNA-160k(0.165)의 세 배를 넘는 AUPRC를 기록했으며 *SHH* ZRS 인핸서 mutation `rs606231231`(축전성 다지증, preaxial polydactyly)과 응고인자 VII(coagulation factor VII) 조절 변이 `rs1367115848` 같은 대표적 비코딩 질환 allele을 정확히 짚어냈습니다(Benegas et al. 2025). 반면 TraitGym의 복합 비질환 형질에서는 제로샷 성능이 급격히 낮아져(GPN-MSA 0.212 AUPRC, 비정렬 모델 0.11–0.14) 강한 정화 선택(purifying selection)을 받는 침투도(penetrance)가 높은 멘델 유전 질환 관련 allele과 약한 선택압 아래 미세한 효과 크기(effect size)를 지니는 다유전자(polygenic) 조절 변이 사이의 차이를 반영합니다. 따라서 계산 점수는 후보 조절 변이를 추천할 뿐 임상적 인과성을 확정하려면 여전히 유전적 colocalization(GWAS 연관 신호와 분자 형질 신호가 동일한 원인 변이를 공유하는지 평가하는 분석), 가족 내 변이 분리 분석(family segregation analysis), 그리고 MPRA(massively parallel reporter assay)나 CRISPR perturbation을 통한 실험 검증이 필요합니다. GPN-Star에서 영장류, 포유류, 척추동물 계통군 전반으로 진화 모델링을 확장하자 개선된 비코딩 점수가 UK Biobank DeepRVAT 발견을 383개에서 402개 유전자로 끌어올려 코호트 수준 유전자 발견으로 이어진다는 점도 입증되었습니다(Ye et al. 2026). 이런 진전에도 임상 보고에서는 서열 기반 사전 정보(prior)를 반드시 allele 빈도(allele frequency), 가족 내 변이 분리 양상(family segregation), 해당 조직에 대응하는 후성유전체(epigenome) 근거와 통합해야 합니다.

### 후성유전체 지도 없는 종간 조절 서열 발견

대다수 비모델 생물에는 ENCODE 규모의 ChIP-seq, ATAC-seq, CAGE 아틀라스가 없으므로 다종 DNA 언어 모델이 진화적 분기를 넘어 조절 구문을 매핑할 수 있는지 시험하게 됩니다. 출판된 세 연구는 종간 전이의 도달 범위와 감쇠 한계를 함께 보여 줍니다. 806종 1,500개 진균 genome에서 SpeciesLM은 마스크드 언어 모델링을 종 정보에 조건화해 *Saccharomyces* 속 너머에서는 3′ UTR의 서열 상동성(sequence homology)이 사라지는데도 학습에서 제외한 *Saccharomyces cerevisiae*의 3′ UTR 내부에서 RNA 결합 단백질 Puf3가 인식하는 조절 motif를 정확히 복원했습니다(Karollus et al. 2024). 후생동물 전반에서는 인간 서열만으로 파인튜닝한 GENA-LM 프로모터 분류기가 마카크, 생쥐, 랫드, 개에서 0.95 부근, 닭과 제브라피시에서 0.85, 초파리와 선충에서 0.70의 종간 전이(cross-species transfer) F1 점수를 기록했습니다(Fishman et al. 2024). 단일 뉴클레오타이드 해상도에서는 SegmentNT가 종 특화 재학습 없이도 14범주 유전체 주석화를 미학습 동식물 20종으로 확장했습니다(Almeida et al. 2025). 진화적 척도 전반에 걸친 이 실증 벤치마크들은 다종 사전학습이 보존된 프로모터, 스플라이싱(splicing), 비번역 영역 문법을 포착해 자료가 부족한 종으로 전이할 수 있지만 계통 특이적 *cis*-조절 회로(*cis*-regulatory wiring)가 분화함에 따라 정확도가 예측 가능하게 낮아진다는 점을 보여 줍니다. 척추동물과 먼 생물종에서는 종 특이적 인핸서와 프로모터를 보정하기 위해 다종 임베딩에 소규모 표적 종 RNA-seq이나 ATAC-seq 파인튜닝 세트를 결합하는 전략이 여전히 필수적입니다.

---

## BERT 계열 DNA 언어 모델의 한계와 전개 방향

다섯 가지 구조적 한계가 인코더 전용 BERT 계열 DNA 언어 모델을 제약하며 14장의 차세대 아키텍처로 이어집니다. 첫째, 이차 `O(L²)` 셀프 어텐션 때문에 대다수 양방향 인코더의 문맥 길이가 512 bp에서 36 kb 사이(GPN-MSA는 128 bp)로 제한되어 Mb 규모의 위상 연관 도메인(topologically associating domain, TAD)과 수백 kb에 걸친 원거리 인핸서–프로모터 루프가 단일 어텐션 통과 범위 밖에 남습니다. 둘째, 순수 DNA 서열만으로 학습된 모델은 세포 상태를 알지 못합니다. 완전히 같은 서열 구간이라도 신경 전구세포에서는 활성 인핸서로 작동하고 간세포에서는 후성유전적으로 침묵하므로 세포 유형 특이적 예측을 위해서는 DNA 표현을 chromatin accessibility, 히스톤 트랙 또는 단일세포 상태와 결합해야 합니다. 셋째, 마스크된 단일 위치 로그 우도비는 단일 뉴클레오타이드 치환은 깔끔하게 처리하지만 서열 전반의 k-mer나 BPE 토큰 경계를 이동시키는 삽입, 결실, inversion, 대형 structural variant에서는 무너집니다. 넷째, 해석 가능성(interpretability)은 여전히 부분적입니다. 어텐션 히트맵과 GROVER의 87% TF-IDF 프로모터 기준 모델은 perturbation이나 희소 오토인코더(sparse autoencoder)로 검증하지 않으면 서열 모델이 진정한 전사인자 motif와 함께 개략적인 GC 조성을 활용할 수 있음을 보여 줍니다. 다섯째, 비정렬 전장 genome 모델은 참조 서열 편향(reference bias)을 물려받고 사전학습 표현 능력(capacity)의 대부분을 반복 DNA 모델링에 소모하는 반면 MSA 조건부 모델은 압도적 연산 효율(NT-2.5B의 A100 GPU 128장 28일 대비 GPN-MSA의 A100 GPU 4장 약 3.5시간)을 얻는 대신 전장 유전체 정렬 coverage에 의존하므로 분화된 진균 3′ UTR처럼 정렬 불가능하거나 계통 특이적인 요소에서는 고전합니다. GENA-LM에서 시작된 pangenome haplotype과 T2T-CHM13 변이 반영은 참조 서열 편향을 줄이는 데 도움이 됩니다.

중첩 6-mer DNABERT에서 BPE와 RoPE 다종 인코더(DNABERT-2, NT-v2, SegmentNT, GROVER, GENA-LM, ModernGENA, SpeciesLM)와 계통 관계를 반영하는 MSA 모델(GPN-MSA, GPN-Star)로 이어진 흐름을 통해 인코더 전용 아키텍처는 서브워드 압축이 전역 분류를 가속하는 지점, 단일 염기 해상도가 스플라이스 접합부를 보호하는 지점, 그리고 전장 genome 진화 조건화가 인간 비코딩 SNV에서 고전적 보존 점수를 뛰어넘는 원리를 확립했습니다. Indel, structural variant, 원거리 염색질 루프에 대한 단일 염기 민감도를 지키면서 남은 이차 계산 복잡도에 따른 서열 길이 한계를 넘어서는 과제가 14장에서 탐구할 이차 미만의 계산 복잡도를 갖는 sub-quadratic 상태 공간 모델(state-space model), 긴 커널을 사용하는 합성곱(long convolution), Mb 규모 하이브리드 아키텍처(hybrid architecture)로의 전환을 규정합니다.
