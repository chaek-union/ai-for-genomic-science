# 14장. 트랜스포머 DNA 인코더, 변이 인식 사전학습과 진화적 조건화

염색체마다 두 자리를 함께 읽는다고 가정해 봅시다. 첫째 집단에서는 염색체의 절반에 `AC`가 있고 나머지에 `GT`가 있습니다. 둘째 집단에서는 절반에 `AT`가 있고 나머지에 `GC`가 있습니다. 두 집단 모두 첫 자리의 A와 G, 둘째 자리의 C와 T가 각각 50%씩 나타납니다. MutBERT의 위치별 allele 빈도 벡터([Long et al. 2025](https://doi.org/10.1093/bioinformatics/btaf229))만으로는 어떤 allele들이 같은 염색체에 있는지(haplotype phase) 구별할 수 없습니다(**그림14-1**).

![allele의 짝이 서로 다른 두 집단의 염색체 여섯 개씩과 그 아래 두 자리에서 똑같은 allele 빈도 막대](../assets/figures/ch14_fig01_same_frequencies.png)

**그림 14-1. 서로 다른 haplotype을 가리는 똑같은 빈도.** 막대 하나가 두 자리를 지닌 염색체 하나입니다. (a) 첫째 집단에서는 A와 C가, G와 T가 함께 있습니다. (b) 둘째 집단에서는 A와 T가, G와 C가 함께 있습니다. 아래의 막대처럼 두 집단 모두 각 자리에서 allele의 빈도가 50%씩이므로 자리마다 따로 구한 빈도로는 두 집단을 구별할 수 없습니다.

하나의 참조 서열로 학습한 모델은 가려진 위치 주변에 어떤 염기가 자주 나타나는지 배울 수 있습니다. 집단의 allele 빈도를 더하면 그 자리의 변이 양상을 알 수 있습니다. 여러 종의 서열을 나란히 맞춘 multiple sequence alignment(MSA)에서는 다른 종의 대응 위치에 어떤 염기가 보존됐는지 살펴볼 수 있습니다([Simon et al. 2024](https://doi.org/10.1038/s41592-024-02354-y)). 유전 변이 하나가 몇 종류의 세포에 영향을 미칠 수 있습니까? 한 연구에서는 유전 변이가 chromatin accessibility에 미치는 영향을 모델로 예측하고 태아와 성인의 세포 유형별로 예측값을 비교했습니다. 흔한 변이에서는 예측한 효과가 특정 세포 유형에 국한되는 경향이 있었습니다. 빈도가 매우 낮은 변이에서는 예측한 효과가 더 크고 여러 세포 유형에 걸쳐 나타나는 경향이 있었습니다([Marderstein et al. 2026](https://doi.org/10.1038/s41588-026-02619-6)). 이 경향만으로는 특정 희귀 변이가 질환을 일으키는지 알 수 없습니다.

---

## 유전체 언어 모델의 여섯 가지 아키텍처 계열

이제 20종이 넘는 공개 가중치 DNA 언어 모델이 조절, 스플라이싱(splicing), 병원성(pathogenicity) 벤치마크에서 경쟁하지만 이들은 근본적으로 다른 서열 혼합 연산자와 감독 신호에 의존합니다. 이 모델들을 여섯 가지 아키텍처 계열로 묶어 보면 63.6M 매개변수 인코더가 짧은 염색질 구간에서 2.5B 매개변수 트랜스포머를 앞서는 이유, 86M 매개변수 정렬 모델이 서열 정렬을 사용하지 않는 7B 매개변수 모델의 멘델 변이 정확도를 세 배 이상 뛰어넘는 이유, 그리고 Mb 규모 조절 예측에 이차 미만 복잡도(sub-quadratic) 또는 다중 해상도 아키텍처가 필요한 이유가 분명해집니다(**표14-1**). 이 분류 체계는 4장의 내용을 반복하지 않고 보완합니다. 4장(**그림4-2–4-7**)이 네 가지 기본 층(1차원 CNN, 양방향 LSTM, 셀프 어텐션, 하이브리드 도식)의 국소 연산 원리를 대조했다면 **그림14-2**는 2020–2026년의 유전체 언어 모델 여섯 계열이 위치 사이의 정보를 섞는 방식을 보여 줍니다. 마찬가지로 4장(**그림4-8**)이 입력 문맥 길이 대 출력 해상도를 그렸다면 **그림14-3**는 사전학습 토큰 규모(30억에서 9조 뉴클레오타이드) 대 매개변수 수(100만에서 400억 매개변수)라는 직교 스케일링 비교 공간(scaling plane)을 보여 줍니다.

![인코더, 디코더, U-Net, 상태 공간, 하이브리드, 정렬 모델에서 DNA 위치 열 개의 입력과 출력을 잇는 선을 그린 작은 그림 여섯 개](../assets/figures/ch14_fig02_six_ways_to_mix.png)

**그림 14-2. 위치 사이의 정보를 저마다 다르게 섞는 여섯 계열.** 아래가 DNA 입력이고 위가 출력입니다. (a) 인코더에서는 출력 하나(남색)가 모든 위치를 씁니다. (b) 디코더에서는 현재와 그 앞의 위치만 씁니다. (c) U-Net은 서열을 줄였다가 원래 길이로 되돌리고 skip connection으로 세부 정보를 전달합니다. (d) 상태 공간 모델은 기억을 한 위치에서 다음 위치로 넘깁니다. (e) 하이브리드는 어텐션 아래에 long convolution이나 상태 공간 층을 둡니다. (f) 정렬 모델은 가려진 인간 염기(진한 칸)를 이웃 염기와 다른 종의 같은 열(테두리)로 채웁니다. (d)와 (e)에는 한 방향으로 읽는 경우만 그렸습니다.

![사전학습 염기 30억에서 9조 개, 가중치 160만에서 400억 개에 걸친 DNA 모델 열다섯 개를 계열별 색으로 나타낸 산점도](../assets/figures/ch14_fig03_size_and_data.png)

**그림 14-3. 크기가 만 배 넘게 차이 나는 DNA 모델.** 모델 15개가 사전학습에서 읽은 염기 수와 가중치 수이며 색은 계열을 나타냅니다. 두 축 모두 로그 눈금입니다. 정렬을 쓰는 모델(청록색)은 가까운 종이 진화 과정에서 보존된 염기를 알려 주므로 크기가 작아도 많은 근거를 담습니다. 이 그림은 규모를 나타내며 정확도를 나타내지 않습니다.

세 가지 설계 축이 여섯 계열을 가릅니다(**표14-1**). 토큰 혼합이 이차(`O(L²)`)로 확장되는지 이차 미만(`O(L)`에서 `O(L log L)`)으로 확장되는지, 학습 신호가 양방향 마스킹 기반인지, causal 자기회귀 기반인지, 잠재 표현 예측(latent-predictive) 기반인지, 그리고 여러 종의 서열을 학습하면서 진화 정보를 암묵적으로 습득하는지, 아니면 명시적인 진화적 서열 정렬을 제공받는지입니다. 인코더 전용 MLM 및 잠재 표현 예측 트랜스포머(14장)는 512 bp–36 kb 구간에서 파인튜닝(fine-tuning) 분류와 한 번의 순전파(single-pass) SNV 마스킹에 강점을 보입니다. 밀집 어텐션 Gene42에서 Omni-DNA, GENERator-v2, CARBON, 인간 pangenome 모델 Genos에 이르는 디코더 전용 생성 causal language model (CLM; 17장)은 indel을 포함하는 전체 서열의 우도를 평가하고 *de novo* 서열 설계를 지원합니다. 다중 해상도 U-Net 하이브리드(15장)는 Mb 규모 DNA를 병목층의 압축된 bin으로 다운샘플링한 뒤 skip connection으로 1-bp 기능 트랙을 복원합니다. 선택적 상태 공간 모델(state-space model, SSM)과 양방향 BiMamba는 어텐션 대신 선형 시간 `O(L)`의 recurrent 연산을 사용하면서 역상보 등변성(reverse-complement equivariance)을 반영하며 sub-quadratic 멀티 하이브리드는 long convolution이나 Mamba2 층 사이에 희소 RoPE 기반 어텐션(sparse rotary attention)을 끼워 넣어 Mb 처리량과 정밀한 연상 회상(associative recall)을 결합합니다(16장). 마지막으로 진화 MSA 및 검색 조건부 모델(14장)은 인간 locus를 상동 척추동물 서열과 직접 짝지어 정화 선택(purifying selection) 신호를 소형 모델에 응축함으로써 제로샷(zero-shot) 인간 SNV 우선순위 결정에서 선두를 차지합니다.

**표 14-1. 서열 연산자, 사전학습 목적과 교재 배치에 따른 여섯 가지 유전체 언어 모델 아키텍처 계열 비교.**

| 아키텍처 계열 | 핵심 연산자와 문맥 길이 | 사전학습 목적 | 대표 모델 | 핵심 유전체 강점 | 수록 장 |
|---|---|---|---|---|---|
| 인코더 전용 MLM / JEPA | 양방향 셀프 어텐션 (512 bp–36 kb) | MLM 또는 여러 view 간 잠재 표현의 불변성 학습(multi-view latent invariance) | DNABERT-2, NT-v2, DNAGrinder, ModernGENA, UKBioBERT, GenoJEPA | 파인튜닝 분류, probing, 한 번의 순전파 SNV 마스킹 | 14장 |
| 디코더 전용 생성 CLM | Causal 어텐션 또는 전문가 혼합(mixture of experts, MoE) 디코더 (4 kb–1 Mb) | 자기회귀 다음 토큰 예측 | Gene42, Omni-DNA, GENERator-v2, CARBON, Genos | Indel 우도 계산, pangenome 모델링, 유도된 서열 설계 | 14장, 17장 |
| 다중 해상도 U-Net 하이브리드 | 스트라이드-2 CNN + 병목 어텐션 + skip connection 기반 디코더 (50 kb–1 Mb) | 다중 트랙 지도학습 또는 MLM + 사후학습 | SegmentNT, Borzoi, AlphaGenome, NTv3 | Mb locus 전반의 1-bp 기능 예측 | 15장 |
| 선택적 SSM / BiMamba | 입력 게이트 `O(L)` recurrent 연산 (131 kb–1 Mb) | Causal CLM 또는 역상보 등변 MLM | S4, Mamba, Caduceus-Ph, Caduceus-PS | 선형 시간 단일 염기 확장, 이중가닥 대칭성 | 16장 |
| Sub-quadratic 멀티 하이브리드 | Long convolution 또는 Mamba2 + RoPE 기반 어텐션 (131 kb–1 Mb) | Causal CLM 또는 양가닥 MLM + MoE | HyenaDNA, Evo 1, Evo 2, HybriDNA, JanusDNA | Mb 처리량과 장거리 연상 회상 결합 | 16장 |
| 진화 MSA / 검색 조건부 | 열 정렬 또는 갭 제거 종간 어텐션 (128 bp–13.3 kb) | 척추동물 서열 조건부 인간 염기 마스킹 예측 | GPN-MSA, GPN-Star, RAGenome | 제로샷 인간 비코딩 및 missense SNV 점수화 | 14장 |

**그림14-3**에 나타낸 규모만으로 정확도가 결정되는 경우는 드뭅니다. 잠재 표현 예측 목적, 집단 변이 또는 척추동물 정렬을 갖춘 52M–200M 소형 모델이 인간 조절 과제에서 서열 정렬을 사용하지 않는 수십억 매개변수 모델과 맞먹거나 앞서는 일이 일상적입니다.

---

## 초기 DNABERT에서 현대 트랜스포머 인코더로의 진화

**DNABERT**는 11장에서 다룬 양방향 BERT 인코더를 유전체에 적용해 널리 채택된 첫 모델입니다([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)). BERT-Base와 같은 12개 인코더 층, 768차원 은닉 상태, 12개 어텐션 헤드, 약 89M 매개변수 구조로 인간 GRCh38/hg38의 모호성 기호가 없는 염기 27.5억 개에서 최대 512개의 중첩 k-mer 토큰(*k* = 3–6)을 입력으로 사전학습했으며 6-mer 기준 토큰 어휘 크기는 4,101개였습니다. 중첩 6-mer 하나만 마스킹하면 인접 토큰을 통해 여섯 염기가 모두 노출되므로(13장) DNABERT는 **연속 구간 마스킹**(contiguous span masking)을 도입해 서로 인접한 *k*개의 중첩 토큰을 하나의 연속 구간으로 묶어 동시에 마스킹하여(처음 100,000단계는 15%, 마지막 20,000단계는 20% 마스킹) 양쪽 주변 서열의 문맥만으로 복원하도록 했습니다([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)). 비지도 마스크 복원만으로 파인튜닝 이전에 프로모터, 스플라이스 부위, 반복 서열, 보존 motif가 별도 군집으로 분리되었고 어텐션 헤드가 CTCF motif 같은 결합 부위에 집중되었습니다. 파인튜닝된 DNABERT는 소규모 레이블로도 프로모터, ChIP-seq, 스플라이스 부위에서 높은 정확도를 냈으며 *MYO7A* 부근 CTCF 결합 motif 내 4-bp 결실과 *SUMF1* 부근 YY1 결합 motif 치환 같은 조절 변이를 포착했습니다([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)).

<iframe src="../assets/animations/masked-dna.html?v=2" title="양쪽 이웃 염기로부터 숨겨진 여섯 염기를 예측하는 두 개의 새 DNA 서열" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![양쪽 이웃 염기로부터 숨겨진 여섯 염기를 예측하는 두 개의 새 DNA 서열](../assets/animations/masked-dna.png)

</iframe>

이 애니메이션은 모의 서열로 소형 1층 모델을 학습시키므로 화면의 모든 확률은 실제로 계산된 값입니다. 6-mer 하나의 길이에 해당하는 인접 여섯 염기가 숨겨져 있습니다. 모델은 양쪽 염기로부터 숨겨진 염기를 추측하고 정답을 확인해 가중치를 조정합니다. 1,000개 서열을 거친 뒤에는 누구도 motif 레이블을 주지 않았는데도 이웃 서열에 따라 `TATAAA` 또는 `AATAAA`를 채워 넣습니다. DNABERT는 트랜스포머와 인간 유전체로 바로 이런 연습을 통해 학습합니다.

> **[선택 심화: 수학]**
>
> *DNA 인코더의 셀프 어텐션과 멀티헤드 라우팅(self-attention and multi-head routing)*
>
> 길이 *L*의 토큰 임베딩 서열 `e_1, e_2, …, e_L`(BERT-Base 기준 차원 `d = 768`)이 주어지면 각 어텐션 헤드는 토큰을 헤드당 차원 `d_k`의 Query, Key, Value 벡터(`Q_i = W_Q × e_i`, `K_j = W_K × e_j`, `V_j = W_V × e_j`, 여기서 `W_Q`, `W_K`, `W_V`는 학습된 투영 행렬이고 `i`, `j`는 토큰 위치 인덱스)로 투영해 모든 쌍을 점수화합니다.
>
> `score_ij = (Q_i ⋅ K_j) / √d_k`,   `attention_ij = exp(score_ij) / ∑_m exp(score_im)`
>
> 모든 위치 `j`에 걸쳐 가중된 Value를 합산하면(`m`은 소프트맥스 분모의 합산 인덱스) 문맥이 통합된 출력 `output_i = ∑_j attention_ij × V_j`를 얻습니다. 총 *h*개의 병렬 헤드(DNABERT에서는 12개)는 서로 다른 부분공간에서 motif, GC 함량, 스플라이스 경계, 반복 서열을 동시에 추적한 뒤 출력 투영 행렬 `W_O`를 거쳐 `MultiHead(Q, K, V) = Concat(head_1, …, head_h) × W_O`로 결합합니다. 5′ splice donor site의 `GT` 서열과 엑손 인핸서 사이의 높은 어텐션은 검증 가능한 가설을 제시하지만 어텐션 가중치만으로 단백질 결합이나 3차원 염색질 루프가 입증되지는 않습니다(11장).

<iframe src="../assets/interactive/ch14-ctcf-attention.html" title="단일 뉴클레오타이드 변이에 따른 CTCF motif 셀프 어텐션 히트맵 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:788px;margin:1.5em 0 1em;border:0">

![20-bp DNA 구간에서 온전한 CTCF 핵심 motif에 집중된 어텐션과 핵심부 변이 시 분산되는 양상을 보여 주는 20x20 대화형 셀프 어텐션 히트맵](../assets/interactive/ch14-ctcf-attention.png)

</iframe>

20-bp CTCF 구간에서 개별 염기를 치환해 보면 핵심 motif(위치 5–12) 내부 변이는 셀프 어텐션 가중치를 분산시키는 반면 중립적 주변부 치환은 motif 중심 어텐션을 유지합니다. 그럼에도 DNABERT의 512토큰 상한, 중첩 k-mer 연산 부담과 단일 종 코퍼스는 후속 인코더의 빠른 등장을 이끌었습니다.

후속 인코더는 아키텍처 현대화와 다종 사전학습으로 이 한계를 넘어섰습니다. **DNABERT-2**는 117M 매개변수 인코더에 4,096토큰 BPE, 학습 길이 너머로 외삽하는 선형 거리 페널티인 **선형 편향 어텐션**(Attention with Linear Biases, ALiBi), FlashAttention과 GEGLU를 결합해 135종(32.49B 염기, 262B 토큰)으로 사전학습했습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). 28개 데이터셋의 GUE에서 DNABERT-2는 평균 66.80을 기록해 매개변수 약 1/21 수준(117M vs 2,537M)과 GPU 시간 약 1/92 수준으로 2.5B 매개변수 Nucleotide Transformer 다종 모델(66.93)에 맞먹었고 DNABERT-6(60.51)을 3.25배 낮은 연산량으로 28개 중 23개 과제에서 앞섰습니다(상대 FLOPs: DNABERT-2 1.00×, DNABERT-6 3.25×, NT-2.5B-multi 19.44×). 나란히 **Nucleotide Transformer**([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z))는 규모, 인간 집단 다양성, 계통학적 다양성을 체계적으로 대조했습니다. **NT-v1**은 비중첩 6-mer(어휘 4,104, 1,000토큰 = 6 kb)로 `500M-human-ref`(480M 매개변수, 3.2B nt, GUE 55.43), `500M-1000G`(480M, 58.23), `2.5B-1000G`(2,537M, 3,202개 유전체, 20.5T nt, 61.41), `2.5B-multispecies`(2,537M, 850종, 174B nt, 66.93)를 구축해 인간 표본 수나 매개변수 규모보다 사전학습 데이터가 포괄하는 계통학적 범위(phylogenetic breadth)가 더 중요할 수 있음을 보여 주었습니다(**그림14-4**; [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)). **NT-v2**(다종 50M–500M)는 회전 위치 임베딩(Rotary Position Embeddings, RoPE), bias 항이 없는 SwiGLU와 2,048토큰(12 kb) 구간을 도입했고 NT-v2-250M이 NT-2.5B보다 10배 적은 매개변수로 NT-18 최고 평균 MCC 0.769(BPNet 0.665 대비)를 기록했습니다. NT에 1차원 U-Net 디코더를 결합한 모델이 15장에서 다룰 SegmentNT입니다.

![한 사람, 두 번의 3,202명, 850종, 135종을 나타낸 줄과 모델 크기를 나타낸 원, 그리고 55.43에서 66.93에 이르는 GUE 점수](../assets/figures/ch14_fig04_species_or_people.png)

**그림 14-4. 사람이나 가중치를 늘릴 때보다 종을 늘릴 때 더 컸던 효과.** 위의 네 줄은 Nucleotide Transformer의 여러 판이고 점선 아래 줄은 DNABERT-2입니다. 원의 넓이는 가중치 수에 비례합니다. 인간 유전체로 학습한 모델의 점수는 호박색, 여러 종으로 학습한 모델의 점수는 청록색입니다. 점수 축은 50에서 시작합니다. 동물 그림은 여러 종을 대표합니다. 자료: [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z), [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006).

여섯 가지 후속 인코더는 어휘 균형, 연산 효율, 문맥 길이, 분류군 정보를 이용한 조건화(taxonomic conditioning)를 한층 정교화했습니다(**표14-2**). **GROVER**는 토큰 빈도를 균형화한 601토큰 BPE, 510토큰(약 2.1 kb) 구간, 2.2% 마스킹으로 인간 hg19 전용 12층(약 86M) 인코더를 학습해 Prom300 99.6% MCC와 CTCF 60% MCC를 달성하면서 중요한 대조 실험을 보고했습니다. 단순 TF-IDF bag-of-tokens 기준선만으로도 NT 프로모터 검출에서 이미 87% MCC를 얻으므로 적절한 대조 실험으로 검증하지 않으면 실제 조절 서열 문법이 아니라 단순한 k-mer 조성만으로 높은 점수가 나올 수 있습니다([Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0)). GROVER는 Hi-C 접촉 정보 없이 1차원 서열만 학습하므로 3차원 인핸서-프로모터 추론에는 외부 후성유전체 자료가 필요합니다. **GENA-LM**(110M, 336M BERT 및 BigBird 희소 어텐션)은 32,000토큰 BPE를 T2T-CHM13과 1000 Genomes SNP 및 다종 서열(480B–1,072B bp)로 학습해 문맥 길이를 4.5 kb에서 36 kb로, 나아가 Recurrent Memory Transformer (RMT)로 확장했습니다([Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310)). **DNAGrinder**(`dnaGrinder`)는 63.6M 매개변수에 메모리 효율형 4,096토큰 BPE(토큰당 약 5 bp), ALiBi, FlashAttention-2, SwiGLU를 결합해 반복 서열을 걸러낸 GRCh38, 1000 Genomes Project 참여자 3,202명의 phasing된 유전체 서열과 794종의 69B 토큰으로 효율 경계를 끌어올렸습니다([Zhao et al. 2024a](https://doi.org/10.48550/arxiv.2409.15697)). 30개 동일 과제(GUE 28개와 인핸서 2개; **그림14-5**)에서 DNAGrinder는 상대 FLOPs 1.0×로 평균 73.01을 기록해 DNABERT-2(117M, 1.8×, 70.86), NT-2500M-multi(2,537M, 29.4×, 68.32), NT-50M-multi-V2(56M, 0.6×, 67.70), NT-500M-1000G(480M, 5.6×, 64.25), HyenaDNA-1K(1.6M, 56.99)를 모두 앞섰고 12-GB GPU에서 17,000토큰 이상, 80-GB GPU에서 140,000토큰 이상의 입력 서열까지 추론 단계에서 처리했습니다(대형 인코더가 메모리 초과로 멈춘 120-kb 종 분류에서 100% 정확도 vs HyenaDNA-160K 64.22%). **ModernGENA**는 443종 척추동물 RefSeq(353.6B bp)에 ModernBERT(135M, 377M, RoPE, FlashAttention)를 적용해 원활한 HuggingFace 호환성과 뚜렷한 NT-18 사전학습 이득을 확인했습니다(12장 **그림12-8**; [Aspidova et al. 2026](https://doi.org/10.64898/2026.04.21.719816)). **SpeciesLM**은 1,500개 진균 유전체(806종) 입력 앞에 명시적 종 토큰을 붙여 정렬 없이도 보존된 3′ 비번역 영역(untranslated region, UTR) motif를 복원했으며([Karollus et al. 2024](https://doi.org/10.1186/s13059-024-03221-x)) 이와 함께 AgroNT와 PlantCaduceus 같은 식물 계통군 특화 모델(plant-clade models)도 개발되었습니다([Benegas et al. 2025b](https://doi.org/10.1016/j.tig.2024.11.013)). 끝으로 **Gene42**는 GRCh38과 척추동물 14종(다종 8.1B 토큰)에서 학습한 단일 뉴클레오타이드 LLaMA형 자기회귀 디코더(500M Gene42-B, 1.1B Gene42-L, SwiGLU, RMSNorm, 회전 주파수를 낮춘 RoPE(reduced-frequency RoPE))를 웨이퍼 규모 하드웨어에서 4k에서 192k 토큰까지 연속 확장해 순수 밀집 셀프 어텐션의 한계를 시험했습니다([Vishniakov et al. 2025](https://doi.org/10.48550/arxiv.2503.16565)). Gene42-L은 65 kb에서 perplexity 1.61(복원 정확도 0.789), 192 kb에서 1.85(복원 0.70), Genomic Benchmarks 정확도 95.3%(vs DNABERT 92.5%, HyenaDNA 91.3%)를 기록해 밀집 단일 염기 어텐션의 정밀도와 함께 192 kb에서 `O(L²)` 확장을 지탱하는 데 필요한 특수 하드웨어 부담을 동시에 드러냈습니다.

![가중치 수와 평균 점수에 따라 놓은 인코더 여섯 개. 작은 DNAGrinder가 맨 위에 있고 큰 NT가 그 아래에 있다](../assets/figures/ch14_fig05_accuracy_and_size.png)

**그림 14-5. 큰 인코더보다 점수가 높은 작은 인코더.** 로그 축의 가중치 수에 따른 30개 과제의 평균 점수입니다. 점의 넓이는 연산량에 비례하며 × 앞의 숫자는 DNAGrinder(청록색)를 1로 둔 상대 연산량입니다. HyenaDNA는 연산량을 적지 않아 빈 점으로 그렸습니다. NT small은 가중치 480M개인 NT입니다. 여기서 NT-v2는 가중치 56M개인 판입니다. 점수 축은 55에서 시작합니다. 자료: [Zhao et al. 2024a](https://doi.org/10.48550/arxiv.2409.15697).

**표 14-2. 트랜스포머 DNA 인코더, 변이 인식 모델, 잠재 표현 예측 인코더 및 진화적 조건화 모델 비교.**

| 모델 | 연도 | 매개변수 | 토큰화 | 사전학습 코퍼스 | 문맥 길이 | 핵심 강점 |
|---|---|---|---|---|---|---|
| DNABERT | 2021 | 약 89M | 중첩 3–6-mer (4,101) | 인간 hg38 (2.75B bp) | 512토큰 (약 517 bp) | 선구적 DNA BERT, motif 어텐션 |
| DNABERT-2 | 2024 | 117M | BPE (4,096) | 135종 (32.49B bp) | 가변 (ALiBi) | 1.00× FLOPs에서 GUE 66.80 |
| NT-v1 | 2025 | 500M–2.5B | 비중첩 6-mer (4,104) | 인간 / 1000G / 850종 | 1,000토큰 (6 kb) | 다종 스케일링 기준 연구 |
| NT-v2 | 2025 | 50M–500M | 비중첩 6-mer (4,104) | 850종 (174B nt) | 2,048토큰 (12 kb) | RoPE + SwiGLU, NT-18 MCC 0.769 |
| GROVER | 2024 | 약 86M | 균형 BPE (601) | 인간 hg19 | 510토큰 (약 2.1 kb) | 균형 BPE, 87% TF-IDF 대조 |
| GENA-LM | 2024 | 110M–336M | BPE (32,000) | T2T-CHM13 + 1000G + 다종 | 4.5–36 kb (BigBird/RMT) | 희소/메모리 긴 구간 인코더 |
| DNAGrinder | 2024 | 63.6M | ME-BPE (4,096, 약 5 bp/토큰) | 인간 hg38 + 1000G + 794종 | 2.3k 학습, >140k 추론 | 1.0× FLOPs에서 30과제 평균 73.01 |
| ModernGENA | 2026 | 135M–377M | BPE | 443종 척추동물 RefSeq (353.6B bp) | ModernBERT + RoPE | 표준 HuggingFace 호환, NT-18 이득 |
| SpeciesLM | 2024 | 인코더 MLM | 종 조건부 k-mer | 1,500개 진균 유전체 (806종) | 근위 조절 영역 | 서열 정렬 없이 진균 3′ UTR motif 복원 |
| Gene42 | 2025 | 500M–1.1B | 단일 뉴클레오타이드 | GRCh38 + 14종 척추동물 | 4k → 192k 밀집 CLM | 65–192 kb 밀집 어텐션 |
| MutBERT | 2025 | 86M | 단일 뉴클레오타이드 allele 분포 | 1000G 3,202개 유전체 | 512 bp (NTK-RoPE) | 확률적 입력, TFBS 점수 68.29(MCC × 100) |
| BMFM-DNA | 2025 | ModernBERT | BPE (4,096) + 121 SNP 기호 | GRCh38 + 2,000만 dbSNP (약 60B nt) | 1–10 kb (2,048토큰) | 명시적 biallelic SNP/indel 토큰 |
| UKBioBERT / UKBioFormer | 2026 | DNABERT-2 + Enformer | BPE (4,096) | >1,300만 UK Biobank EUR 변이 | 최대 100 kb (H100) | 유전자 군집화, *JUP* eQTL 효과 방향 71% |
| GenoJEPA | 2026 | 6M / 52M | 16-bp 패치 | 850종 (약 193B nt) | ModernBERT (16k 안정) | JEPA + SIGReg, 55과제 0.7036 MCC |
| GPN-MSA | 2025 | 86M | 단일 뉴클레오타이드 | 100종 척추동물 WGA (비인간 89종) | 128 bp MSA | TraitGym 멘델 AUPRC 0.694 |
| GPN-Star | 2026 | 200M | 단일 뉴클레오타이드 | V/M/P 계통학적 WGA | 계통군 풀링 MSA | 계통 cLLR, DeepRVAT 383 → 402 |
| RAGenome | 2026 | 168M | 단일 뉴클레오타이드 (갭 제거) | 100종 척추동물 WGA (89종 검색) | 13,312 nt (최대 80k 토큰) | WGA 내 73% 갭 토큰 제거, BEND MCC 0.60 |

---

## 변이 인식 사전학습, 잠재 표현 예측과 합성곱 기준선

무작위 초기화 대조 평가(random-initialization audit)는 참조 유전체 MLM의 뚜렷한 상한을 드러냈습니다(12장 **그림12-8**). 고용량 서브워드 트랜스포머는 사전학습에 크게 의존하지만 짧은 조절 과제에서는 무작위 초기화된 소형 합성곱 모델이 훨씬 큰 사전학습 MLM 인코더와 맞먹거나 앞서는 경우가 잦습니다. 두 가지 구조적 맹점이 이 상한을 만듭니다. 첫째, 반수체 참조 유전체 assembly는 인간 집단의 allele 다양성을 감추므로 인코더가 생물학적으로 허용되는 변이(tolerated variation)와 유해한 변이(deleterious variation)를 구분하도록 예측 점수를 보정하기 어렵습니다. 둘째, 가려진 입력 수준의 토큰(surface tokens)을 복원하는 학습은 상위 수준의 조절 정보보다 반복 k-mer 통계를 외우는 데 표현 용량을 소모합니다. 2025–2026년의 세 가지 돌파구가 이 병목을 정면으로 겨냥했습니다(**그림14-6**~**그림14-9**).

첫째, **변이 인식 사전학습**(variant-aware pretraining)은 인간 집단 변이를 인코더 입력에 직접 주입합니다(**그림14-6a**). **MutBERT**(86M 매개변수, 12층 RoPE)는 고정된 참조 염기 대신 1000 Genomes Project 참여자 3,202명의 고심도 시퀀싱 유전체에서 계산한 각 위치별 네 염기(A, C, G, T)의 연속 allele 빈도 분포(빈도 2% 미만 제외)를 입력으로 삼아 L20 GPU 4장으로 6일 만에 학습했습니다([Long et al. 2025](https://doi.org/10.1093/bioinformatics/btaf229)). GUE와 NT-18의 23개 과제 평균에서 MutBERT는 매튜스 상관계수에 100을 곱한 점수(MCC × 100)로 66.36을 기록해 참조 전용 대조 모델 MutBERT-Ref(64.64), DNABERT-2(64.62)와 인간 전용 NT-500M을 모두 앞섰으며 GUE 전사인자 결합 부위(TFBS) 예측에서 최고 점수(같은 척도에서 68.29)를 얻었습니다. 기호적 접근을 택한 **BMFM-DNA**는 dbSNP 변이 2,000만 개(SNP, 삽입, 결실)를 121개 biallelic 변이 기호 체계로 부호화하고 4,096토큰 SentencePiece BPE와 ModernBERT를 결합해 1–10 kb 구간(약 60B 뉴클레오타이드)을 학습했습니다([Li et al. 2025a](https://doi.org/10.48550/arxiv.2507.05265)). BMFM-DNA는 프로모터, TFBS, 스플라이스 부위, lentiMPRA에서 참조 전용 BMFM-DNA-REF를 앞섰고 약 3분의 1 수준의 사전학습량으로 DNABERT-2와 대등한 성능을 냈습니다. 바이오뱅크 규모로 확장한 **UKBioBERT**는 유럽계 UK Biobank 참여자 약 30만 명에서 얻은 1,300만 개 이상의 치환, 삽입, 결실 변이로 DNABERT-2 사전학습을 이어 갔습니다([Liu et al. 2026a](https://doi.org/10.1038/s44387-026-00103-4)). 가중치가 고정된(frozen) UKBioBERT 임베딩은 비교 대상 약 15개 모델 중 가장 선명한 유전자 기능 군집화를 보였고 이를 가지치기한 Enformer 분기와 융합한 **UKBioFormer**는 GTEx 670명의 개인별 발현 예측에서 예측력이 높은 유전자(PCC > 0.6)의 63.3%에서 Personalized Enformer를 앞섰으며 *JUP* eQTL(expression quantitative trait locus) 효과 방향 예측 정확도(전체 120개 중 상위 30개)를 71%로 끌어올렸습니다(Personalized Enformer 68%, Enformer 53%, 무작위 50% 대비; **그림14-6b**).

![염기 하나씩으로 된 기둥과 두 allele로 나뉜 기둥, 그리고 50%에서 71%에 이르는 부호 정확도의 막대](../assets/figures/ch14_fig06_variants_in_the_input.png)

**그림 14-6. 입력에 넣을 수 있는 집단의 변이.** (a) 참조 유전체는 위치마다 염기 하나를 모델에 줍니다. MutBERT는 유전체 3,202개에서 각 allele이 차지하는 비율을 읽으므로 변이가 있는 위치는 혼합입니다(산호색). 서열과 비율은 예시입니다. (b) *JUP*의 eQTL 120개 가운데 효과가 큰 30개에서 각 모델이 효과의 방향을 맞힌 비율입니다. UKBioFormer(호박색)는 UK Biobank 참여자의 변이를 학습했습니다. 자료: [Long et al. 2025](https://doi.org/10.1093/bioinformatics/btaf229), [Liu et al. 2026a](https://doi.org/10.1038/s44387-026-00103-4).

둘째, **GenoJEPA**는 **joint-embedding predictive architecture**(JEPA)를 DNA에 적용해 마스크드 토큰 복원 자체를 없앴습니다([Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255)). 850종 서열(약 193B 뉴클레오타이드)을 비중첩 16-bp 패치로 나누어 ModernBERT 인코더(GenoJEPA-B 52M 12층, GenoJEPA-T 6M 4층)에 입력한 뒤 원래 서열에서 추출한 부분 구간인 global crop 2개(65–80%)와 local crop 6개(35–40%)를 16차원 잠재공간으로 투영해 모든 view를 전역 평균에 MSE로 정렬하고 무작위 1차원 투영을 표준 정규분포의 특성함수(standard Gaussian characteristic function)에 맞추는 **SIGReg**로 표현 붕괴(representation collapse)를 막았습니다. 55개 과제(Genomic Benchmarks, GUE, NT-18)에서 52M GenoJEPA-B는 파인튜닝 평균 0.7036 MCC로 494M NT-v2(0.6835)와 DNABERT-2(0.6745)를 앞섰으며 인코더를 고정한 probing(frozen probing)에서는 0.5886 MCC로 NT-v2(0.5185)와 DNABERT-2(0.5291)와의 격차를 더 벌렸습니다(**그림14-7**). 6M GenoJEPA-T(0.5402)조차 probing에서 모든 기준선을 넘어섰습니다.

![한 서열에서 잘라 낸 긴 조각 두 개와 짧은 조각 여섯 개, 중심으로 모이는 점 여덟 개, 그리고 GenoJEPA가 NT-v2보다 높은 막대](../assets/figures/ch14_fig07_views_not_masks.png)

**그림 14-7. 빈칸 채우기가 아니라 조각 사이의 일치로 학습하는 GenoJEPA.** (a) 한 서열에서 잘라 낸 긴 조각 두 개(진한 남색)와 짧은 조각 여섯 개(연한 남색)가 인코더를 지납니다. 학습은 이 점들을 공통 평균(청록색)으로 모읍니다. 점의 위치는 모식도입니다. (b) 가중치 5,200만 개인 GenoJEPA와 4억 9,400만 개인 NT-v2의 55개 과제 평균 MCC입니다. 위는 파인튜닝한 경우이고 아래는 가중치를 고정한 경우입니다. 자료: [Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255) (preprint).

셋째, **ConvNova**는 이중 분기 게이팅을 적용한 **dilated convolution**(gated dilated convolution, 커널 9, 확장률 최대 4, 인간 GRCh38 단일 염기 MLM)으로 이루어진 1.7M 매개변수 인코더로 순수 합성곱을 재조명했습니다([Yu et al. 2025a](https://doi.org/10.48550/arxiv.2502.18538)). DNABERT-2(117M)보다 약 70배, NT-v2(500M)보다 약 290배 적은 매개변수로도 ConvNova는 NT-18의 18개 과제 중 15개에서 DNABERT-2를, 18개 중 12개에서 NT-v2를 앞섰고(히스톤 표지에서 +5.8% 우위, 스플라이스 부위와 프로모터는 NT-v2 우세) BEND 유전자 영역 예측(gene-finding)에서 0.55 MCC를 기록해 DNABERT-2(0.43)와 HyenaDNA(0.35)를 상회했습니다(**그림14-8**). 다운샘플링이 무너지는 지점에서 dilated convolution이 스플라이스 정밀도를 지키는 원리는 15장에서 해부합니다. 이 모델들을 종합하는 4단계 사전학습 코퍼스(**그림14-9**)는 제로샷 인간 SNV에서 높은 정확도를 얻으려면 네 번째 단계인 명시적 진화 정렬과 검색으로 올라가야 함을 보여 줍니다.

![가중치 500M, 117M, 1.7M개를 나타낸 정사각형과 18칸 가운데 15칸과 12칸을 채운 그림](../assets/figures/ch14_fig08_a_small_convolution.png)

**그림 14-8. 과제 대부분에서 앞선 아주 작은 합성곱 신경망.** (a) 가중치 수이며 넓이는 수에 비례합니다. (b) NT 벤치마크의 18개 과제 가운데 ConvNova의 점수가 더 높았던 과제(청록색)입니다. 위는 DNABERT-2, 아래는 NT-v2와 비교한 결과입니다. 자료: [Yu et al. 2025a](https://doi.org/10.48550/arxiv.2502.18538).

![인간 서열 하나, 변이가 있는 인간 서열 네 개, 네 종의 서열, 열을 맞추어 정렬한 네 종의 서열](../assets/figures/ch14_fig09_four_kinds_of_data.png)

**그림 14-9. 단계마다 근거를 더하는 네 가지 학습 자료.** (a) 참조 유전체 하나입니다. (b) 여러 사람의 유전체이며 변이는 산호색입니다. (c) 여러 종의 유전체이며 서로 위치를 맞추지 않았습니다. (d) 여러 종의 같은 영역을 정렬해 열마다(테두리) 기원이 같은 염기가 놓입니다. 짧은 가로줄은 갭입니다. 아래에 각 자료를 쓰는 모델을 하나씩 적었습니다.

---

## MSA와 검색을 활용한 진화적 조건화

서열 정렬을 사용하지 않는 다종 인코더는 약 50% 반복 DNA 속에 파묻혀 있으면서 강한 evolutionary constraint를 받는 약 3.3%의 염기로부터 orthology(종분화에 의해 형성된 상동 관계)를 암묵적으로 추론해야 합니다(12장). **Genomic Pretrained Network**(GPN) 계열과 검색 기반 후속작 RAGenome은 비교 유전체학을 직접 주입합니다(**그림14-10**). 초기 GPN은 *Arabidopsis thaliana*와 배추목 7종 유전체에서 25블록 dilated CNN 단일 뉴클레오타이드 MLM을 학습해 제로샷 로그 우도비(log-likelihood ratio, LLR)가 가장 낮은 하위 0.1% 변이 집합에서 희귀 변이가 5.5배 enrichment되었으며 하위 1% 점수에 linkage disequilibrium (LD) 정보를 결합했을 때 AraGWAS에서 10.3배의 enrichment가 관찰되었습니다([Benegas et al. 2023](https://doi.org/10.1073/pnas.2311219120)). 이를 인간 유전학으로 확장한 **GPN-MSA**는 86M 매개변수 12층 RoFormer를 100종 전장 유전체 정렬(whole-genome alignment, WGA) 중 비인간 척추동물 89종과 열 단위로 정렬된 인간의 128-bp 서열 구간을 조건 정보로 사용하면서 단순 복사를 막으려 가장 가까운 영장류 10종을 의도적으로 제외했습니다([Benegas et al. 2025a](https://doi.org/10.1038/s41587-024-02511-w)). 정렬된 여러 종의 서열 중 인간 서열의 염기만 마스킹한 GPN-MSA는 A100 GPU 4장으로 약 3.5시간 만에 학습을 마쳤고 가능한 모든 인간 SNV 약 90억 개에 대해 양가닥 평균 제로샷 **로그 우도비**(`LLR = log P(alt | context) − log P(ref | context)`)를 계산해 ClinVar, OMIM, gnomAD에서 NT-2.5B와 HyenaDNA를 앞서고 *SHH* `rs606231231`과 *F7* `rs1367115848`을 정확히 짚어냈습니다.

계통학적 깊이(phylogenetic depth)를 확장한 **GPN-Star**는 척추동물(V), 포유류(M), 영장류(P) 전장 유전체 MSA 전반에서 분지 길이 가중 계통군 풀링 교차 어텐션(clade-pooled cross-attention)과 중립 부위 기준 **보정 로그 우도비**(calibrated log-likelihood ratio, `cLLR`)를 적용한 200M 매개변수의 계통 정보를 반영하는(phylogeny-aware) 트랜스포머입니다([Ye et al. 2026](https://doi.org/10.1038/s41586-026-11005-5)). GPN-Star(V)는 ClinVar missense variant에서 ESM-1b와 대등했고(ESM-2와 ESM-3-open 능가) GPN-Star(M)은 OMIM, HGMD, 프로모터, GWAS 비코딩 벤치마크를 선도한 반면 영장류 척도 GPN-Star(P)는 양적유전(polygenic) 형질 변이를 포착했으며 세 점수를 UK Biobank DeepRVAT(34개 형질, 161,822명)에 추가하자 AlphaMissense, PrimateAI, DeepSEA 위에서도 희귀 변이 기반 연관 분석에서 발견된 유전자 수가 383개에서 402개로 늘었습니다.

열 정렬 WGA 인코더는 정렬 행렬의 극심한 희소성 때문에 128 bp에 묶여 있었습니다. 100종 척추동물 WGA 토큰의 73%가 갭 문자(`-`)이며 가장 보존된 상위 5% 영역에서도 41%가 갭으로 남기 때문입니다. **RAGenome**은 **검색 증강 유전체 언어 모델**(retrieval-augmented genomic language model)로 이 128-bp 장벽을 깼습니다([Marin et al. 2026](https://doi.org/10.48550/arxiv.2610.11761); **그림14-10a**). 같은 계통군 영장류를 제외한 비인간 척추동물 89종의 상동 서열을 최대 80,000토큰 범위(token budget)에서 검색한 뒤 갭 토큰을 모두 제거하되 갭 제거 후 남은 각 뉴클레오타이드의 원래 정렬 열 번호를 RoPE에 담고 학습된 NCBI 생물 분류 체계 임베딩(taxonomy embeddings)을 덧붙입니다. 168M 매개변수 트랜스포머는 종내 슬라이딩 창 어텐션(`w = 512`)과 검색된 상동 서열을 연결하는 중간층 종간 교차 어텐션을 결합합니다. 4단계 서열 보존도 기반 커리큘럼 학습(conservation curriculum)이 문맥 길이를 1,024에서 4,096과 13,312 뉴클레오타이드(GPN-MSA의 100배 이상)로 확장하면서 BEND 유전자 영역 예측 MCC를 0.43(GPN-MSA)과 0.45(GPN-Star-V)에서 0.60으로 끌어올렸고 문맥 길이를 크게 확장하면서도 ClinVar 제로샷 평가에서 AUROC 0.87의 높은 성능을 유지했습니다(vs GPN-MSA 0.90, GPN-Star-V 0.92, Evo 2 0.80, NT-2.5B-multi 0.57, HyenaDNA 0.51).

![토큰 100개 가운데 갭 73개를 없애 염기 27개만 남긴 판, 128염기와 13,312염기의 막대, 세 모델의 점수](../assets/figures/ch14_fig10_alignment_without_gaps.png)

**그림 14-10. 갭을 없애면 늘어나는 서열의 길이.** (a) 척추동물 100종의 정렬에서는 토큰 100개 가운데 평균 73개가 갭입니다. RAGenome은 갭을 버리고 각 염기의 원래 위치를 남깁니다. (b) 각 모델이 읽는 인간 서열의 길이를 같은 눈금으로 그렸습니다. (c) 가까운 종을 이용하는 세 모델의 점수입니다. 왼쪽은 유전자 찾기, 오른쪽은 ClinVar 변이입니다. 자료: [Marin et al. 2026](https://doi.org/10.48550/arxiv.2610.11761) (preprint).

<iframe src="../assets/animations/msa-retrieval-cross-attention.html?v=2" title="갭을 제거한 척추동물 정렬 위 종간 교차 어텐션으로 비코딩 변이 점수의 판별력을 높이는 과정" loading="lazy" style="display:block;width:100%;height:509px;margin:1.5em 0 1em;border:0">

![갭을 제거한 척추동물 정렬 위 종간 교차 어텐션으로 비코딩 변이 점수의 판별력을 높이는 과정](../assets/animations/msa-retrieval-cross-attention.png)

</iframe>

인간, 근연 영장류 2종, 원연 척추동물 5종으로 꾸민 이 12-bp 예시 motif 정렬에서는 근연 영장류를 제외해 가려진 인간 염기의 단순 복사를 막고 갭을 제거해 입력을 압축하면서도 RoPE 정렬 좌표를 그대로 유지합니다. 이어 종간 교차 어텐션이 원연 척추동물의 보존 `G` 열을 모아 모의 확률 `P(ref = G) = 0.91`과 `P(alt = A) = 0.03`(`LLR = −3.41`)을 산출해 비정렬 모의 점수(`LLR = −0.35`)와 뚜렷한 대비를 만듭니다.

인간 비코딩 변이를 대상으로 하는 113개 멘델 유전 형질과 83개 복합 형질 벤치마크 **TraitGym**(무작위 기준 0.10 AUPRC) 평가는 서열 정렬을 사용하지 않는 DNA 언어 모델이 이미 고전적 보존 점수를 앞섰는지에 관한 논쟁을 정리했습니다(**그림14-11**; [Benegas et al. 2025c](https://doi.org/10.1101/2025.02.11.637758)). 서열 정렬을 사용하지 않는 모델은 멘델 SNV에서 NT-2.5B-multi 0.188, AIDO.DNA-7B 0.173, HyenaDNA-160k 0.165, Caduceus 0.135(SpeciesLM 0.327, GPN-Promoter 0.422)에 머물러 phyloP와 CADD에 못 미쳤으며 이는 meQTL에서 GERP(0.717)가 제로샷 NT(0.708)를 앞서고 ClinVar에서 CADD(0.997)가 NT(0.975)를 앞선 [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)의 결과와 맞물립니다. 반면 GPN-MSA는 멘델 유전 형질 0.694 AUPRC와 복합 형질 0.212를 기록해(vs NT-2.5B-multi 0.136, SpeciesLM 0.135, HyenaDNA-160k 0.118, Caduceus 0.117, GPN-Promoter 0.112, AIDO.DNA-7B 0.109) 전장 유전체 정렬과 국소 서열 문법의 결합이 단일 열 보존 점수와 훨씬 큰 비정렬 인코더를 모두 능가함을 확인했습니다.

![멘델 형질에서 0.694, 복합 형질에서 0.212인 GPN-MSA를 비롯한 일곱 모델의 막대와 0.10의 점선](../assets/figures/ch14_fig11_noncoding_variants.png)

**그림 14-11. 멘델 형질의 비암호화 변이에서 가장 큰 정렬의 도움.** 레이블로 학습하지 않고 원인 변이를 고르는 과제의 AUPRC입니다. GPN-MSA는 정렬을 쓰고(청록색) 나머지 모델은 서열 하나씩을 읽습니다(연한 남색). 점선은 무작위로 골랐을 때의 값인 0.10입니다. (a) 멘델 형질입니다. (b) 복합 형질이며 눈금은 (a)와 같습니다. 자료: [Benegas et al. 2025c](https://doi.org/10.1101/2025.02.11.637758) (preprint).

<iframe src="../assets/interactive/ch14-variant-scoring.html" title="SNV와 indel을 비교하는 대화형 DNA 언어 모델 변이 점수화 파이프라인" loading="lazy" style="display:block;width:100%;height:652px;margin:1.5em 0 1em;border:0">

![SNV용 단일 마스크 MLM LLR 점수화와 BRCA1 c.5266dupC 프레임시프트 indel용 causal 모델 전체 서열 우도 점수화를 대비하는 대화형 DNA 언어 모델 변이 점수화 파이프라인](../assets/interactive/ch14-variant-scoring.png)

</iframe>

단일 염기 치환과 *BRCA1* `c.5266dupC` 같은 프레임시프트 indel을 대조해 보면 SNV는 GPN-MSA나 GPN-Star처럼 한 번의 순전파(single-pass)로 양방향 `[MASK]` 점수화가 가능한 반면 길이가 바뀌는 indel은 Evo 2(16장) 같은 자기회귀 causal 모델에서 전체 서열 우도를 두 번 계산해야 하는 이유가 분명해집니다.

---

## 실제 분석 워크플로, 실증 사례 연구와 아키텍처 한계

생물학 문제에 맞는 인코더를 고르려면 토큰화, 학습 목적, 문맥 길이와 진화적 감독 신호의 균형을 맞추어야 합니다(**표14-1**과 **표14-2**). 소형 BPE 및 JEPA 인코더(DNAGrinder, GenoJEPA, ModernGENA, NT-v2)는 파인튜닝과 인코더를 고정한 probing 벤치마크(frozen-probe suites)를 선도하고 변이 인식 모델(MutBERT, BMFM-DNA, UKBioFormer)은 인간 eQTL 민감도를 높이며 MSA나 검색 트랜스포머(GPN-MSA, GPN-Star, RAGenome)는 제로샷 인간 SNV 우선순위 결정을 이끕니다. Python 분석 워크플로에서는 HuggingFace `transformers`로 체크포인트를 불러와 평균 풀링 임베딩(mean-pooled embedding) 분석(코사인 유사도 또는 UMAP)이나 특정 염색체를 제외한 파인튜닝(chromosome-held-out fine-tuning)을 수행합니다. NT-v2와 ModernGENA 같은 표준 층 모델은 최신 PyTorch 환경에서 매끄럽게 불러와지지만 `zhihan1996/DNABERT-2-117M` 같은 사용자 정의 어텐션 모델은 `trust_remote_code=True`가 필요하고 튜플 출력 `(hidden_states, ...)`을 반환하거나 Triton 및 FlashAttention 버전 제약에 걸릴 수 있습니다([Aspidova et al. 2026](https://doi.org/10.64898/2026.04.21.719816)). 엄밀한 변이 점수화는 allele을 동일한 인접 서열 중앙에 배치하고 정방향 서열과 역상보 서열에서 각각 산출한 변이 점수를 평균하며 근접 서열의 정보 누출을 줄이기 위해 염색체 비중복 분할(chromosome-disjoint test split)을 지키고 서로 다른 염색체의 paralog나 반복 서열 누출 가능성이 있을 때는 서열 상동성 기반 필터링을 병행해야 합니다.

```python
import torch
from transformers import AutoTokenizer, AutoModel
from transformers import AutoModelForSequenceClassification
model_name = "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

sequence = "ACGTAACGGTACGTATATAAAAGGCCTAGCTAG"
inputs = tokenizer(sequence, return_tensors="pt", truncation=True)

with torch.no_grad():
    outputs = model(**inputs)
    # Extract token embeddings (DNABERT-2 may return outputs[0])
    embeddings = outputs.last_hidden_state
    pooled = embeddings.mean(dim=1)  # Sequence-level representation

# For supervised fine-tuning on labeled regulatory sequences:
classifier = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    trust_remote_code=True,
)
```

인간 질환 유전학은 인코더 점수가 즉각적인 가치를 더하는 지점과 실험 검증이 필수인 경계를 뚜렷이 보여 줍니다. 자폐스펙트럼장애에서는 35,584명 전장 엑솜 시퀀싱이 주로 희귀 단백질 서열 변화 변이(protein-altering mutation)를 통해 위험 유전자 102개를 규명한 반면([Satterstrom et al. 2020](https://doi.org/10.1016/j.cell.2019.12.036)) 환자 18,381명과 대조군 27,969명의 GWAS는 전장 유전체 수준의 통계적 유의성 기준을 충족하는 비코딩 GWAS 연관 locus 5개와 다중 형질 연관 locus 7개를 확인했습니다([Grove et al. 2019](https://doi.org/10.1038/s41588-019-0344-8)). 파인튜닝 DNABERT는 *MYO7A* 부근 CTCF 결합 motif 내 4-bp 결실과 *SUMF1* 부근 YY1 결합 motif 치환 같은 조절 변이를 상위로 선별했습니다([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)). TraitGym에서 비코딩 변이를 대상으로 하는 113개 멘델 유전 형질(**그림14-11**)에서 GPN-MSA는 0.694 AUPRC로 NT-2.5B-multi(0.188)와 HyenaDNA-160k(0.165)의 세 배를 넘겼고 *SHH* ZRS 인핸서 변이 `rs606231231`(축전성 다지증, preaxial polydactyly)과 응고인자 VII(*F7*) 프로모터 변이 `rs1367115848` 같은 대표적 병원성 조절 변이를 정확히 짚어냈습니다([Benegas et al. 2025c](https://doi.org/10.1101/2025.02.11.637758)). 복합 형질에서는 제로샷 AUPRC가 급감해(GPN-MSA 0.212, 비정렬 모델 0.11–0.14) 양적유전 형질에 기여하는 allele에 작용하는 상대적으로 약한 선택압을 반영합니다. 유전자 발현 수준의 개인 간 변이(eQTL)에서는 UKBioFormer의 *JUP* 인핸서 `GH17J041791` 대상 *in silico* mutagenesis가 Enformer가 방향을 놓친 `rs9910080`과 `rs9903086`의 관측된 eQTL 효과 방향과 일치했고([Liu et al. 2026a](https://doi.org/10.1038/s44387-026-00103-4)) GPN-Star는 UK Biobank DeepRVAT 발견을 383개에서 402개 유전자로 넓혔습니다([Ye et al. 2026](https://doi.org/10.1038/s41586-026-11005-5)). 그래도 서열 기반 사전 정보(sequence priors)는 임상적 인과성을 입증하는 대신 후보를 추천할 뿐이므로 allele 빈도, 가족 내 변이 분리 양상(family segregation), colocalization, 조직 후성유전체와 massively parallel reporter assay (MPRA) 또는 CRISPR perturbation 검증을 반드시 통합해야 합니다.

종간 조절 서열 발견은 ENCODE 규모의 ChIP-seq, ATAC-seq, CAGE 지도가 없는 비모델 생물종에서 두 번째 강점을 발휘합니다. 1,500개 진균 유전체(806종)에서 SpeciesLM은 *Saccharomyces* 속 밖에서 쌍별 서열 상동성이 사라지는데도 학습 데이터에서 제외하고 평가에 사용한 *Saccharomyces cerevisiae*의 3′ UTR에서 Puf3 RNA 결합 motif를 복원했습니다([Karollus et al. 2024](https://doi.org/10.1186/s13059-024-03221-x)). 후생동물에서는 인간 서열로 학습한 GENA-LM 프로모터 분류기가 마카크, 생쥐, 랫드, 개에서 F1 약 0.95, 닭과 제브라피시에서 0.85, 초파리와 선충에서 0.70을 기록했고([Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310)) U-Net을 결합한 SegmentNT는 학습에 사용되지 않은 동식물 20종으로 1-bp 주석화를 확장했습니다(15장). 이처럼 다종 사전학습은 보존된 프로모터, 스플라이스, UTR 문법을 안정적으로 전이하지만 계통 특이적 *cis* 조절 회로가 분화함에 따라 정확도가 예측 가능하게 낮아지므로 척추동물 밖에서는 소규모 표적 종 RNA-seq이나 ATAC-seq 파인튜닝 세트가 여전히 유용합니다.

다섯 가지 구조적 경계가 인코더 전용 및 정렬 조건부 트랜스포머를 제약합니다. 첫째, 이차 `O(L²)` 셀프 어텐션이 대다수 인코더를 512 bp–36 kb에 묶어 두어(GPN-MSA와 GPN-Star 128 bp, RAGenome 13.3 kb, Gene42는 웨이퍼 규모 하드웨어에서만 192 kb) Mb 규모의 TAD(topologically associating domain)와 원거리 인핸서-프로모터 루프를 배제합니다. 둘째, 서열 전용 모델은 세포 상태를 알지 못해 동일한 locus가 신경 전구세포에서는 활성 상태이지만 간세포에서는 후성유전적으로 침묵 상태일 수 있는 차이를 염색질이나 단일 세포 조건화 없이 구별하지 못합니다. 셋째, 단일 위치 `[MASK]` 우도비는 토큰 경계를 밀어내는 indel, inversion, structural variant (SV)에서 무너집니다. 넷째, 해석 가능성은 여전히 부분적이어서 GROVER의 87% TF-IDF 프로모터 대조가 보여 주듯 perturbation이나 희소 오토인코더(sparse autoencoder, SAE) 검증이 없으면 서열 조성에 의존하는 shortcut(compositional shortcut)이 남습니다. 다섯째, 비정렬 모델은 참조 편향을 물려받고 반복 서열에 용량을 소모하는 반면 MSA 및 검색 모델은 막대한 연산 절감(NT-2.5B의 A100 GPU 128장 28일 vs GPN-MSA의 A100 GPU 4장 약 3.5시간) 대신 종간 서열 정렬의 coverage(alignment coverage)에 의존하므로 충분한 상동 서열을 확보하기 어려운 계통 특이적 서열 요소에서는 성능이 제한될 수 있습니다.

중첩 6-mer DNABERT에서 BPE, RoPE, 변이 인식, 잠재 표현 예측 인코더를 거쳐 비교 MSA와 검색 모델에 이른 여정은 모델 구조, 사전학습 목적과 진화적 감독 신호가 유전체학에서 역할을 분담하는 원리를 분명히 했습니다. 단일 뉴클레오타이드 정밀도를 포기하지 않으면서 남은 `O(L²)` 문맥 상한과 세포 상태 맹점을 넘어서는 과제는 두 가지 아키텍처 도약으로 이어집니다. 1-bp skip connection 기반 디코더와 기능 예측 사후학습(functional post-training)을 결합한 다중 해상도 U-Net 하이브리드(15장), 그리고 선형 시간 선택적 상태 공간 모델, long convolution과 sub-quadratic 멀티 하이브리드(16장)입니다.
