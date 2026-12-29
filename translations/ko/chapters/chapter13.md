# 13장. DNA 토큰화: 단일 뉴클레오타이드, k-mer, BPE와 학습 가능한 표현

DNA 서열 `AACGT`에서 C가 T로 바뀌면 `AATGT`가 됩니다. SNV(single-nucleotide variant) 하나가 어떻게 모델이 읽는 입력 기호를 여러 개 바꿀 수 있을까요? 모델이 서열을 읽는 단위를 정하는 과정이 **DNA 토큰화**(DNA tokenization)입니다([Testagrose & Boucher 2025](https://doi.org/10.1016/j.csbj.2025.07.038), [Veiner & Supek 2026](https://doi.org/10.1038/s44320-025-00184-4)).

염기마다 토큰을 하나씩 쓰면 이 치환으로 입력 토큰 1개만 바뀝니다(**그림13-1**). 염기 3개를 묶어 읽고 시작점을 한 칸씩 옮기면 `AAC`, `ACG`, `CGT`가 `AAT`, `ATG`, `TGT`로 바뀌어 토큰 3개가 모두 달라집니다. 같은 길이의 5 bp 서열도 토큰 수가 달라질 수 있으므로 모델의 입력 한도가 염기 수인지 토큰 수인지 구분해야 합니다([Simon et al. 2024](https://doi.org/10.1038/s41592-024-02354-y), [Consens et al. 2025](https://doi.org/10.1038/s42256-025-01007-9)).

![단일 염기 토큰 다섯 개 가운데 하나만 바뀌고 겹치는 3-mer 세 개는 모두 바뀌는 서열 AACGT와 AATGT](../assets/figures/ch13_fig01_one_change_many_tokens.png)

**그림 13-1. 토큰 하나를 바꾸기도, 전부를 바꾸기도 하는 치환 하나.** 셋째 염기 C가 T로 바뀝니다(산호색). (a) 염기마다 토큰을 하나씩 쓰면 토큰 다섯 개 가운데 하나만 바뀝니다. (b) 겹치는 3-mer를 쓰면 토큰 세 개가 모두 이 염기를 포함하므로 모두 바뀝니다.

---

## DNA 토큰화 전략의 분류 체계

Genomic DNA는 중첩된 공간 척도에 걸쳐 조절 신호를 부호화합니다. 2-bp canonical 스플라이스 이염기(`GT`–`AG`), 3-bp 코딩 삼염기, 6–20-bp 전사인자 결합 motif, 핵심 프로모터 요소(`TATAAA`), 폴리(A) 첨가 신호(`AATAAA`), kb 규모의 산재 반복 서열(interspersed repeat)이 공존합니다. 다섯 가지 주요 설계 계열이 원시 뉴클레오타이드 문자열을 이산 토큰으로 분할합니다(**그림13-2**).

![엑손과 인트론에 걸친 염기 24개 서열과 그 아래 토큰 24개, 19개, 4개, 6개, 6개를 나타낸 다섯 줄](../assets/figures/ch13_fig02_five_ways_to_cut.png)

**그림 13-2. 똑같은 염기 24개를 자르는 다섯 가지 방법.** 상자 하나가 토큰 하나이고 토큰 수는 오른쪽에 적었습니다. 위에서부터 단일 염기, 겹치는 6-mer, 겹치지 않는 6-mer, BPE, 학습한 청크입니다. 점선은 엑손과 인트론의 경계입니다. 여섯 줄로 그린 겹치는 6-mer는 한 토크나이저의 결과입니다. 진한 BPE 토큰은 경계를 가로지릅니다. 학습한 청크는 경계 근처에서 짧고 다른 곳에서 깁니다. BPE와 학습한 토크나이저의 분할은 예시입니다.

1. **단일 뉴클레오타이드 토큰화**(single-nucleotide tokenization, *k* = 1)는 각 염기를 독립 토큰(4개 염기와 불확정 염기 기호 및 제어 기호)으로 매핑해 전체 토큰 서열의 길이가 가장 길어지는 대신 정확한 1-bp 좌표를 보존합니다.
2. **중첩 k-mer**(overlapping k-mer) 토큰화는 폭 *k*의 구간을 stride 1로 밀며(`ACGTAA`, `CGTAAC`, `GTAACG`, …) 고정된 토큰 분할 경계에 의한 서열 단절 없이 국소 6염기 서열(hexamer)을 포착하지만 내부 염기를 *k*번 반복하고 어휘 크기를 4ᵏ으로 확장합니다(**표13-1**).
3. **비중첩 k-mer**(non-overlapping k-mer) 토큰화는 stride *k*(주로 *k* = 6)로 이동해 길이를 *k*배 압축하고 서열 길이의 제곱에 비례하는 셀프 어텐션 prefill 비용을 최대 *k*²배(6-mer 기준 36×) 줄이지만 indel에 따른 토큰 분할 경계 이동과 토큰 내 염기별 확률 결합 위험이 따르며 최근에는 **염기 수준으로 분해된 지도학습**(factorized nucleotide-level supervision, FNS)으로 이 한계를 해소합니다.
4. **바이트 쌍 인코딩**(byte-pair encoding, BPE)은 서열 데이터에서 자주 인접하는 쌍을 반복 병합해 평균 약 4–9 bp의 가변 길이 서브워드로 변환함으로써 고정 *k*-염기 격자 없이 중첩 중복을 없앱니다.
5. **학습 가능한, motif 유도형, 압축 기반 토크나이저**(learnable, motif-guided, and compression-based tokenizer)는 고정된 토큰 매핑 테이블 대신 선별하고 정리한 조절 motif(DNAMotifTokenizer), 미분 가능한 경계 라우팅(DNAChunker), 국소 토큰 병합(MergeDNA), 고정 16-bp 벡터 패치(GenoJEPA), 롤링 해시 전장 유전체 파싱(PFPTok)을 활용합니다.

다섯 패러다임을 함께 비교하면 압축률과 서열 분할 단위(granularity) 사이의 뚜렷한 절충 경계가 드러납니다(**그림13-3a**). 압축률은 단일 뉴클레오타이드의 1 bp/token에서 450 kb 입력에 대한 Prefix-Free Parsing의 약 9,700 bp/token까지 확장됩니다. 고정 k-mer에서 *k*를 1에서 12로 늘리면 어휘 크기가 4에서 16,777,216으로 불어나(**표13-1**, **그림13-3b**) 긴 올리고머(oligomer)마다 학습에 쓸 사례가 적어지는 반면 과도한 서브워드나 해시 압축은 엑손-인트론 경계를 가로질러 병합하거나 서열이 상당히 달라진 haplotype에서 어휘에 없는 토큰(out-of-vocabulary token, OOV token)을 만들어 낼 수 있습니다.

![토큰 하나에 들어가는 염기가 1개에서 약 9,700개에 이르는 토크나이저 여덟 개와, k-mer의 종류와 각 k-mer의 출현 횟수를 나타낸 엇갈리는 두 선](../assets/figures/ch13_fig03_compression_and_vocabulary.png)

**그림 13-3. 입력은 짧아지지만 저마다 드물어지는 긴 토큰.** (a) 토큰 하나에 들어가는 염기 수의 평균입니다. 남색은 고정된 분할, 호박색은 BPE, 청록색은 세균 전장 genome과 450,000염기의 인간 구간에 쓴 prefix-free parsing입니다. (b) 서로 다른 k-mer의 수(남색)는 염기가 하나 늘 때마다 4배가 됩니다. 인간 genome에서 각 k-mer가 나오는 평균 횟수(회색)는 같은 비율로 줄어듭니다. 이 횟수는 31억 염기를 k-mer의 수로 나눈 값입니다. 염기 수를 나타낸 (b)의 가로축을 빼고 모두 로그 축입니다. (a)의 자료: [Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0), [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310), [Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255), [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

**표 13-1. DNA k-mer 어휘 크기, 서열 분할 단위(granularity) 및 계산 자원 요구량(computational footprint)의 확장.**

| 토큰화 단위(*k*-mer 폭) | 어휘 크기(4ᵏ) | 서열 분할 단위(granularity) | 계산 자원 요구량 |
|---|---:|---|---|
| 단일 뉴클레오타이드(*k* = 1) | 4 | 정확한 1-bp 해상도, 경계 이동 없음 | 토큰 서열 가장 김 |
| 3-mer (*k* = 3) | 64 | 코돈 규모, 대다수 TF motif보다 짧음 | 낮음 |
| 6-mer (*k* = 6) | 4,096 | 핵심 6염기 motif 포착 | 중간 |
| 9-mer (*k* = 9) | 262,144 | 희귀 올리고머의 제한적인 관측 범위 | 높음 |
| 12-mer (*k* = 12) | 16,777,216 | 12-mer마다 적은 사례 | 감당 불가 |

---

## 단일 뉴클레오타이드 토큰화와 염기쌍 정밀도

단일 뉴클레오타이드 토큰화(`k = 1`)는 네 가지 canonical 염기(`A`, `C`, `G`, `T`)에 불확정 염기 기호(ambiguity symbol, `N`)와 소수의 제어 토큰(`[PAD]`, `[MASK]`, `[CLS]`, `[SEP]`)만 더해 DNA를 부호화합니다. 어휘 항목이 열 개 안팎에 불과하므로 큰 어휘에서 일부 토큰이 드물게 관측되는 토큰 희소성(token sparsity) 문제가 해소되고 표준 염기 서열(A, C, G, T, N 기준)에서 희귀 haplotype, 체세포 재배열(somatic rearrangement), 미생물 genome까지 `[UNK]` 오류 없이 표현합니다. 초기 트랜스포머는 서열 길이 부담 때문에 문자 단위 입력을 피했지만 GPN과 GPN-MSA(14장), 다중 해상도 U-Net 모델 NTv3(15장), 긴 합성곱과 상태 공간 모델(state-space model) 계열인 HyenaDNA, Caduceus, Evo 1, Evo 2(16장), 인간 pangenome 모델 Genos(17장) 등 다수의 최신 유전체 모델이 다시 1-bp 토큰화로 수렴했습니다.

염기 하나가 토큰 하나일 때 단일염기 치환은 입력 토큰 하나를 바꿉니다. 이웃 토큰의 문맥 표현(contextual representation)은 여전히 달라질 수 있습니다. 1 bp를 삽입하면 뒤따르는 모든 인덱스가 밀리므로 위치를 비교하기 전에 서열을 정렬해야 합니다. 스플라이싱 신호인 `GT`와 `AG`에서도 각 염기에 고유한 위치가 있습니다. 문자열을 뒤집고 A와 T, C와 G를 서로 바꾸면 역상보 서열(reverse complement)이 되며 `AACGT`는 `ACGTT`가 됩니다. 등변성(equivariance)을 보장하려면 모델에 추가 대칭 제약이 필요합니다.

그 대가는 서열 길이입니다. 이차 `O(L²)` 셀프 어텐션에서 50 kb 구간은 50,000개 토큰과 헤드당 2.5 × 10⁹개 쌍 비교 점수를 요구하며 이는 비중첩 6-mer보다 36× 많은 쌍입니다(**그림13-4**). 다중 해상도 U-Net 안에서도 단일 염기 입력은 큰 활성값 메모리(activation memory)를 소모합니다. 450 kb 인간 인핸서-표적 유전자 입력에서 NTv3-100M을 파인튜닝하면 패딩된 토큰 450,048개가 생성되어 배치 크기 1에서 최대 VRAM 65.0 GB를 쓰며 그중 약 63 GB가 활성값 메모리입니다([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)). 또한 개별 염기는 단독으로 최대 2비트 정보만 담으므로 초기 층들이 장거리 조절을 모델링하기 전에 여러 층을 거쳐 국소 motif 표현을 구성해야 합니다. 따라서 단일 뉴클레오타이드 스트림은 합성곱 U-Net 다운샘플링(15장)이나 선형 및 sub-quadratic 연산자(16장)와 결합할 때 가장 큰 효과를 발휘합니다.

![25억 쌍을 나타낸 큰 정사각형과 6,900만 쌍을 나타낸 작은 정사각형, 그리고 거의 전부가 활성값인 65 GB 막대](../assets/figures/ch13_fig04_cost_of_single_bases.png)

**그림 13-4. 많은 쌍과 많은 메모리가 드는 단일 염기.** (a) 염기 50,000개 서열에서 전체 어텐션이 비교하는 토큰 쌍의 수입니다. 넓이는 쌍의 수에 비례하며 6-mer의 정사각형은 36배 작습니다. (b) 450,000염기 구간 하나로 NTv3-100M을 파인튜닝할 때의 최대 GPU 메모리입니다. 약 63 GB가 활성값(Activations)입니다. (b)의 자료: [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

---

## 고정 k-mer 토큰화와 염기 수준으로 분해된 지도학습

고정 k-mer 토큰화는 연속된 염기를 균일한 길이의 올리고머로 묶으며 서로 반대되는 연산 및 생물학 병목을 지닌 중첩 방식과 비중첩 방식으로 나뉩니다.

중첩 k-mer 토큰화는 폭 *k*의 구간을 stride 1로 밀어 *L* − *k* + 1개 토큰을 생성하므로 모든 내부 염기가 인접한 *k*개 토큰에 반복 등장합니다. **DNABERT**는 사람의 DNA 서열에서 중첩 k-mer(*k* = 3, 4, 5 또는 6, 어휘 크기 4ᵏ + 5로 6-mer 기준 4,101개)를 채택했습니다([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)). DNABERT는 **연속 구간 마스킹**(contiguous span masking)으로 겹치는 토큰 여러 개를 한꺼번에 가립니다. 512 bp 서열을 서로 겹치는 6-mer로 읽으면 토큰이 507개이므로 토큰 수가 염기 수와 비슷합니다.

<iframe src="../assets/interactive/ch13-span-masking.html" title="DNABERT 연속 6토큰 구간 마스킹과 단일 토큰 중첩 유출을 비교하는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:484px;margin:1.5em 0 1em;border:0">

![이웃 토큰에서 염기 여섯 개가 모두 노출되는 단일 토큰 중첩 6-mer 마스킹과 중심 뉴클레오타이드를 숨기는 DNABERT 연속 6토큰 구간 마스킹의 대화형 비교](../assets/interactive/ch13-span-masking.png)

</iframe>

겹치는 3-mer에서는 `AAC [MASK] CGT`의 가운데 단위를 첫 토큰의 끝 `AC`와 마지막 토큰의 앞 `CG`를 읽어 `ACG`로 복원할 수 있습니다. 6-mer에서는 내부 염기 하나를 포함하는 연속된 토큰 6개를 모두 가리면 이웃한 토큰에서 그 염기를 그대로 읽어 낼 수 없습니다.

비중첩 k-mer 토큰화는 stride *k*로 이동해 중복을 없앱니다. **Nucleotide Transformer** v1과 v2(stride 6, 어휘 4,104; NT-v1은 1,000토큰 = 6 kb, NT-v2는 2,048토큰 = 12 kb; [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z))와 자기회귀 모델 **GENERator**([Wu et al. 2025a](https://doi.org/10.48550/arxiv.2502.07272))가 채택한 비중첩 6-mer는 서열 길이를 6× 줄이고 이차 어텐션 prefill 비용을 최대 36× 낮춥니다. 대신 두 가지 약점이 따릅니다. 첫째는 **토큰 분할 경계 이동 민감성**(frame-shift sensitivity)으로 1-bp indel 하나가 그 뒤의 모든 6-mer 경계(대부분의 토큰 ID 포함)를 이동시킵니다(**그림13-5**). 둘째는 **토큰 내 염기별 확률 결합**(base-level probability entanglement)으로 표준 4,096범주 교차 엔트로피는 `ATAAGT`를 정답 `GTAAGT`와 비교할 때도 일부 일치에 대한 부분 정답을 인정하지 않고 여섯 염기 모두 틀린 경우와 동일하게 오답 처리하며 1번 자리의 병원성 `G>A` 치환 신호를 인접 다섯 염기와 하나의 확률 안에 뒤섞습니다.

![염기 하나를 끼워 넣기 전과 후의 서열에서 새로 생긴 단일 염기 토큰 하나와 달라진 6-mer 토큰 네 개](../assets/figures/ch13_fig05_one_inserted_base.png)

**그림 13-5. 그 뒤의 6-mer를 모두 바꾸는 삽입 하나.** 끼워 넣은 A는 진한 산호색이고 달라진 토큰은 연한 산호색입니다. (a) 단일 염기에서는 새 토큰이 하나 생깁니다. 나머지 토큰은 글자가 그대로이고 위치만 한 칸 밀립니다. (b) 겹치지 않는 6-mer에서는 염기가 삽입된 토큰부터 그 뒤의 토큰이 모두 달라지고 끝에 염기 하나가 남습니다.

<iframe src="../assets/interactive/ch13-tokenization-explorer.html" title="1-bp indel 토큰 경계 이동 전환 기능을 갖춘 4가지 DNA 토큰화 전략 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:750px;margin:1.5em 0 1em;border:0">

![1-bp 삽입 시 경계 이동 전환 기능으로 단일 뉴클레오타이드, 비중첩 6-mer, 중첩 6-mer, BPE 토큰을 비교하는 대화형 DNA 토큰화 탐색기](../assets/interactive/ch13-tokenization-explorer.png)

</iframe>

네 가지 방식으로 프로모터와 스플라이스 공여부 서열(splice-donor sequence)을 비교하면 경계 이동의 절충 관계가 뚜렷하게 드러납니다. 1-bp 삽입이 일어나면 비중첩 6-mer에서는 그 뒤의 모든 토큰 경계가 어긋나는 반면 단일 뉴클레오타이드 토큰화는 정확한 단일 염기 정렬을 유지합니다.

2026년에 **GENERator-v2**([Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015))와 **CARBON**([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119))은 **염기 수준으로 분해된 지도학습**(factorized nucleotide-level supervision, FNS)을 통해 6개의 염기를 한 토큰으로 읽으면서도 염기별로 예측을 평가했습니다(**그림13-6**). 4,096범주 6-mer 출력 헤드를 그대로 둔 채 FNS는 염기 `b`를 자리 `j`에 지닌 1,024개 토큰 전체에 걸쳐 6-mer 확률을 합산해 염기별 교차 엔트로피(cross-entropy, CE) 기울기를 제공하고 일부 염기만 맞힌 예측도 학습에 반영(partial credit)합니다. GENERator-v2는 FNS에 *k*개 오프셋 전체를 순회하는 토큰 분할 시작 위치를 바꾸는 데이터 증강(phase-shift augmentation)과 약 1:5 **유전자 중심 압축**(gene-centric compression, GCP; 98 kb 문맥에서 RefSeq에 주석된 유전자와 조절 구간을 유지)을 결합했습니다. 예를 들어 모델이 `ACGTAA`에 확률 0.4를, `ACGTAT`에 확률 0.3을 부여했다고 합시다. 첫 위치에 `A`가 올 확률은 이 두 토큰의 확률만 합쳐도 0.7입니다. NT-multi-2.5B의 출력에 이 방법을 적용하자 모델을 다시 학습하지 않고도 ClinVar 평가에서 AUPRC가 0.535에서 0.630으로 올랐습니다([Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015)). CARBON은 처음 1,000억 토큰을 학습할 때 6-mer 전체에 교차 엔트로피를 적용한 뒤 FNS로 전환했습니다. 토큰 하나에 염기 6개가 들어가므로 추론 시 입력할 수 있는 최대 길이는 CARBON-3B에서 65,536토큰(393,216 bp), CARBON-8B에서 131,072토큰(786,432 bp)입니다([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), 사전 공개 논문).

![통째로 보면 틀린 토큰이고 염기별로 보면 다섯 개가 맞은 6-mer GTAAGT와 ATAAGT의 비교, 그리고 0.535와 0.630인 AUPRC](../assets/figures/ch13_fig06_credit_for_each_base.png)

**그림 13-6. 거의 맞힌 토큰도 인정하는 염기별 채점.** (a) 예측한 토큰(Predicted)은 정답(True)과 첫 염기만 다릅니다. 토큰을 통째로 채점하면 오답일 뿐입니다(산호색). 염기별로 채점하면 여섯 개 가운데 다섯 개가 맞습니다(청록색). (b) NT-multi-2.5B의 같은 출력을 두 방식으로 읽었을 때 ClinVar 변이에서 얻은 AUPRC입니다. 모델을 다시 학습하지 않았습니다. (b)의 자료: [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015) (preprint).

> **[선택 심화: 수학]**
>
> *염기 수준으로 분해된 지도학습(FNS)과 주변확률 기반 변이 디코딩(marginal variant decoding)*
>
> 비중첩 *k*-mer 어휘 `V = {A, C, G, T}^k`(`|V| = 4,096`, `k = 6` 기준)에서 모델은 로짓 `z ∈ R^|V|`과 확률 `p(v) = softmax(z)_v`을 출력합니다. 토큰 내부 자리 `j ∈ {1, …, k}`와 염기 `b ∈ {A, C, G, T}`에 대해 FNS는 전체 *k*-mer 어휘 가운데 `4^(k−1)`개 토큰(`1,024`개 6-mer, `k = 6` 기준)에 해당하는, 염기 `b`를 위치 `j`에 지닌 모든 토큰의 확률을 합산합니다.
>
> `P(b_j) = ∑_{v: v_j = b} p(v)`
>
> 정답 *k*-mer `y = (y_1, …, y_k)`가 주어지면 학습은 모든 자리에 걸친 염기별 음의 로그 우도 합 `L_FNS = −∑_{j=1}^k log P(y_j)`을 최소화합니다. 추론 시 치환 `ref → alt`을 자리 `j`에서 점수화할 때도 같은 주변확률을 써서 단일 염기 확률을 나머지 *k* − 1개 이웃 자리와 분리합니다(`LLR_j = log P(alt_j) − log P(ref_j)`).

<iframe src="../assets/animations/fns-marginal-decoding.html?v=2" title="6-mer 확률을 단일 염기 해상도로 주변화하는 염기 수준으로 분해된 지도학습(FNS)" loading="lazy" style="display:block;width:100%;height:473px;margin:1.5em 0 1em;border:0">

![스플라이스 공여 6-mer의 비중첩 확률 분포를 단일 염기 확률과 로그 우도비로 주변화해 산출하는 염기 수준으로 분해된 지도학습 개념도](../assets/animations/fns-marginal-decoding.png)

</iframe>

이 18-bp 예시 엑손-인트론 경계 서열에서 단일 뉴클레오타이드 토큰화는 13번 위치의 스플라이스 공여 `G`를 독립시키지만 비중첩 6-mer는 이를 자리 `j = 1`에 해당하는 `GTAAGT` 토큰 안에 묶습니다. 표준 6-mer 소프트맥스는 1번 자리의 `G>A` 치환 신호를 인접한 인트론 다섯 염기와 하나의 로짓 안에 뒤섞습니다. 예시 6-mer 확률 분포에서 `j = 1`에 각 염기를 지닌 모든 6-mer 확률을 합산하면 6× 압축을 유지하면서도 깔끔한 4염기 주변확률(marginal probability) 분포와 단일 염기 로그 우도비(log-likelihood ratio, LLR)를 산출할 수 있습니다.

---

## 바이트 쌍 인코딩과 서브워드 DNA 어휘

중첩 k-mer의 중복과 비중첩 k-mer의 경직된 stride-*k* 격자를 모두 피하기 위해 후속 인코더들은 11장에서 다룬 **바이트 쌍 인코딩**(byte-pair encoding, BPE)을 도입했습니다. 단일 뉴클레오타이드(`A`, `C`, `G`, `T`, `N`)에서 출발해 BPE는 유전체 데이터에서 인접한 토큰 쌍의 빈도를 세고 가장 자주 나오는 쌍을 새 어휘 기호로 병합하는 과정을 목표 어휘 크기에 이를 때까지 반복합니다. 자주 나타나는 올리고머와 반복 부분서열은 하나의 다염기 토큰으로 합쳐져 보통 DNA를 4×에서 6×(토큰당 약 5 bp) 압축하며 희귀 서열은 `[UNK]` 오류 없이 더 짧은 서브워드로 분해됩니다.

<iframe src="../assets/animations/dna-tokens.html?v=2" title="같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![같은 DNA 서열을 중첩 6-mer 19개와 BPE 토큰 10개로 분할한 비교](../assets/animations/dna-tokens.png)

</iframe>

이 애니메이션은 24염기 서열 하나를 두 방식으로 자릅니다. 6-mer 서열 구간은 모든 위치에서 토큰 하나를 만들므로 대다수 염기가 여섯 토큰에 반복됩니다. BPE는 단일 염기에서 출발해 모의 서열 12개에서 가장 자주 함께 나오는 인접 토큰 쌍을 세어 병합한 뒤 다시 셉니다. 이 서열들에 여러 번 배치된 `ACGTAA`가 하나의 토큰이 되면서 24염기를 표현하는 데 19개 대신 10개 토큰만 필요합니다.

네 개의 주요 인코더 계열이 BPE 어휘 크기와 토큰 빈도 분포의 균형이 유전체 모델에 미치는 영향을 검증했습니다. **DNABERT-2**는 135종(324.9억 염기)에서 학습한 4,096토큰 BPE 어휘로 중첩 6-mer를 대체해 연산량을 3–4× 줄였습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). 토큰 빈도 분포의 편향을 완화하기 위해 **GROVER**는 인간 genome(hg19)에 맞춘 균형 잡힌 601토큰 BPE 어휘(토큰당 약 4.1 bp, 510토큰 구간 약 2.1 kb)를 조율했습니다([Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0)). 동시에 GROVER는 핵심 대조 실험을 보고했습니다. GROVER 토큰 위에 단순 TF-IDF bag-of-tokens 분류기만 얹어도 Nucleotide Transformer 프로모터 분류에서 이미 87% MCC를 기록하므로 조절 서열 문법(regulatory syntax)을 직접 검증하지 않으면 토큰 빈도 분포만으로 벤치마크 점수의 상당 부분이 설명될 수 있음을 보여 주었습니다. 반대 방향으로 어휘를 확장한 **GENA-LM**은 T2T-CHM13, 1000 Genomes 변이, 다종 genome으로 32,000토큰 BPE 어휘(토큰당 약 9 bp, 4.5–36 kb 구간)를 구축했고([Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310)) **DNAGrinder**는 반복 서열을 필터링하고 유전변이로 데이터 증강을 수행한 12 kb 서열 구간에 메모리 효율형 ME-BPE(4,096토큰, 토큰당 약 5 bp)를 적용했습니다([Zhao et al. 2024a](https://doi.org/10.48550/arxiv.2409.15697); 14장).

2024년부터 2026년 사이의 체계적 검증 연구는 정적 빈도 기반 DNA BPE의 세 가지 근본 결함을 드러냈습니다(**그림13-7**). 첫째, 통계적 병합은 생물학적 motif와 거의 일치하지 않습니다. DNABERT-2의 4,096개 BPE 토큰 가운데 JASPAR 2024 CORE 척추동물 결합 부위와 대응하는 비율은 1.54%에 불과합니다([Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456)). 둘째, BPE 어휘 크기를 키워도 성능 개선 폭이 감소합니다. 어휘 크기를 1,024, 2,048, 4,096토큰으로 단계적으로 늘린 비교 실험에서 어휘들은 포함 관계를 이루는 반면 새로 추가된 토큰은 섀넌 엔트로피가 유의하게 높아지며(Wilcoxon 검정) downstream task에서 간결한 1,024토큰 모델을 앞서지 못했습니다([Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). 셋째, 국소 문맥을 보지 않는 전역 병합은 canonical `CAG|GT` 스플라이스 경계를 가로질러 한 토큰으로 합치고 1-bp 치환이나 indel 뒤에 예측 불가능하게 쪼개지며 `(CAG)₁₀` 같은 tandem repeat 구간을 비정상적인 초대형 토큰으로 흡수합니다([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119)).

![4,096칸 가운데 63칸을 표시한 판, 엑손에서 인트론으로 걸친 토큰 하나, 토큰 두 개가 된 30염기 반복 서열](../assets/figures/ch13_fig07_bpe_and_biology.png)

**그림 13-7. 생물학이 아니라 빈도를 따르는 BPE.** (a) 칸 하나가 DNABERT-2 어휘의 토큰 하나입니다. JASPAR의 척추동물 결합 motif와 일치하는 토큰은 1.54%뿐입니다. 칸의 위치에는 의미가 없습니다. (b) 엑손의 끝과 인트론의 시작을 하나로 묶은 토큰(진한 색)입니다. (c) 염기마다 색을 달리해 나타낸 CAG 반복 열 번이 토큰 두 개로 줄어듭니다. (b)와 (c)의 분할은 모식도입니다. 자료: [Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456), [Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119) (preprint).

---

## 학습 가능한, motif 유도형, 압축 기반 토크나이저

염색체를 따라 정보 밀도는 극심하게 달라집니다. 인간 DNA에서 단백질을 암호화하는 비율은 약 2%이고 강한 evolutionary constraint를 받는 염기는 약 3.3%인 반면 약 50%는 반복 서열로 이루어져 있습니다. 정적 k-mer와 빈도 기반 BPE는 보존된 스플라이스 접합부와 low-complexity repeat(저복잡도 반복 서열)에 똑같은 서열 분할 단위(granularity)를 배정합니다. 2025–2026년에 등장한 다섯 가지 토큰화 전략은 motif 사전, 미분 가능한 청킹, 국소 토큰 병합, 연속 벡터 패치, 결정론적 전장 유전체 압축으로 이 제약을 넘어섰습니다(**그림13-8**, **그림13-9**).

**DNAMotifTokenizer**는 통계적 병합 대신 선별하고 정리한 motif를 사용해 879개의 비중복 JASPAR 2024 CORE 척추동물 위치 가중 행렬(position weight matrix, PWM; ≤12 bp 및 역상보 포함)을 901개 토큰(motif 827개, 3-mer 64개, 단일 염기 5개, 특수 토큰 5개)으로 이진화했습니다([Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). 왼쪽에서 오른쪽으로 greedy 탐색(greedy scanning; 4–12-bp 구간, 0–2-bp 오프셋 허용)을 수행해 motif가 일치하면 온전한 motif 토큰을 출력하고 그 외 구간은 3-mer로 대체합니다. 부동소수점 연산량(FLOPs)을 동일하게 맞춘 12층 BERT 평가에서 다섯 개 벤치마크 모음(GUE, NT-18, DART-Eval, Genomic Benchmarks, SCREEN) 전반에 걸쳐 BPE와 대등하거나 앞섰고 종간 일반화(효모 0.4662 MCC, 생쥐 0.5509 MCC GUE)도 보였으나 주석이 없는 motif는 사전에 포함되지 않아 여전히 3-mer 대체에 의존합니다.

**DNAChunker**([Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019))는 8,192-bp 인간 구간으로 학습하는 172M 매개변수 양방향 마스크드 언어 모델 안에서 분절 자체를 end-to-end 방식으로 학습함으로써 정적 어휘를 없앴습니다. 두 단계의 계층적 인코더가 염기 위에 양방향 Mamba 층을 실행하고 투영된 쿼리와 키 벡터의 코사인 비유사도로 인접 위치 `t − 1`과 `t` 사이의 경계 확률 `p_t = 0.5(1 − cos(q_t, k_{t−1}))`을 계산합니다. 압축률 제어 손실 함수(ratio loss)가 평균 압축률을 유도하는 동안 **마스크 보호**(mask protection)가 모든 `[MASK]` 위치 바로 앞뒤에 경계를 강제해 정보 누출을 차단합니다. 중앙의 8개 트랜스포머 블록이 청크 평균 위치 기반 RoPE로 압축 세그먼트를 처리한 뒤 2단계 디코더가 확률 기반 게이팅을 적용한 순방향 및 역방향 순환 연산(probability-gated recurrence; `SCAN→`, `SCAN←`)으로 1-bp 표현을 복원합니다. 주석 레이블 없이도 DNAChunker는 보존된 엑손, 프로모터, phyloP 점수가 높은 genome 구간(예: *H3C13*)에는 짧은 청크를 배정하고 SINE 반복에는 긴 청크를 배정하며 indel이 발생한 경우에도 BPE보다 높은 분절 안정성을 유지합니다. 또한 1.2B 매개변수 GENERator의 13% 규모로 Nucleotide Transformer 18개 데이터셋 중 10개에서 최고 성능(히스톤 표지 평균 +14.2% 향상 포함)을 기록했습니다([Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019)).

**MergeDNA**([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032))는 380M 매개변수 오토인코더 안에서 상향식으로 동적 토큰화(dynamic tokenization)를 구현합니다. 4층과 16-bp 국소 어텐션 창으로 구성되며 유사한 인접 쌍을 soft merging 방식으로 병합하는 미분 가능한 **토큰 병합**(Token Merging, ToMe)을 갖춘 선형 시간 **국소 인코더**(Local Encoder)가 압축 토큰 `Z_L`과 모든 염기-토큰 병합 이력을 기록하는 이진 **소스 행렬**(source matrix) `S ∈ {0, 1}^{L×N}`을 출력합니다. 20층 전체 어텐션 **잠재 인코더**(Latent Encoder)가 전역 문맥을 모델링하고 대칭 **국소 디코더**(Local Decoder)가 `Z̃_N = Sᵀ Ẑ_L` 연산으로 병합된 토큰을 염기 수준 표현으로 되돌립니다. 병합 토큰 복원(Merged Token Reconstruction, MTR), 잠재 MTR(`λ = 0.25`), 그리고 토큰 마스크를 `S`로 염기에 투영하는 적응형 마스크 토큰 모델링(Adaptive Masked Token Modeling, AMTM)을 함께 사전학습한 결과 MergeDNA는 영역별로 서로 다른 토큰 길이 분포를 학습해(BPE의 일률적인 약 6-bp 정점과 달리) 스플라이스 부위 `k = 4` bp, 프로모터 `k = 7` bp, 인핸서 `k = 9` bp에서 정점을 보였으며 SpliceAI 스플라이싱 예측에서 기존 SpliceAI(63.2)를 크게 앞서는 평균 AUROC 69.8(백분율 척도)을 기록했습니다([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)).

![염기 6개, 4개, 7개, 9개 길이의 토큰으로 자른 띠와 901개 가운데 827개가 motif인 토큰의 띠](../assets/figures/ch13_fig08_token_length_by_region.png)

**그림 13-8. 영역마다 길이가 달라지는 학습한 토큰과 목록에서 온 motif 토큰.** (a) 가장 흔한 토큰 길이이며 모든 토큰이 이 길이인 것처럼 그렸습니다. BPE는 어디에서나 약 6염기입니다(호박색). MergeDNA는 스플라이스 부위, 프로모터, 인핸서에서 길이가 저마다 다릅니다(청록색). 염기의 색은 예시입니다. (b) DNAMotifTokenizer의 어휘입니다. 토큰 901개의 대부분은 알려진 결합 motif입니다. 자료: [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032), [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126) (preprint).

<iframe src="../assets/animations/bpe-vs-learnable-chunking.html?v=2" title="스플라이스 경계를 가로질러 병합하는 정적 BPE와 학습 가능한 적응 청킹의 비교" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![스플라이스 접합부를 가로질러 염기를 합치는 정적 빈도 기반 BPE와 보존 motif에는 짧은 토큰을, 반복 구간에는 긴 청크를 배치하는 문맥 적응형 학습 토크나이저의 비교](../assets/animations/bpe-vs-learnable-chunking.png)

</iframe>

이 36-bp 예시 구간은 스플라이스 접합부와 `TATAAA` 프로모터 옆에 반복 구간을 나란히 배치해 [Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019)과 [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)이 보고한 염색체 전반의 경향을 반영합니다. 정적 BPE는 문맥 없이 빈번한 쌍을 합치므로 `CAG|GT` 경계를 가로질러 병합하고 반복 구간을 중간 크기 토큰으로 쪼갭니다. 반면 DNAChunker는 보존 motif에서 경계 확률 `p_t = 0.5(1 − cos(q_t, k_{t−1}))`을 높여 짧은 토큰을 지키고 반복 구간에서는 낮춰 긴 청크를 만들며 MergeDNA 역시 국소 창 ToMe 병합과 소스 행렬 `S`로 국소 서열 분할 단위(granularity)를 조절합니다.

두 가지 추가 설계는 토큰 사전 자체를 버립니다. **GenoJEPA**([Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255))는 각 염기를 16차원으로 임베딩한 뒤 비중첩 **16-bp 패치**로 자르고 평탄화한 패치를 트랜스포머 입력(`D_hidden = 512`)으로 선형 투영해 어휘 희소성 없이 서열 길이를 16× 줄이면서 패치 내부의 염기 순서를 그대로 보존합니다(14장). 염색체 척도에서는 **PFPTok**([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w))이 pangenome 인덱싱의 **Prefix-Free Parsing** (PFP)을 적용해 폭 *w*의 Karp–Rabin 롤링 해시가 법 *p*로 0이 되는 트리거 문자열마다 서열을 서로 중첩되는 가변 길이 phrase(해시 조건에 따라 분할된 서열 구간)로 분할하고 사전순 정렬 딕셔너리로 인덱싱합니다. 4.5-Mb *Mycobacterium tuberculosis* (MTB) 전장 genome에서 PFPTok(`w = 2,000, p = 4,096`)은 genome당 평균 학습 1,149.30토큰과 테스트 1,141.88토큰으로 압축해(단일 실행에 4시간 이상 걸리고 623,092토큰을 만들며 genome 추가 시 64 GB RAM을 초과한 BPE와 대조) 세균 전장 유전체를 표준 12층 BERT 분류기에 직접 입력할 수 있게 했습니다. 450 kb 인간 DNALongBench ETGP 구간(`w = 100, p = 4,096`)에서 PFPTok+BERT는 AUROC 0.9496을 기록해 HyenaDNA(0.9338)와 Caduceus(0.9044)를 앞섰지만 유전적 다형성이 존재하는 조직별 eQTL 데이터에서는 rare allele로 인해 phrase의 정확한 서열 일치가 깨지면서 `[UNK]` 비율이 ETGP의 2.14%에서 10.62%–20.15%로 상승했습니다([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)).

![표시된 문자열에서 잘린 네 개의 겹치는 단어, 단어 세 개의 사전, 토큰 네 개, 그리고 1,149와 623,092를 나타낸 막대](../assets/figures/ch13_fig09_prefix_free_parsing.png)

**그림 13-9. 긴 단어를 토큰 하나로 바꾸는 prefix-free parsing.** (a) genome의 한 구간을 트리거 문자열(산호색)에서 자르며 이웃한 단어는 트리거를 함께 가집니다. 서로 다른 단어(Words)는 정렬된 사전(Dictionary)에 한 번씩 들어갑니다. 그러면 genome은 단어 번호를 늘어놓은 목록(Tokens)이 됩니다. 첫째와 셋째 단어는 똑같아서 번호도 같습니다. (b) *Mycobacterium tuberculosis* genome의 토큰 수입니다. prefix-free parsing의 값은 여러 genome의 평균이고 BPE의 값은 한 번 실행한 결과입니다. (b)의 자료: [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

---

## 통제된 토큰화 ablation 실험과 실용적 선택 지침

초기 유전체 언어 모델 비교는 토크나이저 선택을 모델 규모, 아키텍처, 사전학습 데이터와 함께 섞어 평가했습니다. 2024년부터 2026년 사이의 통제된 ablation 실험은 토큰화 변수만 독립적으로 분리해 모든 생물학적 과제 유형에서 일관되게 승리하는 단일 방식은 없음을 입증했습니다(**그림13-10**~**그림13-12**).

동일한 Mamba 백본과 일치된 난수 시드로 44개 과제를 비교한 ablation 실험은 과제에 따른 뚜렷한 역전을 드러냈습니다([Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456); **그림13-10**). 단일 뉴클레오타이드 토큰화는 스플라이스 부위 검출에서 +0.2235 MCC(*p* < 10⁻⁴), 프로모터 예측에서 +0.0289 MCC(*p* < 10⁻⁴)만큼 BPE를 앞섰고 후성유전학적 과제 및 생물 분류학적 과제에서도 소폭 우위를 보였으며 코딩, 인핸서, 전사인자 과제에서는 대등했습니다. BPE가 우위를 보인 영역은 SARS-CoV-2 바이러스 계통 분류뿐이었습니다(+0.0726 MCC, *p* < 2 × 10⁻⁴, 즉 단일 뉴클레오타이드 빼기 BPE 기준 −0.0726). 공개 인코더들의 스플라이스 부위 비교에서도 고정 해상도인 DNABERT(0.931 MCC)와 Nucleotide Transformer(0.941 MCC)가 선두를 지킨 반면 BPE 기반 DNABERT-2는 0.096 MCC 하락했습니다.

![0을 기준으로 스플라이스 부위 +0.2235, 프로모터 +0.0289, 바이러스 계통 -0.0726인 막대](../assets/figures/ch13_fig10_single_bases_or_bpe.png)

**그림 13-10. 스플라이스 부위에서는 단일 염기, 바이러스 계통에서는 BPE의 우세.** 토큰만 다르고 나머지는 같은 Mamba 모델에서 단일 염기 토큰의 MCC에서 BPE의 MCC를 뺀 값입니다. 오른쪽 막대는 단일 염기(남색)가, 왼쪽 막대는 BPE(호박색)가 나은 과제입니다. 44개 과제 가운데 나머지에서는 차이가 작거나 없었습니다. 위에서부터 스플라이스 부위, 프로모터, 바이러스 계통입니다. 자료: [Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456).

인코더와 디코더 전반의 통제된 트랜스포머 비교는 최적 토큰화가 공간 정밀도와 사전학습 목적함수 모두에 좌우됨을 보여 줍니다(**그림13-11**). 28개 데이터셋 GUE 벤치마크에서는 DNABERT-2가 중첩 6-mer를 4,096토큰 BPE로 교체해 3–4× 적은 연산으로 평균 점수를 60.92에서 65.33으로 끌어올리고 28개 중 21개 과제를 이겼으며([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)) GROVER의 601토큰 인간 BPE는 다음 6-mer 정확도를 2.0%로 높여 DNABERT-2(0.6%)와 고정 k-mer(≤0.4%)를 앞섰습니다([Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0)). 그러나 부동소수점 연산량(FLOPs)을 동일하게 맞춘 12층 BERT의 다섯 벤치마크 모음 비교에서는 BPE가 다섯 모음 중 네 곳과 500 bp 이상 서열에서 우세했음에도 Nucleotide Transformer 스플라이스 공여 부위 예측에서는 중첩 3-mer가 BPE를 압도했습니다(0.9776 vs 0.6612 MCC; [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). 3B 생성 모델 규모(OpenGenome2 진핵생물 genome 서열 구간에서 동일 Llama 3 디코더로 50B 토큰 학습)에서는 CARBON의 비중첩 6-mer가 Sequence Recovery(43.25% vs BPE-32k 21.68% 및 BPE-50k 23.48%)와 *BRCA2* AUROC(75.04% vs 63.40% 및 66.51%) 모두에서 BPE를 크게 앞섰습니다([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119)). 삼염기 반복 확장(triplet expansion) 판별에서 BPE가 보인 유일한 우위는 `(CAG)₁₀` 반복을 비정상적인 긴 토큰 두 개로 합쳐 버린 토큰화 artifact에서 비롯되었습니다.

![시험 네 개에서 k-mer와 BPE의 점수. 세 시험에서는 k-mer가, GUE에서는 BPE가 앞선다](../assets/figures/ch13_fig11_no_best_tokenizer.png)

**그림 13-11. 모든 시험에서 가장 나은 토크나이저는 없습니다.** 시험 네 개에서 얻은 k-mer(남색)와 BPE(호박색)의 점수입니다. 위의 두 줄은 CARBON 디코더에서 6-mer와 두 크기의 BPE 어휘를 비교한 것입니다. 서열 복원(Sequence recovery)은 백분율이고 *BRCA2* 변이 점수는 AUROC의 백분율입니다. 셋째 줄은 인코더에서 겹치는 3-mer와 BPE를 비교한 스플라이스 공여 부위의 MCC × 100입니다. 넷째 줄은 겹치는 6-mer와 BPE를 비교한 GUE 평균 점수입니다. 점은 같은 줄 안에서만 비교합니다. 자료: [Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119) (preprint), [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126) (preprint), [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006).

효율성과 구성요소 ablation 실험은 압축 토크나이저와 학습 가능한 청킹의 이득을 분리해 보여 줍니다(**그림13-12**). 배치 크기 1로 맞춘 450,000-bp DNALongBench ETGP 입력에서 PFPTok+BERT는 창당 평균 46.3토큰으로 압축해 단일 염기 NTv3-100M(450,048토큰) 대비 에폭 시간을 12.7×(39.1 vs 495.1 s/epoch), 최대 GPU 메모리를 36×(1.8 vs 65.0 GB VRAM) 줄였습니다([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)). 이 450 kb 인간 분류 비교는 4.5-Mb MTB 전장 유전체 설정(1,149.30 vs BPE 623,092토큰)과 별개 척도로 구분해야 합니다. 8과제 Genomic Benchmarks에서 MergeDNA의 동일 매개변수 ablation 실험은 국소 인코더 도입에 +0.39, MTR 추가에 +1.03, 적응형 MTM 추가에 +1.57의 정확도 향상을 확인했으며 최종 90.87% top-1 정확도에 도달했습니다([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)).

![prefix-free parsing이 훨씬 짧은 토큰, 시간, 메모리의 막대 쌍과 세 단계를 거쳐 90.87%까지 오르는 정확도](../assets/figures/ch13_fig12_cost_and_gain.png)

**그림 13-12. 비용을 낮추는 압축과 정확도를 높이는 학습된 병합.** (a) 450,000염기의 인간 구간 하나의 토큰 수, 한 에폭의 시간, 최대 GPU 메모리입니다. 청록색은 PFPTok과 BERT, 연한 남색은 NTv3-100M입니다. 막대 쌍마다 큰 값에 대한 비율로 그렸습니다. 두 모델은 구조도 달라서 토큰만으로 이 차이를 설명할 수는 없습니다. (b) MergeDNA에 구성요소를 차례로 더할 때 여덟 과제의 평균 정확도입니다. 왼쪽부터 기준 모델, 국소 인코더, 병합 토큰 복원, 적응형 마스킹입니다. 숫자는 기준 모델보다 오른 정도이고 마지막 모델은 90.87%입니다. 축은 89%에서 시작합니다. 자료: [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w), [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032).

토큰화는 백본 아키텍처와도 강하게 상호작용합니다. 가변 길이 BPE를 다중 해상도 U-Net과 결합하면 풀링 층 사이의 공간 정렬이 무너져 스플라이스 부위 성능이 급격히 붕괴하고([Karpinsky et al. 2026](https://doi.org/10.48550/arxiv.2606.30140)) 고정 6-mer 토큰을 4× U-Net 풀링과 짝지으면 슬라이딩 창에서 24-nt 주기로 예측 확률이 진동하는 현상(periodic probability oscillation)이 발생하며([Ebbert et al. 2026](https://doi.org/10.1093/nar/gkag704)) 이 상호작용은 15장에서 자세히 분석합니다. **표13-2**는 각 토크나이저를 표적 생물학 과제와 백본에 대응시킨 선택 지침입니다.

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
