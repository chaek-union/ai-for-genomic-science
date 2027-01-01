# 11장. 언어 모델의 기초

한 편의 논문에서 특정 유전변이와 질환의 연관성을 보고한 문장을 어떻게 찾을 수 있을까요? PubMind 연구진은 2025년 2월까지 수집한 PubMed 초록 41,682,357건과 PubMed Central(PMC)의 오픈 액세스 논문 전문 5,425,084편을 분석했습니다([Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4)). ESM-2는 2억 5,000만 개가 넘는 단백질 서열(protein sequence)을 사용해 주변 서열을 보고 가려진 아미노산(masked amino acid)을 예측하도록 학습했습니다([Simon et al. 2024](https://doi.org/10.1038/s41592-024-02354-y)). 질환 관련 유전변이(variant)를 세포 기전과 연결하려면 변이 등록 데이터베이스(variant registry), 임상 증례 보고(clinical case report), 유의어가 풍부한 자연어로 작성된 기전 논문에 흩어진 근거를 통합해야 합니다. *APOE* ε4를 검색하면 문자열이 정확히 일치하는 논문만 찾을 때 어떤 정보를 놓치는지 알 수 있습니다(**그림11-1**). ε4는 같은 염색체 위의 allele 조합인 haplotype의 이름입니다. 흔히 쓰는 세 가지 유형 구분에서 ε4는 정방향 가닥(forward strand)의 `rs429358`과 `rs7412`에 모두 C가 있는 조합입니다([Jackson et al. 2024](https://doi.org/10.1038/s41582-024-00988-2)). 두 위치 중 한 곳만 언급하는 논문도 있습니다. 또 어떤 논문은 전구 단백질(precursor protein)의 변화인 `p.Cys130Arg`만 언급합니다. 이는 `rs429358`에서 T가 C로 바뀔 때 나타나는 변화입니다([ClinVar RCV000991302](https://www.ncbi.nlm.nih.gov/clinvar/RCV000991302/)). 언어 모델(language model)은 대규모 텍스트 말뭉치에서 통계적 구조를 직접 학습해 동의어 관계(synonymy), 개체 경계(entity boundary), 관계 문맥(relational context)을 수치 벡터로 부호화함으로써 이 병목을 해소합니다. 현대 인코더(encoder)는 초록과 임상 기록 전체를 병렬로 읽어 학술지마다 실제 텍스트상의 표현이 달라도 유전자, 변이, 약물, 표현형(phenotype) 언급을 서로 연결합니다.

![유전자 안에서 APOE ε4 haplotype을 이루는 두 위치와 바뀐 아미노산, 그리고 ε4를 검색했을 때 한 편만 찾아지는 논문 네 편](../assets/figures/ch11_fig01_names_of_one_haplotype.png)

**그림 11-1. 이름이 여럿인 하나의 haplotype.** (a) ε4 haplotype은 *APOE*의 두 위치가 모두 C입니다. `rs429358`의 C는 전구체 단백질의 130번 위치를 아르기닌으로 바꿉니다(산호색). (b) 관련 생물학을 다루면서 이 이름들 가운데 하나씩만 쓴 논문 네 편입니다. "ε4"를 그대로 검색하면 이 문자열이 있는 논문만 나옵니다. 논문은 예시입니다. `rs7412`만 적은 논문이 반드시 ε4를 다루는 것은 아닙니다. 다른 haplotype도 그 위치가 C이기 때문입니다.

---

## 의생명과학 텍스트의 수치적 표현

### 정수 인코딩의 한계와 서브워드 토큰화

디지털 컴퓨터는 문자열을 의미적 기하 구조가 전혀 없는 임의의 코드 포인트(code point)로 저장합니다. 문자 `g`의 인코딩은 `e`와 수학적 관련이 없고 단어 `gene`은 `genetic`이나 `genomic`과 수치적으로 가깝지 않습니다. 어휘의 각 단어에 `gene = 1`, `protein = 2`, `umbrella = 5000`처럼 임의의 이산 정수 식별자(discrete integer identifier)를 붙이면 수치적 거리가 의미와 무관해지고 희소 원-핫 벡터(one-hot vector)로 펼치면 서로 다른 모든 단어 쌍의 유클리드 거리가 동일해져 `gene`과 `protein` 사이의 생물학적 근접성이 사라집니다(**그림11-2a**). 고정된 단어 단위 어휘는 `CRISPR`나 `rs429358`처럼 새로 만들어진 기호, 약물명, mutation 식별자가 미리 정한 조회 표 밖에 나타날 때마다 어휘 외(out-of-vocabulary) 오류를 일으켜 끊임없이 확장되는 의생명과학 명명법을 감당하지 못합니다. 현대 언어 모델은 서브워드 토큰화(subword tokenization) 알고리즘으로 이 문제를 극복합니다. 대표적으로 **바이트 쌍 인코딩**(byte-pair encoding, BPE)과 **WordPiece**는 데이터에서 반복적으로 등장하는 문자 서열을 점진적으로 병합해 간결한 서브워드(subword) 어휘를 구축함으로써 자주 등장하는 단어는 분할하지 않고 유지하며 희귀 문자열은 반복 등장하는 서브워드 단위로 분할합니다. 최초의 트랜스포머(transformer) 기계 번역(machine translation) 실험에서는 영어–독일어에 37,000개 BPE 병합 토큰(token), 영어–프랑스어에 32,000개 WordPiece 토큰으로 공유 서브워드 어휘를 구성해 어휘의 간결성과 서열 길이 사이의 균형을 맞추었습니다([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762), NeurIPS). 의생명과학 분야에서는 이 서브워드 어휘를 목표 도메인에 맞추는 일이 특히 중요합니다. 일반 영어 토크나이저는 전문 용어를 의미 없는 조각으로 산산이 쪼개 버리기 때문입니다. **그림11-3a**에 요약되어 있듯 일반 BERT의 WordPiece 어휘는 `naloxone`을 4조각으로, `acetyltransferase`를 7조각으로 쪼개어 토큰화된 서열 길이를 부풀리고 관련 없는 형태소(morpheme)에 걸쳐 문맥 신호를 희석합니다([Gu et al. 2021a](https://doi.org/10.1145/3458754)). 반면 PubMed 텍스트에서 직접 구축한 도메인 특화 WordPiece 어휘는 `naloxone`과 `acetyltransferase`를 모두 분할되지 않은 단일 토큰으로 유지하며 의생명과학 벤치마크 전반에서 평균 서열 길이를 압축합니다(**그림11-3b**). 그 결과 입력 길이가 BC5-chem에서는 35.9개에서 28.0개 조각으로, ChemProt에서는 75.4개에서 55.5개로, DDI에서는 106.0개에서 75.9개로, BioASQ 텍스트 구절에서는 702.4개에서 541.4개로 줄어듭니다([Gu et al. 2021a](https://doi.org/10.1145/3458754)). 고정 단위와 데이터 기반 서브워드 압축 사이의 이 절충 관계는 13장에서 DNA를 단일 염기(single base), k-mer, BPE 토큰으로 나눌 때 그대로 다시 등장합니다.

![정삼각형의 꼭짓점에 놓인 gene, protein, umbrella의 원-핫 벡터와, 색을 넣은 숫자와 화살표로 나타낸 insulin, glucose, umbrella의 밀집 벡터](../assets/figures/ch11_fig02_numbers_for_words.png)

**그림 11-2. 모든 단어가 똑같이 떨어진 원-핫 벡터와 그렇지 않은 밀집 벡터.** (a) 각 단어는 어휘에서 자기 항목에만 1이 있으므로 어느 두 단어든 거리가 같습니다. (b) 표 11-1의 좌표 300개 가운데 다섯 개입니다. 청록색은 양수이고 호박색은 음수입니다. 화살표는 이 다섯 좌표를 따릅니다. insulin과 glucose는 거의 같은 방향을 가리키고 umbrella는 둘과 다른 방향을 가리킵니다.

![BERT에서는 7조각과 4조각, PubMedBERT에서는 한 조각씩인 acetyltransferase와 naloxone, 그리고 네 과제에서 PubMedBERT일 때 더 짧은 입력](../assets/figures/ch11_fig03_word_pieces.png)

**그림 11-3. 전문 용어를 자르지 않는 PubMed 어휘.** (a) BERT의 어휘와 PubMedBERT의 어휘로 자른 두 단어입니다. 조각 수는 오른쪽에 적었습니다. (b) 네 과제에서 어휘에 따른 입력의 평균 길이입니다. 축은 로그 눈금입니다. 자료: [Gu et al. 2021a](https://doi.org/10.1145/3458754).

### 단어 임베딩과 분포 가설

연속 공간의 단어 임베딩(word embedding)은 비슷한 주변 문맥에 등장하는 단어들이 관련된 의미 특성을 공유한다는 언어학 원리인 **분포 가설**(distributional hypothesis)을 구현해 이산 인코딩의 기하학적 한계를 해결합니다. 의생명과학 문헌에서 "We measured *insulin* levels in blood samples"(혈액 시료에서 *insulin* 농도를 측정했다), "We measured *glucose* levels in blood samples"(혈액 시료에서 *glucose* 농도를 측정했다), "We measured *glucagon* levels in blood samples"(혈액 시료에서 *glucagon* 농도를 측정했다) 같은 문장들은 세 대사 관련 분자를 사실상 똑같은 문법적 위치에 배치합니다. 이런 문장 수백만 개로 신경망 모델을 학습시키면 각 단어가 정적 임베딩(static embedding) 모델에서 보통 100에서 300개 실수로 이루어진 밀집 벡터(dense vector)에 사상되어 문맥 분포를 공유하는 토큰들이 벡터 공간(vector space)의 가까운 좌표로 모입니다. 따라서 `insulin`과 `glucose`의 벡터는 작은 각거리(angular distance)를 두고 가까이 자리하는 반면 무관한 명사인 `umbrella`는 공간의 먼 영역에 놓입니다(**표11-1**; **그림11-2b**).

**표 11-1. 정적 단어 임베딩의 일부 좌표 예시.**

| 단어 | 300차원 임베딩 벡터 예시(일부 좌표) | 의미적으로 가까운 단어들의 영역 |
|---|---|---|
| `insulin` | `[0.2, −0.5, 0.8, 0.1, …, 0.3]` | 대사 신호전달(metabolic signaling, `glucose`와 인접) |
| `glucose` | `[0.3, −0.4, 0.7, 0.2, …, 0.4]` | 대사 신호전달(`insulin`과 인접) |
| `umbrella` | `[−0.8, 0.9, −0.2, 0.6, …, −0.5]` | 일상 사물(벡터 공간에서 원거리) |

밀집 임베딩 공간은 도메인에서 반복적으로 나타나는 유추 관계를 벡터 간 선형적인 차이(linear relational offset)로 표현하기도 합니다. 일반 언어의 고전적 관계인 `king − man + woman ≈ queen`을 넘어 의생명과학 말뭉치에서도 `BRCA1 − breast + ovary ≈ BRCA2`나 `insulin − pancreas + liver ≈ glucose` 같은 도메인 특유의 규칙적 관계가 형성됩니다. 유전성 난소암이나 간 포도당 대사를 다루는 논문들이 유방암이나 췌장 연구와 유사한 통사적 문맥(syntactic context)을 공유하기 때문입니다. 이처럼 정적 임베딩은 수작업 온톨로지(ontology) 설계 없이도 말뭉치 전반의 동시 출현(co-occurrence) 패턴을 재사용 가능한 수치 특성(feature)으로 압축합니다. 그러나 어휘의 각 문자열에 단 하나의 고정 좌표만 배정하기 때문에 한 용어가 학문 분야에 따라 여러 뜻을 지닐 때 곧바로 한계에 부딪힙니다.

<iframe src="../assets/animations/word-vectors.html?v=3" title="문장을 읽어 나가며 단어가 벡터 공간에서 자리를 찾아가는 애니메이션" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![벡터 공간에서 서로 가까이 모인 인슐린, 포도당, 글루카곤과 멀리 떨어진 우산](../assets/animations/word-vectors.png)

</iframe>

아홉 개의 단어가 아홉 개의 문장에서 각자의 벡터를 학습합니다. 문장을 하나 읽을 때마다 한 단어가 주변 단어 쪽으로 이동하며 같은 문장 틀에 들어맞는 단어들은 결국 가까이 모입니다. 화면의 위치는 이 문장들로 작은 3차원 임베딩을 실제로 학습해 얻은 결과이며 실제 임베딩은 수백 차원과 수백만 문장을 사용합니다. 노란색은 현재 읽고 있는 부분을 표시합니다.

> **[선택 심화: 수학]**
>
> *단어 벡터 사이의 cosine similarity*
>
> 두 임베딩 벡터 *a*와 *b* 사이의 기하학적 근접성은 흔히 벡터 크기에 무관하게 정규화된 내적(normalized inner product)을 계산하는 cosine similarity(코사인 유사도)로 측정합니다.
>
> `cosine_similarity(a, b) = (a ⋅ b) / (‖a‖ × ‖b‖)`
>
> 여기서 `a ⋅ b`는 각 좌표끼리 곱해 더한 내적(dot product)이고 `‖a‖ = √(∑ a_i²)`는 벡터 *a*의 유클리드 노름(Euclidean norm)이며 점수는 `−1`(정반대 방향)부터 `+1`(동일 방향)까지 범위를 갖습니다. 예시 3차원 벡터 `insulin = [0.8, 0.3, 0.1]`과 `glucose = [0.7, 0.4, 0.2]`에서 내적은 `0.8 × 0.7 + 0.3 × 0.4 + 0.1 × 0.2 = 0.70`이고 각 노름은 `√(0.64 + 0.09 + 0.01) = 0.860`과 `√(0.49 + 0.16 + 0.04) = 0.831`이며 이에 따른 cosine similarity는 `0.70 / (0.860 × 0.831) = 0.980`으로 임베딩 공간에서 두 벡터의 방향이 매우 유사함을 보여 줍니다.

<iframe src="../assets/animations/cosine-similarity.html?v=2" title="두 단어 벡터의 길이가 아니라 각도를 비교하는 cosine similarity" loading="lazy" style="display:block;width:100%;height:463px;margin:1.5em 0 1em;border:0">

![인슐린과 글루카곤의 벡터는 12도 떨어져 cosine similarity가 0.98이고 우산은 111도 떨어져 -0.36이며, 벡터의 길이를 반으로 줄이면 내적은 반이 되지만 cosine similarity는 그대로인 그림](../assets/animations/cosine-similarity.png)

</iframe>

이 세 벡터는 위의 작은 임베딩이 인슐린, 글루카곤, 우산에 대해 학습한 3차원 위치입니다. 인슐린과 글루카곤은 같은 종류의 문장에 나오므로 두 벡터의 방향은 12°만 떨어져 있고 cosine similarity는 0.98입니다. 글루카곤 벡터의 길이를 반으로 줄이면 내적은 10.03에서 5.02로 반이 되지만 cosine similarity는 각도에만 달려 있으므로 변하지 않습니다. 우산의 벡터는 인슐린에서 111° 떨어져 있어 cosine similarity가 −0.36으로 낮아집니다.

---

## 문맥 의존적 표현과 셀프 어텐션

정적 임베딩 표는 다의어(polysemous word)의 서로 다른 뜻을 벡터 하나로 합쳐 버리므로 생물학 텍스트에서 심각한 모호성을 일으킵니다. 명사 "expression"은 "We measured gene *expression* using RNA-seq"(RNA-seq을 이용해 유전자 발현을 측정했다)에서는 전사(transcription) 활성을 뜻하지만 "Her facial *expression* suggested confusion"(그녀의 표정에서 혼란스러움이 드러났다)에서는 정서적 표정을 뜻합니다. 마찬가지로 기호 `CAT`은 인간 카탈레이스(catalase) 유전자(*CAT*), 집고양이(*Felis catus*), 컴퓨터 단층촬영(computed axial tomography), 클로람페니콜 아세틸전달효소(chloramphenicol acetyltransferase)를 모두 가리킬 수 있습니다. **문맥 의존적 임베딩**(contextualized embedding)은 문장 안의 모든 주변 단어에 조건화된 문맥 의존적 토큰 벡터를 생성해 다의성을 해결합니다. **어텐션 메커니즘**(attention mechanism)은 입력 서열에서 각 토큰의 Query를 다른 모든 토큰의 Key와 비교해 적합도 점수(compatibility score)를 계산하고 이를 소프트맥스(softmax)로 정규화한 가중치로 각 토큰의 Value 벡터를 가중합하는 미분 가능(differentiable) 라우팅(routing) 연산으로 이러한 문맥 통합을 수행합니다. "The *TP53* gene encodes a protein that regulates cell cycle progression"(*TP53* 유전자는 세포 주기 진행을 조절하는 단백질을 부호화한다)이라는 문장을 생각해 봅시다. `protein`의 문맥 벡터를 구성할 때 어텐션은 `TP53`(특정 유전자 산물인 gene product를 식별하는 데 예컨대 0.45), `regulates`(분자 활성인 molecular activity를 부호화하는 데 0.30), `cell cycle`(관련 생물학적 경로를 특정하는 데 0.15)에 높은 가중치(weight)를 배정하는 반면 `The`, `a`, `that` 같은 기능어(function word)에는 합쳐서 0.02 안팎의 미미한 가중치만 부여합니다. 이 가중치는 현재 입력 텍스트에 등장한 토큰들에 따라 달라지므로 표면상 같은 단어 `expression`이라도 유전체학 논문에서는 전사와 RNA-seq 이웃 쪽으로, 임상 기록에서는 정서와 심리 이웃 쪽으로 이동합니다. 모든 토큰 쌍의 적합도를 병렬로 계산하면 단일 층 안에서도 모든 위치가 가까운 수식어와 먼 절의 문맥을 함께 모을 수 있습니다. 각 층이 문장 전체로부터 토큰 벡터를 한꺼번에 갱신하므로 문맥 모델은 수작업 의미 사전 없이도 생물학적 의미와 비생물학적 의미를 안정적으로 분리합니다.

<iframe src="../assets/animations/context-vectors.html?v=3" title="서로 다른 두 문장에서 어텐션이 단어 expression의 벡터를 이동시키는 애니메이션" loading="lazy" style="display:block;width:100%;height:489px;margin:1.5em 0 1em;border:0">

![두 문장 각각에 따라 벡터 공간의 서로 다른 두 위치에 놓인 단어 expression](../assets/animations/context-vectors.png)

</iframe>

어텐션은 각 문장에서 단어 "expression"에 서로 다른 벡터를 부여합니다. 막대와 선의 굵기는 가중치를 나타내며 해당 단어는 문장 속 벡터들의 가중 평균 위치로 이동합니다. 시작 위치는 단순화한 3차원 예시이며 가중치는 이어서 정식화하는 스케일 조정 내적(scaled dot-product)과 소프트맥스 방정식으로 계산합니다. 실제 모델은 먼저 각 벡터를 학습된 Query, Key, Value로 변환합니다.

> **[선택 심화: 수학]**
>
> *scaled dot-product self-attention(스케일 조정 내적 셀프 어텐션)*
>
> 각 토큰 임베딩은 학습된 가중치 행렬(weight matrix)을 통해 차원이 `d_k`와 `d_v`인 Query(*Q*), Key(*K*), Value(*V*) 벡터로 투영됩니다. 모든 서열 위치 사이의 쌍별 적합도는 동시에 계산됩니다.
>
> `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`
>
> 토큰(token) `protein`이 `TP53`과 `regulates` 같은 다른 토큰에 주의를 기울이는 문장을 생각해 봅니다. 모델은 `protein`의 쿼리 벡터(query vector)와 각 토큰의 키 벡터(key vector)를 비교하기 위해 내적(dot product) `Q_i ⋅ K_j`를 계산합니다. 여기서 i는 `protein`의 위치이고 j는 비교 대상 토큰의 위치입니다. 이어서 각 점수를 `√d_k`로 나눕니다. `d_k`는 키 벡터의 차원입니다. `d_k = 64`이면 `√64 = 8`이므로 모든 점수를 8로 나눕니다. 이 크기 조정(scaling)은 차원이 커질 때 점수가 지나치게 커지는 것을 막아 줍니다. 점수가 매우 크면 소프트맥스(softmax)가 한 토큰에만 몰리기 때문입니다. 소프트맥스는 조정된 점수를 양수 가중치로 바꾸며 그 합은 1입니다. 예를 들어 `protein`이 `TP53`에 주는 가중치가 0.45, `regulates`에 주는 가중치가 0.30이라고 가정합시다. 나머지 토큰의 가중치를 합하면 0.25입니다. 그러면 `protein`의 갱신된 표현(representation)은 `0.45 × V_TP53`과 `0.30 × V_regulates`와 나머지 가중된 값 벡터(value vector)를 모두 더한 것입니다.

---

## 트랜스포머 아키텍처와 현대 언어 모델 설계

### 핵심 구성 요소, 멀티헤드 어텐션 및 레이어 유형

기계 번역을 위해 제안된 트랜스포머는 순차적 순환 처리를 입력 서열 전체에 걸친 병렬 셀프 어텐션으로 대체했습니다([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762)). 각 트랜스포머 레이어 스택(transformer stack)은 서브워드 입력 임베딩, 토큰 순서를 공급하는 위치 인코딩(positional encoding), 멀티헤드 셀프 어텐션(multi-head self-attention) 층, 위치별 피드포워드 신경망(position-wise feedforward network), 활성값(activation)을 안정화하는 층 정규화(layer normalization), 깊은 층에서도 기울기 흐름을 보존하는 잔차 연결(residual skip connection)이라는 여섯 가지 핵심 요소로 이루어집니다. 여러 어텐션 헤드를 병렬로 돌리면 서로 다른 투영 부분공간(projection subspace)이 같은 문장 안의 별개 언어 관계에 동시에 특화됩니다. "*TP53* mutations increase cancer risk"(*TP53* mutation은 암 위험을 높인다)라는 문장에서 첫째 헤드는 생물학적 개체(*TP53*과 암)를 연결하고 둘째 헤드는 인과 관계를 나타내는 술어(causal predicate: mutation과 증가)를 추적하며 셋째 헤드는 수식구와 핵심 명사(head noun)를 묶고 넷째 헤드는 더 넓은 임상 문맥에 주목한 뒤 모든 헤드의 출력을 이어 붙여 공유 출력 투영으로 통합합니다(**그림11-4**). 트랜스포머 층을 12층, 24층, 많게는 96층까지 쌓으면 초기 층은 개별 단어의 정체성(lexical identity)과 국소 구문을 부호화하고 중간 층은 통사적 의존성과 의미론적 논항(semantic argument)을 조직하며 깊은 층은 절을 가로지르는 추상적 도메인 관계를 통합하는 계층적 표현이 형성됩니다. 이 점진적 계층 구조는 4장, 8장, 9장에서 DNA 서열에 적용한 convolutional neural network (CNN)과 평행을 이루면서도 고정된 국소 수용장(receptive field)을 전역 쌍별 라우팅으로 바꾼 것입니다. 자연어 처리(natural language processing, NLP)와 생물학 전반에서 트랜스포머는 어텐션 마스크(attention mask)와 학습 목적 함수(objective function)에 따라 세 가지 구조 계열로 나뉩니다(**그림11-5**). BERT, BioBERT, SciBERT, PubMedBERT로 대표되는 **인코더 전용 트랜스포머**(encoder-only transformer)는 마스크드 언어 모델링(masked language modeling, MLM)으로 학습되며 인과 마스크가 없는 완전 양방향 어텐션 행렬을 적용해 모든 토큰이 좌우 문맥을 모두 활용하므로 개체명 인식(named entity recognition, NER), 관계 추출(relationship extraction), 초록에서 변이 및 질환을 나타내는 텍스트 구간 추출에 적합합니다. GPT 계열과 Evo 같은 자기회귀(autoregressive) 유전체 모델로 대표되는 **디코더 전용 트랜스포머**(decoder-only transformer)는 왼쪽에서 오른쪽으로 다음 토큰을 예측하는 하삼각 인과 마스크(causal mask)를 적용해 개방형 텍스트 생성, 환자용 보고서 요약, 서열 설계에 적합합니다. 최초의 번역 트랜스포머([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762))와 T5를 비롯한 인코더–디코더 모델(encoder–decoder model)은 양방향 인코더와 인과 디코더를 교차 어텐션(cross-attention)으로 결합해 서열 번역이나 구조화된 임상 기록을 표준화된 온톨로지로 변환하는 작업에 쓰입니다.

![TP53 mutations increase cancer risk 문장에서 서로 다른 단어를 잇는 어텐션 헤드 네 개의 호](../assets/figures/ch11_fig04_four_heads.png)

**그림 11-4. 한 문장에서 네 가지 관계를 읽을 수 있는 헤드 네 개.** 헤드는 위에서부터 두 개체(Entities), 원인과 그 동사(Cause), 수식어와 명사(Modifier), 문장 전체(Wide context)를 잇습니다. 역할은 예시입니다. 헤드의 역할은 학습으로 정해집니다. 간단한 이름을 붙일 수 없는 헤드도 많습니다.

![모든 칸이 채워진 인코더, 아래쪽 삼각형만 채워진 디코더, 인코더와 디코더를 합친 모델의 어텐션 마스크](../assets/figures/ch11_fig05_what_each_word_sees.png)

**그림 11-5. 각 단어가 볼 수 있는 단어를 정하는 마스크.** 각 행은 정보를 모으는 단어이고 채워진 칸은 그 단어가 볼 수 있는 단어입니다. 테두리를 두른 행이 아래의 예측을 냅니다. (a) 인코더는 가려진 단어를 양쪽 문맥으로 채웁니다. (b) 디코더는 현재 단어까지만 보고 다음 단어를 예측합니다. (c) 인코더가 소문자로 된 입력 구절을 읽습니다. 디코더는 "Memory"까지 썼습니다. 다음 단어를 고를 때 입력 전체(호박색)와 자신이 쓴 단어를 함께 씁니다.

### 현대 트랜스포머 개선과 연산 최적 스케일링

2021년부터 2026년 사이에 네 가지 공학적 및 이론적 진전이 자연어와 생물 서열 모델링 전반의 트랜스포머 아키텍처를 재편했습니다. 첫째, 고정 사인파 위치 인코딩과 학습된 절대 위치 임베딩(absolute positional embedding; [Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762))은 긴 생물 문맥에 알맞은 상대 위치 인코딩(relative positional encoding) 방식으로 대체되었습니다(**그림11-6**). **회전 위치 임베딩**(Rotary Position Embeddings, RoPE)은 Query와 Key 벡터를 위상 공간(phase space)에서 회전시켜 상대적 위치 차이를 직접 주입하는 방식으로 Nucleotide Transformer v2([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)), GPN-MSA([Benegas et al. 2025a](https://doi.org/10.1038/s41587-024-02511-w)), ModernGENA([Aspidova et al. 2026](https://doi.org/10.64898/2026.04.21.719816)), Evo([Nguyen et al. 2024](https://doi.org/10.1126/science.ado9336)), NTv3([Boshar et al. 2025](https://doi.org/10.64898/2025.12.22.695963))에 채택되었습니다. 한편 **선형 편향 어텐션**(Attention with Linear Biases, ALiBi)은 토큰 간 거리에 비례하는 선형 페널티(linear penalty)를 어텐션 헤드마다 다른 기울기로 어텐션 점수에서 차감해 학습 문맥 길이를 넘어서는 길이 외삽(length extrapolation)을 지원하며 DNABERT-2에 적용되었습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). 둘째, **FlashAttention**은 정확한 scaled dot-product attention 연산을 하드웨어 특성을 고려한 타일 단위 블록으로 나누어 GPU의 빠른 온칩 SRAM에서 처리함으로써 전체 `L × L` 어텐션 행렬을 GPU 주 메모리에 생성하고 저장하지 않고도 현대 의생명과학 및 DNA 트랜스포머 학습을 가속했습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Aspidova et al. 2026](https://doi.org/10.64898/2026.04.21.719816)). 셋째, Pre-LayerNorm 잔차 배치와 게이팅 기반 피드포워드 활성화 함수(gated activation: SwiGLU, GeGLU)의 조합은 깊은 모델 학습을 안정화하고 매개변수(parameter) 효율을 높였습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)). 넷째, 실증적인 연산 최적 스케일링 법칙(compute-optimal scaling law)은 고정된 연산 예산(compute budget) *C*에서 모델 매개변수 *N*과 학습 토큰 수 *D*를 함께 어떻게 늘려야 하는지 규명했습니다. 매개변수 350만 개에서 107억 개에 이르는 생물 언어 모델 약 260개(10¹⁸에서 10²¹ FLOPs, 즉 부동소수점 연산 횟수)에 대한 IsoFLOPs(동일한 총 연산량을 사용하는 조건) 스케일링 실험은 목적 함수에 따른 뚜렷한 분기를 보여 주었습니다(**그림11-7**). 연산량이 10배 늘 때마다 인과적 언어 모델링(causal language modeling, CLM) 모델은 매개변수를 `N ~ C^0.578`(약 4배)로, 토큰을 `D ~ C^0.422`(약 3배)로 확장하는 반면 마스크드 언어 모델은 매개변수를 `N ~ C^0.776`(약 6배)으로 훨씬 가파르게 키우고 토큰은 `D ~ C^0.230`(약 1.7배)으로 완만하게 늘립니다([Cheng et al. 2024](https://doi.org/10.1101/2024.06.06.597716)). 실제 연산 자원 배분에서 마스크드 인코더를 확장할 때는 말뭉치 크기보다 모델의 표현 능력(model capacity)을 훨씬 빠르게 키우는 편이 유리하지만 인과적 생성 모델은 매개변수와 토큰의 균형 잡힌 성장이 필요합니다. 이러한 스케일링 곡선에 맞추어 대규모 생물 사전학습은 매개변수 10억 개당 최소 약 200억 개 토큰을 목표로 삼으며 Evo 7B의 연산량 대비 최적의 학습 규모는 약 2,500억 토큰 부근에 위치합니다([Nguyen et al. 2024](https://doi.org/10.1126/science.ado9336), [Veiner & Supek 2026](https://doi.org/10.1038/s44320-025-00184-4)). FlashAttention이 메모리 간 데이터 전송량(memory traffic)을 줄여 주더라도 정확한 셀프 어텐션의 계산 시간은 여전히 서열 길이 *L*에 대해 `O(L²)`로 증가합니다. 이러한 한계는 16장에서 Mb 규모 DNA를 다루기 위해 셀프 어텐션을 대체하는 대안 모델 계열로 개발된 이차 미만의 시간 복잡도(sub-quadratic complexity)를 갖는 long convolution(긴 커널을 사용하는 합성곱) 기반 모델(Hyena)과 선택적 상태 공간 모델(selective state-space model, SSM)인 Mamba의 등장을 이끌었습니다([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752), [Consens et al. 2025](https://doi.org/10.1038/s42256-025-01007-9)).

![위치에 따라 도는 바늘과 두 칸 떨어진 단어 사이의 50도, 그리고 거리에 따라 커지는 페널티를 나타낸 직선 세 개](../assets/figures/ch11_fig06_position_in_attention.png)

**그림 11-6. 단어 사이의 거리를 어텐션에 알려 주는 두 방법.** (a) RoPE는 단어의 벡터를 위치에 비례하는 각도만큼 돌립니다. 진한 바늘로 그린 첫째와 셋째 단어의 각도 차이를 오른쪽에 따로 그렸습니다. 이 차이는 위치 1과 3에서나 21과 23에서나 같습니다. 그림은 여러 좌표 쌍 가운데 하나이며 쌍마다 도는 속도가 다릅니다. (b) ALiBi는 거리에 비례하는 페널티를 빼며 기울기는 헤드마다 다릅니다. 각도와 기울기는 예시입니다.

![다음 단어 예측과 마스킹 예측에서 연산량이 1,000배까지 늘 때 매개변수와 토큰이 느는 직선](../assets/figures/ch11_fig07_growth_with_compute.png)

**그림 11-7. 데이터보다 모델을 더 빨리 키워야 하는 마스크드 모델.** 연산량이 1,000배까지 늘 때 가장 알맞은 매개변수 수와 학습 토큰 수입니다. 이 범위는 단백질 언어 모델로 한 실험의 범위입니다. 연산량이 10배 늘 때마다 첫 점 옆의 수만큼 곱해집니다. (a) 다음 단어 예측에서는 둘이 비슷한 속도로 늡니다. (b) 마스킹 예측에서는 매개변수가 훨씬 빨리 늡니다. 두 축 모두 로그 눈금입니다. 자료: [Cheng et al. 2024](https://doi.org/10.1101/2024.06.06.597716).

---

## 사전학습, 도메인 특화 및 전이 학습

깊은 트랜스포머를 무작위 가중치에서 학습하려면 수십억 개의 토큰이 필요하므로 정답 주석이 부여된 초록이 수백에서 수천 편에 불과한 특화 의생명과학 데이터셋마다 모델을 처음부터 학습하는 것은 비현실적입니다. 사전학습(pretraining)과 전이 학습(transfer learning)은 폭넓은 언어 표현 학습과 특정 과제에 대한 특화를 분리함으로써 3장과 4장에서 소개한 신경망 표현 원리를 대규모 서열 말뭉치로 확장합니다. 1단계(사전학습)에서는 인코더나 디코더가 레이블이 없는 텍스트에서 마스킹된 토큰 복원(masked token reconstruction)이나 다음 토큰 예측(next-token prediction)을 통해 문법, 개체 동시 출현, 사실 관계를 학습합니다. 예를 들어 일반 BERT-Base는 영어 Wikipedia 25억 단어와 BooksCorpus 8억 단어(총 33억 단어, 평문 16 GB)로 학습했습니다([Gu et al. 2021a](https://doi.org/10.1145/3458754)). 2단계(파인튜닝, fine-tuning)에서는 경량 분류 헤드(classification head)나 토큰 레이블링 헤드(token-labeling head)를 붙여 단일 GPU에서 몇 시간 안에 수백 개의 레이블 예시만으로 사전학습 체크포인트(checkpoint)를 특정 의생명과학 과제에 적응시킵니다. 대표적인 세 의생명과학 인코더는 사전학습 말뭉치와 어휘 설계가 downstream task(사전학습 모델을 활용하는 후속 분석 과제)의 생물학적 정확도를 어떻게 좌우하는지 정량적으로 평가했습니다(**그림11-8**). **BioBERT**는 일반 도메인 BERT-Base의 가중치로 초기화하고(BERT의 일반 영어 WordPiece 어휘 유지) PubMed 초록 45억 단어와 PMC 전문 논문 135억 단어로 추가 사전학습(continual pretraining)을 수행해 9개 NER 벤치마크에서 기존 과제 특화 신경망 대비 F1 +0.62, 3개 관계 추출 벤치마크(GAD 5,330쌍, EU-ADR 355쌍, CHEMPROT 10,031쌍)에서 F1 +2.80, 3개 BioASQ 질의응답(question answering, QA) 벤치마크에서 순위 역수의 평균(mean reciprocal rank, MRR) +12.24 향상을 이루었습니다([Lee et al. 2020](https://doi.org/10.1093/bioinformatics/btz682)). **SciBERT**는 Semantic Scholar 전문 논문 114만 편(의생명과학 82%, 컴퓨터과학 18%, 31.7억 토큰)으로 새 과학 어휘(`SCIVOCAB`, 일반 BERT의 `BASEVOCAB`과 토큰 중복률 42%에 불과)를 구축해 처음부터 사전학습했으며 과학 평가 전반에서 파인튜닝된 BERT-Base보다 F1이 +2.11 높았습니다([Beltagy et al. 2019](https://doi.org/10.18653/v1/d19-1371)). **PubMedBERT**는 의생명과학 언어 이해 및 추론 벤치마크(Biomedical Language Understanding and Reasoning Benchmark, BLURB)에서 추가 학습을 통한 도메인 적응과 처음부터 사전학습하는 방식을 직접 대조하며 PubMed 초록 1,400만 편(31–32억 단어, 21 GB)과 PubMed 기반 WordPiece 어휘로 처음부터 학습했습니다([Gu et al. 2021a](https://doi.org/10.1145/3458754)). 통제된 ablation study(모델의 구성 요소나 학습 조건을 변경하거나 제거해 기여도를 평가하는 실험)는 일반 어휘를 유지할 때 지속적인 병목이 남는다는 점을 입증했습니다(**그림11-8b**). 일반 어휘를 쓴 모델의 BLURB 점수는 단어 조각을 마스킹할 때 79.16, 전체 단어를 마스킹(whole-word masking)할 때 79.96이었고 PubMed 어휘를 쓴 모델의 점수는 각각 79.62와 81.16이었습니다. Wikipedia + Books로 먼저 학습한 뒤 PubMed로 이어서 학습하면 일반 어휘에서 80.34, PubMed 어휘에서 80.03이었으며 PubMed만으로 절반의 연산량을 들여 학습한 모델도 80.23에 도달했습니다([Gu et al. 2021a](https://doi.org/10.1145/3458754)). 긴 임상 기록에 대한 비교 평가에서도 도메인에 적응된 임상 인코더가 약어가 빈번하게 등장하는 전자의무기록(electronic health record, EHR) 텍스트를 일반 도메인 트랜스포머보다 더 정확하게 처리한다는 점이 확인되었습니다([Li et al. 2022](https://doi.org/10.1093/jamia/ocac225)).

![BERT, BioBERT, SciBERT, PubMedBERT의 학습 텍스트 양을 나타낸 정사각형과 79.16에서 81.16에 이르는 일곱 가지 학습 설계의 BLURB 점수](../assets/figures/ch11_fig08_pretraining_text_and_vocabulary.png)

**그림 11-8. PubMed의 텍스트와 어휘를 함께 쓸 때 가장 높은 점수.** (a) 네 인코더의 학습 텍스트이며 넓이는 양에 비례합니다. 회색은 일반 텍스트, 청록색은 의생명과학 텍스트, 연한 청록색은 여러 분야의 과학 텍스트입니다. BioBERT는 BERT에서 출발해 의생명과학 텍스트로 학습을 이어 갑니다. (b) BLURB 점수입니다. 위의 네 모델은 두 어휘와 학습할 때 단어를 가리는 두 방식을 교차한 것입니다. 단어 조각을 가리거나(Pieces hidden) 단어 전체를 가립니다(Whole words hidden). 진한 점이 최종 PubMedBERT입니다. 아래 세 모델은 텍스트의 순서와 연산량을 바꾼 것입니다. 축은 79에서 시작합니다. (b)의 자료: [Gu et al. 2021a](https://doi.org/10.1145/3458754).

의생명과학 문맥 전반에서 양방향 마스크 예측은 도메인에 적합한 토큰에 확률 질량(probability mass)을 집중시키고 나머지 확률 질량을 약 30,000개의 다른 어휘 토큰에 분산시키며 PubMedBERT의 도메인 특화 WordPiece 어휘는 `acetyltransferase`나 `naloxone` 같은 전문 용어를 4–7조각으로 쪼개는 대신 분할되지 않은 단일 토큰으로 유지합니다.

---

## 언어 모델의 의생명과학 응용

의생명과학 언어 모델은 개체 추출(entity extraction), 대규모 문헌 기반 변이 발굴(variant mining), 임상 기록 파싱을 통해 비정형 서술 텍스트를 구조화된 생물학 근거로 바꿉니다. **개체명 인식**(named entity recognition, NER)은 토큰 구간을 유전자(*TP53*, *BRCA1*, *APOE*), 단백질인 p53과 인슐린 수용체(insulin receptor), 질환인 낭성섬유증(cystic fibrosis), 제2형 당뇨병(type 2 diabetes), 자폐스펙트럼장애(autism spectrum disorder, ASD), 화합물인 포도당, ATP, 독소루비신(doxorubicin), 세포 유형인 T세포와 간세포(hepatocyte)로 분류하며 문맥 벡터를 통해 *TP53*, `p53`, `tumor protein p53`처럼 표기가 서로 다른 관련 명칭을 문맥에 따라 해석하고 유전자와 단백질을 구분합니다. **관계 추출**(relationship extraction)은 인식된 개체를 유형별로 분류된 상호작용으로 연결합니다. GAD, EU-ADR, CHEMPROT, BLURB에서 벤치마크된 것처럼 단백질–단백질 결합(protein–protein binding, "p53 binds MDM2"), 전사 조절(transcriptional control, "FOXP3 activates *IL10* transcription"), 약리학적 억제(pharmacological inhibition, "metformin inhibits mitochondrial complex I"), 질환의 인과 관계("mutations in *CFTR* cause cystic fibrosis", 즉 *CFTR*의 mutation이 낭성섬유증을 유발함) 등이 대표적입니다([Lee et al. 2020](https://doi.org/10.1093/bioinformatics/btz682), [Gu et al. 2021a](https://doi.org/10.1145/3458754)). 문헌 기반 발견(literature-based discovery)은 서로 다른 논문에서 추출한 관계를 이어 검증 가능한 가설을 제시합니다. 예컨대 오메가-3 보충 섭취가 염증성 사이토카인(inflammatory cytokine)을 낮춘다는 연구와 염증 증가가 알츠하이머병(Alzheimer disease) 진행과 연관된다는 독립 연구를 연결하는 식입니다(**그림11-9**). 전체 문헌 규모에서 임상 변이 큐레이션(curation)은 1장의 사라 안(Sarah An) 박사 같은 진단 전문가에게 자동화된 문헌 분석이 왜 필요한지 분명히 보여 줍니다. 수작업 PubMed 검색은 과거 HGVS 변이 표기 체계에 따른 좌표, 단백질 수준 명명법, 보충 증례 설명 속에 묻힌 기능 검증 실험 결과(functional assay)를 놓치기 쉽기 때문입니다. **그림11-10**에 나타나 있듯 대규모 언어 모델(large language model, LLM) 기반의 문헌 규모 변이 발굴 자원인 **PubMind**는 PubMed 초록 41,682,357편과 PMC 오픈 액세스 전문 논문 5,425,084편 전체를 훑어 single-nucleotide variant (SNV) 579,844개, 유전자 융합(gene fusion) 85,966개, structural variant (SV) 69,993개, copy-number variant (CNV, 특정 DNA 영역의 카피 수에 차이가 있는 변이) 29,457개를 포함한 약 130만 개의 중복을 제거한 유전변이를 목록화했습니다([Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4)). 추출된 유전체 변이 916,538개 가운데 ClinVar 항목과 겹친 비율은 10.6%(97,214개)에 불과해 변이의 기능적 영향에 관한 근거가 서술 문헌 속에 얼마나 많이 갇혀 있는지 수치로 보여 주었습니다. 선별하고 정리한 *IRF6* 변이 9개에 대한 기능 평가에서 PubMind는 출판된 실험 근거와 9/9 기능 판정의 일치(functional concordance)를 기록한 반면 서열 기반 예측 모델 AlphaMissense는 해당 부분집합의 비병원성(benign) 판정 8건 중 1건만 일치시켜 문헌 발굴과 서열 모델링이 서로 보완적인 근거를 제공함을 보여 주었습니다([Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4)). 이와 나란히 임상 NLP 워크플로(workflow)는 *APOE* ε4/ε4 임상 기록 예시(**표11-2**)처럼 비정형 전자의무기록에서 인구학적 정보, 증상 기간, 가족력, 유전형(genotype), 영상 소견, 진단 같은 구조화 항목을 추출합니다([Li et al. 2022](https://doi.org/10.1093/jamia/ocac225)).

![오메가-3와 사이토카인을 이은 논문과 염증과 알츠하이머병을 이은 논문, 그리고 세 이름을 잇는 사슬과 점선 화살표](../assets/figures/ch11_fig09_two_papers_one_hypothesis.png)

**그림 11-9. 두 논문의 관계를 이어 만든 새 가설.** 모델이 각 논문에서 이름을 표시하고 그 사이의 관계를 추출합니다. 사이토카인과 염증을 같은 개념으로 맞추면 두 논문에 모두 나오는 이 개념이 두 관계를 이어 줍니다. 점선 화살표는 어느 논문도 검증하지 않은 가설입니다. 문장은 줄여서 적었습니다.

![논문에서 추출한 네 유형의 변이 수, 916,538개 가운데 일부만 ClinVar에 있는 변이를 나타낸 정사각형, IRF6 변이 아홉 개를 나타낸 칸](../assets/figures/ch11_fig10_variants_from_papers.png)

**그림 11-10. 대부분 ClinVar에 없는 논문 속 변이.** (a) PubMind가 추출한 네 유형의 고유 변이입니다. 위에서부터 SNV, 유전자 융합, SV, CNV입니다. (b) ClinVar와 비교한 변이와 그중 ClinVar에도 있는 것입니다. (a)와 (b)는 세는 대상이 달라 합계가 다릅니다. 넓이는 개수에 비례합니다. (c) 기능 실험 결과가 있는 *IRF6* 변이입니다. 청록색 칸은 실험과 일치한 변이입니다. AlphaMissense는 비병원성으로 판정한 변이만 평가했으므로 두 줄의 전체 개수가 다릅니다. 자료: [Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4).

> **비정형 임상 기록**: "62세 여성이 18개월에 걸쳐 진행성 기억력 저하로 내원함. 가족력상 어머니가 조기 발병 치매(early-onset dementia)를 앓음. 유전학적 검사(genetic testing): *APOE* ε4/ε4 동형접합(homozygous). MRI상 양측 해마 위축(bilateral hippocampal atrophy) 관찰. 종합 소견: 알츠하이머병(Alzheimer disorder)에 부합함."

**표 11-2. 비정형 알츠하이머병 임상 기록에서 추출한 구조화 임상 항목.**

| 추출 항목 | 구조화 값 |
|---|---|
| 인구학적 정보 | 62세 여성 |
| 증상 | 진행성 기억력 저하(기간 18개월) |
| 가족력 | 어머니의 조기 발병 치매 |
| 유전형 | *APOE* ε4/ε4 동형접합(homozygous) |
| 영상 소견 | 양측 해마 위축 |
| 진단 | 알츠하이머병(Alzheimer disorder) |

---

## 한계, 환각 및 해석 가능성 주의사항

의생명과학 연구와 임상 유전체학에 언어 모델을 도입할 때는 네 가지 체계적 실패 양상을 반드시 고려해야 합니다. 첫째, 학습 말뭉치는 과학 출판 편향(publication bias: 통계적으로 유의한 연관성을 보고한 결과가 연관성이 확인되지 않은 null result보다 훨씬 자주 실리는 현상), 시간에 따른 용어 및 의미 변화(옛 임상 분류가 현행 진단 기준으로 바뀌는 현상), 그리고 유전자, 생물종, 영상 기법, 효소에 걸쳐 네 갈래로 충돌하는 `CAT` 같은 심각한 기호의 의미적 모호성을 그대로 물려받습니다. 둘째, 생성형 언어 모델은 존재하지 않는 *BRCA3* 감수성 유전자(susceptibility gene)를 지어내거나 인과 방향을 뒤집는 것처럼 그럴듯하지만 사실이 아닌 진술, 즉 환각(hallucination)을 만들어 냅니다. 임상 안전성 평가 기준인 **CREOLA**에 따라 임상의가 GPT-4 임상 기록 12,999문장의 오류를 직접 분류하고 평가한 결과(**그림11-11**) 환각률은 1.47%(191문장)였고 누락률(omission rate)은 3.45%(진료 녹취록 49,590문장 중 1,712문장 누락, 이 가운데 중대 누락 286문장으로 16.7%)였습니다. 임상의는 환각이 있는 문장 가운데 84문장, 곧 44%를 중대 오류로 판정했습니다. 환각은 유형별로 날조 82/191(43%), 부정 오류 56/191(29%), 문맥 오류 33/191(17%), 인과 오류 20/191(10%)이었습니다([Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7)). 구조화된 프롬프트 설계(prompt engineering)는 오류를 크게 줄여 한 반복 개선 실험(실험 3에서 8)에서는 중대한 환각 오류를 4건에서 1건으로, 중대 누락을 24건에서 10건으로 낮추었고 JSON 구조화 출력을 다듬은 다른 실험(실험 6에서 11)에서는 중대 누락을 61건에서 0건으로 줄였습니다. 반면 검증 없이 프롬프트를 바꾸면 오히려 역효과가 날 수 있어, 녹취록에서 원자적 사실을 먼저 추출하는 단계를 넣은 실험(실험 5 대 실험 3)에서는 중대 환각이 4건에서 25건으로, 중대 누락이 24건에서 47건으로 늘었습니다. 따라서 1차 임상 원자료와 대조 검증하지 않은 생성 텍스트에는 여전히 0이 아닌 오류율이 남습니다([Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7)).

따라서 임상 요약을 평가할 때는 단일 오류율 하나만 보지 않고 **부정확**(inaccuracy), **환각**(hallucination), **누락**(omission)을 구분해야 합니다. 환각과 달리 요약에서는 긴 진료나 입원 기록을 압축하는 과정에서 중요도가 낮은 세부를 덜어내야 하므로 일정 수준의 누락이 필연적입니다. 임상적 핵심은 누락률을 0으로 만드는 일이 아니라 어떤 누락이 진단이나 치료 방침을 바꿀 수 있는지 가려내는 일입니다. CREOLA에서는 의료기기 안전성 평가의 위험 매트릭스(위해 발생 가능성과 위해 심각도의 결합)를 차용하고 오류가 생기는 기록 항목까지 함께 추적했습니다. 그 결과 중대 누락은 현재 증상(55%)과 과거력, 가족력, 사회력(PMFS, 35%)에 집중된 반면 중대 환각은 치료 계획(21%)과 평가(10.5%) 항목에서 가장 잦았습니다([Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7)). 이어진 장기 입원 퇴원요약지 60건의 임상의 중심 평가에서도 오류를 사실 부정확(47건)과 임상적으로 유의한 누락(91건)으로 분리하고 해악 잠재력(harm potential)과 해악 가능성(harm likelihood)을 따로 매겼습니다. LLM 요약은 인간 작성 요약보다 요약당 누락 건수가 적었으나(0.26 대 0.50, p = 0.004) 부정확 건수는 유의한 차이가 없었고(0.16 대 0.23, p = 0.45), 퇴원 후 합병증을 추적하는 일차진료의(PCP)가 입원 전담의(hospitalist)보다 누락을 더 많이 지적하고 위해 가능성 점수도 더 높게 매겼습니다([Osborne et al. 2026](https://doi.org/10.1038/s41746-026-03320-y)). 허용 가능한 누락의 경계는 후속 임상 위해의 크기와 그 요약을 받아 진료하는 임상의의 역할에 따라 정해집니다.

셋째, 어텐션 가중치는 모델 출력에 대한 인과적 설명을 보장하지 않습니다. 적대적 프로빙(adversarial probing) 실험에서는 정확도 손실이 거의 없는 상태로도 예측에 결정적인 입력 토큰에 할당된 어텐션 가중치의 총합을 96.2%에서 10⁻³% 미만으로 줄이도록 트랜스포머 분류기를 학습시킬 수 있음이 입증되어(**그림11-12**) 어텐션 히트맵(attention heatmap)은 가설 생성용 진단 도구일 뿐 perturbation(입력의 일부를 변경하거나 제거해 모델 출력의 변화를 확인하는 조작) 실험이나 원문 검증을 병행해야 함이 확인되었습니다([Pruthi et al. 2020](https://doi.org/10.18653/v1/2020.acl-main.432)). 넷째, 대규모 파운데이션 모델(foundation model)의 사전학습은 막대한 GPU 연산과 신중한 에너지 예산 관리를 요구하므로 최첨단 모델의 사전학습은 자원이 풍부한 기관에 집중되고 대다수 의생명과학 연구실은 공개된 체크포인트와 특정 과제에 맞춘 파인튜닝에 의존하게 됩니다.

![문장 12,999개 가운데 191개를 표시한 판, 그 네 유형의 막대, 프롬프트를 바꾸기 전과 후의 중대 오류](../assets/figures/ch11_fig11_errors_in_clinical_notes.png)

**그림 11-11. 드물지만 절반 가까이가 중대한 생성 기록의 거짓 내용.** (a) GPT-4가 쓴 임상 기록의 문장 하나가 칸 하나입니다. 색을 칠한 191문장에 거짓 내용이 있습니다. 그중 진한 84문장은 진단이나 치료에 영향을 줄 수 있습니다. 칸의 위치에는 의미가 없습니다. (b) 191문장을 오류 유형별로 나눈 것입니다. 왼쪽부터 날조, 부정 오류, 문맥 오류, 인과 오류입니다. (c) 두 실험 계열에서 프롬프트를 바꾸기 전(산호색)과 후(청록색)의 중대 오류 수입니다. 위에서부터 첫 계열의 거짓 내용과 누락, 둘째 계열의 누락입니다. 자료: [Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7).

![결정적인 단어를 숨기도록 학습하기 전과 후에 영화평의 단어들에 준 어텐션 막대와 똑같은 출력](../assets/figures/ch11_fig12_attention_can_be_hidden.png)

**그림 11-12. 답을 정한 단어를 숨길 수 있는 모델.** 분류기가 영화평의 단어에 준 어텐션입니다. 답을 정하는 단어는 산호색입니다. 위의 모델은 어텐션의 대부분을 이 단어들에 둡니다. 아래 모델은 이 단어들에 어텐션을 두지 않도록 학습했지만 답은 같습니다. 두 백분율은 연구에서 나온 가장 큰 값과 가장 작은 값입니다. 영화평과 단어별 가중치는 예시입니다.

---

## 실제 적용 기준과 유전체 서열과의 대응 관계

신뢰할 수 있는 의생명과학 NLP 워크플로는 도메인에 맞는 사전학습 인코더, 선별하고 정리한 평가 데이터, 인간 전문가의 검증을 결합합니다. 의생명과학 초록에는 PubMedBERT, 다학제 과학 논문에는 SciBERT, 병원 기록에는 특화 임상 인코더처럼 도메인 텍스트로 처음부터 학습된 백본(backbone) 모델을 선택하면 일반 도메인 BERT보다 토큰화 과정에서의 과도한 분할이 일관되게 줄고 downstream task의 F1 점수가 올라갑니다([Beltagy et al. 2019](https://doi.org/10.18653/v1/d19-1371), [Gu et al. 2021a](https://doi.org/10.1145/3458754), [Li et al. 2022](https://doi.org/10.1093/jamia/ocac225)). 파인튜닝 단계에서는 단순 표본 수보다 레이블의 정확성이 훨씬 중요합니다. 여러 학술지와 출판 시기를 포괄하고 개체 범주가 균형 잡힌 500개의 예시에 두 명의 주석자가 주석을 부여하면(dual annotation) 오류가 포함된 자동 생성 레이블 5,000개보다 더 명확한 결정 경계(decision boundary)를 학습할 수 있습니다. 평가는 학습용 데이터 분할(training split)과 독립된 학술지나 의료 기관에서 추출한 테스트 문서를 사용해 정밀도(precision), 재현율(recall), F1 점수를 보고하고 임상 요약에서는 부정 오류(negation error)와 누락 오류의 세부 내역까지 함께 제시해야 합니다. 대표적인 개체 및 관계 추출 성능 지표가 높더라도 많이 연구된 유전자로 치우친 말뭉치 수준의 출판 편향이 숨어 있을 수 있으므로 PubMind처럼 문헌에는 보고되었으나 데이터베이스에 등록되지 않은 변이를 발굴하는 임상 큐레이션 워크플로에서는 CREOLA 유형의 환각과 누락이 환자 진료에 도달하지 않도록 보고 전 원문 논문 확인을 의무화해야 합니다. 이러한 서열 모델링 구성 요소는 아키텍처의 모든 층에서 genomic DNA로 그대로 이어집니다(**표11-3**). 인간의 글과 염색체 모두 주변 문맥에 따라 의미가 결정되는 순서 있는 이산 기호열로 이루어져 있기 때문입니다. 영어 산문에서는 약 30,000–50,000개의 서브워드 토큰이 통사 구조를 따르므로 `bank`가 `river bank`(강둑)와 `savings bank`(저축은행) 사이에서 뜻을 달리하고 문장 안의 멀리 떨어진 절들이 서로 연결됩니다. genomic DNA에서는 네 글자 알파벳(`A`, `C`, `G`, `T`)이 전사인자(transcription factor, TF) 결합 motif(binding motif), 스플라이스 접합부(splice junction), 엑손(exon), 인핸서(enhancer)를 구성하며 `ATG`는 단백질 코딩 서열의 5′ 문맥에서는 번역을 개시하지만 유전자 간 반복 서열(intergenic repeat) 안에서는 번역 개시 신호로 기능하지 않고 인핸서는 최대 1 Mb 떨어진 프로모터(promoter)를 조절합니다.

**표 11-3. 자연어 처리와 유전체 서열 모델링의 대응 관계.**

| 모델링 구성 요소 | 자연어 처리 | 유전체 서열 모델링 |
|---|---|---|
| 기본 알파벳 | 문자 및 약 30,000–50,000개 서브워드 | 4종 뉴클레오타이드(`A`, `C`, `G`, `T`) |
| 토큰화 단위 | 단어, WordPiece, BPE | 단일 염기, 중첩/비중첩 k-mer, BPE |
| 입력 표현 | 서브워드 임베딩 | 뉴클레오타이드, k-mer 또는 DNA BPE 임베딩 |
| 위치 정보 표현 방식 | 사인파, RoPE, ALiBi | 절대, 상대, RoPE, ALiBi, RC-equivariant encoding(역상보 변환에 대해 등변성을 갖는 인코딩) |
| 서열 상호작용 | 멀티헤드 셀프 어텐션, 인과/양방향 마스크 | 셀프 어텐션, dilated convolution, 고속 푸리에 변환(FFT) 기반 long convolution, 선택적 SSM |
| 사전학습 데이터 | Wikipedia, Books, PubMed, PMC 전문 | 단일 reference genome, 집단 수준 whole-genome sequencing(WGS), 여러 생물종의 서열 데이터, whole-genome alignment(WGA) |
| downstream task 적응 | NER, 관계 추출, 질의응답(QA), 임상 요약 | 인핸서/프로모터 예측, 스플라이싱, 변이 점수 산출(variant scoring), 서열 설계 |

그럼에도 네 가지 구조적 특성이 염색체를 인간의 산문과 갈라놓으며 12장부터 17장까지 다룰 핵심 설계 과제를 규정합니다. DNA는 기능 단위 사이에 공백 경계가 없고 정방향 가닥과 역상보 가닥(reverse-complement strand) 양쪽에 생물학적 활성을 부호화하며 진핵생물 genome에는 상당한 비율의 반복 서열(인간 genome에서는 약 50%)과 희소하게 분포하는 evolutionary constraint가 존재하며 조절 거리가 수백 kb에서 Mb에 이릅니다. 의생명과학 텍스트에서 확립한 도메인 맞춤 토큰화, scaled dot-product attention, 목적 함수별 연산 스케일링, 환각과 설명에 대한 실증적 검증이라는 모든 원칙은 자기지도 사전학습(self-supervised pretraining)이 문헌 말뭉치에서 전장 genome으로 옮겨 갈 때 한층 선명한 정량적 형태로 다시 나타납니다.
