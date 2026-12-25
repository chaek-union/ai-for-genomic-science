# 11장. 언어 모델의 기초

2025년 2월 기준 PubMed에는 의생명과학 초록 41,682,357편이 색인되어 있고 PubMed Central(PMC)에는 오픈 액세스(Open Access) 전문 논문 5,425,084편이 수록되어 있으며 어떤 전문가도 따라 읽을 수 없는 속도로 매일 늘어나고 있습니다([Wang et al. 2026, Nature Communications](https://doi.org/10.1038/s41467-026-68352-2)). 이와 나란히 UniProt에는 2억 개가 넘는 단백질 서열의 기능 설명이 저장되어 있으며 단백질 언어 모델(protein language model)의 훈련 말뭉치(corpus)는 2억 5,000만 개 서열을 넘어서고 환자 증상, 영상 소견, 치료 경과를 담은 비정형 임상 기록도 수백만 건에 이릅니다([Simon, Swanson & Zou 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02354-y)). 질환 관련 유전변이(variant)를 세포 기전과 연결하려면 변이 등록 데이터베이스, 임상 증례 보고, 유의어가 풍부한 자연어로 작성된 기전 논문에 흩어진 근거를 통합해야 합니다. 그러나 단일 유전자나 allele(대립유전자) 하나만 해도 문헌마다 표기가 제각각이어서 단순 키워드 일치 검색은 모든 단계에서 한계에 부딪힙니다. 예를 들어 *APOE* ε4, `rs429358`, `Cys130Arg`은 모두 같은 변이를 가리키고 *BRCA1*, breast cancer 1, RING finger protein 53은 모두 같은 유전자좌(locus)를 가리킵니다. 단순 문자열 검색은 "upregulated"(상향 조절됨)와 "increased expression"(발현 증가), "T cell activation"(T세포 활성화)과 "lymphocyte stimulation"(림프구 자극) 같은 바꿔 쓰기 관계도 놓치기 때문에 수작업으로 정리한 데이터베이스는 출판된 문헌에 비해 불완전할 수밖에 없습니다. 언어 모델(language model)은 대규모 텍스트 말뭉치에서 통계적 구조를 직접 학습해 동의어 관계, 개체 경계, 관계 문맥을 수치 벡터로 부호화함으로써 이 병목을 해소합니다. 현대 인코더(encoder)는 초록과 임상 기록 전체를 병렬로 읽어 학술지마다 표면적 표현이 달라도 유전자, 변이, 약물, 표현형(phenotype) 언급을 서로 연결합니다. 임베딩(embedding), 서브워드 토크나이저(subword tokenizer), 셀프 어텐션(self-attention), 도메인 사전학습(domain pretraining)이 의생명과학 텍스트에서 작동하는 원리를 이해하면 12장부터 14장까지 DNA 서열로 바로 확장되는 서열 모델링의 토대를 갖추게 됩니다.

---

## 의생명과학 텍스트의 수치적 표현

### 정수 인코딩의 한계와 서브워드 토큰화

디지털 컴퓨터는 문자열을 의미적 기하 구조가 전혀 없는 임의의 코드 포인트(code point)로 저장합니다. 문자 `g`의 인코딩은 `e`와 수학적 관련이 없고 단어 `gene`은 `genetic`이나 `genomic`과 수치적으로 가깝지 않습니다. 어휘의 각 단어에 `gene = 1`, `protein = 2`, `umbrella = 5000`처럼 이산 정수 식별자를 붙이거나 희소 원-핫 벡터(one-hot vector)로 펼치면 서로 다른 모든 단어 쌍이 같은 거리에 놓여 `gene`과 `protein` 사이의 생물학적 근접성이 사라집니다. 고정된 단어 단위 어휘는 `CRISPR`나 `rs429358`처럼 새로 만들어진 기호, 약물명, mutation(돌연변이) 식별자가 미리 정한 조회 표 밖에 나타날 때마다 어휘 외(out-of-vocabulary) 오류를 일으켜 끊임없이 확장되는 의생명과학 명명법을 감당하지 못합니다. 현대 언어 모델은 서브워드 토큰화(subword tokenization) 알고리즘으로 이 문제를 극복합니다. 대표적으로 **바이트 쌍 인코딩(byte-pair encoding, BPE)**과 **WordPiece**는 자주 함께 나타나는 문자 서열을 반복 병합해 간결한 서브워드(subword) 어휘를 구축함으로써 빈출 단어는 온전히 유지하고 희귀 문자열은 반복 등장하는 서브워드 단위로 분할합니다. 최초의 트랜스포머(transformer) 기계 번역(machine translation) 실험에서는 영어–독일어에 37,000개 BPE 병합 토큰(token), 영어–프랑스어에 32,000개 WordPiece 토큰으로 공유 서브워드 어휘를 구성해 어휘의 간결성과 서열 길이 사이의 균형을 맞추었습니다(Vaswani et al. 2017, NeurIPS). 의생명과학 분야에서는 이 서브워드 어휘를 목표 도메인에 맞추는 일이 특히 중요합니다. 일반 영어 토크나이저는 전문 용어를 의미 없는 조각으로 산산이 쪼개 버리기 때문입니다. **그림11-1a**에 요약되어 있듯 일반 BERT의 WordPiece 어휘는 `naloxone`을 4조각으로, `acetyltransferase`를 7조각으로 쪼개어 토큰화된 서열 길이를 부풀리고 관련 없는 형태소(morpheme)에 걸쳐 문맥 신호를 희석합니다([Gu et al. 2021, ACM Transactions on Computing for Healthcare](https://doi.org/10.1145/3458754)). 반면 PubMed 텍스트에서 직접 구축한 도메인 특화 WordPiece 어휘는 `naloxone`과 `acetyltransferase`를 모두 단일 온전 토큰으로 유지하며 의생명과학 벤치마크 전반에서 평균 서열 길이를 압축합니다(**그림11-2a**). 그 결과 입력 길이가 BC5-chem에서는 35.9개에서 28.0개 조각으로, ChemProt에서는 75.4개에서 55.5개로, DDI에서는 106.0개에서 75.9개로, BioASQ 지문에서는 702.4개에서 541.4개로 줄어듭니다(Gu et al. 2021). 고정 단위와 데이터 기반 서브워드 압축 사이의 이 절충 관계는 13장에서 DNA를 단일 염기, k-mer, BPE 토큰으로 나눌 때 그대로 다시 등장합니다.

### 단어 임베딩과 분포 가설

연속적인 단어 임베딩(word embedding)은 비슷한 주변 문맥에 등장하는 단어들이 관련된 의미 특성을 공유한다는 언어학 원리인 **분포 가설(distributional hypothesis)**을 구현해 이산 인코딩의 기하학적 한계를 해결합니다. 의생명과학 문헌에서 "We measured *insulin* levels in blood samples"(혈액 시료에서 *insulin* 농도를 측정했다), "We measured *glucose* levels in blood samples"(혈액 시료에서 *glucose* 농도를 측정했다), "We measured *glucagon* levels in blood samples"(혈액 시료에서 *glucagon* 농도를 측정했다) 같은 문장들은 세 대사 분자를 사실상 똑같은 문법적 위치에 배치합니다. 이런 문장 수백만 개로 신경망 모델을 학습시키면 각 단어가 정적 임베딩(static embedding) 모델에서 보통 100에서 300개 실수로 이루어진 밀집 벡터(dense vector)에 사상되어 문맥 분포를 공유하는 토큰들이 벡터 공간(vector space)의 가까운 좌표로 모입니다. 따라서 `insulin`과 `glucose`의 벡터는 작은 각거리(angular distance)를 두고 가까이 자리하는 반면 무관한 명사인 `umbrella`는 공간의 먼 영역에 놓입니다(**표11-1**).

**표 11-1. 정적 단어 임베딩의 일부 좌표 예시.**

| 단어 | 300차원 임베딩 벡터 예시(일부 좌표) | 의미적 이웃 영역 |
|---|---|---|
| `insulin` | `[0.2, −0.5, 0.8, 0.1, …, 0.3]` | 대사 신호전달(`glucose`와 인접) |
| `glucose` | `[0.3, −0.4, 0.7, 0.2, …, 0.4]` | 대사 신호전달(`insulin`과 인접) |
| `umbrella` | `[−0.8, 0.9, −0.2, 0.6, …, −0.5]` | 일상 사물(벡터 공간에서 원거리) |

밀집 임베딩 공간은 반복 등장하는 도메인 유추에 걸쳐 선형 관계 변위도 부호화합니다. 일반 언어의 고전적 관계인 `king − man + woman ≈ queen`을 넘어 의생명과학 말뭉치에서도 `BRCA1 − breast + ovary ≈ BRCA2`나 `insulin − pancreas + liver ≈ glucose` 같은 도메인 규칙성이 형성됩니다. 유전성 난소암이나 간 포도당 대사를 다루는 논문들이 유방암이나 췌장 연구와 유사한 통사적 문맥을 공유하기 때문입니다. 이처럼 정적 임베딩은 수작업 온톨로지(ontology) 설계 없이도 말뭉치 전반의 동시 출현(co-occurrence) 패턴을 재사용 가능한 수치 특성(feature)으로 압축합니다. 그러나 어휘의 각 문자열에 단 하나의 고정 좌표만 배정하기 때문에 한 용어가 학문 분야에 따라 여러 뜻을 지닐 때 곧바로 한계에 부딪힙니다.

<iframe src="../assets/animations/word-vectors.html" title="문장을 읽어 나가며 단어가 벡터 공간에서 자리를 찾아가는 애니메이션" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![벡터 공간에서 서로 가까이 모인 인슐린, 포도당, 글루카곤과 멀리 떨어진 우산](../assets/animations/word-vectors.png)

</iframe>

아홉 개의 단어가 아홉 개의 문장에서 각자의 벡터를 학습합니다. 문장을 하나 읽을 때마다 한 단어가 주변 단어 쪽으로 이동하며 같은 문장 틀에 들어맞는 단어들은 결국 가까이 모입니다. 화면의 위치는 이 문장들로 작은 2차원 임베딩을 실제로 학습해 얻은 결과이며 실제 임베딩은 수백 차원과 수백만 문장을 사용합니다. 노란색은 현재 읽고 있는 부분을 표시합니다.

> **[선택 심화: 수학]**
>
> *단어 벡터 사이의 cosine similarity*
>
> 두 임베딩 벡터 *a*와 *b* 사이의 기하학적 근접성은 흔히 벡터 크기에 무관하게 정규화된 내적(normalized inner product)을 계산하는 cosine similarity(코사인 유사도)로 측정합니다.
>
> `cosine_similarity(a, b) = (a ⋅ b) / (‖a‖ × ‖b‖)`
>
> 여기서 `a ⋅ b`는 각 좌표끼리 곱해 더한 내적(dot product)이고 `‖a‖ = √(∑ a_i²)`는 벡터 *a*의 유클리드 노름(Euclidean norm)이며 점수는 `−1`(정반대 방향)부터 `+1`(동일 방향)까지 범위를 갖습니다. 예시 3차원 벡터 `insulin = [0.8, 0.3, 0.1]`과 `glucose = [0.7, 0.4, 0.2]`에서 내적은 `0.8 × 0.7 + 0.3 × 0.4 + 0.1 × 0.2 = 0.70`이고 각 노름은 `√(0.64 + 0.09 + 0.01) = 0.860`과 `√(0.49 + 0.16 + 0.04) = 0.831`이며 이에 따른 cosine similarity는 `0.70 / (0.860 × 0.831) = 0.980`으로 임베딩 공간에서 두 벡터가 매우 가까움을 보여 줍니다.

<iframe src="../assets/interactive/ch11-embedding-space.html" title="대화형 3차원 생물학 용어 임베딩 공간과 cosine similarity 계산기" loading="lazy" style="display:block;width:100%;height:752px;margin:1.5em 0 1em;border:0">

![유전자 조절, 세포 주기, 면역 군집으로 나뉜 생물학 용어 20개의 개념적 3차원 임베딩 공간과 실시간 cosine similarity 계산기](../assets/interactive/ch11-embedding-space.png)

</iframe>

생물학 용어 임베딩을 3차원으로 투영하면 동시 출현 문맥에 따라 유전자 조절, 세포 주기, 면역 용어가 뚜렷한 군집을 이루며 `promoter`와 `enhancer` 같은 군집 내 쌍은 높은 cosine similarity와 작은 벡터 각도를 보이는 반면 `promoter`와 `antibody` 같은 군집 간 쌍은 낮은 유사도를 보입니다.

---

## 문맥화 표현과 셀프 어텐션

정적 임베딩 표는 다의어(polysemy)의 서로 다른 뜻을 벡터 하나로 합쳐 버리므로 생물학 텍스트에서 심각한 모호성을 일으킵니다. 명사 "expression"은 "We measured gene *expression* using RNA-seq"(RNA-seq으로 유전자 *expression*을 측정했다)에서는 전사(transcription) 활성을 뜻하지만 "Her facial *expression* suggested confusion"(그녀의 얼굴 *expression*이 혼란을 드러냈다)에서는 정서적 표정을 뜻합니다. 마찬가지로 기호 `CAT`은 인간 카탈레이스 유전자(*CAT*), 집고양이(*Felis catus*), 컴퓨터 단층촬영(computed axial tomography), 클로람페니콜 아세틸전달효소(chloramphenicol acetyltransferase)를 모두 가리킬 수 있습니다. **문맥화 임베딩(contextualized embedding)**은 문장 안의 모든 주변 단어에 조건화된 문맥 의존적 토큰 벡터를 생성해 다의성을 해결합니다. **어텐션 메커니즘(attention mechanism)**은 각 토큰을 입력 서열의 다른 모든 토큰과 비교하고 소프트맥스(softmax)로 정규화한 쿼리–키(Query–Key) 호환성 가중치로 각 토큰의 값(Value) 벡터를 가중 평균하는 미분 가능 라우팅(routing) 연산으로 이러한 문맥 통합을 수행합니다. "The *TP53* gene encodes a protein that regulates cell cycle progression"(*TP53* 유전자는 세포 주기 진행을 조절하는 단백질을 부호화한다)이라는 문장을 생각해 봅시다. `protein`의 문맥 벡터를 구성할 때 어텐션은 `TP53`(특정 유전자 산물을 식별하는 데 예컨대 0.45), `regulates`(분자 활성을 부호화하는 데 0.30), `cell cycle`(생물학적 경로를 고정하는 데 0.15)에 높은 가중치(weight)를 배정하는 반면 `The`, `a`, `that` 같은 문법어에는 합쳐서 0.02 안팎의 미미한 가중치만 부여합니다. 이 가중치는 현재 지문에 등장한 토큰들에 따라 달라지므로 표면상 같은 단어 `expression`이라도 유전체학 논문에서는 전사와 RNA-seq 이웃 쪽으로, 임상 기록에서는 정서와 심리 이웃 쪽으로 이동합니다. 모든 토큰 쌍의 호환성을 병렬로 계산하면 단일 층 안에서도 모든 위치가 가까운 수식어와 먼 절의 문맥을 함께 모을 수 있습니다. 각 층이 문장 전체로부터 토큰 벡터를 한꺼번에 갱신하므로 문맥 모델은 수작업 의미 사전 없이도 생물학적 의미와 비생물학적 의미를 안정적으로 분리합니다.

<iframe src="../assets/animations/context-vectors.html" title="서로 다른 두 문장에서 어텐션이 단어 expression의 벡터를 이동시키는 애니메이션" loading="lazy" style="display:block;width:100%;height:493px;margin:1.5em 0 1em;border:0">

![두 문장 각각에 따라 벡터 공간의 서로 다른 두 위치에 놓인 단어 expression](../assets/animations/context-vectors.png)

</iframe>

어텐션은 각 문장에서 단어 "expression"에 서로 다른 벡터를 부여합니다. 막대와 선의 굵기는 가중치를 나타내며 해당 단어는 문장 속 벡터들의 가중 평균 위치로 이동합니다. 시작 위치는 단순화한 2차원 예시이며 가중치는 이어서 정식화하는 스케일드 내적(scaled dot-product)과 소프트맥스 방정식으로 계산합니다. 실제 모델은 먼저 각 벡터를 학습된 쿼리(Query), 키(Key), 값(Value)으로 변환합니다.

> **[선택 심화: 수학]**
>
> *스케일드 내적 셀프 어텐션(scaled dot-product self-attention)*
>
> 각 토큰 임베딩은 학습된 가중치 행렬을 통해 차원이 `d_k`와 `d_v`인 쿼리(*Q*), 키(*K*), 값(*V*) 벡터로 투영됩니다. 모든 서열 위치 사이의 쌍별 호환성은 동시에 계산됩니다.
>
> `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`
>
> `protein` 같은 쿼리 토큰 *i*와 `TP53` 같은 키 토큰 *j*에 대해 내적 `Q_i ⋅ K_j`를 `√d_k`(예: `√64 = 8`)로 나누면 분산이 안정되어 소프트맥스 확률이 포화하면서 기울기 소실(vanishing gradient)에 빠지는 현상을 막습니다. 모든 키 위치 *j*에 소프트맥스를 적용하면 합이 1인 음이 아닌 가중치가 얻어지며 여기에 `V`를 곱하면 `0.45 × V_TP53`, `0.30 × V_regulates`와 나머지 가중 토큰 값들을 문장 전체에 걸쳐 병렬로 결합한 갱신 표현이 산출됩니다.

---

## 트랜스포머 아키텍처와 현대 언어 모델 설계

### 핵심 구성 요소, 멀티헤드 어텐션 및 층 계열

기계 번역을 위해 제안된 트랜스포머는 순차적 순환 처리를 입력 서열 전체에 걸친 병렬 셀프 어텐션으로 대체했습니다(Vaswani et al. 2017). 각 트랜스포머 블록 묶음은 서브워드 입력 임베딩, 토큰 순서를 공급하는 위치 인코딩(positional encoding), 멀티헤드 셀프 어텐션(multi-head self-attention) 층, 위치별 피드포워드 신경망(position-wise feedforward network), 활성화를 안정화하는 층 정규화(layer normalization), 깊은 층에서도 기울기 흐름을 보존하는 잔차 연결(residual skip connection)이라는 여섯 가지 핵심 요소로 이루어집니다. 여러 어텐션 헤드를 병렬로 돌리면 서로 다른 투영 부분공간이 같은 문장 안의 별개 언어 관계에 동시에 특화됩니다. "*TP53* mutations increase cancer risk"(*TP53* mutation은 암 위험을 높인다)라는 문장에서 첫째 헤드는 생물학적 개체(*TP53*과 암)를 연결하고 둘째 헤드는 인과 술어(mutation과 증가)를 추적하며 셋째 헤드는 수식구와 중심 명사를 묶고 넷째 헤드는 더 넓은 임상 문맥에 주목한 뒤 모든 헤드의 출력을 이어 붙여 공유 출력 투영으로 통합합니다. 트랜스포머 층을 12층, 24층, 많게는 96층까지 쌓으면 초기 층은 어휘 정체성과 국소 구문을 부호화하고 중간 층은 통사적 의존성과 의미 논항을 조직하며 깊은 층은 절을 가로지르는 추상적 도메인 관계를 통합하는 계층적 표현이 형성됩니다. 이 점진적 계층 구조는 4장, 8장, 9장에서 DNA 서열에 적용한 합성곱 신경망(convolutional neural network, CNN)과 평행을 이루면서도 고정된 국소 수용장(receptive field)을 전역 쌍별 라우팅으로 바꾼 것입니다. 자연어 처리(NLP)와 생물학 전반에서 트랜스포머는 어텐션 마스크와 훈련 목적 함수에 따라 세 가지 구조 계열로 나뉩니다(**그림11-1a**). BERT, BioBERT, SciBERT, PubMedBERT로 대표되는 **인코더 전용 트랜스포머(encoder-only transformer)**는 마스크드 언어 모델링(masked language modeling, MLM)으로 학습된 비차단 완전 양방향 어텐션 행렬을 적용해 모든 토큰이 좌우 문맥을 모두 활용하므로 개체명 인식(named entity recognition, NER), 관계 추출(relationship extraction), 초록에서 변이–질환 구간 추출에 적합합니다. GPT 계열과 Evo 같은 자기회귀(autoregressive) 유전체 모델로 대표되는 **디코더 전용 트랜스포머(decoder-only transformer)**는 왼쪽에서 오른쪽으로 다음 토큰을 예측하는 하삼각 인과 마스크(causal mask)를 적용해 자유 텍스트 생성, 환자용 보고서 요약, 서열 설계에 적합합니다. 최초의 번역 트랜스포머(Vaswani et al. 2017)와 T5를 비롯한 인코더–디코더 모델(encoder–decoder model)은 양방향 인코더와 인과 디코더를 교차 어텐션(cross-attention)으로 결합해 서열 번역이나 정형화되지 않은 임상 기록의 표준 온톨로지 변환에 쓰입니다.

### 현대 트랜스포머 개선과 연산 최적 스케일링

2021년부터 2026년 사이에 네 가지 공학적 및 이론적 진전이 자연어와 생물 서열 모델링 전반의 트랜스포머 아키텍처를 재편했습니다(**그림11-1b**). 첫째, 고정 사인파 위치 인코딩과 학습된 절대 위치 임베딩(Vaswani et al. 2017)은 긴 생물 문맥에 알맞은 상대 위치 인코딩(relative positional encoding) 방식으로 대체되었습니다. **회전 위치 임베딩(Rotary Position Embeddings, RoPE)**은 쿼리와 키 벡터를 위상 공간에서 회전시켜 상대 거리를 직접 주입하는 방식으로 Nucleotide Transformer v2([Dalla-Torre et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-024-02523-z)), GPN-MSA([Benegas et al. 2025, Nature Biotechnology](https://doi.org/10.1038/s41587-024-02511-w)), ModernGENA(Aspidova et al. 2026), Evo(Nguyen et al. 2024), NTv3(Boshar et al. 2025)에 채택되었습니다. 한편 **선형 편향 어텐션(Attention with Linear Biases, ALiBi)**은 어텐션 점수에서 헤드별 거리에 비례하는 선형 벌점을 빼 학습 창 너머의 길이 외삽(length extrapolation)을 지원하며 DNABERT-2에 적용되었습니다([Zhou et al. 2024, ICLR](https://arxiv.org/abs/2306.15006)). 둘째, **FlashAttention**은 정확한 스케일드 내적 어텐션을 빠른 GPU 온칩 SRAM 안의 하드웨어 인식 타일 블록 연산으로 재구성해 주 메모리에 `L × L` 어텐션 행렬을 실체화하지 않고도 현대 의생명 및 DNA 트랜스포머 학습을 가속했습니다(Zhou et al. 2024; Aspidova et al. 2026). 셋째, Pre-LayerNorm 잔차 배치와 게이트 피드포워드 활성화 함수(SwiGLU, GeGLU)의 조합은 깊은 모델 학습을 안정화하고 매개변수(parameter) 효율을 높였습니다(Zhou et al. 2024; Dalla-Torre et al. 2025). 넷째, 실증적인 연산 최적 스케일링 법칙(compute-optimal scaling law)은 고정된 연산 예산 *C*에서 모델 매개변수 *N*과 훈련 토큰 수 *D*를 함께 어떻게 늘려야 하는지 규명했습니다. 매개변수 350만 개에서 107억 개에 이르는 생물 언어 모델 약 260개(10¹⁸에서 10²¹ FLOPs)에 대한 IsoFLOPs 스케일링 실험은 목적 함수에 따른 뚜렷한 분기를 보여 주었습니다(**그림11-1b**). 연산량이 10배 늘 때마다 인과적 언어 모델링(causal language modeling, CLM) 모델은 매개변수를 `N ~ C^0.578`(약 4배)로, 토큰을 `D ~ C^0.422`(약 3배)로 확장하는 반면 마스크드 언어 모델은 매개변수를 `N ~ C^0.776`(약 6배)로 훨씬 가파르게 키우고 토큰은 `D ~ C^0.230`(약 1.7배)로 완만하게 늘립니다([Cheng et al. 2024, NeurIPS](https://doi.org/10.1101/2024.06.06.597716)). 실제 연산 자원 배분에서 마스크드 인코더를 확장할 때는 말뭉치 크기보다 모델 용량을 훨씬 빠르게 키우는 편이 유리하지만 인과적 생성 모델은 매개변수와 토큰의 균형 잡힌 성장이 필요합니다. 이러한 스케일링 곡선에 맞추어 대규모 생물 사전학습은 매개변수 10억 개당 최소 약 200억 개 토큰을 목표로 삼으며 Evo 7B의 연산 최적 경계는 약 2,500억 토큰 부근에 위치합니다(Nguyen et al. 2024; Veiner et al. 2026). FlashAttention이 메모리 이동량을 줄여 주더라도 정확한 셀프 어텐션의 계산 시간은 여전히 서열 길이 *L*에 대해 `O(L²)`로 증가하므로 14장에서 메가염기 규모 DNA를 다루기 위해 개발된 준이차(sub-quadratic) 장거리 합성곱 모델과 선택적 상태 공간 모델(selective state-space model, SSM)인 Hyena와 Mamba가 등장하게 되었습니다(Gu & Dao 2023; Consens et al. 2025).

![트랜스포머 아키텍처 계열, 의생명 서브워드 토큰화, 연산 최적 스케일링](../assets/figures/ch11_fig01_transformer_modern_llm_anatomy.png)

**그림 11-1. 트랜스포머 아키텍처 계열, 의생명 서브워드 토큰화 및 연산 최적 스케일링.** (a) 인코더 전용(MLM용 완전 양방향 마스크), 디코더 전용(다음 토큰 예측용 하삼각 인과 마스크), 인코더–디코더(교차 어텐션이 있는 양방향 인코더와 인과 디코더) 아키텍처의 어텐션 마스크 비교와 더불어 일반 BERT가 `acetyltransferase`를 7조각, `naloxone`을 4조각으로 쪼개는 반면 PubMedBERT는 각각 1개의 온전한 토큰으로 유지하는 의생명 WordPiece 토큰화 비교입니다(Gu et al. 2021). (b) 현대 트랜스포머 개선 사항(사인파 임베딩에서 RoPE와 ALiBi로의 전환, FlashAttention SRAM 타일링, Pre-Norm SwiGLU/GeGLU 블록)과 약 260개 생물 언어 모델(10¹⁸–10²¹ FLOPs; Cheng et al. 2024)의 실증 IsoFLOPs 스케일링 지수 비교로 연산량이 10× 늘 때 CLM은 `N ~ C^0.578`(약 4×)과 `D ~ C^0.422`(약 3×)로, MLM은 `N ~ C^0.776`(약 6×)과 `D ~ C^0.230`(약 1.7×)로 확장됩니다.

---

## 사전학습, 도메인 특화 및 전이 학습

깊은 트랜스포머를 무작위 가중치에서 학습하려면 수십억 개의 토큰이 필요하므로 주석이 달린 초록이 수백에서 수천 편에 불과한 특화 의생명 데이터셋마다 모델을 처음부터 학습하는 것은 비현실적입니다. 사전학습(pretraining)과 전이 학습(transfer learning)은 폭넓은 언어 표현 학습과 좁은 과제 특화를 분리함으로써 3장과 4장에서 소개한 신경망 표현 원리를 대규모 서열 말뭉치로 확장합니다. 1단계(사전학습)에서는 인코더나 디코더가 레이블이 없는 텍스트에서 마스크 토큰 복원이나 다음 토큰 예측을 통해 문법, 개체 동시 출현, 사실 관계를 학습합니다. 예를 들어 일반 BERT-Base는 영어 Wikipedia 25억 단어와 BooksCorpus 8억 단어(총 33억 단어, 평문 16 GB)로 학습했습니다(Gu et al. 2021). 2단계(파인튜닝, fine-tuning)에서는 가벼운 분류 헤드나 토큰 태깅 헤드를 붙여 단일 GPU에서 몇 시간 안에 수백 개의 레이블 예시만으로 사전학습 체크포인트를 특정 의생명 과제에 적응시킵니다. 대표적인 세 의생명 인코더는 사전학습 말뭉치와 어휘 설계가 하위 생물학 정확도를 어떻게 좌우하는지 정량적으로 입증했습니다. **BioBERT**는 일반 도메인 BERT-Base의 가중치로 초기화하고(BERT의 일반 영어 WordPiece 어휘 유지) PubMed 초록 45억 단어와 PMC 전문 논문 135억 단어로 연속 사전학습(continual pretraining)을 수행해 9개 NER 벤치마크에서 기존 과제 특화 신경망 대비 F1 +0.62, 3개 관계 추출 벤치마크(GAD 5,330쌍, EU-ADR 355쌍, CHEMPROT 10,031쌍)에서 F1 +2.80, 3개 BioASQ 질의응답 벤치마크에서 평균 역순위(mean reciprocal rank, MRR) +12.24 향상을 이루었습니다([Lee et al. 2020, Bioinformatics](https://doi.org/10.1093/bioinformatics/btz682)). **SciBERT**는 Semantic Scholar 전문 논문 114만 편(의생명 82%, 컴퓨터과학 18%, 31.7억 토큰)으로 새 과학 어휘(`SCIVOCAB`, 일반 BERT의 `BASEVOCAB`과 토큰 중복률 42%에 불과)를 구축해 처음부터 사전학습했으며 과학 평가 전반에서 파인튜닝된 BERT-Base보다 F1이 +2.11 높았습니다([Beltagy et al. 2019, EMNLP-IJCNLP](https://doi.org/10.18653/v1/D19-1371)). **PubMedBERT**는 의생명 언어 이해 및 추론 벤치마크(Biomedical Language Understanding and Reasoning Benchmark, BLURB)에서 연속 적응과 처음부터 사전학습하는 방식을 직접 대조하며 PubMed 초록 1,400만 편(31–32억 단어, 21 GB)과 PubMed 기반 WordPiece 어휘로 처음부터 학습했습니다(Gu et al. 2021). 통제된 제거 실험(ablation)은 일반 어휘를 유지할 때 지속적인 병목이 남는다는 점을 입증했습니다(**그림11-2a**). BLURB 점수는 Wikipedia + Books WordPiece(79.16)와 PubMed 어휘 기준선(79.62)에서 출발해 Wikipedia + Books 전체 단어 마스킹(79.96)과 Wikipedia + Books에서 PubMed로의 연속 적응(PubMed 어휘 80.03, Wikipedia + Books 어휘 80.34)을 거쳐 완전 연산량으로 처음부터 학습한 PubMedBERT에서 81.16까지 상승했으며 절반 연산량으로 처음부터 학습한 PubMedBERT조차 80.23에 도달했습니다(Gu et al. 2021). 긴 임상 기록에 대한 비교 평가에서도 도메인에 적응된 임상 인코더가 약어가 밀집한 전자의무기록(electronic health record, EHR) 텍스트를 일반 도메인 트랜스포머보다 더 정확하게 처리한다는 점이 확인되었습니다([Li et al. 2022, JAMIA](https://doi.org/10.1093/jamia/ocac225)).

<iframe src="../assets/interactive/ch11-masked-lm.html" title="대화형 의생명 마스크드 언어 모델링 예측기와 WordPiece 토크나이저 비교" loading="lazy" style="display:block;width:100%;height:672px;margin:1.5em 0 1em;border:0">

![상위 5개 소프트맥스 확률 예시, 교차 엔트로피 손실, 일반 BERT와 PubMedBERT의 WordPiece 분할을 보여 주는 대화형 의생명 마스크 토큰 예측기](../assets/interactive/ch11-masked-lm.png)

</iframe>

의생명 문맥 전반에서 양방향 마스크 예측은 도메인에 적합한 토큰에 확률 질량을 집중하고 나머지 약 30,000개 어휘 토큰에는 미미한 잔여 확률을 배분하며 PubMedBERT의 도메인 특화 WordPiece 어휘는 `acetyltransferase`나 `naloxone` 같은 전문 용어를 4–7조각으로 쪼개는 대신 단일 온전 토큰으로 유지합니다.

---

## 언어 모델의 의생명과학 응용

의생명 언어 모델은 개체 추출, 문헌 규모 변이 발굴, 임상 기록 파싱을 통해 비정형 서술 텍스트를 구조화된 생물학 근거로 바꿉니다. **개체명 인식(named entity recognition, NER)**은 토큰 구간을 유전자(*TP53*, *BRCA1*, *APOE*), 단백질(p53, 인슐린 수용체), 질환인 낭성섬유증, 제2형 당뇨병, 자폐스펙트럼장애(autism spectrum disorder, ASD), 화합물(포도당, ATP, 독소루비신), 세포 유형(T세포, 간세포)으로 분류하며 문맥 벡터를 통해 *TP53*, `p53`, `tumor protein p53` 같은 표면 동의어를 하나로 통합합니다. **관계 추출(relationship extraction)**은 인식된 개체를 유형이 지정된 상호작용으로 연결합니다. GAD, EU-ADR, CHEMPROT, BLURB에서 벤치마크된 것처럼 단백질–단백질 결합("p53 binds MDM2"), 전사 조절("FOXP3 activates *IL10* transcription"), 약리학적 억제("metformin inhibits mitochondrial complex I"), 질환 인과성("mutations in *CFTR* cause cystic fibrosis", 즉 *CFTR*의 mutation이 낭성섬유증을 유발함) 등이 대표적입니다(Lee et al. 2020; Gu et al. 2021). 문헌 기반 발견(literature-based discovery)은 서로 다른 논문에서 추출한 관계를 이어 검증 가능한 가설을 제시합니다. 예컨대 오메가-3 보충이 염증성 사이토카인을 낮춘다는 연구와 염증 증가가 알츠하이머병 진행과 연관된다는 독립 연구를 연결하는 식입니다. 전체 문헌 규모에서 임상 변이 큐레이션(curation)은 1장의 사라 안(Sarah An) 박사 같은 진단 전문가에게 자동 독해가 왜 필요한지 분명히 보여 줍니다. 수작업 PubMed 검색은 구식 HGVS 좌표, 단백질 수준 명명법, 보충 증례 설명 속에 묻힌 기능 분석 결과를 놓치기 쉽기 때문입니다. **그림11-2b**에 나타나 있듯 문헌 규모 LLM 변이 발굴 자원인 **PubMind**는 PubMed 초록 41,682,357편과 PMC 오픈 액세스 전문 논문 5,425,084편 전체를 훑어 single-nucleotide variant(단일 염기 변이, SNV) 579,844개, 유전자 융합(gene fusion) 85,966개, structural variant(구조 변이, SV) 69,993개, copy-number variant(복제 수 변이, CNV) 29,457개를 포함한 약 130만 개의 고유 유전변이를 목록화했습니다(Wang et al. 2026). 추출된 유전체 변이 916,538개 가운데 ClinVar 항목과 겹친 비율은 10.6%(97,214개)에 불과해 서술 문헌 속에 얼마나 많은 기능적 변이 근거가 갇혀 있는지 수치로 보여 주었습니다. 엄선된 *IRF6* 변이 9개에 대한 기능 평가에서 PubMind는 출판된 실험 근거와 9/9 완전 일치를 기록한 반면 서열 기반 예측기 AlphaMissense는 해당 부분집합의 양성(benign) 판정 8개 중 1개만 일치시켜 문헌 발굴과 서열 모델링이 서로 보완적인 근거를 제공함을 보여 주었습니다(Wang et al. 2026). 이와 나란히 임상 NLP 작업흐름은 *APOE* ε4/ε4 임상 기록 예시(**표11-2**)처럼 비정형 전자의무기록에서 인구통계 정보, 증상 기간, 가족력, 유전형(genotype), 영상 소견, 진단 같은 구조화 항목을 추출합니다(Li et al. 2022).

> **비정형 임상 기록**: "62세 여성이 18개월에 걸쳐 점진적인 기억력 저하로 내원함. 가족력상 모친이 조기 발병 치매를 앓음. 유전자 검사: *APOE* ε4/ε4 동형접합. MRI상 양측 해마 위축 관찰. 소견: 알츠하이머병(Alzheimer disorder)에 부합함."

**표 11-2. 비정형 알츠하이머병 임상 기록에서 추출한 구조화 임상 항목.**

| 추출 항목 | 구조화 값 |
|---|---|
| 인구통계 정보 | 62세 여성 |
| 증상 | 점진적 기억력 저하(기간 18개월) |
| 가족력 | 조기 발병 치매 모친력 |
| 유전형 | *APOE* ε4/ε4 동형접합 |
| 영상 소견 | 양측 해마 위축 |
| 진단 | 알츠하이머병(Alzheimer disorder) |

---

## 한계, 환각 및 해석 가능성 주의사항

의생명 연구와 임상 유전체학에 언어 모델을 도입할 때는 네 가지 체계적 실패 양상을 반드시 고려해야 합니다. 첫째, 훈련 말뭉치는 과학 출판 편향(publication bias, 유의한 양성 연관이 귀무 결과보다 훨씬 자주 실리는 현상), 역사적 용어 변화(옛 임상 분류가 현행 진단 기준으로 바뀌는 현상), 그리고 유전자, 생물종, 영상 기법, 효소에 걸쳐 네 갈래로 충돌하는 `CAT` 같은 심각한 기호 모호성을 그대로 물려받습니다. 둘째, 생성형 언어 모델은 존재하지 않는 *BRCA3* 감수성 유전자를 지어내거나 인과 방향을 뒤집는 것처럼 그럴듯하지만 사실이 아닌 진술, 즉 환각(hallucination)을 만들어 냅니다. 임상 안전성 평가 기준인 **CREOLA**에 따라 임상의가 GPT-4 임상 기록 12,999문장을 주석 감사한 결과(**그림11-2c**) 환각률은 1.47%(191문장, 이 중 44%를 임상의가 중대 오류로 판정: 날조 43%, 부정 오류 30%, 문맥 오류 17%, 인과 오류 10%)였고 누락률(omission rate)은 3.45%(전체 임상 사실 49,590건 중 1,712건 누락)였습니다([Asgari et al. 2025, npj Digital Medicine](https://doi.org/10.1038/s41746-025-01670-7)). 구조화된 프롬프트 설계는 오류를 크게 줄여 한 반복 개선 실험(실험 3에서 8)에서는 중대 환각을 4건에서 1건으로, 중대 누락을 24건에서 10건으로 낮추었고 다른 실험(실험 6에서 11)에서는 중대 누락을 61건에서 0건으로 줄였으나 1차 임상 원자료와 대조 검증하지 않은 생성 텍스트에는 여전히 0이 아닌 오류율이 남습니다(Asgari et al. 2025). 셋째, 어텐션 가중치는 모델 출력에 대한 인과적 설명을 보장하지 않습니다. 적대적 프로빙(adversarial probing) 실험에서는 정확도 손실이 거의 없는 상태로도 결정적 입력 토큰에 실린 어텐션 질량을 96.2%에서 10⁻³% 미만으로 억누르도록 트랜스포머 분류기를 학습시킬 수 있음이 입증되어 어텐션 히트맵은 가설 생성용 진단 도구일 뿐 섭동(perturbation) 시험이나 원문 검증을 병행해야 함이 확인되었습니다([Pruthi et al. 2020, ACL](https://doi.org/10.18653/v1/2020.acl-main.432)). 넷째, 대규모 파운데이션 모델(foundation model)의 사전학습은 막대한 GPU 연산과 신중한 에너지 예산 관리를 요구하므로 최전선 사전학습은 자원이 풍부한 기관에 집중되고 대다수 의생명 연구실은 공개된 체크포인트와 표적 파인튜닝에 의존하게 됩니다.

![의생명 언어 모델 벤치마크, PubMind 문헌 규모 변이 발굴, 임상 환각 감사](../assets/figures/ch11_fig02_biomedical_nlp_benchmarks_hallucination.png)

**그림 11-2. 의생명 자연어 처리 실증 벤치마크, 문헌 규모 변이 발굴 및 임상 환각 감사.** (a) 일반 WordPiece 사전학습(79.16), PubMed 어휘(79.62), 전체 단어 마스킹(79.96), PubMed 연속 적응(PubMed 어휘 80.03, Wikipedia + Books 어휘 80.34), 처음부터 학습한 PubMedBERT(절반 연산량 80.23, 전체 연산량 81.16)를 비교한 BLURB 벤치마크 제거 실험(Gu et al. 2021)과 4개 과제의 평균 토큰 길이 비교 보조 그래프(BC5-chem 35.9 → 28.0, ChemProt 75.4 → 55.5, DDI 106.0 → 75.9, BioASQ 702.4 → 541.4)입니다. (b) PubMed 초록 4,168만 편과 PMC 전문 논문 543만 편을 대상으로 한 PubMind 변이 발굴 결과(Wang et al. 2026)로 약 130만 개 고유 변이(SNV 579,844개, 유전자 융합 85,966개, SV 69,993개, CNV 29,457개)를 추출했으며 ClinVar 중복은 10.6%(97,214 / 916,538)에 그쳤고 평가된 *IRF6* 변이에서 9/9 기능 일치를 기록한 반면 AlphaMissense는 양성 판정 1/8만 일치시켰습니다. (c) GPT-4 임상 기록에 대한 CREOLA 임상의 감사 결과(Asgari et al. 2025)로 기록 12,999문장 중 환각률 1.47%(191문장, 중대 오류 44%: 날조 43%, 부정 30%, 문맥 17%, 인과 10%), 녹취록 49,590문장 중 누락률 3.45%(누락 사실 1,712건), 프롬프트 개선에 따른 오류 감소(Exp 3 → 8 중대 환각 4 → 1 및 중대 누락 24 → 10, Exp 6 → 11 중대 누락 61 → 0)를 정량화했습니다.

---

## 실제 적용 기준과 유전체 서열과의 대응 관계

신뢰할 수 있는 의생명 NLP 작업흐름은 도메인에 맞는 사전학습 인코더, 엄선된 평가 데이터, 인간 전문가의 검증을 결합합니다. 의생명 초록에는 PubMedBERT, 다학제 과학 논문에는 SciBERT, 병원 기록에는 특화 임상 인코더처럼 도메인 텍스트로 처음부터 학습된 백본(backbone) 모델을 선택하면 일반 도메인 BERT보다 토큰화 파편화가 일관되게 줄고 하위 과제 F1 점수가 올라갑니다(Beltagy et al. 2019; Gu et al. 2021; Li et al. 2022). 파인튜닝 단계에서는 단순 표본 수보다 레이블 정밀도가 훨씬 중요합니다. 여러 학술지와 출판 시기를 포괄하고 개체 범주가 균형 잡힌 이중 주석 예시 500개가 잡음 섞인 자동 레이블 5,000개보다 더 깔끔한 결정 경계를 만듭니다. 평가는 훈련 분할과 독립된 학술지나 의료 기관에서 추출한 테스트 문서를 사용해 정밀도(precision), 재현율(recall), F1 점수를 보고하고 임상 요약에서는 부정 오류와 누락 오류의 세부 내역까지 함께 제시해야 합니다. 높은 표면 추출 지표 뒤에도 많이 연구된 유전자로 치우친 말뭉치 수준의 출판 편향이 숨어 있을 수 있으므로 PubMind처럼 미등록 문헌 변이를 발굴하는 임상 큐레이션 작업흐름에서는 CREOLA 유형의 환각과 누락이 환자 진료에 도달하지 않도록 보고 전 원문 논문 확인을 의무화해야 합니다. 이러한 서열 모델링 구성 요소는 아키텍처의 모든 층에서 유전체 DNA로 그대로 이어집니다(**표11-3**). 인간의 글과 염색체 모두 주변 문맥에 따라 의미가 결정되는 순서 있는 이산 기호열로 이루어져 있기 때문입니다. 영어 산문에서는 약 30,000–50,000개의 서브워드 토큰이 통사 구조를 따르므로 `bank`가 `river bank`(강둑)와 `savings bank`(저축은행) 사이에서 뜻을 달리하고 문장 안의 멀리 떨어진 절들이 서로 연결됩니다. 유전체(genome) DNA에서는 네 글자 알파벳(`A`, `C`, `G`, `T`)이 전사인자(transcription factor, TF) 결합 모티프(binding motif), 스플라이스 접합부(splice junction), 엑손(exon), 인핸서(enhancer)를 구성하며 `ATG`는 5′ 코딩 문맥에서는 번역을 개시하지만 유전자 간 반복 서열(intergenic repeat) 안에서는 침묵 상태로 남고 인핸서는 최대 1 Mb 떨어진 프로모터(promoter)를 조절합니다.

**표 11-3. 자연어 처리와 유전체 서열 모델링의 대응 관계.**

| 모델링 구성 요소 | 자연어 처리 | 유전체 서열 모델링 |
|---|---|---|
| 기본 알파벳 | 문자 및 약 30,000–50,000개 서브워드 | 4종 뉴클레오타이드(`A`, `C`, `G`, `T`) |
| 토큰화 단위 | 단어, WordPiece, BPE | 단일 염기, 중첩/비중첩 k-mer, BPE |
| 입력 표현 | 서브워드 임베딩 | 뉴클레오타이드, k-mer 또는 DNA BPE 임베딩 |
| 위치 기하 | 사인파, RoPE, ALiBi | 절대, 상대, RoPE, ALiBi, RC 등변 인코딩 |
| 서열 상호작용 | 멀티헤드 셀프 어텐션, 인과/양방향 마스크 | 셀프 어텐션, 팽창 합성곱, FFT 장거리 합성곱, 선택적 SSM |
| 사전학습 말뭉치 | Wikipedia, Books, PubMed, PMC 전문 | 단일 참조 유전체, 집단 WGS, 다종 말뭉치, WGA |
| 하위 적응 과제 | NER, 관계 추출, 질의응답(QA), 임상 요약 | 인핸서/프로모터 예측, 스플라이싱, 변이 점수화, 서열 설계 |

그럼에도 네 가지 구조적 특성이 염색체를 인간의 산문과 갈라놓으며 12장부터 14장까지 다룰 핵심 설계 과제를 규정합니다. DNA는 기능 단위 사이에 공백 경계가 없고 정방향 가닥과 역상보 가닥(reverse-complement strand) 양쪽에 생물학적 활성을 부호화하며 진핵생물 유전체에서 약 50%가 반복 서열이고 진화적 제약(evolutionary constraint)이 희소하게 분포하며 조절 거리가 수백 킬로염기에서 메가염기에 이릅니다. 의생명 텍스트에서 확립한 도메인 맞춤 토큰화, 스케일드 내적 어텐션, 목적 함수별 연산 스케일링, 환각과 설명에 대한 실증 감사라는 모든 원칙은 자기지도 사전학습(self-supervised pretraining)이 문헌 말뭉치에서 전장 유전체로 옮겨 갈 때 한층 선명한 정량적 형태로 다시 나타납니다.
