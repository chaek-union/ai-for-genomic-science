# 12장. 유전체학을 위한 파운데이션 모델

8장부터 10장까지 살펴본 DeepSEA, Basenji2, Enformer, Borzoi, AlphaGenome 같은 지도학습 기반 서열 모델(supervised sequence model)은 실험으로 얻은 염색질(chromatin), 발현(expression), 스플라이싱(splicing) 레이블이 풍부할 때 높은 예측 정확도를 보이지만 새로운 생물학적 조건마다 여전히 새로운 레이블 학습 데이터가 필요합니다. 현대 유전체학(genomics)에서 임상적으로 가장 시급하거나 생물학적으로 핵심적인 문제는 흔히 극심한 데이터 희소성 속에 놓여 있습니다. 시퀀싱 환자가 30명뿐인 초희귀 신경발달장애(ultra-rare neurodevelopmental disorder), 희소한 ATAC-seq 데이터로 프로파일링된 새롭게 확인된 췌도(pancreatic islet) 세포 집단, ENCODE 규모의 후성유전체 지도(epigenomic map)가 없는 비모델 척추동물(non-model vertebrate)이 대표적입니다. ChIP-seq 분석 한 건에 미화 1,000–5,000달러가 들고 코호트 규모 기능 프로파일링(functional profiling)에 수백만 달러가 드는 현실에서 모든 조직, 발달 단계, 생물종의 완전한 지도학습 레이블을 생산하는 것은 재정적으로나 실험적으로 불가능합니다. 반면 공개 서열 저장소에는 이미 참조 조립 서열(reference assembly), 집단 수준의 전장 genome(whole genome) 서열, 생물의 계통수 전반의 다종 목록에 걸쳐 수조 염기쌍에 이르는 비레이블 DNA 서열이 축적되어 있습니다. 유전체 파운데이션 모델(genomic foundation model, GFM)은 이러한 비대칭성을 활용해 단일 대규모 신경망(neural network)을 가공되지 않은 DNA 서열에서 자기지도 학습(self-supervised learning) 목적 함수(objective function)로 사전학습(pretraining)한 뒤 학습된 표현(representation)을 적은 레이블이나 레이블 없이도 downstream task(사전학습 모델을 활용하는 후속 예측 과제)로 전이합니다. 전사인자(transcription factor, TF) 결합 motif(binding motif), canonical(생물학적으로 대표적이거나 전형적인) splice junction, 폴리아데닐화 신호(polyadenylation signal), 이염기 서열 편향(dinucleotide bias) 같은 공통의 생물학적 서열 문법이 서로 다른 분석법과 생물종을 잇는 구조적 다리 역할을 합니다. 그러나 자기지도 사전학습이 무작위 초기화(random initialization)된 지도학습 신경망보다 실질적인 이득을 주는지, 그리고 진핵생물 DNA 언어 모델이 단백질 언어 모델과 어떤 측면에서 뚜렷한 차이를 보이는지는 토큰화(tokenization), 모델의 표현 능력(model capacity), 적응 전략, 진화적 신호 밀도에 달려 있습니다. 이러한 주장을 엄밀히 평가하려면 전이 학습(transfer learning) 원리, 자기지도 서열 목적 함수, 저랭크 적응(Low-Rank Adaptation, LoRA)과 IA³ 같은 매개변수 효율적 적응(parameter-efficient adaptation) 방법, 그리고 진정한 표현 전이(representation transfer)와 과적합(overfitting)을 가르는 GUE, BEND, DART-Eval, 무작위 초기화 검증 같은 실증 벤치마크(benchmark)에 토대를 두어야 합니다.

---

## 유전체학에서 전이 학습의 기초

다양한 과제에 적응할 수 있는 대규모 사전학습 시스템을 가리키기 위해 제안된 **파운데이션 모델**(foundation model)은 비레이블 데이터에서의 광범위한 자기지도 사전학습, 재사용 가능한 내부 표현, 유연한 downstream 과제 적응을 결합합니다([Bommasani et al. 2021](https://doi.org/10.48550/arxiv.2108.07258)). 전통적인 과제 특화 유전체 모델링에서는 연구실이 예측 목표 하나(예: 간 인핸서, enhancer)를 정하고 수천 개의 레이블이 부여된 ChIP-seq 서열 구간을 생성해 신경망을 무작위 초기화한 뒤 과제 특화 예측 모델을 학습시키지만 이 모델은 뇌 인핸서나 스플라이스 접합부 또는 다른 생물종으로 거의 일반화되지 않습니다(generalize). 파운데이션 모델 워크플로(workflow)는 이 순서를 뒤집어 대규모 연산을 한 번 투자해 수십억에서 수조 개의 비레이블 뉴클레오타이드로 공유 서열 백본(backbone)을 사전학습한 뒤 소규모 레이블 세트나 제로샷(zero-shot) 로그 우도비(log-likelihood ratio)로 수십 가지 생물학 과제에 적응시킵니다(**그림12-1**). 유전체학은 전이 학습에 필요한 두 가지 자연적 전제 조건을 갖추고 있습니다. 수천 개 genome에 걸친 방대한 가공되지 않은 서열과 더불어 전사인자 결합 motif(TATA 박스, E-박스, CTCF 부위), canonical GT–AG 스플라이스 경계(splice boundary), 폴리아데닐화 신호, 이염기 서열 편향처럼 세포 유형과 계통 전반에서 보존된 생화학적 문법(biochemical grammar)이 존재합니다. 수학적으로 전이 학습은 큰 *n*을 가진 데이터가 풍부한 사전학습 소스 `D_source = {(x_1, y_1), (x_2, y_2), …, (x_n, y_n)}`(또는 가공되지 않은 genome 서열에서 직접 뽑은 자기지도 마스크 서열)과 작은 *m*을 가진 데이터가 부족한 표적 분석 과제 `D_target = {(x'_1, y'_1), (x'_2, y'_2), …, (x'_m, y'_m)}`을 분리합니다. 신경망은 두 함수 *h*와 *g*의 합성인 `f(x) = g(h(x))`로 나타낼 수 있으며 여기서 인코더(encoder) `h(x)`는 가공되지 않은 DNA 입력 *x*를 연속적인 잠재 표현(latent representation)으로 사상하고 과제별 예측 헤드(task head) `g(⋅)`는 그 표현을 입력 서열이 인핸서일 확률이나 발현량과 같은 과제별 예측값으로 사상합니다. `h(⋅)`와 `g(⋅)`를 모두 작은 데이터셋 `D_target`에서 무작위 초기화로 학습시키면 수백만 개의 매개변수(parameter)가 표본 특유의 잡음을 암기해 심각한 과적합이 일어나지만 `h(⋅)`를 `D_source`에서 사전학습한 매개변수로 초기화하면 표적 레이블을 하나도 보기 전부터 motif, GC 함량(GC content), 서열 구문 특성을 갖춘 상태로 출발합니다. 표적 데이터셋 크기와 과제 유사성에 따라 연구자는 `h(⋅)`를 고정하거나(백본을 고정한 특성 추출, frozen feature extraction) `h(⋅)` 내부에 소형 저랭크 또는 곱셈 방식의 어댑터(multiplicative adapter)를 추가하거나(매개변수 효율적 파인튜닝, fine-tuning) `h(⋅)`의 상위 층이나 전체 층을 갱신하거나(부분 또는 전체 파인튜닝, partial/full fine-tuning) 여러 상관된 후성유전체 분석에 걸쳐 `h(⋅)`를 공동 학습합니다(다중 과제 학습, multi-task learning).

![저마다 많은 레이블로 학습한 신경망 세 개와, 레이블 없는 DNA로 학습한 넓은 신경망 하나에 붙은 작은 헤드 세 개](../assets/figures/ch12_fig01_one_encoder_many_tasks.png)

**그림 12-1. 여러 신경망을 대신하는 사전학습 인코더 하나.** (a) 한 과제만 푸는 모델은 무작위 가중치에서 출발하므로 과제마다 많은 레이블(청록색 칸)이 필요합니다. (b) 공유 인코더 *h*(남색)가 여러 genome의 레이블 없는 DNA로 먼저 학습합니다. 그다음 과제마다 작은 헤드 *g*(청록색)를 붙이면 적은 레이블로도 학습할 수 있습니다.

---

## DNA를 위한 자기지도 사전학습 목적 함수

수백 종에 걸친 수십억 개 뉴클레오타이드에 수작업으로 기능 주석(functional annotation)을 다는 일은 불가능하므로 유전체 파운데이션 모델은 자기지도 목적 함수를 통해 가공되지 않은 서열 구조에서 직접 지도 신호(supervision signal)를 뽑아냅니다. BERT에서 DNA로 확장되어 DNABERT, DNABERT-2, Nucleotide Transformer, GENA-LM, GPN-MSA에 쓰인 **마스크드 언어 모델링**(masked language modeling, MLM)에서는 k-mer나 바이트 쌍 인코딩(byte-pair encoding, BPE) 단위 또는 개별 염기 토큰(token) 중 보통 15%를 `[MASK]` 자리표시자로 치환하고 양방향 인코더(bidirectional encoder)가 마스킹된 위치의 양측 인접 서열 정보를 이용해 해당 토큰의 실제 값을 예측하고 교차 엔트로피 손실(cross-entropy loss)을 최소화합니다. HyenaDNA, Evo 1, Evo 2에 쓰인 인과적 또는 자기회귀(autoregressive) 언어 모델링(causal language modeling, CLM)에서는 단방향 모델(unidirectional model)이 앞선 염기들에만 조건화해 왼쪽에서 오른쪽으로 각 뉴클레오타이드를 예측합니다. 보완 목적 함수로는 연속 토큰 구간 복원 학습(span corruption), 서열 순서 판별(sequence-order discrimination), 그리고 ortholog나 기능이 일치하는 서열을 임베딩 공간(embedding space)에서 가까이 끌어당기고 무관한 서열 구간은 밀어내는 대조 학습(contrastive learning)이 있습니다. 수십억 염기 전반에서 서열 복원 손실(sequence-reconstruction loss)을 최소화하면 네트워크의 은닉 상태(hidden state)가 실험 레이블 단 하나 없이도 국소 motif(프로모터, 즉 promoter 문맥에서 `TATAAA`를 `TATA[MASK][MASK]`로부터 예측), 주기적 코돈(codon) 구조, CpG depletion(기대 빈도보다 CpG가 적게 나타나는 현상) 같은 이염기 서열의 통계적 특성, canonical splice junction, 다종 서열 데이터에 걸친 진화적으로 보존된 제약을 부호화하게 됩니다. 모델 계열 전반에서 양방향 MLM과 인과적 CLM 사이의 선택은 downstream task의 변이(variant) 점수화 방식도 좌우합니다. 양방향 인코더는 치환 주변의 상류와 하류 인접 뉴클레오타이드에 모두 접근하는 반면 인과적 디코더(decoder)는 가변 길이의 삽입과 결실(insertion and deletion, indel)에 걸쳐 전체 서열 로그 우도를 평가합니다. 사전학습 서열 데이터 역시 자기지도 예측이 진정한 생물학 문법을 반영하도록 염기가 확정되지 않은 연속 N 구간 제거, 반복 서열(repetitive sequence) 균형 조정, 역상보 증강(reverse-complement augmentation), 염색체 단위 분할 등 철저한 품질 관리를 거쳐야 합니다.

> **[선택 심화: 수학]**
>
> *마스크드 언어 모델링 목적 함수(masked language modeling objective)*
>
> 길이가 *L*인 DNA 토큰 서열 `s = (s_1, s_2, …, s_L)`을 생각해 봅시다. 여기서 각 뉴클레오타이드 토큰은 `s_i ∈ {A, C, G, T}`(또는 k-mer나 BPE 어휘 *V*의 원소)입니다. `{1, 2, …, L}`에서 무작위로 뽑은 인덱스 부분집합 *M*(보통 위치의 15%)을 숨겨 일부 토큰이 마스킹된 입력 `s_masked`를 만들며 이때 `s_masked,i = [MASK]`(`i ∈ M`인 경우)이고 그 외에는 `s_masked,i = s_i`입니다. `s_masked`를 신경망 `f_θ`(가중치인 weight `θ`로 매개변수화됨)에 통과시키면 마스크된 모든 위치에서 소프트맥스(softmax) 확률 분포가 산출됩니다.
>
> `P_θ(s_i | s_masked) = softmax(f_θ(s_masked)_i)`
>
> 학습은 마스크된 모든 위치에 대해 합산한 음의 로그 우도(negative log-likelihood, 교차 엔트로피 손실)를 최소화합니다.
>
> `L(θ) = −∑_{i ∈ M} log P_θ(s_i | s_masked)`
>
> 마스크된 실제 뉴클레오타이드가 `A`라고 가정해 봅시다. 모델이 `P(A) = 0.70`, `P(C) = 0.10`, `P(G) = 0.10`, `P(T) = 0.10`을 부여하면 해당 위치의 자연로그 손실은 `−ln(0.70) = 0.357`이 됩니다. 정보가 전혀 없는 모든 염기에 동일한 확률을 부여한 균일 예측(`P(A) = 0.25`)은 훨씬 큰 벌점인 `−ln(0.25) = 1.386`을 받습니다. 수십억 개의 genome 서열 구간에서 `L(θ)`를 최소화하면 내부 표현이 국소 motif와 장거리 문맥 규칙성을 저장하도록 유도됩니다.

<iframe src="../assets/interactive/ch12-masked-sequence.html" title="대화형 마스크드 DNA 서열 예측과 교차 엔트로피 손실 탐색기" loading="lazy" style="display:block;width:100%;height:612px;margin:1.5em 0 1em;border:0">

![TATA 박스, CpG 문맥, 무작위 구간에서 소프트맥스 뉴클레오타이드 확률, 교차 엔트로피 손실, 엔트로피를 비교하는 대화형 마스크드 DNA 서열 탐색기](../assets/interactive/ch12-masked-sequence.png)

</iframe>

대조적인 genome 서열 구간에서 개별 뉴클레오타이드를 마스킹해 보면 보존된 TATA 박스나 CpG 이염기 서열 내부의 강한 생물학적 제약으로 인해 예측 확률 분포가 특정 염기에 집중되고 교차 엔트로피 손실(`−ln P`)이 균일 예측 기준값인 1.386 훨씬 아래로 낮아지는 반면 패턴이 없는 무작위 서열은 거의 균일한 분포와 높은 섀넌 엔트로피(Shannon entropy)를 보인다는 점이 드러납니다.

---

## 사전학습 연산량, 파인튜닝 및 매개변수 효율적 적응

### 사전학습 데이터와 실제 학습 연산 규모

유전체 파운데이션 모델의 사전학습은 연산 비용을 단일 상위 단계에 집중한 뒤 그 가중치를 공개해 연구 공동체가 재사용할 수 있게 합니다. 학습에 걸린 시간과 사용한 GPU의 종류와 수는 모델마다 다릅니다(**그림12-2**). 1세대 단일 genome 모델 DNABERT는 RTX 2080 Ti GPU 8장에서 약 25일간 학습했고([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)) 다종 BPE 모델 DNABERT-2는 같은 8장 GPU 환경에서 약 14일간 학습했습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). 전장 genome multiple sequence alignment (MSA) 조건화는 표본 효율성(sample efficiency)이 훨씬 높아 매개변수 86M 규모의 GPN-MSA는 100종 척추동물의 MSA 행렬에서 A100 GPU 4장으로 약 3.5시간 만에 학습을 마쳤습니다([Benegas et al. 2025a](https://doi.org/10.1038/s41587-024-02511-w)). 반면 정렬 없는 다종 트랜스포머(transformer)를 확장하면 연산량이 가파르게 증가합니다. Nucleotide Transformer는 500M 매개변수 체크포인트(checkpoint)에 A100 GPU 8장으로 약 1일이 걸린 데 비해 2.5B 체크포인트에는 A100 GPU 128장으로 28일이 들었고([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)) Evo 2 같은 최신 Mb 규모 서열 모델은 9조 뉴클레오타이드 데이터에서 H100 GPU 2,000장 이상을 수개월간 투입해 학습했습니다([Ye et al. 2026](https://doi.org/10.1038/s41586-026-11005-5), [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). GPU 수에 학습 시간(시간 단위)을 곱하면 GPU 시간(GPU-hour)을 구할 수 있습니다. 이 수치를 계산량이나 비용으로 환산하려면 어떤 장비를 어떻게 썼는지도 알아야 합니다. 사전학습된 가중치(weight)를 다시 쓰면 사전학습(pretraining)을 반복하지 않아도 되며 새 과제에 모델을 맞추는 비용은 바뀌는 가중치의 수와 입력 길이에 따라 달라집니다.

![다섯 모델의 GPU 수와 학습 일수를 나타낸 직사각형과 14에서 86,016에 이르는 GPU 시간의 막대](../assets/figures/ch12_fig02_gpus_and_time.png)

**그림 12-2. 그림 전체를 채우는 가장 큰 모델의 학습.** (a) 직사각형의 폭은 학습 시간이고 높이는 GPU 수이므로 넓이가 GPU 시간입니다. 모든 직사각형은 왼쪽 아래 모서리에서 시작합니다. (b) 같은 곱을 로그 축에 나타낸 것입니다. DNABERT와 DNABERT-2는 RTX 2080 Ti GPU를, 나머지 모델은 A100 GPU를 썼으므로 GPU 시간이 같아도 계산량은 같지 않습니다. 자료: [Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083), [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Benegas et al. 2025a](https://doi.org/10.1038/s41587-024-02511-w), [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z).

### 전체 파인튜닝, frozen probing 및 매개변수 효율적 방법(LoRA와 IA³)

사전학습된 유전체 백본을 적응시키는 방식은 연산 비용과 표현을 조정할 수 있는 유연성을 맞바꾸는 네 가지 모델 적응 방식에 걸쳐 있습니다(**그림12-3**). 제로샷 방식은 가중치를 전혀 학습하지 않습니다. 전체 파인튜닝(full fine-tuning)은 낮은 학습률(learning rate, 보통 사전학습보다 10–100배 낮음)로 백본과 과제별 예측 헤드 가중치의 100%를 갱신해 중간 규모 레이블 세트에서 최대 유연성을 얻는 대신 소규모 데이터셋에서는 과적합이나 파국적 망각(catastrophic forgetting) 위험이 따릅니다. **frozen probing**은 사전학습 백본의 모든 매개변수를 고정한 상태에서 토큰별 활성값(token activation)을 평균, 최대, `[CLS]` 또는 어텐션(attention) 풀링(pooling)으로 집약하고 별도의 경량 선형 층, MLP 또는 2층 convolutional neural network (CNN) 출력 헤드(readout head)만 학습하는 방법입니다. 매개변수 효율적 파인튜닝(parameter-efficient fine-tuning, PEFT)은 고정된 백본 안에 소형 학습 모듈을 삽입해 두 극단을 잇습니다. **저랭크 적응**(Low-Rank Adaptation, LoRA)은 사전학습된 각 투영 행렬(projection matrix) `W₀`를 고정하고 `h = W₀x + BAx`(랭크 `r << d`)에서 저랭크 잔차 갱신(low-rank residual update) 항 BA를 구성하는 행렬 A와 B만 학습해 GPT-3 175B 기준으로 학습 가능 매개변수를 최대 10,000배, GPU 메모리를 3배 줄이고 체크포인트 크기를 350 GB에서 35 MB로 압축하면서도 추론 시 `W₀`에 깔끔하게 병합해 추가적인 추론 지연(inference latency)을 없앱니다([Hu et al. 2022](https://doi.org/10.48550/arxiv.2106.09685)). 유전체학에서 Nucleotide Transformer는 어텐션과 피드포워드 층(feedforward layer) 내부에 학습된 곱셈 방식의 스케일 조정 벡터(multiplicative rescaling vector)를 두는 매개변수 효율적 적응 기법인 **IA³**을 채택해 매개변수의 약 0.1%만 갱신했습니다. 이를 통해 18개 downstream 과제에 걸친 저장 용량을 1,000배 줄이고(NT-2.5B 전체 체크포인트 18개의 171 GB 대비 171 MB, **그림12-4**) 단일 GPU에서 15분 미만으로 파인튜닝을 마치며 염색질과 스플라이싱 과제에서는 전체 파인튜닝과 대등한 성능을, 인핸서 벤치마크에서도 약 3% 이내의 성능을 유지했습니다([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)).

![아무것도 학습하지 않는 묶음부터 헤드만, 작은 모듈과 헤드를, 전체를 학습하는 묶음까지 층 묶음 네 개](../assets/figures/ch12_fig03_what_is_trained.png)

**그림 12-3. 학습하는 부분이 서로 다른 네 가지 적응 방식.** 새 과제를 위해 학습하는 부분은 청록색이고 고정한 부분은 연한 남색입니다. 각 묶음 아래에 모델에서 학습하는 부분을 적었습니다. 왼쪽부터 없음, 헤드, 작은 모듈, 전체입니다. LoRA와 IA³은 고정된 층 안에 작은 학습 모듈을 넣으며 헤드도 함께 학습합니다. 층의 수와 각 부분의 크기는 실제 비율이 아닙니다.

![전체 사본 18개를 나타낸 정사각형과 고정된 사본 하나 곁의 아주 작은 칸 18개, 350 GB의 큰 정사각형과 35 MB의 작은 점](../assets/figures/ch12_fig04_size_of_an_adapter.png)

**그림 12-4. 전체 사본에 비해 아주 작은 어댑터.** 넓이는 저장 용량에 비례하며 눈금은 패널마다 다릅니다. (a) 18개 과제를 전체 파인튜닝하면 모델 사본 18개를 저장합니다. IA³은 고정된 사본 하나(남색) 곁에 작은 가중치 18벌만 저장합니다. (b) 전체 파인튜닝한 GPT-3 사본 하나와, 그 대신 저장하는 10,000배 작은 LoRA 가중치입니다. 자료: [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z), [Hu et al. 2022](https://doi.org/10.48550/arxiv.2106.09685).

<iframe src="../assets/interactive/ch12-lora-calculator.html" title="대화형 LoRA 랭크와 IA3 매개변수 효율성 계산기" loading="lazy" style="display:block;width:100%;height:592px;margin:1.5em 0 1em;border:0">

![유전체 및 언어 백본 모델에서 행렬 크기, 학습 가능 매개변수 비율, 18개 과제 체크포인트 저장 용량을 보여 주는 대화형 LoRA 랭크와 IA3 매개변수 효율성 계산기](../assets/interactive/ch12-lora-calculator.png)

</iframe>

DNABERT-2(117M)부터 NT-2.5B와 GPT-3(175B)까지 백본을 비교해 보면 LoRA 랭크 *r*과 적응 대상 투영 행렬 집합을 조절함으로써 추론 지연을 늘리지 않고도 학습 가능 매개변수 수와 다중 과제 체크포인트 저장 용량을 약 100배에서 10,000배까지 줄일 수 있음을 확인할 수 있습니다.

체계적인 프로빙 벤치마크는 frozen probing과 가중치 적응 사이의 본질적인 생물학적 차이를 보여 줍니다(**그림12-5**). 네 가지 유전체 파운데이션 모델(HyenaDNA-436K, NT-500M, Omni-DNA-116M, GENERator-v2-1.2B)에서 백본을 고정한 상태에서 학습한 probe는 프로모터 분류에서 전체 파인튜닝 성능의 95–100%(각각 98%, 95%, 98%, 100%)에 도달했지만 스플라이스 부위(splice site) 인식에서는 60–88%(60%, 80%, 72%, 88%)에 머물렀고 다중 클래스 분류(multi-class classification) 과제인 Splice All에서는 46–79%까지 떨어졌습니다([Datta et al. 2026](https://doi.org/10.48550/arxiv.2608.05329), preprint). 동일 조건의 DNABERT-2 벤치마크에서도 Promoter All에서는 LoRA가 97.15, frozen probing이 94.78을 기록했으며 학습 속도는 frozen probing이 9.7배 빨랐고 Splice All에서는 LoRA가 95.27, frozen probing이 49.57을 기록했으며 학습 속도는 frozen probing이 5.1배 빨랐습니다. 이 비교에서는 스플라이싱 과제에서 가중치를 조정한 효과가 더 컸습니다([Datta et al. 2026](https://doi.org/10.48550/arxiv.2608.05329)). 어느 층에서 특징을 읽어 내는지도 중요합니다. 인핸서 유형 예측에서 Nucleotide Transformer의 가장 좋은 층과 가장 나쁜 층 사이의 상대적 성능 차이는 최대 38%였습니다([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)).

![네 모델에서 프로모터는 95~100%, 스플라이스 부위는 60~88%인 점의 쌍과 DNABERT-2의 막대](../assets/figures/ch12_fig05_frozen_probes.png)

**그림 12-5. 프로모터에는 충분하지만 스플라이스 부위에는 부족한 고정 모델.** (a) 모델을 고정하고 학습한 probe의 점수를 파인튜닝한 점수에 대한 비율로 나타냈습니다. 산호색은 스플라이스 부위, 남색은 프로모터입니다. 축은 50%에서 시작합니다. (b) Promoter All과 Splice All 과제에서 가중치를 고정한 DNABERT-2와 LoRA로 조정한 DNABERT-2의 점수입니다. 자료: [Datta et al. 2026](https://doi.org/10.48550/arxiv.2608.05329) (preprint).

<iframe src="../assets/interactive/ch12-finetuning-embeddings.html" title="파인튜닝 과정에서 임베딩이 재구성되는 모습을 보여 주는 대화형 개념 설명용 UMAP 시각화" loading="lazy" style="display:block;width:100%;height:614px;margin:1.5em 0 1em;border:0">

![파인튜닝이 0%에서 100%까지 진행됨에 따라 인핸서, 프로모터, 무작위 유전체 서열 200개가 분리되는 과정을 보여 주는 대화형 개념 설명용 UMAP 시각화](../assets/interactive/ch12-finetuning-embeddings.png)

</iframe>

파인튜닝이 사전학습 체크포인트(0%)에서 과제 적응 가중치(100%)로 진행됨에 따라 기울기 갱신(gradient update)이 겹쳐 있던 사전학습 서열 임베딩을 깔끔하게 분리된 인핸서, 프로모터, 무작위 군집으로 끌어당겨 군집 실루엣 지수(silhouette index)와 최근접 중심(nearest-centroid) 분류 정확도를 꾸준히 끌어올립니다.

<iframe src="../assets/interactive/ch12-layer-probing.html" title="12층 유전체 트랜스포머의 비단조적 층별 프로빙 성능 변화 대화형 그래프" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![12층 트랜스포머에서 중후반부인 9층과 10층에서 정점을 찍은 뒤 마지막 12층에서 성능이 낮아지는 대화형 층별 프로빙 그래프](../assets/interactive/ch12-layer-probing.png)

</iframe>

네트워크 층이 깊어짐에 따라 조절 정보를 담은 내부 표현은 단조롭게 변화하지 않습니다. 1층에서 개략적인 유전자 영역(genic region) 대 유전자 간 영역(intergenic region) 분리가 나타나고 초중반 층에서 5′ UTR 신호가 드러나며 downstream 과제의 선형 프로빙(linear probing) 성능은 중후반 층(24층 NT의 20–21층에 상응하는 12층 인코더의 9–10층)에서 정점을 찍은 뒤 마스크 토큰 복원에 특화된 마지막 층에서 떨어집니다.

---

## 제로샷 및 퓨샷 유전체 추론

제로샷 추론이라고도 하는 **제로샷 학습**(zero-shot learning)은 레이블 학습 예시가 전혀 없는 상태에서 로그 우도비나 임베딩을 이용해 사전학습 파운데이션 모델을 후속 생물학적 연구 질문에 바로 적용하는 방식이며 **퓨샷 학습**(few-shot learning)은 5에서 100개의 소수 레이블 사례만으로 새 목표에 적응하는 방식입니다. Single-nucleotide variant (SNV) 영향 예측에서 마스크드 언어 모델은 변이 위치를 마스킹한 단일 순전파(forward pass)로 로그 우도비 `LLR = log P(alt | context) − log P(ref | context)`를 계산해 학습된 서열 제약을 어기는 치환에 큰 음의 점수를 부여합니다. 반면 삽입 및 결실(indel)은 서열 길이를 바꾸고 고정 토큰 좌표를 어긋나게 하므로 단일 위치 마스킹 방식은 reference allele과 서열 길이가 다른 allele에는 그대로 적용하기 어렵습니다. 대신 인과적 모델은 두 번의 순전파에 걸쳐 reference allele과 alternate allele 전체 서열의 우도를 평가해 치환과 indel을 일관되게 처리합니다([Benegas et al. 2025b](https://doi.org/10.1016/j.tig.2024.11.013); **그림12-6**). 또 다른 제로샷 판독 방식은 reference allele과 alternate allele 서열의 임베딩 벡터를 내적(dot product)이나 코사인 거리(cosine distance)로 비교하는 것입니다. 학습 중 변이 레이블을 전혀 보지 않은 NT-2.5B-multi는 ClinVar 병원성(pathogenicity) 분류에서 ROC 곡선 아래 면적(area under the receiver operating characteristic curve, AUROC) 0.80, 발현 QTL(expression quantitative trait locus, eQTL)과 메틸화 QTL(methylation QTL, meQTL)에서 내적 점수 각각 0.73과 0.71, *MST1R* 스플라이싱 변이에서 토큰 확률 기반 Pearson 상관계수(Pearson correlation coefficient) 0.44를 달성했습니다. 주석이 달린 스플라이스 접합부로 파인튜닝하면 NT-2.5B-multi는 전장 genome 스플라이싱 정밀도–재현율 곡선 아래 면적(area under the precision-recall curve, AUPRC) 0.98에 도달해 SpliceAI-10k와 대등해집니다([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)). 따라서 제로샷 점수는 신속한 탐색적 선별, 후성유전체 레이블이 없는 비모델 생물종, 실험 전 우선순위 지정에 가장 적합하며 중요한 임상적 판단에 사용되는 점수 산정에는 여전히 파인튜닝, 진화적 MSA 조건화(14장) 또는 과제 특화 지도학습 예측 모델(10장)이 유리합니다. 결합 부위(binding site)가 몇 개만 확인된 미규명 전사인자처럼 5에서 100개의 레이블 예시가 있을 때는 세 가지 기제가 퓨샷 전이를 뒷받침합니다. 드롭아웃(dropout), 가중치 감쇠(weight decay), 조기 종료(early stopping)로 과적합을 강하게 억제하는 규제(regularization) 파인튜닝이나 PEFT, 고정된 백본의 임베딩 공간에서 거리 또는 유사도 척도를 이용한 검색(metric-based similarity search), 그리고 HyenaDNA에서 시연된 소프트 프롬프팅(soft-prompting)이나 k-샷 문맥 내 적응(in-context adaptation)이 그것입니다([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)). 52개 유전체 과제에 걸친 약 10,000회의 광범위한 파인튜닝 실험은 소수 레이블 이득이 실재하되 아키텍처에 크게 의존한다는 점을 보여 주었습니다. 학습 레이블의 1%만 사용할 수 있을 때 서브워드 토큰화(subword tokenization) 유전체 트랜스포머는 사전학습으로 매슈 상관계수(Matthews correlation coefficient, MCC)를 약 +0.25 끌어올린 반면 문자 단위 토큰화(character-level tokenization) 모델은 같은 데이터가 부족한 조건에서 거의 0이거나 음의 전이(negative transfer)를 보였습니다([Vishniakov et al. 2026](https://doi.org/10.1101/2024.12.18.628606), preprint). 그러므로 임베딩 유사도 검색은 손쉬운 탐색 선별 도구가 되지만 임베딩 공간에서 높은 순위에 오른 후보 부위라도 여전히 motif 확인과 실험 검증을 거쳐야 합니다.

![염기 하나를 가린 서열과 두 확률의 로그값, 그리고 왼쪽에서 오른쪽으로 각각 읽는 기준 서열과 더 짧은 서열](../assets/figures/ch12_fig06_scoring_without_labels.png)

**그림 12-6. 레이블 없이 변이를 점수화하는 두 방법.** (a) 치환이면 마스크드 모델이 그 위치를 가리고 한 번의 순전파로 각 염기의 확률을 냅니다. 점수는 두 확률의 로그값 차이입니다. (b) 결실(산호색 테두리)은 길이를 바꾸므로 인과적 모델이 두 서열을 따로 한 번씩 왼쪽에서 오른쪽으로 읽습니다. 막대가 길수록 그 염기의 확률이 낮습니다. 점수는 두 서열의 합을 비교한 값입니다. 서열과 값은 예시입니다.

아래 애니메이션은 전사인자 CTCF에 대해 이 검색을 실행합니다. 알려진 결합 부위 열 개를 가중치가 고정된 모델에 통과시키면 각각 하나의 벡터가 됩니다. 이어서 열 개 벡터의 평균을 genome 서열의 모든 19 bp 서열 구간과 비교해 가장 가까운 구간부터 나열합니다. 서열은 모의 생성된 것이며 벡터 역시 논문으로 발표된 실제 모델이 아니라 설명을 위한 소규모 예시 모델에서 얻은 것입니다. 낮은 순위에서도 실제 결합 부위가 아닌 구간이 꽤 높은 점수를 받을 수 있으며 이는 상위 계산 후보에도 실험 검증이 여전히 필요한 이유를 보여 줍니다.

<iframe src="../assets/animations/ten-sites-search.html?v=2" title="알려진 결합 부위 열 개로부터 새로운 결합 부위 찾기" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![알려진 결합 부위 열 개로부터 새로운 결합 부위 찾기](../assets/animations/ten-sites-search.png)

</iframe>

---

## 표준화 벤치마크, 사전학습 검증 및 단백질 모델 비교

### 표준화 유전체 파운데이션 모델 벤치마크

자기회귀 모델이 실제 다음 토큰에 부여한 확률의 음의 로그값을 구하고 그 평균에 지수 함수를 적용하면 퍼플렉서티(perplexity)가 됩니다. 양쪽 문맥으로 가린 토큰을 복원하는 모델에서는 가린 토큰의 손실이나 각 위치를 차례로 가려 구한 의사 퍼플렉서티(pseudo-perplexity)를 쓸 수 있습니다. 토큰화 방법이나 평가 방법이 다르면 이 수치만으로 어느 모델이 생물학적 과제를 더 잘 수행하는지 알 수 없습니다([Salazar et al. 2019](https://doi.org/10.48550/arxiv.1910.14659)). Genomic Benchmarks는 인간과 모델 생물 조절 영역에 걸쳐 200에서 4,776 bp 길이의 균형 잡힌 서열 분류 과제 8개를 모았습니다([Grešová et al. 2023](https://doi.org/10.1186/s12863-023-01123-8)). **Genome Understanding Evaluation**(GUE)은 70에서 1,000 bp 서열 구간의 7개 과제 계열에 걸친 28개 데이터셋으로 평가를 확장했고 GUE+는 서열 구간을 10 kb까지 넓혔습니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). NT 18과제 벤치마크는 학습에서 제외한(held-out) 20번과 21번 염색체를 이용해 인핸서, 히스톤 표지(histone mark), 프로모터, 스플라이스 부위를 평가했습니다([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)). 짧은 서열 구간의 분류를 넘어 **BEND**(Benchmarking DNA Language Models)는 고정된 백본에서 추출한 임베딩을 2층 CNN 헤드에 통과시켜 512 bp에서 100 kb에 이르는 생물학적으로 현실적인 인간 과제 7개를 평가했습니다(**그림12-7a**). 사전학습된 DNA 언어 모델은 chromatin accessibility(DNABERT AUROC 0.85 대 Basset 0.85), 히스톤 변형(histone modification, 0.74 대 0.72), CpG 메틸화(CpG methylation, 0.92 대 0.93)에서 지도학습 CNN인 Basset과 대등했으나 원거리 인핸서(distal enhancer) 주석에는 실패했고 유전자 예측(gene finding)에서는 전통적 은닉 마르코프 모델(hidden Markov model)인 AUGUSTUS에 뒤처졌습니다([Marin et al. 2024](https://doi.org/10.48550/arxiv.2311.12570)). ENCODE 후보 *cis*-조절 요소(candidate *cis*-regulatory element, cCRE) 230만 개와 HOCOMOCO motif 1,443개에 걸쳐 조절 기전의 변화에 대한 민감도를 평가한 **DART-Eval**은 접근성 QTL에서 allele을 바꾸었을 때 나타나는 변이 효과를 예측하는 counterfactual 평가에서 큰 격차를 드러냈습니다(**그림12-7b**). 파인튜닝 뒤에도 DNA 언어 모델은 지도학습 기반 국소 염색질 모델 ChromBPNet에 크게 뒤져 아프리카 ancestry caQTL Pearson *r*에서 Caduceus 0.471, NT-v2 0.459, DNABERT-2 0.390, HyenaDNA 0.389에 그친 반면 ChromBPNet은 0.671을 기록했고 요루바(Yoruban) dsQTL Pearson *r*에서도 NT-v2 0.557, Caduceus 0.513, DNABERT-2 0.500, HyenaDNA 0.358 대비 ChromBPNet이 0.738을 기록했습니다([Patel et al. 2024](https://doi.org/10.52202/079017-1981), NeurIPS). Genomics Long-Range Benchmark(LRB)에서도 마찬가지로 지도학습 모델 Enformer가 AUC 0.755에 도달한 데 비해 NT-50M은 0.718(12 kb)과 0.742(192 kb)에 머물렀습니다([Kao et al. 2024](https://openreview.net/forum?id=Cdc90HKs1I), preprint). 이러한 평가 모음들은 광범위한 염색질 분류 성능이 대등하다고 해서 allele 변화에 따른 조절 효과를 정확하게 점수화하는 perturbation 평가가 보장되지는 않는다는 점을 보여 줍니다. 염색체 하나를 통째로 시험용으로 떼어 두어도 다른 염색체에 비슷한 서열이 있을 수 있습니다. 낯선 서열군에서 모델을 평가하려면 훈련 집합과 시험 집합 사이의 서열 유사도를 확인하고 서로 가까운 서열을 같은 집합에 넣습니다([Whalen et al. 2021](https://doi.org/10.1038/s41576-021-00434-9)).

![거의 겹치는 세 영역 과제의 AUROC 점과, 두 기증자 집단에서 ChromBPNet이 가장 높은 다섯 모델의 Pearson r 막대](../assets/figures/ch12_fig07_regions_and_alleles.png)

**그림 12-7. 영역에서는 비슷해도 allele에서는 달라지는 모델.** (a) BEND입니다. 가중치를 고정한 DNA 언어 모델은 레이블로 학습한 신경망 Basset과 세 종류의 영역에서 비슷합니다. 위에서부터 열린 염색질, 히스톤 표지, CpG 메틸화입니다. 축은 0.5에서 시작합니다. (b) DART-Eval입니다. 열린 염색질에 미치는 변이 효과의 예측값과 측정값의 상관이며 남색은 파인튜닝한 DNA 언어 모델, 청록색은 ChromBPNet입니다. 두 자료는 아프리카 ancestry 기증자의 caQTL과 요루바 기증자의 dsQTL입니다. 자료: [Marin et al. 2024](https://doi.org/10.48550/arxiv.2311.12570), [Patel et al. 2024](https://doi.org/10.52202/079017-1981).

### 사전학습 대 무작위 초기화 검증

2025년부터 2026년 사이에 수행된 네 건의 독립적인 ablation study(모델 구성 요소나 사전학습 유무의 기여도를 평가하는 실험)는 자기지도 DNA 사전학습이 실제로 같은 아키텍처나 경량 지도학습 비교 기준 모델(baseline)을 무작위 가중치에서 학습하는 것보다 downstream 과제 성능을 개선하는지 직접 검증했습니다(**그림12-8**). lentiMPRA 조절 활성(regulatory activity) 분석을 평가한 연구([Tang et al. 2025](https://doi.org/10.1186/s13059-025-03674-8))에서는 가중치가 고정된 유전체 언어 모델이 대체로 단순 원-핫(one-hot) CNN이나 ResNet 기준 모델보다 낮은 성능을 보이며 Sei와 Enformer 같은 지도학습 기반 다중 트랙 예측기에 뒤처지고 전체 파인튜닝을 해야 ResNet과 비슷한 수준에 도달했습니다. 28개 GUE 데이터셋에서 사전학습 체크포인트와 동일한 아키텍처를 무작위 초기화한 모델을 비교한 연구([Karpinsky et al. 2026](https://doi.org/10.48550/arxiv.2606.30140), preprint)에서는 아키텍처에 따른 분기가 드러났습니다. 사전학습을 제거하면 서브워드 트랜스포머 DNABERT-2(117M)는 치명적 타격을 입어 평균 GUE MCC × 100이 사전학습 66.88에서 무작위 초기화 45.97로 −20.91점 급락했고(인간 전사인자 결합은 70.11에서 32.88로 붕괴) 반면 합성곱 아키텍처는 사전학습 이득을 전혀 보이지 않았습니다(ConvNova 사전학습 61.08 대 무작위 61.30, U-Net 57.45 대 57.93). 트랜스포머의 강한 사전학습 의존성과 일치하게 ModernGENA는 NT-18 평균 MCC가 무작위 초기화 0.420에서 척추동물 사전학습 후 0.671로 상승했다고 보고했습니다([Aspidova et al. 2026](https://doi.org/10.64898/2026.04.21.719816), preprint). 52개 과제에 걸친 약 10,000회의 파인튜닝 실행을 분석한 결과([Vishniakov et al. 2026](https://doi.org/10.1101/2024.12.18.628606))에서도 사전학습 이득은 벤치마크 평균 2–3%에 불과하며 토큰화에 크게 좌우된다는 점이 확인되었습니다. NT-500M은 사전학습으로 +0.242 MCC를 얻은 반면 GUE에서는 무작위 초기화된 Caduceus-8M이 오히려 사전학습된 Caduceus를 0.114 MCC 앞질렀습니다(순 사전학습 효과 −0.114). 23개 과제로 구성된 LingoDNABench에서도 23개 중 15개 과제에서 비-gLM 비교 기준 모델이 유전체 언어 모델을 5% 이상 앞섰습니다([Liang et al. 2026](https://doi.org/10.64898/2026.04.13.715198), preprint). 이러한 검증 결과는 자기지도 DNA 사전학습이 높은 표현 능력을 갖는 서브워드 트랜스포머와 레이블이 부족한 학습 조건에서는 실질적 가치가 크지만 풍부한 레이블 분석 데이터가 있을 때는 소형 CNN과 지도학습 기반 기능 모델이 여전히 강력한 기준 모델임을 보여 줍니다. 따라서 동일한 아키텍처를 무작위 초기화한 모델과 단순 CNN 기준 모델 점검은 유전체 파운데이션 모델 평가의 필수적인 대조 실험이 되었습니다.

![무작위 출발에서 사전학습으로 갈 때 DNABERT-2는 가파르게 오르고 ConvNova와 U-Net은 그대로인 선, 그리고 부호가 반대인 막대 두 개](../assets/figures/ch12_fig08_pretrained_or_random.png)

**그림 12-8. 사전학습이 돕는 구조와 돕지 못하는 구조.** (a) 같은 구조를 무작위 가중치에서 학습했을 때(Random start)와 사전학습한 뒤(Pretrained)의 GUE 28개 데이터셋 평균 점수입니다. 축은 40에서 시작합니다. (b) 다른 연구에서 사전학습 뒤 GUE의 MCC가 달라진 정도입니다. 이 축에는 100을 곱하지 않았습니다. 자료: [Karpinsky et al. 2026](https://doi.org/10.48550/arxiv.2606.30140) (preprint), [Vishniakov et al. 2026](https://doi.org/10.1101/2024.12.18.628606).

### 단백질 대 진핵생물 DNA 파운데이션 모델

DNA 파운데이션 모델을 단백질 파운데이션 모델과 비교하면 두 분자에서 스케일링 법칙(scaling law)이 왜 다르게 작동하는지 분명해집니다(**그림12-9**). 단백질 서열에서는 대다수 아미노산 잔기(amino acid residue)가 3차원 단백질 접힘(protein folding), 중심부 안정성, 활성 부위(active site) 화학 반응을 유지하기 위한 강한 정화 선택(purifying selection) 아래 놓여 있어 마스크드 언어 모델에 밀도 높은 진화적 공변이(evolutionary co-variation) 신호를 제공합니다. 반면 진핵생물 genome에서는 인간 염기 중 통계적으로 유의한 evolutionary constraint를 받는 비율이 약 3.3%에 불과하고 약 50%가 반복 서열로 이루어져 있어 정렬되지 않은 전장 genome 서열로 사전학습할 때는 유효한 진화적 신호에 비해 잡음이 많아 신호 대 잡음비(signal-to-noise)에 근본적인 한계가 생깁니다([Benegas et al. 2025b](https://doi.org/10.1016/j.tig.2024.11.013)). 이 생물학적 대조가 단백질과 DNA 파운데이션 모델의 서로 다른 발전 궤적을 설명합니다. AlphaFold2는 실험적으로 규명되어 PDB에 등록된 단백질 구조를 이용해 end-to-end 기하 손실(geometric loss) 함수인 FAPE(frame-aligned point error)로 지도학습을 수행하고 여기에 보조 마스크 MSA 손실과 355,993개 예측 Uniclust 구조에 대한 자기 증류(self-distillation)를 결합해 고정밀 단백질 구조 예측을 해결했습니다([Jumper et al. 2021](https://doi.org/10.1038/s41586-021-03819-2)). 이는 순수 자기지도 MSA 사전학습과는 구별되는 지도 및 증류 혼합 설계입니다. 이어 순수 자기지도 단백질 언어 모델들은 명시적 구조 레이블 없이도 뚜렷한 멱법칙 스케일링(power-law scaling)을 입증했습니다. UniRef50으로 사전학습한 **ESM-2**(매개변수 8M에서 15B)는 마스크 퍼플렉서티를 8M 매개변수의 10.45에서 15B의 6.37까지 매끄럽게 낮추어 단일 서열 ESMFold가 CAMEO TM-점수 0.83(MSA 기반 AlphaFold2는 0.88)에 도달하고 6.17억 개가 넘는 메타유전체 유래 단백질(metagenomic protein) 구조를 예측할 수 있게 했습니다([Lin et al. 2023](https://doi.org/10.1126/science.ade2574)). 이 모델링 접근을 서열, 구조, 기능 토큰 전반으로 확장한 **ESM3**(27.8억 단백질로 학습한 매개변수 1.4B, 7B, 98B)는 98B 매개변수에서 CAMEO LDDT를 0.880(ESMFold는 0.861)으로 끌어올리고 기능성 형광 단백질 `esmGFP`를 생성했으며 이 단백질은 가장 가까운 자연 주형 `tagRFP`와 서열 동일성(sequence identity)이 58%에 불과합니다([Hayes et al. 2025](https://doi.org/10.1126/science.ads0018)). 인간 DNA에서 이에 견줄 진화적 신호 밀도를 확보하려면 다종 MSA 조건화(14장의 GPN-MSA와 GPN-Star)나 여러 도메인을 포괄하는 방대한 학습 데이터와 지도 후학습(supervised post-training)의 결합(15장의 NTv3와 16장의 Evo 2)이 필요했습니다.

![1,000칸 가운데 33칸을 표시한 판, 500칸을 표시한 판, 그리고 20칸 가운데 10.45칸과 6.37칸을 채운 줄](../assets/figures/ch12_fig09_signal_in_dna_and_protein.png)

**그림 12-9. 대부분 제약의 흔적이 없는 인간 DNA.** (a, b) 각 판은 인간 genome의 염기 1,000개를 나타냅니다. 첫째 판은 evolutionary constraint를 받는 비율을, 둘째 판은 반복 서열의 비율을 표시했습니다. 칸의 위치에는 의미가 없으며 두 비율이 얼마나 겹치는지는 나타내지 않습니다. (c) 두 크기의 단백질 모델 ESM-2의 퍼플렉서티입니다. 같은 불확실성을 남기는, 확률이 똑같은 아미노산의 수를 뜻합니다. 자료: [Benegas et al. 2025b](https://doi.org/10.1016/j.tig.2024.11.013), [Lin et al. 2023](https://doi.org/10.1126/science.ade2574).

---

## 종간 전이, 도메인 적응 및 실제 모델 선택

다종 사전학습을 거친 유전체 파운데이션 모델은 인간이나 생쥐처럼 집중 연구된 생물종의 조절 지식을 기능 유전체 데이터(functional genomics data)가 부족한 종으로 전이할 수 있습니다. GENA-LM에서 인간 서열만으로 파인튜닝한 프로모터 분류기는 마카크, 생쥐, 랫드, 개에서 약 0.95, 닭과 제브라피시에서 약 0.85, 초파리와 선충에서 약 0.70의 F1 점수를 기록했습니다(**그림12-10**; [Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310)). SegmentNT는 14가지 유전체 요소(genomic element)를 염기 하나씩 주석화합니다. 저자들은 사람 유전체 주석(annotation)만으로 미세 조정(fine-tuning)한 모델과 여러 종의 주석으로 미세 조정한 모델을 비교했습니다. 미세 조정에서 제외한 동물 10종에서 유전자 구성 요소를 얼마나 잘 찾았는지 매튜스 상관계수(Matthews correlation coefficient, MCC)로 평가했습니다. MCC가 1이면 예측과 정답이 완전히 일치하고 0이면 둘 사이에 상관이 없습니다. 사람과 가까운 6종의 평균 MCC는 사람 주석만 쓴 경우 0.62이고 여러 종 주석을 쓴 경우 0.64였으며 먼 4종에서는 각각 0.49와 0.57이었습니다([de Almeida et al. 2025](https://doi.org/10.1038/s41592-025-02881-2)). 진균에서는 806종으로 사전학습한 SpeciesLM이 서열 상동성(sequence homology)이 명확하지 않은 구간에서도 학습에서 제외한 *Saccharomyces cerevisiae* 조절 요소로 일반화했고([Karollus et al. 2024](https://doi.org/10.1186/s13059-024-03221-x)) 진핵생물 전반에서 Evo 2는 학습에서 제외한 8개 생물종의 엑손(exon) 분류에서 AUROC 0.91–0.99에 도달했습니다([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). 전이는 서로 다른 집단, 조직 또는 실험 조건에도 적용될 수 있습니다. **도메인 이동**(domain shift)은 사용 시점의 자료 분포가 학습 자료의 분포와 다른 상태를 말합니다. 예를 들어 벌크 조직(bulk tissue)만으로 학습한 모델을 단일세포(single cell)에 적용하면 많은 유전자의 관측값이 0으로 기록됩니다. 이때 확률 보정(probability calibration)과 재현율(recall)이 달라질 수 있습니다. 사용하기 전에 목표 환경의 독립된 시료에서 두 가지를 모두 확인해야 합니다.

![포유류에서 약 0.95, 닭과 제브라피시에서 약 0.85, 초파리와 선충에서 약 0.70인 점수와 가까운 종과 먼 종의 점 쌍](../assets/figures/ch12_fig10_transfer_across_species.png)

**그림 12-10. 사람에서 먼 종일수록 낮아지는 점수.** (a) 인간 프로모터만 학습한 GENA-LM 분류기를 마카크, 생쥐, 랫드, 개(포유류, 개는 그리지 않았습니다)와 다른 동물 네 종에서 시험한 결과입니다. 값은 근삿값이며 축은 0.6에서 시작합니다. (b) 인간 주석으로 파인튜닝한 SegmentNT(연한 청록색)와 여러 종의 주석으로 파인튜닝한 SegmentNT(청록색)를 파인튜닝에서 제외한 동물 열 종에서 시험한 결과입니다. 위는 가까운 여섯 종, 아래는 먼 네 종입니다. 여러 종의 주석은 먼 종에서 더 큰 도움이 됩니다. 축은 0.4에서 시작합니다. 자료: [Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310), [de Almeida et al. 2025](https://doi.org/10.1038/s41592-025-02881-2).

유전체 파운데이션 모델을 적용할지 경량 지도학습 모델을 처음부터 학습할지는 레이블 데이터 양, 예측에 필요한 서열 정보의 국소성(task localization), 서열 문맥 길이, 연산 비용 대비 효용(compute economics)에 달려 있습니다. 최첨단 다종 DNA 모델의 사전학습에는 클라우드 연산 비용이 미화 500,000달러를 넘을 수 있는 반면 공개 체크포인트 파인튜닝이나 표적 CNN 학습은 미화 1,000달러 이하로 가능합니다. 따라서 파운데이션 모델은 레이블 학습 데이터가 부족하거나(수천 개 미만 또는 1%의 레이블이 부족한 학습 조건) 관련 분석법이나 연구가 부족한 종으로 적응하거나 실제 생물학적 실험을 통한 검증(wet-lab validation) 전에 신속한 제로샷 선별을 수행할 때 가장 뚜렷한 효용을 냅니다. 반대로 고품질 세포 유형 특이적 기능 트랙(cell-type-specific functional track)이 수만 개 이미 존재하거나 정량적 염색질 QTL과 원거리 발현(distal expression)을 예측할 때는 과제 특화 지도학습 CNN, ResNet, ChromBPNet, Enformer, Borzoi, AlphaGenome이 비지도 DNA 언어 모델을 자주 앞섭니다([Patel et al. 2024](https://doi.org/10.52202/079017-1981), [Tang et al. 2025](https://doi.org/10.1186/s13059-025-03674-8), [Liang et al. 2026](https://doi.org/10.64898/2026.04.13.715198)). 파운데이션 체크포인트를 파인튜닝할 때 엄밀한 분석 기준은 역상보 서열 증강, 상동 서열 유출 위험을 줄이는 염색체 단위로 분리한 학습, 검증, 테스트 데이터셋 분할, 낮은 학습률과 가중치 감쇠 및 조기 종료, 그리고 다수 과제 적용 시 PEFT 어댑터(LoRA 또는 IA³) 사용을 결합하는 것입니다. 프로빙 실험에서는 최종 층이 최선이라는 기본 가정을 피하고 조절 신호가 자주 정점을 이루는 중간 트랜스포머 층들을 체계적으로 점검해야 합니다([Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z), [Datta et al. 2026](https://doi.org/10.48550/arxiv.2608.05329)). 예측 해석에는 모델이 서열 조성에 따른 교란 요인(compositional confounder)이 아니라 진정한 생물학적 motif에 의존하는지 검증하기 위해 *in silico* mutagenesis(ISM), 기울기 기여도 분석(gradient attribution), 어텐션 점검, 선형 프로빙 분류기, 희소 오토인코더(sparse autoencoder, 16장에서 검토)를 병행하며 집단 규모 인간 전장 genome으로 학습한 공개 가중치 모델은 특정 개인에게 고유한 haplotype(private haplotype)이나 연구 참여자가 보유한 희귀 변이를 암기하지 않았는지 검증하는 절차도 필요합니다. 짧은 트랜스포머 문맥 길이, ancestry 및 생물종 대표성 편향(representation bias), 진핵생물 DNA의 희소한 evolutionary constraint, 희귀 structural variant에 대한 제한된 제로샷 민감도, 서열 통계와 세포 상태 조절 사이의 간극 같은 남은 병목들은 14장의 인코더 기반 DNA 언어 모델(DNABERT, DNABERT-2, Nucleotide Transformer v1/v2, GROVER, GENA-LM, GPN-MSA, GPN-Star), 15장의 다중 해상도 U-Net 하이브리드(SegmentNT, AlphaGenome, NTv3), 16장의 Mb 규모 sub-quadratic(이차 미만의 연산 복잡도를 갖는) 아키텍처(HyenaDNA, Mamba, Caduceus, Evo 1, Evo 2)의 발전 동력이 됩니다.
