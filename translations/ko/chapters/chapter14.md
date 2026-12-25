# 14장. 차세대 DNA 모델

genome의 구성과 조직 구조는 선형 척도에서 약 10⁶배(여섯 차수)에 걸쳐 펼쳐집니다. 단일 뉴클레오타이드(nucleotide) 수준에서는 point mutation을 다루고 10–20 bp 규모에는 전사인자(transcription factor, TF) 결합 motif(binding motif)가 놓이며 1–10 kb 규모에는 엑손(exon), 스플라이스 부위(splice site), 핵심 프로모터(core promoter)가 분포하고 100 kb는 원거리 인핸서(distal enhancer)와 표적 유전자(target gene)를 연결하며 0.5–2 Mb는 대개 서로 마주 보는 방향의(convergent) CTCF 부위로 경계 지어지는 Mb 규모의 3차원 염색질(chromatin) 상호작용 영역인 **위상 연관 도메인**(topologically associating domain, TAD)을 규정합니다. 13장의 양방향 트랜스포머(transformer) 인코더는 모든 위치 쌍에 대한 dense self-attention이 서열 길이 *L*에 대해 `O(L²)`로 이차 증가하기 때문에 이러한 척도 앞에서 근본적인 수학적 한계에 부딪힙니다. 서열 길이가 10,000 bp(어텐션 쌍 10⁸개)에서 100,000 bp(10¹⁰쌍, float32 기준 어텐션 헤드당 약 40 GB)와 1,000,000 bp(10¹²쌍, float32 기준 어텐션 헤드당 약 4 TB)로 커지면 표준 GPU에서 염기 해상도의 밀집 어텐션(dense attention)은 계산 불가능해집니다. 고속 푸리에 변환(Fast Fourier Transform, FFT)으로 계산하는 long convolution(긴 커널을 사용하는 합성곱, HyenaDNA), 선택적 상태 공간 모델(selective state-space model, selective SSM: Mamba), 양방향 역상보 등변성(reverse-complement equivariance) 상태 공간 블록(Caduceus), 그리고 합성곱과 어텐션을 결합한 멀티 하이브리드(multi-hybrid) 모델(Evo 1, Evo 2, HybriDNA, NTv3) 같은 sub-quadratic 서열 아키텍처(계산 복잡도가 서열 길이의 제곱보다 느리게 증가하는 아키텍처)는 `O(L²)` 장벽을 허물고 단일 염기 해상도로 최대 100만 뉴클레오타이드까지 읽습니다. 서열 길이 확장은 아키텍처 발전 자체만큼이나 결정적인 실증 시험을 제기합니다. Mb 규모의 서열을 이용한 비지도 학습만으로 인핸서–프로모터 연결, eQTL, 3차원 염색질 접힘(chromatin folding)에서 지도학습 기반 sequence-to-function 모델과 대등한 성능을 달성할 수 있는지 묻는 것입니다. DNALONGBENCH, DART-Eval, TraitGym 전반의 통제 벤치마크는 sub-quadratic 서열 연산자(sequence operator)가 반드시 극복해야 하는 계산상의 한계를 제거하지만 세포 유형 특이적 조절을 위해서는 기능 실험 데이터에 기반한 지도학습(functional supervision)과 다종 비교 신호가 여전히 없어서는 안 된다는 점을 보여 줍니다. 인과적(causal, 현재 위치의 예측에 이전 위치의 정보만 사용하는 방식) long convolution, 선택적 상태 공간 점화 연산(recurrence), 양방향 역상보 등변 블록, 후학습(post-training) Mb 하이브리드를 비교하면 각 아키텍처의 검증된 적용 범위와 사전학습(pretraining) 및 기능적 후학습의 결합이 Mb 규모 입력 문맥의 도달 범위와 생물학적 정확도를 어떻게 조화시키는지 분명해집니다.

---

## 이차 어텐션 병목과 유전체 거리 척도

밀집 셀프 어텐션에서는 모든 위치가 다른 모든 위치에 질의하므로 어텐션 헤드(attention head)와 층마다 `L²`개의 쌍별 상호작용이 생깁니다. *BRCA1*과 같은 인간의 대규모 유전자 영역의 100-kb 척도에서 단일 뉴클레오타이드 셀프 어텐션은 쌍별 점수 10¹⁰개(float32 정밀도 기준 어텐션 헤드당 약 40 GB)를 요구하고 1 Mb에서는 10¹²쌍(헤드당 약 4 TB)을 요구하며 인간 21번 염색체(약 4,600만 bp) 전체에는 2.1 × 10¹⁵쌍(헤드당 약 8.5페타바이트)이 필요해 현행 가속기 메모리를 아득히 넘어섭니다. 그럼에도 생물학적 조절은 수백 kb에서 1 Mb 전체를 일상적으로 가로지릅니다. *LMBR1*의 5번 인트론(intron) 내부에 위치한 대표적 *SHH* 사지 인핸서(ZRS)는 인간에서 약 1 Mb, 생쥐에서 약 848 kb 떨어진 *SHH* 전사를 조절하며([Lettice et al. 2003, Human Molecular Genetics](https://doi.org/10.1093/hmg/ddg180); [Bower et al. 2025, Nature](https://doi.org/10.1038/s41586-025-09221-6)) *MYC*와 *SOX9*을 조절하는 원거리 조절 영역(distal regulatory domain)은 0.2에서 1.8 Mb에 걸쳐 있습니다([Zhou 2022, Nature Genetics](https://doi.org/10.1038/s41588-022-01065-4)). 각 locus의 생물학적 특성을 면밀히 살펴보는 것은 인핸서와 표적 유전자 사이의 거리를 과대평가하지 않기 위해서도 중요합니다. 대표적인 *IRF6* 구순열 인핸서 MCS9.7은 *IRF6* 상류 약 9.7에서 22 kb로 훨씬 가까이 놓여 있으며 실험적으로 검증된 원인 변이(causal variant) `rs11119348`은 −10 kb, `rs661849`는 −22 kb 위치에 있습니다([Kumari et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-61734-w)). 원거리 인핸서 외에도 kb에서 Mb 규모에 걸친 결실(deletion), 중복(duplication), inversion 같은 structural variant, 여러 변이를 포함하는 haplotype(동일한 염색체 카피에 함께 존재하는 allele 또는 변이의 조합), 긴 인트론은 넓은 입력 문맥 구간에 걸친 연속 서열 보존을 필요로 합니다. 희소 국소–전역 어텐션(sparse local-plus-global attention: Longformer와 BigBird), 중첩 슬라이딩 윈도우(overlapping sliding window), 저해상도 bin pooling 같은 초기 트랜스포머 우회책은 임의의 서열 구간 경계를 만들거나 전역 혼합 전에 미세한 뉴클레오타이드 정보를 압축해 버렸습니다. 따라서 100 kb에서 1 Mb 구간에서 단일 뉴클레오타이드 접근성을 지키며 이차 메모리 한계를 넘으려면 밀집 쌍별 어텐션을 계산 비용이 `O(L log L)`이나 `O(L)`로 증가하는 sub-quadratic 서열 연산자로 바꾸어야 했습니다.

<iframe src="../assets/animations/attention-cost.html" title="모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교" loading="lazy" style="display:block;width:100%;height:540px;margin:1.5em 0 1em;border:0">

![모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교](../assets/animations/attention-cost.png)

</iframe>

이 애니메이션은 작업량을 직접 셉니다. 왼쪽에서 작은 사각형 하나는 두 염기 사이의 비교 한 번을 뜻하므로 *n*개 염기 서열은 *n* × *n* 정사각형을 채웁니다. 오른쪽에서 상태를 유지하는 모델은 서열을 한 번 읽으며 *n*번 상태를 갱신합니다. 서열 길이가 두 배가 될 때마다 정사각형은 네 배 많은 비교가 필요하지만 단일 통과는 두 배의 갱신만 필요합니다. 여기서는 단계 수만 비교하며 한 단계의 실제 연산 비용은 모델마다 다릅니다.

<iframe src="../assets/interactive/ch14-receptive-field.html" title="1 kb에서 1 Mb까지 유전체 입력 문맥 구간과 밀집 어텐션 메모리를 살피는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:734px;margin:1.5em 0 1em;border:0">

![1-Mb genome 영역에서 단일 헤드 float32 밀집 어텐션의 정확한 메모리 사용량과 개념적 도달 거리를 표시하는 대화형 유전체 입력 문맥 구간 탐색기](../assets/interactive/ch14-receptive-field.png)

</iframe>

유전체 입력 문맥 구간을 1 kb에서 1 Mb로 넓히면 원거리 인핸서와 CTCF TAD 경계가 시야에 들어오는 동시에 단일 헤드 float32 밀집 어텐션 메모리는 1 kb의 4 MB에서 100 kb의 40 GB, 1 Mb의 4 TB로 급증합니다. 서열상 거리의 포괄 범위만으로 기능 벤치마크 정확도가 곧바로 보장되지는 않으며 DNALONGBENCH에서는 다섯 가지 장거리 과제 모두에서 지도학습 기반 sequence-to-function 모델이 파인튜닝(fine-tuning)된 긴 문맥(long-context) DNA 파운데이션 모델(foundation model: HyenaDNA와 Caduceus)을 여전히 앞섭니다(**그림14-2a**).

---

## HyenaDNA: Mb 규모의 causal long convolution 모델링

최대 1 Mb까지 합성곱 필터를 다층 퍼셉트론(multilayer perceptron, MLP)으로 암묵적으로 매개변수화한 long convolution과 순차 게이팅(gating)을 사용하는 causal(디코더 전용, decoder-only) 단일 뉴클레오타이드 DNA 모델인 **HyenaDNA**는 일반 서열 모델링에서 제안된 Hyena 연산자를([Poli et al. 2023, ICML](https://arxiv.org/abs/2302.10866)) 인간 참조 DNA에 적용해 밀집 이차 셀프 어텐션을 대체했습니다([Nguyen et al. 2023, NeurIPS](https://arxiv.org/abs/2306.15794); **그림14-1a**). HyenaDNA는 엄격한 단방향 모델로 인간 reference genome에서 다음 뉴클레오타이드 예측으로 사전학습되었으며 매개변수 0.4M에서 6.6M 규모의 체크포인트(checkpoint)와 최대 1 Mb(1,048,576 bp) 입력 문맥 구간(context window)을 제공합니다. 이 방향성은 의도적인 실증 검증의 결과입니다. HyenaDNA 원 논문의 ablation study(구성 요소나 조건의 기여도를 평가하는 실험)에서 양방향 변형을 시험한 결과 8개 데이터셋 중 7개에서 인과적 다음 염기 사전학습보다 정확도가 떨어졌습니다(Nguyen et al. 2023). 각 Hyena 블록 내부에서 입력 서열 *X*는 데이터 의존적 스트림으로 선형 투영(linear projection)된 뒤 위치 인덱스에 대한 소형 다층 퍼셉트론이 필터 `γ_θ(t)`를 암묵적으로 매개변수화하는 인과적 long convolution을 통해 순차적으로 혼합되어 2차 점화식(order-2 recurrence) `v * Conv(x_k * Conv(x_q))`를 이룹니다(여기서 `*`는 원소별 곱셈인 element-wise multiplication 기반 게이팅; Nguyen et al. 2023). 서열 영역 합성곱을 주파수 영역 곱셈으로 바꿔 `O(L log L)` 시간에 계산하는 알고리즘인 **고속 푸리에 변환**(Fast Fourier Transform, FFT)으로 길이 *L*의 합성곱을 계산하면 합성곱당 `O(L log₂ L)`(여러 차수에 걸친 분해에서는 `O(L log² L)`, 고정 차수에서는 `O(L log L)`)의 비용만 들어 1-Mb 층의 연산량을 10¹²쌍 어텐션에서 수천만 회 FFT 연산으로 줄입니다. `L × L` 어텐션 행렬을 메모리에 명시적으로 생성하지 않으므로 HyenaDNA는 1-Mb 서열 길이에서 2층 밀집 트랜스포머보다 최대 160배 빠르게 학습합니다(Nguyen et al. 2023). k-mer나 BPE 병합 없이 단일 뉴클레오타이드 토큰화(tokenization)를 유지함으로써 Mb 입력 문맥 구간 전체에서 정확한 SNV 경계를 보존합니다. downstream task 평가에서 이 긴 causal 문맥 구간은 종 분류, 염색질 벤치마크, 그리고 LINE, SINE, tandem repeat 등 반복 요소(repetitive element)의 Mb 규모 분포와 배열 구조에서 경량 soft prompting과 k-shot adaptation을 가능하게 했습니다.

> **[선택 심화: 수학]**
>
> *고속 푸리에 변환과 합성곱 정리(Fast Fourier Transform and the Convolution Theorem)*
>
> 길이 *K*의 합성곱 필터 *H*를 길이 *L*의 DNA 서열 *X*에 직접 밀며 적용하면 `O(L × K)`회의 곱셈–덧셈 연산이 필요해 다시 `O(L²)`로 돌아갑니다(필터가 서열 전체를 덮어 `K ≈ L`인 경우). 합성곱 정리는 서열 영역의 선형 합성곱을 주파수 영역의 원소별 곱셈 `*`과 등가로 연결합니다.
>
> `Conv(X, H) = IFFT(FFT(X) * FFT(H))`
>
> 정방향 FFT 계산은 `O(L log₂ L)`, 주파수 영역 원소별 곱셈은 `O(L)`, 역방향 IFFT는 `O(L log₂ L)`의 비용이 듭니다. *L* = 1,000,000 bp에서 `L × log₂(L)`은 약 2 × 10⁷회 연산에 불과해 이차 어텐션의 10¹²회 쌍별 비교와 대비되며 `L × L` 행렬을 명시적으로 생성하지 않고도 Mb 서열 전반의 전역 수용장(receptive field)을 구현합니다.

---

## 선택적 상태 공간 모델: S4, Mamba 및 Caduceus

### 구조화 및 선택적 상태 공간 모델(S4와 Mamba)

**상태 공간 모델**(state-space model, SSM)은 고정 크기의 압축된 은닉 상태(hidden state) `h(t)`를 유지하며 임의의 서열 길이에 걸쳐 선형 시간 `O(L)`로 진화하는 순환 시스템으로 서열 처리를 정식화합니다. 구조화 상태 공간(Structured State-Space, S4) 계열에서는 HiPPO 이론으로 초기화한 고정 구조화 행렬이 `h(t + 1) = A_bar × h(t) + B_bar × x(t)`로 상태를 갱신하고 `y(t) = C × h(t)`를 출력해 장거리 기억을 안정화하지만 모든 뉴클레오타이드에 똑같은 기록 및 감쇠 가중치를 적용합니다. **Mamba**는 입력 투영(input projection) `B(t)`, 출력 투영(output projection) `C(t)`, 이산화(discretization) 단계 크기 `Δ(t)`를 현재 토큰 `x(t)`에 직접 조건화하는 한편 구조화 대각 상태 행렬 `A`는 입력 독립적으로 유지하는(예: 대각 S4D-Real 초기화 `A_n = −(n + 1)`이 `A_bar = exp(Δ(t) × A)`로 이산화에 들어감) 선택적 상태 공간 모델링을 도입했습니다([Gu & Dao 2023, arXiv](https://arxiv.org/abs/2312.00752); **표14-1**).

**표 14-1. Mamba의 상태 공간 매개변수와 유전체 필터링 역할.**

| 상태 공간 매개변수 | 정의 | 입력 의존성 | 유전체 필터링 역할 |
|---|---|---|---|
| `A` | 대각 구조화 상태 행렬(`A_n = −(n + 1)`) | 입력 독립(고정) | 이산화 이전의 기본 기억 감쇠 동역학 제어 |
| `B(t)` | `Linear_B(x(t))` | 입력 의존 | 현재 염기를 은닉 상태 `h(t)`에 기록하는 강도 조절 |
| `C(t)` | `Linear_C(x(t))` | 입력 의존 | 어떤 상태 특성을 출력 `y(t)`로 읽어 낼지 선택 |
| `Δ(t)` | `Softplus(Linear_Δ(x(t)))` | 입력 의존 | 단계 크기(`A_bar = exp(Δ(t)A)`)를 조절해 motif 유지 또는 반복 구간 건너뛰기 |

`B(t)`, `C(t)`, `Δ(t)`가 매 염기에서 서열 내용에 적응하므로 Mamba는 압축된 은닉 상태 안에 유익한 조절 motif(regulatory motif)를 선택적으로 보존하고 그 사이에 위치한 긴 반복 DNA(repetitive DNA) 서열이 은닉 상태에 미치는 영향은 줄입니다. 학습 시 하드웨어 특성을 고려한 parallel scan kernel을, 자기회귀(autoregressive) 생성 시 일정한 메모리 사용량의 점화식 기반 상태 갱신을 사용하는 Mamba는 FlashAttention 트랜스포머 층과 비슷한 활성화 메모리(activation memory, 토큰당 약 16바이트)를 쓰면서 동일 크기 트랜스포머보다 4–5배 높은 추론 처리량(inference throughput)을 달성합니다. 합성 데이터 기반 induction head 평가에서는 최대 100만 토큰(학습 길이의 4,000배)까지 길이 외삽(length extrapolation)이 입증되어 선택적 게이팅이 먼 거리에서도 정밀한 검색 능력을 유지함을 보여 주었습니다. 2²⁰(1 Mb) 서열 길이의 대형 유인원 5종 분류에서도(**그림14-1b**, 왼쪽) 선택적 상태 스케일링은 HyenaDNA를 뚜렷하게 앞섰습니다. 무작위 기준 성능 20.0% 대비 HyenaDNA-1.4M이 54.87%에 그친 데 비해 Mamba-1.4M은 71.67%, Mamba-7M은 81.31%에 도달했습니다(Gu & Dao 2023). 따라서 선택적 SSM은 엄격한 `O(L)` 계산량 증가율과 반복 서열 속에 희소하게 박힌 유전체 신호에 맞춘 서열 정보에 의존하는 필터링을 결합합니다.

<iframe src="../assets/animations/selective-state.html" title="motif, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![motif, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보](../assets/animations/selective-state.png)

</iframe>

애니메이션에서 각 글자의 너비는 상태 갱신 방정식으로 계산했을 때 해당 염기가 여전히 차지하고 있는 상태 비중을 뜻합니다. 모든 염기에 똑같은 기록 강도를 쓰면 반복 서열이 앞선 `GATAAG` motif를 상태에서 밀어냅니다. 기록 강도가 입력에 따라 달라지면 반복 서열은 거의 기록되지 않아 모델이 TATA 박스에 도달할 때도 motif가 그대로 남아 있습니다. 여기 표시된 기록 강도는 학습된 모델의 가중치가 아니라 고정 예시 값입니다.

### Caduceus: 양방향 역상보 등변 DNA 모델링

단방향 모델은 한 가닥에서 5′→3′ 방향으로만 DNA를 읽지만 두 상보 가닥(complementary strand)으로 이루어진 DNA에서 생물학적 조절 서열은 양쪽 가닥 모두에 존재할 수 있으므로 전사인자 motif, 유전자, 인핸서는 정방향 가닥과 역상보 가닥 어느 쪽에 표기되더라도 동일한 생물학적 기능을 나타냅니다. Caduceus는 매개변수 470K에서 7.7M 규모 체크포인트와 최대 문맥 길이 131 kb(131,072 bp)의 단일 뉴클레오타이드 마스크드 언어 모델(masked language model, MLM)에서 양방향성과 DNA 가닥 대칭성을 함께 해결했습니다. 이 131 kb는 1-Mb 모델과 구별되는 검증된 상한이므로 500-kb 결실 같은 대형 structural variant는 서열 구간 분할 없이 한 번에 입력할 수 없습니다([Schiff et al. 2024, ICML](https://arxiv.org/abs/2403.03234); **그림14-1a**). Caduceus는 서열 방향성을 입력 DNA를 뒤집고 상보 치환할 때 모델 표현과 예측이 결정론적이고 대칭적인 사상으로 대응되는 수학적 성질인 **역상보 등변성**(reverse-complement equivariance, RC equivariance)과 분리해 구현합니다. 첫째, **BiMamba** 모듈은 공유 입력 및 출력 투영을 사용해 정방향과 역방향 서열 모두에 Mamba를 적용함으로써 선형 `O(L)` 비용으로 양방향 양측 주변 서열 정보를 통합합니다. 둘째, Caduceus는 두 가지 별개 변형으로 RC 대칭성을 구현합니다. **Caduceus-Ph**(사후 결합, post-hoc conjoining)는 RC 데이터 증강(data augmentation)으로 BiMamba를 학습한 뒤 추론 시 정방향과 역상보 예측을 평균하며 **Caduceus-PS**(매개변수 공유, parameter sharing)는 채널 분할(channel splitting) MambaDNA 블록과 역상보 등변(RC-equivariant) 토큰 임베딩(embedding) 및 언어 모델 헤드 내부에 역상보 등변성을 본래부터 내장해 DNA를 뒤집고 상보 치환하면 은닉 표현이 결정론적으로 치환되도록 합니다(Schiff et al. 2024). Genomic Benchmarks의 5-fold cross-validation에서(**그림14-1b**, 오른쪽) Caduceus는 핵심 조절 과제 전반에 걸쳐 동급 크기의 CNN, HyenaDNA, 단방향 Mamba를 앞섰습니다. Human Enhancers Ensembl은 74.4%(CNN-264K)에서 84.9%(HyenaDNA-436K), 86.2%(Mamba-468K), 89.3%(Caduceus-Ph-470K), 90.0%(Caduceus-PS-470K)로 상승했습니다. 같은 다섯 모델에서 Human Open Chromatin Regions는 69.8%(CNN-264K), 78.3%(HyenaDNA-436K), 81.5%(Mamba-468K), 82.8%(Caduceus-Ph-470K), 81.8%(Caduceus-PS-470K)로 향상되었고 Coding 대 Intergenic 분류는 89.2%(CNN-264K), 90.4%(HyenaDNA-436K), 90.4%(Mamba-468K), 91.5%(Caduceus-Ph-470K), 91.0%(Caduceus-PS-470K)를 기록했습니다(Schiff et al. 2024).

<iframe src="../assets/animations/both-strands.html" title="하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이](../assets/animations/both-strands.png)

</iframe>

애니메이션의 motif는 아래쪽 가닥에 놓여 있습니다. `GATAAG`를 학습한 모델이 위쪽 가닥만 읽으면 이를 `CTTATC`로 지나치지만 같은 분자를 뒤집으면 반응합니다. 양쪽 가닥을 반대 방향으로 읽어 결과를 더하면 DNA가 어느 방향으로 주어지든 motif 위치에서 신호가 나타납니다. 여기 표시된 신호는 학습된 모델 출력 대신 `GATAAG`와의 단순 일치 점수를 쓴 것입니다.

---

## 멀티 하이브리드 유전체 파운데이션 모델: Evo 1, Evo 2, HybriDNA 및 NTv3

순수 합성곱과 순수 상태 공간 점화 연산은 매끄러운 장거리 필터링과 선형 메모리에서 강점을 보이지만 서열 내 위치 간 거리에 관계없이 입력 내용과 연관된 정보를 정밀하게 검색하는 associative recall에서는 정확한 어텐션이 여전히 앞섭니다. 2024년부터 2026년 사이 최신 유전체 모델은 sub-quadratic 연산자와 희소 RoPE 기반 self-attention 층을 번갈아 배치하는 멀티 하이브리드 아키텍처로 수렴했습니다. **Evo 1**은 32블록에 걸쳐 Hyena 29층과 RoPE 기반 self-attention 3층을 결합한(은닉 차원 4,096, 매개변수 7B, 단일 뉴클레오타이드 UTF-8 토큰화) StripedHyena causal 단일 뉴클레오타이드 유전체 하이브리드를 도입해 OpenGenome(원핵생물 뉴클레오타이드 3,000억 개, 2 × 10²² FLOPs에서 학습 토큰 약 3,400억 개)으로 사전학습하고 2단계 RoPE 보간으로 문맥을 131 kb까지 넓혔습니다([Nguyen et al. 2024, Science](https://doi.org/10.1126/science.ado9336)). Evo 1의 제로샷(zero-shot) 우도(likelihood)는 원핵생물 단백질 및 비코딩 RNA를 대상으로 수행한 deep mutational scanning (DMS, 다수의 변이에 대한 기능적 효과를 체계적으로 측정하는 실험) 결과(5S rRNA에서 *r* = 0.64)와 강한 상관을 보였고 프로모터–리보솜 결합 부위(ribosome-binding site) 발현(*r* = 0.41)을 예측했습니다. 58개 미생물 genome의 유전자 필수성(gene essentiality) 평가에서 Evo 1은 43개 genome에서 필수 유전자(essential gene)와 비필수 유전자를 구분했지만(대표 벤치마크 생물에서 AUROC 0.86과 0.81) 사전학습 서열 데이터에 진핵생물이 빠졌기 때문에 인간 단백질 DMS에서는 실패했습니다(Nguyen et al. 2024). **Evo 2**는 StripedHyena 2를 사용해 이 causal 단일 뉴클레오타이드 하이브리드를 세균, 고세균, 진핵생물의 모든 생물 도메인(domain)으로 확장했습니다(**그림14-1a**). 매개변수 7B와 40B 규모에서 세 가지 특화 합성곱 연산자인 단거리 명시적 합성곱(short explicit, SE), 중간 길이의 정칙화 합성곱(medium regularized, MR), 장거리 암묵적 합성곱(long implicit, LI) Hyena 블록을 RoPE 기반 self-attention과 번갈아 배치했습니다([Brixi et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10176-5)). 세균, 고세균, 진핵생물을 아우르는 OpenGenome2(9조 뉴클레오타이드, 생물안전을 위해 특정 서열을 제외하는 필터링 적용)로 사전학습한 Evo 2는 다단계 중간학습(midtraining)을 통해 문맥을 8 kb에서 1 Mb로 확장했습니다. 1-Mb 서열 길이에서 StripedHyena 2는 밀집 트랜스포머보다 최대 3배 빠르게 실행되면서 전체 Mb 입력 문맥 구간에 걸친 건초더미 속 바늘 찾기(needle-in-a-haystack) 검색 시험을 통과합니다.

임상 변이 벤치마크 전반에서 Evo 2는 ClinVar 코딩 비-SNV(*n* = 1,236), 비코딩 비-SNV(*n* = 3,894), *BRCA1* 비코딩 SNV(*n* = 1,125)에서 평가된 모든 모델을 앞섰고 Evo 2 40B 임베딩 위에 경량 ridge classifier를 학습하면 *BRCA1*에서 AUROC 0.95와 AUPRC 0.88(*n* = 789)을 달성했습니다(Brixi et al. 2026; **그림14-2b**). 매개변수 40B 규모의 sub-quadratic 모델의 내부 표현을 해석하기 위해 밀집 은닉 활성값(hidden activation)을 희소한 단일 개념 대응 feature(monosemantic feature)로 분해하는 딕셔너리 학습(dictionary learning) 해석 도구인 **희소 오토인코더**(sparse autoencoder, SAE)를 적용하자 코딩 개방 해독틀(open reading frame, `f/15680`), 인트론(`f/28339`), 엑손 시작 경계(`f/1050`), 엑손 끝 경계(`f/25666`), 프레임시프트(frameshift)와 조기 종결 코돈(premature stop codon, `f/24278`), CRISPR spacer 및 통합된 prophage(integrated prophage) 요소(`f/19746`)에 직접 대응하는 내부 표현 공간의 방향 벡터들이 드러났으며(**그림14-1c**) HOCOMOCO v12 프로모터 motif의 70%를 검출해 고전적 motif 탐색 도구 HOMER(35%)의 두 배를 기록했습니다(Brixi et al. 2026). 나아가 Enformer와 Borzoi가 안내하는 추론 시 빔 탐색(beam search)을 Evo 2에 결합해 예측 chromatin accessibility 패턴이 실험적으로 AUROC 0.92–0.95로 검증된 합성 조절 서열(synthetic regulatory sequence)을 설계했습니다(Brixi et al. 2026). 그러나 40B 매개변수 규모에서도 Evo 2에는 분명한 실증적 한계가 남았습니다(**그림14-2b**). DART-Eval 접근성 QTL AUROC에서 제로샷 Evo 2 40B(caQTL 0.58, dsQTL 0.66)는 제로샷 Nucleotide Transformer(caQTL 0.52, dsQTL 0.61)를 앞섰지만 지도학습 모델 ChromBPNet(caQTL 0.77, dsQTL 0.89)에는 여전히 뒤처졌으며 코딩 SNV에서는 GPN-MSA와 ESM-1b에 못 미쳤고 인간 유전자 필수성(AUROC 0.66, AUPRC 0.15)도 제한적이었습니다. 다른 하이브리드 설계들도 이러한 아키텍처 수렴을 넓혔습니다. **HybriDNA**는 Mamba2와 트랜스포머 층을 7:1 비율로 배치해(131 kb와 845종에 걸친 매개변수 300M, 3B, 7B) 49k 토큰에서 FlashAttention-2 트랜스포머보다 3.4배 높은 처리량을 달성했습니다([Ma et al. 2025, arXiv](https://doi.org/10.48550/arXiv.2502.10807)). **NTv3**는 1-Mb U-Net + 트랜스포머 하이브리드(매개변수 8M, 100M, 650M) 안에서 Mb 규모 자기지도(self-supervised) 사전학습과 지도 기능 후학습을 결합했습니다(**그림14-2b**). OpenGenome2 약 9조 뉴클레오타이드로 사전학습하고 24종 15,889개 기능적 genome track(functional genomic track)으로 후학습한 NTv3는 DNase 상관계수에서 지도학습 모델 ChromBPNet을 앞섰고(PCC 0.753 / 0.755 대 0.704 / 0.717) 옥수수 발현 예측에서도 AgroNT-1B를 넘어섰습니다(R² = 0.75 대 0.54; [Boshar et al. 2025, bioRxiv](https://doi.org/10.64898/2025.12.22.695963)). 전장 genome 규모에서는 Phenformer가 가중치를 고정한(frozen) Enformer로부터 얻은 512개의 196-kb 서열 구간 표현(개인 genome 서열 약 88 Mb)을 통합하는 계층적 다중 윈도우 통합(hierarchical multi-window integration)으로 원거리 조절 구조와 개체 형질(organismal trait)을 연결하는 가능성을 보였습니다([Träuble et al. 2025, arXiv](https://doi.org/10.48550/arXiv.2501.07737)).

![sub-quadratic 및 멀티 하이브리드 긴 문맥 DNA 모델 아키텍처, 실증 스케일링, Evo 2 희소 오토인코더 feature](../assets/figures/ch14_fig01_subquadratic_hybrid_architectures.png)

**그림 14-1. sub-quadratic 및 멀티 하이브리드 긴 문맥(long-context) DNA 아키텍처, 실증 스케일링 및 기전적 해석 가능성(mechanistic interpretability).** (a) causal HyenaDNA(0.4M–6.6M, 최대 1 Mb, FFT long convolution `O(L log L)`, 1 Mb에서 2층 트랜스포머 대비 최대 160배 빠른 학습 속도; Nguyen et al. 2023), 양방향 역상보 등변 Caduceus-PS(470K–7.7M, 최대 131 kb, 채널 분할 MambaDNA 기반 BiMamba `O(L)` 선택적 SSM; Schiff et al. 2024), causal 멀티 하이브리드 Evo 2 / StripedHyena 2(7B / 40B, 1 Mb, 9조 nt OpenGenome2, SE/MR/LI Hyena 합성곱 + RoPE 기반 self-attention, 1 Mb에서 트랜스포머 대비 최대 3× 고속; Brixi et al. 2026)의 아키텍처 설계도입니다. (b) 왼쪽: 1-Mb(2²⁰ bp) 문맥의 대형 유인원 5종 분류 정확도(무작위 20.0%, HyenaDNA-1.4M 54.87%, Mamba-1.4M 71.67%, Mamba-7M 81.31%; Gu & Dao 2023)입니다. 오른쪽: Human Enhancers Ensembl(74.4 / 84.9 / 86.2 / 89.3 / 90.0%), Human OCR(69.8 / 78.3 / 81.5 / 82.8 / 81.8%), Coding 대 Intergenic(89.2 / 90.4 / 90.4 / 91.5 / 91.0%)에 대한 Genomic Benchmarks 5-fold cross-validation 정확도(CNN-264K, HyenaDNA-436K, Mamba-468K, Caduceus-Ph-470K, Caduceus-PS-470K; Schiff et al. 2024)입니다. (c) 진핵생물 유전자 영역(코딩 ORF `f/15680`, 인트론 `f/28339`, 엑손 경계 `f/1050`과 `f/25666`, 프레임시프트/조기 종결 `f/24278`)과 원핵생물의 특정 genome 영역(prophage/CRISPR spacer `f/19746`)에 각각 매핑된 Evo 2 희소 오토인코더(SAE) feature와 HOCOMOCO v12 프로모터 motif 재현율(recall: Evo 2 SAE 70% vs HOMER 35%; Brixi et al. 2026)입니다.

---

## 아키텍처 비교와 DNALONGBENCH 평가

`O(L²)` 연산 한계를 해소하면 모델이 131 kb에서 1 Mb 길이의 DNA를 입력받을 수 있지만 긴 서열을 읽는다고 장거리 조절 예측이 저절로 풀리지는 않습니다. 100 kb에서 1 Mb에 이르는 5과제 장거리 유전체 벤치마크 **DNALONGBENCH**는 파인튜닝된 HyenaDNA, Caduceus-Ph, Caduceus-PS와 동일 규모 CNN 기준 모델을 과제 특화 지도학습 모델과 직접 대조해 이 가설을 검증했습니다([Cheng et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-65077-4); **그림14-2a**). 과제 특화 지도학습 모델은 5개 과제 모두에서 비지도 긴 문맥(long-context) DNA 언어 모델을 앞섰습니다. 인핸서–표적 유전자 예측(ETGP, 450 kb, AUROC)에서는 Activity-by-Contact(ABC)가 0.926으로 HyenaDNA(0.828), Caduceus-Ph(0.826), Caduceus-PS(0.821), CNN(0.797)을 앞섰습니다. 조절 서열 활성 예측(RSAP, 197 kb, 평균 PCC)에서는 Enformer가 0.574(인간 0.669)로 CNN(0.431), Caduceus-Ph(0.349), HyenaDNA(0.347)를 앞섰고 9개 조직 eQTL 예측(eQTLP, 450 kb, AUROC)에서도 Enformer가 0.681로 Caduceus-Ph(0.565), Caduceus-PS(0.537), CNN(0.528), HyenaDNA(0.514)를 크게 앞질렀습니다. 가장 큰 격차는 염기 해상도 전사 개시(transcription initiation) 예측(TISP, 100 kb, 1-bp PCC)에서 나타나 Puffin-D가 0.733을 기록한 반면 HyenaDNA(0.132), Caduceus-Ph(0.109), Caduceus-PS(0.108), CNN(0.042)은 크게 뒤처졌으며 1-Mb 3차원 염색질 접촉 지도(chromatin contact map, CMP)의 층화 보정 상관계수(stratum-adjusted correlation, SCC)에서도 Akita(0.230)가 Caduceus-Ph(0.133), Caduceus-PS(0.127), HyenaDNA(0.115), CNN(0.015)을 앞섰습니다(Cheng et al. 2025). DNALONGBENCH(Cheng et al. 2025), DART-Eval([Patel et al. 2024, NeurIPS](https://doi.org/10.52202/079017-1981); Brixi et al. 2026), TraitGym([Benegas et al. 2025, bioRxiv](https://doi.org/10.1101/2025.02.11.637758)), GPN-Star([Ye et al. 2026, Nature](https://doi.org/10.1038/s41586-026-11005-5)), NTv3(Boshar et al. 2025)를 종합하면 모델 계열별 적용 범위가 명확하게 그려집니다(**그림14-2b**, **표14-2**). 긴 문맥(long-context) sub-quadratic 아키텍처는 필수적인 연산 장벽을 치워 주지만 실험적 기능 지도학습(Enformer, Borzoi, AlphaGenome, NTv3)이나 명시적 종간 evolutionary constraint(GPN-MSA, GPN-Star, Evo 2) 없이 비지도 뉴클레오타이드 예측만 수행하는 방식으로는 세포 유형 특이적 chromatin accessibility, 원거리 인핸서–프로모터 연결, 3차원 loop extrusion(염색질 루프를 형성하고 확장하는 과정)을 추론할 수 없습니다. 실제 연구에서는 세 영역이 서로 보완합니다. 코딩 및 비코딩 삽입 및 결실(insertion and deletion, indel)과 가이드 기반 서열 설계(guided sequence design)에는 Evo 2 같은 causal Mb 하이브리드가 유리하고(*BRCA1* ridge AUROC 0.95, AUPRC 0.88) genome 전반에서 멘델 유전 질환 관련 비코딩 SNV를 평가하는 데에는 multiple sequence alignment (MSA) 조건부 모델(GPN-MSA와 GPN-Star)이 유리하며 세포 유형 특이적 기능 트랙과 eQTL 및 3차원 염색질 구조에는 지도학습 또는 후학습 하이브리드(Enformer, Borzoi, AlphaGenome, NTv3)가 강점을 보입니다. 또한 Borzoi, GPN-MSA, CADD를 결합한 앙상블(ensemble)이 가장 강력한 종합 비코딩 변이 우선순위화(variant prioritization) 성능을 달성합니다(Benegas et al. 2025; Ye et al. 2026).

**표 14-2. 긴 문맥 DNA 모델의 아키텍처 사양과 적용 범위.**

| 모델 | 핵심 연산자 | 복잡도 | 방향성 | 검증된 최대 문맥 | 매개변수 | 사전학습 / 지도 방식 |
|---|---|---|---|---|---|---|
| HyenaDNA | 암묵적 MLP + FFT long convolution | `O(L log L)` | 단방향 / causal(디코더 전용) | 1 Mb | 0.4M–6.6M | 인간 hg38 다음 염기 CLM |
| Mamba | 선택적 SSM(고정 `A`, 입력 의존 `B, C, Δ`) | `O(L)` | 단방향 / causal | 1 Mb+ | 1.4M–7M (DNA 평가) | 인간 DNA CLM |
| Caduceus-Ph / PS | BiMamba + RC 결합 또는 MambaDNA | `O(L)` | 양방향 + 역상보 등변 | 131 kb | 470K–7.7M | 인간 hg38 MLM |
| Evo 1 | StripedHyena (Hyena 29 + 어텐션 3) | sub-quadratic 하이브리드 | 단방향 / causal | 131 kb | 7B | OpenGenome (원핵생물 300B nt) |
| Evo 2 | StripedHyena 2 (SE/MR/LI + 어텐션) | sub-quadratic 하이브리드 | 단방향 / causal | 1 Mb | 7B / 40B | OpenGenome2 (여러 생물 도메인의 9T nt) |
| HybriDNA | 7:1 Mamba2 + 트랜스포머 | sub-quadratic 하이브리드 | 하이브리드 | 131 kb | 300M–7B | 845종 DNA |
| NTv3 | U-Net + 트랜스포머 하이브리드 | 다운샘플링된 어텐션(downsampled attention) | 양방향 | 1 Mb | 8M–650M | OpenGenome2 약 9T nt + 15,889개 기능 트랙 |

<iframe src="../assets/interactive/ch14-arch-scaling.html" title="CNN, 트랜스포머, Mamba SSM, HyenaDNA의 정보 흐름과 로그–로그 스케일링 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:778px;margin:1.5em 0 1em;border:0">

![GATAAG와 TATAA motif에서 dilated CNN, 밀집 트랜스포머, Mamba/HyenaDNA/Evo 2의 정보 흐름과 1 kb에서 1 Mb까지 정규화된 로그–로그 연산 스케일링을 비교하는 대화형 탐색기](../assets/interactive/ch14-arch-scaling.png)

</iframe>

dilated CNN(간격을 둔 합성곱을 사용하는 CNN), 밀집 트랜스포머, sub-quadratic 상태 공간 또는 Hyena 연산자를 대조해 보면 `GATAAG`와 `TATAA` motif 사이에 정보가 전달되는 경로와 더불어 1 kb(1.0×)에서 1 Mb까지의 정확한 정규화 점근 연산량 증가가 드러납니다. 선형 `O(L)` CNN과 Mamba 스캔은 1,000배, `O(L log₂ L)` HyenaDNA FFT 합성곱은 2,000배 늘어나는 데 비해 밀집 `O(L²)` 트랜스포머 어텐션은 10⁶배로 폭증합니다.

![DNALONGBENCH에서 비지도 DNA 언어 모델과 과제 특화 지도학습 모델 비교 및 하이브리드 수렴](../assets/figures/ch14_fig02_dnalongbench_glm_vs_supervised.png)

**그림 14-2. 비지도 DNA 언어 모델과 과제 특화 지도학습 모델의 장거리 벤치마크 비교 및 하이브리드 수렴.** (a) 최대 1 Mb에 걸친 DNALONGBENCH 5과제 평가(Cheng et al. 2025)로 과제 특화 지도학습 모델이 다섯 벤치마크 모두에서 파인튜닝된 HyenaDNA와 Caduceus를 앞섭니다. 인핸서–표적 유전자(450 kb AUROC: ABC 0.926 vs HyenaDNA 0.828, Caduceus-Ph 0.826, Caduceus-PS 0.821, CNN 0.797), 조절 활성(197 kb 평균 PCC: Enformer 0.574 vs CNN 0.431, Caduceus-Ph 0.349, HyenaDNA 0.347), eQTL 예측(450 kb AUROC: Enformer 0.681 vs Caduceus-Ph 0.565, Caduceus-PS 0.537, CNN 0.528, HyenaDNA 0.514), 전사 개시(100 kb 1-bp PCC: Puffin-D 0.733 vs HyenaDNA 0.132, Caduceus-Ph 0.109, Caduceus-PS 0.108, CNN 0.042), 3차원 접촉 지도(1 Mb SCC: Akita 0.230 vs Caduceus-Ph 0.133, Caduceus-PS 0.127, HyenaDNA 0.115, CNN 0.015)입니다. (b) 상단 왼쪽: DART-Eval QTL AUROC(Brixi et al. 2026)에서 ChromBPNet(0.77 caQTL / 0.89 dsQTL)이 제로샷 Evo 2 40B(0.58 / 0.66)와 NT(0.52 / 0.61)를 앞섭니다. 상단 오른쪽: NTv3의 사전학습–후학습 수렴(약 9조 뉴클레오타이드로 사전학습하고 15,889개 트랙으로 후학습한 1-Mb U-Net + 트랜스포머로 옥수수 발현 R² = 0.75 vs AgroNT-1B 0.54, 인간 DNase PCC 0.753 / 0.755 vs ChromBPNet 0.704 / 0.717; Boshar et al. 2025)입니다. 하단: indel/설계(Evo 2; *BRCA1* ridge AUROC 0.95, AUPRC 0.88), SNV의 evolutionary constraint(GPN-MSA / GPN-Star), 세포 유형 특이적 트랙 및 3차원 접촉(Enformer, Borzoi, AlphaGenome, NTv3)에 걸친 모델 계열 선택 요약입니다.

---

## 생물학적 응용과 실증 사례 연구

### 원거리 인핸서, structural variant 및 haplotype 규모 genome 영역

긴 문맥(long-context) 유전체 모델은 조절 논리가 수십 kb에서 Mb에 걸쳐 펼쳐지는 네 가지 생물학적 문제를 겨냥합니다. 첫째, 100 kb에서 1 Mb에 이르는 structural variant(결실, 중복, inversion)는 CTCF 인슐레이터(insulator)를 제거하고 인접한 TAD를 융합해 인핸서–프로모터 접근성을 재배선할 수 있으며 131-kb 입력 문맥 구간은 재배열된 도메인을 잘라 버리므로 이런 사건을 분석하려면 HyenaDNA, Evo 2, NTv3, AlphaGenome, Orca 같은 진정한 1-Mb 모델이 필요합니다. 둘째, 원거리 인핸서–프로모터 조절은 두 요소를 하나의 연속된 서열 구간 안에 함께 담아야 합니다. 겸상적혈구병(sickle cell disorder)과 β-지중해빈혈에서 태아 헤모글로빈(fetal hemoglobin) 발현 억제를 조절하는 *BCL11A* locus에서는 12-kb 복합 적혈구계 인핸서(erythroid enhancer)가 *BCL11A* 자체의 2번 인트론 안에 자리하며 *BCL11A* 전사 개시점(transcription start site, TSS) 하류 +55, +58, +62 kb 위치에 DNase hypersensitive peak(DNase에 대한 절단 민감도가 높게 나타나는 염색질 영역의 신호 피크)를 지닙니다. 인간 적혈구계 세포에서의 인핸서 활성은 h+58 kb(GATA1 결합 motif)와 h+55 kb(ATF4 motif)에 집중되는 반면 생쥐 적혈구계 세포에서의 인핸서 활성은 m+62 kb에서 정점을 이룹니다([Canver et al. 2015, Nature](https://doi.org/10.1038/nature15521); [Fontana et al. 2025, Cell Reports Medicine](https://doi.org/10.1016/j.xcrm.2025.102376)). 비만 연관 *FTO* locus에서는 실험적 3차원 염색질 구조, eQTL, CRISPR perturbation 분석을 통해 *FTO* 인트론 위험 변이(risk variant)가 멀리 떨어진 호메오박스 유전자(homeobox gene) *IRX3*(약 500 kb 거리)과 *IRX5*(약 1.2 Mb 거리)를 조절한다는 사실이 밝혀졌습니다. 이 실험적 발견은 인간 GWAS 연관 영역을 계산 모델링할 때 Mb 규모 입력 문맥 구간이 생물학적으로 왜 필수적인지 직접 보여 줍니다. 셋째, haplotype 단위 분석은 100–500 kb 블록에 걸쳐 연관된 약물유전체학(pharmacogenomic) allele의 *cis*-조합이나 compound heterozygous allele의 phasing(동일 염색체상의 *cis* 또는 서로 다른 염색체상의 *trans* 배치)을 평가합니다. 넷째, locus 전체를 대상으로 하는 fine-mapping은 염색질 접촉 및 perturbation 지도와 함께 전체 linkage disequilibrium 구간에 걸쳐 후보 원인 allele을 점수화합니다.

### 실증 사례 연구: Orca 3차원 구조와 Evo 2 비-SNV 해석

Mb 규모 3차원 염색질 접힘 모델링과 Mb 규모 indel 점수화를 나란히 비교하면 지도 방식과 아키텍처가 실제 생물학적 정확도를 어떻게 좌우하는지 드러납니다. 3차원 genome 모델링에서 1 Mb부터 256 Mb까지 실험 Micro-C 및 Hi-C 접촉 행렬(contact matrix)로 직접 학습한 다중 척도 지도학습 계층형 인코더–디코더 CNN인 **Orca**는([Zhou 2022, Nature Genetics](https://doi.org/10.1038/s41588-022-01065-4)) 학습에서 제외한 평가용 염색체(held-out chromosome) 전반에서 H1-ESC 인간 배아줄기세포(embryonic stem cell) 0.78–0.85, HFF 섬유아세포(fibroblast) 0.73–0.79의 실험 접촉 지도 Pearson 상관계수(Pearson correlation coefficient, PCC)를 기록하며 서로 마주 보는 방향의 CTCF 결합 부위를 경계로 하는 TAD 구조를 구분해 내고 발달 및 암 genome에서 구조적 결실이나 재배열이 인접 도메인을 융합해 이소성 인핸서–프로모터 접촉(ectopic enhancer–promoter contact)을 만드는 과정을 예측했습니다. Orca와 Akita를 DNALONGBENCH(**그림14-2a**)와 대비하면 결정적 교훈이 얻어집니다. 비지도 1-Mb HyenaDNA나 131-kb Caduceus 백본에 쌍별 접촉 헤드를 붙여 1-Mb Hi-C 행렬로 파인튜닝해도 층화 보정 상관계수가 0.115–0.133에 그쳐 지도학습 모델 Akita(0.230)와 다중 척도 지도학습 모델 Orca에 크게 뒤처집니다(Cheng et al. 2025). 반면 코딩 및 비코딩 삽입과 결실 점수화에서는 causal 단일 뉴클레오타이드 Mb 하이브리드가 단일 마스크 BERT 모델에 비해 뚜렷한 강점을 발휘합니다. Evo 2(Brixi et al. 2026)에서 제로샷 전체 입력 서열 우도 변화는 ClinVar 코딩 비-SNV 1,236개, 비코딩 비-SNV 3,894개, *BRCA1* 비코딩 SNV 1,125개에서 시험된 모든 모델을 선도했고 Evo 2 40B 임베딩 기반 경량 ridge classifier는 789개 벤치마크 변이에서 *BRCA1* AUROC 0.95와 AUPRC 0.88을 달성했습니다. 희소 오토인코더 probing은 병원성(pathogenic) indel이 해독틀이나 스플라이스 접합부(splice junction)를 교란할 때 Evo 2의 프레임시프트와 조기 종결 SAE feature(`f/24278`)와 엑손 경계 feature(`f/1050`, `f/25666`)가 선택적으로 활성화됨을 입증했고(**그림14-1c**) Enformer와 Borzoi의 추론 시 가이드(guidance)는 세포 유형 특이적 chromatin accessibility에서 실험 AUROC 0.92–0.95로 검증된 합성 서열을 산출했습니다(Brixi et al. 2026). 임상 코호트 전반에서 자폐스펙트럼장애(autism spectrum disorder, ASD)의 희귀 코딩 및 구조 mutation 스펙트럼이 확립된 *SHANK3* 같은 복잡한 신경발달 관련 locus에서는([Leblond et al. 2014, PLoS Genetics](https://doi.org/10.1371/journal.pgen.1004580)) 임상 해석 시 Mb 규모의 causal DNA 모델에서 얻은 indel 평가용 사전 정보(prior)와 세포 유형 특이적 지도학습 기반 후성유전체(epigenome) 모델, 가족 내 변이 분리 양상(family segregation), 기능 검증(functional validation)을 함께 통합합니다.

---

## 남은 과제와 전망

네 가지 공학적 및 생물학적 과제가 차세대 긴 문맥(long-context) 유전체 모델링의 방향을 규정합니다. 첫째, 선형 `O(L)` 또는 선형 로그 `O(L log L)`의 계산 복잡도에도 불구하고 수십억 매개변수 1-Mb 모델 학습에는 여전히 막대한 연산이 필요합니다. Evo 2는 9조 뉴클레오타이드에 H100 GPU 2,000장 이상을 수개월 투입한 반면 NTv3는 8M–650M 매개변수로 강력한 기능 예측을 냈고 GPN-MSA(13장)는 A100 GPU 4장으로 3.5시간 만에 학습했습니다. 이러한 모델 간 계산 자원 요구량의 격차 때문에 광범위한 학계 채택을 위해서는 매개변수 효율적 적응(parameter-efficient adaptation), 지식 증류(distillation), 투명한 생물안전 제외 기준을 갖춘 공개 가중치(open weight) 관리, 소형 후학습 하이브리드가 필수적입니다. 둘째, DNA 서열만으로는 세포 문맥이 부족합니다. 동일한 1-Mb genome 영역이 뇌, 면역, 발달 계통(developmental lineage)에서 어떻게 다르게 작동하는지 예측하려면 DNA 인코더를 후성유전체 트랙, 단일세포(single-cell) 전사체(transcriptome), 능동 학습(active learning) 실험 선별(예: *BCL11A*나 *FTO*–*IRX3*/*IRX5* 같은 원거리 인핸서의 CRISPRi 또는 MPRA 검증)과 결합해야 합니다. 셋째, 기전적 해석 가능성은 여전히 활발한 연구 영역입니다. 합성곱 필터와 상태 공간 점화 연산은 어텐션 지도보다 직관적 시각화가 어렵지만 Evo 2의 희소 오토인코더(HOCOMOCO v12 motif 검출률 70%)는 임상 적용 전 *in silico* mutagenesis(ISM)와 함께 구조화된 딕셔너리 학습(dictionary learning)이 단일 개념에 대응하는 유전체 feature를 드러낼 수 있음을 보여 주었습니다. 넷째, 1-Mb 입력 문맥 구간조차 단일 통과로 3.2 Gb(32억 bp) 인간 genome의 최대 약 0.03%만 다루므로 염색체 규모 모델링(50–250 Mb)으로 나아가려면 더 긴 입력 문맥 구간을 다루는 모델이 국소 서열 조성에 기반한 간접 지표가 아니라 실제 물리적 염색질 루프 형성을 포착하는지 DNALONGBENCH 같은 엄격한 학습에 사용하지 않은 독립 평가 벤치마크(held-out benchmark)로 검증해야 합니다.

HyenaDNA의 causal `O(L log L)` FFT 합성곱, Mamba의 `O(L)` 선택적 상태 공간 점화 연산, Caduceus의 양방향 역상보 등변 블록, Evo 2와 NTv3 같은 멀티 하이브리드 모델에 이르는 sub-quadratic 서열 연산자는 kb에서 Mb 규모에 이르는 genome 영역 전반의 `O(L²)` 어텐션 메모리 장벽을 영구히 제거했습니다. 그러나 DNALONGBENCH, DART-Eval, TraitGym의 통제 평가는 서열 도달 거리만으로는 결코 충분하지 않음을 입증합니다. 비지도 긴 문맥(long-context) 사전학습은 비-SNV indel 점수화와 가이드 기반 서열 설계에 강하고 진화적 정렬은 멘델 유전 질환 관련 SNV의 evolutionary constraint 평가에서 중심축을 이루며 세포 유형 특이적 chromatin accessibility, eQTL, 3차원 염색질 접촉에는 기능 데이터 기반 지도학습이나 후학습이 여전히 필수적입니다. 4부 전반에 걸쳐 자연어 트랜스포머(11장)와 전이 학습의 기초(12장)에서 BERT 계열 및 MSA 조건부 인코더(13장)와 Mb 규모 sub-quadratic 하이브리드(14장)까지 정적 DNA 서열 모델링을 살펴보았으므로 이제 5부에서는 정적 genome에서 개별 세포 단위로 측정하는 동적 세포 상태 유전자 발현으로 넘어가 15장의 단일세포 오믹스(single-cell omics)부터 탐구합니다.
