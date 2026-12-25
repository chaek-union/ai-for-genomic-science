# 14장. 차세대 DNA 모델

유전체(genome) 조직화는 선형 척도에서 여섯 자릿수에 걸쳐 펼쳐집니다. 단일 뉴클레오타이드는 점 mutation(point mutation, 점 돌연변이)에 해당하고 10에서 20 bp는 전사인자(transcription factor, TF) 결합 모티프(binding motif)를 부호화하며 1에서 10 kb는 엑손(exon), 스플라이스 부위(splice site), 핵심 프로모터(promoter)를 아우르고 100 kb는 원거리 인핸서(enhancer)와 표적 유전자를 연결하며 0.5에서 2 Mb는 대개 마주 보는(convergent) CTCF 부위로 경계 지어지는 메가염기 규모의 3차원 염색질 상호작용 영역인 **위상 연관 도메인(topologically associating domain, TAD)**을 규정합니다. 13장의 양방향 트랜스포머(transformer) 인코더는 밀집 전체 쌍 셀프 어텐션(self-attention)이 서열 길이 *L*에 대해 `O(L²)`로 이차 증가하기 때문에 이러한 척도 앞에서 뚜렷한 수학적 천장에 부딪힙니다. 서열 길이가 10,000 bp(어텐션 쌍 10⁸개)에서 100,000 bp(10¹⁰쌍, float32 기준 어텐션 헤드당 약 40 GB)와 1,000,000 bp(10¹²쌍, float32 기준 어텐션 헤드당 약 4 TB)로 커지면 표준 GPU에서 밀집 염기 해상도 어텐션은 계산 불가능해집니다. 고속 푸리에 변환(Fast Fourier Transform, FFT)으로 계산하는 장거리 합성곱(HyenaDNA), 선택적 상태 공간 모델(selective state-space model, selective SSM: Mamba), 양방향 역상보 등변성(reverse-complement equivariance) 상태 공간 블록(Caduceus), 그리고 합성곱과 어텐션을 결합한 멀티 하이브리드(multi-hybrid) 모델(Evo 1, Evo 2, HybriDNA, NTv3) 같은 준이차(sub-quadratic) 서열 아키텍처는 `O(L²)` 장벽을 허물고 단일 염기 해상도로 최대 100만 뉴클레오타이드까지 읽습니다. 서열 길이 확장은 아키텍처 발전 자체만큼이나 결정적인 실증 시험을 제기합니다. 메가염기 비지도 문맥만으로 인핸서–프로모터 연결, eQTL, 3차원 염색질 접힘에서 지도 서열–기능 모델과 대등해질 수 있는지 묻는 것입니다. DNALONGBENCH, DART-Eval, TraitGym 전반의 통제 벤치마크는 준이차 연산자가 필수적인 연산 천장을 제거해 주지만 세포 유형 특이적 조절을 위해서는 기능적 지도 신호와 다종 비교 신호가 여전히 없어서는 안 된다는 점을 보여 줍니다. 인과적 장거리 합성곱, 선택적 상태 공간 순환, 양방향 RC 등변 블록, 후학습(post-training) 메가염기 하이브리드를 비교하면 각 아키텍처의 검증된 적용 범위와 사전학습(pretraining) 및 기능적 후학습의 결합이 메가염기 문맥 도달 범위와 생물학적 정확도를 어떻게 조화시키는지 분명해집니다.

---

## 이차 어텐션 병목과 유전체 거리 척도

밀집 셀프 어텐션에서는 모든 위치가 다른 모든 위치에 질의하므로 어텐션 헤드와 층마다 `L²`개의 쌍별 상호작용이 생깁니다. *BRCA1* 같은 대형 인간 유전자좌의 100-kb 척도에서 단일 뉴클레오타이드 셀프 어텐션은 쌍별 점수 10¹⁰개(float32 정밀도 기준 어텐션 헤드당 약 40 GB)를 요구하고 1 Mb에서는 10¹²쌍(헤드당 약 4 TB)을 요구하며 인간 21번 염색체(약 4,600만 bp) 전체에는 2.1 × 10¹⁵쌍(헤드당 약 8.5페타바이트)이 필요해 현행 가속기 메모리를 아득히 넘어섭니다. 그럼에도 생물학적 조절은 수백 킬로염기에서 1메가염기 전체를 일상적으로 가로지릅니다. *LMBR1*의 인트론 5 내부에 위치한 대표적 *SHH* 사지 인핸서(ZRS)는 인간에서 약 1 Mb, 생쥐에서 약 848 kb 떨어진 *SHH* 전사를 조절하며([Lettice et al. 2003, Human Molecular Genetics](https://doi.org/10.1093/hmg/ddg180); [Bower et al. 2025, Nature](https://doi.org/10.1038/s41586-025-09221-6)) *MYC*와 *SOX9*을 조절하는 원거리 조절 영역은 0.2에서 1.8 Mb에 걸쳐 있습니다([Zhou 2022, Nature Genetics](https://doi.org/10.1038/s41588-022-01065-4)). 정밀한 유전자좌 생물학은 인핸서 거리를 과장하지 않도록 경계하는 역할도 합니다. 대표적인 *IRF6* 구순열 인핸서 MCS9.7은 *IRF6* 상류 약 9.7에서 22 kb로 훨씬 가까이 놓여 있으며 실험적으로 검증된 원인 변이 `rs11119348`은 −10 kb, `rs661849`는 −22 kb 위치에 있습니다([Kumari et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-61734-w)). 원거리 인핸서 외에도 킬로염기에서 메가염기에 걸친 structural variant(구조 변이: 결실, 중복, 역위), 다중 변이 일배체형(haplotype), 긴 인트론은 넓은 창에 걸친 연속 서열 보존을 필요로 합니다. 희소 국소–전역 어텐션(Longformer와 BigBird), 중첩 슬라이딩 창, 거친 구간 풀링 같은 초기 트랜스포머 우회책은 임의의 창 경계를 만들거나 전역 혼합 전에 미세한 뉴클레오타이드 정보를 압축해 버렸습니다. 따라서 100 kb에서 1 Mb 구간에서 단일 뉴클레오타이드 접근성을 지키며 이차 메모리 한계를 넘으려면 밀집 쌍별 어텐션을 계산 비용이 `O(L log L)`이나 `O(L)`로 증가하는 준이차 서열 연산자로 바꾸어야 했습니다.

<iframe src="../assets/animations/attention-cost.html" title="모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교" loading="lazy" style="display:block;width:100%;height:540px;margin:1.5em 0 1em;border:0">

![모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교](../assets/animations/attention-cost.png)

</iframe>

이 애니메이션은 작업량을 직접 셉니다. 왼쪽에서 작은 사각형 하나는 두 염기 사이의 비교 한 번을 뜻하므로 *n*개 염기 서열은 *n* × *n* 정사각형을 채웁니다. 오른쪽에서 상태를 유지하는 모델은 서열을 한 번 읽으며 *n*번 상태를 갱신합니다. 서열 길이가 두 배가 될 때마다 정사각형은 네 배 많은 비교가 필요하지만 단일 통과는 두 배의 갱신만 필요합니다. 여기서는 단계 수만 비교하며 한 단계의 실제 연산 비용은 모델마다 다릅니다.

<iframe src="../assets/interactive/ch14-receptive-field.html" title="1 kb에서 1 Mb까지 유전체 문맥 창과 밀집 어텐션 메모리를 살피는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:734px;margin:1.5em 0 1em;border:0">

![1-Mb 유전자좌에서 단일 헤드 float32 밀집 어텐션의 정확한 메모리 사용량과 개념적 도달 거리를 표시하는 대화형 유전체 문맥 창 탐색기](../assets/interactive/ch14-receptive-field.png)

</iframe>

유전체 문맥 창을 1 kb에서 1 Mb로 넓히면 원거리 인핸서와 CTCF TAD 경계가 시야에 들어오는 동시에 단일 헤드 float32 밀집 어텐션 메모리는 1 kb의 4 MB에서 100 kb의 40 GB, 1 Mb의 4 TB로 급증합니다. 기하학적 도달 범위만으로 기능 벤치마크 정확도가 곧바로 보장되지는 않으며 DNALONGBENCH에서는 다섯 가지 장거리 과제 모두에서 지도 서열–기능 모델이 파인튜닝(fine-tuning)된 장거리 DNA 파운데이션 모델(foundation model: HyenaDNA와 Caduceus)을 여전히 앞섭니다(**그림14-2a**).

---

## HyenaDNA: 메가염기 규모의 인과적 장거리 합성곱 모델링

최대 1 Mb까지 암묵적 다층 퍼셉트론(MLP) 매개변수화 장거리 합성곱과 순차 게이팅(gating)을 사용하는 인과적(causal, 디코더 전용) 단일 뉴클레오타이드 DNA 모델인 **HyenaDNA**는 일반 서열 모델링에서 제안된 Hyena 연산자를([Poli et al. 2023, ICML](https://arxiv.org/abs/2302.10866)) 인간 참조 DNA에 적용해 밀집 이차 셀프 어텐션을 대체했습니다([Nguyen et al. 2023, NeurIPS](https://arxiv.org/abs/2306.15794); **그림14-1a**). HyenaDNA는 엄격한 단방향 모델로 인간 참조 유전체에서 다음 뉴클레오타이드 예측으로 사전학습되었으며 매개변수 0.4M에서 6.6M 규모의 체크포인트와 최대 1 Mb(1,048,576 bp) 문맥 창을 제공합니다. 이 방향성은 의도적인 실증 검증의 결과입니다. 원 HyenaDNA 제거 실험에서 양방향 변형을 시험한 결과 8개 데이터셋 중 7개에서 인과적 다음 염기 사전학습보다 정확도가 떨어졌습니다(Nguyen et al. 2023). 각 Hyena 블록 내부에서 입력 서열 *X*는 데이터 의존적 스트림으로 선형 투영된 뒤 위치 인덱스에 대한 소형 다층 퍼셉트론이 필터 `γ_θ(t)`를 암묵적으로 매개변수화하는 장거리 인과 합성곱을 통해 순차적으로 혼합되어 2차 순환식 `v * Conv(x_k * Conv(x_q))`를 이룹니다(여기서 `*`는 원소별 게이팅 곱셈; Nguyen et al. 2023). 서열 영역 합성곱을 주파수 영역 곱셈으로 바꿔 `O(L log L)` 시간에 계산하는 알고리즘인 **고속 푸리에 변환(Fast Fourier Transform, FFT)**으로 길이 *L*의 합성곱을 계산하면 합성곱당 `O(L log₂ L)`(다차 분해에서는 `O(L log² L)`, 고정 차수에서는 `O(L log L)`)의 비용만 들어 1-Mb 층의 연산량을 10¹²쌍 어텐션에서 수천만 회 FFT 연산으로 줄입니다. `L × L` 어텐션 행렬을 실체화하지 않으므로 HyenaDNA는 1-Mb 서열 길이에서 2층 밀집 트랜스포머보다 최대 160배 빠르게 학습합니다(Nguyen et al. 2023). k-mer나 BPE 병합 없이 단일 뉴클레오타이드 토큰화(tokenization)를 유지함으로써 메가염기 창 전체에서 정확한 SNV 경계를 보존합니다. 하위 평가에서 이 긴 인과 창은 종 분류, 염색질 벤치마크, 그리고 LINE, SINE, tandem repeat(직렬 반복 서열)에 걸친 메가염기 반복 요소 조직화에서 경량 소프트 프롬프팅과 k-샷 적응을 가능하게 했습니다.

> **[선택 심화: 수학]**
>
> *고속 푸리에 변환과 합성곱 정리(Fast Fourier Transform and the Convolution Theorem)*
>
> 길이 *K*의 합성곱 필터 *H*를 길이 *L*의 DNA 서열 *X*에 직접 밀며 적용하면 `O(L × K)`회의 곱셈–덧셈 연산이 필요해 다시 `O(L²)`로 돌아갑니다(필터가 서열 전체를 덮어 `K ≈ L`인 경우). 합성곱 정리는 서열 영역의 선형 합성곱을 주파수 영역의 원소별 곱셈 `*`과 등가로 연결합니다.
>
> `Conv(X, H) = IFFT(FFT(X) * FFT(H))`
>
> 정방향 FFT 계산은 `O(L log₂ L)`, 주파수 영역 원소별 곱셈은 `O(L)`, 역방향 IFFT는 `O(L log₂ L)`의 비용이 듭니다. *L* = 1,000,000 bp에서 `L × log₂(L)`은 약 2 × 10⁷회 연산에 불과해 이차 어텐션의 10¹²회 쌍별 비교와 대비되며 `L × L` 행렬을 실체화하지 않고도 메가염기 서열 전반의 전역 수용장(receptive field)을 구현합니다.

---

## 선택적 상태 공간 모델: S4, Mamba 및 Caduceus

### 구조화 및 선택적 상태 공간 모델(S4와 Mamba)

**상태 공간 모델(state-space model, SSM)**은 고정 크기의 간결한 은닉 상태 `h(t)`를 유지하며 임의의 서열 길이에 걸쳐 선형 시간 `O(L)`로 진화하는 순환 시스템으로 서열 처리를 정식화합니다. 구조화 상태 공간(S4) 계열에서는 HiPPO 이론으로 초기화한 고정 구조화 행렬이 `h(t + 1) = A_bar × h(t) + B_bar × x(t)`로 상태를 갱신하고 `y(t) = C × h(t)`를 출력해 장거리 기억을 안정화하지만 모든 뉴클레오타이드에 똑같은 기록 및 감쇠 가중치를 적용합니다. **Mamba**는 입력 투영 `B(t)`, 출력 투영 `C(t)`, 이산화 단계 크기 `Δ(t)`를 현재 토큰 `x(t)`에 직접 조건화하는 한편 구조화 대각 상태 행렬 `A`는 입력 독립적으로 유지하는(예: 대각 S4D-Real 초기화 `A_n = −(n + 1)`이 `A_bar = exp(Δ(t) × A)`로 이산화에 들어감) 선택적 상태 공간 모델링을 도입했습니다([Gu & Dao 2023, arXiv](https://arxiv.org/abs/2312.00752); **표14-1**).

**표 14-1. Mamba의 상태 공간 매개변수와 유전체 필터링 역할.**

| 상태 공간 매개변수 | 정의 | 입력 의존성 | 유전체 필터링 역할 |
|---|---|---|---|
| `A` | 대각 구조화 상태 행렬(`A_n = −(n + 1)`) | 입력 독립(고정) | 이산화 이전의 기본 기억 감쇠 동역학 제어 |
| `B(t)` | `Linear_B(x(t))` | 입력 의존 | 현재 염기를 은닉 상태 `h(t)`에 기록하는 강도 조절 |
| `C(t)` | `Linear_C(x(t))` | 입력 의존 | 어떤 상태 특성을 출력 `y(t)`로 읽어 낼지 선택 |
| `Δ(t)` | `Softplus(Linear_Δ(x(t)))` | 입력 의존 | 단계 크기(`A_bar = exp(Δ(t)A)`)를 조절해 모티프 유지 또는 반복 구간 건너뛰기 |

`B(t)`, `C(t)`, `Δ(t)`가 매 염기에서 서열 내용에 적응하므로 Mamba는 압축된 은닉 상태 안에 유익한 조절 모티프를 선택적으로 보존하고 중간에 길게 낀 반복 DNA 구간은 감쇠시킵니다. 학습 시 하드웨어 인식 병렬 스캔 커널을, 자기회귀(autoregressive) 생성 시 상수 메모리 순환 갱신을 사용하는 Mamba는 FlashAttention 트랜스포머 층과 비슷한 활성화 메모리(토큰당 약 16바이트)를 쓰면서 동일 크기 트랜스포머보다 4–5배 높은 추론 처리량을 달성합니다. 합성 귀납 헤드(induction-head) 평가에서는 최대 100만 토큰(훈련 길이의 4,000배)까지 길이 외삽(length extrapolation)이 입증되어 선택적 게이팅이 먼 거리에서도 정밀한 검색 능력을 유지함을 보여 주었습니다. 2²⁰(1 Mb) 서열 길이의 5종 유인원 분류에서도(**그림14-1b**, 왼쪽) 선택적 상태 스케일링은 HyenaDNA를 뚜렷하게 앞섰습니다. 무작위 기준선 20.0% 대비 HyenaDNA-1.4M이 54.87%에 그친 데 비해 Mamba-1.4M은 71.67%, Mamba-7M은 81.31%에 도달했습니다(Gu & Dao 2023). 따라서 선택적 SSM은 엄격한 `O(L)` 확장성과 반복 서열 속에 희소하게 박힌 유전체 신호에 맞춘 내용 의존적 필터링을 결합합니다.

<iframe src="../assets/animations/selective-state.html" title="모티프, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![모티프, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보](../assets/animations/selective-state.png)

</iframe>

애니메이션에서 각 글자의 너비는 상태 갱신 방정식으로 계산했을 때 해당 염기가 여전히 차지하고 있는 상태 비중을 뜻합니다. 모든 염기에 똑같은 기록 강도를 쓰면 반복 서열이 앞선 `GATAAG` 모티프를 상태에서 밀어냅니다. 기록 강도가 입력에 따라 달라지면 반복 서열은 거의 기록되지 않아 모델이 TATA 박스에 도달할 때도 모티프가 그대로 남아 있습니다. 여기 표시된 기록 강도는 학습된 모델의 가중치가 아니라 고정 예시 값입니다.

### Caduceus: 양방향 역상보 등변 DNA 모델링

단방향 모델은 한 가닥에서 5′→3′ 방향으로만 DNA를 읽지만 생물학적 조절은 두 상보 가닥에서 대칭적으로 작동하므로 전사인자 모티프, 유전자, 인핸서는 정방향 가닥과 역상보 가닥에서 동등하게 기능합니다. Caduceus는 매개변수 470K에서 7.7M 규모 체크포인트와 최대 문맥 길이 131 kb(131,072 bp)의 단일 뉴클레오타이드 마스크드 언어 모델에서 양방향성과 DNA 가닥 대칭성을 함께 해결했습니다. 이 131 kb는 1-Mb 모델과 구별되는 검증된 상한이므로 500-kb 결실 같은 대형 structural variant는 창 분할 없이 한 번에 입력할 수 없습니다([Schiff et al. 2024, ICML](https://arxiv.org/abs/2403.03234); **그림14-1a**). Caduceus는 서열 방향성을 입력 DNA를 뒤집고 상보 치환할 때 모델 표현과 예측이 결정론적이고 대칭적인 사상으로 대응되는 수학적 성질인 **역상보 등변성(reverse-complement equivariance, RC equivariance)**과 분리해 구현합니다. 첫째, **BiMamba** 모듈은 공유 입력 및 출력 투영을 사용해 정방향과 역방향 서열 모두에 Mamba를 적용함으로써 선형 `O(L)` 비용으로 양방향 인접 문맥을 통합합니다. 둘째, Caduceus는 두 가지 별개 변형으로 RC 대칭성을 구현합니다. **Caduceus-Ph**(사후 결합, post-hoc conjoining)는 RC 데이터 증강으로 BiMamba를 학습한 뒤 추론 시 정방향과 역상보 예측을 평균하며 **Caduceus-PS**(매개변수 공유, parameter sharing)는 채널 분할 MambaDNA 블록과 RC 등변 토큰 임베딩(embedding) 및 언어 모델 헤드 내부에 RC 등변성을 본래부터 내장해 DNA를 뒤집고 상보 치환하면 은닉 표현이 결정론적으로 치환되도록 합니다(Schiff et al. 2024). Genomic Benchmarks의 5겹 cross-validation(교차 검증)에서(**그림14-1b**, 오른쪽) Caduceus는 핵심 조절 과제 전반에 걸쳐 동급 크기의 CNN, HyenaDNA, 단방향 Mamba를 앞섰습니다. Human Enhancers Ensembl은 74.4%(CNN-264K)에서 84.9%(HyenaDNA-436K), 86.2%(Mamba-468K), 89.3%(Caduceus-Ph-470K), 90.0%(Caduceus-PS-470K)로 상승했습니다. 같은 다섯 모델에서 Human Open Chromatin Regions는 69.8%(CNN-264K), 78.3%(HyenaDNA-436K), 81.5%(Mamba-468K), 82.8%(Caduceus-Ph-470K), 81.8%(Caduceus-PS-470K)로 향상되었고 Coding 대 Intergenic 분류는 89.2%(CNN-264K), 90.4%(HyenaDNA-436K), 90.4%(Mamba-468K), 91.5%(Caduceus-Ph-470K), 91.0%(Caduceus-PS-470K)를 기록했습니다(Schiff et al. 2024).

<iframe src="../assets/animations/both-strands.html" title="하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이](../assets/animations/both-strands.png)

</iframe>

애니메이션의 모티프는 아래쪽 가닥에 놓여 있습니다. `GATAAG`를 학습한 모델이 위쪽 가닥만 읽으면 이를 `CTTATC`로 지나치지만 같은 분자를 뒤집으면 반응합니다. 양쪽 가닥을 반대 방향으로 읽어 결과를 더하면 DNA가 어느 방향으로 주어지든 모티프 위치에서 신호가 나타납니다. 여기 표시된 신호는 학습된 모델 출력 대신 `GATAAG`와의 단순 일치 점수를 쓴 것입니다.

---

## 멀티 하이브리드 유전체 파운데이션 모델: Evo 1, Evo 2, HybriDNA 및 NTv3

순수 합성곱과 순수 상태 공간 순환은 매끄러운 장거리 필터링과 선형 메모리에서 강점을 보이지만 임의 거리에 걸친 날카로운 내용 기반 연상 기억(associative recall)에서는 정확한 어텐션이 여전히 앞섭니다. 2024년부터 2026년 사이 최전선 유전체 모델은 준이차 연산자와 희소 회전 셀프 어텐션 층을 번갈아 배치하는 멀티 하이브리드 아키텍처로 수렴했습니다. **Evo 1**은 32블록에 걸쳐 Hyena 29층과 회전 셀프 어텐션 3층을 결합한(은닉 차원 4,096, 매개변수 7B, 단일 뉴클레오타이드 UTF-8 토큰화) StripedHyena 인과 단일 뉴클레오타이드 유전체 하이브리드를 도입해 OpenGenome(원핵생물 뉴클레오타이드 3,000억 개, 2 × 10²² FLOPs에서 훈련 토큰 약 3,400억 개)으로 사전학습하고 2단계 RoPE 보간으로 문맥을 131 kb까지 넓혔습니다([Nguyen et al. 2024, Science](https://doi.org/10.1126/science.ado9336)). 제로샷(zero-shot) Evo 1 우도는 원핵생물 단백질 및 비코딩 RNA 심층 변이 스캐닝(deep mutational scanning, 5S rRNA에서 *r* = 0.64)과 강한 상관을 보였고 프로모터–리보솜 결합 부위 발현(*r* = 0.41)을 예측했습니다. 58개 미생물 유전체의 유전자 필수성 평가에서 Evo 1은 43개 유전체에서 필수 유전자와 비필수 유전자를 구분했지만(대표 벤치마크 생물에서 AUROC 0.86과 0.81) 사전학습 말뭉치에 진핵생물이 빠졌기 때문에 인간 단백질 변이 스캐닝에서는 실패했습니다(Nguyen et al. 2024). **Evo 2**는 StripedHyena 2를 사용해 이 인과 단일 뉴클레오타이드 하이브리드를 생명의 모든 영역으로 확장했습니다(**그림14-1a**). 매개변수 7B와 40B 규모에서 세 가지 특화 합성곱 연산자인 단거리 명시적(short explicit, SE), 중간 정칙화(medium regularized, MR), 장거리 암묵적(long implicit, LI) Hyena 블록을 회전 셀프 어텐션과 번갈아 배치했습니다([Brixi et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10176-5)). 세균, 고세균, 진핵생물을 아우르는 OpenGenome2(9조 뉴클레오타이드, 생물안전을 위한 표적 제외 필터링 적용)로 사전학습한 Evo 2는 다단계 중간 학습을 통해 문맥을 8 kb에서 1 Mb로 확장했습니다. 1-Mb 서열 길이에서 StripedHyena 2는 밀집 트랜스포머보다 최대 3배 빠르게 실행되면서 전체 메가염기 창에 걸친 건초더미 속 바늘 찾기(needle-in-a-haystack) 검색 시험을 통과합니다.

임상 변이 벤치마크 전반에서 Evo 2는 ClinVar 코딩 비-SNV(*n* = 1,236), 비코딩 비-SNV(*n* = 3,894), *BRCA1* 비코딩 SNV(*n* = 1,125)에서 평가된 모든 모델을 앞섰고 Evo 2 40B 임베딩 위에 경량 릿지(ridge) 분류기를 학습하면 *BRCA1*에서 AUROC 0.95와 AUPRC 0.88(*n* = 789)을 달성했습니다(Brixi et al. 2026; **그림14-2b**). 40B 준이차 모델의 내부 표현을 열어 보기 위해 밀집 은닉 활성화를 희소한 단일 의미 특성으로 분해하는 딕셔너리 학습(dictionary learning) 해석 도구인 **희소 오토인코더(sparse autoencoder, SAE)**를 적용하자 코딩 개방 해독틀(open reading frame, `f/15680`), 인트론(`f/28339`), 엑손 시작 경계(`f/1050`), 엑손 끝 경계(`f/25666`), 프레임시프트와 조기 종결 코돈(`f/24278`), CRISPR 스페이서 및 삽입 프로파지 요소(`f/19746`)에 직접 대응하는 내부 방향들이 드러났으며(**그림14-1c**) HOCOMOCO v12 프로모터 모티프의 70%를 복원해 고전적 모티프 탐색 도구 HOMER(35%)의 두 배를 기록했습니다(Brixi et al. 2026). 나아가 Enformer와 Borzoi가 안내하는 추론 시 빔 탐색(beam search)을 Evo 2에 결합해 예측 chromatin accessibility(염색질 접근성) 패턴이 실험적으로 AUROC 0.92–0.95로 검증된 합성 조절 서열을 설계했습니다(Brixi et al. 2026). 그러나 40B 매개변수 규모에서도 Evo 2에는 분명한 실증적 한계가 남았습니다(**그림14-2b**). DART-Eval 접근성 QTL AUROC에서 제로샷 Evo 2 40B(caQTL 0.58, dsQTL 0.66)는 제로샷 Nucleotide Transformer(caQTL 0.52, dsQTL 0.61)를 앞섰지만 지도 모델 ChromBPNet(caQTL 0.77, dsQTL 0.89)에는 여전히 뒤처졌으며 코딩 SNV에서는 GPN-MSA와 ESM-1b에 못 미쳤고 인간 유전자 필수성(AUROC 0.66, AUPRC 0.15)도 제한적이었습니다. 다른 하이브리드 설계들도 이러한 아키텍처 수렴을 넓혔습니다. **HybriDNA**는 Mamba2와 트랜스포머 층을 7:1 비율로 배치해(131 kb와 845종에 걸친 매개변수 300M, 3B, 7B) 49k 토큰에서 FlashAttention-2 트랜스포머보다 3.4배 높은 처리량을 달성했습니다([Ma et al. 2025, arXiv](https://doi.org/10.48550/arXiv.2502.10807)). **NTv3**는 1-Mb U-Net + 트랜스포머 하이브리드(매개변수 8M, 100M, 650M) 안에서 메가염기 자기지도(self-supervised) 사전학습과 지도 기능 후학습을 결합했습니다(**그림14-2b**). OpenGenome2 약 9조 뉴클레오타이드로 사전학습하고 24종 15,889개 기능 유전체 트랙으로 후학습한 NTv3는 DNase 상관계수에서 지도 모델 ChromBPNet을 앞섰고(PCC 0.753 / 0.755 대 0.704 / 0.717) 옥수수 발현 예측에서도 AgroNT-1B를 넘어섰습니다(R² = 0.75 대 0.54; [Boshar et al. 2025, bioRxiv](https://doi.org/10.64898/2025.12.22.695963)). 전장 유전체 규모에서는 Phenformer가 동결된 196-kb Enformer 창 512개(개인 유전체 서열 약 88 Mb)를 집약하는 계층적 다중 창 통합으로 원거리 조절 구조와 개체 형질을 연결하는 가능성을 보였습니다([Träuble et al. 2025, arXiv](https://doi.org/10.48550/arXiv.2501.07737)).

![차세대 준이차 및 멀티 하이브리드 장문맥 DNA 모델 아키텍처, 실증 스케일링, Evo 2 희소 오토인코더 특성](../assets/figures/ch14_fig01_subquadratic_hybrid_architectures.png)

**그림 14-1. 준이차 및 멀티 하이브리드 장문맥 DNA 아키텍처, 실증 스케일링 및 기전적 해석 가능성.** (a) 인과적 HyenaDNA(0.4M–6.6M, 최대 1 Mb, FFT 장거리 합성곱 `O(L log L)`, 1 Mb에서 2층 트랜스포머 대비 최대 160× 고속; Nguyen et al. 2023), 양방향 RC 등변 Caduceus-PS(470K–7.7M, 최대 131 kb, 채널 분할 MambaDNA 기반 BiMamba `O(L)` 선택적 SSM; Schiff et al. 2024), 인과적 멀티 하이브리드 Evo 2 / StripedHyena 2(7B / 40B, 1 Mb, 9조 nt OpenGenome2, SE/MR/LI Hyena 합성곱 + 회전 어텐션, 1 Mb에서 트랜스포머 대비 최대 3× 고속; Brixi et al. 2026)의 아키텍처 설계도입니다. (b) 왼쪽: 1-Mb(2²⁰ bp) 문맥의 5종 유인원 분류 정확도(무작위 20.0%, HyenaDNA-1.4M 54.87%, Mamba-1.4M 71.67%, Mamba-7M 81.31%; Gu & Dao 2023)입니다. 오른쪽: Human Enhancers Ensembl(74.4 / 84.9 / 86.2 / 89.3 / 90.0%), Human OCR(69.8 / 78.3 / 81.5 / 82.8 / 81.8%), Coding 대 Intergenic(89.2 / 90.4 / 90.4 / 91.5 / 91.0%)에 대한 Genomic Benchmarks 5겹 교차 검증 정확도(CNN-264K, HyenaDNA-436K, Mamba-468K, Caduceus-Ph-470K, Caduceus-PS-470K; Schiff et al. 2024)입니다. (c) 진핵생물 유전자좌(코딩 ORF `f/15680`, 인트론 `f/28339`, 엑손 경계 `f/1050`과 `f/25666`, 프레임시프트/조기 종결 `f/24278`)와 원핵생물 유전자좌(프로파지/CRISPR 스페이서 `f/19746`)에 각각 매핑된 Evo 2 희소 오토인코더(SAE) 특성과 HOCOMOCO v12 프로모터 모티프 재현율(Evo 2 SAE 70% vs HOMER 35%; Brixi et al. 2026)입니다.

---

## 아키텍처 비교와 DNALONGBENCH 평가

`O(L²)` 연산 천장을 해소하면 모델이 131 kb에서 1 Mb 길이의 DNA를 입력받을 수 있지만 긴 서열을 읽는다고 장거리 조절 예측이 저절로 풀리지는 않습니다. 100 kb에서 1 Mb에 이르는 5과제 장거리 유전체 벤치마크 **DNALONGBENCH**는 파인튜닝된 HyenaDNA, Caduceus-Ph, Caduceus-PS와 동일 규모 CNN 기준선을 과제 특화 지도 전문 모델과 직접 대조해 이 가설을 검증했습니다([Cheng et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-65077-4); **그림14-2a**). 특화 지도 모델은 5개 과제 모두에서 비지도 장문맥 DNA 언어 모델을 앞섰습니다. 인핸서–표적 유전자 예측(ETGP, 450 kb, AUROC)에서는 Activity-by-Contact(ABC)가 0.926으로 HyenaDNA(0.828), Caduceus-Ph(0.826), Caduceus-PS(0.821), CNN(0.797)을 앞섰습니다. 조절 서열 활성 예측(RSAP, 197 kb, 평균 PCC)에서는 Enformer가 0.574(인간 0.669)로 CNN(0.431), Caduceus-Ph(0.349), HyenaDNA(0.347)를 앞섰고 9개 조직 eQTL 예측(eQTLP, 450 kb, AUROC)에서도 Enformer가 0.681로 Caduceus-Ph(0.565), Caduceus-PS(0.537), CNN(0.528), HyenaDNA(0.514)를 크게 앞질렀습니다. 가장 큰 격차는 염기 해상도 전사 개시 예측(TISP, 100 kb, 1-bp PCC)에서 나타나 Puffin-D가 0.733을 기록한 반면 HyenaDNA(0.132), Caduceus-Ph(0.109), Caduceus-PS(0.108), CNN(0.042)은 크게 뒤처졌으며 1-Mb 3차원 염색질 접촉 지도(CMP)의 층화 보정 상관계수(stratum-adjusted correlation, SCC)에서도 Akita(0.230)가 Caduceus-Ph(0.133), Caduceus-PS(0.127), HyenaDNA(0.115), CNN(0.015)을 앞섰습니다(Cheng et al. 2025). DNALONGBENCH(Cheng et al. 2025), DART-Eval([Patel et al. 2024, NeurIPS](https://doi.org/10.52202/079017-1981); Brixi et al. 2026), TraitGym([Benegas et al. 2025, bioRxiv](https://doi.org/10.1101/2025.02.11.637758)), GPN-Star([Ye et al. 2026, Nature](https://doi.org/10.1038/s41586-026-11005-5)), NTv3(Boshar et al. 2025)를 종합하면 모델 계열별 명확한 운용 지도가 그려집니다(**그림14-2b**, **표14-2**). 장문맥 준이차 아키텍처는 필수 연산 장벽을 치워 주지만 실험적 기능 지도 학습(Enformer, Borzoi, AlphaGenome, NTv3)이나 명시적 종간 진화 제약(GPN-MSA, GPN-Star, Evo 2) 없이 원시 비지도 뉴클레오타이드 예측만으로는 세포 유형 특이적 chromatin accessibility, 원거리 인핸서–프로모터 연결, 3차원 루프 압출을 추론할 수 없습니다. 실제 연구에서는 세 영역이 서로 보완합니다. 코딩 및 비코딩 삽입 및 결실(insertion and deletion, indel)과 유도 서열 설계에는 Evo 2 같은 인과 메가염기 하이브리드가 유리하고(*BRCA1* 릿지 AUROC 0.95, AUPRC 0.88) 전장 유전체 멘델 비코딩 SNV에는 MSA(multiple sequence alignment, 다중 서열 정렬) 조건부 모델(GPN-MSA와 GPN-Star)이 유리하며 세포 유형 특이적 기능 트랙과 eQTL 및 3차원 염색질 구조에는 지도 또는 후학습 하이브리드(Enformer, Borzoi, AlphaGenome, NTv3)가 강점을 보입니다. 또한 Borzoi, GPN-MSA, CADD를 결합한 앙상블(ensemble)이 가장 강력한 종합 비코딩 변이 우선순위 성능을 달성합니다(Benegas et al. 2025; Ye et al. 2026).

**표 14-2. 장문맥 DNA 모델의 아키텍처 사양과 적용 범위.**

| 모델 | 핵심 연산자 | 복잡도 | 방향성 | 검증된 최대 문맥 | 매개변수 | 사전학습 / 지도 방식 |
|---|---|---|---|---|---|---|
| HyenaDNA | 암묵적 MLP + FFT 장거리 합성곱 | `O(L log L)` | 단방향 / 인과(디코더 전용) | 1 Mb | 0.4M–6.6M | 인간 hg38 다음 염기 CLM |
| Mamba | 선택적 SSM(고정 `A`, 입력 의존 `B, C, Δ`) | `O(L)` | 단방향 / 인과 | 1 Mb+ | 1.4M–7M (DNA 평가) | 인간 DNA CLM |
| Caduceus-Ph / PS | BiMamba + RC 결합 또는 MambaDNA | `O(L)` | 양방향 + RC 등변 | 131 kb | 470K–7.7M | 인간 hg38 MLM |
| Evo 1 | StripedHyena (Hyena 29 + 어텐션 3) | 준이차 하이브리드 | 단방향 / 인과 | 131 kb | 7B | OpenGenome (원핵생물 300B nt) |
| Evo 2 | StripedHyena 2 (SE/MR/LI + 어텐션) | 준이차 하이브리드 | 단방향 / 인과 | 1 Mb | 7B / 40B | OpenGenome2 (다영역 9T nt) |
| HybriDNA | 7:1 Mamba2 + 트랜스포머 | 준이차 하이브리드 | 하이브리드 | 131 kb | 300M–7B | 845종 DNA |
| NTv3 | U-Net + 트랜스포머 하이브리드 | 다운샘플링 어텐션 | 양방향 | 1 Mb | 8M–650M | OpenGenome2 약 9T nt + 15,889개 기능 트랙 |

<iframe src="../assets/interactive/ch14-arch-scaling.html" title="CNN, 트랜스포머, Mamba SSM, HyenaDNA의 정보 흐름과 로그–로그 스케일링 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:778px;margin:1.5em 0 1em;border:0">

![GATAAG와 TATAA 모티프에서 팽창 CNN, 밀집 트랜스포머, Mamba/HyenaDNA/Evo 2의 정보 흐름과 1 kb에서 1 Mb까지 정규화된 로그–로그 연산 스케일링을 비교하는 대화형 탐색기](../assets/interactive/ch14-arch-scaling.png)

</iframe>

팽창 CNN, 밀집 트랜스포머, 준이차 상태 공간 또는 Hyena 연산자를 대조해 보면 `GATAAG`와 `TATAA` 모티프 사이에 정보가 전달되는 경로와 더불어 1 kb(1.0×)에서 1 Mb까지의 정확한 정규화 점근 연산량 증가가 드러납니다. 선형 `O(L)` CNN과 Mamba 스캔은 1,000배, `O(L log₂ L)` HyenaDNA FFT 합성곱은 2,000배 늘어나는 데 비해 밀집 `O(L²)` 트랜스포머 어텐션은 10⁶배로 폭증합니다.

![DNALONGBENCH에서 비지도 DNA 언어 모델과 지도 전문 모델 비교 및 하이브리드 수렴](../assets/figures/ch14_fig02_dnalongbench_glm_vs_supervised.png)

**그림 14-2. 비지도 DNA 언어 모델과 지도 전문 모델의 장거리 벤치마크 비교 및 하이브리드 수렴.** (a) 최대 1 Mb에 걸친 DNALONGBENCH 5과제 평가(Cheng et al. 2025)로 과제 특화 지도 모델이 다섯 벤치마크 모두에서 파인튜닝된 HyenaDNA와 Caduceus를 앞섭니다. 인핸서–표적 유전자(450 kb AUROC: ABC 0.926 vs HyenaDNA 0.828, Caduceus-Ph 0.826, Caduceus-PS 0.821, CNN 0.797), 조절 활성(197 kb 평균 PCC: Enformer 0.574 vs CNN 0.431, Caduceus-Ph 0.349, HyenaDNA 0.347), eQTL 예측(450 kb AUROC: Enformer 0.681 vs Caduceus-Ph 0.565, Caduceus-PS 0.537, CNN 0.528, HyenaDNA 0.514), 전사 개시(100 kb 1-bp PCC: Puffin-D 0.733 vs HyenaDNA 0.132, Caduceus-Ph 0.109, Caduceus-PS 0.108, CNN 0.042), 3차원 접촉 지도(1 Mb SCC: Akita 0.230 vs Caduceus-Ph 0.133, Caduceus-PS 0.127, HyenaDNA 0.115, CNN 0.015)입니다. (b) 상단 왼쪽: DART-Eval QTL AUROC(Brixi et al. 2026)에서 ChromBPNet(0.77 caQTL / 0.89 dsQTL)이 제로샷 Evo 2 40B(0.58 / 0.66)와 NT(0.52 / 0.61)를 앞섭니다. 상단 오른쪽: NTv3의 사전학습–후학습 수렴(약 9조 뉴클레오타이드로 사전학습하고 15,889개 트랙으로 후학습한 1-Mb U-Net + 트랜스포머로 옥수수 발현 R² = 0.75 vs AgroNT-1B 0.54, 인간 DNase PCC 0.753 / 0.755 vs ChromBPNet 0.704 / 0.717; Boshar et al. 2025)입니다. 하단: indel/설계(Evo 2; *BRCA1* 릿지 AUROC 0.95, AUPRC 0.88), 진화적 SNV 제약(GPN-MSA / GPN-Star), 세포 유형 특이적 트랙 및 3차원 접촉(Enformer, Borzoi, AlphaGenome, NTv3)에 걸친 모델 계열 선택 요약입니다.

---

## 생물학적 응용과 실증 사례 연구

### 원거리 인핸서, 구조 변이 및 일배체형 규모 유전자좌

장문맥 유전체 모델은 조절 논리가 수십 킬로염기에서 메가염기에 걸쳐 펼쳐지는 네 가지 생물학적 문제를 겨냥합니다. 첫째, 100 kb에서 1 Mb에 이르는 structural variant(결실, 중복, 역위)는 CTCF 인슐레이터(insulator)를 제거하고 인접한 TAD를 융합해 인핸서–프로모터 접근성을 재배선할 수 있으며 131-kb 창은 재배열된 도메인을 잘라 버리므로 이런 사건을 분석하려면 HyenaDNA, Evo 2, NTv3, AlphaGenome, Orca 같은 진정한 1-Mb 모델이 필요합니다. 둘째, 원거리 인핸서–프로모터 조절은 두 요소를 하나의 연속된 창 안에 함께 담아야 합니다. 겸상적혈구병과 β-지중해빈혈에서 태아 헤모글로빈 억제를 관장하는 *BCL11A* 유전자좌에서는 12-kb 복합 적혈구 인핸서가 *BCL11A* 자체의 인트론 2 안에 자리하며 *BCL11A* 전사 개시점 하류 +55, +58, +62 kb 위치에 DNase 과민성 피크를 지닙니다. 인간의 적혈구 활성은 h+58 kb(GATA1 결합 모티프)와 h+55 kb(ATF4 모티프)에 집중되는 반면 생쥐의 활성은 m+62 kb에서 정점을 이룹니다([Canver et al. 2015, Nature](https://doi.org/10.1038/nature15521); [Fontana et al. 2025, Cell Reports Medicine](https://doi.org/10.1016/j.xcrm.2025.102376)). 비만 연관 *FTO* 유전자좌에서는 실험적 3차원 염색질 구조, eQTL, CRISPR 섭동(perturbation) 분석을 통해 *FTO* 인트론 위험 변이가 멀리 떨어진 호메오박스 유전자 *IRX3*(약 500 kb 거리)과 *IRX5*(약 1.2 Mb 거리)를 조절한다는 사실이 밝혀졌습니다. 이 실험적 발견은 인간 GWAS 유전자좌를 계산 모델링할 때 메가염기 창이 생물학적으로 왜 필수적인지 직접 보여 줍니다. 셋째, 일배체형 규모 분석은 100–500 kb 블록에 걸쳐 연관된 약물유전체 또는 복합 이형접합(compound-heterozygous) allele의 위상 결정된(phased) *cis*-조합을 평가합니다. 넷째, 유전자좌 전역 fine-mapping(정밀 매핑)은 염색질 접촉 및 섭동 지도와 함께 전체 linkage disequilibrium(연관 불평형) 구간에 걸쳐 후보 원인 allele을 점수화합니다.

### 실증 사례 연구: Orca 3차원 구조와 Evo 2 비-SNV 해석

메가염기 3차원 염색질 접힘 모델링과 메가염기 indel 점수화를 나란히 비교하면 지도 방식과 아키텍처가 실제 생물학적 정확도를 어떻게 좌우하는지 드러납니다. 3차원 유전체 모델링에서 1 Mb부터 256 Mb까지 실험 Micro-C 및 Hi-C 접촉 행렬로 직접 학습한 다중 척도 지도 계층형 인코더–디코더 CNN인 **Orca**는([Zhou 2022, Nature Genetics](https://doi.org/10.1038/s41588-022-01065-4)) 보류 염색체 전반에서 H1-ESC 인간 배아줄기세포 0.78–0.85, HFF 섬유아세포 0.73–0.79의 실험 접촉 지도 피어슨 상관계수를 기록하며 마주 보는 CTCF 경계 TAD를 해상하고 발달 및 암 유전체에서 구조적 결실이나 재배열이 인접 도메인을 융합해 이소성 인핸서–프로모터 접촉을 만드는 과정을 예측했습니다. Orca와 Akita를 DNALONGBENCH(**그림14-2a**)와 대비하면 결정적 교훈이 얻어집니다. 비지도 1-Mb HyenaDNA나 131-kb Caduceus 백본에 쌍별 접촉 헤드를 붙여 1-Mb Hi-C 행렬로 파인튜닝해도 층화 보정 상관계수가 0.115–0.133에 그쳐 지도 모델 Akita(0.230)와 다중 척도 지도 모델 Orca에 크게 뒤처집니다(Cheng et al. 2025). 반면 코딩 및 비코딩 삽입과 결실 점수화에서는 인과 단일 뉴클레오타이드 메가염기 하이브리드가 단일 마스크 BERT 모델에 비해 뚜렷한 강점을 발휘합니다. Evo 2(Brixi et al. 2026)에서 제로샷 전장 서열 우도 변화는 ClinVar 코딩 비-SNV 1,236개, 비코딩 비-SNV 3,894개, *BRCA1* 비코딩 SNV 1,125개에서 시험된 모든 모델을 선도했고 Evo 2 40B 임베딩 기반 경량 릿지 분류기는 789개 벤치마크 변이에서 *BRCA1* AUROC 0.95와 AUPRC 0.88을 달성했습니다. 희소 오토인코더 프로빙은 병원성 indel이 해독틀이나 스플라이스 접합부를 깨뜨릴 때 Evo 2의 프레임시프트와 조기 종결 특성(`f/24278`)과 엑손 경계 특성(`f/1050`, `f/25666`)이 선택적으로 발화함을 입증했고(**그림14-1c**) Enformer와 Borzoi의 추론 시 안내는 세포 유형 특이적 chromatin accessibility에서 실험 AUROC 0.92–0.95로 검증된 합성 서열을 산출했습니다(Brixi et al. 2026). 임상 코호트 전반에서 자폐스펙트럼장애(autism spectrum disorder, ASD)의 희귀 코딩 및 구조 mutation 스펙트럼이 확립된 *SHANK3* 같은 복합 신경발달 유전자좌에서는([Leblond et al. 2014, PLoS Genetics](https://doi.org/10.1371/journal.pgen.1004580)) 임상 해석 시 indel용 인과 메가염기 사전 정보와 지도 세포 유형 후성유전체(epigenome) 모델, 가족 분리, 기능 검증을 함께 통합합니다.

---

## 남은 과제와 전망

네 가지 공학적 및 생물학적 과제가 차세대 장문맥 유전체 모델링의 방향을 규정합니다. 첫째, 선형 `O(L)`이나 `O(L log L)` 확장성에도 수십억 매개변수 1-Mb 모델 학습에는 여전히 막대한 연산이 필요합니다. Evo 2는 9조 뉴클레오타이드에 H100 GPU 2,000장 이상을 수개월 투입한 반면 NTv3는 8M–650M 매개변수로 강력한 기능 예측을 냈고 GPN-MSA(13장)는 A100 GPU 4장으로 3.5시간 만에 학습했습니다. 이러한 연산 비대칭성 때문에 광범위한 학계 채택을 위해서는 매개변수 효율적 적응, 증류, 투명한 생물안전 제외 기준을 갖춘 공개 가중치 관리, 소형 후학습 하이브리드가 필수적입니다. 둘째, DNA 서열만으로는 세포 문맥이 부족합니다. 똑같은 1-Mb 유전자좌가 뇌, 면역, 발달 계통에서 어떻게 다르게 작동하는지 예측하려면 DNA 인코더를 후성유전체 트랙, 단일세포(single-cell) 전사체, 능동 학습(active learning) 실험 선별(예: *BCL11A*나 *FTO*–*IRX3*/*IRX5* 같은 원거리 인핸서의 CRISPRi 또는 MPRA 검증)과 결합해야 합니다. 셋째, 기전적 해석 가능성은 여전히 활발한 연구 영역입니다. 합성곱 필터와 상태 공간 순환은 어텐션 지도보다 직관적 시각화가 어렵지만 Evo 2의 희소 오토인코더(HOCOMOCO v12 모티프 복원율 70%)는 임상 배치 전 *in silico* 돌연변이 유발(*in silico* mutagenesis)과 함께 구조화된 딕셔너리 학습(dictionary learning)이 단일 의미 유전체 특성을 드러낼 수 있음을 보여 주었습니다. 넷째, 1-Mb 창조차 단일 통과로 3.2 Gb(32억 bp) 인간 유전체의 최대 약 0.03%만 다루므로 염색체 규모 모델링(50–250 Mb)으로 나아가려면 긴 창이 국소 조성 대리 변수가 아니라 실제 물리적 염색질 루핑을 포착하는지 DNALONGBENCH 같은 엄격한 보류 벤치마크로 검증해야 합니다.

HyenaDNA의 인과 `O(L log L)` FFT 합성곱, Mamba의 `O(L)` 선택적 상태 공간 순환, Caduceus의 양방향 역상보 등변 블록, Evo 2와 NTv3 같은 멀티 하이브리드 모델에 이르는 준이차 서열 연산자는 킬로염기에서 메가염기 유전자좌 전반의 `O(L²)` 어텐션 메모리 장벽을 영구히 제거했습니다. 그러나 DNALONGBENCH, DART-Eval, TraitGym의 통제 평가는 서열 도달 거리만으로는 결코 충분하지 않음을 입증합니다. 비지도 장문맥 사전학습은 비-SNV indel 점수화와 유도 서열 설계에 강하고 진화적 정렬은 멘델 SNV 제약의 중심축을 이루며 세포 유형 특이적 chromatin accessibility, eQTL, 3차원 염색질 접촉에는 기능적 지도 학습이나 후학습이 여전히 필수적입니다. 4부 전반에 걸쳐 자연어 트랜스포머(11장)와 전이 학습의 기초(12장)에서 BERT 계열 및 MSA 조건부 인코더(13장)와 메가염기 준이차 하이브리드(14장)까지 정적 DNA 서열 모델링을 살펴보았으므로 이제 5부에서는 정적 유전체에서 개별 세포 단위로 측정하는 동적 세포 상태 유전자 발현으로 넘어가 15장의 단일세포 오믹스(single-cell omics)부터 탐구합니다.
