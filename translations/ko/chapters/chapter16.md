# 16장. 상태 공간 모델, long convolution과 sub-quadratic 하이브리드

모델이 염기 1,000,000개를 토큰 하나에 염기 하나씩 담아 읽는다고 가정해 봅시다. 각 위치를 자기 자신까지 포함한 모든 위치와 비교하면 순서를 구별한 위치 쌍은 모두 1,000,000,000,000개입니다. 모델은 모든 쌍을 직접 비교하지 않고 염기를 하나씩 읽으면서 어떻게 먼 인핸서의 정보를 전달할 수 있을까요?

밀집 셀프 어텐션에서는 층마다 헤드 하나가 순서가 있는 위치 쌍 `L²`개를 비교합니다. 실제로 조절 부위와 표적 유전자 사이의 거리가 메가베이스에 이르는 경우도 있습니다. *LMBR1*의 5번 인트론(intron) 안에 자리한 *SHH* 사지 인핸서(ZRS)는 인간에서 약 1 Mb, 생쥐에서 약 848 kb 떨어진 *SHH*를 조절하며([Lettice et al. 2003](https://doi.org/10.1093/hmg/ddg180), [Bower et al. 2025](https://doi.org/10.1038/s41586-025-09221-6)) *MYC*와 *SOX9*을 조절하는 원거리 조절 영역은 0.2에서 1.8 Mb에 걸쳐 있습니다([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4)). 각 locus의 생물학적 특성을 면밀히 살펴보는 일은 인핸서와 표적 유전자 사이의 거리를 과대평가하지 않도록 막아 주기도 합니다. *IRF6* 구순열 인핸서 MCS9.7은 *IRF6* 상류 9.7에서 22 kb에 자리하며 검증된 원인 변이 `rs11119348`은 −10 kb, `rs661849`는 −22 kb 위치에 있습니다([Kumari et al. 2025](https://doi.org/10.1038/s41467-025-61734-w)). 수 kb에서 Mb 규모에 걸친 결실(deletion), 중복(duplication), inversion 같은 structural variant와 phasing된 haplotype, 긴 인트론 역시 끊기지 않는 연속 서열을 요구합니다. 희소 어텐션(Longformer와 BigBird), 슬라이딩 윈도우, 저해상도 빈 풀링 같은 초기 트랜스포머 우회책은 임의의 경계를 만들거나 전역 혼합 전에 염기 수준 문법을 흐려 버렸습니다. 단일 염기 해상도에서 `O(L²)` 장벽을 깨려면 `O(L log L)` 또는 `O(L)`로 증가하는 **sub-quadratic 서열 연산자**(sub-quadratic sequence operator, 서열 길이 L에 대해 O(L²)보다 낮은 점근적 연산 복잡도를 갖는 연산자)가 필요했습니다.

<iframe src="../assets/animations/attention-cost.html?v=2" title="모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교" loading="lazy" style="display:block;width:100%;height:540px;margin:1.5em 0 1em;border:0">

![모든 염기 쌍 비교와 한 번의 통과로 수행하는 상태 갱신 비교](../assets/animations/attention-cost.png)

</iframe>

이 애니메이션은 작업량을 직접 셉니다. 왼쪽에서 작은 사각형 하나는 두 염기 사이의 비교 한 번을 뜻하므로 *n*개 염기 서열은 *n* × *n* 정사각형을 채웁니다. 오른쪽에서 상태를 유지하는 모델은 서열을 한 번 읽으며 *n*번 상태를 갱신합니다. 서열 길이가 두 배가 될 때마다 정사각형은 네 배 많은 비교가 필요하지만 단일 통과는 두 배의 갱신만 필요합니다. 여기서는 단계 수만 비교하며 한 단계의 실제 연산 비용은 모델마다 다릅니다.

<iframe src="../assets/interactive/ch16-receptive-field.html" title="1 kb에서 1 Mb까지 유전체 입력 문맥 구간과 밀집 어텐션 메모리를 살피는 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:734px;margin:1.5em 0 1em;border:0">

![1-Mb genome 영역에서 단일 헤드 float32 밀집 어텐션의 정확한 메모리 사용량과 개념적 도달 거리를 표시하는 대화형 유전체 입력 문맥 구간 탐색기](../assets/interactive/ch16-receptive-field.png)

</iframe>

어텐션 헤드(attention head) 하나를 생각해 봅시다. 모든 점수를 항목당 4바이트인 정사각 float32 배열에 저장하면 십진 단위로 토큰 1,000개에서 4 MB, 100,000개에서 40 GB, 1,000,000개에서 4 TB가 듭니다. FlashAttention은 정확한 밀집 어텐션(dense attention)을 블록 단위로 계산하므로 그 배열 전체를 저장하지 않아도 됩니다. 쌍별 상호작용의 수는 여전히 제곱으로 늘어납니다([Dao et al. 2022](https://doi.org/10.48550/arxiv.2205.14135)).

---

## Sub-quadratic 서열 연산자와 하이브리드 아키텍처

네 가지 아키텍처 계열이 공간 다운샘플링 없이 긴 단일 뉴클레오타이드 DNA 서열을 처리하며(**그림16-1**~**그림16-4**) 밀집 `O(L²)` 어텐션 층의 대부분 또는 전부를 대체하는 대신 메모리 용량, 방향성, 가닥 대칭성, 연관 정보 검색(associative recall) 사이에서 서로 다른 절충점을 선택합니다.

첫째, **암묵적 long convolution**(HyenaDNA, **그림16-1**)은 소형 MLP로 상대 위치에서 전역 필터를 생성하고 원소별 게이팅(gating)과 함께 **고속 푸리에 변환**(Fast Fourier Transform, FFT)으로 `O(L log L)` 시간에 계산합니다. 둘째, **상태 공간 모델**(state-space model, SSM)은 고정 크기의 은닉 상태 `h_t`를 순차적으로 갱신해 전체 서열을 `O(L)` 시간에 처리하고 자기회귀 생성에서는 단계당 `O(1)` 메모리만 사용하며 **Mamba**는 `B(t)`, `C(t)`와 단계 크기 `Δ(t)`를 현재 염기 `x(t)`에 조건화하고 대각 행렬 `A`는 고정해 고정 S4 점화식을 **선택적 상태 공간 모델**(selective state-space model)로 발전시켰습니다(**그림16-2**, **표16-1**). 셋째, **양방향 및 역상보 등변 SSM**은 이중 가닥 DNA의 대칭성을 반영합니다. **BiMamba**는 정방향과 역방향 `O(L)` 스캔을 융합하고 **Caduceus-PS**는 채널 분할 MambaDNA 블록 안에 **역상보 등변성**(reverse-complement equivariance, RC equivariance)을 내장하며(**그림16-3c**) 역상보 일관성 규제(reverse-complement consistency regularization, RCCR)는 파인튜닝 손실로 가닥 일관성을 강제합니다. 넷째, **멀티 하이브리드 아키텍처**(multi-hybrid architecture)는 sub-quadratic 블록 사이에 드물게 배치한 어텐션 층을 끼워 넣어(**그림16-4**) Evo 1과 Evo 2는 최대 1 Mb까지 다중 척도 Hyena 합성곱과 회전 어텐션(rotary attention)을 짝짓고 HybriDNA는 Mamba2와 트랜스포머 블록을 7:1로 교차 배치하며 JanusDNA는 이중 Mamba 및 16개 전문가 혼합(mixture of experts, MoE) 스택을 마스크드 FlexAttention 융합과 결합합니다.

![같은 서열 위에 놓은 가중치 다섯 개짜리 필터와 서른 개짜리 필터, 그 옆의 큰 정사각형과 점](../assets/figures/ch16_fig01_a_filter_as_long_as_the_input.png)

**그림 16-1. 서열만큼 길 수 있는 필터.** (a) 필터는 현재 염기와 앞의 염기마다 가중치(호박색)를 곱해 현재 염기(남색)의 값을 계산합니다. 짧은 필터는 가까운 염기(연한 남색)만 씁니다. HyenaDNA에서는 작은 신경망이 거리마다 가중치를 내놓으므로 위치마다 가중치를 저장하지 않아도 필터가 서열의 처음까지 닿습니다. 가중치는 예시입니다. (b) 염기 100만 개에 필요한 연산 수이며 넓이는 수에 비례합니다. 위는 어텐션의 1조 번이고 아래는 긴 필터의 2,000만 번입니다. 푸리에 변환 덕분에 긴 필터가 이만큼 저렴합니다(화살표가 가리키는 작은 점이며 끊긴 고리는 자리만 표시합니다).

![0.90과 0.22에 점이 있는 내려가는 곡선과, 두 가지 입력 전후의 상태를 나타낸 막대](../assets/figures/ch16_fig02_one_step_of_a_state.png)

**그림 16-2. 기억을 얼마나 바꿀지 정하는 입력.** (a) 상태 공간 모델은 염기마다 상태의 일부를 남기며 걸음이 커질수록 남는 비율이 줄어듭니다. Mamba에서는 입력이 걸음의 크기를 정합니다. (b) 반복 서열에서 걸음이 작으면 상태(남색)가 거의 그대로 남고 새 내용(호박색)은 조금만 들어옵니다. motif에서 걸음이 크면 상태는 4분의 1보다 적게 남습니다. 걸음은 감쇠를 −1로 둔 예시이며 학습된 모델의 값이 아닙니다.

![한 염기에서 만나는 화살표 두 개, 평균을 내는 두 번의 계산, 그리고 출력 채널이 서로 바뀐 두 입력](../assets/figures/ch16_fig03_both_strands.png)

**그림 16-3. 두 방향과 두 가닥을 함께 쓰는 세 가지 방법.** (a) BiMamba는 서열을 양쪽 끝에서 읽고 염기마다 두 상태를 더합니다. 산호색 칸은 변이의 예입니다. 두 번 모두 같은 가닥을 읽습니다. (b) Caduceus-Ph는 서열과 그 역상보 서열을 두 번에 나누어 읽고 예측을 평균합니다. (c) Caduceus-PS는 한 번만 읽습니다. 역상보 서열을 넣으면 두 채널이 자리를 바꾸고 방향이 뒤집힐 뿐 나머지는 달라지지 않습니다. 트랙은 예시입니다.

![호박색, 청록빛 파랑, 남색의 얇은 판을 쌓은 다섯 더미](../assets/figures/ch16_fig04_stacks_of_layers.png)

**그림 16-4. 많은 저렴한 층에 더한 몇 개의 어텐션 층.** 판 하나가 층 하나입니다. Evo 1에는 긴 합성곱 29개와 어텐션 3개가 있습니다. Evo 2는 짧은, 중간, 긴 합성곱과 어텐션으로 된 단위를 되풀이하며 그림은 한 단위입니다. HybriDNA는 상태 공간 층 일곱 개 뒤에 어텐션 층 하나를 둡니다. JanusDNA는 방향마다 한 더미를 쌓고 어텐션으로 합치며 전문가 층은 그리지 않았습니다. Evo 1과 Evo 2의 층 순서와 HyenaDNA의 층 수는 모식도입니다. 이름 아래에 사전학습에서 쓴 가장 긴 입력을 적었습니다.

**표 16-1. Mamba의 상태 공간 매개변수와 유전체 필터링 역할.**

| 상태 공간 매개변수 | 수학적 정의 | 입력 의존성 | 유전체 필터링 역할 |
|---|---|---|---|
| `A` | 대각 행렬의 초깃값 `A_n = −(n + 1)` | 학습 가능, 모든 위치에서 공유 | 이산화 이전의 기본 지수 기억 감쇠 시간 척도 설정 |
| `B(t)` | `Linear_B(x(t))` | 입력 의존 | 현재 염기를 은닉 상태 `h_t`에 기록하는 강도 제어 |
| `C(t)` | `Linear_C(x(t))` | 입력 의존 | 어떤 상태 특성을 출력 `y_t`로 읽어 낼지 선택 |
| `Δ(t)` | `Softplus(Linear_Δ(x(t)))` | 입력 의존 | 단계 크기(`Ā_t = exp(Δ_t A)`)를 조절해 motif 보존 또는 반복 구간 건너뛰기 |

**표16-1**에서 `A`의 대각 성분은 상태의 각 성분이 얼마나 빠르게 줄어들지 정합니다. 모델은 학습으로 이 값을 정한 뒤 하나의 서열 안에서는 어느 위치에서나 같은 값을 씁니다. 반면 `B(t)`, `C(t)`, `Δ(t)`는 각 위치의 입력에 따라 달라지므로 앞선 상태를 얼마나 유지하는지도 위치마다 다를 수 있습니다.

---

## HyenaDNA, 연속 상태 공간 모델과 선택적 Mamba

암묵적 MLP 매개변수화 long convolution과 순차 게이팅을 사용하는 causal(현재 위치까지의 정보만 참조하는 디코더 전용) 단일 뉴클레오타이드 DNA 모델인 **HyenaDNA**는 일반 Hyena 연산자를([Poli et al. 2023](https://doi.org/10.48550/arxiv.2302.10866)) 인간 hg38 DNA에 적용해 단일 염기 사전학습을 최초로 1 Mb(1,048,576 bp)까지 확장했습니다([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872); **그림16-1**). 매개변수 0.4M에서 6.6M 규모에서 다음 뉴클레오타이드 causal language modeling(CLM)으로 사전학습된 HyenaDNA는 구성 요소 제거 실험(ablation)에서 양방향 변형이 8개 데이터셋 중 7개에서 정확도가 떨어지자 엄격한 단방향 구조를 유지했습니다([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)). 각 블록은 입력 *X*를 데이터 의존적 스트림으로 투영한 뒤 2차 점화식 `v * Conv(x_k * Conv(x_q))`로 혼합합니다(여기서 `*`는 원소별 게이팅이며 각 causal 필터 `γ_θ(t)`는 소형 위치 MLP로 암묵적으로 매개변수화됩니다). **고속 푸리에 변환**(Fast Fourier Transform, FFT)으로 길이 *L*의 합성곱을 계산하면 합성곱당 `O(L log₂ L)`(고정 차수 `O(L log L)`, 다차수 `O(L log² L)`)의 비용만 들어 `L × L` 어텐션 행렬 없이 1 Mb에서 2층 밀집 트랜스포머보다 최대 160배 빠르게 학습하며 종 분류, 염색질 벤치마크, Mb 규모 LINE, SINE 및 tandem repeat 배열 구조 전반에서 정확한 SNV(single-nucleotide variant) 경계를 보존합니다([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)).

> **[선택 심화: 수학]**
>
> *고속 푸리에 변환과 합성곱 정리(Fast Fourier Transform and the Convolution Theorem)*
>
> 길이 *K*의 합성곱 필터 *H*를 길이 *L*의 DNA 서열 *X*에 직접 밀며 적용하면 `O(L × K)`회의 곱셈-덧셈 연산이 필요해 다시 `O(L²)`로 돌아갑니다(`K ≈ L`인 경우). 합성곱 정리는 서열 영역의 선형 합성곱을 주파수 영역의 원소별 곱셈 `*`과 등가로 연결합니다.
>
> `Conv(X, H) = IFFT(FFT(X) * FFT(H))`
>
> 정방향 FFT는 `O(L log₂ L)`, 주파수 곱셈은 `O(L)`, 역방향 IFFT는 `O(L log₂ L)`의 비용이 듭니다. *L* = 1,000,000 bp에서 `L × log₂(L)`은 약 2 × 10⁷회 연산에 불과해 이차 어텐션의 10¹²회 쌍별 비교와 대비되며 `L × L` 행렬 없이 Mb 규모 수용장을 구현합니다.

HyenaDNA가 정적 주파수 영역 커널에 의존하는 반면 **상태 공간 모델**(state-space model, SSM)은 연속 시간 선형 시스템에서 출발해 1차원 입력 `x(t)`를 받아 잠재 상태(latent state) `h(t)`를 상태 방정식 `h′(t) = A h(t) + B x(t)`에 따라 변화시키고 출력 방정식 `y(t) = C h(t)`로 출력을 생성합니다. 이 미분방정식을 염기 단위로 계산하는 한 가지 방법은 단계 크기 `Δ_t`를 쓰는 **영차 홀드 이산화**(zero-order hold discretization, ZOH discretization)입니다. 한 단계 동안 입력을 일정하게 두고 `Δ_t A`의 역행렬이 존재한다고 가정하면 `Ā_t = exp(Δ_t A)`와 `B̄_t = (Δ_t A)⁻¹(exp(Δ_t A) − I) Δ_t B_t`(1차 대각 층에서는 `B̄_t ≈ Δ_t B_t`로 근사)가 얻어져 이산 점화식 `h_t = Ā_t h_{t−1} + B̄_t x_t`와 `y_t = C_t h_t`를 이룹니다. **구조화 상태 공간 모델**(Structured State Space, S4)에서 HiPPO로 초기화한 상태 행렬은 모델이 긴 입력 이력을 요약하는 데 도움이 되며 학습 과정에서 바뀔 수 있습니다. 선형 시불변 층은 어느 위치에서나 같은 갱신 규칙을 쓰지만 새 상태는 입력과 이전 상태에 따라 달라집니다([Gu et al. 2021b](https://doi.org/10.48550/arxiv.2111.00396)).

**Mamba**는 `B(t)`, `C(t)`, `Δ(t)`를 `x(t)`의 직접적인 입력 의존 투영으로 만들고 구조화 대각 행렬 `A`(S4D-Real 초기화에서 `A_n = −(n + 1)`)는 모든 위치에서 공유합니다([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752); **표16-1**). `A_n < 0`이므로 작은 단계 크기 `Δ_t → 0`은 `Ā_t = exp(Δ_t A) → 1`과 `B̄_t → 0`으로 이끌어 이전 상태 `h_{t−1}`이 거의 그대로 유지됩니다. `Δ_t`가 커지면 이전 상태에서 남는 몫이 줄어듭니다. 모델이 어떤 서열의 정보를 유지할지는 학습에 따라 달라집니다. 시간에 따라 변하는 매개변수는 정적 FFT 합성곱으로 계산할 수 없으므로 Mamba는 GPU SRAM을 활용하도록 연산을 융합한 하드웨어 최적화 **parallel associative scan**(결합법칙을 이용해 누적 상태를 병렬로 계산하는 연산)을 사용해 학습 시 `O(L)` 작업량과 `O(log L)` 병렬 깊이로, 자기회귀 생성 시에는 서열 길이와 무관하게 크기가 일정한 `O(1)`의 순환 상태로 실행됩니다. 1-Mb(`2²⁰ bp`) 대형 유인원 5종 분류(**그림16-5**)에서도 선택적 상태 스케일링은 HyenaDNA를 뚜렷하게 앞섰으며 무작위 기준 20.0% 대비 Mamba-7M이 81.31%, Mamba-1.4M이 71.67%를 기록해 HyenaDNA-1.4M의 54.87%를 크게 상회했습니다([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752)).

![사람, 침팬지, 보노보, 고릴라의 머리와 그 옆의 54.87%, 71.67%, 81.31% 막대](../assets/figures/ch16_fig05_five_great_apes.png)

**그림 16-5. 대형 유인원 5종을 구별하는 데 도움이 되는 선택적 상태.** DNA 염기 약 100만 개를 읽고 종을 맞힌 정확도이며 모델 아래에 가중치 수를 적었습니다. 점선은 다섯 종 가운데 아무렇게나 골랐을 때의 20.0%입니다. 다섯째 종인 오랑우탄은 그리지 않았습니다. 자료: [Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752).

<iframe src="../assets/animations/selective-state.html?v=2" title="Motif, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![Motif, 반복 서열, TATA 박스를 읽는 동안 고정 크기 상태가 유지하는 정보](../assets/animations/selective-state.png)

</iframe>

애니메이션에서 각 글자의 너비는 상태 갱신 방정식으로 계산했을 때 해당 염기가 여전히 차지하고 있는 상태 비중을 뜻합니다. 모든 염기에 똑같은 기록 강도를 쓰면 반복 서열이 앞선 `GATAAG` motif를 상태에서 밀어냅니다. 기록 강도가 입력에 따라 달라지면 반복 서열은 거의 기록되지 않아 모델이 TATA 박스에 도달할 때도 motif가 그대로 남아 있습니다. 여기 표시된 기록 강도는 학습된 모델의 가중치가 아니라 고정 예시 값입니다.

---

## 양방향 BiMamba, Caduceus와 역상보 대칭성

단방향 모델은 한 가닥에서 5′→3′ 방향으로만 DNA를 읽으므로 염색체 생물학의 두 핵심 성질을 빠뜨립니다. 조절 문법은 상류와 하류 양측의 주변 motif에 모두 의존하며 전사인자 결합 부위, 인핸서, 열린 염색질은 두 상보 가닥 어느 쪽에서도 동등하게 작동합니다.

`O(L)` 시간 안에 양방향 문맥을 포착하기 위해 **BiMamba**는 공유 투영으로 선택적 Mamba 스캔을 정방향(5′→3′)과 역방향(3′→5′)으로 모두 실행하고 매 염기에서 두 은닉 상태를 합산(`h_bi = h_fwd + h_bwd`)해 상류 인핸서와 하류 프로모터 신호가 중간 변이 위치에서 직접 만나도록 합니다([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234); **그림16-3a**).

<iframe src="../assets/animations/ssm-discretization-bimamba.html?v=2" title="양측 motif를 가로지르는 선택적 상태 공간 이산화와 양방향 BiMamba 상태 융합" loading="lazy" style="display:block;width:100%;height:585px;margin:1.5em 0 1em;border:0">

![중앙 변이 위치에서 기억 보존을 제어하는 선택적 상태 공간 단계 크기와 정방향 및 역방향 BiMamba 상태 융합](../assets/animations/ssm-discretization-bimamba.png)

</iframe>

감쇠 계수가 `A = −1.0`으로 고정된 이 예시 상태 셀에서 단계 크기 `Δ(t)`는 보존율 `Ā_t = exp(Δ_t A)`와 기록 가중치 `B̄_t`를 함께 결정합니다. 큰 단계(`Δ(t) = 0.85`, `Ā_t = 0.43`)는 정보성 motif(`GATAAG`와 `TATAAA`)를 강하게 기록하는 반면 아주 작은 단계(`Δ(t) = 0.05`, `Ā_t = 0.95`)는 중간 반복 구간을 지나며 저장된 motif를 거의 변형 없이 유지하며 운반합니다. 정방향과 역방향 선택 스캔을 융합하면 학습된 모델 가중치가 아닌 고정 예시 매개변수로 `h_bi = h_fwd + h_bwd`가 `O(L)` 시간에 산출됩니다.

**Caduceus**는 매개변수 470K에서 7.7M 규모와 검증된 최대 문맥 길이 131 kb(131,072 bp)를 갖춘 인간 hg38 단일 뉴클레오타이드 마스크드 언어 모델에서 양방향성을 입력 DNA를 뒤집고 상보 치환할 때 은닉 표현과 예측이 결정론적이고 대칭적인 변환을 따르도록 보장하는 **역상보 등변성**(reverse-complement equivariance, RC equivariance)과 분리해 구현했습니다([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)). 이 131-kb 상한은 1-Mb 아키텍처와 다르므로 500-kb 결실 같은 structural variant는 구간 분할 없이 한 번에 처리할 수 없습니다. Caduceus는 두 가지 가닥 대칭 변형을 제공합니다(**그림16-3b**, **c**). **Caduceus-Ph**(사후 결합, post-hoc conjoining)는 RC 데이터 증강으로 BiMamba를 학습하고 추론 시 정방향과 역상보 예측을 평균하는 반면 **Caduceus-PS**(매개변수 공유, parameter sharing)는 채널 분할 MambaDNA 블록, 임베딩, 언어 모델 헤드 내부에 내재적 역상보 등변성을 내장해 추론 시 두 배 연산 없이도 입력을 역상보 변환하면 은닉 채널이 결정론적으로 치환되게 합니다([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)). Genomic Benchmarks 5-fold cross-validation(**그림16-6**)에서 Caduceus는 동급 CNN, HyenaDNA, 단방향 Mamba를 앞섰습니다. Human Enhancers Ensembl은 74.4%(CNN-264K)에서 84.9%(HyenaDNA-436K), 86.2%(Mamba-468K), 89.3%(Caduceus-Ph-470K), 90.0%(Caduceus-PS-470K)로 올랐고 Human Open Chromatin Regions(OCR)는 같은 다섯 모델에서 69.8%에서 78.3%, 81.5%, 82.8%, 81.8%로 향상되었으며 Coding 대 Intergenic 분류는 89.2%, 90.4%, 90.4%, 91.5%, 91.0%를 기록했습니다([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)).

![모델마다 한 줄씩 다섯 줄에 놓은 열린 염색질, 인핸서, 코딩 서열의 정확도 점](../assets/figures/ch16_fig06_five_small_models.png)

**그림 16-6. 조절 DNA에서 가장 크게 도움이 되는 긴 시야와 두 가닥.** 가중치가 0.26M에서 0.47M개인 작은 모델 다섯 개의 Genomic Benchmarks 과제 세 가지 정확도입니다. 왼쪽부터 열린 염색질, 인핸서, 코딩 서열입니다. 모델은 사전학습 방법도 서로 다릅니다. 축은 65%에서 시작합니다. 자료: [Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234).

<iframe src="../assets/animations/both-strands.html?v=2" title="하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![하나의 DNA 분자를 단일 가닥과 양쪽 가닥에서 읽을 때의 차이](../assets/animations/both-strands.png)

</iframe>

애니메이션의 motif는 아래쪽 가닥에 놓여 있습니다. `GATAAG`를 학습한 모델이 위쪽 가닥만 읽으면 이를 `CTTATC`로 지나치지만 같은 분자를 뒤집으면 반응합니다. 양쪽 가닥을 반대 방향으로 읽어 결과를 더하면 DNA가 어느 방향으로 주어지든 motif 위치에서 신호가 나타납니다. 여기 표시된 신호는 학습된 모델 출력 대신 `GATAAG`와의 단순 일치 점수를 쓴 것입니다.

내재적 등변성은 전용 사전학습이 필요하지만 널리 쓰이는 NT-v2, DNABERT-2, HyenaDNA 같은 백본은 RC 데이터 증강 후에도 역상보 입력에서 예측이 뒤집히는 경우가 잦습니다. **역상보 일관성 규제**(reverse-complement consistency regularization, RCCR)는 아키텍처를 고치거나 추론 지연을 두 배로 늘리지 않고 파인튜닝 단계에서 이 공백을 해결합니다([Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)). RCCR은 지도 손실에 과제 특성을 반영한 벌점 항(task-aware penalty) `λ × D(ϕ(f_θ(x)), ϕ(Π f_θ(RC(x))))`를 추가해 대칭 KL 발산(symmetric KL divergence)이나 정렬된 제곱 오차 아래 `Π`로 위치 빈과 가닥 채널을 정렬합니다. NT-v2 스플라이스 부위 분류(**그림16-7**)에서 RCCR은 가닥 뒤집힘 비율(strand-flip rate, SFR)을 RC 증강의 0.043에서 0.024로 거의 절반으로 줄이면서 정방향-역상보 예측 상관(forward-to-RC correlation, RC-Corr)을 0.965에서 0.978로, MCC를 0.933에서 0.957로 끌어올렸습니다([Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)). 결정적으로 가닥 방향 자체가 레이블인 GENCODE v49 가닥 분류 음성 대조(negative control, 1,024-bp TSS 구간)에서는 RCCR(`λ = 0.5`) 적용 시 NT-v2 AUPRC가 0.9054에서 0.8930으로 하락해(**그림16-7b**) 역상보 대칭성은 가닥 불변 요소(strand-invariant element; 인핸서, 염색질 피크)에는 강제하되 본질적으로 가닥 방향성이 있는 출력(전사 방향, sense strand의 스플라이싱)에서는 꺼야 함을 입증했습니다([Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)).

![43칸과 24칸을 표시한 1,000칸짜리 판 두 개와, 올라가는 점수와 내려가는 점수](../assets/figures/ch16_fig07_agreement_of_the_strands.png)

**그림 16-7. 가닥이 중요하지 않을 때에만 도움이 되는 가닥 사이의 일치.** (a) 같은 DNA를 역상보 서열로 넣었을 때 달라진 NT-v2의 스플라이스 부위 예측(산호색)을 1,000개당 개수로 나타냈습니다. 왼쪽은 두 가닥으로 학습한 경우이고 오른쪽은 어긋나면 벌점을 주어 학습한 경우(RCCR)입니다. 칸의 위치에는 의미가 없습니다. (b) 벌점을 쓰기 전(회색)과 쓴 뒤의 점수입니다. 왼쪽의 스플라이스 부위 점수는 오릅니다. 오른쪽처럼 가닥을 맞히는 과제에서는 벌점이 해가 됩니다. 축은 0에서 시작하지 않습니다. 자료: [Ma 2025](https://doi.org/10.48550/arxiv.2509.18529).

---

## 멀티 하이브리드 Mb 모델: Evo 1, Evo 2, HybriDNA와 JanusDNA

순수 합성곱과 고정 크기 상태 공간 점화식은 선형 메모리와 높은 처리량을 제공하지만 수백 kb를 고정 차원 은닉 벡터에 압축하면 긴 중간 구간을 사이에 둔 위치에서 특정 key에 대응하는 value를 정확하게 검색하는 능력(associative recall)이 서서히 약화됩니다. 2024년부터 2026년 사이 긴 문맥 DNA 파운데이션 모델은 Mb 규모 전파의 대부분을 Hyena나 Mamba 층에 맡기고 정밀한 장거리 조회를 위해 드물게 배치한 어텐션 층을 끼워 넣는 **멀티 하이브리드 아키텍처**로 수렴했습니다(**그림16-4**).

<iframe src="../assets/animations/striped-hybrid-routing.html?v=2" title="멀티 하이브리드 백본에서 순수 상태 공간 기억 감쇠와 주기적 회전 어텐션 조회 비교" loading="lazy" style="display:block;width:100%;height:599px;margin:1.5em 0 1em;border:0">

![중간 블록을 지나며 순수 고정 크기 상태 공간의 정보 검색 성능이 저하되는 과정과 멀티 하이브리드 스택의 주기적 어텐션 층이 직접 장거리 조회를 수행하는 과정 비교](../assets/animations/striped-hybrid-routing.png)

</iframe>

이 40-블록 예시 트랙에서 순수 고정 크기 SSM은 중간 31개 배경 블록을 벡터 하나에 압축하므로 3′ query 위치에서 상류 key-value 쌍의 예시 정보 검색 점수가 0.38로 떨어집니다. Hyena나 Mamba2 일곱 층마다 주기적 회전 어텐션 한 층을 끼워 넣으면 query가 4번 위치를 직접 조회해 Mb 규모 연산의 대부분을 선형 복잡도로 유지하면서도 예시 정보 검색 점수를 0.94로 끌어올립니다. 이 점수들은 체크포인트 벤치마크 수치가 아니라 라우팅 방식을 설명하는 모의 예시입니다.

**Evo 1**은 32블록에 걸쳐 Hyena 29층과 회전 셀프 어텐션 3층을 교차 배치한 StripedHyena 기반 causal 단일 뉴클레오타이드 하이브리드(은닉 차원 4,096, 매개변수 7B, UTF-8 단일 염기 토큰)를 도입해 OpenGenome(원핵생물 3,000억 뉴클레오타이드, 2 × 10²² FLOPs에서 약 3,400억 토큰)으로 사전학습하고 RoPE 보간으로 131 kb까지 확장했습니다([Nguyen et al. 2024](https://doi.org/10.1126/science.ado9336)). 제로샷 Evo 1 우도는 원핵생물 단백질 및 non-coding RNA 변이 스캔(5S rRNA *r* = 0.64), 프로모터와 리보솜 결합 부위(ribosome-binding site, RBS) 조합에 따른 발현 수준(*r* = 0.41), 58개 미생물 genome 중 43개의 유전자 필수성(gene essentiality, AUROC 0.86과 0.81)을 포착했지만 OpenGenome에 진핵생물이 빠져 있어 인간 변이 스캔에서는 실패했습니다. **Evo 2**는 **StripedHyena 2**로 이 설계를 세균, 고세균, 진핵생물로 확장해(**그림16-4**) 매개변수 7B와 40B 규모에서 단거리 명시적(short explicit, SE), 중거리 규제(medium regularized, MR), 장거리 암묵적(long implicit, LI) Hyena 블록과 회전 어텐션을 번갈아 배치했습니다([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). 생물안전 병원체 제외 필터링을 적용한 OpenGenome2(9조 뉴클레오타이드)로 사전학습하고 중간학습(midtraining)을 거쳐 8 kb에서 1 Mb로 확장한 Evo 2는 1 Mb에서 밀집 트랜스포머보다 최대 3배 빠르게 실행되면서 Mb 전체 needle-in-a-haystack 검색 과제를 통과합니다.

**HybriDNA**([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807))는 단일 염기 해상도에서 명시적 위치 인코딩 없이 Mamba2 상태 공간 쌍대성(State-Space Duality, SSD) 층과 트랜스포머 블록을 7:1로 교차 배치해 845종 DNA로 사전학습한 300M, 3B, 7B 체크포인트를 최대 131 kb까지 확장했습니다(**그림16-4**). A100 GPU 기준 49,000토큰에서 HybriDNA는 FlashAttention-2 트랜스포머보다 3.4배 높은 학습 처리량을 내며 밀집 트랜스포머는 65,000토큰 부근에서 메모리 한계에 도달합니다([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807)). Genomics Long-Range Benchmark(LRB) 파인튜닝 원인 eQTL 예측(**그림16-8**)에서 문맥을 8 kb에서 32 kb와 131 kb로 넓히면 AUROC가 0.71에서 0.72와 0.74로 상승하고(제로샷 eQTL AUROC는 0.51 부근 유지) 에코 임베딩(echo embedding)은 7개 GUE 과제군 중 5개에서 7B 정확도를 높입니다([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807)).

![8, 32, 131 kb의 창 세 개와 0.71, 0.72, 0.74의 AUROC, 그리고 1과 3.4의 막대](../assets/figures/ch16_fig08_a_longer_window.png)

**그림 16-8. 열여섯 배 긴 창이 더하는 작은 정확도.** (a) 변이를 둘러싼 창을 실제 비율로 그리고 원인 eQTL 과제로 미세조정한 HybriDNA의 AUROC를 적었습니다. 미세조정하지 않으면 AUROC가 약 0.51로 무작위 선택(0.5)에 가깝습니다. (b) 49,000토큰에서 어텐션만 쓰는 모델(FlashAttention-2)을 1로 둔 학습 속도입니다. 자료: [Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807).

**JanusDNA**([Duan et al. 2025](https://doi.org/10.52202/085713-2314))는 마스크드 언어 모델(MLM)에서 손실 계산 대상이 전체 토큰의 약 15%로 제한되는 한계를 해소합니다. 독립된 두 개의 8층 단방향 Mamba 스택이 단일 뉴클레오타이드 hg38 DNA를 각각 정방향과 역방향으로 엄격히 인코딩하며 블록 절반에 걸쳐 Mamba 층과 16개 전문가 기반 **전문가 혼합**(mixture of experts, MoE) 피드포워드 층을 번갈아 배치합니다(**그림16-4**). 이어 마스크드 **FlexAttention** 융합 층이 좌우 주변 상태를 결합해 모든 염기를 온전한 양방향 문맥에서 예측함으로써 표준 MLM에서는 한 번의 서열 처리에서 약 15%의 토큰에 대해서만 손실을 계산하는 반면 JanusDNA에서는 **전체 토큰의 100%에 대해 손실을 계산**합니다(**그림16-9**; [Duan et al. 2025](https://doi.org/10.52202/085713-2314)). 131 kb까지 사전학습(단일 80-GB GPU에서 1 Mb까지 확장 가능)된 JanusDNA는 마스크드 기준 모델보다 거의 두 배 빠르게 학습하며(1,000스텝당 약 27분) Nucleotide Transformer 18개 과제 중 12개와 DNALONGBENCH eQTL 9개 데이터셋 중 8개에서 Caduceus-Ph를 앞서고 추론 시 사후 RC 평균을 적용해 가닥 특이적 스플라이스 부위를 제외한 대다수 과제를 개선합니다([Duan et al. 2025](https://doi.org/10.52202/085713-2314)). 15장의 U-Net 하이브리드 NTv3 및 다중 윈도우 Phenformer(가중치를 고정한 196-kb Enformer 창 512개 통합, 약 88 Mb; [Träuble et al. 2025](https://doi.org/10.48550/arxiv.2501.07737))와 함께 이 모델들은 현행 sub-quadratic 모델 지형을 이룹니다(**표16-2**).

![6칸을 채운 40염기 줄과 40칸을 모두 채운 줄, 그리고 가려진 염기 하나에서 만나는 화살표 두 개](../assets/figures/ch16_fig09_every_base_counts.png)

**그림 16-9. 한 번 읽을 때마다 모든 염기에서 배우는 JanusDNA.** (a) 학습에 쓰이는 염기(청록색)입니다. 마스크드 모델은 가려진 약 15%에서만 배웁니다. (b) 염기 하나를 예측할 때 한 더미는 왼쪽의 모든 염기를, 다른 더미는 오른쪽의 모든 염기를 읽습니다. 그 염기 자체는 어느 쪽도 보지 못하므로 따로 가릴 필요가 없습니다. 서열은 예시입니다. 근거: [Duan et al. 2025](https://doi.org/10.52202/085713-2314).

<iframe src="../assets/interactive/ch16-arch-scaling.html" title="CNN, 트랜스포머, Mamba SSM, HyenaDNA의 정보 흐름과 로그-로그 스케일링 대화형 탐색기" loading="lazy" style="display:block;width:100%;height:778px;margin:1.5em 0 1em;border:0">

![GATAAG와 TATAA motif에서 dilated CNN, 밀집 트랜스포머, Mamba/HyenaDNA/Evo 2의 정보 흐름과 1 kb에서 1 Mb까지 정규화된 로그-로그 연산 스케일링을 비교하는 대화형 탐색기](../assets/interactive/ch16-arch-scaling.png)

</iframe>

Dilated CNN, 밀집 트랜스포머, sub-quadratic 상태 공간 또는 Hyena 연산자를 대조하면 `GATAAG`와 `TATAA` motif 사이의 정보 경로와 1 kb(1.0×)에서 1 Mb까지의 정확한 정규화 점근 연산량 증가가 드러납니다. 선형 `O(L)` CNN과 Mamba 스캔은 1,000배, `O(L log₂ L)` HyenaDNA FFT 합성곱은 2,000배 늘어나는 반면 밀집 `O(L²)` 트랜스포머 어텐션은 10⁶배로 폭증합니다.

**표 16-2. Sub-quadratic 및 멀티 하이브리드 DNA 모델의 아키텍처 사양과 적용 범위.**

| 모델 | 핵심 연산자 | 복잡도 | 방향성 및 가닥 처리 | 검증된 최대 문맥 | 매개변수 | 사전학습 코퍼스 및 목적 |
|---|---|---|---|---|---|---|
| HyenaDNA | 암묵적 MLP + FFT long convolution | `O(L log L)` | 단방향 / causal(디코더 전용) | 1 Mb | 0.4M–6.6M | 인간 hg38 다음 염기 CLM |
| Mamba | 선택적 SSM(위치 간 공유 `A`, 입력 의존 `B, C, Δ`) | `O(L)` | 단방향 / causal | 1 Mb+ | 1.4M–7M (DNA 평가) | 인간 DNA 다음 염기 CLM |
| Caduceus-Ph / PS | BiMamba + RC 결합 또는 MambaDNA | `O(L)` | 양방향 + 역상보 등변 | 131 kb | 470K–7.7M | 인간 hg38 단일 염기 MLM |
| Evo 1 | StripedHyena (Hyena 29 + 어텐션 3) | Sub-quadratic 하이브리드 | 단방향 / causal | 131 kb | 7B | OpenGenome (원핵생물 300B nt) CLM |
| Evo 2 | StripedHyena 2 (SE/MR/LI + 어텐션) | Sub-quadratic 하이브리드 | 단방향 / causal | 1 Mb | 7B / 40B | OpenGenome2 (여러 생물 분류역 9T nt) CLM |
| HybriDNA | 7:1 Mamba2 SSD + 트랜스포머 | Sub-quadratic 하이브리드 | Causal(파인튜닝 시 에코 임베딩) | 131 kb | 300M–7B | 845종 DNA 다음 염기 CLM |
| JanusDNA | 이중 정/역방향 Mamba + 16전문가 MoE + FlexAttention | Sub-quadratic 하이브리드 | 양방향(전 토큰 100% 손실 계산 + 사후 RC) | 131 kb (추론 1 Mb) | 동급 소형 규모 | 인간 hg38 양방향 전 토큰 손실 계산 |

---

## 기전적 해석 가능성, 임베딩 프로브와 Mb locus

Long convolution과 상태 공간 점화식은 직관적인 전체 쌍 어텐션 지도가 없으므로 수십억 매개변수 sub-quadratic 하이브리드가 실제로 무엇을 학습하는지 검증하려면 표현 수준의 해석 가능성 기법이 필요합니다. [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)은 Evo 2 40B에 밀집 은닉 활성값을 희소한 단일 개념 대응(monosemantic)을 지향하는 유전체 feature로 분해하는 딕셔너리 학습(dictionary learning) 도구인 **희소 오토인코더**(sparse autoencoder, SAE)를 학습했습니다. 참조 염색체에 매핑하자(**그림16-10a**) 진핵생물 서열에 대응하는 SAE feature 방향은 단백질을 암호화하는 open reading frame(ORF, `f/15680`), 인트론(`f/28339`), 엑손 시작 경계(`f/1050`), 엑손 끝 경계(`f/25666`), 프레임시프트나 조기 종결 코돈(premature stop codon, `f/24278`)에서 선택적으로 활성화되었으며 원핵생물 서열에 대응하는 feature는 genome에 삽입된 prophage와 CRISPR spacer(`f/19746`) 위치에 집중적으로 활성화되었습니다. HOCOMOCO v12 인간 프로모터 motif 평가에서 Evo 2 SAE는 알려진 motif의 70%를 검출해 HOMER를 이용한 기존 motif enrichment 분석(35%)의 두 배를 기록했습니다(**그림16-10b**, [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). 변이 병원성 평가에서는 제로샷 Evo 2 우도 변화가 ClinVar 코딩 비-SNV(*n* = 1,236), non-coding 비-SNV(*n* = 3,894), *BRCA1* non-coding SNV(*n* = 1,125)에서 시험된 모든 모델을 선도했고 Evo 2 40B 임베딩 기반 경량 ridge 분류기는 *BRCA1*에서 AUROC 0.95와 AUPRC 0.88(*n* = 789)을 달성했으며 병원성 indel이 해독틀이나 스플라이스 접합부를 교란할 때 `f/24278`, `f/1050`, `f/25666`이 선택적으로 활성화되었습니다.

![엑손 두 개가 있는 유전자 위의 활성 다섯 줄, 세균 DNA 위의 활성 한 줄, 그리고 35%와 70%의 막대](../assets/figures/ch16_fig10_features_on_a_gene.png)

**그림 16-10. 유전자의 부분과 맞는 Evo 2 안의 특징.** (a) 희소 오토인코더가 Evo 2에서 찾은 특징 여섯 개의 활성입니다. 인간 유전자에서는 위에서부터 코딩 서열, 인트론, 엑손의 시작, 엑손의 끝, 이른 종결 코돈이나 해독틀 이동이고 세균에서는 바이러스에서 온 DNA입니다. 산호색 선은 해독틀을 멈추는 돌연변이입니다. 높이와 위치는 모식도입니다. (b) 인간 프로모터에서 이미 알려진 결합 motif 가운데 표준 탐색 도구(HOMER)와 Evo 2의 특징이 찾은 비율입니다. 자료: [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5).

중간 은닉 상태는 다음 염기 우도 변화만으로는 드러나지 않는 훨씬 풍부한 병원성 신호를 담고 있습니다. **EVEE**([Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844))는 65-kb 변이 구간(상류 49 kb, 하류 16 kb, 참조와 변이 간 차이가 가장 큰 상위 256개 위치 유지)에서 가중치가 고정된(frozen) Evo 2 7B 모델의 전체 32개 층 중 27번째 층에서 sense strand와 antisense strand 임베딩을 추출한 뒤 reference allele 서열 임베딩에서 alternate allele 서열 임베딩을 뺀 차이 행렬 `X`를 동일 유전자가 학습과 평가에 중복되지 않도록 나눈 ClinVar 80/20 유전자 비중복 분할(gene-disjoint split)로 학습한 약 500K 매개변수 압축 공분산(Gram) 프로브(covariance probe) `E = (XL)⊤(XR)`에 입력합니다. Gene-disjoint 방식으로 평가한 ClinVar SNV 833,970개 전반에서(**그림16-11**) 이 프로브는 AUROC 0.997(인트론 0.984, missense 0.971, synonymous variant 0.961)을 기록해 모든 variant consequence(변이가 전사체나 단백질에 미치는 기능적 영향 유형) 범주에서 평균 풀링(mean pooling) 프로브, Evo 2 손실 점수, CADD, AlphaMissense, GPN-MSA, NTv3, AlphaGenome을 앞섰습니다. SNV만으로 학습한 EVEE는 ClinVar indel 73,961개로 제로샷 전이해 AUROC 0.986(**그림16-11b**; 1 bp 0.989, 2–5 bp 0.991, 6–20 bp 0.984, >20 bp 0.916, 대 CADD v1.7 indel 0.980 및 NTv3 0.828)을 달성했습니다. Consequence 유형에 따른 사전 정보만으로는 정확도가 96%에서 73%로 떨어지는 consequence 유형 균형 158,616개 변이 벤치마크에서도 EVEE는 AUROC 0.971에 도달해 missense에서 AlphaMissense(0.972)와 대등하고 Evo 2 손실(0.932)과 GPN-MSA(0.952)를 앞섰습니다. 371개 생물학적 주석에 대해 27번째 층의 표현을 이용한 병렬 프로브(이진 AUC 중앙값 0.919)는 구체적 변이 기전을 짚어 내며 스플라이싱 교란 *BRCA1* 변이 `c.4987-3C>G`(**그림16-12**)에서 인트론-엑손 경계 예측 점수 감소(1.00 → 0.00), 스플라이싱 분기점(branchpoint) 예측 점수 감소(0.99 → 0.07), polypyrimidine tract 예측 점수 감소(0.98 → 0.12)를 동시에 포착하여 이들 스플라이싱 요소가 손상되었음을 시사합니다([Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844)).

![층 32개를 지나 차이를 나타낸 판과 점수 하나가 되는 두 서열, 그리고 0.916에서 0.991에 이르는 점 일곱 개](../assets/figures/ch16_fig11_reading_the_middle_layer.png)

**그림 16-11. 해로운 변이와 해롭지 않은 변이를 가르는 Evo 2의 안쪽 층.** (a) EVEE는 변이 앞 49 kb와 뒤 16 kb를 읽습니다. 참조 서열과 변이 서열에서 27번째 층을 읽고 가장 많이 달라진 256개 위치의 차이를 점수로 바꿉니다. 판의 색은 예시입니다. (b) 학습에 없던 유전자의 ClinVar 변이에서 얻은 AUROC입니다. 위의 세 줄은 치환으로 인트론, missense, synonymous 변이이고 아래 네 줄은 indel입니다. EVEE는 치환(남색)만 학습했는데도 indel(산호색)에서 작동하며 긴 indel에서는 약해집니다. 축은 0.90에서 시작합니다. 자료: [Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844) (preprint).

![C가 G로 바뀐 인트론의 끝과 그 아래 1 가까이에서 0 가까이로 떨어지는 막대 세 쌍](../assets/figures/ch16_fig12_what_one_variant_breaks.png)

**그림 16-12. 스플라이스 부위의 예측 신호 셋을 낮추는 치환 하나.** *BRCA1*의 변이 c.4987-3C>G는 엑손보다 세 염기 앞에 있습니다. 아래는 27번째 층을 읽는 프로브가 스플라이스 부위의 세 부분에 준 확률이며 왼쪽부터 분기점, 피리미딘 구간, 엑손의 시작입니다. C일 때가 연한 남색이고 G일 때가 산호색입니다. 거리는 실제 비율이 아닙니다. 자료: [Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844) (preprint).

인간 유전학에서 Mb 규모 모델은 특정 locus의 장거리 서열 문맥이 중요한 네 가지 문제에 적용됩니다. 131-kb 구간으로는 사건이 잘려 버리는 100 kb–1 Mb structural variant(CTCF 인슐레이터(CTCF insulator) 제거와 TAD 융합을 일으키는 결실, 중복, inversion), 원거리 인핸서-프로모터 연결, phasing된 100–500 kb haplotype(약물유전체학(pharmacogenomics)의 *cis* 조합과 *trans* compound heterozygous allele을 구분), 그리고 linkage disequilibrium 블록 전체의 fine-mapping입니다. 겸상적혈구병과 β-지중해빈혈의 치료 표적과 관련하여 태아 헤모글로빈(fetal hemoglobin, HbF) 발현을 억제하는 *BCL11A*에서는 2번 인트론 안의 12-kb 복합 적혈계 인핸서(composite erythroid enhancer)가 TSS 하류 +55, +58, +62 kb에 DNase hypersensitive peak를 지니며 인간 활성은 h+58 kb(GATA1 motif)와 h+55 kb(ATF4 motif)에 집중되는 반면 생쥐 활성은 m+62 kb에서 정점을 이룹니다([Canver et al. 2015](https://doi.org/10.1038/nature15521), [Fontana et al. 2025](https://doi.org/10.1016/j.xcrm.2025.102376)). 비만 연관 *FTO* locus에서는 3차원 구조, eQTL, CRISPR 분석을 통해 *FTO* 인트론 위험 변이가 멀리 떨어진 호메오박스 유전자 *IRX3*(약 500 kb)과 *IRX5*(약 1.2 Mb; **그림16-13**)를 조절함이 밝혀져 Mb 문맥이 필수적인 이유를 직접 보여 줍니다.

![500 kb와 1.2 Mb 떨어진 유전자에 호로 이어진 인핸서와 500 kb 결실, 그 아래 131 kb와 1 Mb의 창](../assets/figures/ch16_fig13_beyond_the_window.png)

**그림 16-13. 모델의 창보다 긴 사건.** (a)와 (b)의 눈금은 같습니다. (a) *FTO* 인트론에 있는 인핸서와 그것이 조절하는 유전자입니다. 인핸서에서 시작하는 1 Mb 창도 *IRX5*에는 닿지 않습니다. (b) 131 kb 창은 500 kb 결실 안에 통째로 들어갑니다. 1 Mb 창에는 결실 양쪽의 DNA도 들어갑니다. 결실의 위치는 예시입니다.

3차원 genome 접힘과 indel 점수화를 나란히 대조하면 비지도 스케일링과 지도학습의 경계가 분명해집니다. 1-Mb에서 256-Mb Micro-C 및 Hi-C 접촉 행렬(contact matrix)로 학습한 다중 척도 지도학습 계층형 CNN인 **Orca**([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4))는 학습에서 제외한 평가용 염색체(held-out chromosome)에서 H1-ESC 줄기세포 0.78–0.85, HFF 섬유아세포 0.73–0.79의 접촉 상관을 기록하며 대규모 결실(structural deletion)로 생기는 이소성 인핸서-프로모터 접촉(ectopic enhancer-promoter contact)을 예측했습니다. 반면 비지도 1-Mb HyenaDNA나 131-kb Caduceus를 1-Mb Hi-C에 파인튜닝하면 층별 보정 상관계수(stratum-adjusted correlation)가 0.115–0.133에 그쳐 지도학습 모델 Akita(0.230)에 크게 뒤처집니다([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4)). 반대로 causal 하이브리드는 비-SNV indel, 임베딩 프로브, 유도 합성(guided synthesis)에 강점을 보여 Evo 2와 Enformer 및 Borzoi의 beam search 결합은 세포 유형 특이적 chromatin accessibility에서 실험 AUROC 0.92–0.95로 검증된 합성 조절 서열을 산출했습니다([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). 임상 코호트에서 자폐스펙트럼장애의 희귀 코딩 및 structural variant 스펙트럼이 확립된 *SHANK3* 같은 복잡한 신경발달 locus에서는([Leblond et al. 2014](https://doi.org/10.1371/journal.pgen.1004580)) 임상 해석 시 Mb 규모 causal 모델에서 얻은 indel 사전 정보와 임베딩 프로브를 지도학습 후성유전체 트랙, 가족 내 변이 분리 양상(family segregation), 기능 검증 실험(functional assay) 결과와 통합합니다.

HyenaDNA의 `O(L log L)` FFT 합성곱, Mamba의 `O(L)` 선택적 상태 공간 점화식, Caduceus의 양방향 역상보 등변 블록, 그리고 Evo 1, Evo 2, HybriDNA, JanusDNA로 이어지는 멀티 하이브리드 스택 같은 sub-quadratic 서열 연산자는 단일 염기 해상도에서 이차 메모리 장벽을 영구히 해체했고 희소 오토인코더와 EVEE 프로브는 그 내부 표현을 열어 보였습니다. 그러나 문맥 도달 거리와 규모만으로는 제약 없는 DNA 생성이 어디서 실패하는지, 각 과제를 어느 패러다임이 선도하는지, 서열 상동성에 의한 데이터 누출(homology leakage)과 교란(confounding)이 리더보드 점수를 어떻게 왜곡하는지 알 수 없으며 이 질문들은 17장의 핵심 주제로 이어집니다.
