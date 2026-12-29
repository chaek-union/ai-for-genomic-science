# 21장. 생성형 세포 상태 다양체, 세포 동역학 및 개입 모델링

일반적인 액적 기반 단일세포 RNA 시퀀싱 실험에서는 유전자 발현을 측정하려고 세포를 터뜨리므로 이튿날 같은 세포를 다시 측정할 수 없습니다. 날마다 다른 세포를 뽑아 측정하면 세포 집단의 변화에 대해 무엇을 알 수 있을까요? 2026년 8월 25일까지의 연구를 검토한 논문에서는 모델 368개를 용도에 따라 표현 학습과 생성 151개, 동역학과 수송 110개, 사전학습과 전이 107개로 나눴습니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 세 부류를 통틀어 약물 처리처럼 세포에 의도적으로 변화를 주는 조작(perturbation)에 대한 반응을 예측하는 모델은 102개였습니다(**그림21-1**).

![모델을 나타낸 점 151개, 110개, 107개의 세 무리와 아래에 놓인 점 102개](../assets/figures/ch21_fig01_what_368_models_do.png)

**그림 21-1. 단일세포 모델 368개의 용도.** 점 하나가 모델 하나입니다. 모델은 표현과 생성, 시간에 따른 변화, 큰 아틀라스를 이용한 사전학습의 세 부류로 나뉩니다. 세 부류를 통틀어 102개(산호색)는 약물이나 유전자 편집 같은 처리에 세포가 어떻게 반응하는지 예측합니다. 자료: [Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820).

---

## 파괴적 스냅샷 및 정적 표현과 예측 간 간극

관측된 전사체의 정적 분포 `P(X)`를 학습하는 일은 시간 경과에 따른 상태 전이 `P(X_{t+Δt} | X_t)`를 예측하거나 외부 개입에 대한 반응 `P(X' | X, do(a))`을 추정하는 일과 근본적으로 다릅니다. Perturbation이 없는 수백만 개 스냅샷으로 학습한 모델은 세포 유형 간 co-expression 규칙을 정교하게 포착할 수 있지만 전사인자 knockout이나 인산화효소 억제제 처리 이후의 결과 앞에서는 여전히 실패할 수 있습니다. 익숙한 학습 분포의 지지집합(training support) 안에서 그럴듯한 관측 프로파일을 합성하는 능력과 학습에 포함되지 않은 개입 아래의 반사실적 예측(counterfactual prediction) 능력 사이의 체계적 분리를 **정적 표현과 예측 간 간극**(static-to-predictive gap)이라고 합니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)).

세 가지 생물학적 기전이 이 간극을 만듭니다. 첫째, 파괴적 시퀀싱(destructive sequencing) 때문에 연속 시점 `t₀`, `t₁`, `t₂`는 동일 개체 세포의 종단 추적이 아니라 서로 완전히 분리된 세포 집단을 측정합니다. 둘째, 세포 내 유전자 발현의 점진적 변화와 무관하게 불균등한 세포 증식, 선택적 세포사멸, 면역 침윤 같은 비전사적 과정이 집단 구성을 바꿉니다(**그림21-2**). 급성 간 손상과 재생 과정에서는 증식하는 전구세포, 사멸하는 중심정맥 주위 간세포, 침윤하는 대식세포가 조직 구성을 동시에 재편하며 표적 항암 치료에서는 기저 상태의 재프로그래밍 없이도 내성 클론이 증식하고 민감 세포가 사멸해 처리 후 스냅샷이 이동합니다. 셋째, 개입 `do(a)`는 gene regulatory network (GRN)의 상류 인과 화살표를 끊고 살아 있는 세포를 관측 아틀라스에 존재하지 않는 전사 상태의 basin으로 이동시킵니다. 따라서 학습에서 제외한 관측 세포에 대한 높은 우도(likelihood)는 학습 분포의 support 충실도만 확인할 뿐 인과적 도달 가능성(causal reachability)을 입증하지 못합니다.

![전구세포와 대식세포가 늘어난 손상 전후의 간 조직과 두 시점의 단일세포 RNA](../assets/figures/ch21_fig02_the_tissue_changes_without_the_cells.png)

**그림 21-2. 세포의 상태가 그대로여도 달라지는 조직.** (a) 손상을 입으면 전구세포가 분열하고 대식세포가 들어오며 간세포 일부가 죽습니다. (b) 유전자 A의 평균 RNA가 늘어납니다. 같은 세포 유형 안에서는 양이 그대로이며 유형별 세포 수만 달라졌습니다. 수치는 예시입니다.

---

## 생성형 세포 상태 표현

세포가 어떻게 이동하거나 perturbation에 반응하는지 예측하려면 생성형 모델이 먼저 잡음이 많고 이산적인 관측 단일세포 프로파일을 저차원 연속 **세포 상태 다양체**(cell-state manifold)로 표현해야 합니다. 세 아키텍처 계열이 서로 다른 통계적 가정 아래 이 목표에 접근합니다. 원시 카운트를 직접 모델링하며 명시적 우도를 갖춘 count-aware 확률적 변분 오토인코더(VAE), 학습된 판별자와 경쟁하는 암묵적 생성적 적대 신경망(generative adversarial network, GAN), 그리고 잠재 공간이나 이산 토큰 공간에서 반복적으로 잡음을 제거하는 확산 모델입니다.

### Count-aware 변분 오토인코더와 멀티모달 잠재 공간

**Count-aware 변분 오토인코더**(count-aware variational autoencoder)는 모델링에 앞서 시퀀싱 깊이(sequencing depth) 차이를 정규화하는 대신 원시 UMI(unique molecular identifier) 카운트를 저차원 생물학적 잠재 상태 `z`와 주된 관심 대상이 아닌 공변량(nuisance covariate)에 조건부인 과산포(overdispersion)를 허용하는 음이항분포(negative binomial, NB) 또는 zero-inflated 음이항분포(zero-inflated negative binomial, ZINB) 우도로 직접 모델링합니다. 인코더는 발현 카운트가 희소한 각 세포를 잠재 좌표 `z`의 사후 분포로 매핑하고 디코더는 각 세포의 라이브러리 크기와 배치 레이블로 스케일링된 기대 발현율을 복원합니다(**그림21-3**). 대표 모델인 **scVI**([Lopez et al. 2018](https://doi.org/10.1038/s41592-018-0229-2))가 개척한 이 확률적 구조는 분자 포획 깊이(capture depth)와 배치 편차에서 생물학적 변이를 분리하고 잠재 사후 분포의 퍼짐 정도를 함께 제공합니다.

![깊이가 다른 두 세포의 카운트, 상태 지도에서 가까운 두 위치, 카운트의 분포 두 개](../assets/figures/ch21_fig03_depth_is_not_biology.png)

**그림 21-3. 세포의 상태와 시퀀싱 깊이를 나누는 카운트 모델.** (a) 세포 2의 분자 수는 세포 1의 세 배이지만 비율은 거의 같습니다. (b) 두 세포는 상태가 비슷하므로 인코더가 두 세포를 가까이 놓습니다. (c) 디코더는 각 세포의 상태와 전체 카운트를 이용해 유전자 B의 카운트 분포를 예측합니다. 진한 막대는 관측한 카운트입니다. 수치는 예시입니다.

이 변분 청사진은 지도 수준, 분석 모달리티, 공간 혼합물로 깔끔하게 확장됩니다. 반지도 모델 **scANVI**([Xu et al. 2021](https://doi.org/10.15252/msb.20209620))는 부분 세포 유형 주석을 반영해 연구 간 경계를 정교화하며 **scArches**([Lotfollahi et al. 2022](https://doi.org/10.1038/s41587-021-01001-7))는 참조 가중치를 고정한 채 경량 query adapter만 학습해 새 환자 생검을 기존 다양체에 투영합니다. 멀티모달 영역에서는 **totalVI**([Gayoso et al. 2021](https://doi.org/10.1038/s41592-020-01050-x))가 RNA 카운트와 배경 보정 CITE-seq 표면 단백질을 함께 모델링하고 **PeakVI**([Ashuach et al. 2022](https://doi.org/10.1016/j.crmeth.2022.100182))는 영역 및 세포별 포획 인자로 이진 chromatin accessibility 피크를 모델링하며 **MultiVI**([Ashuach et al. 2023](https://doi.org/10.1038/s41592-023-01909-9))는 paired 및 unpaired RNA, ATAC, 단백질 프로파일을 정렬합니다(20장). 다세포 공간 스팟을 다루는 **DestVI**([Lopez et al. 2022](https://doi.org/10.1038/s41587-022-01272-8))는 세포 유형 deconvolution과 유형 내 연속 상태 변이를 결합합니다. Bulk deconvolution을 위해 잠재 축을 perturbation, 세포 유형 비율, 기술적 변이를 흡수하는 latent factor로 분할한 **BuDDI**([Davidson et al. 2025](https://doi.org/10.1371/journal.pcbi.1012742))는 독립 생쥐 간 단일핵 RNA-seq 코호트에서 Tier 3 수준의 외부 검증을 달성했습니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)).

변분 사후 분포에도 엄격한 통계적 주의가 필요합니다. 사후 분포의 폭은 도메인 이동(domain shift)이나 학습에 포함되지 않은 개입 아래의 **보정된 예측 불확실성**(calibrated predictive uncertainty)이 아니라 학습 분포의 support 내부의 **표현 불확실성**(representation uncertainty)을 측정할 뿐입니다. [Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)이 평가한 368개 모델 가운데 22개만 미보정 불확실성(uncalibrated uncertainty)을 보고했고 보정된 분포 외(out-of-distribution, OOD) 포함률(coverage)을 입증한 모델은 0개였습니다.

### 암묵적 적대적 합성과 모드 붕괴

생성적 적대 신경망(GAN)은 명시적 카운트 우도를 생략하고 생성기가 잠재 잡음을 합성 프로파일로 변환하는 동안 경쟁 판별자가 합성 세포와 실측 세포를 구별하도록 학습합니다. 단일세포 생성 모델인 **scGAN**과 조건부 **cscGAN**([Marouf et al. 2020](https://doi.org/10.1038/s41467-019-14018-z))은 Wasserstein 적대 학습으로 음이항 가정 없이 희소 집단을 증강할 수 있는 사실적 발현 벡터를 합성합니다. 하이브리드 확장은 적대 루프에 생물학적 귀납 편향을 주입합니다. **MichiGAN**([Yu & Welch 2021](https://doi.org/10.1186/s13059-021-02373-4))은 latent disentanglement 기반 변분 인코더와 조건부 GAN 표집을 결합해 개별 요인의 효과를 더욱 명확하게 제어할 수 있는 프로파일을 만들고 **GRouNdGAN**([Zinati et al. 2024](https://doi.org/10.1038/s41467-024-48516-6))은 생성기 내부에 인과 GRN 그래프를 연결해 모의 전사인자 knockout이 지정된 조절 간선을 따라 전파되도록 합니다(**그림21-4**).

![조절인자 두 개와 유전자 다섯 개의 네트워크를 온전할 때와 조절인자 하나를 뺐을 때로 나누어 그리고 RNA 막대를 붙인 그림](../assets/figures/ch21_fig04_a_knockout_runs_down_the_edges.png)

**그림 21-4. 네트워크의 간선을 따라 knockout의 효과를 퍼뜨리는 GRouNdGAN.** (a) 조절인자 T1과 T2가 유전자 다섯 개를 조절합니다. (b) T1을 없애면 생성기는 A와 B의 RNA가 줄어든 세포를 만듭니다. C도 줄지만 T2가 여전히 조절하므로 적게 줄어듭니다. D와 E는 T1에 의존하지 않아 그대로입니다. 네트워크와 양은 예시입니다.

모든 학습 세포에 확률 질량을 배분하도록 강제하는 명시적 우도가 없으므로 적대적 샘플러는 풍부한 주류 집단에 표본을 집중시키고 희귀하고 뚜렷한 아집단을 누락하는 **모드 붕괴**(mode collapse)에 취약합니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 병리학적 핵심 상태는 대체로 희소합니다. 간경변 환자의 간 조직에서 관찰되는 *TREM2*+ *CD9*+ scar-associated macrophage (SAM), 종양의 drug-tolerant persister (DTP) 세포(유전적 내성 변이 없이 가역적 약물 내성을 보이는 잔존 세포), 일시적 전구세포는 생검에서 불과 몇 퍼센트만 차지합니다. 풍부한 실질 세포 군집은 잘 재현하면서 3% 비중의 섬유화 대식세포 niche(특정 세포의 상태와 기능에 영향을 주는 국소 세포 구성 및 조직 미세환경)를 탈락시키는 GAN은 전체 평균은 맞추지만 후속 발견에 결정적인 질환 상태를 지워 버립니다.

### 조건부 및 인과 잡음 제거 확산 모델

잡음 제거 확산 모델은 잡음을 조금씩 걷어 내는 법을 배웁니다(**그림21-5a**). 모델이 드문 세포 상태를 놓칠 수 있으므로 실측 자료와 생성한 자료에서 그 상태가 나타나는 빈도를 비교해 볼 수 있습니다. 미세조정된 128차원 SCimilarity 오토인코더 공간에서 작동하는 **scDiffusion**([Luo et al. 2024](https://doi.org/10.1093/bioinformatics/btae518))은 잠재 확산에 다중 분류기 기울기 유도를 결합합니다. Tabula Muris에서 조건부 scDiffusion은 0.93의 CellTypist 분류 정확도와 무작위 수준에 가까운 실측 대 합성 구별력(AUC ≈ 0.5)을 기록했고 학습에 포함되지 않은 장기와 세포 유형 조합을 96.6–98% 충실도로 합성했으며(**그림21-5b**) 반나절 시점의 궤적 보간에서 최대 평균 불일치(maximum mean discrepancy, MMD)를 선형 보간 0.521에서 0.322로 낮췄습니다(**그림21-5c**).

![잡음에서 세포로 바뀌는 행렬 네 개, 새 조합이 있는 장기와 세포 유형의 격자, 오차 막대 두 개](../assets/figures/ch21_fig05_from_noise_to_a_cell.png)

**그림 21-5. 잡음에서 세포를 만드는 확산 모델.** (a) 행은 세포이며 열은 유전자입니다. 모델은 단계마다 잡음을 조금씩 없애 세 유형의 세포를 만듭니다. (b) 장기와 세포 유형의 조합 가운데 일부(산호색)는 학습 자료에 없었습니다. scDiffusion은 이런 조합의 세포를 96.6–98%의 충실도로 만들었습니다. 격자는 예시이며 빈칸은 존재하지 않는 조합입니다. (c) 측정한 두 시점 사이의 세포를 예측했을 때의 오차입니다. 두 시점을 직선으로 이은 경우와 확산 모델을 비교합니다. 자료: [Luo et al. 2024](https://doi.org/10.1093/bioinformatics/btae518).

최근 확산 모델은 궤적, 인과성, 트랜스포머 사후 학습으로 영역을 넓히고 있습니다. **Squidiff**([He et al. 2026a](https://doi.org/10.1038/s41592-025-02877-y))는 연속 궤적과 약물 반응 보간에 의미론적 잠재 확산을 적용하며 **CausCell**([Gao et al. 2025](https://doi.org/10.1038/s41467-025-62008-1))은 표적 개념 편집을 위해 잠재 개념 위의 구조적 인과 그래프(structural causal graph)를 내장합니다. 사전학습 트랜스포머에 확산 사후 학습을 결합하는 효과를 검증한 **scDifformer**([Xiao et al. 2026](https://doi.org/10.1093/nar/gkag706))는 3,420만 개 인간 세포로 24층 순위 인코딩 트랜스포머를 사전학습한 뒤(64대 A100 GPU 119시간) 방추형 잡음 스케줄의 이산 흡수 상태 확산(absorbing-state diffusion) 사후 학습을 수행했습니다(72대 A100 GPU 65.6시간). 연구 간 주석 정확도는 0.8743에서 0.8788로 소폭 상승하는 데 그쳤으며(12층 Geneformer 0.8633) PBMC, 간, 심장에서는 소폭 하락해 확산 사후 학습의 이득이 제한적이고 조직에 따라 달라짐을 보여 주었습니다.

<iframe src="../assets/animations/static-to-predictive-gap.html" title="애니메이션: 관측 기반 생성 모델이 다양체 내부는 매끄럽게 보간하지만 학습에 포함되지 않은 개입으로 다양체를 벗어난 세포 예측에서 실패하는 과정" loading="lazy" style="display:block;width:100%;height:536px;margin:1.5em 0 1em;border:0">

![관측된 곡선 세포 상태 다양체 내부의 매끄러운 보간, 소수 TREM2+ CD9+ 대식세포 과소 표집, 다양체 바깥의 perturbation 세포군과 관측 디코더 투영 사이의 정적 표현과 예측 간 간극을 나타낸 그림](../assets/animations/static-to-predictive-gap.png)

</iframe>

관측된 세포 상태들이 굽은 다양체 위에 놓여 있다고 가정해 봅시다. 확률적 변분 오토인코더(VAE)와 조건부 확산 모델은 관측 밀도가 높은 다양체 안에서 카운트 잡음을 걷어내고 매끄러운 중간 프로파일을 합성하는 데 강점을 보이며 벤치마크 조건부 합성에서 0.93의 분류 정확도를 기록했습니다([Luo et al. 2024](https://doi.org/10.1093/bioinformatics/btae518)). 그러나 정적 프로파일 합성과 인과적 개입 예측 사이에는 두 가지 경계가 놓여 있습니다. 적대적 샘플러는 흔한 세포군에 쏠려 *TREM2*+ *CD9*+ scar-associated macrophage (SAM) 같은 희귀 질환 상태를 놓치는 모드 붕괴를 일으킬 수 있으며 학습에 포함되지 않은 perturbation이 살아 있는 세포를 관측 기반 학습 분포의 support 바깥으로 밀어내면 관측 기반 디코더는 예측을 다시 익숙한 학습 상태 쪽으로 끌어당기는 정적 표현과 예측 간 간극을 보입니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)).

---

## 스냅샷에서 세포 동역학과 수송 추론

정적 다양체와 시간에 따른 생물학적 변화 사이의 간극을 메우려면 대응 관계가 없는 단일세포 스냅샷을 방향성 궤적, 운명 확률, 연속 속도장으로 변환해야 합니다. 이 두 번째 계산 경로의 방법론은 두 평행 트랙으로 나뉩니다. 확장 RNA velocity, 그래프 운명 매핑, 불균형 최적수송(unbalanced optimal transport)을 아우르는 이산적 반응 동역학(kinetics) 및 집단 수송 트랙과 신경 미분방정식, 슈뢰딩거 브리지(Schrödinger bridge), 조건부 플로우 매칭(flow matching)에 기반한 연속 시간 동역학 트랙입니다.

### 확장 RNA velocity와 그래프 기반 운명 매핑

**RNA velocity**를 추정하는 한 방법은 스플라이싱된 RNA의 양을 기준으로 정상 상태에서 예상하는 스플라이싱되지 않은 RNA의 양과 실제로 측정한 양을 비교하는 것입니다(**그림21-6**). 발달 전이는 정상 상태에 머무는 경우가 드물며 transcriptional bursting이나 계통 특이적 스플라이싱 동역학(splicing kinetics) 변화는 단순 정상 상태 화살표의 방향을 뒤집기 쉽습니다. 동역학 기반 모델인 **scVelo**([Bergen et al. 2020](https://doi.org/10.1038/s41587-020-0591-3))는 기댓값 최대화(expectation–maximization, EM)로 전사, 스플라이싱, 분해 속도의 우도 기반 동역학 모델을 적합해 일시적 전사 유도 및 억제 구간을 복원합니다. 인트론 잡음을 정량화하는 **veloVI**([Gayoso et al. 2024](https://doi.org/10.1038/s41592-023-01994-w))는 스플라이싱 동역학을 변분 오토인코더 안에 넣어 반응 동역학 모델과 일치하지 않는 유전자를 가려내는 세포별 속도 사후 분포를 산출합니다. 단일 유전자 독립성 가정을 넘어 **Cell2fate**([Aivazidis et al. 2025](https://doi.org/10.1038/s41592-025-02608-3))는 발현 속도를 간 재생에 적합한 순차적 전사 모듈로 분해하며 **RegVelo**([Wang et al. 2026c](https://doi.org/10.1016/j.cell.2026.04.022))는 멀티모달 전사인자 결합과 GRN 사전지식을 스플라이싱 동역학에 결합해 실험으로 검증된 계통 perturbation 예측을 가능하게 했습니다.

![인트론이 있는 RNA의 스플라이싱과 점선 둘레를 도는 세포의 고리](../assets/figures/ch21_fig06_new_rna_shows_the_direction.png)

**그림 21-6. 유전자의 증가와 감소를 알려 주는 스플라이싱 전 RNA.** (a) 새로 만든 RNA에는 인트론(호박색)이 남아 있습니다. 스플라이싱으로 인트론이 빠지며 스플라이싱된 RNA는 나중에 분해됩니다. (b) 점 하나가 세포 하나입니다. 점선 위에서는 새 RNA가 사라지는 만큼만 채웁니다. 점선보다 위에 있는 세포(청록색)는 새 RNA가 그보다 많으므로 스플라이싱된 RNA가 늘어날 것입니다. 점선보다 아래에 있는 세포(산호색)는 새 RNA가 적으므로 줄어들 것입니다. 곡선은 켜졌다가 꺼진 유전자를 계산한 결과입니다.

스플라이싱 기반 추론은 단기 국소 방향만 반영하며 인트론 read가 희소할 때는 신뢰성이 저하되므로 그래프 궤적 방법은 국소 방향 단서와 전역 유사도를 결합합니다. 분할 기반 그래프 추상화(partition-based graph abstraction, **PAGA**; [Wolf et al. 2019](https://doi.org/10.1186/s13059-019-1663-x))는 군집과 연속 분기를 조화시키는 위상 보존 연결 그래프를 구성합니다. **Palantir**([Setty et al. 2019](https://doi.org/10.1038/s41587-019-0068-4))는 분화를 확산 좌표 위의 흡수 마르코프 연쇄(absorbing Markov chain)로 모델링해 연속 운명 확률과 분화 엔트로피를 출력합니다(**그림21-7a**). RNA velocity, 실험 시점, 대사 표지(metabolic labeling), **pseudotime**을 통합하는 **CellRank 2**([Weiler et al. 2024](https://doi.org/10.1038/s41592-024-02303-9))는 대규모 아틀라스에서 거시 상태(macrostate)와 말단 운명 흡수 확률을 추정합니다. 그러나 모든 그래프 방법에서 pseudotime은 물리적 경과 시간이 아니라 전사 유사도 순서를 측정하므로 세포가 전구세포 basin에 오래 머물거나 빠르게 분열해도 발현 공간에 비례 간격이 남지 않습니다(**그림21-7b**).

![두 운명의 확률을 원그래프로 나타낸 갈라지는 세포의 경로와 시간에 따른 pseudotime 곡선](../assets/figures/ch21_fig07_fate_and_two_clocks.png)

**그림 21-7. 확률로 나타내는 운명과 시계가 아닌 pseudotime.** (a) 원 하나가 세포 하나이며 조각은 두 운명의 확률입니다. 전구세포는 아직 어느 쪽으로도 갈 수 있습니다. (b) Pseudotime은 RNA가 얼마나 변했는지에 따라 세포를 늘어놓습니다. 세포는 오랜 시간 거의 변하지 않다가 몇 시간 안에 크게 변할 수 있습니다. 값은 예시입니다.

### 집단 수준 및 시공간 최적수송

두 시점 모두 세포의 절반은 상태 A에 있고 나머지 절반은 상태 B에 있다고 해 봅시다. 모든 세포가 처음 상태를 유지했을 때와 모든 세포가 반대 상태로 바뀌었을 때 관측하는 비율은 같습니다(**그림21-8**). **최적수송**(optimal transport, OT)은 두 시점의 세포 집단을 연결하는 방법마다 비용을 매기고 정해진 제약을 지키면서 비용이 가장 적게 드는 방법을 하나 찾습니다. Waddington-OT는 세포가 분열하거나 사멸하면서 각 집단의 크기가 달라질 수 있다고 보고 두 시점의 집단이 어떻게 연결되는지 결합 행렬 `π`로 나타냅니다([Schiebinger et al. 2019](https://doi.org/10.1016/j.cell.2019.01.006)).

![두 날의 세포 여덟 개를 곧은 선과 엇갈린 선으로 이은 그림](../assets/figures/ch21_fig08_stay_or_switch.png)

**그림 21-8. 같은 비율을 만드는 두 가지 내력.** 두 날 모두 세포의 절반은 상태 A(청록색)에 있고 나머지 절반은 상태 B(보라색)에 있습니다. (a) 모든 세포가 제 상태를 유지합니다. (b) 모든 세포가 다른 상태로 바뀝니다. 날마다 표본을 뽑으면 두 경우가 똑같아 보입니다. 선은 자료에서 볼 수 없습니다.

각 시점에 세포가 `N`개씩 있으면 두 시점 사이에 가능한 모든 세포 쌍의 비용을 저장하는 데 `O(N²)`의 메모리가 필요합니다(**그림21-9a**). **moscot**([Klein et al. 2025a](https://doi.org/10.1038/s41586-024-08453-2))은 저랭크 Sinkhorn 분해(low-rank Sinkhorn factorization, 랭크를 고정하면 인자를 저장하는 데 필요한 메모리는 `O(N)`)와 KL divergence 벌점을 이용한 불균형 주변분포(marginal distribution) 제약 완화를 통해 Wasserstein(발현), Gromov–Wasserstein(공간 기하), Fused Gromov–Wasserstein coupling을 통합하며 170만 세포 생쥐 배아 발생 아틀라스에서 시점당 275,000개 세포를 매핑합니다. 추정된 성장률은 증식 마커와 `r = 0.48`의 상관을 보여 clTOME(`0.13`, 10% 미만 대신 19% 초과 사멸 과대예측)을 앞섰으며 14개 공간 데이터셋에서 Tangram과 gimVI를 능가하고 91,000세포 간 CITE-seq 아틀라스를 367,000 MERSCOPE 프로파일에 정렬했으며 MOSTA 시공간 전이 정확도를 발현 전용 moscot 대비 +5%, TOME 대비 +13% 높였습니다. 특히 moscot은 수송 추론을 wet lab 검증으로 연결해 예측 조절인자 *NEUROD2*를 인간 iPSC 유래 췌도에서 CRISPR knockout했을 때 그렐린을 발현하는 세포(`n = 4`)와 *GHRL* mRNA(`n = 6`)가 실제로 감소함을 입증했습니다(**그림21-9b**).

![모든 쌍을 담은 정사각형 표와 얇은 표 두 개, 그리고 NEUROD2가 있을 때와 없을 때의 췌도 세포](../assets/figures/ch21_fig09_a_smaller_table_and_a_test.png)

**그림 21-9. 세포 쌍의 표를 줄인 moscot과 실험으로 확인한 예측.** (a) 전체 표에는 두 날의 세포를 짝지은 모든 쌍이 한 칸씩 있어 750억 칸이 넘습니다. moscot은 그 대신 얇은 표 두 개를 저장하며 두 표의 곱이 전체 표를 나타냅니다. 채운 칸은 예시입니다. (b) moscot은 줄기세포로 만든 사람 췌도 세포에서 *NEUROD2*를 조절인자로 예측했습니다. 이 유전자를 없애자 호르몬인 그렐린을 만드는 세포가 줄었습니다. 세포 수는 실제 비율이 아닙니다. 자료: [Klein et al. 2025a](https://doi.org/10.1038/s41586-024-08453-2).

최적수송을 연속 공간 퍼텐셜로 확장한 **STORIES**([Huizing et al. 2025](https://doi.org/10.1038/s41592-025-02855-4))는 신경 Waddington 퍼텐셜 `J_θ(x)`를 발현 Wasserstein 거리와 회전 불변 공간 Gromov–Wasserstein 매칭을 결합한 비편향 Fused Gromov–Wasserstein 손실(`α ∈ [10⁻³, 5 × 10⁻³]`)로 학습합니다. 396,000개 공간 세포를 20분 이내에 학습하는 STORIES는 생쥐 기관 형성, 제브라피시 발달, 아홀로틀 뇌 재생 전반에서 PRESCIENT와 공간 정보 항을 제거한 ablation 모델(`α = 0`)을 앞서며 수동 시작점 지정 없이 지역별 운명 편향을 복원합니다. 그럼에도 이산 수송 계획은 학습 외 표본(out-of-sample) 세포에 직접 적용할 수 없고 FACS 선별은 주변분포 비율을 왜곡하며 기울기 퍼텐셜은 진동 회로나 직접 세포 간 신호전달을 표현하지 못합니다. 난소에서 서로 다른 난포에 속한 세포도 유전자 발현 양상이 비슷할 수 있습니다. Bryan 연구진이 2026년에 소개한 SOCS는 여러 시점의 spatial transcriptomics 자료를 연결할 때 유전자 발현과 세포의 상대적 위치를 살피고 서로 붙어 있던 조직이 계속 한 단위를 이루는지도 고려합니다(**그림21-10**; [Bryan et al. 2026](https://doi.org/10.1038/s41467-026-74927-8)). 추정한 경로가 난포의 구조를 보존해도 그 경로가 실제 세포의 계보와 일치한다고 단정할 수는 없습니다.

![두 날의 난포 세 개를 난포 사이로 이은 선과 난포 안에서 이은 선](../assets/figures/ch21_fig10_the_same_cells_in_other_follicles.png)

**그림 21-10. 링크를 한 난포 안에 묶어 두는 위치 정보.** 세포의 고리 하나가 난소의 난포 하나입니다. (a) 서로 다른 난포의 세포도 RNA가 비슷하므로 RNA만으로 이으면 링크가 난포 사이를 건너뜁니다(산호색). (b) SOCS는 세포의 위치도 쓰며 붙어 있는 조직을 한 단위로 다루므로 난포 하나가 난포 하나에 이어집니다(남색). 링크는 예시이며 어느 세포가 어느 세포에서 왔는지 증명하지는 않습니다. [Bryan et al. 2026](https://doi.org/10.1038/s41467-026-74927-8)을 바탕으로 그렸습니다.

### 신경 미분방정식, 슈뢰딩거 브리지 및 플로우 매칭

이산 수송 행렬은 실험에서 채집한 시점만 연결합니다. 연속 시간 동역학 모델은 발현 공간 위에 매끄러운 속도장을 학습해 학습된 벡터장을 따라 미분방정식을 적분함으로써 임의의 중간 시점에서 세포 상태를 추정합니다. 연속 동역학 모델인 **scTour**([Li 2023](https://doi.org/10.1186/s13059-023-02988-9))는 인트론 카운트 없이 정렬되지 않은 스냅샷에서 변분 신경 상미분방정식(ordinary differential equation, ODE)을 직접 학습하며 **Dynamo**([Qiu et al. 2022](https://doi.org/10.1016/j.cell.2021.12.045))는 대사 RNA 표지에서 해석적 연속 벡터장을 복원해 유전자 상호작용 야코비안과 최소 작용 경로(least-action path)를 계산합니다. 확률적 확산과 증식을 함께 반영한 **PRESCIENT**([Yeo et al. 2021](https://doi.org/10.1038/s41467-021-23518-w))는 Sinkhorn 손실로 규제한 신경 확률미분방정식(stochastic differential equation, SDE) 안에서 drift(표류항)를 학습된 Waddington 퍼텐셜의 음의 기울기(`μ = −∇Ψ`)로 모델링합니다. 계통 추적 조혈 데이터에서 클론 운명 편향(clonal fate bias) AUROC는 증식 미반영 0.601에서 경험적 성장 가중치 적용 시 0.692, KEGG 증식 가중치 적용 시 0.725로 상승해 클론 상한 0.771에 근접했으며 증식과 사멸에 대한 사전 가정이 추정 경로를 강하게 좌우함을 보여 주었습니다(**그림21-11**).

![굴러 내려가며 분열하는 세포가 있는 골짜기 세 개와 점선이 있는 AUROC 막대](../assets/figures/ch21_fig11_rolling_down_and_dividing.png)

**그림 21-11. 세포의 분열 속도에 따라 달라지는 운명 예측.** (a) PRESCIENT는 세포의 상태를 지형으로 보며 세포는 골짜기로 굴러갑니다. 왼쪽 세포가 더 자주 분열하므로 왼쪽에 더 많은 세포가 모입니다. 지형은 예시입니다. (b) 혈액 전구세포의 운명을 맞힌 AUROC입니다. 왼쪽부터 증식을 넣지 않은 경우, 실험에서 측정한 증식을 넣은 경우, 세포 분열 유전자 목록으로 추정한 증식을 넣은 경우입니다. 축은 우연 수준인 0.5에서 시작합니다. 점선은 계통 바코드로 얻은 한계입니다. 자료: [Yeo et al. 2021](https://doi.org/10.1038/s41467-021-23518-w).

확률적 수송 방법은 기울기 제약을 한층 더 완화합니다. **슈뢰딩거 브리지**(Schrödinger bridge)는 기준 브라운 운동 대비 출발 분포와 목표 분포를 잇는 가장 개연성 높은 확산 과정을 찾으며 **ARTEMIS**([Alatkar & Wang 2025](https://doi.org/10.1093/bioinformatics/btaf218))는 증식 및 세포사멸과 함께 경로 분산을 보존하는 불균형 브리지를 학습합니다. 시뮬레이션 없이 대규모 학습을 수행하기 위해 **플로우 매칭**(flow matching)은 대응된 출발 세포와 표적 세포 사이의 조건부 경로에 속도장 `v_θ(x, t, c)`를 직접 회귀합니다. **CellFlow**([Klein et al. 2025b](https://doi.org/10.1101/2025.04.11.648220), preprint)는 조건 임베딩과 최적수송 조건부 플로우 매칭(optimal-transport conditional flow matching, `OT-CFM`)을 결합해 제브라피시 배아 발생에서 에너지 거리(energy distance)를 절반으로 줄이고 비율 정확도를 0.85에서 0.89로 높였으며 1,000만 세포 Parse PBMC 사이토카인 스크린에서 사이토카인당 공여자 1명을 관측했을 때 differentially expressed gene (DEG) `R² = 0.76`(기준선 `0.60`, **그림21-12b**, 16–80개 사이토카인 log-log 스케일링 `R² = 0.999`)을 달성했습니다. 그러나 신규 사이토카인에 관측 공여자가 0명일 때는 기준선을 넘지 못하고 큰 반응 변화량을 과소추정하는 뚜렷한 **zero-donor ceiling**(해당 조건의 공여자 데이터가 없을 때의 성능 한계)을 드러냈습니다(**그림21-12a**). 조합 CRISPR 스크린을 위한 **scDFM**([Yu et al. 2026a](https://doi.org/10.48550/arxiv.2602.07103), preprint)은 조건부 플로우 매칭에 동적 MMD 규제와 부호 있는 co-expression 차분 트랜스포머를 결합해 조합 MSE를 19.6% 줄였으나(Norman hold-out 평가에서 L2 = 1.614, DE-Spearman 0.620, MMD 제거 시 −20.9%, Pearson Δ 0.773) 로그 영역에서의 선형 보간은 급격한 분기에서 여전히 불리합니다.

![다섯 사이토카인에서 공여자 한 명씩만 측정한 공여자 다섯 명과 사이토카인 여섯 가지의 격자, 그리고 막대 두 개](../assets/figures/ch21_fig12_one_donor_is_enough.png)

**그림 21-12. 사이토카인마다 공여자가 적어도 한 명 필요한 CellFlow.** (a) 사이토카인 A부터 E까지는 공여자 한 명을 측정했으며(남색) 모델이 나머지 공여자를 예측합니다. 사이토카인 F는 측정한 공여자가 없으며(산호색) 모델이 단순한 기준선을 넘지 못했습니다. 공여자와 사이토카인은 예시입니다. (b) 공여자 한 명을 측정한 사이토카인에서 변하는 유전자를 예측한 실제 R²입니다. 자료: [Klein et al. 2025b](https://doi.org/10.1101/2025.04.11.648220), preprint.

> **[선택 심화: 수학]**
>
> *엔트로피 규제 Sinkhorn 최적수송*
>
> `n`개 출발 세포 `{x_i}`(가중치 `a`, 시점 `t₀`), `m`개 표적 세포 `{y_j}`(가중치 `b`, 시점 `t₁`), 비용 `C_ij = ‖x_i − y_j‖²`가 주어질 때 엔트로피 규제 최적수송(entropic optimal transport)은 `Σ_ij C_ij π_ij + ε Σ_ij π_ij (log π_ij − 1)`을 coupling `π`에 대해 최소화합니다(`ε > 0`은 수송 계획을 매끄럽게 해 빠른 Sinkhorn 스케일링을 가능하게 합니다). 엄격한 질량 제약(`π 1 = a`, `πᵀ 1 = b`)을 Kullback–Leibler 벌점 `τ₁ KL(π 1 ‖ a) + τ₂ KL(πᵀ 1 ‖ b)`로 대체하면 출발 가중치로 정규화한 행 합 `g_i = Σ_j π_ij / a_i`가 증식(`g_i > 1`)이나 세포사멸에 따른 순 질량 감소(`g_i < 1`)를 나타내는 불균형 최적수송이 됩니다.
>
> *조건부 플로우 매칭*
>
> 속도장 `dx/dt = v_θ(x, t, c)`가 `x₀ ~ p₀`를 `x₁ ~ p₁`로 조건 `c` 아래 수송하도록 학습하기 위해 최적수송 조건부 플로우 매칭은 최적수송 coupling에서 쌍 `(x₀, x₁) ~ π`를 표집하고 경로 `x_t = (1 − t) x₀ + t x₁`과 목표 속도 `x₁ − x₀`을 구성해 `E [‖v_θ(x_t, t, c) − (x₁ − x₀)‖²]`을 최소화합니다. 추론 시 ODE 적분은 학습에 포함되지 않은 출발 세포를 `t = 0`에서 `t = 1`로 매끄럽게 수송하지만 식별 가능성(identifiability)은 여전히 coupling `π`와 조건 임베딩 `c`의 한계 안에 머뭅니다.

**표21-1**은 이 다양체 및 스냅샷 기반 동역학 방법 계열의 수학적 가정, 비식별성 한계, 검증 기준을 대조합니다.

**표 21-1. 생성형 세포 상태 다양체와 스냅샷 기반 동역학 추론 방법의 수학적 가정, 추정량 및 요구 실험 검증 기준.**

| 방법 계열 | 대표 모델 | 추정 대상량 | 핵심 비식별성 및 실패 양상 | 주장에 부합하는 실험 검증 기준 |
|---|---|---|---|---|
| Count-aware VAE | `scVI`, `scANVI`, `totalVI`, `PeakVI`, `MultiVI`, `scArches`, `DestVI`, `BuDDI` | 잡음 제거 발현율, 배치 보정 `z`, 잠재 사후 분포 | 인코더 분산 ≠ 보정된 OOD 불확실성, 관측 분포의 support ≠ 다양체 밖 도달성 | 학습에서 제외한 코호트 snRNA-seq(BuDDI Tier 3 간 검증) 및 분석 간 보정 |
| 적대적 GAN | `scGAN`/`cscGAN`, `MichiGAN`, `GRouNdGAN` | 판별자 통계를 맞추는 합성 발현 프로파일 | 모드 붕괴로 희귀 병리 상태(*TREM2*+ *CD9*+ 대식세포) 탈락 | 희귀 집단 recall 평가 및 GRN 간선의 CRISPR 검증 |
| 조건부 및 인과 확산 | `scDiffusion`, `Squidiff`, `CausCell`, `scDifformer` | 역잡음 제거 경로, 조건부 및 보간 상태 | 다양체 밖 편집의 학습 분포의 support로 복귀, 사후 학습의 제한적 조직 편차 | 학습에 포함되지 않은 장기와 세포 유형 합성, 중간 시점 MMD, 전향적 개입 스크린 |
| Velocity 및 그래프 운명 지도 | `scVelo`, `veloVI`, `Cell2fate`, `RegVelo`, `PAGA`, `Palantir`, `CellRank 2` | 스플라이싱 velocity, 마르코프 전이, 운명 확률 | Transcriptional bursting, 인트론 read가 희소한 경우, pseudotime ≠ 물리적 경과 시간 | 대사 표지(4sU), 계통 바코딩(lineage barcoding), 전사인자 perturbation 분석 |
| 집단 및 공간 최적수송 | `Waddington-OT`, `moscot`, `STORIES` | 이산 또는 공간 FGW coupling `π`, Waddington 퍼텐셜 | 미지 증식과 사멸 아래 coupling의 비유일성, 이산 최적수송의 학습 외 표본 직접 적용 불가 | 증식 마커 일치도, 클론 추적(clonal tracing), wet lab knockout(*NEUROD2* 췌도) |
| 신경 ODE/SDE, 브리지 및 플로우 | `scTour`, `Dynamo`, `PRESCIENT`, `ARTEMIS`, `CellFlow`, `scDFM` | 연속 속도장 `v_θ(x, t, c)`, 확률 경로, 말단 분포 | 증식과 사멸 가정에 대한 민감성(PRESCIENT), zero-donor ceiling(CellFlow) | 클론 운명 편향 AUROC, 조밀 시계열, 학습에서 제외한 공여자 및 사이토카인 스크린 |

<iframe src="../assets/animations/snapshot-to-transport.html" title="애니메이션: 최적수송과 플로우 매칭이 파괴적 스냅샷에서 궤적을 복원하고 증식과 사멸 불균형에 따라 경로가 재편되는 과정" loading="lazy" style="display:block;width:100%;height:542px;margin:1.5em 0 1em;border:0">

![세 시점 t0, t1, t2의 파괴적 스냅샷 사이에서 왼쪽의 균형 최적수송 및 플로우 매칭 유선(streamline)과 오른쪽의 증식과 사멸 불균형에 따라 재배치된 coupling을 나란히 대비하고 PRESCIENT와 moscot 지표를 함께 표시한 그림](../assets/animations/snapshot-to-transport.png)

</iframe>

세 시점 t₀, t₁, t₂에서 파괴적 단일세포 시퀀싱을 수행했다고 가정해 봅시다. 측정 과정에서 세포가 용해되므로 연속 시점 데이터는 한 세포의 추적 기록이 아니라 서로 다른 세포 집단의 스냅샷입니다. Waddington-OT([Schiebinger et al. 2019](https://doi.org/10.1016/j.cell.2019.01.006))와 moscot([Klein et al. 2025a](https://doi.org/10.1038/s41586-024-08453-2)) 같은 최적수송 모델은 상태 공간의 이동 비용을 최소화해 대응 관계가 없는 시점 분포를 coupling으로 연결하며(시점당 275,000개 세포 확장, 성장률 상관 `r = 0.48`) CellFlow([Klein et al. 2025b](https://doi.org/10.1101/2025.04.11.648220), preprint) 같은 플로우 매칭 프레임워크는 이 coupling을 따라 연속 벡터장을 학습합니다. 그러나 아집단마다 증식과 사멸 속도가 다르면 동일한 끝점 스냅샷에도 여러 coupling이 들어맞을 수 있습니다. 실제로 PRESCIENT에서 증식 가중치를 반영하자 클론 운명 편향 예측 AUROC가 0.601에서 0.725로 상승했으며([Yeo et al. 2021](https://doi.org/10.1038/s41467-021-23518-w)) 따라서 스냅샷 기반 궤적은 계통 추적이나 조밀한 시계열 실험으로 검증해야 하는 후보 가설입니다.

---

## 개입형 perturbation 반응 모델링

반사실적 분포 `P(X' | X, do(a))`를 예측하는 과제는 단일세포 AI의 가장 어려운 난제와 정면으로 맞닿아 있습니다. 알려진 perturbation을 학습에 포함되지 않은 세포 맥락으로 전이하거나(맥락 전이, context transfer) 이미 프로파일링된 세포주에 새로운 약물, 용량, 유전자 knockout의 효과를 외삽해야 합니다(미학습 개입 전이, unseen-intervention transfer). 102개 perturbation 대응 모델에 걸쳐([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)) 아키텍처는 잠재 벡터 연산과 생물학 그래프 전파에서 분포 수준의 최적수송, 초거대 집합 트랜스포머, world model 잠재 예측기, 소규모 시계열 단백질체 미분방정식으로 진화했습니다.

### Latent disentanglement와 지식 그래프 전파

초기 심층 perturbation 모델은 약물이나 사이토카인 반응을 변분 잠재 공간의 선형 이동으로 다루었습니다. 잠재 이동 모델인 **scGen**([Lotfollahi et al. 2019](https://doi.org/10.1038/s41592-019-0494-8))은 대조군과 자극 세포에서 이동 벡터 `δ`를 추정해 학습에 포함되지 않은 세포 유형이나 종에 `z' = z + δ`로 평행 이동을 적용하며 유사 계통 간 공통 반응을 잘 옮기지만 학습 데이터가 전이 대상과 유사하지 않은 단일 세포 유형뿐일 때는 실패합니다. 다중 약물 조합과 용량을 다루는 **Compositional Perturbation Autoencoder**(**CPA**; [Lotfollahi et al. 2023](https://doi.org/10.15252/msb.202211517))는 적대적 판별자로 기저 상태(basal state), 약물 용량에 따라 스케일링된 perturbation, 공변량을 분리해 sci-Plex3에서 scGen 대비 평균 +1.54%와 분산 +35.85%를 개선했습니다(학습에서 제외한 조합 `R² = 0.81`). 그러나 화학 인코더 없이는 미스크리닝 화합물을 예측할 수 없으며 Norman 조합 CRISPR 스크린에서는 심각한 오차 폭증을 보였습니다(L2 12.45; [Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-025-02772-6), [Wu et al. 2025b](https://doi.org/10.52202/085713-3225)).

불안정한 적대 인코더를 직접 **잠재 최적화**(latent optimization)로 대체한 **biolord**([Piran et al. 2024](https://doi.org/10.1038/s41587-023-02079-x))는 알려진 속성과 미지 기저 변이 사이의 엄격한 **latent disentanglement**를 강제해 sci-Plex3의 학습에 포함되지 않은 약물에서 `r² = 0.76 ± 0.0005`(사전학습 chemCPA `0.51`, 일반 chemCPA 및 기준선 `0.40`)를 달성했고 Norman 상위 20개 정규화 MSE를 GEARS 0.47 대비 0.37(유전자 1개 미학습)과 0.53 대비 0.50(유전자 2개 미학습, **그림21-13b**)으로 줄였습니다. 미스크리닝 유전 perturbation을 다루는 **GEARS**([Roohani et al. 2024](https://doi.org/10.1038/s41587-023-01905-6))는 co-expression 그래프와 Gene Ontology 유사도 그래프를 결합해(**그림21-13a**) 학습에 포함되지 않은 단일 유전자 perturbation 상위 20개 DEG MSE를 30–50%, 두 유전자가 모두 미학습인 이중 perturbation을 최대 53% 줄이고 유전 상호작용 `R² ≈ 0.4`(CPA 약 0)를 보고했으나 하나의 세포 유형 내 잘 주석된 유전자로 범위가 제한됩니다. 조건부 가역 신경망(conditional invertible neural network)으로 화학, 유전, 단백질 변이 입력을 잇는 **PerturbNet**([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3))은 ChemicalVAE, GenotypeVAE, ESM-1v 임베딩을 scVI 공간으로 매핑하는 한편 LINCS-Drug `R²`를 부풀리는 입체이성질체 데이터 누출(stereoisomer leakage)을 폭로했으며 학습에 포함되지 않은 perturbation과 맥락의 동시 전이에는 여전히 실패합니다.

![시험하지 않은 유전자 하나가 시험한 유전자에 이어진 네트워크와 두 방법의 오차 막대](../assets/figures/ch21_fig13_a_gene_known_by_its_neighbors.png)

**그림 21-13. 시험하지 않은 유전자를 이웃 유전자로 예측하는 GEARS.** (a) 기능이 비슷한 유전자끼리 이어져 있습니다. 가운데 유전자를 knockout한 세포는 학습 자료에 없었으므로 모델은 시험한 이웃 유전자(남색)에서 배운 내용을 이용합니다. 네트워크는 예시입니다. (b) 두 유전자를 함께 교란했을 때의 오차입니다. 둘 가운데 하나를 시험하지 않은 경우와 둘 다 시험하지 않은 경우를 비교하며 낮을수록 좋습니다. 자료: [Piran et al. 2024](https://doi.org/10.1038/s41587-023-02079-x).

### 분포 수준의 최적수송과 조건부 Monge 사상

처리 후 세포의 표현을 `z + δ`로 나타내고 모든 세포의 시작 위치에 같은 이동량 `δ`를 더한다고 해 봅시다. 두 세포가 1과 4에 있을 때 각각 2를 더하면 위치는 3과 6이 되고 두 세포 사이의 거리는 여전히 3입니다. 이 공간에서 모든 세포를 똑같이 이동시키면 평균을 목표에 맞출 수 있어도 세포들이 서로 가까워지거나 멀어지는 변화는 재현할 수 없습니다. **CellOT**는 시작 상태에 따라 이동량이 달라지는 함수 `T(x)`를 학습하지만 이 함수로 관측한 두 집단의 분포를 연결해도 개별 세포가 실제로 어떤 경로를 따랐는지는 알 수 없습니다([Bunne et al. 2023](https://doi.org/10.1038/s41592-023-01969-x)). 연구팀은 한 환자에게서 유래한 흑색종(melanoma) 세포주 두 개의 세포 97,748개를 영상으로 관찰했습니다. 약물 처리 후 세포 집단 전체의 인산화 ERK(phosphorylated ERK, pERK) 분포는 예측값과 측정값이 비슷했습니다([Bunne et al. 2023](https://doi.org/10.1038/s41592-023-01969-x)). 이 값은 처리 전과 처리 후에 서로 다른 세포를 측정한 결과입니다. 따라서 집단 분포가 일치함은 보여 주지만 처리된 어느 세포가 처음의 어느 세포에 해당하는지는 알려 주지 않습니다.

측정된 스크린 내부에서 인과 효과를 분리하는 **CINEMA-OT**([Dong et al. 2023](https://doi.org/10.1038/s41592-023-02040-5))는 FastICA와 Chatterjee 교차 순위 독립성 검정(cross-rank independence test)으로 교란 요인과 처리 신호를 분리한 뒤 Sinkhorn 최적수송으로 짝짓습니다(**그림21-14**). 50,000개 세포를 약 1분 만에 처리해 클론 바코드 없이 단일세포 **개별 처리 효과**(individual treatment effect, ITE)와 시너지를 추정하지만 학습에 포함되지 않은 perturbation과 세포 쌍에 외삽할 수 없으며 심한 differential abundance에서 성능이 저하됩니다.

![세포 주기를 따라 놓인 처리한 세포와 처리하지 않은 세포, 짝지은 선, 막대 두 개](../assets/figures/ch21_fig14_compare_with_the_right_cell.png)

**그림 21-14. 처리한 세포를 같은 상태의 처리하지 않은 세포와 비교하는 CINEMA-OT.** (a) 유전자 A의 RNA는 세포 주기가 진행되면서 늘어나며 처리한 세포(남색)는 대부분 늦은 시기에 있습니다. 선은 처리한 세포를 시기가 가장 가까운 처리하지 않은 세포(흰색)와 잇습니다. (b) 처리한 세포 전체와 처리하지 않은 세포 전체의 차이에는 약물의 효과와 세포 주기의 효과가 섞여 있습니다. 짝지은 세포의 차이가 약물의 효과입니다. 두 막대는 (a)의 세포로 계산했으며 세포는 예시입니다.

약물별 ICNN을 단일 전역 조건부 수송 사상 `T_θ(s, c)`로 대체한 **CMonge**([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8))는 **primal Monge gap** 규제, Sinkhorn 발산(Sinkhorn divergence), DeepSets 다중 약물 풀링(pooling), RDKit 또는 작용기전(mechanism of action, MoA) 및 로그 용량 인코딩을 결합합니다. SciPlex 자료에는 약물 187개를 농도 4가지로 처리한 748개 조건이 있습니다. 연구진은 약물을 21개 묶음으로 나눠 한 묶음씩 번갈아 평가에 썼습니다(cross-validation). 매번 약물의 약 5%를 학습에서 제외했습니다(**그림21-15a**). 가장 높은 농도인 10,000 nM에서(**그림21-15b**) CMonge-MoA는 `R² = 0.900 ± 0.059`, `W₂ = 3.873 ± 0.643`, `MMD = 0.013 ± 0.005`를 기록했고 구조 정보만 쓴 CMonge-RDKit도 `R² = 0.781 ± 0.187`, `W₂ = 4.232 ± 0.896`, `MMD = 0.020 ± 0.012`로 chemCPA(`R² = 0.760 ± 0.211`, `W₂ = 4.767 ± 0.976`, `MMD = 0.195 ± 0.035`)보다 분포 MMD 오차를 약 10배 줄이면서(**그림21-15c**) 이봉 분포의 퍼짐 정도와 trametinib 처리에 따른 MAPK 경로 반응(Jaccard 0.429)을 보존했습니다. 다만 최상위 MoA 임베딩에는 소량 처리 표본이 필요하고 DeepSets 평균화는 복합 시너지를 놓치며 33개 약물 이미징 스크린의 학습에 포함되지 않은 단일 약물 일반화는 여전히 어렵습니다.

![약물 187개를 농도 네 가지로 놓고 약물 아홉 개를 표시한 띠와 구간이 있는 점 세 개씩의 그래프 두 개](../assets/figures/ch21_fig15_drugs_left_out.png)

**그림 21-15. 학습하지 않은 약물로 시험한 CMonge.** (a) 열 하나가 약물 187개 가운데 하나이며 농도는 4가지입니다. 조합은 모두 748개입니다. 21번의 시험마다 약물의 약 5%를 학습에서 뺐습니다(산호색). 표시한 약물은 예시입니다. (b) 뺀 약물에 가장 높은 농도를 처리했을 때의 평균 변화를 예측한 R²입니다. 구간은 논문에 적힌 ± 값입니다. CMonge에는 약물의 표적을 알려 주거나 화학 구조만 알려 줍니다. 구조만 알려 준 CMonge와 chemCPA는 구간이 겹칩니다. (c) 세포 분포 전체의 오차(MMD, 낮을수록 좋음)는 CMonge가 약 10배 낮습니다. 자료: [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8).

### 초거대 perturbation 아틀라스, 집합 트랜스포머 및 world model

화학 perturbation 스크리닝 규모를 약 100배 확장한 **Tahoe-100M**([Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035))은 47개 평가 가능 암세포주(50개 세포주를 spheroid village에 함께 배양), 379개 약물, 1,135개 약물 용량 쌍, 52,886개 고유 조건에 걸쳐 최소 QC 기준 1억 60만 개(전체 QC 9,560만 개) 세포를 측정했습니다(조건당 중앙값 1,287세포, 기존 아틀라스 대비 23배). 반복 실험 plate 간 pseudobulk 상관은 중앙값 `r = 0.975`에 이르지만 부분 표집(subsampling) 분석에서는 표본 세포 수가 증가할수록 재현성이 가파르게 상승하는 관계가 나타납니다(**그림21-16a**). 중앙값 `r`은 `0.23`(`N = 25`세포)에서 `0.71`(`N = 1,600`세포)로 상승합니다(배가당 혼합 모델 기울기 `β = 0.079`, `P < 10⁻³⁰⁰`, 조건의 99.8%에서 증가). 반복 일치도 역시 지표별로 크게 벌어져 E-distance `r = 0.98`, Augur `0.73`, Gini `0.56`, 상대 생존율 `0.52`, 세포주기 정지 `0.49`, 전사체 이질성(transcriptomic heterogeneity) `0.29` 순이며(**그림21-16b**) 무작위 분할에서는 여러 세포주에 공통된 약물 효과가 학습과 평가 데이터 사이에 누출되어 일반화 성능이 과대평가됩니다.

![세포 25개에서 1,600개까지 올라가는 일치도 선과 접시 네 개, 그리고 여섯 지표의 막대](../assets/figures/ch21_fig16_how_many_cells_are_enough.png)

**그림 21-16. 세포가 많을수록 서로 더 일치하는 두 플레이트.** (a) Tahoe-100M에서 반복한 플레이트 사이의 상관계수 중앙값입니다. 점선은 세포 수가 두 배가 될 때마다 0.079씩 늘어나는 보고된 기울기를 따릅니다. 접시마다 축 아래에 적은 수만큼 세포를 그렸습니다. (b) 반응을 재는 여섯 지표에서 플레이트가 일치하는 정도입니다. E-distance는 세포 집단 전체를 비교하며 Augur는 처리한 세포를 처리하지 않은 세포와 얼마나 쉽게 구별할 수 있는지 봅니다. 자료: [Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035).

세포 집합 자체를 입력으로 다루는 Arc Institute의 **State**([Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052))는 6억 매개변수 상태 임베딩 인코더(`SE-600M`, 관측 1억 6,700만 세포)와 에너지 거리 MMD 손실로 학습한 집합 수준 **State Transition Transformer**(`ST`, 1억 개 초과 perturbation 세포; **그림21-17a**)를 결합합니다. 학습에서 제외되었으며 표본이 충분히 대표되지 않은 세포 맥락에서 State는 perturbation 변별력을 Tahoe-100M +66%, Parse-PBMC +29%, Replogle–Nadig +10% 높였고 Pearson Δ도 +91%, +48%, +10% 개선했습니다(**그림21-17b**). 그러나 세 가지 경계가 남습니다. State는 2,000개 고변동 유전자만 다루며(학습 분할 전용 선택 시 성능 하락) 원핫 perturbation ID를 써서 학습에 포함되지 않은 perturbation을 예측할 수 없고 독립 검증에서는 초기 버전의 zero-row 버그가 확인되면서 VCBench 순위 비율이 0.949에서 0.402로 떨어졌으며([Weidener et al. 2026](https://doi.org/10.64898/2026.06.18.733146), preprint) 단순 다층 퍼셉트론(MLP)이 6개 지표 중 3개에서 State를 앞섰습니다([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint).

![처리하지 않은 세포 집합과 칸이 늘어선 줄이 State에 들어가 처리한 세포 집합이 나오는 그림과 이득 막대](../assets/figures/ch21_fig17_a_slot_for_every_known_drug.png)

**그림 21-17. 아는 처리에 대해서만 세포 집합을 예측하는 State.** (a) 모델은 처리하지 않은 세포 집합과 알려진 약물마다 칸이 하나씩 있는 줄을 읽고 처리한 세포 집합을 내놓습니다. 새 약물은 칸이 없으므로 예측할 수 없습니다. (b) 데이터셋 세 가지에서 State가 다른 모델보다 나아진 정도입니다. 교란을 구별하는 능력과 변화의 크기(Pearson Δ)를 비교합니다. 자료: [Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052).

세 가지 최신 설계는 적응형 맥락 학습과 다단계 상태 예측 전개(rollout)를 지향합니다. **Stack**([Dong et al. 2026](https://doi.org/10.64898/2026.01.09.698608), preprint)은 100개 유전자 모듈 토큰 × `K = 256` 또는 `512`개 세포 위에서 세포 내부 어텐션과 세포 간 어텐션을 교대로 적용하고 NB 디코더, Sliced Wasserstein 사전분포, EMA 자기증류를 결합한 6,900만–6억 2,900만 매개변수 tabular transformer를 H100 GPU 1대로 2–3일간 6,000만–7,370만 인간 세포에 학습해 **인컨텍스트 학습**(in-context learning)으로 perturbation 분류를 +98.7%에서 +194.1% 높이고 Tabula Sapiens 26개 조직 중 22개에서 우승했으나 높은 배치 혼합 성능(0.801)과 상대적으로 낮은 생물학적 정보 보존 성능(0.474) 사이에 절충 관계(trade-off)가 나타났습니다. **CellOS**([Zhou et al. 2026b](https://doi.org/10.64898/2026.06.18.733163), preprint)는 3억 9,050만 세포로 120억 매개변수 희소 전문가 혼합(MoE) 트랜스포머를 **JEPA**(joint-embedding predictive architecture) 방식으로 학습해 Expression과 quantile-surprisal 기반 Perception 뷰를 정렬했으며 학습에서 제외한 5개 세포주에서 State에 결합 시 DE Spearman 0.590과 에너지 거리 상관 `r_edist = 0.619`(차순위 `0.373`)로 1위를 기록했지만 두 뷰 모두 정적 RNA에서 파생됩니다. 개념적 프레임워크인 **가상세포 world model**(Virtual Cell World Model, **VCWM**; [Xing & Song 2026](https://doi.org/10.1016/j.cell.2026.08.042))은 `(E, F, D)` 삼중 구조로 그래프 구조에 의해 제약되는 다양체 위에서 `z_{t+1} = F(z_t, a_t)`를 수행하는 rollout을 제안했으나 실증 벤치마크는 아직 없습니다.

### 소규모 동역학 perturbation 단백질체 모델

초대규모 정적 RNA 아틀라스가 언제나 개입 예측의 가장 효율적인 경로는 아닙니다. 소분자 약물은 단백질에 직접 결합해 정상 상태 mRNA 변화가 정착하기 수 시간 전부터 신호전달 연쇄를 재편합니다. **ProteinTalks**([Sun et al. 2026b](https://doi.org/10.1038/s41586-026-11001-9))는 18개 유방암 세포주, 63개 FDA 승인 약물, 914개 조합, 4개 시점(0, 6, 24, 48시간), 23,482건 세포독성 분석(cytotoxicity assay)에 걸친 3,800만 건 초과 DIA-MS 단백질체 측정값(5,585개 단백질)으로 정적 전사체 파운데이션 모델보다 **약 1,000배 적은 매개변수와 표본**으로 RK4 신경 ODE 단백질체 예측기와 이중 약물 SMILES 세포 생존율과 시너지 예측 head, SWAG 불확실성 추정을 결합합니다(**그림21-18a**).

![네 시점에 측정한 단백질 세 개의 곡선과 단백질 모델 및 RNA 모델 세 개의 막대 두 묶음](../assets/figures/ch21_fig18_proteins_move_first.png)

**그림 21-18. 시간에 따라 단백질을 따라가는 ProteinTalks.** (a) 모델은 약물을 넣고 0, 6, 24, 48시간 뒤에 측정한 값으로 단백질 5,585개의 곡선을 배웁니다. 세 곡선은 예시입니다. (b) 모델이 보지 않은 약물과 세포주 쌍 173개에서 얻은 점수입니다. 옅은 막대는 왼쪽부터 RNA 모델인 GeneCompass, UCE, Geneformer입니다. 자료: [Sun et al. 2026b](https://doi.org/10.1038/s41586-026-11001-9).

모달리티와 시간 척도를 생물학에 정합시킨 이 설계는 뚜렷한 분포 외 일반화와 wet lab 검증으로 이어졌습니다. ProteinTalks는 세포주 제외 cross-validation AUROC 0.95(AUPRC 0.89, 정확도 0.90)를 기록했고 학습에 포함되지 않은 약물과 세포주 쌍 173건의 PTNC 벤치마크에서 AUPRC 0.94, AUROC 0.89, 정확도 0.85로 GeneCompass(0.72 / 0.53 / 0.42), UCE(0.71 / 0.50 / 0.31), Geneformer(0.70 / 0.51 / 0.31)를 크게 앞섰습니다(**그림21-18b**). 비유방암 코호트(PTPC, 2,021표본: AUROC 0.77 대 0.54–0.72), 제로샷 비유방암 환자 유래 이종이식(patient-derived xenograft) 전사체(140표본: AUROC 0.676 대 0.528–0.576, **그림21-19**), 삼중음성유방암 501명 환자 임상 생존 층화(`P = 0.0004` / `0.002`)에서도 우세가 유지되었습니다. Wet lab 검증에서는 4종 신규 시너지(bosutinib과 tucatinib 또는 abemaciclib 조합, `ΔE_max = 0.28–0.74`), *AKR1C3* knockdown을 통한 약물 내성 역전(`Δln[IC50] = 4.24`), 3종 환자 유래 오가노이드(patient-derived organoid)의 나노몰 농도 범위 후보 약물(CAY10603, THZ-1)과 밀리몰 농도 범위 cisplatin의 효능 차이가 확인되어 moscot의 *NEUROD2* knockout과 더불어 생물학에 맞는 모달리티와 동역학 설계가 단순히 모델의 매개변수 규모를 키우는 것보다 중요할 수 있음을 보여 줍니다.

![세포주, 새로운 쌍, 다른 암, 생쥐 속 종양 시험의 점 네 개와 다른 모델의 막대](../assets/figures/ch21_fig19_four_tests_of_one_model.png)

**그림 21-19. 세 시험에서 다른 모델보다 높은 ProteinTalks.** 네 시험에서 얻은 ProteinTalks의 AUROC(남색 점)입니다. 왼쪽부터 세포주 하나를 뺀 시험, 약물과 세포의 새로운 쌍, 유방암이 아닌 암, 생쥐에서 키운 사람 종양입니다. 옅은 막대는 다른 모델의 범위이며 첫째 시험에서는 보고되지 않았습니다. 학습에는 유방암 세포를 썼습니다. 마지막 시험에는 종양의 RNA를 썼습니다. 시험마다 과제와 자료가 달라 네 점수를 서로 비교할 수 없습니다. 자료: [Sun et al. 2026b](https://doi.org/10.1038/s41586-026-11001-9).

**표21-2**는 다섯 개입 모델링 패러다임의 인코딩 방식, 일반화 범위, 검증된 정량 한계를 대조합니다.

**표 21-2. 잠재, 수송, 집합 트랜스포머, 인컨텍스트 및 단백질체 ODE 패러다임별 개입형 perturbation 반응 예측 아키텍처.**

| 패러다임 | 대표 모델 | 개입 인코딩 | 일반화 범위 (미학습 맥락 대 미학습 개입) | 검증된 정량 벤치마크 및 한계 |
|---|---|---|---|---|
| Latent disentanglement 및 그래프 기반 사전지식 | `scGen`, `CPA`, `biolord`, `GEARS`, `PerturbNet` | 이동 `δ`, 적대 학습 또는 최적화로 분리한 속성, co-expression+GO GNN, cINN flow | 알려진 이동을 새 세포주로 전이하거나 단일 세포주 내 구조 정보 또는 GO 기반 perturbation 예측, perturbation과 세포 맥락이 모두 미학습인 경우 전이 실패 | biolord sci-Plex3 `r² = 0.76` 대 chemCPA `0.51`, CPA Norman L2 `12.45`, PerturbNet LINCS 입체이성질체 누출 폭로 |
| 분포 수준의 최적수송 | `CellOT`, `CINEMA-OT`, `CMonge` | 약물별 ICNN, FastICA + Sinkhorn ITE, 전역 Monge gap + DeepSets RDKit/MoA | 이봉 분포의 퍼짐 정도 보존, CMonge는 분자 구조 및 MoA 기반 사전지식으로 미학습 약물 일반화, CINEMA-OT는 관측 표본 내 ITE 추정 | SciPlex 187약물 OOS: CMonge-MoA `R² = 0.900`, `MMD = 0.013`, RDKit `MMD = 0.020` 대 chemCPA `0.195`(약 10배 감소) |
| 집합 수준 전이 트랜스포머 | `State`(`SE-600M` + `ST`), `Tahoe-100M` 기반 | 에너지 거리 MMD 손실의 세포 집합 원핫 perturbation ID | 관측된 perturbation의 표본이 부족한 세포 맥락 전이 강점, 미학습 ID 일반화 불가 | 변별력 +66% Tahoe / +29% Parse / +10% Replogle, 2,000 HVG 제한, VCBench `0.949 → 0.402`, MLP 3/6 지표 우세 |
| 인컨텍스트 및 JEPA world model | `Stack`(preprint), `CellOS`(preprint), `VCWM` | 모듈 × 다세포 ICL 창, Expression–Perception JEPA, `(E, F, D)` 청사진 | Few-shot perturbation 분류(Stack) 및 State 교차 세포주 전이(CellOS), VCWM은 개념 단계 | Stack +98.7–194.1% perturbation 분류(1×H100), CellOS 12B MoE `r_edist = 0.619` 대 차순위 `0.373` |
| Perturbation 단백질체 ODE | `ProteinTalks` | 0/6/24/48시간 DIA-MS + RK4 신경 ODE + 이중 약물 SMILES + SWAG | 약 1,000배 작은 규모로 미학습 세포주, 미학습 약물 쌍, 비유방암, 제로샷 PDX 일반화 | PTNC 173쌍 AUPRC `0.94` / AUROC `0.89` / 정확도 `0.85` 대 RNA FM(`0.70–0.72` / `0.50–0.53`), 시너지 4종 및 PDO 3종 검증 |

<iframe src="../assets/animations/perturbation-transport-shift.html" title="모든 세포를 똑같이 옮기면 평균은 바뀌고 두 집단 사이의 거리는 그대로입니다" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![모의 세포 48개가 왼쪽에서는 모두 같은 방향으로 같은 거리만큼 이동해 처리 전 간격을 유지하고 오른쪽에서는 두 집단이 서로 다른 방향으로 이동해 목표 분포에 가까워집니다.](../assets/animations/perturbation-transport-shift.png)

</iframe>

모의 세포 48개는 처음에 두 집단을 이루고 서로 가까이 있습니다. 약물을 처리한 뒤에 두 집단이 멀어졌다고 해 봅시다. 모든 점에 같은 값을 더하면 평균을 맞춰도 두 집단 사이의 간격은 여전히 좁습니다. 그림의 MMD²는 모의 세포로 계산한 값이며 오른쪽에서는 모델을 학습시키지 않고 목표 분포에 맞춰 시작 상태별로 이동량을 정했습니다. 실제 SciPlex 약물 187개를 여러 묶음으로 나눠 한 묶음씩 번갈아 학습에서 빼고 평가했을 때 CMonge-RDKit과 chemCPA의 평균 발현 예측 `R²`는 각각 0.781과 0.760으로 비슷했습니다([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)). 두 모델의 MMD는 각각 0.020과 0.195였으며 이 값이 작을수록 예측 분포가 관측 분포에 가깝습니다.

Count-aware VAE, 조건부 확산, 시공간 수송, 전역 Monge 사상, 집합 트랜스포머, 동역학 단백질체 ODE가 이처럼 발전했음에도 독립 벤치마크 평가는 반복적으로 뚜렷한 역설을 드러냅니다. 표준 스크린에서 단순한 학습 집합 평균 이동, 선형 가산 모델(linear additive model), 사전지식 기반 회귀 모델(prior-knowledge regression)이 심층 perturbation 신경망과 대등하거나 이를 앞서는 현상입니다. 22장에서는 왜 높은 내부 상관이 독립 벤치마킹에서 뒤집히는지, 내부 표현이 실제로 인과적 유전자 조절 관계를 인코딩하는지, 그리고 단일세포 AI가 실험이나 환자 진료를 안전하게 안내하려면 어떤 엄격한 hold-out 검증 원칙, 불확실성 보정(uncertainty calibration), 임상 근거 수준 체계(clinical evidence tiers)가 필요한지 살펴봅니다.
