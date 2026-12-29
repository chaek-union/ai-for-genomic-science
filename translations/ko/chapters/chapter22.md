# 22장. 단일세포 AI 모델의 평가, 해석 및 중개 적용

서로 다른 두 약물이 각각 세포 분열을 늦춘다고 가정해 봅니다. 학습 집합의 평균 반응을 어느 약물에나 그대로 내놓는 기준 모델(baseline)도 이 공통된 변화는 맞힐 수 있습니다. 모델은 여러 약물에 공통된 변화와 각 약물에만 나타나는 변화를 얼마나 잘 구별할까요?

---

## Perturbation 벤치마크 평가의 전개와 재검토

2025년과 2026년 사이 단일세포 perturbation 예측 모델의 평가는 세 단계의 실증적 전개와 재검토를 빠르게 거쳤습니다. 첫째, 독립 벤치마크들은 사전학습 파운데이션 모델과 특화 신경망이 단순 평균, 선형, 가산 기준 모델에 번번이 뒤처진다는 사실을 보였습니다. 둘째, 지표 보정 연구들은 희소한 perturbation 스크리닝에서 perturbation에 반응하지 않는 수천 개의 배경 유전자가 일으키는 심각한 신호 희석(signal dilution)이 비가중 오차 지표를 왜곡함을 입증했습니다. 셋째, 종합 검증 연구들은 신호 희석을 보정하더라도 데이터로부터 학습한 강한 선형 기준 모델과 생물학적 사전지식 임베딩이 대부분의 유전적 및 화학적 스크리닝에서 복잡한 신경망 디코더와 대등하거나 앞선다는 점을 확립했습니다.

### 선형, 가산 및 평균 이동 기준 모델 점검

첫 충격은 독립 연구팀들이 사전학습 트랜스포머와 개입 예측 신경망을 기초 통계 기준 모델과 직접 겨루면서 시작되었습니다. 5개 테스트 분할(방법당 155개 테스트 행)로 평가한 Norman 이중 CRISPR perturbation에서 단일 유전자 변화량을 그대로 더하는 단순 가산 기준 모델(additive baseline)은 평균 L2 = 2.7949와 R²_Δ = 0.8917을 기록해 평가된 모든 파운데이션 모델과 딥러닝 모델을 앞섰습니다([Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-025-02772-6); **그림22-1a**). Geneformer는 3.4870(R²_Δ = 0.7738)에 머물렀고 GEARS(4.1137), scBERT(4.3894), UCE(4.3896), scGPT(4.7257), scFoundation(4.8062), 무변화 기준 모델(no-change baseline, 5.8283), CPA(12.4469)가 뒤를 이었습니다. 124,000개 유전자 쌍 검정 가운데 5,035개 상호작용이 5% false discovery rate 기준을 충족했지만(완충적 상호작용(buffering interaction) 2.3%, 상승적 상호작용(synergistic interaction) 0.6%, **그림22-1b**) 비가산 유전 상호작용(non-additive genetic interaction) 탐지에서 무변화 기준 모델을 넘은 모델은 7개 중 0개였습니다. 학습에서 제외한 단일 perturbation(Adamson, Replogle K562, RPE1)에서도 선형 PCA-ridge(Ŷ = G W Pᵀ + b)와 평균 이동 기준 모델이 모든 딥러닝 모델과 대등하거나 우세했으며 다른 세포주의 perturbation 스크리닝으로 사전학습한 perturbation 행렬 P를 전이한 경우에만 일관된 향상이 나타났습니다.

![단일 교란 두 가지에서 달라진 유전자 여섯 개, 두 변화의 합과 실제 이중 교란, 그리고 유전자 쌍의 판](../assets/figures/ch22_fig01_add_the_two_effects.png)

**그림 22-1. 두 단일 교란의 효과를 더하는 가산 기준 모델.** (a) 유전자 1과 유전자 2를 하나씩 교란했을 때 달라진 유전자 여섯 개입니다. 쌓은 막대는 두 변화의 합이며 원은 둘을 함께 교란했을 때 측정한 변화입니다. 유전자 F(산호색)만 합에서 벗어납니다. 변화량은 예시입니다. (b) 네모 하나가 유전자 쌍 약 250개입니다. 124,000번의 검정 가운데 약 4%인 5,035개 상호작용이 합에서 벗어났습니다. 자료: [Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-025-02772-6).

Adamson, Norman, Replogle K562, RPE1 네 데이터셋 모두에서 학습 세트 평균 perturbation 반응을 그대로 예측하는 기준 모델이 Pearson Δ 기준으로 scGPT와 scFoundation을 모두 앞섰습니다(**그림22-2**). 평균 기준 모델은 각각 0.711, 0.557, 0.373, 0.628을 기록한 반면 scGPT는 0.641, 0.554, 0.327, 0.596이었고 scFoundation은 0.552, 0.459, 0.269, 0.471에 그쳤습니다([Csendes et al. 2025](https://doi.org/10.1186/s12864-025-11600-2)). Gene Ontology 주석(0.739, 0.586, 0.480, 0.648)이나 scELMO 임베딩(0.706, 0.663, 0.471, 0.651)을 입력으로 사용한 Random Forest 모델은 두 파운데이션 모델을 모두 앞섰으며 표적 CRISPR 유전자 자체를 제외하면 상위 20개 differentially expressed gene (DEG) 예측에서 scGPT가 보였던 성능 우위도 사라졌고 Adamson처럼 이질성이 낮은 스크리닝(쌍별 상관 중앙값 *r* = 0.662, K562는 0.117)은 단순 점수를 더욱 부풀렸습니다.

![데이터셋 네 개에서 학습 평균, 랜덤 포레스트, scGPT, scFoundation의 점수](../assets/figures/ch22_fig02_the_average_wins.png)

**그림 22-2. 파운데이션 모델 두 개보다 점수가 높은 학습 자료의 평균 반응.** 데이터셋 네 개에서 예측한 변화와 측정한 변화의 피어슨 상관계수입니다. 검은 선은 모든 교란에 똑같은 평균 반응을 예측한 점수입니다. 랜덤 포레스트는 교란한 유전자의 Gene Ontology 용어만 압니다. 자료: [Csendes et al. 2025](https://doi.org/10.1186/s12864-025-11600-2).

같은 세포주에서 모델을 개발할 때 쓰지 않은 유전자를 교란하면 결과를 얼마나 잘 예측할 수 있을까요? 한 사전 공개 논문의 연구진은 Replogle K562 실험 자료 중 모델 개발에 쓰지 않은 표적 유전자 7,323개로 F5r을 평가했습니다([Zhang et al. 2026d](https://doi.org/10.64898/2026.12.03.771076)). 비교 기준은 모든 표적에서 발현량이 달라지지 않는다고 예측하는 방법이었습니다. 표적 7,323개에 대해 계산한 F5r의 제곱오차는 이 기준보다 3.6% 컸습니다.

**Systema** 프레임워크는 10개 Perturb-seq 스크리닝에서 이러한 착시의 생물학적 원인을 규명했습니다([Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8)). Perturbation을 받은 세포들은 Replogle RPE1 세포에서 G1기 비율이 25%에서 46%로 급증하는 현상(*P* = 2.3 × 10⁻⁴³, 25장 참조, **그림22-3a**)처럼 스트레스와 세포주기 정지(cell-cycle arrest)에 따른 강한 **체계적 변동**(systematic variation)을 공유합니다. 비처리 대조군을 기준으로 발현 변화를 계산하면 이 공통 방향만 흉내 내는 모델이 높은 점수를 받습니다. 실제로 10개 중 10개 데이터셋에서 perturbation을 받은 세포들의 평균 반응을 예측하는 기준 모델이 모든 딥러닝 모델을 Pearson Δ에서 앞섰고 평균 이동 방향과의 코사인 유사도(cosine alignment)는 평균 0.41 ± 0.18(Adamson 0.76, Norman 0.50, K562 0.32)에 달했으며 표준 Pearson Δ는 체계적 변동과 *r* = 0.91(scGPT) 및 0.95(GEARS)의 강한 상관을 보였습니다. 기준점을 **perturbed centroid**(perturbation을 받은 세포들의 평균 발현 벡터)로 재설정하자 평균 코사인 유사도가 −0.06으로 떨어지고(**그림22-3b**) 체계적 변동 상관이 0.21로 낮아졌으며 파인튜닝 scGPT가 염색체 불안정성(chromosomal instability) 분류에서 우연 이상(ROC AUC = 0.73)을 기록한 경우를 제외하면 대부분 모델의 표적 특이적 정확도는 0 부근으로 드러났습니다.

![대조군 세포 100개와 교란한 세포 100개 가운데 G1기 세포, 그리고 평균 변화와 닮은 정도를 나타낸 점 세 쌍](../assets/figures/ch22_fig03_a_change_that_all_share.png)

**그림 22-3. 여러 교란이 함께 일으키는 변화.** (a) Replogle RPE1에서 대조군 세포의 25%와 교란한 세포의 46%가 G1기에 있었습니다. 원 하나가 세포 100개 가운데 하나입니다. (b) 교란마다 나타난 변화와 평균 변화의 코사인 유사도입니다. 산호색 점은 교란한 세포를 대조군과 비교한 값입니다. 남색 점은 교란한 세포 전체의 평균과 비교한 값이며 함께 나타난 변화가 빠집니다. 자료: [Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8).

### 신호 희석과 동적 범위 보정 지표

소수의 유전자만 반응할 때 수천 개 유전자의 제곱오차를 평균하면 그 반응이 잘 드러나지 않을 수 있습니다. 이를 **신호 희석**(signal dilution)이라고 합니다(**그림22-4a**). 14개 스크리닝을 분석한 연구에서 교란 하나당 발현량이 유의하게 달라진 유전자(DEG)는 Replogle K562에서 평균 3.25개, Norman19에서 평균 102.09개였습니다(**그림22-4b**). 중앙값은 Replogle K562에서 1개, Nadig HepG2에서 0개, Wessels23에서 8개였습니다([Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)).

![유전자 세 개의 높은 오차 막대와 수많은 낮은 막대, 그 합, 그리고 스크리닝 두 개에서 반응한 유전자의 평균 개수](../assets/figures/ch22_fig04_quiet_genes_hide_the_answer.png)

**그림 22-4. 소수 유전자의 반응을 가리는 조용한 유전자들의 오차.** (a) 교란에 반응한 유전자 세 개는 오차가 큽니다. 조용한 유전자 126개의 작은 오차를 모두 더하면 그보다 큽니다. 오차는 예시입니다. (b) 스크리닝 두 개에서 교란 하나당 발현이 달라진 유전자의 평균 개수입니다. 자료: [Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w).

Miller 연구진은 같은 교란을 가한 세포를 반씩 나눠 한쪽의 평균 발현량으로 다른 쪽의 발현량을 예측했습니다. 이를 **세포를 반씩 나눈 비교**(technical duplicate)라고 불렀습니다(**그림22-5a**). Replogle K562에서는 교란의 약 95%에서 이 방법으로 예측한 값의 평균제곱오차(MSE)가 평균 기준 모델보다 컸습니다(**그림22-5b**). 모든 유전자의 오차에 같은 가중치를 줬을 때의 결과입니다.

![한 교란의 세포를 두 접시로 나눈 그림과 산호색이 95개인 교란 100개](../assets/figures/ch22_fig05_the_same_cells_split_in_two.png)

**그림 22-5. 같은 실험의 반복보다 평균에 좋은 점수를 주는 지표.** (a) 같은 교란을 가한 세포를 반으로 나누고 한쪽의 평균으로 다른 쪽을 예측합니다. (b) Replogle K562에서는 교란의 약 95%에서 모든 교란의 평균이 같은 세포의 나머지 반보다 비가중 오차가 작았습니다. 네모 하나가 교란의 1%입니다. 자료: [Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w).

특정 스크리닝에서 평가 지표가 실제로 변별력을 갖는지 검증하기 위해 [Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)은 평균 기준 모델과 보간하여 추정한 반복 실험 기반 성능 상한(replicate ceiling) 사이의 여유 폭을 재는 **동적 범위 비율**(Dynamic Range Fraction, DRF)을 제안했습니다. 비가중 MSE 대신 DEG 가중치와 보정을 적용한 지표인 가중 MSE(WMSE), 가중 R²_Δ, perturbation 판별 점수(perturbation-discrimination score, NIR/PDS)로 전환하자 초기 순위가 부분적으로 역전되었습니다. Replogle22 K562(*n* = 2,045)에서 scGPT는 가장 낮은 WMSE(0.027 ± 0.001, 상위 100개 DEG 대조군 Pearson Δ = 0.367 ± 0.009, 전체 유전자 대상 centroid 기준 Pearson Δ = 0.081 ± 0.003)를 기록했고 GEARS, scLambda, PRESAGE에서도 성능 향상이 나타났습니다. 조합 스크리닝에서 Norman19는 96%가 가산적이어서 가산 기준 모델이 이상적 간극의 88%를 포착해 딥러닝 모델이 18개 중 6개 지표에서만 앞선 반면 조합 perturbation의 coverage(가능한 조합 중 실험에서 관측한 범위)가 10.3%(Norman19는 0.63%)인 Wessels23에서는 PRESAGE가 18개 중 15개 지표에서 가산 기준 모델을 이겼습니다. 보정 지표는 후속 분석에서의 생물학적 pathway 복원 성능(*ρ* = 0.76–0.84) 및 유전자 이웃 복원(*ρ* = 0.58–0.77)과도 높은 상관을 보였습니다.

### 데이터로부터 학습한 강한 기준 모델과 사전지식 임베딩의 우세

**신호, 한계 및 기준 모델**(Signal, Bounds, and Baselines, SBB) 프로토콜로 7개 데이터셋을 재검증한 [Vollenweider & Bühlmann 2026](https://doi.org/10.64898/2026.04.20.719650)(preprint)은 **기준 모델 판별 점수**(Baseline Discrimination Score, BDS)와 **Meta-PDS**를 통해 평가 지표 보정의 효과와 신경망 아키텍처 자체의 효과를 구분했습니다. 비가중 MSE는 Replogle K562와 Nadig HepG2에서 27.5%, Frangieh21에서 0.4%의 perturbation에서만 신호와 기준 모델을 구분한 반면 DEG 가중 MSE는 BDS를 84%–100%로 회복시켰습니다(**그림22-6**). 세포를 반씩 나눠 비교했을 때 centroid 기준 Pearson Δ PDS는 각각 0.919, 0.841, 0.501이었습니다. 그러나 다출력 선형 회귀(multi-output linear regression), 전역 epistasis(global epistasis), target scaling(표적별 반응 크기를 조정하는 기준 모델) 같은 데이터로부터 학습한 강한 기준 모델(learned baseline)을 포함하자 결론은 다시 뒤집혔습니다. Wessels23, Norman19, Replogle20에서 GEARS, PRESAGE, scLambda, PDAE, scGPT 가운데 가중 지표에서 선형 회귀를 넘은 모델은 하나도 없었고 Frangieh21과 Adamson16 단일 perturbation에서는 target scaling이 딥러닝 모델과 대등하거나 앞섰습니다. Nadig25 HepG2에서조차 PRESAGE의 보정 중앙값(0이 최선, 1이 최악인 척도)은 wMSE 0.81과 가중 centroid 기준 Pearson Δ 0.76에 머물러 비가중 수치(0.00과 0.09)와 달리 반복 실험 기반 성능 상한에 크게 못 미쳤습니다.

![똑같은 유전자 가중치와 반응에 따른 가중치의 막대, 그리고 스크리닝 세 개에서 평균과 구분된 교란의 비율](../assets/figures/ch22_fig06_weights_bring_the_signal_back.png)

**그림 22-6. 반응한 유전자에 가중치를 주면 드러나는 신호.** (a) 가중치가 같으면 모든 유전자의 비중이 같습니다. 다른 방식에서는 반응한 유전자(산호색)에 큰 가중치를 줍니다. 가중치는 예시입니다. (b) 지표가 신호와 기준 모델을 구분한 교란의 비율입니다. 남색 막대는 가중치를 준 뒤 보고된 범위 84–100%입니다. 자료: [Vollenweider & Bühlmann 2026](https://doi.org/10.64898/2026.04.20.719650), preprint.

Norman, 4개 Essential 세포주(각 약 2,000개 perturbation), SciPlex3, Tahoe-100M에 걸쳐 600개 이상의 임베딩과 예측기 조합(약 5,500 GPU시간)을 시험한 연구는 실제 예측 이득의 출처를 정확히 짚어냈습니다([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint). 상위 10개 유전자 표현 벡터(gene representation)는 모두 생물학적 또는 문헌 사전지식 기반 임베딩(STRING WaveGC, GenotypeVAE, GenePT)이 차지했습니다. K562에서 단순 kNN 회귀만으로 평균 기준 모델과 반복 실험 기반 성능 상한 사이 격차의 77%를 메워 같은 임베딩을 사용한 잠재 확산 모델(Latent Diffusion), 플로우 매칭(Flow Matching), 슈뢰딩거 브리지(Schrödinger Bridge, 각 약 1,000 GPU시간) 및 GEARS를 모두 앞섰습니다. 여러 사전지식 임베딩을 결합한 멀티모달 트랜스포머 융합은 Jurkat과 K562에서 실험 오차 한계에 도달하고 HepG2에서 86%, RPE1에서 53%의 격차를 좁혔으나(**그림22-7**) 소분자 약물 스크리닝(SciPlex3, Tahoe-100M)에서는 개선에 실패했습니다. AIDO.Cell 3M의 *in silico* knockout 파인튜닝은 kNN을 넘었지만 인덱싱과 STRING GNN 파인튜닝은 과적합을 일으켰습니다. 이 연구들을 종합하면 perturbation 예측의 진전은 복잡한 디코더보다 보정 지표, 생물학적 사전지식, 공정하게 학습하고 평가한 기준 모델에 더 크게 좌우됩니다.

![평균과 같은 실험의 반복 사이를 77%, 86%, 53%까지 채운 기둥 세 개](../assets/figures/ch22_fig07_how_much_of_the_gap.png)

**그림 22-7. 생물학적 사전지식으로 좁힌 반복 실험과의 격차.** 아래 선은 모든 교란의 평균이며 위 선은 같은 실험을 반복했을 때의 한계입니다. 채운 부분은 각 방법이 좁힌 격차의 비율입니다. K562의 방법은 가까운 유전자들의 평균을 쓰며 나머지 둘은 여러 사전지식을 결합합니다. 자료: [Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint.

<iframe src="../assets/animations/perturbation-metric-illusion.html" title="애니메이션: 공통 perturbed centroid를 차감하면 대조군 기준 Pearson 상관에 가려졌던 가산 기준 모델 대비 실패가 드러나는 과정" loading="lazy" style="display:block;width:100%;height:563px;margin:1.5em 0 1em;border:0">

![10개 유전자 perturbation 막대에서 대조군 기준 높은 상관 r = 0.85가 centroid 차감 뒤 −0.04로 무너지는 변환과 가산 기준 모델 L2 = 2.79가 선두인 Norman 이중 perturbation 실증 L2 비교를 함께 담은 그림](../assets/animations/perturbation-metric-illusion.png)

</iframe>

비처리 대조군을 기준으로 계산한 표준 perturbation 상관은 Replogle RPE1 세포에서 G1기 비율이 25%에서 46%로 늘어난 것과 같은 공통 실험 스트레스와 세포주기 정지를 표적 특이적 유전자 조절과 섞어 버립니다([Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8); 25장 참조). 예측값의 기준점을 perturbed centroid로 옮겨 공통 성분을 차감하면 평균 코사인 유사도가 0.41에서 −0.06으로 떨어지며 이는 Norman 이중 perturbation에서 단순 가산 기준 모델(L2 = 2.79, R²_Δ = 0.892)이 Geneformer(3.49), GEARS(4.11), scBERT(4.39), UCE(4.39), scGPT(4.73), scFoundation(4.81)을 모두 앞선 [Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-025-02772-6)의 결과와 일치합니다. DEG 가중치와 동적 범위 보정이 perturbation에 반응하지 않는 배경 유전자의 신호 희석을 완화하지만([Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)) 보정된 가중 지표에서도 데이터로부터 학습한 강한 선형 기준 모델은 여전히 딥러닝 perturbation 모델과 대등하거나 앞섭니다([Vollenweider & Bühlmann 2026](https://doi.org/10.64898/2026.04.20.719650), preprint).

---

## 다차원 일반화 벤치마크

Perturbation 스크리닝은 모델이 내세우는 주장 중 한 축만 검증합니다. 2025년부터 2026년까지 등장한 다차원 벤치마크 스위트들은 동일한 연산 예산 아래 batch correction, 세포 유형 주석, 유전자 네트워크 추론, 멀티오믹스 통합, 시간적 순서 추론(temporal ordering), 약물 반응 전이로 평가를 확장해 사전학습 규모 확대가 폭넓은 생물학적 일반화로 이어지는지 그리고 어떤 표적 적응 기법이 assay 변화에 따른 성능 저하를 회복하는지 점검했습니다.

### 평가 과제의 다양성, 규모 상관 및 다중 역량 평가

다중 과제 평가들은 사전학습 규모 확대만으로 후속 성능 향상이 보장되지 않음을 보여 줍니다. 다중 과제 벤치마크인 **scEval**은 10개에서 11개의 공개 파운데이션 모델을 8개 과제(batch correction, 멀티오믹스, 주석, 유전자 기능, perturbation, 조절 네트워크, imputation, 시뮬레이션)에서 평가해 사전학습 세포 수, 조직 수, 매개변수 수와 후속 정확도 및 배치 점수 사이에 유의한 상관이 없음(*P* > 0.05)을 밝혔습니다([Liu et al. 2026c](https://doi.org/10.1002/advs.202514490)). 평균 batch correction에서는 Harmony와 ResPAN만 원시 카운트를 앞섰고(scGPT는 ResPAN 대비 11개 중 1개, Harmony 대비 11개 중 2개 승리) 멀티오믹스에서는 scGLUE가 scGPT를, 시뮬레이션에서는 scDesign3가 선두를 지켰습니다. CD3 Reactome 경로 복원에서는 고전적 scWGCNA가 1,943개 중 913개를 복원한 반면 scGPT는 7개, Geneformer는 8개, CellFM과 scFoundation은 0개에 그쳤습니다(**그림22-8**). 파인튜닝은 추가 파인튜닝 없이 표현의 성능을 평가하는 zero-shot probing보다 유의하게 우수했으며(*P* = 1.9 × 10⁻³) 5개 층 고정 파인튜닝이 전체 파인튜닝과 대등한 성능을 낸 반면 LoRA는 이득 없이 학습 속도만 늦추었습니다.

![경로 1,943개의 판 네 개에 913개, 8개, 7개, 0개를 채운 그림](../assets/figures/ch22_fig08_pathways_that_were_found.png)

**그림 22-8. 사전학습 모델보다 훨씬 많은 경로를 찾은 공발현 분석.** 점 하나가 Reactome 경로 1,943개 가운데 하나이며 채운 점은 자료에서 복원한 경로입니다. scWGCNA는 함께 늘고 주는 유전자를 묶습니다. 그림에 없는 CellFM도 하나도 복원하지 못했습니다. Geneformer와 scGPT의 채운 점은 잘 보이도록 크게 그렸습니다. 점의 위치에는 뜻이 없습니다. 자료: [Liu et al. 2026c](https://doi.org/10.1002/advs.202514490).

Perturbation 특화 스위트도 같은 한계를 확인했습니다. 6개 데이터셋에서 60회 이상 Optuna 탐색과 5개 시드(3,700 GPU시간 초과)를 투입한 **PerturBench**에서는 단순 잠재 가산(Latent Additive) 및 디코더 전용 기준 모델이 Srivatsan20(잠재 가산 RMSE = 0.018, 순위 기반 평가 점수(rank) 0.15 대 CPA 0.020/0.16, biolord 0.086/0.35), Norman19(0.043/0.014 대 GEARS 0.069/0.055), Jiang24에서 CPA, SAMS-VAE, biolord, GEARS와 대등하거나 앞섰습니다. CPA의 적대적 손실(adversarial loss)을 제거하자 rank가 0.16에서 0.10으로 개선되었고 가중치가 고정된(frozen) scGPT 임베딩은 RMSE를 0.018에서 0.017로 미미하게 바꿨을 뿐이며 McFalineFigueroa23에서는 어떤 모델도 rank 0.4 미만에 도달하지 못했습니다([Wu et al. 2025b](https://doi.org/10.52202/085713-3225)). 12개 맥락 전이(context transfer)와 17개 perturbation 데이터셋을 평가한 [Wei et al. 2025a](https://doi.org/10.1038/s41592-025-02980-0)은 최상위 맥락 전이 모델조차 상관계수가 0.86에 달해도 상위 100개 DEG 중 약 10%만 복원하며(**그림22-9**) 맥락 간 이질성이 커질수록 성능이 급락함(*r* = −0.78, *P* = 0.0027)을 보였습니다. 단일 유전 perturbation에서는 언어 모델 임베딩을 쓴 선형 GenePert와 MLP scouter가 scGPT와 Geneformer 임베딩을 앞섰고 화학 조합에서는 단순 baseReg가 6개 지표 모두에서 CPA를 이겼습니다. **PERTURBQA**에서는 differential expression 여부를 판별하는 이진 분류에서 GEARS와 scGPT가 무작위 수준(종종 STRING 규칙 이하)에 머문 반면 검색 증강 **SUMMER**가 10개 중 8개 데이터셋 과제 쌍에서 AUROC 1위를 기록하면서도 발현 증가와 감소 방향에 관한 환각(directional hallucination)을 드러냈습니다([Wu et al. 2025c](https://doi.org/10.48550/arxiv.2502.21290), preprint).

![r = 0.86인 예측 변화와 측정 변화의 산점도, 그리고 크기순으로 놓은 막대 100개 가운데 남색 막대 10개](../assets/figures/ch22_fig09_a_high_score_and_few_genes.png)

**그림 22-9. 높은 상관계수와 함께 나타난 부실한 유전자 목록.** (a) 상관계수가 0.86인 예측 변화와 측정 변화입니다. 점은 예시입니다. (b) 가장 좋은 모델도 상관계수가 0.86에 이르렀지만 크게 변한 유전자 100개 가운데 약 10개만 찾았습니다. 막대 하나가 유전자 하나이며 남색 막대는 예시입니다. 자료: [Wei et al. 2025a](https://doi.org/10.1038/s41592-025-02980-0).

**VCBench**는 5개 파운데이션 모델(TranscriptFormer, UCE, Geneformer V2-316M, scGPT, Arc State)을 5개 역량에 걸쳐 고전 기준 모델과 대조했습니다([Weidener et al. 2026](https://doi.org/10.64898/2026.06.18.733146), preprint; **그림22-10**). 5개 중 0개 모델이 VC Level 3(5개 평가 영역 중 3개 이상에서 기준 모델 초과)에 도달했고 오직 TranscriptFormer만 RNA 발현으로부터 단백질 수준을 예측하는 과제(RNA-to-protein translation; *r* = 0.232 대 세포 유형별 평균 기준 모델 0.152, scLinear 0.129, UCE 0.132, scGPT 0.064, Geneformer 0.001; GSE194122 Census 중첩 가능성 단서 포함)로 Level 2에 올랐습니다. Norman(가산 평가 가능 71쌍)에서는 가산 기준 모델(0.890)이 Geneformer(0.627), 평균(0.579), scGPT(0.545), Arc State(0.402, zero-row 누출 버그 수정 전 0.949에서 하락), TranscriptFormer(−0.165)를 앞섰습니다. 종 간에 공통으로 정의된 세포 유형 레이블에서는 PCA+kNN(0.497)이 UCE(0.379), Geneformer(0.171), scGPT(0.123)를 이겼고 TranscriptFormer는 간 단독에서만 근소하게 앞섰습니다(0.495 대 0.446). Gene regulatory network에서는 co-expression(AUPRC = 0.004, EPR = 15.50)이 Geneformer(0.001, 0.0)와 여러 통과 조건을 동시에 충족해야 하는 복합 통과 규칙(conjunctive pass rule)을 적용한 scGPT(0.003, *q* < 0.001, EPR = 20.05)를 앞섰습니다. 시간적 순서 추론(temporal ordering)에서는 PCA(Kendall τ_b = 0.190)가 UCE(0.136), TranscriptFormer(0.046), Geneformer(−0.017), scGPT(−0.057, Weinreb에서는 −0.103)를 앞섰고 epistemic uncertainty에 따른 예측 산포가 실제 예측 오차를 반영하는지 평가한 spread-error calibration에서는 유의한 관계가 관찰되지 않았습니다(*P* > 0.17).

![시험 다섯 가지에서 모델 다섯 개의 막대와 기준 모델을 나타낸 점선](../assets/figures/ch22_fig10_five_tests_five_models.png)

**그림 22-10. 다섯 시험 가운데 하나에서 모델 하나만 넘은 단순한 기준 모델.** 열 하나가 시험 하나이며 점선은 그 아래에 적은 단순한 기준 모델입니다. 막대는 모델의 점수를 기준 모델의 점수로 나눈 값입니다. 0의 왼쪽으로 뻗은 막대는 음수이며 짧은 가로줄은 제시된 점수가 없다는 뜻입니다. TranscriptFormer는 RNA에서 단백질을 예측하는 시험을 통과했습니다(남색). 조절 네트워크의 막대는 AUPRC입니다. 자료: [Weidener et al. 2026](https://doi.org/10.64898/2026.06.18.733146), preprint.

### 교차 데이터셋 붕괴와 어댑터를 통한 성능 회복

여러 공여자의 검체를 플레이트에 같은 방식으로 배치하면 웰의 위치에 따라 처리 조건도 함께 달라질 수 있습니다(**그림22-11a**). 동료 심사 전에 공개된 2026년 연구에서는 대조 조건이 같은 웰 사이에서도 유전자 발현에 차이가 있었습니다([Ghajari et al. 2026](https://doi.org/10.64898/2026.11.04.764088)). 학습과 평가에 서로 다른 공여자의 검체를 써도 같은 배치를 반복한 영향은 배제할 수 없습니다. **MVCBench**는 약물 처리 후 발현이 변한 유전자(differentially expressed genes, DEGs)에 대해 예측값과 관측값의 상관계수(correlation)를 측정했습니다. Tahoe_mini의 플레이트(plate) 14개에서 STATE의 평균 피어슨 상관계수는 0.664였습니다. 연구진은 학습에 쓰지 않은 플레이트에서도 모델을 시험했습니다. P1에서 학습하고 다른 플레이트에서 평가하자 발현값을 그대로 입력한 모델의 평균 상관계수는 0.107이었고 STATE는 0.015였습니다. P1 대신 P13에서 학습시키자 다른 플레이트에서 측정한 성능이 전반적으로 나아졌습니다. 이때도 파운데이션 모델이 원래 발현값을 쓴 기준 모델(Raw_Gene)보다 일관되게 우수하지는 않았습니다. LINCS2020에서 학습하고 Tahoe_mini에서 시험하면 가장 높은 평균 상관계수가 0.014였습니다(scGPT, **그림22-11b**). 두 실험의 측정값은 서로 얼마나 비슷할까요? 공통된 화합물 118개와 유전자 965개에서 실측한 약물 반응 사이의 상관계수는 0.044였습니다(`Alter_PCC`). 다른 데이터셋에서 점수가 낮게 나온 데에는 모델의 오차와 실험 간 차이가 모두 영향을 줄 수 있습니다([Li et al. 2026d](https://doi.org/10.1038/s41467-026-80303-3)).

![공여자 세 명에게 똑같이 배치한 플레이트 세 개와 상관계수 막대 네 개](../assets/figures/ch22_fig11_the_plate_is_part_of_the_answer.png)

**그림 22-11. 처리 조건을 알려 줄 수 있는 플레이트의 위치.** (a) 공여자마다 플레이트의 배치가 같으므로 웰의 위치만으로 어떤 처리를 받았는지 알 수 있습니다. 플레이트는 예시입니다. (b) 예측한 변화와 측정한 변화의 상관계수입니다. 학습하지 않은 플레이트에서 시험하면 STATE는 0.664에서 0.015로 떨어집니다. 이때는 발현값을 그대로 쓴 모델이 더 낫습니다. 마지막 막대는 한 연구로 학습해 다른 연구에서 시험한 값입니다. 자료: [Li et al. 2026d](https://doi.org/10.1038/s41467-026-80303-3).

**SCMBench**는 23개 방법(통계 기법 12종, 딥러닝 및 파운데이션 모델 11종)을 동일 세포나 대응 표본에서 측정한 paired, 직접 대응 관계가 없는 unpaired, 그리고 triple-omics 통합의 13개 지표로 평가했습니다([Wang et al. 2026b](https://doi.org/10.1038/s41467-026-72570-x)). 기본 성능에서는 도메인 특화 모델이 가장 견고해 GLUE가 paired 통합 종합 0.599와 triple-omics 1위를, Seurat4(0.7952)와 scJoint(0.7671)가 PBMC-10k 선두를 지킨 반면 제로샷 파운데이션 모델은 처음부터 학습한 모델보다 뚜렷한 우위가 없었고 scATAC-seq를 더하면 궤적 보존력(trajectory conservation)이 떨어졌습니다. 그러나 가중치가 고정된 임베딩 뒤에 경량 **scVI 어댑터**(scVI adapter)를 붙인 `scGPT-scVI`와 `UCE-scVI`가 이 간극을 해소했습니다. `UCE-scVI`는 가중치가 고정된 UCE 대비 생쥐 멀티오믹스 통합 정확도를 65% 초과 향상해 scVI 수준 연산 비용으로 GLUE와 대등해졌습니다(**그림22-12**, **표22-1**).

![커다란 회색 신경망 뒤에 놓인 작은 청록색 신경망과 정확도 막대 두 개](../assets/figures/ch22_fig12_a_small_part_that_learns.png)

**그림 22-12. 가중치를 고정한 모델을 개선하는 작은 어댑터.** (a) 세포는 사전학습한 모델 UCE를 지나며 UCE의 가중치는 바뀌지 않습니다(회색). 뒤에 붙인 작은 어댑터만 새 자료로 학습합니다(청록색). (b) 생쥐의 여러 측정 자료를 통합한 정확도를 UCE만 쓴 경우와 비교한 값입니다. 향상 폭은 65% 초과로 보고되었습니다. 자료: [Wang et al. 2026b](https://doi.org/10.1038/s41467-026-72570-x).

**표 22-1. 단일세포 AI 모델의 perturbation 평가 전개와 재검토 및 다차원 벤치마크 핵심 결과.**

| 벤치마크 / 평가 | 범위 및 지표 프로토콜 | 가장 강한 기준 모델 / 비교군 | 핵심 실증 결과 | 실무 모델링 교훈 |
|---|---|---|---|---|
| [Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-025-02772-6) | Norman 이중 및 단일 perturbation; L2, R²_Δ, 5% FDR | 가산 합; PCA-ridge | 가산 L2 = 2.7949가 7개 FM/DL(3.49–12.45) 모두 초과; 5,035개 상호작용에서 7개 중 0개 무변화 초과 | 이중 perturbation은 가산 합, 단일 perturbation은 ridge와 외부 사전지식 대조 필수 |
| [Csendes et al. 2025](https://doi.org/10.1186/s12864-025-11600-2) | Adamson, Norman, K562, RPE1; Pearson Δ | 학습 평균; Random Forest + GO/scELMO | 학습 평균이 scGPT와 scFoundation에 4/4 우세; RF+GO 4/4 1위 | 표적 유전자 제외 및 perturbation 이질성 측정 필수 |
| Systema ([Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8)) | 10개 Perturb-seq; 대조군 대 centroid | Perturbation 평균 기준 모델 | 대조군 Δ 평균 10/10 승; centroid 재기준화로 코사인 0.41에서 −0.06, 체계적 *r* 0.21 하락 | 공통 스트레스 제거를 위해 perturbed centroid로 재기준화 |
| 보정 지표([Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)) 및 SBB([Vollenweider & Bühlmann 2026](https://doi.org/10.64898/2026.04.20.719650), preprint) | 14개 및 7개 스크리닝; DRF, WMSE, BDS, Meta-PDS | 반복 실험 기반 성능 상한, 선형 회귀, target scaling | Replogle K562 교란의 약 95%에서 세포를 반씩 나눈 비교의 MSE가 평균 기준 모델보다 큼; wMSE가 BDS를 84%–100% 회복하나 5개 중 0개 DL 선형 회귀 초과 | DEG 가중 보정 지표와 데이터로부터 학습한 강한 선형 기준 모델 병행 |
| 임베딩 스윕([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint) | 600개 초과 조합(Norman, Essential, SciPlex3, Tahoe) | STRING WaveGC / GenotypeVAE / GenePT 위 kNN | 상위 10개 전부 사전지식 기반; kNN이 K562 간극 77% 축소; 융합이 K562/Jurkat 한계 도달 | 깊은 디코더 확장 전에 멀티모달 생물학적 사전지식 투자 |
| scEval([Liu et al. 2026c](https://doi.org/10.1002/advs.202514490)) 및 PerturBench([Wu et al. 2025b](https://doi.org/10.52202/085713-3225)) | 8개 scFM 과제 및 6개 HPO perturbation 세트 | Harmony, ResPAN, scWGCNA, 잠재 가산 | 규모와 정확도 간 유의한 상관 미관찰(*P* > 0.05); scWGCNA 913 대 8 이하 Reactome; LA가 CPA/GEARS 초과 | 규모 효과를 실증 검증하고 동일 HPO 아래 적대적 손실 ablation 점검 |
| [Wei et al. 2025a](https://doi.org/10.1038/s41592-025-02980-0) 및 PERTURBQA([Wu et al. 2025c](https://doi.org/10.48550/arxiv.2502.21290), preprint) | 12개 맥락 + 17개 perturbation; 이진 DE | GenePert, scouter, baseReg, STRING, SUMMER | 맥락 전이 모델 상위 100개 DEG 약 10% 복원(*r* = −0.78); GEARS/scGPT 이진 DE 무작위 수준 | 상관과 함께 DEG 재현율 보고 및 이진 DE 검색 결합 |
| VCBench([Weidener et al. 2026](https://doi.org/10.64898/2026.06.18.733146), preprint) | 5개 scFM × 5개 역량 | 가산, PCA+kNN, co-expression, 평균, PCA-DPT | 5개 중 0개 Level 3 도달; TranscriptFormer만 Level 2(단백질 *r* = 0.232; 중첩 가능성) | 다중 역량을 공동 평가하고 평가 코드 누출 점검 |
| MVCBench([Li et al. 2026d](https://doi.org/10.1038/s41467-026-80303-3)) 및 SCMBench([Wang et al. 2026b](https://doi.org/10.1038/s41467-026-72570-x)) | 약물 RNA + Cell Painting; 23개 멀티오믹스 도구 | Raw_Gene, GLUE(0.599), Seurat4(0.7952), `UCE-scVI` | P1에서 학습 후 다른 플레이트에서 평가(Raw_Gene 0.107, STATE 0.015). LINCS2020에서 학습 후 Tahoe_mini에서 평가(최고 0.014); `UCE-scVI` 생쥐 통합 65% 초과 향상 | 플레이트 및 연구 분리 분할 강제 및 가중치가 고정된 FM에 경량 scVI 어댑터 결합 |

---

## 오염, 배치 장벽 및 기전적 해석 가능성

같은 환자의 세포를 학습용과 평가용으로 무작위로 나누면 모델이 그 환자만의 특징을 알아보고 진단명을 맞힐 수 있습니다. 새 환자에 대한 예측을 평가하려면 한 환자의 세포는 모두 학습용이나 평가용 한쪽에만 넣습니다(**그림22-13**). Cang 연구진이 동료 심사 전에 공개한 2026년 논문에서는 평가할 세포와 같은 집단의 세포가 학습 데이터에 있는지와 유전자 발현만으로 그 집단을 알아낼 수 있는지를 구분했습니다([Cang & Sun 2026](https://doi.org/10.64898/2026.09.09.750484)). 학습과 평가에 각각 세포 몇 개를 썼는지 밝힐 때 환자 수도 함께 적습니다.

![환자 네 명의 세포를 무작위로 나눈 경우와 환자별로 나눈 경우의 학습용과 평가용 자료](../assets/figures/ch22_fig13_split_by_patient.png)

**그림 22-13. 새 환자에 대한 예측을 평가하려면 한쪽에만 두어야 하는 각 환자의 세포.** 색은 환자를 나타냅니다. (a) 무작위로 나누면 같은 환자의 세포가 양쪽에 들어가 모델이 환자를 알아볼 수 있습니다. (b) 환자별로 나누면 한 환자의 세포가 모두 평가용으로 남습니다. 환자와 세포는 예시입니다.

### 사전학습 데이터 오염과 지속적인 배치 효과

주요 단일세포 파운데이션 모델들은 CZ CELLxGENE Discover와 Gene Expression Omnibus처럼 겹치는 공개 저장소를 수집하므로 벤치마크 코호트가 사전학습 세트에 포함되는 일이 잦습니다(**그림22-14a**). 4개 데이터셋을 Genecorpus-30M, scGPT, UCE에 대조해 점검한 결과 심각한 **사전학습 데이터 오염**(pretraining contamination)이 드러났습니다. PBMC 3k 세포의 80.4%와 췌도 세포의 77.0%가 오염 신호를 보인 반면(*P* < 0.05) 학습에 포함되지 않은 AIDA v2와 Tahoe-100M은 0.0%였습니다([Ali 2026](https://doi.org/10.48550/arxiv.2607.20572), preprint; **그림22-14b**). 이웃 크기 *k*를 맞추지 않은 데이터셋 평균 silhouette width(ASW)는 군집 분리도를 +10%에서 +14%까지 부풀렸고 *k*를 일치시키자 ±0.03 이내로 줄었지만 오염된 세트에서는 공여자를 일치시킨 조건에서의 임베딩 밀집도(donor-matched tightness) 격차가 여전히 유의하게 높았으며(Geneformer +0.72%, *P* = 0.030; scGPT +0.36%, *P* = 0.014; UCE-4L +6.40%, *P* < 0.002) 청정 AIDA v2에서는 약 0%에 머물렀습니다. 따라서 기존 PBMC나 췌장 점수를 일반화 근거로 제시하기 전에 코퍼스 출처 문서화가 필수입니다.

![겹쳐진 두 세포 집합과 세포 100개를 나타낸 판 네 개](../assets/figures/ch22_fig14_tests_that_were_read_before.png)

**그림 22-14. 사전학습 자료에 이미 들어 있었을지도 모르는 평가용 세포.** (a) 겹친 부분의 세포(산호색)는 사전학습 자료와 평가 자료에 모두 들어 있습니다. 두 원은 예시입니다. (b) 평가 자료 네 개에서 오염 신호가 나온 세포의 비율입니다. 네모 하나가 세포의 1%입니다. 자료: [Ali 2026](https://doi.org/10.48550/arxiv.2607.20572), preprint.

기술적 배치 구조는 두 번째 지속 장벽입니다. 다중 분석법과 RNA 출처 통합 과제에서 scCello를 제외한 모든 평가 파운데이션 모델이 scIB 점수에서 Harmony와 scVI에 뒤처졌고 PCA, Harmony, scVI보다 높은 선형 probe(linear probe)를 이용한 임베딩 내 배치 정보 예측 가능성을 보였습니다([Wang et al. 2025e](https://doi.org/10.64898/2025.12.19.695371), preprint). 다국어 텍스트 트랜스포머와 달리 단일세포 임베딩에서 배치 중심 벡터를 빼는 기법은 세포 유형을 부분적으로만 정렬했을 뿐(**그림22-15**) 여전히 Harmony와 scVI에 미치지 못했고 조직이나 질환에 따른 실제 생물학적 변이까지 제거(과보정)할 위험을 낳았으며 배치 내성은 매개변수나 코퍼스 크기에 비례해 개선되지 않았습니다.

![배치 두 개에서 온 세 유형의 세포를 배치 중심을 빼기 전과 뺀 뒤로 나눈 그림](../assets/figures/ch22_fig15_taking_the_batch_away.png)

**그림 22-15. 두 배치의 중심을 맞추어도 일부만 정렬되는 세포 유형.** (a) 같은 유형의 세포(색)가 두 배치(모양)에서 왔기 때문에 떨어져 있습니다. (b) 배치마다 중심을 빼면 두 배치가 겹치지만 같은 유형의 세포는 여전히 따로 모입니다. 세포는 예시입니다.

### CRISPR perturbation 아래 어텐션 가중치 대 희소 오토인코더

많은 단일세포 논문은 전사인자와 표적 유전자 사이의 높은 셀프 어텐션을 인과 조절의 증거로 해석합니다. 그러나 559,720개 유전자 쌍(99% 초과 statistical power)을 통제 검증한 결과 이 가정은 반증되었습니다([Kendiukhov 2026a](https://doi.org/10.1186/s12864-026-12965-8)). 유전자 수준 요약 통계인 분산(AUROC = 0.881), 평균과 dropout 비율(0.81–0.88), 결합 요약 특성(0.895)만으로 쌍별 어텐션(Geneformer 13층 AUROC = 0.704, Pearson 상관 0.703과 동일 수준, *P* = 0.73)을 압도했습니다. 발현량의 영향을 제거하는 residualization을 적용하자 어텐션 신호의 약 76%가 사라졌고 TRRUST 순위 상위 5개에서 50개 헤드를 제거한 효과도 무작위 헤드 제거(head ablation)와 차이가 없었습니다.

**희소 오토인코더**(sparse autoencoder, SAE)를 이용한 딕셔너리 학습(dictionary learning)은 훨씬 정돈된 내부 구조를 드러내는 동시에 상관과 인과의 경계를 선명하게 그립니다. Geneformer v2의 18개 전체 층과 scGPT의 12개 층에 overcomplete SAE(입력 차원보다 많은 잠재 feature를 갖는 SAE)를 학습하자 각각 활성화가 관측되는 **희소 오토인코더 feature**(alive sparse autoencoder feature, dead feature가 아닌 feature) 82,525개(1,152차원 속 70배 초과 중첩, superposition)와 alive feature 24,527개가 도출되었으며 99.8%가 비-SVD 정렬이면서도 활성화 분산의 77%–85%(Geneformer)와 90.2%(scGPT)를 설명해 SVD의 상위 50개 성분(31%–38%)을 크게 넘었습니다([Kendiukhov 2026b](https://doi.org/10.48550/arxiv.2603.02952), preprint). Geneformer v2 feature의 52.4%(scGPT 31.0%)는 생물학적 온톨로지와 정합하며 97.4%–99.8%의 층 간 feature 연결 구조(cross-layer highways)로 이어진 141개 및 76개 공동 활성화 모듈(co-activation module) 전반에 걸쳐 나타납니다. Geneformer 11층 내부 activation patching(내부 활성값을 교체해 출력 영향을 평가하는 방법)은 중앙값 2.36배 특이성(60%가 2배 초과, 최대 114.5배; scGPT 7층은 0.98배, 50개 중 0개가 2배 초과)을 보였지만 실제 TRRUST 전사인자 48종의 CRISPR knockdown에서는 48개 중 44개(92%)가 표적 비특이적인 공통 반응 변화만 일으켰고 표적 특이적 feature를 작동시킨 경우는 48개 중 3개(6.2%, 다조직 기준 10.4%)에 불과했습니다.

<iframe src="../assets/animations/sae-vs-causal-logic.html" title="애니메이션: 발현 residualization으로 어텐션 신호가 사라지고 48개 TRRUST 전사인자 CRISPR knockdown 검증에서 단 3개만 표적 특이적 SAE feature를 켜는 과정" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![발현량의 영향을 제거한(residualized) 어텐션 추가 이득 ΔAUROC = −0.0004, Geneformer v2 희소 오토인코더 feature의 52.4% 온톨로지 대응, 48개 TRRUST 전사인자 CRISPR knockdown 중 3개(6.2%)만 표적 특이적 feature를 작동시키는 3단계 점검을 함께 정리한 그림](../assets/animations/sae-vs-causal-logic.png)

</iframe>

해석 가능성 점검은 단일세포 트랜스포머 내부에서 조직화된 co-expression 구조와 인과 조절 논리를 명확히 가려냅니다. 559,720개 유전자 쌍을 검증한 결과 유전자 발현 분산 단독(AUROC = 0.881)에 쌍별 어텐션 가중치를 더해도 ΔAUROC는 −0.0004에 그쳤고 TRRUST 순위 상위 50개 어텐션 헤드를 제거해도 변화가 0.000에서 −0.003에 머물러 원시 어텐션이 발현 수준의 대리 신호임을 확인시켰습니다([Kendiukhov 2026a](https://doi.org/10.1186/s12864-026-12965-8)). 희소 오토인코더는 Geneformer v2의 82,525개 alive feature 중 52.4%가 생물학적 온톨로지와 맞물리는 훨씬 풍부한 내부 조직화를 드러냈지만 실제 48개 TRRUST 전사인자 CRISPR knockdown에서는 92%가 일반 스트레스 반응을 유발한 반면 표적 특이적 feature가 작동한 경우는 48개 중 3개(6.2%)에 불과했습니다([Kendiukhov 2026b](https://doi.org/10.48550/arxiv.2603.02952), preprint).

---

## 분야 전반 준비도 점검, 홀드아웃 규율 및 불확실성 보정 기반 예측 보류

개별 벤치마크가 특정 실패 양상을 진단한다면 임상 중개 계획에는 출판된 분야 전체에 대한 점검이 필요합니다. 368개 모델 목록과 분포 외(OOD) 생물안전성 시험을 결합해 보면 아키텍처 확산이 검증 규율을 크게 앞질러 버려 임상 적용이나 자동화 실험실 운용에 앞서 보정된 불확실성과 claim-matched hold-out 분할이 결정적 전제 조건임을 알 수 있습니다.

### 368개 모델 지형과 보정된 불확실성 보고 0건의 공백

Choi 연구진은 388건의 기록에서 2018년부터 2026년 8월 25일까지 공개된 모델 368개를 골라 분석했습니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 처음 공개된 해를 기준으로 집계한 모델 수는 2018년 5개에서 2025년 115개로 늘었습니다(**그림22-16a**). 2026년에는 집계일까지 55개가 새로 나왔습니다. 연구진은 368개를 표현 학습과 생성 151개, 동역학과 수송 110개, 사전학습과 전이 107개로 분류했습니다.

세포에 변화를 주었을 때 반응을 예측하는 모델은 몇 개였을까요? 2022년에는 26개 중 5개(19.2%), 2026년에는 집계일까지 55개 중 24개(43.6%)였습니다. 전체 기간에는 368개 중 102개가 해당했습니다(**그림22-16a**). 보충표 1A에서 연구진은 이 가운데 70개를 예측 또는 시뮬레이션, 30개를 학습에서 제외한 자료로 평가한 예측, 2개를 실험으로 검증한 예측으로 분류했습니다(**그림22-16b**). 실험으로 검증한 모델 2개는 RegVelo([Wang et al. 2026c](https://doi.org/10.1016/j.cell.2026.04.022))와 Cell2Sentence([Levine et al. 2024](https://doi.org/10.1101/2023.09.11.557287), preprint; [Rizvi et al. 2025](https://doi.org/10.1101/2025.04.14.648850), preprint)였습니다. 연구진이 살펴본 368개 가운데 346개는 불확실성을 보고하지 않았고 22개는 불확실성을 보고했지만 보정하지 않았습니다. 주요 가상세포 모델 15종을 별도로 평가한 연구에서도 독립 실험 검증은 15개 중 1종(SequenTx), 기전 근거는 15종 전부 제한적(9종) 또는 미평가(6종), 불확실성 미보고는 15개 중 12종으로 같은 공백이 확인되었습니다([Ma et al. 2026](https://doi.org/10.1093/bib/bbag562)).

![2018년부터 2026년까지 해마다 새로 나온 모델의 막대와 모델 102개의 근거를 나타낸 기둥](../assets/figures/ch22_fig16_models_of_each_year.png)

**그림 22-16. 실험으로 검증한 수보다 빠르게 늘어난 모델 수.** (a) 처음 공개된 해별 모델 수입니다. 산호색 부분은 교란에 대한 반응을 예측하는 모델입니다. 2026년은 8월 25일까지 집계했습니다. (b) 산호색 부분에 해당하는 모델 102개가 예측을 뒷받침한 근거입니다. 자료: [Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820).

### Claim-matched hold-out, OOD 생물안전성 및 5단계 근거 체계

CellGemma를 평가한 사전 공개 논문은 오류의 종류에 따라 평가 방법이 달라지는 이유를 보여 줍니다([Pham et al. 2026](https://doi.org/10.64898/2026.12.06.771668)). 연구진이 분석한 세포 225,517개에는 CRISPR 간섭(CRISPRi)을 적용한 KOLF2.1J 세포가 들어 있습니다. CRISPRi는 표적 유전자를 제거하지 않고 전사를 억제합니다. 대장암 자료에서는 발현 차이가 큰 상위 50개 유전자 가운데 모델이 변화 방향을 거꾸로 예측한 비율이 평균 61.35%였습니다. 연구진이 예측값을 보정하자 이 비율은 12.50%로 줄었습니다(**그림22-17a**). 모델이 낯선 입력을 가려낼 수 있는지는 별개의 질문입니다. 한 연구에서 SCimilarity는 체외(*in vitro*) 발현 자료의 43.8%가 기준분포를 벗어난다고 판정했습니다(**그림22-17b**; [Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y)).

![보정 전과 후에 위아래를 가리키는 화살표 50개, 그리고 아는 영역 안팎의 세포](../assets/figures/ch22_fig17_up_or_down.png)

**그림 22-17. 따로 시험해야 하는 변화의 방향과 낯선 입력.** (a) 화살표 하나가 크게 변한 유전자 50개 가운데 하나이며 측정한 방향을 가리킵니다. 산호색은 모델이 방향을 틀린 유전자입니다. 비율은 대장암 자료의 평균입니다. (b) SCimilarity는 한 연구의 체외 세포 가운데 43.8%가 기준 범위를 벗어난다고 판정했습니다(산호색). 화살표와 세포의 위치는 예시입니다. 자료: [Pham et al. 2026](https://doi.org/10.64898/2026.12.06.771668), preprint, [Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y).

평가를 위해 학습 데이터에서 무엇을 빼놓았는지(**그림22-18**)와 간에 대한 독립적인 근거를 얻었는지는 별개의 문제입니다(**표22-2**). Choi 연구진의 보충표 1A에 따르면 모델 368개 중 간 관련 근거가 없는 모델은 348개, 간 자료를 포함한 모델은 8개, 간에 한정해 성능을 평가한 모델은 11개였습니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 간에서 독립 검증을 거친 모델은 BuDDI 1개였습니다. 연구진은 BuDDI가 예측한 성별에 따른 유전자 발현 차이를 생쥐 간 자료와 대조했습니다([Davidson et al. 2025](https://doi.org/10.1371/journal.pcbi.1012742)). 간에서 기능을 전향적으로 검증한 모델은 0개였습니다(**그림22-19**).

![학습에서 뺀 칸이 서로 다른 세포 유형과 교란의 격자 네 개](../assets/figures/ch22_fig18_which_box_is_left_out.png)

**그림 22-18. 학습에서 뺀 자료에 따라 달라지는 시험의 의미.** 행은 세포 유형이며 열은 교란입니다. 모델은 산호색 칸을 예측해야 합니다. 왼쪽부터 그 쌍 하나만 뺀 경우, 그 교란을 받은 세포를 모두 뺀 경우, 그 유형의 세포를 모두 뺀 경우, 둘 다 뺀 경우입니다. 격자는 예시입니다.

![회색 점 348개와 8개, 11개, 1개, 0개로 이어지는 줄](../assets/figures/ch22_fig19_evidence_from_the_liver.png)

**그림 22-19. 새로운 간 실험으로 시험한 적이 없는 모델들.** 점 하나가 368개 모델 가운데 하나이며 각 모델은 도달한 가장 높은 단계에 놓였습니다. 독립된 자료로 확인한 모델은 BuDDI 하나이며 생쥐의 간과 비교했습니다. 자료: [Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820).

**표 22-2. 간에 대한 근거와 일반화 평가 예시.** 앞 세 열과 뒤 두 열은 따로 읽습니다. 간 관련 근거 단계는 연구진이 간에서 무엇을 확인했는지 나타냅니다. 평가에 쓸 자료는 무엇을 예측하려는지에 따라 고릅니다.

| 간 관련 근거 단계 | 종설의 모델 수 | 자료와 실험 예시 | 평가용 자료 예시 | 평가할 내용 |
|---|---|---|---|---|
| Tier 0 / 간에 대한 근거 없음 | 348 / 368 (94.6%) | 다른 조직 자료 | 학습에 포함된 공여자의 세포 중 무작위로 뽑은 세포 | 같은 공여자 내에서 발현 양상을 복원하는 정도 |
| Tier 1 / 간 자료 포함 | 8 / 368 (2.2%) | 정상 간([MacParland et al. 2018](https://doi.org/10.1038/s41467-018-06318-7)) | 새 공여자나 플레이트 | Macro-F1과 희귀 상태의 재현율 |
| Tier 2 / 간에 한정한 평가 | 11 / 368 (3.0%) | 간경변([Ramachandran et al. 2019](https://doi.org/10.1038/s41586-019-1631-3)); PSC/PBC([Andrews et al. 2024](https://doi.org/10.1016/j.jhep.2023.12.023)); 간 표본 61개 MASLD([Li et al. 2025c](https://doi.org/10.1038/s41588-025-02407-8)) | 학습에 없던 질환 원인, 측정법 또는 생물종 | 측정 플랫폼 간 일치도 |
| Tier 3 / 간에서 독립 검증 | 1 / 368 (0.3%: BuDDI) | 생쥐 snRNA-seq; DILImap([Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3)); Perturb-Multimodal([Saunders et al. 2025](https://doi.org/10.1016/j.cell.2025.05.022)) | 학습에 없던 약물이나 용량 | 발현 변화의 방향과 크기 |
| Tier 4 / 전향적 기능 검증 | 0 / 368 (0.0%) | Liver-Chip([Jang et al. 2019](https://doi.org/10.1126/scitranslmed.aax5516)); 오가노이드([Shinozawa et al. 2021](https://doi.org/10.1053/j.gastro.2020.10.002)); PCLS([Vatakuti et al. 2017](https://doi.org/10.1007/s00204-016-1778-8)) | 새 조직이나 환자에서의 새 치료 | 세포 생존율이나 장기 기능 |

<iframe src="../assets/animations/holdout-ood-calibration.html" title="모의 분류기의 정확도가 떨어져도 예측 신뢰도는 높게 유지될 수 있습니다" loading="lazy" style="display:block;width:100%;height:567px;margin:1.5em 0 1em;border:0">

![모의 평가 자료 세 개에서 신뢰도는 95% 안팎이지만 정확도는 떨어집니다. 예측 보류 예시와 모델 368개의 불확실성 보고 현황을 따로 보여 줍니다.](../assets/animations/holdout-ood-calibration.png)

</iframe>

세 번의 모의 시험에서 모델이 표시한 신뢰도는 차례로 94%, 93%, 95%였습니다. 실제로 맞힌 비율은 93%, 52%, 21%였습니다. 신뢰도가 잘 보정된 모델이라면 신뢰도 95%를 부여한 예측 100건 중 약 95건이 맞을 것으로 기대합니다. 변화가 없도록 입력을 구성하면 모델은 얼마나 큰 변화를 예측할까요? 동료 심사 전에 공개된 2026년 CellGemma 연구에서는 이런 시험(null test)에서 예측한 변화 벡터의 길이인 L2 노름이 사후 보정으로 81.5% 줄었습니다([Pham et al. 2026](https://doi.org/10.64898/2026.12.06.771668)). 이 결과만으로 실제 perturbation에 대한 반응이나 환자별 반응을 예측하는 정확도가 그만큼 높아졌다고 볼 수는 없습니다. 새로운 상황에서 모델의 확신이 낮을 때 판단을 보류하는 기준도 따로 검증해야 합니다.

---

## 임상 중개 사례 연구와 실제 적용의 한계

평가 사다리는 구체적인 장기 체계와 임상 코호트에 연결될 때 비로소 실무적 무게를 얻습니다. 다중 맥락 간 질환 검증 사다리와 소표본 종양학 perturbation 모델을 대조하면 실험 우선순위 지정에서의 즉각적 이득과 전향적 임상 의사결정 지원 및 인구 집단 형평성 사이의 미해결 장벽을 명확히 가를 수 있습니다.

### 다중 맥락 간 질환 검증 사다리

인간 간 생물학은 5단계 근거 사다리의 모든 칸을 실물로 구현합니다(**표22-2**; [Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 정상 간 아틀라스(공여자 5명, 8,444개 세포; [MacParland et al. 2018](https://doi.org/10.1038/s41467-018-06318-7))는 간세포의 공간적 구역화(zonation)와 대식세포의 공여자 비중복 전이를 시험합니다. 간경변 아틀라스(정상 5명, 간경변 5명 및 생쥐 검증; [Ramachandran et al. 2019](https://doi.org/10.1038/s41586-019-1631-3))는 scar-associated macrophage 같은 희귀 세포 상태의 재현율(rare-state recall)을 점검합니다. 병인과 플랫폼을 가로질러서는 PSC/PBC 멀티모달 아틀라스(대조군 24명, PSC 10명, PBC 3명, scRNA-seq과 snRNA-seq과 Visium과 GeoMx DSP 및 유세포분석; [Andrews et al. 2024](https://doi.org/10.1016/j.jhep.2023.12.023))와 간 표본 61개로 구축한 MASLD 공간 멀티오믹스 아틀라스(scRNA-seq, Visium, 공간 대사체, 공간 단백질체, 조직학 통합; [Li et al. 2025c](https://doi.org/10.1038/s41588-025-02407-8))가 분석법과 모달리티 간 성능 저하를 드러냅니다.

Tier 3과 Tier 4에 도달하려면 개입 실험 및 기능 평가 assay가 필요합니다. **DILImap**은 일차 인간 간세포(primary human hepatocyte)에서 300종 화합물을 4개 용량으로 처리해 RNA-seq과 ATP 및 LDH 기반 세포 생존성(viability)을 측정했고 ToxPredictor는 민감도 88%와 특이도 100%를 달성했습니다([Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3)). **Perturb-Multimodal**은 생쥐 간에서 수행한 *in vivo* pooled CRISPR knockout에 scRNA-seq, RCA-MERFISH, 단백질 영상, 세포 형태(morphology)를 결합했습니다([Saunders et al. 2025](https://doi.org/10.1016/j.cell.2025.05.022)). 그러나 368개 모델 가운데 외부 생쥐 snRNA-seq 검증으로 Tier 3에 오른 모델은 BuDDI([Davidson et al. 2025](https://doi.org/10.1371/journal.pcbi.1012742)) 하나뿐이며 다세포 **Liver-Chip**([Jang et al. 2019](https://doi.org/10.1126/scitranslmed.aax5516)), 238종 약물 4농도 줄기세포 유래 간 오가노이드([Shinozawa et al. 2021](https://doi.org/10.1053/j.gastro.2020.10.002)), 인간 정밀 절단 간 절편(human precision-cut liver slice, **PCLS**; [Vatakuti et al. 2017](https://doi.org/10.1007/s00204-016-1778-8))에서 Tier 4 전향적 검증을 마친 모델은 0개입니다.

### 소표본 환자 적응과 genetic ancestry 형평성

임상 종양학은 소표본 전이(few-shot transfer)의 이득과 한계를 함께 시험합니다. **UniCure**는 LoRA로 적응시킨 UCE 백본에 LINCS2020과 SciPlex3/4로 학습한 멀티모달 화합물 및 용량 예측기를 결합해 학습에서 제외한 평가 데이터에서 Pearson 상관계수 0.9 초과, Spearman 0.8 초과를 기록하며 PRnet과 TransiGen을 앞섰습니다(*P* < 0.0001; [Chen et al. 2026b](https://doi.org/10.1016/j.ccell.2026.07.010)). 환자 유래 종양 클러스터(patient-derived tumor cluster, PTC) 5%(10개 표본 이상)만 적응시켜도 상관이 사전학습 없음의 *r* = 0.3–0.5(*P* < 0.01)에서 삼중음성 유방암(triple-negative breast cancer, TNBC) 약 0.84(80% 표본 시 약 0.90), 방광암 약 0.92, 폐선암 약 0.98로 상승했고 396개 실제 환자 perturbation 표본에서 *r* ≈ 0.7에 도달했습니다(**그림22-20**). 후향적 분석에서 UniCure는 폐선암의 osimertinib을 우선순위화했고(*P* = 5.8 × 10⁻⁶) 폐선암(*P* = 0.0038)과 유방암(*P* = 0.0088)의 전체 생존(overall survival, OS)에 따라 환자군을 유의하게 층화했지만 대장암, 신장암, 간암에서는 유의성에 도달하지 못했습니다.

![세포주 접시들과 표시한 종양 조각 몇 개에서 UniCure로 가는 화살표, 그리고 상관계수 점 네 개](../assets/figures/ch22_fig20_a_few_samples_from_the_patient.png)

**그림 22-20. 세포주로 먼저 학습한 모델을 종양 표본 몇 개로 적응시키는 방법.** (a) UniCure는 약물을 처리한 세포주로 학습한 다음 환자에게서 얻어 키운 종양 조각의 5%(산호색)로 다시 학습합니다. (b) 예측한 반응과 측정한 반응의 상관계수입니다. 회색 띠는 사전학습하지 않은 모델입니다. 남색 점은 한 암종의 표본 5%를 쓴 값입니다. 유방암은 삼중음성입니다. 빈 점은 환자에게서 얻은 표본 396개의 결과입니다. 자료: [Chen et al. 2026b](https://doi.org/10.1016/j.ccell.2026.07.010).

이 간 질환과 종양학 사례는 단기 실험 우선순위 지정과 장기 임상 의사결정 지원 사이의 경계를 분명히 긋습니다([Choi et al. 2026a](https://doi.org/10.3350/cmh.2026.0820)). 현재 단일세포 모델은 강한 기준 모델, 과제별 하이퍼파라미터 조율([Zhang et al. 2026b](https://doi.org/10.1038/s41596-026-01364-8)), 불확실성 보정에 기반한 예측 보류 관문을 갖출 때 후보 표적의 우선순위 설정(target ranking)과 후속 실험 선별(assay triage)에서 실질적 가치를 냅니다. 자율적 임상 적용에는 전향적 시험과 함께 genetic ancestry(유전적 계통) 형평성 확보가 필수입니다. 주요 유전체 및 단일세포 참조 코퍼스의 약 90%가 유럽계 genetic ancestry에 편중되어 있으므로(**그림22-21**) 편의표집 코호트(convenience cohort)에서만 검증된 모델은 다양한 genetic ancestry 집단을 포함한 외부 검증과 연합 거버넌스(federated governance) 없이는 소외 집단에서 보이지 않는 성능 하락을 일으킬 위험이 큽니다.

![사람 100명 가운데 90명은 회색, 10명은 보라색](../assets/figures/ch22_fig21_who_is_in_the_data.png)

**그림 22-21. 유럽계 조상을 둔 사람이 대부분인 자료.** 사람 100명으로 나타냈으며 주요 유전체와 단일세포 자료에서는 약 90명이 유럽계입니다. 이런 자료에서만 시험한 모델은 다른 집단에서 성능이 떨어져도 드러나지 않을 수 있습니다.

데이터 기반 단일세포 모델의 엄밀한 벤치마킹, 기전적 해석, 불확실성 보정은 특정 시점의 관측 데이터에 기반한 통계적 스냅샷만으로 규명할 수 있는 범위를 명확히 규정합니다. 아무리 잘 보정된 전사체 모델이라도 미지의 저분자 화학 공간을 직접 인코딩하거나 다단계 개입에 걸쳐 잠재 세포 상태를 전개하거나 생화학적 질량 보존을 강제하거나 인과 불확실성을 가장 잘 줄일 다음 wet lab perturbation을 스스로 고르지는 못합니다. 마지막 세 장은 이러한 한계를 차례로 돌파합니다. 23장은 저분자 표현과 약물 임베딩을 가상세포에 결합해 독성을 예측하는 방법을 다루고 24장은 발달과 개입 궤적 전반에서 내부 세포 상태를 전개하는 세포 월드 모델을 정식화하며 25장은 기전적 다중 하위 모델 물리, 플럭스 균형 분석(flux balance analysis, FBA), 공간 조직 시뮬레이션, 폐쇄형 lab-in-the-loop 주기를 종합해 전세포 모델링으로 나아갑니다.
