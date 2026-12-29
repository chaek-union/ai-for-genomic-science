# 25장. 전세포 모델링을 향하여

2012년에 발표된 *Mycoplasma genitalium*의 전세포(whole-cell) 모델은 세포의 생명 과정을 각각 나타내는 하위 모델 28개를 결합했습니다([Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044)). 두 과정이 같은 영양소를 쓰고 그 양이 한정되어 있다고 해 봅시다. 한 과정에서 얼마나 소비하느냐에 따라 다른 과정에 남는 양이 달라집니다. 모델을 만드는 데는 유전체 염기서열과 함께 900편이 넘는 논문에서 얻은 측정값과 지식도 필요했습니다(**그림25-1**). 유전체 염기서열만으로 세포 배양 실험을 대신할 수는 없었습니다. 사람 세포 아틀라스에는 여러 조직과 세포 유형의 측정값이 들어 있습니다([Regev et al. 2017](https://doi.org/10.7554/elife.27041), [Rood et al. 2025](https://doi.org/10.1038/s41586-024-08338-4), [Tabula Sapiens Consortium 2026](https://doi.org/10.1016/j.cell.2026.08.010)). AI 가상세포는 이런 자료로 세포를 표현하는 방법을 학습할 수 있습니다([Noutahi et al. 2025](https://doi.org/10.48550/arxiv.2505.14613), 사전 공개 논문). 환경이 달라졌을 때 그 세포에 무슨 일이 일어나는지는 어떻게 검증할 수 있을까요([Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015))?

![유전자 525개를 그린 원형 염색체와 작은 논문 900편](../assets/figures/ch25_fig01_nine_hundred_papers.png)

**그림 25-1. 작은 세포 하나의 모델에 필요했던 900편 넘는 논문.** (a) *Mycoplasma genitalium*의 유전체에는 유전자가 525개 있으며 여기서는 두 가닥에 나누어 그렸습니다. 유전자의 위치는 예시입니다. (b) 저자들이 측정값을 얻은 논문입니다. 한 장이 논문 한 편이며 900편을 그렸습니다. 자료: [Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044).

---

## 생물학적 과제

살아 있는 세포는 유전변이(genetic variant), 약물 노출(drug exposure), 영양소 변화가 chromatin accessibility, 전사, 단백질 존재량, 대사 플럭스, 신호 전달(signal transduction) 전반으로 동시에 전파되는 결합 생화학 네트워크로 작동합니다. 인간 세포의 기본 부품 목록만 보아도 단일 분석법 하나로 세포 상태를 완전히 포착할 수 없는 이유가 분명합니다. 인간 genome은 GRCh38에 1,637개가 주석 달려 있고 그중 890개가 τ > 0.85의 강한 세포 유형 특이성을 보이는 1,639개 추정 전사인자의 조절을 받는 약 20,000개 단백질 코딩 유전자를 부호화합니다([Tabula Sapiens Consortium 2026](https://doi.org/10.1016/j.cell.2026.08.010)). 여기에 광범위한 alternative splicing, 번역 후 단백질 변형(post-translational protein modification), 조밀한 단백질 상호작용 네트워크, 수천 개 효소 대사 반응, 세포 외 리간드-수용체(ligand-receptor) 연쇄 반응이 더해집니다. 시간과 실험적 perturbation 전반에 걸쳐 모든 분자 종(molecular species)을 단일세포 해상도로 측정하는 것은 물리적으로 불가능합니다. 파괴적 시퀀싱 분석(destructive sequencing assay)은 세포를 파괴하면서 단 한 시점의 스냅샷만 포착하고 생세포 형광 현미경법(live-cell fluorescence microscopy)은 태그를 붙인 소수의 리포터만 동시에 추적합니다. 조절 층 간의 피드백은 해석을 더욱 복잡하게 만듭니다. 코딩 부위 mutation 하나가 효소 반응속도론(enzyme kinetics)을 바꾸고 세포 내 대사물질 pool을 변화시키며 전사 수준의 스트레스 반응을 유발해 수 분에서 수 시간에 걸쳐 하위 조절 네트워크를 재구성할 수 있기 때문입니다. 기전 기반 전세포 모델(mechanistic whole-cell model)과 통계적 전세포 모델은 물리적 보존 법칙, 통계적 공변동(statistical co-variation), 실험적 개입에 따른 perturbation 반응을 실행 가능한 계산 시스템에 담아내어 이러한 제한된 실험 스냅샷 사이를 연결합니다. 실험실 분석과 함께 활용하면 이 모델들은 다음에 측정할 때 가장 정보가 큰 perturbation의 우선순위를 정하고 현재 생물학적 주석이 실험 측정값과 어긋나는 지점을 짚어 냅니다.

---

## 기전 기반 전세포 시뮬레이션: *Mycoplasma genitalium*

### Genome 규모와 28개 하위 모델 아키텍처

DNA 복제, 전사, 번역, 대사, 세포 분열을 시간에 따라 갱신되는 하나의 결합 상태로 통합한 다중 알고리즘 시뮬레이션인 최초의 **전세포 모델**(whole-cell model)은 독립적으로 생활하는 세포 가운데 알려진 가장 작은 genome 중 하나를 지닌 인간 비뇨생식기 세균 *Mycoplasma genitalium*에서 시작되었습니다([Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044)). 이 세균은 핵이나 진핵 소기관이 없는, 막으로 둘러싸인 하나의 구획으로 이루어져 있으며 580-kb 원형 염색체에 525개의 주석이 부여된 유전자를 지닙니다. 그럼에도 DNA 복제, 전사, RNA 가공, 번역, 단백질 성숙, 대사 생합성, 세포 분열 같은 핵심 세포 기능을 모두 수행합니다. 이처럼 간결한 규모에서도 시뮬레이터를 구축하려면 900편 이상의 원저 문헌에서 데이터를 종합하고 실험적으로 관측된 1,900개 이상의 생화학 반응속도, 농도, 화학량론(stoichiometry) 제약을 매개변수화해야 했습니다. 단일 수학적 형식 체계로는 빠른 대사 전환과 희귀한 단일 분자 결합 사건을 모두 정확히 포착할 수 없으므로 모델은 세포 생리를 28개 특화 하위 모델로 나누어 대사물질 농도, 중합효소 수, 염색체 점유율(chromosome occupancy) 같은 16개 공유 세포 상태 변수를 통해 1초 간격으로 동기 갱신하도록 결합했습니다. 시뮬레이터는 각 생물학적 기전에 알맞은 solver(수치 계산을 수행하는 알고리즘)를 짝짓는 확률적(stochastic) 및 결정론적(deterministic) 하이브리드 설계를 채택했습니다. 분자 수가 많은 대사 과정의 플럭스와 연속 성장률은 결정론적 상미분 방정식(ordinary differential equation, ODE)과 플럭스 균형 분석(flux balance analysis, FBA)으로 구동했고 포아송 과정(Poisson process)으로 표현되는 RNA 및 단백질 분해와 복제 개시점(replication origin)에서의 협동적(cooperative) DnaA 결합 같은 분자 수가 적은 조건에서 일어나는 사건은 확률적으로 구동했습니다(**그림25-2**). 매 1초 단계마다 모든 하위 모델은 공유 세포 상태를 읽고 각자의 생화학 과정을 독립적으로 진행한 뒤 복제 완료와 세포 분열에 필요한 질량 기준을 확인하기 전에 분자 변화를 공통 pool에 다시 기록합니다. 따라서 아미노산 수송체 유전자 하나를 결실시키면 번역 하위 모델의 방정식을 전혀 건드리지 않았는데도 공유 아미노산 pool이 비는 순간 후속 번역이 자동으로 중단됩니다.

![거의 같은 매끈한 대사물질 곡선 세 개와 서로 다른 계단 모양 mRNA 곡선 세 개](../assets/figures/ch25_fig02_many_molecules_or_only_a_few.png)

**그림 25-2. 분자 수가 적을 때 똑같은 세포도 달라지게 하는 우연.** 색 하나가 같은 속도로 모의한 세포 세 개 가운데 하나입니다. (a) 분자가 수천 개이면 매끈한 곡선 하나로 세 세포를 모두 나타낼 수 있습니다. (b) 분자가 세 개쯤이면 세포마다 다른 길을 가므로 모델은 이런 사건을 무작위로 뽑습니다. 개수는 예시입니다.

<iframe src="../assets/animations/whole-cell-step.html" title="애니메이션: 28개 하위 모델이 시뮬레이션의 매 1초마다 하나의 공유 세포 상태를 읽고 쓰는 과정" loading="lazy" style="display:block;width:100%;height:597px;margin:1.5em 0 1em;border:0">

![28개 하위 모델로 둘러싸인 모의 세포에서 아미노산 유입 수송체 유전자가 결실되어 아미노산 pool이 비고 번역이 멈춘 모습](../assets/animations/whole-cell-step.png)

</iframe>

매 1초 단계마다 28개 하위 모델이 모두 같은 세포 상태를 읽고 각자의 과정을 계산한 뒤 변경 사항을 함께 다시 기록합니다. 두 번째 실행에서는 아미노산 유입 수송체(amino acid importer) 유전자가 결실됩니다. 번역 하위 모델은 바뀌지 않았지만 공유 아미노산 pool이 비자마자 번역이 멈춥니다. 네 개의 큰 원은 각 하위 모델이 계산하는 대상을 나타내며 수치는 모의 값입니다.

### 정량적 검증, 창발적 기전 및 모델의 공백

Karr 연구진은 모델을 맞추는 과정에서 모의 발현값과 실측값을 비교했습니다(`R² = 0.68`). 연구진은 유전자가 생존에 꼭 필요한지도 예측했습니다. 유전자 525개에 대해 3,011회 시뮬레이션한 결과 유전자 필수성 예측의 정확도는 79%였습니다([Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044)). 후속 연구에서는 생존한 변이주 86종의 증식 속도를 측정해 전세포 모델의 예측값과 비교했습니다. 이 논문은 모델의 일치율이 84%이고 모든 균주가 야생형(wild type)과 같은 속도로 자란다고 가정했을 때의 일치율이 94%라고 보고합니다([Sanghvi et al. 2013](https://doi.org/10.1038/nmeth.2724), **그림25-3**). 이 비율을 논문의 방법 절에 나온 두 기준으로 계산해 봅시다. 양측 이분산 *t* 검정(two-sided unequal-variance t-test)에서 유의한 차이(*P* ≤ 0.01)를 보인 균주는 18종입니다. 차이가 유의하지 않은 비율은 `68/86 = 79.1%`입니다. 18종 중 증식 속도의 차이가 20% 이상인 균주는 14종입니다. 이 두 기준을 모두 충족한 14종을 제외하면 `72/86 = 83.7%`입니다. 반올림하면 논문이 보고한 84%가 됩니다. 84%를 통계 검정만으로 설명할 수 없는 이유입니다. 야생형과 비슷하게 자라는 균주가 많아 전체 점수만으로는 모델이 변이주 간 차이를 구별하는지 알기 어렵습니다. 에너지 균형(energy balance)은 모델을 시험하는 두 번째 방법입니다. 모델에서 계산한 에너지 사용량과 세포가 자랄 때 실제로 생산한 에너지 사이에는 약 44%의 차이가 있었습니다([Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044)). 원 논문 그림 5D에 표시된 네 과정의 비율을 더하면 반올림한 값으로 `29.0 + 15.1 + 7.1 + 4.4 = 55.6`%로 약 56%입니다. 원 논문의 그림 설명에는 모델이 44.3%를 설명한다고 적혀 있습니다. 도표와 본문에 따르면 44.3%는 모델이 설명하지 못한 몫입니다(**그림25-4**). 이후 최소 유전체 세균 *JCVI-syn3A*를 대상으로 만든 모델은 분열 과정에서 세포의 입체적 형태가 어떻게 변하는지도 추적했습니다([Thornburg et al. 2026](https://doi.org/10.1016/j.cell.2026.02.009)).

![18개에 색을 칠한 변이주 86종의 판과 84, 94를 가리키는 막대 두 개](../assets/figures/ch25_fig03_growth_of_86_strains.png)

**그림 25-3. 모델보다 점수가 높았던 단순한 추측.** (a) 원 하나가 변이주 하나입니다. 증식 속도의 실측값과 예측값은 86종 가운데 18종에서 뚜렷하게 달랐으며(*P* ≤ 0.01) 그중 14종에서는 20% 이상 달랐습니다. (b) 예측이 잘 맞은 변이주의 비율입니다. 둘째 막대는 모든 변이주가 야생형처럼 자란다고 가정한 결과입니다. 자료: [Sanghvi et al. 2013](https://doi.org/10.1038/nmeth.2724).

![채운 부분 네 개와 비어 있는 44.3%로 나눈 막대](../assets/figures/ch25_fig04_energy_without_a_use.png)

**그림 25-4. 모델이 설명하지 못한 에너지 44.3%.** 채운 부분 네 개는 모델에 들어 있는 에너지의 용도이며 더하면 55.6%입니다. 세포가 자라면서 생산한 에너지는 이 용도에 필요한 양보다 많았습니다. 자료: [Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044).

---

## 세포 아틀라스와 오믹스 층 통합

### 인간 세포 아틀라스 규모, 다양성 및 genetic ancestry 편향

인간의 다세포성은 단일 세균 설계도를 훨씬 뛰어넘어 모델링 문제를 배가시킵니다. 거의 모든 체세포가 동일한 30억 bp(3 Gb) genome을 지니지만 수백 가지 특화된 세포 정체성(cellular identity)으로 분화하며 단일 명명 세포 유형 안에서도 세포들은 활성화 및 분화 상태(naive T cell, effector T cell, exhausted T cell, memory T cell), 발달 전이, 조직 내 위치에 따른 상태의 구배, 다양한 약물 민감도에 걸쳐 펼쳐집니다. 인체의 약 37.2조 개 세포(유핵 세포 약 2 × 10¹³개 포함; [Regev et al. 2017](https://doi.org/10.7554/elife.27041))를 지도화하기 위해 출범한 18개 생물학 네트워크 기반 국제 컨소시엄인 [**인간 세포 아틀라스**](https://data.humancellatlas.org/)(Human Cell Atlas, HCA)는 인간 폐 세포 아틀라스 v.1, BRAIN Initiative 뇌 및 피질 아틀라스, 망막 v.1 같은 초안 참조 아틀라스를 구축하고 있습니다([Rood et al. 2025](https://doi.org/10.1038/s41586-024-08338-4)). 공개 단일세포 저장소는 초기 수백만 세포 이정표를 빠르게 넘어섰습니다. [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/)는 1,550개 이상 데이터셋과 449개 조직에 걸쳐 총 1억 6,930만 개 세포(고유 세포 9,360만 개)를 호스팅하며([CZI Cell Science Program 2025](https://doi.org/10.1093/nar/gkae1142)) AI 에이전트가 큐레이션한 scBaseCount 아카이브는 27종 생물과 75개 조직에서 5억 200만 개 이상의 10x 단일세포 프로파일을 집계합니다(**그림25-5a**; [Youngblut et al. 2026](https://doi.org/10.1016/j.cell.2026.08.025)). 이러한 아틀라스는 세포 유형 전사체, chromatin accessibility 프로파일(scATAC-seq), 리간드-수용체 신호 목록, 발달 궤적(developmental trajectory), 환자군과 대조군 간 질환 관련 변화를 규정해 맥락 특이적 세포 모델의 기반이 됩니다. 그러나 공개 아틀라스로 학습된 모든 가상세포 모델은 여전히 두 가지 심각한 표본추출 불균형(sampling imbalance)의 제약을 받습니다. 첫째, 집단 대표성이 극도로 치우쳐 유전체 참조 데이터(genomic reference data)의 거의 90%가 유럽계 genetic ancestry(유전적 계통) 공여자에서 유래합니다([Rood et al. 2025](https://doi.org/10.1038/s41586-024-08338-4)). 둘째, 모달리티별 데이터 확보 범위(modality coverage)가 한쪽으로 기울어 최근 멀티모달 종설 시점에 CELLxGENE에는 인간 scRNA-seq 세포가 약 9,300만 개인 반면 인간 scATAC-seq 세포는 약 200,000개에 불과해 염색질, 단백질체, 대사체 층은 mRNA 대비 데이터가 크게 부족합니다(**그림25-5b**; [Cui et al. 2025](https://doi.org/10.1038/s41586-025-08710-y)).

![몸의 세포 수와 데이터베이스의 세포 수 세 개를 로그 축에 그린 선 네 개, 그리고 큰 사각형 옆의 아주 작은 사각형](../assets/figures/ch25_fig05_counts_of_cells.png)

**그림 25-5. 몸의 세포보다 훨씬 적으며 대부분이 RNA인 데이터베이스의 세포.** (a) 사람 몸의 세포 수와 두 데이터베이스의 세포 수입니다. 가로축은 로그 축입니다. 데이터베이스는 여러 기증자의 세포를 모은 것이며 scBaseCount에는 27종의 생물이 들어 있습니다. CELLxGENE의 'unique'는 같은 세포를 한 번만 센 수입니다. (b) 한 종설이 나온 시점에 CELLxGENE에 있던 사람 세포 가운데 RNA 자료가 있는 세포와 열린 염색질 자료가 있는 세포입니다. 넓이는 세포 수에 비례합니다. 자료: [Regev et al. 2017](https://doi.org/10.7554/elife.27041), [CZI Cell Science Program 2025](https://doi.org/10.1093/nar/gkae1142), [Youngblut et al. 2026](https://doi.org/10.1016/j.cell.2026.08.025), [Cui et al. 2025](https://doi.org/10.1038/s41586-025-08710-y).

### 멀티오믹스 시간 척도, 계층적 결합 및 제약 기반 플럭스

분자 측정값을 하나의 세포 상태로 연결하려면 오믹스(omics) 모달리티(modality) 전반의 이질적인 규모와 갱신 속도를 조율해야 합니다(**표25-1**). 대사 플럭스(flux)는 수 초 안에 준정상 상태에 접근하는 반면 전사 및 합성과 분해에 따른 단백질 교체(protein turnover)는 수 분에서 수 시간에 걸쳐 전개되고 염색질 재구성(chromatin remodeling)은 수 시간에서 수 일이 걸리므로 전세포 모델은 시간 척도별로 과정을 분리합니다. 계층적 결합(hierarchical coupling)은 후성유전적 접근성을 시간 단위 시계로, mRNA 전사와 단백질 번역을 분 단위 시계로, 효소 매개 대사물질 농도를 1초 시계로 갱신해 접근 가능한 염색질에서 전사산물, 효소, 대사물질 플럭스로 이어지는 인과 흐름을 강제합니다. 2분 간격 안에서 대사물질 pool은 각 효소 존재량 갱신 후 수 초 만에 안정화된 뒤 다음 단백질 수준 변화가 올 때까지 준정상 상태(quasi-steady state) 부근에 머뭅니다. 수천 개 반응에 대한 반응속도 상수(kinetic rate constant)를 구할 수 없을 때 제약 기반 모델링은 명시적 속도 법칙(rate law)을 통째로 우회합니다. 화학량론적 질량 보존 조건 아래 바이오매스 생산이나 ATP 합성 같은 세포 목표를 최대화하는 제약 기반 선형 계획법(linear programming)인 **플럭스 균형 분석**(flux balance analysis, FBA)은 네트워크 화학량론을 화학량론 행렬(stoichiometric matrix) `S`에 부호화하고 정상 상태(steady state) 질량 균형(`S · v = 0`)과 발현량이나 열역학에 의해 제한되는 플럭스 범위(`v_min ≤ v ≤ v_max`)를 함께 부과해 효소 반응속도 관련 매개변수를 적합하지 않고도 밀리초 안에 플럭스 분포 `v`를 풀어냅니다. Compass 같은 단일세포 확장은 개별 scRNA-seq 프로파일을 genome 규모 대사 반응별 페널티에 투영해 Th17 세포 같은 면역 아집단의 세포 상태 특이적 대사 플럭스 변화를 추론하며([Wagner et al. 2021](https://doi.org/10.1016/j.cell.2021.05.045)) AlphaGEM은 단백질 구조 비교와 기능이 규명되지 않은 효소의 딥러닝 기반 탐색을 결합해 genome 규모 대사 네트워크의 빠진 반응을 채웁니다([Han et al. 2026](https://doi.org/10.1038/s41467-026-75549-w)).

**표 25-1. 전세포 모델링에 통합되는 분자 모달리티, 인간 세포 규모 및 주요 동역학적 시간 척도.**

| 오믹스 층 | 측정 대상 | 인간 세포에서의 대표적 규모 | 주요 동역학적 시간 척도 |
|---|---|---|---|
| 유전체학 | DNA 서열 | ~30억 bp | 체세포 전반에서 대체로 일정(수 일에서 수 년에 걸친 mutation에 따른 변화) |
| 후성유전체학(epigenomics) | Chromatin accessibility 및 표지 | 수십만 개의 *cis*-조절 영역(cis-regulatory region) | 수 시간에서 수 일 |
| 전사체학(transcriptomics) | mRNA 카운트 | ~20,000개 단백질 코딩 유전자 | 수 분에서 수 시간 |
| 단백질체학(proteomics) | 단백질 존재량 및 변형 | 수만 종의 proteoform | 수 분에서 수 일(느린 단백질 교체, protein turnover) |
| 대사체학(metabolomics) | 저분자 물질의 농도 및 플럭스 | 수천 종의 대사물질 및 효소 반응 | 밀리초에서 수 초 |

<iframe src="../assets/animations/cell-timescales.html" title="애니메이션: 네 가지 세포 층이 각각 시간, 분, 분, 초 단위로 갱신되는 과정" loading="lazy" style="display:block;width:100%;height:540px;margin:1.5em 0 1em;border:0">

![시뮬레이션 3시간 동안 염색질이 열리고 닫히면 mRNA가 뒤따르고 효소가 지연 반응하며 대사물질이 효소를 추적하는 네 가지 층](../assets/animations/cell-timescales.png)

</iframe>

각 눈금은 한 층의 갱신 1회를 표시합니다. 2분 확대 구간에서 대사물질은 효소가 갱신될 때마다 수 초 안에 안정된 뒤 다음 갱신을 기다립니다. 3시간 동안 mRNA는 염색질을 따라가고 효소는 그보다 더 천천히 뒤따릅니다. 이 곡선들은 위에 제시한 갱신 간격으로 시뮬레이션한 결과입니다.

### 전사체-단백질체 연결 모델과 mRNA-단백질 일치도

단일세포 RNA-seq 데이터가 단일세포 단백질체학 및 대사체학 데이터보다 압도적으로 많기 때문에 많은 가상세포 파이프라인은 mRNA 존재량을 단백질 농도의 대리 지표(proxy)로 삼거나 누락된 층을 추론하는 신경망 기반 모달리티 연결 모델(neural bridge)을 학습합니다. 이러한 근사를 해석하려면 여러 유전자에 걸친 mRNA-단백질 상관관계와 동일 유전자 내 및 단일세포 일치도(concordance)를 구분해야 합니다([Buccitelli & Selbach 2020](https://doi.org/10.1038/s41576-020-0258-4)). 포유류 조직의 bulk 측정 데이터에서 수천 개 서로 다른 유전자에 걸쳐 mRNA 존재량과 단백질 존재량은 통상 *r* ≈ 0.63 부근(흔히 약 0.6으로 반올림)의 Pearson 상관관계(Pearson correlation)를 보이며 이는 *R*² ≈ 0.40(분산의 약 40% 설명)에 해당합니다. 이 통계량은 후속 요약 문헌에서 *R*²와 *r*을 혼동해 종종 *r* ≈ 0.4로 잘못 인용되며 표적 질량분석법(targeted mass spectrometry) 코호트에서는 *r* = 0.39에서 0.79 범위를 나타냅니다([Buccitelli & Selbach 2020](https://doi.org/10.1038/s41576-020-0258-4)). 일치도는 개별 세포 내부나 동일 유전자에 대해 여러 perturbation 조건에 걸쳐 비교할 때는 급격히 낮아집니다. 직접 단일세포 멀티오믹스(multi-omics) 프로파일링에서 측정한 mRNA와 단백질 간 Spearman 상관계수(Spearman correlation)의 중앙값은 출생 전 인간 excitatory neuron에서 ρ ≈ 0.36 부근이고 생쥐 피질 신경세포와 astrocyte에서는 Pearson *r* ≈ 0.27–0.29에 그칩니다(**그림25-6**). 유전자 특이적 번역 개시 효율(translation initiation efficiency), 빠른 mRNA 분해와 긴 단백질 반감기 사이의 반응속도 차이에 따른 시간 지연, 다단백질 복합체(multi-protein complex)에서 복합체에 조립되지 않은 잉여 소단위체(orphan subunit)를 분해함으로써 단백질 간 화학량론적 비율을 유지하는 완충 작용(stoichiometric buffering) 등 세 가지 전사 후 기전이 이 괴리를 일으킵니다. 머신러닝 기반 모달리티 간 변환(cross-modal translation) 모델은 mRNA 카운트를 서열 특성(codon optimality, 비번역 영역인 UTR의 motif), 세포 유형 임베딩(embedding), CITE-seq와 같이 동일 세포에서 대응 측정한 멀티오믹스 데이터(paired multi-omic measurements)와 결합할 때 단백질 존재량을 더 신뢰성 있게 예측합니다. 멀티모달 파운데이션 모델(multimodal foundation model)은 이 연결 과제를 세 가지 연결 연산으로 일반화합니다. 즉 한 분석 결과를 더 넓은 세포 상태 안에서 맥락화하고 모달리티 간 정렬된 표현을 비교하며 모달리티 간 대응 관계가 확보된 학습 데이터(paired training data)가 허용할 때 미측정 분자 층을 보완합니다([Cui et al. 2025](https://doi.org/10.1038/s41586-025-08710-y)).

![길쭉한 유전자 구름, 더 둥근 세포 구름, 점 세 개를 찍은 상관 축](../assets/figures/ch25_fig06_rna_and_its_protein.png)

**그림 25-6. 여러 세포의 한 유전자보다 조직의 여러 유전자를 더 잘 설명하는 RNA.** (a) 여러 유전자를 비교하면 RNA가 많을수록 단백질도 많습니다(r = 0.63). (b) 여러 세포를 비교하면 한 유전자의 RNA로는 단백질의 양을 거의 알 수 없습니다(r = 0.28). 두 패널의 점은 이 상관을 갖도록 만든 예시입니다. (c) 보고된 값입니다. 선은 조직에서 나온 범위인 0.39에서 0.79까지입니다. 사람 신경세포의 값은 순위 상관입니다. 조직 자료: [Buccitelli & Selbach 2020](https://doi.org/10.1038/s41576-020-0258-4).

---

## 다중 척도 공간 조직화와 에이전트 기반 조직 모델

내부가 균일하게 혼합된 것으로 가정하는 단일세포 모델은 물리적 기하학을 생략하지만 살아 있는 기관 안의 세포 표현형은 국소 영양소, 산소, 측분비 신호 구배(paracrine gradient)에 직접 좌우됩니다. 간 소엽(hepatic lobule)에서 산소가 풍부한 문맥(portal vein)을 둘러싼 간세포는 포도당 신생합성(gluconeogenesis) 및 산화 대사에 관여하는 효소를 발현하는 반면 중심정맥(central vein) 주변 간세포는 해독 및 지질 합성 관련 프로그램(lipogenic program)을 발현해 동일한 genome으로부터 안정적인 방사형 대사 구역화(metabolic zonation)를 만들어 냅니다. 고형 종양도 유사한 공간 층화(spatial stratification)를 보입니다. 혈관에 인접한 외곽 세포는 산소를 공급받아 빠르게 분열하고 중간층 세포는 세포 휴지 상태(quiescence)에 들어가며 중심부 세포는 극심한 저산소증(hypoxia)을 겪고 괴사(necrosis)합니다. **에이전트 기반 모델링**(agent-based modeling)은 각 세포를 내부 분자 상태, 명시적 공간 좌표, 분비 및 흡수 규칙, 바이오매스나 ATP가 생리적 임계값(threshold)을 넘을 때 발동하는 상태 전이를 지닌 자율 계산 에이전트로 취급해 해부학적 경계를 미리 입력하지 않고도 창발적 조직 구역을 생성합니다. 오직 국소 산소 확산과 소비만으로 구동되는 종양 스페로이드(tumor spheroid) 시뮬레이션에서는 조직 구역을 따로 규정하지 않았는데도 증식 외곽층, 비증식 휴지 영역, 괴사 중심부가 자발적으로 형성됩니다. 시뮬레이션된 스페로이드 직경과 구역 두께는 다양한 산소 농도에서 배양한 종양 스페로이드의 실험 측정값과 일치합니다. 분자 수준의 촉매 반응(펨토초에서 마이크로초)에서 세포 내 전사 및 번역 과정(초에서 분), 세포 전체의 분열(분에서 시간), 조직 패턴 형성(tissue patterning; 시간에서 일), 개체 수준의 변화 과정(일에서 년)까지를 단일 solver로 모두 잇는 것은 불가능합니다(**그림25-7**). 따라서 다중 척도 워크플로는 세 가지 결합 전략에 의존합니다(**그림25-8**). 즉 조직의 산소나 사이토카인 장이 세포 내 대사 모델의 경계 제약 범위(boundary bounds)를 설정하는 매개변수 전달(parameter passing), 느린 전사 갱신 사이에 빠른 대사 플럭스를 준정상 상태로 안정화하는 시간 분리(temporal separation), 병목 경로에만 상세 반응속도 방정식을 남기고 배경 과정은 통계적으로 근사하는 하이브리드 coarse-graining(hybrid coarsening)입니다.

![펨토초에서 여러 해까지 오른쪽으로 옮겨 가는 막대 다섯 개](../assets/figures/ch25_fig07_five_ranges_of_time.png)

**그림 25-7. 펨토초에서 여러 해에 걸친 몸의 과정.** 막대는 본문에 나온 대략의 범위입니다. 한 가지 계산 방법으로 다섯 범위를 모두 다룰 수는 없습니다.

![왼쪽에서 오른쪽으로 산소가 줄어드는 조직, 느린 선 아래의 빠른 선, 네트워크 안의 큰 원으로 이은 경로](../assets/figures/ch25_fig08_three_ways_to_join_scales.png)

**그림 25-8. 느리거나 큰 과정을 빠르거나 작은 과정과 잇는 세 가지 방법.** (a) 조직이 각 세포의 한계를 정합니다. 산소가 적은 곳(옅은 색)의 세포는 한계도 낮습니다. (b) 밖의 산소가 바뀔 때마다 세포 안의 대사가 곧 안정됩니다. (c) 모델은 좁은 경로(산호색)의 모든 단계를 계산하며 나머지에는 평균을 씁니다. 모든 값은 예시입니다.

<iframe src="../assets/animations/tumor-spheroid.html" title="애니메이션: 세포 하나에서 자라난 종양 스페로이드가 세 구역을 형성하는 과정" loading="lazy" style="display:block;width:100%;height:546px;margin:1.5em 0 1em;border:0">

![증식 외곽층, 비증식 휴지 영역, 괴사 중심부를 지닌 모의 종양 스페로이드의 단면과 그 가로 방향 산소 농도 분포](../assets/animations/tumor-spheroid.png)

</iframe>

원 하나가 세포 하나이며 각 세포는 오직 자기 위치의 산소 농도만 확인합니다. 산소는 바깥에서 들어와 안으로 이동하며 소모되므로 외곽은 계속 분열하고 다음 층은 비증식 휴지 상태에 머물며 중심부는 사멸합니다. 세 구역을 명시하는 규칙은 어디에도 없습니다. 세포와 산소 곡선은 모의 결과입니다.

> **[선택 심화: 수학]: 플럭스 균형 분석**
>
> 플럭스 균형 분석(FBA)은 상세한 반응속도 상수 없이도 대사 네트워크 전반의 정상 상태 반응 속도를 계산합니다.
>
> *정상 상태 보존:* 모든 내부 대사물질에 대해 총 생성 플럭스는 총 소비 플럭스와 같습니다.
>
> `∑(production fluxes) − ∑(consumption fluxes) = 0`
>
> *선형 계획법 정식화:* `S`를 차원 `m × n`(*m*개 대사물질 × *n*개 반응)의 화학량론 행렬이라 하고 `v`를 `n × 1` 반응 플럭스 벡터라 합시다. FBA는 플럭스 `v`를 구할 때 질량 보존 `S · v = 0`과 반응 플럭스의 허용 범위 `v_min ≤ v ≤ v_max`를 제약으로 두고 선형 생물학적 목적 함수 `b = cᵀ · v`(바이오매스 합성이나 ATP 생산 등)를 최대화합니다.
>
> *수치 계산을 포함한 대사 네트워크 예제:* 네 가지 단순화 반응을 생각해 봅시다. (1) 포도당 → 2 피루브산(해당과정, glycolysis; 플럭스 `v_1`), (2) 피루브산 → 아세틸-CoA(피루브산 탈수소효소 연결 반응을 통한 미토콘드리아 산화적 호흡 경로 진입, 플럭스 `v_2`), (3) 피루브산 → 젖산(발효, 플럭스 `v_3`), (4) 아세틸-CoA → 바이오매스(플럭스 `v_4`). 포도당 흡수를 `v_1 = 10` mmol/h로 고정하면 20 mmol/h의 피루브산이 생성되므로 산소가 풍부한 조건에서 바이오매스(`v_4`)를 최대화하면 `v_2 = 20`, `v_3 = 0`, `v_4 = 20`을 얻어 순수 산화적 호흡(oxidative respiration; 이 네 가지 탄소 골격 반응식 바깥에서 외부 매개변수화한 전체 산화적 인산화의 생화학적 수율 기준 포도당당 약 30 ATP)을 예측합니다. 산소 공급을 제한하면 `v_2`의 상한이 낮아져 피루브산이 `v_3`를 통해 젖산으로 흘러가며(해당과정 화학량론 기준 포도당당 약 2 ATP) 이는 산소 공급이 제한될 때 혐기 발효 의존성이 증가하는 현상으로 **파스퇴르 효과**(Pasteur effect)를 반영합니다. 빠르게 분열하는 많은 종양 세포는 산소가 충분할 때도 포도당 탄소를 젖산으로 전환하는 호기성 해당과정(aerobic glycolysis), 즉 **바르부르크 효과**(Warburg effect)를 보입니다. 확장된 제약 기반 모델에서는 화학량론적 보존과 함께 미토콘드리아 호흡에 enzyme crowding(효소의 공간 점유에 따른 제약)이나 단백질체 배분 제약(proteome-allocation bounds)을 추가해 이 상태를 포착합니다.

<iframe src="../assets/interactive/ch25-fba-metabolism.html" title="파스퇴르 대사와 바르부르크 대사를 대비하는 플럭스 균형 분석 인터랙티브 시뮬레이터" loading="lazy" style="display:block;width:100%;height:663px;margin:1.5em 0 1em;border:0">

![정상 세포 모드와 암세포 모드에서 화학량론적 탄소 보존과 ATP 수율을 보여 주는 인터랙티브 플럭스 균형 분석 대사 흐름도](../assets/interactive/ch25-fba-metabolism.png)

</iframe>

다양한 산소 가용성 및 포도당 수준에서 정상 세포 호흡(파스퇴르 효과)과 암세포 호기성 해당과정(바르부르크 효과)을 비교하면 정상 상태의 피루브산 플럭스 분기 균형(`Pyruvate = TCA + Lactate`, `S · v = 0`, 모든 보조인자의 원자 질량 보존을 부호화하기보다 피루브산 pool로 유입되는 플럭스와 미토콘드리아 산화 대사 및 젖산 생성 경로로 각각 유출되는 플럭스 사이의 균형을 표현)이 드러납니다. 정상 세포에서 산소 가용성을 줄이면 저산소 발효(포도당당 약 2 ATP)가 강제되는 반면 암세포 대사에서는 산소 가용성을 100%로 설정하더라도 대부분의 피루브산이 젖산 생성 경로로 유입됩니다.

---

## AI 가상세포와 perturbation 반응 모델링

### 보편 표현, 가상 도구 및 인과 모델 분류

2024년에서 2026년 사이 전세포 모델링은 수작업으로 구축한 세균 모델의 미분 방정식에서 대규모 관측 및 개입 단일세포 데이터셋으로 학습된 AI 가상세포(AIVC)로 확장되었습니다. 1장에서 이미 소개한 AIVC 연구 커뮤니티 로드맵(1장 **그림1-8**; [Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015))에 따르면 AI 가상세포는 두 가지 구조 요소를 결합합니다. 즉 분자, 세포, 다세포 척도 전반에서 생물학적 상태를 일관되게 임베딩하는 보편 표현(Universal Representations, URs)과 그 임베딩 위에서 작동하는 가상 도구(Virtual Instruments, VIs)입니다. 디코더 가상 도구는 보편 표현을 전사산물 카운트, chromatin accessibility, 조직 형태 같은 사람이 읽을 수 있는 실험 측정 지표로 변환합니다. Manipulator 가상 도구는 유전자 knockout, 약물 노출, 환경 변화 이후의 상태 전이를 예측하기 위해 한 보편 표현을 다른 보편 표현으로 사상합니다. 이 비전을 실현하려면 [Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015)이 규정한 일곱 가지 난제, 곧 척도 간 수학적 자기일관성(self-consistency), 정확도 대 해석 가능성(interpretability) 절충, 학습 코퍼스의 genetic ancestry 및 모달리티 편향, 표준화된 전향적 평가(prospective evaluation)를 해결해야 합니다. 보완적인 인과 로드맵은 세포 모델을 서로 대체 불가능한 다섯 부류(표현 모델, 유전적 인과 모델, 통계적 인과 모델, 예측 또는 생성 모델, 기전 기반 또는 생화학 모델)로 구분하며 높은 관측 데이터 재구성 정확도가 결코 perturbation에 따른 인과적 반응의 예측 정확도를 자동으로 보장하지 않는다고 강조합니다([Rood et al. 2024](https://doi.org/10.1016/j.cell.2024.07.035)). 생물학적 개입의 조합 공간은 예측 일반화(generalization)가 왜 필수적인지 보여 줍니다. 인간 단백질 코딩 유전자 20,000개를 전수 스크리닝하려면 2유전자 쌍 약 2억 개, 3유전자 조합 1.33조 개, 4유전자 조합 6.66 × 10¹⁵개, 5유전자 조합 2.67 × 10¹⁹개가 필요합니다(**그림25-9**; [Rood et al. 2024](https://doi.org/10.1016/j.cell.2024.07.035)). 예측-설명-발견(Predict-Explain-Discover) 분류 체계([Noutahi et al. 2025](https://doi.org/10.48550/arxiv.2505.14613), preprint)에서 오늘날의 신경망 기반 perturbation 모델은 인간 세포주 전반의 고처리량 예측에 초점을 맞추는 반면 물리적 설명과 매개변수 추정값에 대한 실험적 반증이 필요한 곳에서는 기전 기반 모델이 여전히 필수적입니다.

![20,000에서 2.67 × 10¹⁹까지 로그 축에 그린 막대 다섯 개와 1억을 가리키는 점선](../assets/figures/ch25_fig09_too_many_combinations.png)

**그림 25-9. 어떤 실험실도 모두 시험할 수 없는 유전자 조합.** 유전자 20,000개의 조합을 한 번씩 시험할 때 필요한 실험의 수입니다. 산호색 원 하나가 바꾸는 유전자 하나입니다. 점선은 큰 자료인 Tahoe-100M의 세포 수이며 실험의 수가 아닙니다. 자료: [Rood et al. 2024](https://doi.org/10.1016/j.cell.2024.07.035), [Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035).

### 기전 기반 시뮬레이터에서 미분 가능 하이브리드까지의 네 가지 모델링 계열

흔히 쓰는 네 가지 모델링 전략(modeling strategy)은 기술하는 과정과 예측하는 결과가 서로 다릅니다(**그림25-10**). 첫 번째 계열은 28개 하위 모델 *M. genitalium* 모델([Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044))과 4D *JCVI-syn3A* 시뮬레이터([Thornburg et al. 2026](https://doi.org/10.1016/j.cell.2026.02.009))로 대표되는 다중 알고리즘 기전 기반 시뮬레이터로 집약적인 수작업 매개변수화가 필요한 대신 명시적 화학량론과 물리적 질량 보존을 강제합니다. 두 번째 계열은 latent disentanglement와 **신경 최적수송**(neural optimal transport)을 포함합니다. 전자는 잠재 표현에서 서로 다른 변동 요인을 분리하고 후자는 집단 평균을 넘어 개별 세포의 대응 관계가 없는 대조군과 perturbation군의 단일세포 분포를 정렬하는 머신러닝 기반 수송 사상을 학습합니다. 이 계열에서는 scGen의 잠재 공간 perturbation 벡터 연산(latent perturbation arithmetic; [Lotfollahi et al. 2019](https://doi.org/10.1038/s41592-019-0494-8))이 CPA의 조합적 요인 분해(compositional factorization; scGen 대비 단일세포 분산 예측 35.85% 향상 및 학습에서 제외한 combosciplex 조합에서 *R*² = 0.81 달성; [Lotfollahi et al. 2023](https://doi.org/10.15252/msb.202211517)), Biolord의 잠재 표현 직접 최적화(sci-Plex 3의 학습 중 관측하지 않은 약물 *r*²를 chemCPA의 0.51에서 0.76으로 향상; [Piran et al. 2024](https://doi.org/10.1038/s41587-023-02079-x)), 그리고 쌍대 구조의 입력 볼록 신경망(input-convex neural network, ICNN; 입력에 대해 볼록한 함수를 표현하는 신경망)을 쓰는 CellOT([Bunne et al. 2023](https://doi.org/10.1038/s41592-023-01969-x))와 조건부 Monge gap solver인 CMonge([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)) 같은 대응 관계가 없는 분포 수송 모델로 발전했습니다.

![증식 막대 두 개, 옮겨 가는 세포 무리, 유전자마다 오르내리는 막대, 단백질 곡선 세 개](../assets/figures/ch25_fig10_what_each_family_predicts.png)

**그림 25-10. 모델의 네 계열이 예측하는 서로 다른 결과 네 가지.** (a) 전세포 모델은 유전자가 파괴된 뒤의 증식을 예측합니다. (b) CellOT는 처리 뒤에 세포 무리가 어디로 옮겨 가는지 예측합니다. (c) GEARS는 유전자를 하나 이상 perturbation한 뒤 각 유전자의 변화를 예측합니다. (d) CellBox는 약물에 대한 단백질의 반응을 예측합니다. 모든 값은 예시입니다.

세 번째 계열은 생물학적 지식 그래프나 집단 수준 집합 트랜스포머(set transformer)를 초대규모 perturbation 아틀라스와 결합합니다. 대표적인 시스템으로 gene co-expression 그래프와 Gene Ontology(GO) 그래프 위의 이중 그래프 신경망(graph neural network, GNN)인 GEARS([Roohani et al. 2024](https://doi.org/10.1038/s41587-023-01905-6)), Arc Institute의 상태 임베딩(State Embedding, SE) 및 상태 전이(State Transition, ST) 집합 수준 트랜스포머인 State([Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052); Tahoe-100M의 47개 암 세포주와 379종 약물에 걸친 최소한의 필터링을 적용한 1억 60만 개 및 전체 필터링 기준을 적용한 9,560만 개 세포([Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035)), Parse-PBMC, Replogle-Nadig로 학습), 그리고 Morgan fingerprint(분자 내 원자 주변의 구조적 특성을 인코딩한 분자 표현) 기반 `<drug>` 토큰을 결합해 약 0.43의 모델 FLOPs 활용률(Model FLOPs Utilization, MFU)에서 3×에서 30× 높은 계산 효율을 달성한 매개변수 30억 개 규모의 Tahoe-x1 파운데이션 모델([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint)이 있습니다. 네 번째 계열은 물리적 미분 방정식이나 대사 화학량론을 머신러닝과 직접 결합해 반응속도 기반 상호작용 가중치를 perturbation 데이터에 대해 자동 미분(automatic differentiation)을 통해 end-to-end로 학습하는 **미분 가능 하이브리드 ODE 모델**(differentiable hybrid ODE model)입니다. CellBox는 흑색종 단백질체 및 표현형 perturbation 데이터로 학습한 99개 노드 비선형 상미분 방정식 네트워크를 정식화해 단일 약물에서 실험하지 않은 약물 조합으로 외삽(extrapolation)할 때 *r* = 0.93, 학습 중 관측하지 않은 분자 표적에 대한 완전 단일 약물 제외(leave-one-drug-out) 검정에서 *r* = 0.79에 도달함으로써 해석 가능한 상호작용 가중치를 복원하는 동시에 분포 외(out-of-distribution) 개입에서 블랙박스 신경망을 앞섰습니다(**그림25-11**; [Yuan et al. 2021](https://doi.org/10.1016/j.cels.2020.11.013)). Compass([Wagner et al. 2021](https://doi.org/10.1016/j.cell.2021.05.045)) 및 AlphaGEM([Han et al. 2026](https://doi.org/10.1038/s41467-026-75549-w)) 같은 대사 하이브리드와 더불어 미분 가능 ODE 하이브리드는 물리적 귀납적 편향(inductive bias)이 학습 분포의 support(지지집합, training support) 바깥에서의 외삽을 어떻게 제약하는지 잘 보여 줍니다.

![예측할 쌍을 산호색으로 칠한 약물 쌍의 삼각형 두 개, 그리고 0.93과 0.79를 가리키는 막대](../assets/figures/ch25_fig11_pairs_from_single_drugs.png)

**그림 25-11. 아는 약물의 새로운 쌍보다 예측하기 어려운 새 약물.** 사각형 하나가 약물 한 쌍이며 대각선은 단일 약물입니다. (a) CellBox는 단일 약물로 학습한 뒤 쌍을 예측합니다. (b) 약물 하나와 그 약물이 든 쌍을 모두 학습에서 뺍니다. 약물의 수는 예시입니다. (c) 흑색종 세포에서 예측한 반응과 측정한 반응의 상관입니다. 자료: [Yuan et al. 2021](https://doi.org/10.1016/j.cels.2020.11.013).

<iframe src="../assets/interactive/ch25-knockout-cascade.html" title="활성화와 억제 부호를 갖는 조절 네트워크의 유전자 knockout 연쇄 반응 인터랙티브 시뮬레이터" loading="lazy" style="display:block;width:100%;height:892px;margin:1.5em 0 1em;border:0">

![주요 hub gene과 신호 복합체 knockout 이후 직접 소실, 억제 해제에 따른 활성 회복, 간접 변화 및 피드백을 보여 주는 인터랙티브 신호 전달 및 대사 네트워크](../assets/interactive/ch25-knockout-cascade.png)

</iframe>

조절 허브인 hub gene *HIF1A*, *TP53*, *MTOR*, *MYC*와 단일 기능 조절 노드로 모델링된 이종삼량체 인산화효소 복합체(heterotrimeric kinase complex) AMPK의 knockout을 세 단계 신호 전파 단계에 걸쳐 전파해 보면 활성화와 억제 부호가 부여된 조절 간선(regulatory edge)이 시스템 결과를 어떻게 지배하는지 알 수 있습니다. 간선이 명시적인 활성화(+)와 억제(−) 부호를 지니므로 억제자를 knockout하면 그 표적의 억제 해제(disinhibition)가 일어납니다. 예를 들어 *HIF1A*를 제거하면 TCA 회로가 활성을 회복하고 AMPK 복합체 활성을 제거하면 mTOR의 억제가 해제되며 이는 활성화와 억제 부호를 갖는 피드백 회로가 직관적이지 않은 시스템 반응을 만들어 내는 이유를 보여 줍니다.

---

## 평가 함정, transition closure 및 lab-in-the-loop 발견

### 체계적 변동, ablation 함정 및 transition closure 실패

교란(perturbation) 모델을 평가할 때는 여러 처리에 공통된 변화가 무엇인지, 어떤 구성 요소가 예측을 개선하는지, 예측값을 다시 입력하면 어떤 일이 일어나는지 살펴봅니다. 첫째, Systema 벤치마크는 유전적 perturbation이 광범위하고 공유된 비특이적 세포 스트레스 반응(가장 두드러지게는 세포주기 정지)인 **체계적 perturbation 변동**(systematic perturbation variation)을 일상적으로 유발해 표준 대조군 기준 평가 지표를 지배한다는 점을 입증했습니다([Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8)). Replogle RPE1 Perturb-seq 데이터셋에서는 perturbation을 가하지 않은 대조 세포의 25%가 G1기에 머문 데 비해 perturbation을 가한 세포의 46%가 G1기에 축적되었습니다(*p* = 2.3 × 10⁻⁴³; 22장 **그림22-3**). Perturbation을 가하지 않은 대조군 기준으로 측정한 모든 perturbation 벡터(`Δ_i = y_i − y_ctrl`)가 이 거대한 공통 스트레스 반응에 따른 변화량(`y_mean − y_ctrl`)을 공유하기 때문에 perturbation 후 평균 발현 프로파일(perturbed mean)을 그대로 예측하는 단순 baseline이 평가된 10개 데이터셋 전부에서 표준 대조군 기준 Pearson Δ에서 CPA, GEARS, scGPT를 앞질렀습니다. Systema는 전체 perturbation군의 평균 발현 프로파일(perturbed centroid)을 기준으로 평가값을 중심화해 모델이 공통 반응을 제거한 뒤 각 유전자 knockout에 특이적으로 나타나는 잔차에 대해서만 점수를 얻도록 이 과대평가를 교정합니다. 둘째, PerturBench는 여섯 개 perturbation 데이터셋에서 latent disentanglement, 파운데이션 모델, 선형 아키텍처를 체계적으로 점검해 구성 요소 제거 후 성능이 오히려 향상되는 놀라운 구성 요소 제거에 따른 성능 역전(ablation reversal)을 발견했습니다([Wu et al. 2025b](https://doi.org/10.52202/085713-3225)). Srivatsan20 화학 스크리닝에서 RMSE 평균 순위(낮을수록 우수)로 측정하자 핵심 적대적 판별기(adversarial discriminator)를 제거한 CPA(`CPA*(noAdv)`, 순위 0.10)가 완전한 `CPA*`(0.16)를 앞섰고 희소성 마스크(sparsity mask)를 제거한 SAMS-VAE(`SAMS-VAE*(S)`, 0.13)가 완전한 `SAMS-VAE*`(0.17)를 앞섰습니다. 단순한 `Decoder`(0.14)와 선형 어댑터(linear adapter) `LA(scGPT)`(0.14) 역시 최상위권에 모여 `Linear`(0.27, **그림25-12**), `Biolord*`(0.35), 공변량만 사용하는(covariate-only) `Decoder(Cov)`(0.50)를 앞선 반면 평가된 모든 방법은 낮은 differentially expressed gene 재현율(recall)과 상당한 모드 붕괴(mode-collapse) 위험을 보였습니다. 셋째, 예측값을 다음 단계의 입력으로 쓰면 오차가 커질 수 있습니다. Norman 연구 자료에서 GEARS의 평균 L2 오차는 두 가지 처리를 함께 했을 때의 효과를 직접 예측하면 295.67, 두 번의 예측을 이어 붙이면 320.12였습니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), 사전 공개 논문, **그림25-13**). 이 연구는 GEARS를 특정 방식으로 쓴 경우를 평가했습니다. 다른 모델도 예측하려는 처리 순서에 맞춰 따로 평가해야 합니다.

![순위 축에 놓은 모델 아홉 개, 그리고 온전한 모델 두 개에서 부품을 뺀 더 나은 모델로 가는 화살표](../assets/figures/ch25_fig12_a_part_removed.png)

**그림 25-12. 부품을 하나 빼자 더 좋아진 두 모델.** 화살표는 온전한 모델에서 부품 하나를 뺀 모델(산호색)로 갑니다. CPA*에서는 세포 상태에 처리 정보가 남지 않게 하는 부품을 뺐으며 SAMS-VAE*에서는 희소성 마스크를 뺐습니다. 노란색은 더 단순한 모델입니다. 별표는 그 연구에서 쓴 이름의 일부이며 'Linear on scGPT'는 `LA(scGPT)`입니다. 약물 스크린 하나에서 구한 오차(RMSE)의 평균 순위입니다. 자료: [Wu et al. 2025b](https://doi.org/10.52202/085713-3225).

![측정한 상태 가까이에서 끝나는 화살표 하나와 더 먼 곳에서 끝나는 이어진 화살표 두 개, 그리고 296과 320을 가리키는 막대](../assets/figures/ch25_fig13_direct_or_in_two_steps.png)

**그림 25-13. 한 번의 예측보다 오차가 컸던 두 번 이어진 예측.** (a) GEARS는 두 유전자의 효과를 한꺼번에 예측할 수도 있으며(남색) 첫 유전자를 예측한 결과를 둘째 유전자의 입력으로 쓸 수도 있습니다(산호색). 위치는 예시입니다. (b) 유전자 쌍의 평균 오차입니다. 낮을수록 좋습니다. 자료: [Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint.

### Lab-in-the-loop 능동 실험 설계와 블라인드 벤치마크

인간 유전자 20,000개에 걸친 전수 스크리닝(약 2억 쌍 및 1.33조 3중 조합; [Rood et al. 2024](https://doi.org/10.1016/j.cell.2024.07.035))은 전 세계 wet-lab(실제 생물학적 시료를 이용해 실험을 수행하는 환경) 실험 수행 역량을 훌쩍 넘어서므로 실용적인 가상세포 활용은 예측 모델을 가상세포의 불확실성 추정치 및 멀티모달 실험 대상 선택 규칙(acquisition rule)을 표적 wet-lab Perturb-seq 스크리닝과 결합해 모델을 반증하고 갱신하는 반복 주기인 **lab-in-the-loop 능동 학습**(lab-in-the-loop active learning)과 짝짓습니다. 각 주기마다 가상세포는 보정된(calibrated) epistemic uncertainty(모델의 지식 부족에서 비롯되는 불확실성)와 함께 perturbation 후 전사체 분포를 예측하고 실험 대상 선택 규칙(acquisition rule)이 다음 실험 라운드에서 최대의 정보를 얻을 수 있도록 선정한, 학습 중 관측하지 않은 knockout 또는 화합물의 batch를 결정하며 wet-lab 실험이 실제 세포 반응을 측정한 뒤 예측 불일치로 모델을 갱신해 다음 반복으로 넘깁니다. 2,058개 유전자 K562 Perturb-seq 스크리닝에서 이 순환을 평가한 IterPert는 커널 능동 학습(kernel active learning) 선정 루프 안에 멀티모달 유전자 사전 지식(multimodal gene priors; 단백질 임베딩, 지식 그래프, 발현 프로파일)을 결합해 3× 이상의 가속을 달성했으며 균일 무작위 스크리닝 다섯 라운드의 정확도에 약 1에서 1.5 실험 라운드 만에 도달했습니다(**그림25-14**; [Huang et al. 2024](https://doi.org/10.1101/2023.12.12.571389), preprint). DiscoBAX 같은 보완적 의사결정 이론 기반 방법(decision-theoretic method)은 고정된 스크리닝 예산 안에서 표현형이 뚜렷하게 다른 hit(스크리닝에서 설정한 반응 기준을 충족한 대상)의 부분집합 발견을 극대화하도록 실험 개입 집합을 명시적으로 선택합니다([Lyle et al. 2023](https://doi.org/10.48550/arxiv.2312.04064)). 2025년 [Virtual Cell Challenge](https://virtualcellchallenge.org/) 데이터는 사람 배아줄기세포주 H1 한 종류에서 얻었습니다. 주최 측은 표적 유전자 300개를 학습용 150개, 검증용 50개, 최종 평가용 100개로 나눴습니다([Roohani et al. 2025](https://doi.org/10.1016/j.cell.2025.06.008)). 최종 평가에서는 같은 세포주에서 학습에 쓰지 않은 표적 유전자의 효과를 예측했습니다. 2026 Virtual Cell Challenge에서는 CRISPRi로 표적 유전자의 전사를 억제했을 때 다른 유전자의 발현이 어떻게 달라지는지 묻습니다. 대상은 학습 자료에 포함되지 않은 암세포주 6종입니다. 이 중 3종은 검증에, 3종은 최종 평가에 배정했습니다(**그림25-15**; [Adduri et al. 2026b](https://doi.org/10.1016/j.cell.2026.08.004)). 대회 설계 논문은 평가 문제와 자료를 나눈 방법을 설명합니다. 우승 모델의 평가 결과는 제시하지 않습니다.

![무작위로 고른 유전자의 플레이트 다섯 개와 그 아래 모델이 고른 유전자의 플레이트 한 개 반](../assets/figures/ch25_fig14_fewer_rounds_of_screening.png)

**그림 25-14. 다음 유전자를 고르는 모델이 줄인 스크리닝 횟수.** 두 줄은 같은 정확도에서 끝납니다. 플레이트 하나가 실험실에서 새 perturbation을 시험하는 한 라운드입니다. 유전자 2,058개의 스크린에서 IterPert가 아랫줄의 유전자를 골랐습니다. 칸의 수는 예시입니다. 자료: [Huang et al. 2024](https://doi.org/10.1101/2023.12.12.571389), preprint.

![세 색으로 나눈 유전자 300개의 판과 두 색으로 나눈 세포 여섯 개](../assets/figures/ch25_fig15_new_genes_or_new_cells.png)

**그림 25-15. 새 유전자를 물은 첫 대회와 새 세포를 물은 둘째 대회.** (a) 2025년에는 원 하나가 사람 줄기세포주 하나(H1)의 표적 유전자였습니다. (b) 2026년에는 학습 자료에 없던 암세포주 여섯 종 가운데 세 종을 검증에, 세 종을 최종 평가에 썼습니다. 자료: [Roohani et al. 2025](https://doi.org/10.1016/j.cell.2025.06.008), [Adduri et al. 2026b](https://doi.org/10.1016/j.cell.2026.08.004).

<iframe src="../assets/interactive/ch25-active-perturbation.html" title="Lab-in-the-loop 능동 perturbation 스크리닝 인터랙티브 시뮬레이터" loading="lazy" style="display:block;width:100%;height:745px;margin:1.5em 0 1em;border:0">

![다섯 라운드에 걸쳐 멀티모달 능동적 실험 대상 선정, 불확실성 기반 샘플링, 무작위 스크리닝을 비교하는 인터랙티브 능동 학습 스크리닝 시뮬레이터](../assets/interactive/ch25-active-perturbation.png)

</iframe>

다섯 개 기능 모듈로 조직된 후보 knockout 60개에 걸친 다섯 번의 모의 스크리닝 라운드에서 멀티모달 사전 지식 유도 능동 학습(IterPert 방식)은 무작위 스크리닝과 순수 불확실성 기반 샘플링(uncertainty sampling)을 모두 앞섭니다. 생물학적 모듈 사전 지식과 사후 불확실성(posterior uncertainty) 갱신을 결합하면 비반응 모듈에서의 중복 스크리닝을 줄이면서 wet-lab 실험 수행 역량을 hit가 상대적으로 많이 분포하는 경로(hit-enriched pathway)에 집중할 수 있습니다.

---

## 사례 연구: *Mycoplasma genitalium*의 예측 불일치를 활용한 효소 반응 특성 규명

모델은 *lpdA*가 파괴된 세포가 생존하지 못한다고 예측했지만 다른 방법으로 측정하자 세포가 느리게 자랐습니다. 저자들은 가능한 설명으로 효소 Nox의 부분적 보상(partial compensation)을 제안했습니다(**그림25-16**; [Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044)). 후속 연구에서는 생존한 변이주 86종 중 18종에서 증식 속도의 예측값과 실측값이 유의하게 달랐습니다. 13종에서는 모델이 생존 여부를 맞혔지만 증식 속도는 맞히지 못했습니다. 나머지 5종에서는 실제로 자란 균주가 생존하기 어려울 만큼 느리게 자랄 것으로 예측했습니다. 같은 18종을 증식 속도의 예측값과 실측값이 얼마나 달랐는지에 따라 다시 나눠 봅시다. 4종에서는 차이가 20% 미만이었습니다. 연구진은 나머지 14종을 더 자세히 분석했습니다(**그림25-17**; [Sanghvi et al. 2013](https://doi.org/10.1038/nmeth.2724)). 연구진은 티미딘 키나아제(thymidine kinase, Tdk), 피리미딘 뉴클레오시드 인산분해효소(pyrimidine-nucleoside phosphorylase, Pdp), 글리세롤 키나아제(glycerol kinase, GlpK)의 전환율(turnover rate, `k_cat`)을 측정했습니다. 측정값은 모델이 수정한 예측값에 가까웠습니다. 매개변수(parameter)를 갱신하자 해당 변이주의 증식 속도 예측이 개선되었습니다([Sanghvi et al. 2013](https://doi.org/10.1038/nmeth.2724)). 모델의 매개변수와 반응 목록은 [Whole Cell Knowledge Base](https://www.wholecell.org/)에서 확인할 수 있습니다.

![증식 곡선 세 개, 그리고 가위표를 친 넓은 길 옆의 좁은 길](../assets/figures/ch25_fig16_slow_growth_not_death.png)

**그림 25-16. 죽는다는 예측과 달리 느리게 자란 변이주.** (a) 야생형과 *lpdA* 유전자가 파괴된 세포의 증식입니다. 점선은 예측입니다. 곡선은 예시입니다. (b) 저자들은 효소 Nox가 LpdA의 일을 일부 대신한다고 제안했습니다. 이는 가능한 설명이며 실험으로 확인한 결과가 아닙니다. 자료: [Karr et al. 2012](https://doi.org/10.1016/j.cell.2012.05.044).

![왼쪽에서는 13과 5로, 오른쪽에서는 4와 14로 나뉘는 변이주 18종](../assets/figures/ch25_fig17_eighteen_misses_sorted_twice.png)

**그림 25-17. 두 가지 방법으로 나눌 수 있는 같은 변이주 18종.** 왼쪽은 모델이 그 변이주의 생존을 맞혔는지 묻습니다. 오른쪽은 증식 속도의 예측값이 실측값과 얼마나 달랐는지 묻습니다. 두 구분이 어떻게 겹치는지는 이 그림에 나타나 있지 않습니다. 자료: [Sanghvi et al. 2013](https://doi.org/10.1038/nmeth.2724).

---

## 사례 연구: perturbation 가상세포의 맥락 일반화와 평가 함정

21장의 perturbation 아키텍처와 22장의 일반 벤치마크 평가의 전개와 재검토를 보완하면서 알려진 약물이나 유전적 perturbation 효과를 데이터가 부족한 인간 세포 유형으로 전이하는 과제는 현대 AI 가상세포가 데이터셋 artifact에 과적합하지 않고 세포 맥락을 넘어 일반화하는지 시험합니다. Arc Institute State 평가에서는 대응되는 단일세포 분포 위에서 작동하는 상태 임베딩(SE) 인코더와 상태 전이(ST) 집합 수준 트랜스포머를 세 개의 대규모 perturbation 아틀라스에 적용했습니다. 즉 State Tahoe-100M 평가 분할(380종 약물, 1,138개 조건, 50개 암 세포주에 걸친 1억 60만 개 세포; 앞의 더 엄격한 47개 세포주 / 379종 약물 전체 필터링 기준을 적용한 Tahoe-100M 아틀라스 공개판과 구분), Parse-PBMC(90종 사이토카인, 18개 면역 세포 유형, 12명 공여자에 걸친 970만 개 세포), Replogle-Nadig(2,024개 CRISPR perturbation과 4개 세포주에 걸친 643,413개 세포)입니다([Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052)). 각 perturbation이 다른 세포주나 면역세포 집단에서는 학습 중 관측되었지만 학습에서 제외된 데이터가 부족한 세포 맥락에서 평가했을 때 State는 세 아틀라스 모두에서 차선 baseline을 앞섰습니다. 정규화 perturbation 판별 성능은 Tahoe-100M에서 +66%, Parse-PBMC에서 +29%, Replogle-Nadig에서 +10% 높아졌고 DE Overlap@N은 각각 +75%, +35%, +36% 개선되었으며 효과 크기(effect size) Spearman 상관관계는 +118%(ρ = 0.9 도달), +35%, +25% 상승했습니다([Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052); **그림25-18**). 이러한 성과를 해석할 때는 독립 벤치마크 전반에서 확립된 네 가지 엄격한 실증적 적용 한계를 함께 보아야 합니다. 첫째, State의 발현 예측 대상은 2,000개의 highly variable gene (HVG)으로 제한되며 표적 perturbation이 다른 학습 맥락에 등장했어야 하고 학습 과정에서 전혀 접하지 않은 외부 데이터셋으로의 제로샷(zero-shot) 전이는 제한적입니다. 둘째, Systema가 Replogle RPE1에서 입증했듯이(perturbation을 가한 세포가 대조군 25% 대비 46% G1기로 이동, *p* = 2.3 × 10⁻⁴³) 평가는 perturbation 특이적 전사체 변화를 공유 스트레스나 세포주기 반응으로부터 분리해야 합니다([Viñas Torné et al. 2025](https://doi.org/10.1038/s41587-025-02777-8)). 셋째, PerturBench는 Srivatsan20에서 `CPA*(noAdv)`가 순위 0.10으로 완전한 `CPA*`의 0.16을 앞선 결과처럼 아키텍처 복잡도가 오히려 covariate transfer를 해칠 수 있음을 입증해 모든 벤치마크에 최소한의 구성만 갖춘 선형, 디코더, perturbation 평균 baseline이 반드시 포함되어야 함을 확인했습니다([Wu et al. 2025b](https://doi.org/10.52202/085713-3225)). 넷째, GEARS의 순차 연결 2단계 오차 증폭(L2 오차가 295.67에서 320.12로 상승; [Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1))은 단일 단계 맥락 전이가 아직 닫힌 동역학 시뮬레이션을 성립시키지 못함을 보여 주며 300개 유전자 H1 hESC Virtual Cell Challenge(150/50/100 분할; [Roohani et al. 2025](https://doi.org/10.1016/j.cell.2025.06.008)) 같은 블라인드 전향적 벤치마크를 실제 예측 진보의 핵심 판단 기준으로 자리매김합니다.

![차선 모델의 길이를 넘어 뻗은 막대 여섯 개](../assets/figures/ch25_fig18_gains_in_a_new_context.png)

**그림 25-18. 세포주가 가장 많은 자료에서 가장 컸던 State의 향상.** 회색 막대는 차선 모델의 점수를 같은 길이로 맞춘 것이며 색칠한 부분이 State의 향상입니다. (a) 변한다고 예측한 유전자와 실제로 변한 유전자의 겹침입니다. (b) 효과 크기의 상관입니다. 모든 처리는 학습 중에 다른 세포에서 이미 나온 것입니다. 처리를 구별하는 성능의 향상은 21장 **그림21-17**에 있습니다. 자료: [Adduri et al. 2026a](https://doi.org/10.1016/j.cell.2026.07.052).

---

## 남아 있는 한계와 인간 가상세포를 향한 길

오늘날의 perturbation 예측기와 진정한 인간 전세포 시뮬레이터 사이의 간극을 메우려면 여섯 가지 뚜렷한 과학 및 데이터 병목을 해결해야 합니다. 첫째, 공간 조직화가 조직에서 해리한 단일세포 데이터 기반 모델에서 여전히 대부분 빠져 있습니다. 단백질은 막으로 둘러싸인 소기관이나 상분리로 형성된 응축체(phase-separated condensate)에 공간적으로 분포하고 신호 전달은 막 기하학에 의존하며 인핸서는 내부가 균일하게 혼합된 것으로 가정하는 속도 방정식이나 발현 전용 트랜스포머에는 보이지 않는 3차원 염색질 접힘 구조를 통해 공간적으로 떨어진 조절 표적에 영향을 미칩니다(**그림25-19**). 둘째, 단일 분자 확률성은 전사인자나 mRNA가 세포당 수십 분자 미만으로 존재할 때마다 피할 수 없는 내재적 잡음(intrinsic noise)을 도입하지만 대부분의 심층 perturbation 신경망은 평활화된 집단 기댓값(smoothed population expectations)만 예측하고 확률적 단일세포 궤적(stochastic single-cell trajectory)을 생략합니다. 셋째, 단백질 코딩 유전자의 전사체 정보에 비해 조절 기전에 대한 모델의 포괄성이 크게 부족하여 non-coding RNA, RNA 결합 단백질(RNA-binding protein, RBP), 알로스테릭(allosteric) 대사물질-단백질 상호작용, 조직에 작용하는 역학적 힘은 현재 학습 코퍼스에 거의 등장하지 않습니다. 넷째, 실험적으로 확보된 반응속도론적 매개변수 정보의 부족(kinetic parameter sparsity)이 물리 기반 모델링을 제약하여 인간 효소 반응 중 직접 반응속도 측정값이 존재하는 비율은 극소수에 머뭅니다. 다섯째, 심각한 모달리티 및 genetic ancestry 불균형으로 공개 단일세포 저장소는 여전히 mRNA(CELLxGENE에서 scRNA-seq 약 9,300만 세포 대 인간 scATAC-seq 약 200,000세포; [Cui et al. 2025](https://doi.org/10.1038/s41586-025-08710-y))와 유럽계 genetic ancestry 공여자(유전체 참조 데이터의 약 90%; [Rood et al. 2025](https://doi.org/10.1038/s41586-024-08338-4))에 크게 편중되어 있습니다. 여섯째, 종양 안에서 수개월에 걸쳐 일어나는 clonal sweep(특정 클론이 확장하여 세포 집단에서 우세해지는 현상)이나 수십억 세균 세포에 걸친 항생제 내성 궤적 같은 장기간에 걸친 진화적 선택은 단일 단계 perturbation 회귀 모델의 고정 상태 가정(fixed-state assumption)을 벗어납니다(**그림25-20**).

![한 단백질 24개가 핵 밖에 퍼진 세포와 핵 안에 모인 세포, 그리고 높이가 같은 막대 두 개](../assets/figures/ch25_fig19_same_amount_other_place.png)

**그림 25-19. 단백질의 양만으로는 알 수 없는 위치.** (a, b) 같은 단백질이 24개씩 있는 두 세포입니다. 유전자를 조절하는 단백질은 핵 안에서만 그 일을 할 수 있습니다. (c) 전체 양만 재면 두 세포에서 같은 답이 나옵니다. 개수는 예시입니다.

![치료 뒤에 좁아지는 회색 띠와 그 안에서 넓어지는 산호색 띠](../assets/figures/ch25_fig20_a_clone_takes_over.png)

**그림 25-20. 종양을 이루는 세포를 바꿀 수 있는 치료.** 내성 세포는 치료 전부터 조금 있습니다. 이 세포는 치료를 견디며 몇 달 안에 종양 대부분을 차지합니다. 고정된 세포 집단의 한 단계만 예측하는 모델은 이런 변화를 나타내지 못합니다. 크기와 시간은 예시입니다.

이러한 공백을 메우는 일은 모델 개발을 위한 네 가지 구체적인 기술적 우선 과제에 달려 있습니다. 즉 RNA, 염색질, 단백질, 대사, 공간 조직 좌표를 아우르는 다양한 genetic ancestry를 포함하는 모달리티 간 대응 관계가 확보된(paired) 멀티모달 perturbation 아틀라스 구축, 화학량론과 다단계 transition closure를 강제하기 위한 신경 아키텍처 내부로의 물리적 보존 법칙과 미분 가능 ODE 제약 통합, 조합 유전자 공간 전반에서 보정된 epistemic uncertainty와 lab-in-the-loop 능동적 실험 대상 선정 라운드(IterPert, DiscoBAX)의 결합, 그리고 perturbation군 발현 프로파일의 중심점(perturbed centroid) 기준 평가, ablation study, 300개 유전자 H1 hESC Virtual Cell Challenge 같은 블라인드 전향적 벤치마크에 대한 모든 신규 가상세포의 체계적 검증입니다. *유전체 과학을 위한 인공지능*의 25개 장 전체를 되돌아보면 하나의 과학적 원칙이 계산생물학의 모든 스케일을 관통합니다. 2장은 유한하고 잡음이 섞인 관측 아래의 베이즈 사후분포 갱신(Bayesian posterior updating)에서 출발했고 5장부터 10장은 유전변이와 evolutionary constraint에서 염기 해상도 조절 서열 문법으로 나아갔으며 11장부터 17장은 토큰화, 데이터 누출, 불확실성 보정을 점검하면서 그 서열 패턴을 유전체 언어 모델로 확장했고 18장부터 22장은 단일세포 파운데이션 모델, 생성 동역학, 엄격한 벤치마크 점검을 구축했으며 23장은 저분자 약물 임베딩과 검색 증강 가상 간세포를 독성 예측에 결합했고 24장은 엄밀한 식별 가능성과 closure 점검 아래 시공간 세포 월드 모델을 정식화했습니다. 25장은 인간 전세포 시뮬레이터가 이 경험적 규칙 가운데 어느 하나도 우회하지 않는다는 사실을 보이며 이 교재를 마무리합니다. 실행 가능한 살아 있는 세포 모델의 실현은 물리적 및 진화적 귀납적 편향, 대규모 멀티모달 실험 측정, 투명한 null model 기준, 정직한 불확실성 보류, 그리고 wet-lab에서의 결정적 실험 반증을 결합하는 변함없는 통합 위에 놓여 있습니다.
