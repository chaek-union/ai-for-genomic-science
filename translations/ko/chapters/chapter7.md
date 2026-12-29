# 7장. 유전변이 해석을 위한 머신러닝 앙상블 방법

가상의 임상 유전체학(clinical genomics) 사례를 살펴보겠습니다. 한 연구실에서 발달 지연(developmental delay)과 난치성 발작(refractory seizures)을 보이는 아동에서 발견된 중증 소아 뇌전증(epilepsy) 연관 전압 개폐성 나트륨 채널(voltage-gated sodium channel) 유전자 *SCN1A*의 희귀 missense variant를 검토하고 있습니다. 이 치환은 `ENST00000674923.1:c.434T>C`(`p.Met145Thr`, GRCh38 `chr2:166,056,450 A>G`)로 반복 도메인 I의 첫 번째 막관통 나선(transmembrane helix, S1 분절, 잔기 129–146) 내부에서 소수성(hydrophobic) 메티오닌을 극성 트레오닌으로 바꿉니다. 연구원이 단일 도구 주석(annotation) 결과를 화면에 띄우자 점수들이 서로 엇갈린 방향을 가리킵니다. 염기서열 보존도는 극도로 높고(`phyloP100way = 9.12`, `phastCons100way = 1.00`) 해당 allele은 gnomAD v4의 exome 데이터에서 조사된 염색체 카피 1,456,296개에서 전혀 발견되지 않습니다. SIFT는 이 치환에 `0.00`(유해)을 매겼지만 정렬 다양성 부족으로 인한 저신뢰 경고를 덧붙였습니다. PolyPhen-2는 `0.702`("possibly damaging", 기능 손상 가능성 있음)를 내어 고신뢰 HumVar 임계값 `0.909` 아래의 회색 지대 한가운데 놓였습니다. 단일 평가 축에 기반한 예측 도구는 저마다 생물학의 한 단면만 포착하고 고유한 보정(calibration) 특성을 지니므로 눈대중으로 비교해서는 각 점수에 어느 정도 비중을 두어야 할지 임상의가 확신하기 어렵습니다. 머신러닝(machine learning) 앙상블과 나아가 자기지도 학습(self-supervised learning) 및 약지도 학습(weakly supervised learning) 기반 심층 모델을 통해 상보적 신호를 결합하면 연구실은 통계적 학습에 근거한 정량적 점수(`CADD = 27.2`, `REVEL = 0.956`)를 얻을 수 있습니다(**그림7-1**).

![막 나선에 있는 메티오닌과 트레오닌의 곁사슬, 점수마다 위치를 표시한 다섯 개의 눈금](../assets/figures/ch07_fig01_one_variant_five_scores.png)

**그림 7-1. 변이 하나와 다섯 점수.** (a) *SCN1A*의 `p.Met145Thr`는 막 나선의 소수성 곁사슬을 극성 산소(빨간색)가 있는 곁사슬로 바꿉니다. (b) 이 변이의 점수입니다. 각 눈금에서 빨간색이 유해한 쪽이며 SIFT는 방향이 반대입니다. 점선은 널리 쓰인 기준값으로 SIFT 0.05, PolyPhen-2 0.909(HumVar), CADD 20, REVEL 0.5입니다.

---

## 다중 신호 유전변이 통합의 생물학적 과제

어느 단일 진화 특성이나 구조 특성(feature)도 genome 전체에서 병원성(pathogenic) 유전변이(variant)와 비병원성(benign) 변이를 완벽히 가르지 못합니다. 종 간 진화적 보존(evolutionary conservation)은 진화적으로 오래된 효소와 이온 채널의 정화 선택(purifying selection)을 탐지하지만 영장류 계통에서 비교적 최근에 출현한 조절 요소(regulatory element)와 빠르게 진화하는 도메인은 놓칩니다. 구조 예측기는 촉매 포켓(catalytic pocket) 내 입체적 충돌을 찾아내지만 실험 좌표가 없는 내재적 무질서 영역(intrinsically disordered region, IDR)에서는 변이 영향에 대한 판별력이 떨어집니다. 집단 allele 빈도(allele frequency)는 흔한 중립 다형성(neutral polymorphism)을 걸러 내지만 건강한 사람 누구나 지니는 수만 개의 초희귀(ultra-rare) 비병원성 mutation과 새로운 병원성 mutation을 빈도만으로 구별할 수는 없습니다. 한편 단일 평가 축에 기반한 예측 도구는 예측 가능한 통계적 절충을 보입니다. SIFT는 보수적인 정렬 때문에 미세한 구조적 변화를 놓치는 반면 PolyPhen-2 HumDiv는 더 높은 민감도(sensitivity)를 얻는 대신 위양성률(false-positive rate, FPR)이 높아집니다. 전장 유전체의 450만에서 500만 개 변이나 임상 exome의 20,000에서 30,000개 엑손(exon) 변이 전반에서 수십 개의 중첩 주석을 수작업으로 조정하는 일은 현실적으로 불가능하며 재현성도 없습니다. 머신러닝 앙상블 방법은 수천에서 수백만 개의 레이블(label)이 부여된 변이 또는 진화적 모델에 따라 시뮬레이션한 변이로부터 특성 가중치(weight), 비선형 상호작용(nonlinear interaction), 보정 점수를 학습해 이 통합 과정을 체계적인 모델로 정립합니다. 이러한 방법은 세 세대에 걸쳐 발전했으며 특성 통합 모델(CADD v1.0부터 v1.7까지 및 DANN), 지도 학습(supervised learning) 및 비지도 학습(unsupervised learning) 메타 예측기(meta-predictor: MetaLR, MetaSVM, Eigen, REVEL), 최신 심층 진화 및 구조 모델(EVE, ESM1b, PrimateAI-3D, AlphaMissense, CPT-1, popEVE)을 아우르며 실제 임상 활용을 규정하는 벤치마크 순환성(benchmark circularity) 함정과 ClinGen 임상 보정 규칙까지 함께 고려해야 합니다.

---

## 앙상블 학습과 오류 감소

### 상보적 신호와 분산 감소

개별 추정기(estimator)들이 서로 부분적으로 비상관인 오류를 낼 때 여러 특성이나 구성 모델을 결합해 분산(variance)과 체계적 단일 도구 편향(bias)을 낮추는 **앙상블 학습**(ensemble learning)은 예측 오류를 줄여 줍니다. 이는 미지의 물리량에 대한 여러 전문가의 측정값을 통합할 때 나타나는 통계적 성질과 같습니다. 예측기 A는 진화적으로 먼 종에 걸친 서열 보존을 중시해 20% 위양성률에서 실제 기능 손상성 변이의 70%를 포착하고 예측기 B는 단백질 core packing(내부 잔기의 밀집 배열)을 중시해 10% 위양성률에서 65%를 포착한다고 가정해 봅시다. 예측기 A에만 의존하면 구조 맥락을 버리게 됩니다. 두 예측기 출력을 결합한 결정 경계(decision boundary)를 학습하면 일치하는 기능 손상성 판정, 일치하는 비병원성 판정, 그리고 한 신호는 유익하고 다른 신호는 잡음이 섞인 불일치 경계 사례를 구분할 수 있습니다(**그림7-2**). 유전체 변이 해석에서 전통적 앙상블 방법은 end-to-end(입력에서 출력까지 통합 학습하는) 단백질 및 유전체 파운데이션 모델(foundation model) 등장 이전 두 가지 주요 아키텍처 계열로 나뉩니다. CADD(v1.0의 선형 서포트 벡터 머신[support vector machine, SVM], v1.1–v1.7의 L2 규제[regularization] 로지스틱 회귀[logistic regression])와 DANN(심층 신경망[deep neural network, DNN]) 같은 특성 통합 앙상블은 가공되지 않은 뉴클레오타이드, 보존도, 전사산물, 후성유전체(epigenome) 주석을 직접 입력받아 진화 정보에 기반한 학습용 대리 지표로부터 특성 가중치를 학습합니다. MetaLR, MetaSVM, Eigen, REVEL 같은 2계층 모델인 **메타 예측기**(meta-predictor)는 기존 변이 예측기가 출력한 점수를 입력 특성으로 삼아 로지스틱 회귀, SVM, 스펙트럼 분해(spectral decomposition) 또는 random forest로 결합합니다. 두 계열을 비교하면 진화 대리 지표, 큐레이션된 임상 데이터베이스, 비지도 통계 가운데 어떤 학습 레이블을 선택하느냐가 모델 복잡도 자체보다 후속 예측 과제에서의 일반화(generalization) 성능과 순환성 위험을 훨씬 강하게 좌우한다는 사실을 알 수 있습니다.

![두 예측기의 점수로 배치한 유해 변이와 비병원성 변이, 각 기준값과 결합한 경계선, 규칙별 판정 결과](../assets/figures/ch07_fig02_two_signals_together.png)

**그림 7-2. 함께 쓸 때 더 정확한 두 예측기.** (a) 유해 변이 60개(빨간색)와 비병원성 변이 60개(초록색)의 점수입니다. 점선은 A와 B의 기준값이고 파란 선은 두 점수를 함께 쓴 경계입니다. (b) 규칙마다 유해하다고 판정한 변이(채운 원)입니다. 결합한 경계는 A보다 유해 변이를 더 많이 찾고 B보다 비병원성 변이를 덜 잘못 판정합니다. 변이는 본문의 두 비율에 맞춰 시뮬레이션했습니다.

---

## CADD: 통합 주석 기반 결핍 점수

### Proxy-Neutral 진화 학습과 빈도 순환성 회피

**통합 주석 기반 결핍 점수**(Combined Annotation Dependent Depletion, CADD; [Kircher et al. 2014](https://doi.org/10.1038/ng.2892), [Rentzsch et al. 2019](https://doi.org/10.1093/nar/gky1016), [Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989))는 유전체 머신러닝의 핵심 난제를 해결했습니다. ClinVar나 HGMD 같은 큐레이션 임상 데이터베이스는 규모가 작고 잘 연구된 코딩 유전자에 크게 치우쳐 있으며 비코딩(non-coding) DNA에서는 거의 비어 있기 때문입니다. 이에 CADD는 학습 중 임상 병원성 레이블을 배제하고 진화적 분화에서 직접 두 개의 거대한 전장 유전체 학습 집합을 구성합니다(**그림7-3a**). Proxy-neutral(중립 변이의 대리 집합, "관찰") 범주는 Ensembl EPO multiple sequence alignment(MSA)로 복원한 인간–침팬지 및 유인원의 공통 조상 서열과 비교해 현대 인간에서 고정(fixation)되었거나 거의 고정된(인간 집단 derived allele 빈도 ≥95%, 1000 Genomes 내 다형성 유지 비율 5% 미만) 인간 계통 유래 derived allele(파생 allele) 약 1,470만에서 1,500만 개로 이루어집니다. 이 치환들은 계통수의 인간 계통에서 발생해 종 전체에 고정되었으므로 고정되기 전에 강한 유해 변화는 정화 선택으로 걸러졌습니다. 대조("모의") 범주는 선택 필터 없이 CpG의 높은 mutation 발생률(CpG hypermutability), 국소 서열 맥락, 구간별 mutation rate 변동을 반영한 경험적 mutation 모델로 시뮬레이션한 동일한 수의 *de novo* variant로 구성됩니다. 선택을 거치지 않은 모의 mutation과 고정된 인간 계통 derived allele을 구분하도록 분류기(classifier)를 학습시키면 CADD는 코딩과 비코딩 DNA를 가리지 않고 가능한 약 90억 개 single-nucleotide variant(SNV) 전체와 수천만 개 indel을 모두 점수화할 수 있습니다. 다만 선택 대리 지표는 이형접합(heterozygous) 상태에서 작용하는 강한 정화 선택을 피하는 열성(recessive) 또는 생식 연령 이후에 발병하는 성인기 질환 allele에 대해서는 본질적으로 민감도가 낮습니다. 결정적으로 CADD는 변이 수준의 인간 집단 allele 빈도를 입력 특성에서 제외합니다. 덕분에 집단 유전변이 데이터베이스에 없는 신규 mutation도 점수화할 수 있으며 임상 해석 중 allele 빈도 규칙을 중복 계산하지 않습니다([Kircher et al. 2014](https://doi.org/10.1038/ng.2892), [Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989)).

<iframe src="../assets/animations/cadd-training.html?v=2" title="CADD가 흔한 변이와 모의 변이로부터 학습하는 과정" loading="lazy" style="display:block;width:100%;height:538px;margin:1.5em 0 1em;border:0">

![CADD가 흔한 변이와 모의 변이로부터 학습하는 과정](../assets/animations/cadd-training.png)

</iframe>

**애니메이션: 단순화한 두 특성 집단 시뮬레이션으로 나타낸 CADD의 자연선택 유무를 대조하는 학습 원리 모식도.** 실제 CADD 학습에서 자연선택을 거친 학습 집합은 인간–유인원 공통 조상 대비 인간에서 고정되거나 거의 고정된 인간 계통 유래 derived allele 약 1,470만–1,500만 개(derived allele 빈도 ≥95%)로 구성되며 수백 개의 확장 유전체 특성 전반에서 서열 맥락을 맞춘 모의 *de novo* mutation과 대조됩니다.

### 주석 특성, 1.0에서 1.7까지의 모델 진화 및 Phred 척도화

초기 배포본(CADD v1.0; [Kircher et al. 2014](https://doi.org/10.1038/ng.2892))에서 특성 행렬(feature matrix)은 계통학적 보존(phylogenetic conservation: 영장류, 포유류, 척추동물 계통수의 phyloP, phastCons, GERP++), Variant Effect Predictor(VEP)의 transcript consequence(해당 transcript를 기준으로 분류한 변이의 기능적 결과), 단백질 수준 점수(SIFT, PolyPhen-2, Grantham), ENCODE 염색질(chromatin) 및 전사인자(transcription factor) 트랙, 스플라이스 부위(splice site) 근접성, 국소 서열 맥락 통계를 아우르는 63개의 고유 유전체 주석을 결합했습니다. 이 63개 주석은 원-핫 인코딩(one-hot encoding), 결측 여부 지표(missingness indicator), 쌍별 상호작용 항(pairwise interaction term)을 통해 949개의 수치 모델 특성으로 확장되어 10개의 선형 서포트 벡터 머신(SVM)에서 평균되었습니다. CADD v1.1부터 v1.7까지([Rentzsch et al. 2019](https://doi.org/10.1093/nar/gky1016), [Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989))는 모델 아키텍처를 선형 SVM에서 변이의 기능적 결과 범주와 교차시킨 상호작용 특성에 대한 L2 규제 로지스틱 회귀로 전환했습니다. CADD v1.7([Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989))은 딥러닝(deep learning) 출력을 특성으로 직접 통합해 특성 집합을 100개 이상 주석으로 대폭 현대화했습니다. 새로 추가된 입력에는 missense variant, in-frame indel(해독틀이 유지되는 indel), 종결 코돈 생성 변이(stop-gain variant)를 포괄하는 제로샷(zero-shot) ESM-1v 단백질 언어 모델(language model) 점수, MPRA(massively parallel reporter assay) 벤치마크에서 훨씬 적은 연산 비용으로 Enformer 정확도에 필적하는 RegSeq 조절 convolutional neural network(CNN) 예측, Zoonomia 241종 포유류 phyloP 보존도, 3′ UTR(untranslated region) 평균 정밀도(average precision, AP)를 `0.105`에서 `0.381`로 끌어올린 APARENT2 3′ UTR 폴리아데닐화(polyadenylation) 점수, Roulette 국소 mutation 발생 가능성(mutability) 추정치가 포함됩니다. 이러한 추가 덕분에 ProteinGym deep mutational scanning(DMS, 대규모 변이의 기능을 병렬 측정하는 실험법) 스피어만 상관계수(Spearman correlation coefficient)가 `0.217`에서 `0.250`으로, ClinVar AUROC(area under the receiver operating characteristic curve)가 `0.982`로 상승했습니다([Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989)). 앞에서 살펴본 *SCN1A* 변이(`ENST00000674923.1:c.434T>C`, `p.Met145Thr`, GRCh38 `chr2:166,056,450 A>G`, 도메인 I S1 막관통 나선)에 적용하면 CADD는 `10`이 상위 10%, `20`이 상위 1%, `30`이 상위 0.1%에 해당하는 전장 유전체 로그 순위 재척도인 **Phred 척도 C-점수**(Phred-scaled C-score) `27.2`를 부여하여 가능한 모든 인간 단일 염기 치환 가운데 상위 약 0.19%에 배치합니다([Rentzsch et al. 2019](https://doi.org/10.1093/nar/gky1016); **그림7-3b**).

![고정된 변화와 시뮬레이션한 변화를 표시한 인간과 침팬지 가지, 상위 10%, 1%, 0.1% 점수를 나타낸 겹친 정사각형](../assets/figures/ch07_fig03_cadd_classes_and_rank.png)

**그림 7-3. 두 학습 집합과 순위로 만든 척도.** (a) CADD는 두 집합의 변화를 구별하도록 학습합니다. 인간 가지에서 고정된 변화(초록색)는 선택을 거쳤고 시뮬레이션한 변화(빨간색)는 거치지 않았습니다. (b) Phred 척도 점수는 가능한 단일 염기 변화 90억 개 안에서의 순위입니다. 넓이는 비율에 맞췄습니다. 점수 27.2는 상위 0.19%에 듭니다.

> *선택 심화: 수학*
>
> CADD v1.0은 상호작용 항을 포함해 63개 주석에서 파생된 949개 확장 특성 벡터(feature vector) `x`에 대해 선형 서포트 벡터 머신을 학습시켜 변환 전 결정 함수값 `z = wᵀx + b`를 계산했습니다. CADD v1.1부터 v1.7까지는 확장 주석과 변이의 기능적 결과 범주와 교차시킨 상호작용 특성에 대한 L2 규제 로지스틱 회귀를 사용해 변이가 선택을 거치지 않은 모의 범주에 속할 사후확률(posterior probability)을 다음과 같이 추정합니다.
>
> `P(simulated | x) = 1 / (1 + exp(−(wᵀx + b)))`
>
> 이어서 가능한 GRCh38 SNV 전체 약 90억 개에 대한 변환 전 점수(raw score) *z*의 순위를 매긴 뒤 Phred 유사 로그 척도로 변환합니다.
>
> `CADD_Phred = −10 × log₁₀(rank / N_total)`
>
> Phred 점수 `10`은 전장 유전체에서 가장 유해한 상위 10% 치환에 해당하며 `20`은 상위 1%, `30`은 상위 0.1%, `40`은 상위 0.01%에 해당합니다.

---

## DANN: 비선형 특성 통합

선형 모델과 로지스틱 모델은 연구자가 쌍별 교차 항을 명시적으로 설계할 때만 특성 상호작용을 포착합니다. Deep Annotation of geNetic variatioN(DANN; [Quang et al. 2015](https://doi.org/10.1093/bioinformatics/btu703))은 CADD v1.0을 위해 구축된 완전히 동일한 949개 확장 입력 특성과 고정 allele과 모의 변이를 구분하는 학습 레이블로부터 다층 신경망이 비선형 특성 상호작용을 자동으로 학습할 수 있는지 시험했습니다. DANN은 각각 1,000개의 쌍곡선 탄젠트(`tanh`) 유닛과 `0.1` 드롭아웃(dropout) 규제를 갖춘 은닉층(hidden layer) 3개의 순전파 신경망 구조(feedforward architecture)를 사용했으며 적층 잡음 제거 오토인코더(stacked denoising autoencoder)로 초기화한 뒤 지도 파인튜닝(fine-tuning)을 수행했습니다. 모의 *de novo* 변이와 고정 인간 계통 derived allele을 구분하는 CADD 자체의 학습에서 제외한 테스트 세트(held-out test set)에서 분류 정확도(classification accuracy)는 선형 SVM `58.2%`, 로지스틱 회귀 `59.8%`에서 DANN `66.1%`로 상승해 분류 오류의 약 19% 상대 감소와 AUROC의 14% 상대 향상을 달성했습니다([Quang et al. 2015](https://doi.org/10.1093/bioinformatics/btu703)). 이 도약은 표 형식 유전체 데이터에서 비선형 주석 간 상호작용이 실제 진화 신호를 담고 있음을 확인해 주었습니다. 그러나 이후의 독립 임상 벤치마크는 신중한 교훈을 남겼습니다. [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)의 학습에서 제외한 ClinVar missense variant 평가에서 DANN은 AUROC `0.833`을 기록해 CADD(`0.902`), Eigen(`0.910`), MetaLR(`0.917`), MetaSVM(`0.933`), REVEL(`0.957`)에 뒤처졌습니다(**그림7-4**). 이러한 괴리는 높은 표현 능력을 가진 신경망을 진화 대리 목적 함수에 최적화할 때 임상 병원성 순위화로 곧장 이어지지 않는 시뮬레이션 과정에서 인위적으로 발생한 패턴(simulation artifact)이나 중립 치환에 특유한 패턴을 포착할 수 있음을 보여 줍니다. 완전 연결 은닉층 구조는 특성별 해석 가능성도 떨어뜨렸으며 2015년 초기 가중치는 이후 새로운 유전체 주석을 반영해 갱신되지 않았습니다. 따라서 DANN은 비선형 표 형식 모델링의 유용한 역사적 이정표로 남아 있으며 현대 임상 워크플로에서는 CADD v1.7, 보정된 missense 예측기, 최신 자기지도 및 약지도 심층 모델을 사용합니다.

![예측기 여섯 개의 AUROC와 유전자 이름만 쓰는 모델의 값을 따로 둔 한 축](../assets/figures/ch07_fig04_benchmark_and_gene_null.png)

**그림 7-4. 유전자만 아는 모델의 AUROC 0.921.** 원은 ClinVar Test Set 2의 희귀 missense 변이에서 얻은 AUROC입니다. 사각형은 한 유전자의 모든 변이에 같은 점수를 주는 모델이며 다른 연구에서 ClinVar missense 변이 197,904개로 측정했습니다. 두 벤치마크는 변이 구성이 다르므로 점선은 참고선일 뿐 직접 비교한 결과가 아닙니다.

---

## 메타 예측기: MetaLR, MetaSVM 및 Eigen

### 지도 학습 메타 예측기: MetaLR과 MetaSVM

메타 예측기는 기존의 단일 평가 축에 기반한 예측 도구의 출력을 입력 특성으로 삼아 이를 결합하는 2계층 모델을 학습합니다. MetaLR(로지스틱 회귀)과 MetaSVM(방사 기저 함수[radial basis function, RBF] 커널 SVM)은 dbNSFP에 사전 계산된 인간 exome 비동의 치환 SNV(nonsynonymous SNV, nsSNV) 8,730만 개를 대상으로 개발되었습니다([Dong et al. 2015](https://doi.org/10.1093/hmg/ddu733)). 두 방법 모두 오직 missense 치환에만 적용되며 비코딩, 인트론(intron), structural variant(SV)에는 사용할 수 없습니다. 두 분류기는 학습 과정에서 ClinVar를 피하고 큐레이션된 UniProt 변이(멘델 질환[Mendelian disease] 연관 14,191개 대 중립 missense 치환 22,001개)로 학습되었습니다. 또한 두 분류기 모두 정확히 10개의 특성을 입력받는데 dbNSFP의 9개 구성 유해성 및 보존 점수(`SIFT`, `PolyPhen-2`[HumDiv/HumVar], `GERP++`, `MutationTaster`, `MutationAssessor`, `FATHMM`, `LRT`, `SiPhy`, `phyloP`)와 1000 Genomes 집단 전반의 집단별 minor allele frequency의 최댓값(`MMAF`)입니다. PROVEAN, VEST, CADD는 MetaLR과 MetaSVM의 입력에 포함되지 않습니다([Dong et al. 2015](https://doi.org/10.1093/hmg/ddu733)). 두 자매 방법의 출력 척도도 다릅니다. MetaLR은 `0`에서 `1` 사이의 보정 확률(기본 결정 임계값 `0.5`)을 출력하는 반면 MetaSVM은 `0`을 중심으로 하는 범위 제한이 없는 SVM의 변환 전 결정 점수(`> 0`이 유해하며 dbNSFP 순위 점수만 `0–1`로 재척도화됩니다)를 출력합니다. 1000 Genomes allele 빈도를 MetaLR과 MetaSVM 내부에 직접 포함한 덕분에 과거 흔한 다형성 대비 벤치마크 분리 성능은 높아졌지만 심각한 임상적 부담이 생겼습니다. ACMG/AMP 분류는 이미 전용 기준(`BA1`, `BS1`, `PM2`)으로 집단 빈도를 평가하므로 ClinGen은 집단 빈도의 중복 계산을 막기 위해 MetaLR과 MetaSVM처럼 allele 빈도를 내장한 메타 예측기를 `PP3`/`BP4` 계산적 예측 근거(computational evidence) 보정에서 명시적으로 제외합니다([Bergquist et al. 2025](https://doi.org/10.1016/j.gim.2025.101402); **그림7-5**).

![입력을 나타낸 두 집합으로, 점수 아홉 개를 공유하고 네 개는 REVEL만, allele 빈도는 MetaLR과 MetaSVM만 쓰는 그림](../assets/figures/ch07_fig05_inputs_of_meta_predictors.png)

**그림 7-5. 메타 예측기마다 읽는 입력.** 원 하나가 입력 하나입니다. MetaLR과 MetaSVM은 점수 아홉 개와 allele 빈도(주황색)를 씁니다. REVEL은 도구 13개를 쓰고 allele 빈도를 쓰지 않습니다. 일부 도구가 점수를 여러 개 내므로 REVEL의 점수는 모두 18개입니다. 임상 규칙이 allele 빈도를 이미 평가하므로 여기서도 쓰면 두 번 세게 됩니다.

### 비지도 스펙트럼 앙상블: Eigen

지도 학습 메타 예측기는 임상 학습 데이터베이스에 존재하는 선택 편향(selection bias)이나 순환성(circularity)을 그대로 물려받습니다. **Eigen**([Ionita-Laza et al. 2016](https://doi.org/10.1038/ng.3477))은 질환이나 비병원성 레이블을 전혀 쓰지 않는 비지도 스펙트럼 메타 예측기를 도입해 이러한 의존성을 끊었습니다. Eigen은 한 변이의 보존 및 기능 점수 벡터를 실제 기능 상태가 주어졌을 때 구성 점수들이 조건부 독립(conditional independence)인 2성분 잠재 혼합 모형(two-component latent mixture, 기능성 대 비기능성)으로 모델링합니다. 이 요인 구조(factor structure) 아래에서는 독립된 주석 범주 사이의 교차 블록 공분산(cross-block covariance)이 각 주석의 정확도를 직접 반영합니다. 블록 공분산 행렬의 최대 고윳값에 대응하는 고유벡터(leading eigenvector)를 계산하면 레이블 없는 유전체 데이터에서 직접 최적의 비지도 특성 가중치를 복원할 수 있습니다(**그림7-6**). Eigen은 이 스펙트럼 절차를 통해 코딩 변이 7,670만 개와 비코딩 변이 419,000개에 대한 사전 계산 점수를 생성했습니다([Ionita-Laza et al. 2016](https://doi.org/10.1038/ng.3477)). 학습 중 ClinVar, HGMD, UniProt 레이블을 한 번도 보지 않으므로 지도 학습 레이블 누출(label leakage)을 없애면서도 ClinVar 코딩 변이([Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)에서 `AUROC = 0.910`), GWAS fine-mapping 대상 영역, eQTL(expression quantitative trait locus) 벤치마크 전반에서 CADD v1.0과 GWAVA를 앞섰습니다. 이로써 Eigen은 훗날 EVE와 ESM1b 같은 비지도 심층 진화 모델을 이끈 레이블에 의존하지 않는 학습 접근법을 예고했습니다.

![세 묶음으로 나눈 주석 아홉 개의 공분산 행렬과 각 주석의 가중치를 나타낸 막대](../assets/figures/ch07_fig06_agreement_without_labels.png)

**그림 7-6. 레이블 없이 얻는 가중치.** (a) 세 묶음에 속한 주석 아홉 개가 서로 일치하는 정도입니다. 색이 진할수록 더 일치합니다. 같은 묶음의 주석은 오류를 공유하므로 Eigen은 회색 구역을 빼고 묶음 사이의 일치만 씁니다. 병원성이나 비병원성 레이블은 필요하지 않습니다. (b) 다른 묶음의 주석과 잘 일치하는 주석이 큰 가중치를 받습니다. 값은 예시입니다.

---

## REVEL: 희귀 missense 변이 앙상블

### 희귀 변이 학습 설계와 Random Forest 아키텍처

임상 exome 진단에서는 흔한 다형성(`MAF > 1%`)이 초기 빈도 필터링 단계에서 자동으로 제거됩니다. 진정으로 어려운 분류 과제는 낮은 allele count(관찰된 allele 카피 수)를 공유하는 희귀 중립 missense 다형성(`MAF < 1%`)과 병원성 missense mutation을 가려내는 일입니다. Rare Exome Variant Ensemble Learner(REVEL; [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016))는 바로 이 희귀 missense 영역을 겨냥해 설계되었습니다. REVEL은 적용 범위를 missense 치환으로 엄격히 제한하고 점수가 gnomAD 빈도 필터링과 직접 중복되지 않도록 특성 행렬에서 집단 allele 빈도를 제외합니다(**그림7-5**). 학습 데이터셋은 구성 도구의 학습 데이터셋과 겹치지 않도록 2012년 8월 이후 추가된 HGMD v2015.2 질환 연관 missense mutation 6,182개를 ESP, ARIC, 1000 Genomes에서 추출한 allele 빈도 `0.1%`에서 `1%` 사이의 희귀 중립 exome 시퀀싱 변이 123,706개와 짝지었습니다. ClinVar는 독립 평가 코호트(Test Set 2)로 완전히 제외해 두었습니다. REVEL은 13개 상보적 도구(MutPred, FATHMM v2.3, VEST 3.0, PolyPhen-2, SIFT, PROVEAN, MutationAssessor, MutationTaster, LRT, GERP++, SiPhy, phyloP, phastCons)가 생성한 18개 개별 점수를 통합합니다. 서로 상관된 이 18개 점수를 과적합(overfitting) 없이 비선형 결합하기 위해 REVEL은 매 분할마다 입력 특성의 무작위 부분집합을 사용해 부트스트랩 표본(bootstrap sample)으로 키운 이진 분류 트리(binary classification tree)의 앙상블인 **random forest**(REVEL에서는 트리 1,000개)를 학습시키며 최종 점수(`0`에서 `1`)는 병원성으로 분류한 트리의 비율과 같습니다. 아래 비교 도구는 단일 의사결정나무(decision tree)의 불안정한 임계값 분할과 1,000개 트리 random forest를 평균해 얻는 연속적으로 변화하는 확률 추정치를 대조합니다.

<iframe src="../assets/interactive/ch07-revel-tree.html" title="단일 의사결정나무 대 1,000개 트리 random forest 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:624px;margin:1.5em 0 1em;border:0">

![VEST 3.0, PolyPhen-2, phyloP에 대한 불안정한 단일 이진 의사결정나무 분할과 연속적인 1,000개 트리 random forest를 대조하는 인터랙티브 도구](../assets/interactive/ch07-revel-tree.png)

</iframe>

`VEST 3.0`을 `0.69`에서 `0.71`로 옮기거나 *SCN1A* `p.Met145Thr`(`PolyPhen-2 = 0.702`, `phyloP100way = 9.12`)를 평가할 때처럼 결정 분할 부근의 작은 변화만으로도 개별 트리는 이진 `0`과 `1` 예측 사이를 뒤집을 수 있는 반면 부트스트랩 트리 1,000개를 평균하면 분산이 줄어든 연속적인 앙상블 점수가 산출됩니다.

<iframe src="../assets/animations/random-forest-vote.html?v=2" title="Random forest의 여러 트리가 하나의 점수로 수렴하는 과정" loading="lazy" style="display:block;width:100%;height:583px;margin:1.5em 0 1em;border:0">

![Random forest의 여러 트리가 하나의 점수로 수렴하는 과정](../assets/animations/random-forest-vote.png)

</iframe>

**애니메이션: 13개 예측기 열을 대상으로 구성한 모의 500개 트리 random forest의 투표 수렴 과정.** 각 트리가 변이와 특성을 다시 표본 추출하므로 새 변이에 대해 개별 트리는 의견이 엇갈리지만 전체 투표 비율은 매끄럽게 수렴합니다. 출판된 REVEL 모델은 이 13개 도구의 18개 점수에 대해 1,000개 트리를 키웁니다([Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)).

### 적용 범위, 분류 임계값별 성능 및 REVEL의 임상적 역할

ClinVar Test Set 2의 독립 희귀 missense variant에서 REVEL은 여러 유전자의 변이를 통합한 AUROC `0.957`(전체 HGMD Test Set 1 변이에서는 `0.908`)을 달성해 모든 개별 구성 도구와 이전 앙상블을 앞섰습니다(`p < 10⁻¹²`; [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)). 출판된 분류 임계값별 성능(operating point)은 연속 `0–1` 척도 전반에서의 민감도–특이도(specificity) 절충을 보여 줍니다. 임계값 `0.50`에서 REVEL은 민감도 `75.4%`와 특이도 `89.1%`를 보입니다. 임계값을 `0.75`로 올리면 민감도는 `52.1%`로 낮아지는 대신 특이도가 `96.7%`로 올라갑니다. 앞에서 살펴본 *SCN1A* `p.Met145Thr` 변이(`chr2:166,056,450 A>G`)에 대해 REVEL은 `0.956`을 부여합니다. 이 점수는 ClinGen `PP3_Strong` 병원성 근거 구간(`≥ 0.932`; [Pejaver et al. 2022](https://doi.org/10.1016/j.ajhg.2022.10.013)) 안쪽에 여유 있게 들어가며 PolyPhen-2(`0.702`)가 남긴 모호한 예측 결과를 해소합니다. REVEL의 특화 설계는 동시에 엄격한 경계도 규정합니다. 코딩 missense variant만을 대상으로 하며 특히 희귀 missense variant의 해석에 특화되어 있으므로 nonsense나 frameshift에 의한 단백질 절단, 작은 indel, 비코딩 변이에는 적용할 수 없습니다. 스플라이스 영역 치환에는 SpliceAI 같은 전용 스플라이싱(splicing) 모델(10장)이 필요하며 비코딩 조절 변이에는 DeepSEA, BPNet, Enformer, Borzoi, AlphaGenome 같은 서열-기능 예측(sequence-to-function) 심층 모델(8–10장)이 필요합니다.

---

## 방법 비교, 순환성 함정 및 MAVE 벤치마크

전통적 앙상블 아키텍처를 나란히 비교하면 변이 범위, 학습 레이블, 특성 출처가 출판 성능을 어떻게 결정하는지 분명해지며(**표7-1**) 전체 변이를 대상으로 한 임상 벤치마크가 왜 오해를 부를 수 있는지도 드러납니다(**그림7-4**). REVEL의 HGMD 학습 데이터셋에서 ClinVar 변이를 배제한 [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)의 독립 희귀 missense ClinVar Test Set 2 벤치마크에서 순위는 REVEL(`0.957`) > MetaSVM(`0.933`) > MetaLR(`0.917`) > Eigen(`0.910`) > CADD v1.3(`0.902`) > DANN(`0.833`) 순이었습니다. 이후 ESM-1v와 RegSeq을 통합한 CADD v1.7은 전장 유전체 ClinVar AUROC를 `0.982`로 끌어올렸습니다([Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989); **표7-1**). 그럼에도 전체 ClinVar 변이를 대상으로 한 벤치마크(global AUROC)의 `0.93–0.98`을 넘는 높은 대표 성능 지표로서의 AUROC는 **1형 순환성**(Type 1 circularity)과 **2형 순환성**(Type 2 circularity) 때문에 변이 예측 문제가 이미 해결되었다는 위험한 착각을 일으킵니다([Grimm et al. 2015](https://doi.org/10.1002/humu.22768)). 1형 순환성은 동일한 변이(또는 밀접히 상관된 데이터베이스 항목)가 직접 혹은 구성 도구 내부를 통해 학습 데이터와 테스트 평가에 모두 등장할 때 발생합니다. 2형 순환성, 즉 **유전자 식별 정보에 의한 교란**(gene-identity confounding)은 특정 단백질에 속하는 레이블 변이의 거의 대부분이 동일한 임상 레이블을 공유할 때 발생합니다. 이 경우 모델은 동일한 단백질 내에서 질환 원인 치환과 비병원성 치환을 구별하지 못하더라도 유전자 수준의 병원성 사전확률(prior probability)을 암기하는 것만으로 높은 평가 성능을 얻을 수 있습니다([Grimm et al. 2015](https://doi.org/10.1002/humu.22768); **그림7-7**). ClinVar missense variant 197,904개를 대상으로 이 왜곡을 정량화한 결과 개별 변이 내용을 전혀 보지 않고 순전히 유전자 식별 정보만으로 한 유전자의 모든 치환에 같은 점수를 매기는 null model조차 전체 ClinVar AUROC `0.921`에 도달해 여러 유전자의 변이를 통합한 ClinVar 벤치마크에 남는 실질적 향상 여지는 `+0.036`에서 `+0.044`에 불과했습니다([Harrizi et al. 2026](https://doi.org/10.64898/2026.08.21.746180); **그림7-4**). 알려진 질환 유전자 내부의 임상적 의의가 불확실한 변이(variant of uncertain significance, VUS)를 해석하는 실제 임상 과제에 맞춰 예측기를 유전자 내 평가(within-gene evaluation)로 점검하면 순위가 뒤집혀 AlphaMissense가 전체 통합 3위에서 유전자 내 1위로 올라서며 인간 **deep mutational scanning**(DMS) 분석 47건에서 측정된 순위와 일치합니다([Harrizi et al. 2026](https://doi.org/10.64898/2026.08.21.746180)). 따라서 ProteinGym(250건 이상 실험 분석, 270만 개 이상 변이 수록; [Notin et al. 2023](https://doi.org/10.52202/075280-2810))에 큐레이션된 것처럼 세포에서 수천에서 수백만 개 변이의 기능적 결과를 직접 측정하는 고처리량(high-throughput) 실험인 **다중 변이 영향 분석법**(multiplexed assay of variant effect, MAVE)과 DMS 벤치마크는 임상 레이블 기반 순환성 문제를 줄일 수 있는 필수적인 독립 평가 기반을 제공합니다. 임상적으로 중요한 질환 관련 유전자 12종에 걸쳐 현재까지 1,000만 개 이상 변이를 분석한 MAVE는 이미 임상적 의의가 불확실한 변이 1,711개 중 55%(937개)의 재분류를 가능하게 했습니다([McEwen et al. 2025](https://doi.org/10.1038/s41576-025-00870-x)). 그러나 MAVE와 예측기 비교는 체계적인 생물학적 사각지대도 드러냅니다. 변이 영향 예측기(variant effect predictor)들끼리는 서로 강하게 상관하는 반면(평균 스피어만 `ρ = 0.84`) 실험 MAVE 측정치와의 상관은 훨씬 완만합니다(평균 `ρ = 0.43`, **그림7-8**). 계산 모델은 단백질 내부의 보존된 core 안정성에 미치는 영향에 치우쳐 포착하는 반면 실험 분석은 단백질 표면에서 일어나는 단백질 간 상호작용(protein-protein interaction, PPI), 내재적 무질서 도메인, 스플라이싱 변화까지 포착하기 때문입니다([Livesey & Marsh 2026](https://doi.org/10.1038/s41467-026-77211-x)).

![변이를 공유하는 학습 집합과 테스트 집합, 유전자별 점수와 변이별 점수를 비교한 유전자 네 개](../assets/figures/ch07_fig07_two_circularities.png)

**그림 7-7. 벤치마크가 예측기를 실제보다 좋아 보이게 하는 두 경우.** (a) 1형은 모델이 학습 때 본 변이(고리)가 테스트 집합에 들어 있는 경우입니다. (b) 2형은 한 유전자의 변이 대부분이 병원성(빨간색)이나 비병원성(초록색) 가운데 같은 레이블을 가진 경우입니다. 그러면 유전자 전체에 점수 하나(진할수록 유해)만 주어도 유전자 1–3에서는 변이를 거의 다 맞힙니다. 유전자 4에서는 맞히지 못하며 변이마다 매긴 점수가 필요합니다. 유전자는 예시입니다.

![위치와 아미노산별 실험 결과의 열지도, 상관계수가 0.84와 0.43인 두 산점도](../assets/figures/ch07_fig08_assays_and_predictors.png)

**그림 7-8. 실험이 측정하고 예측기가 놓치는 것.** (a) 심층 돌연변이 스캐닝은 모든 잔기(열)를 모든 아미노산(행)으로 바꿉니다. 빨간색이 진할수록 기능 손실이 크고 검은 칸은 원래 잔기입니다. (b) 예측기끼리의 일치도가 실험과의 일치도보다 높습니다. 상관계수는 발표된 평균값입니다. 점과 스캔 결과는 시뮬레이션입니다.

**표 7-1. 고전적 특성 통합 앙상블과 메타 예측기 비교.**

| 방법 | 모델 계열 | 학습 레이블 | 입력 특성 | 변이 적용 범위 | 출판 ClinVar AUROC |
|---|---|---|---|---|---|
| CADD v1.0 / v1.7 | 선형 SVM (v1.0) → L2 로지스틱 회귀 (v1.1–v1.7) | 고정 인간 계통 derived allele ~15M (derived allele frequency[DAF] ≥95%) 대 모의 *de novo* | 63개 주석 → 949개 특성 (v1.0), ESM-1v, RegSeq, Zoonomia 포함 >100개 (v1.7), AF(allele frequency) 제외 | 모든 SNV 및 indel | `0.902` (v1.3, [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)), `0.982` (v1.7, [Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989)) |
| DANN | 3×1,000 `tanh` 다층 퍼셉트론(MLP) | CADD v1.0과 동일한 진화 대리 세트 | 949개 확장 CADD v1.0 특성 | 모든 SNV | `0.833` ([Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)) |
| MetaLR / MetaSVM | 로지스틱 회귀 / RBF SVM | UniProt (질환 14,191 대 중립 22,001) | dbNSFP 9개 점수 + 1000G MMAF (CADD, PROVEAN, VEST 제외) | missense nsSNV 전용 | `0.917` (MetaLR) / `0.933` (MetaSVM, [Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)) |
| Eigen | 비지도 스펙트럼 요인 모델 | 없음 (비지도) | 코딩 및 비코딩 보존도와 기능 트랙 | 코딩 및 비코딩 SNV | `0.910` ([Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)) |
| REVEL | random forest (트리 1,000개) | HGMD 질환 6,182 대 희귀 중립 123,706 (AF 0.1–1%) | 13개 도구의 18개 점수, AF 제외 | 희귀 missense 전용 | `0.957` ([Ioannidis et al. 2016](https://doi.org/10.1016/j.ajhg.2016.08.016)) |

---

## 임상 점수 선택과 ACMG/AMP 보정

### 변이 유형별 경로 배정과 ClinGen PP3/BP4 국소 우도 보정

연속적인 계산 점수를 임상 진단으로 연결하려면 생물학적 변이 유형과 공식 ACMG/AMP 근거 가중치를 모두 맞춰야 합니다. 경로 배정은 변이의 기능적 결과에서 시작합니다. 희귀 missense 치환에는 보정된 단일 missense 예측기(REVEL, AlphaMissense 또는 ESM1b)를 사용합니다. 단백질 절단을 유발하는 nonsense 및 frameshift 변이는 주로 gene constraint(`LOEUF`, `s_het`), 전사산물 발현, nonsense-mediated decay(NMD, 조기 종결 코돈을 포함한 mRNA의 분해 기전) 규칙(`PVS1`)으로 평가합니다. 스플라이스 영역 및 deep-intronic variant 후보에는 SpliceAI나 AbSplice 같은 전용 스플라이싱 모델(10장)이, 원거리 비코딩 조절 변이 후보에는 DeepSEA, BPNet, Enformer, Borzoi, AlphaGenome 같은 서열-기능 예측 딥러닝 모델(8–10장)이 필요합니다. 아래의 임상 경로 배정 안내는 각 변이의 기능적 결과 유형을 권장 예측기 조합, ACMG/AMP 근거 기준, 반복되는 오용 함정과 연결합니다.

<iframe src="../assets/interactive/ch07-variant-routing.html" title="임상 유전변이 기능적 결과별 경로 배정 인터랙티브 안내" loading="lazy" style="display:block;width:100%;height:601px;margin:1.5em 0 1em;border:0">

![다섯 가지 유전변이 유형을 권장 예측기와 ACMG/AMP 규칙에 연결하는 인터랙티브 변이 결과별 경로 배정 다이어그램](../assets/interactive/ch07-variant-routing.png)

</iframe>

희귀 missense, 단백질 절단을 유발하는 LoF(loss-of-function), 스플라이스 및 인트론, 비코딩 조절, 구조 및 반복 유형을 비교해 보면 어느 단일 예측기도 genome 전반에 적용할 수 없는 이유와 allele 빈도 내장 메타 예측기가 ClinGen `PP3`/`BP4`에서 제외되는 이유가 분명해집니다.

과거 검사실은 고정된 이진 임계값(`REVEL > 0.5`, `CADD > 20`)을 적용하거나 여러 예측기의 다수결 일치 개수를 세어 최대 지지(Supporting) 수준의 ACMG/AMP 근거(`PP3` 또는 `BP4`)만 부여했습니다. ClinGen Sequence Variant Interpretation Working Group이 개발한 **ClinGen PP3/BP4 보정**(calibration)은 임의의 임계값을 정량적 국소 positive 우도비(local positive likelihood ratio, `lr+`) 매핑(병원성 사전확률 `4.41%` 가정)으로 대체했습니다([Pejaver et al. 2022](https://doi.org/10.1016/j.ajhg.2022.10.013), [Bergquist et al. 2025](https://doi.org/10.1016/j.gim.2025.101402); **그림7-9**). 이 확률 보정 아래에서 연속 점수 구간은 지지(Supporting, `lr+ ≥ 2.41`), 중등도(Moderate, `lr+ ≥ 5.79`), 강한 근거(Strong, `lr+ ≥ 33.53`)의 병원성(`PP3`) 또는 비병원성(`BP4`, `lr+ ≤ 0.416`, `≤ 0.173`, `≤ 0.030`) 근거 강도로 직접 대응합니다. REVEL, MutPred2, BayesDel, VEST4, AlphaMissense, ESM1b, VARITY_R 모두 가장 높은 보정 구간에서 `PP3_Strong`에 도달합니다(예: `REVEL ≥ 0.932`는 `PP3_Strong`, `0.773–0.931`은 `PP3_Moderate`, `0.644–0.772`는 `PP3_Supporting`, `≤ 0.290`은 `BP4` 지지). CADD 점수 20 근방에서 추정한 국소 우도비(local likelihood ratio)를 20 이상의 모든 점수에 적용할 수는 없습니다. 국소 우도비는 점수가 임계값(threshold)에 가까운 유전변이로 추정하고 임계값 이상인 구간 전체의 우도비는 그 구간에 속하는 모든 유전변이로 추정합니다([Pejaver et al. 2022](https://doi.org/10.1016/j.ajhg.2022.10.013)). 두 missense 예측기가 같은 서열 정렬에 의존할 수 있습니다. 높은 점수 두 개를 별개의 증거로 세면 보존 신호를 두 번 세는 셈이 될 수 있습니다. 대부분의 상황에서 ClinGen 권고는 보정된(calibrated) 예측기 하나를 미리 고르도록 합니다([Pejaver et al. 2022](https://doi.org/10.1016/j.ajhg.2022.10.013)). REVEL, AlphaMissense, PrimateAI-3D를 비교한 평가에서 성능은 질환 기전에 따라 달랐습니다. 그 자료에서 REVEL이 전체적으로 가장 좋은 성능을 보였습니다. 정상적으로 작동하는 gene copy 하나로는 기능을 유지하기 어려운 상태를 반수불충분성(haploinsufficiency)이라고 합니다. 이런 유전자의 상염색체 우성 질환 관련 변이에서는 AlphaMissense의 성능이 더 높았습니다([Zhuo et al. 2026](https://doi.org/10.1016/j.gim.2026.102606)).

![다섯 근거 구간으로 나눈 REVEL 눈금과 과거 기준값 세 개의 우도비 및 신뢰구간](../assets/figures/ch07_fig09_clingen_calibration.png)

**그림 7-9. 기준값 하나를 대신하는 근거 구간.** (a) REVEL의 ClinGen 구간입니다. 과거의 기준값 0.5(점선)는 판단할 수 없는 구간에 있습니다. 삼각형은 *SCN1A* `p.Met145Thr`입니다. (b) 과거 기준값 세 개의 국소 우도비와 95% 한계입니다. 음영은 초록색이 비병원성 근거, 빨간색이 병원성 근거이며 근거가 강할수록 진합니다. SIFT와 CADD는 비병원성 쪽에 있습니다. PolyPhen-2는 1보다 크지만 하한이 판단할 수 없는 구간(회색)에 머물러 세 값 모두 병원성 근거가 되지 못합니다.

<iframe src="../assets/interactive/ch07-vep-calibration.html" title="ClinVar ROC 순환성과 ClinGen 점수 보정 인터랙티브 실습" loading="lazy" style="display:block;width:100%;height:651px;margin:1.5em 0 1em;border:0">

![ClinGen REVEL 및 CADD 보정 구간 도표와 ClinVar ROC 곡선 및 개별 변이 정보를 사용하지 않는 유전자 식별 정보 null model을 함께 보여 주는 인터랙티브 실습](../assets/interactive/ch07-vep-calibration.png)

</iframe>

연속 REVEL 척도(`0–1`, *SCN1A* `p.Met145Thr = 0.956` 표시)와 CADD Phred 척도(`0–40`, 가능한 전체 치환 중 상위 순위 비율인 `10`의 `−CADD/10`제곱에 직접 대응) 위에서 ClinGen 보정 구간은 판정 유보 구간(indeterminate interval)에 속하는 기존 기본값을 검증된 `PP3`/`BP4` 구간과 분리하며 ClinVar ROC 비교는 개별 변이 정보를 사용하지 않는 유전자 식별 정보 null model(`0.921`) 위에서 예측기의 실질적 향상이 얼마나 좁은지 보여 줍니다.

### 상충하는 계산적 예측 근거의 해석 및 조정

임상 큐레이터가 높은 `CADD = 32`와 낮은 `REVEL = 0.22`처럼 경계에 놓이거나 뜻밖인 점수의 개별 입력 특성을 점검할 때는 체계적 진단 절차로 대부분의 충돌을 해소할 수 있습니다. 첫째, 변이의 기능적 결과와 스플라이스 부위와의 근접성을 확인합니다. 엑손 경계 근처의 missense 치환은 스플라이스 공여 부위(splice donor site)나 엑손 내 스플라이싱 촉진 요소(exonic splicing enhancer, ESE)를 방해해 `CADD`와 `SpliceAI`가 높게 나오면서도 보존도가 낮은 아미노산을 바꾸어 `REVEL`은 낮을 수 있습니다. 둘째, 모든 genetic ancestry(유전적 계통)에 걸쳐 gnomAD v4.1의 집단 allele count를 확인합니다. 멘델 질환 유병률과 양립할 수 없는 allele 존재는 점수가 아무리 크더라도 모든 계산 점수에 우선합니다. 셋째, 도메인 수준의 regional missense constraint(`MCR`/`MPC`)와 구조적 무질서도를 확인합니다. 3차원 구조 기반 예측기는 구조적으로 무질서한 말단 영역 내부에서 민감도를 잃는 반면 MSA 기반 모델은 진화적으로 최근에 출현한 단백질이나 영장류 특이 단백질에서 민감도를 잃습니다. 넷째, 출판된 전기생리학(electrophysiology), 효소 반응속도론(enzyme kinetics), MAVE 기능 점수, 가족 내 co-segregation(변이와 질환 표현형이 가족 내에서 함께 유전되는 양상) 같은 직접적인 실험적 및 유전학적 일차 근거를 모든 *in silico* 예측보다 우선합니다. 계산 점수를 전체 ACMG/AMP 틀 안의 보정된 한 기둥으로만 엄격히 다루면 단일 알고리즘에 과도하게 의존하는 오류를 막을 수 있습니다.

---

## 전통적 앙상블을 넘어: 자기지도 및 약지도 학습 모델 (2021–2026)

2021년부터 2026년 사이 missense variant 예측은 큐레이션된 임상 데이터베이스로 학습하는 지도 학습 메타 예측기에서 벗어나 ClinVar나 HGMD로 전혀 학습하지 않는 자기지도 진화 모델, 단백질 언어 모델, 약지도 구조 신경망으로 결정적인 아키텍처 전환을 이루었습니다(**그림7-10**, **표7-2**). EVE(Evolutionary model of Variant Effect; [Frazer et al. 2021](https://doi.org/10.1038/s41586-021-04043-8))는 임상 레이블 없이 14만 종 이상의 생물에서 얻은 높은 서열 깊이를 갖는 MSA로 베이즈 변분 오토인코더(Bayesian variational autoencoder, VAE)를 직접 학습시켜 3,219개 질환 유전자에 걸친 3,600만 개 변이를 점수화했습니다(평균 ClinVar AUROC `0.91`, 불확실성이 가장 큰 상위 25% 예측 제외 시 정확도 약 90%). 또한 *BRCA1*, *TP53*, *PTEN*, *MSH2*, *SCN5A*에서 고처리량 DMS 분석과 대등하거나 앞서는 성능을 보였습니다. ESM1b([Brandes et al. 2023](https://doi.org/10.1038/s41588-023-01465-0))는 매개변수 650M(6억 5,000만)개 규모의 단백질 언어 모델에서 제로샷 로그 우도비(log-likelihood ratio, LLR)를 계산해 MSA 병목마저 없애고 단백질 isoform(서로 다른 형태의 단백질 산물) 42,336개에 걸친 인간 missense variant 약 4억 5,000만 개 전체를 점수화했습니다. 전체 ClinVar AUROC `0.905`(EVE `0.885` 대비)에 도달했고 DMS 벤치마크에서 REVEL(`0.419`)을 포함한 45개 예측기를 앞섰으며(스피어만 `0.426`) 대체 전사산물(alternative transcript)에 따라 예측 영향이 달라지는 isoform 민감 변이 약 180만 개를 찾아냈습니다. PrimateAI-3D([Gao et al. 2023](https://doi.org/10.1126/science.abn8197))는 복셀화(voxelized)한 3D 단백질 구조와 MSA를 준지도 학습(semi-supervised learning) 3D CNN에 결합해 오직 450만 개의 흔한 영장류 비병원성 변이만으로 학습했으며 6개 임상 벤치마크에서 1위를 차지하고 지적장애(intellectual disability) 유전자 290개에서 신경발달장애 관련 *de novo* variant enrichment를 `1.36×`에서 `2.0×`로 높였습니다. AlphaMissense([Cheng et al. 2023](https://doi.org/10.1126/science.adg7492))는 AlphaFold의 구조 예측 핵심 네트워크(structural trunk)를 기반으로 MSA에 대한 마스크드 언어 모델링(masked language modeling, MLM)과 인간 및 영장류의 allele frequency 레이블을 이용한 약지도 파인튜닝을 적용해(역시 ClinVar 지도 배제) 인간 missense variant 7,100만 개(2억 1,600만 치환) 전체를 점수화했습니다. ClinVar AUROC `0.940`(EVE `0.911` 대비)을 달성하고 90% 정밀도(precision)에서 ClinVar 테스트 변이의 `92.9%`에 대해 분류 결과를 제시했으며(EVE `67.1%` 대비) 72개 단백질에 걸쳐 ProteinGym 스피어만 `0.514`에 도달했습니다. CPT-1([Jagota et al. 2023](https://doi.org/10.1186/s13059-023-03024-6))은 EVE, ESM-1v, MSA, AlphaFold 2를 통합해 단 5개 인간 단백질의 DMS 분석만으로 단백질 간 전이 학습(transfer learning)을 수행하여 학습 데이터에 포함되지 않은 유전자의 ClinVar 평가에서 95% 민감도 기준 특이도를 `68%`(EVE `55%`, ESM-1v `27%` 대비)로 끌어올렸습니다. 마지막으로 popEVE([Orenbuch et al. 2025](https://doi.org/10.1038/s41588-025-02400-1))는 유전자마다 기저 haploinsufficiency(한쪽 allele의 기능만으로는 정상 기능을 유지하기에 불충분한 상태)와 gene dosage 민감성(gene dosage sensitivity)이 달라 보정되지 않은 진화 점수(raw evolutionary score)를 유전자 *간에* 직접 비교할 수 없다는 단일 단백질 모델 공통의 미묘한 한계를 해결했습니다(**그림7-11**). popEVE는 잠재 가우시안 프로세스(latent Gaussian process) 안에서 EVE와 ESM-1v를 UK Biobank 및 gnomAD 집단 변이와 결합해 단백질체(proteome) 전반에서 missense variant의 유해성 정도를 보정합니다. 그 결과 31,058개 트리오(trio)에서 신규 신경발달장애(neurodevelopmental disorder, NDD) 유전자 123개를 발굴하고(15배를 초과하는 *de novo* variant enrichment) 소아기 사망과 성인기 사망을 구별했으며(*p* < 0.001) proband 단독 exome의 `98%`에서 원인 *de novo* variant(DNV)를 1위로 올리고 AlphaMissense와 REVEL에 남아 있던 유럽계 genetic ancestry에 대한 편향을 제거했습니다([Orenbuch et al. 2025](https://doi.org/10.1038/s41588-025-02400-1); **표7-2**).

![숨은 값 몇 개를 거쳐 복원되는 단백질 정렬, 잔기 하나를 가린 서열과 예측한 아미노산, 영장류에서 변이가 있는 위치를 표시한 단백질 사슬](../assets/figures/ch07_fig10_beyond_clinical_labels.png)

**그림 7-10. 임상 레이블 밖에서 지식을 얻는 세 가지 원천.** (a) EVE는 관련 단백질의 정렬을 숨은 값 몇 개(파란색)로 압축했다가 복원합니다. 이 과정에서 단백질에 허용되는 아미노산의 조합을 학습합니다. (b) ESM1b는 잔기 하나를 가리고 같은 서열의 나머지로 그 잔기를 예측합니다. 두 모델에서 확률이 낮은 아미노산(빨간색)은 해로울 가능성이 큽니다. (c) PrimateAI-3D는 단백질 구조를 더하고 영장류에서 흔한 변이(초록색)로 학습합니다. 이런 변이는 대부분 비병원성입니다. 빨간색은 유해하다고 평가할 위치입니다. 서열과 값은 예시입니다.

![원점수와 유전자 사이에서 비교할 수 있는 점수로 배치한 두 유전자의 변이](../assets/figures/ch07_fig11_scores_across_genes.png)

**그림 7-11. 두 유전자에서 같은 점수가 뜻하는 서로 다른 손상.** 왼쪽에서는 두 유전자의 변이(빨간색)가 같은 원점수를 받지만 원점수는 유전자 사이에서 비교할 수 없습니다. 오른쪽에서는 popEVE가 인간 집단의 변이를 이용해 모든 유전자를 한 척도에 놓으므로 두 변이가 서로 떨어집니다. 유전자와 점수는 예시입니다.

**표 7-2. 자기지도 및 약지도 변이 영향 예측 모델 (2021–2026).**

| 최신 모델 (2021–2026) | 핵심 아키텍처 및 지도 방식 | 학습 시 임상 레이블 사용 여부 | 대표 성과 및 검증 성능 |
|---|---|---|---|
| EVE ([Frazer et al. 2021](https://doi.org/10.1038/s41586-021-04043-8)) | 높은 서열 깊이를 갖는 MSA(>140k 생물) 기반 베이즈 VAE | 없음 | 3,219개 유전자 36M 변이, ClinVar AUROC `0.91`, *BRCA1*/*TP53*/*PTEN*에서 DMS와 대등 |
| ESM1b ([Brandes et al. 2023](https://doi.org/10.1038/s41588-023-01465-0)) | 650M 매개변수 단백질 언어 모델 (제로샷 LLR) | 없음 | MSA 불필요, 42,336개 isoform 인식 (~1.8M isoform 민감), ClinVar `0.905`, DMS `ρ = 0.426` |
| PrimateAI-3D ([Gao et al. 2023](https://doi.org/10.1126/science.abn8197)) | 구조 + 4.5M 영장류 비병원성 변이 기반 준지도 3D-CNN | 없음 | 지적장애 유전자 290개에서 NDD 관련 *de novo* variant enrichment `1.36× → 2.0×` 향상 |
| AlphaMissense ([Cheng et al. 2023](https://doi.org/10.1126/science.adg7492)) | AlphaFold 기반 핵심 네트워크 + MSA MLM + 약지도 AF 파인튜닝 | 없음 | 인간 missense variant 71M 전체, ClinVar `0.940` (90% 정밀도에서 `92.9%`), ProteinGym `ρ = 0.514` |
| CPT-1 ([Jagota et al. 2023](https://doi.org/10.1186/s13059-023-03024-6)) | 인간 단백질 5종의 DMS 데이터 기반 단백질 간 전이 학습 | 없음 (DMS 전용) | 학습 데이터에 포함되지 않은 유전자 ClinVar 변이 24,155개에서 특이도 `68%` (민감도 `95%` 기준) |
| popEVE ([Orenbuch et al. 2025](https://doi.org/10.1038/s41588-025-02400-1)) | EVE + ESM-1v + UKB/gnomAD 잠재 가우시안 프로세스 | 없음 | 단백질체 전반 유전자 간 보정, 신규 NDD 유전자 123개, exome `98%`에서 원인 DNV #1 순위, genetic ancestry 편향 없음 |

Proxy-neutral CADD와 희귀 missense REVEL(**표7-1**)에서 ClinGen 보정 국소 우도 임계값(**그림7-9**) 및 EVE, ESM1b, AlphaMissense, popEVE 같은 레이블에 의존하지 않는 심층 단백질 모델(**그림7-10**, **표7-2**)에 이르기까지 유전변이 해석은 수동으로 설정한 이진 분류 임계값과 순환적 임상 벤치마크를 확률적, 유전자 내, MAVE 검증 점수화로 꾸준히 대체해 왔습니다. 그러나 가장 강력한 단백질 중심 예측기조차 코딩 서열에 국한되어 인간 genome의 약 98.5%는 다루지 못합니다. 가공되지 않은 뉴클레오타이드 서열만으로 비코딩 인핸서, 프로모터(promoter), chromatin accessibility, 스플라이싱을 직접 해석하려면 8장에서 소개하는 심층 서열-기능 예측 아키텍처가 필요합니다.
