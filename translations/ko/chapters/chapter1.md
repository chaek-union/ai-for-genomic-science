# 1장. 유전체 과학에 왜 인공지능이 필요한가?

Sarah An 박사가 골격 이상과 발달 지연이 있는 7세 아이의 전장 유전체 시퀀싱(WGS) 결과를 받았다고 해 봅시다. 부모에게는 증상이 없습니다. 아이의 증상은 열성 유전(recessive inheritance)으로도, 신생 변이(*de novo* variant)로도 설명할 수 있습니다. An 박사는 신생 변이를 찾기 위해 아이의 서열을 부모의 서열과 각각 대조합니다. 아이에게만 변이가 보인다면 부모 각각의 서열에서도 변이를 발견할 수 있을 만큼 해당 위치를 충분히 읽었을까요? 이를 확인하고 나니 아이에게만 보이는 코딩 영역 변이(coding variant) 3개와 비코딩 영역 변이(non-coding variant) 7개가 남았습니다(**그림1-1**). An 박사는 PolyPhen-2로 missense 치환(missense substitution)의 영향을 예측하고 CADD로 두 부류의 변이에 우선순위를 매길 수 있습니다. 비코딩 영역 변이가 발달 중인 뼈에서 작동하는 인핸서(enhancer)에 있다고 해 봅시다. An 박사는 이 변이가 인핸서의 활성을 어떻게 바꿀지 예측합니다. 세포에서 이 변이로 인핸서 활성이 달라지더라도 아이의 증상이 이 변이 때문에 나타났다고 확정하려면 독립된 유전학적 근거와 기능적 근거가 필요합니다.

![아이와 부모의 리드, 남은 변이 10개, 아직 부족한 근거](../assets/figures/ch01_fig01_child_and_parents.png)

**그림 1-1. 아이의 genome에서 후보 변이까지.** (a) 두 위치에서 아이와 부모의 리드입니다. 리드 아래의 긴 막대는 참조 서열입니다. 빨간색은 변이입니다. 왼쪽 위치는 부모 모두 리드가 충분해 두 사람에게 변이가 없음을 확인할 수 있습니다. 오른쪽 위치는 아버지의 리드가 하나뿐이어서 물려받은 변이일 수도 있습니다. (b) 아이에게만 보이는 코딩 영역 변이 3개와 비코딩 영역 변이 7개입니다. 초록색은 코딩 서열입니다. 비코딩 영역 변이 하나는 발달 중인 뼈에서 작동하는 인핸서(노란색)에 있습니다. (c) 세포 실험으로 변이가 인핸서 활성을 바꾼다는 사실을 확인할 수 있습니다. 점선 화살표는 독립된 유전학적 근거와 기능적 근거가 아직 필요한 단계입니다.

2026년 12월에 나온 사전 공개 논문에서 연구진은 유전자를 하나씩 살펴봤습니다. 각 유전자에 기능을 해칠 만한 변이가 얼마나 있는지 GenePy로 점수를 매겨 참여자들의 순위를 정했습니다([Cheng et al. 2026b](https://doi.org/10.64898/2026.12.02.26369472)). 연구진은 증상과 변이를 검토해 288가계에서 질환의 원인일 수 있는 변이를 찾았습니다. 각 환자의 진단을 확정하려면 임상 평가가 더 필요했습니다.

---

## 생물학적 과제

현대 유전체학(genomics)은 wet-lab(실제 생물학적 시료를 다루는 실험실)이 검증할 수 있는 속도보다 훨씬 빠르게 데이터와 가설 후보를 쏟아냅니다. 전장 유전체 시퀀싱은 약 30억 개 뉴클레오타이드(nucleotide)로 이루어진 인간 genome을 일상적으로 해독하며 개인마다 참조 genome assembly(reference assembly)와 비교해 410만에서 500만 개의 유전변이 위치를 지닙니다([The 1000 Genomes Project Consortium 2015](https://doi.org/10.1038/nature15393); **그림1-2a**). 단일세포 RNA 시퀀싱(single-cell RNA sequencing)은 한 연구에서 수백만 개의 세포를 분석하고 후성유전체(epigenome) 분석 실험은 수백만 개의 후보 *cis*-조절 영역(candidate *cis*-regulatory region)에 걸친 chromatin accessibility(염색질이 열려 조절 인자가 접근할 수 있는 정도) 지도를 그리며 질량 분석 기반 단백체학(mass-spectrometry proteomics)은 플랫폼과 연구 설계에 따라 수천에서 수만 종의 펩타이드와 단백질을 확인하는 수백만 개의 스펙트럼을 수집합니다. 대규모 데이터셋이 늘어날수록 검증해야 할 생물학적 가설 수도 급증합니다. 전장 유전체 연관 분석(genome-wide association study, GWAS)은 복합 형질(complex trait) 하나당 수백 개의 GWAS 연관 영역(locus, genome상의 특정 위치 또는 영역)을 찾아내지만 대부분 뚜렷한 표적 유전자가 없는 비코딩 영역에 놓여 있습니다. 희귀질환 코호트(cohort)는 환자 한 명당 수십 개의 후보 변이를 내놓고 종양 시퀀싱은 중립적인 passenger 변이 사이에 소수의 driver 변이가 섞인 수백 개의 somatic mutation(체세포에서 후천적으로 발생한 서열 변화)을 밝혀내며 단일세포 및 spatial transcriptomics(조직 내 위치 정보를 보존하며 유전자 발현을 측정하는 기법) 아틀라스는 수천 가지의 세포 유형 특이적 조절 프로그램과 세포 간 신호 상호작용을 시사합니다. 방대한 규모를 넘어 생물학적 시스템의 작동 방식은 맥락에 크게 의존하며 여러 요소의 조합에 따라 달라집니다. 유전자는 상호작용 네트워크 속에서 작동하기 때문에 한 유전적 배경(genetic background), 세포 유형, 발달 단계, 환경에서는 비병원성(benign)인 변이가 다른 조건에서는 병원성을 띨 수 있습니다(**그림1-2b**). 단독으로는 해가 없는 두 변이가 epistasis(서로 다른 변이의 효과가 비선형적으로 상호작용하는 현상)에 의한 상호작용을 일으켜 조합의 경우의 수가 지수적으로 늘어나고(영역 500개만으로도 124,750쌍, **그림1-2c**) 다면발현(pleiotropy)은 하나의 유전자가 여러 표현형(phenotype)에 영향을 미치는 현상이며 양적유전성(polygenicity)은 여러 유전자가 하나의 형질에 관여하는 특성을 의미합니다. GWAS 연관 영역 500개를 하나씩 검증하려면 수십 년이 걸리므로 어떤 가설을 먼저 실험으로 검증할지 우선순위를 정하는 계산 모델이 필수적입니다.

![genome의 변이 위치, 두 세포 유형에서 본 같은 변이, 연관 영역의 쌍](../assets/figures/ch01_fig02_hypotheses_and_tests.png)

**그림 1-2. 가설이 실험보다 많은 이유.** (a) 염기 30억 개에 변이 위치가 410만에서 500만 개 있으므로 평균 600~730염기마다 하나, 10,000염기에는 약 15개가 있습니다. 표시한 위치는 시뮬레이션한 값입니다. (b) 두 세포 유형에 있는 같은 변이입니다. 인핸서가 열린 세포에서는 변이가 유전자 활성을 바꿉니다. DNA가 뉴클레오솜에 감긴 세포에서는 유전자가 꺼져 있어 변이의 영향이 없습니다. (c) 넓이는 검증할 가설 수를 같은 비율로 나타냅니다. 연관 영역 500개를 하나씩 검증하는 경우와 이 영역들이 이루는 124,750쌍입니다. 큰 사각형 안의 작은 사각형도 연관 영역 500개를 나타냅니다.

---

## 인공지능의 계층 구조

**인공지능**(artificial intelligence, AI)은 규칙 기반 진단 시스템부터 단백질 구조 예측과 세포 유형 분류에 이르기까지 인간의 추론, 지각, 의사결정과 관련된 과제를 수행하도록 설계된 계산 기법을 포괄합니다. AI 영역 바깥에는 사람이 직접 프로그래밍한 명시적 seed-and-extend 점수화 휴리스틱(heuristic)으로 데이터베이스를 검색하는 BLAST 같은 고전 생물정보학 알고리즘이 자리합니다. AI 내부에서는 기호 기반(symbolic) 또는 규칙 기반 시스템이 도메인 기준을 구조화된 의사결정 규칙으로 구현하고 **머신러닝**(machine learning, ML)은 데이터로부터 통계적 패턴을 직접 추론하며 **딥러닝**(deep learning, DL)은 다층 신경망(neural network)을 바탕으로 계층적 특성 표현(feature representation)을 학습하는 머신러닝의 특화 분야입니다(**그림1-3a**).

![인공지능의 분야를 나타낸 원과 유전체 도구 네 가지의 입력과 출력](../assets/figures/ch01_fig03_fields_of_ai.png)

**그림 1-3. AI의 분야와 각 도구의 입력과 출력.** (a) 고전 알고리즘은 AI 바깥에 있습니다. 규칙 기반 AI와 머신러닝은 AI 안의 서로 다른 분야이며 딥러닝은 머신러닝에 속합니다. ACMG/AMP는 American College of Medical Genetics and Genomics와 Association for Molecular Pathology, SVM은 support vector machine의 약자입니다. (b) 분야마다 도구를 하나씩 골랐습니다. BLAST는 질의 서열과 비슷한 서열을 찾아 주며 옅은 칸은 질의 서열과 다른 염기입니다. InterVar는 변이를 정해진 기준과 대조해 비병원성에서 병원성까지 다섯 등급 가운데 하나를 매깁니다. Random Forest는 특성을 담은 표의 행마다 분류 결과를 냅니다. AlphaFold는 단백질 서열로 구조를 예측합니다.

### 머신러닝

머신러닝은 레이블(label)이 있거나 없는 **학습 데이터**(training data, 모델을 적합하는 데 사용하는 생물학적 예제)로부터 예측 규칙을 직접 추론합니다. 노련한 요리사가 수천 가지 요리를 맛본 끝에 적힌 레시피를 보지 않고도 맛의 불균형을 알아차리듯이 알려진 프로모터(promoter)와 배경 서열(background sequence) 수천 개로 학습된 머신러닝 분류기(classifier)는 −25 위치의 TATA 박스나 60%를 넘는 GC 함량(GC content) 같은 임계값(threshold)을 사람이 일일이 코딩하지 않아도 유용한 서열 패턴을 자동으로 찾아냅니다(**그림1-4a**). 진화적 보존도(evolutionary conservation), 집단 allele 빈도(allele frequency; 여기서 allele은 특정 locus에서 관찰되는 서로 다른 서열 형태를 의미함), 예측된 구조 변화라는 세 가지 수치 입력으로부터 유전변이의 기능적 영향을 예측하는 지도 학습 분류기(supervised classifier)를 생각해 봅시다. 학습은 반복적인 피드백 순환을 따릅니다. 모델은 무작위로 초기화된 내부 **매개변수**(parameter; 데이터 패턴에 맞추기 위해 학습 중 조정되는 수치 가중치와 편향항, bias)로 출발해 자신의 예측값을 정답 레이블이 부여된 변이의 실제 레이블과 비교하고 **손실 함수**(loss function)로 예측 오차를 측정한 뒤 오차를 줄이는 방향으로 매개변수를 조금씩 조정하며 예측이 안정될 때까지 이 과정을 수천 번 되풀이합니다(**그림1-4b**).

> *선택 심화: 수학*
>
> 단순한 선형 모델(linear model)에서는 학습 과정에서 레이블이 부여된 예제로부터 각 특성(feature)의 수치 가중치(weight)를 자동으로 찾아냅니다.
>
> `Score = (Conservation × w₁) + (Frequency × w₂) + (StructuralChange × w₃) + bias`
>
> 양수인 `w₁`은 진화적 보존도가 높을수록 예측이 병원성 쪽으로 기운다는 뜻이며 음수인 `w₂`는 집단에서 흔한 변이일수록 비병원성(benign)일 가능성이 크다는 뜻입니다. 이러한 계수는 사람이 손으로 지정하지 않으며 모두 데이터로부터 적합됩니다.

### 딥러닝

딥러닝은 인공 뉴런(artificial neuron) 층을 여러 겹 쌓아 각 층이 앞 층에서 계산한 표현(representation)을 다시 변환하도록 구성합니다. 조절 DNA 서열에서 초기 층은 TATA 박스나 CAAT 박스 같은 짧은 국소 서열 motif(특정 생물학적 기능과 관련되거나 반복적으로 관찰되는 서열 패턴)를 학습하고 중간 층은 이 motif를 여러 motif로 이루어진 조절 모듈(regulatory module)로 조합하며 더 깊은 층은 맥락 의존적 서열 문법(sequence grammar)을 포착하고 최종 층은 세포 유형 특이적 인핸서 활성을 예측합니다. 신경망이 수작업 feature engineering(특성 설계) 없이 가공되지 않은 서열이나 분자 입력으로부터 이러한 계층적 표현을 직접 학습하므로(**그림1-4c**) 딥러닝은 고차원(high-dimensional) 유전체 데이터에도 효과적으로 적용할 수 있습니다.

![사람이 정한 규칙, 레이블이 있는 변이로 학습한 가중치, DNA를 읽는 신경망의 층](../assets/figures/ch01_fig04_rules_weights_layers.png)

**그림 1-4. 규칙, 학습한 가중치, 학습한 층.** (a) 사람이 직접 정한 두 규칙입니다. 하나는 −25 위치의 TATA 박스이고 다른 하나는 60%를 넘는 GC 함량입니다. (b) 학습 전후 세 특성의 가중치와 이 가중치로 계산한 변이의 점수입니다. 학습 전에는 가중치가 무작위여서 두 집단이 섞여 있습니다. 변이와 가중치는 시뮬레이션한 값입니다. (c) 신경망은 맨 아래의 DNA 서열을 읽습니다. 앞쪽 층은 짧은 motif에 반응하고 뒤쪽 층은 더 긴 DNA 구간에서 motif를 조합하며 마지막 층은 세포 유형마다 인핸서 활성을 예측합니다. 색을 채운 원은 이 서열에 반응한 뉴런입니다. 활성 값은 예시입니다.

### 유전체 도구의 분류

대표적인 유전체 도구가 가공되지 않은 생물학적 입력을 예측으로 변환하는 방식을 비교하면 고전 알고리즘, 기호 기반 규칙, 표 형식 데이터 기반 머신러닝(tabular machine learning), end-to-end 딥러닝이 실제 분석에서 어디에 위치하는지 명확히 알 수 있습니다(**그림1-3b**; **표1-1**).

**표 1-1. 대표적인 유전체 계산 도구의 분류.**

| 도구 | 범주 | 분류 근거 |
|------|----------|-------------------------|
| BLAST | 고전 알고리즘(AI/ML 외부) | 사람이 직접 프로그래밍한 명시적 seed-and-extend 점수화 휴리스틱 |
| ACMG/AMP 규칙 해석기(예: InterVar) | 규칙 기반 AI(ML 아님) | 임상 가이드라인을 구현한 구조화된 기호 기반 의사결정 규칙 |
| Random Forest 분류기 | ML(DL 아님) | 신경망 층 없이 레이블이 부여된 학습 데이터로부터 의사결정 트리(decision tree)를 학습 |
| AlphaFold | DL | 구조적 표현을 직접 학습하는 다층 신경망 |

---

## AI 추론에서의 상관관계와 인과관계

AI 모델은 관찰 데이터(observational data)로부터 통계적 연관성(statistical association)을 학습합니다. 따라서 상관관계(correlation)에서 진정한 원인과 결과, 즉 인과관계(causation)를 가려내는 일인 **인과 추론**(causal inference)의 핵심 과제는 명시적인 구조적 가정과 실험 설계를 필요로 합니다. RNA 시퀀싱에서 유전자 X(Gene X)의 발현이 질환 Y(Disease Y)의 중증도와 강한 상관관계(*r* = 0.85, *p* < 0.001)를 보인다고 가정해 봅시다. 관찰 상관관계만으로는 유전자 X 발현과 질환 Y가 통계적으로 연관되어 있다는 결론만 정당합니다. 유전자 X가 질환 Y를 유발한다거나 유전자 X를 억제하면 병이 치료된다고 단정하는 것은 데이터가 뒷받침하는 범위를 넘어섭니다. 측정되지 않은 상위 요인이 예측 변수와 결과를 동시에 이끄는 **교란**(confounding)을 포함해 서로 다른 네 가지 인과 구조(causal structure)가 완전히 똑같은 통계적 상관관계를 만들어 내면서도 전혀 다른 개입(intervention) 전략을 요구하기 때문입니다(**그림1-5a**; **표1-2**).

**표 1-2. 유전자 X와 질환 Y 사이에 동일한 관찰 상관관계를 만드는 네 가지 인과 구조.**

| 인과 구조 | 기저 생물학 | 적절한 개입 |
|------------------|--------------------|--------------------------|
| 유전자 X → 질환 Y | 유전자 X가 병리를 직접 유발함 | 유전자 X를 치료 표적으로 삼음 |
| 질환 Y → 유전자 X | 질환의 병리 과정이 유전자 X 발현을 유도함 | 기저 질환 기전을 치료함 |
| 염증 → 유전자 X와 질환 Y | 공유된 상위 교란 요인(confounder)이 둘 다 이끎 | 염증을 표적으로 삼음 |
| 환경적 노출 → 유전자 X와 질환 Y | 공유된 외부 요인이 둘 다 이끎 | 환경적 노출을 조절함 |

네 가지 인과 도표 모두 관찰 데이터에서 완전히 같은 산점도(scatter plot)를 만들어 낼 수 있으므로 관찰 데이터에만 의존하는 예측 모델만으로는 이들을 구별할 수 없습니다. 리처드 매클리스(Richard McElreath)가 *Statistical Rethinking*에서 요약했듯 *"데이터의 원인은 데이터만으로는 추출할 수 없습니다."*

![같은 상관관계, 네 가지 인과 구조, 두 구조에서 CRISPR로 자른 결과](../assets/figures/ch01_fig05_same_correlation.png)

**그림 1-5. 상관관계는 하나, 원인은 여럿.** (a) 시뮬레이션한 환자 28명의 유전자 X 발현과 질환 Y 중증도, 그리고 이 상관관계를 만들 수 있는 표 1-2의 네 가지 인과 구조입니다. (b) CRISPR로 유전자 X를 자릅니다. 왼쪽은 유전자 X가 질환의 원인이므로 손상된 세포(빨간색)가 대부분 사라집니다. 오른쪽은 염증이 둘 다 일으킵니다. 유전자 X를 자르면 염증에서 유전자 X로 가는 화살표만 끊기고 손상은 그대로 남습니다.

<iframe src="../assets/animations/same-correlation.html?v=2" title="세 가지 원인이 같은 상관관계를 만들지만 유전자 X를 knockout했을 때 반응하는 것은 단 하나뿐입니다" loading="lazy" style="display:block;width:100%;height:562px;margin:1.5em 0 1em;border:0">

![세 가지 원인이 같은 상관관계를 만들지만 유전자 X를 knockout했을 때 반응하는 것은 단 하나뿐입니다](../assets/animations/same-correlation.png)

</iframe>

이 애니메이션은 모의 환자 28명의 조직에서 유전자 X의 mRNA와 손상된 세포 수를 셉니다. 그런 다음 **표1-2**의 시나리오 중 세 가지를 재생합니다. 즉 유전자 X가 세포를 손상시키는 경우, 세포 손상으로 인해 유전자 X의 발현이 활성화되는 경우, 염증이 둘 다 일으키는 경우입니다. 세 경우 모두 똑같은 조직 상태와 똑같은 산점도로 끝나므로 산점도만으로는 서로 구별할 수 없습니다. CRISPR로 유전자 X를 절단했을 때 유전자 X가 원인인 경우에만 세포 손상이 줄어들면서 비로소 세 시나리오가 구분됩니다(**그림1-5b**).

### 인과관계 규명을 위한 분자 실험

제안한 기전(mechanism)을 검증하는 한 가지 방법은 대조군을 둔 교란 실험(perturbation experiment)으로 단백질의 활성을 바꿨을 때 세포의 반응이 달라지는지 확인하는 것입니다. 첫째, 연구자는 후보 인자에 직접 개입합니다. 유전자 기능을 제거하거나 억제하는 표적 genome 또는 전사 perturbation인 **CRISPR knockout 또는 knockdown**, 단백질 활성을 직접 차단하는 저분자 약물(small-molecule drug)을 이용한 **활성 억제**(small-molecule drug inhibition), 특정 표현형을 일으키기에 충분한지 시험하기 위해 유전자 발현을 높이는 **과발현**(overexpression) 등을 적용해 관련 세포 유형, 발달 단계, 환경에서 표현형이 예측한 방향으로 변하는지 측정합니다. 둘째, 생화학적 분석 실험, 이미징, 시퀀싱으로 분자 중간 단계(molecular intermediates)를 확인해 perturbation의 대상이 된 유전자의 산물이 실제로 예측된 표적에 결합하거나 기대된 신호 전달 cascade(signaling cascade)를 활성화하는지 검증합니다. 오늘날 대규모 perturbation 실험 데이터 자원은 계산적 순위 선정과 인과 검증을 직접 연결합니다. KOLF2.1J 인간 유도만능줄기세포(induced pluripotent stem cell)에서 구축된 genome 규모의 CRISPRi(CRISPR interference) Perturb-seq 아틀라스는 필터링을 거친 250만 개 이상의 단일세포에서 세포당 고유 분자 식별자(unique molecular identifier, UMI) 중앙값 5,000개를 초과하는 깊이로 11,692개 유전자를 표적화해 유전자별 perturbation에 따른 전사체 재편(transcriptional remodeling) 분석과 세포 fitness 스크리닝을 결합했습니다([Nourreddine et al. 2026](https://doi.org/10.1038/s41587-026-03199-w)). 같은 유전자에 대해 AI 모델은 세포가 어떻게 반응할지 예측하고 실험군과 대조군의 반응 차이는 해당 세포계에서 측정한 효과를 나타냅니다.

---

## 경로 도표로서의 인과 모델

생물학자는 전사인자 활성에서 인핸서 활성화, 유전자 발현, 단백질 양(protein abundance)을 거쳐 개체 표현형으로 이어지는 방향성 분자 단계를 추적하면서 경로 도표(pathway diagram)와 신호 전달 cascade라는 이름으로 인과 모델을 일상적으로 구성합니다. 각 방향 화살표는 하나의 인과 단계를 나타냅니다. 전사인자 활성은 단백질 양과 상관관계를 보이지만 실제로는 인핸서 활성화와 전사를 거쳐 간접적으로 단백질 양에 영향을 미칩니다. 따라서 특정 노드가 하위(downstream) 표현형을 실제로 이끄는지 확인하려면 bulk RNA-seq의 관찰 상관관계만으로는 직접 효과를 분리할 수 없으므로 CRISPR 편집이나 dominant-negative construct(정상 유전자 산물의 기능을 방해하는 변이 산물을 발현하도록 설계한 construct) 같은 방법으로 그 인자에 직접 perturbation을 가해야 합니다. 통계학과 컴퓨터 과학에서는 방향 화살표가 순환 피드백 없이 인과 연결을 나타내는 경로 도표를 **방향성 비순환 그래프**(directed acyclic graph, DAG)로 공식화합니다. 표적 실험 perturbation(`do`-intervention)은 개입 대상 노드로 들어오는 화살표를 끊어 효과가 오직 하위 방향으로만 전파되게 함으로써 5단계 전사인자 신호 전달 cascade와 교란이 존재하는 유전자 X–염증 시스템을 명확히 구분합니다.

<iframe src="../assets/interactive/ch01-causal-cascade.html" title="인터랙티브 인과 경로 cascade 및 교란 요인 개입 시뮬레이터" loading="lazy" style="display:block;width:100%;height:527px;margin:1.5em 0 1em;border:0">

![인핸서 perturbation 이후 상위 단계는 안정적으로 유지되고 하위 단계만 감소하는 모습을 보여 주는 인터랙티브 인과 경로 cascade](../assets/interactive/ch01-causal-cascade.png)

</iframe>

전사인자 신호 전달 cascade의 어느 노드에든 `do`-intervention을 가하면 해당 노드로 들어오는 조절 간선(edge)이 끊겨 상위(upstream) 조절자는 변하지 않는 반면 downstream 단계의 분자적 활성이나 발현 수준은 감소합니다. 반면 교란이 있는 염증 시스템에서는 유전자 X를 knockout해도 염증에서 유전자 X로 들어오는 화살표만 끊길 뿐 상위 염증이 여전히 병리를 직접 이끌기 때문에 질환 Y는 변하지 않습니다.

모델 출력을 해석하기 전에 가설적 DAG를 먼저 그려 보면 어떤 교란 경로(confounding path)가 존재하는지, 그리고 어떤 perturbation이 기전을 깔끔하게 검증하는지 분명해져 계산 기반의 후보 변이 우선순위화(variant triage; **그림1-1**)가 교란 상황에서의 인과 검증(**그림1-5b**)과 직접 이어집니다.

---

## 기전 가설과 통계적 유의성

기초 통계학 강좌는 효과가 0과 다르다는 근거를 확인하기 위해 *p* < 0.05의 통계적 유의성(statistical significance)을 얻는 귀무가설 유의성 검정(null-hypothesis significance testing)에 초점을 맞추는 경우가 많습니다. 그러나 유전체 발견은 더 날카로운 질문, 즉 어떤 생물학적 기전이 표현형을 설명하는지를 묻습니다. 제2형 당뇨병 GWAS에서 연관 변이 200개가 밝혀졌다고 가정해 봅시다. 귀무가설을 기각하면 각 locus에서의 통계적 연관성은 확립되지만 특정 변이가 전사인자 결합 부위(binding site)를 망가뜨리는지, 인핸서를 약화시키는지, 스플라이싱(splicing)을 바꾸는지, 암호화된 단백질 도메인(coding domain)의 구조적 안정성을 저해하는지 밝히려면 경쟁하는 기전 가설들을 비교 평가해야 합니다(**그림1-6**). 시동이 걸리지 않는 자동차를 점검하는 정비사가 방전된 배터리, 시동 모터, 연료 펌프 같은 구체적 고장 가설을 비교하듯 유전체 연구자는 AI 예측을 활용해 후보 분자 기전을 세우고 순위를 매깁니다. 서열 모델이 어떤 변이에 95% 병원성 점수를 부여했다면 의미 있는 후속 조치는 motif 소실, 스플라이스 확률(splice probability) 변화, 구조 불안정화(structural destabilization)와 같은 분자 특성 가운데 무엇이 그 점수를 이끌었는지 확인하고 경쟁 가설들을 판별할 표적 검증 실험(assay)을 설계하는 것입니다.

![한 유전자 주변의 GWAS 신호와 변이가 작용할 수 있는 네 가지 기전](../assets/figures/ch01_fig06_one_signal_four_mechanisms.png)

**그림 1-6. 연관 신호 하나와 네 가지 기전.** (a) 한 유전자 주변에서 시뮬레이션한 GWAS 신호입니다. 원 하나가 변이 하나이고 가로 점선은 유의성 기준입니다. 빨간색 변이 4개는 통계적 근거가 비슷하지만 유전자 안팎의 서로 다른 곳에 있습니다. (b) 결합 부위의 변이 때문에 전사인자가 DNA에 붙지 못합니다. (c) 인핸서(노란색)의 변이가 유전자의 활성을 낮춥니다. (d) 엑손 바로 앞의 변이 때문에 스플라이싱에서 그 엑손이 빠집니다. (e) 코딩 엑손의 변이가 단백질 도메인을 불안정하게 만듭니다. 기전마다 필요한 실험이 다릅니다.

---

## 유전체학의 대표적 응용 사례

### 단백질 구조 예측

AlphaFold 2는 몇 시간 만에 3차원 단백질 구조 예측에서 실험 수준에 가까운 정확도에 도달해 CASP14(14th Critical Assessment of protein Structure Prediction)에서 중앙값 주쇄(backbone) r.m.s.d.₉₅(root-mean-square deviation) 0.96 Å를 기록했으며 이는 차순위 방법의 2.8 Å과 큰 차이를 보였습니다([Jumper et al. 2021](https://doi.org/10.1038/s41586-021-03819-2); **그림1-7a**). 뒤이어 AlphaFold 3는 Evoformer와 구조 모듈을 48블록 Pairformer와 원자 수준 확산(diffusion) 아키텍처로 교체해 단백질, DNA, RNA, 저분자 리간드(ligand), 이온, 변형된 잔기(modified residues), 당사슬(glycan)을 통합 모델링했으며 428개 표적으로 구성된 PoseBusters v.1 벤치마크에서 AutoDock Vina(*p* = 2.27 × 10⁻¹³)와 RoseTTAFold All-Atom(*p* = 4.45 × 10⁻²⁵)을 능가했습니다([Abramson et al. 2024](https://doi.org/10.1038/s41586-024-07487-w)). AlphaFold Protein Structure Database를 통해 현재 2억 1,400만 개 이상의 예측 구조가 전 세계 연구자에게 무료로 공개되어 있습니다([Váradi et al. 2024](https://doi.org/10.1093/nar/gkad1011)).

### 변이 검출과 해석

DeepVariant는 변이 검출(variant calling)을 sequencing read pileup(특정 genome 위치에 정렬된 여러 sequencing read를 겹쳐 나타낸 데이터)에 대한 이미지 분류 문제로 재구성해 PrecisionFDA Truth Challenge NA24385 벤치마크에서 genome당 총 검출 오류를 절반 이상 줄여 차순위 variant caller의 9,531개 오류 대비 4,652개 오류를 기록했고 SNP(single-nucleotide polymorphism) F1 score = 99.95%, indel(삽입 및 결실, insertion and deletion) F1 score = 98.98%를 달성했습니다([Poplin et al. 2018](https://doi.org/10.1038/nbt.4235); **그림1-7b**). 코딩 영역의 missense variant(아미노산 서열을 바꾸는 변이) 해석에서는 AlphaMissense가 ClinVar 병원성 레이블로 학습하지 않고 AlphaFold 구조 사전학습(pretraining)과 multiple sequence alignment (MSA, 여러 종의 서열을 함께 정렬한 데이터) 언어 모델링을 결합해 임상 병원성 레이블을 모델 학습과 평가에 중복 사용하면서 생길 수 있는 순환성(clinical label circularity)을 줄이면서도 18,924개 변이에 대한 변이 수준 ClinVar ROC 곡선 아래 면적(area under the receiver operating characteristic curve, AUROC) 0.940과 612개 유전자에 대한 유전자별 AUROC 0.950을 달성했습니다([Cheng et al. 2023](https://doi.org/10.1126/science.adg7492)). 비코딩 DNA에서는 DeepSEA([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547))와 Basenji([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)) 같은 convolutional neural network (CNN) 기반 모델과 뒤이어 등장한 트랜스포머(Transformer) 기반 Enformer([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x))가 서열로부터 직접 chromatin accessibility, 히스톤 표지(histone marks), 유전자 발현을 예측합니다. 특히 Enformer는 196,608 bp 입력을 받아 전사 개시 부위(transcription start site)에서 약 100 kb 떨어진 조절 상호작용까지 통합합니다(**그림1-7c**).

![AlphaFold 2와 DeepVariant의 오차를 차순위 방법과 비교한 그림과 Enformer의 입력 길이](../assets/figures/ch01_fig07_landmark_models.png)

**그림 1-7. 대표적인 모델 세 가지.** (a) CASP14의 주쇄 오차 중앙값(r.m.s.d.₉₅)을 실험 구조와 예측 구조의 주쇄 사이 거리로 비율에 맞춰 그렸습니다. 실제 예측에서는 사슬의 위치마다 오차가 다릅니다. (b) DeepVariant는 겹쳐 놓은 시퀀싱 리드를 이미지로 읽습니다. 사각형 하나는 PrecisionFDA NA24385 벤치마크의 오류 100개입니다. 위는 DeepVariant, 아래는 차순위 variant caller입니다. (c) Enformer는 196,608염기를 한 번에 읽으므로 전사 개시 부위 양쪽으로 약 100 kb 안에 있는 인핸서까지 활용할 수 있습니다. 인핸서의 위치는 예시입니다.

### 단일세포 파운데이션 모델

단일세포 **파운데이션 모델**(foundation model)은 학습된 표현이 다양한 downstream task(사전학습 모델을 활용하는 후속 분석 과제)에 전이되도록 대규모 생물학적 데이터 모음에서 자기지도 학습(self-supervised learning)으로 사전학습된 대규모 신경망 모델이며 수천만 개 세포에 걸친 세포 상태(cell state)와 유전자 조절 프로그램을 포착합니다. Geneformer는 염색질 및 네트워크 생물학의 전이 학습(transfer learning)을 지원하기 위해 561개 데이터셋을 아우르는 Genecorpus-30M(2,990만 개 단일세포)으로 사전학습되었으며([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)) scGPT는 CELLxGENE의 인간 세포 3,300만 개 이상으로 사전학습된 뒤 세포 유형 주석(cell-type annotation), 다중 배치 통합(multi-batch integration), genetic perturbation에 대한 반응 예측에 맞게 파인튜닝(fine-tuning)되었습니다([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)).

### 신약 개발과 가상 스크리닝

세균의 성장을 억제하는 물질을 예측하도록 학습한 모델을 이용해 기존 화합물 모음인 Drug Repurposing Hub에서 할리신(halicin)을 찾아냈습니다. ZINC15를 별도로 스크리닝하자 다른 항균 후보도 나왔습니다. 실험실 검증은 시험한 조건에서의 활성을 확인해 줍니다([Stokes et al. 2020](https://doi.org/10.1016/j.cell.2020.01.021)). 약물 개발에서는 간 손상 위험도 살핍니다. 사람 세포 시스템과 계산 예측은 다른 안전성 근거를 보완할 수 있습니다([Wu et al. 2026](https://doi.org/10.1126/science.aeb0045)). 2024년에 미국 FDA(식품의약국)는 약물 유발 간 손상(drug-induced liver injury)의 위험을 비교하기 위한 간 칩(liver chip)의 평가 의향서를 접수했습니다([FDA 간 칩 평가 의향서 접수](https://www.fda.gov/drugs/drug-alerts-and-statements/fdas-istand-pilot-program-accepts-submission-first-organ-chip-technology-designed-predict-human-drug)). 의향서는 여러 단계로 이루어진 심사의 시작입니다. 적격성 인정(qualification)에는 지정된 용도에 대한 추가 근거가 필요합니다([FDA ISTAND 심사 절차](https://www.fda.gov/drugs/innovative-science-and-technology-approaches-new-drugs-istand-program/innovative-science-and-technology-approaches-new-drugs-istand-program-submission-process)).

이 모든 영역에서 성공적인 AI 응용 사례는 공통된 특징을 보입니다. 방대한 학습 데이터셋, 명확하게 정의된 정량적 목표, 전수 조사가 불가능할 정도로 높은 실험 비용, 수작업 규칙으로는 풀기 어려운 복잡한 비선형 패턴, 그리고 상위 예측에 대한 엄격한 wet-lab 검증이 바로 그것입니다.

---

## 반복적 발견 루프와 가상세포

### 선형 검증과 반복적 발견 루프

고전적인 가설 주도 생물학은 관찰, 단일 가설, 실험, 평가로 이어지는 직렬 순환을 따라 수개월에서 수년에 걸쳐 소수의 의심 기전을 검증합니다. 반면 AI 기반 **능동 학습**(active learning) 루프는 모델이 가장 정보량이 큰 다음 wet-lab 실험을 선택하는 폐쇄 루프(closed loop) 실험 전략입니다. 이 전략에서는 모델이 수천 개의 가설에 동시에 점수를 매기고 과학자가 도메인 제약을 적용해 최우선 perturbation 대상 부분집합을 고르며 기대한 효과가 관찰된 후보(hit)와 효과가 관찰되지 않은 후보(miss)가 모두 모델로 되돌아가 다음 라운드를 위해 재학습됩니다.

<iframe src="../assets/interactive/ch01-discovery-workflow.html" title="선형 검증과 AI 기반 능동 학습 루프의 인터랙티브 비교" loading="lazy" style="display:block;width:100%;height:539px;margin:1.5em 0 1em;border:0">

![반복 라운드에 걸친 전통적 선형 가설 검증과 AI 기반 능동 학습 루프를 나란히 비교하는 인터랙티브 도표](../assets/interactive/ch01-discovery-workflow.png)

</iframe>

전통적인 직렬 검증과 과학자가 참여하는 능동 학습(scientist-in-the-loop active learning) 순환을 대조해 보면 폐쇄 루프 재학습이 각 실험을 개별적으로 평가할 때와 달리 연속된 perturbation 배치에 걸쳐 예측 성능의 향상(predictive gain)을 어떻게 누적하는지 알 수 있습니다.

<iframe src="../assets/animations/discovery-loop.html?v=2" title="모델이 900개 유전변이에 점수를 매기고 라운드마다 여덟 개를 세포에서 검증해 그 결과로 모델을 재학습하는 과정" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![모델이 900개 유전변이에 점수를 매기고 라운드마다 여덟 개를 세포에서 검증해 그 결과로 모델을 재학습하는 과정](../assets/animations/discovery-loop.png)

</iframe>

이 애니메이션은 모의 데이터에서 이 루프를 세 라운드 동안 실행합니다. 모델은 앞의 선형 점수 모델에서 소개한 가중합으로 후보 변이 900개에 점수를 매기고 가장 점수가 높은 여덟 개만 세포에서 검증합니다. hit와 miss가 모두 학습 데이터에 추가되어 가중치가 다시 적합되며 다음 여덟 개를 고르기 전에 900개 전체의 점수가 갱신됩니다. 이 실행에서는 세포 변화를 일으키는 변이 수가 여덟 개 중 세 개에서 여섯 개, 일곱 개로 늘어납니다.

### AI 가상세포 로드맵

최근 연구 커뮤니티의 전망 논문은 여러 종과 실험 modality(experimental modality)에 걸쳐 분자, 세포, 조직 반응을 *in silico*로 시뮬레이션하는 다중 스케일(multi-scale) 계산 시스템의 개념적 로드맵인 **AI 가상세포**(AI Virtual Cell, AIVC)를 제안했습니다([Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015); **그림1-8**). 아직 운용 가능한 범용 시뮬레이터가 아닌 커뮤니티 로드맵으로서 AIVC 개념은 실험실 검증 실험(bench assay)을 고르기 전에 예측 불확실성이 실제 예측 오차나 관측 빈도와 부합하도록 보정된(calibrated uncertainty) 상태에서 perturbation 반응을 시뮬레이션하려는 목표와 함께 해결되지 않은 핵심 과학적 공백, 특히 학습 과정에서 접하지 않은 세포 유형(unseen cell types)과 생물학적 조건에서의 perturbation 반응 예측 과제를 동시에 부각합니다. HCT116과 HEK293T 세포주에서 세포당 중앙값 16,000개 이상의 UMI로 두 개의 sgRNA(single-guide RNA)를 도입한 세포 약 800만 개를 프로파일링한 X-Atlas/Orion 같은 대규모 perturbation 데이터셋([Huang et al. 2025](https://doi.org/10.1101/2025.06.11.659105))은 이제 용량 의존적(dose-dependent) 가상세포 모델에 필요한 학습 규모를 공급하기 위해 구축되고 있습니다.

![여러 실험 modality와 종에 걸친 범용 표현을 통합하는 AI 가상세포 로드맵](../assets/figures/Bunne2024-Cell-Figure1.jpg)

**그림 1-8. AI 가상세포(AIVC) 로드맵.** 범용 표현(universal representation, UR)은 여러 실험 modality와 종에 걸친 세포 상태를 통합해(A) 예측 모델링과 *in silico* perturbation을 지원하며(B) 이는 공개 벤치마크, 해석 가능성(interpretability), 개인정보 보호 장치, 연구 커뮤니티 협력에 달려 있습니다(C). 출처: [Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015). 라이선스: CC BY 4.0.

**표1-3**은 초기 단계 가상 선별이 제약 신약 개발에서 투자를 끌어들이는 이유를 비용, 소요 기간, 스크리닝 규모가 어느 정도 차이 나는지 대략적인 규모 수준에서 비교해 보여 줍니다. 실제 비용, 소요 기간, hit 비율(hit rate)은 치료 표적과 실험 설계(assay design)에 따라 크게 달라집니다.

**표 1-3. 실제 화합물을 이용한 고처리량 스크리닝과 가상 사전 스크리닝의 대표적 규모 비교.**

| 접근법(예시적 규모 비교) | 스크리닝 화합물 수 | 예시 비용 | 예시 소요 기간 | 일반적 확보 hit 수 |
|------------------------------------------|--------------------|-------------------|-----------------------|-------------------|
| 실제 화합물을 이용한 고처리량 스크리닝(high-throughput screening) 단독 | 실제 화합물 10,000종 | 약 5,000만 달러 | 약 2년 | hit 5–10종 |
| 가상 사전 스크리닝(virtual pre-screening) + 선별된 후보에 대한 집중 검증 실험 | 가상 1억 종 → 실제 화합물 1,000종 | 약 500만 달러 | 약 6개월 | hit 20–30종 |

### 과학자가 참여하는 능동 학습

최근 실험 벤치마크는 생물학적 질문, 모델 시뮬레이션, 도메인 제약을 반영한 과학자 검토, 표적 perturbation, 재학습을 연결하는 폐쇄 루프 능동 학습이 계산 예측과 인간의 실험 설계가 결합될 때 생물학적 발견을 얼마나 가속하는지 정량화해 보여 줍니다. CRISPRi/a(CRISPR interference/activation) 유세포 분석법(flow cytometry)으로 측정한 18,000개 초과의 유전자를 대상으로 한 폐쇄 루프 벤치마크에서 Geneformer-30M-12L을 단 10–20개의 실험적 perturbation 예제만으로 파인튜닝했을 때 positive predictive value(PPV, 예측한 사례 중 실제로 해당하는 비율)가 3%에서 9%로 세 배 뛰고 AUROC는 0.63에서 0.86으로 상승했습니다([Pershad et al. 2025](https://doi.org/10.1101/2025.07.08.663754)). 마찬가지로 DiscoBAX를 활용한 베이즈 실험 설계(Bayesian experimental design)는 GeneDisco 벤치마크에서 집계한 Top-K 재현율(recall)을 무작위 선택의 29.3%에서 44.1%로 끌어올렸고 IL-2 assay에서는 58.0%, IFN-γ assay에서는 56.5%에 도달했습니다([Lyle et al. 2023](https://doi.org/10.48550/arxiv.2312.04064)). NAIAD 같은 조합형 CRISPR 능동 학습 시스템 역시 반복 선택이 단발성 스크리닝(one-shot screening)보다 우수함을 보여 주는 동시에 중요한 모델 적용의 한계(modeling boundary)를 드러냅니다. Norman perturbation 벤치마크에서 사용 가능한 학습 데이터가 10% 미만(유전자당 약 20개 관측치)일 때는 단순 선형 모델이 다층 퍼셉트론(multilayer perceptron)보다 높은 성능을 냈습니다([Qin et al. 2024](https://doi.org/10.48550/arxiv.2411.12010)). 이러한 모든 루프에서 생물학 도메인 전문성은 질문을 정의하고 실험 과정에서 발생한 artifact(실험, 측정, 데이터 처리 등 기술적 요인으로 발생한 비생물학적 신호나 왜곡)를 포착하며 기전을 검증하는 데 여전히 필수적입니다.

---

## 생물학자를 위한 실용적 AI 리터러시

### 생물학 연구자의 역량 단계

유전체 AI를 효과적으로 활용하는 역량은 공개된 예측을 비판적으로 평가하는 수준부터 새로운 아키텍처를 설계하는 수준까지 세 가지 실용적 단계로 나뉩니다(**표1-4**).

**표 1-4. 생물학 연구자를 위한 실용적 AI 역량 단계.**

| 단계 | 주요 대상 | 핵심 역량 | 일반적 투자 기간 |
|------|------------------|-------------------|--------------------|
| 기본 활용자(Consumer) | 모든 생물학자 | 공개 도구(AlphaFold, CADD, DeepVariant) 활용, 예측의 비판적 평가, 데이터셋 편향 식별 및 검증 시점 판단 | 수 시간의 집중 학습 |
| 실무 사용자(User) | 데이터 분석 중심의 생물학자 | 자체 데이터셋에 사전학습된 모델 실행, 전처리(preprocessing)와 시각화 및 분석 워크플로 관리 | 수 주간의 실습 |
| 개발자(Developer) | 계산 생물학자(computational biologist) | 기존 모델을 파인튜닝하거나 새로운 모델을 학습, 아키텍처 설계, 머신러닝 연구자와의 긴밀한 협업 | 수개월에서 수년 |

대부분의 실험 생물학자는 기본 활용자(Consumer) 단계와 실무 사용자(User) 단계에 걸쳐 활동하며 모델 예측에 대한 비판적 평가와 자체 데이터셋에 대한 사전학습 모델의 실전 적용을 병행합니다.

### AI 적용 판단 기준

딥러닝, 간결한 통계 모델, 직접 실험 가운데 무엇을 선택할지는 데이터셋 크기, 패턴 복잡도, 스크리닝 규모, 임상적 의사결정에 수반되는 위험과 영향에 따라 결정됩니다(**표1-5**).

**표 1-5. AI 모델과 고전 통계 또는 직접 실험 중 선택하기 위한 판단 기준.**

| AI에 유리한 조건 | 고전 통계나 직접 실험에 유리한 조건 |
|-----------------------------|---------------------------------------------------------------|
| 대규모 학습 데이터셋(1,000개 이상 예제) | 매우 작은 데이터셋(100개 미만 예제) |
| 고차원 비선형 패턴 | 직접적인 기전 가설 검증 |
| 비용이 크거나 시간이 오래 걸리는 실제 실험(physical assay) | 독립 검증이 부족한 고위험 임상 의사결정 |
| 대규모 스크리닝 규모(수백만 개 후보) | 표준 통계 검정으로 깔끔히 풀리는 단순 문제 |
| 관련 사전학습 모델 존재(전이 학습) | 학습 데이터와 맞지 않는 대상 집단 또는 실험 측정 방식(assay modality) |

후보 수, 레이블이 부여된 데이터셋 규모, 패턴 비선형성이라는 세 가지 구조적 질문이 유전체 과제를 통계 검정, 고전 머신러닝, 딥러닝, 전이 학습 영역으로 구분합니다.

<iframe src="../assets/interactive/ch01-when-to-use-ai.html" title="통계, 머신러닝, 딥러닝 중 적절한 방법을 고르는 인터랙티브 의사결정 안내 및 사분면 지도" loading="lazy" style="display:block;width:100%;height:503px;margin:1.5em 0 1em;border:0">

![유전체 과제의 데이터셋 규모와 패턴 복잡도를 사분면 지도로 나타내고 의사결정 트리와 나란히 배치한 인터랙티브 도구](../assets/interactive/ch01-when-to-use-ai.png)

</iframe>

대표적인 유전체 과제 12가지를 데이터셋 크기와 패턴 복잡도에 따라 배치하면 Hardy–Weinberg 검정과 GWAS 선형 모델은 고전 통계 영역에, AlphaFold와 Enformer는 대규모 딥러닝 영역에, 데이터가 부족한 희귀질환 코호트는 딥러닝 모델을 처음부터 학습하는 것보다 전이 학습이나 직접 실험이 앞서는 영역에 놓입니다.

### 흔한 실패 양상과 경험적 교훈

임상 및 유전체 머신러닝의 실제 실패 사례는 네 가지 함정에서 반복적으로 비롯됩니다. 가장 대표적인 것은 새로운 코호트에서의 정확도를 희생하면서 학습 데이터셋의 잡음이나 데이터 수집 및 처리 워크플로에서 발생한 artifact를 외워 버리는 **과적합**(overfitting), 학습 데이터가 부족한 조건(sparse regime)에서의 과도한 모델 복잡도, 학습 데이터베이스가 표적 genetic ancestry(유전적 계통)를 충분히 반영하지 못할 때 생기는 체계적 오차(systematic error)인 **집단 편향**(population bias; **그림1-9**), 그리고 관찰 데이터의 교란입니다(**표1-6**).

**표 1-6. 유전체 및 임상 머신러닝에서 반복적으로 나타나는 실패 양상.**

| 실패 양상 | 사례 | 근본 원인 | 실용적 교훈 |
|--------------|---------|------------|------------------|
| 과적합과 shortcut learning | 병원 전자의무기록(electronic health record, EHR) 패혈증 예측기 예시: 약 80%였던 학습 정확도가 외부 기관에서는 무작위 추측(random chance) 수준으로 급락 | 기저 생리학 대신 간호사의 활력징후 측정 시점 같은 임상 업무 절차에서 발생한 artifact를 활용(shortcut learning, 실제 생물학적 신호 대신 예측에 편리한 우연적이고 비본질적인 패턴을 학습하는 현상) | 서로 다른 기관과 장비에서 얻은 진정한 독립 코호트로 검증 |
| 불필요한 모델 복잡도 | 저데이터 과제 예시에서 선형 모델(약 87%)이 심층 신경망(약 85%)을 앞섬; NAIAD에서 경험적으로 확인됨(Norman perturbation 데이터의 10% 미만; [Qin et al. 2024](https://doi.org/10.48550/arxiv.2411.12010)) | 신호가 거의 선형인 학습 데이터 부족 조건에서 복잡한 모델이 과적합 | 단순한 기준 모델(baseline model)을 먼저 벤치마크하고 근거가 있을 때만 복잡도 추가 |
| 집단 편향(population bias)과 ascertainment bias | 55종의 missense variant 영향 예측기(variant effect predictor, VEP)와 14개 ancestry를 비교한 결과 임상 데이터로 학습된 예측기는 해당 ancestry의 변이가 ClinVar에 상대적으로 적게 수록된 정도와 상관되는 최대 30–34 퍼센트포인트의 ancestry 간 성능 격차(*r* = −0.92에서 −0.93)를 보인 반면 population-free 모델(인구집단별 변이 정보에 의존하지 않는 예측 모델, 예: ESM-1b, CPT-1, GEMME)은 5.7–6.9 퍼센트포인트 격차에 그침([Pathak et al. 2026](https://doi.org/10.1038/s41588-026-02873-8)); *All of Us* 코호트에서 임상적 조치가 가능한 유전자(actionable genes) 73개에 대해 알려진 P/LP(pathogenic/likely pathogenic) 변이 검출률은 유럽계 ancestry 2.13% 대 아프리카계 ancestry 1.52%(*p* < 0.00001; [Venner et al. 2024](https://doi.org/10.1038/s42003-023-05708-y)) | 기존 유전체 데이터베이스가 유럽계 ancestry를 과도하게 반영함(2016년 GWAS Catalog의 약 81%; [Popejoy & Fullerton 2016](https://doi.org/10.1038/538161a))에 따라 임상 모델이 특정 ancestry에서의 희귀성을 병원성과 혼동(ascertainment bias, 연구 대상이나 변이가 발견, 확인, 등록되는 과정에서 발생하는 선택적 편향) | 학습 데이터의 ancestry 구성을 점검하고 population-free 모델이나 여러 ancestry를 포괄하는 모델(multi-ancestry model)을 선호하며 ancestry별로 구분하여 평가한 성능(stratified performance)을 보고 |
| 교란 | 관찰 모델이 유전자 X를 질환 Y의 원인으로 지목 | 공유된 상위 염증이 유전자 X와 질환 Y를 모두 이끎 | 인과 DAG를 그리고 통제된 perturbation으로 후보를 확증 |

![GWAS 참여자의 계통, 변이 예측 모델의 계통 간 차이, 두 계통에서 찾은 알려진 변이](../assets/figures/ch01_fig09_whose_genomes.png)

**그림 1-9. 데이터가 대표하는 사람들.** (a) 2016년 GWAS Catalog에서는 참여자 100명 가운데 약 81명이 유럽계였습니다. (b) 해롭다고 예측한 변이의 비율이 14개 계통 사이에서 얼마나 다른지를 두 부류의 예측 모델에서 비교했습니다. 막대 끝의 진한 부분은 모델에 따른 범위입니다. (c) *All of Us*에서 임상적 조치가 가능한 유전자 73개에 알려진 병원성 또는 병원성 추정 변이가 있는 사람입니다. 유럽계는 2.13%, 아프리카계는 1.52%입니다. 사각형 하나가 10,000명이고 빨간 점 하나가 그런 변이가 있는 한 사람입니다.

유전체 모델링에서는 세 가지 전형적인 진단 함정이 되풀이됩니다. bulk RNA-seq의 교란, GWAS lead SNP 주변의 linkage disequilibrium (LD, 서로 다른 locus의 allele이 무작위 기대와 달리 함께 유전되는 현상), 그리고 임상 예측기의 워크플로 누출(workflow leakage)이나 학습-테스트 분할 누출(train-test split leakage)입니다.

<iframe src="../assets/interactive/ch01-causation-quiz.html" title="상관관계, 인과관계, GWAS LD, 데이터 누출(data leakage)에 관한 인터랙티브 개념 확인 퀴즈" loading="lazy" style="display:block;width:100%;height:423px;margin:1.5em 0 1em;border:0">

![상관관계, 인과관계, linkage disequilibrium, 검증 누출을 점검하는 세 문항 개념 확인 퀴즈](../assets/interactive/ch01-causation-quiz.png)

</iframe>

bulk RNA-seq의 교란, linkage disequilibrium으로 인해 GWAS lead SNP와 연관된 주변 변이들이 실제 원인 변이와 구별되지 않는 문제, 그리고 임상 코호트의 워크플로 누출 및 데이터 분할 누출(validation leakage) 같은 추론 함정을 알아보는 일은 유전체학에서 AI를 책임감 있게 쓰는 토대가 됩니다. 현대 시퀀싱과 단일세포 실험이 wet-lab에서 검증할 수 있는 속도보다 수십 배에서 수천 배 이상 빠르게 유전변이와 조절 가설을 쏟아내므로 고전 휴리스틱, 규칙 기반 해석기, 머신러닝, 심층 신경망에 걸친 계산적 우선순위화는 실험 예산을 집중하는 데 없어서는 안 됩니다(**그림1-3**; **표1-1**). 그러나 관찰 데이터 기반 예측 모델은 생물학적 기전이 아니라 통계적 상관관계를 포착할 뿐이며 인과관계를 확립하려면 명시적 인과 DAG와 함께 CRISPR knockout이나 약물 차단 같은 통제된 perturbation이 필요합니다(**그림1-5**; **표1-2**). 단백질 구조(AlphaFold 2와 3), 변이 해석(DeepVariant, AlphaMissense, Enformer), 단일세포 파운데이션 모델(Geneformer, scGPT), 가상 스크리닝을 아우르는 대표적 시스템들은 연구자가 단순한 기준 모델(baseline)을 먼저 검증하고 다양한 집단에서 워크플로에 따른 shortcut learning과 ancestry에 따른 편향(ancestry bias)을 체계적으로 점검하며 상위 계산 유망 후보(lead)를 실험으로 확증할 때 과학자 주도 반복 능동 학습 루프가 어떻게 발견을 앞당기는지 보여 줍니다(**그림1-7**; **그림1-8**; **표1-6**).
