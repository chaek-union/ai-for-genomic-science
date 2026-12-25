# 1장. 유전체 과학에 왜 인공지능이 필요한가?

사라 안(Sarah An) 박사는 심각한 골격 기형, 신경발달 지연, 대사 이상을 보이는 7세 환자의 전장 유전체 시퀀싱(whole-genome sequencing, WGS) 데이터를 들여다보고 있습니다. 부모 모두 해당 질환의 표현형을 보이지 않으므로 아이에게서 자연적으로 새로 발생한 de novo variant(부모로부터 유전되지 않고 새롭게 발생한 변이)일 가능성이 큽니다. 인간 reference genome(참조 유전체)과 비교하면 이 환자의 WGS에는 450만 개의 유전변이(genetic variant)가 들어 있으며 부모와 아이의 유전체를 함께 비교하는 trio filtering을 거치면 부모에게 없는 약 70개의 de novo variant 후보가 남습니다. CADD와 PolyPhen-2 같은 표준 병원성(pathogenicity) 점수를 적용하면 후보가 기능적 특성이 충분히 규명되지 않은 유전자의 단백질 코딩(protein-coding) 변이 3개와 추정 조절 영역(regulatory region)의 비코딩(non-coding) 변이 7개로 좁혀집니다. 후보 하나를 실험으로 검증하려면 약 2–3개월과 미화 8,000–15,000달러가 들기 때문에 10개를 모두 시험하려면 2년이 넘는 기간과 미화 100,000달러 이상이 필요하며 특히 비코딩 후보는 세포 유형 특이적(cell-type-specific) 인핸서(enhancer) 활성 측정 실험과 환자 유래 세포의 CRISPR(clustered regularly interspaced short palindromic repeats) 유전자 편집까지 요구합니다. 사흘 뒤 사라 박사는 수백만 개의 유전변이와 기능 유전체학(functional genomics) 프로파일로 학습된 AI 변이 우선순위화(variant prioritization) 모델을 사용해 10개 후보의 순위를 매겨 고신뢰도 후보(high-confidence lead) 2개에 집중합니다. 하나는 골격 발달 유전자의 단백질 코딩 변이이고 다른 하나는 발달 중인 뼈와 신경 조직에서 전사인자(transcription factor) 결합을 저해할 것으로 예측된 인핸서의 비코딩 변이입니다. 두 달 안에 기능 실험으로 비코딩 인핸서 변이가 원인 변이(causal variant)임이 확인되며 이는 계산적 우선순위화가 방대한 탐색 공간을 좁혀 실험실 검증이 가장 설득력 있는 기전 가설(mechanistic hypothesis)에 집중하도록 돕는 과정을 잘 보여 줍니다.

---

## 생물학적 과제

현대 유전체학(genomics)은 wet-lab(실제 생물학적 시료를 다루는 실험실)이 검증할 수 있는 속도보다 훨씬 빠르게 데이터와 가설 후보를 쏟아냅니다. 전장 유전체 시퀀싱은 약 30억 개 뉴클레오타이드(nucleotide)로 이루어진 인간 genome을 일상적으로 해독하며 개인마다 참조 genome assembly(reference assembly)와 비교해 300만에서 500만 개의 유전변이를 지닙니다([1000 Genomes Project Consortium 2015, Nature](https://doi.org/10.1038/nature15393)). 단일세포 RNA 시퀀싱(single-cell RNA sequencing)은 한 연구에서 수백만 개의 세포를 분석하고 후성유전체(epigenome) 분석 실험은 수백만 개의 후보 *cis*-조절 영역(candidate *cis*-regulatory region)에 걸친 chromatin accessibility(염색질이 열려 조절 인자가 접근할 수 있는 정도) 지도를 그리며 질량 분석 기반 단백체학(mass-spectrometry proteomics)은 플랫폼과 연구 설계에 따라 수천에서 수만 종의 펩타이드와 단백질을 동정하는 수백만 개의 스펙트럼을 수집합니다. 대규모 데이터셋이 늘어날수록 검증해야 할 생물학적 가설 수도 급증합니다. 전장 유전체 연관 분석(genome-wide association study, GWAS)은 복합 형질(complex trait) 하나당 수백 개의 GWAS 연관 영역(locus, genome상의 특정 위치 또는 영역)을 찾아내지만 대부분 뚜렷한 표적 유전자가 없는 비코딩 영역에 놓여 있습니다. 희귀질환 코호트(cohort)는 환자 한 명당 수십 개의 후보 변이를 내놓고 종양 시퀀싱은 중립적인 passenger 변이 사이에 소수의 driver 변이가 섞인 수백 개의 somatic mutation(체세포에서 후천적으로 발생한 서열 변화)을 밝혀내며 단일세포 및 spatial transcriptomics(조직 내 위치 정보를 보존하며 유전자 발현을 측정하는 기법) 아틀라스는 수천 가지의 세포 유형 특이적 조절 프로그램과 세포 간 신호 상호작용을 시사합니다. 방대한 규모를 넘어 생물학적 시스템의 작동 방식은 맥락에 크게 의존하며 여러 요소의 조합에 따라 달라집니다. 유전자는 상호작용 네트워크 속에서 작동하기 때문에 한 유전적 배경(genetic background), 세포 유형, 발달 단계, 환경에서는 비병원성(benign)인 변이가 다른 조건에서는 병원성을 띨 수 있습니다. 단독으로는 해가 없는 두 변이가 epistasis(서로 다른 변이의 효과가 비선형적으로 상호작용하는 현상)에 의한 상호작용을 일으켜 조합의 경우의 수가 지수적으로 늘어나고 다면발현(pleiotropy)은 하나의 유전자가 여러 표현형(phenotype)에 영향을 미치는 현상이며 다유전자성(polygenicity)은 여러 유전자가 하나의 형질에 관여하는 특성을 의미합니다. GWAS 연관 영역 500개를 하나씩 검증하려면 수십 년이 걸리므로 어떤 가설을 먼저 실험으로 검증할지 우선순위를 정하는 계산 모델이 필수적입니다.

---

## 인공지능의 계층 구조

**인공지능**(artificial intelligence, AI)은 규칙 기반 진단 시스템부터 단백질 구조 예측과 세포 유형 분류에 이르기까지 인간의 추론, 지각, 의사결정과 관련된 과제를 수행하도록 설계된 계산 기법을 포괄합니다. AI 영역 바깥에는 사람이 직접 프로그래밍한 명시적 seed-and-extend 점수화 휴리스틱(heuristic)으로 데이터베이스를 검색하는 BLAST 같은 고전 생물정보학 알고리즘이 자리합니다. AI 내부에서는 기호 기반(symbolic) 또는 규칙 기반 시스템이 도메인 기준을 구조화된 의사결정 규칙으로 구현하고 **머신러닝**(machine learning, ML)은 데이터로부터 통계적 패턴을 직접 추론하며 **딥러닝**(deep learning, DL)은 다층 신경망(neural network)을 바탕으로 계층적 특성 표현(feature representation)을 학습하는 머신러닝의 특화 분야입니다(**그림1-1a**).

### 머신러닝

머신러닝은 레이블(label)이 있거나 없는 **학습 데이터**(training data, 모델을 적합하는 데 사용하는 생물학적 예제)로부터 예측 규칙을 직접 추론합니다. 노련한 요리사가 수천 가지 요리를 맛본 끝에 적힌 레시피를 보지 않고도 맛의 불균형을 알아차리듯이 알려진 프로모터(promoter)와 배경 서열(background sequence) 수천 개로 학습된 머신러닝 분류기(classifier)는 −25 위치의 TATA 박스나 60% 이상의 GC 함량(GC content) 같은 임계값(threshold)을 사람이 일일이 코딩하지 않아도 유용한 서열 패턴을 자동으로 찾아냅니다. 진화적 보존도(evolutionary conservation), 집단 allele 빈도(allele frequency; 여기서 allele은 특정 locus에서 관찰되는 서로 다른 서열 형태를 의미함), 예측된 구조 변화라는 세 가지 수치 입력으로부터 유전변이의 기능적 영향을 예측하는 지도 학습 분류기(supervised classifier)를 생각해 봅시다. 학습은 반복적인 피드백 순환을 따릅니다. 모델은 무작위로 초기화된 내부 **매개변수**(parameter; 데이터 패턴에 맞추기 위해 학습 중 조정되는 수치 가중치와 편향항, bias)로 출발해 자신의 예측값을 정답 레이블이 부여된 변이의 실제 레이블과 비교하고 **손실 함수**(loss function)로 예측 오차를 측정한 뒤 오차를 줄이는 방향으로 매개변수를 조금씩 조정하며 예측이 안정될 때까지 이 과정을 수천 번 되풀이합니다.

> *선택 심화: 수학*
>
> 단순한 선형 모델(linear model)에서는 학습 과정에서 레이블이 부여된 예제로부터 각 특성(feature)의 수치 가중치(weight)를 자동으로 찾아냅니다.
>
> `Score = (Conservation × w₁) + (Frequency × w₂) + (StructuralChange × w₃) + bias`
>
> 양수인 `w₁`은 진화적 보존도가 높을수록 예측이 병원성 쪽으로 기운다는 뜻이며 음수인 `w₂`는 집단에서 흔한 변이일수록 비병원성(benign)일 가능성이 크다는 뜻입니다. 이러한 계수는 사람이 손으로 지정하지 않으며 모두 데이터로부터 적합됩니다.

### 딥러닝

딥러닝은 인공 뉴런(artificial neuron) 층을 여러 겹 쌓아 각 층이 앞 층에서 계산한 표현(representation)을 다시 변환하도록 구성합니다. 조절 DNA 서열에서 초기 층은 TATA 박스나 CAAT 박스 같은 짧은 국소 서열 motif(특정 생물학적 기능과 관련되거나 반복적으로 관찰되는 서열 패턴)를 학습하고 중간 층은 이 motif를 여러 motif로 이루어진 조절 모듈(regulatory module)로 조합하며 더 깊은 층은 맥락 의존적 서열 문법(sequence grammar)을 포착하고 최종 층은 세포 유형 특이적 인핸서 활성을 예측합니다. 신경망이 수작업 feature engineering(특성 설계) 없이 가공되지 않은 서열이나 분자 입력으로부터 이러한 계층적 표현을 직접 학습하므로(**그림1-1b**) 딥러닝은 고차원(high-dimensional) 유전체 데이터에도 효과적으로 적용할 수 있습니다.

### 유전체 도구의 분류

대표적인 유전체 도구가 가공되지 않은 생물학적 입력을 예측으로 변환하는 방식을 비교하면 고전 알고리즘, 기호 기반 규칙, 표 형식 데이터 기반 머신러닝(tabular machine learning), end-to-end 딥러닝이 실제 분석에서 어디에 위치하는지 명확히 알 수 있습니다(**그림1-1**; **표1-1**).

![유전체학 계산 패러다임의 개념적 계층 구조와 입력에서 출력까지의 워크플로](../assets/figures/ch01_fig01_ai_hierarchy.png)

**그림 1-1. 계산 패러다임의 개념적 계층 구조와 입력에서 출력까지의 추상화 과정.** (a) BLAST, BWA, 동적 계획법(dynamic programming) 같은 고전 알고리즘을 인공지능 바깥에 두고 인공지능 내부에서 규칙 기반 AI(InterVar, ACMG/AMP [American College of Medical Genetics and Genomics / Association for Molecular Pathology] 규칙)와 머신러닝(Random Forest, SVM [support vector machine], CADD)을 AI 내부의 동등한 계층에 배치하며 머신러닝 안에 딥러닝(DeepVariant, Enformer, Borzoi, AlphaFold, Evo 2)을 포함시키는 집합 관계입니다. (b) 수작업 규칙, 설계된 표 형식 특성, 가공되지 않은 DNA나 단백질 서열에서 직접 학습한 신경망 표현을 대조하는 병렬 입력-출력 워크플로입니다.

**표 1-1. 대표적인 유전체 계산 도구의 분류.**

| 도구 | 범주 | 분류 근거 |
|------|----------|-------------------------|
| BLAST | 고전 알고리즘(AI/ML 외부) | 사람이 직접 프로그래밍한 명시적 seed-and-extend 점수화 휴리스틱 |
| ACMG/AMP 규칙 해석기(예: InterVar) | 규칙 기반 AI(ML 아님) | 임상 가이드라인을 구현한 구조화된 기호 기반 의사결정 규칙 |
| Random Forest 분류기 | ML(DL 아님) | 신경망 층 없이 레이블이 부여된 학습 데이터로부터 의사결정 트리(decision tree)를 학습 |
| AlphaFold | DL | 구조적 표현을 직접 학습하는 다층 신경망 |

---

## AI 추론에서의 상관관계와 인과관계

AI 모델은 관찰 데이터(observational data)로부터 통계적 연관성(statistical association)을 학습합니다. 따라서 상관관계(correlation)에서 진정한 원인과 결과, 즉 인과관계(causation)를 가려내는 일인 **인과 추론**(causal inference)의 핵심 과제는 명시적인 구조적 가정과 실험 설계를 필요로 합니다. RNA 시퀀싱에서 유전자 X(Gene X)의 발현이 질병 Y(Disease Y)의 중증도와 강한 상관관계(*r* = 0.85, *p* < 0.001)를 보인다고 가정해 봅시다. 관찰 상관관계만으로는 유전자 X 발현과 질병 Y가 통계적으로 연관되어 있다는 결론만 정당합니다. 유전자 X가 질병 Y를 유발한다거나 유전자 X를 억제하면 병이 치료된다고 단정하는 것은 데이터가 뒷받침하는 범위를 넘어섭니다. 측정되지 않은 상위 요인이 예측 변수와 결과를 동시에 이끄는 **교란**(confounding)을 포함해 서로 다른 네 가지 인과 구조(causal structure)가 완전히 똑같은 통계적 상관관계를 만들어 내면서도 전혀 다른 개입(intervention) 전략을 요구하기 때문입니다(**표1-2**).

**표 1-2. 유전자 X와 질병 Y 사이에 동일한 관찰 상관관계를 만드는 네 가지 인과 구조.**

| 인과 구조 | 기저 생물학 | 적절한 개입 |
|------------------|--------------------|--------------------------|
| 유전자 X → 질병 Y | 유전자 X가 병리를 직접 유발함 | 유전자 X를 치료 표적으로 삼음 |
| 질병 Y → 유전자 X | 질병 병리가 유전자 X 발현을 유도함 | 기저 질병 기전을 치료함 |
| 염증 → 유전자 X와 질병 Y | 공유된 상위 교란 요인(confounder)이 둘 다 이끎 | 염증을 표적으로 삼음 |
| 환경적 노출 → 유전자 X와 질병 Y | 공유된 외부 요인이 둘 다 이끎 | 환경적 노출을 조절함 |

네 가지 인과 도표 모두 관찰 데이터에서 완전히 같은 산점도(scatter plot)를 만들어 낼 수 있으므로 관찰 데이터에만 의존하는 예측 모델만으로는 이들을 구별할 수 없습니다. 리처드 매클리스(Richard McElreath)가 *Statistical Rethinking*에서 요약했듯 *"데이터의 원인은 데이터만으로는 추출할 수 없습니다."*

<iframe src="../assets/animations/same-correlation.html" title="세 가지 원인이 같은 상관관계를 만들지만 유전자 X를 knockout했을 때 반응하는 것은 단 하나뿐입니다" loading="lazy" style="display:block;width:100%;height:570px;margin:1.5em 0 1em;border:0">

![세 가지 원인이 같은 상관관계를 만들지만 유전자 X를 knockout했을 때 반응하는 것은 단 하나뿐입니다](../assets/animations/same-correlation.png)

</iframe>

이 애니메이션은 모의 환자 28명의 조직에서 유전자 X의 mRNA와 손상된 세포 수를 셉니다. 그런 다음 **표1-2**의 시나리오 중 세 가지를 재생합니다. 즉 유전자 X가 세포를 손상시키는 경우, 세포 손상으로 인해 유전자 X의 발현이 활성화되는 경우, 염증이 둘 다 일으키는 경우입니다. 세 경우 모두 똑같은 조직 상태와 똑같은 산점도로 끝나므로 산점도만으로는 서로 구별할 수 없습니다. CRISPR로 유전자 X를 절단했을 때 유전자 X가 원인인 경우에만 세포 손상이 줄어들면서 비로소 세 시나리오가 구분됩니다.

### 인과관계 규명을 위한 분자 실험

인과관계를 확립하려면 통제된 실험적 perturbation(유전자 발현이나 단백질 활성 등 생물학적 시스템의 특정 요소를 의도적으로 변화시키는 조작)과 기전 검증을 결합해야 합니다. 첫째, 연구자는 후보 인자에 직접 개입합니다. 유전자 기능을 제거하거나 억제하는 표적 genome 또는 전사 perturbation인 **CRISPR knockout 또는 knockdown**, 단백질 활성을 직접 차단하는 저분자 약물(small-molecule drug)을 이용한 **활성 억제**(small-molecule drug inhibition), 특정 표현형을 일으키기에 충분한지 시험하기 위해 유전자 발현을 높이는 **과발현**(overexpression) 등을 적용해 관련 세포 유형, 발달 단계, 환경에서 표현형이 예측한 방향으로 변하는지 측정합니다. 둘째, 생화학적 분석 실험, 이미징, 시퀀싱으로 분자 중간 단계(molecular intermediates)를 확인해 perturbation의 대상이 된 유전자의 산물이 실제로 예측된 표적에 결합하거나 기대된 신호 전달 cascade(signaling cascade)를 활성화하는지 검증합니다. 오늘날 대규모 perturbation 실험 데이터 자원은 계산적 순위 선정과 인과 검증을 직접 연결합니다. KOLF2.1J 인간 유도만능줄기세포(induced pluripotent stem cell)에서 구축된 genome 규모의 CRISPRi(CRISPR interference) Perturb-seq 아틀라스는 필터링을 거친 250만 개 이상의 단일세포에서 세포당 고유 분자 식별자(unique molecular identifier, UMI) 중앙값 5,000개를 초과하는 깊이로 11,692개 유전자를 표적화해 유전자별 perturbation에 따른 전사체 재편(transcriptional remodeling) 분석과 세포 fitness 스크리닝을 결합했습니다([Nourreddine et al. 2026, Nature Biotechnology](https://doi.org/10.1038/s41587-026-03199-w)). 이러한 역할 분담 속에서 AI 모델은 1,000개의 후보 유전자 가운데 어느 부분집합에 먼저 perturbation을 가할지 우선순위를 정하고 분자 수준의 perturbation 실험은 실제 인과 효과를 확증합니다.

---

## 경로 도표로서의 인과 모델

생물학자는 전사인자 활성에서 인핸서 활성화, 유전자 발현, 단백질 양(protein abundance)을 거쳐 개체 표현형으로 이어지는 방향성 분자 단계를 추적하면서 경로 도표(pathway diagram)와 신호 전달 cascade라는 이름으로 인과 모델을 일상적으로 구성합니다. 각 방향 화살표는 하나의 인과 단계를 나타냅니다. 전사인자 활성은 단백질 양과 상관관계를 보이지만 실제로는 인핸서 활성화와 전사를 거쳐 간접적으로 단백질 양에 영향을 미칩니다. 따라서 특정 노드가 하위(downstream) 표현형을 실제로 이끄는지 확인하려면 bulk RNA-seq의 관찰 상관관계만으로는 직접 효과를 분리할 수 없으므로 CRISPR 편집이나 dominant-negative construct(정상 유전자 산물의 기능을 방해하는 변이 산물을 발현하도록 설계한 construct) 같은 방법으로 그 인자에 직접 perturbation을 가해야 합니다. 통계학과 컴퓨터 과학에서는 방향 화살표가 순환 피드백 없이 인과 연결을 나타내는 경로 도표를 **방향성 비순환 그래프**(directed acyclic graph, DAG)로 공식화합니다. 표적 실험 perturbation(`do`-intervention)은 개입 대상 노드로 들어오는 화살표를 끊어 효과가 오직 하위 방향으로만 전파되게 함으로써 5단계 전사인자 신호 전달 cascade와 교란이 존재하는 유전자 X–염증 시스템을 명확히 구분합니다.

<iframe src="../assets/interactive/ch01-causal-cascade.html" title="인터랙티브 인과 경로 cascade 및 교란 요인 개입 시뮬레이터" loading="lazy" style="display:block;width:100%;height:527px;margin:1.5em 0 1em;border:0">

![인핸서 perturbation 이후 상위 단계는 안정적으로 유지되고 하위 단계만 감소하는 모습을 보여 주는 인터랙티브 인과 경로 cascade](../assets/interactive/ch01-causal-cascade.png)

</iframe>

전사인자 신호 전달 cascade의 어느 노드에든 `do`-intervention을 가하면 해당 노드로 들어오는 조절 간선(edge)이 끊겨 상위(upstream) 조절자는 변하지 않는 반면 downstream 단계의 분자적 활성이나 발현 수준은 감소합니다. 반면 교란이 있는 염증 시스템에서는 유전자 X를 knockout해도 염증에서 유전자 X로 들어오는 화살표만 끊길 뿐 상위 염증이 여전히 병리를 직접 이끌기 때문에 질병 Y는 변하지 않습니다.

모델 출력을 해석하기 전에 가설적 DAG를 먼저 그려 보면 어떤 교란 경로(confounding path)가 존재하는지, 그리고 어떤 perturbation이 기전을 깔끔하게 검증하는지 분명해져 계산 기반의 후보 변이 우선순위화(variant triage; **그림1-2a**)가 교란 상황에서의 인과 검증(**그림1-2b**)과 직접 이어집니다.

![희귀질환 후보 변이 우선순위화 과정과 인과 개입 DAG](../assets/figures/ch01_fig02_discovery_causal_dag.png)

**그림 1-2. AI 기반 후보 변이 우선순위화와 교란 상황에서의 인과 검증의 연결.** (a) genome 전체의 450만 개 변이에서 약 70개의 de novo variant 후보와 10개의 필터링된 변이(단백질 코딩 3개, 비코딩 7개), 그리고 AI가 우선순위화한 유망 후보(lead) 2개(단백질 코딩 1개, 비코딩 인핸서 1개)를 거쳐 CRISPR로 검증된 원인 인핸서 변이 1개에 이르는 5단계 희귀질환 trio WGS 후보 변이 단계적 선별 과정입니다. (b) 관찰 상관관계(*r* = 0.85)는 직접 인과(유전자 X에서 질병 Y로)와 공유된 상위 교란 요인(염증이 유전자 X와 질병 Y를 모두 이끄는 경우)을 구분하지 못하지만 실험적 CRISPR 개입인 `do(Gene X)`는 유전자 X로 들어오는 교란 간선만 끊어 하위 인과 경로를 직접 검증할 수 있게 합니다.

---

## 기전 가설과 통계적 유의성

기초 통계학 강좌는 효과가 0과 다르다는 근거를 확인하기 위해 *p* < 0.05의 통계적 유의성(statistical significance)을 얻는 귀무가설 유의성 검정(null-hypothesis significance testing)에 초점을 맞추는 경우가 많습니다. 그러나 유전체 발견은 더 날카로운 질문, 즉 어떤 생물학적 기전이 표현형을 설명하는지를 묻습니다. 제2형 당뇨병 GWAS에서 연관 변이 200개가 밝혀졌다고 가정해 봅시다. 귀무가설을 기각하면 각 locus에서의 통계적 연관성은 확립되지만 특정 변이가 전사인자 결합 부위(binding site)를 망가뜨리는지, 인핸서를 약화시키는지, 스플라이싱(splicing)을 바꾸는지, 암호화된 단백질 도메인(coding domain)의 구조적 안정성을 저해하는지 밝히려면 경쟁하는 기전 가설들을 비교 평가해야 합니다. 시동이 걸리지 않는 자동차를 점검하는 정비사가 방전된 배터리, 시동 모터, 연료 펌프 같은 구체적 고장 가설을 비교하듯 유전체 연구자는 AI 예측을 활용해 후보 분자 기전을 세우고 순위를 매깁니다. 서열 모델이 어떤 변이에 95% 병원성 점수를 부여했다면 의미 있는 후속 조치는 motif 소실, 스플라이스 확률(splice probability) 변화, 구조 불안정화(structural destabilization)와 같은 분자 특성 가운데 무엇이 그 점수를 이끌었는지 확인하고 경쟁 가설들을 판별할 표적 검증 실험(assay)을 설계하는 것입니다.

---

## 유전체학의 대표적 응용 사례

### 단백질 구조 예측

AlphaFold 2는 몇 시간 만에 3차원 단백질 구조 예측에서 실험 수준에 가까운 정확도에 도달해 CASP14(14th Critical Assessment of protein Structure Prediction)에서 중앙값 주쇄(backbone) r.m.s.d.₉₅(root-mean-square deviation) 0.96 Å를 기록했으며 이는 차순위 방법의 2.8 Å과 큰 차이를 보였습니다([Jumper et al. 2021, Nature](https://doi.org/10.1038/s41586-021-03819-2)). 뒤이어 AlphaFold 3는 Evoformer와 구조 모듈을 48블록 Pairformer와 원자 수준 확산(diffusion) 아키텍처로 교체해 단백질, DNA, RNA, 저분자 리간드(ligand), 이온, 변형된 잔기(modified residues), 당사슬(glycan)을 통합 모델링했으며 428개 표적으로 구성된 PoseBusters v.1 벤치마크에서 AutoDock Vina(*p* = 2.27 × 10⁻¹³)와 RoseTTAFold All-Atom(*p* = 4.45 × 10⁻²⁵)을 능가했습니다([Abramson et al. 2024, Nature](https://doi.org/10.1038/s41586-024-07487-w)). AlphaFold Protein Structure Database를 통해 현재 2억 1,400만 개 이상의 예측 구조가 전 세계 연구자에게 무료로 공개되어 있습니다([Váradi et al. 2024, Nucleic Acids Research](https://doi.org/10.1093/nar/gkad1011)).

### 변이 검출과 해석

DeepVariant는 변이 검출(variant calling)을 sequencing read pileup(특정 genome 위치에 정렬된 여러 sequencing read를 겹쳐 나타낸 데이터)에 대한 이미지 분류 문제로 재구성해 PrecisionFDA Truth Challenge NA24385 벤치마크에서 genome당 총 검출 오류를 절반 이상 줄여 차순위 variant caller의 9,531개 오류 대비 4,652개 오류를 기록했고 SNP(single-nucleotide polymorphism) F1 score = 99.95%, indel(삽입 및 결실, insertion and deletion) F1 score = 98.98%를 달성했습니다([Poplin et al. 2018, Nature Biotechnology](https://doi.org/10.1038/nbt.4235)). 코딩 영역의 missense variant(아미노산 서열을 바꾸는 변이) 해석에서는 AlphaMissense가 ClinVar 병원성 레이블로 학습하지 않고 AlphaFold 구조 사전학습(pretraining)과 multiple sequence alignment (MSA, 여러 종의 서열을 함께 정렬한 데이터) 언어 모델링을 결합해 임상 병원성 레이블을 모델 학습과 평가에 중복 사용하면서 생길 수 있는 순환성(clinical label circularity)을 피하면서도 18,924개 변이에 대한 변이 수준 ClinVar ROC 곡선 아래 면적(area under the receiver operating characteristic curve, AUROC) 0.940과 612개 유전자에 대한 유전자별 AUROC 0.950을 달성했습니다([Cheng et al. 2023, Science](https://doi.org/10.1126/science.adg7492)). 비코딩 DNA에서는 DeepSEA([Zhou & Troyanskaya 2015, Nature Methods](https://doi.org/10.1038/nmeth.3547))와 Basenji([Kelley et al. 2018, Genome Research](https://doi.org/10.1101/gr.227819.117)) 같은 convolutional neural network (CNN) 기반 모델과 뒤이어 등장한 트랜스포머(Transformer) 기반 Enformer([Avsec et al. 2021, Nature Methods](https://doi.org/10.1038/s41592-021-01252-x))가 서열로부터 직접 chromatin accessibility, 히스톤 표지(histone marks), 유전자 발현을 예측합니다. 특히 Enformer는 196,608 bp 입력을 받아 전사 개시 부위(transcription start site)에서 약 100 kb 떨어진 조절 상호작용까지 통합합니다.

### 단일세포 파운데이션 모델

단일세포 **파운데이션 모델**(foundation model)은 학습된 표현이 다양한 downstream task(사전학습 모델을 활용하는 후속 분석 과제)에 전이되도록 대규모 생물학적 데이터 모음에서 자기지도 학습(self-supervised learning)으로 사전학습된 대규모 신경망 모델이며 수천만 개 세포에 걸친 세포 상태(cell state)와 유전자 조절 프로그램을 포착합니다. Geneformer는 염색질 및 네트워크 생물학의 전이 학습(transfer learning)을 지원하기 위해 561개 데이터셋을 아우르는 Genecorpus-30M(2,990만 개 단일세포)으로 사전학습되었으며([Theodoris et al. 2023, Nature](https://doi.org/10.1038/s41586-023-06139-9)) scGPT는 CELLxGENE의 인간 세포 3,300만 개 이상으로 사전학습된 뒤 세포 유형 주석(cell-type annotation), 다중 배치 통합(multi-batch integration), genetic perturbation에 대한 반응 예측에 맞게 파인튜닝(fine-tuning)되었습니다([Cui et al. 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02201-0)).

### 신약 개발과 가상 스크리닝

딥러닝 기반 가상 스크리닝(virtual screening) 모델은 일상적으로 며칠 만에 1억 개 이상의 가상 화합물에 점수를 매겨 실험실 검증에 올릴 화학적으로 새로운 후보를 우선순위화합니다. 이 워크플로(workflow)를 통해 약물 내성 세균에 활성을 보이는 구조적으로 새로운 항생제 할리신(halicin)이 발굴되었으며([Stokes et al. 2020, Cell](https://doi.org/10.1016/j.cell.2020.01.021)) 생성형 AI(generative AI) 워크플로는 TNIK 억제제와 같은 새로운 치료제 후보를 18개월 만에 인간 임상 시험 단계로 진입시켰습니다([Wu et al. 2026, Science](https://doi.org/10.1126/science.aeb0045)). 전임상 동물 연구에서 유망해 보였던 화합물의 90% 이상이 인간 임상 시험에서 실패하므로 규제 체계도 계산 모델과 인간 유래 신규 접근 방법론(New Approach Methodologies)을 반영하기 시작했습니다. FDA 현대화법 2.0(2022년 12월)과 3.0(2025년 12월)은 2024년 인간 간 칩(Liver-Chip)과 AI 기반 신경과학 적격성 평가 신청을 수락한 FDA ISTAND 시범 프로그램과 함께 이러한 방법들이 전통적 전임상 평가와 병행해 동물 실험을 보완하고 줄일 수 있는 공식 경로를 제공합니다([Wu et al. 2026, Science](https://doi.org/10.1126/science.aeb0045)).

이 모든 영역에서 성공적인 AI 응용 사례는 공통된 특징을 보입니다. 방대한 학습 데이터셋, 명확하게 정의된 정량적 목표, 전수 조사가 불가능할 정도로 높은 실험 비용, 수작업 규칙으로는 풀기 어려운 복잡한 비선형 패턴, 그리고 상위 예측에 대한 엄격한 wet-lab 검증이 바로 그것입니다.

---

## 반복적 발견 루프와 가상세포

### 선형 검증과 반복적 발견 루프

고전적인 가설 주도 생물학은 관찰, 단일 가설, 실험, 평가로 이어지는 직렬 순환을 따라 수개월에서 수년에 걸쳐 소수의 의심 기전을 검증합니다. 반면 AI 기반 **능동 학습**(active learning) 루프는 모델이 가장 정보량이 큰 다음 wet-lab 실험을 선택하는 폐쇄 루프(closed loop) 실험 전략입니다. 이 전략에서는 모델이 수천 개의 가설에 동시에 점수를 매기고 과학자가 도메인 제약을 적용해 최우선 perturbation 대상 부분집합을 고르며 기대한 효과가 관찰된 후보(hit)와 효과가 관찰되지 않은 후보(miss)가 모두 모델로 되돌아가 다음 라운드를 위해 재학습됩니다.

<iframe src="../assets/interactive/ch01-discovery-workflow.html" title="선형 검증과 AI 기반 능동 학습 루프의 인터랙티브 비교" loading="lazy" style="display:block;width:100%;height:539px;margin:1.5em 0 1em;border:0">

![반복 라운드에 걸친 전통적 선형 가설 검증과 AI 기반 능동 학습 루프를 나란히 비교하는 인터랙티브 도표](../assets/interactive/ch01-discovery-workflow.png)

</iframe>

전통적인 직렬 검증과 과학자가 참여하는 능동 학습(scientist-in-the-loop active learning) 순환을 대조해 보면 폐쇄 루프 재학습이 각 실험을 개별적으로 평가할 때와 달리 연속된 perturbation 배치에 걸쳐 예측 성능의 향상(predictive gain)을 어떻게 누적하는지 알 수 있습니다.

<iframe src="../assets/animations/discovery-loop.html" title="모델이 900개 유전변이에 점수를 매기고 라운드마다 여덟 개를 세포에서 검증해 그 결과로 모델을 재학습하는 과정" loading="lazy" style="display:block;width:100%;height:560px;margin:1.5em 0 1em;border:0">

![모델이 900개 유전변이에 점수를 매기고 라운드마다 여덟 개를 세포에서 검증해 그 결과로 모델을 재학습하는 과정](../assets/animations/discovery-loop.png)

</iframe>

이 애니메이션은 모의 데이터에서 이 루프를 세 라운드 동안 실행합니다. 모델은 앞의 선형 점수 모델에서 소개한 가중합으로 후보 변이 900개에 점수를 매기고 가장 점수가 높은 여덟 개만 세포에서 검증합니다. hit와 miss가 모두 학습 데이터에 추가되어 가중치가 다시 적합되며 다음 여덟 개를 고르기 전에 900개 전체의 점수가 갱신됩니다. 이 실행에서는 세포 변화를 일으키는 변이 수가 여덟 개 중 세 개에서 여섯 개, 일곱 개로 늘어납니다.

### AI 가상세포 로드맵

최근 연구 커뮤니티의 전망 논문은 여러 종과 실험 modality(experimental modality)에 걸쳐 분자, 세포, 조직 반응을 *in silico*로 시뮬레이션하는 다중 스케일(multi-scale) 계산 시스템의 개념적 로드맵인 **AI 가상세포**(AI Virtual Cell, AIVC)를 제안했습니다([Bunne et al. 2024, Cell](https://doi.org/10.1016/j.cell.2024.11.015); **그림1-3**). 아직 운용 가능한 범용 시뮬레이터가 아닌 커뮤니티 로드맵으로서 AIVC 개념은 실험실 검증 실험(bench assay)을 고르기 전에 예측 불확실성이 실제 예측 오차나 관측 빈도와 부합하도록 보정된(calibrated uncertainty) 상태에서 perturbation 반응을 시뮬레이션하려는 목표와 함께 해결되지 않은 핵심 과학적 공백, 특히 학습 과정에서 접하지 않은 세포 유형(unseen cell types)과 생물학적 조건에서의 perturbation 반응 예측 과제를 동시에 부각합니다. HCT116과 HEK293T 세포주에서 세포당 중앙값 16,000개 이상의 UMI로 두 개의 sgRNA(single-guide RNA)를 도입한 세포 약 800만 개를 프로파일링한 X-Atlas/Orion 같은 대규모 perturbation 데이터셋([Huang et al. 2025, bioRxiv](https://doi.org/10.1101/2025.06.11.659105))은 이제 용량 의존적(dose-dependent) 가상세포 모델에 필요한 학습 규모를 공급하기 위해 구축되고 있습니다.

![여러 실험 modality와 종에 걸친 범용 표현을 통합하는 AI 가상세포 로드맵](../assets/figures/Bunne2024-Cell-Figure1.jpg)

**그림 1-3. AI 가상세포(AIVC) 로드맵.** 범용 표현(universal representation, UR)은 여러 실험 modality와 종에 걸친 세포 상태를 통합해(A) 예측 모델링과 *in silico* perturbation을 지원하며(B) 이는 공개 벤치마크, 해석 가능성(interpretability), 개인정보 보호 장치, 연구 커뮤니티 협력에 달려 있습니다(C). 출처: Bunne, C. et al. (2024). How to build the virtual cell with artificial intelligence: Priorities and opportunities. *Cell*, 187(25):7045–7063 ([DOI](https://doi.org/10.1016/j.cell.2024.11.015)). 라이선스: CC BY 4.0.

**표1-3**은 초기 단계 가상 선별이 제약 신약 개발에서 투자를 끌어들이는 이유를 비용, 소요 기간, 스크리닝 규모가 어느 정도 차이 나는지 대략적인 규모 수준에서 비교해 보여 줍니다. 실제 비용, 소요 기간, hit 비율(hit rate)은 치료 표적과 실험 설계(assay design)에 따라 크게 달라집니다.

**표 1-3. 실제 화합물을 이용한 고처리량 스크리닝과 가상 사전 스크리닝의 대표적 규모 비교.**

| 접근법(예시적 규모 비교) | 스크리닝 화합물 수 | 예시 비용 | 예시 소요 기간 | 일반적 확보 hit 수 |
|------------------------------------------|--------------------|-------------------|-----------------------|-------------------|
| 실제 화합물을 이용한 고처리량 스크리닝(high-throughput screening) 단독 | 실제 화합물 10,000종 | 약 5,000만 달러 | 약 2년 | hit 5–10종 |
| 가상 사전 스크리닝(virtual pre-screening) + 선별된 후보에 대한 집중 검증 실험 | 가상 1억 종 → 실제 화합물 1,000종 | 약 500만 달러 | 약 6개월 | hit 20–30종 |

### 과학자가 참여하는 능동 학습

최근 실험 벤치마크는 생물학적 질문, 모델 시뮬레이션, 도메인 제약을 반영한 과학자 검토, 표적 perturbation, 재학습을 연결하는 폐쇄 루프 능동 학습이 계산 예측과 인간의 실험 설계가 결합될 때 생물학적 발견을 얼마나 가속하는지 정량화해 보여 줍니다. CRISPRi/a(CRISPR interference/activation) 유세포 분석법(flow cytometry)으로 측정한 18,000개 초과의 유전자를 대상으로 한 폐쇄 루프 벤치마크에서 Geneformer-30M-12L을 단 10–20개의 실험적 perturbation 예제만으로 파인튜닝했을 때 양성 예측도(positive predictive value, PPV)가 3%에서 9%로 세 배 뛰고 AUROC는 0.63에서 0.86으로 상승했습니다([Pershad et al. 2025, bioRxiv](https://doi.org/10.1101/2025.07.08.663754)). 마찬가지로 DiscoBAX를 활용한 베이즈 실험 설계(Bayesian experimental design)는 GeneDisco 벤치마크에서 집계한 Top-K 재현율(recall)을 무작위 선택의 29.3%에서 44.1%로 끌어올렸고 IL-2 assay에서는 58.0%, IFN-γ assay에서는 56.5%에 도달했습니다([Lyle et al. 2023, ICML](https://doi.org/10.48550/arxiv.2312.04064)). NAIAD 같은 조합형 CRISPR 능동 학습 시스템 역시 반복 선택이 단발성 스크리닝(one-shot screening)보다 우수함을 보여 주는 동시에 중요한 모델 적용의 한계(modeling boundary)를 드러냅니다. Norman perturbation 벤치마크에서 사용 가능한 학습 데이터가 10% 미만(유전자당 약 20개 관측치)일 때는 단순 선형 모델이 다층 퍼셉트론(multilayer perceptron)보다 높은 성능을 냈습니다([Qin et al. 2024, arXiv](https://arxiv.org/abs/2411.12010)). 이러한 모든 루프에서 생물학 도메인 전문성은 질문을 정의하고 실험 과정에서 발생한 artifact(실험, 측정, 데이터 처리 등 기술적 요인으로 발생한 비생물학적 신호나 왜곡)를 포착하며 기전을 검증하는 데 여전히 필수적입니다.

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

임상 및 유전체 머신러닝의 실제 실패 사례는 네 가지 함정에서 반복적으로 비롯됩니다. 가장 대표적인 것은 새로운 코호트에서의 정확도를 희생하면서 학습 데이터셋의 잡음이나 데이터 수집 및 처리 워크플로에서 발생한 artifact를 외워 버리는 **과적합**(overfitting), 학습 데이터가 부족한 조건(sparse regime)에서의 과도한 모델 복잡도, 학습 데이터베이스가 표적 genetic ancestry(유전적 조상 배경)를 충분히 반영하지 못할 때 생기는 체계적 오차(systematic error)인 **집단 편향**(population bias), 그리고 관찰 데이터의 교란입니다(**표1-6**).

**표 1-6. 유전체 및 임상 머신러닝에서 반복적으로 나타나는 실패 양상.**

| 실패 양상 | 사례 | 근본 원인 | 실용적 교훈 |
|--------------|---------|------------|------------------|
| 과적합과 shortcut learning | 병원 전자의무기록(electronic health record, EHR) 패혈증 예측기 예시: 약 80%였던 학습 정확도가 외부 기관에서는 무작위 추측(random chance) 수준으로 급락 | 기저 생리학 대신 간호사의 활력징후 측정 시점 같은 임상 업무 절차에서 발생한 artifact를 활용(shortcut learning, 실제 생물학적 신호 대신 예측에 편리한 우연적이고 비본질적인 패턴을 학습하는 현상) | 서로 다른 기관과 장비에서 얻은 진정한 독립 코호트로 검증 |
| 불필요한 모델 복잡도 | 저데이터 과제 예시에서 선형 모델(약 87%)이 심층 신경망(약 85%)을 앞섬; NAIAD에서 경험적으로 확인됨(Norman perturbation 데이터의 10% 미만; [Qin et al. 2024, arXiv](https://arxiv.org/abs/2411.12010)) | 신호가 거의 선형인 학습 데이터 부족 조건에서 복잡한 모델이 과적합 | 단순한 기준 모델(baseline model)을 먼저 벤치마크하고 근거가 있을 때만 복잡도 추가 |
| 집단 편향(population bias)과 ascertainment bias | 55종의 missense variant 영향 예측기(variant effect predictor, VEP)와 14개 ancestry를 비교한 결과 임상 데이터로 학습된 예측기는 해당 ancestry의 변이가 ClinVar에 상대적으로 적게 수록된 정도와 상관되는 최대 30–34 퍼센트포인트의 ancestry 간 성능 격차(*r* = −0.92에서 −0.93)를 보인 반면 population-free 모델(인구집단별 변이 정보에 의존하지 않는 예측 모델, 예: ESM-1b, CPT-1, GEMME)은 5.7–6.9 퍼센트포인트 격차에 그침([Pathak et al. 2026, Nature Genetics](https://doi.org/10.1038/s41588-026-02873-8)); *All of Us* 코호트에서 임상적 조치가 가능한 유전자(actionable genes) 73개에 대해 알려진 P/LP(pathogenic/likely pathogenic) 변이 검출률은 유럽계 ancestry 2.13% 대 아프리카계 ancestry 1.52%(*p* < 0.00001; [Venner et al. 2024, Communications Biology](https://doi.org/10.1038/s42003-023-05708-y)) | 기존 유전체 데이터베이스가 유럽계 ancestry를 과도하게 반영함(2016년 GWAS Catalog의 약 81%; [Popejoy & Fullerton 2016, Nature](https://doi.org/10.1038/538161a))에 따라 임상 모델이 특정 ancestry에서의 희귀성을 병원성과 혼동(ascertainment bias, 연구 대상이나 변이가 발견, 확인, 등록되는 과정에서 발생하는 선택적 편향) | 학습 데이터의 ancestry 구성을 점검하고 population-free 모델이나 여러 ancestry를 포괄하는 모델(multi-ancestry model)을 선호하며 ancestry별로 구분하여 평가한 성능(stratified performance)을 보고 |
| 교란 | 관찰 모델이 유전자 X를 질병 Y의 원인으로 지목 | 공유된 상위 염증이 유전자 X와 질병 Y를 모두 이끎 | 인과 DAG를 그리고 통제된 perturbation으로 후보를 확증 |

유전체 모델링에서는 세 가지 전형적인 진단 함정이 되풀이됩니다. bulk RNA-seq의 교란, GWAS lead SNP 주변의 linkage disequilibrium (LD, 서로 다른 locus의 allele이 무작위 기대와 달리 함께 유전되는 현상), 그리고 임상 예측기의 워크플로 누출(workflow leakage)이나 학습-테스트 분할 누출(train-test split leakage)입니다.

<iframe src="../assets/interactive/ch01-causation-quiz.html" title="상관관계, 인과관계, GWAS LD, 데이터 누출(data leakage)에 관한 인터랙티브 개념 확인 퀴즈" loading="lazy" style="display:block;width:100%;height:423px;margin:1.5em 0 1em;border:0">

![상관관계, 인과관계, linkage disequilibrium, 검증 누출을 점검하는 세 문항 개념 확인 퀴즈](../assets/interactive/ch01-causation-quiz.png)

</iframe>

bulk RNA-seq의 교란, linkage disequilibrium으로 인해 GWAS lead SNP와 연관된 주변 변이들이 실제 원인 변이와 구별되지 않는 문제, 그리고 임상 코호트의 워크플로 누출 및 데이터 분할 누출(validation leakage) 같은 추론 함정을 알아보는 일은 유전체학에서 AI를 책임감 있게 쓰는 토대가 됩니다. 현대 시퀀싱과 단일세포 실험이 wet-lab에서 검증할 수 있는 속도보다 수십 배에서 수천 배 이상 빠르게 유전변이와 조절 가설을 쏟아내므로 고전 휴리스틱, 규칙 기반 해석기, 머신러닝, 심층 신경망에 걸친 계산적 우선순위화는 실험 예산을 집중하는 데 없어서는 안 됩니다(**그림1-1**; **표1-1**). 그러나 관찰 데이터 기반 예측 모델은 생물학적 기전이 아니라 통계적 상관관계를 포착할 뿐이며 인과관계를 확립하려면 명시적 인과 DAG와 함께 CRISPR knockout이나 약물 차단 같은 통제된 perturbation이 필요합니다(**그림1-2**; **표1-2**). 단백질 구조(AlphaFold 2와 3), 변이 해석(DeepVariant, AlphaMissense, Enformer), 단일세포 파운데이션 모델(Geneformer, scGPT), 가상 스크리닝을 아우르는 대표적 시스템들은 연구자가 단순한 기준 모델(baseline)을 먼저 검증하고 다양한 집단에서 워크플로에 따른 shortcut learning과 ancestry에 따른 편향(ancestry bias)을 체계적으로 점검하며 상위 계산 유망 후보(lead)를 실험으로 확증할 때 과학자 주도 반복 능동 학습 루프가 어떻게 발견을 앞당기는지 보여 줍니다(**그림1-3**; **표1-6**).
