# 9장. CNN 기반 조절 서열 분석

1,000뉴클레오타이드(nucleotide) 길이의 DNA 조각을 책상 위에 펼치고 왼쪽에서 오른쪽으로 8뉴클레오타이드 너비의 돋보기를 미끄러뜨려 본다고 가정해 봅시다. 14번 위치에서는 A가 풍부한 구간에 둘러싸인 GATA binding motif(단백질 결합이나 조절 기능과 관련된 특징적인 서열 패턴)가 렌즈 안에 들어옵니다. 83번 위치에서는 일정한 간격을 둔 GC 풍부 군집이 시야에 잡힙니다. 가닥을 따라 모든 위치에서 일치 강도를 기록하면 특성 맵(feature map)이라 불리는 공간 프로파일이 만들어집니다. 이렇게 고정 너비로 이동하며 계산하는 내적(dot product)이 바로 1차원 합성곱(one-dimensional convolution)입니다. convolutional neural network (CNN)은 인코딩된 DNA 서열 전반에 학습 가능한 필터(filter) 수백 개를 동시에 적용하여 해당 유전체 영역에 존재하는 모든 국소 서열 패턴을 요약하는 병렬 특성 맵을 생성합니다. 실험적으로 프로파일링된 수백만 개의 유전체 서열 구간(window)에서 기울기(gradient) 기반 학습을 거치면 필터의 가중치는 chromatin accessibility, 전사인자(transcription factor, TF) 점유도(transcription factor occupancy), 히스톤 변형(histone modification), 전사 개시(transcription initiation)를 예측하는 서열 특성에 맞게 학습됩니다. 합성곱 층을 겹쳐 쌓으면 국소 뉴클레오타이드 일치가 고차 motif 조합과 세포 유형 특이적 *cis*-조절 논리(*cis*-regulatory logic)로 전환됩니다. 2015년 이후 10년 동안 CNN은 DeepSEA와 Basset 같은 짧은 window 이진 분류기(binary classifier)에서 장거리 정량적 트랙 예측기(quantitative track predictor: Basenji와 Basenji2), 단일 염기 해상도(base-pair resolution) 구문 모델(BPNet, ChromBPNet, ProCapNet), 3차원 genome 접힘 예측기(Akita, Orca, C.Origami)로 진화했습니다.

---

## 비코딩 조절 코드의 생물학적 난제

인간 genome의 약 98%는 단백질 코딩 엑손(protein-coding exon) 바깥에 놓여 있으며 여러 조직과 발생 상태에서 전사를 제어하는 조절 구조(regulatory architecture)를 품고 있습니다. 이 비코딩(non-coding) 조절 체계는 약 20,000–30,000개의 유전자 프로모터(promoter), 400,000–1,000,000개 이상의 후보 인핸서(enhancer), 50,000–100,000개의 사일런서(silencer), 10,000–50,000개의 인슐레이터(insulator)로 이루어지며 ENCODE 3단계는 926,535개의 인간 후보 *cis*-조절 요소(candidate *cis*-regulatory element, cCRE)를 목록화했고 4단계는 237만 개를 넘어섰습니다. 동일한 조절 DNA라도 신경세포(neuron), 간세포(hepatocyte), 심근세포(cardiomyocyte) 같은 세포 유형과 발생 단계, 세포외 신호(extracellular signaling), 염색질 환경에 따라 한 세포 계통(cell lineage)에서는 높은 전사를 이끌고 다른 세포 계통에서는 침묵 상태를 유지할 수 있습니다. 각 실험 분석법은 이 조절 코드의 서로 다른 단면을 탐색합니다. MPRA(massively parallel reporter assay, 수천 개의 후보 서열을 병렬로 평가하는 리포터 분석법)는 클로닝된 수천 개의 DNA construct를 병렬로 평가하고 ChIP-seq은 인자 특이적 항체로 단백질 점유를 매핑하며 ATAC-seq과 DNase-seq은 열린 염색질(open chromatin)을 표시하고 Hi-C는 3차원 염색질 접촉(chromatin contact)을 포착합니다. 고처리량(high-throughput) 실험 프로토콜을 동원하더라도 유전변이(variant) 효과를 실험으로 빠짐없이 검증하는 일은 여전히 불가능합니다. 100만 개의 400-bp 후보 요소의 모든 위치에서 가능한 세 가지 alternate allele을 1,000개 세포 유형에서 검증하려면 1.2조 건의 유전변이–세포 유형 조합 실험이 필요합니다(세 가지 alternate 뉴클레오타이드를 모두 고려하기 전에도 4,000억 건의 위치–세포 유형 검증에 해당합니다). 개인의 인간 genome은 참조 조립 서열(reference assembly) 대비 400만–500만 개의 유전변이를 지니며 새로운 세포 유형이나 환자 코호트를 프로파일링하는 데에는 수백만 달러의 비용과 수개월에서 수년의 실제 실험 작업이 소요됩니다. 예측형 CNN은 기존 후성유전체(epigenome) 데이터 집합을 서열 모델로 압축해 후보 유전변이를 수초 만에 점수화함으로써 표적 실험 검증의 가치가 가장 높은 특정 결합 부위와 조절 기전을 지목합니다.

---

## DNA 서열에 대한 CNN의 적합성

### 전사인자 motif 인식과 계층적 필터링

유전자 조절은 각 위치에서 서로 다른 뉴클레오타이드를 일정 범위까지 허용하는 6–20 bp 길이의 degenerate motif에 결합하는 단백질인 전사인자가 DNA를 서열 특이적(sequence-specific)으로 인식하면서 시작됩니다. 예를 들어 구조적 인슐레이터 단백질 CTCF는 대략 `CCGCGNGGNGGCAG`에 해당하는 14-bp 핵심 consensus sequence(공통적으로 관찰되는 대표 서열)를 인식하며 여기서 `N`은 여러 뉴클레오타이드를 허용하고 인접 위치가 결합 친화도(binding affinity)를 미세 조정합니다. 4 × L 원-핫 인코딩(one-hot encoding) DNA 서열 위를 미끄러지며 이동하는 학습 가능한 가중치 행렬(weight matrix)인 1층 **합성곱 필터**(convolutional filter)는 전사인자의 motif 인식을 그대로 모사합니다. 높은 가중치의 뉴클레오타이드와 일치하는 위치에서는 큰 양의 활성값(activation)이 나오고 불일치하면 출력이 억제되어 가닥 위의 모든 위치에서 결합 부위의 서열 허용 폭을 연속적으로 포착합니다. 전사인자 결합은 motif의 종류뿐 아니라 국소 *cis*-조절 문법(*cis*-regulatory grammar)에도 의존하므로 조절 활성은 window 안에 어떤 전사 활성화 motif 또는 억제 motif가 존재하는지, 협동적으로 작용하는 전사인자가 유효한 간격 범위 안에 놓여 있는지, 인접 염기(flanking base)가 열린 염색질을 촉진하는지를 반영합니다. 주로 2–4 bp의 좁은 구간에 적용되는 최대 풀링(max pooling) 같은 풀링 층(pooling layer)은 국소 활성값을 요약하여 후속 신경망 층이 motif 위치의 작은 변동을 허용하면서도 서열 길이와 매개변수(parameter) 수를 줄이도록 합니다. 2층 필터는 풀링된 1층 특성 맵을 스캔하여 협동 전사인자 쌍, 유효한 motif 간격, 활성화 motif와 억제 motif의 조합 같은 조합 규칙을 학습합니다. 더 깊은 층은 더 넓은 서열 구간에 걸친 패턴을 통합해 서로 다른 세포 계통에서 활성인 인핸서를 구별하며 k-mer 서포트 벡터 머신(support vector machine, SVM)이 수백만 개의 명시적 부분 문자열 특성(substring feature)을 필요로 하는 자리에서 수천 개의 공유 필터 매개변수만을 사용합니다. JASPAR 같은 정적 데이터베이스에 대조해 motif를 독립적으로 평가하는 FIMO 같은 위치 가중치 행렬(position weight matrix, PWM) 스캐너와 달리 다층 CNN은 약한 결합 부위, 가변 간격(예: 50–200 bp 떨어진 두 motif), 조합 상호작용을 단 한 번의 순전파(forward pass) 안에서 통합합니다. 학습된 합성곱 필터를 시각화하면 이러한 생물학적 계층 구조가 직접 확인됩니다. 1층 가중치는 ChIP-seq 실험에서 도출한 위치 가중치 행렬과 매우 닮아 있으며 더 깊은 층의 활성값은 다중 인자 *cis*-조절 모듈(*cis*-regulatory module)에 선택적으로 반응합니다.

<iframe src="../assets/animations/motif-pairs.html?v=2" title="두 번째 합성곱 층이 motif 쌍을 인식하는 과정을 보여 주는 애니메이션" loading="lazy" style="display:block;width:100%;height:573px;margin:1.5em 0 1em;border:0">

![DNA 서열을 읽는 1층 필터 두 개, 최대 풀링, 2층 필터 하나의 작동 도식](../assets/animations/motif-pairs.png)

</iframe>

1층 필터 두 개가 DNA에서 AP-1과 GATA motif를 스캔하고 최대 풀링이 네 위치마다 가장 큰 값을 유지하며 2층 필터 하나가 두 결과를 동시에 읽습니다. 이 필터는 AP-1과 GATA가 가까이 놓여 있을 때만 반응하며 간격이 한두 염기 이동해도 반응을 유지합니다. 점수는 제시된 서열에서 설명용으로 선택한 필터 가중치로 계산한 값입니다.

---

## DeepSEA와 Basset: 염색질 특성 예측

### DeepSEA의 학습 데이터, 아키텍처 및 평가

2015년에 발표된 **DeepSEA**(Deep learning–based SEQuence Analyzer)는 하나의 공유 신경망 본체(shared trunk)를 이용해 수백 개의 관련 실험 분석 결과를 동시에 예측하도록 학습하는 **다중 과제 학습**(multi-task learning) 기반 CNN이 인간 DNA 서열로 특정 구간의 염색질 특성을 예측할 수 있음을 입증했습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 균일하게 처리된 ENCODE와 Roadmap Epigenomics 프로파일로 학습된 DeepSEA는 919개의 이진 염색질 특성을 공동으로 모델링합니다. 여기에는 다양한 인간 세포주와 조직에 걸친 160종 전사인자의 ChIP-seq 프로파일 690개, DNase-seq 기반 DNase I 과민성 부위(DNase I hypersensitive site, DHS) 프로파일 125개, 히스톤 변형 ChIP-seq 프로파일 104개가 포함됩니다. DeepSEA는 가운데 200 bp 구간(bin)의 양쪽에 각각 400 bp의 맥락을 둔 1,000 bp 창을 입력으로 받습니다. 염색질 특징 919개 각각에 대해 피크가 그 가운데 구간의 절반보다 넓게 덮으면 학습 레이블은 1이고 그렇지 않으면 0이었습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 정확히 100 bp를 덮는 피크는 이 기준에 못 미치고 101 bp를 덮으면 기준을 충족합니다(**그림9-1**). 치환 하나의 점수를 매기려면 그 염기만 다른 두 창에 모델을 적용합니다. 두 결과의 차이는 구간 단위로 예측한 확률의 변화를 나타냅니다. 이 비교는 입력 염기 하나를 따로 짚어 내지만 각 출력은 여전히 구간 전체를 설명합니다. 학습은 최소 하나의 전사인자 결합 피크와 겹치는 인간 genome의 521.6 Mb(약 17%)에 집중했습니다. 아키텍처는 필터 너비 8을 유지하며 채널 용량을 늘린(320, 480, 960개 필터) 합성곱 층 세 개를 쌓고 L1, L2, 최대 노름 가중치 제약(max-norm weight constraint)과 함께 각 합성곱 단계 뒤의 드롭아웃(dropout: 풀링 1 뒤 0.2, 풀링 2 뒤 0.2, 합성곱 3 뒤 0.5)으로 규제를 적용한 뒤 925유닛 완전 연결층(fully connected layer)과 919개 시그모이드(sigmoid) 출력으로 연결합니다. 919개 실험 프로파일의 특성을 동시에 예측하면 관련 세포 유형과 인자 전반에서 motif 학습을 공유하게 되어 희소한 ChIP-seq 트랙에서의 과적합(overfitting)이 줄어듭니다. 학습에서 제외한 평가용(held-out) 8번과 9번 염색체에서 DeepSEA는 전사인자 결합 0.958(가장 높은 범주), DNase 과민성(DNase hypersensitivity) 0.923, 히스톤 변형 0.856의 중앙값 AUROC(area under the receiver operating characteristic curve, ROC 곡선 아래 면적)를 달성해 대부분의 표적에서 gkm-SVM(0.896)을 앞섰습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 이러한 순위는 서열에 의한 직접적인 결정 정도를 반영합니다. 전사인자 결합 피크는 명확한 DNA motif에 밀집하고 열린 염색질은 여러 motif 부류와 GC 조성을 통합하며 넓은 히스톤 도메인(histone domain)은 원거리 또는 세포 상태 환경에 더 크게 의존합니다. 같은 919개 표적에 대한 후속 DanQ 벤치마크에서 강조되었듯 positive 구간(bin)이 전체 window의 약 2%에 불과하므로 높은 AUROC는 트랙별 AUPRC(area under the precision–recall curve, 정밀도–재현율 곡선 아래 면적) 대부분이 0.70 미만인 훨씬 엄격한 정밀도–재현율 성능과 공존합니다([Quang & Xie 2016](https://doi.org/10.1093/nar/gkw226)).

![가운데 200 bp 구간을 확대한 1,000 bp 창, 그 구간을 154, 101, 100 bp 덮는 피크 세 개와 레이블 1, 1, 0](../assets/figures/ch09_fig01_label_of_the_central_bin.png)

**그림 9-1. 가운데 구간을 절반보다 넓게 덮어야 하는 피크.** DeepSEA는 1,000 bp를 읽지만 가운데 200 bp에 대한 레이블 하나를 학습합니다. 주황색은 피크에서 그 구간 안에 든 부분이고 점선은 구간의 절반입니다. 101 bp를 덮는 피크의 레이블은 1이고 100 bp를 덮는 피크의 레이블은 0입니다. 피크는 예시입니다.

<iframe src="../assets/interactive/ch09-deepsea-architecture.html" title="대화형 DeepSEA 1,000-bp 다중 과제 CNN 아키텍처와 층별 차원 탐색기" loading="lazy" style="display:block;width:100%;height:668px;margin:1.5em 0 1em;border:0">

![최대 풀링에 따른 서열 위치 축 길이 축소와 4개에서 960개 필터 및 919개 출력으로의 차원 확장을 보여 주는 DeepSEA 1,000-bp CNN 층 구성도](../assets/interactive/ch09-deepsea-architecture.png)

</iframe>

DeepSEA의 합성곱과 풀링 단계를 거치면서 서열 위치 축의 길이는 꾸준히 축소되고(1,000 → 993 → 248 → 241 → 60 → 53) 표현 차원은 합성곱 채널 수(4 → 320 → 480 → 960)에서 완전 연결층 유닛 수(925)와 최종 출력 수(919)로 전환됩니다. 최대 풀링은 학습된 모든 motif 채널을 그대로 보존한 채 서열 축만 압축합니다.

### DeepSEA 유전변이 영향 점수화

DeepSEA는 유전변이를 중심으로 한 1,000-bp reference allele(참조 서열에서 해당 위치에 존재하는 allele) 서열과 alternate allele(참조 서열과 다른 allele) 서열을 학습된 신경망에 통과시켜 얻은 919개 예측 확률을 비교하는 *in silico* mutagenesis(ISM, 계산상 염기 치환 분석) 방식으로 비코딩 SNV에 점수를 매깁니다. 확률값의 직접적인 차이는 기저 확률(baseline probability)에 크게 좌우되므로 DeepSEA는 모든 특성에 대해 두 가지 상호보완적 지표인 절대 확률 차이 `|P_alt − P_ref|`와 odds(사건이 발생할 확률과 발생하지 않을 확률의 비율) 비율의 log₂ 값(log₂ fold change of odds)인 `log₂[(P_alt / (1 − P_alt)) / (P_ref / (1 − P_ref))]`를 함께 평가합니다. 예를 들어 간세포 인핸서 치환이 예측 H3K27ac 확률을 0.85에서 0.12로 떨어뜨리면 큰 확률값 변화(Δ = −0.73)와 가파른 odds 하락이 동시에 나타납니다. 반면 희소한 전사인자 트랙이 0.01에서 0.12로 움직이면 절대 변화는 완만하지만(+0.11) 예측 odds는 13배 넘게 증가합니다. DeepSEA는 염색질 변화 특성과 네 가지 진화적 보존(evolutionary conservation) 점수를 결합해 1000 Genomes 배경 유전변이에 대해 보정된 경험적 기능 유의성(functional significance) E-값(empirical E-value)을 계산합니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). `|ΔP| < 0.2`처럼 확률 차이에 대한 고정 임계값 아래의 유전변이를 일괄 배제하면 기저 확률이 낮은 트랙의 실제 조절 allele을 놓치게 됩니다. DNase I 과민성 영역에서 allele 간 접근성 신호의 불균형(allelic imbalance)이 관찰된 6,726개 단일 뉴클레오타이드 다형성(single-nucleotide polymorphism, SNP)에서 `|ΔP| > 0.1`인 유전변이는 이미 95%를 넘는 변화 방향 예측 정확도(directional accuracy)를 달성했습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 어떤 세포 유형과 전사인자에서 가장 큰 상대적, 절대적 변화가 나타나는지 살펴보면 단순한 유전체 좌표 정보를 세포 유형 특이적 기전 가설로 바꿀 수 있습니다.

<iframe src="../assets/interactive/ch09-variant-effect-scorer.html" title="ΔP와 Δlog₂-odds를 비교하는 대화형 allele 특이적 유전변이 영향 점수 계산기" loading="lazy" style="display:block;width:100%;height:580px;margin:1.5em 0 1em;border:0">

![rs4409785, rs12740374, rs6983267의 reference allele과 alternate allele 염색질 예측 비교 및 사용자 지정 낮은 기저 확률 ΔP 대 Δlog₂-odds 계산기](../assets/interactive/ch09-variant-effect-scorer.png)

</iframe>

Fine-mapping을 거친 전장 유전체 연관 분석(genome-wide association study, GWAS) 유전변이(`rs4409785`, `rs12740374`, `rs6983267`)와 함께 `P(ref) = 0.01`에서 `P(alt) = 0.12`로의 이동이 `ΔP = +0.11`이지만 결합 odds에서는 13.5×(`Δlog₂-odds = +3.75`) 변화를 만드는 낮은 기저 확률 사례에서 reference allele과 alternate allele의 염색질 예측을 비교해 보면 절대 지표와 상대 지표를 함께 써야 기저 예측 확률이 낮은 특성에 영향을 미치는 조절 allele을 놓치지 않는 이유가 분명해집니다.

### Basset과 열린 염색질 전반의 전이 학습

**Basset**([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115))은 164개 인간 세포 유형 및 조직(ENCODE 125개, Roadmap Epigenomics 39개)의 DNase-seq 피크 207만 개로 학습하여 합성곱 염색질 모델링을 다양한 세포 유형을 포괄하는 chromatin accessibility 목록으로 확장했습니다. Basset은 600-bp DNA window를 입력으로 받아 세 개의 합성곱 층(너비 19인 1층 필터 300개와 배치 정규화인 batch normalization 및 최대 풀링을 갖춘 후속 합성곱 층 두 개)과 두 개의 완전 연결층을 거쳐 164개 시그모이드 출력을 냅니다. 배치 정규화는 폭넓은 접근성 신호 범위 전반에서 학습을 안정화하고 초기 비정규화 CNN보다 수렴 속도를 앞당겼습니다. 평가용 유전체 서열에서 Basset은 164개 세포 유형 전체에 걸쳐 평균 AUROC 0.895, 평균 AUPRC 0.561에 도달해 gkm-SVM(평균 AUROC 0.780, 평균 AUPRC 0.322)을 크게 웃돌았습니다. Basset의 1층 필터 300개를 분석한 결과 45%가 CIS-BP 데이터베이스의 알려진 전사인자 motif와 일치했고 나머지 필터들은 목록화되지 않은 composite motif와 인접 염기 선호도를 포착했습니다(**그림9-2**). 또한 Basset은 조절 유전체학(regulatory genomics)에서 실용적인 전이 학습(transfer learning)을 입증했습니다. 사전학습된(pretrained) 가중치를 고정하거나 파인튜닝(fine-tuning)하면 단일 GPU에서 약 18분 만에 새로 프로파일링된 DNase-seq 세포 유형에 신경망을 적응시키면서도 처음부터 전체 학습한 모델과 대등한 성능을 얻었습니다. SNP 접근성 차이(SNP Accessibility Difference, SAD) 점수는 alternate allele을 넣은 서열의 접근성 예측값에서 reference allele을 넣은 서열의 접근성 예측값을 뺀 값입니다. `rs4409785`(T>C)의 경우 Basset은 H1 인간 배아줄기세포에서 이 위치의 염색질이 열려 있을 확률을 T일 때 0.8%, C일 때 73.24%로 예측했습니다. CTCF ChIP-seq에서 유의한 피크 11개 모두에 C allele이 나타나 allele에 따라 CTCF 결합이 달라진다는 해석을 뒷받침하지만 결합 자료만으로는 모델이 예측한 접근성 확률을 검증할 수 없습니다([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115)).

![너비 19인 필터 하나의 가중치와 그 아래의 CTCF motif 로고 및 45%가 알려진 motif와 일치하는 필터 300개의 띠](../assets/figures/ch09_fig02_filters_and_known_motifs.png)

**그림 9-2. 학습을 거쳐 motif가 되는 필터.** (a) 너비가 19인 필터 예시의 가중치입니다. 파란색 염기는 필터의 출력을 높이고 빨간색 염기는 낮춥니다. 가장 큰 가중치를 이으면 아래의 CTCF motif가 됩니다. (b) Basset의 1층 필터 300개 가운데 45%가 CIS-BP 데이터베이스의 motif와 일치합니다. 나머지(회색)는 데이터베이스에 없지만 일부는 composite motif나 인접 염기 선호도를 포착합니다. (a)의 가중치는 시뮬레이션입니다.

---

## Basenji와 Basenji2: 정량적 트랙 예측

### 유전체 window 규모, 트랙 및 아키텍처 진화

600–1,000 bp window에서 작동하는 이진 염색질 피크 분류기는 유전변이가 국소 접근성이나 결합을 변화시키는지는 알려 주지만 수십 킬로염기 떨어진 원거리 인핸서를 표적 프로모터(target promoter)에 연결하거나 정량적 전사 수준을 예측하지는 못합니다. **Basenji**는 입력 window를 131,072 bp(약 131 kb)로 확장하고 전장 유전체(genome-wide) 신호 트랙 전반에 정량적 푸아송 회귀(Poisson regression)를 적용해 두 한계를 모두 돌파했습니다([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)). 약 3.1 Gb 크기의 인간 genome에는 대략 20,000개의 단백질 코딩 유전자가 존재하므로 genome 전체를 기준으로 평균 약 155 kb당 하나의 단백질 코딩 유전자가 분포하는 셈이며 131-kb window에는 평균적으로 단백질 코딩 유전자 약 1개(보통 0–2개)와 그 국소 프로모터 및 근거리–중거리 인핸서가 함께 담깁니다. 초기 Basenji(2018)는 오직 인간 실험 프로파일 4,229개 트랙만으로 학습되었으며 여기에는 ENCODE DNase-seq 593개, ENCODE 히스톤 ChIP-seq 1,704개, Roadmap DNase-seq 356개, Roadmap 히스톤 ChIP-seq 603개, FANTOM5 **유전자 발현 캡 분석**(Cap Analysis of Gene Expression, CAGE) 973개가 포함됩니다. CAGE는 5′-캡이 달린 mRNA 말단을 포획해 전사 시작점(transcription start site, TSS) 위치와 발현량을 정량화하며 서열에서 전체 엑손 수준 RNA-seq coverage를 예측하는 기능은 10장의 Borzoi에서 구현되었습니다. 초기 Basenji는 131,072-bp 원-핫 서열을 stride 2, 4, 4, 4의 최대 풀링과 결합된 네 개의 표준 합성곱 층에 통과시켜 서열 길이를 128배 축소한 128 bp 크기의 1,024개 구간(bin)으로 만든 뒤 dilation rate(커널 요소 사이의 간격을 결정하는 값)가 두 배씩 커지는 일곱 개의 밀집 연결(densely connected) dilated convolution 층을 쌓아 단일 출력 bin에 영향을 미칠 수 있는 입력 뉴클레오타이드 범위인 **수용장**(receptive field)을 약 32 kb까지 넓히고 너비 1 합성곱 푸아송 회귀 헤드(regression head)로 4,229개의 정량적 인간 트랙을 출력했습니다([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)). **Basenji2**([Kelley 2020](https://doi.org/10.1371/journal.pcbi.1008050))는 모델 깊이와 학습 데이터를 전면 개편해 128× 다운샘플링(downsampling)을 수행하는 일곱 개의 합성곱 블록(1층 필터 너비 15, 이후 너비 5; 각 블록에 배치 정규화, GELU인 Gaussian error linear unit 활성화, 너비 2 최대 풀링 포함), 열한 개의 dilation을 적용한 잔차 블록(residual block: 블록마다 dilation rate가 1.5배씩 증가하는 너비 3 합성곱과 잔차 스킵 덧셈인 residual skip addition 포함), 1,536개 필터의 너비 1 합성곱 투영 층(convolutional projection)을 사용했으며 스퀴즈-앤-익사이테이션(squeeze-and-excitation) 블록은 두지 않았습니다. 경계 효과(edge effect)를 없애기 위해 Basenji2는 1,024개 bin 중 중앙 896개 bin(128-bp 해상도로 114,688 bp)으로 예측을 잘라내고 인간 5,313개 트랙과 생쥐 1,643개 트랙(총 6,956개 트랙)을 다루는 종별 소프트플러스 출력 헤드(softplus output head)를 통해 인간과 생쥐 genome의 데이터를 함께 사용하여 모델을 학습했습니다. 여러 종의 genome 데이터를 이용한 모델 학습은 학습 중 조절 서열 다양성을 두 배로 늘려 추가 인간 실험 없이도 인간 유전자 발현과 eQTL(expression quantitative trait locus, 유전자 발현량과 연관된 유전체 영역) 일반화(generalization) 성능을 끌어올렸습니다.

<iframe src="../assets/interactive/ch09-basenji-evolution.html" title="Basenji (2018)와 Basenji2 (2020) dilated CNN 아키텍처의 대화형 비교" loading="lazy" style="display:block;width:100%;height:738px;margin:1.5em 0 1em;border:0">

![초기 Basenji (2018)와 종 간 학습 Basenji2 (2020)의 131,072-bp dilated CNN 적층 구조, 수용장 확장, 중앙 896개 bin 유지 비교](../assets/interactive/ch09-basenji-evolution.png)

</iframe>

dilation을 적용한 블록 깊이가 늘어남에 따라 초기 Basenji(2018)와 종 간 학습 Basenji2(2020)를 비교해 보면 Basenji2의 양쪽 64개 bin 가장자리 제거와 인간 및 생쥐 이중 출력 헤드와 더불어 131,072-bp 입력 window 전반에서 유효 수용장(effective receptive field)이 어떻게 넓어지는지 확인할 수 있습니다.

### 공간 분해능을 갖춘 트랙 예측과 유전변이 점수화

Basenji와 Basenji2는 131-kb 유전체 영역 전반에 걸쳐 128-bp bin 단위의 전체 프로파일을 출력하므로 reference allele과 alternate allele의 예측 결과를 비교하면 어느 전사 시작점에서 신호 변화가 발생하는지 확인하고 그 변화의 방향과 상대적 fold change를 모두 추정할 수 있습니다. 평가용 인간 염색체에서 초기 Basenji는 CAGE 발현 예측에 대해 전체 유전자 평균 Pearson 상관계수(Pearson correlation coefficient) r = 0.85(중앙값 0.86), 발현량이 0보다 큰 유전자 평균 r = 0.77(중앙값 0.78)을 기록했습니다([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)). 예측된 CAGE 신호의 피크는 활성 전사 시작점을 가리키며 TSS bin 전반의 예측 신호 차이를 합산하면 DNA 서열만으로 세포 유형 특이적 발현 영향을 추정할 수 있습니다. 실제 fine-mapping된 조절 유전변이 사례들은 서로 다른 질환 관련 생물학적 맥락에서 이 성능을 입증했습니다. 초기 Basenji는 다발성 경화증(multiple sclerosis) 연관 유전변이 `rs78461372`(C>G)가 ETS 전사인자 motif를 생성하거나 강화해 면역세포에서 *GPR65* 전사를 증가시킨다고 정확히 예측했습니다([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)). 종 간 학습을 적용한 Basenji2는 1번 염색체 1p13의 콜레스테롤 연관 locus에서 minor T allele이 간세포의 C/EBP(CEBPA) 결합 부위를 만들어 간 *SORT1* 발현을 높이고 혈장 LDL 콜레스테롤을 낮추는 `rs12740374`(G>T)를 우선순위화했습니다([Musunuru et al. 2010](https://doi.org/10.1038/nature09266), [Kelley 2020](https://doi.org/10.1371/journal.pcbi.1008050)). 그러나 두 모델의 수용장은 여전히 약 32–40 kb 안팎에 묶여 있으므로 어떤 유전변이가 간세포에서 강한 국소 ChromBPNet이나 DeepSEA 염색질 변화를 일으키더라도 Basenji2는 표적 프로모터가 40 kb 너머에 있거나 중복 기능을 수행하는 shadow enhancer(다른 인핸서와 중복되는 조절 기능을 수행하는 인핸서)가 전사를 완충하거나 해당 부위에서 생화학적으로 전사인자 결합이 가능하더라도 실제 전사 활성화로 이어지지 않는 경우 등으로 인해 프로모터에서의 CAGE 신호 변화를 거의 예측하지 못할 수 있습니다(**그림9-3**). 이러한 한계가 10장의 트랜스포머(transformer) 아키텍처로 이어집니다. 발현량이 낮은 유전자는 상대적인 푸아송 표본추출 잡음(Poisson sampling noise)이 더 크므로 낮은 발현량 범위에서는 상관 기반 예측 성능이 떨어집니다.

![유전자 가까이와 멀리에 인핸서가 하나씩 있는 131,072 bp 창과 유전자 시작점 둘레 32 kb의 음영](../assets/figures/ch09_fig03_window_and_reach.png)

**그림 9-3. 창 안에 있어도 영향이 닿지 않는 인핸서.** 음영은 유전자 시작점의 출력을 바꿀 수 있는 서열 32 kb이며 양쪽으로 16 kb씩입니다. 인핸서 2의 변이(빨간색)는 유전자의 발현 예측값을 바꿀 수 있습니다. 인핸서 1의 서열도 모델이 읽지만 그 변이는 주변 신호만 바꿉니다. 아래 트랙은 예측한 신호입니다. locus는 예시이며 인핸서를 제외하고 비율에 맞췄습니다.

<iframe src="../assets/animations/window-to-track.html?v=2" title="1 kb window당 단일 값 예측과 131 kb에 걸친 트랙 예측을 비교하는 애니메이션" loading="lazy" style="display:block;width:100%;height:575px;margin:1.5em 0 1em;border:0">

![1 kb DeepSEA window와 예측 발현 트랙이 표시된 131 kb Basenji window의 비교](../assets/animations/window-to-track.png)

</iframe>

DeepSEA는 1,000-bp window 안의 모든 정보를 특성당 하나의 값으로 합칩니다. 반면 Basenji는 131,072 bp를 읽고 1,024개 bin마다 값을 예측하므로 출력이 DNA 위의 어느 위치에 신호가 놓여 있는지를 보여 줍니다. 두 window는 실제 비율에 맞춰 그렸으며 유전자와 예측값은 시뮬레이션 결과입니다.

---

## DeepSEA, Basset, Basenji2 비교

초기 조절 CNN 가운데 어떤 모델을 선택할지는 연구가 빠른 국소 motif 점수화를 필요로 하는지, 새로 프로파일링된 열린 염색질 분석법으로의 전이 학습을 필요로 하는지, 수십 킬로염기에 걸친 정량적 전사 시작점 신호 변화를 필요로 하는지에 달려 있습니다(**표9-1**). DeepSEA의 1,000-bp window와 919개 다중 분석 출력은 수백만 개 SNV에서 특정 전사인자 결합 파괴를 빠르게 선별하는 데 알맞습니다. Basset의 600-bp 아키텍처는 DNase-seq 데이터가 확보된 164개 세포 유형 전반에서 여러 조직을 포괄하는 chromatin accessibility와 새로운 세포 유형에 대한 18분 GPU 전이 학습에 특화되어 있습니다. Basenji와 Basenji2는 더 큰 GPU 메모리와 연산 비용을 감수하는 대신 131-kb window와 128-bp 공간 분해능 트랙을 통해 인핸서를 인근 CAGE 프로모터와 연결합니다(**표9-1**). 실제 유전변이 우선순위화 워크플로(prioritization workflow)에서는 상호보완적인 모델들을 연쇄적으로 결합하는 경우가 많습니다. 먼저 빠른 국소 분류기로 수십만 개의 비코딩 유전변이를 선별해 특정 전사인자 motif나 DNase 접근성을 파괴하는 allele을 추려냅니다. 이어서 Basenji2(또는 10장의 트랜스포머 아키텍처) 같은 긴 window 트랙 모델로 그 국소 염색질 변화가 인근 유전자 프로모터의 측정 가능한 CAGE 발현 변화로 전파되는지 검증합니다. 서로 다른 실험 분석법과 유전체 환경에서 학습된 모델들을 교차 확인하면 window 경계나 학습 데이터셋의 포괄 범위(coverage) 차이로 점수가 엇갈리는 불안정한 예측도 가려낼 수 있습니다.

**표 9-1. DeepSEA, Basset, Basenji, Basenji2의 아키텍처와 학습 비교.**

| 항목 | DeepSEA (2015) | Basset (2016) | Basenji (2018) | Basenji2 (2020) |
|---|---|---|---|---|
| 입력 서열 길이 | 1,000 bp | 600 bp | 131,072 bp | 131,072 bp |
| 핵심 아키텍처 | 합성곱 층 3개 + 완전 연결층 1개 | 합성곱 층 3개 + 완전 연결층 2개 | 합성곱 층 4개 + 밀집 연결 dilated convolution 층 7개 | 합성곱 블록 7개 + dilated 잔차 블록 11개 |
| 출력 해상도 | 트랙별 이진 분류 확률 1개(중앙 200 bp) | 세포 유형별 접근성 예측 확률 1개 | 1,024개 bin × 128 bp(정량적 푸아송) | 중앙 896개 bin × 128 bp(정량적 푸아송) |
| 학습 종 및 트랙 수 | 인간: 919개(TF 690, DHS 125, 히스톤 104) | 인간: DNase-seq 세포 유형 164개 | 인간: 4,229개(DNase, 히스톤, CAGE) | 인간(5,313개) + 생쥐(1,643개) |
| 표적 유전자 연결 | 국소 염색질만 예측 | 국소 접근성만 예측 | 유효 수용장 약 32 kb 이내 | 유효 수용장 약 32–40 kb 이내 |
| 연산 부담 | 수백만 개 SNV 고속 선별 | 고속 선별; 18분 GPU 전이 학습 | GPU 연산량이 큰 장거리 window 트랙 예측 | GPU 연산량이 큰 종 간 트랙 예측 |

> *선택 심화: 수학*
>
> *유전변이 영향 점수*
>
> 이진 염색질 특성 *f*에 대해 alternate allele과 reference allele 사이의 확률값의 직접적인 변화는 다음과 같습니다.
>
> `ΔS_f = S_f(alt) − S_f(ref)`
>
> 기저 확률이 0이나 1에 가까울 때는 작은 절대 변화도 큰 fold change에 해당할 수 있으므로 DeepSEA는 `ΔS_f`와 함께 odds 비율의 log₂ 값(log₂ fold change of odds)을 짝지어 계산합니다.
>
> `Δlog-odds_f = log₂[S_f(alt) / (1 − S_f(alt))] − log₂[S_f(ref) / (1 − S_f(ref))]`
>
> Reference allele이 G이고 alternate allele이 A인 예시 간 인핸서 유전변이를 살펴봅시다.
> - 간세포 H3K27ac: 0.82 → 0.23(ΔS = −0.59, Δlog-odds = −3.93)
> - 간세포 H3K4me1: 0.91 → 0.85(ΔS = −0.06, Δlog-odds = −0.84)
> - 간세포 DNase: 0.88 → 0.31(ΔS = −0.57, Δlog-odds = −4.03)
>
> 여기서 H3K27ac와 DNase는 가파르게 떨어지는 반면 H3K4me1은 거의 변하지 않습니다. 이 패턴은 primed enhancer(활성화될 수 있는 후성유전학적 특성을 갖춘 인핸서)의 특성은 부분적으로 유지되지만 활성 인핸서로서의 조절 기능은 상실되었음을 시사합니다. 관련 트랙 전반의 요약 순위를 매길 때는 `∑ |ΔS_f| × w_f` 같은 가중 합산(weighted aggregation)이나 배경 다형성(polymorphism)에 대해 보정된 경험적 E-값으로 여러 실험 분석법의 신호를 통합합니다.

---

## 아키텍처의 발전: dilation, 염기 해상도 및 3차원 접힘 CNN

### dilated convolution, 잔차 블록 및 다중 규모 설계

합성곱 아키텍처를 더 긴 문맥과 더 세밀한 뉴클레오타이드 정밀도로 확장하는 데에는 세 가지 핵심 메커니즘이 바탕이 되었습니다. 표준 합성곱은 깊이에 따라 수용장이 선형으로만 넓어지므로 너비 3 커널(kernel)을 쌓아도 3 bp, 5 bp, 7 bp 순으로 커질 뿐이어서 인핸서와 프로모터를 연결하려면 수만 개 층이 필요합니다. 아트루스 합성곱(atrous convolution)으로도 불리는 **dilated convolution**(커널 요소 사이에 간격을 두어 수용장을 넓히는 확장 합성곱)은 필터 계수 사이에 균일한 간격을 삽입해 dilation rate 1에서 `[i, i+1, i+2]`, dilation rate 2에서 `[i, i+2, i+4]`, dilation rate 4에서 `[i, i+4, i+8]` 위치를 표본 추출합니다. 층마다 dilation rate를 기하급수적으로 늘리는 이 간격 설계 덕분에 매개변수 수를 늘리거나 해상도를 크게 낮추는 pooling으로 염기 수준 해상도를 버리지 않고도 깊이에 따라 수용장이 지수적으로 확장됩니다. 스킵 연결(skip connection)이라고도 하는 **잔차 연결**(residual connection)은 층의 입력을 변환된 출력에 직접 더합니다(`y = F(x) + x`). 직접 스킵 경로는 수십 개 층을 통과하는 기울기 흐름(gradient flow)을 보존해 더 깊은 신경망이 학습 중 점진적인 개선을 깔끔하게 학습하도록 돕습니다. 다중 규모(multi-scale) 병렬 분기는 좁은 필터(4–8 bp)와 넓은 필터(16–20 bp)를 동시에 적용하여 같은 단계 안에서 짧은 핵심 motif와 확장된 복합 결합 부위를 함께 포착합니다. 이러한 구성 요소를 결합하면서 CNN은 정확한 1-bp 해상도로 안쪽을 확대하는 방향과 메가염기 규모의 3차원 염색질 구조로 바깥쪽을 넓히는 두 반대 방향으로 동시에 발전했습니다.

<iframe src="../assets/animations/dilated-convolution.html?v=2" title="dilated convolution이 수용장을 넓히는 과정을 보여 주는 애니메이션" loading="lazy" style="display:block;width:100%;height:546px;margin:1.5em 0 1em;border:0">

![동일한 DNA 서열에서 일반 합성곱 4개 층과 dilated convolution 4개 층의 수용장 비교](../assets/animations/dilated-convolution.png)

</iframe>

두 신경망 모두 같은 DNA 위에 너비 3 필터 4개 층을 쌓습니다. 간격이 없으면 마지막 칸이 보는 범위는 9 bp에 그칩니다. 반면 dilation rate를 1, 2, 4, 8로 두 배씩 늘리면 똑같은 가중치 수로 31 bp를 포괄해 두 motif를 모두 포함합니다. 애니메이션에서 노란색은 각 층에서 추가되는 연결을 표시합니다.

### 염기 해상도 *cis*-조절 구문: BPNet, ChromBPNet, ProCapNet

DeepSEA와 Basenji가 128–200 bp bin 단위로 신호를 집약하는 반면 단백질–DNA 교차결합(protein–DNA cross-linking)과 효소 절단은 단일 뉴클레오타이드 정밀도로 일어납니다. **BPNet**([Avsec et al. 2021b](https://doi.org/10.1038/s41588-021-00782-6))은 공간 풀링을 완전히 없애고 1,000-bp DNA 입력 위에 아홉 개의 dilated 잔차 합성곱 층을 쌓아 생쥐 배아줄기세포(embryonic stem cell)에서 Oct4, Sox2, Nanog, Klf4의 네 가지 만능성 인자(pluripotency factor)에 대한 가닥 특이적(strand-specific) 단일 염기 해상도 ChIP-nexus 결합 프로파일을 예측했습니다(**그림9-4**). 예측을 염기별 footprint(단백질 결합 등의 영향을 반영하는 염기별 실험 신호 패턴)의 정확한 위치별 신호 형태를 포착하는 다항분포 기반 프로파일 헤드(multinomial profile head)와 전체 read 수를 포착하는 스칼라 로그 카운트 헤드(scalar log-count head)로 분리함으로써 read count가 높은 유전체 영역이 motif 형태 학습을 독점하는 현상을 방지했습니다. BPNet에 DeepLIFT/SHAP과 TF-MoDISco를 적용해 각 뉴클레오타이드를 실제 모델 기여도 점수로 가중한 motif 표현인 **기여도 가중치 행렬**(Contribution Weight Matrix, CWM)을 도입하자 유연한 *cis*-조절 구문이 드러났습니다. Sox2 motif가 인접한 Nanog 결합을 비대칭적으로 증폭하는 방향성을 갖는 협동적 결합(directional cooperativity)과 함께 B-DNA 이중 나선의 한 바퀴에 해당하는 약 10.5-bp 나선 주기성(helical periodicity)이 Nanog–Nanog 간격에서 발견되었으며 이는 CRISPR 기반 motif 간격 변이 도입 실험으로 직접 검증되었습니다([Avsec et al. 2021b](https://doi.org/10.1038/s41588-021-00782-6); **그림9-5**). 이 염기 해상도 설계를 chromatin accessibility로 확장하자 큰 실험적 교란 요인(confounder)이 드러났습니다. Tn5 전위효소(Tn5 transposase, ATAC-seq)와 DNase I(DNase-seq)은 뚜렷한 내재적 DNA 서열 절단 편향(sequence cut bias)을 지녀 단순 모델이 이를 전사인자 motif로 오인하기 때문입니다. **ChromBPNet**([Pampari et al. 2024](https://doi.org/10.1101/2024.12.25.630221))은 닫힌 염색질(closed chromatin) 절단 데이터로 학습해 고정한 배경 효소 편향 하위 모델(submodel)을 이용해 관측된 접근성의 로그 프로파일에서 효소 편향 성분과 생물학적 조절 성분을 분리하는 **Tn5 및 DNase I 편향 분해**(Tn5 and DNase I bias factorization)를 dilated CNN(512개 필터와 8개 dilated 층으로 2,114-bp 입력에서 1,000-bp 프로파일 예측) 안에 구현하여 이 교란 요인을 해결했습니다(**그림9-6**). Tn5와 DNase I 편향을 분리해 제거하자 ATAC-seq과 DNase-seq 프로파일 사이의 서로 다른 실험 분석법 간 일치도(cross-assay concordance)가 극적으로 높아져 젠센–섀넌 거리(Jensen–Shannon distance, JSD)가 0.58에서 0.26으로 줄어들었고(**그림9-6**) read 수가 500만–2,500만 수준으로 적은 단일세포(single-cell) ATAC-seq pseudobulk(여러 단일세포의 데이터를 집계한 bulk 형태의 데이터)에서도 정확한 신호 imputation(관측이 부족하거나 누락된 데이터를 추정하는 과정)이 가능해졌습니다. 따라서 학습된 필터나 CWM이 효소 서열 편향이 아닌 실제 전사인자 결합을 반영하는지 확인하려면 닫힌 염색질 편향 분해에 더해 서로 다른 측정 원리에 기반한 ChIP-seq 검증 또는 CIS-BP motif 대조와 표적 CRISPR 변이 도입 실험을 결합해야 합니다. ChromBPNet은 dsQTL, caQTL, SPI1 bQTL에서 Enformer와 비슷하거나 더 나은 성능을 보였습니다. 세 지표는 각각 DNase 민감도, chromatin accessibility, SPI1 결합의 변화와 연관된 변이를 가리킵니다([Pampari et al. 2024](https://doi.org/10.1101/2024.12.25.630221)). 모델은 신경발달장애와 연관된 *de novo* 변이가 억제성 전사인자 NR2F1의 결합 부위를 새로 만든다고 예측했습니다. 연구진은 형질전환 생쥐 배아(transgenic mouse embryo)에서 리포터 실험(reporter assay)으로 인핸서 활성(enhancer activity)을 측정했습니다. 인핸서 활성은 검사한 DNA 서열이 리포터 유전자의 발현을 얼마나 강하게 일으키는지를 뜻합니다. 위험 allele이 있는 서열에서는 전뇌, 후뇌, 눈에서 이 활성이 사라졌습니다([Pampari et al. 2024](https://doi.org/10.1101/2024.12.25.630221); **그림9-7**). 동일한 염기 해상도 설계를 PRO-cap 전사 개시에 적용한 ProCapNet([Cochran et al. 2024](https://doi.org/10.1101/2024.05.28.596138))은 전사 개시 coverage(r = 0.72)와 프로파일 형태(JSD = 0.69)를 예측하며 ETS, YY1, NRF1, AP-1 결합 부위 내부에 숨겨진 전사 개시 관련 initiator submotif, 프로모터와 전사되는 인핸서가 공유하는 서열 어휘, *MYC* locus 등에서 서열 요소 간 비가산적 상호작용(epistasis)에 따른 TSS 사용 패턴의 재분배를 밝혀냈습니다. 예측한 DNA 접근성(accessibility) 프로파일은 실험 프로파일과 닮아 보여도 국소 서열에 의존하는 방식이 다를 수 있습니다. 연구자들은 염기를 가린 뒤 신호 프로파일의 도움을 받아 두 번째 모델이 그 염기를 얼마나 잘 복원하는지 확인했습니다. GM12878 세포와 K562 세포에서 시험했을 때 여러 조건에서 실험 트랙 대신 BPNet이나 AlphaGenome의 예측 트랙을 주면 가린 염기를 더 정확하게 복원했습니다([Cakmakci & Li 2026](https://doi.org/10.1093/bioinformatics/btag266)). 프로파일 모양의 일치도만 재는 척도는 이 차이를 놓칠 수 있습니다.

![128 bp 구간과 두 가닥의 단일 염기로 나타낸 같은 1,000 bp 영역, 모양은 같고 리드가 300개와 3,000개인 두 영역](../assets/figures/ch09_fig04_bins_and_single_bases.png)

**그림 9-4. 단백질이 앉은 자리를 보여 주는 단일 염기 해상도.** (a) 한 영역을 128 bp 구간과 단일 염기로 본 모습입니다. ChIP-nexus에서는 단백질이 결합한 motif의 양쪽에서, 가닥마다 한쪽씩 리드가 멈춥니다. 그래서 같은 구간에 든 motif도 구별할 수 있습니다. (b) BPNet은 프로파일의 모양과 리드 수를 따로 예측합니다. 두 영역의 모양이 같아도 리드 수는 크게 다를 수 있습니다. 신호는 시뮬레이션입니다.

![21 bp 떨어져 DNA 나선의 같은 면에 놓인 두 Nanog와 26 bp 떨어져 반대 면에 놓인 두 Nanog, 10.5 bp마다 높아지는 곡선](../assets/figures/ch09_fig05_helical_spacing.png)

**그림 9-5. 나선의 같은 면을 향할 때 서로 돕는 두 단백질.** (a) DNA는 10.5 bp마다 한 바퀴를 돕니다. 21 bp 떨어진 두 부위는 같은 면에 있고 26 bp 떨어진 두 부위는 반대 면에 있습니다. (b) 두 Nanog 단백질의 협동적 결합은 이 주기에 따라 오르내리고 거리가 멀어지면 약해집니다. 주황색 점은 (a)의 두 경우입니다. 곡선은 모식도입니다.

![보정 전 Tn5와 DNase I의 접근성 프로파일, 각 효소의 절단 선호도, 보정 후의 프로파일](../assets/figures/ch09_fig06_cutting_bias.png)

**그림 9-6. 프로파일에 남는 효소마다의 흔적.** 위는 한 부위에서 보정 없이 예측한 프로파일입니다. 가운데는 닫힌 염색질에서 학습한 각 효소의 절단 선호도입니다. 아래처럼 선호도를 제거하면 단백질이 motif를 덮은 자리에서 두 분석법이 같은 빈틈을 보여 줍니다. 거리(distance)는 ATAC-seq과 DNase-seq 프로파일 사이의 젠센–섀넌 거리로 발표된 값이며 작을수록 서로 비슷합니다. 프로파일은 시뮬레이션입니다.

![인핸서와 리포터를 넣은 생쥐 배아 두 마리로, reference allele에서는 전뇌, 후뇌, 눈이 활성이고 위험 allele에서는 비활성인 그림](../assets/figures/ch09_fig07_embryo_enhancer.png)

**그림 9-7. 배아에서 인핸서를 끄는 염기 하나.** 형질전환 생쥐 배아의 리포터 실험입니다. reference allele에서는 인핸서가 전뇌, 후뇌, 눈에서 리포터(초록색)를 발현시킵니다. 위험 allele(빨간색)에서는 이 활성이 사라집니다. ChromBPNet은 이 변이가 억제 인자 NR2F1의 결합 부위를 만든다고 예측했습니다. 점선 테두리는 이 결합이 예측임을 뜻합니다.

### 서열-3차원 genome 접힘 CNN: Akita, Orca, C.Origami

초기 1차원 염색질 CNN은 3차원 genome 조직화, 위상 연관 도메인(topologically associating domain, TAD), structural variant(SV, 염색체 구조 수준에서 발생하는 대규모 변이)에 따른 염색질 재배선을 예측하지 못했습니다. 세 가지 특화 아키텍처는 1차원 서열 인코더와 2차원 접촉 지도 디코더를 결합해 이 문제를 해결했습니다. **Akita**([Fudenberg et al. 2020](https://doi.org/10.1038/s41592-020-0958-x))는 약 1 Mb DNA 위의 Basenji형 1차원 dilated convolution 신경망 본체를 2,048-bp bin 해상도의 Hi-C 및 Micro-C 접촉 빈도 지도를 예측하는 2차원 dilated convolution 헤드와 짝지어 평가용 유전체 영역에서 Pearson R = 0.61, Spearman 상관계수(Spearman correlation coefficient) 0.56에 도달했습니다. Akita의 *in silico* mutagenesis는 서로 마주 보는 방향으로 배열된 CTCF motif(convergent CTCF motif)가 접힘 문법을 지배하여 비-CTCF motif보다 예측 접촉 지도에 3배 이상 강한 영향을 미침을 입증했습니다. Akita는 또한 *Lmo2*의 25-kb 결실(deletion, **그림9-8**)과 *Epha4*의 622-kb inversion(염색체 구간이 뒤집히는 변이)을 포함해 인공적으로 제작된 SV가 일으키는 염색질 도메인 재배치를 재현했습니다. **Orca**([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4))는 1 Mb에 걸친 4-kb bin부터 256 Mb를 포괄하는 512-kb bin까지 아홉 개 중첩 공간 해상도에서 서열-3차원 접힘을 계층적으로 확장해 염색체 내부와 염색체 간 구조를 모두 포착했습니다. 평가용 영역에서 Orca는 H1 배아줄기세포에서 Pearson r = 0.78–0.85, 인간 포피 섬유아세포(foreskin fibroblast)에서 0.73–0.79를 달성했고 40.5-Mb 급성 골수성 백혈병(acute myeloid leukemia) inversion, *PAX3*/*WNT6*/*IHH* 사지 기형 재배열(rearrangement), *SOX9* 중복(duplication)을 포함해 300 bp에서 80–90 Mb에 이르는 SV를 정확히 예측했습니다. DNA 서열만으로는 서열 변화 없이 달라지는 세포 유형 특이적 루프를 예측할 수 없으므로 **C.Origami**([Tan et al. 2023](https://doi.org/10.1038/s41587-022-01612-8))는 DNA 서열과 함께 세포 유형 특이적 CTCF ChIP-seq 및 ATAC-seq 트랙을 입력받는 CNN–트랜스포머 멀티모달 인코더를 결합해 insulation score(특정 위치를 가로지르는 염색질 접촉 정도를 정량화하는 지표) r = 0.94, 상위 5,000개 루프 AUROC 0.92의 정확도로 2-Mb Hi-C 행렬을 *de novo* 예측했습니다(**그림9-9**). 이 모델은 학습에 포함되지 않은 세포 유형으로도 정확히 일반화되었으며 CUTLL1 세포의 T세포 백혈병 `t(7;9)` translocation(서로 다른 염색체 사이의 구간 교환)에서 일어나는 신생 TAD(neo-TAD) 형성까지 예측했습니다.

![두 도메인이 있는 접촉 지도와 그 사이 CTCF 부위를 포함한 25 kb가 결실되어 도메인이 하나가 된 접촉 지도](../assets/figures/ch09_fig08_folding_without_a_boundary.png)

**그림 9-8. 경계의 결실로 재배치되는 도메인.** 칸이 진할수록 더 자주 접촉합니다. 서로 마주 보는 CTCF 부위(삼각형)가 도메인의 양 끝입니다. 왼쪽에서는 인핸서와 유전자가 서로 다른 도메인에 있습니다. 오른쪽에서는 25 kb 결실로 그 사이의 CTCF 부위가 사라져 인핸서가 유전자에 닿을 수 있습니다. Akita는 *Lmo2*에서처럼 이런 변화를 서열만으로 예측합니다. 지도는 시뮬레이션입니다.

![DNA 서열은 같고 CTCF와 ATAC 트랙이 다른 두 세포 유형과 서로 다른 접촉 지도](../assets/figures/ch09_fig09_same_sequence_two_cell_types.png)

**그림 9-9. 두 세포 유형에서 다르게 접히는 같은 서열.** C.Origami는 DNA 서열을 그 세포 유형에서 측정한 CTCF, ATAC-seq 트랙과 함께 읽습니다. 여기서는 CTCF 부위 두 곳이 세포 유형 1에서만 결합되어 있어 도메인이 두 개 생기고 세포 유형 2에서는 하나만 생깁니다. 서열만 읽는 모델은 두 세포 유형에 같은 지도를 예측합니다. 트랙과 지도는 시뮬레이션입니다.

---

## 사례 연구: *TAL1* 및 *SORT1* locus의 비코딩 인핸서 mutation

실험적으로 충분히 검증된 두 locus인 체세포 변이(somatic variant, 개체의 발생 과정에서 생긴 변이)에 의한 발암성 삽입 locus와 대사 형질과 연관된 germline variant(생식계열을 통해 다음 세대로 전달될 수 있는 변이) locus는 비코딩 motif 생성이 유전자 발현을 어떻게 재배선하는지, 서열-기능 모델이 두 가지 변이 발생 맥락을 어떻게 해석하는지를 보여 줍니다. 소아 T세포 급성 림프모구 백혈병(T-cell acute lymphoblastic leukemia, T-ALL)에서는 일차 T-ALL 환자의 5.5%(146명 중 8명)에서 조혈 전사인자 발암유전자(oncogene) *TAL1*의 7.5 kb 상류("MuTE" locus)에 2–18 bp의 이형접합(heterozygous) 체세포 삽입이 반복적으로 발생합니다([Mansour et al. 2014](https://doi.org/10.1126/science.1259037); **그림9-10**). 이 짧은 비코딩 삽입은 *TAL1*의 코딩 엑손을 전혀 건드리지 않고 핵심 전사인자 MYB의 *de novo* binding motif를 만들어냅니다. MYB가 동원되면 CBP 아세틸전달효소(acetyltransferase)와 핵심 T-ALL 전사 조절 인자(GATA3, RUNX1 및 TAL1 자체 포함)가 조립되어 침묵 상태였던 유전자 간 영역(intergenic region)이 20-kb 이상의 비정상적인 H3K27ac super-enhancer로 전환됩니다. 이 super-enhancer는 *TAL1*의 한쪽 allele에서의 강력한 활성화(monoallelic activation)를 유발해 정상적인 T세포 분화를 차단합니다([Mansour et al. 2014](https://doi.org/10.1126/science.1259037); **그림9-10**). 현대 멀티모달 서열 예측기는 DNA 서열만으로 이 기전을 정확히 포착합니다. AlphaGenome은 단 한 번의 순전파에서 체세포 *TAL1* −7.5 kb 삽입(hg38 기준 `chr1:47,239,296:C>ACG`)이 유발하는 chromatin accessibility 증가, super-enhancer 영역에서의 H3K27ac 표지 증가, RNA 전사, 국소 접촉 변화를 모두 재현합니다([Avsec et al. 2026](https://doi.org/10.1038/s41586-025-10014-0)). germline variant를 대상으로 하는 복합 형질(complex trait) 유전학에서는 Basenji와 Basenji2가 사전 종양 코호트 없이 발견된 fine-mapping GWAS 인핸서 유전변이에서 유사한 활용 가능성을 입증했습니다. 혈장 저밀도 지단백(low-density lipoprotein, LDL) 콜레스테롤 및 심근경색(myocardial infarction) 위험과 강하게 연관된 1번 염색체 1p13 locus에서 실험적 fine-mapping은 `rs12740374`(G>T)를 인과적 비코딩 유전변이로 규명했습니다. minor T allele이 간세포에서 *de novo* C/EBP(CEBPA) 전사인자 결합 부위를 만들어 간 *SORT1*을 조절하는 인핸서를 활성화함으로써 VLDL 분비를 줄이고 심혈관 위험을 낮춥니다([Musunuru et al. 2010](https://doi.org/10.1038/nature09266); **그림9-11**). 종 간 학습을 적용한 Basenji2는 131-kb reference allele 서열과 alternate allele 서열만으로 `rs12740374`를 점수화하여 실험 기전과 일치하는 간세포 특이적 인핸서 염색질 표지 증가와 *SORT1* 전사 증가를 수초 만에 예측했습니다([Kelley 2020](https://doi.org/10.1371/journal.pcbi.1008050)). 마찬가지로 초기 Basenji는 다발성 경화증 GWAS credible set(설정된 사후확률 수준을 충족하도록 구성한 인과변이 후보 집합) 안에서 `rs78461372`(C>G)를 우선순위화하여 면역세포에서 *GPR65* CAGE 발현을 선택적으로 높이는 ETS binding motif 생성을 예측했습니다([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)). *TAL1*의 체세포 super-enhancer 생성과 *SORT1* 및 *GPR65*의 germline variant GWAS fine-mapping 전반에서 합성곱 모델은 방대한 유전변이 목록을 특정 전사인자, 세포 계통, 후보 표적 유전자로 좁히는 동시에 모델과 실험이 어긋날 때마다 기능적 검증이 필수적임을 보여 줍니다.

![꺼져 있는 TAL1의 정상 allele과 7.5 kb 상류에 삽입이 있어 켜진 allele, 그리고 8명을 표시한 환자 146명의 띠](../assets/figures/ch09_fig10_tal1_insertion.png)

**그림 9-10. *TAL1*을 켜는 염기 몇 개의 삽입.** (a) 백혈병 세포 하나에 있는 두 allele입니다. 2–18 bp의 삽입(빨간색)이 MYB 결합 부위를 만들고 MYB가 CBP를 불러옵니다. CBP는 20 kb가 넘는 구간에서 히스톤을 아세틸화하고(초록색 점) 이 allele만 전사됩니다. 거리는 비율에 맞췄지만 뉴클레오솜, 단백질, 삽입은 확대했습니다. (b) 이런 삽입이 있는 일차 T세포 급성 림프모구 백혈병 환자(빨간색)입니다.

![혈관 옆에 있는 두 간세포로, G allele에서는 SORT1 mRNA가 적고 지단백질 입자가 많으며 T allele에서는 그 반대인 그림](../assets/figures/ch09_fig11_sort1_in_the_liver.png)

**그림 9-11. 간의 염기 하나에서 혈중 콜레스테롤까지.** `rs12740374`의 T allele(빨간색)은 C/EBP 결합 부위를 만듭니다. 인핸서(주황색)가 활성화되고 간세포는 *SORT1* mRNA(초록색)를 더 많이 만듭니다. 그러면 VLDL을 덜 분비하고 혈중 LDL이 낮아집니다. 입자와 mRNA의 수는 모식적이며 인핸서와 *SORT1*의 거리는 비율에 맞추지 않았습니다.

---

## 합성곱 조절 모델의 남은 한계

CNN이 131-kb 정량적 트랙(Basenji2; **표9-1**), 효소 편향을 제거한 1-bp footprint(ChromBPNet; **그림9-6**), 서열 기반 3차원 접힘(Akita와 Orca; **그림9-8**)으로 확장된 뒤에도 서열 단독 신경망에는 뚜렷한 생물학적 경계와 해석에 특히 주의해야 하는 상황이 남아 있습니다. 첫째, 선형 DNA 서열만으로는 *trans*-acting 인자의 활성을 결정하는 세포 상태를 알 수 없습니다. 모델은 특정 전사인자가 환자 조직에서 실제로 발현되는지, 활성 신호 전달 연쇄 반응에 의해 인산화(phosphorylation)되었는지, 호르몬이나 스트레스, 염증 자극에 반응해 세포질에 격리되어 있는지 관찰할 수 없습니다. 둘째, Akita와 Orca가 서열에 내장된 TAD 구조와 CTCF 루프 앵커(loop anchor)를 모델링하더라도 유효 수용장이 32–40 kb인 1차원 염색질 및 CAGE CNN은 장거리 어텐션(attention) 층 없이는 수백 킬로염기에서 수 메가염기에 걸쳐 작용하는 원거리 인핸서를 여전히 놓칩니다(10장). 셋째, 대부분의 서열-염색질 CNN은 allele 특이적 유전체 각인(genomic imprinting), 노화 연관 CpG 섬(CpG island) 메틸화 표류(methylation drift), 세포 분열을 거쳐 전파되는 세포 계통의 이력을 반영하는 염색질 표지 같은 유전성 후성유전 기억(epigenetic memory)을 반영하지 못합니다. 넷째, 공개 ENCODE 및 Roadmap 학습 자료는 여전히 K562 및 HepG2 같은 암 유래 세포주와 GM12878 같은 불멸화 림프아구양 세포주(immortalized cell line), 그리고 유전자가 밀집한 진정염색질(euchromatin)에 크게 치우쳐 있어 포함되지 않은 일차 세포(primary cell) 상태, 급격한 발생 전환기, constitutive heterochromatin이나 Alu 및 LINE 계열 같은 반복 전이인자(transposable element)에서는 신뢰도가 떨어집니다. 따라서 유전변이가 read 매핑이 어려운 반복 서열 안에 놓이거나 주변 유전체 영역에서 모델 학습에 사용된 실험 신호가 부족하거나 학습 데이터 집합에 없는 일차 세포 유형을 표적으로 할 때는 예측의 불확실성이 커집니다. 또한 중첩되는 실험 분석법으로 학습된 여러 서열 모델(예: DeepSEA, Basset, ChromBPNet, Basenji2)이 유전변이 변화 방향에서 서로 엇갈릴 때도 신뢰도가 낮아집니다. 기저 확률이 낮은 트랙에서는 큰 상대적 log-odds 변화에도 확률값의 직접적인 차이가 작게 보일 수 있으므로 유전변이를 선별할 때는 경험적 E-값과 상대적 fold change를 반드시 함께 확인해야 합니다.

DeepSEA와 Basset의 국소 염색질 분류기에서 Basenji2의 131-kb 정량적 트랙, BPNet과 ChromBPNet의 1-bp *cis*-조절 구문, Akita, Orca, C.Origami의 3차원 접힘 예측에 이르기까지 합성곱 모델은 가공되지 않은 DNA 서열에 풍부한 계층적 조절 논리가 담겨 있음을 입증했습니다. 이를 통해 실제 체세포 변이 및 germline variant와 관련된 질환 locus(*TAL1*, *SORT1*, *GPR65*; **그림9-10**, **그림9-11**)에서 인과 전사인자와 조직을 지목하는 한편 임상 해석에는 eQTL colocalization(GWAS 연관 신호와 eQTL 신호가 동일한 인과변이를 공유하는지 평가하는 분석), lentiMPRA, CRISPR perturbation, 환자 RNA-seq 같은 독립적인 실험 방법을 통한 검증(orthogonal validation)이 여전히 필수 불가결함을 확인했습니다. dilated convolution의 32–40 kb 수용장 한계를 넘어 수백 킬로염기에서 1메가염기 전체에 걸쳐 인핸서와 프로모터를 연결하려면 10장에서 다루는 장거리 트랜스포머와 멀티모달 아키텍처가 필요합니다.
