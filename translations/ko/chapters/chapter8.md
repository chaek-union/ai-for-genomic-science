# 8장. 유전체학에서 딥러닝의 부상

수십 년 동안 계산생물학자들은 JASPAR 같은 데이터베이스에 전사인자(transcription factor, TF) 결합 부위(binding site)를 정리하고 위치 가중치 행렬(position weight matrix, PWM)로 새로운 DNA 서열을 스캔하여 유전자 조절 요소(gene regulatory element)를 찾아냈습니다. 목록 기반의 이 접근법은 잘 규명된 motif(특정 생물학적 기능이나 분자 결합과 관련된 특징적인 서열 패턴)를 포착했지만 유전체 실험에서는 데이터베이스에 일치하는 패턴이 없는 활성 인핸서(enhancer)가 계속 발견되었습니다. 조직마다 DNA 서열이 동일한데도 많은 조절 요소는 제한된 발생 시기나 특정 세포 계통(cell lineage)에서만 작동했습니다. 또한 비코딩(non-coding) 질환 유전변이(variant)는 고정된 위치 가중치 행렬로는 표현할 수 없는 motif 간격이나 인접 서열(flanking sequence) 의존성을 통해 반복적으로 작용했습니다. 2015년 무렵 네 가지 신경망(neural network) 모델이 등장하면서 조절 유전체학(regulatory genomics)은 DNA의 염기서열 자체에서 직접 학습하는 end-to-end 학습(end-to-end learning)으로 전환되었습니다. DeepBind는 927개 단백질 모델에 걸쳐 14–101 nt 서열 구간(window)에서 전사인자와 RNA 결합 단백질(RNA-binding protein)의 서열 결합 특이성(binding specificity)을 예측했습니다([Alipanahi et al. 2015](https://doi.org/10.1038/nbt.3300)). DeepSEA는 1,000-bp window에서 919개 염색질(chromatin) 프로파일을 동시에 예측했고([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)) Basset은 600-bp 서열에서 DNase-seq 데이터가 확보된 164개 세포 유형의 chromatin accessibility(염색질이 단백질 등의 접근을 허용하는 정도)를 예측했으며([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115)) DanQ는 합성곱 필터(convolutional filter)와 양방향 장단기 메모리(bidirectional long short-term memory, LSTM) 신경망을 결합해 DeepSEA와 동일한 919개 표적을 예측했습니다([Quang & Xie 2016](https://doi.org/10.1093/nar/gkw226)). 가공되지 않은 뉴클레오타이드 문자열을 입력으로, 측정된 생화학적 신호를 출력으로 삼아 공개 후성유전체(epigenome) 지도에서 학습된 이 신경망들은 대표적인 결합 motif를 자동으로 복원하는 동시에 고차 조합(higher-order combination)과 가변적인 motif 간격, 국소 주변 서열 환경까지 포착했습니다. 이러한 모델이 어떻게 작동하는지 평가하려면 후성유전체 분석법이 무엇을 측정하는지, 전장 genome 프로파일링과 개별 유전변이의 기능적 perturbation(유전자나 세포 상태에 의도적 변화를 가하는 조작)에서 실험 규모와 비용이 어떻게 다르게 증가하는지, 서열-기능 모델(sequence-to-function model)이 어떻게 인코딩되고 학습되며 점수화되고 해석되는지를 살펴보아야 합니다.

---

## 조절 요소 매핑의 생물학적 난제

인간 세포의 유전자 발현은 비코딩 genome 전반에 흩어져 있는 *cis*-조절 요소(*cis*-regulatory element)에 의존합니다. 여기에는 유전자가 언제, 어디서, 얼마나 강하게 전사될지를 제어하는 프로모터(promoter), 전사인자 동원을 통해 수 킬로염기 떨어진 표적 유전자의 전사를 증가시키는 원거리 조절 요소인 **인핸서**(enhancer), 사일런서(silencer), 인슐레이터(insulator)가 포함됩니다. 대규모 후성유전체 매핑을 통해 참조 조직 전반에 걸쳐 대부분의 후보 요소가 목록화되었습니다. ENCODE 3단계에서는 926,535개의 인간 후보 *cis*-조절 요소(candidate *cis*-regulatory element, cCRE)를 주석화했고 ENCODE 4단계에서는 다양한 생물 시료(biosample)에 걸쳐 그 목록을 237만 개 이상으로 확장했습니다. 이 목록의 모든 cCRE에는 chromatin accessibility나 히스톤 표지(histone mark) 같은 생화학적 프로파일이 붙어 있지만 직접적인 기능적 perturbation이나 리포터 검증(reporter validation)을 거친 후보 요소는 소수의 인간 세포 유형에서 약 1–2%에 불과합니다. 실험당 하나의 생물 시료에서 전사인자나 변형된 히스톤이 DNA의 어느 위치에 결합하는지 전장 유전체 수준으로 규명하는 **염색질 면역침강 시퀀싱**(chromatin immunoprecipitation sequencing, ChIP-seq)으로 생화학적 표지를 매핑하는 데에는 보통 시료당 미화 500–1,000달러의 비용이 들고 세포 준비부터 시퀀싱(sequencing)까지 1–2주가 소요됩니다. 따라서 200개 세포 유형에서 10가지 히스톤 변형(histone modification)을 프로파일링하려면 후속 분석(downstream analysis)을 시작하기도 전에 2,000건의 전장 유전체 실험과 미화 100만–200만 달러가 필요합니다. 희귀 신경세포 아형이나 일시적 배아 발생 단계, 희귀 질환 환자의 일차 조직(primary tissue) 생검처럼 질환과 직결되는 많은 생물 시료는 여전히 ChIP-seq에 필요한 세포 수를 확보하기 어렵거나 아예 구할 수 없습니다. 기능적 유전변이 검증은 reference allele(참조 genome의 해당 위치에 존재하는 서열 형태)과 alternate allele(해당 위치에서 관찰되는 참조 서열과 다른 형태)을 세포 모델이나 리포터 라이브러리에 도입하는 데 분석당 수주에서 수개월이 걸리므로 훨씬 가파른 병목을 만듭니다. 전장 유전체 생화학 지도와 아직 측정되지 않은 세포 상태 또는 개별 환자 유전변이 사이의 간극을 메우려는 필요성이 예측형 **서열-기능 모델**(sequence-to-function model)의 개발로 이어졌습니다. 이 모델은 기존 실험 통합 데이터 모음에서 학습되어 가공되지 않은 DNA 서열만으로 염색질 상태, 전사인자 결합, 리포터 활성을 직접 예측하는 신경망입니다. 한 번 학습된 서열 모델은 임의의 locus(genome상의 특정 위치 또는 영역)나 후보 유전변이를 밀리초 단위로 평가하여 표적 wet-lab 검증이 필요한 소수의 핵심 가설을 우선순위화합니다.

---

## 후성유전체 분석법과 컨소시엄

### 후성유전체학의 범위

**후성유전체**(epigenome)는 DNA와 히스톤 단백질에 가해지는 화학적 변형과 더불어 기저 뉴클레오타이드 서열을 바꾸지 않고 전사를 조절하는 chromatin accessibility 상태를 포괄합니다. 한 개체의 거의 모든 체세포(somatic cell)는 동일한 genome을 공유하지만 세포 유형 특이적 후성유전체 상태 덕분에 신경세포(neuron), 간세포(hepatocyte), 심근세포(cardiomyocyte)는 같은 DNA에서 서로 다른 전사 프로그램(transcriptional program)을 실행합니다. 히스톤 꼬리(histone tail)를 따라 일어나는 메틸화(methylation)와 아세틸화(acetylation) 같은 히스톤 변형은 염색질 전반에서 서로 다른 조절 부류를 표시합니다. H3K4me3는 활성 프로모터를, H3K27ac는 활성 인핸서와 활성 프로모터를 모두 표시하며 H3K4me1은 primed enhancer(활성화 준비 상태의 인핸서) 또는 활성 인핸서를, H3K27me3는 폴리콤(Polycomb) 억제 영역을, H3K9me3는 constitutive heterochromatin(비교적 지속적으로 응축된 상태를 유지하는 이질염색질)을 표시합니다. H3K27ac는 활성 프로모터와 활성 인핸서 모두에 나타나므로 둘을 구별하려면 보통 H3K27ac와 함께 H3K4me3 대비 H3K4me1 비율이 높은지를 함께 확인해야 합니다. **Chromatin accessibility**는 뉴클레오솜(nucleosome)이 결핍되거나 재구성된 구간에서 DNA가 전사인자와 핵산분해효소(nuclease)에 물리적으로 열려 있는 상태를 뜻하며 **DNase-seq**(DNase I 핵산내부분해효소인 endonuclease에 의한 절단)과 **ATAC-seq**(assay for transposase-accessible chromatin using sequencing, Tn5 전위효소인 transposase를 이용해 어댑터를 삽입)으로 전장 유전체에서 매핑합니다. DNA 메틸화(DNA methylation)는 주로 CpG 이염기 서열(CpG dinucleotide)의 사이토신에 메틸기를 부착하며 유전자 프로모터 전반에 집중될 때 전사 침묵(transcriptional silencing)과 상관관계를 보입니다. 전사인자 ChIP-seq은 인자 특이적 항체를 사용해 genome 전반에서 직접적인 단백질–DNA 점유(protein–DNA occupancy)를 매핑하여 주어진 생물 시료에서 어떤 조절 단백질이 열린 염색질을 점유하는지 밝혀냅니다. 이러한 생화학적 측정값들이 모여 서열-기능 신경망이 DNA 서열만으로 예측하도록 학습하는 레이블이 부여된 예측 표적을 구성합니다.

### 비코딩 유전변이의 후성유전체적 기전

6장과 7장에서 살펴보았듯이 인간 genome의 약 98%는 비코딩 영역이며 복합 형질(complex trait)과 흔한 질환의 전장 유전체 연관 분석(genome-wide association study, GWAS) 신호 대부분이 단백질 코딩 엑손(protein-coding exon) 바깥에 놓입니다. 조절 영역 안에서 단일 뉴클레오타이드 치환(single-nucleotide substitution)이 일어나면 전사인자 binding motif가 사라져 인핸서의 조절 활성이 감소할 수 있습니다. 반대로 단일 염기 변화가 *de novo* 결합 부위를 새로 만들어 활성 인자나 염색질 구조 조절 단백질(architectural protein)을 이소성으로(ectopically) 동원할 수도 있습니다. 또한 유전변이는 국소 뉴클레오솜 배치(nucleosome positioning)와 chromatin accessibility를 재구성해 인접 조절 요소가 전사 기구(transcriptional machinery)와 결합하는 능력을 바꿀 수 있습니다. 핵심 binding motif가 그대로 남아 있더라도 인접 결합 부위 사이의 간격이나 방향을 바꾸는 삽입, 결실, 점변이(point variant)는 협동적 복합체 형성(cooperative complex assembly)을 약화할 수 있습니다(**그림8-1**). 따라서 비코딩 서열 변화를 분자적 결과와 연결하는 과제는 여러 세포 유형에 걸친 서열-기능 매핑 문제입니다. 서열이 chromatin accessibility, 히스톤 표지, 전사인자 결합을 어떻게 결정하는지 예측하면 단순한 유전체 좌표를 검증 가능한 기전적 가설로 전환할 수 있습니다. 이러한 매핑이 없으면 비코딩 GWAS credible set(정해진 사후확률 수준을 충족하도록 구성한 후보 변이 집합)에서는 수십 개의 연관 유전변이가 linkage disequilibrium(LD, 서로 다른 locus의 allele 사이의 비무작위적 연관)만으로 구별되지 않은 채 남기 쉽습니다. 서열 기반 모델은 reference allele 서열과 alternate allele 서열에서 직접 allele 특이적 생화학 변화를 추정하여 이 병목을 해소합니다.

![결합 부위가 사라지거나 생기거나 간격이 바뀌거나 뉴클레오솜에 덮이는 네 경우의 reference DNA와 alternate DNA](../assets/figures/ch08_fig01_how_variants_act.png)

**그림 8-1. 비코딩 변이가 DNA에 결합하는 단백질을 바꾸는 방식.** 상자는 결합 부위(연한 상자는 사라진 부위), 타원은 그 부위에 결합하는 단백질, 빨간색은 변이입니다. 변이는 결합 부위를 없애거나 새로 만들 수 있습니다. 이웃한 두 부위의 간격을 벌려 두 단백질이 서로 닿지 않게 할 수도 있습니다. 또한 뉴클레오솜(회색)을 옮겨 온전한 부위를 덮게 할 수도 있습니다. 위치는 예시입니다.

### ENCODE 프로젝트와 후성유전체 데이터

2003년에 출범한 **DNA 요소 백과사전**(Encyclopedia of DNA Elements, ENCODE) 컨소시엄은 표준화된 분석법과 통일된 처리 파이프라인을 사용하여 인간 genome 전반의 생화학적 및 기능적 요소를 체계적으로 목록화하고자 했습니다. 2012년 ENCODE 2단계에 이르러 컨소시엄은 널리 연구되는 세포주 전반에서 수천 건의 공개 ChIP-seq, DNase-seq, RNA-seq 데이터셋을 발표했습니다. 2012년 공개 자료의 초기 3차원 염색질 접촉 지도(3D chromatin contact map)는 주로 5C와 ChIA-PET에 의존했습니다. 시퀀싱 비용이 낮아지고 해상도가 개선되면서 ENCODE 3단계와 4단계에서는 대규모 Hi-C 염색질 입체 구조(chromatin conformation) 프로파일링이 크게 확대되었습니다. ENCODE 3단계(2020년)에 이르러 이 자원은 500개 이상의 세포 및 조직 유형에 걸친 5,900건 이상의 실험과 926,535개의 인간 cCRE로 성장했습니다. ENCODE 4단계는 10,000건 이상의 실험과 237만 개 이상의 cCRE를 넘어섰습니다. 로드맵 후성유전체 프로젝트(Roadmap Epigenomics Project) 같은 상호보완적 컨소시엄은 불멸화 세포주(immortalized cell line)에 부족했던 일차 조직과 발생 세포 계통 자료를 보강했습니다. 표준화된 peak calling(실험 신호가 집중된 구간을 탐지하는 과정)과 신호 정규화(signal normalization), 공개 접근성은 이 데이터셋들을 가공되지 않은 서열과 실험으로 측정한 염색질 활성을 짝지어 레이블을 부여한 수백만 개의 DNA 서열 구간(window)으로 탈바꿈시켰습니다. ENCODE와 Roadmap 이전에는 조절 유전체학의 머신러닝(machine learning) 방법이 소수의 genome 영역이나 세포주만 다루는 작고 이질적인 데이터셋에 제약되었으나 균일한 전장 유전체 통합 데이터 모음이 심층 신경망에 필요한 학습 규모를 제공했습니다.

---

## 실험 규모 확대의 한계

### 전장 genome 프로파일링 대 개별 locus의 기능적 perturbation

조절 유전체학에서 흔히 혼동하는 지점은 전장 genome 후성유전체 매핑의 규모 확대 방식과 개별 locus 기능 검증의 규모 확대 방식을 같은 것으로 여기는 것입니다. 인간 genome은 약 30억 염기쌍에 걸쳐 있으며 각각 200–500 bp 길이의 후보 조절 영역을 대략 100만–200만 개 품고 있습니다. 이 요소들의 조절 활성은 200개 이상의 인간 세포 유형, 여러 발생 단계, 그리고 호르몬이나 스트레스, 질환 신호 같은 다양한 환경 자극에 따라 뚜렷하게 달라집니다. ChIP-seq, DNase-seq, ATAC-seq은 전장 유전체 분석법이므로 단 한 번의 ChIP-seq 실험으로 한 세포 유형 안의 모든 후보 조절 영역을 동시에 프로파일링합니다. 전장 유전체 시퀀싱은 개별 영역마다 별도 실험 비용이 발생하지 않으므로 200개 세포 유형에서 10가지 염색질 표지를 프로파일링하는 데 2,000건의 실험과 미화 100만–200만 달러가 필요합니다. 조합 폭발(combinatorial explosion)이 일어나는 지점은 루시퍼라제 리포터, allele 특이적 CRISPR 편집, 내인성 인핸서 결실(endogenous enhancer deletion) 같은 개별 locus에 대한 기능적 perturbation입니다. 여기서는 개별 서열과 유전변이, 세포 유형의 조합마다 별도의 실험용 DNA construct나 perturbation 실험이 필요합니다. 100만 개의 조절 영역을 200개 세포 유형에서 개별 검증하려면 2억 건의 독립적인 기능 측정이 필요합니다(**그림8-2**). 여기에 여러 발생 단계나 환경적 노출을 더하면 필요한 실험 횟수는 수십 배에서 수천 배 이상 더 불어납니다. 후성유전체 프로파일링은 기저 조건에서 생화학적 표지가 어디에 놓여 있는지를 매핑하는 반면 기능적 perturbation은 특정 서열이나 allele이 전사 활성을 인과적으로 바꾸는지를 검증합니다. 예측 서열 모델은 측정되지 않은 세포 상태를 추정(impute)하고 관찰 기반 생화학 지도를 수백만 개의 미검증 allele에 대한 인과적 유전변이 효과로 연결하기 위해 모두 필요합니다.

![세포 유형과 유전체를 두 축으로 한 표 열 장에서 한 행을, 세포 유형과 조절 영역을 두 축으로 한 표에서 한 점을 표시한 그림](../assets/figures/ch08_fig02_profiling_and_perturbing.png)

**그림 8-2. 유전체 전체를 읽는 실험과 한 영역만 읽는 시험.** (a) ChIP-seq 실험 하나는 한 세포 유형에서 표지 하나를 유전체의 모든 위치에서 측정합니다. 표 한 장의 한 행 전체(파란색)에 해당합니다. (b) 개별 리포터 시험 하나는 한 세포 유형에서 한 영역만 측정합니다. 점 하나(주황색)에 해당합니다. 신호는 예시입니다.

### 고처리량 리포터 분석법과 합성 조절 요소 설계

평균적인 인간 genome은 참조 조립 서열(reference assembly)과 비교해 400만–500만 개의 single-nucleotide variant(단일 뉴클레오타이드 변이, SNV)를 지니고 있어 모든 비코딩 allele을 수백 개 조직에서 개별 리포터로 검증하는 것은 불가능합니다. 단 하나의 유전변이를 실험적으로 검증하려면 reference allele과 alternate allele을 담은 실험용 DNA construct를 합성해 해당 세포 유형에 전달하고 전사 또는 염색질 변화를 정량화한 뒤 반복 실험과 여러 생물학적 조건에서 측정을 되풀이해야 합니다. 염색체 외부에서 수행하는 episomal MPRA(massively parallel reporter assay, 수천 개의 후보 서열을 병렬로 평가하는 리포터 분석법)와 자기전사 활성 조절 영역 시퀀싱(self-transcribing active regulatory region sequencing, STARR-seq)은 라이브러리당 미화 10,000–50,000달러로 수천에서 수만 개의 후보 서열을 병렬 검증합니다. 그러나 플라스미드 기반 reporter assay는 본래의 염색체 염색질 환경 밖에서 활성을 측정하므로 원거리 조절 요소와 프로모터 사이의 promoter looping을 반영하지 못하며 배양 세포 상태가 일차 조직과 다를 때 실제 *in vivo* 인핸서 효과를 놓칠 수 있습니다. MPRAflow 분석 파이프라인과 결합된 **렌티바이러스 기반 MPRA**(lentiviral MPRA, lentiMPRA)는 요소당 최소 50개의 고유 바코드를 붙여 164,000개에서 696,000개에 이르는 200-bp 후보 조절 서열을 숙주 genome에 직접 삽입함으로써 episomal 실험에서 발생하는 인위적 효과인 artifact(실험 조건이나 기술적 요인으로 발생한 비생물학적 신호나 왜곡)를 극복합니다. 이를 통해 약 2개월의 워크플로로 transfection(외부 DNA나 RNA를 세포 내로 도입하는 과정)이 까다로운 일차 세포와 분화된 신경세포에서도 측정이 가능합니다([Gordon et al. 2020](https://doi.org/10.1038/s41596-020-0333-5); **그림8-3**). 고처리량(high-throughput) 리포터 분석법 사이에서도 실험 설계와 분석 방법이 활성 인핸서의 판정 기준을 크게 좌우합니다. K562 세포에서 TilingMPRA, lentiMPRA, ATAC-STARR-seq, 전장 유전체 WHG-STARR-seq을 비교한 체계적 벤치마크에서는 주로 분석 파이프라인 차이 때문에 서로 다른 reporter assay에서 얻은 결과를 그대로 비교한 분석법 간 Jaccard 중첩도(Jaccard overlap)가 거의 0(최대 0.28)에 가까웠습니다([Zhang et al. 2025](https://doi.org/10.1186/s13059-025-03828-8)). 같은 연구에서는 WHG-STARR-seq이 실제로 genome의 56.15%만 유효하게 측정하며 GRO-cap으로 측정한 divergent transcription(인접한 전사 개시 위치에서 서로 반대 방향으로 진행되는 전사) 정보를 결합하면 활성 인핸서 검증률이 78–87%까지 높아진다는 사실도 밝혀졌습니다. 대규모 MPRA 통합 데이터 모음은 조절 DNA의 closed-loop(실험과 모델 설계가 순환하는 방식) 생성 설계(generative design)도 가능하게 했습니다. K562, HepG2, SK-N-SH 세포의 776,474개 MPRA 서열로 학습된 Basset 기반 convolutional neural network (CNN)인 Malinois(학습에서 제외한 데이터의 Pearson 상관계수 r = 0.88–0.89)는 CODA 설계 시스템을 구동해 51,000개의 합성 *cis*-조절 요소를 만들어냈습니다. 전향적 MPRA 검증에서 이 합성 요소들은 94.1%의 세포 유형 특이성(motif에 대한 페널티를 적용한 합성 설계는 92.4%)을 달성해 Malinois가 선별한 자연 유래 조절 요소(73.6%)와 자연 DNase 과민성 요소(40.6%)를 크게 웃돌았습니다([Gosai et al. 2024](https://doi.org/10.1038/s41586-024-08070-z); **그림8-4a**). 형질전환 생쥐(transgenic mouse)와 제브라피시(zebrafish)에서 *in vivo* 대뇌 피질 6층 특이성을 구현한 `synN1` 같은 합성 인핸서는 표적 세포의 활성화 motif와 비표적 세포의 억제 인자 motif를 짝지어 특이성을 확보했습니다. 예를 들어 K562에서는 GATA와 MEIS2의 조합이 자연 유래 조절 요소의 17.9%에 비해 합성 설계의 89.2%에서 나타났으며 HepG2에서는 HNF4A와 GFI1B의 조합이 자연 유래 조절 요소의 18.8% 대비 합성 설계의 64.6%에서 나타났습니다(**그림8-4b**). 이제 심층 서열 모델은 실제 실험 후속 검증에 앞서 수백만 개의 미검증 인간 유전변이를 걸러내는 핵심 계산 필터로 기능할 뿐만 아니라 유전변이 해석과 *de novo* 조절 서열 공학을 함께 이끕니다.

![플라스미드에 있는 리포터와 염색체의 뉴클레오솜 사이에 삽입된 리포터가 함께 있는 핵, 확대한 삽입 서열, 바코드 50개](../assets/figures/ch08_fig03_plasmid_or_chromosome.png)

**그림 8-3. 염색체 밖의 리포터와 염색체 안의 리포터.** 이전 분석법에서는 시험할 서열(주황색)이 플라스미드에 있습니다. lentiMPRA에서는 렌티바이러스가 그 서열을 염색체의 뉴클레오솜(회색) 사이에 삽입합니다. 사본마다 바코드가 있고 바코드는 리포터 RNA에서 읽습니다. 서열 하나를 서로 다른 바코드 50개 이상으로 측정하므로 삽입 위치와 바코드 자체의 영향이 줄어듭니다.

![네 집단의 세포 유형 특이성 막대, 그리고 표적 세포와 다른 세포에서 활성화 motif와 억제 motif를 가진 두 합성 요소](../assets/figures/ch08_fig04_designed_elements.png)

**그림 8-4. 표적 세포의 스위치와 다른 세포의 브레이크를 함께 가진 합성 요소.** (a) MPRA 시험에서 한 세포 유형에 특이적이었던 요소의 비율입니다. (b) 합성 요소에서는 표적 세포의 활성 인자가 자기 motif(주황색)에 결합하고 다른 세포의 억제 인자가 자기 motif(보라색)에 결합합니다. 막대는 두 motif를 모두 가진 합성 요소(남색)와 자연 요소(회색)의 비율입니다. 결합 모습은 모식도입니다.

---

## 서열-기능 모델링

### 진화적 보존과 서열 기반 모델

SIFT와 PolyPhen-2 같은 진화적 보존(evolutionary conservation) 기반 예측기(6장)와 CADD 같은 앙상블(ensemble) 주석 도구(7장)는 정화 선택(purifying selection)이 종 간에 뚜렷한 계통학적 신호(phylogenetic signal)를 남기는 단백질 코딩 유전변이에서 강력한 성능을 발휘합니다. 그러나 조절 DNA는 종 간 보존성이나 사전에 정의된 motif의 출현 횟수에 기반한 예측 방법의 성능을 제한하는 다른 진화적, 생화학적 규칙을 따릅니다. 조절 요소에서는 개별 전사인자 motif의 위치가 바뀌거나 결합 특이성이 비슷한 paralog 인자로 교체되더라도 포유류 전반에서 조직 특이적 인핸서의 조절 활성이 보존되는 결합 부위 교체(binding-site turnover)가 자주 일어납니다(**그림8-5**). 똑같은 8-bp motif라 하더라도 GC 함량이 높고 열린 인핸서 안에서는 전사를 활성화하지만 억제 motif나 뉴클레오솜 형성을 선호하는 서열에 둘러싸이면 활성이 없거나 오히려 억제적으로 작용할 수 있습니다. 전사 조절은 여러 공동 결합 인자(co-binding factor) 사이의 조합 논리에도 의존하며 이들의 공동 작용 효과는 비가산적(non-additive)이고 간격과 방향에 민감합니다. 단순히 motif 출현 횟수를 세는 방법은 결합 부위를 독립적으로 취급하므로 이러한 협동 의존성을 놓칩니다. 서열 기반 딥러닝(deep learning)은 가공되지 않은 뉴클레오타이드 서열 구간(window)을 측정된 후성유전체 또는 리포터 활성에 직접 대응시킵니다. 이어지는 기울기(gradient) 기반 학습은 실험 레이블(experimental label)로부터 개별 motif, 인접 서열 선호도, 조합 상호작용을 자동으로 찾아냅니다.

![motif의 위치가 서로 다른 인간, 생쥐, 소의 인핸서와 길이가 비슷한 출력 막대](../assets/figures/ch08_fig05_motif_turnover.png)

**그림 8-5. 결합 부위가 옮겨 가도 유지되는 인핸서의 출력.** 포유류 세 종의 같은 인핸서입니다. 색이 같은 상자는 같은 전사인자의 결합 부위이고 점선은 두 종이 공유하는 부위를 잇습니다. 부위가 옮겨 가거나 사라지거나 다른 부위로 바뀌어 정렬에서는 보존성이 낮게 보이지만 출력(남색)은 거의 같습니다. 부위와 출력은 예시입니다.

### 지도 학습 기반 서열-기능 예측

DNA는 {A, C, G, T}라는 네 글자 알파벳으로 이루어진 이산 서열(discrete sequence)이므로 구조화된 신호와 언어를 위해 설계된 신경망 아키텍처(architecture)가 DNA의 일차 서열에서 통계적 규칙성을 직접 학습할 수 있습니다. 지도 학습(supervised learning) 기반 서열-기능 설정에서 모델은 1세대 아키텍처의 600 bp나 1,000 bp처럼 고정된 유전체 서열 구간(window)을 입력받아 여러 세포 유형의 DNase-seq 접근성, 히스톤 변형 ChIP-seq, 전사인자 점유도 같은 실험 측정값을 동시에 예측합니다. 학습 과정에서는 학습용 염색체의 유전체 window와 실험 레이블을 짝지어 예측 오차(prediction error)를 최소화하도록 신경망 가중치(weight)를 조정하며 학습 중에 한 번도 보지 않은 평가용 염색체에서 일반화(generalization) 성능을 평가합니다. 2015–2016년에 발표된 네 가지 이정표 모델이 이 틀을 정립하고 핵심 절충점을 규정했습니다. DeepBind는 단백질 결합 마이크로어레이(protein-binding microarray), RNAcompete, ChIP-seq, HT-SELEX에서 얻은 14–101 nt의 짧은 서열로 538개 전사인자와 194개 RNA 결합 단백질을 포괄하는 927개 합성곱 모델을 학습했고 염기 수준 유전변이 해석을 위한 mutation map을 도입했습니다([Alipanahi et al. 2015](https://doi.org/10.1038/nbt.3300)). DeepSEA는 입력 window를 1,000-bp 유전체 window로 확장하고 ENCODE와 Roadmap 세포 유형에 걸친 919개 염색질 특성의 다중 과제(multitask) 예측을 수행해 관련 분석법 사이에 motif 표현을 공유하도록 했습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). Basset은 600-bp 입력에서 DNase-seq 데이터가 확보된 164개 세포 유형의 chromatin accessibility에 집중하여 1층 합성곱 필터가 알려진 motif를 스스로 재발견하고 새로운 세포 유형으로 신속한 전이 학습(transfer learning)을 지원함을 입증했습니다([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115)). DanQ는 합성곱 motif 스캔 층과 양방향 LSTM을 결합해 DeepSEA의 919개 표적을 예측함으로써 1,000-bp window 안에서 더 긴 거리의 motif 의존성을 포착했습니다([Quang & Xie 2016](https://doi.org/10.1093/nar/gkw226)). 참조 염색체에서 한 번 학습되고 나면 이 계열의 모든 모델은 새로운 실험 분석 없이도 새로운 genome 서열, 합성 DNA construct, 환자 유전변이에 점수를 매길 수 있습니다.

---

## 신경망을 위한 DNA 서열 인코딩

### 원-핫 인코딩

신경망은 수치 텐서(tensor)를 연산하므로 네 뉴클레오타이드 사이에 인위적인 순서 관계를 넣지 않고 DNA 문자열을 수치 행렬로 변환해야 합니다. 표준 표현 방식은 각 염기에 서로 직교(orthogonal)하는 4차원 이진 벡터(binary vector)를 배정하는 **원-핫 인코딩**(one-hot encoding)으로, `A = [1, 0, 0, 0]`, `C = [0, 1, 0, 0]`, `G = [0, 0, 1, 0]`, `T = [0, 0, 0, 1]`로 표현합니다. 이 표현을 따르면 4염기 서열 `ACGT`는 4 × 4 행렬이 되고 1,000-bp 유전체 window는 첫 번째 신경망 층에 바로 전달되는 4 × 1,000 행렬이 됩니다. 원-핫 인코딩은 서로 다른 모든 뉴클레오타이드 쌍을 정확히 같은 유클리드 거리(Euclidean distance, √2)에 놓아 모든 염기에 동등한 기하학적 지위를 부여합니다. 만약 뉴클레오타이드를 스칼라 정수(scalar integer, `A = 1, C = 2, G = 3, T = 4`)로 인코딩하면 잘못된 순서와 산술 구조가 끼어들어 A와 C가 A와 G보다 더 가깝다거나 A와 G의 중간점이 C와 같다는 그릇된 가정을 주입하게 됩니다(**그림8-6**). 원-핫 열에 대한 행렬 곱셈은 위치별 가중치를 합산하는 연산과 동일한 수학적 형태를 갖습니다. 따라서 원-핫 DNA 텐서를 스캔하는 단일 합성곱 필터의 선형 점수 계산은 위치별 로그 오즈(log-odds) 가중치를 합산하는 위치 가중치 행렬의 스캔 연산과 구조적으로 대응합니다. 이 대수적 대응 덕분에 원-핫 인코딩은 계산 효율이 높을 뿐 아니라 생물학적으로도 곧바로 해석할 수 있습니다.

![거리 1, 2, 3을 표시한 수직선 위의 염기와 모든 변의 길이가 같은 정사면체 꼭짓점에 놓인 염기](../assets/figures/ch08_fig06_distances_between_bases.png)

**그림 8-6. 정수가 만들어 내는 염기 사이의 거리.** (a) 1부터 4까지의 정수로 나타내면 A는 T보다 C에 가깝고 C는 A와 G의 한가운데에 놓입니다. (b) 원-핫 벡터는 정사면체의 꼭짓점이므로 어느 두 염기 사이의 거리도 √2, 곧 1.41입니다.

<iframe src="../assets/interactive/ch08-one-hot-encoder.html" title="대화형 DNA 원-핫 인코딩, 불확정 염기 N 처리 및 역상보 서열 탐색기" loading="lazy" style="display:block;width:100%;height:572px;margin:1.5em 0 1em;border:0">

![불확정 염기 N 표현 방식과 역상보 가닥 전환을 함께 보여 주는 대화형 DNA 원-핫 인코딩 행렬](../assets/interactive/ch08-one-hot-encoder.png)

</iframe>

짧은 DNA 문자열을 4 × L 원-핫 행렬로 인코딩하면 각 뉴클레오타이드에 고유한 이진 행이 배정되고 불확정 염기(ambiguous base) `N` 위치는 `[0, 0, 0, 0]` 또는 `[0.25, 0.25, 0.25, 0.25]`로 사상되며 역상보 가닥(reverse-complement strand)으로 전환할 때 열 순서가 반전됨과 동시에 A/T 채널과 C/G 채널이 서로 맞바뀌는 모습을 확인할 수 있습니다.

### 불확정 염기 표현과 가닥 대칭성

확정되지 않은 염기 `N`에서 원핫(one-hot) 서열은 영벡터 `[0, 0, 0, 0]`이나 균일 벡터 `[0.25, 0.25, 0.25, 0.25]`로 표현할 수 있습니다. 영벡터는 그 위치의 직접적인 항을 없애지만 이웃한 항과 필터(filter)에 생길 수 있는 편향은 남깁니다. 같은 DNA 조각의 반대 가닥을 5′에서 3′ 방향으로 읽어 보겠습니다. 이 서열은 원래 서열의 역상보 서열(reverse complement)이 됩니다. 조각 어디에든 피크(peak)가 있는지를 예측하는 값은 그대로 유지되어야 하며 이를 불변성(invariance)이라고 합니다. 위치별 예측은 좌표를 뒤집어야 하고 해당하는 경우에는 가닥 표지도 맞바꿔야 하며 이를 등변성(equivariance)이라고 합니다. 두 방향의 서열을 모두 학습에 쓰면 모델이 이 규칙을 익히는 데 도움이 됩니다. 매개변수를 공유하도록 신경망을 설계하면 계산 과정에서 이 규칙이 항상 성립하게 할 수도 있습니다([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)).

---

## 유전체 서열에 대한 딥러닝의 적합성

### 조절 생물학과 심층 아키텍처의 구조적 부합성

네 가지 생물학적 및 데이터적 특성은 유전체 조절 문제가 심층 신경망과 자연스럽게 맞아떨어지게 합니다. 첫째, ENCODE와 Roadmap Epigenomics 같은 공개 컨소시엄은 수백 개 세포 유형에서 가공되지 않은 서열과 표준화된 염색질, 접근성, 결합 측정값을 짝지어 레이블을 부여한 수백만 개의 학습 서열 구간(window)을 제공해 초기 생물정보학 모델의 소표본 한계를 극복했습니다. 둘째, *cis*-조절 조직화는 계층적 구조를 이룹니다. 단일 뉴클레오타이드가 모여 6–20 bp의 전사인자 binding motif를 이루고 인접 motif들이 결합해 50–200 bp의 조절 모듈(regulatory module)을 형성하며 원거리 모듈들이 수 킬로염기에서 수 메가염기에 걸쳐 프로모터의 전사 활성을 조율합니다. 다층 신경망 아키텍처는 초기 층에서 국소 서열 motif를 학습하고 깊은 층에서 고차 조합을 학습함으로써 이러한 생물학적 계층 구조를 그대로 반영합니다. 셋째, 상대적 motif 간격과 순서, 국소 인접 서열이 전사인자 동원과 협동 조립을 좌우합니다. 1차원 CNN은 이러한 국소 공간 패턴을 본래 구조대로 포착합니다(9장). 넷째, 원거리 인핸서–프로모터 소통과 스플라이싱(splicing) 조절은 수십에서 수백 킬로염기에 걸쳐 일어나므로 넓은 유전체 window 전반에서 정보를 통합할 수 있는 dilated convolution(커널 요소 사이에 간격을 두어 수용장을 넓히는 확장 합성곱)과 셀프 어텐션(self-attention) 아키텍처가 요구됩니다(10장). 데이터의 규모, 계층적 조합 구조, 국소 서열의 배열 규칙, 장거리 상호작용(long-range interaction)이라는 네 요소가 맞물려 딥러닝은 조절 유전체학 전반에서 수동 설계 규칙 집합을 앞질렀습니다.

### 진화적 보존 방법 및 앙상블 방법과의 비교

서열-기능 딥러닝을 진화적 보존 도구(6장) 및 앙상블 주석 방법(7장)과 비교하면 각 방법이 어디에서 강점을 발휘하는지 분명해집니다(**표8-1**). 세 가지 기술적 특성이 서열 기반 심층 신경망을 기존의 표 형식 데이터 기반 방법(tabular method)과 구별합니다. 자동 특성 학습(automatic feature learning)은 GC 함량, CpG 밀도, 사전에 정의된 motif의 출현 횟수를 수작업으로 설계하지 않고 실험 레이블로부터 서열 필터를 직접 도출합니다. 다중 과제 학습은 공유 신경망 본체(shared trunk)를 통해 수백에서 수천 개의 후성유전체 표지를 동시에 예측하며 positive 피크가 풍부한 분석 과제에서 학습한 특성 표현이 상대적으로 피크가 적은 전사인자 트랙의 표현에도 규제(regularization) 효과를 제공하도록 돕습니다. 전이 학습을 이용하면 ENCODE와 Roadmap 통합 데이터 모음에서 사전학습된(pretrained) 모델을 제한된 학습 표본만 있는 신규 일차 세포 유형이나 다른 종에 신속하게 적응시킬 수 있습니다. 진화적 보존 점수는 정화 선택을 받는 코딩 치환에서 여전히 강력하며 CADD(v1.0의 63개 주석에서 v1.6–v1.7로 확장) 같은 표 형식 앙상블은 코딩 및 비코딩 영역 전반의 이질적인 사전 계산 트랙을 통합합니다. 여기에 가공되지 않은 서열을 입력받는 심층 신경망은 여러 세포 유형에 걸친 allele 특이적 motif 생성과 파괴에 대한 직접적인 민감도를 더합니다(**표8-1**). ENCODE 3단계(500개 이상 세포 및 조직 유형에 걸친 5,900건 이상 실험)와 4단계(10,000건 이상 실험)가 레이블 다양성을 계속 넓혀 가므로 공개 저장소에 새로운 분석법과 생물 시료가 추가될수록 다중 과제 서열 모델의 성능도 직접 향상됩니다.

**표 8-1. 유전변이 해석을 위한 진화적 보존 방법, 앙상블 머신러닝, 서열 기반 딥러닝 비교.**

| 방법 | 입력 특성 | 핵심 강점 | 주요 한계 |
|---|---|---|---|
| 진화적 보존 (6장) | 수작업으로 설계한 진화 점수(PhyloP, SIFT, PolyPhen-2) | 정화 선택을 받는 단백질 코딩 유전변이 | 빠르게 진화하는 비코딩 인핸서에서 낮은 민감도 |
| 앙상블 머신러닝 (7장) | 선별하고 정리한 유전체 주석(CADD v1.0의 63개; v1.6–v1.7에서 확장) | 코딩 및 비코딩 유전변이 전반에 적용 가능 | 사전 계산 주석 표와 고정 특성 집합에 의존 |
| 서열 딥러닝 (8–10장) | 가공되지 않은 DNA 서열(원-핫 텐서) | 세포 유형 특이적 조절, 염색질, 스플라이싱 영향 예측 | 대용량 학습 데이터 필요; 서열 정보만으로는 *trans*-acting 조절 환경을 직접 반영할 수 없음 |

---

## 서열-염색질 아키텍처

### 신경망 흐름과 층별 기능

초기 서열-기능 모델은 가공되지 않은 뉴클레오타이드 서열에서 다중 레이블(multi-label) 염색질 예측으로 이어지는 명료한 순전파(feedforward) 아키텍처를 따릅니다. 먼저 1,000-bp DNA window를 4 × 1,000 원-핫 행렬로 변환합니다. 이어서 합성곱 층(convolutional layer)이 보통 4–20 bp 너비의 학습 가능한 필터로 이 행렬을 스캔하여 기저 DNA가 필터의 선호 서열 패턴과 일치하는 곳마다 높은 활성화 점수(activation score)를 출력합니다. 결과적으로 이 초기 필터들은 실험 학습 데이터만으로 전사인자 binding motif를 스스로 재발견합니다. 풀링 층(pooling layer)은 각 구간 안에서 최댓값이나 평균 신호를 유지해 국소 활성화 값을 집약함으로써 계산 비용을 낮추고 후속 신경망 층이 motif 위치의 미세한 이동을 허용하도록 만듭니다. 완전 연결층(fully connected layer)은 입력 window 전체에서 풀링된 특성 맵(feature map)을 결합해 여러 motif가 어떻게 상호작용하여 세포 유형별 활성 인핸서, 프로모터, 인슐레이터, 전사적으로 비활성인 염색질을 구분하는지 학습합니다. 마지막으로 출력 층(output layer)은 이진 피크 존재 여부를 위한 시그모이드(sigmoid) 활성화나 정량적 read 수를 위한 소프트플러스(softplus) 및 푸아송(Poisson) 헤드를 적용해 수백에서 수천 개 실험 트랙에 걸친 예측값을 동시에 생성합니다. 이러한 층별 합성을 깊게 반복함으로써 국소 뉴클레오타이드 일치가 세포 유형 특이적 조절 예측으로 전환됩니다.

<iframe src="../assets/interactive/ch08-sequence-to-chromatin-pipeline.html" title="대화형 1,000-bp 서열-염색질 CNN 파이프라인과 조절 요소 프로파일" loading="lazy" style="display:block;width:100%;height:606px;margin:1.5em 0 1em;border:0">

![인핸서, 프로모터, 인슐레이터, 전사적으로 억제된 영역의 예시 다중 트랙 염색질 출력과 연결된 6단계 1,000-bp CNN 파이프라인](../assets/interactive/ch08-sequence-to-chromatin-pipeline.png)

</iframe>

이 서열-염색질 아키텍처의 여섯 단계를 거치면서 텐서의 서열 축 길이는 감소하는 반면 특성 채널 수(channel depth)는 증가하여 히스톤 변형, 접근성, 인자 점유의 고유한 조합에 따라 활성 인핸서, 활성 프로모터, CTCF 인슐레이터, Polycomb에 의해 억제된 영역이 뚜렷이 구분됩니다.

<iframe src="../assets/animations/sequence-to-chromatin.html?v=2" title="DNA 서열이 원-핫 행렬로 변환되어 신경망 층을 거쳐 세 가지 염색질 예측값으로 출력되는 과정" loading="lazy" style="display:block;width:100%;height:593px;margin:1.5em 0 1em;border:0">

![DNA 서열이 원-핫 행렬로 변환되어 신경망 층을 거쳐 세 가지 염색질 예측값으로 출력되는 과정](../assets/animations/sequence-to-chromatin.png)

</iframe>

이 애니메이션은 하나의 1,000-bp 서열이 모델을 통과하는 과정을 따라갑니다. 각 염기는 1이 하나만 들어 있는 열이 되며 전체 서열은 4 × 1,000 행렬로 변환됩니다. 필터들이 행렬을 스캔해 서열이 패턴과 일치하는 위치에 신호를 남기면 풀링이 각 구간에서 가장 강한 신호를 유지하고 완전 연결층이 이 신호들을 결합해 여러 염색질 특성의 예측값을 산출합니다. 서열과 막대 길이는 설명을 위한 예시입니다.

### 서열-염색질 모델의 지도 학습

이웃한 DNA 창(window)은 서열 거의 전체를 공유할 수 있습니다. 이를 무작위로 나누면 시험 예시와 거의 같은 서열이 학습 자료에 들어갈 수 있습니다(**그림8-7**). DeepSEA에서는 8번과 9번 염색체의 예시가 시험 집합(test set)이었습니다. 7번 염색체의 별도 구간은 하이퍼파라미터(hyperparameter)를 고르기 위한 검증 집합(validation set)으로 쓰였습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 학습하는 동안 신경망은 각 실험 항목의 확률을 출력하고 손실(loss)은 이 값을 실험 표지와 비교합니다. 역전파(backpropagation)는 기울기를 주고 최적화기(optimizer)는 가중치를 갱신합니다. 규제(regularization)는 과적합(overfitting)을 줄일 수 있습니다. 그래도 서로 관련된 서열은 다른 염색체에 여전히 존재합니다. 새로운 서열 계열로의 전이를 시험하려면 나누기 전에 관련된 서열끼리 묶어야 합니다([Whalen et al. 2021](https://doi.org/10.1038/s41576-021-00434-9)).

![세 집합에 무작위로 배정한 겹치는 창과 8번, 9번을 따로 남겨 집합별로 색칠한 염색체](../assets/figures/ch08_fig07_splitting_windows.png)

**그림 8-7. 서열이 새는 무작위 분할과 새지 않는 염색체별 분할.** (a) 서로 겹치는 창을 무작위로 배정했습니다. 표시한 시험용 창은 대부분이 학습용 창에도 들어 있습니다. (b) DeepSEA는 8번과 9번 염색체를 시험용으로, 7번 염색체의 일부를 검증용으로 남겼습니다. 7번에서 그 구간의 위치는 개략적으로 표시했습니다.

> *선택 심화: 수학*
>
> 이진 서열-염색질 모델은 각 조절 트랙을 서열 구간(window) *i*에 염색질 피크가 존재하는지(`y_i = 1`) 없는지(`y_i = 0`) 판별하는 이진 분류(binary classification) 문제로 정식화합니다.
>
> 매개변수(parameter)는 *N*개의 학습 사례 전반에 걸쳐 이진 교차 엔트로피(binary cross-entropy) 손실을 최소화하도록 적합합니다.
>
> `L = −(1 / N) × ∑ [ y_i × log(ŷ_i) + (1 − y_i) × log(1 − ŷ_i) ]`
>
> 여기서 `y_i ∈ {0, 1}`은 실험 레이블이고 `ŷ_i ∈ (0, 1)`은 신경망이 예측한 시그모이드 확률입니다. 활성 피크(`y_i = 1`)에 대해 1에 가까운 확률을 예측하면 손실이 0에 가까워지는 반면 확신에 찬 오답에는 가파른 로그 페널티가 부과되어 역전파 과정에서 가중치 갱신을 이끌어냅니다.

---

## 예측 가능한 후성유전체 표적과 평가 지표

### Chromatin accessibility, 히스톤 표지 및 클래스 불균형

1세대 서열 모델(2015–2016)은 DNA 서열만으로도 chromatin accessibility, 전사인자 점유도, 히스톤 변형에 관한 상당한 예측 정보를 담고 있음을 입증했으나 그 성능을 평가하려면 극심한 유전체 클래스 불균형을 반영하는 지표가 필요합니다. 인간 genome 전체에서 특정 DNase hypersensitive peak(DNase에 대한 절단 민감도가 높게 나타나는 염색질 영역의 신호 피크)나 전사인자 결합 부위가 차지하는 비율은 전체 구간의 극히 일부에 불과합니다. DeepSEA의 919개 과제 전반에서는 positive 사례가 약 2%이고 DNase-seq 데이터가 확보된 Basset의 164개 세포 유형에서는 positive 비율의 중앙값이 8.2%입니다. positive 클래스의 비율이 2–8%인 상황에서 모든 구간에 0을 예측하는 단순 분류기조차 92–98%의 단순 정확도를 달성하지만 조절 요소는 단 하나도 찾아내지 못하므로 단순 정확도는 염색질 벤치마크에서 무의미합니다(**그림8-8a**). 따라서 연구자들은 모든 임계값(threshold)에 걸친 순위 성능을 재는 **ROC 곡선 아래 면적**(area under the receiver operating characteristic curve, AUROC)과 positive 사례가 희소할 때 위양성(false positive)에 가파른 페널티를 부과하는 **정밀도–재현율 곡선 아래 면적**(area under the precision–recall curve, AUPRC)을 함께 보고합니다. 평가용 8번과 9번 염색체에서 DeepSEA는 전사인자 결합 0.958, DNase 과민성(DNase hypersensitivity, DHS) 0.923, 히스톤 변형 0.856의 중앙값 AUROC를 달성하여 대부분의 표적에서 k-mer 기반 서포트 벡터 머신(support vector machine, SVM)인 gkm-SVM(0.896)을 앞섰습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). Basset은 DNase-seq 데이터가 확보된 164개 세포 유형에서 평균 AUROC 0.895를 기록해 gkm-SVM(0.780)을 웃돌았고 평균 AUPRC 역시 0.561로 gkm-SVM의 0.322보다 높았으나 위양성 발견율(false discovery rate, FDR: 전체 positive 예측 중 위양성이 차지하는 비율의 기댓값으로 위양성률 FPR과 분모가 다름) 20%에서 재현율이 20–35% 수준에 머물러 희소한 chromatin accessibility peak를 높은 정밀도로 검출하는 일이 훨씬 까다롭다는 점을 보여 주었습니다([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115); **그림8-8b**). DanQ는 DeepSEA의 919개 표적 중 94.1%에서 AUROC를, 97.6%에서 AUPRC를 개선하면서도 약 2%의 낮은 positive 비율에서는 대부분의 AUPRC가 0.70 미만인데도 높은 AUROC만으로는 실제 positive 예측의 정밀도 한계가 드러나지 않을 수 있다고 경고했습니다([Quang & Xie 2016](https://doi.org/10.1093/nar/gkw226)). 히스톤 표지 사이의 상대적 예측 가능성은 기저 생물학을 그대로 반영합니다. 프로모터 연관 H3K4me3는 CpG 섬(CpG island)과 핵심 프로모터 motif처럼 서열에 의해 강하게 결정되는 특징을 지녀 점수가 가장 높고 활성 인핸서 및 프로모터 표지인 H3K27ac는 원거리 인핸서가 세포 상태 환경에 크게 의존하므로 중간 수준을 보이며 폴리콤 억제 표지인 H3K27me3는 억제가 더 넓은 발생 세포 계통과 염색질 확산(chromatin spreading)에 의존하기 때문에 국소 서열만으로는 점수가 가장 낮습니다.

![피크 20개가 든 창 1,000개, 그리고 두 모델의 AUROC와 AUPRC 및 각각의 무작위 수준](../assets/figures/ch08_fig08_rare_peaks.png)

**그림 8-8. 드문 피크에 점수가 하나 더 필요한 이유.** (a) DeepSEA의 양성 비율 2%에서는 창 1,000개 가운데 20개에 피크(주황색)가 있습니다. 언제나 “피크 없음”이라고 답하는 모델은 980개를 맞히지만 피크를 하나도 찾지 못합니다. (b) 세포 유형 164개에서 얻은 gkm-SVM(회색)과 Basset(파란색)의 평균 점수입니다. 무작위 수준은 AUROC에서 0.5이지만 AUPRC에서는 Basset 자료의 중앙값 양성 비율인 약 0.08입니다.

### 유전변이 점수화, 기여도 분석 방법 및 프로토콜 민감도

참조 서열 구간(window) 전반의 염색질 상태를 예측할 수 있으면 곧바로 allele 특이적 유전변이 점수화가 가능합니다. 학습된 모델이 유전변이를 중심으로 한 reference allele 서열과 치환이 일어난 alternate allele 서열을 각각 점수화한 뒤 모든 예측 트랙에서 두 값의 차이를 계산하기 때문입니다. 조절 요소의 모든 위치에서 가능한 세 가지 대체 뉴클레오타이드에 대해 이 단일 염기 치환을 반복하는 절차가 **in silico mutagenesis**(ISM, 계산상 염기 치환 분석)입니다. DeepBind는 이 mutation map 워크플로를 도입해 *de novo* GABP-α 결합 부위를 만드는 체세포 *TERT* 프로모터 mutation(G228A 및 G250A)과 TCF7L2 결합을 약화하는 *MYC* 8q24 위험 유전변이 `rs6983267`을 정확히 짚어냈고([Alipanahi et al. 2015](https://doi.org/10.1038/nbt.3300)) DeepSEA는 ISM을 919개 염색질 트랙으로 확장했습니다([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). 단순 ISM은 길이 *L*인 서열에 대해 3*L*회의 순전파가 필요하므로 심층 신경망에서 실행 시간 병목을 일으킵니다. fastISM은 변이의 영향을 받지 않는 중간 합성곱 층의 활성화 값을 캐싱(caching)해 이 병목을 해소함으로써 Basset 계열의 스칼라 값을 출력하는 CNN에서 10.1–15.4×, dilated convolution 기반 프로파일 예측 CNN에서 1.6–2.1×의 속도 향상을 달성했으며 염기 단위 해상도(base resolution) 프로파일의 출력별 기울기 기여도 분석(gradient attribution)보다도 60–152× 빠르게 동작합니다([Nair et al. 2022](https://doi.org/10.1093/bioinformatics/btac135)). perturbation 기반 ISM을 넘어서는 유전체 설명 가능한 인공지능(explainable AI, XAI)의 폭넓은 분류 체계는 해석 기법을 개별 서열 수준의 모델 예측 해석과 모델 전반에서 학습된 motif의 탐색으로 나누어 모델 기반, 역전파 기반(DeepLIFT 및 DeepSHAP), perturbation 기반, 사전 지식 유도 방법으로 정리합니다. 동시에 기여도 지도가 아키텍처에 따라 불안정성을 보일 수 있으며 실제 기전이 알려진 보편적인 ground-truth benchmark가 여전히 부족하다고 주의를 환기합니다([Novakovsky et al. 2022](https://doi.org/10.1038/s41576-022-00532-2)). 개별 서열의 염기별 기여도 점수를 모델이 학습한 조절 motif의 통합 목록으로 정리하기 위해 **TF-MoDISco**는 수천 개 조절 영역에서 실제 기여도 트랙(actual contribution track)과 가능한 대체 염기에 대한 가상 기여도 트랙(hypothetical contribution track)을 수집한 뒤 모델 예측에 대한 기여도가 높은 짧은 서열 구간인 seqlet을 추출하고 연속 Jaccard 유사도(continuous Jaccard similarity)와 커뮤니티 탐지(community detection)를 통해 중복되지 않는 consensus motif로 군집화합니다([Shrikumar et al. 2018](https://doi.org/10.48550/arxiv.1811.00416); **그림8-9**). 현대 워크플로는 이러한 단계를 아키텍처 비의존적(architecture-agnostic) 도구 모음인 Tangermeme에 통합합니다. Tangermeme은 고속 원-핫 인코딩(인간 hg38 1번 염색체를 1.61초 만에 인코딩), 기여도 합과 예측값 차이 사이의 오차를 확인하는 convergence delta 검사를 포함한 DeepLIFT/SHAP, ISM, motif marginalization(다양한 배경 서열에서 특정 motif가 모델 예측에 미치는 영향을 평가하는 방법), 재귀적 가변 길이 seqlet 검출을 수행하며 BPNet과 DeepSEA-Beluga처럼 서로 다른 아키텍처가 *MYC* locus와 같은 영역에서 서로 다른 조절 논리를 학습할 수 있음을 보여 주었습니다([Schreiber 2026](https://doi.org/10.1038/s41592-026-03254-z)). ISM 출력을 해석하는 연구자는 프로토콜 민감도도 반드시 고려해야 합니다. 수치 유전변이 점수는 입력 서열 구간(window)의 길이와 변이에 대한 구간의 상대적 배치, 출력 bin 또는 mask를 이용해 예측값을 집계하는 해상도, 변이 도입 전의 기본 염색질 상태, 예측값 변화의 절대적 또는 상대적 척도라는 네 가지 비표준화 선택에 따라 크게 달라지므로 평가 프로토콜이 일치할 때만 모델 간 점수를 비교해야 합니다.

![서열 세 개를 따라 표시한 기여도 점수와 테두리로 표시한 구간, 그 구간을 묶어 만든 서열 로고 두 개](../assets/figures/ch08_fig09_seqlets_to_motifs.png)

**그림 8-9. 염기별 점수에서 motif까지.** (a) 조절 서열 세 개의 기여도 점수입니다. 글자가 클수록 예측에 더 중요합니다. 테두리는 점수가 높은 구간인 seqlet입니다. (b) TF-MoDISco는 비슷한 seqlet을 묶고 묶음마다 평균을 내어 motif를 만듭니다. 여기서는 GATA 인자의 motif(왼쪽)와 AP-1의 motif(오른쪽)를 얻습니다. 점수는 시뮬레이션입니다.

<iframe src="../assets/animations/one-base-change.html?v=2" title="DNA 서열을 따라 일어나는 모든 단일 염기 변화와 열린 염색질에 대한 예측 영향" loading="lazy" style="display:block;width:100%;height:518px;margin:1.5em 0 1em;border:0">

![DNA 서열을 따라 일어나는 모든 단일 염기 변화와 열린 염색질에 대한 예측 영향](../assets/animations/one-base-change.png)

</iframe>

이 애니메이션은 한 번에 한 염기씩 비교하는 과정을 보여 줍니다. 모델이 먼저 참조 서열의 점수를 계산한 뒤 한 염기만 바꾼 서열을 점수화하여 그 차이를 해당 위치에 기록합니다. 모든 위치에서 가능한 세 가지 대체 염기에 대해 이 과정을 반복하면 예측이 의존하는 서열 구간이 드러나며 여기서는 GATA motif가 포착됩니다. 이러한 위치는 기전의 증명이 아니라 실험 검증을 위한 후보이며 수치는 소규모 예시 모델에서 산출한 값입니다.

---

## 사례 연구: 비코딩 유전변이 영향 예측

비코딩 유전변이(non-coding variant) `rs4409785`(T>C)는 백반증과 류마티스 관절염의 연관 신호가 모두 나타난 영역에 있습니다. Basset은 H1 인간 배아줄기세포에서 이 위치의 염색질이 열려 있을 확률을 T일 때 0.8%, C일 때 73.24%로 예측했습니다. 입력 서열의 T를 C로 바꾸자 모델에서 CTCF motif를 인식하는 필터(filter)가 활성화됐습니다. ENCODE의 CTCF ChIP-seq 자료 88개를 분석한 결과 이 위치에 리드(read)가 3개 넘게 정렬된 세포 유형은 21개였습니다. 이 중 11개 유형에서 유의한 피크(peak)가 나타났고 모든 유의한 피크에서 C allele이 관찰됐습니다([Kelley et al. 2016](https://doi.org/10.1101/gr.200535.115); **그림8-10**). 이 결과는 allele에 따라 CTCF 결합이 달라진다는 해석을 뒷받침하지만 표적 유전자가 무엇이고 이 유전변이가 어떤 기전으로 질환에 관여하는지는 별도로 밝혀야 합니다. 이와 나란한 초기 검증은 DeepBind의 체세포 *TERT* 프로모터(G228A 및 G250A) mutation map에서도 나타났으며 암에서 텔로머라제(telomerase) 재활성화를 유도하는 *de novo* GABP-α ETS motif 생성을 정확히 포착했습니다([Alipanahi et al. 2015](https://doi.org/10.1038/nbt.3300)). 이러한 계산적 발견을 *FTO* 주변의 비만 GWAS 연관 영역에 대한 고전적 실험 fine-mapping과 대조해 보면 유전변이와 관련 인자 및 세포 유형의 정확한 연결 규명이 왜 중요한지 알 수 있습니다. *FTO*의 1번 인트론(intron)에 놓인 `rs9939609`가 가장 널리 알려진 비만 GWAS tag SNP(연관된 변이들을 대표하는 SNP)가 되었지만 실험적 fine-mapping은 서로 다른 조직에서 서로 다른 연관 SNP를 통해 작동하는 두 가지 별개의 조절 기전을 밝혀냈으며 어느 쪽도 원래 심층 서열 모델로 발견된 것은 아니었습니다. 인간 전지방세포(preadipocyte)에서는 인과 유전변이 `rs1421085`(T>C)가 보존된 ARID5B 억제 인자 binding motif를 파괴해 초기 지방세포 분화 동안 원거리 호메오박스 유전자(homeobox gene) *IRX3*과 *IRX5*를 활성화하는 인핸서의 억제를 풀고 세포를 에너지 소비형 베이지 지방세포(beige adipocyte)에서 에너지 저장형 백색 지방세포(white adipocyte)로 전환시킵니다([Claussnitzer et al. 2015](https://doi.org/10.1056/nejmoa1502214)). 이와 별개로 시상하부 신경세포(hypothalamic neuron)에서는 연관 SNP `rs8050136`이 전사인자 CUX1의 결합을 조절해 *FTO*와 인접 섬모 관련 유전자(ciliary gene) *RPGRIP1L*의 발현을 제어합니다([Stratigopoulos et al. 2011](https://doi.org/10.1074/jbc.m110.188482); **그림8-11**). `rs9939609`, `rs1421085`, `rs8050136`을 혼동하면 잘못된 인과 allele과 잘못된 전사인자, 잘못된 표적 유전자를 잘못된 조직에 연결하게 됩니다. 서열 기반 딥러닝은 credible set 안의 모든 연관 유전변이를 수백 개 세포 유형 특이적 트랙에서 개별 점수화함으로써 실제 실험 검증을 시작하기 전에 수십 개의 상관된 GWAS 후보를 구체적이고 반증 가능한 전사인자 가설로 좁혀 이러한 오류를 방지하는 데 도움을 줍니다.

![T allele과 C allele의 DNA와 예측한 열린 염색질 확률, 그리고 피크가 있는 11개를 포함한 작은 신호 트랙 21개](../assets/figures/ch08_fig10_a_new_ctcf_site.png)

**그림 8-10. 염기 하나로 생긴 CTCF 결합 부위.** (a) H1 배아줄기세포에서 Basset이 `rs4409785`에 대해 예측한 값입니다. C allele(빨간색)은 CTCF motif를 인식하는 필터를 활성화합니다. (b) 리드가 3개를 넘은 세포 유형 21개에서 이 위치의 CTCF 신호입니다. 11개에 유의한 피크(초록색)가 있고 피크 11개 모두에서 C allele이 관찰됩니다. 신호의 모양은 모식적입니다.

![변이 세 개를 확대한 FTO 영역과 그중 두 변이에서 두 조직의 표적 유전자로 이어지는 화살표](../assets/figures/ch08_fig11_fto_region.png)

**그림 8-11. 연관된 변이 세 개, 조직 두 개, 표적 유전자 네 개.** 위쪽 전지방세포에서는 `rs1421085`(빨간색)가 ARID5B 결합 부위를 망가뜨려 *IRX3*과 *IRX5*가 더 활성화됩니다. 아래쪽 신경세포에서는 `rs8050136`(보라색)이 CUX1의 결합과 *FTO*, *RPGRIP1L*의 발현을 바꿉니다. 잘 알려진 tag SNP `rs9939609`(흰색)에는 여기서 밝혀진 기전이 없습니다. 화살표는 조절 관계이며 물리적 접촉이 아닙니다. 위치는 비율에 맞췄고(GRCh37) *IRX3*과 *IRX5*는 실제보다 넓게 그렸습니다.

---

## 서열 단독 모델의 실용적 범위와 한계

서열-기능 신경망은 네 가지 분명한 운영상 강점을 제공합니다. 한 번 학습되면 locus당 밀리초 단위로 추론할 수 있고 측정되지 않은 서열과 합성 DNA construct 전반을 전장 genome 규모로 포괄하며 수백만 개의 후보 유전변이를 선별할 때 한계 비용(marginal cost)이 극히 낮고 실험 검증을 위한 구체적 전사인자 motif를 지목하는 염기 수준 기여도 지도를 제공합니다. 이러한 강점은 실험이 여전히 필수적인 지점을 규정하는 분명한 생물학적, 통계적 한계와 공존합니다. 서열 단독 모델은 국소 DNA만 관찰하므로 외부 신호 전달 연쇄 반응, 전사인자의 번역 후 변형(post-translational modification), pioneer factor(접근성이 낮은 염색질에도 결합하여 다른 전사인자의 접근을 가능하게 하는 인자)에 의해 이전에 일어난 염색질 재구성 과정, 입력 window 너머로 뻗어 나가는 3차원 염색질 루프를 직접 감지할 수 없습니다. 또한 K562, HepG2, GM12878 같은 불멸화 ENCODE 세포주에 크게 의존하는 학습 통합 데이터 모음은 생물 시료 편향(biosample bias)을 유발해 학습 데이터에 없는 희귀 일차 세포 상태, 일시적 발생 전환기, 질환으로 상태가 변화한 조직에서의 신뢰도를 떨어뜨립니다. motif와 후성유전체 피크 사이의 높은 예측 상관관계가 인과적 유전자 조절을 입증하는 것은 아니며 이진 염색질 변화가 임상적 병원성(pathogenicity) 해석에 필요한 정확한 mRNA 양의 fold change(배수 변화)를 정량화해 주지도 않습니다.

연구 및 임상 파이프라인에서 서열 모델은 대규모 GWAS credible set을 선별하고 *in silico* mutagenesis와 기여도 분석 도구(fastISM, DeepLIFT/SHAP, TF-MoDISco, Tangermeme; **그림8-9**)로 motif 배열 규칙을 탐색하며 closed-loop 합성 요소 설계(Malinois와 CODA; **그림8-4**)를 이끌고 직접 분석하기 어려운 생물 시료에서 클래스 불균형 AUPRC 벤치마크(**그림8-8**) 아래 예측을 생성하는 데 탁월합니다. 반면 lentiMPRA, CRISPR 간섭(CRISPR interference), allele 특이적 ChIP-seq, 환자 RNA-seq을 통한 표적 실험 검증은 임상적 유전변이 영향을 확정하고 발현 fold change를 정량화하며 발생 과정이나 자극 반응형 조절을 규명하는 데 여전히 필수 불가결합니다. 이러한 토대 위에서 9장에서는 합성곱 아키텍처가 DeepSEA와 Basset에서 정량적 트랙 예측기(Basenji 및 Basenji2), 염기 해상도 구문 모델(BPNet 및 ChromBPNet), 3차원 genome 접힘(3D genome folding) 신경망(Akita 및 Orca)으로 어떻게 발전했는지 살펴봅니다. 이어 10장에서는 Enformer(196,608 bp, 약 197 kb)에서 Borzoi(524 kb)를 거쳐 AlphaGenome(1 Mb)의 메가염기 규모 멀티모달 모델링에 이르는 장거리 어텐션 아키텍처를 다룹니다.
