# 용어 해설

이 알파벳순 용어 해설은 *유전체 과학을 위한 인공지능* 1–25장 전체에서 **굵게** 소개된 핵심 계산, 통계, 유전체학 용어를 통합하여 정리합니다. 각 항목은 해당 용어가 처음 소개되거나 심화되는 장을 함께 표시합니다.

---

## A

- **AbSplice**: SpliceAI, MMSplice, SpliceMap과 선택적으로 접근 가능한 조직의 RNA-seq을 결합한 조직 특이적 비정상 스플라이싱 예측기입니다(재현율 20%에서 GTEx 정밀도를 12%에서 약 60%로 향상) (10장).
- **Activation function** (활성화 함수): 뉴런의 가중합에 적용하는 비선형 사상(ReLU, 시그모이드, tanh)입니다 (3장).
- **Active learning** (능동 학습): 모델이 가장 정보량이 큰 다음 wet-lab 실험을 선택하는 폐쇄 루프 실험 전략입니다 (1장).
- **Activity cliff** (활성 절벽): 같은 약리 계열 안에서 구조 유사도가 높지만(예: MACCS Tanimoto 유사도 0.6 이상) 생물학적 활성이나 임상 독성이 정반대로 갈리는 화합물 쌍입니다. Enzalutamide(No-DILI)와 nilutamide(Most-DILI, Tanimoto 0.63)가 대표 사례입니다 (23장).
- **Adaptive LayerNorm-Zero (AdaLN-Zero)**: 약물 perturbation 벡터나 시간 벡터에서 채널별 LayerNorm 척도, 이동량, 0으로 초기화된 잔차 게이트를 예측하는 조건화 연산입니다. 학습 초기에는 정확한 항등 사상을 유지한 채 비선형 동역학을 점진적으로 키웁니다([Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387)) (23장).
- **Agent-based modeling** (에이전트 기반 모델링): 개별 세포를 내부 분자 상태, 확산으로 연결된 환경, 분열 및 사멸 규칙을 지닌 자율 에이전트로 모델링하여 창발적 조직 구역을 재현하는 공간 시뮬레이션입니다 (25장).
- **AI Virtual Cell (AIVC)** (AI 가상세포): 다중 스케일 범용 표현(Universal Representation, UR)과 Decoder 및 Manipulator 가상 도구(Virtual Instrument, VI)를 결합하여 세포 상태와 perturbation 전이를 *in silico*로 시뮬레이션하는 연구 공동체 로드맵입니다([Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015)) (1장, 25장).
- **Akita / Orca / C.Origami**: 1 Mb에서 256 Mb 범위에 걸쳐 Hi-C 및 Micro-C 염색질 접촉 지도를 예측하고 structural variant에 따른 TAD 재배선을 전망하는 서열 기반 3차원 구조 예측 신경망 아키텍처입니다 (9장, 14장).
- **Aleatoric uncertainty**: 생물학적 확률성이나 실험 측정 잡음처럼 데이터 자체의 내재적 특성에서 비롯되어 줄일 수 없는 불확실성입니다 (2장).
- **ALiBi (Attention with Linear Biases)**: 어텐션 점수에 거리에 비례하는 선형 벌점을 더해 DNABERT-2 같은 모델이 학습 구간을 넘어선 길이로 외삽할 수 있게 하는 위치 인코딩 메커니즘입니다 (11장, 13장).
- **Allele frequency** (allele 빈도): 한 집단에서 특정 allele을 지닌 염색체의 비율입니다. 정화 선택은 유해한 allele을 낮은 빈도에 머무르게 합니다 (5장).
- **AlphaCell**: 19,253개 HGNC 유전자 전반에서 Bi-Mamba 및 트랜스포머 MoE 인코더, 매개변수 12억 개 MoE 디코더, OT-CFM 플로우를 결합한 perturbation 가상세포 모델로 학습에 없던 세포 유형으로는 전이되지만 이산 perturbation ID 조회 방식이어서 학습에 포함되지 않은 perturbation은 예측하지 못합니다([Chuai et al. 2026](https://doi.org/10.64898/2026.03.02.709176), preprint) (24장).
- **AlphaGenome / AlphaGenome 2**: 최대 1 bp 해상도로 11개 조절 모달리티를 예측하는 통합 1 Mb U-Net과 서열 병렬 트랜스포머 모델이며 AlphaGenome 2에서는 FiLM 기반 단일세포 발현 조건화로 확장되었습니다 (10장).
- **AlphaGenome Atlas (AVI)**: 인간 참조 유전체에서 가능한 약 90억 개 SNV와 1억 개 이상의 indel을 *in silico* mutagenesis로 사전 계산하고 18개 특성을 통합한 AlphaGenome Variant Impact(AVI) 종합 점수를 제공하는 전장 변이 아틀라스입니다 (15장).
- **Ambient RNA**: 용해된 세포에서 현탁액으로 방출되어 여러 액적에 함께 포획되는 세포 외 세포질 mRNA이며 SoupX나 CellBender 같은 도구로 추정하여 제거합니다 (18장).
- **Analytic Pearson residuals** (해석적 Pearson 잔차): 음이항 표본추출 null model 아래에서 폐형식(closed-form)으로 유도한 분산 안정화 잔차이며 SCTransform의 반복적 기울기 과잉 지정 없이 read depth 교란에 의한 위양성 발견을 방지합니다 (18장).
- **AnnFlux**: 유전자(STRING Node2Vec 또는 ESM2)와 약물(LINCS-L1000 또는 Morgan 대체)을 유형별 슬롯으로 인코딩해 32차원 DRVI 음이항 세포 공간 위의 3블록 AdaLN-Zero 신경 확률미분방정식(SDE)으로 화합물 perturbation과 연속 시간 세포 동역학을 모델링하는 방법입니다(Cook A549 EMT 1일 hold-out 평가 MMD 0.085; [Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint) (23장, 24장).
- **ARTEMIS**: 슈뢰딩거 브리지 경로를 따라 전사 변화와 함께 세포 증식 및 사멸 속도를 함께 반영하는 확률적 궤적 모델입니다 (21장).
- **Artificial intelligence (AI)** (인공지능): 추론, 지각 또는 의사결정과 관련된 과제를 수행하도록 설계된 계산 방법입니다 (1장).
- **Artificial neuron** (인공 뉴런): 가중합에 편향항(bias)을 더한 뒤 비선형 활성화 함수를 적용하는 계산 단위입니다(계단 함수 퍼셉트론의 일반화) (3장).
- **ATAC-seq (Assay for Transposase-Accessible Chromatin using sequencing)**: Tn5 transposase 삽입을 이용해 집단 전체 또는 단일 핵 수준에서 열린 염색질을 유전체 전역에 걸쳐 지도화하는 분석법입니다 (5장, 8장).
- **Attention mechanism** (어텐션 메커니즘): 소프트맥스로 정규화한 쿼리-키 적합도로 각 토큰의 값 벡터에 가중치를 부여하는 미분 가능한 라우팅 연산(`softmax(QKᵀ / √d_k)V`)입니다 (11장).
- **Attention weight** (어텐션 가중치): 쿼리 유전체 구간이 키 구간의 특성을 얼마나 강하게 집계하는지를 정량화한 소프트맥스 정규화 점수(0에서 1)입니다. 이 값만으로 물리적 염색질 루프 형성을 입증하지는 못하며 가설 생성에 활용합니다 (10장).
- **AuditCell**: 가상세포 파운데이션 모델의 SMILES 직렬화 취약성, 비활성 대조군 환각, 토큰 절단 왜곡, 저비트 양자화 충실도를 점검하는 사후 검증 프로토콜입니다([Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint) (23장).
- **AUROC / AUPRC**: ROC 곡선 아래 면적과 정밀도-재현율 곡선 아래 면적입니다. Positive 클래스 비율이 2–8%에 불과한 유전체 염색질 벤치마크의 클래스 불균형에서는 AUPRC가 핵심 지표입니다 (8장).
- **Auto-discretization** (자동 이산화): scFoundation(xTrimoGene)에서 0이 아닌 연속 발현값을 고정 이산 구간 대신 학습된 soft basis bin MLP로 투영하는 연속 스칼라 발현 인코더입니다 (19장).

---

## B

- **Backpropagation** (역전파): 연쇄 법칙을 이용해 한 번의 역방향 계산으로 신경망의 모든 가중치에 대한 정확한 손실 기울기를 구하는 알고리즘입니다 (3장).
- **Baseline Discrimination Score (BDS)**: perturbation 평가 지표가 유의미한 모델과 데이터로부터 학습한 강한 기준 모델 및 비정보 기준 모델을 얼마나 신뢰성 있게 구분하는지 측정하는 SBB 프로토콜 지표입니다 (22장).
- **Basenji / Basenji2**: 131,072 bp 구간을 입력받아 128 bp 구간으로 묶인 CAGE, DNase, ChIP 트랙을 예측하는 정량적 dilated CNN 트랙 모델입니다(Basenji: 인간 4,229개 트랙; Basenji2: 인간 5,313개 및 생쥐 1,643개 트랙) (9장).
- **Basset**: 164개 DNase-seq 세포 유형의 600 bp 구간으로 학습한 3개 합성곱층 CNN이며(평균 AUROC 0.895, AUPRC 0.561) 빠른 전이 학습과 SAD 변이 점수화를 지원합니다 (9장).
- **Batch effect** (배치 효과): 서로 다른 공여자, sequencing chemistry, 실험 날짜 또는 연구실에 걸쳐 시료를 처리하면서 유입되는 체계적 기술 변동이며 통합 보정 없이는 생물학적 변동을 압도할 수 있습니다 (18장).
- **Bayesian inference** (베이즈 추론): 관측 데이터가 주어졌을 때 베이즈 정리를 통해 가설에 대한 확률 분포를 갱신하는 방법입니다 (2장).
- **Bemis–Murcko scaffold split** (Bemis-Murcko scaffold 분할): 분자의 핵심 고리 구조와 연결부를 기준으로 화합물을 묶어 학습 집합과 시험 집합 사이에 동일한 화학 골격(scaffold)이 겹치지 않도록 나누는 cross-validation 분할 방식입니다([Bemis & Murcko 1996](https://doi.org/10.1021/jm9602928)) (23장).
- **BEND**: 가중치를 고정한 임베딩(frozen embedding)에 2층 CNN 헤드를 붙여 지도 학습 기준 모델과 비교 평가하는 7개 과제 인간 DNA 언어 모델 벤치마크(512 bp–100 kb)입니다([Marin et al. 2024](https://doi.org/10.48550/arxiv.2311.12570)) (12장).
- **Bias** (편향항): 뉴런의 활성화 임계값을 이동시키는 학습 가능한 스칼라 오프셋입니다 (3장).
- **Bidirectional LSTM** (양방향 LSTM): 정방향과 역방향 순환층을 짝지어 상류와 하류 서열 문맥을 모두 결합하는 구조입니다 (4장).
- **BiMamba**: 공유 투영 가중치를 사용해 DNA 서열을 정방향과 역방향으로 처리하며 O(L) 복잡도를 달성하는 양방향 Mamba 블록입니다 (16장).
- **Binary cross-entropy** (이진 교차 엔트로피): 이진 분류에 사용하는 자연로그 기반 음의 로그 우도 손실 함수입니다 (3장).
- **BioBERT**: 일반 BERT-Base에서 초기화한 뒤 PubMed 초록(45억 단어)과 PMC 전문(135억 단어)으로 연속 사전학습한 의생명 인코더입니다 (11장).
- **Biological versus observational context split (C_bio / C_obs)** (생물학적 문맥과 관측 문맥 분리): 세포 동역학을 좌우하는 변수(세포 유형, 공여자 유전 배경, 발달 단계, spatial niche; C_bio)는 전이 연산자 T_Δt에 입력하고 측정 변수(시퀀싱 플랫폼, 배치, 광학 조건; C_obs)는 관측 디코더에만 제한하는 VCWM 정식화 원칙입니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (24장).
- **biolord**: 적대적 판별기를 완전성과 최소성 제약 아래의 잠재 표현 직접 최적화로 대체해 sci-Plex 3의 학습에 포함되지 않은 약물 r²를 0.76으로 끌어올린 latent disentanglement perturbation 모델입니다 (21장, 23장, 25장).
- **BioMod**: 12,895개 유전자를 660개 경로 및 모듈 토큰으로 집약해 전체 전사체 유전자 토큰 인코더 대비 약 200배 빠른 추론을 달성하는 생물학적 모듈 기반 단일세포 트랜스포머입니다 (19장).
- **Borzoi**: 524 kb CNN-트랜스포머-U-Net 모델로 32 bp RNA 시퀀싱 커버리지와 후성유전체 트랙(인간 7,611개 트랙)을 예측하여 발현, 스플라이싱, 폴리아데닐화를 통합합니다 (10장).
- **BPNet / ChromBPNet**: 풀링 없는 염기쌍 해상도 dilated 잔차 CNN으로 형태와 로그 카운트의 이중 헤드를 통해 1 bp ChIP-nexus 프로파일이나 편향이 분해된 ATAC 및 DNase 프로파일을 예측합니다 (9장).
- **BuDDI**: CMH 근거 평가에서 독립 생쥐 간 snRNA-seq 외부 검증(Tier 3)을 통과한 벌크-단일세포 디콘볼루션용 도메인 불변 변분 오토인코더입니다 (21장, 22장).
- **Byte-pair encoding (BPE) / WordPiece** (바이트 쌍 인코딩 / WordPiece): 자주 등장하는 문자나 뉴클레오타이드 쌍을 병합해 간결한 가변 길이 어휘(예: DNABERT-2의 4,096개, GROVER의 601개, GENA-LM의 32,000개 토큰)를 구축하는 데이터 기반 서브워드 토큰화 알고리즘이며 희귀 의생명 용어를 어휘 외 오류 없이 처리합니다 (11장, 13장).

---

## C

- **CADD (Combined Annotation Dependent Depletion)**: L2 로지스틱 회귀(v1.1–v1.7)로 고정되거나 거의 고정된 인간 유래 allele(DAF ≥95%)과 모의 *de novo* mutation을 대비하여 유전체 전역의 유해성을 예측하는 도구입니다 (7장).
- **Caduceus-Ph / Caduceus-PS**: 사후 역상보 결합(Ph)이나 채널 분할 매개변수 공유 MambaDNA 블록(PS)을 사용하는 양방향 역상보 등변 DNA 상태 공간 모델(매개변수 47만–770만 개, 최대 131 kb)입니다 (16장).
- **CAGE (Cap Analysis of Gene Expression)**: 5′ 캡이 달린 mRNA 말단을 포획해 전사 시작 부위 위치와 발현량을 정량화하는 분석법입니다(전장 엑손 수준 RNA 시퀀싱 커버리지와 구별됩니다) (9장).
- **Calibrated uncertainty (abstention)** (불확실성 보정 기반 예측 보류): 모델이 예측한 불확실성이 실제 분포 외 오차와 일치하여 근거가 부족한 입력에서 예측을 보류할 수 있게 하는 성질이며 CMH 평가 대상 368개 단일세포 AI 모델 중 0개만 이를 보고했습니다 (21장, 22장).
- **Calibration** (보정): 모델이 제시한 신뢰 확률과 실제 경험적 정확도 사이의 일치 정도입니다 (2장).
- **Candidate cis-regulatory element (cCRE)** (후보 *cis*-조절 요소): Chromatin accessibility, 히스톤 표지, CTCF 결합으로 정의되는 생화학적 주석 기반 비코딩 DNA 요소(프로모터, 인핸서, 사일런서 또는 인슐레이터)입니다 (5장).
- **Capability ladder (L_dyn, L_int, L_scale)** (3축 역량 단계): 서로 다른 가상세포 아키텍처를 단일 월드 모델 명칭으로 뭉뚱그리지 않고 동역학(L_dyn), 개입(L_int), 스케일 간 결합(L_scale) 세 항목을 각각 L0에서 L3까지 독립적으로 평가하는 지표 벡터입니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (24장).
- **CARBON**: 겹치지 않는 6-mer 단위로 입력을 읽는 Llama 3 기반의 자기회귀 DNA 모델입니다. 추론할 때 CARBON-3B는 최대 393,216개, CARBON-8B는 최대 786,432개의 염기를 입력받습니다. 이 한도만으로 긴 서열에서 필요한 정보를 얼마나 정확히 찾는지 알 수는 없습니다([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), 사전 공개 논문). (17장)
- **Carry-forward offset baseline (Copy Effect)** (초기 변위 이월 기준선): 초기 시점의 perturbation 변화량을 후기 야생형(wild-type) 대조군 세포에 그대로 더해 고정된 초기 상태 오프셋(제브라피시 tbx16+msgn1)과 후기 발달과 동역학적으로 상호작용하는 유전적 이상(cdx4+cdx1a)을 구분하는 동역학 기준선입니다([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (24장).
- **Causal inference** (인과 추론): 관찰적 연관성으로부터 인과관계를 구별하기 위한 이론적 틀과 실험 설계입니다 (1장).
- **CausCell**: 반사실적 perturbation 생성을 제약하기 위해 단일세포 합성 과정에 구조적 인과 그래프 사전지식을 통합한 인과 확산 모델입니다 (21장).
- **Cell barcoding** (세포 바코딩): 시료를 합치기 전에 전사산물(transcript)에 세포 특이적 DNA 바코드와 분자별 고유 분자 식별자(UMI)를 부착해 역다중화와 PCR 중복 제거를 가능하게 하는 분자 태깅(tagging) 기법입니다 (18장).
- **Cell embedding** (세포 임베딩): 세포의 전사 상태를 나타내는 고정 길이 밀집 벡터이며 유전자 토큰 평균 풀링(Geneformer v1)이나 전용 `<CLS>`/`<cls>` 토큰(Geneformer v2, scGPT, UCE)으로 추출합니다 (19장).
- **Cell-state manifold** (세포 상태 다양체): 고차원 유전자 발현 공간 안에서 살아 있는 세포가 차지하는 유효한 전사 상태와 연속적 전이를 포착하는 저차원 기하학적 부분공간입니다 (21장).
- **Cell2fate**: 스플라이싱 반응속도를 시간에 따라 변하는 활성화 속도를 지닌 전사 모듈로 분해해 포유류 간 재생 등에 적용하는 동역학 RNA velocity 모델입니다 (21장).
- **Cell2Sentence (C2S) / C2S-Scale**: 각 세포의 상위 발현 유전자 이름을 자연어 순위 문장으로 직렬화해 매개변수 4억 1,000만 개에서 270억 개 규모의 대규모 언어 모델로 학습하는 프레임워크입니다 (20장).
- **CellFlow**: 사이토카인이 최소 1명의 공여자에서 관측될 때 DEG R² = 0.76에 도달하지만 전혀 관측되지 않은 사이토카인에서는 zero-donor 한계에 부딪히고 다단계 발달 전개에서는 붕괴하는 최적수송 조건부 플로우 매칭 모델입니다([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (21장, 24장).
- **CellFM**: 이차 복잡도 셀프 어텐션을 선형 복잡도 ERetNet retention 층으로 대체한 대규모 단일세포 파운데이션 모델(매개변수 8,000만 및 8억 개, 인간 세포 1억 230만 개)입니다 (19장).
- **CellOS**: 세포주 간 상태 전이를 위해 3억 9,050만 개 세포에서 Expression-to-Perception JEPA 목적 함수로 사전학습한 매개변수 120억 개 희소 Mixture-of-Experts 단일세포 파운데이션 모델이며 시간 전이를 모델링하지 않는 `(L0, L0, L0)` 정적 표현 기반에 머뭅니다 (21장, 24장).
- **CellOT**: 대조군과 perturbation 단일세포 분포 간 대응 관계가 없는 최적수송을 풀어 세포 간 분산과 고차 적률을 보존하는 쌍대 구조의 입력 볼록 신경망(input-convex neural network, ICNN)입니다 (21장, 25장).
- **CellPLM**: 유전자 대신 개별 세포 자체를 시퀀스 토큰으로 취급하고 가우시안 혼합 공간 사전지식을 결합해 48,082개 세포를 0.85초에 처리하는 세포 단위 트랜스포머입니다 (19장).
- **CellRank 2**: RNA velocity, pseudotime, 실제 발달 시간, 최적수송에서 얻은 마르코프 전이 커널을 결합해 세포 계통 운명 확률을 추정하는 다중 뷰 운명 매핑 프레임워크입니다 (21장).
- **CellTRIP**: 상호작용하는 개별 세포를 32차원 연속 환경 안의 자율 에이전트로 모델링하고 이웃 셀프 어텐션을 결합해 공간 및 perturbation 동역학을 학습하는 다중 에이전트 강화학습(PPO) 프레임워크입니다([Kalafut et al. 2025](https://doi.org/10.1101/2025.11.21.689815), preprint) (24장).
- **CellVS-Net**: 화합물, shRNA, ORF, 리간드 perturbation 자료로 50개 PCA 메타유전자(metagene) 위의 맥락 조건부 가우시안 그래프 모델(GGM)을 학습해 perturbation에 따른 유전자 의존 네트워크를 예측하고 DTR-Bench에서 화합물과 유전 표적을 매칭하는 모델입니다([Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149), preprint) (23장).
- **CellWhisperer**: 108만 개 세포-설명 쌍으로 CLIP 정렬 학습을 수행해 자연어 세포 검색(AUROC 0.927)과 177개 세포 유형 제로샷 주석을 지원하는 멀티모달 전사체-텍스트 모델입니다 (20장).
- **chemCPA**: 이산 약물 조회표를 가중치가 고정된 분자 인코더(예: RDKit-2D descriptor)와 화학 구조 조건부 용량 스케일러로 대체해 학습에 포함되지 않은 약물에 대한 단일세포 반응을 예측하는 CPA 확장 모델입니다([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)) (23장).
- **ChIP-seq (Chromatin Immunoprecipitation Sequencing)**: 특정 생물학적 시료에서 DNA 전반의 전사인자 결합 부위나 히스톤 변형을 지도화하는 유전체 전역 분석법입니다 (5장, 8장).
- **Chreode**: 가중치가 고정된 scVI-128 잠재 공간 위에서 생쥐 배아 세포 248만 개로 사전학습한 단일 단계 Waddington-DiT 세포 월드 모델로 임의 시간 간격 전이를 퍼텐셜 기울기, 반대칭 curl 성분, 확률적 분산으로 분해해 64.8 ms 한 번의 순전파로 계산합니다([Qiu et al. 2026](https://doi.org/10.48550/arxiv.2605.28111), preprint) (24장).
- **Chromatin accessibility**: DNA가 전사인자와 핵산분해효소에 물리적으로 열려 있는 정도이며 DNase-seq이나 ATAC-seq으로 유전체 전역에서 측정합니다 (8장).
- **CINEMA-OT**: independent component analysis (ICA)와 Chatterjee 의존성 분리를 결합해 교란 요인을 제거하고 개별 처리 효과(ITE)를 추정하는 인과적 최적수송 방법입니다 (21장).
- **CITE-seq / WNN**: scRNA-seq과 DNA 바코드 표면 항체를 결합한 멀티모달 분석법이며 세포마다 RNA와 단백질 모달리티의 가중치를 조절하는 가중 최근접 이웃(Weighted Nearest Neighbors, WNN)으로 통합합니다 (18장).
- **Claim-matched hold-out ladder** (주장 적합 홀드아웃 사다리): 무작위 세포 단위 분할에서 공여자, 병인 및 종, 학습에 포함되지 않은 개입, 맥락과 개입 동시 제외 분할에 이르기까지 검증 분할을 모델의 적용 주장에 맞추는 5단계 평가 체계입니다 (22장).
- **Classifier-free guidance**: 별도의 분류기 헤드 없이 NTv3 MDLM 같은 마스크드 확산 또는 자기회귀 서열 모델이 표적 세포 유형의 활성을 띠는 서열을 생성하도록 유도하는 샘플링 기법입니다 (17장).
- **ClinGen PP3/BP4 calibration** (ClinGen PP3/BP4 보정): 국소 positive 우도비를 이용해 연속형 계산 예측기 점수를 ACMG/AMP의 지지(Supporting), 중등도(Moderate) 또는 강력(Strong) 병원성(pathogenic) 및 비병원성(benign) 근거로 확률적으로 사상하는 절차입니다 (7장).
- **CLM-X**: scRNA-seq 3,600만 개와 scATAC-seq 280만 개 프로파일로 사전학습해 BMMC 통합에서 MultiVI(0.540)를 앞선 ARI 0.718을 달성한 다방향 RNA 및 chromatin accessibility 파운데이션 모델입니다 (20장).
- **CMonge**: 단일 전역 조건부 Monge gap 최적수송 사상으로 다봉성 세포 아집단을 보존하면서 학습에 포함되지 않은 화학 perturbation에 대해 chemCPA 대비 약 10분의 1 수준의 MMD를 달성하는 모델입니다 (21장, 23장, 25장).
- **Co-evolving world model** (공진화 월드 모델): 지속적으로 재학습되는 상태 전이 모델과 능동적 perturbation 계획기(신뢰 상한 기반 베이즈 최적화[UCB BO] 등)를 폐쇄 루프로 결합한 구조입니다. 근시안적 질의가 이어지면 분포 내 오차를 95% 이상 줄이는 동시에 분포 외 오차를 약 4배까지 키울 수 있습니다([Lewis & Zueco 2026](https://openreview.net/forum?id=64iwpu7HO0), preprint) (24장).
- **Composition effect** (구성 효과): 각 세포 계통의 세포 내 발현량은 일정한데 세포 유형 비율이 달라져 벌크 유전자 발현의 fold change가 변한 것처럼 보이는 현상입니다 (18장).
- **Compositional Perturbation Autoencoder (CPA)**: 적대적 판별기를 이용해 기저 세포 상태를 가산적 perturbation, 공변량, 연속 용량-시간 임베딩과 분리하는 오토인코더입니다 (21장, 23장, 25장).
- **Compounding rollout error** (전개 누적 오차): 전이 모델이 미세한 편향이 포함된 자신의 예측 출력을 다음 단계 입력으로 반복 투입할 때 전개 구간 H에 따라 초선형으로 커지는 오차로 닫히지 않은 단일세포 예측기를 생물학적 다양체 밖으로 이탈시킵니다 (24장).
- **Confounding** (교란): 측정되지 않은 제3의 변수가 예측변수와 결과변수 모두에 영향을 미쳐 발생하는 허위 연관성입니다 (1장).
- **Contextualized embedding** (문맥화 임베딩): 글의 모든 주변 토큰을 조건으로 삼아 결정되는 문맥 의존적 토큰 벡터이며 `expression`이나 `CAT` 같은 다의어의 서로 다른 의미를 구분합니다 (11장).
- **Contiguous span masking** (연속 구간 마스킹): 인접한 중첩 토큰이 숨겨진 서열 정보를 누출하지 않도록 DNABERT에서 연속된 *k*개의 중첩 k-mer 토큰을 동시에 마스킹하는 기법입니다 (13장).
- **Contribution weight matrix (CWM)** (기여도 가중치 행렬): BPNet에서 도입된 염기 수준 기여도 motif 표현으로 motif 문자를 실제 모델 기여도 점수로 스케일링합니다 (9장).
- **Convolutional filter** (합성곱 필터): 원-핫 인코딩된 DNA 서열 위를 미끄러지며 특정 위치에 여러 염기를 허용하는 축퇴(degenerate) 서열 motif나 고차 motif 조합을 탐지하는 학습 가능한 가중치 행렬입니다 (9장).
- **Convolutional neural network (CNN)**: 서열이나 영상 위를 공유 국소 가중치 필터로 훑어 위치에 무관한 패턴을 탐지하는 아키텍처입니다 (4장).
- **Copy-number variant (CNV)**: DNA 카피 수(copy number)와 gene dosage를 변화시키는 50 bp 초과의 불균형 structural variant(결실 또는 중복)이며 SV의 하위 집합입니다 (5장).
- **Count-aware variational autoencoder** (count-aware 변분 오토인코더): scVI로 대표되는 확률적 생성 모델로 라이브러리 크기와 배치 공변량을 명시적으로 모델링하면서 신경 인코더와 음이항 카운트 우도를 결합합니다 (21장).
- **Credible interval** (신용구간): 사후확률 질량의 지정된 비율(예: 95%)을 포함하는 매개변수 구간입니다 (2장).
- **CREOLA**: LLM이 생성한 임상 기록의 환각 비율(1.47%)과 누락 비율(3.45%)을 정량화하는 임상의 주석 기반 평가 프레임워크입니다([Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7)) (11장).
- **CRISPR knockout / knockdown**: 유전자의 인과적 기능을 검증하기 위해 사용하는 표적 genome 또는 전사 perturbation 기법입니다 (1장).
- **CrispyDrug**: Sinkhorn Wasserstein 균형 손실로 규제한 공유 K562 ZINB 잠재 공간에 유전 perturbation(ESM2)과 화합물 perturbation(MoLFormer와 로그 용량)을 함께 정렬하는 인과 프레임워크입니다(preprint) (23장).
- **Critical temporal measurement interval (Δ)** (임계 시간 측정 간격): 파괴적 단일세포 스냅샷 사이의 잠재 집단 대응 관계를 복원하는 문제가 선형 동역학에서도 NP-hard로 전환되는 이론적 표본추출 간격 임계값으로 실제 2i 리프로그래밍에서 12시간과 36시간 간격 사이에 MMD²가 약 3배 뛰는 현상으로 나타납니다([Jafari et al. 2026](https://proceedings.mlr.press/v306/jafari26a.html)) (24장).
- **Cryptic splice site**: 평소에는 스플라이소좀이 무시하지만 유전변이에 의해 활성화되어 비정상 스플라이싱이나 pseudoexon 포함을 유도할 수 있는 잠재적 GT/AG 유사 서열입니다 (10장).

---

## D

- **DART-Eval**: 230만 개 ENCODE cCRE와 1,443개 HOCOMOCO motif에 걸쳐 ChromBPNet 대비 counterfactual QTL 격차를 드러내는 5개 과제 조절 DNA 언어 모델 벤치마크입니다([Patel et al. 2024](https://doi.org/10.52202/079017-1981)) (12장).
- **De novo variant**: 생물학적 부모 양쪽에는 없지만 자녀에게서 새로 나타난 생식세포(germline) mutation입니다(인간 genome당 약 70개) (5장).
- **Decoder-only transformer** (디코더 전용 트랜스포머): 다음 토큰 예측과 서열 설계를 위해 하삼각 인과 마스크를 사용하는 자기회귀 아키텍처입니다 (11장).
- **Deep learning (DL)** (딥러닝): 다층 신경망을 사용해 계층적 특성 표현을 학습하는 머신러닝의 하위 분야입니다 (1장).
- **Deep mutational scanning (DMS) / MAVE**: 세포 내에서 수천에서 수백만 개 유전변이의 기능적 결과를 직접 측정하여 순환성이 없는 벤치마크를 제공하는 고처리량(high-throughput) 실험 분석법입니다 (7장).
- **Deep neural network** (심층 신경망): 여러 은닉층이 순차적으로 쌓여 구성된 신경망입니다 (3장).
- **DeepLiver**: 간 소엽 전역에서 간세포 공간 구역화(zonation)를 조절하는 인핸서 서열 문법을 해독하는 딥러닝 모델입니다 (20장).
- **DeepSEA**: 딥러닝 기반 서열 분석기(Deep learning–based SEQuence Analyzer)로 1,000 bp 구간 중앙의 200 bp 구간에서 919개 염색질 특성(전사인자 690개, DHS 125개, 히스톤 104개)을 예측하는 3개 합성곱층 다중 과제 CNN입니다 (9장).
- **Devo**: gradient 전달을 차단한(detached) 오토인코더(d_z = 200), 4-토큰 causal 마스크 트랜스포머(매개변수 1억 6,090만 개), 조건부 플로우 매칭, 집단 적률 일치 손실을 결합해 척추동물 배아발생 18단계 전개를 수행하고 MERFISH 뇌 노화와 Visium 폐암 진행용 2-토큰 Spatial Devo(5,870만 개)를 포함한 시공간 세포 월드 모델입니다([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (24장).
- **Differentiable hybrid ODE model** (미분 가능한 하이브리드 상미분방정식 모델): CellBox로 대표되는 기전 기반 상미분방정식 네트워크로 동역학 상호작용 가중치를 perturbation 데이터에 대해 자동 미분을 통해 end-to-end로 학습합니다 (25장).
- **Dilated convolution**: 커널 요소(필터 탭) 사이에 일정한 간격을 두어 매개변수 수를 늘리지 않고도 깊이에 따라 수용장이 지수적으로 확장되게 하는 확장 합성곱층입니다 (4장, 9장).
- **DILImap**: 약물 유발 간손상 예측(ToxPredictor 민감도 88%, 특이도 100%)을 위해 300종 화합물을 4개 용량으로 일차 인간 간세포에서 프로파일링한 화합물 perturbation 검증 자원입니다 (22장, 23장).
- **DILIrank 2.0 / DILIst**: FDA 의약품 허가 라벨과 문헌 근거를 종합해 구축한 임상 간독성 참조 벤치마크입니다. DILIrank 2.0은 FDA 승인 약물 1,336종을 네 위험 등급으로 분류하고([Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485)) DILIst는 약물 1,279종의 이분형 인간 간독성 라벨을 제공합니다([Thakkar et al. 2020](https://doi.org/10.1016/j.drudis.2019.09.022)) (23장).
- **Directed acyclic graph (DAG)** (방향성 비순환 그래프): 순환 고리 없이 방향성 화살표로 인과 연결을 나타내는 공식 인과 경로 도표입니다 (1장).
- **Distributional hypothesis** (분포 가설): 비슷한 주변 문맥에 등장하는 단어들이 서로 관련된 의미적 특성을 공유한다는 언어학 원리입니다 (11장).
- **DNABERT / DNABERT-2**: 인간 중첩 k-mer 기반 초기 DNA 인코더(약 8,900만 매개변수)와 135종 BPE, ALiBi, FlashAttention 기반 후속 인코더(1억 1,700만 매개변수)입니다 (14장).
- **DNAChunker**: BiMamba 경계 확률 라우팅 `p_t = 0.5(1 − cos(q_t, k_{t−1}))`, 마스크 보호, 양방향 SCAN 복원을 결합한 매개변수 1억 7,200만 개의 학습 가능한 DNA 토크나이저입니다 (13장).
- **DNAGrinder**: 상대 FLOPs 1.0배로 30개 GUE 및 인핸서 과제에서 평균 점수 73.01을 달성한 매개변수 6,360만 개의 경량 ME-BPE DNA 인코더입니다 (14장).
- **DNALONGBENCH**: 5개 장거리 유전체 과제(100 kb–1 Mb) 모두에서 지도 학습 전문 모델(ABC, Enformer, Puffin-D, Akita)이 비지도 HyenaDNA와 Caduceus를 앞선다는 점을 입증한 벤치마크입니다 (17장).
- **DNase-seq (DNase I hypersensitive sites sequencing)**: DNase I 효소 절단을 이용해 열린 염색질을 식별하는 유전체 전역 분석법입니다 (8장).
- **Domain shift** (도메인 이동): 사전학습 데이터와 목표 평가 서열 사이의 체계적 분포 불일치입니다(예: genetic ancestry 차이, 체세포 암 genome 또는 학습 중 접하지 않은 종) (12장).
- **Doublet (heterotypic / homotypic)**: 하나의 비드에 세포 두 개가 함께 포획된 액적입니다. 전사체 검출 도구는 서로 다른 세포 계통의 이형(heterotypic) 쌍은 찾아내지만 같은 유형의 동형(homotypic) 쌍에는 유전적 역다중화가 필요합니다 (18장).
- **Dropout** (드롭아웃): 학습 중 은닉층 활성화를 무작위로 0으로 만드는 확률적 규제(regularization) 기법입니다 (3장).
- **Drug inhibition** (약물 억제): 인과적 표현형 효과를 평가하기 위해 저분자 약물로 단백질 기능을 차단하는 방법입니다 (1장).
- **Drug-induced liver injury (DILI)** (약물 유발 간손상): 치료제나 후보 화합물로 인해 발생하는 급성 또는 만성 간독성입니다. 미국 급성 간부전 사례의 50% 이상과 시판 후 의약품 철회의 18%를 차지하며 간세포 내재적 스트레스와 HLA 제한성 특이체질성 면역 손상을 모두 포괄합니다 (23장).
- **Dynamic Range Fraction (DRF)**: perturbation 데이터셋의 전체 변동 가운데 differentially expressed gene 전반에서 재현 가능한 생물학적 신호가 차지하는 비율을 정량화하는 보정 지표입니다 (22장).
- **Dynamo**: 대사 표지와 스플라이싱 반응속도로부터 해석적 전사체 속도 벡터장을 학습해 *in silico* perturbation을 시뮬레이션하는 연속 벡터장 재구성 프레임워크입니다 (21장).

---

## E

- **Eigen**: 임상 학습 레이블 없이 레이블 없는 공분산 구조로부터 주석 가중치를 학습하는 비지도 스펙트럼 메타 예측기입니다 (7장).
- **ENCODE (Encyclopedia of DNA Elements)**: 표준화된 후성유전체 및 전사체 분석으로 인간 조절 요소(3단계 926,000개 초과, 4단계 237만 개 초과 cCRE)를 목록화하는 컨소시엄입니다 (8장).
- **Encoder-only transformer** (인코더 전용 트랜스포머): 표현 학습, 개체명 인식(NER), 분류를 위해 마스크 없는 전체 셀프 어텐션과 마스크드 언어 모델링을 사용하는 양방향 아키텍처입니다 (11장).
- **Enformer**: 5,313개 인간 및 1,643개 생쥐 CAGE와 염색질 트랙을 예측하는 하이브리드 CNN-트랜스포머입니다(196,608 bp 입력, 합성곱 블록 7개, 8헤드 트랜스포머 블록 11개, 중앙 128 bp 구간 896개) (10장).
- **Enhancer** (인핸서): 전사인자 모집을 통해 세포 유형 및 발생 단계에 따라 표적 유전자의 전사를 증가시키는 원거리 *cis*-조절 DNA 요소입니다(활성 상태에서 H3K4me1과 H3K27ac 표지를 지닙니다) (5장, 8장).
- **Ensemble learning** (앙상블 학습): 여러 특성이나 개별 구성 모델을 결합해 분산과 단일 도구의 체계적 편향을 줄이는 머신러닝 접근법입니다 (7장).
- **EpiAgent**: 대규모 인간 염색질 아틀라스 전반의 scATAC-seq peak 접근성 토큰으로 직접 사전학습한 단일세포 후성유전체 파운데이션 모델입니다 (20장).
- **Epigenome** (후성유전체): DNA 서열을 바꾸지 않고 유전자 발현을 조절하는 DNA와 히스톤의 화학적 변형 및 chromatin accessibility 상태입니다 (8장).
- **Epistasis**: 한 유전변이의 표현형 영향이 다른 locus의 allele에 따라 달라지는 비가산적 상호작용입니다 (5장).
- **Epistemic uncertainty**: 지식이나 데이터 부족, 또는 모델 간 불일치에서 비롯되며 관측이 늘어날수록 줄일 수 있는 불확실성입니다 (2장).
- **Epoch** (에폭): 전체 학습 데이터셋을 한 번 완전히 순회하는 학습 단위입니다 (3장).
- **Equal-mass binning** (동일 빈도 구간화): scGPT에서 각 세포의 0이 아닌 유전자가 구간마다 거의 같은 수로 들어가도록 분위수 기준으로 이산 구간을 배정하는 세포별 이산화 기법입니다 (19장).
- **ESM-2 / ESM3**: 조밀한 진화적 확장을 보여 주는 자기지도 단백질 언어 모델입니다(ESM-2: UniRef50 기반 매개변수 800만–150억 개; ESM3: 서열-구조-기능 멀티모달 매개변수 14억–980억 개) (12장).
- **ESM-2 protein-anchored embedding** (ESM-2 단백질 임베딩 기반 표현): 임의의 종에 속한 각 단백질 코딩 유전자를 가중치가 고정된 ESM-2(매개변수 150억 개) 단백질 언어 모델 임베딩으로 표현하는 방식입니다(SATURN, UCE, TranscriptFormer, scPRINT에서 사용). Ortholog 표가 필요 없는 대신 non-coding RNA는 제외됩니다 (20장).
- **Evo 1 / Evo 2**: 멀티 하이브리드 StripedHyena 및 StripedHyena 2 기반 causal 단일 뉴클레오타이드 유전체 모델입니다(Evo 1: 매개변수 70억 개, 131 kb, 3,000억 nt; Evo 2: 매개변수 70억/400억 개, 1 Mb, OpenGenome2 9조 nt) (16장).
- **Evolutionary conservation** (진화적 보존): 유해한 mutation에 작용하는 정화 선택으로 인해 여러 종에 걸쳐 DNA나 아미노산 서열이 보존되는 현상입니다 (6장).
- **Exonic splicing enhancer (ESE) / Intronic splicing silencer (ISS)** (엑손 스플라이싱 인핸서 / 인트론 스플라이싱 사일런서): RNA 결합 단백질을 통해 엑손 포함을 촉진하거나 cryptic splice site를 억제하는 *cis*-작용 RNA 서열 요소입니다 (10장).
- **Expected calibration error (ECE)** (기대 보정 오차): 모델의 예측 신뢰도 확률과 실제 정확도 사이의 괴리를 정량화하는 지표이며 분류군 분포 이동 하에서 epinet 재보정과 함께 평가합니다 (17장).
- **Extended-connectivity fingerprint (ECFP / Morgan fingerprint)** (확장 연결 분자 fingerprint): 각 원자 주변의 결합 반경 안 부분 구조를 고정 길이 이진 벡터(통상 반경 2의 2,048비트 ECFP4)로 부호화하는 circular fingerprint입니다([Rogers & Hahn 2010](https://doi.org/10.1021/ci100050t)) (23장).

---

## F

- **Factorized nucleotide-level supervision (FNS)** (염기 수준으로 분해된 지도학습): 6배 토큰 압축을 유지하면서도 6-mer 확률 분포를 위치별로 주변화(`P(b_j) = ∑_{v: v_j=b} p(v)`)해 단일 뉴클레오타이드 변이 해상도를 산출하는 학습 및 디코딩 목적함수입니다 (13장).
- **Fast Fourier transform (FFT)** (고속 푸리에 변환): 주파수 영역 곱셈을 통해 길이 L의 합성곱을 O(L log L) 시간에 계산하는 알고리즘입니다 (16장).
- **Feature map** (특성 맵): 서열 위치 전반에 걸친 필터 활성화 점수를 기록한 출력 벡터입니다 (4장).
- **Feature-wise Linear Modulation (FiLM)**: 맥락 벡터에서 예측한 특성별 곱셈 계수와 가산 편향을 은닉 활성에 적용하는 조건화 연산(`h'_g = γ_g ⊙ h_g + β_g`)입니다. 곱셈 계수 `γ_g`가 예측 성능의 대부분을 담당합니다([Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)) (23장).
- **Few-shot learning** (퓨샷 학습): 규제된 튜닝, 임베딩 유사도 또는 프롬프팅을 통해 단 5–100개의 레이블 데이터만으로 사전학습 모델을 새로운 유전체 과제에 적응시키는 방법입니다 (12장).
- **Filter / kernel** (필터 / 커널): 입력 서열 위를 훑으며 탐색하는 학습 가능한 가중치의 작은 행렬입니다 (4장).
- **Five-tier domain evidence hierarchy** (5단계 도메인 근거 체계): CMH 임상 준비도 평가에서 모델을 Tier 0(도메인 근거 없음, 348/368)부터 Tier 1(데이터 포함), Tier 2(도메인 평가), Tier 3(독립 외부 검증, 1/368), Tier 4(전향적 기능 검증, 0/368)까지 분류하는 5단계 체계입니다 (22장).
- **FlashAttention**: `Q × Kᵀ` 행렬 블록을 GPU SRAM 안에서 타일링해 주 메모리에 전체 `L × L` 어텐션 행렬을 생성하지 않고도 정확한 셀프 어텐션을 계산하는 하드웨어 인식 알고리즘입니다 (11장, 16장).
- **Flow matching** (플로우 매칭): 시뮬레이션 반복 없이 신경 속도장 `dx/dt = v_θ(x, t, c)`를 학습해 출발 세포 분포에서 목표 세포 분포로 표본을 연속 수송하는 생성 학습 목적 함수입니다 (21장).
- **Flow-JEPA**: 결정론적 단일 단계 자기회귀 잠재 회귀를 궤적 수준 조건부 플로우 매칭과 SIGReg 규제로 대체한 Joint-Embedding Predictive Architecture 모델로 잡음이 없는 계획 성공률을 86%에서 92%로, 잡음 조건 성공률을 67%에서 86%로 높였습니다([Huo et al. 2026](https://doi.org/10.48550/arxiv.2608.29029), preprint) (24장).
- **Flux balance analysis (FBA)** (플럭스 균형 분석): 화학량론적 정상 상태 질량 보존(S · v = 0)과 용량 경계(v_min ≤ v ≤ v_max) 제약 아래에서 세포 목적 함수(b = cᵀ · v)를 최대화하는 제약 기반 선형 계획법입니다 (25장).
- **Forward propagation** (순전파): 입력을 출력 예측값으로 변환하는 층별 순차 계산 과정입니다 (3장).
- **Foundation model** (파운데이션 모델): 방대한 레이블 없는 생물학 또는 텍스트 데이터 모음에서 자기지도 학습으로 사전학습한 뒤 다양한 downstream task에 적응시키는 대규모 모델입니다 (1장, 12장, 19장).
- **Frameshift indel** (프레임시프트 indel): 길이가 3 bp의 배수가 아니어서 하류의 모든 코돈 해독틀을 이동시키는 코딩 영역의 삽입 또는 결실(indel)입니다 (5장).
- **Frozen probing**: 사전학습 백본의 모든 가중치를 고정한 채 가벼운 선형, MLP 또는 얕은 CNN 출력 헤드만 학습하여 평가하거나 적용하는 방식입니다 (12장).

---

## G

- **GEARS**: gene co-expression 그래프와 Gene Ontology 그래프 위의 이중 그래프 신경망을 결합해 학습에 포함되지 않은 단일 유전자 및 2유전자 CRISPR knockout을 예측하는 perturbation 아키텍처입니다 (21장, 25장).
- **GENA-LM / ModernGENA**: 긴 구간 BPE DNA 인코더입니다(GENA-LM: T2T-CHM13 기반 4.5–36 kb BigBird/RMT; ModernGENA: 척추동물 443개 조립 서열 기반 ModernBERT) (14장).
- **Gene-identity confounding (Type 2 circularity)** (유전자 식별 정보에 의한 교란, 2형 순환성): 예측기가 유전자 내부의 변이를 구분하지 못하면서도 유전자별 병원성 및 비병원성(benign) 레이블 비율을 암기해 높은 전체 AUROC를 얻는 벤치마크 artifact입니다 (7장).
- **GeneBayes (s_het)**: 짧은 유전자에서 나타나는 LOEUF의 statistical power 손실을 극복한 유전자별 이형접합 적합도 비용의 경험적 베이즈 추정치입니다 (6장).
- **GeneCompass**: PECA2 조절 네트워크, 프로모터 서열, HGNC 유전자 패밀리, co-expression의 네 가지 생물학적 사전지식을 주입해 인간과 생쥐 세포 1억 180만 개로 사전학습한 파운데이션 모델입니다 (20장).
- **Geneformer v1 / v2**: 사전학습 데이터셋 중앙값 기준 순위값 인코딩을 사용하는 단일세포 트랜스포머로 v1(매개변수 1,000만 개, 입력 context 길이 2,048, 전체 2,990만 및 필터링 2,740만 세포, 평균 풀링)에서 v2(1억 390만 세포, 입력 context 길이 4,096, `<CLS>`/`<EOS>`, 최대 매개변수 3억 1,600만 개, 4비트 QLoRA 및 8비트 양자화)로 확장되었습니다 (19장).
- **GenePT**: 일반 언어 모델로 NCBI 유전자 요약을 임베딩하는 텍스트 기반 기준 모델이며 로지스틱 회귀와 결합해 유전자 간 상호작용에서 AUC 0.82를 달성합니다 (20장, 22장).
- **GENERator-v2**: FNS 주변화(marginalization)와 유전자 중심 압축(GCP)을 결합해 ClinVar AUPRC 0.942로 Evo 2-7B와 동등한 성능을 내는 매개변수 1B–3B, 98 kb 자기회귀 6-mer DNA 파운데이션 모델입니다 (17장).
- **GenoJEPA**: 토큰 복원 없이 16 bp 패치와 ModernBERT, SIGReg 잠재 표현 예측 손실을 결합해 매개변수 5,200만 개로 55개 유전체 과제에서 4억 9,400만 개 NT-v2를 상회하는 비생성형 모델입니다 (14장).
- **Genos**: HPRC, HGSVC, CEPH의 완전한 인간 haplotype 636개로 학습한 1 Mb 전문가 혼합(MoE) 인간 pangenome DNA 모델(총 1.25B/10.27B, 활성 0.33B/2.87B 매개변수)입니다 (17장).
- **GERP++ (Genomic Evolutionary Rate Profiling)**: 종 정렬의 중립 가지 길이를 상한으로 갖는 rejected substitutions 점수(`RS = n(1 − r)`)입니다 (6장).
- **GET**: DNA 서열 motif 문법과 chromatin accessibility를 결합해 학습에서 제외한 세포 유형의 전사를 예측하고 원거리 non-coding 유전변이를 우선순위화하는 General Expression Transformer입니다 (20장).
- **Gnocchi**: 코딩 및 비코딩 변이 우선순위화를 위해 gnomAD genome 76,156개로부터 계산한 전장 유전체 1 kb 인간 변이 제약 점수입니다 (6장).
- **GPN / GPN-MSA / GPN-Star**: 십자화목 식물 모델(GPN)에서 척추동물 100종 전장 유전체 MSA 조건화 모델(GPN-MSA, 매개변수 8,600만 개)과 계통발생(phylogeny)을 반영한 분지군 어텐션 모델(GPN-Star, 매개변수 2억 개)로 발전한 단일 뉴클레오타이드 DNA 언어 모델입니다 (14장).
- **Gradient** (기울기): 손실이 가장 가파르게 증가하는 방향을 가리키는 편미분 벡터입니다 (3장).
- **Gradient attribution** (기울기 기여도 분석): 원-핫 DNA 같은 입력에 대해 예측값을 미분하여 각 뉴클레오타이드의 중요도를 점수화하는 기법입니다 (3장).
- **GRouNdGAN**: 생성기 내부에 gene regulatory network 구조를 통합해 모의 단일세포 프로파일이 알려진 전사인자-표적 의존성을 따르도록 하는 인과적 생성적 적대 신경망입니다 (21장).
- **GROVER**: 빈도 균형 601개 토큰 BPE 어휘를 사용하는 인간 서열 전용 12층 BERT 인코더입니다(약 2.1 kb 구간, 마스킹 비율 2.2%) (14장).
- **GUANinE v1.1**: 지도 학습 서열-기능 모델(chromatin propensity 우세)과 비지도 유전체 언어 모델(진화적 보존 우세) 사이의 과제별 상보성을 입증한 다중 과제 벤치마크입니다 (17장).
- **GUE (Genome Understanding Evaluation)**: DNA 파운데이션 모델을 비교하기 위한 28개 데이터셋, 7개 과제 표준 유전체 벤치마크(70–1,000 bp; GUE+는 최대 10 kb)입니다([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)) (12장).

---

## H

- **Haploinsufficiency**: 두 유전자 카피 중 하나가 기능을 잃었을 때 남은 하나의 기능적 유전자 카피만으로는 정상 생리를 유지하기에 부족해 우성 질환을 일으키는 유전 기전입니다 (6장).
- **HEIMDALL tokenizer taxonomy** (HEIMDALL 토크나이저 분류 체계): 통제된 비교를 위해 모든 단일세포 전사체 토크나이저를 유전자 식별 정보(`F_G`), 발현값 인코딩(`F_E`), 세포 시퀀스 구성(`F_C`)으로 분해하는 모듈형 체계입니다 (19장).
- **Hepa-RAFT**: 가중치가 고정된 768차원 MoLFormer 임베딩, 1,284개 간세포 자료로 사전학습한 유전자별 `attn_film` 5,000유전자 디코더, 165개 약물 참조 메모리를 활용하며 추가 학습 매개변수가 없는 두 개의 검색 헤드(발현 보정 `P_Δ`와 DILI 투표 `M + P_raw + A + T`)를 결합한 검색 증강 가상 간세포 프레임워크입니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop) (23장).
- **Heteroscedastic Gaussian loss** (이분산 가우시안 손실): 유전자별 평균과 로그 분산을 함께 예측해 소표본 고차원 전사체 회귀에서 잡음이 큰 유전자의 손실 가중치를 자동으로 낮추는 음의 로그 우도 목적 함수입니다 (23장).
- **Hi-C**: 쌍별 3차원 핵 내 접촉, TAD, 구획, 인핸서-프로모터 루프(loop)를 지도화하는 유전체 전역 염색체 입체구조 포획 기법입니다 (5장).
- **Hidden layer** (은닉층): 입력층과 출력층 사이에서 특성 표현을 학습하는 중간 뉴런층입니다 (3장).
- **HoloCell**: RNA, 염색질, 단백질 분석을 아우르는 HMOC-468M으로 사전학습해 PBMC Multiome에서 ARI 0.752를 달성한 매개변수 8억 6,000만 개 멀티모달 단일세포 파운데이션 모델입니다 (20장).
- **Homology leakage** (서열 상동성에 의한 데이터 누출): paralog, 위치가 이동한 중복 서열(shifted copy) 또는 근연 서열이 학습 세트와 테스트 세트 양쪽에 포함되어 모델의 일반화 성능이 인위적으로 부풀려지는 평가 편향입니다 (17장).
- **Human Cell Atlas (HCA)**: 단일세포 및 공간 오믹스를 이용해 약 37.2조 개 인간 세포의 세포 유형을 지도화하는 18개 생물학 네트워크 기반 국제 컨소시엄입니다 (25장).
- **HybriDNA**: Mamba2와 트랜스포머층을 7:1 비율로 결합한 하이브리드 DNA 모델입니다(매개변수 3억–70억 개, 131 kb, 845종) (16장).
- **HyenaDNA**: 암묵적 MLP 매개변수화 FFT long convolution과 순차 게이팅을 사용해 최대 1 Mb를 처리하는 causal(디코더 전용) 단일 뉴클레오타이드 DNA 모델입니다 (16장).
- **Hyperparameter** (하이퍼파라미터): 가중치를 적합하기 전에 선택하는 아키텍처 또는 학습 설정값입니다 (3장).

---

## I

- **IA³**: 내부 어텐션과 순전파 신경망 활성화를 스케일링하는 매개변수 효율적 적응 기법입니다(매개변수 약 0.1%, 18개 NT 과제 전반에서 체크포인트 저장 공간 1,000배 절감) (12장).
- **In silico mutagenesis (ISM)**: 서열 구간의 모든 뉴클레오타이드를 체계적으로 치환하는 계산을 통해 각 염기가 예측된 조절 활성에 미치는 기여도를 정량화하는 방법입니다 (8장).
- **In-context learning** (인컨텍스트 학습): Stack처럼 대응되는 대조군 및 perturbation 세포 집합 프롬프트를 조건으로 주어 가중치 갱신 없이 추론 시점에 새로운 생물학적 맥락으로 예측을 적응시키는 방식입니다 (21장).
- **InChIKey**: 국제 화학 식별자(InChI)에서 유도한 27자리 고정 길이 해시 식별자입니다. 앞 14자리가 분자 연결 구조를 나타내므로 약물 데이터셋 사이의 구조 중복 제거와 입체이성질체 및 사전학습 중복 점검에 사용합니다 (23장).
- **Indel**: 관례적으로 길이가 1–50 bp인 작은 DNA 삽입 또는 결실입니다 (5장).
- **Individual treatment effect (ITE)** (개별 처리 효과): 교란 변동을 제거한 뒤 단일 세포의 perturbation 후 상태와 대응되는 비처리 기준 상태를 비교한 세포 특이적 반사실 반응입니다 (21장).

---

## J

- **JanusDNA**: 독립적인 순방향 및 역방향 Mamba와 16-전문가 MoE 스택을 FlexAttention으로 융합해 15% MLM 대신 100% 모든 토큰에서 손실을 계산하는 양방향 sub-quadratic DNA 모델입니다 (16장).
- **Joint-Embedding Predictive Architecture (JEPA)**: 잡음이 큰 원시 카운트 대신 잠재 공간에서 마스크된 표적 표현을 예측하는 자기지도 학습 구조로 TERRA의 공간 niche, CellOS의 정적 전사체 표현(view), LeWorldModel과 Flow-JEPA 같은 시간적 잠재 월드 모델에 적용됩니다 (20장, 21장, 24장).

---

## L

- **Lab-in-the-loop active learning**: 가상세포의 불확실성 추정 및 멀티모달 획득 전략(IterPert, DiscoBAX 등)과 표적 wet-lab Perturb-seq 스크리닝을 결합해 모델을 반증하고 갱신하는 반복 순환 과정입니다 (25장).
- **LangCell**: 제로샷 세포 유형 주석(PBMC10K F1 89.6%)을 위해 Geneformer 임베딩과 OBO Cell Ontology 텍스트 설명을 대조 정렬한 세포-언어 인코더입니다 (20장).
- **Latent disentanglement** (잠재 표현 요인 분리): 조합적 일반화를 위해 세포의 학습된 잠재 표현을 기저 상태, perturbation, 용량, 공변량 부분공간으로 분리하는 기법입니다 (21장, 25장).
- **Latent Mechanism Unit (LMU / VCLMU)** (잠재 기전 단위): VCLMU에서 perturbation 전이 중 동적으로 선택되는 객체 중심 희소 경로 슬롯으로 학습에서 제외한 CRISPR perturbation의 86.6%에서 enrichment(19.9배)를 포착하며 슬롯 간 중복이 거의 없습니다(중앙값 Jaccard 0.0079)([Miao et al. 2026](https://doi.org/10.48550/arxiv.2610.04475), preprint) (24장).
- **Learning rate** (학습률): 경사 하강법에서 매개변수 갱신 크기를 조절하는 하이퍼파라미터입니다 (3장).
- **Leiden clustering** (Leiden 군집화): k-최근접 이웃 세포 그래프 위에서 잘 연결된 군집을 보장하는 그래프 커뮤니티 탐지 알고리즘이며 Louvain보다 선호됩니다 (18장).
- **lentiMPRA**: 바코드가 부착된 수십만 개의 후보 조절 요소를 염색체 DNA에 통합하는 렌티바이러스 기반 MPRA 분석법입니다 (8장).
- **LeWorldModel (LeWM)**: 예측 손실과 SIGReg 두 항만으로 end-to-end로 학습하는 매개변수 1,500만 개 규모의 경량 JEPA 월드 모델로 DINO-WM보다 48배 빠르게 계획하면서 동등하거나 높은 제어 성능을 달성합니다([Maes et al. 2026](https://doi.org/10.48550/arxiv.2603.19312), preprint) (24장).
- **Likelihood P(D | H)** (우도): 특정 가설이 참이라고 가정할 때 해당 데이터를 관측할 확률입니다 (2장).
- **Lingshu-Cell**: 18,080개 유전자의 UMI 카운트를 281개 구간으로 이산화해 분류기 없는 안내(CFG)와 외부 사전지식 주입으로 전사체 전체를 생성하는 마스크 이산 확산 모델입니다([Zhang et al. 2026c](https://doi.org/10.48550/arxiv.2603.25240), preprint) (24장).
- **Liver-Chip**: Tier 4 전향적 기능 검증의 기준 플랫폼으로 간 생리와 약물 독성을 구현하는 미세유체 다세포 인간 장기 칩(organ-on-chip)입니다 (22장).
- **LOEUF (Loss-of-Function Observed/Expected Upper Bound Fraction)**: gnomAD에서 유전자의 관측 대 기대 pLoF 비율에 대한 90% 신뢰상한이며 값이 낮을수록 더 강한 이형접합 제약을 뜻합니다 (6장).
- **Log-likelihood ratio (LLR)** (로그 우도비): alternate allele이 학습된 서열 통계에서 얼마나 벗어나는지를 정량화하는 제로샷 변이 점수 `log P(alt | context) − log P(ref | context)`입니다 (14장).
- **Long short-term memory (LSTM)** (장단기 메모리): 망각, 입력, 출력 게이트를 사용해 장거리 셀 상태(cell state) 기억을 보존하는 게이트 순환 아키텍처입니다 (4장).
- **LoRA (Low-Rank Adaptation)** (저랭크 적응): 학습 가능한 저랭크 행렬 `B × A`를 고정된 가중치 `W₀` 옆에 추가해 추론 지연 증가 없이 수행하는 매개변수 효율적 파인튜닝 기법입니다([Hu et al. 2022](https://doi.org/10.48550/arxiv.2106.09685)) (12장).
- **Loss function** (손실 함수): 관측된 목표값 대비 예측 오차를 정량화하고 학습 중 최소화하는 수학적 목적 함수입니다 (1장, 3장).

---

## M

- **Machine learning (ML)** (머신러닝): 알고리즘이 레이블이 있는 데이터나 레이블이 없는 데이터로부터 예측 매개변수를 직접 학습하는 인공지능의 하위 분야입니다 (1장).
- **Macrogene**: SATURN에서 가중치가 고정된 ESM-2 단백질 임베딩을 기준으로 단백질 코딩 유전자를 묶어 1:1 ortholog 표 없이도 종 간 정렬을 가능하게 하는 미분 가능 가중 유전자 군집입니다 (20장).
- **Mamba**: 입력 독립적 대각 행렬 A와 입력 의존적 B(t), C(t), Δ(t)를 갖추어 O(L) 확장성과 4–5배 높은 생성 처리량을 달성하는 선택적 상태 공간 모델입니다 (16장).
- **MAP-KG**: 14개 데이터베이스에서 약물 187,089종, 유전자 22,924개, 간선 694,246개를 통합해 MoleculeSTM, ESM-2, BioBERT 표현을 정렬함으로써 반응이 사전에 측정되지 않은 약물의 단일세포 perturbation 반응을 예측하는 약물-유전자 지식 그래프입니다([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)) (23장).
- **Masked gene prediction** (마스크드 유전자 예측): 유전자 발현 구간(scBERT, scGPT)이나 순위화된 유전자 식별 정보(Geneformer)의 무작위 일부를 가리고 트랜스포머가 세포 문맥으로부터 이를 복원하도록 학습하는 자기지도 사전학습 목적 함수입니다 (19장).
- **Masked language modeling (MLM)** (마스크드 언어 모델링): 양방향 서열 문맥에서 무작위로 숨겨진 토큰을 예측할 때의 교차 엔트로피 손실을 최소화하는 자기지도 학습 목적 함수입니다 (12장).
- **Max pooling** (최대 풀링): 각 구간 안에서 가장 강한 활성화 값만 남기는 국소 다운샘플링 연산입니다 (4장).
- **Maximum a posteriori (MAP)** (최대 사후확률 추정): 사후확률 밀도를 최대화하는 단일 매개변수 점 추정치입니다 (2장).
- **Measurement-noise scaling law** (측정 잡음 스케일링 법칙): 2,328개 모델(R² = 0.967 ± 0.004)에서 전사체 표현 충실도가 UMI 포획 깊이에 따라 어떻게 변하는지를 규명하고 순위 트랜스포머와 scVI 간 강건성-정보 용량 트레이드오프를 드러낸 경험적 법칙입니다 (19장).
- **Mechanism Fidelity Score (MFS)** (기전 충실도 점수): 벤치마크 `scDrugPerturb-Bench`에서 예측된 perturbation 반응이 일반적 스트레스 shortcut으로 전체 상관만 맞추는 대신 선별된 경로와 표적 유전자의 발현 변화 방향(증가와 감소)을 보존하는지 평가하는 지표입니다([Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint) (23장).
- **MergeDNA**: 국소 창(16 bp) ToMe 유사도 병합과 이진 소스 행렬 S를 사용해 토큰 길이를 기능 요소에 적응시키는 매개변수 3억 8,000만 개의 문맥 적응형 동적 토큰화 모델입니다 (13장).
- **Meta-PDS**: 예측된 전사 변화가 벤치마크 전반에서 각 표적 perturbation을 다른 경쟁 perturbation과 얼마나 정확히 구별하는지 종합하는 perturbation 판별 지표입니다 (22장).
- **Meta-predictor** (메타 예측기): 기존 개별 변이 예측기들이 출력한 점수를 결합하는 2차 모델(MetaLR, MetaSVM, REVEL 등)입니다 (7장).
- **MichiGAN**: 변분 오토인코더의 latent disentanglement와 적대적 GAN 보정을 결합해 해석 가능한 잠재 축을 따라 현실적인 단일세포 프로파일을 합성하는 하이브리드 생성 아키텍처입니다 (21장).
- **Missense variant**: 번역된 단백질에서 한 아미노산을 다른 아미노산으로 치환하는 코딩 SNV입니다 (5장).
- **Mode collapse** (모드 붕괴): 생성 모델이 지배적인 세포 집단만 재현하고 scar-associated macrophage(SAM) 같은 희귀 병리 상태나 전이 아집단을 누락하는 실패 양상입니다 (21장).
- **MoLFormer**: PubChem과 ZINC의 약 11억 개 SMILES 문자열로 마스크드 언어 모델링 사전학습을 수행해 임의의 저분자 화합물을 제로샷으로 768차원 벡터에 임베딩하는 12층 회전 어텐션 화학 언어 모델입니다([Ross et al. 2022](https://doi.org/10.1038/s42256-022-00580-7)) (23장).
- **Monge gap**: 학습된 신경 수송 사상이 최적 Wasserstein-2 수송 계획에서 얼마나 벗어나는지를 측정하는 미분 가능 규제 벌점으로 CMonge에서 단일 조건부 perturbation 사상을 학습하는 데 사용됩니다 (21장, 25장).
- **moscot**: 선형 메모리 복잡도의 저랭크 Sinkhorn 최적수송을 통해 시점당 수십만 개 세포에 걸친 시간, 공간, 계통 추적 단일세포 궤적을 사상하는 프레임워크입니다 (21장).
- **MPRA**: 대량 병렬 리포터 분석법(Massively Parallel Reporter Assay)으로 RNA 대 DNA 바코드 비율을 통해 합성된 수천 개 allele의 조절 효과를 동시에 정량화합니다 (5장).
- **Multi-head self-attention** (멀티헤드 셀프 어텐션): 별도의 어텐션 헤드가 서로 다른 생물학적 관계나 장거리 서열 관계를 동시에 포착할 수 있게 하는 병렬 어텐션 투영 구조입니다 (4장, 10장).
- **Multi-task learning** (다중 과제 학습): 공유 신경망 본체를 학습하여 수백에서 수천 개의 관련 염색질 및 발현 분석 결과를 동시에 예측하는 학습 방식입니다 (9장).
- **Multiple sequence alignment (MSA)**: 치환 속도와 보존된 열을 추론하기 위해 여러 종의 DNA나 단백질 서열을 상동 열 단위로 정렬해 비교하는 방법입니다 (6장).
- **MultiVI**: paired 및 unpaired scRNA-seq, scATAC-seq, 표면 단백질 프로파일을 공유 잠재 공간으로 공동 정렬하는 확률적 심층 생성 모델입니다 (20장, 21장).
- **MVCBench**: 도메인 내 높은 가상세포 성능이 leave-plate-out과 교차 데이터셋 LINCS-to-Tahoe 전이에서 급락함을 입증한 다중 맥락 perturbation 벤치마크입니다 (22장).

---

## N

- **Named entity recognition (NER)** (개체명 인식): 텍스트에서 유전자, 단백질, 유전변이, 질환, 화합물 같은 의생명 개체 구간을 식별하고 유형을 분류하는 서열 레이블링 과제입니다 (11장).
- **NC1–NC5 verification criteria** (NC1–NC5 검증 기준): 후보 가상세포 월드 모델이 충족해야 하는 5가지 반증 가능 필수 조건으로 명시적 유지 상태(NC1), 반복 호출 가능한 전이 연산자(NC2), 개입 조건부 전이(NC3), 동일 시작 상태 기반 대안 미래 평가(NC4), 보정된 불확실성 및 예측 보류 경계(NC5)로 구성됩니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (24장).
- **NCEM (Node-Centric Expression Modeling)**: 세포의 유전자 발현이 물리적 조직 niche의 세포 유형 조성과 리간드-수용체 신호에 어떻게 좌우되는지 모델링하는 명시적 공간 그래프 신경 프레임워크입니다 (20장).
- **Negative log-likelihood** (음의 로그 우도): 예측을 관측값에 맞추기 위해 최소화하는 손실 함수 −ln P(D | θ)입니다 (2장).
- **Negative-synergy ceiling** (음의 시너지 한계): 보조 모달리티가 상보적 공간 맥락 대신 잡음을 더해 멀티모달 융합 성능이 최선 단일 모달리티보다 떨어지는(음의 SIS) 경험적 한계 영역입니다 (20장).
- **Neural optimal transport** (신경 최적수송): 집단 평균을 넘어 대응 관계가 없는(unpaired) 대조군과 perturbation 단일세포 분포를 직접 사상하는 머신러닝 수송 사상입니다(CellOT 쌍대 구조 입력 볼록 신경망, CMonge 조건부 사상, State 집합 트랜스포머가 대표적입니다) (21장, 25장).
- **Niche**: 인접 세포, 세포외기질, 측분비 신호가 세포의 기능적 상태를 조절하는 국소 다세포 조직 미세환경(통상 약 20–60 μm 규모)입니다 (20장).
- **NicheCompass**: 온전한 조직 절편 전반에서 리간드-수용체 및 대사 소통 사전 네트워크를 활용해 해석 가능한 유전자 프로그램 활성을 학습하는 그래프 변분 공간 모델입니다 (20장).
- **Nicheformer**: `<ASSAY>`, `<MODALITY>`, `<ORGANISM>` 문맥 토큰을 사용해 1억 1,090만 개 세포(해리 세포 5,710만 개와 영상 기반 공간 세포 5,380만 개)로 공동 사전학습한 매개변수 4,930만 개 트랜스포머입니다 (20장).
- **Nonsense variant**: 조기 종결 코돈을 도입하여 흔히 nonsense-mediated decay (NMD)를 유발하는 코딩 SNV입니다 (5장).
- **Novae**: Delaunay 국소 부분그래프와 SwAV 최적수송 프로토타입을 결합해 수백만 개 공간 세포를 수 초 만에 군집화하는 경량(128 MB) 공간 그래프 파운데이션 모델입니다 (20장).
- **NTv3**: 약 9조 nt로 사전학습하고 24종 15,889개 기능 트랙으로 사후 학습한 1 Mb U-Net과 트랜스포머 하이브리드 모델(매개변수 800만–6억 5,000만 개)입니다 (15장).
- **Nucleotide Transformer (NT-v1 / NT-v2)**: 매개변수 5,000만 개에서 25억 개까지 확장된 다종 비중첩 6-mer 트랜스포머 모델군입니다(v1은 6 kb, v2는 RoPE, SwiGLU, 12 kb 적용) (14장).

---

## O

- **One-hot encoding** (원-핫 인코딩): 범주형 뉴클레오타이드(A, C, G, T)를 모든 염기 사이의 기하학적 거리가 같은 직교 이진 벡터로 표현해 `4 × L` 행렬(`A = [1, 0, 0, 0]`, `C = [0, 1, 0, 0]`, `G = [0, 0, 1, 0]`, `T = [0, 0, 0, 1]`)을 구성하는 방식입니다 (3장, 8장).
- **Optimal transport (Waddington-OT)** (최적수송): 불균형 주변 분포를 통해 세포 증식과 사멸을 반영하면서 발달 시점 간 대응 관계가 없는 세포 분포 사이의 최소 비용 확률 결합을 계산하는 수학적 틀입니다 (21장).
- **Orca**: 1 Mb에서 256 Mb 범위의 3차원 염색질 접촉 행렬을 예측하는 다중 스케일 지도 학습 CNN([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4))입니다(Hi-C 대비 r = 0.73–0.85) (9장, 14장).
- **Ortholog**: 마지막 공통 조상의 단일 유전자에서 유래해 서로 다른 종에 존재하는 직계상동유전자입니다 (6장, 20장).
- **Out-of-distribution (OOD) shift** (분포 외 이동): 학습 데이터와 새로운 테스트 집단, 조직 또는 실험 조건 사이의 분포 불일치입니다 (2장).
- **Overexpression** (과발현): 특정 표현형에 대한 충분성을 검증하기 위해 유전자 발현을 실험적으로 높이는 조작입니다 (1장).
- **Overfitting** (과적합): 학습에서 보지 못한 데이터에 대한 일반화 정확도를 희생하면서 학습 데이터셋의 잡음이나 특수한 패턴을 암기하는 현상입니다 (1장, 3장).

---

## P

- **PAGA (Partition-based Graph Abstraction)**: 이산 군집화와 연속 분화 경로를 연결하기 위해 군집 수준 연결성과 다양체 위상을 요약하는 그래프 기반 trajectory inference 방법입니다 (21장).
- **Palantir**: 세포 분화를 마르코프 연쇄로 모델링해 연속 pseudotime과 분기 운명 확률을 추론하는 확산 맵 기반 궤적 알고리즘입니다 (21장).
- **Pangenome graph** (pangenome 그래프): 선형 reference genome 편향을 줄이기 위해 여러 genetic ancestry의 phasing된 이배체 조립 서열을 결합한 변이 그래프 참조 구조입니다 (5장).
- **Pangolin**: 스플라이스 부위 확률과 정량적 스플라이스 사용률을 함께 예측하는 포유류 4개 조직 dilated CNN입니다(MFASS AUPRC 0.56 대 SpliceAI 0.47) (10장).
- **Paralog**: 한 genome 내부의 유전자 중복으로 생성되어 종에 따라 기능이나 발현이 분화할 수 있으며 엄격한 1:1 ortholog 대응을 흔히 깨뜨리는 상동 유전자입니다 (20장).
- **Parameters** (매개변수): 데이터의 패턴에 적합하기 위해 모델 학습 중 조정하는 수치 가중치와 편향항(bias)입니다 (1장).
- **Partially observable Markov decision process (POMDP)** (부분 관측 마르코프 결정 과정): 숨겨진 물리 상태 S가 행동 A에 따라 전이하고 부분적이고 잡음이 섞인 관측 O를 방출하는 수학적 정식화(`M = (S, A, O, P*, Ω, R, γ)`)로 월드 모델의 믿음 상태(belief state), 시뮬레이터, 계획기의 이론적 토대가 됩니다 (24장).
- **PaSCient**: 공여자당 가변적인 수의 세포를 집계해 임상 코호트를 분류하며 COVID-19 환자 층화에서 pseudobulk 기준 모델을 앞선 환자 수준 단일세포 파운데이션 아키텍처입니다 (20장).
- **Pasteur versus Warburg effect** (파스퇴르 효과와 바르부르크 효과): 산소 결핍으로 유발되는 저산소 혐기성 해당과정(파스퇴르 효과)과 빠르게 분열하는 종양에서 산소가 풍부한데도 젖산을 분비하며 일어나는 호기성 해당과정(바르부르크 효과) 사이의 대사적 차이입니다 (25장).
- **PCLS (Precision-cut liver slices)** (정밀 절단 간 조직 절편): 고유한 다세포 구조와 구역화를 보존한 상태에서 기능적 perturbation과 독성을 검증하는 *ex vivo* 인간 간 조직 절편 모델입니다 (22장).
- **Performer linear attention** (Performer 선형 어텐션): 서열 길이에 대해 O(N)으로 확장되는 소프트맥스 셀프 어텐션의 커널 근사 기법이며 scBERT(16,000개 초과 유전자)와 scFoundation 디코더(19,264개 유전자)가 전체 전사체를 다루게 합니다 (19장).
- **Perturb-GEP**: Perturb-seq 학습 데이터셋에서 대조군 발현 프로파일과 명시적 perturbation 조건 토큰을 짝지어 perturbation 후 유전자 발현을 예측하는 scGPT의 지도 파인튜닝 목적 함수입니다 (19장).
- **Perturb-Multimodal**: 온전한 포유류 간 조직에서 pooled CRISPR knockout 스크리닝과 멀티모달 공간 및 단일세포 측정을 결합한 *in vivo* 유전 perturbation 플랫폼입니다 (22장).
- **Perturb-seq**: 단일세포 RNA 시퀀싱(scRNA-seq)과 풀링된 CRISPR 억제 또는 활성화 스크리닝을 결합하여 각 세포 안에서 perturbation 가이드와 후속 전사산물을 함께 판독하는 분석법입니다 (18장).
- **Perturbation variance decomposition** (perturbation 분산 분해): 다중 세포주 CRISPRi 반응의 전체 분산을 세포주별 공통 스트레스 템플릿(27.8%), 보존된 표적 효과(29.4%), 세포주-perturbation 상호작용(23.5%, 제로샷 모델 복원율 0%), 표본추출 잡음(19.3%)으로 분해하는 분산분석 틀입니다([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint) (24장).
- **Perturbed centroid** (perturbation군 중심점, perturbation을 받은 세포들의 평균 발현 벡터): 스크리닝 내 모든 개입에 걸친 평균 perturbation 후 전사체로 Systema가 공통 세포 스트레스로부터 유전자 특이적 효과를 분리하기 위해 평가 기준점으로 사용합니다 (22장, 25장).
- **PerturBench**: 적대적 또는 희소성 벌점을 제거할 때 covariate transfer(서로 다른 공변량 조건에 대한 예측 일반화) 성능이 오히려 전체 모델보다 높아지는 구성 요소 제거에 따른 성능 역전(ablation reversal)을 드러낸 6개 데이터셋 perturbation 벤치마크입니다 (22장, 25장).
- **PerturbNet**: 화학적 또는 유전적 개입 인코딩을 scVI 잠재 분포로 변환하는 모듈형 조건부 normalizing flow 모델이며 LINCS 분할의 입체이성질체 데이터 누출을 밝혀냈습니다 (21장, 23장).
- **PERTURBQA / SUMMER**: 이진 differential expression 탐지에서 GEARS와 scGPT가 무작위 수준에 머무름을 보이고 검색 증강 추론 모델 SUMMER와 대비한 perturbation 벤치마크입니다 (22장).
- **PFPTok**: Prefix-Free Parsing 롤링 해시로 450 kb 입력을 평균 46.3개 토큰으로, 4.5 Mb 세균 전장 genome을 약 1,149개 토큰으로 압축해 고속 트랜스포머 파인튜닝을 가능하게 하는 DNA 토크나이저입니다 (13장).
- **Phase oscillation** (위상 진동): SegmentNT에서 6-mer 토큰화와 두 단계의 스트라이드-2 U-Net 다운샘플링이 결합해 *APOE* 인트론 확률이 24 nt 주기로 7.9%–31.0% 범위에서 진동하는 현상입니다 (15장).
- **PhastCons**: 각 염기가 보존된 요소에 속할 사후확률(0–1)을 부여하는 2상태 계통발생 은닉 마르코프 모델(phylogenetic HMM)입니다 (6장).
- **Phred-scaled C-score** (Phred 척도 C-점수): 로그 순위 재척도화 점수(`−10 log₁₀(rank / N)`)로 유전체 전역에서 `10`은 상위 10%, `20`은 상위 1%, `30`은 상위 0.1%를 뜻합니다 (7장).
- **PhyloP**: 개별 뉴클레오타이드가 중립 기댓값보다 느리게(양수) 또는 빠르게(음수) 진화하는지 검정하는 부호 포함 −log₁₀ p-value 점수입니다 (6장).
- **pLI (Probability of Loss-of-Function Intolerance)**: 한 유전자가 haploinsufficiency LoF 불내성 클래스에 속할 사후확률(0–1)이며 `> 0.9`이면 불내성으로 봅니다 (6장).
- **PolyPhen-2**: HumDiv 및 HumVar 모델에서 서열 특성 8개와 구조 특성 3개를 결합하는 나이브 베이즈 missense 예측기입니다 (6장).
- **Population bias** (집단 편향): 학습 데이터베이스에 목표 genetic ancestry가 충분히 반영되지 않을 때 발생하는 체계적 오차입니다 (1장).
- **Post-hoc calibration** (사후 보정): 백본을 재학습하지 않고 학습에서 제외한 검증 데이터에서 학습 완료 모델의 예측 신뢰도 출력이나 예측 보류(abstention) 임계값을 재보정해 분포 외 환각을 억제하는 절차입니다 (22장).
- **Posterior P(H | D)** (사후확률): 데이터를 반영한 뒤 갱신된 가설의 확률 분포입니다 (2장).
- **PRESCIENT**: 클론 증식 속도로 가중된 Waddington 퍼텐셜 에너지 지형을 학습하는 생성형 신경 확률미분방정식 모델입니다 (21장).
- **Pretraining contamination** (사전학습 데이터 오염): PBMC 3k 세포의 80.4%처럼 벤치마크 테스트 세포가 파운데이션 모델의 사전학습 코퍼스에 이미 포함되어 제로샷 평가 지표를 인위적으로 부풀리는 현상입니다 (22장).
- **Prior P(H)** (사전확률): 새로운 관측을 반영하기 전에 가설에 부여하는 확률입니다 (2장).
- **Promoter** (프로모터): RNA 중합효소 조립을 유도하는 전사 시작 부위 바로 상류의 조절 영역입니다 (5장).
- **ProteinTalks**: 시계열 DIA-MS 단백질체 분석(proteomics) 데이터(0–48 h)와 실제 물리 시간 RK4 Neural ODE solver(`(L2, L2, L1)`)를 결합해 전사체 파운데이션 모델보다 약 1,000배 작은 규모로도 학습에 포함되지 않은 약물에 대해 높은 정확도(AUPRC 0.94)를 달성한 perturbation 단백질체 분석 기반 가상세포입니다 (21장, 24장).
- **Pseudobulk differential expression**: 세포 수준 의사반복(pseudoreplication)을 피하기 위해 동일 세포 유형 내에서 생물학적 공여자나 반복 시료별로 단일세포 카운트를 합산한 뒤 벌크 카운트 모델(DESeq2, edgeR, limma)을 적용하는 조건별 통계 검정입니다 (18장).
- **Pseudotime**: 물리적 경과 시간이 아니라 추론된 전사 진행 경로상의 상대적 생물학적 상태를 반영하는 데이터 기반 세포 순서 지표입니다 (21장).
- **PubMedBERT**: PubMed에서 구축한 WordPiece 어휘로 1,400만 개 PubMed 초록을 처음부터 사전학습한 의생명 인코더입니다(BLURB 81.16) (11장).
- **PubMind**: 4,168만 개 PubMed 초록과 543만 개 PMC 전문에서 약 130만 개의 고유 유전변이를 추출한 문헌 규모 LLM 변이 마이닝 자원입니다([Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4)) (11장).

---

## Q

- **QLoRA and 8-bit quantization** (QLoRA와 8비트 양자화): 임베딩 상관계수 r > 0.99를 유지하면서도 매개변수 3억 1,600만 개 Geneformer v2 모델의 GPU 메모리를 47%, 실행 시간을 67% 줄여 주는 저정밀 적응 및 추론 기법입니다 (19장).
- **Query–Key–Value (QKV)** (쿼리-키-값): 셀프 어텐션에서 쌍별 적합도(`QKᵀ / √d_k`)와 가중 특성 집계를 계산하는 학습된 선형 투영입니다 (10장).

---

## R

- **RAGenome**: WGA의 73% 갭 토큰을 제거하면서도 RoPE 정렬 좌표를 유지해 종내 슬라이딩 어텐션과 종간 교차 어텐션을 결합한 매개변수 1억 6,800만 개, 13,312 nt 검색 증강 진화 DNA 언어 모델입니다 (14장).
- **Random forest**: 무작위 특성 부분집합 위에서 부트스트랩 표본추출된 의사결정 나무를 학습하고 평균 투표로 과적합을 줄이는 앙상블 모델입니다(REVEL에서는 나무 1,000그루 사용) (7장).
- **Rank-PMI**: 순위 정렬된 단일세포 시퀀스 내 유전자 marginal co-occurrence(주변분포 수준의 동시 출현)의 점별 상호정보량(PMI)으로 실제 조절 공변동과의 상관은 약하지만(ρ = 0.11) 순위 트랜스포머 어텐션의 상당 부분을 설명합니다 (19장).
- **Rank-value encoding** (순위값 인코딩): 세포에서 검출된 유전자를 각 유전자의 사전학습 데이터셋에서 발현값이 0이 아닌 세포만을 대상으로 계산한 중앙값으로 나눈 순위로 정렬하여 항상 발현하는 housekeeping gene의 비중을 낮추고 특이적 전사인자를 부각하는 방식입니다 (19장).
- **RDKit-2D descriptors** (RDKit-2D 분자 descriptor): 3차원 conformer 생성 없이 2차원 화학 그래프에서 결정론적으로 계산하는 약 194–200개의 물리화학적, 위상학적 분자 특성 벡터이며 chemCPA, biolord, CMonge 등에서 널리 사용합니다 (23장).
- **Read-depth-aware (RDA) pretraining** (read depth 인식 사전학습): 제로샷 read depth 복원을 위해 마스크된 연속값 복원을 원천(S) 및 목표(T) 총 카운트 토큰에 조건화하는 단일 모달리티 scFoundation 사전학습 목적 함수입니다 (19장).
- **Receptive field** (수용장): 목표 위치나 공간 구간에서의 모델 예측에 영향을 미칠 수 있는 입력 서열 좌표 또는 뉴클레오타이드의 범위입니다 (4장, 9장).
- **Recurrent neural network (RNN)** (순환 신경망): 순서가 있는 단계를 따라 진화하는 은닉 상태를 전달하는 순차 신경망입니다 (4장).
- **RegFormer**: 발현 유전자를 임의 순위 대신 CisTarget 유전자 조절 DAG 순서로 배열하는 선택적 상태 공간(Mamba) 단일세포 파운데이션 모델입니다 (19장).
- **Regional missense constraint (MCR / MPC)** (구간별 missense 변이 제약): 국소적 mutation 기댓값 대비 missense 변이 depletion을 보이는 특정 코딩 도메인을 식별하는 유전자 내부 척도입니다 (6장).
- **Regularization (L1 / L2)** (규제): 신경망 가중치에 대한 라플라스(L1) 또는 가우시안(L2) 사전분포에 대응하는 복잡도 벌점입니다 (2장).
- **RegVelo**: 전사인자 perturbation 실험 결과로 검증된 멀티모달 GRN 유도 RNA velocity 동역학 모델입니다 (21장, 22장).
- **Relationship extraction** (관계 추출): 인식된 의생명 개체들을 유전자-질환 인과성이나 약물 억제 같은 유형화된 상호작용으로 연결하는 분류 과제입니다 (11장).
- **Relative positional encoding** (상대 위치 인코딩): 절대 좌표 인덱스와 무관하게 상대적 유전체 간격을 보존하는 거리 인식 인코딩입니다(Enformer의 Transformer-XL 지수, 중앙 마스크, 감마 기저 함수) (10장).
- **ReLU (Rectified Linear Unit)**: 현대 신경망의 표준 은닉층 활성화 함수인 max(0, z)입니다 (3장).
- **Representation uncertainty** (표현 불확실성): scVI 같은 생성 모델의 잠재 세포 임베딩 사후 분산으로 학습에 포함되지 않은 downstream 개입에 대한 보정된 예측 불확실성과는 구별됩니다 (21장).
- **Residual connection** (잔차 연결): 깊은 신경망에서 기울기 흐름을 보존하기 위해 블록의 입력을 출력에 직접 더하는 skip connection(`y = F(x) + x`)입니다 (9장).
- **Retrieval-augmented virtual cell** (검색 증강 가상세포): 학습된 perturbation 디코더와 관측된 참조 화합물 비모수 메모리를 결합해 모델 가중치를 재학습하지 않고도 최근접 이웃으로 예측을 보정하거나 투표하는 하이브리드 아키텍처입니다 (23장).
- **Reverse complement** (역상보 서열): 5′에서 3′ 방향으로 읽은 상보 DNA 가닥이며 학습 데이터 증강과 가닥 평균 테스트 예측에 활용합니다 (8장).
- **Reverse-complement equivariance** (역상보 등변성): 입력 DNA를 역상보 변환할 때 모델 표현과 예측이 결정론적이고 대칭적으로 사상되도록 보장하는 수학적 성질입니다 (16장).
- **RNA velocity**: 스플라이싱된 mRNA와 인트론을 포함한 스플라이싱되지 않은 전구 mRNA(unspliced pre-mRNA)의 비율로부터 단기 전사 방향을 추론하는 동역학 방법이며 다중 체제 동역학이나 시간에 따라 변하는 스플라이싱 및 분해 속도에 민감합니다 (18장, 21장).
- **Robustness–capacity trade-off** (강건성-정보 용량 트레이드오프): 측정 잡음 스케일링 법칙 아래 순위값 트랜스포머는 얕은 깊이 잡음에 PCA보다 강하지만 scVI 같은 count-aware VAE가 더 높은 점근 생물학적 정보 용량을 유지하는 경험적 긴장 관계입니다 (19장).
- **RoPE (Rotary Position Embedding)** (회전 위치 임베딩): 토큰 간격에 따라 위상 공간에서 쿼리 및 키 벡터를 회전시키는 상대 위치 인코딩입니다 (11장).

---

## S

- **SATURN**: 종 특이적 유전자를 공유 ESM-2 단백질 임베딩 기반 macrogene으로 사상해 먼 척추동물 종 사이에서 주석을 전이하는 종 간 단일세포 통합 모델입니다 (20장).
- **scATAC-seq**: 개별 핵에서 열린 프로모터와 원거리 인핸서를 이배체 세포에서 주로 0, 1, 2 등의 작은 정숫값으로 관측되는 near-digital 삽입 카운트로 지도화하는 단일세포 transposase 접근 가능 염색질 시퀀싱입니다 (18장).
- **scBERT**: 200차원 `gene2vec` 임베딩과 7구간 발현 토큰을 O(N) Performer 선형 어텐션과 결합해 16,000개 초과 전체 유전자를 다루는 단일세포 인코더(매개변수 약 700만 개, 인간 세포 113만 개)입니다 (19장).
- **scDEED**: 이웃 거리 상관관계를 검정하여 2차원 UMAP이나 t-SNE 임베딩에서 원래 이웃 관계가 제대로 보존되지 않은 세포를 식별하는 순열 기반 통계 진단 도구입니다 (18장).
- **scDFM**: 동적 최대 평균 불일치(MMD) 규제와 PAD-Transformer를 결합해 조합 perturbation 분포를 예측하는 분포 플로우 매칭 모델입니다 (21장).
- **scDifformer**: 사전학습된 24층 단일세포 트랜스포머에 이산 확산 사후 학습을 결합해 소폭의 정확도 이득(+0.0045)과 조직별 비균일성을 보여 준 모델입니다 (21장).
- **scDiffusion**: SCimilarity의 128차원 임베딩 공간에서 다중 분류기 유도를 통해 표적 세포 상태와 발달 중간 상태를 합성하는 조건부 잠재 확산 모델입니다 (21장).
- **scEval**: 사전학습 규모와 downstream 성능 사이에 유의한 상관관계가 없고(P > 0.05) 경로 복원에서 scWGCNA 대비 큰 격차가 있음을 보고한 8개 과제 단일세포 파운데이션 모델 벤치마크입니다 (22장).
- **scFoundation**: 연속 스칼라 값 투영, T/S 깊이 토큰, 비대칭 xTrimoGene 인코더-디코더를 결합한 매개변수 1억 개 단일 모달리티 scRNA-seq 파운데이션 모델(5,000만 세포, 19,264개 유전자)입니다 (19장).
- **scGAN / cscGAN**: 명시적 모수 카운트 우도 없이 단일세포 발현 프로파일(cscGAN은 세포 유형 조건부 프로파일)을 합성하는 암묵적 적대적 생성 모델입니다 (21장).
- **scGen**: 잠재 공간에서 선형 perturbation 차이 벡터(δ)를 적용해 세포 유형 간 약물과 사이토카인 반응을 전이하는 변분 오토인코더입니다 (21장, 25장).
- **scGPT**: 구간화된 0이 아닌 카운트(상한 1,200), `<cls>`, 생성형 GEP/GEPC 마스크드 발현 프롬프트를 사용해 비질환 인간 세포 3,300만 개로 사전학습한 12층 FlashAttention 트랜스포머입니다 (19장).
- **scGPT-spatial**: 여러 spatial transcriptomics 플랫폼을 아우르는 Mixture-of-Experts 디코더를 갖추고 SpatialHuman30M으로 사전학습한 scGPT의 공간 확장 모델입니다 (20장).
- **Schrödinger bridge** (슈뢰딩거 브리지): 관측된 출발 및 목표 단일세포 분포를 연결하는 가장 개연성 높은 연속 확산 궤적을 찾는 엔트로피 규제 확률적 최적수송 정식화입니다 (21장).
- **SciBERT**: 일반 BERT와 42%만 겹치는 도메인 어휘로 Semantic Scholar 논문 114만 편(82%가 의생명 분야)을 처음부터 사전학습한 과학 인코더입니다 (11장).
- **SCimilarity**: 삼중항 손실(triplet loss)로 학습해 아틀라스 전체에서 세포 상태를 빠르게 검색하고(ρ = 0.77) 분포 외 질의 세포를 명시적으로 경고하는 metric learning MLP 오토인코더입니다 (19장).
- **scLong**: 상위 발현 유전자, 저발현 유전자 풀, Gene Ontology 그래프 합성곱 사전지식을 결합한 매개변수 10억 개(4,800만 세포) 계층 Performer 단일세포 파운데이션 모델입니다 (19장).
- **SCMBench**: 가중치가 고정된 파운데이션 모델에 경량 `scVI` 어댑터를 결합하면 생쥐 멀티오믹스 통합 정확도가 65% 초과 향상됨을 입증한 종 간 및 멀티모달 단일세포 벤치마크입니다 (20장, 22장).
- **scPRINT / scPRINT-2**: 제한된 연산(scPRINT는 단일 A40 GPU)으로도 강한 gene regulatory network 복원 성능을 달성하고 scPRINT-2에서 16종 3억 5,000만 세포로 확장한 ESM-2 기반 단일세포 파운데이션 모델입니다 (20장).
- **scTab**: 공여자가 중복되지 않게 분할된(donor-disjoint) 인간 세포 2,220만 개(세부 세포 유형 164개)로 지도 학습한 특성 어텐션 기반 표 형식 데이터 신경망으로 온톨로지 보정 매크로-F1 0.830을 달성해 XGBoost(0.813)와 파인튜닝된 scGPT(0.749)를 앞섰습니다 (19장, 22장).
- **scTour**: scRNA-seq 스냅샷에서 연속 발달 pseudotime과 전사체 벡터장을 직접 추론하는 잠재 신경 상미분방정식 모델입니다 (21장).
- **scTranslator**: 241만 개 CITE-seq 쌍으로 학습해 단일세포 mRNA 프로파일을 표면 단백질 존재량으로 변환하는 매개변수 1억 1,700만 개 FAVOR+ 모달리티 간 변환(cross-modal translation) 트랜스포머입니다 (20장).
- **scVelo**: 정상 상태 가정 없이 기댓값-최대화 알고리즘으로 유전자별 전사, 스플라이싱, 분해 반응속도를 푸는 동역학 RNA velocity 프레임워크입니다 (21장).
- **scVI / scANVI / scArches**: 비지도 배치 통합(scVI), 준지도 주석(scANVI), 아키텍처 수술 기반 참조 매핑(scArches)을 수행하는 count-aware 음이항 변분 오토인코더 계열이며 멀티모달 totalVI, PeakVI, 공간 DestVI로 보완됩니다 (18장, 21장).
- **scVI adapter** (scVI 어댑터): 전체 재학습 없이 배치와 종 간 이동을 교정하기 위해 가중치가 고정된 파운데이션 모델 임베딩 위에 결합하는 경량 count-aware 변분 오토인코더 모듈(예: UCE-scVI)입니다 (20장, 22장).
- **scVIDR**: 잠재 공간 최소제곱 회귀와 로그 선형 용량 보간으로 세포 유형별 perturbation 벡터를 학습해 생쥐 간 TCDD snRNA-seq 같은 다용량 화합물 스크린을 예측하는 변분 오토인코더 모델입니다([Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)) (23장).
- **SegmentNT**: 최대 50 kb 범위에서 1 bp 해상도로 14개 기능 요소 클래스를 예측하기 위해 Nucleotide Transformer 인코더에 1차원 U-Net 디코더를 결합한 모델입니다 (15장).
- **Sei**: 21,907개 염색질 프로파일(전사인자 9,471개, 히스톤 10,064개, 접근성 2,372개)을 예측해 40개 서열 클래스로 사상하는 비트랜스포머 이중 경로 잔차 dilated CNN과 256 × 16 B-스플라인 모델입니다 (10장).
- **Selective state-space model (SSM)** (선택적 상태 공간 모델): 어텐션의 이차 계산 비용을 피하는 입력 게이트 기반 선형 시간 서열 아키텍처(Mamba, Caduceus 등)입니다 (4장).
- **Self-attention** (셀프 어텐션): 모든 서열 위치 쌍에 대해 정규화된 관련성 가중치(softmax(QKᵀ / √d))를 동시에 계산하는 메커니즘입니다 (4장).
- **Sequence-to-function model** (서열-기능 예측 모델): 가공되지 않은 DNA 서열에서 생화학적 염색질 상태, 전사인자 결합 또는 리포터 활성을 직접 예측하는 신경망입니다 (8장).
- **SIFT (Sorting Intolerant From Tolerant)**: 아미노산 치환을 0에서 1 사이 점수로 평가하는 ortholog 기반 missense 예측기입니다(`< 0.05`이면 유해로 판정) (6장).
- **Signal dilution** (신호 희석): 교란에 반응하는 유전자가 적으면 수천 개 유전자에 걸쳐 오차를 평균할 때 그 반응이 잘 드러나지 않는 현상입니다. Replogle K562에서는 교란 하나당 평균 3.25개 유전자에서 발현 차이가 나타났습니다. Technical duplicate 항목도 참고하세요. (22장)
- **Signal, Bounds, and Baselines (SBB)**: 보정 가중 지표와 함께 다출력 선형 회귀, 전역 epistasis, target scaling 같은 데이터로부터 학습한 강한 기준 모델을 포함하는 perturbation 평가 프로토콜입니다 (22장).
- **Sketched-Isotropic-Gaussian Regularizer (SIGReg)**: SIGReg는 은닉 표현(hidden representation)이 하나의 상수로 붕괴하는 것을 억제합니다. 벡터 묶음(batch)을 무작위로 고른 방향에 투영(projection)하고 그 방향에서 표준 정규분포(standard normal distribution)에서 벗어난 정도에 벌점을 줍니다. 유한한 개수의 투영만으로는 결합 가우시안 분포(joint Gaussian distribution)를 보장할 수 없습니다([Maes et al. 2026](https://doi.org/10.48550/arxiv.2603.19312), preprint). (24장)
- **SMILES (Simplified Molecular-Input Line-Entry System)**: 분자의 원자, 결합, 고리, 방향족성, 입체화학을 선형 ASCII 문자열로 표기하는 표기법입니다. Canonical SMILES, Kekulé형, 원자 번호 재배열형처럼 서로 다른 문자열이 완전히 같은 화합물을 나타낼 수 있습니다 (23장).
- **SMILES serialization fragility** (SMILES 직렬화 취약성): 토큰 기반 가상세포 모델에 화학적으로 동일한 분자를 Kekulé형이나 무작위 유효 SMILES로 입력했을 때 예측 반응 상관이 급락하고(`r = 0.291–0.331`) 최대 73.3%의 유전자 발현 변화 방향이 뒤집히는 결함 양상입니다([Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint) (23장).
- **Sparse autoencoder (SAE)** (희소 오토인코더): DNA 모델(Evo 2)의 ORF, 인트론, 엑손 경계, 프레임시프트나 단일세포 트랜스포머의 경로 프로그램처럼 밀집된 은닉 상태를 단일 개념 대응 feature(monosemantic feature)로 분해하는 딕셔너리 학습(dictionary learning) 해석 도구입니다 (16장, 22장).
- **Sparse autoencoder (SAE) feature** (희소 오토인코더 feature): Geneformer v2와 scGPT 같은 단일세포 파운데이션 모델에서 추출한 딕셔너리 학습 잠재 단위(활성화가 관측되는 alive feature 포함)로 생물학적 온톨로지 정합률은 31–52%에 이르지만 CRISPR perturbation에서 표적 특이적 반응을 보인 TRRUST 전사인자는 6.2%(3/48)에 그쳤습니다 (22장).
- **SpeciesLM**: 서열 상동성이 사라진 구간에서도 조절 motif를 복원하는 종 조건화 진균 DNA 마스크드 언어 모델(1,500개 genome / 806종)입니다 (14장).
- **Splice site** (스플라이스 부위): pre-mRNA 스플라이싱을 유도하는 엑손-인트론 경계 서열(`GT` 공여 부위, `AG` 수용 부위, 분기점)입니다 (5장).
- **SpliceAI / SpliceAI2**: SpliceAI-10k는 ±5,000 nt 범위에서 수용 부위, 공여 부위, 비해당을 예측하는 32층(16개 잔차 블록) dilated CNN이며 SpliceAI2는 접합 행렬과 Viterbi 전사산물(transcript)을 예측하는 196 kb MetaFormer입니다 (10장).
- **SpliceTransformer (SpTransformer)**: 9,000 nt 입력을 받아 15개 GTEx 조직에서 조직 특이적 스플라이스 클래스와 사용률을 예측하는 CNN 및 8층 Sinkhorn 트랜스포머입니다 (10장).
- **Squidiff**: 연속 분화 궤적과 조합적 환경 및 화학 perturbation 전반에서 단일세포 발현 프로파일을 합성하는 조건부 확산 모델입니다 (21장).
- **Stack**: 기울기 갱신 없이 학습에 포함되지 않은 perturbation 맥락에 적응하기 위해 다중 세포 프롬프트(100개 모듈에 걸친 256–512개 세포)에 어텐션을 적용하는 인컨텍스트 단일세포 파운데이션 모델입니다 (21장).
- **State (SE / ST)**: Tahoe-100M, Parse-PBMC, Replogle-Nadig의 대응 세포 집단 위에서 상태 임베딩(SE) 인코더와 상태 전이(ST) 어텐션 solver를 결합한 Arc Institute의 2모듈 집합 수준 트랜스포머이며 Devo의 18단계 배아 전개에서는 1단계 정확도의 약 1/3을 잃습니다 (21장, 24장, 25장).
- **State-space model (SSM)** (상태 공간 모델): 고정 크기의 은닉 상태 h(t)를 위치를 따라 O(L) 시간에 전개하는 순환 서열 모델입니다 (16장).
- **StateXDiff**: Uni-Mol, L1000, HeteroSAGE 약물 표현과 품질 기반 게이팅을 적용한 pseudo-protein 표현을 결합한 8,500만 매개변수 AdaLN-Zero 확산 트랜스포머 단일세포 perturbation 예측 모델입니다([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint) (23장).
- **Static-to-predictive gap** (정적 표현과 예측 간 간극): 정적 관측 세포 상태 분포 P(X)를 재구성하는 일과 시간 전이 또는 반사실 개입 P(X' | X, do(a))을 정확히 예측하는 일 사이의 근본적 차이입니다 (21장).
- **STORIES**: 유전자 발현 Wasserstein 거리와 회전 불변 공간 Gromov–Wasserstein 기하학을 결합해 연속 Waddington 퍼텐셜을 학습하는 시공간 최적수송 모델입니다 (21장).
- **Structural variant (SV)**: 불균형 CNV(결실, 중복), 삽입, 반복 서열 확장, inversion, translocation을 포함하는 50 bp 초과의 유전체 변형입니다 (5장).
- **Subcellular spatial transcriptomics**: 시퀀싱 기반 어레이(sST: Stereo-seq, Visium HD)나 순환 형광 영상(iST: Xenium, CosMx)을 통해 서브마이크론에서 수 마이크로미터 해상도로 온전한 조직을 분석하는 spatial transcriptomics 기법입니다 (18장).
- **SUCCEED**: 6,389개 ENCODE 기능 트랙으로 사전학습한 뒤 131 kb에서 2 Mb까지 서로 다른 입력 길이 규모 간 전이와 3차원 Hi-C 염색질 접촉 예측으로 전이하는 다중 해상도 U-Net과 트랜스포머 모델입니다 (15장).
- **Synergistic Information Score (SIS)**: 멀티모달 융합이 최선 단일 모달리티 대비 진정한 예측 이득을 주는지 정량화하는 정보이론 벤치마크 점수이며 20–60 μm 공간 niche 척도에서는 양수, 폐 세포 조성 회귀에서는 음수를 보입니다 (20장).
- **Synonymous variant**: 코돈은 바꾸지만 암호화되는 아미노산은 변경하지 않는 코딩 SNV입니다 (5장).
- **Systema**: 공통 스트레스 및 세포주기 이동으로부터 유전자 특이적 전사 효과를 분리하기 위해 perturbed centroid(perturbation군 중심점) 기준으로 평가를 중심화하는 perturbation 벤치마크 프레임워크입니다 (22장, 25장).
- **Systematic perturbation variation** (체계적 perturbation 변동): Replogle RPE1의 G1 세포주기 정지(대조군 25% 대비 46%)처럼 여러 perturbation에 걸쳐 공통으로 나타나는 비특이적 전사 변화이며 Systema로 중심화하지 않으면 단순 대조군 기준 지표를 과대추정하게 만듭니다 (22장, 25장).

---

## T

- **Tahoe-100M**: 47개 암 세포주, 379종 약물, 52,886개 세포주-약물-용량 조건에 걸쳐 최소한의 필터링을 적용한 1억 60만 개(전체 필터링 기준을 적용한 9,560만 개) 단일세포를 프로파일링한 초대규모 화학 perturbation 아틀라스입니다 (21장, 23장, 25장).
- **Tahoe-x1**: 2억 6,600만 개 프로파일 위에서 Morgan fingerprint 기반 `<drug>` 토큰과 연산 융합(fused) Triton 커널로 약 0.43의 모델 FLOPs 활용률(MFU)을 달성한 매개변수 30억 개 perturbation 단일세포 파운데이션 모델입니다 (19장, 23장, 25장).
- **Tanimoto similarity** (Tanimoto 유사도): Morgan이나 MACCS 같은 이진 분자 fingerprint 사이에서 Jaccard 겹침 계수 `|A ∩ B| / |A ∪ B|`를 계산해 두 화합물의 구조 유사도를 0에서 1 사이로 정량화하는 지표입니다 (23장).
- **Task complexity asymmetry** (과제 복잡도 비대칭성): Hepa-RAFT에서 입증된 검색 원리로 단일 전사체 예측 대상을 다루는 발현 보정은 일치된 단일 유사도 채널(`P_Δ`)에서 정점에 이르는 반면 여러 독성 기전이 합쳐진 임상 표현형(DILI 위험)은 상호 보완적인 다채널 근거(`M + P_raw + A + T`)를 결합할수록 단조 향상되는 현상입니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop) (23장).
- **Technical duplicate** (세포를 반씩 나눈 비교): 교란 반응 예측에서 한 실험 안의 같은 처리를 받은 세포를 반으로 나눠 한쪽의 반응으로 다른 쪽의 반응을 예측하는 비교 기준입니다. Miller 연구진은 두 집단의 공통 반응을 평가 지표가 감지하는지 확인하려고 이 방법을 positive control로 썼습니다([Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)). (22장)
- **TERRA**: 원시 유전자 카운트 대신 잠재 공간에서 마스크된 공간 niche 표현을 예측하도록 HST-Corpus-112M으로 사전학습한 공간 Joint-Embedding Predictive Architecture (JEPA) 모델입니다 (20장).
- **TF-MoDISco**: 염기별 중요도 서열 조각(seqlet)을 모아 비중복 consensus motif로 군집화하는 전역 기여도 군집화 알고리즘입니다 (8장).
- **TissueFormer**: 세포 집합(N = 1에서 64)을 집계해 뇌 영역과 조직 상태를 분류하며 대규모 표본에서는 문맥 집계가 사전학습에 필적할 수 있음을 보인 다세포 트랜스포머입니다 (20장).
- **Tn5 / DNase-I bias factorization** (Tn5 / DNase-I 편향 분해): ChromBPNet에서 진정한 transcription factor footprint를 분리하기 위해 효소 고유의 서열 절단 편향을 명시적으로 모델링하고 제거하는 기법입니다 (9장).
- **Topologically associating domain (TAD)** (위상 연관 도메인): 일반적으로 수렴 방향 CTCF 결합 부위로 경계가 지어지는 메가염기 규모(0.5–2 Mb)의 3차원 염색질 상호작용 도메인입니다 (16장).
- **Training data** (학습 데이터): 모델 매개변수를 적합하는 데 사용하는 레이블이 있거나 없는 생물학 데이터 사례입니다 (1장).
- **TraitGym**: 인간 non-coding 변이를 대상으로 하는 113개 멘델 유전 형질과 83개 복합 형질에 대해 제로샷 변이 효과 예측 성능을 보존 점수 기준 모델과 비교 평가하는 벤치마크입니다 (14장).
- **Trajectory identifiability (timing shift, redirection, off-trajectory state)** (발달 궤적 식별 가능성): 파괴적 단일세포 자료에서 발달 perturbation이 야생형 발달 시계의 시기 변화(지연 또는 가속)인지, 다른 야생형 세포 계통으로의 전환인지, 야생형 분화 다양체 밖의 지속적 비정상 상태인지를 가려내는 문제로 Copy Effect 기준선, 클론 바코딩, 기능적 측정, 시기 보정 대조군이 필요합니다 (24장).
- **TranscriptFormer**: ESM-2 유전자 토큰에 결합된 유전자 및 zero-truncated Poisson(ZT-Poisson; 0값을 제외한 포아송 분포) 카운트 헤드를 조합한 생성형 자기회귀 교차 종 파운데이션 모델(활성 매개변수 3억 200만 개, 12종 및 15억 3,000만 년에 걸친 최대 1억 1,200만 세포)입니다 (20장).
- **Transition closure**: 같은 세포 상태에서 출발해 두 유전자를 하나씩 차례로 바꾼 경우와 한꺼번에 바꾼 경우를 각각 예측합니다. 두 예측값 사이의 거리로 두 경로의 결과가 얼마나 다른지 잽니다. 각 예측은 측정된 이중 교란(double perturbation)과 따로 비교하여 평가합니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint). (24장, 25장)
- **Type 1 circularity** (1형 순환성): 동일한 유전변이가 학습 데이터(직접 또는 구성 도구를 통해)와 테스트 evaluation set 양쪽에 모두 나타나는 벤치마크 누출입니다 (7장).

---

## U

- **U-Net hybrid** (U-Net 하이브리드): 넓은 전역 문맥과 정밀한 공간 해상도를 결합하기 위해 skip connection을 갖춘 인코더-디코더 아키텍처입니다 (4장).
- **UMI (Unique Molecular Identifier)** (고유 분자 식별자): 증폭 전에 바코드 프라이머를 통해 개별 cDNA 분자에 도입하여 PCR 중복 read를 단일 분자 카운트로 통합하게 해 주는 무작위 올리고뉴클레오타이드 태그(tag)입니다 (18장).
- **UniCure**: UCE LoRA 적응과 화합물 임베딩을 결합해 5% 환자 데이터만으로 높은 퓨샷 환자 종양 예측(r ≈ 0.84–0.98)과 폐암 및 유방암 생존 층화를 달성한 멀티모달 약물 반응 모델입니다 (22장).
- **UniPert-G2CP**: 53,963개 화합물-단백질 상호작용으로 ECFP와 ESM2 및 Smith-Waterman GNN을 대조 정렬하고 CRISPR perturbation 사전학습(G2CP)을 저표본 화합물 반응 예측으로 전이하는 통합 표현 모델입니다([Li et al. 2026f](https://doi.org/10.1016/j.cell.2026.06.005)) (23장).
- **Universal Cell Embedding (UCE)**: 발현량 가중 유전자를 염색체별로 묶고 가중치가 고정된 ESM-2 단백질 임베딩으로 투영해 8종 3,600만 세포로 사전학습한 33층(매개변수 6억 5,000만 개 초과) 종 간 트랜스포머입니다 (20장).

---

## V

- **Vanishing gradient** (기울기 소실): 깊은 층을 거치며 포화 활성화 함수를 통과할 때 역전파 기울기가 지수적으로 감쇠하는 현상입니다 (3장).
- **Variant of uncertain significance (VUS)** (임상적 의의가 불확실한 변이): 병원성(pathogenic)이나 비병원성(benign)으로 판정하기에 근거가 충분하지 않은 유전변이에 부여하는 ACMG/AMP 분류입니다 (5장).
- **VCBench**: 고전적 기준 모델 대비 파운데이션 모델 5종을 5개 역량 차원에서 평가해 Level 3(3개 이상 차원에서 기준 모델 초과)에 도달한 모델이 0개임을 밝힌 가상세포 평가 체계입니다 (22장).
- **VCWorld**: 개방형 의생명 지식 그래프, 결과 층화 유사 사례 검색, 단계별 대규모 언어 모델 추론을 결합해 GeneTAK 약물-유전자 쌍을 분류하는 화이트박스 생물학 perturbation 추론 시스템입니다([Wei et al. 2025b](https://doi.org/10.48550/arxiv.2512.00306), preprint) (24장).
- **veloVI**: 유전자별 반응속도 상수와 세포별 속도 벡터에 대한 사후 불확실성 추정치를 제공하는 변분 추론 기반 RNA velocity 모델입니다 (21장).
- **Virtual Cell World Model (VCWM)** (가상세포 월드 모델): 6-튜플 `(O, S, C_bio/C_obs, A, G_t, T_Δt)`와 `NC1–NC5` 검증 기준으로 정식화되며 가상세포를 상태 표현, 호출 가능한 전이 연산자, 개입 정책을 함께 학습하는 잠재 동역학 시스템으로 규정하는 월드 모델 프레임워크입니다([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (21장, 24장).
- **VirTues**: ESM-2 표지 단백질 임베딩과 희소 어텐션을 결합해 32개 코호트 5,100명 초과 환자의 다중 표지 공간 단백질체학(multiplexed spatial proteomics; IMC, CODEX, Orion, MIBI) 데이터를 학습한 공간 단백질체 비전 트랜스포머입니다 (20장).

---

## W

- **Weight** (가중치): 입력 연결의 세기와 부호를 조절하는 학습된 매개변수입니다 (3장).
- **Weight sharing** (가중치 공유): 이동 불변성을 유지하고 매개변수 수를 줄이기 위해 모든 좌표에서 동일한 필터 매개변수를 재사용하는 기법입니다 (4장).
- **Whole-cell model** (전세포 모델): DNA 복제, 전사, 번역, 대사, 세포 분열을 시간에 따라 갱신되는 하나의 결합 상태로 통합하는 다중 알고리즘 시뮬레이션입니다(525개 유전자를 지닌 *Mycoplasma genitalium*에서 처음 구현되었으며 4D로 *JCVI-syn3A*까지 확장되었습니다) (25장).
- **Whole-exome sequencing (WES)** (전장 엑솜 시퀀싱): 단백질 코딩 엑손(genome의 약 1.5%)을 표적화해 시퀀싱하는 방법입니다 (5장).
- **Whole-genome sequencing (WGS)** (전장 유전체 시퀀싱): 유전체 전역의 코딩 및 비코딩 DNA를 모두 시퀀싱하는 방법입니다 (5장).

---

## X

- **XPert**: 기저 세포 셀프 어텐션과 세포 쿼리에서 약물 원자, 생물학 그래프, 용량, 시간 토큰으로 향하는 교차 어텐션을 결합해 학습에 포함되지 않은 약물과 세포주의 L1000 반응을 예측하는 이중 분기 트랜스포머입니다([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)) (23장).

---

## Z

- **Zero-donor ceiling** (무공여자 한계): 사이토카인이 1명 이상의 공여자에서 관측될 때는 실험 반응과 일치하지만 학습에서 전혀 관측되지 않은 사이토카인에서는 기준 모델을 넘지 못하는 CellFlow의 경험적 일반화 경계입니다 (21장).
- **Zero-order hold discretization** (영차 홀드 이산화): 연속 상태 공간 동역학을 이산 순환 단계 `Ā_t = exp(Δ_t A)`로 변환하며 Mamba의 입력 의존적 스텝 크기 `Δ(t)`로 제어되는 정확한 수학적 이산화 기법입니다 (16장).
- **Zero-shot learning** (제로샷 학습): 과제 특화 레이블 파인튜닝 없이 사전학습된 우도비나 임베딩만으로 변이나 서열을 직접 점수화하는 방법입니다 (12장).
- **Zonation** (구역화): 간 소엽의 문맥에서 중심정맥으로 이어지는 간세포 프로그램처럼 해부학적 단위 전반에 걸쳐 공간적으로 조직된 유전자 발현과 대사 특화 구배입니다 (20장, 25장).
