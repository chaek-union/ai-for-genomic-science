# 20장. 종 간, 공간, 멀티모달 및 생물학적 사전지식 기반 단일세포 모델

19장에서 살펴본 전사체 파운데이션 모델은 고정된 인간 유전자 어휘와 조직에서 해리한 세포의 mRNA 프로파일에 묶여 있습니다. 그러나 세포의 실제 정체성은 해리된 인간 세포의 mRNA만으로는 포착할 수 없는 생물학적 축에 걸쳐 형성됩니다. 번역된 단백질의 진화적 상동성, *cis*-조절 DNA 서열과 chromatin accessibility, 20–60 μm 조직 미세환경 내부의 측분비 신호를 통한 상호작용, 그리고 단백질과 후성유전체 및 조직병리 층의 결합이 모두 작용합니다. 이제 다섯 가지 확장이 모달리티에 맞춘 귀납적 편향(inductive bias)이 어디까지 일반화할 수 있는지 시험합니다. 단백질 임베딩 기반 종 간 세포 공간, 4부와 5부를 잇는 조절 서열 및 네트워크 사전지식, spatial transcriptomics와 공간 단백질체 파운데이션 모델, 실제 시너지 발생 여부를 검증한 멀티모달 융합 인터페이스, 그리고 언어 연계 및 다세포 환자 수준 집계 모델이 그 대상입니다. 검증된 이득을 명확한 사각지대와 음의 시너지 한계에 비교해 보면 이러한 아키텍처가 언제 고전 기준 모델을 넘어서는지 분명해집니다.

---

## 고정된 종 어휘와 조직 해리 경계 넘기

해리된 인간 scRNA-seq만으로 학습한 모델은 세 가지 생물학적 경계에 가로막힙니다. 첫째, 고정된 인간 유전자 ID 사전은 종의 경계를 넘는 순간 깨집니다. 표준 비교 파이프라인은 인간 유전자를 생쥐, 조류, 무척추동물 대응 유전자에 연결하는 일대일 **ortholog** 표에 의존하지만 전장 유전체 중복(whole-genome duplication)과 계통 특이적 확장(lineage-specific expansion)은 claudin이나 면역 수용체 같은 다대다 **paralog** 유전자군을 만들어 일대일 표가 이를 통째로 누락하거나 임의로 축약하게 만듭니다.

둘째, 효소 해리는 시퀀싱 이전에 물리적 공간 좌표를 파괴합니다. 세포 내부의 전사산물 카운트가 완전히 동일한 두 간세포라도 면역 세포가 풍부한 문맥 삼합체(portal triad) 옆에 있는지 섬유화된 중심정맥 주변 영역(pericentral zone) 옆에 있는지에 따라 생리적 상태가 크게 다릅니다. 조직 해리는 간 소엽 **구역화**(zonation), 대뇌피질 층상 구조(cortical lamination), 종양-면역 **niche**(특정 세포의 상태와 기능에 영향을 주는 국소 세포 구성 및 조직 미세환경) 구조를 지워 버리므로 RNA 단독 모델은 간접적인 전사 흔적만으로 미세환경을 추측해야 합니다.

셋째, 세포질 mRNA는 여러 조절 층 가운데 하나만 포착합니다. 합성과 분해에 따른 단백질 교체(protein turnover), 전사 후 조절에 의한 완충 작용(post-transcriptional buffering), alternative splicing 때문에 전사산물 카운트와 세포 표면 단백질 양이 반드시 일치하지는 않으며 열린 염색질 속 poised enhancer(현재 비활성 상태이지만 이후 활성화될 잠재력을 갖춘 인핸서)는 전사가 증가하기도 전에 향후 신호 반응 능력을 결정합니다. 조직병리 영상은 액적 RNA 포획으로는 보이지 않는 세포외기질과 간질 조직(stroma)의 경계를 드러냅니다. 따라서 종, 공간, 멀티오믹스 경계를 넘으려면 단백질 언어 모델, DNA 및 염색질 인코더, 물리적 이웃 그래프, 모달리티 간 정렬 목적함수(cross-modal alignment objective), 구조화된 온톨로지 및 다세포 문맥이라는 명시적 생물학적 앵커(biological anchor)가 필요합니다.

---

## 단백질 임베딩 기반 종 간 세포 표현

종 특이적 유전자 어휘를 연속적인 단백질 서열 임베딩으로 바꾸면 입력 단계에서 일대일 ortholog 표에 의존하는 제약을 해소할 수 있습니다. 동물의 상동 단백질은 보존된 도메인을 공유하므로 발현된 단백질 암호화 유전자를 가중치가 고정된(frozen) 단백질 언어 모델(ESM-2 또는 ESM-3)에 투영하면 척추동물과 무척추동물의 전사체가 종별 ID 표가 아니라 보존된 세포 정체성에 따라 정렬된 하나의 공유 벡터 공간으로 모입니다.

### 매크로유전자 정렬과 보편 세포 임베딩

**SATURN**은 단백질 암호화 유전자의 가중치가 고정된 5,120차원 **ESM-2 단백질 임베딩 기반 표현**(ESM-2 protein-anchored embedding)을 미분 가능한 **매크로유전자**(macrogene)에 사상해 단백질 임베딩 기반 통합의 길을 열었습니다([Rosen et al. 2024](https://doi.org/10.1038/s41592-024-02191-z)). 각 종의 유전자는 단백질 군집으로 초기화한 여러 매크로유전자 중심점에 걸쳐 연속 가중치를 부여받아 zero-inflated 음이항(ZINB) 오토인코더로 들어가고 종 간 triplet metric learning(삼중항 기반 거리 척도 학습)으로 정렬이 정교화됩니다. 제브라피시에서 개구리로의 전이에서 SATURN은 정확도의 중앙값 85.8%를 달성해 SAMap 대비 +119% 이득을 보였으며 종 내 상한인 93%에 근접했습니다. 학습된 매크로유전자의 91.2%가 상위 10개 유전자 안에 실제 상동 유전자 쌍을 포함해(무작위 18.8%) 이온세포(ionocyte)의 비일대일 claudin paralog를 복원했습니다. 다만 SATURN은 참조 프로테옴과 초기 종 내 군집 정보가 여전히 필요하고 33개에서 53개 세포 규모의 극소 생식세포 계열 군집(germline clusters) 같은 희귀 집단에서는 성능이 떨어집니다.

단백질 임베딩 기반 표현을 제로샷 사전학습으로 확장한 **보편 세포 임베딩**(Universal Cell Embedding, UCE)은 8개 종 3,600만 개 초과 세포(300개 초과 데이터셋, 24대 A100 GPU로 40일)에 33층 트랜스포머(6억 5,000만 개 초과 매개변수)를 학습했습니다([Rosen et al. 2026](https://doi.org/10.1038/s41586-026-10689-z); **그림20-1a**). UCE는 로그 발현량 가중치로 1,024개 유전자를 복원추출하고 가중치가 고정된 5,120차원 ESM-2 벡터를 1,280차원으로 투영해 염색체 시작 표시와 `<cls>` 토큰을 더해 염색체별로 그룹화하고 마스킹된 발현 예측에 대한 이진 교차엔트로피를 최적화합니다. 학습에서 제외한 Tabula Sapiens v2(581,430개 세포)에서 제로샷 UCE는 Geneformer를 종합 +13.9%(생물학적 보존 +16.2%, 배치 +10.1%) 앞섰고 지도 학습 scVI와 scArches를 근소하게 넘어섰으며 B세포 ASW에서 scGPT 대비 +93%, Geneformer 대비 +25% 향상을 기록했습니다. 최근접 중심점 매핑으로 평가한 학습에 포함되지 않은 종 전이에서도 아프리카녹색원숭이 13/17 top-1(17/17 top-3), 벌거숭이두더지쥐 17/24, 닭 심장 12/15 top-2를 맞혔고 배엽 분류 정확도 80% 초과와 깨끗한 Cell Ontology의 hop distance에 따른 분리(*P* ≤ 10⁻¹⁰⁶)를 보였습니다. 포유류 편향 코퍼스, 복원추출에 따른 카운트 분해능(count resolution) 손실, 이차 연산 복잡도에 따른 입력 길이 제한(`L = 1,024`), 세밀한 *Drosophila* 전이 약세, 여전히 남아 있는 batch effect는 제로샷 전이를 제약합니다.

### 깊은 진화적 전이와 non-coding RNA 사각지대

단백질 임베딩 기반 모델링을 후생동물 진화사와 명시적 카운트 합성으로 확장한 **TranscriptFormer**는 ESM-2 유전자 토큰과 발현량을 반영하는 attention bias(expression-aware attention bias), 결합된 유전자 식별 정보 예측 head 및 zero-truncated Poisson (ZT-Poisson, 0값을 제외한 포아송 분포) 카운트 head를 갖춘 12층 자기회귀 bag-of-transcripts 트랜스포머(활성 매개변수 3억 200만 개, 약 3조 5,000억 토큰)를 학습했습니다([Pearce et al. 2026](https://doi.org/10.1126/science.aec8514); **그림20-1a**). 세 가지 체크포인트는 진화 범위를 달리합니다. TF-Metazoa(15억 3,000만 년 진화사의 12종 1억 1,200만 개 세포, 효모와 말라리아 원충 포함), TF-Exemplar(5종 1억 1,000만 개 세포), TF-Sapiens(인간 5,700만 개 세포)입니다. 학습에 포함되지 않은 6개 종에서 TF-Metazoa는 평균 macro-F1 `0.778 ± 0.002`(TF-Exemplar `0.770 ± 0.002`)를 기록해 UCE의 `0.701 ± 0.002`(`Δ = +0.077`)를 앞섰으며 약 6억 8,500만 년 분기된 돌산호(stony coral)에서도 UCE가 0.50 이하로 떨어지는 동안 F1 0.65 초과를 유지했습니다(**그림20-1c**). 3억 1,000만 년 떨어진 닭에서 포유류로의 정자형성 전이에서는 TF-Exemplar가 `0.448 ± 0.006`으로 UCE의 `0.251 ± 0.004`(`Δ = +0.197`)를 크게 앞섰고 종 간 LPS 반응 F1 역시 0.925(TF-Metazoa 0.880)로 UCE의 0.740(`Δ = +0.185`)을 넘어섰습니다. 인간 과제에서는 TF-Exemplar가 Tabula Sapiens 2.0 macro-F1 0.910(UCE 0.906), TF-Sapiens가 COVID-19 폐 0.859(UCE 0.805, scGPT 0.798, Geneformer 0.797)를 기록했고 Tahoe-100M 95종 약물 이진 분류 평균 AUC에서 TF-Sapiens가 `0.879 ± 0.007`로 UCE(`0.779`), scGPT(`0.774`), scVI(`0.709`, `Δ = +0.170`)를 앞섰습니다(**그림20-1c**). 다만 배치 분리는 남아 있어 인간 세포가 정자형성 공간에서 별도 군집을 형성하고 제로샷 perturbation 예측에 특화되어 있지는 않습니다(22장).

공개 데이터를 이용한 검증 역시 종 간 전이가 세포 파운데이션 모델의 가장 분명한 실증적 성과임을 확인합니다([Cupaioli & Merelli 2026](https://doi.org/10.64898/2026.11.03.763968), preprint). 종 내 Tabula Muris 폐 주석에서는 표준 PCA가 정확도 0.945(F1 0.844)로 평가된 모든 파운데이션 모델(0.839–0.902)을 앞섰으나 인간 학습 데이터에서 생쥐 폐로 넘어가는 종 간 전이에서는 판도가 급격히 뒤집혀 Nicheformer(0.980)와 Geneformer v2(0.914)가 CellTypist(0.684)를 압도했습니다. 그럼에도 ESM-2에 고정된 모든 모델은 구조적 사각지대를 공유합니다(**그림20-1a**). 유전자 토큰이 번역된 아미노산 서열에서 나오므로 *MALAT1*이나 *XIST* 같은 long non-coding RNA(lncRNA)와 핵내 non-coding 전사산물은 인코더 관문에서 그대로 배제됩니다.

<iframe src="../assets/animations/protein-anchored-alignment.html" title="애니메이션: ESM-2 단백질 임베딩이 인간, 생쥐, 제브라피시 세포를 유형별로 정렬하고 non-coding RNA가 제외되는 과정" loading="lazy" style="display:block;width:100%;height:536px;margin:1.5em 0 1em;border:0">

![인간, 생쥐, 제브라피시 세포가 공통 ESM-2 단백질 임베딩 공간에서 세포 유형별로 정렬된 모습과 단백질 서열이 없어 제외된 MALAT1 및 XIST 구역, TranscriptFormer와 UCE의 종 간 macro-F1 수치를 함께 비교한 그림](../assets/animations/protein-anchored-alignment.png)

</iframe>

인간, 생쥐, 제브라피시 세포를 하나의 모델에 함께 넣는 상황을 가정해 봅시다. 종별 유전자 이름 사전 대신 가중치가 고정된 ESM-2 단백질 임베딩을 사용하면 세 종의 상동 유전자가 공통 벡터 공간으로 모이므로 세포가 종이 아니라 생물학적 세포 유형에 따라 정렬됩니다. 동시에 단백질을 암호화하지 않는 *MALAT1*이나 *XIST* 같은 non-coding RNA는 대응하는 아미노산 서열이 없어 모델 입력에서 제외되는 사각지대가 생깁니다. 실증 평가에서 이러한 단백질 임베딩 기반 표현은 TranscriptFormer가 학습에 포함되지 않은 6개 종 평균 macro-F1 0.778(UCE 0.701)과 3억 1,000만 년 분기 거리의 닭에서 포유류 전이 0.448을 달성하는 기반이 되었고([Pearce et al. 2026](https://doi.org/10.1126/science.aec8514)) SATURN은 ESM-2 매크로유전자로 제브라피시에서 개구리로의 세포 유형 전이 정확도 85.8%를 기록했습니다([Rosen et al. 2024](https://doi.org/10.1038/s41592-024-02191-z)).

---

## 조절 서열, 후성유전체 및 네트워크 사전지식

19장은 마스킹된 mRNA 사전학습이 인과적 조절 논리가 아니라 marginal co-occurrence(주변분포 수준의 동시 출현) 패턴을 학습한다는 점을 보였습니다. 열린 염색질 안의 결합 motif, 프로모터와 유전자군 임베딩, 잡음 제거 네트워크 목적함수 같은 분자 사전지식을 주입하면 서열과 후성유전체 및 전사체 층을 잇는 물리적 조절에 세포 표현을 고정해 그 모호성을 줄일 수 있습니다.

### DNA 서열과 염색질을 단일세포 전사로 잇기

4부의 DNA 서열 모델은 염기서열만으로 조절 활성을 예측하지만 동일한 유전체를 공유하는 세포 계통을 가르는 세포 특이적 염색질 상태는 알지 못합니다. **GET**(General Expression Transformer)은 조절 요소의 전사인자 motif 특성과 213개 인간 세포 유형의 단일세포 chromatin accessibility를 결합해 DNA 서열을 단일세포 전사로 직접 잇습니다([Fu et al. 2025](https://doi.org/10.1038/s41586-024-08391-z); **그림20-1b**). 마스킹된 조절 활성으로 사전학습한 GET은 표적 계통의 RNA 측정 없이도 학습에서 제외한 세포 유형의 전사를 예측하고 원거리 인핸서와 프로모터 연결을 추론하며 non-coding variant 효과를 추정합니다. 기관 해상도에서는 **DeepLiver**가 간 소엽 전반의 간세포 구역화를 지배하는 인핸서 서열의 조절 문법(enhancer sequence grammar)을 해독해 HNF4A, TCF/LEF, TBX3 motif를 문맥에서 중심정맥으로 이어지는 발현 기울기에 직접 연결했습니다([Bravo González-Blas et al. 2024](https://doi.org/10.1038/s41556-023-01316-4)).

서열 교량 모델을 보완하는 후성유전체 파운데이션 모델은 non-coding regulatory locus를 기본 토큰 단위로 다룹니다. **EpiAgent**는 인간 조직의 단일세포 ATAC-seq peak를 직접 사전학습해 세포 유형 주석, 참조 매핑, *in silico* 염색질 perturbation을 지원합니다([Chen et al. 2025](https://doi.org/10.1038/s41592-025-02822-z); **그림20-1b**). RNA와 열린 염색질을 하나의 다중 경로 트랜스포머(multi-way transformer)에 통합한 **CLM-X**는 3,600만 개 scRNA-seq와 280만 개 scATAC-seq 프로파일(115만 개 후보 *cis*-조절 요소를 2,000개 패치로 압축하고 실제로 함께 측정되지 않은 데이터를 인위적으로 대응시킨 377,000개 pseudo-pair 포함)로 학습했습니다([Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943), preprint; **그림20-1b**). BMMC 멀티모달 통합에서 CLM-X는 ARI 0.718(NMI 0.785)을 기록해 MultiVI(0.540, `Δ = +0.178`), RNA 단독(0.505), ATAC 단독(0.415)을 앞섰으며 macro-F1 88.24%로 Seurat WNN(85.44%)과 scGPT(74.94%)를 넘어섰습니다(**그림20-1c**).

### 지식 기반 사전학습과 단일 GPU 네트워크 추론

정제된 사전지식을 전사체 토큰에 직접 주입한 **GeneCompass**는 1억 180만 개(101,768,420개) 인간(5,357만 개) 및 생쥐(4,820만 개) 세포(17,465개 상동 유전자)에 12층 1억 개 초과 매개변수 트랜스포머(`d = 768`, `L = 2,048`)를 학습했습니다([Yang et al. 2024](https://doi.org/10.1038/s41422-024-01034-y); **그림20-1b**). 각 유전자는 네 가지 사전지식 임베딩(PECA2 GRN, DNABERT 프로모터 서열, HGNC 유전자군, co-expression)과 종 토큰을 합산해 gene dosage 민감성 예측에서 AUC 0.95, Geneformer 대비 주석 macro-F1 인간 +3–8% 및 생쥐 +10–19% 향상, GEARS 결합 시 Norman 상위 20개 DEG MSE 15.4% 감소와 발현 변화 방향을 잘못 예측한 DEG가 13.7% 감소(336개에서 290개), 예측된 생식선의 세포 운명 결정에 관여하는 전사인자 5개 중 2개의 wet lab dCas9-VPR 검증을 달성했습니다. 적용 범위는 인핸서나 단백질 임베딩 없이 인간과 생쥐에 한정되며 외부 독립 검증(`scEval`, 22장)에서는 재현성이 평가 조건에 민감하다는 문제가 지적되었습니다.

제한된 연산 자원으로 네트워크 추론을 겨냥한 **scPRINT**는 5,408만 개 인간 및 생쥐 세포에 ESM-2 단백질 임베딩, 유전체 좌표, log₂ 발현 투영을 결합한 FlashAttention 인코더를 ZINB 잡음 제거, 병목 압축(bottleneck compression), Cell Ontology 목적함수로 사전학습했습니다([Kalfon et al. 2025](https://doi.org/10.1038/s41467-025-58699-1); **그림20-1b**). 중간 체크포인트는 단일 NVIDIA A40 GPU에서 48시간 만에 학습하고도 GENIE3보다 +67% 많은 Omnipath 연결을 복원했고(scGPT +42%) scGPT가 0%에 머문 ENCODE 전사인자 enrichment에서 20%를 달성했습니다. 다만 정답 데이터에 맞춘 Ridge 헤드 선택 없이는 전유전체 Perturb-seq 추론에서 GENIE3에 뒤졌고 Open Problems 평가 데이터와 사전학습 코퍼스 간 중복이 존재했습니다. 이를 16종 3억 5,000만 개 세포로 확장하고 ESM-3 임베딩, DeepSet-GNN 이웃 입력, XPressor 교차 어텐션 세포 토큰, 9개 온톨로지 VAE를 도입한 **scPRINT-2**는 Open Problems 제로샷 평균을 75%로 끌어올렸습니다(v1 47%, 경쟁 모델 40–60%; 검증 정확도 세포 유형 76%, 종 100%, 측정법 96%, 질환 59%; [Kalfon et al. 2025](https://doi.org/10.64898/2025.12.11.693702), preprint). 특히 무작위로 뽑은 200개 데이터셋만으로도 전체 3억 5,000만 세포 코퍼스에 거의 필적해 단순히 학습 세포 수를 늘리는 것보다 데이터셋의 다양성을 확보하는 것이 중요함을 뒷받침했습니다.

![단백질 임베딩 기반 종 간 세포 인코딩(non-coding RNA 배제 포함), 사전지식 기반 멀티모달 토큰화, 검증된 전이 이득 비교](../assets/figures/ch20_fig01_crossspecies_protein_prior_space.png)

**그림 20-1. 단백질 임베딩 기반 종 간 보편 세포 공간, 조절 사전지식 통합 및 검증된 전이 이득.** (a) UCE(8종, 3,600만 세포; [Rosen et al. 2026](https://doi.org/10.1038/s41586-026-10689-z))와 TranscriptFormer(15.3억 년 진화 범위의 12종, 1억 1,200만 세포; [Pearce et al. 2026](https://doi.org/10.1126/science.aec8514))의 상향식(bottom-up) 보편 세포 인코딩 구조로 서로 다른 종의 단백질 암호화 유전자가 가중치가 고정된 ESM-2 임베딩과 스칼라 발현 가중치를 거쳐 공유 세포 트랜스포머로 합류하는 반면 non-coding RNA는 단백질 임베딩 관문에서 배제되는 사각지대(ncRNA blind spot)를 보여 줍니다. (b) GET([Fu et al. 2025](https://doi.org/10.1038/s41586-024-08391-z)), GeneCompass([Yang et al. 2024](https://doi.org/10.1038/s41422-024-01034-y)), scPRINT([Kalfon et al. 2025](https://doi.org/10.1038/s41467-025-58699-1)), EpiAgent([Chen et al. 2025](https://doi.org/10.1038/s41592-025-02822-z)), CLM-X([Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943), preprint) 전반에서 DNA 서열, chromatin accessibility, RNA 및 단백질 임베딩을 모달리티 간 어텐션(cross-modal attention)으로 잇는 통합 토큰화 아키텍처입니다. (c) 학습에 포함되지 않은 6개 종 전이, 310 Myr 조류에서 포유류 전이, 종 간 LPS 반응, Tahoe-100M 약물 분류([Pearce et al. 2026](https://doi.org/10.1126/science.aec8514)) 및 BMMC 멀티모달 통합([Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943), preprint)의 기준선 대비 성능과 순이득(Δ)을 나란히 비교합니다.

---

## 공간 미세환경 및 공간 단백질체 파운데이션 모델

이미징 기반 spatial transcriptomics(MERFISH, Xenium, CosMx, *in situ* 시퀀싱), 공간 바코딩 어레이, 다중 표지 공간 단백질체학(multiplexed spatial proteomics; IMC, CODEX, Orion, MIBI)은 서로 호환되지 않는 유전자 또는 항체 패널 전반에서 원래 조직 niche 안에 놓인 세포를 온전히 측정합니다. 공간 파운데이션 모델은 이 이질성을 두 설계 축으로 다룹니다(**그림20-2a**). 해리된 세포와 조직 내 공간 정보가 보존된 세포를 토큰 메타데이터 정합(token-metadata harmonization)으로 통합하거나 물리적 이웃 그래프와 잠재 공간 예측 및 단백질 임베딩 기반 비전 트랜스포머로 미세환경을 직접 부호화하는 방식입니다.

### Nicheformer의 공간 및 해리 세포 공동 사전학습

**Nicheformer**는 해리 단일세포 5,706만 개와 인간 및 생쥐 이미징 spatial transcriptomics 세포 5,383만 개(MERFISH, Xenium, CosMx, *in situ* 시퀀싱)를 묶은 SpatialCorpus-110M에 4,930만 매개변수 12층 트랜스포머(`d = 512`, 16헤드, `L = 1,500`)를 사전학습했습니다([Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z); **그림20-2a**). 결측 유전자 마스크로 20,310개 ortholog 유전자를 정합하고 플랫폼별 평균값으로 스케일링한 순위 인코딩(technology-specific mean-scaled rank encoding)을 적용하며 `<ASSAY>`, `<MODALITY>`, `<ORGANISM>` 맥락 토큰을 앞에 붙여(풀링 시 벡터 norm이 큰 register token에 의한 편향을 피하려고 제외) 15% 마스킹 언어 모델링으로 학습합니다. 단 1%의 공간 데이터(약 110만 개 세포)만으로 세 배 많은 해리 세포보다 높은 공간 niche 성능을 냈고 파인튜닝 Nicheformer는 네 가지 공간 척도 모두에서 이웃 세포 조성(neighborhood composition) MAE 최솟값을 달성해 해리 scRNA-seq 위로 niche 레이블을 전이했습니다.

실증 프로브는 Nicheformer의 경계도 함께 보여 줍니다. 사전학습에 명시적 2차원 좌표를 넣지 않으므로 뇌 영역 예측 과제에서는 많은 주성분을 사용한 PCA가 linear probe(고정된 임베딩 위에 선형 예측기를 학습해 표현을 평가하는 방법)로 평가한 Nicheformer와 대등하거나 앞섰고 CosMx 간 코호트에서는 scVI와 PCA가 linear probe로 평가한 Nicheformer를 능가했습니다. 또한 50% dropout 조건에서 임베딩의 silhouette score가 0.2 미만으로 급락했으며 평가 조직 절편 다수가 사전학습에 사용된 표본과 중복되었습니다([Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z)). 한편 SpatialHuman30M(시퀀싱 및 이미징 슬라이드 821장, 3,000만 개 초과 스팟 및 세포)과 Mixture-of-Experts 디코더로 scGPT를 연속 사전학습한 **scGPT-spatial**은 공간 통합 AvgBIO 0.86(PCA 0.68, Seurat v4 0.25)과 스팟 deconvolution macro-F1 0.58(Tangram 대비 +6%)을 기록했습니다([Wang et al. 2025](https://doi.org/10.1101/2025.02.05.636714), preprint).

<iframe src="../assets/animations/spatial-niche-context.html" title="애니메이션: 20~60 μm 공간 이웃 창이 넓어지면서 전사체가 동일한 두 간세포의 표현이 갈라지는 과정" loading="lazy" style="display:block;width:100%;height:530px;margin:1.5em 0 1em;border:0">

![전사체가 동일한 두 간세포가 반경 50 μm 조직 내 세포 이웃 영역에서 각각 면역 세포와 근섬유아세포에 둘러싸여 있으며 niche 임베딩 공간에서 두 세포의 좌표가 분리된 모습을 함께 보여 주는 그림](../assets/animations/spatial-niche-context.png)

</iframe>

내부 전사산물 카운트가 완전히 같은 두 간세포가 각각 면역 침윤 구역과 섬유화 구역에 놓여 있다고 가정해 봅시다. 두 세포를 해리 단일세포로만 처리하면 임베딩 공간의 같은 좌표에 겹치지만 20–60 μm 조직 반경 안의 이웃 세포가 표현에 포함되면 두 세포는 서로 다른 미세환경 상태로 뚜렷하게 분리됩니다. Novae(80–100 μm Delaunay 국소 그래프; [Blampey et al. 2025](https://doi.org/10.1038/s41592-025-02899-6))와 TERRA(`k ≤ 10` 공간 이웃; [Birk et al. 2026](https://doi.org/10.64898/2026.07.29.741565), preprint) 같은 공간 모델은 이러한 물리적 미세환경을 직접 부호화하며 Nicheformer는 해리 세포 5,710만 개와 공간 세포 5,380만 개를 함께 사전학습해 단 1%의 공간 데이터(약 110만 세포)만으로 세 배 많은 해리 데이터보다 우수한 niche 예측 성능을 보였습니다. 다만 일부 간 코호트의 linear probe에서는 PCA나 scVI와 대등하고 50% dropout 환경에서는 표현이 급격히 저하되는 한계도 함께 확인되었습니다([Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z)).

### 공간 그래프, 잠재 예측 및 가상 조직

그래프 기반 공간 모델은 세포 사이의 공간적 인접 관계를 명시적으로 부호화합니다(**그림20-2a**). **NCEM**(Node-Centric Expression Modeling)은 공간 그래프 위의 이웃 세포 조성으로부터 각 세포의 발현을 예측해 측분비 신호 의존성을 정량화하며([Fischer et al. 2023](https://doi.org/10.1038/s41587-022-01467-z)) **NicheCompass**는 공간 그래프 변분 오토인코더를 정제된 리간드-수용체 및 대사 유전자 프로그램에 결합해 공여자 전반에서 niche 축의 생물학적 해석 가능성을 유지합니다([Birk et al. 2025](https://doi.org/10.1038/s41588-025-02120-6)).

명시적 그래프를 경량 제로샷 파운데이션 모델로 확장한 **Novae**는 2,890만 개(28,909,516개) 공간 세포(78장 슬라이드, 18개 조직; Xenium, MERSCOPE, CosMx)의 2차원 Delaunay 국소 부분그래프(15–80개 세포, 거리 cutoff 80–100 μm)에 128 MB 그래프 어텐션 네트워크를 학습했습니다([Blampey et al. 2025](https://doi.org/10.1038/s41592-025-02899-6); **그림20-2a**). 가상 배치(pseudo-batch)와 패널 부분집합 증강(panel-subsetting augmentation)을 동반한 swapped self-supervision(서로 다른 증강 view의 군집 할당을 교환하여 예측하는 SwAV 자기지도 학습)으로 구면 Sinkhorn 최적수송(optimal transport, OT) 프로토타입에 정렬한 Novae는 600만 개 세포를 수 초 만에 군집화하고(Harmony와 Leiden은 수일 소요) 다중 패널 유방과 대장 절편의 niche 충실도를 높였으며 세포나 발현 손실이 60%에 이를 때까지 일부 spatial domain이 누락된 상황에서의 과도한 보정(missing-domain overcorrection)과 분할 잡음에 강하게 버팁니다. 예측을 완전히 잠재 공간으로 옮긴 **TERRA**는 HST-Corpus-112M(20개 인간 조직 636장 절편 1억 1,200만 개 공간 프로파일; `k ≤ 10` 이웃, 2,816토큰)에 약 3,000만 매개변수 **결합 임베딩 예측 아키텍처**(Joint-Embedding Predictive Architecture, JEPA)를 학습해 원시 카운트 대신 마스킹된 이웃 잠재 표현을 예측함으로써 ISS CARTANA를 포함한 학습에서 제외한 4개 평가 코호트 모두에서 제로샷 niche NMI 1위를 차지했습니다([Birk et al. 2026](https://doi.org/10.64898/2026.07.29.741565), preprint).

다중 표지 공간 단백질체학에서 **VirTues**(Virtual Tissues)는 32개 코호트 5,100명 초과 환자의 239개 마커(IMC, CODEX, Orion, MIBI) `128 × 128` 조직 크롭에 가중치가 고정된 ESM-2 임베딩으로 각 항체 채널을 연결하고 마커 축과 공간 축을 분리한 sparse attention 기반 비전 트랜스포머 마스킹 오토인코더(masked autoencoder, MAE)를 학습했습니다([Wenckstern et al. 2026](https://doi.org/10.1038/s41586-026-10884-y); **그림20-2a**). 마스킹 복원 Pearson *r*은 독립 마스킹 `0.800 ± 0.130`(`Δr = +0.295`), 전체 마커 `0.700 ± 0.173`(`Δr = +0.195`), niche 마스킹 `0.668 ± 0.132`를 기록했습니다(**그림20-2c**). Linear probe 세포 유형 분류는 KRONOS 대비 +5.81%, CA-MAE 대비 +65.79% macro-F1 이득을 냈고 엄격 제로샷 macro-F1은 CODEX 0.691과 Orion 0.607을 달성했으며(**그림20-2c**) cell segmentation IoU@0.5는 9개 중 8개 데이터셋에서 Cellpose와 StarDist를 앞섰고(Cords +80.3%) 종양 미세환경 프로파일을 이용해 생존 예후에 따라 환자군을 층화했습니다(*P* = 1.91 × 10⁻⁷). 다만 ESM-2 공간에서 학습 단백질과 먼 마커에서는 성능이 떨어지며 생존 분석은 개념 증명 단계에 머뭅니다.

---

## 멀티모달 통합과 음의 시너지 한계

멀티오믹스 플랫폼은 RNA를 chromatin accessibility(Multiome), 표면 단백질(CITE-seq), 또는 정렬된 H&E 조직병리 영상과 함께 측정합니다. 모달리티를 합치면 직관적으로 세포 추론이 날카로워질 것 같지만 지배적 측정법에 잡음이 크거나 중복된 층을 섞으면 정확도가 오히려 떨어질 수 있습니다. 동일 세포에서 함께 측정한 paired 멀티오믹스 모델을 정보이론적 시너지 검증과 함께 살피면 융합이 실제로 언제 도움이 되는지 드러납니다.

### 모달리티 간 변환과 공동 멀티오믹스 트랜스포머

확률 생성 모델은 동일 세포에서 함께 측정한 paired 및 직접 대응 관계가 없는 unpaired 멀티오믹스 통합의 통계적 기준을 세웠습니다. **MultiVI**는 RNA(음이항), chromatin accessibility(베르누이), 표면 단백질(음이항 혼합)을 대응하는 모달리티별 잠재 표현의 평균과 대칭 KL 발산(symmetric Kullback–Leibler divergence) 및 적대적 도메인 손실(adversarial domain loss)로 정렬합니다([Ashuach et al. 2023](https://doi.org/10.1038/s41592-023-01909-9)). MultiVI는 library-size calibration(*r* = 0.97 RNA, 0.91 ATAC)을 유지하고 75% unpaired imputation에서 RNA Spearman 상관 0.57과 이진 ATAC AUPRC 0.41(평활화 표적 기준 0.86과 0.80)을 달성하며 자극 세포의 ATAC 변화는 평활화 기준 Spearman `ρ = 0.93`으로 복원합니다.

모달리티 간 변환(cross-modal translation)을 확장한 **scTranslator**는 NCBI Gene ID 인코딩을 갖춘 1억 1,700만 매개변수 FAVOR+ 인코더-디코더를 18,227개 벌크와 2,405,115개 단일세포 CITE-seq 쌍으로 학습해 벌크 0.98 초과 및 단일세포 0.87 초과 cosine similarity, CD45 isoform *r* = 0.955–0.989, 20세포 퓨샷에서 30세포 Seurat 대비 +6.6%에서 +80.7% 향상, 비정렬 특성 PCC 0.793–0.952를 기록했습니다([Liu et al. 2025](https://doi.org/10.1038/s41551-025-01528-z)). 통합 멀티오믹스 규모에서는 **HoloCell**이 HMOC-468M(RNA 6,790만, ATAC 1,140만, CyTOF 및 CITE-seq 3억 8,350만, paired 프로파일 530만)에 8억 6,000만 개 초과 매개변수 24층 트랜스포머를 학습해 HDMA 제로샷 RNA ARI 0.552(scVI 0.467, scGPT 0.443)와 PBMC Multiome 제로샷 ARI 0.752(MOJITOO 대비 +24.6%)를 기록했습니다([Jiang et al. 2026](https://doi.org/10.64898/2026.06.07.730684), preprint). **표20-1**은 이 장의 모델 계열 전반에 걸친 아키텍처, 앵커, 규모, 실증 한계를 요약합니다.

**표 20-1. 종 간, 생물학적 사전지식, 공간, 멀티모달 및 언어 연계 단일세포 파운데이션 모델.**

| 모델 | 귀납적 편향 / 앵커 | 모달리티 및 종 범위 | 규모(세포 / 매개변수) | 검증된 이득 및 핵심 사각지대 |
|---|---|---|---|---|
| SATURN | ESM-2 미분 가능 매크로유전자 + ZINB AE | 다종 scRNA-seq | 종 쌍별 학습; 경량 AE | 제브라피시→개구리 85.8%(SAMap 대비 +119%); 매크로유전자 91.2%에서 상동 유전자 쌍 확인; 초기 군집 필요([Rosen et al. 2024](https://doi.org/10.1038/s41592-024-02191-z)) |
| UCE | ESM-2 + 염색체별 그룹화 + 로그 발현량 가중 표본추출(`L = 1,024`) | scRNA-seq(8종) | >3,600만; 33L >6.5억 | Tabula Sapiens v2 +13.9%; 아프리카녹색원숭이 13/17 top-1; ncRNA 배제([Rosen et al. 2026](https://doi.org/10.1038/s41586-026-10689-z)) |
| TranscriptFormer | ESM-2 + 발현 편향 + ZT-Poisson 헤드 | scRNA-seq(12종, 15.3억 년) | 1.12억; 12L 3.02억 활성 | 미학습 6종 F1 0.778 대 UCE 0.701; 310 Myr 0.448; ncRNA 배제([Pearce et al. 2026](https://doi.org/10.1126/science.aec8514)) |
| GET | DNA motif 특성 + chromatin accessibility | DNA + ATAC → RNA(인간) | 213개 인간 세포 유형 | 학습 제외 세포 유형 발현 및 원거리 variant 효과 예측; ATAC 필요([Fu et al. 2025](https://doi.org/10.1038/s41586-024-08391-z)) |
| GeneCompass | 4종 사전지식(PECA2, DNABERT, HGNC, co-expression) | scRNA-seq(인간 + 생쥐) | 1.018억; 12L >1억 | Dosage AUC 0.95; +GEARS MSE −15.4%; 전사인자 2/5 검증; 2종 한정([Yang et al. 2024](https://doi.org/10.1038/s41422-024-01034-y)) |
| scPRINT / scPRINT-2 (preprint) | ESM-2/3 + 좌표 + ZINB(+ DeepSet-GNN) | scRNA-seq(2 / 16종 + 공간) | 5,410만(1×A40) / 3.5억 | v1 Omnipath GENIE3 대비 +67%; v2 Open Problems 75%; 200개 데이터셋 ≈ 전체([Kalfon et al. 2025](https://doi.org/10.1038/s41467-025-58699-1); [Kalfon et al. 2025](https://doi.org/10.64898/2025.12.11.693702), preprint) |
| EpiAgent / CLM-X (preprint) | ATAC 피크 / 다중 경로 RNA + 2,000 cCRE 패치 | 인간 scATAC / RNA + ATAC | CLM-X: RNA 3,600만 + ATAC 280만 | BMMC ARI 0.718 대 MultiVI 0.540; macro-F1 88.24% 대 WNN 85.44%([Chen et al. 2025](https://doi.org/10.1038/s41592-025-02822-z); [Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943), preprint) |
| Nicheformer | 플랫폼 스케일 순위 + `<ASSAY><MODALITY><ORGANISM>` | 해리 + 공간 RNA(2종) | 1.109억; 12L 4,930만 | 1% 공간 데이터가 3배 규모의 해리 데이터 능가; 인간→생쥐 0.980; 2차원 좌표 미포함([Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z)) |
| Novae | 2차원 Delaunay 부분그래프(80–100 μm) + SwAV OT | 이미징 공간 RNA(18조직) | 2,890만; 128 MB GAT | 600만 세포 수 초 군집화; 60% 세포 또는 RNA 손실 시 저하([Blampey et al. 2025](https://doi.org/10.1038/s41592-025-02899-6)) |
| TERRA (preprint) | 공간 JEPA 잠재 예측(`k ≤ 10`) | 인간 공간 RNA(20조직) | 1.12억; ~3,000만 | CARTANA 포함 학습에서 제외한 4개 평가 코호트 제로샷 niche NMI 1위([Birk et al. 2026](https://doi.org/10.64898/2026.07.29.741565), preprint) |
| VirTues | 분해형 마커-공간 ViT MAE + ESM-2 | 공간 단백질체(239마커) | >5,100명 환자(32코호트) | 마스킹 *r* = 0.800; CODEX F1 0.691; TME 기반 생존 예후 층화 *P* = 1.91 × 10⁻⁷([Wenckstern et al. 2026](https://doi.org/10.1038/s41586-026-10884-y)) |
| scTranslator | FAVOR+ 인코더-디코더 + NCBI Gene ID | Paired 벌크 + CITE-seq RNA↔단백질 | 241만 세포 + 1.8만 벌크; 1.17억 | 단일세포 cosine >0.87; CD45 *r* = 0.955–0.989; 20세포 퓨샷([Liu et al. 2025](https://doi.org/10.1038/s41551-025-01528-z)) |
| HoloCell (preprint) | 양방향 멀티오믹스 트랜스포머 | 인간 RNA, ATAC, CyTOF/CITE-seq | 4.68억 프로파일; 24L >8.6억 | HDMA RNA ARI 0.552; PBMC Multiome ARI 0.752(MOJITOO 대비 +24.6%; [Jiang et al. 2026](https://doi.org/10.64898/2026.06.07.730684), preprint) |
| CellWhisperer | CLIP/LiT(Geneformer + BioBERT) + Mistral 7B | 인간 RNA / pseudobulk ↔ 텍스트 | 108만 쌍 + 10.6만 대화 | 검색 AUROC 0.927; 177개 세포 유형 AUROC 0.91; 대화 선호도 90%([Schaefer et al. 2025](https://doi.org/10.1038/s41587-025-02857-9)) |

### 시너지 정보 검증과 경량 어댑터

멀티모달 융합이 강한 단일모달 예측기를 실제로 능가하는지 검증하기 위해 [Richter et al. 2026](https://doi.org/10.1038/s42256-026-01328-3)은 두 단일모달 기준 모델 중 성능이 더 높은 모델을 기준으로 융합 모델이 우연 수준 대비 얼마나 추가적인 성능 이득을 얻는지 측정하는 **시너지 정보 점수**(Synergistic Information Score, SIS)를 정의했습니다. 폐(71,000개), 흉선(45,000개), 유방(127,000개) 조직 패치에서 가중치가 고정된 UNI-2 조직병리 영상과 Nicheformer spatial transcriptomics를 10가지 융합 인터페이스(Concat, CoMM, CCA, BYOL, DCCA, DIM, SimCLR, SimSiam, Barlow Twins, VICReg)로 평가한 결과 뚜렷한 **음의 시너지 한계**(negative-synergy ceiling)가 드러났습니다(**그림20-2b**). 폐 세포 유형 조성 회귀에서는 단일모달 유전자 발현(`R² = 0.684 ± 0.007`)이 이미 조직병리(`0.431 ± 0.004`)를 압도해 10개 융합 기법 전부가 음의 SIS(Concat `−0.017`에서 VICReg `−0.126`)를 기록했습니다. 단순 융합이 잡음을 주입해 정확도를 떨어뜨린 셈입니다. 진정한 시너지는 두 모달리티가 맞는 조직 척도에서 상보적 단서를 제공할 때만 나타났습니다(**그림20-2b**). 흉선 niche 분류는 `DCCA SIS = +0.142`와 `CoMM = +0.120`을 달성했고(폐 niche `CoMM +0.067`과 유방 niche `CCA +0.058`에서도 완만한 양의 이득 확인) 공간 반경 대역 프로파일에서는 `≤10 μm`에서 거의 0에 머물다가 `+0.15`를 넘는 `20–60 μm` 이웃 창을 거쳐 더 긴 반경에서는 `0.03–0.07`로 내려왔습니다.

23개 paired, unpaired 및 세 가지 오믹스 통합 기법을 13개 지표로 평가한 **SCMBench**에서는 도메인 특화 GLUE(paired 종합 0.599, 세 가지 오믹스 통합 1위)와 Seurat4 또는 scJoint(PBMC-10k 0.795와 0.767)가 벤치마크 선두를 지켰습니다([Wang et al. 2026](https://doi.org/10.1038/s41467-026-72570-x)). 사전학습 파운데이션 가중치는 처음부터 학습한 모델(training from scratch) 대비 뚜렷한 우위가 없었고 scATAC-seq 추가 시 제로샷 궤적 보존(trajectory conservation)이 저하되었으나 가중치가 고정된 모델에 경량 **scVI 어댑터**(scVI adapter)를 붙인 `UCE-scVI`와 `scGPT-scVI`는 scVI 수준의 연산 비용으로 GLUE에 필적했고 생쥐 통합 정확도에서 UCE를 65% 이상 끌어올렸습니다.

![공간 토큰 정합 대 이웃 그래프 아키텍처, Richter et al. 2026 멀티모달 SIS 막대와 반경 대역, VirTues 공간 단백질체 평가 지표](../assets/figures/ch20_fig02_spatial_multimodal_synergy.png)

**그림 20-2. 공간 맥락 파운데이션 아키텍처와 멀티모달 시너지의 실증적 경계.** (a) 종 간 ortholog 유전자 정합과 명시적 측정법, 모달리티, 생물종 토큰으로 해리 세포(5,706만)와 공간 세포(5,383만)를 통합하는 토큰 정합 방식(위; Nicheformer, [Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z))과 물리적 이웃 그래프 어텐션, 공간 JEPA, ESM-2 기반 공간 단백질체 마스킹 방식(아래; Novae, [Blampey et al. 2025](https://doi.org/10.1038/s41592-025-02899-6); TERRA, [Birk et al. 2026](https://doi.org/10.64898/2026.07.29.741565), preprint; VirTues, [Wenckstern et al. 2026](https://doi.org/10.1038/s41586-026-10884-y))을 대비합니다. (b) 가중치가 고정된 조직병리(UNI-2)와 전사체(Nicheformer) 결합 시 시너지 정보 점수(SIS; [Richter et al. 2026](https://doi.org/10.1038/s42256-026-01328-3))로 폐 조직의 세포 유형 조성 회귀에서는 10종 융합 방법 모두 음의 시너지(Concat −0.017에서 VICReg −0.126; 단일모달 GEX R² = 0.684 > 영상 0.431)를 보이는 반면 흉선 niche 분류에서는 양의 시너지(DCCA +0.142, CoMM +0.120)가 나타나며(왼쪽) 공간 반경 대역 범위에서는 ≤10 μm 구간(~0)과 장거리 구간(0.03–0.07)과 달리 20–60 μm 다세포 이웃 반경에서 시너지(SIS > 0.15)가 부상합니다(오른쪽). (c) 0–1.0 단일 척도 위의 VirTues 공간 단백질체 평가로 마스킹 복원 상관계수(독립 r = 0.800 ± 0.130, 전체 마커 0.700 ± 0.173, niche 0.668 ± 0.132)와 CODEX(0.691) 및 Orion(0.607) 엄격한 제로샷 조건의 세포 유형 분류 macro-F1을 검증된 linear probe 상대 이득(KRONOS 대비 +5.81%, CA-MAE 대비 +65.79%; [Wenckstern et al. 2026](https://doi.org/10.1038/s41586-026-10884-y)) 주석과 함께 제시합니다.

<iframe src="../assets/animations/multimodal-synergy-shift.html" title="애니메이션: 멀티모달 융합이 폐 조성 회귀에서는 음의 시너지를 내지만 20~60 μm 흉선 niche에서는 양의 시너지를 내는 과정" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![함께 측정한 유전자 발현과 조직 병리 영상 입력 옆에 폐 조성 회귀의 음의 시너지(SIS −0.017~−0.126)와 20~60 μm 흉선 niche의 양의 시너지(DCCA +0.142, CoMM +0.120)를 기준선 0을 사이에 두고 대비한 그림](../assets/animations/multimodal-synergy-shift.png)

</iframe>

두 번째 모달리티를 더한다고 해서 세포 예측 성능이 자동으로 높아지지는 않습니다. [Richter et al. 2026](https://doi.org/10.1038/s42256-026-01328-3)이 폐, 흉선, 유방 조직 패치에서 Nicheformer 전사체 표현과 UNI-2 조직병리 영상을 10가지 융합 인터페이스로 평가했을 때 폐 조직의 세포 유형 조성 회귀 과제는 유전자 발현 단독(`R² = 0.684`)이 영상 단독(`0.431`)을 이미 크게 앞서 모든 융합 기법이 음의 시너지 정보 점수(SIS −0.017에서 −0.126)를 기록했습니다. 진정한 멀티모달 시너지는 조직의 구조적 형태와 발현이 비중복 단서를 제공하는 niche 분류(`DCCA SIS = +0.142`; `CoMM = +0.120`)에서 20–60 μm 범위에 걸쳐 정점을 보이는 공간 이웃 구간을 중심으로 나타났으며 이는 CLM-X의 paired RNA와 ATAC 결합 이득(ARI 0.718 대 RNA 단독 0.505, ATAC 단독 0.415; [Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943), preprint)과 같은 원리를 보여 줍니다.

---

## 언어 연계 및 다세포 조직 표현

마지막 두 확장은 고립된 수치 세포 벡터 바깥으로 나아갑니다. 언어 연계 모델은 전사체를 정제된 생의학 온톨로지와 문헌에 연결해 세포에 관한 지식이 자연어 텍스트와 유전자 발현 다양체(expression manifold)에 각각 얼마나 담겨 있는지 검증합니다. 다세포 집계 모델은 표현을 개별 세포에서 표본 추출된 세포 집합과 전체 환자 코호트로 끌어올려 임상 표현형이 실제로 형성되는 수준을 겨냥합니다.

### 문헌 기준 모델과 세포-언어 인터페이스

**GenePT**는 단일세포 사전학습을 단 한 번도 거치지 않는 결정적 개념적 대조 모델입니다([Chen & Zou 2024](https://doi.org/10.1038/s41551-024-01284-6)). NCBI 유전자 요약을 GPT-3.5로 임베딩해 발현 가중 평균 세포 벡터를 만드는 것만으로 유전자 기능 정확도 96%, 유전자 간 상호작용 AUC 0.82(scGPT와 Geneformer 0.65–0.67), 췌장 10-NN 정확도 0.95(scGPT 0.77)를 얻었지만 다발성 경화증 질환에 따른 분포 변화(disease shift)에서는 0.38–0.49로 급락해 scGPT(0.76)에 역전되었습니다. 문헌 사전지식은 교과서적 주석에서 강점을 보이고 발현 다양체는 질환에 따라 생물학적 조절 관계가 재편되는 환경(pathological rewiring)에서도 안정성을 유지합니다.

**LangCell**은 CELLxGENE 프로파일과 OBO Foundry Cell Ontology 텍스트에 교차 어텐션으로 Geneformer와 PubMedBERT를 네 가지 목적함수(대조, 매칭, 마스킹)로 정렬해 제로샷 PBMC10K 정확도 86.5% 및 macro-F1 89.6%(9-shot scGPT 75.8%와 Geneformer 78.6% 초과), 비소세포폐암 F1 93.2%, 배치 `S_final` 87.6과 95.4를 달성했으나 scRNA-seq와 OBO 표현에 한정됩니다([Zhao et al. 2024](https://doi.org/10.48550/arxiv.2405.06708), preprint). 상위 100개 발현 순위 유전자 기호를 문장으로 직렬화해 GPT-2에 넣은 **Cell2Sentence**(C2S)는 선형 역변환(linear inversion)으로 발현을 복원했고(127개 데이터셋 `R² = 0.81 ± 0.07`, Pearson 0.91) 5-NN 정확도 54.67%(처음부터 학습한 모델 26.36%, scVI 43.06%; 유효 기호 99.6% 초과)를 보였습니다([Levine et al. 2024](https://doi.org/10.1101/2023.09.11.557287), preprint). Gemma-2와 Pythia 디코더를 5,000만 개 초과 인간 및 생쥐 세포(약 10억 토큰)에서 4억 1,000만에서 270억 매개변수로 확장하고 SFT, LoRA, GRPO 강화학습을 적용한 **C2S-Scale**은 선형 역변환 `R² = 0.85`를 유지하고 주석과 캡션 및 질의응답에서 단조 향상을 보였으나 발현 순위가 높은 유전자에서 낮은 유전자로 이어지는 causal attention 구조의 순서 편향, 환각 위험, 합성 질의응답 레이블 의존성이 한계로 남습니다([Rizvi et al. 2025](https://doi.org/10.1101/2025.04.14.648850), preprint). **CellWhisperer**는 1,082,413개 전사체-텍스트 쌍(ARCHS4 705,000개 + CELLxGENE pseudobulk 377,000개)에 가중치가 고정된 Geneformer와 BioBERT를 CLIP/LiT로 대조 정렬하고 Mistral 7B 대화 어댑터(106,000건 대화)를 결합해 검색 AUROC 0.927, Tabula Sapiens 제로샷 AUROC 0.94(20유형)와 0.91(177유형), 229개 질환 AUROC 0.82, 기관 마커 중앙 odds ratio 3.3, 대화 선호도 90%를 달성했습니다([Schaefer et al. 2025](https://doi.org/10.1038/s41587-025-02857-9)).

### 조직 수준 및 환자 수준 집계

해부학적 정체성과 임상 표현형은 개별 세포가 아니라 세포 생태계에서 나타납니다. **TissueFormer**는 생쥐 Geneformer 세포 임베딩 위에 집합 트랜스포머(set transformer)를 쌓아 조직 상태를 분류해 생쥐 피질 영역 정확도를 단일 세포(`N = 1`) 30%에서 `N = 64` 세포 60% 초과로 끌어올렸습니다(`N = 128`에서 포화; [Benjamin & Zador 2026](https://doi.org/10.1186/s12859-026-06490-4)). 이 모델의 negative control 실험 역시 인상적이었습니다. 학습 데이터가 100만 세포를 넘으면 무작위 초기화 후 처음부터 학습한 TissueFormer가 사전학습 모델과 동등해져 대규모 표본에서는 사전학습보다 집합 수준 집계가 주된 이득을 이끌었음이 드러났습니다. 임상 규모에서는 **PaSCient**가 공여자 단일세포 프로파일을 환자 표현으로 집계해 COVID-19 가중 F1(weighted F1) 0.789로 MultiMIL(0.500), pseudobulk(0.448), SCimilarity(0.304), CellPLM(0.302)을 앞섰고 다질환 분류에서도 가중 F1 0.675를 기록했으나 단순 pseudobulk(0.589)가 여전히 SCimilarity(0.508)와 CellPLM(0.452)을 앞섰습니다([Liu et al. 2026](https://doi.org/10.1016/j.cels.2026.101570)).

3억 1,000만 년에서 6억 8,500만 년 진화 거리의 종 간 전이와 20–60 μm 멀티모달 시너지를 종합하면 실용적인 모델 적용 조건(operating regime) 지침이 정리됩니다(**표20-2**). 종 분기, 조직 niche, 멀티오믹스 어댑터, 온톨로지 텍스트처럼 고정 특성 가정이 깨지는 영역에서는 모달리티 적합 파운데이션 모델이 분명한 우위를 확보하지만 PCA, L1 로지스틱 회귀, pseudobulk, GLUE, scVI는 여전히 필수 기준 모델로 남습니다.

**표 20-2. 고전 기준 모델과 모달리티 적합 단일세포 파운데이션 모델을 대비한 모델 적용 조건 선택 지침.**

| 모델 적용 조건 | 필수 기준 모델 | 검증된 파운데이션 모델 우위 | 실패 조건 / 주의점 | 핵심 근거 |
|---|---|---|---|---|
| 종 내 주석 | PCA, L1 LR, scVI, scTab | 질환에 따른 분포 변화(disease shift) 안정성(scGPT MS 0.859 대 L1 LR 0.812) | Tabula Muris 폐 PCA(0.945)가 모든 scFM(0.839–0.902) 능가 | [Cupaioli & Merelli 2026](https://doi.org/10.64898/2026.11.03.763968) (preprint); 19장 |
| 종 간 전이(포유류에서 원거리 후생동물로) | Ortholog, SAMap, CellTypist | Nicheformer 0.980 대 CellTypist 0.684; TF-Metazoa 0.778 대 UCE 0.701; 310 Myr 0.448 | ESM-2/3의 ncRNA 배제(*MALAT1*, *XIST*); 배치 분리 지속 | [Rosen et al. 2024](https://doi.org/10.1038/s41592-024-02191-z); [Pearce et al. 2026](https://doi.org/10.1126/science.aec8514) |
| 조절 및 염색질 추론 | GENIE3, Seurat WNN, MultiVI | scPRINT Omnipath +67%(1×A40); CLM-X ARI 0.718 대 MultiVI 0.540 | 정답 기반 헤드 선택과 사전학습 중복 위험 | [Fu et al. 2025](https://doi.org/10.1038/s41586-024-08391-z); [Kalfon et al. 2025](https://doi.org/10.1038/s41467-025-58699-1); [Li et al. 2026](https://doi.org/10.64898/2026.02.17.704943) (preprint) |
| 공간 niche 및 단백질체 | PCA, scVI, Harmony, Cellpose | 1% 공간 데이터가 3배 규모의 해리 데이터 능가; Novae 600만 세포 수 초; TERRA NMI 1위; VirTues CODEX 0.691 | CosMx 간 및 50% dropout에서 Nicheformer 열세 | [Tejada-Lapuerta et al. 2025](https://doi.org/10.1038/s41592-025-02814-z); [Blampey et al. 2025](https://doi.org/10.1038/s41592-025-02899-6); [Wenckstern et al. 2026](https://doi.org/10.1038/s41586-026-10884-y) |
| 멀티모달 및 멀티오믹스 융합 | 단일모달 GEX/IMG, GLUE, Seurat4 | 20–60 μm 흉선 SIS +0.142(DCCA); 생쥐 UCE-scVI 어댑터 +65% | 폐 조직의 유전자 발현(GEX) 회귀에서 10/10 기법 음의 SIS(−0.017에서 −0.126) | [Richter et al. 2026](https://doi.org/10.1038/s42256-026-01328-3); [Wang et al. 2026](https://doi.org/10.1038/s41467-026-72570-x) |
| 온톨로지 및 문헌 질의 | GenePT(텍스트 단독) | LangCell PBMC10K F1 89.6%; CellWhisperer 177개 세포 유형 AUROC 0.91 | MS에서 GenePT 0.38–0.49 급락; LLM 환각 위험 | [Chen & Zou 2024](https://doi.org/10.1038/s41551-024-01284-6); [Zhao et al. 2024](https://doi.org/10.48550/arxiv.2405.06708) (preprint); [Schaefer et al. 2025](https://doi.org/10.1038/s41587-025-02857-9) |
| 조직 및 환자 집계 | 공여자 pseudobulk, MultiMIL | PaSCient COVID-19 wF1 0.789 대 pseudobulk 0.448; TissueFormer >60%(`N = 64`) | 100만 세포 초과 시 처음부터 학습한 모델과 동등; pseudobulk > SCimilarity | [Benjamin & Zador 2026](https://doi.org/10.1186/s12859-026-06490-4); [Liu et al. 2026](https://doi.org/10.1016/j.cels.2026.101570) |

종, 조절 DNA와 염색질 사전지식, 20–60 μm niche, paired 멀티오믹스, 환자 코호트로 세포 표현을 확장하더라도 모든 단일세포 측정은 여전히 파괴적이거나 고정된 정적 스냅샷에 머무릅니다. 정적 임베딩만으로는 세포 집단이 시간에 따라 어떻게 전이하는지 또는 학습에 포함되지 않은 유전적, 화학적 개입에 어떻게 반응하는지 예측할 수 없습니다. 21장은 생성형 세포 상태 다양체(generative cell-state manifold), 최적수송, 연속 세포 동역학(continuous cellular dynamics), 개입 기반 perturbation 아키텍처(interventional perturbation architecture)를 통해 이 정적 표현과 예측 간 간극(static-to-predictive gap)을 파고듭니다.
