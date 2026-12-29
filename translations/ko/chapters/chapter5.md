# 5장. 유전변이와 유전체 기술

인간 genome에서는 대략 410만에서 500만 개 위치가 GRCh38 reference assembly(참조 유전체 조립 서열)와 다르며 혈연관계가 없는 임의의 두 사람 사이에도 비슷한 수의 차이가 존재합니다([The 1000 Genomes Project Consortium 2015](https://doi.org/10.1038/nature15393), [Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). 한 쪽에 유전변이(variant) 50개씩 인쇄하면 이 차이는 대략 82,000쪽에 달해 사람 키보다 높이 쌓입니다(**그림5-1a**). 그 방대한 묶음 어딘가에 조기 발병 심장 질환이나 약물 이상 반응 또는 쓴맛 민감성을 설명하는 단일 염기 변화가 숨어 있을 수 있습니다. 많은 형질과 질환은 여러 locus(genome상의 특정 위치 또는 영역)에 걸친 유전변이들의 조합에서 비롯됩니다. 두 allele(특정 locus에서 관찰되는 서로 다른 DNA 서열 형태)은 각각 단독으로는 무해하더라도 함께 존재할 때 생물학적 경로의 기능을 교란할 수 있으며 common allele이라도 특정 환경적 노출이 있을 때만 임상 효과를 나타낼 수 있습니다. 인류 역사의 대부분 동안 가계도와 쌍둥이 연구가 유전력(heritability)을 입증했음에도 이 분자 수준의 변이 목록은 직접 읽어 낼 수 없었습니다. 고처리량 시퀀싱(high-throughput sequencing)이 꾸준히 낮아지는 비용으로 며칠 만에 전체 genome을 직접 관찰할 수 있게 열면서 인간 유전학의 핵심 과제는 DNA를 읽는 일에서 수백만 개의 후보 서열 차이를 탐색하고 해석하는 일로 바뀌었습니다.

![높이 쌓인 종이 옆에 선 사람과 확대한 한 쪽, 1,000칸 가운데 15칸에 색을 칠한 격자](../assets/figures/ch05_fig01_pages_of_variants.png)

**그림 5-1. 종이에 인쇄한 한 사람의 유전변이.** (a) 유전변이 410만 개를 인쇄한 목록과 키 1.7 m인 사람입니다. 종이 한 장의 두께는 0.1 mm이고 한 면에만 인쇄했습니다. 어느 한 쪽의 한 줄(빨간색)이 질환을 설명할 수 있습니다. (b) 인간 genome에서 코딩 서열(초록색)이 차지하는 몫입니다. 한 칸은 변이가 아니라 염기의 0.1%를 나타냅니다.

---

## 유전체 해석의 과제

인간 유전변이를 유전체 규모에서 해석할 때는 변이의 방대한 규모, 비코딩 영역의 비중, 생물학적 맥락, 제한된 실험 처리량이라는 네 가지 병목이 겹쳐 작용합니다. 코딩과 비코딩 DNA를 아우르는 30× 깊이의 고커버리지(high-coverage) **전장 유전체 시퀀싱**(whole-genome sequencing, WGS)은 한 사람당 대략 470만에서 500만 개의 소규모 변이를 검출합니다. 여기에는 약 420만 개의 **single-nucleotide variant**(SNV, DNA 염기 하나가 다른 염기로 치환된 변이)와 50만–70만 개의 1–50 bp 길이 작은 삽입 및 결실(**indel**)이 포함되며 50 bp보다 긴 **structural variant**(SV, 50 bp를 초과하는 대규모 염색체 구조 변화)도 수천에서 수만 개에 이릅니다([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004), [Gustafson et al. 2024](https://doi.org/10.1101/gr.279273.124)). 변이 400만 개를 쉬지 않고 1분에 하나씩 검토하더라도 환자 한 명당 7년 넘게 걸립니다. 오늘날 임상 및 바이오뱅크 프로그램은 해마다 수십만 명의 genome을 시퀀싱하므로 전체 genome을 수작업으로 검토하는 일은 불가능합니다. 단백질 코딩 서열(protein-coding sequence, CDS)은 통상 인간 genome의 약 1.5%에 불과하며 엄밀한 코딩 서열은 대략 1.1–1.2%, 5′ 및 3′ 비번역 영역(untranslated region, UTR)을 포함한 전체 엑손은 2.5–3%입니다(**그림5-1b**). 나머지 약 98.5%는 조직별로 유전자 발현(gene output)을 조절하는 프로모터(promoter), 원위 인핸서(enhancer), 사일런서(silencer), 인슐레이터(insulator), 스플라이싱(splicing) 신호가 밀집한 비코딩(non-coding) DNA로 이루어집니다. 똑같은 조절 염기라도 배아 뉴런에서는 활성 상태를 유지하는 반면 성인 간세포에서는 빽빽이 응축되어 침묵할 수 있으며 표현형(phenotype) 효과 역시 발생 시기나 생리적 신호 또는 한 변이의 표현형 영향이 다른 locus의 allele에 따라 달라지는 비가산적 상호작용(non-additive interaction)인 **epistasis**에 좌우될 수 있습니다. 표준 단일 변이 임상 필터는 설계상 epistasis를 보이는 변이 쌍을 놓치게 되며 머신러닝(machine learning) 모델도 환자 코호트에서 직접 고차 상호작용(higher-order interaction)을 탐지하려면 변이 조합에 따른 데이터 희소성(data sparsity)에 부딪힙니다. CRISPR 유전자 편집, 세포 표현형 분석(cellular phenotyping), 동물 모델링을 통한 가장 신뢰도 높은 기능 검증은 변이 하나당 수주에서 수개월과 수천에서 수만 달러의 비용이 들며 여러 변이를 동시에 평가하는 고처리량 multiplex assay도 제한된 세포주와 실험용으로 설계된 유전적 construct에서만 변이당 검증 비용을 낮출 수 있습니다. 따라서 계산 기반 우선순위 설정(computational prioritization)은 관찰된 수백만 개의 서열 차이와 실험실이나 병원이 직접 검증할 수 있는 소수의 후보 변이 사이를 잇는 다리가 되며 물리적 변이 유형, 최신 시퀀싱 플랫폼과 pangenome 참조, 비코딩 조절 분석법, 표준화된 미국 의학유전학 및 유전체학회와 분자병리학회(American College of Medical Genetics and Genomics / Association for Molecular Pathology, ACMG/AMP) 임상 분류를 하나로 연결합니다.

---

## 인간 DNA에서 관찰되는 유전변이의 유형

### Single-Nucleotide Variant (SNV)

Single-nucleotide variant는 reference genome(참조 유전체)을 기준으로 DNA 염기 하나가 다른 염기로 바뀐 변이입니다(예: `...ATCG[A]GTCC...` → `...ATCG[G]GTCC...`의 `A>G` 치환). SNV는 전체 인간 서열 변이의 약 85%를 차지하며 개인 genome 하나에는 유전적 계통(genetic ancestry)과 시퀀싱 커버리지(coverage)에 따라 대략 350만에서 430만 개의 SNV 위치가 있습니다([The 1000 Genomes Project Consortium 2015](https://doi.org/10.1038/nature15393), [Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). 대부분의 SNV는 부모로부터 생식세포 계열(germline)을 통해 유전됩니다. 하지만 일부는 부모의 생식세포나 초기 배아 발생 과정에서 *de novo* mutation(부모로부터 유전되지 않고 새롭게 발생한 mutation)으로 발생합니다. 30× WGS 커버리지로 시퀀싱한 전형적인 genome에서 단백질 코딩 엑손(protein-coding exon) 안에 있는 변이는 대략 22,700에서 25,000개입니다. 종류별로 보면 확장된 1000 Genomes 코호트에서는 missense SNV 약 10,625개, synonymous SNV 약 11,956개, 종결 코돈 생성(stop-gain) SNV 약 76개가 보고되었습니다([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). 또 다른 자료인 gnomAD v4에서는 exome당 synonymous 약 13,507개, missense 약 11,289개, predicted loss-of-function(pLoF, 단백질 기능이 소실될 것으로 예측되는) 변이 약 204개가 관찰됩니다([Guez et al. 2026](https://doi.org/10.64898/2026.03.23.26349081)). 전장 엑솜 시퀀싱(whole-exome sequencing, WES)에서는 이보다 많은 약 40,000–50,000개가 보고되기도 합니다. 코딩 엑손 SNV와 함께 인접 인트론 염기, UTR, 작은 indel까지 포함해 capture 대상 영역에서 검출된 변이를 모두 센 값이기 때문입니다.

코딩 서열 안에서 SNV의 결과는 바뀐 코돈이 무엇을 암호화하는지에 따라 달라집니다. **Synonymous variant**는 코돈을 바꾸더라도 유전 암호의 축퇴성(degeneracy, 중복성) 때문에 암호화된 아미노산은 바꾸지 않습니다(예: `GAA` → `GAG` 모두 글루탐산을 암호화). 따라서 스플라이싱 motif(특정 생물학적 기능이나 분자 결합과 관련된 특징적인 서열 패턴)나 codon usage(코돈 사용 양상) 또는 mRNA 안정성을 손상시키지 않는 한 대체로 중립적입니다. **Missense variant**는 한 아미노산을 다른 아미노산으로 바꿉니다(예: 글루탐산을 암호화하는 `GAA`가 라이신을 암호화하는 `AAA`로 변화). 그 결과는 두 아미노산의 화학적 차이, 단백질 도메인 내 위치, 진화적 보존성(evolutionary conservation)에 따라 비병원성(benign)에서 중증까지 다양합니다. **Nonsense variant**는 아미노산 코돈을 조기 종결 코돈(premature termination codon)으로 바꿉니다(예: 트립토판 코돈 `TGG`가 종결 코돈 `TGA`로 변화). 이 변화는 흔히 nonsense-mediated mRNA decay(조기 종결 코돈을 포함한 mRNA의 분해 기전)를 유발하거나 절단되어 기능을 잃은 단백질을 만듭니다(**그림5-2**). 코딩 엑손 바깥의 SNV도 전사인자(transcription factor, TF) 결합 motif(binding motif), canonical 또는 cryptic splice junction(정형적 또는 비정형적 스플라이스 접합부), RNA 2차 구조(RNA secondary structure), 장거리 인핸서 활성을 바꿀 수 있습니다.

### 작은 삽입 및 결실(Indel)

1 bp에서 50 bp 사이의 삽입 및 결실인 indel(예: 2-bp 결실 `...ATCGAA[GT]CCTA...` → `...ATCGAA[--]CCTA...`)은 인간의 소규모 변이 가운데 약 12–15%를 차지하며 고커버리지 genome당 약 50만에서 70만 건이 검출됩니다([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). Indel은 동일 염기 반복 서열(homopolymer)과 짧은 tandem repeat(동일한 서열 단위가 연달아 반복되는 배열) 내부의 복제 미끄러짐(replication slippage)으로 자주 발생합니다. 고커버리지 30× WGS는 초기 저커버리지 시퀀싱보다 거의 1.5배 더 많은 indel을 검출합니다([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). 단백질 코딩 영역에서는 indel 길이가 해독틀(reading frame)의 보존 여부를 결정합니다. **프레임시프트 indel**(frameshift indel)은 길이가 3뉴클레오타이드의 배수가 아니어서 하류의 모든 코돈을 어긋난 해독틀로 밀어 버리며 거의 항상 조기 종결 코돈을 도입해 loss-of-function(LoF, 유전자의 정상 기능이 사라지는 현상)을 일으킵니다(**그림5-2**). in-frame indel(해독틀이 유지되는 indel)은 길이가 3의 배수여서 하류 코돈을 어긋나게 하지 않고 하나 이상의 아미노산을 삽입하거나 제거하며 임상적 영향은 구조적 맥락에 따라 중립적 다형성(neutral polymorphism)에서 심각한 LoF까지 다양합니다. 비코딩 조절 영역 내부의 작은 indel은 전사인자 결합 motif를 새로 만들거나 없애고 협동 결합 부위(cooperative binding site) 사이의 DNA 나선상 결합 부위 간 간격을 바꾸며 국소 DNA 형태(local DNA shape)와 뉴클레오솜 배치(nucleosome positioning)를 변화시킬 수 있습니다. 반복 서열이 풍부한 유전체 영역에서는 시퀀싱과 매핑 모호성이 커지므로 숏리드(short-read) 파이프라인에서 indel은 역사적으로 SNV보다 높은 오류율을 보였습니다.

![코돈을 표시한 18염기 코딩 서열의 여섯 형태와 각각에서 만들어지는 단백질](../assets/figures/ch05_fig02_codons_and_proteins.png)

**그림 5-2. 코딩 서열의 작은 변화와 그 결과로 생기는 단백질.** 괄호는 리보솜이 읽는 코돈입니다. 빨간색은 바뀐 염기, 바뀐 아미노산, 종결을 나타냅니다. 점선 칸은 결실된 염기입니다. 염기 세 개를 잃으면 아미노산 하나가 빠집니다. 두 개를 잃으면 뒤따르는 코돈이 모두 밀리고 곧 종결 코돈(`TAA`)이 나타납니다. 서열은 예시입니다.

### Structural Variant와 Copy-Number Variant

Structural variant는 수십 염기에서 수 메가염기 규모의 염색체 재배열에 이르기까지 50 bp보다 긴 genome 변형을 아우릅니다(**그림5-3a**, **표5-1**). SV는 변이 사건 수로는 전체의 1% 미만이지만 인간 genome 하나에서 SV로 변화하는 서열 길이는 대략 18–20 Mb에 달해 약 420만 개 SNV 전체를 합친 것보다 4–5배 더 많은 염기쌍에 영향을 미칩니다([Sudmant et al. 2015](https://doi.org/10.1038/nature15394); **그림5-3b**). genome당 관찰되는 SV 수는 시퀀싱 기술에 크게 좌우됩니다. 저커버리지 1000 Genomes Phase 3 숏리드 자료는 개인당 대략 2,100–2,500개의 SV를 검출했으나([Sudmant et al. 2015](https://doi.org/10.1038/nature15394)) 고커버리지 30× 숏리드 WGS는 검출 수를 1000 Genomes에서 약 9,679개([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)), UK Biobank genome 490,640개에서 13,102개로 끌어올렸으며([UK Biobank Whole-Genome Sequencing Consortium 2025](https://doi.org/10.1038/s41586-025-09272-9)) 롱리드(long-read) WGS는 genome당 평균 24,543개(범위 20,068–28,734개)의 SV를 규명합니다([Gustafson et al. 2024](https://doi.org/10.1101/gr.279273.124); **그림5-3c**). DNA copy number와 gene dosage(유전자 카피 수에 따른 기능적 유전자 산물의 양)를 변화시키는 50 bp 초과의 불균형 결실과 중복인 **copy-number variant**(CNV)는 SV의 핵심 부분집합을 이룹니다. 결실은 유전체 분절을 제거해 전체 유전자나 조절 요소가 분포하는 유전체 영역(regulatory landscape)을 통째로 없앨 수 있습니다. 대표 사례인 디조지 증후군(DiGeorge syndrome)의 반복적으로 관찰되는 2.5–3 Mb 22q11.2 결실(LCR22A–D)은 단백질 코딩 유전자 약 45개(비코딩 RNA와 위유전자[pseudogene]를 포함하면 총 약 90개 유전자)를 아우릅니다. 중복은 샤르코-마리-투스 신경병증 1A형(Charcot-Marie-Tooth neuropathy type 1A)을 유발하는 *PMP22* 중복처럼 gene dosage를 증가시킵니다. 나머지 비CNV SV에는 이동성 유전 요소(mobile element) 및 신규 서열 삽입, tandem repeat expansion(반복 서열 확장으로 결실 및 중복과 함께 롱리드 SV 검출의 약 절반을 차지), 그리고 균형 재배열(balanced rearrangement)이 포함됩니다. 균형 재배열에는 분절의 방향을 뒤집는 inversion과 만성 골수성 백혈병의 t(9;22) *BCR-ABL* 융합처럼 염색체 간에 물질을 교환하는 translocation이 있습니다. 균형 재배열은 유전자 카피 수를 바꾸지 않더라도 절단점(breakpoint)이 코딩 서열을 절단하거나 위상 도메인(topological domain) 경계를 가로질러 온전한 유전자를 인핸서로부터 떼어 놓을 수 있습니다(**표5-1**).

**표 5-1. 길이, genome당 변이 수 및 분자 기전에 따른 인간 유전변이 유형.**

| 변이 유형 | 전형적 길이 | genome당 개수 (30× WGS) | genome당 염기쌍 영향 범위 | 주요 분자 기전 |
|---|---|---|---|---|
| SNV | 1 bp | ~3.5–4.3M (코딩 ~22.7k–25k) | ~4 Mb | Synonymous, missense, nonsense, 스플라이싱, 조절 motif 변화 |
| Indel | 1–50 bp | ~500k–700k | ~1–2 Mb | 프레임시프트 또는 in-frame 코딩 변화, motif 간격 훼손 |
| SV: CNV (결실, 중복) | >50 bp에서 >10 Mb | SV의 부분집합 (롱리드 WGS에서 ~12k) | ~18–20 Mb의 주요 비중 | gene dosage 감소 또는 증가, 전체 유전자 또는 인핸서 결실 |
| SV: 삽입 및 tandem repeat | >50 bp에서 >100 kb | SV의 부분집합 (롱리드 WGS에서 ~12k) | ~18–20 Mb의 나머지 비중 | 이동성 유전 요소 삽입, 반복 확장 (*HTT*, *FMR1*, *RFC1*) |
| SV: 균형 재배열 (inversion, translocation) | >50 bp에서 염색체 팔 전체 | genome당 수백 건 (롱리드) | 순손실 없는 재배열 | 절단점에 의한 유전자 기능 교란, enhancer hijacking 또는 단절 |

![재배열된 염색체 조각, 변이 수와 염기 수를 나눈 막대, 네 자료의 genome당 SV 수](../assets/figures/ch05_fig03_structural_variants.png)

**그림 5-3. 수는 적지만 많은 염기를 바꾸는 structural variant.** (a) 염색체 조각과 바뀐 부분(산호색)입니다. 화살 모양은 방향을 나타냅니다. (b) genome 하나에서 각 변이 종류가 변이 수와 바뀐 염기 수에서 차지하는 몫입니다. SV는 변이 수의 1% 미만이어서 위 막대의 오른쪽 끝에 가는 선으로 보입니다. 18–20 Mb는 저커버리지 숏리드 자료에서 얻은 값입니다. (c) 네 자료에서 genome마다 찾은 SV의 수입니다. 롱리드 값은 평균이며 범위는 20,068–28,734개입니다.

### Allele 빈도와 정화 선택

집단 **allele 빈도**(allele frequency, AF)는 한 집단의 염색체 가운데 특정 allele을 보유한 염색체의 비율을 뜻하며 기능적 제약(functional constraint)을 알려 주는 가장 강력한 통계 지표 가운데 하나입니다. 생존이나 생식 적합도(reproductive fitness)를 떨어뜨리는 유전변이는 세대를 거치며 정화 선택(purifying selection)에 의해 제거되어 일반 집단에서 낮은 빈도에 머무는 반면 중립적이거나 약간 유리한 allele은 유전적 부동(genetic drift)을 통해 높은 빈도에 도달할 수 있습니다([Shendure & Akey 2015](https://doi.org/10.1126/science.aaa9119)). 흔한 변이(집단 내 상대적으로 빈도가 낮은 allele의 비율인 minor allele frequency, MAF >1%)는 수백만 명에게 나타나며 대부분 비병원성(benign)이지만 예외도 존재합니다. 예를 들어 *APOE* ε4 allele(전 세계 빈도 약 15%)은 후기 발병 알츠하이머병 위험을 높이며 sickle cell allele(*HBB* p.Glu6Val)은 중증 말라리아에 대한 균형 선택(balancing selection)으로 유지됩니다. 저빈도 변이(low-frequency variant, 0.1–1%)에는 중립적 다형성과 효과 크기가 비교적 작은 risk allele이 섞여 있으며 희귀(<0.1%) 및 초희귀(<0.01%) 변이에서는 멘델 유전 질환을 일으키는 병원성 allele의 강한 enrichment(상대적으로 높은 출현 비율)가 관찰됩니다. 양쪽 친부모에게는 없고 자손에게서만 새로 나타나는 germline mutation인 *de novo* **variant**는 신생아 genome당 대략 70건(SNV 약 65건, indel 약 5건; [Karczewski et al. 2020](https://doi.org/10.1038/s41586-020-2308-7)) 발생하며 이전 세대의 정화 선택을 거치지 않았기 때문에 중증 조기 발병 발달 장애의 핵심 후보가 됩니다. 그럼에도 빈도 필터링에는 두 가지 필수 주의점이 따릅니다. 첫째, 최근의 급격한 인구 증가가 새로운 중립 mutation을 끊임없이 유입시키므로 희귀 변이 대부분도 여전히 비병원성입니다. 둘째, 집단 데이터베이스는 전 세계의 유전적 다양성을 고르게 반영해야 합니다. *All of Us* 연구 프로그램에서 임상 수준의 품질로 시퀀싱된 genome 245,388개(비유럽 genetic ancestry 51.1%)를 분석한 결과 10억 개 이상의 변이가 발견되었으며 그중 이전에 보고되지 않았던 allele이 2억 7,500만 개를 넘었습니다(비코딩 2억 7,210만 개, 코딩 390만 개; [All of Us Research Program Genomics Investigators 2024](https://doi.org/10.1038/s41586-023-06957-x)). 유럽계에 치우친 참조 코호트에서 0.01% 빈도로 보이는 allele이 충분히 반영되지 않은 genetic ancestry 집단에서는 2% 빈도에 이를 수 있어 임상 해석이 희귀 병원성 후보에서 흔한 비병원성 다형성으로 뒤바뀝니다.

아래의 allele 빈도 스펙트럼(allele frequency spectrum)은 정화 선택이 인간 유전변이를 어떻게 희귀 구간에 집중시키는지 그리고 아프리카, 유럽, 동아시아 다양성 분포에서 MAF 임계값이 어떻게 작동하는지 보여 줍니다.

<iframe src="../assets/interactive/ch05-allele-frequency.html" title="집단별 allele 빈도 스펙트럼과 MAF 임계값 필터 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:618px;margin:1.5em 0 1em;border:0">

![MAF 필터 임계값을 조절하며 AFR, EUR, EAS 집단의 로그 척도 MAF 스펙트럼을 비교하는 인터랙티브 그래프](../assets/interactive/ch05-allele-frequency.png)

</iframe>

MAF 임계값을 `5.0%`에서 `0.01%`까지 엄격하게 낮추면 흔한 다형성 필터링으로 후보 목록이 크게 줄어들면서도 아프리카계 genome은 더 풍부한 희귀 변이 다양성을 유지합니다(genome당 약 490만 개 변이 대 유럽 및 동아시아 코호트의 약 410만 개).

---

## 유전체 시퀀싱 기술과 참조 조립 서열

### 마이크로어레이, Exome, 전장 유전체 및 Pangenome 참조

한 사람의 유전체에서 단백질을 암호화하는 영역에 어떤 변이가 있는지 알아봅시다. DNA 마이크로어레이(DNA microarray)는 선택한 위치만 확인합니다(**표5-2**). 전장 엑솜 시퀀싱(whole-exome sequencing, WES)은 주로 단백질을 암호화하는 엑손을 읽습니다. 전장 유전체 시퀀싱(whole-genome sequencing, WGS)은 비코딩 서열도 조사합니다(**그림5-4a**). UK 바이오뱅크(UK Biobank) 참가자 460,552명에게 WES와 WGS를 모두 적용한 연구가 있습니다. 두 방법 중 하나라도 검출한 코딩 변이는 모두 12,300,646개였습니다. WES는 이 중 94.28%를 찾았고 WGS는 99.40%를 찾았습니다. 두 방법이 모두 놓친 변이는 이 목록에 들어가지 않습니다. 같은 방식으로 계산하면 WES로 찾은 비율은 5′ 비번역 영역(untranslated region, UTR)에서 38.62%, 3′ UTR에서 24.78%였습니다([UK Biobank Whole-Genome Sequencing Consortium 2025](https://doi.org/10.1038/s41586-025-09272-9), **그림5-4b**). WGS read(시퀀싱을 통해 얻은 개별 DNA 서열 단편) 해석은 reference genome 자체에도 크게 의존하며 UCSC Genome Browser 같은 공개 브라우저에서 조립 서열을 비교해 볼 수 있습니다. 널리 쓰이는 선형 조립 서열(linear assembly) GRCh38은 약 3.09 Gb 길이이지만 여전히 약 151 Mb의 N으로 표시된 미해결 서열 구간(N-gap, 조립 서열의 약 4.9%)을 포함하며 동원체 위성 서열 배열(centromeric satellite array), acrocentric chromosome(첨단동원체 염색체)의 단완, 분절 중복(segmental duplication)에 집중된 약 8%의 염기가 미해결 또는 잠재적 문제 구간에 놓여 있습니다(**그림5-5a**). 2022년에 T2T 연구팀은 CHM13으로부터 상염색체 22개와 X 염색체를 틈 없이 조립했습니다([Nurk et al. 2022](https://doi.org/10.1126/science.abj6987)). 처음 조립본에는 Y 염색체가 없었습니다. 이후 연구진은 HG002에서 완성한 Y 염색체 서열을 CHM13 조립본(assembly)과 결합했습니다([Rhie et al. 2023](https://doi.org/10.1038/s41586-023-06457-y)). 여러 사람의 서열을 함께 나타내는 pangenome은 한 유전자 자리에 여러 경로를 담습니다. 선형 참조 유전체(linear reference)에 없는 삽입을 가로지르는 리드(read)는 그 삽입을 포함한 다른 경로를 따라 정렬될 수 있습니다(**그림5-5b**). Human Pangenome Reference Consortium(HPRC)의 비교에서 그래프를 쓰면 GRCh38을 썼을 때보다 소규모 변이 검출 오류를 34% 줄였고 한쪽 염색체에 함께 있는 allele의 조합인 haplotype당 structural variant(SV)를 104% 더 많이 검출했습니다([Liao et al. 2023](https://doi.org/10.1038/s41586-023-05896-x), [Taylor et al. 2024](https://doi.org/10.1146/annurev-genom-021623-081639)). 시료 NA12878을 쓴 별도의 숏리드 벤치마크에서는 그래프로 바꾸면 일부 도구에서만 SV 검출 성능이 높아졌습니다([Guo et al. 2026a](https://doi.org/10.1186/s13059-026-04219-3)). 검출 건수는 도구가 보고한 변이의 수입니다. 정확도를 평가하려면 보고한 변이 중 실제로 존재하는 비율과 이미 확인된 변이 중 도구가 찾아낸 비율을 따로 살펴봅니다.

![변이 일곱 개가 있는 유전자 위의 어레이 탐침, 엑솜 리드, 전장 유전체 리드와 두 시퀀싱이 찾은 변이의 비율](../assets/figures/ch05_fig04_three_assays.png)

**그림 5-4. 어레이, 엑솜, 전장 유전체 시퀀싱이 읽는 범위.** (a) 변이 일곱 개(빨간색)가 있는 유전자입니다. 어레이는 탐침이 있는 위치만 검사합니다. 엑솜 리드는 코딩 엑손에 모입니다. 전장 유전체 리드는 구간 전체를 덮습니다. 리드는 시뮬레이션입니다. (b) 채운 높이는 같은 영역에서 두 방법 중 하나라도 찾은 변이 가운데 해당 방법이 찾은 비율입니다. 460,552명을 비교한 결과입니다.

![틈을 표시한 두 조립 서열의 길이와 선형 참조 및 그래프에 정렬한 리드](../assets/figures/ch05_fig05_reference_genomes.png)

**그림 5-5. 틈이 없는 참조 서열과 갈라지는 참조 서열.** (a) 두 조립 서열의 길이입니다. GRCh38의 미해결 틈(흰색)은 끝에 모아 그렸습니다. T2T-CHM13은 3.055 Gb이고 HG002의 Y 염색체를 더하면 3.117 Gb입니다. (b) 삽입이 있는 리드입니다. 삽입이 없는 선형 참조에서는 리드의 끝부분이 정렬되지 않습니다. 그래프에는 삽입을 포함한 경로가 있습니다.

**표 5-2. 유전체 시퀀싱 및 유전형 분석 플랫폼 비교.**

| 분석법 | 주요 대상 | 측정하는 정보 | 강점 | 한계 |
|---|---|---|---|---|
| DNA 마이크로어레이 | 미리 고른 위치 | 프로브에 대응하는 위치의 유전형 | 많은 시료를 같은 위치에서 비교 | rare allele도 포함할 수 있으나 프로브가 없는 위치는 직접 측정하지 못함 |
| 전장 엑솜 시퀀싱(WES) | 주로 코딩 엑손 | 포획한 DNA 단편의 서열 | 표적 엑손을 깊게 읽음 | 일부 엑손은 충분히 읽히지 않으며 원거리 조절 영역은 대부분 표적에서 벗어남 |
| 숏리드 WGS | 코딩 및 비코딩 영역 | 유전체 곳곳에서 얻은 짧은 DNA 서열 | 엑손 밖의 소규모 변이도 검출 | 반복 구간의 리드가 여러 위치에 매핑될 수 있음 |
| 롱리드 WGS | 코딩 및 비코딩 영역 | 개별 DNA 분자에서 길게 읽은 서열 | 반복 구간을 가로질러 읽고 같은 분자에 있는 allele을 확인할 수 있음 | 반복 구간이 아주 길면 롱리드도 구간 안에서 끝날 수 있음 |

### 숏리드와 롱리드 시퀀싱 플랫폼

합성에 의한 시퀀싱(sequencing by synthesis, SBS) 기반 숏리드 시퀀싱(short-read sequencing, Illumina가 주도하며 Element AVITI와 Ultima 같은 플랫폼이 합류)은 가장 낮은 염기당 비용으로 99.9%를 넘는 염기당 정확도의 150–300 bp read를 수십억 개 생성합니다. 주된 한계는 read 길이입니다. 반복 서열이나 분절 중복 또는 구조적 삽입이 300 bp를 넘어가면 단일 숏리드가 양쪽의 고유 서열에 유일하게 매핑되기 어려워지므로 SV 검출, 반복 확장 길이 측정, 모계 및 부계 haplotype 간 변이 phasing이 어려워집니다. 롱리드 시퀀싱(long-read sequencing) 단일 분자 플랫폼은 이 길이 장벽을 직접 넘어 숏리드 변이 검출 프로그램(variant caller)이 놓치는 복잡한 중첩 구조 재배열을 규명하며([Sedlazeck et al. 2018](https://doi.org/10.1038/s41592-018-0001-7)) 2019년 이후 과거의 정확도 격차도 해소했습니다. PacBio High-Fidelity(HiFi) circular consensus sequencing(CCS)은 10–25 kb 길이의 DNA 단편을 여러 번 반복 판독해 약 99.8–99.9% 정확도(평균 Q27, 중앙값 Q30; [Wenger et al. 2019](https://doi.org/10.1038/s41587-019-0217-9))에 도달하며 잔여 오류는 주로 동일 염기 반복 서열에 집중됩니다. 특히 PacBio HiFi는 DNA 중합효소의 반응 동역학적 signature(펄스 간격[interpulse duration, IPD]과 펄스 폭[pulse width, PW])만으로 DNA에 원래 존재하는 5-메틸사이토신(5-methylcytosine, 5mC; 특히 CpG 맥락의 5mCpG) 후성유전 변형(epigenetic modification)을 직접 탐지해 0.97 AUROC(area under the receiver operating characteristic curve)를 달성하며 bisulfite conversion(아황산수소염 처리에 의한 염기 전환)으로는 접근하기 어려운 반복 영역 내부에서도 phasing이 구분된 allele 특이적 메틸화(allele-specific methylation)를 측정합니다([Ni et al. 2023](https://doi.org/10.1038/s41467-023-39784-9)). Oxford Nanopore Technologies(ONT)는 단백질 나노포어를 통과하는 native DNA 분자의 이온 전류(ionic current) 변화를 측정해 실시간 휴대형 시퀀싱과 4 Mb를 넘는 ultra-long read(초장 read, 전체 길이의 50% 이상을 구성하는 read 길이 기준값인 전형적 N50 50–100 kb)를 구현합니다. R10.4.1 nanopore chemistry의 도입으로 ONT Simplex 정확도는 99%(>Q20)를 넘어섰으며 분자의 상보적 두 가닥(complementary strand)을 모두 읽는 ONT Duplex read는 중앙값 Q30(약 99.9%)에 도달해 PacBio HiFi에 필적하며 ONT 단독으로 Q50(>99.999% 컨센서스 정확도) 이상의 이배체 인간 genome 조립을 가능하게 합니다([Koren et al. 2024](https://doi.org/10.1101/gr.279334.124)). 두 롱리드 기술 모두 서열과 함께 5mC 메틸화 상태를 직접 검출하고 숏리드 WGS 대비 SV 검출 수를 두 배로 높이며(genome당 약 24,543개 SV; [Gustafson et al. 2024](https://doi.org/10.1101/gr.279273.124)) 전장 유전체 tandem repeat 유전형 분석도 가능하게 합니다. LongTR 같은 도구는 짧은 tandem repeat와 variable number tandem repeat(VNTR) 937,122개를 98.5%의 반복 서열 길이 일치율(length concordance)로 유전형 분석하여 숏리드가 흔히 길이를 과소 추정하거나 놓치는 *HTT*, *FMR1*, *RFC1*, *ATXN10*의 대규모 병원성 반복 확장을 포착합니다([Ziaei Jam et al. 2024](https://doi.org/10.1186/s13059-024-03319-2), [Gustafson et al. 2024](https://doi.org/10.1101/gr.279273.124)). 30× 깊이의 숏리드 genome 1,000개와 롱리드 genome 200개 중 하나를 고르는 고정 예산 상황을 가정해 봅시다. 숏리드 WGS는 집단 전반의 흔한 SNV와 대규모 CNV에 대한 statistical power를 극대화하는 반면 롱리드 WGS는 숏리드 코호트에서는 대부분 보이지 않는 신규 삽입, tandem repeat expansion, 균형 inversion을 포착합니다.

<iframe src="../assets/interactive/ch05-sequencing-tradeoffs.html" title="숏리드와 롱리드 장비를 비교하는 시퀀싱 플랫폼 장단점 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:627px;margin:1.5em 0 1em;border:0">

![Illumina, Element, PacBio HiFi, Oxford Nanopore 플랫폼의 read 길이 대 염기당 정확도를 비교하는 인터랙티브 버블 차트](../assets/interactive/ch05-sequencing-tradeoffs.png)

</iframe>

Illumina, Element, PacBio HiFi, Oxford Nanopore 장비 전반에서 플랫폼 선택은 대규모 코호트 SNV 발견, 약 24.5k개 SV 검출, DNA에 원래 존재하는 5mCpG 메틸화 분석, 무공백 T2T 조립 같은 연구 목적에 따라 read 길이, 염기당 정확도, 처리량, genome당 비용의 균형을 맞추는 과정입니다(**표5-2**).

<iframe src="../assets/animations/repeat-reads.html?v=2" title="반복 서열을 가로지르는 숏리드와 롱리드" loading="lazy" style="display:block;width:100%;height:585px;margin:1.5em 0 1em;border:0">

![반복 서열을 가로지르는 숏리드와 롱리드](../assets/animations/repeat-reads.png)

</iframe>

**애니메이션: read 길이가 반복 서열과 삽입의 구조를 구분하는 능력을 결정하는 이유.** 한 genome은 1,500 bp 길이의 tandem repeat를 5개의 반복 단위로 지니는 반면 reference genome은 3개의 반복 단위를 지닙니다. 반복 배열 내부에서 유래한 숏리드는 모든 반복 단위에 모호하게 매핑되지만 롱리드는 양쪽의 고유 인접 서열에 고정되어 추가 반복 단위 2개를 직접 규명합니다.

### 시퀀싱 깊이와 커버리지 균일성

각 염기를 덮는 독립 read의 평균 개수인 시퀀싱 깊이(sequencing depth) 또는 read depth는 이형접합(heterozygous) allele에 대한 민감도와 무작위 염기 판독(base calling) 오류에 대한 저항성을 결정합니다. 평균 깊이 10×에서는 이항 표본 추출(binomial sampling)로 인해 이형접합 위치에서 부모 한쪽 염색체의 read만 뽑히는 경우가 자주 발생하며 국소 깊이가 3–4×로 떨어지면 한쪽 allele만 관측되거나 alternate allele을 놓칠 위험이 10%를 넘어설 수 있습니다. 낮은 깊이에서는 진짜 rare allele을 무작위 시퀀싱 오류와 구별하기도 어렵습니다. 따라서 임상 WGS는 양쪽 allele 모두 충분한 독립 근거를 확보하고 산발적 염기 오류는 고립된 상태로 남도록 30–40×의 평균 깊이를 목표로 합니다. 주요 집단 바이오뱅크 코호트도 이전의 10–15× 설계를 대체해 같은 약 30× 표준을 채택했습니다. UK Biobank는 genome 490,640개를 평균 32.5× 커버리지로 시퀀싱해 약 15억 개의 변이를 규명했고([UK Biobank Whole-Genome Sequencing Consortium 2025](https://doi.org/10.1038/s41586-025-09272-9)) *All of Us*는 245,388개 genome을 30× 이상으로([All of Us Research Program Genomics Investigators 2024](https://doi.org/10.1038/s41586-023-06957-x)), 확장된 1000 Genomes 코호트는 34× 깊이로 시퀀싱했습니다([Byrska-Bishop et al. 2022](https://doi.org/10.1016/j.cell.2022.08.004)). 특수 설계는 깊이 스펙트럼의 양 끝에 자리합니다. 통계적 genotype imputation(직접 관측하지 못했거나 불확실한 genotype을 주변 변이 및 참조 집단의 정보를 이용해 추정하는 과정)을 위한 low-pass WGS(저심도 전장 시퀀싱)는 0.5–4× 깊이로 운영되고 표적 임상 WES는 불균일한 hybrid capture 효율을 보완하기 위해 80–100×로 실행되며 암의 체세포(somatic) 변이 및 모자이시즘(mosaicism) 연구는 낮은 allele fraction 클론을 탐지하기 위해 100× 이상으로 깊이를 높이는 반면 단일세포 DNA 시퀀싱은 세포당 0.01–1×로 희소합니다. 30× genome 안에서도 GC 함량이 높은 첫 번째 엑손, 저복잡도 반복 서열(low-complexity repeat), paralogous region(상동성이 높은 중복 유래 영역)은 5×까지 떨어질 수 있으므로 평균 깊이만으로 커버리지 균일성(coverage uniformity)과 고른 민감도가 보장되지 않으며 변이가 없다고 단정하기 전에 국소 커버리지 품질 관리가 필수입니다. 집단 연관 연구에서는 더 적은 genome을 60–100×로 깊게 읽는 것보다 더 많은 참가자를 30×로 시퀀싱할 때 훨씬 큰 statistical power를 얻는 반면 종양의 체세포 변이 분석과 모자이시즘 검출에서는 낮은 allele fraction 클론을 규명하기 위해 100× 이상의 깊이가 필요합니다.

<iframe src="../assets/animations/read-pileup.html?v=2" title="시퀀싱 깊이가 이형접합 유전변이를 드러내는 과정" loading="lazy" style="display:block;width:100%;height:591px;margin:1.5em 0 1em;border:0">

![시퀀싱 깊이가 이형접합 유전변이를 드러내는 과정](../assets/animations/read-pileup.png)

</iframe>

**애니메이션: read가 쌓이면서 하나의 이형접합 위치가 드러나는 과정.** read가 4개뿐일 때는 무작위 표본 추출이 한쪽 염색체 카피에서만 이루어져 변이를 놓칠 수 있지만 30× 깊이에 이르면 read의 약 절반이 alternate 염기를 지지하는 반면 산발적 시퀀싱 오류는 고립된 단일 read로 남습니다.

---

## 비코딩 조절 구조와 염색질 상태

### *Cis*-조절 요소와 스플라이싱 신호

인간 genome의 약 98.5%는 단백질 코딩 서열 바깥에 자리하며 흔한 질환 연관 변이는 단백질 코딩 엑손보다 비코딩 조절 DNA 내부에 압도적으로 집중되어 있습니다([Maurano et al. 2012](https://doi.org/10.1126/science.1222794)). ENCODE의 초기 전장 유전체 기능 지도([ENCODE Project Consortium 2012](https://doi.org/10.1038/nature11247))를 토대로 ENCODE Phase IV는 인간 생체 시료 1,679개에 걸쳐 chromatin accessibility(전사인자 등이 결합할 수 있도록 염색질이 열려 있는 정도), 히스톤 표지(histone mark), CTCF 결합으로 정의되는 생화학적 실험 데이터 기반 annotation 비코딩 요소인 **후보 *cis*-조절 요소**(candidate *cis*-regulatory element, cCRE) 2,373,014개를 지도화했습니다. 이는 genome의 21%를 덮는 규모로 ENCODE Phase III의 세포 및 조직 유형 503개와 cCRE 926,535개에서 크게 확장된 결과입니다([ENCODE Project Consortium 2020](https://doi.org/10.1038/s41586-020-2493-4), [Moore et al. 2026](https://doi.org/10.1038/s41586-025-09909-9)). **프로모터**(promoter)는 전사 시작 부위(transcription start site, TSS) 바로 상류(일반적으로 100–1,000 bp)에 놓여 TATA 박스, 전사 개시 요소(initiator element, Inr), CpG 섬(CpG island) 같은 핵심 motif 주위에 RNA 중합효소 II와 기초 전사인자(basal transcription factor)를 모으며 기저 전사 개시를 조절합니다. **인핸서**(enhancer)는 밀집된 전사인자 결합 부위(transcription factor binding site, TFBS)를 품고 있는 대략 50–1,500 bp 길이의 주로 원위에 위치한 *cis*-조절 요소로 세포 유형과 발생 단계에 고도로 특이적인 조합으로 작동하며 수십 킬로염기에서 때로는 1메가염기를 넘는 거리를 물리적으로 고리(loop)처럼 접혀 표적 프로모터의 전사 활성을 높입니다. 전사인자 결합 친화도(binding affinity)나 motif에서의 전사인자 협동적 결합(cooperative motif occupancy)을 변화시키는 유전변이는 이러한 조절 활성을 직접 바꿉니다([Deplancke et al. 2016](https://doi.org/10.1016/j.cell.2016.07.012)). 장거리 인핸서 perturbation(유전자나 조절 요소에 기능 변화를 일으키는 현상)은 코딩 서열을 전혀 건드리지 않고도 뚜렷한 인간 표현형을 일으킵니다. *SOX9* 상류 약 1.1–1.45 Mb에 위치한 보존된 두개안면 인핸서의 점 변이(point variant)는 하악의 *SOX9* 발현을 선택적으로 저해해 고립성 피에르 로뱅 연쇄(Pierre Robin sequence: 소하악증, 설하수, 구개열)를 유발합니다([Benko et al. 2009](https://doi.org/10.1038/ng.329)). 반대로 *SOX9* 코딩 mutation이나 더 가까운 상류(약 50–930 kb)의 translocation 및 결실은 전신 골격 기형을 동반하는 굴곡성 골이형성증(campomelic dysplasia)을 일으킵니다(**그림5-6**). 사일런서는 전사 억제 복합체(repressive complex)의 결합을 유도해 전사를 낮추며 ENCODE Phase IV에서는 후보 사일런서 9,972개가 직접 주석화되었습니다([Moore et al. 2026](https://doi.org/10.1038/s41586-025-09909-9)). 한편 CTCF가 결합하는 인슐레이터는 조절 도메인(regulatory domain) 사이에 경계를 세워 인핸서가 이웃 유전자를 부적절하게 활성화하지 못하도록 막습니다. 마지막으로 canonical U2-type intron **스플라이스 부위**(splice site)는 5′ 공여(donor) 이염기 서열(`GT`), 3′ 수용(acceptor) 이염기 서열(`AG`), 수용 부위 상류 약 20–50 bp의 인트론 분지점(branch point) 아데노신을 통해 엑손과 인트론의 경계를 규정합니다. 이 motif나 인접 엑손 스플라이싱 인핸서(exonic splicing enhancer, ESE)를 방해하는 변이는 특정 엑손이 빠지는 exon skipping, 인트론이 제거되지 않는 intron retention, cryptic splice site 활성화를 유도하여 *BRCA1* 같은 임상적으로 중요한 유전자에서 병원성 LoF allele의 주요 원인이 됩니다.

![인핸서와 변이와 눈금을 표시한 SOX9 상류 구간, 아래턱이 작은 영아와 온몸에 영향을 받은 아이](../assets/figures/ch05_fig06_sox9_enhancer.png)

**그림 5-6. 유전자 하나와 두 질환.** *SOX9* 상류 구간을 실제 비율로 그렸습니다. 1.1–1.45 Mb 떨어진 두개안면 인핸서의 점 변이(원)는 아래턱(빨간색)에 영향을 줍니다. 50–930 kb 떨어진 결실과 translocation, 코딩 서열의 변이는 온몸의 골격에 영향을 줍니다. 원의 개별 위치는 예시입니다.

### 염색질 상태와 히스톤 변형

핵 DNA는 히스톤 8량체(histone octamer)에 감겨 뉴클레오솜(nucleosome)과 고차 염색질을 이루므로 동일한 서열도 조직에 따라 접근 가능하거나 침묵하는 서로 다른 생화학적 염색질 상태(chromatin state)를 띱니다(**표5-3**). 히스톤 꼬리에 붙는 번역 후 화학 표지(post-translational chemical tag)인 히스톤 변형(histone modification)은 genome 전반의 기능적 조절 상태를 구분합니다. 히스톤 H3 라이신 4의 삼중 메틸화(`H3K4me3`)는 전사 시작 부위 근처 활성 프로모터에 날카로운 피크를 형성합니다. 같은 잔기의 단일 메틸화(`H3K4me1`)는 더 넓은 인핸서 영역을 표시합니다. 히스톤 H3 라이신 27의 아세틸화(`H3K27ac`)는 활성 프로모터 및 활성 인핸서를 비활성 상태 또는 primed 상태의 조절 요소(활성화 준비 상태의 조절 요소)와 구별하며 국소 전사 활성과 밀접하게 연동됩니다. 반대로 라이신 27의 삼중 메틸화(`H3K27me3`)는 Polycomb에 의해 억제된 발생 관련 locus를, 라이신 9의 삼중 메틸화(`H3K9me3`)는 반복 요소와 동원체 전반의 constitutive heterochromatin(비교적 지속적으로 응축된 상태를 유지하는 이질염색질)을 표시합니다(**그림5-7**). 히스톤 표지와 함께 물리적 chromatin accessibility는 전사인자가 접근할 수 있는 뉴클레오솜 점유도가 낮은 열린 DNA를 빽빽이 감겨 침묵하는 염색질과 가릅니다. 변이 해석에서 질환 관련 세포 유형에 활성화된 열린 H3K27ac 표지 조절 요소 내부의 비코딩 치환은 해당 조직에서 전사적으로 비활성인 이질염색질에 파묻힌 변이보다 유전자 발현을 변화시킬 사전확률(prior probability)이 훨씬 높습니다(**표5-3**).

![인핸서, 활성 유전자, 침묵한 유전자, 반복 서열 위의 뉴클레오솜과 그 아래의 신호 트랙 여섯 개](../assets/figures/ch05_fig07_marks_on_chromatin.png)

**그림 5-7. 활성 염색질과 침묵한 염색질의 표지.** 위쪽의 뉴클레오솜은 활성인 DNA에서 간격이 넓고 침묵한 DNA에서 빽빽합니다. 아래는 같은 DNA를 따라 나타낸 열린 염색질과 히스톤 표지 다섯 가지의 신호입니다. `H3K27ac`는 활성 인핸서와 활성 프로모터에 모두 나타납니다. 신호는 시뮬레이션입니다.

**표 5-3. 조절 변이 해석에서의 주요 히스톤 변형 및 chromatin accessibility 상태.**

| 후성유전 표지 또는 상태 | 주요 유전체 연관 위치 | 변이에 대한 기능적 해석 |
|---|---|---|
| H3K4me3 | 활성 프로모터 (TSS의 날카로운 피크) | 전사 개시 또는 핵심 프로모터 TF 결합 방해 |
| H3K4me1 | primed 및 활성 인핸서 | 후보 인핸서 범위 표시, H3K27ac과 동반 시 가장 강력 |
| H3K27ac | 활성 프로모터 및 활성 인핸서 | 세포 유형 특이적 조절 효과의 높은 사전확률 |
| H3K27me3 | Polycomb에 의해 억제된 발생 관련 locus | 분석 조직에서는 침묵, 다른 발생 단계에서 활성화 가능 |
| H3K9me3 | constitutive heterochromatin 및 반복 서열 | 영구 응축 상태, 조절 기능을 가질 사전확률이 낮음 |
| 열린 염색질 (DNase / ATAC) | 뉴클레오솜 점유도가 낮은 조절 DNA | TF 결합 접근 가능, 높은 세포 유형 특이성 |

---

## AI 학습 데이터로서의 기능 유전체학 분석법

### ChIP-seq과 Chromatin Accessibility 분석법

전사인자는 두 세포 유형에서 서로 다른 위치에 결합할 수 있습니다. 염색질 면역침강 시퀀싱(chromatin immunoprecipitation sequencing, ChIP-seq)은 전사인자나 특정 변형을 가진 히스톤처럼 선택한 단백질과 결합한 DNA가 대조군에 비해 얼마나 더 많이 검출되는지(enrichment)를 측정합니다. ENCODE 3단계에서 ENCODE와 Roadmap을 합친 자료는 세포 또는 조직 유형 503개를 다루었습니다([ENCODE Project Consortium 2020](https://doi.org/10.1038/s41586-020-2493-4)). ENCODE4에서 후보 *cis* 조절 요소(candidate *cis*-regulatory element) 목록에 사람의 장기와 조직 42곳에 걸친 생체 시료 1,679개가 포함됐습니다([Moore et al. 2026](https://doi.org/10.1038/s41586-025-09909-9)). 유형과 생체 시료는 서로 다른 단위입니다. ATAC-seq(assay for transposase-accessible chromatin using sequencing)와 DNase-seq는 chromatin accessibility를 측정합니다. 접근성만으로는 어떤 단백질이 그 위치에 결합하는지 알 수 없습니다. 뇌 조직 시료에는 여러 종류의 세포가 들어 있습니다. 단일세포 ATAC-seq(single-cell ATAC-seq)를 쓰면 이런 시료의 접근성 신호에 어떤 세포 유형이 기여하는지 물을 수 있습니다([Adameyko et al. 2024](https://doi.org/10.1038/s41593-024-01827-9)). 모델의 예측값을 해석하려면 어떤 측정값을 정답으로 삼아 학습했는지 알아야 합니다.

<iframe src="../assets/animations/atac-peak.html?v=2" title="열린 염색질이 ATAC-seq 피크를 형성하는 과정" loading="lazy" style="display:block;width:100%;height:593px;margin:1.5em 0 1em;border:0">

![열린 염색질이 ATAC-seq 피크를 형성하는 과정](../assets/animations/atac-peak.png)

</iframe>

**애니메이션: 열린 염색질이 ATAC-seq 피크를 만들어 내는 원리.** 뉴런에서는 Tn5가 노출된 조절 DNA를 절단해 시퀀싱 단편이 날카로운 피크로 쌓이는 반면 간세포에서는 뉴클레오솜이 동일한 DNA 서열을 가려 똑같은 유전변이가 한 세포 계통에서는 접근 가능한 DNA에, 다른 계통에서는 응축된 염색질에 놓이게 됩니다.

### 3차원 염색질 입체 구조와 MPRA

활성 인핸서를 찾아내더라도 두 가지 핵심 질문이 남습니다. 어느 표적 유전자를 조절하는가, 그리고 특정 염기 변화가 실제로 전사 활성을 바꾸는가입니다. 염색체 입체 구조 포획(chromosome conformation capture) 분석법은 핵 안에서 공간적으로 인접한 DNA 분절을 가교 결합하고 DNA를 절단한 뒤 인접한 단편의 말단을 연결(ligation)하여 생성된 연결 DNA 단편을 시퀀싱함으로써 물리적 3D 접촉 빈도를 정량해 표적 유전자 연결을 규명합니다. 전장 유전체 **Hi-C**는 1 kb에서 1 Mb 해상도로 염색질 조직화를 규명하여 활성 A 구획 대 비활성 B 구획(A/B compartment), CTCF가 경계 형성에 관여하며 내부 영역 간 접촉이 빈번한 위상 연관 도메인(topologically associating domain, TAD), 원위 인핸서-프로모터 고리를 드러냅니다(**그림5-8a**). Micro-C는 접촉 지도화를 뉴클레오솜(약 200 bp) 해상도까지 끌어내리며 Promoter-Capture Hi-C는 프로모터를 기준으로 하는 염색질 접촉 산물을 선택적으로 포획하여 해당 접촉에 대한 시퀀싱 깊이를 높입니다. **MPRA**(massively parallel reporter assay)와 자가 전사 활성 조절 영역 시퀀싱(self-transcribing active regulatory region sequencing, STARR-seq)은 합성된 수천에서 수십만 개의 reference allele과 alternate allele 전반에서 인과적 조절 활성을 병렬로 직접 측정합니다. MPRA에서는 각 후보 서열을 리포터 유전자 상류의 고유 DNA 바코드와 짝지어 표적 세포에 transfection(외부 DNA나 RNA를 세포 내로 도입하는 과정)으로 도입하거나 바이러스로 통합한 뒤 변이 대 참조 활성을 RNA 대 DNA 바코드 시퀀싱 비율로 점수화합니다(**그림5-8b**). 컨소시엄 규모에서 ENCODE Phase IV는 STARR-seq, MPRA, CRISPR 간섭(CRISPR interference, CRISPRi), 형질전환 생쥐 플랫폼을 통해 인간 cCRE 237만 개 전체의 97%를 기능 분석 실험으로 평가했습니다([Moore et al. 2026](https://doi.org/10.1038/s41586-025-09909-9)). 다만 episomal reporter assay(염색체 외부의 reporter construct를 이용하는 분석법)는 짧은 서열을 원래의 염색질 환경 밖에서 시험하므로 장거리 고리 형성이나 발생 단계 특이성을 놓칩니다. 따라서 Promoter-Capture Hi-C 같은 3D 접촉 지도, 동일 조직에서 얻은 H3K27ac 및 ATAC-seq 실험 데이터 track, 진화적 보존성, reporter assay 기반 서열 perturbation 실험을 결합하면 수십 개의 희귀 조절 후보를 검증 가능한 소수의 allele로 압축하는 가장 풍부한 실험 필터가 되며 서열 기반 예측 모델의 학습 신호를 공급합니다.

![CTCF 부위와 인핸서와 유전자가 있는 구간의 삼각형 접촉 지도, DNA와 RNA 바코드 수를 비교한 두 리포터](../assets/figures/ch05_fig08_contacts_and_reporters.png)

**그림 5-8. 인핸서에 관한 두 가지 질문.** (a) 어느 유전자와 접촉하는가? Hi-C 지도의 한 칸은 두 위치의 쌍이고 색이 진할수록 자주 접촉합니다. 진한 삼각형은 두 CTCF 부위 사이의 도메인입니다. (b) 염기 하나가 활성을 바꾸는가? MPRA에서는 바코드로 allele을 구별합니다. 회색 상자는 최소 프로모터입니다. 두 allele의 DNA 바코드는 각각 4개이고 RNA 바코드는 참조 allele이 8개, 대체 allele이 3개이므로 RNA 대 DNA 비율이 2에서 0.75로 낮아집니다. 접촉과 바코드 수는 시뮬레이션입니다.

---

## 임상 유전변이 해석과 AI의 역할

### 임상 진단 워크플로와 ACMG/AMP 분류

raw sequencing read를 임상 보고서로 바꾸는 과정은 다단계 필터링과 근거 종합 워크플로를 따릅니다(**표5-4**, **그림5-9**). 먼저 변이 검출 단계에서 시퀀싱 read를 reference assembly(GRCh38, T2T-CHM13v2.0 또는 pangenome 그래프)에 매핑하고 참조 서열과 다른 위치를 찾아 저품질 기술적 artifact(실험 및 분석 과정에서 발생한 오류 신호)를 제거합니다. 이 단계에서 WGS는 약 450만–500만 개, WES는 약 40,000–50,000개의 검출된 변이(variant call)를 산출합니다. 이어서 유전체 주석화(genomic annotation) 단계는 각 변이에 transcript consequence(해당 transcript를 기준으로 분류한 변이의 기능적 결과), 스플라이싱 관련 부위와의 거리(splice proximity), 조절 요소 중첩 정보를 부여하고 gnomAD v4.1(807,162명) 같은 참조 목록의 집단 allele 빈도와 ClinVar, OMIM, Clinical Genome Resource(ClinGen; [Rehm et al. 2015](https://doi.org/10.1056/nejmsr1406261))의 기존 임상적 해석 정보를 연결합니다. 계산 기반 우선순위 설정은 흔한 다형성(희귀 멘델 표현형의 경우 allele 빈도 >1%)을 걸러 내고 가족 내 유전 양식에 따른 필터링을 적용한 뒤 남은 희귀 변이를 예측된 기능 손상 정도에 따라 순위화합니다. 이후 전문 임상 큐레이터가 계산 점수를 환자 표현형 일치도(phenotype fit), 가족 내 변이 분리 양상(family segregation), 유전자-질환 연관성의 근거 수준(gene-disease validity), 출판된 기능 연구와 종합합니다. 검사실은 임상 평가 대상 변이를 다섯 가지 표준 ACMG/AMP 범주([Richards et al. 2015](https://doi.org/10.1038/gim.2015.30)) 가운데 하나로 분류합니다. 병원성(Pathogenic), 병원성 가능성이 높음(Likely pathogenic), 병원성이나 비병원성을 확립할 근거가 부족한 판정인 **임상적 의의가 불확실한 변이**(variant of uncertain significance, VUS), 비병원성 가능성이 높음(Likely benign), 비병원성(Benign)입니다. 수작업 근거 큐레이션(curation)은 복잡한 사례 하나당 전문가 시간으로 약 4–8시간이 필요하므로 급증하는 환자 시퀀싱 규모에 맞춰 선형적으로 확장될 수 없습니다. 부모-자녀 트리오 WES에서 기능이 규명되지 않은 유전자의 병원성을 뒷받침하는 근거가 약하거나 보존도가 낮은 *de novo* missense 후보만 나올 때는 롱리드 WGS나 비코딩 조절 주석으로 재분석함으로써 놓쳤던 SV, tandem repeat expansion, deep-intronic(인트론 내부 깊숙한 영역에 위치한) 스플라이싱 및 인핸서 mutation을 찾아낼 수 있습니다(**표5-4**).

**표 5-4. 임상 전장 유전체 유전변이 해석 워크플로의 단계.**

| 임상 워크플로 단계 | 핵심 작업 | 전형적 WGS 변이 규모 |
|---|---|---|
| 변이 검출 및 품질 관리(QC) | read 매핑, variant calling, 염기 및 매핑 품질 필터링 | raw read → ~4.5–5.0M건 variant call |
| 유전체 및 데이터베이스 주석화 | transcript consequence, gnomAD v4.1 AF, ClinVar/OMIM 조회 | ~4.5–5.0M건 주석 변이 |
| 계산 필터링 및 순위화 | 낮은 AF 필터, 유전 양식 필터, 보존도 및 AI 우선순위 설정 | ~50k 희귀 변이 → 수십에서 수백 건 |
| 임상 근거 큐레이션 | 표현형 일치도, 가족 내 변이 분리 양상(family segregation), 문헌, 기능 검증 실험 | 수십 건 → 1–5개 후보 |
| ACMG/AMP 보고 | 5단계 분류(Pathogenic에서 Benign까지) 및 임상 보고서 최종 검토와 승인 | 1–3개 보고 변이 |

![종이 상자 40개, 사람, 종이 두 묶음과 몇 장이 놓인 책상, 다섯 줄이 적힌 한 쪽](../assets/figures/ch05_fig09_pages_to_lines.png)

**그림 5-9. 종이 상자에서 몇 줄로.** 그림 5-1의 목록을 다시 한 쪽에 50개씩 인쇄했다고 생각한 그림입니다. genome 하나에서 나올 수 있는 최대치에 가까운 500만 개는 100,000쪽, 곧 2,500장짜리 상자 40개를 채웁니다. 희귀 변이 5만 개는 1,000쪽이고 순위를 매긴 변이는 몇 쪽입니다. 전문가가 검토할 후보는 1–5개 남습니다(확대한 쪽). 상자, 책상, 사람은 같은 비율로 그렸습니다.

### 비코딩 유전변이 해석의 난제와 계산적 목표

단백질 코딩 변이는 조기 종결 코돈, 프레임시프트 indel, 보존된 촉매 중심부(catalytic core)의 파괴적 치환이 명확한 기전 가설을 갖는 잘 정의된 삼염기 유전 암호를 따릅니다. 반면 비코딩 조절 변이에는 이에 상응하는 조회표가 없습니다. enhancer grammar(인핸서의 조절 기능을 결정하는 motif의 조합 및 배열 규칙)는 협동 전사인자 결합 친화도, motif 간격, 가닥 방향(strand orientation), 국소 염색질 상태, 조직 특이적 보조인자의 존재 및 이용 가능성에 의존합니다. 또한 조절 allele은 흔히 정량적이고 부분적인 효과를 나타냅니다. 예를 들어 임신 8–12주의 발달 중인 대뇌 피질 뉴런이나 배아 췌장 베타세포에서만 표적 유전자 발현을 25–30% 낮추어 보유자에 따라 달라지는 clinical penetrance(해당 유전형을 보유한 사람에서 관련 임상 표현형이 나타날 확률)를 만들어 내며 이는 접근 가능한 환자 말초 혈액이나 피부 섬유아세포에서 직접 분석하기 불가능하고 줄기세포 유래 오가노이드에서도 재현하기 어렵습니다. 인공지능(artificial intelligence, AI) 모델은 대규모 기능 유전체학 자료집(ENCODE, Roadmap Epigenomics, 단일세포 발생 염색질 아틀라스, MPRA)에서 서열로부터 기능을 예측하는 관계를 직접 학습해 이 공백을 메웁니다. 일단 학습되면 이 모델들은 DNA 서열을 chromatin accessibility, 3D 입체 구조, evolutionary constraint와 통합하여 가능한 모든 단일 염기 또는 구조적 변화를 *in silico*에서 수 분 안에 점수화합니다.

genome당 410만에서 500만 개의 소규모 변이와 약 18–20 Mb를 재편하는 약 9,700–13,100개(숏리드) 또는 약 24,500개(롱리드)의 SV에 이르는 인간 변이 스펙트럼 전반에서(**그림5-3**) 최신 30× 바이오뱅크 코호트(UK Biobank 490,640개 genome, *All of Us* 245,388개 genome), 무공백 및 pangenome 참조(T2T-CHM13v2.0과 HPRC; **그림5-5**), DNA에 원래 존재하는 5mCpG 검출이 가능한 Q30 롱리드 시퀀싱, 다중 모달(multimodal) ENCODE Phase IV 분석법(**그림5-7**과 **그림5-8**)이 이제 자동화 변이 우선순위 설정에 필요한 분자 수준의 변이 목록과 실험 데이터 기반의 학습 신호를 함께 제공합니다. 그러나 임상 및 과학 현장에 안착하려면 높은 순위 정확도만으로는 부족합니다. 유전체 AI 시스템은 calibration이 이루어진 불확실성 추정치, 어느 motif나 염색질 track이 각 점수를 이끄는지 밝히는 생물학적 작동 기전에 대한 기전적 해석 가능성(mechanistic interpretability), 그리고 세포 유형과 genetic ancestry를 넘나드는 신뢰할 수 있는 일반화(generalization)를 함께 갖추어야 하며 이러한 원칙은 6장에서 살펴볼 진화적 보존성과 인간 집단의 유전적 제약(population constraint)을 평가하는 분석 도구에서 출발합니다.
