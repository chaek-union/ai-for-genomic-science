# 18장. 단일세포 오믹스 입문

명시야 현미경(brightfield microscope)으로 고형 종양(solid tumor) 생검(biopsy) 조직을 들여다보면 대개 균일한 세포층처럼 보이며 벌크 RNA 시퀀싱(bulk RNA sequencing) 역시 대사 경로의 완만한 변화와 함께 면역 관련 전사산물의 발현이 중간 정도 증가했다는 결과를 보여 주어 그런 인상을 굳힙니다. 같은 생검 조직을 단일세포 RNA 시퀀싱(single-cell RNA sequencing, scRNA-seq)으로 프로파일링하면 열두 개가 넘는 뚜렷한 세포 계통(lineage)과 기능적 상태(functional state)로 이루어진 질적으로 전혀 다른 세포 구조가 드러납니다. 세포독성 T 림프구(cytotoxic T lymphocyte)는 활발하게 분열하는 효과기 세포(effector cell)와 만성 자극으로 효과기 기능이 둔화된 탈진 세포(exhausted cell)로 갈라지며 악성 세포(malignant cell)는 세포주기를 빠르게 진행하며 증식하는 클론(clone)과 세포독성 치료(cytotoxic therapy)를 견뎌 내는 휴지 상태(quiescence)의 세포 아집단(subpopulation)으로 분리됩니다. 벌크 RNA 시퀀싱에서 대사 관련 유전자 발현이 중간 수준으로 증가한 것으로 나타난 수치는 대사 활성이 매우 높은 아집단과 전사적으로 침묵한 인접 세포집단이 섞인 산술 평균이므로 풀링된 숫자는 어느 집단도 정확히 설명하지 못합니다. 전통적 수지상세포(conventional dendritic cell, cDC) 같은 희귀 골수성(myeloid) 아집단은 조직의 약 1–2%에 불과하지만 강한 활성화 signature(특정 세포 유형이나 생물학적 상태를 특징짓는 분자적 패턴)를 지니며 벌크 세포 용해물(bulk lysate)에서는 풍부한 기질 세포(stromal cell)와 상피 세포(epithelial cell)의 신호 아래 파묻혀 버립니다. 각 세포를 개별적으로 측정하면 발달 중인 대뇌 피질에서 정상 폐와 섬유화 폐에 이르는 다양한 조직에서 세포 구성 변화, 희귀 아집단, 세포 상태가 변화하는 과정의 중간 상태인 전이 상태(transitional state)까지 구분할 수 있습니다. 그러나 이러한 해상도를 얻는 데는 즉각적인 계산 비용(computational cost)이 따릅니다. 유전자 20,000개에 걸쳐 세포 50,000개를 프로파일링하는 실험 하나만 해도 희소한 분자 표본추출에서 발생하는 잡음(sparse sampling noise), ambient RNA(세포 외 배경 RNA) 오염, multiplet(두 개 이상의 세포가 하나의 바코드에 함께 기록된 경우) 액적(droplet), 기술적 배치 효과(batch effect)에 지배받는 10억 개의 카운트(count) 항목을 생성하기 때문입니다. 따라서 현대 단일세포 유전체학(single-cell genomics)은 미세유체(microfluidic), 마이크로웰(microwell), 공간 분자 바코딩(spatial molecular barcoding) 기술을 카운트 수준의 nuisance(주된 분석 대상은 아니지만 관측값과 통계적 추론에 영향을 미치는 기술적 또는 생물학적 변동 요인) 구조에 맞춘 통계 모델 및 대규모 세포 아틀라스(cellular atlas)와 결합합니다.

---

## 벌크 조직 평균화의 생물학적 한계

벌크 RNA 시퀀싱(bulk RNA sequencing)에서는 여러 세포의 RNA를 한데 모아 측정합니다. 어떤 전사산물의 양이 달라졌다면 표본을 구성하는 세포의 비율이 변했을 수도 있습니다. 인간 대뇌 피질(cerebral cortex) 같은 복합 기관에는 수십 종의 신경세포 아형(neuronal subtype)이 astrocyte, oligodendrocyte, microglia 같은 아교세포(glial cell) 및 혈관 세포(vascular cell)와 뒤섞여 있어 알츠하이머병(Alzheimer's disease)이나 자폐스펙트럼장애(autism spectrum disorder, ASD)에서 관찰된 벌크 발현 차이가 신경세포 내부의 전사 조절 이상 때문인지 아교세포 비율 변화 때문인지 구분할 수 없습니다. 조직의 1% 미만인 성체 줄기세포(adult stem cell), 췌장 질량의 1–2%인 췌장 베타세포(pancreatic beta cell), 폐 상피 세포의 0.1% 미만인 폐 ionocyte(pulmonary ionocyte), 백혈구(leukocyte) 1,000만 개당 약 1개꼴로 존재하는 순환 종양 세포(circulating tumor cell) 같은 희귀 세포 집단은 전체 조직 평균의 검출 한계에 해당하는 잡음 수준(noise floor) 아래로 사라집니다(**그림18-1**). 배아 기관형성(embryonic organogenesis), 조직 재생(tissue regeneration), 면역 활성화(immune activation) 중 일어나는 비동기적 생물학적 전이는 같은 채취 시점에도 세포들을 분화와 신호 전달의 연속 경로 위에 흩어 놓아 전구세포(progenitor cell)와 성숙 상태를 여러 세포 상태가 혼합된 정적 평균으로 뭉뚱그립니다. 질환 미세환경(microenvironment)에서는 악성 클론, 침윤 림프구(infiltrating lymphocyte), 활성화된 대식세포(macrophage), 조직을 재구성하는 섬유아세포(fibroblast)가 수 밀리미터 안에 공존하면서 혼합이 더욱 심해집니다. 조직을 해리하여 얻은 단일세포 시퀀싱, 동일 세포 기반 멀티모달 분석(paired multimodal assay, 동일한 세포나 핵에서 서로 다른 분자 정보를 함께 측정하는 분석법), pooled perturbation 스크리닝(여러 유전자 기능 또는 세포 상태 조작 조건을 하나의 혼합된 세포 집단에서 동시에 평가하는 실험), 세포하 해상도(subcellular resolution)의 spatial transcriptomics(조직 절편 내 공간 좌표를 보존하면서 전사산물을 측정하는 기술)는 각 분자를 그 분자가 유래한 개별 세포 또는 1마이크로미터 미만 해상도의 조직 좌표에 대응시킴으로써 이러한 차이를 직접 구분합니다. 일상적인 연구가 이제 수만에서 수십만 개의 세포를 프로파일링하고 통합 저장소가 수억 개의 프로파일을 아우르면서 통계 모델링(statistical modeling)과 머신러닝(machine learning)은 단일세포 생물학의 핵심 분석 엔진이 되었습니다.

![췌장과 폐 아래에 점 1,000개 가운데 15개와 1개를 칠한 판, 그리고 혈액 튜브 아래에 점 하나만 칠한 판의 더미](../assets/figures/ch18_fig01_rare_cells_in_a_crowd.png)

**그림 18-1. 평균에 묻혀 사라지는 희귀 세포.** 앞의 두 판에는 세포가 1,000개씩 있습니다. 베타세포는 췌장의 1–2%이며 여기서는 15개로 그렸습니다. Ionocyte는 폐 상피 세포의 0.1% 미만이므로 1,000개에서 하나보다 적게 나옵니다. 칠한 점 하나는 이 상한을 나타냅니다. 혈액의 종양 세포는 백혈구 약 1,000만 개에 하나이므로 이런 판 10,000개에 하나인 셈입니다. 더미는 그 가운데 몇 장만 보여 줍니다.

---

## 벌크 해상도와 단일세포 해상도의 비교

### 벌크 RNA 시퀀싱과 조직 평균

전통적인 벌크 RNA 시퀀싱은 조직 생검 안의 모든 세포를 합쳐 총 RNA(total RNA) 또는 폴리아데닐화(polyadenylated) RNA를 추출하고 이를 상보적 DNA(complementary DNA, cDNA)로 역전사(reverse transcription)한 뒤 수백만 개의 단편을 시퀀싱해 유전자별 read(시퀀싱을 통해 얻은 개별 서열 데이터) 수를 집계함으로써 인간 표본당 약 20,000개의 발현 추정치를 산출합니다. 전체 간과 전체 신장에서 알부민(albumin) 발현을 비교하거나 정제된 클론성 세포주(clonal cell line)에서 강한 전사 반응을 정량화하는 경우처럼 비교 대상 간 생물학적 차이가 조직 내 세포 간 변이를 크게 웃돌 때는 이 풀링 측정이 효과적으로 작동합니다. 벌크 프로토콜은 표본당 낮은 비용으로 전사산물당 높은 시퀀싱 깊이(sequencing depth)를 제공하므로 액적 단일세포 라이브러리에서는 충분히 표본추출되지 않는 저발현 유전자, 저발현 splice isoform(동일 유전자의 pre-mRNA가 서로 다른 방식으로 스플라이싱되어 생성된 전사산물 형태), 비코딩(non-coding) 전사산물도 민감하게 검출합니다. 그러나 조직에 여러 세포 계통이 섞여 있고 그 비율이 공여자, 해부학적 위치, 질환 단계에 따라 달라지면 풀링된 수치 하나에 두 가지 정보가 뒤섞입니다. 즉 각 계통의 세포가 몇 개나 존재하는지와 각 계통이 주어진 유전자를 얼마나 강하게 전사하는지가 한데 합쳐집니다. 조직에 있는 세포의 90%에 한 유전자의 전령 RNA(messenger RNA, mRNA)가 10개씩 있고 나머지 10%에 100개씩 있으면 세포당 mRNA 수의 산술평균(arithmetic mean)은 19개입니다. 여러 세포의 RNA를 섞어 얻은 염기서열 자료에서 유전자의 상대량을 이 평균으로 환산하려면 세포 수와 각 세포가 제공한 총 RNA의 양 등도 알아야 합니다.

### 벌크 비교에서의 구성 효과

모든 세포가 같은 양의 RNA를 제공한다고 가정합니다. 두 조건 모두에서 유전자 *X*의 mRNA는 A형 세포에 50개씩 있고 B형 세포에는 0개입니다. A형 세포의 비율이 80%에서 60%로 줄면 세포당 평균은 40개에서 30개로 25% 줄어듭니다. 각 유형 안에서 발현량이 그대로인데도 세포 유형의 비율이 달라져 평균이 변하는 현상을 **세포 구성 효과**(composition effect)라고 합니다.

<iframe src="../assets/animations/composition-effect.html" title="세포별 발현량이 아니라 세포 비율이 변해 벌크 평균이 낮아지는 과정" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![세포별 발현량이 아니라 세포 비율이 변해 벌크 평균이 낮아지는 과정](../assets/animations/composition-effect.png)

</iframe>

애니메이션의 40과 30은 각 세포에 들어 있는 분자 수를 미리 알고 계산한 세포당 평균입니다. 실제 벌크 RNA 시퀀싱(bulk RNA sequencing)에서는 RNA를 많이 제공한 세포가 측정값에 더 큰 영향을 줍니다.

### 개별 세포 단위의 측정

모의실험에서 관측한 분자 수는 A형 세포 세 개에서 각각 52개, 48개, 51개였고 B형 세포에서는 모두 0개였습니다(**표18-1**). 단일세포 자료(single cell data)에서는 유형별 유전자 발현량과 회수한 세포 중 각 유형이 차지하는 비율을 따로 살펴볼 수 있습니다. 세포 유형에 따라 회수율(recovery rate)이 다르면 이 비율은 원래 조직에서의 비율과 다를 수 있습니다. 유전자 20,000개를 행에 놓고 세포 10,000개를 열에 놓으면 행렬(matrix)에 200,000,000개의 칸이 생깁니다.

**표 18-1. 두 세포 유형이 섞인 모의 자료에서 유전자 X의 단일세포 전사산물 카운트.**

| 세포 바코드 | 세포 계통 | 유전자 X 전사산물(분자 수) |
|---|---|---:|
| 세포 1 | A형 | 52 |
| 세포 2 | A형 | 48 |
| 세포 3 | B형 | 0 |
| 세포 4 | A형 | 51 |
| ... | ... | ... |
| 세포 10,000 | B형 | 0 |

---

## 단일세포 RNA 시퀀싱 기술

### 미세유체 액적 바코딩과 고유 분자 식별자

수천 개의 개별 세포에서 나온 전사산물을 하나의 풀링된 레인에서 한꺼번에 시퀀싱하려면 라이브러리를 섞기 전에 포획된 모든 RNA 분자에 세포 특이적 DNA 바코드를 부착하는 분자 태깅 전략인 **세포 바코딩**(cell barcoding)이 필요합니다. 10x Genomics GemCode와 Chromium 같은 플랫폼이 개척한 액적 기반 미세유체 방식에서는 묽은 단일세포 수용액 현탁액이 하이드로젤 비드(hydrogel bead) 및 운반상 오일(carrier oil)과 함께 미세 가공 접합부를 통과하며 수만 개의 나노리터 크기 GEM(gel bead-in-emulsion) 액적을 형성합니다. 대부분의 액적이 비어 있고 두 세포가 함께 들어가는 경우가 드물도록 포아송(Poisson) 분포를 따르는 낮은 액적당 세포 수(Poisson occupancy) 조건으로 세포를 주입하기 때문에(**그림18-2a**) 세포의 액적 내 포획 효율(cell encapsulation efficiency)은 약 50%에 머무는 반면 multiplet 비율(multiplet rate)은 주입 밀도에 비례해 선형으로 증가합니다. 초기 GemCode 시약 구성 및 반응 체계(sequencing chemistry)에서는 채널당 약 1,012개 GEM에서 1.6%였던 multiplet 비율이 9,000개 세포 부근에서 약 9%까지 상승했습니다([Zheng et al. 2017](https://doi.org/10.1038/ncomms14049)). 각 하이드로젤 비드는 액적 안에서 녹아내려 동일한 세포 바코드 서열을 공유하면서 무작위 **고유 분자 식별자**(unique molecular identifier, UMI)를 함께 지닌 수백만 개의 바코드가 부착된 oligo(dT) 프라이머(primer)를 방출합니다. 여기서 UMI는 증폭 전 바코드가 부착된 프라이머를 통해 개별 cDNA 분자마다 도입되어 PCR 중복(PCR duplicate) 산물을 단일 분자 카운트로 통합해 주는 올리고뉴클레오타이드(oligonucleotide) 태그입니다. 액적 내부에서 세포 용해(cell lysis)가 일어나면 폴리아데닐화 mRNA가 비드 프라이머에 혼성화(hybridization)되어 역전사를 거치며 에멀션(emulsion)이 깨져 cDNA가 합쳐지고 PCR 증폭으로 시퀀싱 라이브러리가 만들어지기 전에 각 cDNA 가닥에 세포 바코드와 분자 특이적 UMI가 영구적으로 연결됩니다. 이어서 페어드엔드 시퀀싱(paired-end sequencing)이 Read 1에서 세포 바코드와 UMI를 읽고 Read 2에서 전사산물 서열을 읽어 내면 read 매핑(read mapping) 파이프라인이 read를 개별 세포로 역다중화(demultiplexing)하고 동일한 세포 바코드, 유전자, UMI를 공유하는 PCR 중복 read는 중복 제거 후 하나의 분자 카운트로 집계합니다. 정확한 Read 1 구조는 chemistry 버전에 따라 발전했습니다. 초기 GemCode v1 시스템([Zheng et al. 2017](https://doi.org/10.1038/ncomms14049))은 14-bp 세포 바코드와 10-bp UMI를 사용해 293T 및 3T3 벤치마크에서 세포당 100,000개의 read 기준으로 중앙값(median) 약 4,500개 유전자와 27,000개 UMI를 검출했습니다. 반면 현대 10x Chromium 3′ v3, v3.1 및 GEM-X chemistry는 Read 1을 16-bp 세포 바코드와 12-bp UMI로 확장해 채널당 10,000–20,000개 세포 규모로 처리합니다(예: 3′ v3로 프로파일링한 EL4 세포는 세포당 50,000개의 read에서 중앙값 28,006개 UMI와 4,776개 검출 유전자 달성; [Yamawaki et al. 2021](https://doi.org/10.1186/s12864-020-07358-4)). 액적으로의 세포 포획률은 약 50%이지만 전사산물 포획 효율(transcript capture efficiency, 세포 내 mRNA 중 시퀀싱되는 cDNA로 전환되는 비율)은 표준 액적 및 바코드 프로토콜 전반에서 약 10–30%에 머뭅니다(**그림18-2b**, **c**; CEL-Seq2의 19.7–22%와 비슷한 수준; [Hashimshony et al. 2016](https://doi.org/10.1186/s13059-016-0938-8)). 이 때문에 액적 라이브러리는 세포당 발현되는 10,000–15,000개 유전자 중 통상 2,000–5,000개 유전자를 검출합니다.

![세포가 없거나 하나 또는 둘 든 액적의 줄, 물결선 100개 가운데 20개가 진한 세포, 유전자 수의 범위 두 개](../assets/figures/ch18_fig02_what_a_droplet_catches.png)

**그림 18-2. 세포 하나를 가두고 그 RNA의 일부를 읽는 액적.** (a) 세포를 아주 묽게 넣으므로 액적 대부분에는 비드(회색)만 들어 있고 세포가 둘 든 액적은 드뭅니다. 액적의 수는 모식적으로 나타냈습니다. (b) 액적에 갇힌 세포의 mRNA 가운데 약 10–30%를 읽습니다. 여기서는 100개 가운데 20개를 진하게 그렸습니다. (c) 세포 하나는 유전자 10,000–15,000개를 발현하며(위) 액적 라이브러리는 보통 그 가운데 2,000–5,000개를 검출합니다(아래).

<iframe src="../assets/animations/droplet-barcoding.html" title="액적이 한 세포의 모든 RNA에 같은 바코드를 부여하고 바코드가 read를 세포별로 분류하는 과정" loading="lazy" style="display:block;width:100%;height:538px;margin:1.5em 0 1em;border:0">

![액적이 한 세포의 모든 RNA에 같은 바코드를 부여하고 바코드가 read를 세포별로 분류하는 과정](../assets/animations/droplet-barcoding.png)

</iframe>

이 애니메이션은 세 세포에서 나온 mRNA 분자 열한 개의 흐름을 따라갑니다. 각 액적 안에서 mRNA는 비드 하나의 프라이머에 결합해 해당 비드의 바코드와 UMI를 지닌 cDNA로 복사됩니다. 이어서 모든 cDNA가 한 튜브에 섞이고 read가 뒤섞인 순서로 산출됩니다. 바코드별로 read를 묶으면 각 read를 유래 세포별로 다시 구분할 수 있으며 같은 바코드, 유전자, UMI를 공유하는 read는 한 번만 셉니다. 그 결과 세포당 카운트 행렬의 한 열이 완성됩니다. 여기에 제시된 분자와 카운트는 이해를 돕기 위해 구성한 소규모 예제입니다.

### 대안적 전사체 플랫폼과 단일핵 프로파일링

일상적인 아틀라스 구축에서는 3′ 태깅 미세유체 액적 방식이 주류를 이루지만 보완적인 단일세포 및 단일핵(single-nucleus) 분석법은 isoform 구조, 처리량(throughput) 확장, 표적 분자 검출 민감도(targeted sensitivity), 냉동 보관 조직 분석을 해결합니다. Smart-seq2를 대표로 하는 전장(full-length) 플레이트 기반 프로토콜은 형광 활성화 세포 분류(fluorescence-activated cell sorting, FACS)로 개별 세포를 멀티웰 플레이트에 분류해 전사산물 전체 길이를 시퀀싱하므로 세포당 더 많은 유전자를 검출하고 alternative splicing, T세포 수용체(T-cell receptor, TCR), allele(genome의 특정 위치 또는 영역에서 관찰되는 서열 형태)별 유전변이 분석을 가능하게 합니다([Picelli et al. 2014](https://doi.org/10.1038/nprot.2014.006)). 초기 Smart-seq2 연구는 웰당 시약 비용 때문에 실험당 수백 개 세포를 프로파일링했으나 현대 다조직 아틀라스는 액적 방식과 함께 플레이트 기반 전장 시퀀싱을 대규모로 활용합니다. 예를 들어 Tabula Sapiens 2.0은 28개 인간 조직에서 FACS Smart-seq2/2.5/3 세포 43,170개와 액적 세포 1,093,048개를 통합했습니다([Tabula Sapiens Consortium 2026](https://doi.org/10.1016/j.cell.2026.08.010)). BD Rhapsody 같은 마이크로웰 기반 플랫폼은 중력으로 단일세포를 바코드가 부착된 자성 비드(magnetic bead)가 담긴 서브나노리터 웰에 포획합니다. BD Rhapsody는 엄선된 마커 수백 개에 read를 집중하는 표적 면역 패널뿐 아니라 genome 전역의 폴리아데닐화 전사산물을 포괄하는 전체 전사체 분석(Whole Transcriptome Analysis, WTA) 워크플로도 지원합니다(**그림18-3**). 미세유체 칩 없이 수십만에서 수백만 개의 세포가 필요한 연구에서는 SPLiT-seq([Rosenberg et al. 2018](https://doi.org/10.1126/science.aam8999))이나 sci-RNA-seq3([Cao et al. 2019](https://doi.org/10.1038/s41586-019-0969-x)) 같은 조합적 split-pool 바코딩(combinatorial split-pool barcoding)을 사용합니다. 이 방식은 고정된 온전한 세포나 핵 자체를 반응 용기로 삼아 96웰이나 384웰 플레이트에 반복 분주해 순차적인 ligation을 통해 부착되는 태그를 붙이므로 2라운드 pool의 384² = 147,456개 바코드(**그림18-4**)나 무작위 12-mer pool의 4¹² = 1,670만 개 바코드([Svensson et al. 2018](https://doi.org/10.1038/nprot.2017.149))에서 실험당 200만 개 이상의 포유류 세포로 기하급수적으로 확장됩니다. 마지막으로 성인 인간 대뇌 피질 신경세포처럼 효소 해리 과정에서 취약한 세포 형태가 손상되거나 바이오뱅크에 급속 냉동된 조직만 확보할 수 있을 때는 단일핵 RNA 시퀀싱(single-nucleus RNA sequencing, snRNA-seq)으로 계면활성제(detergent)로 분리한 핵을 액적이나 split-pool 바코딩에 투입합니다. 핵에서 얻은 전사산물에는 인트론(intron)이 제거되지 않은 pre-mRNA의 비율이 높고 세포질 미토콘드리아가 제거되므로(**그림18-5**) snRNA-seq는 read 매핑 시 인트론 read 집계와 전세포 해리보다 엄격한 미토콘드리아 필터링 임계값(threshold)을 적용해 통상 미토콘드리아 카운트가 5–10%를 넘는 핵을 제거합니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w), [Wamsley et al. 2024](https://doi.org/10.1126/science.adh2602)).

![웰마다 세포가 하나씩 든 플레이트, 비드와 세포가 든 마이크로웰, mRNA 하나 위에 그린 read 분포 두 개](../assets/figures/ch18_fig03_plates_and_microwells.png)

**그림 18-3. 세포를 따로 가두는 또 다른 방법인 플레이트와 마이크로웰.** (a) Smart-seq2는 플레이트의 웰마다 세포를 하나씩 넣습니다. BD Rhapsody에서는 바코드가 달린 비드(회색)가 든 아주 작은 웰에 세포가 가라앉습니다. (b) Smart-seq2는 mRNA 전체를 읽으므로 스플라이싱과 allele 사이의 차이를 볼 수 있습니다(위). 3′ 말단을 세는 방법은 poly(A) 꼬리 옆만 읽습니다(아래). read 분포는 예시입니다.

![첫째 플레이트의 웰 하나와 둘째 플레이트의 웰 하나를 거쳐 색 태그를 두 개씩 얻은 세포 세 개](../assets/figures/ch18_fig04_split_and_pool.png)

**그림 18-4. 플레이트를 두 번 거쳐 세포마다 달라지는 태그 쌍.** 라운드마다 세포를 여러 웰에 나누어 담고 웰의 태그를 붙인 뒤 다시 섞습니다. 첫째와 둘째 세포는 1라운드에서만, 둘째와 셋째 세포는 2라운드에서만 같은 웰에 들어갔습니다. 플레이트에는 웰이 384개 있으며 그 가운데 24개만 그렸습니다. 두 라운드로 147,456쌍이 생기므로 같은 쌍을 가진 세포는 드뭅니다.

![RNA와 미토콘드리아가 있는 세포와 그 핵, 그리고 핵에서만 인트론까지 채우는 유전자 위의 read](../assets/figures/ch18_fig05_a_cell_or_only_its_nucleus.png)

**그림 18-5. 인트론이 남은 RNA를 간직한 핵.** (a) 온전한 세포에는 핵 바깥에 스플라이싱된 RNA(남색)와 미토콘드리아가 있습니다. 핵만 분리하면 이들은 없어지고 인트론이 있는 RNA(호박색)가 남습니다. (b) 온전한 세포의 read는 대부분 엑손에 놓입니다(위). 핵에서는 read가 인트론에도 많이 놓이므로(아래) 인트론의 read도 세어야 합니다. read 분포는 예시입니다.

---

## 단일세포 카운트 행렬의 구조와 통계적 특성

### 희소 행렬 표현과 0 카운트의 발생 원인

세포 바코드를 역다중화하고 UMI를 이용해 PCR 중복 read를 제거하면 단일세포 RNA 시퀀싱 실험 결과는 한 축에 유전자, 다른 축에 세포 바코드가 색인된 2차원 정수 카운트 행렬(count matrix)로 정리됩니다(**표18-2**). 인간 데이터셋은 통상 1,000개에서 500,000개 이상의 세포에 걸쳐 주석 달린 특성(feature) 20,000개에서 60,000개를 아우르며 대규모 코호트 연구에서는 수백억 개의 행렬 항목에 이릅니다. 20,000 × 100,000 크기의 밀집(dense) 정수 배열을 저장하려면 약 8 GB의 메모리가 필요하지만 전체 항목의 85–95%가 0이기 때문에 압축 희소 열(compressed sparse column, CSC)이나 압축 희소 행(compressed sparse row, CSR) 같은 압축 희소 행렬(compressed sparse matrix) 인코딩으로 0이 아닌 좌표만 저장하면 메모리 점유량을 보통 500 MB 미만으로 줄일 수 있습니다. 이러한 0값(zero)은 서로 다른 두 가지 원인, 즉 실제 생물학적 비발현과 기술적 검출 실패에서 발생합니다. 생물학적 0값(biological zero)은 T 림프구의 헤모글로빈 소단위체(hemoglobin subunit)나 astrocyte의 인슐린처럼 특정 세포 계통에서 유전자가 실제로 침묵해 있을 때 나타납니다. 기술적 0값(technical zero)은 발현된 전사산물이 폴리(A) 포획을 놓치거나 역전사에 실패하거나 유한한 시퀀싱 깊이에서 표본추출되지 못했을 때 생깁니다. 개별 0값 항목 자체에는 전사적 침묵과 표본추출 누락(sampling miss)을 구분하는 표지가 없으므로 후속 통계 모델은 발현 프로파일이 유사한 세포와 co-expression module(발현 패턴이 서로 연관된 유전자 집합)의 정보를 함께 활용해 진짜 부재와 누락된 카운트를 가려냅니다.

**표 18-2. 희소 단일세포 RNA 시퀀싱 유전자-세포 UMI 카운트 행렬의 구조.**

| 유전자 | 세포 1 | 세포 2 | 세포 3 | ... | 세포 10,000 |
|---|---:|---:|---:|:---:|---:|
| *TP53* | 45 | 0 | 23 | ... | 12 |
| *ACTB* | 523 | 487 | 612 | ... | 445 |
| *GAPDH* | 234 | 198 | 276 | ... | 201 |
| ... | ... | ... | ... | ... | ... |
| 유전자 20,000 | 0 | 2 | 0 | ... | 0 |

### 포아송 및 음이항 카운트 통계

한 유전자의 관측값이 0이라는 사실만으로는 세포가 그 유전자를 발현하지 않았는지 발현한 RNA를 검출하지 못했는지 알 수 없습니다. 액적(droplet)을 이용한 대조 실험 자료에서 고유 분자 식별자(unique molecular identifier, UMI)로 중복을 제거한 뒤 포아송 모형(Poisson model)이나 음이항 모형(negative binomial model)으로 관측값이 0인 경우를 상당수 설명할 수 있었습니다([Hafemeister & Satija 2019](https://doi.org/10.1186/s13059-019-1874-1), [Lause et al. 2021](https://doi.org/10.1186/s13059-021-02451-7)). zero-inflation은 특정 모델이 예측한 것보다 관측값이 0인 경우가 더 많다는 뜻입니다. 분산(variance)은 표본과 유전자에 따라 달라질 수 있습니다.

> **[선택 심화: 수학]**
>
> *시퀀싱 깊이와 유전자 검출 확률*
>
> *L*은 세포에 들어 있는 전체 mRNA 분자 수이고 *m*은 그중 관심 유전자에서 나온 분자 수입니다. *d*는 이 세포에서 이미 관측한 전체 UMI 수입니다. 모든 분자가 뽑힐 확률이 같다면 이 유전자에서 관측할 UMI 수의 기댓값(expected value)은 `d × m / L`입니다. 세포 전체의 포획 효율(capture efficiency)은 이미 *d*에 반영되어 있습니다.
>
> `E[UMIs | d, equal detection] = d × m / L`
>
> *L* = 200,000, *m* = 100, *d* = 20,000일 때 모든 분자가 같은 확률로 뽑히면 이 유전자의 기대 UMI 수는 10개입니다. 이제 이 유전자에서 나온 분자가 검출될 확률이 세포 전체의 평균보다 낮다고 가정합니다. 이 유전자의 상대 검출률(relative detection rate)을 *c* = 0.2로 두고 전체 분자의 평균 검출률을 1로 정의합니다. 실습을 위해 *c*를 이렇게 정하면 기대 UMI 수는 2개입니다.
>
> `E[UMIs | d, relative detection c] = d × c × m / L = 20,000 × 0.2 × 100 / 200,000 = 2`
>
> 평균이 λ = 2인 포아송 근사(Poisson approximation)를 쓰면 각 확률은 `P(0) = e⁻² ≈ 13.5%`, `P(1) = 2 × e⁻² ≈ 27.1%`, `P(2) = (2² / 2!) × e⁻² ≈ 27.1%`입니다. 이 가정에서는 각 세포에 원래 분자가 100개씩 있어도 세포 약 7개 가운데 하나에서 관측값이 0일 수 있습니다.

<iframe src="../assets/interactive/ch18-depth-sparsity.html" title="포아송 시퀀싱 깊이와 희소 행렬 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:769px;margin:1.5em 0 1em;border:0">

![시퀀싱 깊이에 따라 생물학적 0값과 포아송 표본추출 0값이 어떻게 달라지는지 보여 주는 모의 단일세포 발현 행렬](../assets/interactive/ch18-depth-sparsity.png)

</iframe>

세포당 UMI 수가 1,000개에서 50,000개로 늘어나면 발현량이 적은 전사산물을 놓칠 확률이 낮아집니다. 이 모의실험에서는 세포가 발현하지 않은 유전자의 관측값이 언제나 0입니다. 실제 실험에서는 주변 용액에 있던 RNA(ambient RNA)가 시료에 섞일 수 있습니다.

---

## 단일세포 chromatin accessibility 프로파일링

### 트랜스포사제가 접근할 수 있는 염색질 영역과 near-digital peak 행렬

전사산물 카운트가 측정 시점에 세포 내 존재하는 RNA를 통해 유전자 발현 상태를 보여 준다면 **scATAC-seq**(single-cell Assay for Transposase-Accessible Chromatin using sequencing)는 개별 핵에서 열린 *cis*-조절(cis-regulatory) 프로모터(promoter)와 원위 인핸서(distal enhancer)의 chromatin accessibility를 이배체(diploid) 세포의 특성상 주로 0, 1, 2와 같은 작은 정숫값으로 관측되는 near-digital 삽입 카운트로 지도화합니다. 이 분석은 시퀀싱 어댑터(sequencing adapter)가 탑재된 과활성 Tn5 트랜스포사제(Tn5 transposase)를 이용해 뉴클레오솜 결핍 DNA(nucleosome-depleted DNA)를 우선적으로 절단하고 태그를 부착함으로써 개별 핵의 열린 조절 영역을 드러내는 DNA 단편을 방출합니다. 유전자 하나가 수백에서 수천 개의 세포질 mRNA 분자를 만들어 낼 수 있는 scRNA-seq와 달리 genome상의 각 locus(genome상의 특정 위치 또는 영역)는 이배체 세포의 핵당 두 개의 염색체 copy로만 존재하므로 단일세포 염색질 카운트는 일반적으로 매우 낮고 near-digital한 특성을 보입니다(예: 세포당 peak당 0, 1, 또는 2개의 단편 삽입; **표18-3**, **그림18-6a**). 초기 미세유체 C1 scATAC-seq 연구에서는 개별 세포가 평균 7.3 × 10⁴개의 핵 유래 DNA 단편(nuclear fragment)을 생성해 세포당 주석 달린 프로모터의 9.4%를 덮었지만 단일세포들의 접근성을 합산하자 상관계수 *R* = 0.80으로 벌크 DNase-seq 결과를 재현했습니다([Buenrostro et al. 2015](https://doi.org/10.1038/nature14590)). 현대 액적 scATAC-seq 분석은 세포당 관측된 단편 수를 낮추는 대신 처리량을 높여 통상 200–500 bp 길이의 후보 peak(ATAC-seq 등에서 신호가 상대적으로 높게 검출되는 genome 영역) 200,000–650,000개에 걸쳐 핵당 중복 제거된 DNA 단편 5,000–20,000개를 얻습니다. 예를 들어 성인 인간 뇌에서는 359,022개의 재현 가능한 peak가([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x)), 발달 중인 인간 태아 대뇌 피질에서는 657,930개의 peak가 확인되었습니다([Trevino et al. 2021](https://doi.org/10.1016/j.cell.2021.07.039)). 이배체 카피 수 한계, 열 배 큰 특성 공간(feature space), 낮은 locus별 삽입 확률이 겹치면서 scATAC-seq 행렬의 희소성(sparsity)은 95–98%를 넘어섭니다(**그림18-6b**). 이처럼 극단적인 희소성에서도 방법론 종설들은 단편 카운트를 무조건 0/1 이진 지표(indicator)로 이진화(binarization)하지 말 것을 권고합니다. 원시 카운트(raw count)나 용어 빈도-역문서 빈도(term-frequency–inverse-document-frequency, TF-IDF) 가중 카운트를 유지해야 인핸서 간의 정량적 접근성 차이가 보존되기 때문입니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)).

![한 영역의 열린 카피가 둘, 하나, 없는 핵 세 개와 100칸 가운데 10칸과 3칸을 채운 판](../assets/figures/ch18_fig06_two_copies_of_dna.png)

**그림 18-6. DNA가 두 카피뿐이어서 작을 수밖에 없는 열린 영역의 카운트.** (a) 세포에는 영역마다 카피가 두 개 있습니다. Tn5는 열린 카피(호박색)를 자를 수 있고 뉴클레오솜(회색)에 감긴 카피는 자르지 못합니다. 실제 카운트는 2보다 클 수도 있고 열린 카피를 놓칠 수도 있습니다. (b) 행렬의 칸 100개 가운데 0이 아닌 칸입니다. RNA 행렬(왼쪽)은 0이 85–95%이며 여기서는 90개로 그렸습니다. 열린 DNA의 행렬(오른쪽)은 0이 95–98%이며 97개로 그렸습니다.

**표 18-3. 희소하고 near-digital한 단일세포 ATAC-seq peak-세포 카운트 행렬의 구조.**

| Peak(genome상의 위치) | 세포 1 | 세포 2 | 세포 3 | ... | 세포 10,000 |
|---|---:|---:|---:|:---:|---:|
| Peak 1 (chr1:1000) | 1 | 0 | 1 | ... | 0 |
| Peak 2 (chr1:5400) | 0 | 0 | 0 | ... | 1 |
| Peak 3 (chr2:8900) | 2 | 1 | 0 | ... | 0 |
| ... | ... | ... | ... | ... | ... |
| Peak 359,022 | 0 | 0 | 1 | ... | 0 |

### 벌크 ATAC-seq와 단일세포 ATAC-seq 간의 비대칭적 peak 검출

인간 조직에서 벌크 염색질 프로파일링과 단일세포 염색질 프로파일링을 직접 비교하면 조절 요소 발굴의 뚜렷한 비대칭성이 드러납니다. 성인 인간 뇌에서 39명 공여자의 벌크 ATAC-seq(186,559개 peak)와 70,631개 핵의 scATAC-seq(359,022개 재현 가능 peak)를 나란히 비교한 결과 벌크 접근 가능 peak의 89%는 scATAC-seq에서 재검출된 반면 scATAC-seq peak 중 벌크 ATAC-seq에 나타난 비율은 34%에 불과했습니다([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x); **그림18-7b**). 나머지 66%의 열린 염색질 영역은 microglia, 내피세포(endothelial cell), 특수 개재뉴런(interneuron) 아형처럼 대뇌 피질 세포의 20% 미만을 차지하는 세포 계통에서 활성화된 세포 유형 특이적 원위 인핸서에 주로 속하기 때문에 벌크 해상도에서는 보이지 않았습니다. 성인 뇌 전체 scATAC-seq 목록 가운데 60% 이상(221,062개)의 peak가 세포 유형 특이적이었고 48%(172,111개)는 단 하나의 주요 세포 분류군(cell class)에만 국한되었습니다([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x)). 따라서 벌크 분석은 널리 공유되는 프로모터는 잘 검출하지만 특정 세포 계통에 제한된 인핸서는 더 풍부한 뇌 세포 집단 아래로 희석시켜 버립니다(**그림18-7a**). 이러한 세포 유형 특이적 인핸서를 co-accessibility(서로 다른 염색질 영역의 접근성이 함께 변하는 통계적 관계), 발현 상관관계, 단일핵 RNA와 ATAC의 동시 프로파일링을 통해 표적 프로모터와 연결하면 전장 유전체 연관 분석(genome-wide association studies, GWAS)으로 찾아낸 비코딩 질환 위험 유전변이(variant)가 위치한 조절 영역이 어떤 세포 계통에서 기능적으로 관련될 가능성이 높은지 추정할 수 있습니다.

![신경세포, astrocyte, microglia의 신호와 그 아래 microglia의 peak가 거의 없는 벌크 신호, 그리고 peak 수를 나타낸 막대 두 개](../assets/figures/ch18_fig07_peaks_hidden_in_bulk.png)

**그림 18-7. 벌크 조직에서는 보이지 않는 희귀 세포의 인핸서.** (a) 세포 유형 세 가지(위에서부터 신경세포, astrocyte, microglia)와 이를 섞은 벌크의 열린 영역입니다. 이 예시에서 microglia는 세포의 8%입니다. 모든 유형에서 열린 영역은 벌크에서도 높지만 microglia의 영역(옅은 색 띠)은 거의 사라집니다. (b) 성인 뇌에서 찾은 peak이며 막대의 길이는 peak의 수입니다. 진한 부분은 다른 방법으로도 찾은 peak입니다. 두 비율은 서로 다른 목록에서 센 것이어서 진한 부분의 길이가 다릅니다. 자료: [Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x).

---

## 다섯 가지 nuisance 층과 현대 분석 파이프라인

### 액적 품질 관리, ambient RNA 및 doublet 검출(L0)

원시 액적 카운트에서 생물학적 구조를 추출하려면 L0부터 L4까지 다섯 가지 nuisance 층(nuisance layer)을 구분해 각 오류 원천에 맞는 통계적 해법을 적용해야 합니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)). L0 층은 생물학적 카운트를 모델링하기 전에 더해지는 가산적(additive) 액적 수준 artifact(실험, 측정, 데이터 처리 등 기술적 요인으로 발생한 비생물학적 신호나 왜곡)를 모읍니다. 여기에는 용해된 세포에서 부유액으로 방출되어 여러 액적에 함께 포획된 세포질 mRNA인 **ambient RNA**를 담은 빈 액적, 정상적인 세포가 들어 있는 액적까지 오염시키는 세포질 RNA의 누출, 비드 하나에 두 개 이상의 세포가 포획된 multiplet 액적이 포함됩니다. UMI 수 분포 곡선의 knee 지점에 일률적으로 적용한 임계값(UMI knee cutoff)은 빈 액적과 함께 휴지 상태의 림프구나 과립구(granulocyte)처럼 크기가 작고 RNA가 적은 세포 유형까지 잘못 버립니다(**그림18-8a**). EmptyDrops는 기본 false discovery rate (FDR, 발견된 결과 중 거짓 발견이 차지하는 비율의 기댓값) 0.1% 조건 아래 저카운트 액적(T ≤ 100 UMI)에서 추정한 ambient 프로파일과 각 바코드를 비교하는 디리클레-다항(Dirichlet–multinomial) 통계 검정으로 이 절충 문제를 해결해 ambient RNA 배경 오염과 전사체 구성이 다른 진정한 저-RNA 세포를 보존합니다([Lun et al. 2019](https://doi.org/10.1186/s13059-019-1662-y)). 세포가 들어 있다고 검증된 액적 내부에서도 조직 해리 중 방출된 ambient RNA가 카운트 프로파일을 오염시킵니다. SoupX 분석에서는 ambient 발현 프로파일이 채널 전체 평균과 강하게 상관관계(*r* = 0.71–0.96, 중앙값 0.86)를 보였으며 10x 종 혼합 실험에서 약 2%, 말초혈액 단핵세포(peripheral blood mononuclear cell, PBMC)에서 5–6%의 오염률을 추정하면서 종 간 오염을 2배에서 10배까지 줄였습니다(**그림18-8b**; [Young & Behjati 2020](https://doi.org/10.1093/gigascience/giaa151)). CellBender는 비지도 심층 생성 모델(unsupervised deep generative model)로 배경 제거를 확장해 정수 카운트 차감(보정된 카운트가 원시 카운트를 넘지 않도록 보장하며 인위적인 smoothing을 방지함)을 수행함으로써 ambient RNA와 barcode swapping으로 발생한 키메라 산물(barcode-swapping chimera)을 함께 제거합니다. 혈액 벤치마크에서 CellBender는 백혈구 전반에서 발현되는 마커(pan-leukocyte marker) *PTPRC*를 그대로 유지하면서 골수성 마커(*S100A8*, *S100A9*, *LYZ*)의 단핵구(monocyte) 대 B세포 로그 fold change를 두 배로 높였고 위양성률(false-positive rate, FPR) 0.062(DecontX는 0.142)에서 진양성률(true-positive rate, TPR) 0.809를 기록했습니다([Fleming et al. 2023](https://doi.org/10.1038/s41592-023-01943-7)). 다만 과도한 ambient 차감이나 imputation(검출되지 않았거나 잡음의 영향을 받은 발현값을 통계적으로 추정하는 방법) 성격의 잡음 제거는 세포의 약 17%를 군집 경계 너머로 재할당할 수 있으므로 분석가는 잡음 제거 결과를 반드시 세심히 점검해야 합니다.

![큰 세포, 작은 세포, 빈 액적의 순서로 내려가는 UMI 곡선과, 세포 밖에 RNA가 떠 있는 액적과 100칸짜리 판 두 개](../assets/figures/ch18_fig08_cell_or_empty_droplet.png)

**그림 18-8. 구별하기 어려운 작은 세포와 빈 액적.** (a) 바코드를 UMI 수의 순서로 늘어놓았습니다. 고정된 기준선은 큰 세포를 남기고 RNA가 적은 작은 세포를 버립니다. EmptyDrops는 UMI가 100개 이하인 액적(옅은 회색 구간)에서 떠다니는 RNA의 구성을 알아낸 뒤 그와 다른 바코드를 남깁니다. 곡선은 예시입니다. (b) 부서진 세포에서 나온 RNA(산호색)가 온전한 세포의 액적에 들어갑니다. SoupX가 추정한 비율은 섞은 세포주(왼쪽)에서 분자의 약 2%, 혈액 세포(오른쪽)에서 5–6%이며 여기서는 100개 가운데 2개와 6개로 그렸습니다. 자료: [Young & Behjati 2020](https://doi.org/10.1093/gigascience/giaa151).

**Doublet**(한 비드에 세포 두 개가 포획된 액적)은 혼합 발현 프로파일이 새로운 세포 유형이나 전이 상태를 흉내 내기 때문에 두 번째 주요 L0 실패 양상을 이룹니다. Multiplet 비율이 5–8%인 일반적인 10,000개 세포 채널에서는 500–800개의 doublet artifact가 발생합니다. 예를 들어 표준 신경세포 마커(*MAP2*, *SYP*)와 astrocyte 마커(*GFAP*, *AQP4*)를 함께 발현하는 대뇌 피질 군집이 발견되면 신경세포-astrocyte 간 서로 다른 세포 유형으로 구성된 heterotypic doublet(높은 UMI 및 유전자 수와 doublet 점수로 확인), 광범위한 ambient RNA 배경 오염(빈 액적 프로파일과 대조), 희귀한 생물학적 전이 상태(온전한 형태나 *in situ* 염색으로 검증) 가운데 무엇인지 체계적으로 감별해야 합니다. 실험적으로 주석이 달린 16개 데이터셋을 전체 세포 바코드 중 10%를 doublet으로 판정하는 조건으로 평가한 벤치마크([Xi & Li 2021](https://doi.org/10.1016/j.cels.2020.11.008))에서 최상위 계산 검출기들은 정밀도(precision)와 재현율(recall)에서 중간 수준의 절대적 성능을 보였습니다(**그림18-9b**). Solo는 평균 정밀도 0.476, 재현율 0.498(평균 AUROC, 즉 ROC 곡선 아래 면적 최고)을 기록했고 DoubletFinder([McGinnis et al. 2019](https://doi.org/10.1016/j.cels.2019.03.003))는 정밀도 0.464, 재현율 0.505와 최고 평균 AUPRC(정밀도-재현율 곡선 아래 면적 0.537)를 달성했으며 DoubletDetection은 정밀도 0.453과 재현율 0.481, Scrublet([Wolock et al. 2019](https://doi.org/10.1016/j.cels.2018.11.005))은 정밀도 0.423과 재현율 0.435를 기록했고 이후 그래디언트 부스팅(gradient boosting) 기반의 scDblFinder([Germain et al. 2022](https://doi.org/10.12688/f1000research.73600.2))가 속도와 정확도를 한층 높였습니다. 전사체 기반 검출기는 서로 다른 두 세포 계통이 합쳐진 **heterotypic doublet**은 잘 찾아내어 동종 쌍을 제외하면 최대 93%의 민감도(sensitivity)에 도달합니다. 그러나 같은 세포 계통의 세포 두 개로 이루어진 **homotypic doublet**의 합산 프로파일은 더 많은 UMI 또는 read가 관측된 단일세포와 비슷하게 보이기 때문에 전사체 정보만으로는 본질적으로 구별하기 어렵습니다(**그림18-9a**). 서로 다른 공여자에서 유래한 homotypic multiplet을 가려내려면 유전적으로 서로 다른 공여자를 다중화한 뒤 Demuxlet([Kang et al. 2018](https://doi.org/10.1038/nbt.4042)) 같은 유전형(genotype) 기반 역다중화 도구나 Demuxafy([Neavin et al. 2024](https://doi.org/10.1186/s13059-024-03224-8)) 같은 다중 방법 앙상블(ensemble)을 사용해야 합니다. 빈 액적, ambient RNA, doublet 정리와 더불어 세포 수준 품질 관리(quality control, QC) 필터링은 총 UMI 수, 검출 유전자 수, 미토콘드리아 유래 전사산물 비율을 사용해 용해되었거나 사멸 중인 세포를 제거합니다. UMI 500개 미만 또는 미토콘드리아 read 20% 초과 같은 일괄 고정 임계값은 조직에 따라 실패하므로 현대 워크플로는 중앙값 절대 편차(median absolute deviation, MAD)에 기반한 조직 및 모달리티 적응형 이상치(outlier) 임계값을 적용합니다. 대사 활성이 높은 심근세포(cardiomyocyte)와 간세포(hepatocyte)는 자연적으로 미토콘드리아 RNA가 20%를 넘지만 냉동 뇌 snRNA-seq 라이브러리에서는 통상 미토콘드리아 read가 5–10%를 초과하는 핵을 걸러 냅니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w), [Wamsley et al. 2024](https://doi.org/10.1126/science.adh2602)).

![표지 유전자 네 개의 막대가 달린 액적 네 개와 재현율과 정밀도를 나타낸 점 네 개](../assets/figures/ch18_fig09_two_cells_in_one_droplet.png)

**그림 18-9. 서로 다른 세포의 doublet은 드러나고 같은 세포의 doublet은 숨는 모습.** (a) 신경세포 표지 두 개(남색)와 astrocyte 표지 두 개(보라색)의 카운트입니다. 왼쪽부터 신경세포 하나, astrocyte 하나, 두 유형이 함께 든 액적, 신경세포 두 개입니다. 두 유형이 들어 있으면 두 표지가 모두 나타납니다. 신경세포 두 개는 하나일 때와 모양이 같고 카운트가 약 두 배입니다. 값은 예시입니다. (b) 바코드의 10%를 doublet으로 판정할 때 데이터셋 16개에서 얻은 네 프로그램의 평균 재현율(가로)과 정밀도(세로)입니다. 축은 0에서 시작하지 않습니다. 자료: [Xi & Li 2021](https://doi.org/10.1016/j.cels.2020.11.008).

<iframe src="../assets/interactive/ch18-qc-filter.html" title="조직 적응형 단일세포 품질 관리 필터 인터랙티브 도구" loading="lazy" style="display:block;width:100%;height:748px;margin:1.5em 0 1em;border:0">

![여러 조직에서 일괄 미토콘드리아 임계값과 조직 적응형 MAD 임계값을 비교하는 인터랙티브 단일세포 품질 관리 산점도](../assets/interactive/ch18-qc-filter.png)

</iframe>

PBMC 전세포, 냉동 뇌 snRNA-seq, 심근세포 코호트에 일괄 20% 미토콘드리아 임계값과 조직 적응형 MAD 필터링을 나란히 적용해 보면 고정 임계값이 조직마다 실패하는 이유가 뚜렷해집니다. 단일 고정 기준은 생리적으로 미토콘드리아 유래 RNA 비율이 높은 정상 심근세포를 제거하거나 핵 snRNA-seq에서 세포질 잔해를 통과시키며 고-UMI doublet은 여전히 전용 계산적 또는 유전적 doublet 검출이 필요합니다.

### 깊이 정규화, 분산 안정화 및 배치 통합(L1–L4)

L0 액적 artifact를 제어한 뒤에는 L1과 L2 층이 승법적(multiplicative)인 세포 수준 시퀀싱 깊이 변이와 이분산적(heteroskedastic)인 유전자-세포 평균-분산 스케일링(mean–variance scaling)을 다룹니다. 고전적 전처리는 각 세포를 counts per 10,000(CP10k) 단위로 정규화(normalization)하고 `log(count + 1)`을 적용해 10,000-UMI 세포에서 20 UMI인 유전자(20 CP10k)가 30,000-UMI 세포에서 40 UMI인 유전자(13.3 CP10k)보다 높게 평가되도록 조정합니다(**그림18-10a**). 이 방식은 직관적이고 빠르지만 전역 라이브러리 크기(library size) 스케일링 뒤에 로그 변환을 취해도 발현 크기 전반에 걸쳐 분산을 균등화하지 못하며 고발현 유전자가 여전히 시퀀싱 깊이와 강하게 상관관계를 맺습니다. 33,148-PBMC 데이터셋에서 뽑은 동일한 CD14+ 단핵구 5,551개 중 절반의 read를 무작위로 50% 다운샘플링(downsampling)한 대조 실험에서는 표준 로그 정규화(log-normalization)가 순전히 깊이 차이만으로 2,000개가 넘는 위양성(false positive) differentially expressed gene을 생성한 반면 SCTransform의 규제(regularization)를 적용한 음이항 Pearson 잔차(Pearson residual)는 위양성을 11개로 줄였습니다([Hafemeister & Satija 2019](https://doi.org/10.1186/s13059-019-1874-1); **그림18-10b**). 후속 통계 분석에서는 SCTransform에서 유전자별 시퀀싱 깊이 회귀계수(depth slope)를 제약 없이 추정하면 모델이 과도하게 매개변수화되며 이 회귀계수와 유전자별 회귀모형의 절편(gene intercept) 사이에 ρ = −0.91의 상관관계가 나타나 100회 적합 반복 안에 과산포(θ) 추정치의 49.9%가 발산한다는 점이 밝혀졌고 반복 회귀 실패 없이 깊이로 교란된 위양성 발견을 막아 주는 음이항 표본추출 null model에 기반한 분산 안정화 잔차인 폐형식(closed-form)의 **해석적 Pearson 잔차**(analytic Pearson residuals)가 도출되었습니다([Lause et al. 2021](https://doi.org/10.1186/s13059-021-02451-7)). 따라서 최근 다중 모달리티 지침은 후속 분석 과제에 맞춰 변환을 선택할 것을 권고합니다. 상수를 더한 로그 변환(shifted logarithm)은 주성분 분석(principal component analysis, PCA)과 최근접 이웃 그래프(nearest-neighbor graph)에 충분하고 scran 풀링은 배치에 민감한 스케일링에 도움이 되며 해석적 Pearson 잔차나 이항 이탈도(binomial deviance)는 변동성이 큰 유전자인 highly variable gene (HVG) 선택과 희귀 세포 발굴에 강점을 보입니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)).

![크기를 맞추면 20과 40에서 20과 13.3이 되는 막대와, 유전자 2,000개 이상과 11개의 막대](../assets/figures/ch18_fig10_depth_looks_like_biology.png)

**그림 18-10. 세포의 차이처럼 보일 수 있는 시퀀싱 깊이.** (a) 두 세포에서 한 유전자를 센 결과입니다. 둘째 세포는 카운트가 두 배이지만 전체 UMI는 세 배입니다. UMI 10,000개당 값으로 바꾸면(오른쪽) 둘째 세포가 더 낮습니다. (b) 같은 종류의 단핵구 5,551개 가운데 절반의 카운트를 50% 줄인 뒤 두 무리 사이에 차이가 있다고 판정된 유전자의 수입니다. 실제 차이가 없으므로 모두 거짓 발견입니다. 왼쪽은 크기를 맞추고 로그를 취한 방법이며 오른쪽은 SCTransform입니다. 자료: [Hafemeister & Satija 2019](https://doi.org/10.1186/s13059-019-1874-1).

한 조건의 검체를 모두 월요일에 처리하고 다른 조건의 검체를 모두 화요일에 처리하면 조건의 효과와 처리 요일에 따른 차이를 구분할 수 없습니다(**그림18-11a**). **배치 효과**(batch effect)는 검체 처리 과정에서 생긴 차이이며 사람 사이의 생물학적 차이는 그 자체가 연구에서 비교하려는 대상일 수 있습니다. 아틀라스 통합 벤치마크인 scIB는 배치 간 혼합 정도와 생물학적 보존을 평가하는 14개 지표를 사용해 13개 과제(최대 약 100만 개 세포 규모)에서 통합 알고리즘 16종을 평가했습니다([Luecken et al. 2022](https://doi.org/10.1038/s41592-021-01336-8)). 복잡한 다중 연구 RNA 아틀라스에서는 조기 종료(early stopping) 적용 시 1시간 안에 100만 개 세포로 확장되는 scVI([Lopez et al. 2018](https://doi.org/10.1038/s41592-018-0229-2))와 준지도(semi-supervised) scANVI를 비롯한 심층 생성 잠재변수 모델(latent variable model)이 Scanorama와 함께 최상위를 차지했습니다. 반면 주성분 위에서 반복적 군집 조건부 ridge 회귀(ridge regression)를 수행하며 30,000개 세포에서 4분, 500,000개 세포에서 68분 만에 실행되는 Harmony([Korsunsky et al. 2019](https://doi.org/10.1038/s41592-019-0619-0))는 비교적 단순한 CPU 기반 과제에서는 뛰어났으나 인간 폐 세포 아틀라스(Human Lung Cell Atlas, HLCA)에서는 폐 ionocyte, 신경내분비 세포(neuroendocrine cell), 터프트 세포(tuft cell) 같은 희귀 상피 세포 집단을 인접 군집에 통합하여 독립적인 집단으로 구분하지 못했습니다([Sikkema et al. 2023](https://doi.org/10.1038/s41591-023-02327-2)). 같은 scIB 벤치마크에서 염색질 통합은 전사체 통합보다 현저히 어려워 RNA에서는 85%가 비통합 기준을 넘어섰지만 scATAC-seq에서는 27%만이 비통합 peak 행렬보다 나은 성능을 보였습니다(**그림18-11b**; [Luecken et al. 2022](https://doi.org/10.1038/s41592-021-01336-8)). 마지막으로 유사분열 관련 세포주기 프로그램(mitotic cell-cycle program)이나 미토콘드리아 관련 신호의 잔여 변동(residual mitochondrial variation) 같은 L4 생물학적 nuisance 변수는 핵심 실험 표현형을 교란하지 않는다고 확인된 경우에만 명시적으로 모델링하거나 회귀를 통한 효과 제거(regressing out)를 적용합니다.

![두 가지 계획에서 월요일과 화요일에 놓인 환자와 대조군의 튜브, 그리고 85%와 27%의 막대](../assets/figures/ch18_fig11_the_day_and_the_condition.png)

**그림 18-11. 통합으로 고칠 수 없는 교란된 계획.** (a) 환자를 모두 월요일에, 대조군을 모두 화요일에 처리하면(왼쪽) 차이가 질환 때문인지 요일 때문인지 알 수 없습니다. 날마다 두 집단을 함께 처리하면(오른쪽) 둘을 나누어 볼 수 있습니다. (b) scIB 벤치마크에서 통합하지 않은 자료보다 점수가 높은 통합 결과의 비율이며 왼쪽은 RNA, 오른쪽은 열린 DNA입니다. 자료: [Luecken et al. 2022](https://doi.org/10.1038/s41592-021-01336-8).

### 차원 축소, Leiden 군집화, pseudobulk 검정 및 RNA velocity

초기 상태에서 각 세포는 housekeeping transcript와 표본추출 잡음이 지배하는 20,000차원 유전자 공간에 놓여 있으므로 후속 분석은 먼저 기술적 표본추출 잡음으로 예상되는 수준을 넘어서는 생물학적 변동을 보이는 2,000–5,000개의 HVG로 분석 대상을 좁힙니다. 이어서 PCA가 이들 HVG를 20–50개의 직교 축(orthogonal axis)으로 투영해 단일 유전자 잡음을 억제하면서 주요 세포 계통 구조를 포착합니다. 이웃 그래프, 배치 통합, 군집화는 모두 2D 도표가 아니라 이 20–50차원 PCA 공간이나 잠재 공간(latent space) 안에서 수행해야 합니다. 균일 다양체 근사 투영(Uniform Manifold Approximation and Projection, UMAP)과 t-SNE 같은 비선형 투영(nonlinear projection)은 국소 군집 위상(local cluster topology)을 시각적으로 점검하기 위해서만 잠재 좌표(latent coordinates)를 2D 산점도로 압축합니다. 2D 투영은 필연적으로 전역 군집 간 거리, 군집 면적, 궤적 길이를 왜곡하므로 분석가는 UMAP 평면에서 정량적인 생물학적 거리나 발달 순서를 직접 읽어서는 안 됩니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)). 이웃 거리 상관관계를 검정해 2D UMAP이나 t-SNE 임베딩(embedding)에서 원래의 이웃 관계가 제대로 보존되지 않은 세포를 식별하는 순열 기반 진단 도구(permutation-based diagnostic)인 **scDEED**는 임베딩을 직접 검증해 원칙적인 하이퍼파라미터(hyperparameter) 선택을 통해 *Hydra* 데이터셋의 임베딩에서 이웃 관계가 제대로 보존되지 않은 세포 비율을 4.77%에서 0.51%로, CAR-T 데이터셋에서는 1.81%에서 0.09%로 낮추었습니다([Xia et al. 2024](https://doi.org/10.1038/s41467-024-45891-y)).

<iframe src="../assets/animations/cell-map.html" title="카운트 행렬의 열이 점이 되고 비슷한 세포의 점들이 지도 위에서 집단으로 모이는 과정" loading="lazy" style="display:block;width:100%;height:577px;margin:1.5em 0 1em;border:0">

![카운트 행렬의 열이 점이 되고 비슷한 세포의 점들이 지도 위에서 집단으로 모이는 과정](../assets/animations/cell-map.png)

</iframe>

이 애니메이션은 세포 90개와 유전자 60개로 이루어진 모의 자료(이 중 8개 유전자를 표시)에서 이러한 단계를 실행합니다. 점 하나가 세포 하나입니다. 각 세포는 PCA로 축소된 값을 이용해 가장 비슷한 이웃과 연결됩니다. 그다음 UMAP이 연결된 점들을 끌어당기고 나머지를 밀어내어 세 집단이 드러납니다. 마커 유전자(marker gene)는 각 집단이 어떤 세포 유형인지 알려 주며 같은 집단 분류에 따라 행렬의 열 순서가 재배열됩니다. 어떤 세포들이 서로 옆에 놓이는지는 유익한 정보이지만 지도의 방향이나 집단 사이의 거리를 과도하게 해석해서는 안 됩니다.

세포를 이산적인 집단으로 분할하기 위해 분석가는 PCA 공간이나 배치 통합 잠재 공간에서 k-최근접 이웃 그래프(k-nearest-neighbor graph, kNN graph; 각 세포를 약 15–30개의 최근접 이웃과 연결)를 구축하고 그래프 커뮤니티 검출(graph community detection)을 적용합니다. Louvain 알고리즘은 연결이 부실하거나 내부가 단절된 군집을 만들 수 있는 반면 **Leiden 군집화**(Leiden clustering)는 잘 연결된 커뮤니티를 보장하며 해상도 매개변수(resolution parameter)로 넓은 세포 계통을 잡을지 세밀한 세포 상태를 잡을지 조절하므로 현대 워크플로는 Louvain보다 Leiden을 선호합니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)). 군집에 생물학적 정체성을 부여할 때는 표준 세포 계통 마커(T세포의 *CD3D*와 *CD3E*, B세포의 *CD19*와 *MS4A1*, 대식세포와 단핵구의 *CD68*과 *CD14*, 신경세포의 *MAP2*와 *SYP* 등)와 SingleR이나 CellTypist 같은 자동 참조 기반 레이블 전이(reference transfer) 도구를 함께 사용합니다. 이 단계의 differential expression 검정에서는 두 가지 통계적 함정이 자주 결과를 왜곡합니다. 첫째, 군집을 만든 바로 그 발현 행렬에서 군집 마커 유전자를 검정하면 데이터의 이중 사용("double-dipping")으로 인해 선택 후 추론에서 p-value의 유효성이 훼손되어 통계적 유의성이 과장될 수 있으므로 마커 통계량은 기술통계적 순위 산정에 활용하고 새로운 집단은 독립 코호트나 분석으로 검증해야 합니다([Heumos et al. 2023](https://doi.org/10.1038/s41576-023-00586-w)). 둘째, 무엇을 독립적인 반복 표본으로 보는지가 중요합니다. 환자군과 대조군을 비교할 때 총 4명에게서 같은 유형의 세포를 한 사람당 1,000개씩 측정하면 세포는 4,000개여도 독립적인 참여자는 4명입니다. 세포를 모두 독립 표본으로 취급하면 의사반복(pseudoreplication)이 생깁니다. Squair와 동료들이 반복 표본의 표지(replicate label)를 뒤섞자 골수 단핵세포(bone marrow mononuclear cell) 자료 한 건에서는 유전자의 98.2%에서 발현량의 분산이 줄었고 분석한 46개 자료 모두에서 유전자별 분산의 평균이 줄었습니다([Squair et al. 2021](https://doi.org/10.1038/s41467-021-25960-2)). **pseudobulk** 분석에서는 사람마다 같은 유형의 세포에서 얻은 유전자별 관측값을 합산한 뒤 두 집단을 비교합니다(**그림18-12**). 같은 사람에게서 여러 번 측정했다면 dreamlet 분석 패키지에서처럼 관측값의 정밀도에 따라 가중치를 주는 linear mixed model(LMM)로 반복 측정값 사이의 상관관계를 반영할 수 있습니다([Hoffman et al. 2026](https://doi.org/10.1038/s41467-026-75680-8)).

![사람 네 명과 그 아래 세포 무리, 그리고 무리마다 원 하나](../assets/figures/ch18_fig12_people_not_cells.png)

**그림 18-12. 반복의 단위인 사람.** 네 사람에게서 같은 유형의 세포를 1,000개씩 얻었으며 그 가운데 250개씩 그렸습니다. Pseudobulk에서는 유전자마다 한 사람의 세포에서 얻은 카운트를 모두 더합니다. 그러면 세포 2,000개와 2,000개가 아니라 값 두 개와 두 개를 비교하게 됩니다.

<iframe src="../assets/interactive/ch18-pca-umap-explorer.html" title="PCA와 UMAP 투영 및 마커 유전자 발현 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:729px;margin:1.5em 0 1em;border:0">

![이웃 수와 면역 마커 유전자 발현값 표시에 따라 선형 PCA와 UMAP 임베딩을 비교하는 인터랙티브 산점도](../assets/interactive/ch18-pca-umap-explorer.png)

</iframe>

선형 PC1–PC2 중첩과 서로 다른 이웃 수(`n_neighbors` = 5, 15, 50)를 적용한 비선형 UMAP 투영에 표준 PBMC 마커(*CD3E*, *MS4A1*, *CD14*, *NKG7*, *FOXP3*) 발현값을 표시해 함께 대비해 보면 임베딩 매개변수에 따라 군집 분절(cluster fragmentation)과 2D 군집 중심(centroid) 간 거리 비율이 모두 어떻게 변하는지 확인할 수 있으며 이는 정량적 군집화와 통계 추론이 고차원 PCA 공간이나 잠재 공간에 머물러야 하는 이유를 보여 줍니다. **RNA velocity**는 스플라이싱(splicing) 전후의 RNA 양을 바탕으로 유전자 발현량이 곧 어느 방향으로 변할지 추정합니다([La Manno et al. 2018](https://doi.org/10.1038/s41586-018-0414-6), [Bergen et al. 2020](https://doi.org/10.1038/s41587-020-0591-3)). 유전자에서는 먼저 인트론이 남아 있는 스플라이싱 전 RNA가 만들어집니다. 이 RNA에서 인트론이 빠지면 스플라이싱된 RNA가 됩니다. 스플라이싱된 RNA는 나중에 분해됩니다. 발현량이 일정할 때보다 스플라이싱 전 RNA가 많으면 그 유전자의 발현이 늘고 있다고 봅니다. 적으면 줄고 있다고 봅니다(**그림18-13**). 속도 상수(rate constant)나 정상 상태(steady state)에 관한 가정이 맞지 않으면 변화 방향까지 틀릴 수 있습니다([Bergen et al. 2021](https://doi.org/10.15252/msb.202110282)). 이 추정값은 같은 세포를 나중에 다시 관찰한 기록과 구별해야 합니다.

![유전자, 스플라이싱 전과 후의 RNA, 그리고 점선 대각선의 위아래로 도는 세포의 고리](../assets/figures/ch18_fig13_direction_from_unspliced_rna.png)

**그림 18-13. 유전자의 다음 변화를 알려 주는 스플라이싱 전 RNA.** (a) 유전자에서 인트론(호박색)이 있는 RNA가 만들어집니다. 스플라이싱으로 인트론이 없어진 RNA는 나중에 분해됩니다. (b) 점은 한 번씩 측정한 서로 다른 세포입니다. 가로는 스플라이싱된 RNA, 세로는 스플라이싱 전 RNA의 양이며 점선에서는 둘이 균형을 이룹니다. 점선 위의 세포는 스플라이싱 전 RNA가 많아 발현이 늘고 있고(청록색), 아래의 세포는 적어 발현이 줄고 있습니다(산호색). 화살표는 추정한 방향이며 한 세포를 시간에 따라 추적한 기록이 아닙니다. 곡선은 예시입니다.

---

## 멀티모달 프로파일링, perturbation 스크리닝, spatial transcriptomics 및 아틀라스 규모

### 동일 세포 기반 멀티모달 분석과 전장 유전체 규모 Perturb-seq

조직을 해리하여 얻은 세포를 분석하는 scRNA-seq는 어느 한순간 세포의 전사 산출물만 포착하므로 함께 측정하지 않으면 염색질 상태, 표면 단백질(surface protein) 존재량, 유전자 기능 변화가 표현형에 미치는 인과적 영향은 관측되지 않은 채 남습니다. 동일 세포 기반 멀티모달 분석은 같은 세포나 핵 안에서 두 종류의 분자 정보에 동시에 바코드를 붙여 이 한계를 극복합니다(**그림18-14**). 10x Multiome(snRNA-seq와 snATAC-seq 결합), SHARE-seq([Ma et al. 2020](https://doi.org/10.1016/j.cell.2020.09.056)), ISSAAC-seq([Xu et al. 2022](https://doi.org/10.1038/s41592-022-01601-4)) 같은 염색질-발현 동시 측정 플랫폼은 동일한 핵에서 인핸서 접근성과 전사산물 카운트를 함께 측정해 *cis*-조절 peak와 표적 유전자 활성화 사이의 연관성을 추정할 수 있습니다. 시퀀싱 기반 전사체 및 에피토프(epitope) 세포 색인법인 **CITE-seq**(Cellular Indexing of Transcriptomes and Epitopes by Sequencing)는 폴리(A) mRNA 프로파일링에 수십에서 수백 종의 세포 표면 단백질을 표적하는 올리고뉴클레오타이드 바코드 항체를 결합해 mRNA 수준에서는 차이가 뚜렷하지 않더라도 세포 표면 단백질 발현 양상이 서로 다른 면역 아집단을 구분합니다. Seurat v4의 **가중 최근접 이웃**(Weighted Nearest Neighbors, WNN)은 세포별 모달리티 가중치를 학습해 RNA와 단백질 데이터에서 각각 정의한 세포 간 이웃 관계를 통합하며([Hao et al. 2021](https://doi.org/10.1016/j.cell.2021.04.048)) 이러한 역량은 이제 다중 분석 멀티모달 벤치마크 전반에서 평가되고 있습니다([Liu et al. 2025a](https://doi.org/10.1038/s41592-025-02856-3)). 단일세포 해상도에서 인과적 유전자 기능을 직접 검정하기 위해 **Perturb-seq**는 pooled CRISPR interference(CRISPRi) 또는 CRISPR activation(CRISPRa) 스크리닝을 액적 scRNA-seq와 결합해 각 세포 안에서 perturbation에 사용된 가이드 RNA의 바코드와 그에 따른 전체 전사체를 함께 측정하며 초기 프로토콜에서는 감염다중도(multiplicity of infection, MOI) 0.35–0.63 조건에서 94–98%의 가이드 포획률을 기록했습니다([Dixit et al. 2016](https://doi.org/10.1016/j.cell.2016.11.038)). 이 접근법을 전장 유전체 규모로 확장한 연구에서는 K562 세포의 발현 유전자 9,866개와 K562 및 RPE1 세포주의 공통 필수 유전자(essential gene) 2,057개에 걸쳐 250만 개 이상의 세포를 프로파일링했습니다. 이 연구는 perturbation 조건당 평균 100개 이상의 세포와 중앙값 85.5%–91.6%의 표적 유전자 발현 억제율(target knockdown)을 달성했으며 전체 perturbation 조건의 31.1%에서 측정 가능한 전사체 표현형 변화가 관찰되었고 이들 perturbation 유전자는 64개의 기능적 유전자 군집으로 분류되었습니다(**그림18-15**; [Replogle et al. 2022](https://doi.org/10.1016/j.cell.2022.05.013)). 이 전략은 이후 일차 인간 CD4+ T세포의 전장 유전체 규모 스크리닝으로까지 확장되었습니다([Zhu et al. 2026](https://doi.org/10.1016/j.cell.2026.08.002)).

![RNA, 열린 DNA, 표면 단백질, 가이드 가운데 색칠한 부분이 서로 다른 같은 세포 네 개](../assets/figures/ch18_fig14_what_each_assay_reads.png)

**그림 18-14. 같은 세포에서 서로 다른 부분을 읽는 분석법.** 색이 있는 부분은 읽고 회색 부분은 읽지 않습니다. 네 방법 모두 RNA(남색)를 읽습니다. Multiome은 열린 DNA(호박색)도 읽으며 분리한 핵을 씁니다. CITE-seq는 바코드를 단 항체로 표면 단백질(산호색)을 함께 측정합니다. Perturb-seq는 어느 유전자를 바꾸었는지 알려 주는 가이드(청록색)를 함께 읽습니다.

![색이 섞인 세포가 든 접시, 가이드별로 줄을 세운 세포, 31.1%를 채운 고리, 점 64개](../assets/figures/ch18_fig15_a_screen_in_one_dish.png)

**그림 18-15. 접시 하나에서 유전자 수천 개를 시험하는 Perturb-seq.** (a) 세포마다 가이드(색)를 하나씩 받고 함께 자랍니다. 시퀀싱으로 세포의 가이드를 읽으므로 가이드가 같은 세포끼리 묶어 비교할 수 있습니다. 가이드와 세포의 수는 모식적으로 나타냈습니다. (b) 전장 유전체 규모의 스크리닝에서 perturbation의 31.1%가 세포의 RNA를 측정할 수 있을 만큼 바꾸었습니다(왼쪽). 해당 유전자는 기능에 따라 64개 군집을 이룹니다(오른쪽). 자료: [Replogle et al. 2022](https://doi.org/10.1016/j.cell.2022.05.013).

### 세포하 수준 spatial transcriptomics와 수백만에서 5억 세포 규모 아틀라스

기계적 및 효소적 조직 해리는 본래의 미세해부학적 좌표(microanatomical coordinates)를 파괴해 세포를 공간적으로 인접하여 신호를 주고받는 세포와 세포 외 niche(세포의 상태와 기능에 영향을 주는 국소 미세환경)에서 떼어 놓습니다. **세포하 수준 spatial transcriptomics**는 두 가지 뚜렷한 기술 갈래를 통해 1마이크로미터 미만에서 수 마이크로미터 해상도로 온전한 조직 구조를 보존합니다. 시퀀싱 기반 spatial transcriptomics(sST)는 공간 바코드가 배열된 어레이 위에 폴리아데닐화 전사산물이나 프로브 혼성화 전사산물을 포획하는 반면 이미징 기반 spatial transcriptomics(iST)는 반복적 형광 *in situ* 혼성화(cyclic fluorescence *in situ* hybridization)를 통해 온전한 조직 절편 안에서 수백에서 수천 개의 전사산물을 광학적으로 해독합니다. 대장암, 간세포암, 난소암에 걸쳐 813만 개 세포를 대상으로 수행한 체계적 벤치마크에서는 신선 동결(fresh-frozen) 전체 전사체 Stereo-seq v1.3(0.5 μm 스폿) 및 포르말린 고정 파라핀 포매(formalin-fixed paraffin-embedded, FFPE) Visium HD(18,085개 유전자 프로브 패널을 덮는 2 μm 크기의 공간 bin, 즉 공간 좌표를 기준으로 정의한 2차원 집계 단위)를 고다중화(high-plex) FFPE 이미징 플랫폼인 CosMx 6K(6,175개 유전자) 및 Xenium 5K(5,001개 유전자; **그림18-16a**)와 비교했습니다([Ren et al. 2025](https://doi.org/10.1038/s41467-025-64292-3)). 이 병렬 암 벤치마크에서는 이미징 플랫폼이 단일세포 경계와 세부 세포 계통 해상도에서 강점을 보인 반면 시퀀싱 기반 어레이는 전체 전사체 정보를 이용한 조직 내 영역별 발현 특성과 생물학적 경로의 발굴에 강점을 보였습니다. 총 502만 개 세포와 해독 전사산물 3억 9,460만 개를 아우르는 33개 FFPE 보관 인간 조직에 대한 별도의 후속 평가 연구에서는 비교 플랫폼에서 공통으로 측정한 유방암 관련 유전자에 대해 Xenium이 가장 낮은 FDR과 함께 전사산물 검출량 중앙값에서 MERSCOPE보다 20배 높았고 세포가 밀집된 조직에서의 cell segmentation(개별 세포의 경계를 식별하고 분리하는 과정) 정밀도는 Xenium과 CosMx가 모두 0.90(MERSCOPE는 0.83)에 도달했으며 벌크 The Cancer Genome Atlas(TCGA) 발현 상관관계는 CosMx가 0.80으로 Xenium(0.64)과 MERSCOPE(0.55)를 앞섰습니다(**그림18-16b**; [Wang et al. 2025c](https://doi.org/10.1038/s41467-025-64990-y)). 이러한 공간 기술의 발전과 나란히 해리 단일세포 및 perturbation 저장소는 10년도 채 되지 않아 규모가 거의 4 orders of magnitude, 즉 약 1만 배에 가까운 수준으로 증가했습니다. 75,000개 세포의 정상 폐 아틀라스(58개 집단; [Travaglini et al. 2020](https://doi.org/10.1038/s41586-020-2922-4)), Tabula Sapiens 1.0(483,000개 세포, 24개 조직), Tabula Sapiens 2.0(114만 개 세포, 28개 조직, 24명 공여자, 182개 세부 유형; [Tabula Sapiens Consortium 2026](https://doi.org/10.1016/j.cell.2026.08.010)), 인간 폐 세포 아틀라스(240만 개 세포, 486명 공여자; [Sikkema et al. 2023](https://doi.org/10.1038/s41591-023-02327-2)), 전장 유전체 규모 Perturb-seq(250만 개 세포; [Replogle et al. 2022](https://doi.org/10.1016/j.cell.2022.05.013))에서 출발해 CZ CELLxGENE Discover(1,550개 이상 데이터셋과 449개 조직에 걸쳐 고유 세포 9,360만 개 및 총 1억 6,930만 개 세포; [CZI Cell Science Program 2025](https://doi.org/10.1093/nar/gkae1142)), Tahoe-100M(약물 처리로 perturbation을 유도한 세포 1억 60만 개; [Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035)), scBaseCount(27종 생물과 75개 조직에 걸친 AI 에이전트가 큐레이션한 세포 5억 200만 개; [Youngblut et al. 2026](https://doi.org/10.1016/j.cell.2026.08.025))로 확장되었습니다. 이러한 노력은 모두 인간 세포 아틀라스(Human Cell Atlas)가 처음 제시한 수십억 세포 목표를 향해 꾸준히 나아가고 있습니다([Regev et al. 2017](https://doi.org/10.7554/elife.27041); **그림18-17**).

![촘촘한 격자, 성긴 격자, 낱개의 점과 함께 그린 같은 세포와 0.80, 0.64, 0.55의 막대](../assets/figures/ch18_fig16_a_cell_on_the_grid.png)

**그림 18-16. 세포를 작은 칸으로 나누거나 분자를 낱개로 보는 공간 분석.** (a) 너비 10 µm인 세포를 비율에 맞게 그렸습니다. Stereo-seq(왼쪽)와 Visium HD(가운데)는 세포의 경계와 상관없는 격자 위에서 RNA를 포획합니다. Xenium과 CosMx(오른쪽)는 RNA 분자를 하나씩 보여 주며 색은 유전자를 나타냅니다. (b) 보관 조직 33개를 다룬 연구에서 TCGA 종양의 벌크 RNA와 비교한 상관계수이며 왼쪽부터 CosMx, Xenium, MERSCOPE입니다. 자료: [Wang et al. 2025c](https://doi.org/10.1038/s41467-025-64990-y).

![폐 아틀라스, Tabula Sapiens, 인간 폐 세포 아틀라스, Perturb-seq의 작은 정사각형과 그 옆 세포 100.6, 169.3, 502백만 개의 큰 정사각형](../assets/figures/ch18_fig17_atlases_to_scale.png)

**그림 18-17. 수만 개에서 수억 개로 늘어난 세포 자료.** 정사각형의 넓이는 세포의 수이며 단위는 백만 개입니다. 호박색은 perturbation을 준 세포입니다. CELLxGENE에서 진한 정사각형은 중복을 뺀 고유 세포입니다. Tabula Sapiens는 2.0판입니다. 자료: [Travaglini et al. 2020](https://doi.org/10.1038/s41586-020-2922-4), [Tabula Sapiens Consortium 2026](https://doi.org/10.1016/j.cell.2026.08.010), [Sikkema et al. 2023](https://doi.org/10.1038/s41591-023-02327-2), [Replogle et al. 2022](https://doi.org/10.1016/j.cell.2022.05.013), [CZI Cell Science Program 2025](https://doi.org/10.1093/nar/gkae1142), [Zhang et al. 2026a](https://doi.org/10.1016/j.cell.2026.08.035), [Youngblut et al. 2026](https://doi.org/10.1016/j.cell.2026.08.025).

---

## 사례 연구: 정상 기준 아틀라스에서 통합 합의에 이르는 인간 폐 세포 아틀라스

인간 폐의 분자 기준 아틀라스를 구축한 과정은 잘 설계된 단일 정상 아틀라스의 성과와 함께 희귀 세포 계통 및 질환 비교에 다중 코호트 합의 통합이 왜 필수적인지를 모두 보여 줍니다. 국소 종양 제거를 위해 폐엽 절제술을 받은 공여자 3명(폐섬유증 환자 0명)으로부터 조직학적으로 정상인 폐 조직을 확보해 약 75,000개의 폐 세포(10x Chromium 3′ v2로 분석한 65,662개와 전장 Smart-seq2로 분석한 9,404개)와 별도로 약 5,000개의 순환 혈액 세포를 프로파일링했습니다([Travaglini et al. 2020](https://doi.org/10.1038/s41586-020-2922-4)). 액적 방식의 처리량과 Smart-seq2의 민감도를 결합해 15개 상피, 9개 내피, 9개 기질, 25개 면역 세포 계통에 걸친 58개 뚜렷한 폐 세포 집단을 구분했으며 고전적으로 알려진 45개 폐 세포 유형 중 41개를 재확인하고 모세혈관 내피세포(capillary endothelial cell, 약 23%)에서 희귀 폐 ionocyte(0.01%)에 이르는 14개의 새로운 아집단을 규명하는 한편 가스 교환을 담당하는 1형 폐포 세포(alveolar type 1 cell, AT1)와 폐 표면활성물질(pulmonary surfactant)을 생성하는 2형 폐포 세포(alveolar type 2 cell, AT2) 및 기저 세포(basal cell) 아형을 구분했습니다. 정상 공여자 3명을 넘어 개인 간 다양성과 폐 병리를 정량화하려면 서로 다른 chemistry와 연구실의 연구들을 통합해야 했습니다. 인간 폐 세포 아틀라스(HLCA; [Sikkema et al. 2023](https://doi.org/10.1038/s41591-023-02327-2))는 49개 데이터셋의 486명 개체에서 모은 240만 개 세포를 공통 기준으로 통합했으며 그 중심에는 14개 데이터셋, 107명 공여자, 584,444개 세포로 구성된 61개 합의된 세포 유형 및 상태 분류의 정상 조직 기반 핵심 참조 데이터셋이 놓여 있습니다. HLCA 핵심 참조 데이터셋의 전문가 합의 레이블을 각 기여 연구의 원래 주석과 비교하자 단일 연구 주석의 불일치 정도가 드러났습니다. 전체 세포의 41%만 원래 레이블과 일치했고 28%는 더 세밀한 상태로 정교화되었으며 31%는 대폭 변경되거나 재분류되었습니다(**그림18-18a**). 이 핵심 참조 데이터셋에서 통합 알고리즘을 벤치마킹한 결과 비지도 Harmony와 Seurat RPCA는 초희귀 기도 상피 집단을 더 큰 인접 군집에 통합하여 구분하지 못했지만 준지도 scANVI는 폐 ionocyte(0.08%), 신경내분비 세포(0.02%), 터프트 세포(0.01%)를 온전히 보존했습니다(**그림18-18b**). 이후 특발성 폐섬유증(idiopathic pulmonary fibrosis)을 비롯한 10종 이상의 폐 질환을 다루는 180만 개 추가 세포를 정상 HLCA 핵심 참조 데이터셋에 투영하자 연구 배치 효과를 질환 생물학으로 오인하지 않으면서도 독립 환자 코호트 전반에서 공유되는 섬유화 관련 대식세포 상태와 비정상적 상피 재구성을 정확히 포착할 수 있었습니다.

![폐 옆에서 처음 이름에서 합의한 이름으로 이어지는 41%, 28%, 31%의 띠와, 희귀 세포가 따로 있거나 섞여 있는 지도 두 개](../assets/figures/ch18_fig18_new_names_and_rare_cells.png)

**그림 18-18. 이름을 바꾸고 희귀 세포를 지킨 공동 아틀라스.** (a) 전문가들이 공통 이름에 합의했을 때 폐 세포 584,444개의 처음 이름(왼쪽)이 어떻게 되었는지 보여 줍니다. 위에서부터 이름이 같은 세포, 더 세밀한 이름을 얻은 세포, 다른 이름으로 바뀐 세포입니다. (b) 기도의 희귀 세포 세 유형과 아틀라스에서 차지하는 비율입니다. 위에서부터 ionocyte, 신경내분비 세포, 터프트 세포입니다. scANVI로 통합하면(왼쪽) 따로 남지만 Harmony와 Seurat RPCA에서는(오른쪽) 가까운 큰 집단(회색)에 합쳐졌습니다. 지도는 모식도입니다. 자료: [Sikkema et al. 2023](https://doi.org/10.1038/s41591-023-02327-2).

---

## 사례 연구: 신경퇴행성 질환과 자폐스펙트럼장애의 단일세포 후성유전체학

GWAS와 전장 유전체 시퀀싱(whole-genome sequencing) 연구에 따르면 신경정신질환(neuropsychiatric disorder) 및 신경퇴행성 질환의 위험 유전변이 중 90% 이상이 비코딩 DNA에 위치하므로 어느 뇌 세포 유형이 해당 조절 영역을 열어 두는지 규명하는 일이 시급합니다. 성인 인간 뇌의 신피질(isocortex), 선조체(striatum), 해마(hippocampus), 흑질(substantia nigra) 등 4개 해부학적 영역(10개 표본)에서 70,631개 단일핵의 scATAC-seq와 39명 공여자의 벌크 ATAC-seq를 나란히 프로파일링해 186,559개 벌크 peak 대비 359,022개 재현 가능 scATAC-seq peak를 확인했습니다([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x)). 벌크 peak의 89%는 단일세포 목록에 나타났지만 scATAC-seq peak 중 벌크 조직에서 검출된 비율은 34%(66%는 scATAC 전용)에 불과했고 60% 이상(221,062개)이 세포 유형 특이적이며 48%(172,111개)가 단 하나의 주요 세포 분류군에만 국한되었습니다(**그림18-7b**). 세포 유형별로 구분한 열린 염색질 peak를 기준으로 GWAS 유전력(heritability)을 분할한 결과 알츠하이머병에서 뚜렷한 생물학적 사실이 드러났습니다. 알츠하이머병의 유전적 위험 신호는 excitatory neuron이 아닌 microglia의 접근 가능한 염색질 영역에서 강한 heritability enrichment(해당 genome 영역이 기대 수준보다 큰 유전력 기여를 보이는 현상)를 나타내 선천성 신경면역 조절(innate neuroimmune regulation)의 관련성을 시사한 반면 파킨슨병(Parkinson's disease)은 해당 성인 뇌 패널에서 어느 주요 세포 분류군에서도 뚜렷한 heritability enrichment를 보이지 않았습니다([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x)). 자폐스펙트럼장애(ASD) 같은 신경발달 질환을 연구하려면 태아 대뇌 피질 형성기(fetal corticogenesis)와 출생 후 성숙기 사이에 조절 활성이 급격히 변하므로 전용 발달 및 피질 코호트가 필요합니다. 발달 중인 인간 태아 대뇌 피질에서 얻은 57,868개 세포의 scRNA-seq 데이터와 31,304개 세포의 scATAC-seq 데이터를 통합 분석한 연구에서는 657,930개 접근 가능한 염색질 peak와 64,878개 *cis*-조절 요소-유전자 연결을 지도화한 뒤 BPNet 단일 염기 해상도 합성곱 모델(convolutional model, 9장)을 적용해 피질 신경발생(cortical neurogenesis) 중 전사인자(transcription factor) 결합 motif(특정 분자 인식이나 조절 기능과 관련된 서열 패턴)를 교란할 것으로 예측되는 ASD 관련 희귀 비코딩 *de novo* mutation의 우선순위를 매겼습니다([Trevino et al. 2021](https://doi.org/10.1016/j.cell.2021.07.039)). 출생 후 피질에서 이 발달 지도를 보완한 연구에서는 사후 ASD 및 대조군 공여자 63명의 단일핵 591,043개를 분석해 35개 피질 군집 전반에서 3,485개 differentially expressed gene을 확인했으며 snATAC-seq TOBIAS 전사인자 결합 footprinting(DNA 접근성 패턴을 이용해 단백질의 DNA 결합 흔적을 추론하는 방법)을 뒷받침으로 상층 L2/3 excitatory neuron과 반응성 astrocyte(reactive astrocyte) 및 microglia의 관여를 규명했습니다([Wamsley et al. 2024](https://doi.org/10.1126/science.adh2602)). 이 세 연구([Corces et al. 2020](https://doi.org/10.1038/s41588-020-00721-x), [Trevino et al. 2021](https://doi.org/10.1016/j.cell.2021.07.039), [Wamsley et al. 2024](https://doi.org/10.1126/science.adh2602))를 종합하면 전체 피질 균질액이 해석 불가능한 평균으로 뒤섞어 버리는 신경세포와 아교세포에 각각 관련된 질환 기전을 구분할 수 있습니다.

---

## 아틀라스 규모에서의 표현 학습 요구 사항

앞 절들에서 살펴본 분석 워크플로는 코호트가 만 개 세포에서 수천만 또는 수억 개 세포로 확장될 때 고전적 단일 연구 파이프라인에 부담을 주는 다섯 가지 구조적 요구를 드러냅니다. 첫째, CZ CELLxGENE Discover(고유 세포 9,360만 개), Tahoe-100M(1억 60만 개 세포), scBaseCount(5억 200만 개 세포) 같은 저장소에서는 행렬 크기가 수십억 개의 0이 아닌 항목으로 불어나므로 GPU 가속 희소 알고리즘과 공유 잠재 표현(latent representation)이 필수적입니다. 둘째, scRNA-seq(85–95%가 0)와 scATAC-seq(95–98%가 0) 행렬의 높은 희소성은 실제 생물학적 비발현 또는 염색질 비접근성과 확률적 포아송 표본추출에 따른 검출 실패가 모두 0값으로 관측되는 데서 비롯되므로 대규모 세포 집합 전반에서 통계적 정보 공유가 이루어지지 않으면 쌍별 유전자 상관관계가 잡음에 취약합니다. 셋째, L0 ambient RNA와 doublet에서 L3 다기관 배치 간 체계적 차이에 이르는 기술적 nuisance 층은 각 연구를 고립해 분석할 경우 생물학적 신호를 압도할 수 있습니다. 넷째, 조직은 공여자, 연령, perturbation에 따라 달라지는 이산적 세포 계통과 연속적 활성화 또는 발달 구배로 동시에 조직됩니다. 다섯째, RNA 발현을 chromatin accessibility, 표면 에피토프, 유전적 perturbation, 세포하 공간 좌표와 결합하려면 0.01–0.08%에 불과한 희귀 상피 아집단을 잃지 않으면서 이질적인 특성 공간을 정합할 수 있는 아키텍처가 필요합니다.

세포 구성의 영향을 받는 벌크 평균을 UMI 중복 제거 카운트 행렬로 대체하고 해석적 Pearson 잔차와 공여자 수준 pseudobulk 검정으로 L0–L4 기술적 및 생물학적 nuisance 구조를 통제하며 scDEED로 2D 투영을 검증하고 멀티모달, Perturb-seq, 세포하 수준 spatial transcriptomics 분석을 통합함으로써 개별 조직 생검은 정량적인 세포 아틀라스로 탈바꿈합니다. 이러한 아틀라스가 공여자와 종을 넘어 수억 개 프로파일 규모로 확장되면서 단일 연구 군집화는 분명한 확장성(scalability)과 다른 데이터셋에 대한 전이 가능성(transferability)의 한계에 부딪힙니다. 이는 19장부터 22장에 걸쳐 다룰 사전학습된 단일세포 파운데이션 모델의 등장을 이끌었으며 동시에 진정한 진보를 가늠할 필수 기준 모델(baseline)로 남는 고전적 PCA, 로지스틱 회귀(logistic regression), scVI, pseudobulk 분석과의 균형 잡힌 비교를 요구합니다.
