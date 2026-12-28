# 6장. 진화적 보존과 전통적 예측 도구

1975년 Mary-Claire King과 Allan Wilson은 분자 진화학의 판도를 바꾼 인간과 침팬지 단백질 비교 연구를 발표했습니다. 헤모글로빈, 시토크롬 c, 혈청 알부민을 포함한 44개 단백질에서 인간과 침팬지의 아미노산 서열은 약 99% 동일한 것으로 밝혀졌습니다([King & Wilson 1975](https://doi.org/10.1126/science.1090005)). 그럼에도 두 종 사이에는 뚜렷한 해부학적, 인지적, 발생학적 차이가 존재합니다. King과 Wilson은 그 해답이 단백질 자체가 아니라 발생 과정에서 유전자가 언제, 어디서, 얼마나 강하게 발현되는지 제어하는 조절 서열(regulatory sequence)에 있다고 제안했습니다. 이 비교 연구는 계산 유전체학의 핵심 원리도 뚜렷이 드러냈습니다. 수백만 년의 분기 동안 변하지 않고 보존된 서열은 유해한 mutation이 생존과 번식에 불리하게 작용하여 정화 선택(purifying selection)에 의해 여러 세대에 걸쳐 제거되기 때문에 그대로 유지됩니다. 반대로 먼 계통 사이에서 자유롭게 달라지는 염기는 측정 가능한 적합도(fitness) 손실 없이 치환(substitution)을 견딥니다. 현생 genome 전반에 새겨진 이 자연 진화 기록을 읽어 내면 느리고 값비싼 실험 검증에 착수하기 전에 비교 서열 데이터만으로 기능적 염기의 우선순위를 매길 수 있습니다.

---

## 보존 기반 우선순위화의 생물학적 과제

현대의 전장 유전체 시퀀싱(whole-genome sequencing, WGS)은 환자 한 명당 대략 450만에서 500만 개의 유전변이(variant)를 산출하며 집단 allele 빈도(allele frequency) 필터링을 거친 뒤에도 수천 개의 희귀 코딩 및 조절 후보가 남습니다. 직접적인 실험 검증으로는 임상 일정 안에 모든 후보를 평가할 수 없습니다. 배양 세포나 모델 생물을 이용한 기능 검증 실험(functional assay)은 수주에서 수개월과 변이 하나당 미화 약 2,000달러에서 10,000달러 이상의 비용을 요구하므로 수천 개 변이를 모두 시험하는 일은 임상 예산을 훨씬 넘어섭니다. 또한 많은 인간 단백질과 조직 특이적 인핸서(enhancer)는 활성이 배아 세포 상태나 온전한 장기 생리에 좌우되므로 접근 가능한 세포주에서 충실히 모델링하기 어렵습니다. 분석이 성공하더라도 정상 효소 속도의 70–80%를 유지하는 식의 부분적 생화학 활성 감소는 gene dosage 민감성(gene dosage sensitivity)과 유전적 배경(genetic background)에 따라 유전자마다 다른 임상 결과를 낳습니다. 유해한 mutation에 맞서는 정화 선택 때문에 종 간에 DNA나 아미노산 서열이 유지되는 현상인 **진화적 보존**(evolutionary conservation)은 인간 집단 제약(human population constraint)과 결합해 자연 선택에 근거한 확장 가능한 계산 필터를 제공합니다. 척추동물, 포유류, 영장류 전반에서 어떤 염기가 보존되는지 그리고 수십만 명의 인간 집단에서 어느 유전자가 기대치 대비 유해한 mutation의 관찰 수 감소(depletion, 중립적인 mutation rate 모델에서 기대되는 수보다 실제 관찰되는 변이 수가 적은 현상)를 보이는지 측정함으로써 Sarah An 박사 같은 계산 유전학자는 수천 개의 환자 희귀 변이를 임상 검토용 상위 10–20개 후보로 압축할 수 있습니다. 이 과정에서 DNA 수준의 계통학적 보존 점수(phylogenetic conservation score: phyloP, phastCons, GERP++), 단백질 수준의 missense 예측기(SIFT, PolyPhen-2), 임상 필터링 파이프라인, 그리고 현대의 유전자 및 전장 유전체 제약 지표(pLI, LOEUF, `s_het`, regional missense constraint, Gnocchi)를 통합하며 각 접근법이 무너지는 한계까지 함께 고려합니다.

---

## 정화 선택과 다중 척도 보존

### 종 간 정화 선택

마지막 공통 조상의 단일 유전자에서 유래한 서로 다른 종의 상동 유전자(homologous gene)인 **ortholog**를 비교하는 일은 수세기에 걸쳐 필사되어 전해진 고대 원고들을 대조하는 작업과 흡사합니다. 장식 여백에는 필사 오류가 자유롭게 쌓이지만 내용이 바뀌면 문서의 효력을 잃는 핵심 법률이나 전례 구절은 변함없이 유지됩니다. 모든 인간 신생아는 양쪽 부모에게 없는 *de novo* mutation 약 70건을 지니고 태어나며([Karczewski et al. 2020](https://doi.org/10.1038/s41586-020-2308-7)) genome 전반에 끊임없이 변이를 주입합니다. Mutation이 필수 활성 부위(active site), 스플라이스 접합부(splice junction), 발생 인핸서를 망가뜨리면 보유자의 생존이나 번식이 저하되어 정화 선택이 여러 세대에 걸쳐 해당 allele을 제거합니다. 반면 중립적으로 진화하는 서열에서 mutation이 발생하면 유전적 부동(genetic drift)이 작용해 수백만 년에 걸쳐 계통들이 자유롭게 분기합니다. 인슐린 유전자(*INS*)는 정화 선택이 깊은 척추동물 진화 시간 동안 필수 기능을 어떻게 지켜 내는지 잘 보여 줍니다. 신호 펩타이드와 연결 C-펩타이드를 포함한 110개 아미노산의 프리프로인슐린(preproinsulin) 전구체 전체로 측정하면 인간 서열 동일성(sequence identity)은 침팬지와 98.2%(110개 잔기 중 108개), 생쥐 *Ins2*와 81.8%(생쥐 *Ins1*과는 79.1%), 닭과 70.0%, 제브라피시와 55.5%입니다. 51개 아미노산의 성숙 인슐린 호르몬(B사슬과 A사슬)으로 범위를 좁히면 보존은 한층 엄격해져 약 4억 3,000만 년의 분기 후에도 침팬지와 100%, 생쥐와 92.2%, 닭과 88.2%, 제브라피시와 72.5% 일치합니다. 후각 수용체 유전자나 색소 침착 조절 유전자처럼 제약이 약한 locus는 코딩 변화가 생존이나 생식력을 해치는 일이 드물어 훨씬 빠르게 분기합니다.

<iframe src="../assets/animations/evolution-filter.html" title="진화가 인슐린 유전자에 보존된 열을 남기는 과정" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![진화가 인슐린 유전자에 보존된 열을 남기는 과정](../assets/animations/evolution-filter.png)

</iframe>

**애니메이션: 추론된 공통 조상에서 현생 척추동물 6종으로 이어지는 인슐린 유전자(*INS*, B사슬 잔기 4–11)의 코딩 염기 24개 추적.** 실제 6종 서열 모두 정확히 동일한 아미노산 8개를 암호화하므로 진화 과정에서 유지된 서열 차이는 거의 모두 아미노산을 바꾸지 않는 동의 치환(synonymous substitution)이 발생한 코돈의 세 번째 염기 위치에 존재합니다. 막대 그래프는 UCSC hg38 `phyloP100way` 점수를 나타내며 알려진 신생아 당뇨병 mutation `p.Gly32Ser`는 강하게 보존된 염기에 위치합니다.

### 다중 척도 보존: 뉴클레오타이드, 단백질 및 구조

보존 정보는 세 가지 구별되는 생물학적 척도에서 예측 신호를 제공하며 각 척도는 서로 다른 유전변이 유형에 대응합니다(**그림6-1a**). 단일 뉴클레오타이드 수준에서는 phyloP, phastCons, GERP++ 같은 계통학적 도구가 현생 종 전반의 관찰 치환을 중립 진화 계통수(neutral evolutionary tree)와 비교하여 코딩과 비코딩(non-coding)을 가리지 않고 모든 유전체 좌표에 점수를 매깁니다. 아미노산 수준에서는 SIFT와 PolyPhen-2 같은 missense 예측기가 ortholog 단백질 서열, 곁사슬(side chain)의 물리화학적 특성, 3차원 구조 맥락을 분석해 특정 잔기 위치에서 특정 아미노산 치환이 허용되는지 묻습니다. 유전자 및 구간 수준에서는 pLI, LOEUF, regional missense constraint(유전자 내부의 구간별 missense 변이 제약), `s_het` 같은 인간 집단 제약 지표가 배경 mutation rate 기대치와 비교해 현대 인간 집단에서 유해한 mutation이 기대치보다 적게 관찰되는지(depletion) 정량화합니다. 각 지표가 측정하는 진화 과정이 다르므로 이러한 추정 대상(estimand)의 구분은 임상적으로 매우 중요합니다. 깊은 종 간 보존은 수억 년에 걸친 생화학적 제약을 포착하는 반면 인간 집단에서의 변이 불내성(population intolerance)은 현대 인간 집단에서 변이가 이형접합(heterozygous) 상태로 존재할 때 생물학적 적합도에 미치는 영향을 반영합니다. 따라서 한 유전자가 개별 코돈에서는 강한 종 간 보존을 보이면서도 인간 집단에서는 이형접합 loss-of-function(LoF) 변이의 관찰 수 감소를 전혀 나타내지 않을 수 있으며 이 생물학적 괴리는 이 장 후반부에서 다룰 열성 및 성인 발병 질환 유전자 해석의 핵심입니다(**그림6-1b**).

---

## 종 간 DNA 보존 점수

### Multiple Sequence Alignment와 현대 비교 유전체 목록

DNA 보존을 정량화하는 출발점은 삽입, 결실, 계통 분기 순서를 고려하면서 수십에서 수백 종에 걸쳐 진화적으로 대응하는 유전체 구간(orthologous genomic intervals)을 상동 열(homologous column)로 배치하는 **multiple sequence alignment**(MSA)입니다. 아래의 척추동물 6종 정렬에서 6번 열은 인간, 침팬지, 개, 닭, 제브라피시에서 아데닌을 유지하고 생쥐에서만 사이토신으로 한 차례 바뀌어 척추동물 전반의 강한 선택 제약을 시사합니다. 반면 5번 열은 포유류에서 구아닌, 조류와 어류에서 사이토신을 나타내어 느슨한 제약이나 계통 특이적 분기를 가리킵니다. 실제 전장 유전체 MSA는 넓은 진화 척도를 포괄하며 보존 점수가 탐지할 수 있는 생물학적 신호를 좌우합니다. 고전적인 UCSC 트랙은 약 5억 년의 진화에 걸친 척추동물 100종을 비교해 진화적으로 오래된 단백질 코딩(protein-coding) 엑손과 발생 조절 인핸서를 가려냅니다. 최근 컨소시엄 공개 자료는 포유류 및 영장류에 특이적인 진화적 신호를 구별하는 해상도를 크게 높였습니다. Zoonomia Project는 약 1억 년 범위에 걸친 태반 포유류 241종의 유전체 조립 서열(genome assembly)을 비교하여 ENCODE 후보 *cis*-조절 요소(candidate *cis*-regulatory element, cCRE) 924,641개와 전사인자(transcription factor) 결합 부위 1,560만 개를 특성화했습니다([Andrews et al. 2023](https://doi.org/10.1126/science.abn7930)). Zoonomia에 시퀀싱된 영장류 genome 239종을 결합한 441종 포유류 MSA는 더 깊은 척추동물 비교에서는 보이지 않던 영장류 계통에서만 제약을 받는 요소로서 접근 가능한 염색질 부위(accessible chromatin site) 111,318개, 전사인자 결합 부위 267,410개, 엑손 2,178개를 밝혀냈습니다([Kuderna et al. 2023](https://doi.org/10.1038/s41586-023-06798-8)). 계통학적 깊이(phylogenetic depth)가 모든 보존 점수의 statistical power와 수치 상한을 결정하므로 임상의와 연구자는 항상 어떤 종 패널에서 산출된 값인지 함께 보고합니다.

<iframe src="../assets/interactive/ch06-msa-conservation.html" title="6종 multiple sequence alignment와 분류군별 보존도 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:554px;margin:1.5em 0 1em;border:0">

![열 단위의 보존도와 분류군별 정렬 점수 상한을 강조해 보여 주는 척추동물 6종 DNA multiple sequence alignment 인터랙티브 뷰어](../assets/interactive/ch06-msa-conservation.png)

</iframe>

척추동물, 포유류, 영장류 분류군 패널 전반에서 불변 정렬 열을 단일 계통 치환(6번 열) 및 포유류와 조류 및 어류 사이의 서열 차이(5번 열)와 대조하면 종 계통수의 범위가 phyloP 상한과 영장류 특이적 요소 발견을 어떻게 결정하는지 알 수 있습니다.

### PhyloP, PhastCons 및 GERP++

세 가지 대표적인 계통학적 점수화 방법인 phyloP, phastCons, GERP++는 전장 유전체 MSA에서 상보적인 진화 신호를 추출합니다(**표6-1**). **PhyloP**(계통학적 p-value; [Pollard et al. 2010](https://doi.org/10.1101/gr.097857.109))는 우도비(likelihood ratio) 검정이나 스코어 검정(score test) 같은 통계 검정으로 각 개별 뉴클레오타이드 열을 중립 치환 모델(neutral substitution model)과 대조해 부호가 있는 −log₁₀ p-value를 보고합니다. 양의 phyloP 값은 중립 기대보다 느리게 진화하는 위치(정화 선택)를, 0 부근 값은 중립 모형에서 벗어났다는 근거가 약함을, 음의 값은 중립보다 빠른 진화를 가리킵니다. 수치 크기는 종 계통수의 깊이에 달려 있어 UCSC 100종 척추동물 트랙에서는 불변 코딩 위치의 점수가 +10을 넘는 반면 241종 포유류 Zoonomia phyloP는 약 +8.9에서 정점을 이루고 영장류만을 포함한 패널에서는 점수의 수치 상한이 더 낮습니다([Kuderna et al. 2023](https://doi.org/10.1038/s41586-023-06798-8)). 예를 들어 대표적인 낭포성 섬유증의 채널 개폐 기능에 영향을 주는 mutation(gating mutation)인 *CFTR* `c.1652G>A`(`p.Gly551Asp`, GRCh38 `chr7:117,587,806 G>A`, `ENST00000003084.11`)는 UCSC `phyloP100way = 8.82`(genome 상위 0.1%)인 염기에 자리해 극도의 척추동물 보존을 보여 줍니다. **PhastCons**([Siepel et al. 2005](https://doi.org/10.1101/gr.3715005))는 2상태 계통 은닉 마르코프 모델(phylogenetic hidden Markov model, phylo-HMM)을 적용해 모든 염기에 연속된 보존 서열 요소에 속할 사후확률(posterior probability, 0에서 1 사이)을 부여합니다. 이웃 염기들이 은닉 상태 전이(hidden-state transition)를 공유하므로 phastCons는 인핸서나 프로모터(promoter) 같은 다염기 조절 영역의 경계를 나누는 데 강점을 보입니다(`phastCons > 0.8`은 고신뢰 보존 요소를 표시하며 `chr7:117,587,806`은 `phastCons100way = 1.00`입니다). **GERP++**(Genomic Evolutionary Rate Profiling; [Davydov et al. 2010](https://doi.org/10.1371/journal.pcbi.1001025))는 종 계통수 전체에서 중립 진화에 따라 기대되는 치환 수와 추정된 치환 수의 차이인 rejected substitutions(RS, `RS = n(1 − r)`)를 구합니다. 여기서 *n*은 중립 모델에서 기대되는 치환 수이고 *r*은 추정된 치환율(estimated rate)을 중립 치환율(neutral rate)로 나눈 값입니다. `n = 5`이고 `r = 0.8`인 예시에서는 추정한 치환 수가 4이므로 `RS = 5(1 − 0.8) = 1`입니다. 사람을 포함한 포유류 34종의 서열을 정렬한 자료에서 모든 종의 염기를 읽을 수 있는 위치를 생각해 봅시다([Davydov et al. 2010](https://doi.org/10.1371/journal.pcbi.1001025)). 이 위치에서 추정한 치환 수가 0이면 GERP++ 점수는 최댓값에 이릅니다. 이 값은 중립 모형에서 종 계통수의 가지 길이(neutral branch length)를 모두 더한 *n*입니다. 이 정렬에서 그 값은 중립적인 위치당 치환 `5.83`회였습니다. 일부 종의 염기를 알 수 없는 위치에서는 계산에 쓰는 가지 길이의 합이 줄어 상한도 낮아질 수 있습니다. 관련 종 사이에서 인핸서(enhancer) 전체가 거의 변하지 않았다고 가정해 보겠습니다. 한 위치에서는 정렬에 나타난 치환 수가 중립 모형(neutral model)이 예측하는 수와 거의 같습니다. 중립 모델은 제약(constraint)이 작용하지 않을 때 염기가 얼마나 빨리 변하는지를 나타냅니다. 이웃한 염기들이 보존(conservation)된 구간에 속한다는 근거를 주기 때문에 그 위치의 phyloP 값은 0에 가까워도 phastCons 값은 높게 유지될 수 있습니다([Pollard et al. 2010](https://doi.org/10.1101/gr.097857.109), [Siepel et al. 2005](https://doi.org/10.1101/gr.3715005)). phyloP 점수가 음수이면 지정한 모형에서 기대하는 것보다 빠르게 변했다는 뜻입니다. 제약이 느슨해졌거나 해당 위치의 mutation rate이 바뀌어도 이런 양상이 나타날 수 있습니다. 특정 치환이 인핸서 활성을 바꾸는지 판단하려면 별도의 증거가 필요합니다.

**표 6-1. 종 간 뉴클레오타이드 보존 점수화 방법.**

| 점수 | 주요 추정 대상 | 전형적 척도 및 계통수 상한 | 주요 유전체 용도 |
|---|---|---|---|
| phyloP | 단일 염기 위치의 진화 속도가 중립 기대 속도에서 벗어나는 정도 (부호 있는 −log₁₀ p-value) | ~−20에서 +10+ (100종 척추동물), ~−10에서 +8.9 (241종 포유류) | 보존되거나 가속 진화한 단일 염기 정밀 탐색 |
| phastCons | 해당 염기가 보존 요소에 속할 사후확률 (2상태 phylo-HMM) | 0.0에서 1.0 (각 염기가 보존 요소에 속할 확률) | 다염기 인핸서, 프로모터, 엑손 구간 분할 |
| GERP++ | rejected substitutions (`RS = n(1 − r)`) | 중립 계통수 길이로 상한 제한 (34종 포유류에서 *n* = 5.83) | 자연 선택에 의해 억제된 것으로 추정되는 누적 치환 수의 측정 |

---

## 단백질 수준 missense 예측기: SIFT와 PolyPhen-2

### SIFT: 아미노산 프로파일 허용도

뉴클레오타이드 보존 점수는 유전체 좌표가 제약되어 있는지를 알려 주지만 missense variant는 특정 아미노산 하나를 다른 아미노산으로 바꾸므로 정확히 같은 위치라도 어떤 치환이 일어나느냐에 따라 생화학적 결과가 정반대일 수 있습니다. **SIFT**(Sorting Intolerant From Tolerant; [Ng & Henikoff 2003](https://doi.org/10.1093/nar/gkg509))는 오로지 ortholog 단백질 서열만으로 치환 영향을 예측합니다. 분석 대상 단백질(query protein)이 주어지면 SIFT는 여러 종에서 상동 서열을 검색하고 계통학적 중복(phylogenetic redundancy)을 보정하도록 가중치를 부여합니다. 그런 다음 Dirichlet mixture 기반의 pseudocount를 추가하여 각 열의 20가지 아미노산 전체에 대한 위치 특이적 확률 분포(position-specific probability distribution)를 계산하고 각 아미노산 확률을 해당 열에서 가장 흔한 잔기의 확률로 정규화(normalization)합니다. 정규화 확률이 `0.05` 미만인 치환은 유해(Deleterious)로, `0.05` 이상인 치환은 허용(Tolerated)으로 예측합니다. 중앙값 서열 정보량(sequence information content) 검사(임계값 `3.0`)는 진화적 다양성이 부족해 신뢰도가 낮은 판정이 나오는 단백질 열을 경고합니다. 고전적 벤치마크에서 SIFT는 알려진 질환 치환에 대해 약 69%의 민감도(진양성률)를 달성하면서 중립 다형성에서 약 20%의 위양성률(false-positive rate)을 보입니다([Ng & Henikoff 2003](https://doi.org/10.1093/nar/gkg509)). 구체적인 임상 사례로 확립된 유전성 유방암 및 난소암 변이인 *BRCA1* `c.191G>A`(`p.Cys64Tyr`, `ENST00000357654.9`, GRCh38 `chr17:43,106,477 C>T`)는 척추동물 ortholog 전반에서 불변인 RING(really interesting new gene) 도메인(잔기 24–65)의 아연 배위 시스테인을 바꾸므로 `SIFT = 0.00`(유해)을 받습니다. SIFT는 실행이 빠르고 해석이 투명하지만 3차원 단백질 접힘(protein folding)을 무시하며 진화적으로 다양한 ortholog 서열을 충분히 확보하기 어려운, 비교적 최근에 출현한 유전자나 영장류 특이적 유전자에서는 statistical power를 잃습니다.

<iframe src="../assets/animations/sift-column.html" title="SIFT가 단백질 서열 정렬의 한 열을 판독하는 방식" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![SIFT가 단백질 서열 정렬의 한 열을 판독하는 방식](../assets/animations/sift-column.png)

</iframe>

**애니메이션: Ensembl의 척추동물 ortholog 176종에서 본 인간 프리프로인슐린(preproinsulin) 45번 위치(`Glu`).** 좌표 하나에 숫자 하나만 매기는 단일 염기 보존 점수와 달리 SIFT는 모든 아미노산 치환을 개별적으로 점수화합니다. 수십 종의 척추동물에서 자연적으로 관찰되는 아스파르트산 치환(`p.Glu45Asp`)은 `0.47`(허용)을 받는 반면 이 열에서 한 번도 관찰되지 않은 양전하 라이신 치환(`p.Glu45Lys`)은 `0.01`(유해)을 받습니다.

### PolyPhen-2: 서열, 구조 및 나이브 베이즈 모델

**PolyPhen-2**(Polymorphism Phenotyping v2; [Adzhubei et al. 2010](https://doi.org/10.1038/nmeth0410-248))는 11개 특성(feature)에 대해 나이브 베이즈(Naïve Bayes) 확률 분류기를 학습시켜 상동성 프로파일링을 확장합니다. 8개 특성은 서열 비교(위치 특이적 독립 계수[position-specific independent count, PSIC] 프로파일 점수 차이, 상동 서열의 수와 진화적 다양성[homolog depth], CpG 또는 코돈 맥락 등)에서 나오며 실험 결정 구조나 상동 결정 구조가 존재할 때 나머지 3개 특성은 3차원 단백질 구조(용매 접근성[solvent accessibility], 소수성 코어 내부에 묻힌 정도[hydrophobic core burial], 결정학적 B-factor[crystallographic B-factor])에서 추출합니다. PolyPhen-2는 서로 다른 두 분석 과제에 맞춰 서로 다른 negative 학습 데이터셋(negative set)으로 학습된 두 모델을 제공합니다. HumDiv 모델은 멘델 질환 유발 mutation을 인간과 근연 포유류 상동 단백질 사이에 관찰되는 아미노산 차이와 대조합니다. 이 모델은 복합 형질(complex trait)의 rare allele이나 밀집 진화 영역 평가에 권장되며 20% 위양성률에서 약 92% 진양성률에 도달하고 범주 임계값은 `0.957`(기능 손상 가능성이 높음, Probably damaging)과 `0.453`(기능 손상 가능성이 있음, Possibly damaging) 부근입니다. HumVar 모델은 UniProt의 모든 인간 질환 연관 allele을 흔한 인간 비동의 다형성(nonsynonymous polymorphism, minor allele frequency `MAF > 1%`)과 대조합니다. 희귀 병원성 변이를 기능적 영향이 작거나 중립적인 인간 다형성과 가려내야 하는 멘델 임상 진단에 권장되며 과제가 더 어려워 20% 위양성률에서 73% 진양성률을 보이고 임계값은 `0.909`와 `0.447` 부근입니다. 앞서 본 RING 도메인의 *BRCA1* 변이 `c.191G>A`(`p.Cys64Tyr`)에 대해 PolyPhen-2는 `0.973`(기능 손상 가능성이 높음)을 부여합니다. 매몰된 작은 아연 결합 시스테인을 부피가 큰 방향족 타이로신으로 바꾸면 진화적으로 강하게 보존된 잔기가 바뀌면서 금속 배위 구조가 교란되고 입체적 충돌(steric clash)이 동시에 발생할 수 있기 때문입니다. 실제 홀트-오람 증후군(Holt-Oram syndrome) 진단 사례로 심방중격결손과 상지 요골 기형을 보인 8세 아동에서 T-box DNA 결합 도메인(잔기 58–238) 내부의 *TBX5* `c.238G>A`(`p.Gly80Arg`, `ENST00000405440.7`, GRCh38 `chr12:114,401,830 C>T`)가 확인되었습니다. 이 변이에서는 DNA 보존(`phyloP100way = 7.73`, `phastCons100way = 1.00`), 단백질 예측(`SIFT = 0.00`, `PolyPhen-2 = 0.981`), gnomAD v4 부재, ClinVar 병원성(Pathogenic) 판정이 깔끔하게 수렴해 분자 진단에 도달했습니다. SIFT와 PolyPhen-2가 불일치하는 경우(missense variant의 약 15–20%)는 대개 변이가 3D 좌표가 없는 내재적 무질서 루프(intrinsically disordered loop)에 있거나 특정 진화 계통에 한정된 단백질에 위치하거나 유전자 수준 및 임상 근거가 필요한 경계 영역에 놓여 있음을 시사합니다(**표6-2**).

**표 6-2. 일치 및 불일치 SIFT와 PolyPhen-2 예측의 진단적 해석.**

| SIFT 예측 | PolyPhen-2 예측 | 실제 진단 해석 |
|---|---|---|
| 유해 (`< 0.05`) | 기능 손상 가능성이 높음 (HumVar `> 0.91` / HumDiv `> 0.96`) | 두 도구에서 일치하는 계산 근거, gene constraint, 가족 내 변이 분리 양상(family segregation), ClinVar 확인 |
| 허용 (`≥ 0.05`) | Benign (`< 0.45`) | 두 도구에서 일치하는 비병원성 예측 결과, 다만 SIFT와 PP2가 모델링하지 않는 스플라이싱(splicing) 영향은 별도 확인 |
| 유해 (`< 0.05`) | Benign (`< 0.45`) | 불일치, 상동 서열의 수와 다양성(SIFT 저신뢰 경고)과 잔기의 3차원 구조 내부 매몰 정도 점검 |
| 허용 (`≥ 0.05`) | 기능 손상 가능성이 높음 (`> 0.91`) | 불일치, 국소 3D 활성 부위 충돌 또는 paralog 상동성 잡음 점검 |

아래의 임계값 비교 도구는 SIFT와 PolyPhen-2 임계값을 조정할 때 모의 변이와 함께 ClinVar에서 Benign으로 분류되었으나 예측 도구에서 유해하다고 판정한 위양성 사례(*SCN2A*)를 포함한 검증된 임상 기준 변이 4종에서 일치와 불일치가 어떻게 달라지는지 보여 줍니다.

<iframe src="../assets/interactive/ch06-sift-polyphen.html" title="SIFT 대 PolyPhen-2 일치와 불일치 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:713px;margin:1.5em 0 1em;border:0">

![HumVar와 HumDiv 임계값을 조절하며 검증된 임상 기준 유전변이 4종을 함께 표시하는 SIFT 대 PolyPhen-2 인터랙티브 산점도](../assets/interactive/ch06-sift-polyphen.png)

</iframe>

HumVar(`0.909`), HumDiv(`0.957`), Possibly damaging(`0.447`) 임계값 사이를 전환해 보면 *BRCA1* `p.Cys64Tyr`, *TBX5* `p.Gly80Arg`, *KCNQ2* `p.Arg213Gln`은 두 예측 도구 모두에서 유해한 것으로 판정되는 영역에 계속 위치하는 반면 ClinVar Benign 변이인 *SCN2A* `p.Ile1014Phe`(`SIFT = 0.00`, `PolyPhen-2 = 0.750`)는 불일치 영역과 위양성 영역 사이를 오갑니다.

---

## 임상 유전변이 필터링 파이프라인

임상 유전학 검사실에서는 보존 점수와 단백질 수준 예측기가 단계별 변이 필터링 파이프라인 내부에서 작동하여 WGS에서 검출된 450만–500만 개의 변이(또는 전장 엑솜 시퀀싱[whole-exome sequencing, WES]에서 검출된 20,000–30,000개의 엑손 변이)를 보고 가능한 1–3개의 진단 후보로 압축합니다(**표6-3**). 먼저 기술적 품질 관리가 read depth가 낮거나 strand bias가 있거나 부정확한 매핑으로 잘못 검출된 기술적 artifact를 제거해 약 350만–450만 개의 고신뢰 WGS variant call을 남깁니다. 다음으로 gnomAD v4.1(807,162명) 기준 집단 allele 빈도 필터링이 환자의 희귀 멘델 질환을 일으키기에는 너무 흔한 변이(일반 선별은 `MAF > 1%`, 중증 우성 조기 발병 질환은 `< 0.01%` 또는 부재로 강화)를 걸러 내어 전장 유전체 variant call을 약 50,000개 희귀 변이 또는 약 500–1,000개 희귀 엑손 변이로 줄입니다. 기능 영역 주석(functional region annotation)이 단백질 코딩 엑손, canonical 및 cryptic splice 영역, 강하게 보존되거나 특정 조직에서 활성화되는 조절 요소(`~5,000`개 WGS 후보)로 초점을 좁힌 뒤 뉴클레오타이드 보존(`phyloP100way > 2`, `GERP++ > 4`)과 missense 점수화(`SIFT`, `PolyPhen-2` 또는 7장에서 다루는 보정된 앙상블 예측 모델[calibrated ensemble predictor])가 코딩 목록을 약 100–500개 우선 변이로 줄입니다. OMIM, ClinVar, GenCC와의 유전자-표현형 대조는 환자 임상 양상과 부합하는 약 10–50개 유전자로 후보를 좁힙니다. 부모와 자녀 세 명의 자료를 함께 분석하는 트리오(trio) 필터링은 양쪽 부모 모두 해당 질환의 표현형을 보이지 않을 때 *de novo* allele을 선별하거나 열성 가계에서 두 allele 모두에 변이가 존재하는 동형접합(homozygous) 또는 compound heterozygous(한 유전자의 두 카피에 서로 다른 변이가 각각 존재하는 상태) 변이를 추려 내어 대개 5–15개 후보를 문헌, 데이터베이스, ACMG/AMP 큐레이션(curation)으로 넘기며 최종 1–3개 진단 후보를 도출합니다(**표6-3**). 대규모 임상 exome 코호트에서 이 파이프라인의 분자 diagnostic yield(분자적 원인 규명 비율)는 표현형 범주에 따라 약 25–50%입니다. 나머지 절반 이상의 사례가 표준 WES 검토에서 미해결로 남는 이유는 원인 변이가 시퀀싱되지 않은 deep-intronic 영역이나 원위 조절 DNA(distal regulatory DNA)에 있거나 숏리드(short-read) exome이 놓치는 structural variant 또는 tandem repeat expansion(반복 서열 확장)이거나 임상 데이터베이스에 아직 규명되지 않은 질환 유전자에 속하거나 복합적인 양적유전성 또는 비유전적 병인을 반영하기 때문입니다.

**표 6-3. WGS와 WES 전반의 단계별 임상 유전변이 필터링 파이프라인.**

| 파이프라인 단계 | 필터링 기준 | 전형적 WGS 규모 | 전형적 WES 규모 |
|---|---|---|---|
| 기술적 품질 관리 | read depth, 유전형(genotype) 품질, allele balance, mappability | ~4.5–5.0M → ~3.5–4.5M | ~25,000 → ~22,000 |
| 집단 allele 빈도 | gnomAD v4.1 MAF `< 0.1%` (우성 질환은 더 엄격) | ~3.5–4.5M → ~50,000 | ~22,000 → ~500–1,000 |
| 기능 영역 주석 | 코딩 엑손, 스플라이스 영역, 보존된 cCRE | ~50,000 → ~5,000 | ~500–1,000 → ~300–600 |
| 보존 및 missense 점수화 | phyloP, GERP++, SIFT, PolyPhen-2, regional missense constraint | ~5,000 → ~500 | ~300–600 → ~100–200 |
| 표현형 일치도 및 트리오 유전 양상 | OMIM/GenCC 일치, *de novo* 또는 biallelic 변이의 유전 양상 | ~500 → ~5–15 | ~100–200 → ~5–15 |
| 임상 ACMG/AMP 큐레이션 | ClinVar, 기능 검증 실험, 유전자-질환 연관성의 타당성(gene validity) | ~5–15 → 1–3 | ~5–15 → 1–3 |

---

## 진화적 보존의 실패 양상과 최근 진화 유전체학의 발전

### 정확도가 높은 영역과 생물학적 실패 양상

진화적 보존은 히스톤, 리보솜 소단위, DNA 복구 효소, 이온 채널, Hox 전사인자처럼 수억 년 동안 정화 선택이 끊임없이 작동해 온 오래된 필수 하우스키핑 경로(housekeeping pathway) 및 발생 경로에서 가장 정확합니다. 그러나 반복적으로 나타나는 네 가지 생물학적 상황에서는 낮은 종 간 보존이 중립을 뜻한다거나 높은 보존이 병원성을 보장한다는 가정이 무너집니다. 첫째, 빠르게 진화하는 유전자는 본질적으로 다양화 선택(diversifying selection)이나 성 선택(sexual selection)을 겪습니다. 주조직적합성 복합체(major histocompatibility complex, MHC) 수용체, 면역글로불린, 생식 표면 단백질, 감수분열 재조합 조절자 *PRDM9*는 빠른 서열 교체 자체가 기능의 핵심이어서 종 간 분기가 크게 누적되므로 보존 점수가 불임을 일으키는 *PRDM9* allele 같은 유해 변이를 체계적으로 과소평가합니다. 둘째, 침팬지에도 존재하지 않으며 신피질 전구세포 집단의 증식 및 확대를 이끄는 인간 특이 유전자 *ARHGAP11B*처럼 인간 특이 또는 영장류 특이 유전자는 깊은 척추동물 ortholog가 없어 SIFT와 척추동물 phyloP가 제 역할을 못 합니다. 셋째, 조절 요소는 코딩 엑손보다 훨씬 빠르게 교체되며 최근의 positive selection이 보존도가 낮은 위치에 강한 기능성 allele을 만들어 낼 수 있습니다. 성인기 락타아제 활성 지속(lactase persistence)을 부여하는 *LCT* 인핸서 조절 변이는 척추동물 보존도가 낮음에도 약 10,000년 전 낙농 집단의 강한 선택 아래 등장했습니다. 넷째, 염기쌍을 이루는 전이 RNA(tRNA) 줄기나 서로 접촉하는 단백질 잔기에서 나타나는 보상적 공진화(compensatory co-evolution)는 두 위치를 서로 묶어 한 유전적 배경에서 파괴적인 치환이 다른 계통에서 함께 발생한 보상적 mutation에 의해 기능이 회복되게 만들며 phyloP와 SIFT의 위치 독립성 가정(site-independence assumption)을 깨뜨립니다. 잘 연구된 코딩 유전자 내부에서도 단일 위치 도구는 고정된 임계값을 이용한 이분법적 분류 아래에서 약 20–40%의 위양성률과 약 10–20%의 위음성(false negative)률을 보이므로 보정된 확률적 근거 점수화(7장)와 직접적인 임상 통합이 모두 필요합니다.

### 포유류, 영장류 및 계통 관계를 고려하는 언어 모델의 발전

2023년부터 2026년 사이의 비교 유전체학은 얕은 척추동물 패널에서 벗어나 조밀한 분류군 특이적 유전체 비교와 자기지도 학습(self-supervised learning) 기반 진화 모델로 전환함으로써 이러한 고전적 사각지대를 직접 공략했습니다(**그림6-1a**). Zoonomia의 태반 포유류 241종 전반에서 ENCODE cCRE의 47.5%는 광범위한 포유류 보존(Group 1)에, 11.7%는 활발한 진화(Group 2)에, 10.2%는 영장류 특이(Group 3, 약 90%가 후각, 면역, KRAB 아연 손가락 유전자 근처의 전이인자[transposable element]에서 유래)에 속합니다([Andrews et al. 2023](https://doi.org/10.1126/science.abn7930)). 포유류에서 제약을 받는 전사인자 결합 부위 202만 개는 genome의 0.8%만을 차지하지만 69개 인간 복합 형질의 유전력에 대해 18.2배의 enrichment(해당 영역의 비중에 비해 유전력에 더 크게 기여하는 정도)를 보입니다([Andrews et al. 2023](https://doi.org/10.1126/science.abn7930)). 영장류 genome 239종을 더해 441종 포유류 MSA를 구축하자 영장류 초보존 요소(ultraconserved element) 33,368개와 오직 영장류 가지에서만 제약을 받는 유력 원인 조절 변이 93개가 발굴되었습니다([Kuderna et al. 2023](https://doi.org/10.1038/s41586-023-06798-8)). 코딩 수준에서는 영장류 233종에서 809개체를 시퀀싱해 흔한 영장류 missense variant 430만 개를 목록화했습니다([Gao et al. 2023](https://doi.org/10.1126/science.abn8197)). 인간에서도 관찰되는 흔한 영장류 변이의 약 99%가 ClinVar에서 Benign으로 분류되는 반면 비영장류 포유류에서는 87%, 닭에서는 71%에 그칩니다. 별도의 임상 레이블 없이 확보한 이 비병원성 신호로 3D 합성곱 예측 모델(3D convolutional predictor)인 PrimateAI-3D를 학습시켰으며 동시에 *CFTR*과 *GJB2*를 포함해 다른 영장류에 비해 인간에서 제약이 완화된 39개 유전자가 규명되었습니다([Gao et al. 2023](https://doi.org/10.1126/science.abn8197)). 마지막으로 100종 척추동물 MSA로 학습된 GPN-MSA([Benegas et al. 2025a](https://doi.org/10.1038/s41587-024-02511-w))와 척추동물, 포유류, 영장류 전장 유전체 MSA를 종 계통수와 함께 통합한 GPN-Star([Ye et al. 2026](https://doi.org/10.1038/s41586-026-11005-5)) 같은 계통 관계를 고려하는(phylogeny-aware) DNA 언어 모델(DNA language model)은 다종 데이터에서 epistasis 기반(epistatic) 및 다염기 제약을 직접 학습해 코딩과 비코딩 벤치마크 전반에서 단일 위치 phyloP와 GERP++를 능가하며 4부의 유전체 언어 모델로 곧장 이어집니다.

![다중 시간 척도 evolutionary constraint 계통 분기도와 종 간 보존 대 인간 제약 영역 비교](../assets/figures/ch06_fig01_constraint_timescales.png)

**그림 6-1. 다중 시간 척도 evolutionary constraint와 보존 대 제약 불일치 영역.** (a) 깊은 척추동물 패널(`~430 Ma`, 100종 척추동물: phyloP/GERP++)에서 Zoonomia 241종 포유류 정렬(`~100 Myr` 범위)과 233종 영장류 코호트(`809`개체: PrimateAI-3D)를 거쳐 현대 인간 집단 코호트(gnomAD `76k–807k`: LOEUF, `s_het`, Gnocchi)에 이르는 분기 깊이 기준 계통 분기도(cladogram)를 나타냅니다. (b) 오래 보존된 haploinsufficiency 유전자(*SCN1A*, *SCN2A*, *KCNQ2*, *MECP2*), 종 간 보존은 높으나 이형접합 상태의 LoF 변이에 대한 제약이 약한 열성 또는 성인 발병 질환 유전자(*CFTR*, *BRCA1*), 인간 특이 비코딩 제약(프로모터 cCRE에 대해 `7.28×`, genome-wide association study[GWAS]에 대해 `3.24×`의 enrichment를 보이는 Gnocchi 1-kb 구간), 제약이 약한 locus(*OR4F5*)를 낮음에서 높음까지의 무눈금 축으로 구성된 정성적 2×2 개념 사분면도로 대조합니다.

---

## 집단 기반 유전자 및 유전체 제약

### RVIS에서 gnomAD pLI와 LOEUF까지

종 간 보존은 수천만에서 수억 년에 걸쳐 작용한 자연 선택의 누적 효과를 반영하는 반면 대규모 인간 exome 및 전장 유전체 시퀀싱은 현대 인간 집단 내부에서 작용하는 정화 선택을 직접 측정합니다. 초기 유전자 불내성 점수화는 6,503개 exome과 16,956개 유전자에서 계산된 Residual Variation Intolerance Score(RVIS)로 시작해 중증 발달 장애 유전자와 면역 관련 locus 사이의 상반된 허용 프로파일을 드러냈습니다([Petrovski et al. 2013](https://doi.org/10.1371/journal.pgen.1003709)). 이후 gnomAD v2.1.1의 141,456명(exome 125,748개, genome 15,708개; [Karczewski et al. 2020](https://doi.org/10.1038/s41586-020-2308-7))과 gnomAD v4.1의 807,162명(exome 730,947개, genome 76,215개; [Guez et al. 2026](https://doi.org/10.64898/2026.03.23.26349081))으로 규모가 커지면서 모든 인간 유전자에서 nonsense, 프레임시프트(frameshift), canonical splice 부위 변화를 포함하는 predicted loss-of-function(pLoF) 변이의 기대 수와 관찰 수를 비교하는 삼염기 서열 맥락(trinucleotide context) mutation rate 모델이 가능해졌습니다. 이로부터 두 유전자 카피 중 하나의 기능이 소실되었을 때 나머지 정상 카피 하나만으로는 정상적인 생리 기능을 유지할 수 없어 우성 질환이 발생하는 유전적 기전인 **haploinsufficiency**의 가능성을 평가하는 데 널리 쓰이는 두 가지 핵심 임상 지표가 자리 잡았습니다. **LoF 불내성 확률**(probability of loss-of-function intolerance, pLI)은 이형접합 pLoF 변이의 기대치 대비 관찰 수 감소를 바탕으로 유전자를 허용 영역(`pLI < 0.1`)과 강한 haploinsufficiency 영역(`pLI > 0.9`)으로 분류합니다. pLI는 대개 0이나 1에 가깝고 유전자 길이와 표본 크기에 의존하므로 gnomAD는 관찰 대 기대 pLoF 비율의 90% 신뢰구간(confidence interval) 상한인 **LOEUF**(loss-of-function observed/expected upper bound fraction)를 도입했습니다. gnomAD v2.1.1에서는 `LOEUF < 0.35`가 가장 강한 haploinsufficiency 제약의 상위 약 10%(약 2,000–2,900개 유전자)를 규정하며 `LOEUF > 1.0`은 이형접합 pLoF 변이의 감소가 거의 나타나지 않음을 뜻합니다. 중요한 점은 LOEUF가 코호트 크기에 민감하다는 것입니다. Exome 730,947개 규모의 gnomAD v4에서는 mutational saturation(메틸화 CpG 동의 전이[synonymous transition]의 96.3%가 이미 관찰됨)이 관찰/기대 비율을 위로 밀어 올려 권장 엄격 임계값이 `LOEUF < 0.6` 쪽으로 이동하며(**그림6-2a**) 정밀도(precision) 0.90의 `LOFTEE-2` 정교화 pLoF 필터링과 missense 정보를 보강한 `LOEUF-MIS` 개발의 동기가 되었습니다([Guez et al. 2026](https://doi.org/10.64898/2026.03.23.26349081)).

### 질환 유전 양식에 따른 제약 해석

임상 유전체학에 널리 퍼진 오해 가운데 하나는 유명한 질환 유전자라면 모두 pLI가 높고 LOEUF가 낮을 것이라는 생각입니다. 실제 gnomAD 데이터는 정반대를 보여 줍니다. 이형접합 pLoF 제약은 *이형접합체*에서의 생식 적합도(reproductive fitness) 손실을 측정하므로 유전 양식과 발병 연령이 유전자 점수를 완전히 바꿉니다(**그림6-1b**, **그림6-2a**, **표6-4**). 조기 발병 우성 haploinsufficiency 신경발달 유전자는 극심한 이형접합 정화 선택을 겪습니다. 예를 들어 *SCN1A*(`v2.1.1 LOEUF = 0.071`, `pLI = 1.00`; `v4 LOEUF = 0.107`, `pLI = 1.00`), *SCN2A*(`v2.1.1 exp 82.7, obs 5, LOEUF = 0.127, pLI = 1.00`; `v4 exp 188.7, obs 20, LOEUF = 0.154, pLI = 1.00`), *KCNQ2*(`v2.1.1 exp 39.8, obs 2, LOEUF = 0.158, pLI = 1.00`; `v4 exp 84.8, obs 14, LOEUF = 0.258, pLI = 1.00`)가 대표적입니다. X-연관 레트 증후군(Rett syndrome) 유전자 *MECP2*는 표본 크기와 X 염색체에서의 제약 추정에 영향을 미치는 statistical power 효과를 보여 줍니다. gnomAD v2.1.1에서는 기대 pLoF `11.7`건 대비 관찰 `1`건(`LOEUF = 0.407`, `pLI = 0.894`)이었으나 gnomAD v4에서는 기대 `22.2`건 대비 관찰 `2`건(`LOEUF = 0.284`, `pLI = 1.00`)으로 높아졌습니다. 반대로 상염색체 열성(autosomal recessive) 낭포성 섬유증 원인 유전자 *CFTR*은 한쪽 allele에 LoF 변이를 가진 보인자(carrier)가 건강하게 정상 번식을 하므로 이형접합 pLoF 제약이 전혀 나타나지 않습니다(`v2.1.1 exp 77.1, obs 84, LOEUF = 1.307, pLI ≈ 0.00`; `v4 exp 171.6, obs 181, LOEUF = 1.193, pLI ≈ 0.00`). 마찬가지로 유전성 유방암 및 난소암과 관련된 대표적인 종양 억제 유전자 *BRCA1*도 유전성 암 발병이 주로 주요 생식 연령이 지난 성인 중후기에 일어나 자연 선택이 무뎌지므로 약한 이형접합 제약만 보입니다(`v2.1.1 exp 75.2, obs 55, LOEUF = 0.915, pLI ≈ 0.00`; `v4 exp 173.7, obs 140, LOEUF = 0.928, pLI ≈ 0.00`). 후기 발병 질환의 위험 조절 인자 *APOE*(`v2.1.1 LOEUF = 1.034, pLI = 0.002`; `v4 LOEUF = 1.295, pLI = 0.001`)와 변이에 대한 허용도가 높은 유전자 *ABCA8*(`v2.1.1 exp 81.3, obs 80, LOEUF = 1.19`) 역시 `1.0` 위에 놓입니다. *OR4F5*(`v2.1.1 exp 2.3, obs 2, LOEUF = 1.84, pLI = 0.030`; `v4 exp 5.8, obs 1, LOEUF = 0.820`)처럼 아주 짧은 유전자는 기대 건수가 너무 작아 안정적인 추정이 어렵고 넓은 신뢰구간을 보입니다(**표6-4**).

**표 6-4. gnomAD v2.1.1과 v4에서 기준 유전자 9종의 유전자 수준 loss-of-function 제약.**

| 유전자 | 임상 표현형 및 유전 양식 | gnomAD v2.1.1 (기대 / 관찰 pLoF, LOEUF, pLI) | gnomAD v4 (기대 / 관찰 pLoF, LOEUF, pLI) | 선택 해석 |
|---|---|---|---|---|
| *SCN1A* | 드라베 증후군 / GEFS+(genetic epilepsy with febrile seizures plus) 뇌전증 (상염색체 우성[AD], 조기 발병) | LOEUF `0.071`, pLI `1.00` | LOEUF `0.107`, pLI `1.00` | 극심한 이형접합 haploinsufficiency 제약 |
| *SCN2A* | 뇌전증성 뇌병증 / 자폐스펙트럼장애(autism spectrum disorder, ASD; AD) | `82.7 / 5`, LOEUF `0.127`, pLI `1.00` | `188.7 / 20`, LOEUF `0.154`, pLI `1.00` | 강한 이형접합 제약 |
| *KCNQ2* | 신생아 뇌전증성 뇌병증 (AD) | `39.8 / 2`, LOEUF `0.158`, pLI `1.00` | `84.8 / 14`, LOEUF `0.258`, pLI `1.00` | 강한 이형접합 제약 |
| *MECP2* | 레트 증후군 (X-연관 우성, X-linked dominant) | `11.7 / 1`, LOEUF `0.407`, pLI `0.894` | `22.2 / 2`, LOEUF `0.284`, pLI `1.00` | 높은 제약, v2→v4에서 X-연관 statistical power 증가 확인 |
| *BRCA1* | 유전성 유방암/난소암 (AD, 성인 발병) | `75.2 / 55`, LOEUF `0.915`, pLI `0.00` | `173.7 / 140`, LOEUF `0.928`, pLI `0.00` | 주요 생식 연령 이후 암 발병으로 인한 약한 이형접합 선택 |
| *APOE* | 후기 발병 알츠하이머 위험 조절 인자 | `11.5 / 6`, LOEUF `1.034`, pLI `0.002` | `13.1 / 10`, LOEUF `1.295`, pLI `0.001` | 이형접합 pLoF 제약이 약한 후기 발병 조절 인자 |
| *ABCA8* | 중증 멘델 haploinsufficiency 없음 | `81.3 / 80`, LOEUF `1.19`, pLI `0.00` | 이형접합 pLoF 비제약 | 이형접합 LoF에 관대한 긴 유전자 |
| *CFTR* | 낭포성 섬유증 (상염색체 열성) | `77.1 / 84`, LOEUF `1.307`, pLI `0.00` | `171.6 / 181`, LOEUF `1.193`, pLI `0.00` | 이형접합 보인자가 건강하므로 이형접합 pLoF 제약 없음 |
| *OR4F5* | 후각 수용체 (짧은 유전자) | `2.3 / 2`, LOEUF `1.84`, pLI `0.030` | `5.8 / 1`, LOEUF `0.820`, pLI `0.719` | 매우 낮은 기대 건수로 인해 추정 불확실성이 큰 LOEUF/pLI |

<iframe src="../assets/animations/lof-constraint.html" title="관찰되지 않은 loss-of-function 변이가 제약된 유전자를 드러내는 과정" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![관찰되지 않은 loss-of-function 변이가 제약된 유전자를 드러내는 과정](../assets/animations/lof-constraint.png)

</iframe>

**애니메이션: gnomAD v2.1.1의 정확한 수치를 코딩 길이 비례로 나타낸 기대 대 관찰 pLoF 변이 비교.** *SCN2A*(기대 82.7건, 관찰 5건, LOEUF `0.127`)와 *ABCA8*(기대 81.3건, 관찰 80건, LOEUF `1.19`)은 기대 건수가 거의 같지만 정반대의 제약 양상을 보이는 반면 짧은 *INS*(기대 4.0건, 관찰 1건, 90% CI `0.088–1.172`)는 작은 유전자의 LOEUF 신뢰구간이 왜 넓은지 보여 줍니다.

### 짧은 유전자 편향, Regional Missense Constraint 및 비코딩 제약

세 가지 최신 인간 제약 방법은 전체 유전자 LOEUF의 핵심 한계를 극복합니다(**그림6-2b**). 첫째, 인간 유전자의 약 25%는 위 애니메이션의 *INS*처럼 길이가 너무 짧아 기대 pLoF 변이 수가 충분히 크지 않으므로(짧은 유전자 편향, short-gene bias) LOEUF만으로 제약된 짧은 유전자와 중립적인 짧은 유전자를 안정적으로 가를 수 없습니다. **GeneBayes**는 개별 pLoF allele 빈도와 유전자 수준 발현 및 기능 특성을 함께 사용해 19,071개 유전자의 이형접합체에 대한 선택 계수(heterozygous selection coefficient, `s_het`)에 대한 경험적 베이즈 모델(empirical Bayes model)을 적합함으로써 이 짧은 유전자에서의 statistical power 부족을 메웁니다([Zeng et al. 2024](https://doi.org/10.1038/s41588-024-01820-9)). GeneBayes는 짧은 유전자에서도 높은 정확도(`ρ = 0.71`, 긴 유전자의 `0.94`에 근접)를 달성하며 다이아몬드-블랙판 빈혈(Diamond-Blackfan anemia)의 짧은 리보솜 유전자 18개 중 16개를 탐지해 18개 중 6개만 식별하는 `LOEUF < 0.35`를 크게 앞섭니다([Zeng et al. 2024](https://doi.org/10.1038/s41588-024-01820-9); **그림6-2b**). 둘째, 많은 단백질은 기능 유지에 필수적이지 않은 linker와 아미노산 치환에 대한 허용도가 매우 낮은 촉매 도메인(catalytic domain) 또는 이온 채널(pore) 도메인이 공존하므로 전체 유전자 missense 제약은 특정 구간에 집중된 강한 제약 신호를 유전자 전체의 평균값으로 인해 놓칠 수 있습니다. **regional missense constraint**(유전자 내부의 구간별 missense 변이 제약, MCR)는 전사산물(transcript)을 유전자 내부 코딩 구간으로 분할합니다. gnomAD v4의 전사산물 17,841개 중 36%(6,361개 전사산물)가 서로 다른 missense 제약 구간을 두 개 이상 지니며(중앙 길이 339 bp) 관찰/기대 비율(observed/expected ratio) `OE ≤ 0.36`은 ACMG 중등도(Moderate) 병원성 근거 수준에 도달합니다([Samocha et al. 2017](https://doi.org/10.1101/148353), [Wang et al. 2024](https://doi.org/10.1101/2024.04.11.588920)). 구간별 missense 변이 depletion을 유해성 점수(deleteriousness score)와 결합한 `MPC`(missense badness, PolyPhen-2, and constraint)는 3D 단백질 구조 정보를 활용하는 AlphaMissense가 알려진 병원성 allele 23개 중 16개를 놓치는 *TARDBP* C-말단 같은 내재적 무질서 도메인(intrinsically disordered domain) 내부의 병원성 변이까지 포착합니다([Wang et al. 2024](https://doi.org/10.1101/2024.04.11.588920)). 셋째, gnomAD v3.1.2의 76,156명 전장 유전체 시퀀싱(single-nucleotide variant[SNV] 3억 9,040만 개)은 집단 제약을 엑손 바깥으로 확장해 인간 유전체 전반의 mutation constraint를 1 kb 구간 단위로 나타낸 지도 **Gnocchi**를 가능하게 했습니다([Chen et al. 2024](https://doi.org/10.1038/s41586-023-06045-0)). Gnocchi 점수에서 강한 제약을 보이는 비코딩 구간은 프로모터 cCRE에 대해 7.28배, fine-mapping된 GWAS 원인 변이에 대해 3.24배의 enrichment를 보이며 인간 비코딩 변이 우선순위화에서 종 간 phyloP, phastCons, GERP++를 앞섭니다([Chen et al. 2024](https://doi.org/10.1038/s41586-023-06045-0); **그림6-1b**).

![유전자 9종의 gnomAD v2.1.1 대 v4 LOEUF 쌍 비교와 GeneBayes의 짧은 유전자 statistical power 회복](../assets/figures/ch06_fig02_gnomad_loeuf_shet.png)

**그림 6-2. gnomAD 배포본별 정량적 유전자 수준 LoF 제약과 짧은 유전자 statistical power 회복.** (a) **표6-4**의 기준 유전자 9종(*ABCA8*은 v2.1.1만 보고)에 대한 정확한 gnomAD v2.1.1(채워진 남색 원) 대 v4(빈 마름모) LOEUF 쌍 비교로 십분위 임계값이 `0.35`(v2.1.1)에서 `0.60`(v4)으로 이동함을 보여 줍니다. (b) 왼쪽: 정확한 포아송 양측 90% 신뢰구간 상한(95백분위수, `qgamma(0.95, obs + 1)/exp`)으로 기대 LoF 변이 수가 적은 짧은 유전자는 관찰 LoF 변이가 0건이더라도 `LOEUF < 0.35`를 통과할 수 없는 이유를 설명합니다(`exp = 2, obs = 0`일 때 상한 `1.50`). 오른쪽: 다이아몬드-블랙판 빈혈 리보솜 유전자 탐지율이 `6/18`(`LOEUF < 0.35`)에서 `16/18`(경험적 베이즈 GeneBayes `s_het`)로 향상됩니다.

---

## 임상 진단 사례 연구

다중 척도 보존과 집단 제약을 트리오 진단 사례에 적용해 보면 변이 선별 능력과 한계가 함께 드러납니다(**표6-5**). 뇌전증(epilepsy) 가족력이 없고 해당 질환의 표현형을 보이지 않는 부모에게서 태어나 중증 전반적 발달 지연(global developmental delay), 생후 6개월에 시작된 영아기 발작, 소두증(microcephaly), MRI상 대뇌 백질 감소로 Sarah An 박사에게 의뢰된 3세 여아를 살펴봅시다. 트리오 전장 엑솜 시퀀싱에서 엑손 변이 22,458건이 검출되었고 gnomAD v4 allele 빈도 `< 0.1%`로 제한하자 1,247개 희귀 변이가 남았으며 가족 내 변이 분리 양상(family segregation)에 따른 필터링을 거치자 16개 유전자에 걸친 23개의 희귀 *de novo* 또는 biallelic 변이 후보가 남았습니다. 이 가운데 Ensembl GRCh38, UCSC `phyloP100way`, ClinVar, gnomAD v4로 검증한 상위 missense variant 3건을 비교했습니다. 후보 1은 신경세포 칼륨 채널의 전압 센서(voltage sensor) 역할을 하는 S4 막관통(transmembrane) 구간의 아르기닌 잔기(잔기 197–215)를 바꾸는 *KCNQ2*의 *de novo* missense variant(`ENST00000359125.7:c.638G>A`, `p.Arg213Gln`, GRCh38 `chr20:63,444,711 C>T`)입니다. gnomAD v4에 전혀 없고(`0 / 1,442,488` exome allele) 강하게 보존되어 있으며(`phyloP100way = 7.72`, `phastCons100way = 1.00`) 모든 예측 도구에서 유해한 것으로 평가되었습니다(`SIFT = 0.00`, `PolyPhen-2 = 0.993`, `CADD = 32.0`, `REVEL = 0.901`). 또한 강하게 제약된 유전자 내부에 위치하고(`pLI = 1.00`, `LOEUF = 0.158`[v2.1.1] / `0.258`[v4]) *KCNQ2* 관련 뇌전증성 뇌병증과 임상적으로 일치하며 ClinVar에서 병원성(Pathogenic)/병원성 가능성이 높음(Likely pathogenic)으로 분류됩니다. 후보 2는 거대한 근육 구조 단백질을 암호화하는 *TTN* 유전자의 초희귀 missense variant(`ENST00000589042.5:c.60850A>G`, `p.Thr20284Ala`, GRCh38 `chr2:178,590,875 T>C`; gnomAD v4 `AF = 8.2 × 10⁻⁶`)로 보존도가 약하고(`phyloP100way = 1.74`) 단백질 수준 예측에서 비병원성으로 평가되며(`PolyPhen-2 = 0.00`, `REVEL = 0.165`) 영아기 뇌전증성 뇌병증과 표현형이 맞지 않고 ClinVar에서 Benign으로 분류되어 즉시 검토 우선순위를 낮출 수 있습니다. 후보 3은 신경세포 나트륨 채널 *SCN2A*의 초희귀 missense variant(`ENST00000375437.7:c.3040A>T`, `p.Ile1014Phe`, GRCh38 `chr2:165,354,312 A>T`)입니다. gnomAD v4에 없고 강하게 제약된 뇌전증 유전자 내부에 있으며(`pLI = 1.00`, `LOEUF = 0.127`[v2.1.1] / `0.154`[v4]) 개별 예측 도구에서는 보존도가 높거나 유해한 변이로 평가되었지만(`phyloP100way = 3.70`, `SIFT = 0.00`, `PolyPhen-2 = 0.75`, `CADD = 23.6`) ClinVar에서 독립적으로 Benign으로 확립되어 있습니다(경계선 수준의 `REVEL = 0.494`). *KCNQ2* `p.Arg213Gln`을 질환의 분자적 원인으로 확정하고 *SCN2A* `p.Ile1014Phe`를 *in silico* 위양성으로 가려낸 이 과정은 보존과 제약이 탐색 공간을 극적으로 좁혀 주지만 데이터베이스, 가족 내 변이 분리 양상(family segregation), 기능 검증을 결코 대체할 수 없음을 보여 줍니다(**표6-5**).

**표 6-5. 우선순위화된 missense 후보 3건을 비교한 트리오 임상 진단 사례 연구.**

| 후보 변이 (GRCh38) | 유전자 기능 및 gnomAD 제약 | 보존 및 단백질 점수 | gnomAD v4 및 ClinVar 상태 | 진단 판정 |
|---|---|---|---|---|
| *KCNQ2* `c.638G>A` (`p.Arg213Gln`), `chr20:63,444,711 C>T` | 신경세포 K⁺ 채널 S4 전압 센서, pLI `1.00`, LOEUF `0.158` (v2) / `0.258` (v4) | `phyloP100way = 7.72`, `SIFT = 0.00`, `PP2 = 0.993`, `CADD = 32.0`, `REVEL = 0.901` | 부재 (`0/1.44M`), ClinVar Pathogenic/Likely pathogenic | 분자 진단 확정 |
| *TTN* `c.60850A>G` (`p.Thr20284Ala`), `chr2:178,590,875 T>C` | 거대 근절(sarcomere) 근육 단백질, 표현형 불일치 | `phyloP100way = 1.74`, `PP2 = 0.00`, `REVEL = 0.165` | `12/1.46M` (`AF = 8.2×10⁻⁶`), ClinVar Benign | 낮은 우선순위, 배제 |
| *SCN2A* `c.3040A>T` (`p.Ile1014Phe`), `chr2:165,354,312 A>T` | 신경세포 Na⁺ 채널, pLI `1.00`, LOEUF `0.127` (v2) / `0.154` (v4) | `phyloP100way = 3.70`, `SIFT = 0.00`, `PP2 = 0.75`, `CADD = 23.6`, `REVEL = 0.494` | v4 부재, ClinVar Benign | 보존 기반 병원성 예측의 위양성, 배제 |

척추동물의 오랜 진화 역사에서 포유류, 영장류 및 현대 인간 집단에 이르는 다양한 시간 척도에 걸쳐 단일 염기 계통학적 점수(phyloP, phastCons, GERP++), 분류군 특이 비교 정렬(Zoonomia 241종 포유류와 239종 영장류; **그림6-1a**), ortholog 기반 단백질 예측기(SIFT와 PolyPhen-2), 인간 집단 제약 지표(pLI, LOEUF, GeneBayes `s_het`, regional missense constraint, 비코딩 Gnocchi; **그림6-1b**, **그림6-2**)는 각각 정화 선택의 고유한 단면을 비춥니다. 그러나 개별 보존 및 단백질 예측기는 여전히 missense variant의 약 15–20%에서 서로 다른 예측 결과를 보이며 evolutionary constraint와 임상적 병원성이 일치하지 않을 때 한계를 보이므로 상보적 신호를 체계적으로 통합하려는 요구가 7장에서 살펴볼 보정(calibration)된 머신러닝(machine learning) 앙상블과 최신 심층 변이 효과 예측 모델(variant effect predictor)로 이어집니다.
