# 23장. 가상세포와 약물 임베딩

약물로 인해 간이 손상되는 것을 **약물 유발 간손상**(drug-induced liver injury, DILI)이라고 합니다. 1998년부터 2001년까지 미국 의료기관 17곳에서 조사한 급성 간부전 환자 308명 중 약 39%에서 발병이 아세트아미노펜과 관련이 있었습니다([Ostapowicz et al. 2002](https://doi.org/10.7326/0003-4819-137-12-200212170-00007)). 별개의 연구에서는 시판 후 보고된 이상반응으로 철회된 의약품 462종을 조사했습니다. 가장 흔하게 보고된 철회 사유는 간독성으로 81종(약 18%)이 해당했습니다([Onakpoya et al. 2016](https://doi.org/10.1186/s12916-016-0553-2)). 첫 번째 비율의 분모는 급성 간부전 환자 수이고 두 번째 비율의 분모는 철회된 의약품 수입니다(**그림23-1**).

![39%가 산호색인 환자 원 308개와 81개가 산호색인 알약 462개](../assets/figures/ch23_fig01_two_ways_to_count.png)

**그림 23-1. 세는 대상이 서로 다른 두 가지 백분율.** (a) 원 하나가 급성 간부전 환자 308명 가운데 한 명입니다. 약 39%는 아세트아미노펜과 관련이 있었습니다(산호색). (b) 알약 하나가 시판 뒤 철회된 약물 462종 가운데 하나입니다. 이 가운데 약 18%인 81종은 간에 해를 끼쳐 철회되었습니다. 자료: [Ostapowicz et al. 2002](https://doi.org/10.7326/0003-4819-137-12-200212170-00007), [Onakpoya et al. 2016](https://doi.org/10.1186/s12916-016-0553-2).

세포주(cell line)가 특정 분자에 어떻게 반응할지 예측한다고 해 봅시다. 다른 세포주에 같은 분자를 처리한 적이 있다면 그때 측정한 유전자 발현값을 쓸 수 있습니다. 이번에는 아직 그 분자를 합성하지 않아 분자 구조를 나타내는 문자열인 SMILES만 있다고 해 봅시다. 이 분자에 대한 반응을 실측한 자료는 첫 번째 예측에만 쓸 수 있습니다(**그림23-2**). 두 과제의 점수로 모델의 순위를 한꺼번에 매기면 실측 자료의 유무가 점수에 미친 영향과 모델 간 차이를 구분하기 어렵습니다.

![한 세포주에서 먼저 시험한 캡슐과 문자열로만 아는 분자](../assets/figures/ch23_fig02_what_is_known_before.png)

**그림 23-2. 출발하는 정보가 서로 다른 두 가지 예측.** (a) 세포주 1에 이미 약물을 처리했으므로 그때 측정한 변화를 세포주 2의 예측에 씁니다. (b) 분자가 아직 없어 구조만 압니다. 여기서는 아스피린의 SMILES 문자열을 예로 들었습니다.

---

## 화합물과 세포 상태를 잇는 접점

저분자 화합물에서 세포 반응을 예측하는 일은 단일 단백질 결합 부위와의 친화도를 추정하는 수준을 넘어섭니다. 화합물이 조직 안으로 들어가면 대사 특성이 서로 다른 세포 아집단과 마주치고 핵수용체(nuclear receptor)와 원거리 *cis* 조절 인핸서를 활성화하며 가파른 용량-반응 곡선을 따라 미토콘드리아와 담즙산 수송 경로를 흔듭니다. 그 결과 미세한 화학 구조 변화만으로 표현형이 정반대로 뒤집히는 일이 빈번합니다. 약물 연계 가상세포를 일차 인간 간세포 생물학과 임상 간독성 참조 데이터베이스에 기반해 살펴보면 화학 임베딩이 포착해야 할 생물학적 신호와 구조 유사도 단독 접근이 무너지는 지점이 분명해집니다.

### 단일세포 간세포 이질성과 cis 조절 기반 약물 반응

벌크 전사체나 단일 세포주 발현 프로파일은 인간 간 내부의 뚜렷한 아집단 구조를 가립니다. 건강한 공여자 4명의 일차 인간 간세포(primary human hepatocyte, PHH) 38,232개에 대한 단일세포 RNA 시퀀싱은 공여자나 약물 처리와 무관하게 재현되는 4개의 대사 아집단을 분리했으며 각 아집단은 14개 *in vivo* 인간 간 조직에서도 확인되었습니다(상위 10개 differentially expressed gene [DEG] 기준 상관계수 최대 *r* = 0.94; **그림23-3a**; [Sanchez-Quant et al. 2023](https://doi.org/10.1186/s13059-023-03075-9)). 아집단 I(38.2%)은 스테롤 및 담즙산 합성(*ATF6*, *CYP8B1*, *HMGCS2*)을, 아집단 II(38.7%)는 탄수화물 대사 및 2상 포합 대사(phase II conjugation metabolism; *LDHA*, *GSTZ1*, *GSTO1*)를, 아집단 III(5.4%, 그중 73.2%가 S기)은 지질 및 3상 수송(*ABCC2*, *ABCC3*, *APOB*)을 담당합니다. 반면 아집단 IV(17.7%)는 유전자 발현이 11배 낮아진 탈분화(dedifferentiation) 세포로 만성 유리지방산(free fatty acid, FFA) 스트레스 아래에서는 전체의 74% 초과 비중으로 확대됩니다. 카페인, 미다졸람, 오메프라졸, S-와파린, 메토프롤롤로 구성된 CYP450 효소 활성 평가용 5종 약물 칵테일(cytochrome P450 phenotyping cocktail)을 처리했을 때 4개 아집단 모두에서 유도된 유전자는 단 8개(*CYP1B1*, *POR*, *CYP1A1*, *CYP1A2*, *RGS9*, *GDF15*, *CYP2A7*, *CYP2B6*)에 그쳤습니다. *CYP3A4*는 아집단 I에서 4배 상승했지만 아집단 III에서는 유의한 유도가 없었고 *CYP2C9* 역시 pseudobulk에서는 1.7배 증가했지만 아집단 III에서는 1.1배에 머물렀습니다(**그림23-3b**). 만성 FFA 처리(올레산과 팔미트산 혼합 200 μM)는 외인성 물질(xenobiotic)의 1–3상 대사 및 수송 기능(*CYP2C9*, *CYP2C19*, *CYP2D6*, *CYP3A4*, *GSTA1*, *GSTA2*, *SULT2A1*, *SLCO1B1*, *ABCG5*)을 모두 저해하여 아집단 III의 CYP 유전자 발현량을 DMSO 대조군 아래로 떨어뜨리면서 인슐린 저항성(insulin resistance) 프로그램을 활성화했습니다. 이는 단일 세포주 기반 간세포 모델이 지방간(steatosis)에서 비율이 크게 바뀌는 대사 아집단들을 평균해 버리는 한계를 보여 줍니다.

![네 가지 색으로 칠한 육각형 간세포 100개씩의 두 판과 유전자 두 개의 유도 막대](../assets/figures/ch23_fig03_four_kinds_of_hepatocyte.png)

**그림 23-3. 약물에 서로 다르게 반응하는 네 무리의 간세포.** (a) 간세포 100개에서 네 무리가 차지하는 비율입니다. 지방산이 지나치게 많으면 무리 IV가 74% 넘게 늘어납니다. 무리 I부터 III까지는 합계만 알 수 있습니다(회색). (b) 약물 다섯 가지를 섞어 처리한 뒤 두 유전자가 유도된 정도입니다. 점선은 변화가 없는 수준이며 all은 전체 세포의 평균입니다. 자료: [Sanchez-Quant et al. 2023](https://doi.org/10.1186/s13059-023-03075-9).

약물 유도성 유전자 조절은 근접 프로모터(proximal promoter)를 넘어 4부에서 다룬 non-coding DNA까지 넓게 뻗어 있습니다. PXR을 발현하는 인간 간세포(ShP51)에 리팜피신을 처리한 뒤 CAGE(Cap Analysis of Gene Expression)로 전사 개시 부위를 측정한 연구는 90,871개의 후보 *cis* 조절 요소(candidate *cis*-regulatory element, CRE) 가운데 2,398개(2.6%, FDR < 0.1)가 약물에 의해 유도됨을 밝혔으며 그중 91%가 원거리 인핸서이고 9%가 프로모터였습니다(**그림23-4**; [Gotoh-Saito et al. 2025](https://doi.org/10.1038/s41467-025-59132-3)). 일차 간세포 PXR ChIP-seq과 교집합 분석해 선별한 364개의 PXR 결합 약물 유도 CRE(프로모터 217개, 인핸서 147개)는 층화 연관불균형 점수 회귀(stratified linkage disequilibrium score regression, S-LDSC)에서 UK Biobank 혈청 빌리루빈, 비타민 D, 칼슘 유전력에 100배 초과 enrichment를 보였으며 364개 중 103개가 전장유전체연관분석(GWAS) locus와 겹쳤습니다(`R² > 0.8`). ShP51과 분화된 HepaRG 세포에서 수행한 CRISPR 결실, CRISPRi 및 리포터 분석은 상류 PBREM 유사 인핸서(DPE15, PBREM과 92% 일치), *UGT1A1* 인트론 인핸서(DPE17; GTEx 간 eQTL *P* < 10⁻⁵, 효과 크기 −0.3), 하류 *CYP24A1* 슈퍼인핸서(DPE128; 변이 `rs6013892` 및 `rs158523`), 그리고 비타민 D 이화작용(catabolism; *CYP24A1*, *CYP27A1*, *CYP27B1*)을 조절하는 *TSKU* 슈퍼인핸서를 기능적으로 확증했습니다. 따라서 non-coding 조절 변이는 단백질 코딩 pharmacogene(약물 반응 관련 유전자)과 함께 간 약물 반응을 직접 규정합니다.

![약물과 결합한 PXR이 인핸서에 붙어 먼 유전자에 작용하는 그림과 겹쳐 놓은 사각형 세 개](../assets/figures/ch23_fig04_an_enhancer_far_from_the_gene.png)

**그림 23-4. 멀리 떨어진 인핸서를 거쳐 유전자를 켜는 약물.** (a) 약물이 수용체 PXR에 결합하면 PXR이 인핸서에 붙어 DNA의 더 먼 곳에 있는 유전자를 활성화합니다. (b) 넓이는 사람 간세포의 조절 요소 후보, 리팜피신을 처리한 뒤 변한 요소, 그 가운데 PXR이 결합한 요소의 수를 나타냅니다. 변한 요소의 91%가 원거리 인핸서였습니다. 자료: [Gotoh-Saito et al. 2025](https://doi.org/10.1038/s41467-025-59132-3).

배양 구조는 모든 간 가상세포의 적용 범위를 규정하는 세 번째 생물학적 변수입니다. 줄기세포 유래 간세포(hiPS-Hep), HepaRG 세포, 3차원(3D) PHH 스페로이드를 비교하면 측정 유전자 17,462개 중 8,148개(47%, FDR < 0.05)에서 differential expression이 나타납니다([Bell et al. 2017](https://doi.org/10.1124/dmd.116.074369)). 기존 2차원(2D) 단층 배양(monolayer culture) PHH는 7일 이내에 ADME, CYP, 수송체 유전자 발현이 최대 1,834배까지 감소하고(**그림23-5a**) hiPS-Hep은 태아형 *CYP3A7*과 *CYP3A5* 발현 signature를 유지하며 HepaRG 세포는 2상 대사 활성 저하와 시간 경과에 따른 특성 변화(temporal drift)를 보입니다. 14일 반복 투여에서 3D PHH 스페로이드는 기전이 서로 다른 6종 간독성 약물 중 5종에서 임상적으로 유의한 독성을 검출했습니다. 트로글리타존의 14일 `IC50 = 1.5 μM`은 3D PHH에서 HepaRG(`34.6 μM`)나 hiPS-Hep(`18.7 μM`)보다 훨씬 민감했고 클로르프로마진(`4.6 μM` 대 `34.1` 및 `24.6 μM`)과 아세트아미노펜(`644 μM` 대 `1,311` 및 `9,439 μM`)에서도 같은 격차가 확인되었습니다(**그림23-5b**). 낮은 독성 수준의 `IC10`(subtoxic IC10) 전사체 분석은 아플라톡신 B1(1,520개 DEG, DNA 손상 및 p53), 아미오다론(863개 DEG, PPAR 및 지질 신호), 클로르프로마진(6,755개 DEG, 세포 사멸 2주 전에 선행하는 BSEP 및 NTCP 억제)을 구분했지만 아세트아미노펜, 트로글리타존, 시멜라가트란에서는 `IC10` 전사 변화가 나타나지 않았습니다([Bell et al. 2017](https://doi.org/10.1124/dmd.116.074369), [Proctor et al. 2017](https://doi.org/10.1007/s00204-017-2002-1)). 다기관 3D PHH 스페로이드 평가는 실험 간 `TC50` `R² = 0.98`과 공여자 3명 간 `R² = 0.89`의 재현성을 보였으며 Seahorse 대사 플럭스로 세포 사멸 이전 미토콘드리아 손상(디클로페낙 및 아미오다론 10 μM, 24시간)을 분리하고 담즙산 병용 노출로 담즙정체(cholestasis; 클로르프로마진 담즙정체 지수[cholestatic index] `CIx = 0.43`, 보센탄 `CIx = 0.49`, *ABCB11* 및 *ABCB4* 억제 매개)를 정량화했습니다. 나아가 약물 간 임상 위험도 차이(에보브루티닙 `<1× C_max` 대 톨레브루티닙 `6× C_max`, 다누글리프론 `15× C_max` 대 오르포글리프론 `>30× C_max`, 상승작용을 보이는 아젤라프라그와 티르제파타이드 병용 `ZIP = +11.33`)을 재현하고 LY3509754의 `TC50`이 PHH 단독 배양 347 μM에서 PHH-비실질세포(non-parenchymal cell, NPC) 공배양(coculture) 124 μM로 낮아지는 면역 증폭 효과까지 드러냈습니다(**그림23-6**; [Li et al. 2026e](https://doi.org/10.1016/j.dmd.2026.100346)).

![평평한 층과 스페로이드로 키운 간세포, 그리고 배양 방법 세 가지에서 약물 세 가지의 독성 용량](../assets/figures/ch23_fig05_flat_or_round.png)

**그림 23-5. 독성을 보이는 용량을 바꾸는 배양의 모양.** (a) 평평한 층에서는 약물을 처리하는 유전자의 발현이 7일 안에 크게 줄어듭니다. 스페로이드에서는 간세포가 사방으로 서로 맞닿습니다. (b) 14일 동안 되풀이해 처리했을 때 생존을 절반으로 줄이는 용량입니다. 사람 간세포 스페로이드는 HepaRG 세포나 줄기세포로 만든 간세포보다 낮은 용량에 반응했습니다. 자료: [Bell et al. 2017](https://doi.org/10.1124/dmd.116.074369).

![다른 간 세포가 있는 스페로이드와 없는 스페로이드, 독성 용량 막대, 그리고 용량 축에 놓은 약물 네 가지](../assets/figures/ch23_fig06_what_other_cells_add.png)

**그림 23-6. 독성 용량의 의미를 바꾸는 다른 간 세포와 혈중 농도.** (a) 스페로이드에 면역세포 같은 다른 간 세포(보라색)를 함께 넣으면 LY3509754가 더 낮은 용량에서 독성을 보였습니다. (b) 독성 용량을 환자의 혈액에서 나타나는 가장 높은 농도로 나눈 값입니다. 에보브루티닙은 환자의 혈중 농도가 독성 용량에 이릅니다(점선이나 그 아래). 자료: [Li et al. 2026e](https://doi.org/10.1016/j.dmd.2026.100346).

### 임상 DILI activity cliff와 구조 유사도 단독 예측의 한계

간독성 모델을 평가하려면 임상 기준 라벨과 그 라벨 자체의 불확실성을 함께 이해해야 합니다. **DILIrank 2.0**은 DILIrank 1.0(1,036종; [Chen et al. 2016](https://doi.org/10.1016/j.drudis.2016.02.015))을 FDA 승인 약물 1,336종으로 확장해 4개 위험 범주(No-DILI-Concern 414종[31%], Ambiguous-DILI-Concern 354종[26%], Less-DILI-Concern 351종[26%], Most-DILI-Concern 217종[16%])로 분류했습니다(**그림23-7a**; [Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485)). 2010년부터 2021년 사이 승인된 약물 300종(항종양제 78종 포함)을 추가하고 기존 49종을 재분류하자 2009–2021년 승인 약물 중 Ambiguous 비중이 42%까지 높아졌습니다. 특히 신규 단백질 키나아제 억제제 가운데 No-DILI-Concern은 1종, Less 또는 Most-DILI-Concern은 18종에 그친 반면 36종이 Ambiguous로 남았습니다. 이러한 4등급 분류를 보완하는 **DILIst**는 분류된 DILIrank 약물 775종에 LiverTox와 문헌 자료를 75% 초과 일치도 기준으로 통합해 1,279종 약물(381개 화학 하위군, DILI+ 768종, DILI− 511종)의 이진 인간 간독성 라벨을 제공합니다([Thakkar et al. 2020](https://doi.org/10.1016/j.drudis.2019.09.022)). 임상 DILI 위험은 소염 및 항류마티스제(27종 중 25종, 90% 초과), 항우울제(29종 중 25종, 86%), ACE 억제제(11종 중 9종, 81%), 항뇌전증제(20종 중 16종, 80%), 인터페론(9종 중 9종, 100%)에 집중되고 효소 제제는 25% 미만으로 낮지만(**그림23-7b**) 이진 라벨은 용량, 잠복기, 중증도의 임상적 폭을 단순화한다는 한계를 안고 있습니다.

![약물의 네 범주를 나타낸 막대와 약물 다섯 계열을 나타낸 알약 줄](../assets/figures/ch23_fig07_drugs_that_harm_the_liver.png)

**그림 23-7. 계열에 따라 크게 다른 간손상의 빈도.** (a) DILIrank 2.0은 승인된 약물 1,336종을 우려 수준에 따라 네 범주로 나눕니다. 354종은 근거가 분명하지 않습니다. (b) 알약 하나가 약물 하나이며 산호색은 간손상이 보고된 약물입니다. 자료: [Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485), [Thakkar et al. 2020](https://doi.org/10.1016/j.drudis.2019.09.022).

이 임상 벤치마크 안에서 구조적으로 유사한 화합물 사이에서 생물학적 활성이나 임상 독성이 크게 달라지는 현상인 **activity cliff**(활성 절벽)는 화학 구조 유사도만으로 세포 독성을 예측할 수 없는 이유를 직접 보여 줍니다. 이진 분자 부분구조 fingerprint 사이의 Jaccard 겹침 계수 `|A ∩ B| / |A ∪ B|`로 0과 1 사이에서 구조 유사도를 재는 **Tanimoto 유사도**(Tanimoto similarity)를 적용해도 같은 해부학적, 치료적, 화학적 분류(Anatomical Therapeutic Chemical, ATC) 4단계 약리 계열 안의 유사 쌍이 정반대 임상 간독성을 보입니다([Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485)). 항안드로겐 제제인 enzalutamide(No-DILI-Concern)와 nilutamide(Most-DILI-Concern)는 MACCS fingerprint Tanimoto 유사도가 0.63에 이르며(**그림23-8**) 리파마이신계 항생제인 rifamycin sodium(No-DILI-Concern)과 rifampin(Most-DILI-Concern)의 MACCS Tanimoto 유사도 역시 0.64입니다. 심지어 염 형태만 달라져도 amifampridine(No-DILI, 중증도 0)과 amifampridine phosphate(Ambiguous, 중증도 3)처럼 임상 라벨이 갈립니다. 2차원 구조 겹침에만 의존하는 분류기는 이런 activity cliff 쌍을 바로 이웃에 배치해 임상 판정을 뒤집어 놓습니다.

![정반대의 라벨을 단 엔잘루타마이드와 닐루타마이드의 구조, 그리고 19개를 함께 가진 부분 30개의 줄](../assets/figures/ch23_fig08_alike_but_not_in_the_liver.png)

**그림 23-8. 간에 미치는 영향이 서로 다른 비슷한 두 분자.** 엔잘루타마이드와 닐루타마이드는 구조의 많은 부분이 같지만 닐루타마이드만 우려 수준이 가장 높습니다. Tanimoto 유사도는 두 분자에 모두 있는 부분(남색)의 수를 어느 한쪽에라도 있는 부분의 수로 나눈 값입니다. 부분 30개는 비율이 같은 예시입니다. 자료: [Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485).

간독성 AI에서 과장된 주장을 막으려면 서로 대체할 수 없는 4가지 임상 예측 대상(`T1`부터 `T4`; **그림23-9**)을 엄격히 구분해야 합니다.

- **T1(화합물 위험 및 용량 안전역)**: 신약 발굴 단계에서 후보 물질의 우선순위를 정하거나 용량 상한을 설정하기 위해 특정 용량 또는 임상 최고 혈장 농도(peak plasma concentration, `C_max`)에서 분자의 간독성 유발 여부를 예측합니다. 최고 노출 농도 `C_max` 단독(기준값 1.26 μM)만으로도 민감도 72.5%와 특이도 73.2%, AUC 72.1(0.721)에 도달합니다([Proctor et al. 2017](https://doi.org/10.1007/s00204-017-2002-1)). 실측 일차 인간 간세포 독성유전체학(toxicogenomics) 자원인 **DILImap**(ToxPredictor; 22장; [Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3))은 특이도 90% 이상 구간에서 검출 약물 수를 144종 중 29종(`C_max` 단독)과 144종 중 42종(LDH 세포독성)에서 142종 중 110종으로 끌어올렸습니다. 맹검 51종 코호트에서는 민감도 88%와 특이도 100%(AUROC 0.96)를 기록하며 COX-2 억제제 안전역(margin of safety, MOS; valdecoxib `MOS > 300`, sulindac `MOS = 31`, lumiracoxib `MOS = 1`)을 구분하고 3상 임상 실패 약물(TAK-875, evobrutinib, BMS-986142, orelabrutinib)을 포착했으며 3D 세포독성과 결합 시 균형 정확도(balanced accuracy)를 최대 98%까지 높였습니다(**그림23-10**).
- **T2(개인별 감수성)**: 처방 전에 어떤 환자가 특이체질성 간손상을 겪을지 예측합니다. Flucloxacillin과 `HLA-B*57:01` allele 조합은 odds ratio (OR) 80.6(95% 신뢰구간 22.8–284.9, 인구집단 기여분율(population attributable fraction, PAF) 0.64)에 달하지만 인구 전체의 임상 DILI 발생률이 100,000인년당 약 14–19건에 불과해 보유자 500–1,000명 중 약 1명만 간손상을 겪습니다(**그림23-11**). 따라서 positive predictive value(PPV)가 0에 가까워 유전형 검사(genotyping)는 주로 위험 배제 목적(`NPV > 0.95`)으로만 활용되며 화합물 정보만 쓰는 모델은 T2를 다룰 수 없습니다.
- **T3(임상 탐지 및 원인 귀속)**: 실제 간손상 발생 시 원인 약물을 판정합니다. 자동화 평가 도구인 RECAM은 RUCAM과 대등한 성능을 보이지만(`AUC 0.89` 대 `0.89`, 전문가 패널 대비 가중 *κ* = 0.62 대 0.56) 생약 제제와 복합 다약제 사용(polypharmacy)은 여전히 제외됩니다.
- **T4(발병 후 예후)**: 이미 간손상이 발생한 환자의 사망이나 간이식 위험을 추정합니다. 혈청 오스테오폰틴(`AUC 0.858`), MCSFR(`0.775`), K18과 MCSFR 병합(특이도 0.738에서 0.889로 상승) 같은 바이오마커가 연구 단계에 있습니다.

![캡슐, 사람, 손상된 간, 채혈관을 차례로 놓은 시간 축](../assets/figures/ch23_fig09_four_questions_about_one_drug.png)

**그림 23-9. 약물 하나를 두고 서로 다른 때에 하는 네 가지 예측.** T1은 약물을, T2는 환자를, T3은 원인을, T4는 결과를 묻습니다. 분자의 구조만 보는 모델은 T1(남색)에만 답할 수 있습니다.

![시험 세 가지가 찾거나 놓친 해로운 약물의 막대와 안전역 축에 놓은 약물 세 가지](../assets/figures/ch23_fig10_more_harmful_drugs_found.png)

**그림 23-10. 단순한 시험보다 해로운 약물을 더 많이 찾아내는 간세포의 RNA.** (a) 간을 해치는 약물 가운데 시험이 찾아낸 약물(산호색)과 놓친 약물(흰색)입니다. 세 시험 모두 해롭지 않은 약물의 90% 이상을 해롭지 않다고 판정하는 조건입니다. (b) 진통제 세 가지의 안전역으로 독성 용량을 혈중 농도로 나눈 값입니다. 점선에서는 두 값이 같습니다. 루미라콕시브는 여유가 없습니다. 자료: [Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3).

![두 개를 표시한 원 1,000개의 판](../assets/figures/ch23_fig11_few_carriers_are_harmed.png)

**그림 23-11. 환자 한 명에 대해서는 알려 주는 것이 적은 강한 위험 대립유전자.** 원 하나는 HLA-B*57:01을 지니고 플루클록사실린을 먹는 사람 한 명입니다. 이 대립유전자의 오즈비는 80.6이지만 1,000명 가운데 간손상(산호색과 옅은 산호색)을 겪는 사람은 한두 명입니다.

가상 간세포 약물 모델인 Hepa-RAFT는 **T1 합성 전 위험 선별**(pre-synthesis hazard triage) 영역에 정확히 자리하며 실측 독성유전체 분석(`DILImap`)과 3D PHH 스페로이드 평가 앞단에서 후보 화학 구조를 거르는 역할을 맡고 약동학 노출 모델링이나 환자 수준 면역유전 선별은 별도 단계에 남깁니다.

---

## 세포 모델을 위한 분자 표현

약물 연계 가상세포의 첫 번째 설계 결정은 저분자 화합물을 대신할 수치 벡터를 고르는 일입니다. 닫힌 인간 유전체 안의 이산 유전자 식별자와 달리 후보 화합물은 분자 그래프, 3차원 conformer(결합 회전 등으로 달라지는 분자의 공간적 형태), 문자열, 표적 상호작용 간선, 혹은 이전 assay에서 측정한 반응 signature 형태로 들어옵니다. 단일세포 perturbation 벤치마크 전반에서 여섯 가지 표현 단계는 합성 전 가용성(사전 측정 없이 화학 구조만으로 임베딩할 수 있는가)과 세포 경로에 대한 생물학적 정렬성 사이의 뚜렷한 절충을 형성합니다.

### 범주형 색인에서 표현형 사전 정보까지의 여섯 가지 표현 단계

현재의 약물 연계 가상세포는 화합물을 점진적으로 정보가 풍부해지는 여섯 단계(`T1`부터 `T6`; **그림23-12**)로 인코딩하며 각 단계는 추론 시 모델이 볼 수 있는 정보의 경계를 정합니다.

1. **단계 1(범주형 및 원핫 식별자)**: Compositional Perturbation Autoencoder(CPA; 약물 188종 대상 256차원 조회표; [Lotfollahi et al. 2023](https://doi.org/10.15252/msb.202211517)), Arc State(원핫 MLP; 25장), AlphaCell 같은 모델은 범주형 식별자(categorical identifier)를 써서 각 스크리닝 화합물의 ID에 대응하는 색인 임베딩을 학습합니다. CPA 임베딩은 작용 기전(후성유전 조절제, 티로신 키나아제 억제제, 단백질 접힘 조절제)별로 군집을 이루지만 닫힌 사전은 미스크리닝 화합물을 임베딩할 수 없어 반응 미측정 약물 벤치마크에서 STATE가 제외됩니다([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)). **Tahoe-x1**은 377종 약물의 학습 가능한 `<drug>` 임베딩을 2,048비트 Morgan fingerprint로 초기화하는 절충 방식을 택했습니다([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint).
2. **단계 2(부분구조 fingerprint 및 2D 분자 descriptor)**: 결정론적 화학정보학 인코더(deterministic encoder)는 분자의 원자, 결합, 고리, 방향족성, 입체화학을 선형 ASCII 문자열로 표기하는 **SMILES**(Simplified Molecular-Input Line-Entry System)만으로 부분구조 fingerprint와 2D 분자 descriptor(분자의 물리화학적, 구조적 특성을 수치화한 분자 기술자) 같은 고정 길이 벡터를 제로샷 계산합니다. **확장 연결 fingerprint**(Extended-connectivity fingerprint, **ECFP / Morgan fingerprint**)는 결합 반경 2 안의 원자 주변 구조를 2,048비트 이진 벡터(ECFP4)로 해시하며([Rogers & Hahn 2010](https://doi.org/10.1021/ci100050t)) PRnet의 1,024비트 기능성 FCFP4([Qi et al. 2024](https://doi.org/10.1038/s41467-024-53457-1)), 166비트 MACCS 키, **chemCPA**, biolord, CMonge가 쓰는 **RDKit-2D descriptor**(약 194–200개 물리화학적, 위상학적 스칼라), DILIPredictor의 Mordred descriptor([Seal et al. 2024](https://doi.org/10.1021/acs.chemrestox.4c00015))가 이 범주에 속합니다. 사전학습 없이도 잡음이 큰 단일세포 스크린에서 강한 경쟁력을 유지하지만 RDKit-2D descriptor는 입체이성질체를 구분하지 못하고(**그림23-13**; [Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)) 임상 activity cliff에서 무너집니다.
3. **단계 3(SMILES 화학 언어 모델 및 확률적 VAE)**: 자기지도 학습 기반 SMILES 시퀀스 인코더는 라벨 없는 SMILES 코퍼스에서 연속 분자 임베딩을 직접 학습합니다. PubChem과 ZINC의 약 11억 개 SMILES로 마스크드 언어 모델링을 수행한 12층, 12헤드, 768차원 linear rotary attention 모델인 **MoLFormer**(MoLFormer-XL)는 MoleculeNet 회귀 벤치마크 5종 모두에서 지도 학습 그래프 신경망을 앞섰고(QM9 MAE `1.5894` 대 MPNN `3.1898`) 분류 벤치마크에서도 높은 ROC-AUC를 기록했으며(BBBP `93.7%`, ClinTox `94.8%`, SIDER `69.0%`; fingerprint 상관 `0.64` 대 ChemBERTa `0.48`; [Ross et al. 2022](https://doi.org/10.1038/s42256-022-00580-7)) Hepa-RAFT와 CrispyDrug에서 가중치가 고정된 화학 인코더로 쓰입니다. 이 범주에는 OP3 우승 앙상블과 CellVS-Net에 쓰인 ChemBERTa, MAP에서 적응한 MoleculeSTM, 그리고 250,000개 ZINC 화합물로 사전학습해 `120 × 35` 원핫 SMILES를 196차원 확률적 잠재 공간에 매핑함으로써 RDKit-2D와 달리 입체이성질체를 구분하는 1D 합성곱 VAE인 **ChemicalVAE**가 포함됩니다([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)).
4. **단계 4(2D 및 3D 분자 그래프와 분자 기하 구조를 고려하는 파운데이션 모델)**: 그래프 인코더는 분자 연결 구조(GCN, MPNN, GATNN, GROVER, JT-VAE, KPGT)나 RDKit으로 생성한 3차원 conformer를 직접 처리하며 StateXDiff, XPert, UniCure, DrugCLIP에 채택된 **Uni-Mol**(512차원 `[CLS]` 및 원자 토큰)이 대표적입니다. 1,467개 모델, 6,039회 실험, 29개 Therapeutics Data Commons(TDC) 벤치마크를 비교한 연구에서 Uni-Mol은 일반화 정준상관분석(generalized canonical correlation analysis) 이후 SMILES 인코더와의 코사인 유사도가 가장 낮은 기하학적으로 구별되는 표현이었고 후기 융합(late fusion)과 함께 Holm 보정 SHAP가 유의하게 0을 넘는 유일한 단일 모달리티였습니다. 모달리티를 1개에서 6개로 늘리면 평균 상대 성능이 `+0.151` 높아졌고 후기 융합이 중간 융합(intermediate fusion)을 앞섰습니다([Martínez Galindo et al. 2026](https://doi.org/10.1038/s41467-026-74487-x)). **DrugCLIP**에서는 550만 개 ProFSA 의사 복합체로 사전학습한 Uni-Mol 결합 포켓-리간드 이중 인코더가 8 × A100 GPU에서 약 24시간 만에 5억 종 초과 화합물을 약 10,000개 단백질에 대해 스크리닝해 도킹 대비 1,000만 배 이상 빠른 속도와 TRIP12 대상 표면 플라스몬 공명(surface plasmon resonance, SPR) 적중률 17.5%를 기록했습니다([Jia et al. 2026](https://doi.org/10.1126/science.ads9530)).
5. **단계 5(표적 정렬, 기전 인식 및 지식 그래프 임베딩)**: 화학 구조를 고립해 인코딩하는 대신 단계 5는 단백질 표적과 생의학 지식 그래프 위로 화합물을 투영합니다. **UniPert-G2CP**는 53,963개 화합물-단백질 상호작용 위에서 ECFP 벡터를 ESM2와 Smith-Waterman 결합 단백질 GNN에 정렬했습니다([Li et al. 2026f](https://doi.org/10.1016/j.cell.2026.06.005)). **MAP-KG**는 14개 자원에서 약물 187,089종, 유전자 22,924개, 간선 694,246개를 통합해 MoleculeSTM, ESM-2, BioBERT를 정렬함으로써 약물 군집 품질을 높이고(Davies-Bouldin 지수 5.78에서 3.55로 하락, 실루엣 0.093에서 0.168로 상승, **그림23-14**) PrimeKG 단독 대비 방향 정확도 +7.2%와 Pearson Δ +11.4%를 더했으며 구성 요소 제거 실험(ablation study)에서 약물-유전자 간선 제거가 가장 큰 하락을 일으켰습니다([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)). 유사한 표적 채널은 XPert HeteroConv([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)), StateXDiff 멀티모달 약물 토큰([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint), CellVS-Net 단백질 표적 벡터([Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149), preprint), 그리고 PSICHIC 결합 확률로 가중된 문헌 표적인 Target ID([Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5), preprint)에서도 핵심으로 작동합니다. 그러나 모든 그래프가 도움이 되지는 않습니다. OP3 벤치마크에서는 추론된 ATAC+RNA 조절 네트워크와 MSigDB 경로를 넣자 평균 행별 RMSE가 오히려 악화되었습니다([Szalata et al. 2024](https://doi.org/10.52202/079017-0650)).
6. **단계 6(반응 유래 및 서로 다른 assay 간 표현형 사전 정보)**: 가장 신호가 강한 임베딩은 화학 구조 대신 다른 세포주나 assay에서 실측한 생물학적 반응을 표현형 사전 정보(phenotypic prior)로 사용하거나 덧붙입니다. 대표적으로 CMonge의 10차원 Wasserstein 다차원 척도법(multidimensional scaling, MDS) 작용 기전 임베딩(`R² = 0.900`, `MMD = 0.013` 대 RDKit `0.781` 및 `0.020`; [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)), Morgan 대체 경로를 갖춘 **AnnFlux**의 LINCS-L1000 consensus signature([Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint), Tahoe-100M에서 Morgan(*r* = 0.11) 대비 평균 *r* = 0.86을 달성한 SVD+Ridge 기반 다른 기준 세포주(source-line) 프로파일([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint), 그리고 37,463종 화합물을 묶어 OP3 화합물 hold-out 평가에서 Spearman `0.2745`(Morgan `0.2638` 대비)를 기록한 Chem-PerturBridge 다중 데이터셋 임베딩([Szałata et al. 2026](https://doi.org/10.48550/arxiv.2605.31522), preprint)이 있습니다.

![약물 하나를 목록, 비트, 문자열, 원자, 단백질, 측정한 변화로 나타낸 그림 여섯 개](../assets/figures/ch23_fig12_six_ways_to_describe_a_drug.png)

**그림 23-12. 모델에 약물을 설명하는 여섯 가지 방법.** 번호는 본문의 여섯 단계를 따릅니다. 목록의 자리(1)는 새 분자에 대해 아무것도 알려 주지 않습니다. 2부터 5까지는 구조에서 계산할 수 있지만 5에는 단백질에 관한 지식도 필요합니다. 측정한 반응(6)에만 그 약물로 한 실험이 필요합니다. 아스피린과 가상의 값으로 그렸습니다.

![기술자는 같고 문자열은 다른 알라닌의 두 거울상](../assets/figures/ch23_fig13_a_molecule_and_its_mirror_image.png)

**그림 23-13. 거울상을 구분하지 못하는 평면 구조의 기술자.** 알라닌의 두 형태는 원자와 결합이 같으므로 2D 기술자가 똑같습니다. SMILES 문자열에서는 @와 @@가 원자단이 놓인 방향을 나타냅니다. 쐐기 모양의 결합은 독자 쪽을 향합니다.

![약물 아홉 개와 단백질 여덟 개의 그래프, 그리고 약물 벡터의 지도 두 개](../assets/figures/ch23_fig14_drugs_and_their_targets.png)

**그림 23-14. 기전이 같은 약물을 한데 모으는 표적 그래프.** (a) 선은 약물과 그 약물이 결합하는 단백질을 잇고 함께 일하는 단백질끼리도 잇습니다. (b) 점 하나가 약물 하나이며 색은 기전입니다. 그래프를 쓰면 무리가 더 촘촘해지고 서로 더 멀어집니다. 지수는 전체 약물에서 보고된 값입니다. 그래프와 점은 예시입니다. 자료: [Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w).

### 경험적 표현 성능 서열과 미측정 화합물 일반화의 상한

화학 지문은 분자 구조의 특징을 나타냅니다. 세포 반응을 실측했다면 세포에서 실제로 일어난 변화까지 알 수 있습니다. 예측 시점에 어떤 정보를 쓸 수 있는지에 따라 모델의 점수가 달라질 수 있습니다.

실험을 시작하기 전에 이 화합물에 대해 무엇을 알고 있습니까? 다른 세포 유형에서 측정한 반응이나 표적 목록이 있을 수 있습니다. 분자 구조만 알 때는 그 구조에서 지문이나 SMILES 임베딩을 구할 수 있습니다.

과제와 자료 분할에 따라 순위는 달라집니다. 같은 화합물을 학습에서 제외한 채 인코더를 비교하고 각 인코더가 어떤 정보를 썼는지 밝힙니다([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint; [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8), [Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint; [Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149), preprint; [Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)). L1000에서 sci-Plex3로 전이한 **chemCPA**의 6종 인코더 비교에서는 결정론적 RDKit-2D descriptor가 가장 높은 DEG 점수 중앙값을 기록했고 그래프 기반 weave는 `r² = 0.65 ± 0.08`로 최하위에 머물렀습니다([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)). 10 μM sci-Plex3에서 80/10/10 **Bemis-Murcko scaffold 분할**(Bemis–Murcko scaffold split)을 7회 반복한 평가([Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5), preprint)에서는 경량 잔차 FiLM-MLP에 Target ID(매개변수 220만 개; 상위 50개 DEG `R² = 0.805 ± 0.074`, `Δ-Pearson = 0.291 ± 0.095`, `Δ-Dir = 0.657`)와 RDKit-2D(190만 개; `R² = 0.787 ± 0.084`, `Δ-Pearson = 0.206`, `Δ-Dir = 0.608`)를 넣은 모델이 3D Uni-Mol(`0.773 ± 0.071`), ChemBERTa(`0.743 ± 0.087`), MoLFormer(`0.717 ± 0.081`), 세포주 Perturb Mean(`0.714 ± 0.092`), Doloris(`0.708`, 5,820만 개), PerturbDiff(`0.673`, 1억 450만 개), chemCPA(`0.625`, 1,130만 개), biolord(`−0.045`, 4,240만 개, **그림23-15**)를 모두 앞섰습니다. 같은 연구의 ablation 실험에서 무작위 유전자별 Target ID 벡터(`Δ-Pearson = 0.291`)가 의미론적 GenePT 벡터(`0.265`)를 이긴 점은 이 비교에서는 표적이 같다는 정보만으로도 예측에 도움이 될 수 있음을 시사합니다. 마찬가지로 *de novo* 치료제 설계 플랫폼인 GPS에서도 ECFP4가 MoCL, Uni-Mol, ChemBERTa, MolT5와 대등하거나 앞섰으며([Xing et al. 2026](https://doi.org/10.1016/j.cell.2026.02.016)) Tahoe-100M 대상 600개 모델 스윕 역시 MiniMol을 제외한 기성 SMILES 파운데이션 모델이 fingerprint와 표적 임베딩에 뒤처지고 로그 배수 변화(log-fold change, logFC) 회귀에서 negative control을 넘지 못했다고 보고했습니다([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint).

![매개변수 수와 점수로 배치한 모델 여섯 개와 평균 반응을 나타낸 점선](../assets/figures/ch23_fig15_a_small_model_is_enough.png)

**그림 23-15. 훨씬 큰 모델보다 점수가 높은 작은 모델 두 개.** 고리 구조가 학습 자료에 없던 약물에서 얻은 R²이며 본문의 모델 가운데 여섯 개입니다. 작은 모델의 점수는 분할을 되풀이할 때 0.07에서 0.09만큼 달라졌습니다. 작은 모델 두 개는 같은 신경망을 씁니다. 하나는 약물의 알려진 표적을, 다른 하나는 2D 기술자를 읽습니다. 점선은 세포주마다 평균 반응을 예측한 점수입니다. 화살표는 축보다 낮은 값을 나타냅니다. 자료: [Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5), preprint.

이 경험적 서열에는 서로 다른 두 과제를 가르는 결정적 조건이 숨어 있습니다. **교차 맥락 전이**(cross-context transfer)는 이미 다른 세포주나 분석에서 실험적으로 측정된 화합물을 새 세포 맥락으로 옮기는 과제이며 단계 6 반응 유래 사전 정보가 Tahoe-100M에서 `r = 0.86`([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint)과 CMonge에서 `R² = 0.900`(**그림23-16**; [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8))을 기록하는 영역입니다. 반면 **합성 전 미측정 화합물 스크리닝**(pre-synthesis unprofiled screening)은 어떤 실험 측정도 없는 분자의 SMILES 문자열 하나만 입력으로 받습니다. 합성 전에는 단계 6 사전 정보가 존재하지 않으므로(**그림23-12**) 초기 약물 선별은 단계 2–5 구조-표적 인코더에 의존하거나 Hepa-RAFT처럼 SMILES에서 가상 세포 반응을 먼저 예측하는 계산적 다리를 세워야 합니다.

![두 세포주에서 비슷하게 변한 유전자 17개와 막대 두 쌍](../assets/figures/ch23_fig16_a_response_measured_elsewhere.png)

**그림 23-16. 구조보다 예측에 더 도움이 되는 다른 세포주의 반응.** (a) 같은 약물은 두 세포주에서 같은 유전자를 바꾸는 때가 많습니다. 변화량은 예시입니다. (b) 구조를 읽는 모델(회색)과 측정한 반응을 읽는 모델(남색)의 점수입니다. 두 데이터셋은 서로 다른 지표를 씁니다. 남색 막대에는 그 약물로 먼저 한 실험이 필요합니다. 자료: [Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint, [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8).

---

## 약물 벡터와 세포 상태를 연결하는 조건화 인터페이스

분자 임베딩을 고르는 일은 설계 문제의 절반에 불과합니다. 서로 독립적인 두 번째 아키텍처 결정은 그 화학 벡터와 농도가 내부 세포 표현을 *어떤 방식으로* 변조하는가입니다. 똑같은 분자 descriptor라도 균일한 잠재 이동으로 더할 때, 최적수송 사상 안에 벡터 이어 붙이기(concatenation)로 입력할 때, 유전자별 곱셈 계수로 변환할 때, 0으로 초기화된 잔차 게이트로 주입할 때, 교차 어텐션으로 융합할 때, 혹은 관측된 약물 반응의 비모수 메모리를 검색하는 키로 쓸 때 서로 다른 패턴을 보입니다.

### 가산적 이동, 최적수송 concatenation, FiLM, AdaLN-Zero

단일세포 모델링에서 연속 잠재 공간과 유전자 공간 perturbation 디코더의 대부분은 네 가지 조건화 연산자에 속합니다.

1. **용량 스케일러를 동반한 가산적 잠재 이동**(additive latent shift): CPA([Lotfollahi et al. 2023](https://doi.org/10.15252/msb.202211517)), **chemCPA**([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)), **scVIDR**([Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)), TxPert([Wenkel et al. 2026](https://doi.org/10.1038/s41587-026-03113-4))는 기저 세포 임베딩, 세포 공변량 벡터, 용량으로 스케일링된 약물 벡터를 더해 디코딩합니다. 다용량 생쥐 간 TCDD snRNA-seq에서 scVIDR은 잠재 공간 최소제곱 이동과 용량에 대한 로그 선형 보간(log-linear interpolation)을 결합해 30 mg/kg 문맥역 간세포에서 `HVG R² = 0.92`와 `DEG R² = 0.81`을, IFN-β PBMC에서 `HVG R² = 0.97`(scGen `0.92`, CellOT `0.66` 대비)을 달성했습니다(의사 용량 대 로그 용량 `R² = 0.76`; [Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)). 가산적 조합은 해석하기 쉬운 용량 곡선을 만들지만 chemCPA의 적대적 요인 분리(adversarial disentanglement)는 근사 수준에 그치며(sci-Plex3에서 공변량 정보를 완전히 분리했을 때의 최적 기준값인 3%와 51%에 도달하지 못하며; [Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)) 잠재 공간에서 모든 세포에 동일한 이동을 적용하는 방식은 약물 감수성 아집단과 drug-tolerant 아집단이 형성하는 이봉 반응 분포를 제대로 재현하지 못합니다(`chemCPA MMD = 0.195` 대 CMonge `0.020`; **그림23-17**; [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)).
2. **직접 concatenation과 primal optimal transport 또는 플로우**: CMonge([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)), WAVE([Lv et al. 2026](https://doi.org/10.1038/s41467-026-77645-3)), PerturbNet([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)), CrispyDrug([Saab et al. 2026](https://doi.org/10.48550/arxiv.2612.06605), preprint), CellFlow([Klein et al. 2025b](https://doi.org/10.1101/2025.04.11.648220), preprint)는 최적수송의 primal 정식화를 직접 사용하는 primal optimal transport 사상이나 속도장 신경망에 세포 상태, 약물 벡터, 용량을 concatenation해 서로 다른 기저 상태의 세포가 각기 다른 궤적을 따르게 합니다. CMonge는 chemCPA(137만 개)보다 60배 적은 23,000개 매개변수만으로 36개 조건별 최적수송 사상과 표본 내 성능이 대등하며(`R² = 0.974` 대 `0.978`) 10–10,000 nM 범위의 학습에 포함되지 않은 용량 조건의 `R²`를 `0.864`, `0.931`, `0.878`, `0.527`로 유지합니다([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)). 그럼에도 고정 임베딩 위에 학습한 범용 확산, 플로우 매칭, 슈뢰딩거 브리지 디코더는 각각 약 1,000 GPU시간을 쓰고도 k-최근접 이웃 회귀를 넘지 못했습니다([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint).
3. **특성별 선형 변조**(Feature-wise Linear Modulation, **FiLM**): Hepa-RAFT([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop)와 경량 잔차 FiLM-MLP([Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5), preprint)에 채택된 **Feature-wise Linear Modulation**(FiLM)은 약물, 세포 유형, 용량 맥락에서 특성별 곱셈 계수 `γ_g`와 가산 편향 `β_g`를 예측해 `h'_g = γ_g ⊙ h_g + β_g`를 적용합니다([Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)). 원 논문의 ablation 실험에서 FiLM은 CLEVR 오차를 절반으로 낮추었고(4.5%에서 2.3%) 곱셈 계수가 조건화 성능의 대부분을 담당함을 보였습니다. 평가 시 `γ`를 테스트 평균으로 대체하면 정확도가 65.4% 떨어진 반면 `β` 대체는 1.0% 하락에 그쳤고 시그모이드나 하이퍼볼릭 탄젠트로 `γ` 범위를 제한해도 `γ = 1` 고정과 맞먹는 손실이 발생했습니다(**그림23-18**; [Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)).
4. **적응형 층 정규화 제로**(Adaptive LayerNorm-Zero, **AdaLN-Zero**): AnnFlux([Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint), StateXDiff([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint), scDFM에 쓰인 **Adaptive LayerNorm-Zero**(AdaLN-Zero)는 정규화된 활성값을 변조하면서 각 잔차 블록 출력을 `α = 0`으로 초기화한 맥락 조건부 게이트와 곱해 학습 초기에 모든 블록이 정확한 항등 사상(identity mapping)으로 출발하도록 보장합니다([Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387)). ImageNet(400,000스텝) 확산 트랜스포머 비교에서 AdaLN-Zero는 `FID-50K = 19.47`(118.64 Gflops)을 기록해 표준 AdaLN(`25.21`), 교차 어텐션(`26.14`, 연산량 +15%), 인컨텍스트 토큰(`35.24`)을 모두 앞섰습니다(**그림23-19**; [Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387)). 다만 단일세포 생물학에는 뚜렷한 경험적 공백이 남아 있습니다. 동일한 생물학적 데이터 위에서 AdaLN-Zero를 단순 concatenation이나 교차 어텐션과 직접 비교한 ablation 실험은 아직 보고되지 않았습니다.

![같은 화살표로 옮기거나 저마다 다르게 옮긴 세포 두 무리와 오차 막대 두 개](../assets/figures/ch23_fig17_one_shift_for_all_cells.png)

**그림 23-17. 제자리에 있어야 할 세포까지 옮기는 하나의 이동.** (a) 가산 모델은 두 무리에 같은 변화를 더합니다. (b) 세포마다 상태를 살피는 모델은 반응하는 무리만 옮깁니다. 세포는 예시입니다. (c) 하나의 이동을 더하는 chemCPA와 상태를 쓰는 CMonge가 예측한 분포의 오차입니다. 자료: [Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8).

![기울기가 다른 선 세 개, 높이가 다른 선 세 개, 잃은 정확도의 막대](../assets/figures/ch23_fig18_the_gain_matters_more.png)

**그림 23-18. 이동보다 많은 정보를 담는 FiLM의 배율.** (a) 배율은 출력이 입력을 얼마나 강하게 따르는지를 바꿉니다. (b) 이동은 모든 입력에 같은 양을 더합니다. (c) 배율이나 이동을 평균값 하나로 바꾸었을 때 이미지에 관한 질문에서 잃은 정확도입니다. 자료: [Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671).

![닫힌 문과 열린 문이 있는 블록의 우회로와 오차 막대 네 개](../assets/figures/ch23_fig19_a_gate_that_starts_closed.png)

**그림 23-19. 0에서 시작해 신호를 그대로 둔 채 학습을 시작하게 하는 문.** (a) 처음에는 문이 닫혀 있어 입력이 그대로 지나갑니다(남색). 학습하는 동안 문이 열려 블록의 출력이 더해집니다(산호색). (b) 조건을 넣는 방법 네 가지로 확산 모델이 만든 이미지와 진짜 이미지 사이의 거리(FID)입니다. 낮을수록 좋습니다. 단일세포에서는 아직 이런 비교가 없습니다. 자료: [Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387).

<iframe src="../assets/animations/drug-conditioning-film.html" title="애니메이션: 유전자별 FiLM 변조로 구조가 유사한 activity cliff 약물 enzalutamide와 nilutamide의 간세포 전사 반응을 분리하는 과정" loading="lazy" style="display:block;width:100%;height:604px;margin:1.5em 0 1em;border:0">

![MACCS Tanimoto 유사도 0.63을 공유하는 activity cliff 쌍 enzalutamide(No-DILI)와 nilutamide(Most-DILI)가 6개 간 유전자에 대한 유전자별 FiLM 변조(gamma 곱 h 더하기 beta)를 거쳐 서로 다른 모의 간세포 반응을 만드는 도식](../assets/animations/drug-conditioning-film.png)

</iframe>

유전자별 곱셈 조건화는 유사한 화학 부분구조를 공유하는 화합물을 세포 상태 디코더가 어떻게 갈라놓는지 설명합니다. Enzalutamide(No-DILI-Concern)와 nilutamide(Most-DILI-Concern)는 fingerprint 공간에서 MACCS Tanimoto 0.63으로 맞닿아 있지만([Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485)) 위 모의 애니메이션 예시처럼 약물 임베딩과 용량에서 유전자별 곱셈 계수 `γ_g`와 가산 편향 `β_g`를 예측하면 간세포 디코더는 enzalutamide에서는 변화시키지 않던 *GDF15* 같은 스트레스 마커를 nilutamide 조건에서 증폭하고 담즙산 수송체(*ABCB11*, *SLC10A1*)를 억제할 수 있습니다. [Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)가 입증한 65.4% 대 1.0% ablation 비대칭과 일치하게 곱셈 계수 `γ_g`가 유전자별 반응성을 지배하므로 `γ_g`를 1로 평탄화하면 두 화합물의 분리가 무너지지만 `β_g`를 0으로 두어도 방향성 분기는 대부분 유지됩니다.

### 교차 어텐션, 약물 토큰, 비모수 검색 증강

최근 등장한 두 가지 조건화 설계는 전역 잠재 벡터를 넘어 토큰 수준 상호작용과 명시적 참조 메모리로 확장됩니다.

5. **교차 어텐션 및 결합 `<drug>` 토큰 셀프 어텐션**: 어텐션 기반 perturbation 트랜스포머는 개별 유전자가 분자, 표적, 용량, 시간 토큰에 직접 주의를 기울이게 합니다. **MAP**은 용량으로 스케일링된 MoleculeSTM 토큰(`δ z_mol`), 기저 세포 표현, 지식 그래프로 융합된 유전자 토큰을 concatenation한 시퀀스에 4층 셀프 어텐션을 적용해 Tahoe-100M의 반응이 사전에 측정되지 않은 약물 16종에서 상위 50개 DEG Pearson Δ를 +11.8%(`0.620–0.942`) 끌어올리고 sci-Plex3 `0.827`, OP3 `0.861`을 달성했습니다([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)). 이중 분기 트랜스포머인 **XPert**는 기저 유전자 셀프 어텐션에 세포 쿼리에서 약물 원자(Uni-Mol), 생물학 그래프(HeteroConv), 10구간 용량 및 시간 토큰으로 향하는 교차 어텐션을 결합해 L1000 단일 용량 단일 시점 `x_deg` Pearson 상관을 TranSiGen 대비 warm +8.2%, cold-drug +15.9%, cold-cell +36.7%(MSE −78.2%) 높였고 다용량 cold-cell +30.54%와 CDS-DB 유방암 +15.04% 및 백혈병 +12.58% 전이 향상을 보였습니다([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)). 비슷한 토큰 조건화는 UniCure([Chen et al. 2026b](https://doi.org/10.1016/j.ccell.2026.07.010)), StateXDiff([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint), Tahoe-x1([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint)에서도 핵심 역할을 합니다. 다만 세 가지 해석상 유의점이 따릅니다. Tahoe-x1은 3B(30억) 매개변수 모델에서만 scBaseCount 코퍼스 확장과 함께 `<drug>` 토큰을 도입해 단독 효과를 분리한 ablation이 없고 MAP 역시 어텐션과 단순 concatenation의 비교 실험을 보고하지 않았으며 전체 유전자 토큰 셀프 어텐션은 `scDrugPerturb-Bench`에서 가장 높은 GPU 실행 비용을 기록했습니다([Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint).
6. **비모수 검색 증강**(non-parametric retrieval augmentation): 현대 Hopfield 기반 퓨샷 약물 검색(`MHNfs`; [Schimunek et al. 2023](https://openreview.net/forum?id=XrMWUuEevr))에서 영감을 얻은 **검색 증강 가상세포**(retrieval-augmented virtual cell)인 Hepa-RAFT([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop)는 가중치가 고정된 학습 디코더에 실험으로 프로파일링된 참조 약물 메모리를 결합합니다. 이웃 가중 평균은 추가 학습 매개변수를 0개로 유지하므로 모델 가중치를 재학습하지 않고도 새로운 wet lab 실험 자료로 메모리를 확장할 수 있고 소표본 독성학 과제에서 강한 규제(regularization) 효과를 내며 질의마다 사람이 검토할 수 있는 최근접 이웃 목록을 바로 출력합니다.

> **[선택 심화: 수학]**
>
> *여섯 가지 약물-세포 조건화 연산자*
>
> Perturbation을 가하지 않은 기저 세포 상태를 `z_basal`(또는 유전자별 활성값 `h_g`), 질의 약물 임베딩을 `d_q`, 세포 유형 맥락을 `c`, 농도를 `δ`로 둡니다.
>
> 1. *가산적 이동 + 용량 스케일러*: `z' = z_basal + s(h_d, δ) z_d + z_c`이며 `s(h_d, δ)`는 용량 `δ`에 따라 perturbation 크기를 단조 조절합니다.
> 2. *Primal optimal transport concatenation*: `t = s + v_θ([s, c_drug, c_dose])`이며 `v_θ`는 concatenation된 약물 및 로그 용량 벡터에 조건화된 상태 의존 변위를 학습합니다.
> 3. *유전자별 FiLM*: `(γ_g, β_g) = f_cond(d_q, c, δ; g)`와 `h'_g = γ_g ⊙ h_g + β_g`로 각 유전자 `g`를 곱셈 계수 `γ_g`와 가산 편향 `β_g`로 독립 변조합니다.
> 4. *AdaLN-Zero*: `x' = x + α(c) ⊙ Block((1 + γ(c)) ⊙ LN(x) + β(c))`이며 초깃값 `α(c) = 0`으로 각 잔차 블록이 항등 사상에서 출발하도록 합니다.
> 5. *교차 어텐션 대 결합 `<drug>` 셀프 어텐션*: 교차 어텐션은 `Attn(Q = H_cell, K = H_drug, V = H_drug)`를 계산하고 결합 셀프 어텐션은 concatenation된 약물 및 유전자 토큰 시퀀스에 `Attn([z_drug, h_cls, T_genes])`를 적용합니다.
> 6. *비모수 검색 증강*: 헤드 1은 학습 이웃 잔차로 보정 전 디코더 출력을 `ŷ_q^corr = ŷ_q^pred + Σ_i w_i (y_i^real − ŷ_i^pred)`와 같이 보정하고 헤드 2는 유사도 가중 이진 DILI 확률 `P(DILI+ | q) = Σ_i w_i I[DILI_i = 1]`을 상위 `k`개 참조 화합물에 대해 계산합니다.

**표23-1**은 여섯 가지 조건화 인터페이스의 수학적 연산자, 용량 처리 방식, 대표 모델, 경험적 절충을 정리합니다.

**표 23-1. 저분자 임베딩과 세포 상태를 연결하는 조건화 인터페이스: 수학적 연산자, 용량 주입, 호환 표현 단계 및 경험적 절충.**

| 인터페이스 | 대표 연산자 | 용량 / 시간 처리 | 대표 모델 | 실증 근거 및 절충 |
|---|---|---|---|---|
| 가산적 잠재 이동 + 용량 스케일러 | `z' = z_basal + s(h_d, δ) z_d + z_c` | 약물별 Hill 또는 화학 조건부 스케일러 `s(h_d, δ)`, 로그 선형 보간 | CPA([Lotfollahi et al. 2023](https://doi.org/10.15252/msb.202211517)), chemCPA([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)), scVIDR([Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)), TxPert([Wenkel et al. 2026](https://doi.org/10.1038/s41587-026-03113-4)) | 해석 가능한 용량 곡선(`scVIDR` 간 `HVG R² = 0.92`); 근사적 요인 분리와 균일 이동으로 이봉 아집단 붕괴(`chemCPA MMD = 0.195`) |
| Concatenation 및 primal optimal transport / 플로우 | `t = s + v_θ([s, c_drug, c_dose])` | Concatenation된 `log(δ)` + DeepSets 풀링(CMonge), 고정 10 μM / 24시간(WAVE) | CMonge([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)), WAVE([Lv et al. 2026](https://doi.org/10.1038/s41467-026-77645-3)), PerturbNet([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)), CrispyDrug(preprint), CellFlow([Klein et al. 2025b](https://doi.org/10.1101/2025.04.11.648220), preprint) | CMonge는 23,000개 매개변수(chemCPA 137만 개 대비 60배 적음)로 `MMD = 0.020` 달성; 고정 임베딩 위 범용 확산 및 플로우는 kNN 미달([Cole et al. 2026](https://doi.org/10.64898/2026.02.18.706454), preprint) |
| 특성별 선형 변조(FiLM) | `h'_g = γ_g(c) ⊙ h_g + β_g(c)` | 연속 `0.01–100 μM` 학습(Hepa-RAFT 추론은 표준 처리 농도 `HepaRG, 5 μM`) | Hepa-RAFT([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop), FiLM-MLP([Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5), preprint) | 곱셈 `γ`가 65.4% 대 1.0% ablation 영향 주도([Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)); 1.9–2.2M FiLM-MLP가 Murcko scaffold 분할에서 11.3–104.5M 심층 단일세포 모델 초과 |
| AdaLN-Zero | `x + α(c) ⊙ Block((1 + γ) LN(x) + β)`(`α = 0` 초기화) | 정현파 시간 임베딩 + 객체 슬롯(AnnFlux), 약물당 단일 용량 | AnnFlux([Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint), StateXDiff([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint) | ImageNet DiT에서 항등 초기화가 교차 어텐션 초과(`FID 19.47` 대 `26.14`; [Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387)); 생물학 데이터 concatenation 대비 ablation 부재 |
| 교차 어텐션 및 결합 `<drug>` 토큰 | `Q = H_cell, K,V = H_drug` 또는 `Attn([z_drug, h_cls, T_genes])` | `δ · z_mol`(MAP), 10구간 용량 및 시간 토큰(XPert), 로그 용량 변조(UniCure) | MAP([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)), XPert([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)), Tahoe-x1([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint), UniCure([Chen et al. 2026b](https://doi.org/10.1016/j.ccell.2026.07.010)) | 강한 cold-drug 및 cold-cell 향상(MAP Tahoe Pear Δ `+11.8%`, XPert cold-cell `+36.7%`); Tahoe-x1 `<drug>`은 3B 규모와 교란됨; GPU 비용 최고(MAP) |
| 비모수 검색 증강 | `ŷ_q^pred + Σ w_i (y_i^real − ŷ_i^pred)` 및 가중 소프트 투표 | 고정 참조 메모리 위 표준 가상 반응 조건(`HepaRG, 5 μM`) | Hepa-RAFT([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop); MHNfs 착안([Schimunek et al. 2023](https://openreview.net/forum?id=XrMWUuEevr)) | 추가 학습 매개변수 0개; `Pear_ΔDE20` `+30.9%`(`0.482 → 0.631`) 및 DILI AUROC `0.555 → 0.779` 향상; 검색 이웃 근거 기록을 갖춘 갱신 가능 메모리 |

---

## 유전 perturbation과 화합물 perturbation 공간을 잇는 다리

집단 규모 pooled CRISPR 스크리닝은 약 20,000개의 인간 단백질 코딩 유전자를 체계적으로 knockout하거나 억제할 수 있지만 단일세포 화합물 아틀라스는 10⁶⁰개 이상의 약물 후보 구조 가운데 수백 종만 프로파일링하는 경우가 대부분입니다. 저분자 화합물이 이미 유전 perturbation 실험에서 조사된 효소나 수용체를 억제한다면 유전 스크리닝에서 학습한 전사 반응 구조를 화학 공간으로 전이해 소표본 화합물 예측을 끌어올릴 수 있습니다. 동시에 교차 모달리티 정렬은 저분자 화합물이 흔히 여러 off-target(의도한 표적 외 분자 표적)에 결합하거나 억제제 대신 작용제나 알로스테릭 안정화제로 작용하고 단일 유전자 knockout으로 재현되지 않는 비특이적 세포 스트레스를 유발한다는 근본적인 생물학적 비대칭도 드러냅니다(**그림23-20**).

![CRISPR로 없앤 유전자와 그 단백질에 붙은 약물이 만드는 비슷한 변화 막대](../assets/figures/ch23_fig20_a_drug_and_a_knockout.png)

**그림 23-20. 거의 같은 변화를 일으키는 약물과 유전자 knockout.** (a) 유전자가 없으면 단백질이 만들어지지 않고 다른 유전자의 RNA가 변합니다. (b) 같은 단백질을 막는 약물은 같은 유전자들을 바꿉니다. 약물은 다른 단백질에도 결합하므로 knockout에서는 보이지 않는 변화가 더해집니다(보라색). 변화량은 예시입니다.

### 대조 정렬, 인과 균형화, 모듈형 normalizing flow

세 가지 아키텍처 계열은 세포 상태를 예측하기에 앞서 유전 perturbation 공간과 화합물 perturbation 공간을 명시적으로 결합합니다. **UniPert-G2CP**는 4,250개 단백질과 8,533종 화합물에 걸친 53,963개 비중복 화합물-단백질 상호작용(CPI) 위에서 ECFP 분자 임베딩을 ESM2 서열 특성과 Smith-Waterman 19,187단백질 국소 정렬 그래프 신경망이 결합된 단백질 인코더에 대조 정렬했습니다([Li et al. 2026f](https://doi.org/10.1016/j.cell.2026.06.005)). 학습에 포함되지 않은 37,820종 화합물(`max Tanimoto < 0.6`)에 대한 CPI 검색에서 UniPert는 상위 0.5% `19.19`, 1% `12.54`, 5% `4.88`, 10% `3.28`의 enrichment factor를 달성했으며 18개 작용 기전 범주 중 13개에서 기전 간 표준화 평균 차이(standardized mean difference, SMD)를 1.61에서 1.85로 높였고 표적 약리 계열 군집화를 ESM 단독 대비 ARI +76.3%와 NMI +47.0% 개선했습니다. **유전-화학 사전학습**(Genetic-to-Chemical Pretraining, **G2CP**) 전략으로 약 5,000개 CRISPR 유전자에 대해 반응 모델을 먼저 사전학습한 뒤 화합물 파인튜닝을 수행하자 5개 LINCS 세포주에서 화학 학습 데이터 20% 조건의 미학습 화합물 예측 성능이 전체 +375.4% 향상되었고 이득은 유전 사전학습 약 50%(약 2,500개 유전자) 부근에서 포화되었습니다. 화합물이 4,000종 미만인 HT29 세포주는 유전 사전학습 없이는 학습에 실패했고 DepMap 필수 유전자가 무작위 유전자보다 우수했으며 세포주 특이적 사전학습이 다중 세포주 통합 사전학습을 앞섰습니다. 다만 네 가지 경계가 이 성과를 제한합니다. 학습이 단일 조건(10 μM, 24시간)의 벌크 978개 LINCS 랜드마크 유전자에 의존했고 CPJUMP1 세포 형태 전이는 약했으며 단백질 코딩 표적만 그래프에 포함되고 +375.4% 상대 향상 수치의 기준값 절댓값이 본문에 보고되지 않았습니다.

두 번째 다리는 두 perturbation 모달리티를 인과적 규제를 적용한 단일 잠재 공간에 매핑합니다. **CrispyDrug**([Saab et al. 2026](https://doi.org/10.48550/arxiv.2612.06605), preprint)는 가중치가 고정된 MoLFormer와 로그 용량 화학 임베딩, 그리고 ESM2 유전 임베딩을 인과 균형화(causal balancing)를 위한 Sinkhorn Wasserstein 균형 손실로 학습한 하나의 K562 zero-inflated negative-binomial (ZINB) 잠재 공간(총 432,448개 세포: Replogle CRISPRi 1,089종과 sci-Plex3 약물 289종 중 189종)에 정렬한 뒤 2단계 교차 모달리티 검색 디코더를 학습합니다. 결합 교차 모달리티 벤치마크에서 CrispyDrug은 `R² = 0.9666`(`MAE = 0.0883`)으로 PerturbMean(`−63.93`)과 선형 기준 모델(`−52.45`)을 크게 앞섰습니다. 그러나 단일 모달리티 분할에서는 선형 기준 모델(화합물 `R² = 0.9293`, 유전 `0.9994`)과 PerturbMean(`0.9267`, `0.9986`)이 모두 CrispyDrug(결합 `0.8296` 및 화합물 단독 `0.8775`, 결합 `0.9940` 및 유전 단독 `0.9982`)을 앞서 교차 모달리티 정렬과 단일 모달리티 충실도 사이의 반복적인 절충을 드러냈습니다.

세 번째 전략은 가역 변환으로 확률분포를 모델링하는 모듈형 normalizing flow로 perturbation 인코딩과 세포 분포 모델링을 분리합니다. **PerturbNet**은 교체 가능한 인코더인 ChemicalVAE(196차원 확률적 SMILES 잠재 공간), GenotypeVAE(15,988개 Gene Ontology 용어), ESM-1v 코딩 변이 임베딩을 scVI ZINB 세포 공간 위의 20블록 조건부 가역 신경망(`cINN`) 하나에 연결합니다([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)). ZINB 디코더는 Norman 분할 5개 중 5개 모두에서 가우시안 디코더를 앞섰고 *GATA1* 점 mutation 7,847개를 모두 예측해 상위 10개 대효과 후보 중 8개가 PDB 3VD6 DNA 접촉 부위 또는 인접 위치에 놓임을 보였으며 입체이성질체 중복을 제거한 LINCS-Drug(19,990종 화합물)에서 가장 높은 평균 및 중앙값 `R²`를 기록했지만 학습에 포함되지 않은 약물과 세포 유형의 동시 일반화에는 여전히 도달하지 못했습니다.

### 공유 의존 네트워크, 객체 슬롯 SDE, 대규모 약물 토큰

세 가지 상호 보완적인 아키텍처는 유전자 의존 네트워크, 연속 시간 확률 동역학, 또는 멀티모달 토큰 시퀀스 수준에서 모달리티를 연결합니다. **CellVS-Net**은 저분자 화합물, shRNA, 개방 해독틀(ORF), 리간드 네 모달리티에 걸쳐 공동 학습한 50개 주성분 기반 메타유전자(metagene)에 대해 맥락 조건부 가우시안 그래프 모델(Gaussian graphical model, GGM)을 구성하고 학습된 공통 추론 모델을 재사용하는 amortized inference를 적용합니다([Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149), preprint). 표적 인코딩은 화합물 네트워크 MSE를 47% 낮춰 Morgan fingerprint(45%)를 앞섰으며 4모달리티 공동 학습은 모든 모달리티의 오차를 줄였습니다(ORF −50% [`0.680 → 0.341`], shRNA −18% [`0.674 → 0.552`], 리간드 −8%, 화합물 −2%). 다만 DDR-Bench 검색에서는 화합물 단독 인코딩이 공동 학습을 여전히 앞섰습니다. DTR-Bench 화합물-shRNA 표적 매칭 평가(332 × 194쌍)에서는 구조 결합 모델 SPRINT가 무작위 수준에 머문 반면 CellVS-Net이 AUROC와 AUPRC에서 우연 이상을 유의하게 넘은 유일한 모델이었으나 모든 화합물이 억제제로 작용한다고 가정했고 절대 Hits@k는 대부분 0.4 미만이었습니다.

연속 시간 동역학 역시 별도 백본 없이 유전자와 화합물 객체를 하나로 묶을 수 있습니다. **AnnFlux**는 유전자(STRING v12 Node2Vec, 미등록 시 ESM2 대체)와 약물(LINCS-L1000 consensus signature, 미등록 시 Morgan Tanimoto 대체)을 유형별 객체 슬롯(object slot)으로 인코딩하고 순열 불변(permutation-invariant) 트랜스포머를 거쳐 32차원 DRVI 음이항 세포 공간 위의 3블록 AdaLN-Zero 신경 확률미분방정식 drift로 전달합니다([Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint). 단일세포 약물 데이터셋인 sci-Plex3에서 AnnFlux는 상위 50개 공통 DEG 일치도 `0.82`를 기록해 CMonge(`0.77`)와 chemCPA(`0.59`)를 앞섰고(Resminostat Reactome Jaccard `0.85`, 136개 공유 경로) Cook A549 상피-중간엽 전이(epithelial-to-mesenchymal transition, EMT) 1일 hold-out 평가에서는 `PCC-Δ top-50 = 0.978`과 `MMD = 0.085`를 달성했습니다.

파운데이션 모델 규모에서는 **StateXDiff**가 멀티모달 약물 토큰(Uni-Mol, L1000 표현(view), HeteroSAGE 그래프 증류(graph distillation))을 71토큰, 12층 AdaLN-Zero 확산 트랜스포머(매개변수 8,500만 개) 및 품질 기반 게이팅을 적용한 pseudo-protein 표현(BMMC CITE-seq `r = 0.83`)와 결합했습니다([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint). Tahoe-100M 세포 맥락 상위 100개 DEG 평가에서 StateXDiff는 에너지 거리를 42%(`1.13` 대 CellFlow `1.95`), Wasserstein 거리를 42%(`3.61`), KL 발산을 72%(`4.79`) 줄였지만 MSE에서는 `baseReg`(`0.0802` 대 `0.0627`)에, `trVAE`의 `PCCΔ`(`0.883` 대 `0.889`)에 뒤처졌으며 학습에서 제외한 평가 약물이 L1000 약물 토큰 사전학습과 겹칠 수 있다는 미해결 한계를 남겼습니다. 이와 나란히 **Tahoe-x1**(2억 6,600만 개 세포로 학습한 30억 매개변수 모델, 3–30배 높은 연산 효율 및 `MFU ≈ 0.43`, MSigDB hallmark `AUPRC = 0.31`; 19장)은 377종 Tahoe 화합물의 2,048비트 Morgan fingerprint로 초기화한 학습 가능 `<drug>` 토큰을 덧붙였으나 3B 규모에서만 도입해 scBaseCount 코퍼스 확장과 `<drug>` 토큰의 효과를 분리한 ablation을 제시하지 못했습니다([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint).

이 약물 연계 모델들은 서로 다른 세포주, 용량, 유전자 패널, 데이터 분할, 지표를 다루므로 **표23-2**는 각 연구를 단일 순위표로 합치지 않고 개별 아키텍처를 자체 데이터셋, 비교군, 출판 상태, 확인된 한계와 함께 나란히 정리합니다.

**표 23-2. 데이터셋별 벤치마크에 따른 약물 연계 가상세포 및 유전-화합물 perturbation 모델 비교 종합.** 각 행은 서로 다른 코호트, 분할, 용량, 지표를 평가하므로 단일 통합 순위표로 직접 비교해서는 안 됩니다.

| 모델 및 인용 | 출판 상태 | 약물 표현 | 조건화 인터페이스 | 주요 데이터셋 및 분할 | 검증된 연구 내 벤치마크 | 확인된 경계 및 더 강한 기준 모델 |
|---|---|---|---|---|---|---|
| chemCPA([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)) | Peer-reviewed | 가중치 고정 RDKit-2D(L1000 6종 인코더 중 1위) | 가산적 이동 + `s(h_d, δ)` + 적대적 손실 | L1000 → sci-Plex3(미학습 약물 9종, 10 μM) | 상위 50개 DEG 50% 초과 `r² > 0.6`(기준 중앙값 `< 0.2`), weave 최하위(`r² = 0.65 ± 0.08`) | 20% 미만만 35% 초과 이탈, 입체이성질체 미구분, 분포 붕괴(`MMD = 0.195`) |
| scVIDR([Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)) | Peer-reviewed | 세포 유형별 OLS 잠재 이동(SMILES 미사용) | VAE 가산적 이동 + 로그 선형 용량 | 생쥐 간 TCDD snRNA-seq(8용량), sci-Plex 37종 | 문맥역 간세포 30 mg/kg `HVG R² = 0.92`, `DEG R² = 0.81`, IFN-β `0.97` 대 scGen `0.92` | 미스크리닝 SMILES 임베딩 불가, 후성유전 약물과 고용량 담관세포 취약 |
| biolord([Piran et al. 2024](https://doi.org/10.1038/s41587-023-02079-x)) | Peer-reviewed | RDKit-2D 순서 속성 MLP | 직접 잠재 최적화 | sci-Plex3(미학습 약물 9종, 10 μM, 10시드) | 평균 `r² = 0.76 ± 0.0005` 대 chemCPA `0.51 / 0.40`, 10% 데이터 `0.63` | Murcko scaffold 분할 붕괴(`DEG50 R² = −0.045`), microglia LXR 극성 반전 |
| PRnet([Qi et al. 2024](https://doi.org/10.1038/s41467-024-53457-1)) | Peer-reviewed | 1,024비트 FCFP4 × `log₁₀(δ + 1)` | Perturb 인코더 + 가우시안 표집 디코더 | L1000(17,202종) 및 sci-Plex3(188종) | L1000 미학습 약물 `PCC ≈ 0.8`, 최고 `MSS` 우위(`5.17`) 및 decoy 판별 정확도(`72.5%`) | CrispyDrug K562 sci-Plex3 낮은 `R²`(`0.1716`), 원 논문 비교군 협소 |
| PerturbNet([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)) | Peer-reviewed | ChemicalVAE(196차원 SMILES CNN), GenotypeVAE, ESM-1v | 20블록 cINN → scVI ZINB | 중복 제거 LINCS-Drug(19,990종) 및 sci-Plex | LINCS-Drug 최고 평균 및 중앙값 `R²`, Norman 5/5 ZINB 우세, *GATA1* DNA 접촉 8/10 적중 | 미학습 약물 × 미학습 세포 유형 동시 일반화 불가, 평균 지표만 평가 |
| CMonge([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)) | Peer-reviewed | 194차원 RDKit 또는 10차원 Wasserstein MDS MoA | Primal Monge Gap 최적수송 concatenation + DeepSets | SciPlex 21겹 9종 제외(187종, 10 μM) | MoA `R² = 0.900`, `MMD = 0.013`, RDKit `0.781 / 0.020`(23,000 매개변수), 용량 `R² = 0.864–0.527` | MoA는 사전 측정 필요, DeepSets는 시너지 미포착, 미학습 세포 유형 미해결 |
| XPert([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)) | Peer-reviewed | Uni-Mol 원자 + HeteroConv DTI/PPI/DDS + 10구간 용량 및 시간 | 이중 분기 셀프 + 교차 어텐션 | L1000 sdst/mdmt(978 랜드마크), CDS-DB | TranSiGen 대비 warm `+8.2%`, cold-drug `+15.9%`, cold-cell `+36.7%` PCC(MSE `−78.2%`) | 벌크 978개 랜드마크 한정, 10구간 용량 이산화, 어텐션 인과 ablation 미수행 |
| MAP([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)) | Peer-reviewed | MAP-KG(약물 187,000종) 정렬 고정 MoleculeSTM | `[δ z_mol, h, T_fuse]` 위 4층 셀프 어텐션 | Tahoe-100M(미측정 16종, KG 가지치기), SciPlex3, OP3 | Tahoe 상위 50개 DEG Pear Δ `+11.8%`(`0.620–0.942`), SciPlex3 `0.827`, OP3 `0.861` | 높은 GPU 실행 시간, 일반적 shortcut 비중 최고(`88.9%`, `scDrugPerturb-Bench`) |
| UniPert-G2CP([Li et al. 2026f](https://doi.org/10.1016/j.cell.2026.06.005)) | Peer-reviewed | 53,963개 CPI로 ESM2 + SW-GNN에 정렬한 ECFP | 교체형 인코더 + CRISPR→화합물 G2CP 전이 | 5개 LINCS 세포주(10,000건 초과), sciPlex3, 미학습 CPI 37,820종 | 화학 20% 조건 `+375.4%` 향상, CPI `EF0.5% = 19.19`, MoA SMD `1.61 → 1.85` | 벌크 978개 랜드마크(10 μM, 24시간), CPJUMP1 형태 전이 약함, 기준값 절댓값 미보고 |
| Tahoe-x1 3B([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759)) | Preprint | 2,048비트 Morgan 초기화 `<drug>` 토큰(377종) | Pre-Norm scGPT형 트랜스포머 + Arc ST | 2억 6,600만 세포(Tahoe-100M, scBaseCount, CELLxGENE) | 3–30배 연산 효율(`MFU ≈ 0.43`), MSigDB hallmark `AUPRC = 0.31` | `<drug>` 토큰이 3B 규모 및 scBaseCount와 교란됨, 단독 분리 ablation 부재 |
| CrispyDrug([Saab et al. 2026](https://doi.org/10.48550/arxiv.2612.06605)) | Preprint | ESM2와 정렬된 고정 MoLFormer + 로그 용량 | Sinkhorn W2 균형 concatenation → ZINB | K562(432,448개 세포: CRISPRi 1,089종 + 약물 189/289종) | 결합 `R² = 0.9666`, `MAE = 0.0883` 대 선형 `−52.45` | 단일 모달리티 화합물(`0.8296` 대 `0.9293`) 및 유전 분할에서 선형과 PerturbMean에 열세 |
| CellVS-Net([Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149)) | Preprint | Morgan/ChemBERTa 또는 AIDO.Protein/Structure 표적 | 50개 PCA 메타유전자 위 amortized GGM | LINCS L1000 + OpenTargets, DDR-Bench 및 DTR-Bench | 화합물 MSE `−47%`(표적) / `−45%`(Morgan), DTR-Bench 유일한 우연 초과 모델 | 공동 학습이 화합물 DDR 검색 저하, 억제제 가정, Hits@k 대부분 `< 0.4` |
| AnnFlux([Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703)) | Preprint | LINCS-L1000 consensus signature(Morgan 대체) + STRING v12 | 유형별 객체 슬롯 트랜스포머 → 3블록 AdaLN-Zero SDE | Cook A549 EMT, Norman, Replogle, sci-Plex3, ComboSciPlex | sci-Plex3 상위 50개 공통 DEG `0.82` 대 CMonge `0.77`, EMT 1일 `PCC-Δ = 0.978`, `MMD = 0.085` | 데이터셋별 개별 학습, sci-Plex3 최고 신호대잡음비 단일 용량, CMonge가 W2/MMD 우세 |
| StateXDiff([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104)) | Preprint | Uni-Mol + L1000 + HeteroSAGE 멀티모달 약물 토큰 | 71토큰 12층 AdaLN-Zero DiT(8,500만) + pseudo-protein 표현 | Tahoe-100M(50개 세포주, 379종), SciPlex3 | Tahoe 상위 100개 DEG `E-dist 1.13`(`−42%`, CellFlow `1.95` 대비), `KL 4.79`(`−72%`) | MSE `baseReg`(`0.0802` 대 `0.0627`) 및 `trVAE`(`PCCΔ`) 열세, L1000 중복 한계 |
| FiLM-MLP([Li et al. 2026h](https://openreview.net/forum?id=7nHcLgOaX5)) | Preprint | 고정 Target ID, RDKit-2D, Uni-Mol, ChemBERTa, MoLFormer | 2블록 잔차 MLP + BAITSAO 세포주 FiLM(1.9–2.2M) | sci-Plex3(188종, 10 μM), 7× 80/10/10 Murcko scaffold 분할 | Target ID `DEG50 R² = 0.805`(`Δ-Pear 0.291`), RDKit `0.787`로 Doloris/PerturbDiff/chemCPA 초과 | Pseudobulk 평균 전용, 무작위 Target ID가 의미론적 GenePT(`0.291` 대 `0.265`) 초과 |
| Hepa-RAFT([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)) | ICML 2026 GenBio Workshop | 고정 768차원 MoLFormer + M, A, T 참조 채널 | 공유 유전자별 `attn_film` + 추가 학습 매개변수가 없는 이중 검색 | 1,284개 InChIKey 사전학습, 165종 Murcko scaffold cross-validation, 외부 DILImap(`893`) 및 DILIst(`1,077`) | `Pear_ΔDE20 = 0.631`(`Dir 0.829`), 내부 DILI `AUROC 0.779`, DILImap `0.713`(`+0.176` 향상) | 165종 소규모 메모리, DILIst에서 DILIPredictor(`0.824`) 열세, 고정 `HepaRG, 5 μM` 내재 범위 |

---

## 사례 연구: 검색 증강 간독성 예측 모델 Hepa-RAFT

**Hepa-RAFT**는 새 약물에 반응해 간세포의 유전자 발현이 어떻게 달라질지 예측합니다. 이 예측값을 바탕으로 이미 자료가 있는 참조 약물 165종 중에서 반응이 비슷한 약물을 찾습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop). 따라서 새 약물을 처리한 간세포에서 유전자 발현을 실제로 측정하기 전에도 이웃 약물을 찾을 수 있습니다. 발현 양상이 비슷하다는 사실만으로는 두 약물의 작용 기전이 같다고 단정할 수 없습니다.

### 고정 화학 인코딩, 유전자별 FiLM 디코딩, 참조 메모리

Hepa-RAFT는 화학 표현, 전사 디코딩, 후속 이웃 추론을 네 개의 모듈 블록으로 분리합니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop).

1. **가중치가 고정된 MoLFormer 화학 인코더**: 임의의 질의 SMILES 문자열 `s_q`는 공개된 12층 **MoLFormer** 인코더([Ross et al. 2022](https://doi.org/10.1038/s42256-022-00580-7))를 거쳐 고정된 768차원 임베딩 `d_q = f_MoLFormer(s_q) ∈ ℝ⁷⁶⁸`으로 변환됩니다. 인코더 가중치를 고정해 두므로 미측정 화합물도 재학습 없이 제로샷 임베딩할 수 있습니다. 세포 유형 맥락 `c ∈ {PHH, HepaRG}`과 처리 농도 `δ`는 모든 검색과 외부 추론에서 사전에 표준 처리 농도 조건인 `(HepaRG, 5 μM)`으로 표준화되며 이는 환자 약동학 노출 추정치가 아닌 균일 가상 반응 탐색 조건으로 명시적으로 정의됩니다.
2. **공유 유전자별 `attn_film` 디코더**: `(d_q, c, δ)`에 조건화된 어텐션 가중 FiLM 신경망(`hidden dim = 64`)은 플랫폼 간 교집합에 속한 대조군에서 선정한 5,000개 고변동 유전자(HVG)마다 곱셈 계수와 가산 편향 `(γ_g, β_g) = f_cond(d_q, c, δ; g)`를 생성하고 `h'_g = γ_g ⊙ h_g + β_g`를 적용합니다([Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)). 디코더는 소표본 고차원 환경에서 잡음이 큰 유전자의 가중치를 자동으로 낮추기 위해 유전자별 평균 `μ̂_q`와 로그 분산 `log σ̂_q²`를 함께 예측하는 음의 로그 우도 목적 함수인 **이분산 가우시안 손실**(heteroscedastic Gaussian loss)로 학습됩니다. 사전학습 코퍼스는 Open TG-GATEs(PHH Affymetrix RMA; [Igarashi et al. 2015](https://doi.org/10.1093/nar/gku955))와 EPA ToxCast HTTr(HepaRG TempO-Seq log2-CPM; [Richard et al. 2016](https://doi.org/10.1021/acs.chemrestox.6b00135), [Harrill et al. 2021](https://doi.org/10.1093/toxsci/kfab009))에서 `0.01–100 μM` 처리 농도 범위로 수집한 고유 **InChIKey**(앞 14자리가 분자 연결 구조를 나타내는 27자리 해시 화학 식별자) 1,284종을 통합하며(`Adam`, `lr = 1e-3`, `batch_size = 32`, `max_epochs = 200`, 조기 종료 `patience = 45`) 분할마다 한 번 학습한 뒤 가중치를 고정해 보정 전 예측 프로파일(raw predicted profile) `ŷ_q^pred ∈ ℝ⁵⁰⁰⁰`과 용매 대조군(vehicle control) 예측 `ŷ_DMSO^pred`를 출력합니다.
3. **고정된 165개 약물 참조 메모리(`D`)**: 라벨링된 메모리의 각 참조 약물 `i`는 합의 이진 간독성 라벨 `DILI_i ∈ {0, 1}`(DILIrank, LiverTox, DILIst, DILImap 통합, DILI+ positive 클래스 비율(class prevalence) 71.5%), 관측 간세포 발현 `y_i^real ∈ ℝ⁵⁰⁰⁰`, 가중치가 고정된 보정 전 FiLM 예측 `ŷ_i^pred`, 그리고 세 가지 사전 계산 분자 descriptor인 `M`(2,048비트 RDKit Morgan fingerprint), `A`(선별된 16차원 ADMET-AI 벡터; [Swanson et al. 2024](https://doi.org/10.1093/bioinformatics/btae416)), `T`(참조 약물 165종 중 158종을 포괄하는 1,307표적 이진 DGIdb 상호작용 프로파일; [Freshour et al. 2021](https://doi.org/10.1093/nar/gkaa1084))를 저장합니다.
4. **추가 학습 매개변수가 없는 두 개의 검색 헤드**(parameter-free retrieval head):
   - **헤드 1(발현 보정, `k = 7`)**: 관측 질의 발현 없이 순수 예측 반응 변화량 `δ̂_q = ŷ_q^pred − ŷ_DMSO^pred`를 계산하고 예측 공간의 Pearson 유사도 `S^(1)(q, i) = Pearson(δ̂_q, δ̂_i)`로 상위 7개 참조 약물을 검색한 뒤 정규화된 유사도 가중 학습 잔차 `r_i = y_i^real − ŷ_i^pred`를 더해 `ŷ_q^corr = ŷ_q^pred + Σ w_i r_i`를 산출합니다(**그림23-21**).
   - **헤드 2(DILI 가중 소프트 투표, `k = 10`)**: 가중 소프트 투표(soft voting) 방식으로 가용한 채널 집합(`M`[Tanimoto], `P_raw`[보정 전 예측 프로파일 `ŷ^pred`의 Pearson 상관], `A`[코사인], `T`[Jaccard, 표적 미확인 시 `M, P, A`로 대체])에 걸쳐 결측 인지 평균 유사도를 계산하고 유사도를 `[0, ∞)` 구간으로 잘라낸 뒤 가중 확률 `P(DILI+ | q) = Σ w_i I[DILI_i = 1]`(가중치 합이 0이면 학습 데이터의 DILI+ 비율로 대체)과 함께 최근접 이웃, 유사도 가중치, 활성 채널을 담은 질의별 검색 이웃 근거 기록을 출력합니다.

![알려진 약물 일곱 개의 예측한 변화와 측정한 변화, 그리고 새 약물의 보정한 예측](../assets/figures/ch23_fig21_borrow_the_error_of_neighbors.png)

**그림 23-21. 비슷한 약물에서 틀린 만큼 예측을 보정하는 Hepa-RAFT.** 예측한 반응이 비슷한 알려진 약물 일곱 개에서 모델은 한 유전자의 변화(빈 원)를 모두 실제보다 작게 예측했습니다. 헤드 1은 이 오차(화살표)의 가중 평균을 새 약물의 예측에 더합니다. 값은 예시입니다.

### 발현 보정과 DILI 투표 사이의 과제 복잡도 비대칭성

Hepa-RAFT의 내부 평가는 5개 분할 시드 × 5겹으로 반복한 **Bemis-Murcko scaffold 분할**([Bemis & Murcko 1996](https://doi.org/10.1021/jm9602928))을 적용합니다(out-of-fold(OOF) 디코더 재학습 25회, 폴드당 약물 32–34종, DILI+ 비율 0.706–0.727, 폴드당 고유 Murcko scaffold 13–29개). 이때 검색 메모리는 scaffold 학습 약물로만 엄격히 제한하고 이웃 수 `k = 7`과 `k = 10`도 내부 cross-validation으로만 고정합니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop).

이 scaffold 프로토콜 아래에서 헤드 1과 헤드 2는 완전히 같은 참조 메모리 위에서 정반대의 최적 채널 유사도 구조를 보이는 **과제 복잡도 비대칭성**(task complexity asymmetry)을 드러냅니다. 헤드 1 발현 보정에서 단일 채널 예측 변화량 검색 `P_Δ`(`k = 7`)는 `Pear_ΔDE20 = 0.631 ± 0.033`, `Spear_ΔDE20 = 0.501 ± 0.024`, 방향 정확도 `Dir_DE20 = 0.829 ± 0.045`, 모델링 대상 5,000개 전체 유전자(whole-transcriptome) `Pear_Δall = 0.388 ± 0.024`, `Spear_Δall = 0.365 ± 0.031`을 기록했습니다. 학습 매개변수를 단 하나도 늘리지 않고 잔차 검색만으로 `Pear_ΔDE20`를 보정 전 FiLM 디코더(`0.482 ± 0.076`, `Dir_DE20 = 0.775`, `Pear_Δall = 0.248`, 5,000개 전체 유전자 기준 +56.5% 향상) 대비 절대 +0.149(상대 +30.9%), 폴드 학습 평균(`0.338 ± 0.044`, `Dir_DE20 = 0.539`) 대비 +87% 끌어올렸습니다. 성능은 더 큰 DEG 패널에서도 안정적으로 유지되었습니다(`DE50 = 0.635 ± 0.034`, `Dir = 0.817`; `DE100 = 0.628 ± 0.034`, `Dir = 0.798`). `{M, P, A, T}`의 비어 있지 않은 15개 부분집합을 모두 시험해도 `P_Δ` 단독을 넘은 조합은 없었습니다. `M + P`는 `0.631 ± 0.039`에 머물렀고 `A`를 더하면 `Pear_ΔDE20`가 `0.616 ± 0.049`로, `T`까지 더하면 `0.602 ± 0.050`으로 낮아졌으며 Morgan 단독 검색(`0.441 ± 0.075`)은 보정 전 FiLM 디코더(`0.482`)보다도 못했습니다.

헤드 2는 정확히 반대 궤적을 그립니다. 내부 Bemis-Murcko scaffold cross-validation에서 DILI AUROC는 채널을 쌓을수록 단조 상승해 Morgan fingerprint Random Forest 기준 모델(`0.523 ± 0.080`, `AUPRC = 0.711`, positive 클래스 비율 보정 AUPRC 향상폭(AUPRC에서 positive 클래스 비율을 뺀 값) `−0.004`)과 결정론적 `M` 단독 검색(`0.555 ± 0.000`)에서 `P_raw` 단독(`0.726 ± 0.023`), `M + P`(`0.730 ± 0.015`), `M + P + A`(`0.754 ± 0.032`)를 거쳐 4채널 `M + P + A + T`(`0.779 ± 0.022`, 내부 `AUPRC = 0.876 ± 0.014`, 71.5% DILI+ 비율 대비 보정 AUPRC 향상폭 `+0.161`)에 도달했습니다. 생물학적 구조가 이 분화를 설명합니다. 전사 잔차 보정은 집중된 단일 분자 출력 하나를 겨냥하므로 보조 ADMET과 표적 채널이 전사체 이웃 정밀도를 흐리는 반면 임상 간독성은 반응성 대사물질(reactive metabolite), 미토콘드리아 기능 이상, 산화 스트레스, 담즙산 배출 펌프(bile-salt export pump, BSEP) 억제, 전신 노출처럼 부분적으로 독립된 여러 기전이 합쳐진 표현형이므로([Aleo et al. 2014](https://doi.org/10.1002/hep.27206), [Uetrecht 2019](https://doi.org/10.1016/bs.apha.2018.12.001)) 다채널 근거 통합이 직접적인 예측 이득으로 이어집니다.

<iframe src="../assets/animations/hepa-raft-retrieval.html" title="애니메이션: 165개 약물 메모리 위에서 P_Delta 발현 보정과 4채널 DILI 투표 사이의 과제 복잡도 비대칭성을 보여 주는 Hepa-RAFT 이중 헤드 검색 과정" loading="lazy" style="display:block;width:100%;height:643px;margin:1.5em 0 1em;border:0">

![165개 참조 약물 위에서 단일 채널 P_Delta(0.631 Pear_DeltaDE20, k=7)에서 정점에 이르고 M+P+A+T에서 0.602로 떨어지는 헤드 1 발현 보정과 M(0.555)에서 M+P+A+T(AUROC 0.779, k=10)까지 단조 상승하는 헤드 2 DILI 가중 투표를 대조하는 Hepa-RAFT 이중 헤드 검색 그림](../assets/animations/hepa-raft-retrieval.png)

</iframe>

Hepa-RAFT 연구는 같은 참조 약물 165종을 두 가지 서로 다른 과제에 사용했습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)). 발현 예측에서 FiLM 디코더(decoder)만 쓴 모델은 발현 변화가 가장 큰 유전자 20개에서 피어슨 상관계수(Pearson correlation) 0.482를 얻었습니다(`Pear_ΔDE20`). 예측된 발현 변화가 가장 비슷한 약물 7종으로 예측을 보정하면(`P_Δ`, `k = 7`) 이 상관계수가 0.631로 올랐습니다. 간손상 분류(`k = 10`)에서는 화학 지문(chemical fingerprint)에 발현 정보, 약동학(pharmacokinetics) 정보와 표적 정보를 더하자 내부 평가에서 가장 높은 AUROC가 0.555에서 0.779로 올랐습니다.

### 외부 검증, 중복 점검, 간세포 내재적 적용 범위

연구진은 외부 자료를 이용해 Hepa-RAFT를 다른 모델들과 비교했습니다(**그림23-22**; [Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop). 연구진은 표준화한 InChIKey로 두 평가 자료와 참조 약물 165종을 대조했습니다. 간손상 표지를 학습에 쓰지 않은 화합물도 사전학습 자료에는 들어 있을 수 있습니다.

- 연구진은 **DILImap**([Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3))에서 중복을 제거한 뒤 약물 893종을 평가에 썼습니다. 이 중 235종(26.3%)은 간손상 위험이 있는 것으로 분류됐습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)). Hepa-RAFT의 AUROC는 0.713, AUPRC는 0.439였습니다. Morgan 지문을 쓴 random forest에서는 각각 0.602와 0.340이었습니다. 다른 모델은 평가에 쓴 약물 수가 달랐습니다. ADMET-AI는 768종([Swanson et al. 2024](https://doi.org/10.1093/bioinformatics/btae416)), GATNN은 276종([Wibowo et al. 2025](https://doi.org/10.1016/j.tox.2025.154108)), DILIPredictor는 684종([Seal et al. 2024](https://doi.org/10.1021/acs.chemrestox.4c00015))이었습니다.
- 연구진은 **DILIst**([Thakkar et al. 2020](https://doi.org/10.1016/j.drudis.2019.09.022))에서 화합물 표기를 통일한 뒤 약물 1,077종을 평가에 썼습니다. 이 중 636종(59.1%)은 간손상 위험이 있는 것으로 분류됐습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)). Hepa-RAFT의 AUROC는 0.637, AUPRC는 0.697이었습니다. DILIPredictor는 357종에서 각각 0.824와 0.845를, GATNN은 539종에서 각각 0.792와 0.755를 기록했습니다.

![라벨 수에 따라 놓은 모델 네 개와 점수 두 개씩](../assets/figures/ch23_fig22_labels_and_scores.png)

**그림 23-22. 적은 라벨로 학습했으며 두 평가 자료 어느 쪽에서도 가장 좋지는 않았던 Hepa-RAFT.** 외부 자료 두 가지, 곧 DILImap(원)과 DILIst(네모)에서 간손상을 예측한 AUROC입니다. 가로축은 모델이 학습에 쓴 약물 가운데 간에 미치는 영향이 알려진 약물의 수입니다. 일부 모델은 약물 일부에서만 점수를 냈으므로 순위로 읽을 수 없습니다. 자료: [Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp).

모델을 비교하려면 모든 모델을 같은 약물 집합에서 채점해야 합니다. Hepa-RAFT 평가에서 간손상 위험이 있다고 분류한 약물의 비율은 DILIst에서 59.1%, DILImap에서 26.3%였습니다. 무작위로 순위를 매기면 상위 약물 중 위험군 비율의 기댓값은 전체 집합의 위험군 비율과 같으므로 DILIst에서 기대 정밀도가 더 높습니다. 정밀도–재현율 곡선 아래 면적(AUPRC)은 DILIst에서 0.697, DILImap에서 0.439였습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)). 이 점수만으로는 모델이 어느 자료에서 간손상 위험 유무를 더 잘 구별했는지 알 수 없습니다. 참조 약물 165종은 두 평가 자료에 없었습니다. 반면 디코더 사전학습 자료에는 DILImap의 893종 중 4종과 표준 식별자가 있는 DILIst의 1,070종 중 90종이 들어 있었습니다. DILIst의 나머지 7종에는 이 식별자가 없었습니다.

한 세포주에서 농도를 고정해 얻은 점수만으로는 환자의 간에 약물이 얼마나 도달하는지 또는 면역계가 어떻게 반응하는지 알 수 없습니다. Hepa-RAFT는 예측 조건을 `HepaRG, 5 μM`로 고정했습니다. 다른 모델인 ToxPredictor는 사람 일차 간세포에서 실측한 DILImap 발현값을 썼습니다. DILImap ToxPredictor의 눈가림 시험(blinded test)에는 화합물 51종이 포함되었고 그중 4종은 약물 유발 간손상(drug-induced liver injury, DILI) 여부가 알려지지 않았습니다. 간손상 여부가 알려진 47종 중 위험군 33종에서 29종(민감도 88%)을, 비위험군 14종에서 14종(특이도 100%)을 맞혔습니다([Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3), **그림23-23a**).

![알려진 영향과 판정에 따라 나눈 알약 47개와 두 가지 정확도로 배치한 방법 다섯 개](../assets/figures/ch23_fig23_harmless_drugs_called_harmful.png)

**그림 23-23. 해롭지 않은 약물을 해롭다고 판정하는 일이 많은 구조 전용 모델.** (a) 눈가림 시험에서 ToxPredictor는 해로운 약물 33종 가운데 29종을 찾았으며 해롭지 않은 14종을 모두 해롭지 않다고 판정했습니다. (b) 구조만 읽는 모델 세 개(산호색), 약물의 혈중 농도(흰색), 측정한 RNA를 읽는 ToxPredictor(청록색)입니다. 방법마다 시험한 약물이 다릅니다. 점선은 무작위로 답한 수준입니다. 자료: [Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3), [Proctor et al. 2017](https://doi.org/10.1007/s00204-017-2002-1).

---

## 화학 공간 평가 규율, 데이터 누출 점검, 직렬화 취약성

표준 머신러닝 평가 분할은 저분자 perturbation 아틀라스에 그대로 적용하면 조용히 무너집니다. 화합물 하나가 수십 개의 용량, 플레이트, 입체이성질체, 세포주에 걸쳐 반복 등장하고 유사 의약화학 유도체와 골격을 공유하며 수십 가지 서로 다른 SMILES 문자열로 표기될 수 있기 때문입니다. 화학 공간 분할 규율, 사전학습 중복 공개, 직렬화 규약, 방향성 경로 스트레스 검사가 빠지면 벤치마크 점수는 생물학적 일반화 대신 화학 구조 암기와 비특이적 세포 스트레스를 보상합니다.

### Bemis-Murcko scaffold 분할, 동시 hold-out 평가, 사전학습 중복 점검

화합물-세포 기록을 무작위로 나누면 화학 구조 암기 때문에 겉보기 일반화 성능이 크게 부풀려집니다(**그림23-24a,b**). OpenProblems 화합물 perturbation 벤치마크의 100개 무작위 시드에서 평가 기록의 98.9%는 학습 분할에 동일한 약물을 갖고 있었고 97.4%는 같은 화학 scaffold를 공유해 최근접 약물 평균 Tanimoto 유사도가 `0.997`에 달했습니다([Lin et al. 2026a](https://doi.org/10.21203/rs.3.rs-10446347/v1), preprint). 핵심 고리 구조와 연결부로 분자를 묶는 **Bemis-Murcko scaffold 분할**([Bemis & Murcko 1996](https://doi.org/10.1021/jm9602928))로 바꾸자 최근접 약물 Tanimoto 유사도는 `0.997`에서 `0.278`로 급락했습니다. 이에 따라 세포+fingerprint Ridge 예측기의 행별 평균 Pearson 상관은 무작위 분할 `r = 0.362 ± 0.016`에서 scaffold 분할 `0.234 ± 0.027`, 세포와 scaffold 동시 hold-out(joint hold-out) 분할 `0.118 ± 0.034`로 하락한 반면(**그림23-24c**) 표본 크기를 맞춘 무작위 대조군은 `0.336`을 유지했습니다(쌍별 누출 격차 `0.218`, 95% 신뢰구간 `0.208–0.228`). 30개 시드의 sci-Plex3에서도 세포+용량+fingerprint Ridge는 `0.292 ± 0.008`에서 `0.189 ± 0.019`와 `0.060 ± 0.025`로, 대조군 조건부 비선형 모델은 `0.233 ± 0.013`과 `0.212 ± 0.020`에서 `0.017 ± 0.017`로 무너졌습니다. 엄격한 Bemis-Murcko scaffold 분할에서도 주석이 달린 평가 기록의 42.7%는 여전히 같은 작용 기전의 학습 이웃을 유지하므로 엄격한 신규성 주장을 검증하려면 Butina Tanimoto 군집화(`< 0.6`)와 작용 기전 또는 경로 분할이 필요합니다.

![고리 구조가 네 가지인 분자를 무작위로 나눈 경우와 고리 구조별로 나눈 경우, 그리고 상관계수 막대 세 개](../assets/figures/ch23_fig24_new_ring_systems.png)

**그림 23-24. 같은 분자를 다시 만나게 하는 무작위 분할.** (a) 고리가 같은 분자(모양과 색)가 양쪽에 모두 들어갑니다. (b) scaffold 분할은 한 고리 구조를 가진 분자를 모두 평가용으로 남깁니다. 분자는 예시입니다. (c) 단순한 모델 하나를 무작위 분할, scaffold 분할, 세포까지 함께 제외한 분할로 평가한 상관계수입니다. 자료: [Lin et al. 2026a](https://doi.org/10.21203/rs.3.rs-10446347/v1), preprint.

Scaffold 분할 이후에도 두 가지 누출 경로가 더 남습니다. 첫째, **입체이성질체 누출**(stereoisomer leakage)은 평가 화합물의 거울상이나 부분입체이성질체(diastereomer)가 학습 폴드에 남을 때 발생합니다. PerturbNet의 LINCS-Drug 점검에서 입체이성질체를 남겨 두자 5개 분할 모두에서 PerturbNet과 chemCPA의 `R²`가 유의하게 부풀려졌으며 이는 앞 14자리 연결층 InChIKey로 중복을 제거하고 한 화합물의 모든 용량과 반복 측정을 같은 폴드에 고정해야 함을 보여 주었습니다([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)). 둘째, **사전학습 및 지식 그래프 누출**은 평가변수 기반 지도학습과 상류 특성 노출의 경계를 흐립니다. MAP은 미측정 약물 평가 전에 MAP-KG에서 평가 약물 노드, 별칭, 연결 간선을 명시적으로 제거했고([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)) Hepa-RAFT는 외부 DILI 라벨 중복 0%와 발현 사전학습 특성 중복(DILImap `4/893`[0.45%], DILIst `90/1,070`[8.41%])을 분리해 공개했습니다([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop). 반면 StateXDiff는 학습에서 제외한 평가 약물이 L1000 약물 토큰 사전학습에 포함되었을 가능성을 미해결 한계로 남겼습니다([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint). 따라서 모든 약물 연계 가상세포 연구는 라벨 노출과 비지도 특성 또는 그래프 노출을 분리한 2단계 중복 표를 보고해야 합니다.

### SMILES 직렬화 취약성, 특이도 붕괴, 기전 충실도 괴리

누출이 없는 분할 위에서도 화학 가상세포는 종합 상관계수 뒤에 가려진 네 가지 운용 축에서 실패합니다. 첫째, 사후 점검 프로토콜인 **AuditCell**은 토큰 기반 가상세포 파운데이션 모델 `google/cellgemma-e4b`에서 심각한 **SMILES 직렬화 취약성**(SMILES serialization fragility)을 밝혀냈습니다(**그림23-25**; [Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint). 화학적으로 동일한 분자를 PubChem Kekulé형 대 RDKit 방향족형 SMILES로 표기하자 잔차 상관이 `r = 0.291`(최저 `0.212`, 최대 유전자 발현 변화 방향 반전 `18.63%`)로 떨어졌고 원자 번호를 재배열한 무작위 유효 SMILES에서는 `r = 0.331`(최저 `0.0555`, 최대 발현 방향 반전 `73.27%`, celecoxib Rand2 `r = 0.056` 및 반전 `73.3%`, simvastatin Rand1에서 *B2M*이 `−0.1188`에서 `+0.0577`로 반전)로 무너졌습니다. 비활성 대조군(DMSO, 물, 포도당, 빈 프롬프트)은 Tahoe에서 306–420개, K562에서 484–508개의 DEG를 환각했고(전체 평균 반응 기반 prior와 `cos = 0.61–0.78`) 토큰 절단은 0순위 발현 크기를 최대 `−62.6%` 축소했으며 지식 그래프 문맥 제거는 CRISPR *MYC* 로그 배수 변화를 `−0.171`에서 `+0.061`로 뒤집었습니다(`r = 0.391`). 대조적으로 4비트 NF4 양자화(`r = 0.851`, 발현 방향 반전 `0.00%`), 명칭을 가린 canonical SMILES(동일한 분자에 대해 특정 알고리즘으로 일관된 문자열을 생성한 표기; `0.847`, `0.00%`), `Temp = 0.7` 샘플링(`0.837`, `0.17%`)은 높은 충실도를 유지해 저비트 수치 정밀도보다 canonical SMILES 규약과 용매 차감 보정이 훨씬 중요함을 보였습니다.

![아스피린의 SMILES 문자열 세 개와 일치도 막대 세 개](../assets/figures/ch23_fig25_one_molecule_many_strings.png)

**그림 23-25. 같은 분자라도 문자열이 바뀌면 달라지는 CellGemma의 답.** (a) 모두 올바른 아스피린의 SMILES 문자열 세 개입니다. 둘째는 고리를 단일 결합과 이중 결합으로 적었으며 셋째는 다른 원자에서 시작합니다. (b) 문자열은 같고 약물 이름만 가렸을 때와 문자열을 나머지 두 방식으로 적었을 때 처음 답과의 상관계수입니다. 자료: [Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint.

둘째, 구조 단독 간독성 모델은 학습에 포함되지 않은 임상 약물에서 심각한 특이도 붕괴를 겪습니다(**그림23-23b**). [Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3)이 평가한 학습에 포함되지 않은 314종 화합물에서 DILIGeNN(민감도 84%, 특이도 28%), DILIPredictor(민감도 80%, 특이도 29%), TxGemma-27B(민감도 57%, 특이도 37%)는 높은 위양성률로 민감도를 사들여 비오틴, 비타민 D, 페메트렉세드 같은 안전한 영양소와 표준 약물까지 독성으로 오분류했습니다. 셋째, 전역 전사체 유사도는 경로 기전 충실도와 괴리됩니다. 12개 perturbation 모델, 181개 데이터셋, 423개 선별 방향성 사례를 점검한 `scDrugPerturb-Bench`([Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint)에서 발현 유사도 점수(Expression Similarity Score, ESS)와 **기전 충실도 점수**(Mechanism Fidelity Score, **MFS**) 사이의 Spearman 상관 중앙값은 `ρ = 0.052`(175회 비교, **그림23-26b**)에 불과했습니다. 상위 20% ESS 예측의 20.0%–99.1%가 발현 변화의 증가와 감소 방향 일치도 하위 20%로 떨어졌으며(예: T0901317 처리 microglia에서 biolord가 높은 ESS에도 *ABCA1*, *ABCG1*, *APOE* 방향을 반전, **그림23-26a**) 일반적 반응 shortcut이 사례의 54.3%–88.9%에 영향을 미쳤습니다(MAP가 `88.9%`로 가장 높았고 PRnet이 최고 핵심 유전자 특이도 `MSS` 우위 `5.17`과 반응 강도를 통제한 decoy 판별 정확도 `72.5%`를 기록). 12개 데이터셋 37,463종 화합물을 통합한 `Chem-PerturBridge`([Szałata et al. 2026](https://doi.org/10.48550/arxiv.2605.31522), preprint)에서도 교차 데이터셋 DEG 로그 배수 변화 Spearman 상관은 9쌍 중 9쌍 모두에서 동일 맥락 다른 화합물 기준선에 못 미쳤지만(Tahoe 대 sci-Plex `0.124` 대 `0.599`, `Δ = −0.465`) DEG 발현 변화 방향(증가와 감소)의 일치도(`0.675–0.949`)는 9쌍 중 7쌍에서 기준선을 넘었습니다.

![유전자 세 개가 뒤집힌 측정 변화와 예측 변화의 막대, 그리고 경향이 없는 산점도](../assets/figures/ch23_fig26_right_on_average.png)

**그림 23-26. 대부분의 유전자에 맞으면서도 약물의 경로를 거꾸로 예측하는 경우.** (a) 약물이 작용하는 경로의 유전자 세 개(산호색)를 빼면 예측한 변화가 측정한 변화를 따라갑니다. 변화량은 biolord와 약물 T0901317의 사례를 바탕으로 한 예시입니다. (b) 점 하나가 비교 하나입니다. 전체 유전자에 맞는 정도는 경로에 맞는 정도를 거의 알려 주지 않습니다. 점은 보고된 중앙값 ρ = 0.052에 맞춘 예시입니다. 자료: [Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint.

넷째, 용량 비선형성, 생존자 편향(survivorship bias), 모달리티 간 시간 지연(modality lag), positive 클래스 비율 변화(class-prevalence shift)는 층화되지 않은 지표를 왜곡합니다. 단일세포 데이터셋인 sci-Plex3에서 대조군 대비 35% 초과 이탈을 보이는 약물-세포 쌍은 20% 미만이며([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)) 항등 기준선의 `R²`는 10 nM의 `0.748`에서 10 μM의 `0.227`로 급락합니다([Driessen et al. 2026](https://doi.org/10.1038/s42256-026-01242-8)). 멀티모달 `DOGMA-plex`에서는 10 μM에서 화합물의 62.5%가 세포 회수율을 바꾸었고(**그림23-27b**) chromatin accessibility 변화와 RNA 발현 반응의 연동이 용량에 따라 지연되었으며(`R² = 0.01 → 0.10`, BET 억제제는 `OR = 22`로 mRNA보다 chromatin accessibility를 먼저 변화; [Chen et al. 2026c](https://doi.org/10.64898/2026.05.23.727396), preprint) `MIX-seq`에서는 navitoclax와 AZD5591이 선택적 세포 사멸을 일으키면서도 24시간 후 생존한 세포에서는 RNA 발현 변화가 거의 관찰되지 않았고(**그림23-27a**; [McFarland et al. 2020](https://doi.org/10.1038/s41467-020-17440-w)) `GPerturb`에서는 BMS-345541이 *PDE4D*, *CDKN1A*, *MDM2*에 비단조 용량 곡선을 만들었습니다([Xing & Yau 2025](https://doi.org/10.1038/s41467-025-61165-7)). 마지막으로 DILI+ positive 클래스 비율 변화(내부 `71.5%` 대 DILImap `26.3%` 및 DILIst `59.1%`) 때문에 보정 전 AUPRC는 positive 클래스 비율 보정 AUPRC 향상폭(`+0.161`, `+0.176`, `+0.106`) 없이는 비교할 수 없으며 전체 유전자 Pearson 상관은 무변화 세포 평균 기준선을 `0.958`(Arc State `0.976`)까지 부풀립니다([Denvis 2026](https://doi.org/10.21203/rs.3.rs-10434123/v1), preprint). **표23-3**은 열 가지 화합물 perturbation 실패 양상과 필수 검증 통제를 정리합니다.

![용량이 높을수록 산 세포가 줄지만 RNA 막대는 같은 접시들과 62.5%가 산호색인 알약 100개](../assets/figures/ch23_fig27_the_survivors_look_the_same.png)

**그림 23-27. 세포를 죽이는 약물을 놓칠 수 있는 산 세포의 RNA.** (a) 용량이 높아지면 더 많은 세포가 죽지만(점선) 살아남은 세포의 RNA는 거의 변하지 않습니다. MIX-seq은 navitoclax와 AZD5591에서 이런 결과를 얻었습니다. 세포와 막대는 예시입니다. (b) 다른 연구에서는 10 μM에서 화합물의 62.5%가 회수한 세포 수를 바꾸었습니다. 알약 하나는 화합물의 1%를 뜻합니다. 자료: [McFarland et al. 2020](https://doi.org/10.1038/s41467-020-17440-w), [Chen et al. 2026c](https://doi.org/10.64898/2026.05.23.727396), preprint.

**표 23-3. 화합물 perturbation 평가 점검 행렬: 열 가지 실패 양상, 실증 징후 및 필수 검증 통제.**

| # | 평가 실패 양상 | 검증된 실증 징후 | 필수 검증 통제 |
|---:|---|---|---|
| 1 | 무작위 분할에 따른 화합물 및 세포 정보 누출 | OpenProblems Ridge `0.362 → 0.234 → 0.118` 하락(무작위 → scaffold → 동시 hold-out; Tanimoto `0.997 → 0.278`; 동일 MoA 42.7% 잔존; [Lin et al. 2026a](https://doi.org/10.21203/rs.3.rs-10446347/v1), preprint) | 크기 일치 대조군과 함께 무작위, Bemis-Murcko scaffold, Butina Tanimoto(`< 0.6`), MoA/경로, 세포+scaffold 동시 hold-out 분할 보고 |
| 2 | 입체이성질체 및 반복 측정 누출 | LINCS-Drug에 평가 입체이성질체 잔류 시 PerturbNet과 chemCPA `R²` 과대추정([Yu et al. 2025b](https://doi.org/10.1038/s44320-025-00131-3)) | 14자리 연결층 InChIKey 중복 제거 및 동일 약물의 모든 용량과 반복 측정을 한 폴드에 고정 |
| 3 | 사전학습 및 지식 그래프 중복 | Hepa-RAFT 라벨 중복 0% 대 FiLM 중복 DILImap `4/893` 및 DILIst `90/1,070`([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp)); StateXDiff L1000 중복 미해결 | 평가변수 라벨 중복과 특성/KG 사전학습 중복을 분리한 2단계 점검 공개 및 평가 약물 KG 노드와 간선 제거 |
| 4 | SMILES 직렬화 취약성 및 무효 대조 조건 예측 편향(null drift) | `CellGemma`가 `r = 0.291`(Kekulé) 및 `0.331`(무작위 SMILES, 반전 `73.27%`)로 급락; 비활성 대조군 306–508개 DEG 환각([Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint) | 버전 고정 canonical SMILES 규약 강제, 원자 번호 재배열 불변성 시험 및 용매 차감 델타 보정 적용 |
| 5 | 구조 단독 특이도 붕괴 및 약한 기준 모델 | 학습에 포함되지 않은 약물 DILI 특이도 28%–37%(`DILIGeNN`, `DILIPredictor`, `TxGemma-27B`; [Bergen et al. 2025](https://doi.org/10.1038/s41467-025-65690-3)); 2.2M FiLM-MLP가 11.3–104.5M 심층 단일세포 모델 초과 | Morgan RF / kNN, 세포주 perturbation 평균, FiLM-MLP / Ridge 기준 모델 및 임상 `C_max` 노출 기준값과 필수 대조 |
| 6 | 발현 유사도와 기전 충실도의 괴리 | `ESS`-`MFS` Spearman 중앙값 `ρ = 0.052`; 상위 ESS의 20.0%–99.1%가 방향성 하위권; 일반적 shortcut 54.3%–88.9%([Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint) | `PCC-Δ` 및 `MMD`에 방향 부호 정확도(`Dir_DE`), 선별 경로 발현 방향, 구별하기 어려운 negative 비교 사례를 쓰는 hard-negative decoy 검정 병행 |
| 7 | 교차 데이터셋 perturbation 불일치 | 교차 데이터셋 logFC Spearman이 9/9 쌍에서 동일 맥락 무작위 약물 기준선 미달(Tahoe-sci-Plex `0.124` 대 `0.599`), 방향성은 7/9 우세([Szałata et al. 2026](https://doi.org/10.48550/arxiv.2605.31522), preprint) | 분석 간 부호 방향 일치도를 우선 평가하고 동일 맥락 무작위 화합물 기준선으로 보정 |
| 8 | 용량 비선형성, 생존자 편향 및 모달리티 간 시간 지연 | 항등 `R²` `0.748 (10 nM) → 0.227 (10 μM)` 급락; 62.5% 회수율 변화(`DOGMA-plex`, ATAC→RNA `R² = 0.01–0.10`); 선택적 사멸 시 24시간 평탄 RNA(`MIX-seq`) | 용량별 층화 평가, DEG와 함께 조건별 세포 회수율 및 생존율 보고, 24시간 맹점 명시 |
| 9 | Positive 클래스 비율 변화 및 전체 유전자 지표 과대추정 | DILI+ 비율 `71.5%` 대 `26.3%` 대 `59.1%`로 보정 전 AUPRC 비교 불가; 전체 유전자 Pearson 세포 평균 `0.958` 대 State `0.976`([Denvis 2026](https://doi.org/10.21203/rs.3.rs-10434123/v1), preprint) | AUROC와 함께 positive 클래스 비율 보정 AUPRC 향상폭 및 저위양성 동작점 보고, DEG 중심 및 centroid 기준 지표 병행 |
| 10 | 반응 유래 표현의 순환성 문제(effect-derived representation circularity) | 기준 세포주 프로파일 `r = 0.86` 대 Morgan `0.11`([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint); CMonge MoA `R² = 0.900` 대 RDKit `0.781`로 사전 측정 필수 | 교차 맥락 전이(타 세포주 기측정 약물)와 질의 실측치 0인 합성 전 SMILES 단독 스크리닝 분리 |

---

## 적용 경계와 세포 월드 모델로의 전환

네 가지 구체적인 경계는 현재 약물 연계 가상세포가 실질적 가치를 더하는 영역과 실험 측정이 대체 불가능한 영역을 가릅니다. 첫째, 구조에서 표현형으로의 일반화는 화학 activity cliff와 새로운 Murcko scaffold 앞에서 뚜렷한 상한에 부딪힙니다. 비정렬 SMILES 언어 모델은 직렬화 변화에 취약하고 세포 참조 메모리나 표적 그래프에 정박하지 않으면 fingerprint와 표적 정렬 임베딩에 뒤처집니다. 둘째, 고정 조건 간세포 모델(`HepaRG, 5 μM`)은 임상 전신 노출(`C_max`), 간 소엽의 대사 구역화(hepatic zonation) 및 지방간 아집단 이동, 비실질세포 면역 증폭, HLA 제한성 적응 면역을 제외한 간세포 내재적 스트레스만 추정합니다. 셋째, 24시간 단일 시점 전사체는 mRNA 변화에 선행하는 염색질 재구성(chromatin remodeling), 생존 세포에 가려지는 선택적 세포독성, 수일에 걸친 담즙산 축적 뒤에 나타나는 지연성 담즙정체를 포착하지 못합니다. 넷째, 단일 단계 perturbation 회귀 모델은 살아 있는 조직이 연속 투여와 수일간의 진행 과정에서 내부 이력을 유지한다는 사실을 배제한 채 단일 약물 용량에 조건화된 정적 조회처럼 세포 상태를 다룹니다.

정적인 약물 조건부 예측기를 살아 있는 생물학적 동역학으로 연결하려면 계산 공식 자체를 바꾸어야 합니다. 세포가 연속 치료를 받거나 발생 계통을 따라 이동할 때 단일 단계 perturbation 예측기를 두 번 연쇄 적용하면 분포 오차가 누적되고 transition closure가 깨집니다(24장과 25장). 24장에서는 단일 단계 약물 조건부 모델에서 **세포 월드 모델**(cellular world model)로 시선을 옮깁니다. 결합 임베딩 예측 아키텍처(JEPA) 기반 예측기와 시공간 발생 모델을 포함한 잠재 공간 동역학 시뮬레이터가 어떻게 숨은 내부 상태를 유지하며 다중 개입과 시간 단계를 따라 궤적을 전개하는지, 그리고 발달 지연, 세포 계통 전환, 지속적 궤적 이탈 상태를 가르는 새로운 식별 가능성 경계가 어디에 놓이는지 살펴봅니다.
