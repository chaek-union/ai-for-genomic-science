# 19장. 단일세포 전사체 파운데이션 모델

공개 단일세포 저장소는 이제 기관, 발달 단계, 환자 코호트 전반에 걸쳐 수억 개의 전사체(transcriptome)를 아우릅니다. [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/)만 해도 1억 6,930만 개 프로파일(고유 세포 9,360만 개)을 호스팅하며 scBaseCount는 27종 생물에 걸쳐 5억 200만 개 세포를 넘어섰습니다([Ma et al. 2026](https://doi.org/10.1093/bib/bbag562)). 세포당 20,000개에서 30,000개 유전자를 측정하므로 통합 아틀라스의 희소 항목 수는 수조 개에 이르러 18장에서 다룬 단일 연구 중심 군집화와 배치 통합 파이프라인만으로는 수백 개 연구실과 sequencing chemistry를 일관되게 아우르기 어렵습니다([Lähnemann et al. 2020](https://doi.org/10.1186/s13059-020-1926-6)). 단일세포 전사체 파운데이션 모델(single-cell transcriptomic foundation model)은 레이블이 없는 대규모 인간 발현 코퍼스에 자기지도 사전학습(self-supervised pretraining)을 적용해 제로샷 탐색(zero-shot probing), 매개변수 효율적 파인튜닝(parameter-efficient fine-tuning), *in silico* 토큰 편집에 재사용할 수 있는 유전자 및 세포 표현을 학습합니다. 고정 어휘 Performer 인코더, 코퍼스 중앙값 순위 트랜스포머, 구간화 생성형 모델, read depth 조건부 비대칭 오토인코더(asymmetric autoencoder), 선형 복잡도 및 생물학적 모듈 백본을 비교해 보면 토큰화(tokenization), 계산 복잡도, 코퍼스 포화, 측정 잡음(measurement noise)이 사전학습 표현이 고전 기준 모델(baseline)을 실제로 넘어서는 조건을 어떻게 규정하는지 드러납니다.

---

## 순서 없는 희소 전사체의 생물학적 과제

18장의 잡음 요인 층(nuisance layers) L0에서 L4에 걸쳐 ambient RNA, doublet, 라이브러리 크기 스케일링, 배치 편차를 제거한 뒤에도 [Human Cell Atlas](https://data.humancellatlas.org/)와 CELLxGENE 같은 scRNA-seq 코퍼스를 통합할 때는 네 가지 구조적 병목이 남습니다([Lähnemann et al. 2020](https://doi.org/10.1186/s13059-020-1926-6)). 첫째, 세포 유형 명명 체계가 연구실마다 달라 생물학적으로 같은 췌장 베타세포가 베타세포, 췌도 내분비 세포, *INS* positive 세포 등으로 제각각 표기됩니다. 둘째, 액적 기반 장비, 플레이트 프로토콜, 해리 동역학(dissociation kinetics), 공여자 간의 기술적 요인에 따른 배치 간 차이가 절대 UMI(unique molecular identifier) 척도를 왜곡해 세포가 세포 계통(lineage)보다 sequencing chemistry에 따라 먼저 갈라지는 경우가 흔합니다. 셋째, 단일 연구에서 학습한 지도 분류기는 질환 생검 조직, 달라진 전사산물 포획 깊이(capture depth), 학습에 포함되지 않은 코호트에서 성능이 떨어집니다. 넷째, 낮은 포획 깊이에서는 세포 운명 전이를 조절하는 저발현 전사인자(transcription factor)가 기술적 dropout으로 0 카운트에 자주 떨어집니다.

고유한 좌우 좌표 순서를 지닌 문장이나 유전체 locus와 달리 조직에서 해리한 단일세포 희소 전사체(sparse transcriptome)는 85–95%의 항목이 0이고 절대 크기가 라이브러리 측정 깊이(library depth)에 따라 변하는 순서 없는 과산포된(overdispersed) 카운트 벡터로 들어옵니다. 따라서 모든 전사체 파운데이션 모델은 연구별 측정 깊이 편차나 배치 artifact를 외우지 않으면서 생물학적 공조절(co-regulation)을 포착하도록 순서 없는 희소 벡터를 어떤 토큰으로 바꿀지 선택하는 데서 출발합니다.

---

## 자기지도 사전학습과 토크나이저 설계

**파운데이션 모델**(foundation model)은 광범위한 레이블 없는 데이터로 한 번 사전학습한 뒤 소량의 지도 학습만으로 여러 downstream task(사전학습 모델을 활용하는 후속 분석 과제)에 표현을 전이하는 신경망 아키텍처입니다. 전사체는 공조절 모듈, 세포 맥락에 따라 역할이 달라지는 마커(보조 T세포와 골수성 대식세포에서의 *CD4*), 보존된 대사 및 세포주기 프로그램 같은 반복적인 통계 구조를 공유하지만 고유한 시퀀스 순서가 없으므로 토크나이저 설계가 성능을 좌우합니다.

### 마스크드 유전자 예측과 발현 문법

대부분의 전사체 파운데이션 모델은 마스크드 언어 모델링을 **마스크드 유전자 예측**(masked gene prediction)으로 변형해 각 세포의 유전자 토큰 가운데 무작위 일부(통상 15%)를 숨기고 나머지 보이는 전사산물(transcript)로부터 숨긴 항목을 복원하도록 인코더를 학습합니다. 수백만 개 세포에 걸쳐 마스크드 오차를 최소화하면 사람 레이블 없이도 마커 조합, 대사 기저 수준, 공조절 모듈이 부호화됩니다. 두 가지 마스킹 방식이 중심을 이룹니다. 값 마스킹(value-masking) 모델(scBERT, scGPT)은 유전자 식별 정보(gene identity)는 그대로 두고 이산화된 발현량만 숨겨 주변 전사산물로부터 발현 크기를 예측합니다. 순위 마스킹(rank-masking) 모델(Geneformer)은 세포의 정렬된 발현 목록에서 가려진 순위 자리에 어느 유전자가 속하는지를 숨겨 상대 순위 맥락으로부터 유전자 식별 정보를 예측합니다. 두 목표 모두 관측 스냅샷을 평가하므로 정확한 복원은 통계적 co-expression을 확인할 뿐 인과적 조절 방향을 입증하지는 못하며 인과 검증에는 여전히 개입 실험(interventional assay)이 필요합니다.

<iframe src="../assets/animations/masked-gene-prediction.html" title="애니메이션: 모델이 같은 세포 안의 다른 유전자로부터 가려진 유전자를 추측하며 함께 발현되는 유전자를 점차 학습하는 과정" loading="lazy" style="display:block;width:100%;height:548px;margin:1.5em 0 1em;border:0">

![가려진 유전자 하나와 모델의 추측값을 보여 주는 세포 하나와 T세포, B세포, 단핵구 유전자의 세 블록으로 이루어진 유전자 간 가중치 행렬](../assets/animations/masked-gene-prediction.png)

</iframe>

아홉 개 유전자를 이용한 마스크드 유전자 예측입니다. 여기에 나타난 모델은 논문으로 발표된 실제 모델이 아니라 모의 세포로 학습한 소형 선형 모델이지만 핵심 원리는 같습니다. 값 하나를 가리고 다른 유전자들로 추측한 뒤 가중치를 교정합니다. 똑같이 가려진 유전자 *CD3D*라도 주변 유전자가 다르므로 한 세포에서는 높은 추측값을, 다른 세포에서는 낮은 추측값을 얻습니다. 고정 어휘 모델인 scBERT는 이 방식으로 가려진 발현값을 복원하도록 학습되는 반면 Geneformer는 가려진 순위에 어느 유전자가 속하는지 예측합니다.

### 모듈형 토크나이저 분해와 scBERT

토큰화를 백본 크기와 학습 데이터에서 분리해 보면 무엇이 정확도를 이끄는지 분명해집니다. **HEIMDALL 토크나이저 분류 체계**(HEIMDALL tokenizer taxonomy; [Haber et al. 2026](https://doi.org/10.1101/2025.11.09.687403), preprint)는 모든 토크나이저를 유전자 식별 정보(`F_G`), 발현값 인코딩(`F_E`), 세포 시퀀스 구성(`F_C`)의 세 모듈로 분해합니다. 동일한 백본 하나에 발표된 다섯 가지 토크나이저를 재구현해 비교한 결과 교차 조직 scTab 전이에서는 다섯 방식 모두 Matthews correlation coefficient (MCC) 0.36–0.40으로 0.40 선형 기준 모델과 같거나 낮았고 사전학습 추가 이득도 0.03 이하에 그쳤습니다. 반면 분포 이동(distribution shift)이 발생한 35개 유전자 난소 공간 패널에서는 scBERT 방식 토큰화가 MCC 0.55로 UCE 방식의 0.46과 선형 기준 모델의 0.40을 앞섰으며 역방향 perturbation(reverse perturbation) 과제에서도 0.39 대 0.17로 크게 갈렸습니다(**그림19-1b**).

고변동 유전자(highly variable gene, HVG) 필터링 없이 16,000개가 넘는 유전자를 유지한 **scBERT**는 이차 셀프 어텐션 대신 선형 `O(N)`으로 확장되는 6층 10헤드 **Performer 선형 어텐션**(Performer linear attention, 약 700만 매개변수)을 사용했습니다([Yang et al. 2022](https://doi.org/10.1038/s42256-022-00534-z)). 각 고정 유전자 자리는 200차원 `gene2vec` 벡터(`F_G`)와 7구간 발현 임베딩(`F_E`)을 더해 구성하며 209개 데이터셋과 74개 조직을 포괄하는 인간 PanglaoDB 세포 1,126,580개(113만 개)에서 0이 아닌 값의 마스크드 복원으로 사전학습했습니다. Zheng68K PBMC에서 scBERT는 macro-F1 0.691, 정확도 0.759, CD8+ F1 0.788(*P* = 9.025 × 10⁻⁵)을 보고했고 췌장 정확도 0.992와 간 미지 세포 유형 정확도 0.329를 기록했습니다. 이어진 통제된 구성 요소 제거 실험(ablation study)은 이 고정 길이 전체 전사체 설계의 명확한 제약을 드러냈습니다([Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint). L1 로지스틱 회귀(L1 logistic regression)는 정확도 0.811(F1 0.707)로 재현된 scBERT의 0.766(F1 0.675)을 앞섰고 사전학습을 생략해도 정확도가 0.758(*P* = 0.34)로 유의차가 없었던 반면 `gene2vec`을 빼면 정확도가 0.701(*P* = 3.67 × 10⁻³)로 하락했으며 PanglaoDB 항목의 95%가 `[0, 1)` 구간에 몰려 최빈 구간을 예측하는 휴리스틱만으로도 78–84% 마스크드 정확도가 나왔습니다.

---

## Geneformer의 코퍼스 중앙값 순위 인코딩과 양자화 확장

이산 값 구간화만으로는 세포가 라이브러리 크기와 chemistry 척도 이동에 여전히 민감합니다. Geneformer는 구간화 발현 크기 대신 코퍼스 전체 발현 중앙값으로 정규화한 유전자 순위 목록을 도입했으며 소형 v1 인코더에서 대규모 양자화 v2 체크포인트로 확장되었습니다.

### 순위값 인코딩과 dropout 민감성

Geneformer가 도입한 **순위값 인코딩**(rank-value encoding)은 각 세포에서 검출된 유전자의 정규화 카운트를 사전학습 코퍼스에서 해당 유전자의 발현 카운트가 0이 아닌 세포만을 대상으로 계산한 중앙값으로 나눈 뒤 비율이 높은 순으로 발현 유전자를 정렬합니다([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). 리보솜 구성 단백질 유전자와 *ACTB* 같은 고발현 housekeeping gene은 코퍼스 중앙값이 크므로 목록 아래로 내려가는 반면 조절 T세포(regulatory T cell)에서 세포 계통의 정체성을 규정하는 *FOXP3* 같은 전사인자는 코퍼스 중앙값이 매우 작아 1순위 부근으로 올라옵니다. 시퀀싱 깊이(sequencing depth)의 균일한 곱셈적 재스케일링 아래에서는 순위 순서가 유지되어 액적 라이브러리 간의 곱셈적 배치 스케일 차이를 완화합니다. 그러나 낮은 시퀀싱 깊이는 단순한 단조 변환으로 볼 수 없습니다. 확률적 전사산물 dropout은 저발현 전사인자를 검출 집합에서 아예 제거해 남은 유전자 순위를 위로 밀어 올리며 두 세포의 순위 순서가 같아지면 정량적 fold change 정보도 함께 버려집니다.

<iframe src="../assets/animations/geneformer-rank-encoding.html" title="애니메이션: 조절 T세포 하나의 유전자들을 기준 코퍼스의 전형적인 발현 수준으로 나눈 뒤 다시 정렬하여 순위 목록으로 Geneformer에 전달하는 과정" loading="lazy" style="display:block;width:100%;height:522px;margin:1.5em 0 1em;border:0">

![코퍼스 중앙값 대비 발현량으로 정렬되어 FOXP3가 맨 앞에 놓인 조절 T세포 하나의 유전자 여덟 개와 모델에 입력되는 순위 목록](../assets/animations/geneformer-rank-encoding.png)

</iframe>

Geneformer가 세포 하나를 입력으로 변환하는 과정입니다. 각 유전자는 먼저 검출된 세포들만 집계한 사전학습 코퍼스 중앙값으로 나눈 뒤 그 결과에 따라 순위가 매겨집니다. 이 덕분에 *FOXP3* 같은 전사인자가 훨씬 많은 RNA를 지닌 housekeeping gene보다 앞선 순위에 오를 수 있습니다. 표시된 발현값은 단순화한 예제 카운트입니다. 이 입력 방식은 Geneformer 고유의 것으로 고정 어휘 모델인 scBERT는 유전자를 순위화하지 않고 각 유전자에 구간화된 발현값 임베딩을 부여합니다.

<iframe src="../assets/interactive/ch19-rank-token-pipeline.html" title="코퍼스 중앙값 순위 인코딩과 셀프 어텐션 파이프라인 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:827px;margin:1.5em 0 1em;border:0">

![코퍼스 중앙값 순위 정규화, 정렬된 유전자 토큰, 셀프 어텐션 히트맵 및 풀링된 세포 임베딩을 보여 주는 인터랙티브 단일세포 파운데이션 모델 파이프라인](../assets/interactive/ch19-rank-token-pipeline.png)

</iframe>

코퍼스 중앙값 정규화와 원시 카운트 순위화를 대비해 보면 원시 순위에서는 풍부한 housekeeping gene(*ACTB*, *B2M*)이 선두에 서는 반면 코퍼스 중앙값으로 나누면 *FOXP3*가 1순위로 올라오며 셀프 어텐션 가중치와 풀링된 세포 임베딩이 모두 달라집니다.

### Geneformer v1과 *in silico* 토큰 삭제

**Geneformer v1**은 6층 양방향 구조(4헤드, 256차원, 1,000만 매개변수, 25,424개 유전자 어휘, 2,048토큰 입력 context)로 구현되었으며 561개 데이터셋의 원시 인간 프로파일 2,990만 개에서 비악성, 비불멸화 세포 2,740만 개를 추린 Genecorpus-30M으로 15% 마스크드 순위 예측을 사전학습했습니다([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). 별도의 `<CLS>` 토큰이 없으므로 v1은 토큰 상태의 평균 풀링(mean pooling)으로 각 **세포 임베딩**(cell embedding)을 계산했습니다. 파인튜닝 결과 전사인자 gene dosage 민감성(유전자 발현량 변화에 대한 민감성) AUC 0.91 ± 0.02(SVM 0.75, 비사전학습 0.41), bivalent chromatin AUC 0.93과 0.88, *NOTCH1* 중심성 AUC 0.81 ± 0.06을 달성했습니다. 유전자 토큰 하나를 제거하고 정상 상태 쪽으로 이동하는 코사인 유사도 변화를 재는 *in silico* 토큰 삭제를 확장성 심근병증(dilated cardiomyopathy, DCM)에 적용하자 Geneformer v1은 *PLN*, *GSN*, *GATA4*, *NKX2-5*, *MEF2C*를 후보로 도출했고 CRISPR knockout은 *TTN* mutation 인공 심장 조직(engineered heart tissue)의 수축력을 개선했으며 *TEAD4* knockout은 수축 응력을 낮추었습니다(*P* < 0.05). 다만 단일 세포의 순위 토큰 삭제는 관측 아틀라스에서 학습된 상관 임베딩 이동을 탐색할 뿐 대응 관계가 없는(unpaired) 세포 집단 개입 모델(21장)이나 체계적으로 검증된 perturbation 벤치마크(22장)와는 구별됩니다.

<iframe src="../assets/animations/in-silico-gene-deletion.html" title="애니메이션: 병든 심근세포의 순위 목록에서 유전자를 하나씩 삭제하고 각 삭제에 따른 세포 임베딩의 이동을 기록하는 과정" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![확장성 심근병증 심근세포 하나의 순위 유전자 목록과 각 삭제 후 임베딩 이동을 보여 주며 PLN 또는 GSN 토큰을 삭제했을 때 임베딩이 심부전이 없는 심장에서 얻은 세포들의 임베딩 방향으로 이동하는 모습](../assets/animations/in-silico-gene-deletion.png)

</iframe>

심근세포 하나에 대한 *in silico* 토큰 삭제 스크리닝입니다. 유전자 토큰 하나를 입력 순위 목록에서 제거하면 순위 목록이 바뀌고 모델은 변화된 세포를 임베딩 공간의 다른 위치에 배치합니다. 삭제했을 때 세포 임베딩을 심부전이 없는 심장 세포 쪽으로 이동시키는 유전자가 후보가 됩니다. 위치와 이동량은 모의 값입니다. *PLN*과 *GSN*은 확장성 심근병증에서 예측된 두 후보 유전자입니다([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). 이어진 *TTN* mutation 인공 심장 조직에서의 표적 knockout은 수축력을 향상시켰습니다.

<iframe src="../assets/interactive/ch19-perturbation-explorer.html" title="유전자 토큰 삭제와 억제에 대한 in silico 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:684px;margin:1.5em 0 1em;border:0">

![Geneformer 토큰 삭제와 순위 하향 조정(rank demotion)이 순위 유전자 목록, 예측된 regulon 변화 및 임베딩 벡터에 미치는 영향을 보여 주는 인터랙티브 탐색기](../assets/interactive/ch19-perturbation-explorer.png)

</iframe>

*FOXP3*, *TP53*, *MYC*, *GATA1*, *PAX5* 전반에서 토큰 삭제는 완전한 knockout을, 하위 사분위수로의 순위 하향 조정(rank demotion)은 부분 억제를 모사합니다. 두 편집 모두 한 세포의 순위 시퀀스를 바꾸어 후보 regulon(전사인자와 그 표적 유전자 집합) 가설의 우선순위를 정할 뿐 분포 수송 모델(21장)과 다르며 기준 모델 검증(22장)과 실험 확인이 필요합니다.

### Geneformer v2의 규모 확장과 저정밀도 적응

확장된 **Geneformer v2**는 코퍼스 규모, 입력 context 길이, 풀링 토큰, 메모리 효율을 함께 키웠습니다([Chen et al. 2026](https://doi.org/10.1038/s43588-026-00972-4); [Zhang et al. 2026](https://doi.org/10.1038/s41596-026-01364-8)). 사전학습은 세 배 이상 늘어난 Genecorpus-104M(2,903개 데이터셋의 인간 프로파일 1억 390만 개, 약 1,500억 토큰, 20,271개 코딩 유전자, 질환 코호트 추가)으로 확대되었고 입력 context 길이는 2,048에서 4,096토큰으로 두 배 넓어져 세포의 93%를 수용했으며 명시적 `<CLS>`와 `<EOS>` 토큰이 평균 풀링과 병행되었고 용량은 3,800만(8층)에서 3억 1,600만 매개변수(GF-316M, 18층, 1,152차원, 18헤드)까지 확장되어 제로샷 GF-316M이 유전자 수준 과제에서 파인튜닝 고전 기준 모델을 앞섰습니다(*P* = 0.049).

학계 GPU 환경에 맞추기 위해 Geneformer v2는 **4-bit QLoRA**(NF4) 파인튜닝과 추론 시 **8-bit 양자화**(8-bit quantization)를 결합했습니다. QLoRA는 실행 시간 15%와 메모리 34%만으로 full precision 정확도와 동등한 성능을 냈으며 8-bit 추론은 임베딩 상관 *r* > 0.99를 유지하면서 메모리를 47%, 실행 시간을 67% 줄였습니다([Chen et al. 2026](https://doi.org/10.1038/s43588-026-00972-4)). 파인튜닝에 필요한 표본 수는 여전히 수백 개에서 수백만 개 세포에 이르며([Baek et al. 2025](https://doi.org/10.1038/s12276-025-01547-5)) 보편적 기본 하이퍼파라미터가 없어 일반 Hugging Face 기본 설정은 경고를 출력하므로 공여자 비중복 분할(donor-disjoint split)에서 과제별 학습률 조율(사전학습 10⁻³–10⁻⁴ 대비 통상 10⁻⁵–10⁻⁶)이 필수입니다([Zhang et al. 2026](https://doi.org/10.1038/s41596-026-01364-8)).

---

## 생성형 구간화와 연속 read depth 조건화

순위 정렬은 플랫폼 척도 이동을 완화하는 대신 순위 순서가 그대로일 때 정량적 fold change를 없앱니다. 생성형 모델인 scGPT와 연속형 모델인 scFoundation은 각각 세포별 분위수 구간화와 생성형 프롬프팅, 그리고 연속 자동 이산화와 명시적 read depth 토큰을 통해 발현 크기를 직접 보존합니다.

### 동일 빈도 구간화와 scGPT의 생성형 프롬프팅

51개 기관과 441개 연구의 비질환 인간 CELLxGENE 세포 3,300만 개로 사전학습된 **scGPT**는 12층 512차원 8헤드 트랜스포머(약 5,100만 매개변수)에 전체 `N × N` 행렬을 주 메모리에 만들지 않고 GPU SRAM 타일에서 정확 어텐션을 계산하는 **FlashAttention**을 결합했습니다([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)). 각 세포는 0이 아닌 유전자를 최대 1,200개 이하로 표본추출해 세포별 **동일 빈도 구간화**(equal-mass binning)를 적용해 각 세포의 카운트를 분위수 기준 구간에 배정한 뒤 유전자, 구간, 조건 임베딩을 더하고 `<cls>` 토큰을 앞에 붙입니다. 사전학습은 토큰의 25%, 50%, 75%를 가려 관측된 유전자 정보로 가려진 발현값을 예측하는 유전자 프롬프트 예측(gene-prompt prediction, `GEP`)과 세포 임베딩으로 발현값을 복원하는 세포 프롬프트 예측(cell-prompt prediction, `GEPC`)의 두 생성형 프롬프팅(generative prompting) 목표를 사용합니다.

파인튜닝 평가는 PBMC 10k 통합 AvgBIO 0.821, 다발성 경화증 정확도 약 0.85, Norman 역방향 perturbation top-1 91.4%(정확 top-8 65.7%)를 보고했습니다([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)). Elastic Cell Similarity(`ECS`)는 선택적 파인튜닝 대조 학습 목적함수인 반면 **perturb-GEP**는 Perturb-seq 조건 토큰과 함께 학습하는 지도 목표로 단순 0 대입이나 Geneformer 토큰 삭제와 구별됩니다. 제로샷 scGPT는 배치 보정(batch correction)을 수행하지 못하고 50개 세포 미만의 희귀 유형에서 성능이 떨어져 21장과 22장의 개입 모델링 및 독립 검증으로 직접 이어집니다.

### 비대칭 오토인코딩과 scFoundation의 read depth 인식

순위 목록 절단(rank truncation)과 구간화 손실을 피하기 위해 비대칭 구조인 `xTrimoGene`([Gong et al. 2023](https://doi.org/10.52202/075280-3039))은 연속 스칼라를 100개 학습 가능한 연속 기저 구간(soft basis bin)에 사상하는 학습 가능 **자동 이산화**(auto-discretization)를 19,264개 전유전자 비대칭 인코더-디코더와 결합했습니다. 인코더는 full attention을 사용해 마스킹되지 않았으며 발현값이 0이 아닌 약 10%의 유전자만 인코딩하고 Performer 디코더가 0값 및 마스크 토큰을 합쳐 복원합니다. 약 500만 개 인간 GEO 세포에서 `xTrimoGene`은 일반 트랜스포머 FLOPs의 10%만 쓰고 Performer보다 3배 빠르게 동작하면서도 96% 희소성에서 마스크드 Pearson 상관을 0.8 이상으로 유지했습니다. 이를 정상, 질환, 암 인간 scRNA-seq 세포 5,000만 개 이상에서 1억 매개변수로 확장한 단일모달 모델이 **scFoundation**입니다([Hao et al. 2024](https://doi.org/10.1038/s41592-024-02305-7)). 핵심인 **read depth 인식 사전학습**(Read-Depth-Aware, `RDA` pretraining)은 계층적 다운샘플링 입력에 입력 측정 깊이(`S`)와 목표 측정 깊이(`T`) 총 카운트 토큰을 덧붙여 추론 시 `T > S`로 설정하면 1–20% 다운샘플링 세포의 MAE와 MRE를 절반으로 줄이고 DeepCDR 약물 반응 상관을 0.07에서 0.73(PHA-793887) 및 0.49에서 0.64(zobotentan)로, SCAD AUC를 0.2 이상 끌어올렸지만 배치 보정(batch correction) 없이 원 측정 깊이(`T = S`)에서 평가하면 SAVER에 뒤처집니다.

> **[선택 심화: 수학]**
>
> *유전자 토큰에 대한 스케일링된 내적 셀프 어텐션*
>
> 행렬 `X`(`N × d`)에 대해 학습된 투영 `Q = X × W_Q`, `K = X × W_K`, `V = X × W_V`는 `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`를 산출합니다. 유전자 *i*는 유전자 *j*에 가중치 `α_ij = exp((Q_i · K_j) / √d_k) / Σ_m exp((Q_i · K_m) / √d_k)`를 부여해 `Output_i = Σ_j α_ij × V_j`를 계산하며 `√d_k`는 소프트맥스 포화를 막습니다.
>
> *복잡도 절충과 어텐션 해석의 한계*
>
> 정확한 어텐션은 `O(N²)` 비용이 들며 FlashAttention은 `N = 1,200–4,096`(scGPT, Geneformer)을 SRAM 타일에서 계산하는 반면 Performer는 양의 무작위 특성 `φ(·)`로 `(φ(Q) × (φ(K)ᵀ × V))`를 16,000–19,264개 유전자(scBERT, scFoundation)에 걸쳐 `O(N)`으로 근사합니다. 높은 어텐션 `α_ij`만으로 원시 발현량을 넘어서는 통계적 co-expression이나 인과 조절이 입증되지는 않습니다. 559,720개 유전자 쌍에서 유전자 수준 발현 분산에 트랜스포머 어텐션 간선을 더했을 때 `ΔAUROC = −0.0004`에 그쳤습니다([Kendiukhov 2026](https://doi.org/10.1186/s12864-026-12965-8)).

---

## Sub-quadratic 백본과 대안 토큰 단위

코퍼스가 1억 프로파일을 넘어서면서 이차 `O(N²)` 어텐션은 근사 없이 유전자 context 범위를 제약하며 모든 유전자를 고립된 단어로 다루는 방식은 경로 모듈과 조직 집단 구조를 놓칩니다. 대안 설계들은 선형 복잡도 시퀀스 백본을 채택하거나 단일 유전자 토큰 자체를 생물학적 모듈, 전체 세포, metric learning(거리 척도 학습) 인코더로 바꿉니다.

### CellFM과 scLong의 선형 retention 메커니즘과 전체 전사체 확장

**CellFM**은 소프트맥스 어텐션을 `O(L · d² / h)`로 확장되는 40개 gated retention(선형 순환 형태로 어텐션을 대체하는 연산) ERetNet 층(`d = 1,536`, 48헤드, 8억 및 8,000만 매개변수 버전)으로 바꾸어 1억 230만 개 인간 세포(24,079개 유전자, `L = 2,048`)에서 20% 마스크드 MSE와 `<CLS>` 내적 손실로 사전학습했습니다([Zeng et al. 2025](https://doi.org/10.1038/s41467-025-59926-5)). 모델 용량의 강점은 평가 영역에 따라 뚜렷하게 갈렸습니다. CellFM-80M이 대표 제로샷 성능(데이터셋 내 정확도 92.91%, scFoundation 대비 +2.02%, top-10 역방향 perturbation 81.8%)을 이끈 반면 CellFM-800M은 제로샷에서 부진했으나 LoRA 파인튜닝 후 데이터셋 간 정확도에서 scGPT(+12.8%)와 Geneformer(+15.92%)를 앞섰습니다.

10억 매개변수 규모에서 저발현 전사산물을 보존한 **scLong**은 상위 4,096개 유전자용 42층 Performer, 나머지 23,778개 저발현 유전자(low-expression gene, LEG)용 2층 소형 Performer, 전체 27,874개 유전자용 2층 Performer에 `gene2vec` 기반 GO 그래프 GCN을 결합해 4,800만 개 인간 세포로 학습했습니다([Ding et al. 2026](https://doi.org/10.1038/s41467-026-69102-y)). Norman 벤치마크에서 Pearson 0.625(두 perturbation 표적 중 하나가 학습에 포함되지 않은 조건, one-unseen)와 MSE 0.170(두 표적 모두 학습에 포함되지 않은 조건, two-unseen), GRN AUPR ratio 1.35(LEG 제거 시 1.11, GO 제거 시 1.12), 제로샷 췌장 배치 ASW 0.96을 달성했지만 메모리와 지연 비용이 매우 큽니다.

### 상태공간, 모듈 토큰, 세포 토큰 및 metric learning 모델

다섯 가지 설계는 시퀀스 연산자나 토큰 단위 자체를 새롭게 정의합니다. **RegFormer**([Hu et al. 2026](https://doi.org/10.1038/s41467-026-72198-x))는 2,500만 개 인간 세포(`L = 1,200`과 `10,000`)에서 약 5,000만 매개변수 Mamba 선택적 상태공간 모델(selective state-space model, SSM)을 학습하면서 CisTarget GRN 방향성 비순환 그래프(전사인자 13.4%, 표적 86.6%, 피드백 순환을 가지치기해 간선 92% 이상 유지) 순서로 유전자를 배열하고 `MVP`, `GEPC`, `TOPO` 손실을 적용해 100만 개 혈액 세포에서 무작위 순서와 트랜스포머 대조군을 앞섰습니다. **BioMod**([Meng et al. 2026](https://doi.org/10.64898/2026.10.12.758490), preprint)는 12,895개 유전자를 660개 중첩 경로 및 co-expression 모듈 토큰(Hallmark, Reactome, Hotspot, hdWGCNA)으로 묶어 7,300만 개 scBaseCount 세포로 약 5,000만 매개변수 TSSA 인코더를 학습해 초당 1,761세포(scLong 대비 약 200배) 처리량과 Zheng68K 정확도 0.839(macro-F1 0.752, 모듈 섞기 시 평균 F1 0.812에서 0.726으로 하락)를 기록했습니다.

토큰 단위를 세포로 역전시킨 **CellPLM**([Wen et al. 2023](https://doi.org/10.1101/2023.10.03.560734), preprint)은 900만 개 이상의 scRNA-seq와 200만 개 CosMx 공간 세포를 2D 공간 좌표 및 가우시안 혼합 사전분포(Gaussian mixture prior)가 결합된 8,000만 매개변수 초과 Flowformer에 입력해 48,082개 세포를 0.85초(scGPT 129.19초, Geneformer 428.24초 대비 100배 이상 빠름) 만에 임베딩하고 제로샷 ARI 0.867(NMI 0.823)과 다발성 경화증 F1 0.766을 달성했으나 제로샷 공간 발현값 추정(spatial imputation, 0.119)은 SpaGE(0.227)에 뒤처졌습니다. 트랜스포머를 쓰지 않은 **SCimilarity**([Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y))는 주석 인간 세포 789만 개(목록화 2,338만 개)와 5,000만 개 Cell Ontology 삼중항(triplet)으로 28,231개 유전자를 128차원 초구(hypersphere)로 투영하는 metric learning MLP 오토인코더를 학습해 조회 일치도 `ρ = 0.77`(scGPT 0.59, scFoundation 0.54)과 신장 정확도 86.5%를 얻었으며 체외 프로파일의 43.8%를 학습 데이터 분포 외(out-of-distribution, OOD) 표본으로 표시한 반면 암과 iPSC는 제외했습니다. 30억 매개변수 규모에서 **Tahoe-x1**([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint)은 2억 6,600만 개 인간 프로파일(67,000개 Ensembl 코딩 및 non-coding 유전자, 3B 모델에 `<drug>` Morgan fingerprint 토큰 추가)에 Triton 기반 연산 융합 트랜스포머(7,000만, 13억, 30억, MFU 약 0.43)를 학습해 DepMap 유전자 필수성(gene essentiality)에서 선형 기준 모델과 대등하거나 앞섰으나 3B 규모 확장의 효과는 `<drug>` 토큰 도입 및 코퍼스 추가 효과와 교락되어 분리해 평가하기 어렵습니다.

**표19-1**은 11개 전사체 파운데이션 모델 계열에 걸친 12개 버전 체크포인트(Geneformer v1과 v2를 별도 버전으로 명시 구분)를 대조합니다.

**표 19-1. 단일세포 전사체 파운데이션 모델의 토큰화 설계, 백본, 사전학습 코퍼스 및 실험적으로 확인된 적용 범위와 한계.**

| 모델 | 토큰화 및 context (`F_G`, `F_E`, `F_C`) | 백본 및 매개변수 | 사전학습 코퍼스 및 목적함수 | 검증된 강점 및 실증 한계 |
|---|---|---|---|---|
| scBERT | 고정 >16,000 유전자; 200-d `gene2vec` + 7구간 | 6L Performer `O(N)`; ~7M | 1.13M PanglaoDB; 0이 아닌 마스크드 MSE | Zheng68K F1 0.691 / Acc 0.759; 비사전학습 비유의(*P* = 0.34); 95%가 `[0, 1)` ([Yang et al. 2022](https://doi.org/10.1038/s42256-022-00534-z)) |
| Geneformer v1 | 25,424 어휘; 코퍼스 중앙값 순위, `L = 2,048`, 평균 풀링 | 6L BERT (256-d); 10M | 원시 29.9M / QC 27.4M 인간; 15% 마스크드 순위 | Gene dosage AUC 0.91 ± 0.02; DCM *PLN*/*GSN* 삭제; 카운트 손실, 배치 혼합 취약 ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)) |
| Geneformer v2 | 20,271 코딩; 코퍼스 중앙값 순위, `L = 4,096`, `<CLS>`/`<EOS>` | 8L–18L; 38M–316M (4-bit QLoRA / 8-bit) | Genecorpus-104M (103.9M, ~150B 토큰); 마스크드 순위 | 제로샷 316M > 파인튜닝 기준 모델(*P* = 0.049); QLoRA 시간 15% / RAM 34%; 기본값 없음 ([Chen et al. 2026](https://doi.org/10.1038/s43588-026-00972-4)) |
| scGPT | ≤1,200개 0이 아닌 유전자; 동일 빈도 구간 + `<cls>` | 12L FlashAttention (512-d); ~51M | 33.0M 비질환 인간; 생성형 `GEP`/`GEPC` | PBMC AvgBIO 0.821; MS Acc 0.859; 제로샷 배치 및 <50세포 유형 취약 ([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)) |
| scFoundation (`xTrimoGene`) | 19,264 유전자; 자동 이산화 + `S`/`T` 깊이 토큰 | 비대칭 인코더 + Performer; 100M | >50.0M 인간; 단일모달 `RDA` 다운샘플링 | 1–20% 깊이 MAE/MRE 절반 감소; DeepCDR 0.07 → 0.73; `T = S`에서 SAVER 미달 ([Hao et al. 2024](https://doi.org/10.1038/s41592-024-02305-7)) |
| CellFM | 24,079 유전자, `L = 2,048`; 연속 + `<CLS>` | 40L ERetNet; 80M / 800M | 102.3M 인간; 20% 마스크드 MSE + CLS | 80M 제로샷 Acc 92.91%; 800M 파인튜닝 scGPT 대비 +12.8%; 800M 제로샷 취약 ([Zeng et al. 2025](https://doi.org/10.1038/s41467-025-59926-5)) |
| scLong | 27,874 유전자 (상위 4,096 + 23,778 LEG) + GO-GCN | 계층 Performer; 1B | 48.0M 인간; 15% 0이 아닌 마스크드 MSE | Norman 0/1 *r* = 0.625, GRN AUPR ratio 1.35; 지연 크고 배치 256에서 OOM ([Ding et al. 2026](https://doi.org/10.1038/s41467-026-69102-y)) |
| RegFormer | CisTarget GRN DAG 순서; `L = 1,200` / `10,000` | Mamba 선택적 SSM; ~50M | 25M 인간; `MVP`, `GEPC`, `TOPO` | 1M 혈액 세포에서 무작위 순서 및 트랜스포머 상회; 피드백 순환 가지치기 ([Hu et al. 2026](https://doi.org/10.1038/s41467-026-72198-x)) |
| BioMod (preprint) | 660 경로 및 co-expression 모듈 (12,895 유전자) | 선형 TSSA 인코더; ~50M | 73.0M scBaseCount; 마스크드 모듈 | 1,761 cells/s (~200× scLong); Zheng68K Acc 0.839 / F1 0.752; 섞기 시 F1 하락 ([Meng et al. 2026](https://doi.org/10.64898/2026.10.12.758490)) |
| CellPLM (preprint) | 세포 단위 토큰 + 2D 공간 좌표 + GMM 사전분포 | 선형 Flowformer; >80M | >9M scRNA + 2M CosMx; 마스크드 세포 | 48,082 세포 0.85초; ARI 0.867; 제로샷 공간 추정 0.119 < SpaGE ([Wen et al. 2023](https://doi.org/10.1101/2023.10.03.560734)) |
| SCimilarity | 28,231 유전자를 128-d 초구로 직접 투영 | Metric learning MLP AE | 주석 7.89M (목록 23.38M); 50M 삼중항 | 조회 `ρ = 0.77` 대 scGPT 0.59; 43.8% OOD 표시; 암 및 iPSC 제외 ([Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y)) |
| Tahoe-x1 (preprint) | 67,000 코딩 + non-coding; 분위수 구간 + `<drug>` (3B) | Triton 연산 융합 트랜스포머; 70M / 1.3B / 3B | 266M 인간 프로파일; 마스크드 발현 | DepMap 선형 대등/상회; MFU ~0.43; 3B 규모가 `<drug>` 토큰과 혼재 ([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759)) |

**그림19-1**은 이 네 가지 토큰화 및 백본 경로(**그림19-1a**)와 토크나이저 설계를 사전학습에서 분리한 짝지은 ablation 실험 결과(**그림19-1b**)를 대비합니다.

![네 가지 단일세포 전사체 토큰화 파이프라인과 Rank-PMI 조절 AUROC 및 HEIMDALL 동일 백본 토크나이저 ablation 비교](../assets/figures/ch19_fig01_scfm_tokenization_scaling.png)

**그림 19-1. 전사체 파운데이션 모델의 토큰화 패러다임, 아키텍처 백본 및 표현 학습의 절충 관계.** (a) 하나의 희소 세포×유전자 발현 벡터를 신경망 표현으로 변환하는 네 가지 알고리즘 경로로 고정 어휘 구간화 마스킹(scBERT, scGPT), 코퍼스 중앙값 순위 정렬과 4-bit QLoRA 확장(Geneformer v1 및 v2), 0값과 0이 아닌 유전자를 분리하는 read depth 조건부 연속 비대칭 오토인코딩(scFoundation / xTrimoGene), 생물학적 모듈 및 선형 복잡도 상태공간 백본(BioMod, RegFormer, CellFM)을 보여 줍니다. (b) 토큰화 설계와 사전학습 효과를 분리한 짝지은 ablation 실험 결과입니다. 왼쪽([Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint)은 모의 GRN과 ChIP-seq AUROC에서 순위 전용 GRN 기준의 내부를 채우지 않은 캡슐형 범위 표시(10k 세포 0.51–0.54, 100k 세포 0.51–0.55)와 ChIP-seq Rank-PMI의 빈 원(0.59)을 발현값을 반영하는 트랜스포머의 내부를 채운 캡슐형 범위 표시(0.58–0.60) 및 PCA(0.67), Pearson 상관(0.69), VAE(0.66과 0.71), ChIP-seq scGPT/Geneformer/PCA(0.60, *P* ≥ 0.49)의 채운 원과 대조합니다. 오른쪽([Haber et al. 2026](https://doi.org/10.1101/2025.11.09.687403), preprint)은 동일 백본 Matthews correlation coefficient (MCC)에서 UCE-tok(빈 원)과 scBERT-tok(채운 원)을 비교하며 교차 조직 전이와 35개 유전자 공간 패널에서의 분포 이동에서는 선형 기준 모델 눈금(0.40)을 함께 표시하고 선형 기준 모델이 보고되지 않은 역방향 perturbation(0.17 대 0.39)에서는 눈금을 생략합니다.

---

## 스케일링 포화, 측정 잡음 및 시퀀스 은유의 한계

자연어 모델이 데이터와 매개변수 확장에 따라 꾸준한 성능 향상을 보이자 단일세포 사전학습도 1억 프로파일 이상으로 커졌습니다. 그러나 2024년부터 2026년까지의 통제된 검증 실험들은 조기 코퍼스 포화, 텍스트 LLM과 다른 하이퍼파라미터 특성을 보이는 목적함수별 연산 스케일링, 그리고 측정 잡음 상한과 순위 시퀀스 경계라는 세 가지 실증적 한계를 드러냈습니다.

### 코퍼스 포화 대 연산 스케일링 법칙

통제된 코퍼스 스케일링 실험은 무작위 표본추출, 세포 유형 재가중, 기하학적 스케칭(geometric sketching)으로 1%(약 200,000개 세포, 1 GB 미만)에서 100%(2,200만 개 scTab 세포, 약 77 GB)까지 부분집합을 구성해 PCA, scVI, 자기지도 학습, Geneformer, SCimilarity를 비교했습니다([DenAdel et al. 2026](https://doi.org/10.1038/s41592-026-03120-y)). 다섯 계열 모두에서 후속 분류는 코퍼스 1%–10% 구간에서 포화했고(**그림19-2a**) 제로샷 배치 통합은 1%–50%에서 정체되었으며 파인튜닝 perturbation 예측은 1%에서 포화해 dinaciclib을 제외한 모든 조건에서 무변화 기준 모델(no-change baseline)이 전체 파인튜닝 모델을 앞섰습니다. 다양성 재가중이나 perturbation 데이터의 추가 편입(perturbation spike-ins)도 포화 구간을 옮기지 못했습니다.

연산량 `3 × 10¹⁵`–`10¹⁸` FLOPs 범위의 스케일링 실험은 목적함수에 따른 뚜렷한 분기를 드러냈습니다([Borra et al. 2026](https://doi.org/10.64898/2026.08.31.747783), preprint; **그림19-2b**). 순위 유전자 식별 정보 교차엔트로피는 스케일링 지수가 `k = 0.022`(`L = 128`)에서 `0.092`(`L = 2,048`, `R² = 0.985`)로 커지는 뚜렷한 멱법칙 스케일링을 따른 반면 구간화 발현 MSE는 평탄하게 정체되었습니다(`k = −0.007`–`0.016`, `R² = 0.876`, 약 15% 비볼록 표면). 텍스트 LLM의 학습 설정도 통하지 않아 최적 학습률은 매개변수 수가 증가할수록 텍스트 LLM보다 더 가파르게 감소했고(`|α_N| = 0.26–0.57` 대 텍스트 약 0.14) 모델의 층 수가 증가할수록 오히려 높아져(`α_D = +0.08`–`+0.33`) 텍스트 트랜스포머와 반대 부호를 보였습니다.

### 측정 잡음 용량 상한과 Rank-PMI 기반 검증

현미경, 단백질체학, scRNA-seq를 아우르는 233개 잡음 곡선에 2,328개 모델을 적합한 결과 보편적 **측정 잡음 스케일링 법칙**(measurement-noise scaling law, `R² = 0.967 ± 0.004`)이 확립되었습니다([Gowri et al. 2026](https://doi.org/10.1038/s42256-026-01332-7); **그림19-2c**). 이 법칙은 근본적인 **강건성-용량 절충 관계**(robustness–capacity trade-off)를 드러냅니다. Geneformer는 PCA보다 잡음 민감도(`η`)가 2.5–12.8배 낮아 세포당 1,000 UMI 미만에서 점근 상한(asymptotic ceiling)의 0.5 bits 이내에 도달하지만 카운트 기반 scVI는 Geneformer보다 +0.4–1.4 bits 더 높은 점근 생물학적 정보 용량을 유지하며 그 `UMI90`은 공간(1,000 UMI 초과), 단백질, 세포 클론 관련 과제(clonal tasks)에서 일반적인 단일세포 시퀀싱 깊이를 넘어섭니다. 따라서 전사체 표현 학습은 총 세포 수보다 세포당 분자 표본추출 잡음에 강하게 제약됩니다.

![사전학습 코퍼스 대 매개변수 확장, 목적함수별 연산 스케일링 지수 및 보편 측정 잡음 용량 상한](../assets/figures/ch19_fig02_transcriptome_corpus_noise_laws.png)

**그림 19-2. 단일세포 전사체 모델의 코퍼스 확장, 목적함수별 연산 스케일링 법칙 및 측정 잡음 한계.** (a) 매개변수 수가 검증된 전사체 파운데이션 모델(scBERT ~7M에서 CellOS 12B MoE까지)의 사전학습 코퍼스 규모와 매개변수 수 분포(원의 면적은 입력 가능한 유전자 context 범위를 나타내며 원문에서 context 길이가 보고되지 않은 CellOS 12B MoE는 고정 크기 마름모로 표시, 화살표는 Geneformer v1→v2와 CellFM-80M→800M 확장 경로)에 22M 세포 scTab 코퍼스의 1%–10% 후속 성능 포화 구간(약 0.2M–2.2M 세포; [DenAdel et al. 2026](https://doi.org/10.1038/s41592-026-03120-y))을 함께 표시합니다. (b) 입력 context 길이 L = 128에서 2,048 구간(3 × 10¹⁵–10¹⁸ FLOPs)의 스케일링 지수 k 비교로 순위 유전자 식별 정보 교차엔트로피의 뚜렷한 멱법칙 확장(k = 0.022→0.092, R² = 0.985)과 구간화 발현 MSE의 평탄한 정체(k = −0.007–0.016, R² = 0.876; [Borra et al. 2026](https://doi.org/10.64898/2026.08.31.747783), preprint)를 대비합니다. (c) 검증된 측정 잡음 스케일링 요약([Gowri et al. 2026](https://doi.org/10.1038/s42256-026-01332-7))으로 0.900–0.995 범위의 다섯 가지 보고된 R² 스케일링 법칙 적합도(해상도 0.995, Caltech101 영상 0.984 ± 0.004, 신장 피질 0.979 ± 0.005, 2,328개 모델이 하나의 보편 곡선으로 겹쳐지는 적합도 0.967 ± 0.004, 120개 신경망 0.900) 아래에 강건성-용량 절충 관계를 정량화하는 두 요약 범위 막대인 잡음 강건성 비율 η(PCA)/η(Geneformer) = 2.5–12.8×(1,000 UMI 미만에서 점근 상한의 0.5 bits 이내 도달)와 점근 용량 이득 ΔImax (scVI − Geneformer) = +0.4–1.4 bits(공간 UMI90 > 1,000 UMI)를 적층해 보여 줍니다.

세포가 순위 문장처럼 작동하는지 검증한 분석에서는 순위 전용 사전학습이 조절 논리를 놓치는 이유가 드러났습니다([Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint; **그림19-1b**). 모의 100,000세포 GRN, scTab, Genecorpus-30M, 4,770건의 CD4+ T세포 CRISPRi 스크리닝 전반에서 순위 목록의 marginal co-occurrence(주변분포 수준의 동시 출현, **Rank-PMI**)와 조절 공변동(regulatory co-variation)의 상관은 약했습니다(Spearman `ρ = 0.11`). 순위 전용 트랜스포머는 세포 간 카운트를 섞은 뒤에도 Rank-PMI와의 상관 관계를 유지했고(은닉 표현 0.31에서 0.32, 어텐션 0.53에서 0.48) 모의 GRN AUROC는 0.51–0.54에 머물러 발현값을 반영하는 모델(0.58–0.60), PCA(0.67), Pearson 상관(0.69), VAE(0.66–0.71)에 뒤처졌으며 ChIP-seq에서는 scTab PCA(0.60) 및 `K = 2,048` Rank-PMI(0.59, *P* ≥ 0.49)와 차이가 없었습니다.

<iframe src="../assets/animations/rank-pmi-vs-regulation.html" title="애니메이션: 세포 유형 안에서 유전자 카운트를 섞으면 조절 상관은 무너지지만 순위 동시 출현은 그대로 유지되는 과정" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![T세포와 B세포 12개의 발현 행렬 옆에 TBX21과 IFNG의 세포별 상관 붕괴(r = 0.91에서 −0.04)와 Rank-PMI 불변(0.69)을 나란히 놓고 Xue et al. 2026의 AUROC 비교 막대를 함께 배치한 그림](../assets/animations/rank-pmi-vs-regulation.png)

</iframe>

같은 세포 유형 안에서 유전자 발현량을 세포 사이에 섞어 보면 marginal co-occurrence와 세포별 조절 공변동이 어떻게 갈라지는지 드러납니다. 모의 면역 세포 12개 행렬에서 T세포 내부의 *IFNG* 카운트를 섞었다고 가정해 봅시다. *TBX21*과의 세포별 정량 상관은 *r* = 0.91에서 −0.04로 사라지지만 두 전사산물이 T세포 순위 목록에 여전히 함께 남으므로 Rank-PMI는 0.69 그대로 유지됩니다. 통제 벤치마크에서도 순위 전용 트랜스포머는 세포 간 발현 카운트를 무작위로 재배열(permutation)하기 전(0.53)과 후(0.48) 모두 Rank-PMI와 높은 상관을 보이며 모의 GRN 복원 AUROC는 0.51–0.54에 머물러 발현 크기를 보존하는 PCA(0.67)와 VAE(0.71)보다 낮습니다([Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint).

### 종 내 선형 및 정형 데이터 기준 모델

공여자가 중복되지 않는 인간 아틀라스 전반에서 고전 및 정형 데이터 모델(tabular model)은 여전히 강력한 기준 모델입니다. 2,220만 개 세포의 인간 CELLxGENE 센서스(5,052명 공여자, 56개 조직, 164개 세포 유형)에서 지도 학습 정형 신경망 **scTab**은 온톨로지 보정 macro-F1 0.830(0.8295)으로 선두를 차지해 XGBoost(0.813), MLP(0.797), 선형 로지스틱 회귀(0.785), CIForm(0.766), 파인튜닝 scGPT(0.749), CellTypist(0.730), 제로샷 scGPT(0.730)를 모두 앞섰으며 다만 분석법 간 전이(cross-assay transfer)에서는 약 0.4로 떨어졌습니다([Fischer et al. 2024](https://doi.org/10.1038/s41467-024-51059-5)). 12,000개에서 483,000개 세포 규모의 인간 코호트 다섯 곳에서는 가중치가 고정된(frozen) Geneformer(ASW 0.38–0.52)와 scGPT(중앙값 0.53)가 2,000개 HVG, Harmony, scVI(중앙값 0.54)에 뒤처졌고 Geneformer는 원시 카운트보다 더 큰 배치 분산을 보였으며 3,300만 세포 scGPT-human은 평가 대상 조직과 일치하는 1,030만 세포 scGPT-blood보다 낮은 성능을 보였습니다([Kedzierska et al. 2025](https://doi.org/10.1186/s13059-025-03574-x)). 소규모 코호트에서는 L1 로지스틱 회귀가 Zheng68K(0.811 대 0.766)에서 scBERT를, Tumor Myeloid(0.683 대 0.627)에서 scGPT를 앞섰고 Pancreas에서는 정확도는 L1 로지스틱 회귀(0.973 대 0.965)가 높았으나 F1은 scGPT(0.748 대 0.718)가 높았습니다. 반면 다발성 경화증 질환 분포 이동에서는 파인튜닝 scGPT가 정확도(0.859 대 0.812)와 F1(0.720 대 0.642) 모두 L1 로지스틱 회귀를 앞섰습니다([Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint).

따라서 책임 있는 활용은 UMAP 시각 외형에만 의존하지 않고 공여자 비중복 분할에서 정량적 실루엣과 배치 혼합 점수로 평가한 PCA, Harmony, scVI, L1 로지스틱 회귀, XGBoost, scTab 기준 모델에서 시작합니다. 관측 기반 마스크드 예측 지표는 21장에서 아키텍처를 다루고 22장에서 체계적으로 검증하는 개입 실험 근거를 대신할 수 없습니다. 표준 마커 확인은 생물학적 타당성을 보장하는 충분조건이 아니라 필수 점검 수단이며 여러 모델이 후보 세포 하위 상태에서 일치하더라도 서로 다른 측정 원리에 기반한 독립 실험법(orthogonal assays)으로 확인하기 전에는 공유된 배치 교란(batch confounding)을 반영할 수 있고 공개 인간 코퍼스의 유럽계 genetic ancestry(유전적 조상 배경) 편중은 임상 적용 전 다양한 genetic ancestry 집단에 대한 외부 검증을 요구합니다.

---

## 토큰화 수치 비교 예제와 생물학적 맥락으로의 확장

총 10,000 UMI 깊이(원시 UMI가 곧 `CP10k`와 같음)로 시퀀싱된 조절 T세포 하나에서 여섯 개 전사산물을 추적한다고 가정해 봅시다. 각 유전자의 발현량과 코퍼스 중앙값은 *ACTB*(240 UMI, 코퍼스 중앙값 200.0 `CP10k`), *B2M*(162, 중앙값 180.0), *CD3D*(36, 중앙값 12.0), *IL2RA*(18, 중앙값 4.0), *STAT5B*(10, 중앙값 5.0), *FOXP3*(3, 중앙값 0.5)입니다. 원시 카운트 순위는 housekeeping gene을 맨 앞에 놓습니다: `ACTB (240) > B2M (162) > CD3D (36) > IL2RA (18) > STAT5B (10) > FOXP3 (3)`. 코퍼스 중앙값 순위 인코딩(Geneformer)은 각 중앙값으로 나누어 `6.00`(*FOXP3*), `4.50`(*IL2RA*), `3.00`(*CD3D*), `2.00`(*STAT5B*), `1.20`(*ACTB*), `0.90`(*B2M*)을 얻어 순서를 `FOXP3 > IL2RA > CD3D > STAT5B > ACTB > B2M`으로 뒤집습니다. 세포별 7단계 동일 빈도 구간화(미검출 구간 0과 6개의 0이 아닌 분위수 구간 1–6)는 발현 크기 오름차순으로 `FOXP3 = 1`, `STAT5B = 2`, `IL2RA = 3`, `CD3D = 4`, `B2M = 5`, `ACTB = 6`을 배정해 순위 역전 대신 `F_G` 유전자 식별 정보 임베딩에 의존합니다.

이제 이항 포획(binomial capture, `p = 0.5`) 아래에서 같은 세포를 50% 다운샘플링해 총 5,000 UMI로 낮추었다고 가정해 봅시다. 이 과정은 엄격한 척도 불변성을 깨뜨려 *FOXP3*가 완전한 dropout에 빠질 확률이 `(0.5)³ = 0.125`(12.5%)에 이릅니다. *FOXP3*가 0으로 떨어지고 나머지 다섯 유전자가 절반 부근으로 표본추출되어 *ACTB* = 118(`236 CP10k`), *B2M* = 83(`166`), *CD3D* = 17(`34`), *IL2RA* = 9(`18`), *STAT5B* = 5(`10`)가 되었다고 합시다. 그러면 Geneformer는 *FOXP3*를 목록에서 제외하고 남은 모든 토큰을 한 칸씩 올려 `IL2RA (4.50) > CD3D (2.83) > STAT5B (2.00) > ACTB (1.18) > B2M (0.92)`으로 바꾸며 동일 빈도 구간화는 *FOXP3*를 구간 0으로 내리고 scFoundation의 `RDA`는 `S = 5,000`과 `T = 10,000` 태그를 붙여 디코더가 관측 잡음 한계 안에서 함께 발현되는 *IL2RA*, *CD3D*, *STAT5B*로부터 *FOXP3*를 추정하도록 합니다.

단일 종에서 조직을 해리하여 얻은 세포의 mRNA만으로는 고정 인간 어휘 밖의 상동 단백질, *cis*-조절 DNA 서열과 열린 염색질, 20–60 μm 물리적 조직 내 공간적 이웃 관계, 함께 측정한(paired) 단백질이나 조직학적 측정(histology measurements)이라는 네 가지 핵심 생물학적 층이 여전히 빠집니다. 20장에서는 단백질 임베딩 기반 종 간 표현, 생물학적 사전지식, 공간 그래프, 멀티모달 융합이 이러한 경계를 어떻게 넘는지 살펴보고 어떤 조건에서 융합이 진정한 시너지를 내는지 검증합니다.
