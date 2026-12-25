# 19장. 단일세포 파운데이션 모델

공개 단일세포 저장소는 이제 기관, 발달 단계(developmental stage), 질병 코호트 전반에 걸쳐 1억 개 이상의 전사체 프로파일(transcriptomic profile)을 아우릅니다. [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/)만 해도 1억 6,930만 개 프로파일(고유 세포 9,360만 개)을 호스팅하며 scBaseCount 같은 자동화 저장소는 5억 200만 개 세포를 넘어섰습니다. 각 실험은 세포당 20,000개에서 30,000개 유전자의 측정값을 기록하므로 통합 아틀라스 행렬의 희소 카운트(sparse count) 항목 수는 수조 개 규모에 이릅니다. 수작업 세포 유형 주석(cell-type annotation), 연구별 군집화(clustering), 맞춤형 배치 보정(batch-correction) 파이프라인만으로는 수십 개 연구실, 시약 구성 및 반응 체계(sequencing chemistry), 환자 코호트에 걸쳐 일관된 세포 분류 체계(cellular taxonomy)를 유지하기 어렵습니다. 자기지도 언어 모델링(self-supervised language modeling)에서 영감을 받은 단일세포 파운데이션 모델(single-cell foundation model, scFM)은 레이블이 없는 수천만에서 수억 개의 발현 프로파일로 대규모 트랜스포머(transformer) 백본을 사전학습(pretraining)해 재사용 가능한 유전자 및 세포 표현(representation)을 학습합니다. 사전학습을 마친 모델은 제로샷(zero-shot)으로 탐색하거나 매개변수 효율적 파인튜닝(parameter-efficient fine-tuning)으로 적응시킬 수 있으며 *in silico* perturbation(유전자나 세포 상태에 의도적 변화를 가하는 조작)으로 후보 조절인자를 발굴하는 데도 활용합니다. 2022년에서 2026년 사이 토큰화(tokenization) 설계는 고정 길이 Performer 인코더(encoder, scBERT), 코퍼스 중앙값 순위 인코더(Geneformer v1 및 v2), 생성적 구간화 발현 트랜스포머(scGPT), 연속 발현값을 사용하고 read depth를 고려하는 비대칭 오토인코더(autoencoder, scFoundation), 단백질 임베딩 기반 종 간 모델(UCE 및 TranscriptFormer), 공간 및 해리 단일세포 데이터 통합 모델(Nicheformer) 등으로 빠르게 분화했습니다. 이러한 아키텍처 확장과 나란히 엄밀한 독립 벤치마크는 파운데이션 모델이 선형, 정형 데이터(tabular) 기반, perturbation 평균 기준 모델(baseline)에 뒤처지는 영역과 종 간 전이(cross-species transfer), 분포 이동(distribution shift), 공간 매핑(spatial mapping)에서 검증된 이점을 내는 영역을 명확히 가려냄으로써 단일세포 유전체학(single-cell genomics)에서 책임 있는 모델 활용을 규정하는 실증적 경계를 확립했습니다.

---

## 생물학적 과제

단일세포 RNA 시퀀싱(single-cell RNA-sequencing, scRNA-seq)은 연구당 10,000개에서 500,000개 세포에 걸쳐 20,000개에서 30,000개 유전자의 행렬을 일상적으로 산출해 단일 실험에서 최대 150억 개의 원시 측정값을 생성합니다. [Human Cell Atlas](https://data.humancellatlas.org/) 같은 컨소시엄과 CELLxGENE 같은 포털에 수백 개 연구가 모이면서 단일세포 데이터 과학의 해묵은 난제들이 네 가지 지속적 분석 병목으로 뚜렷해졌습니다([Lähnemann et al. 2020, Genome Biology](https://doi.org/10.1186/s13059-020-1926-6)). 첫째, 방대한 데이터 규모 때문에 수천만 개 세포의 마커를 일일이 수작업으로 확인하기는 비현실적이며 동일한 췌장 베타세포가 논문마다 베타세포, 췌도 내분비 세포, *INS* positive 세포 등으로 제각각 표기되는 명명 불일치가 드러납니다. 둘째, 액적, 플레이트 프로토콜, 해리 동역학(dissociation kinetics), 공여자 코호트 간의 기술적 배치 효과(batch effect)가 절대 UMI(unique molecular identifier) 카운트를 왜곡해 두 연구실에서 얻은 같은 세포 유형이 생물학적 차이보다 연구 출처에 따라 더 강하게 분리되는 경우가 많습니다. 셋째, 단일 정상 조직이나 단일 프로토콜에서 학습된 지도 학습 분류기(supervised classifier)는 질환 생검 조직, 새로운 종, 달라진 시퀀싱 깊이(sequencing depth)로 전이될 때 성능이 저하되는 일이 흔합니다. 넷째, 희소한 발현 데이터에서의 dropout(실제로 발현된 유전자의 RNA가 검출되지 않아 관측값이 0으로 나타나는 현상)과 낮은 시퀀싱 깊이는 세포 운명 전이(cell-fate transition)를 지배하는 저발현 전사인자(transcription factor)의 미세한 발현 변화를 가립니다. 이러한 병목을 해소하려는 시도가 조직, 질병, 종 전반에서 공유되는 조절 모듈(regulatory module)을 포착하는 사전학습 세포 표현의 개발을 이끌었습니다. 다만 사전학습 모델이 실제로 이 장벽을 넘었는지를 판단하려면 학습에 사용하지 않고 별도로 확보한 공여자(held-out donor), 학습 과정에서 접하지 않은 종(unseen species), 실험적 개입 스크리닝(interventional screen)에서 잘 조율된 통계 및 정형 데이터 기준 모델(baseline)과 직접 비교해야 합니다.

---

## 단일세포 전사체학을 위한 파운데이션 모델 원리

### 표현 전이와 세포 발현 문법

파운데이션 모델(foundation model)은 광범위한 레이블이 없는 코퍼스로 한 번 사전학습한 뒤 학습된 내부 표현을 소폭의 과제 특화 적응만으로 다양한 downstream task(사전학습 모델을 활용하는 후속 분석 과제)에 전이하는 대규모 신경망 아키텍처입니다. 단일세포 생물학에서 사전학습 모델은 자기지도 사전학습 단계에서 이질적인 수백만 개 발현 프로파일을 처리한 뒤 제로샷 분석용 세포 및 유전자 임베딩(embedding)을 제공하거나 소규모 주석 코호트에서 과제별 파인튜닝(fine-tuning)을 거칩니다. 발현 프로파일은 트랜스포머 백본을 매력적으로 만드는 몇 가지 구조적 특성을 자연어와 공유합니다. 조율된 전사인자 모듈은 다단어 구절과 유사한 구조적 조합으로 co-expression(함께 발현되는 경향) 유전자 집합을 조절합니다. 유전자 기능은 세포 맥락에 밀접하게 의존하므로 *CD4* 발현은 보조 T 림프구(helper T lymphocyte) 안에서와 골수성 단핵구 또는 대식세포 안에서 서로 다른 조절 의미를 지닙니다. 세포주기 진행(cell-cycle progression), 미접힘 단백질 반응(unfolded protein response), 산화적 인산화(oxidative phosphorylation), 세포 계통 결정(lineage commitment) 같은 핵심 세포 프로그램은 여러 조직과 척추동물 종 전반에서 반복되므로 데이터셋 간에 전이 가능한 통계적 구조를 제공합니다. 동시에 단일세포 전사체는 세포 안에서 유전자에 본래의 왼쪽에서 오른쪽으로 이어지는 읽기 순서가 없고 시퀀싱 깊이 변이의 영향을 받는 희소하고 잡음이 많은 카운트 벡터(sparse count vector)로 측정된다는 점에서 문장과 구조적으로 다릅니다. 따라서 모든 단일세포 파운데이션 모델은 순서 없는 유전자 카운트 벡터를 트랜스포머 셀프 어텐션(self-attention)에 호환되는 벡터 시퀀스로 변환하는 의도적인 토큰화 설계에 좌우됩니다.

### 마스크드 유전자 예측과 자기지도 사전학습

대부분의 초기 단일세포 파운데이션 모델은 마스크드 언어 모델링(masked language modeling)을 **마스크드 유전자 예측**(masked gene prediction)으로 변형했습니다. 이 자기지도 사전학습 목표는 각 세포 프로파일에서 무작위로 선택한 일부 토큰(일반적으로 전체의 15%)에 대해 유전자의 발현 구간(bin)값 또는 해당 순위에 위치한 유전자 식별 정보(gene identity)를 가리고 나머지 마스킹되지 않은 유전자들로부터 가려진 표적을 복원하도록 트랜스포머를 학습합니다. 수백만 개 세포에 걸쳐 복원 손실(reconstruction loss)을 최소화하면 어텐션 층은 사람의 세포 유형 레이블 없이도 공조절 패턴(co-regulation pattern), 세포 유형 마커 조합, 대사 상태, 전사 기저 수준을 부호화하게 됩니다. 초기 아키텍처에서는 서로 다른 두 가지 마스킹 정식화가 등장했습니다. scBERT와 scGPT 같은 값 마스킹(value-masking) 모델은 가려진 위치의 유전자 식별 정보는 유지하되 발현 구간만 숨겨 주변 유전자로부터 정량적 발현 크기를 추론하도록 학습합니다. Geneformer 같은 순위 마스킹(rank-masking) 모델은 정렬된 목록 안에서 가려진 순위 위치의 유전자 식별 정보를 숨겨 해당 상대적 발현 순위 구간에 어떤 유전자가 속하는지 추론하도록 학습합니다. 자기지도 손실은 관측 스냅샷 전반의 예측적 co-expression을 측정하므로 마스크드 복원에 성공했다는 사실은 모델이 전사산물(transcript) 간의 통계적 상관관계를 학습했음을 확인할 뿐 인과적 조절 방향은 여전히 개입 데이터나 실험적 검증을 필요로 합니다. 아래 애니메이션은 전체 전사체(full transcriptome)로 확장하기 전 아홉 개 유전자로 구성된 소규모 세포 프로파일에서 핵심 마스크드 예측 순환을 보여 줍니다.

<iframe src="../assets/animations/masked-gene-prediction.html" title="애니메이션: 모델이 같은 세포 안의 다른 유전자로부터 가려진 유전자를 추측하며 함께 발현되는 유전자를 점차 학습하는 과정" loading="lazy" style="display:block;width:100%;height:548px;margin:1.5em 0 1em;border:0">

![가려진 유전자 하나와 모델의 추측값을 보여 주는 세포 하나와, T세포, B세포, 단핵구 유전자의 세 블록으로 이루어진 유전자 간 가중치 행렬](../assets/animations/masked-gene-prediction.png)

</iframe>

아홉 개 유전자를 이용한 마스크드 유전자 예측입니다. 여기에 나타난 모델은 논문으로 발표된 실제 모델이 아니라 모의 세포로 학습한 소형 선형 모델이지만 핵심 원리는 같습니다. 값 하나를 가리고 다른 유전자들로 추측한 뒤 가중치(weight)를 교정합니다. 똑같이 가려진 유전자 *CD3D*라도 주변 유전자가 다르기 때문에 한 세포에서는 높은 추측값을, 다른 세포에서는 낮은 추측값을 얻습니다. scBERT는 이 방식으로 가려진 발현값을 복원하도록 학습되는 반면 Geneformer는 가려진 순위에 어느 유전자가 속하는지 예측합니다.

---

## scBERT: 전체 전사체에 걸친 선형 어텐션 마스킹

### Performer 아키텍처와 전체 전사체 토큰화

전사체 트랜스포머의 초기 개념 증명(proof of concept)으로 도입된 scBERT는 변동성이 큰 유전자인 highly variable gene(HVG) 필터링으로 저분산 유전자(low-variance gene)를 버리지 않고 BERT 방식의 마스크드 모델링을 scRNA-seq에 적용했습니다([Yang et al. 2022, Nature Machine Intelligence](https://doi.org/10.1038/s42256-022-00534-z)). 16,000개가 넘는 유전자에 표준 이차 셀프 어텐션을 적용하면 헤드당 2억 5,600만 개 이상의 쌍별 어텐션 항목이 필요해 일반 GPU 메모리를 초과합니다. 전체 전사체 입력을 유지하기 위해 scBERT는 표준 셀프 어텐션을 시퀀스 길이에 대해 선형인 `O(N)`으로 확장되는 소프트맥스 셀프 어텐션의 커널 근사(kernel approximation)인 **Performer 선형 어텐션**(Performer linear attention)으로 대체하고 층당 10개 어텐션 헤드(attention head)를 갖춘 6개 층을 쌓았습니다. 각 세포는 16,000개 이상의 유전자를 아우르는 고정 길이 시퀀스로 입력됩니다. 모든 유전자 위치는 사전학습된 `gene2vec` 유전자 식별 임베딩과 구간화(binning)된 발현 수준의 이산 임베딩(discrete embedding)을 더해 만든 200차원 입력 표현을 받습니다. 이 이중 표현 덕분에 인코더는 유전자 식별 정보(*CD3D*나 *BRCA1* 등)와 이산화된 전사산물 발현량을 함께 추적합니다. 사전학습은 74개 조직을 포괄하는 209개 PanglaoDB 데이터셋에서 모은 인간 단일세포 프로파일 1,126,580개(1.13M 세포)를 대상으로 0이 아닌 발현값에 대한 마스크드 복원으로 수행되었습니다. 여섯 개 Performer 층에 걸쳐 모든 유전자가 다른 모든 유전자에 선형 어텐션을 수행함으로써 scBERT는 후속 분류기용 세포 수준 특성(feature)으로 풀링되는 세포 내 발현 맥락이 반영된 유전자 표현을 구축합니다.

### 후속 주석 성능과 아키텍처 제약

자기지도 사전학습 뒤 scBERT는 경량 분류 헤드(classification head)를 붙이고 레이블이 달린 참조 코호트에서 파인튜닝해 배치와 조직을 가로질러 주석 대상 세포(query cell)에 주석을 답니다(Yang et al. 2022). 16,000개 이상의 유전자를 모두 유지하면 고정된 마커 패널에 얽매이지 않고 파인튜닝 과정에서 미세한 transcriptional signature(특정 세포 유형이나 생물학적 상태를 특징짓는 전사 패턴)를 활용해 서로 비슷한 면역이나 기질 아형(stromal subtype)을 구분할 수 있습니다. 다중 연구 사전학습은 배치 변이에 대한 부분적 복원력과 dropout 값 보정(dropout imputation)도 제공합니다. 그러나 독립적인 후속 평가는 이 1세대 설계의 중요한 운용 제약을 드러냈습니다. Zheng68K 말초혈액 단핵세포(peripheral blood mononuclear cell, PBMC) 벤치마크에서 L1 정칙화 로지스틱 회귀(L1-regularized logistic regression)는 정확도 0.811을 달성한 반면 파인튜닝된 scBERT는 0.766에 그쳤습니다. 사전학습을 아예 건너뛰었을 때도 정확도가 0.758(*p* = 0.34)로 나와 잘 분리되는 면역 아집단에서는 순 사전학습 이득이 미미함이 밝혀졌습니다([Boiarsky et al. 2023, bioRxiv](https://doi.org/10.1101/2023.10.19.563100)). 같은 ablation study(모델의 구성 요소나 조건을 변경하거나 제거해 기여도를 평가하는 실험)에서는 학습 배치 크기(batch size)와 무작위 시드(random seed)에 대한 높은 민감도가 관찰되었으며 `gene2vec` 임베딩을 제거해도 주로 최빈 발현 구간에 기반한 휴리스틱(heuristic)에 의해 72%의 마스크드 발현 정확도가 유지되었습니다. 아키텍처 측면에서도 scBERT는 발현량이 높은 구조 단백질 유전자와 전사산물 수가 적은 조절 전사인자 유전자를 명시적인 조절 사전 지식(regulatory prior) 없이 동등하게 취급하며 RNA 스플라이싱(splicing) 동역학이나 공간 조직 좌표 없이 정적 카운트 행렬에만 의존합니다.

---

## Geneformer: v1에서 v2까지의 순위값 인코딩

### 코퍼스 중앙값 순위값 인코딩

Geneformer는 각 세포에서 검출된 유전자의 발현량을 해당 유전자에 대해 사전학습 코퍼스(pretraining corpus)에서 계산한 0이 아닌 발현값의 중앙값으로 나눈 뒤 그 값에 따라 유전자를 정렬하는 **순위값 인코딩**(rank-value encoding)을 도입해 단일세포 표현 학습을 플랫폼 특이적 절대 UMI 카운트 스케일링에서 분리했습니다([Theodoris et al. 2023, Nature](https://doi.org/10.1038/s41586-023-06139-9)). 각 세포에서 검출된 모든 유전자의 발현 카운트를 사전학습 코퍼스에서 계산한 해당 유전자의 0이 아닌 발현값 중앙값으로 나눈 뒤 정규화(normalization) 값이 높은 순서에서 낮은 순서로 발현 유전자를 정렬해 유전자 토큰(token)의 순위 시퀀스를 구성합니다. 리보솜 소단위체 구성 성분을 암호화하는 유전자와 같은 housekeeping gene(기본적인 세포 기능을 수행하며 여러 세포 유형에서 지속적으로 발현되는 유전자)은 거의 모든 세포에서 높게 발현되므로 큰 코퍼스 중앙값으로 나누면 개별 세포 안의 순위가 내려갑니다. 반대로 조절 T세포(regulatory T cell)의 *FOXP3*처럼 세포 상태를 규정하는 전사인자는 코퍼스 대부분 세포에서 발현이 낮기 때문에 조절 T세포 안에서 조금만 검출되어도 상대 비율이 커져 *FOXP3*가 순위 토큰 목록의 최상단으로 올라옵니다. 순위 기반 표현은 정규화된 발현값의 상대적 순서가 유지되는 단조 재스케일링(monotonic rescaling)에 영향을 받지 않으므로 시퀀싱 깊이 차이에 따른 영향을 줄이고 액적 배치 간의 기술적 편차를 완화합니다. 다만 두 세포의 순위 순서가 같아지면 세밀한 정량적 fold change(발현 배수 변화) 정보가 버려지므로 연구 간 불변성과 정량적 발현 정밀도 사이에 의도적인 절충이 생깁니다. 아래 애니메이션은 조절 T세포 하나에서 코퍼스 중앙값 정규화와 순위 정렬 과정을 추적합니다.

<iframe src="../assets/animations/geneformer-rank-encoding.html" title="애니메이션: 조절 T세포 하나의 유전자들을 기준 코퍼스의 전형적인 발현 수준으로 나눈 뒤 다시 정렬하여 순위 목록으로 Geneformer에 전달하는 과정" loading="lazy" style="display:block;width:100%;height:522px;margin:1.5em 0 1em;border:0">

![코퍼스 중앙값 대비 발현량으로 정렬되어 FOXP3가 맨 앞에 놓인 조절 T세포 하나의 유전자 여덟 개와 모델에 입력되는 순위 목록](../assets/animations/geneformer-rank-encoding.png)

</iframe>

Geneformer가 세포 하나를 입력으로 변환하는 과정입니다. 각 유전자는 먼저 검출된 세포들만 집계한 사전학습 코퍼스 중앙값으로 나눈 뒤 그 결과에 따라 순위가 매겨집니다. 이 덕분에 *FOXP3* 같은 전사인자가 훨씬 많은 RNA를 지닌 housekeeping gene보다 앞선 순위에 오를 수 있습니다. 표시된 발현값은 단순화한 예제 카운트입니다. 이 입력 방식은 Geneformer 고유의 것으로 scBERT는 유전자를 순위화하지 않고 각 유전자에 구간화된 발현값 임베딩을 부여합니다.

### Geneformer v1 아키텍처와 *in silico* 네트워크 perturbation

**Geneformer v1**은 4개 어텐션 헤드, 256차원 은닉 상태(hidden state), 1,000만 매개변수(parameter), 2,048개 유전자 입력 문맥 구간(context window)을 갖춘 간결한 6층 양방향 순위값 트랜스포머로 구현되었습니다(Theodoris et al. 2023). 사전학습에는 2,990만 개 인간 단일세포 전사체를 모은 Genecorpus-30M에서 기준 조절 문법이 일차 인간 조직(primary human tissue)을 반영하도록 암 세포주와 높은 mutational burden을 지닌 종양을 제외한 2,740만 개 비악성(non-malignant), 비불멸화(non-immortalized) 프로파일이 쓰였습니다. Geneformer v1은 별도의 `<CLS>` 분류 토큰(classification token)을 두지 않았고 세포의 전사 상태를 나타내는 고정 길이 밀집 벡터(dense vector)인 **세포 임베딩**(cell embedding)을 세포에 존재하는 모든 유전자 토큰의 최종 맥락 반영 임베딩을 평균 풀링(mean pooling)해 계산했습니다. 유전자 온톨로지(Gene Ontology)나 큐레이션된 상호작용 데이터베이스로 임베딩을 초기화하지 않고도 마스크드 순위 예측은 레이블이 부족한 데이터셋에서 gene dosage 민감성(gene dosage sensitivity) 분류, bivalent chromatin(활성화 및 억제 관련 히스톤 표지가 함께 존재하는 염색질 상태) 예측, 심부전 상태 모델링에 대한 파인튜닝 전이 학습(transfer learning)을 가능하게 했습니다. 질병 상태를 변화시킬 수 있는 후보 유전자(disease modifier)를 발굴하기 위해 Geneformer는 *in silico* 유전자 토큰 삭제(in silico deletion)를 도입했습니다. 질환 세포의 순위 시퀀스에서 유전자 토큰 하나를 제거하고 트랜스포머를 다시 실행해 토큰 삭제 후 얻은 세포 임베딩이 정상 표적 상태의 임베딩에 얼마나 가까워졌는지를 코사인 기반 척도(cosine shift)로 평가하는 방법입니다. 확장성 심근병증(dilated cardiomyopathy) 심근세포에 적용한 이 토큰 삭제 스크리닝은 핵심 심장 전사인자 *GATA4*, *NKX2-5*, *MEF2C*와 함께 *PLN*과 *GSN*을 후보로 지목했으며 이어진 상위 후보의 CRISPR knockout은 *TTN* 변이 인공 심장 조직의 수축력을 개선했습니다(Theodoris et al. 2023). 이러한 perturbation에 따른 임베딩 변화는 실험 검증을 위한 우선순위 가설을 제공하며 하위 생화학적 기전은 여전히 실험실에서 확인해야 합니다. 아래 애니메이션은 확장성 심근병증 심근세포의 순위 시퀀스에서 단일 유전자 토큰 삭제 과정을 시연합니다.

<iframe src="../assets/animations/in-silico-gene-deletion.html" title="애니메이션: 병든 심근세포의 순위 목록에서 유전자를 하나씩 삭제하고 각 삭제에 따른 세포 임베딩의 이동을 기록하는 과정" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![확장성 심근병증 심근세포 하나의 순위 유전자 목록과 각 삭제 후 임베딩 이동을 보여 주며 PLN 또는 GSN 토큰을 삭제했을 때 임베딩이 심부전이 없는 심장에서 얻은 세포들의 임베딩 방향으로 이동하는 모습](../assets/animations/in-silico-gene-deletion.png)

</iframe>

심근세포 하나에 대한 *in silico* 유전자 토큰 삭제 스크리닝입니다. 유전자 하나를 제거하면 순위 목록이 바뀌고 모델은 변화된 세포를 임베딩 공간의 다른 위치에 배치합니다. 삭제했을 때 세포 임베딩을 심부전이 없는 심장 세포 쪽으로 이동시키는 유전자가 후보가 됩니다. 위치와 이동량은 모의 값입니다. *PLN*과 *GSN*은 확장성 심근병증에 대해 선행 연구에서 예측된 두 후보 유전자입니다(Theodoris et al. 2023). 이후 *TTN* mutation을 지닌 인공 심장 조직에서 이 표적들을 knockout하자 수축력이 향상되었습니다.

### Geneformer v2의 규모 확장, 양자화 및 매개변수 효율적 적응

2세대 Geneformer(**Geneformer v2**)는 코퍼스 확장, 입력 문맥 구간 확대, 명시적 풀링 토큰 도입, 저정밀도 양자화(quantization)를 조율해 2023년 판의 네 가지 아키텍처 및 실제 운용 제약을 해결했습니다([Chen et al. 2026, Nature Computational Science](https://doi.org/10.1038/s43588-026-00972-4); [Zhang et al. 2026, Nature Protocols](https://doi.org/10.1038/s41596-026-01364-8)). 사전학습은 세 배 이상 커진 Genecorpus-104M으로 확장되어 총 1억 390만 개 세포(2,903개 데이터셋에 걸친 103,877,737개 프로파일과 약 1,500억 개 유전자 토큰)를 포괄했으며 v1에 빠져 있던 질병 및 암 데이터도 폭넓게 포함했습니다. 입력 문맥은 세포당 2,048개에서 4,096개 순위 유전자로 두 배 늘어나 프로파일링된 세포의 93%에서 순위 목록 중하위 부분의 잘림 없이 발현된 전체 전사체를 수용합니다. 아키텍처 측면에서 Geneformer v2는 명시적인 `<CLS>`와 `<EOS>` 경계 토큰(boundary token)을 도입해 평균 풀링과 더불어 `<CLS>`에서 세포 수준 임베딩을 직접 읽을 수 있게 했으며 모델 용량(model capacity)을 3,800만 개에서 최대 3억 1,600만 개 매개변수(GF-316M)까지 키웠습니다. 사전학습 손실은 모델 크기와 데이터 규모에 따라 매끄러운 멱법칙 스케일링(power-law scaling)을 따랐으며 3억 1,600만(316M) 매개변수 체크포인트(checkpoint)는 유전자 수준 조절 분류 과제에서 제로샷으로 더 작은 파인튜닝 기준 모델들을 앞질렀습니다(Chen et al. 2026). 3억 1,600만(316M) 매개변수 트랜스포머의 full precision 파인튜닝은 학계 GPU에 부담이 크므로 Geneformer v2는 파인튜닝용 **4-bit QLoRA** 저랭크 적응(low-rank adaptation)과 추론(inference)용 **8-bit 양자화**(8-bit quantization)를 결합했습니다. 이러한 저정밀도 적응 및 추론 기법은 full precision 임베딩과 *r* > 0.99의 상관관계를 유지하면서도 GPU 메모리 점유량을 47%, 추론 실행 시간을 67% 줄여 수십억 토큰으로 사전학습된 모델을 단일 연구실 워크스테이션에서도 구동할 수 있게 했습니다. 기본 하이퍼파라미터(hyperparameter)의 맹목적 사용을 경고한 동반 프로토콜(Zhang et al. 2026)과 더불어 Geneformer v2는 아키텍처 확장과 메모리 효율이 함께 발전해야 함을 잘 보여 줍니다.

<iframe src="../assets/interactive/ch19-rank-token-pipeline.html" title="코퍼스 중앙값 순위 인코딩과 셀프 어텐션 파이프라인 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:827px;margin:1.5em 0 1em;border:0">

![코퍼스 중앙값 순위 정규화, 정렬된 유전자 토큰, 셀프 어텐션 히트맵 및 풀링된 세포 임베딩을 보여 주는 인터랙티브 단일세포 파운데이션 모델 파이프라인](../assets/interactive/ch19-rank-token-pipeline.png)

</iframe>

면역 세포 프로파일에서 코퍼스 중앙값 정규화(Geneformer)와 원시 카운트 순위화를 대비하면 정규화가 후속 표현을 어떻게 재편하는지 드러납니다. 원시 카운트 순위화에서는 풍부한 housekeeping gene(*ACTB*, *B2M*)이 최상위 토큰 자리를 차지하지만 각 유전자의 코퍼스 중앙값으로 나누면 상시 발현되는 전사산물의 순위가 낮아지고 *FOXP3* 같은 세포 계통 전사인자(lineage transcription factor)가 첫 순위로 올라오며 셀프 어텐션 행렬과 풀링된 세포 임베딩이 모두 달라집니다.

---

## scGPT와 scFoundation: 생성적 프롬프팅과 연속값 인코딩

### scGPT의 생성적 사전학습과 지도 학습 기반 perturbation 예측

2024년 발표된 **scGPT**는 51개 기관과 441개 연구를 아우르는 CELLxGENE의 질환이 없는 사람에게서 얻은 세포 3,300만 개 이상을 대상으로 단일세포 트랜스포머를 통합 생성적 사전학습으로 이끌었습니다([Cui et al. 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02201-0)). 백본은 512차원 은닉 상태와 8개 어텐션 헤드를 지닌 12개 트랜스포머 층으로 구성되며 GPU SRAM 내부에서 `Q × Kᵀ`를 타일링해 주 메모리에 전체 `N × N` 행렬을 명시적으로 생성하고 저장하지 않는 하드웨어 인식 정확 셀프 어텐션 알고리즘인 **FlashAttention**으로 가속됩니다. 각 세포는 0이 아닌 발현 유전자를 최대 1,200개 표본추출하고 라이브러리 크기(library size) 변동을 흡수하도록 세포별 동일 빈도 구간(equal-mass bin)으로 발현값을 이산화한 뒤 유전자 식별 정보 임베딩과 구간화 값 임베딩을 더하고 전용 `<cls>` 세포 토큰을 앞에 붙여 토큰화합니다. 사전학습은 두 가지 상보적 프롬프트 아래 반복 생성 예측을 수행하는 특수 어텐션 마스크에 의존합니다. 유전자 프롬프트 기반 생성(gene-prompt generation, `GEP`)은 마스킹되지 않은 유전자 정보를 조건으로 가려진 유전자의 발현값을 예측하고 세포 프롬프트 기반 생성(cell-prompt generation, `GEPC`)은 세포 임베딩을 조건으로 가려진 유전자의 발현값을 복원합니다. scGPT의 사전학습은 공간 조직 이웃을 예측하지 않으며 탄성 세포 유사도(Elastic Cell Similarity, `ECS`)는 후속 파인튜닝에서 세포 군집을 분리하거나 배치 간 차이를 보정할 때 선택적으로 쓰는 대조 목표(contrastive objective)입니다. 유전적 perturbation을 모델링하기 위해 scGPT는 Adamson, Replogle, Norman 같은 Perturb-seq 학습 코호트에서 대조군 발현 프로파일과 명시적 perturbation 조건 토큰을 짝짓는 지도 파인튜닝 목표인 **perturb-GEP**를 사용합니다. 표적 perturbation 추론 시 파인튜닝된 신경망은 perturbation을 가하지 않은 대조 세포와 perturbation 조건 토큰을 함께 읽어 perturbation 후 전사산물 카운트를 예측합니다. 이 지도 조건부 정식화는 유전자 입력 카운트만 단순히 0으로 만들어 학습된 인과 반응 가중치 없이 좌표 하나만 바꾸는 방식이나 Geneformer의 제로샷 토큰 삭제와 모두 구별됩니다. 다만 아래 실증 벤치마크 평가에서 자세히 다루는 독립 perturbation 검증 결과처럼 지도 학습 기반 perturbation 예측의 상관관계는 데이터셋에 따라 크게 달라지므로 단순 평균 및 가산 기준 모델(baseline)과의 엄격한 비교가 필수입니다.

### scFoundation의 연속 스칼라 투영과 read depth 인식

멀티모달(multimodal) 아키텍처로 잘못 묶이는 경우가 잦지만 **scFoundation**은 전체 전사체 연속 발현값과 명시적 시퀀싱 깊이 조건화(conditioning)를 보존하도록 설계된 1억(100M) 매개변수 규모의 단일모달(unimodal) scRNA-seq 파운데이션 모델입니다([Hao et al. 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02305-7)). 전체 19,264개 유전자를 포괄하는 5,000만 개 인간 단일세포 프로파일로 사전학습된 scFoundation은 각 원시 연속 발현 스칼라를 고차원 토큰 임베딩으로 직접 투영(continuous scalar projection)함으로써 발현 구간화와 순위 절단을 없앴습니다. 비대칭 `xTrimoGene` 인코더-디코더는 발현되지 않은 유전자를 버리지 않으면서 계산 비용을 줄입니다. 깊은 트랜스포머 인코더는 주어진 세포에서 발현된 0이 아닌 유전자 부분집합만 처리하고 경량 Performer 디코더(decoder)가 그 맥락 반영 표현을 발현값이 0인 유전자 토큰과 결합해 19,264개 유전자 전체를 복원합니다. 사전학습은 **read depth 인식 사전학습**(Read-Depth-Aware, `RDA` pretraining)을 도입하며 이는 원천 세포의 관측 시퀀싱 깊이(`S`)와 표적 시퀀싱 깊이(`T`)를 나타내는 두 개의 스칼라 총 카운트 토큰을 덧붙이는 단일모달 목표입니다. 학습 중 모델은 시퀀싱 깊이가 높은 프로파일을 다운샘플링(downsampling)해 `S` 태그를 붙인 입력과 표적 깊이 `T`를 함께 받아 가려진 위치의 높은 시퀀싱 깊이 유전자 카운트를 복원하는 법을 학습합니다. 추론 시 표적 시퀀싱 깊이 `T`를 관측 시퀀싱 깊이 `S`보다 높게 설정하면 시퀀싱 깊이가 낮은 라이브러리에서도 더 높은 깊이에서 관측될 것으로 예상되는 발현값을 제로샷으로 추정하고 dropout에 따른 잡음을 줄일 수 있습니다. scFoundation에서 추출한 맥락 반영 유전자 및 세포 임베딩은 약물 반응 모델링과 perturbation 예측의 후속 모듈에도 공급되지만 실증 벤치마크는 후속 perturbation 정확도가 여전히 개입 학습 데이터에 크게 의존함을 보여 줍니다.

---

## 종 간, 공간, 네트워크 특화 및 문헌 기반 모델

### 단백질 임베딩 기반 종 간 파운데이션 모델: UCE와 TranscriptFormer

초기 단일세포 트랜스포머는 인간 특이적 고정 토큰 어휘로 유전자를 색인했기 때문에 생쥐, 조류, 비모델 척추동물로 모델을 전이할 때마다 취약한 ortholog(종 분화 과정에서 공통 조상 유전자로부터 유래한 상동 유전자) 매핑 표가 필요했습니다. 보편 세포 임베딩(Universal Cell Embedding, UCE)은 어떤 생물의 단백질 코딩(protein-coding) 유전자든 동결된 5,120차원 ESM-2(15B) 단백질 언어 모델 임베딩을 1,280차원으로 투영해 표현하는 **ESM-2 단백질 임베딩 기반 유전자 표현**(ESM-2 protein-anchored embedding)으로 고정 종 어휘를 없앴습니다([Rosen et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10689-z)). 8종 생물의 3,600만 개 세포로 사전학습된 6억 5,000만 매개변수 초과 33층 트랜스포머인 UCE는 정규화 발현량 가중치로 1,024개 유전자를 복원 추출(sampling with replacement)하고 염색체별로 묶은 뒤 염색체 시작 토큰과 `<cls>` 토큰을 추가해 각 세포를 표현합니다. 학습에서 제외한 Tabula Sapiens v2 아틀라스(581,430개 세포)에서 제로샷 UCE는 종합 점수(composite score)에서 +13.9%, 생물학적 보존(biological conservation)에서 +16.2%만큼 Geneformer를 앞섰고 아프리카녹색원숭이 같은 학습 과정에서 접하지 않은 종에서도 17개 세포 유형 중 13개를 top-1으로 맞히고 17개 중 17개 전부를 top-3 안에 매핑했습니다. 단백질 임베딩 기반 모델링을 후생동물의 광범위한 진화적 분기로 확장한 **TranscriptFormer**는 3억 200만 활성 매개변수와 ESM-2 유전자 토큰을 입력받아 유전자 식별 정보와 0에서 절단된 포아송 분포(zero-truncated Poisson, ZT-Poisson)에 기반한 카운트를 각각 예측하는 서로 결합된 디코더 헤드를 갖춘 생성적 자기회귀(autoregressive) 종 간 파운데이션 모델입니다([Pearce et al. 2026, Science](https://doi.org/10.1126/science.aec8514)). 가장 넓은 체크포인트인 TF-Metazoa는 15억 3,000만 년의 진화사를 아우르는 12종 생물의 1억 1,200만 개 세포로 학습되었습니다(5종 1억 1,000만 세포의 TF-Exemplar와 인간 5,700만 세포의 TF-Sapiens 병행). 학습 과정에서 접하지 않은 종 벤치마크에서 평균 macro-F1은 TF-Metazoa가 0.778, TF-Exemplar가 0.770으로 UCE의 0.701을 앞섰고 3억 1,000만 년(310 Myr) 분기의 닭-포유류 전이에서도 TF-Exemplar가 0.448을 기록해 UCE의 0.251을 크게 웃돌았으며 원저자들은 TranscriptFormer가 제로샷 perturbation 예측에 특화되지 않았음을 명시했습니다. 두 단백질 임베딩 기반 아키텍처는 모두 본질적인 생물학적 사각지대를 공유합니다. 유전자 토큰이 단백질 코딩 ESM-2 임베딩에서 유래하므로 긴 비코딩 RNA(long non-coding RNA)와 단백질을 코딩하지 않는 기타 핵 내 전사산물은 입력 어휘에서 제외됩니다.

### 공간, 네트워크 특화 및 문헌 기반 아키텍처

해리 scRNA-seq를 넘어 네 가지 보완적 아키텍처가 단일세포 파운데이션 모델링을 조직 미세환경(tissue microenvironment), 유전자 간 조절 관계를 나타내는 gene regulatory network (GRN), 선형 어텐션 확장, 문헌 사전 지식으로 넓혔습니다. **Nicheformer**는 인간과 생쥐에서 조직을 해리하여 얻은 단일세포 5,710만 개(57.06M)와 MERFISH, Xenium, CosMx 및 *in situ* 시퀀싱에서 얻은 이미징 기반 spatial transcriptomics 세포 5,380만 개(53.83M)를 합친 SpatialCorpus-110M(총 1억 1,090만 개 세포)으로 4,930만(49.3M) 매개변수 트랜스포머를 공동 학습했습니다([Tejada-Lapuerta et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02814-z)). 각 세포는 20,310개 유전자 어휘에서 뽑은 1,500개 순위 토큰 앞에 명시적인 `<ASSAY>`, `<MODALITY>`, `<ORGANISM>` 맥락 토큰을 붙여 입력합니다. 공간 데이터를 전체 코퍼스의 약 1%(약 110만 개 세포)에 해당하는 규모만큼 추가하는 것이 그보다 세 배 많은 해리 단일세포 데이터를 추가하는 것보다 spatial niche(공간 미세환경)의 세포 구성 예측 과제에서 더 높은 성능을 보였으며 Nicheformer는 조직 미세환경 주석을 표준 해리 scRNA-seq 프로파일로 직접 전이할 수 있었습니다. GRN 추론을 겨냥한 scPRINT는 인간과 생쥐 세포 5,410만 개(scPRINT-2는 16종 생물 3억 5,000만 개 세포로 확장)로 사전학습하면서 잡음 제거, 병목(bottleneck), 온톨로지 레이블 목표 아래 ESM-2 단백질 임베딩, 유전체 좌표(genomic coordinates), MLP 발현 투영을 결합했습니다([Kalfon et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-58699-1)). 연구실 계산 예산 측면에서 중형 scPRINT 모델은 단일 NVIDIA A40 GPU에서 48시간 만에 학습되었으면서도 GENIE3보다 Omnipath 유전자 조절 관계를 67% 더 많이 복원했고(scGPT는 42%) 26개 세포 유형 전반에서 ENCODE 전사인자 enrichment 20%(scGPT는 0%)를 기록했습니다. 선형 어텐션 ERetNet 블록으로 단일세포 시퀀스 길이를 확장한 CellFM은 1억 230만 개 인간 세포에서 8억 매개변수를 사전학습했으며([Zeng et al. 2025, Nature Communications](https://doi.org/10.1038/s41467-025-59926-5)) GeneCompass는 인간과 생쥐 세포 1억 2,600만 개에 프로모터(promoter), co-expression, 유전자 패밀리(gene family), 조절 사전 지식을 결합해 학습했습니다([Yang et al. 2024, Cell Research](https://doi.org/10.1038/s41422-024-01034-y)). 필수적인 개념적 비교 기준을 제시한 **GenePT**는 단일세포 사전학습을 아예 건너뛰고 일반 텍스트 언어 모델로 유전자의 NCBI 텍스트 요약을 임베딩했습니다. 단순 로지스틱 회귀와 결합한 GenePT는 유전자 간 상호작용 예측에서 AUC 0.82를 달성해 scGPT와 Geneformer의 0.65에서 0.67을 앞섰으며 이는 큐레이션된 문헌 텍스트만으로도 상당한 유전자 기능 유사도가 이미 부호화되어 있음을 보여 줍니다([Chen & Zou 2024, Nature Biomedical Engineering](https://doi.org/10.1038/s41551-024-01284-6)). **표19-1**은 대표 모델 및 모델 버전 10개의 사전학습 코퍼스, 매개변수 수, 토큰화 설계 및 주요 운용 강점을 요약합니다.

**표 19-1. 단일세포 파운데이션 모델의 사전학습 규모, 토큰화 설계 및 주요 운용 강점.**

| 모델 | 연도 | 사전학습 코퍼스 | 매개변수 | 토큰화 및 문맥 | 주요 운용 강점 |
|---|---|---|---|---|---|
| scBERT | 2022 | 인간 세포 1.13M(209개 데이터셋) | ~7M(6L Performer) | 고정 >16,000 유전자; 200-d `gene2vec` + 구간화 카운트 | 전체 전사체 마스크드 주석 |
| Geneformer v1 | 2023 | 총 29.9M / 필터링 인간 27.4M | 10M(6L, 4H, 256-d) | 코퍼스 중앙값 순위 인코딩, 2,048 토큰, 평균 풀링 | 네트워크 생물학, *in silico* 토큰 삭제 |
| Geneformer v2 | 2026 | 인간 세포 103.9M(Genecorpus-104M) | 38M–316M(4-bit QLoRA / 8-bit) | 코퍼스 중앙값 순위, 4,096 토큰, `<CLS>`/`<EOS>` | 대규모 제로샷 유전자 과제, 종 간 파인튜닝 |
| scGPT | 2024 | 질환이 없는 인간 세포 33.0M | ~51M(12L FlashAttention) | 구간화 0이 아닌 카운트(상한 1,200), `<cls>`, GEP/GEPC | 다중 배치 전이, 질병 상태 변화, 지도 perturb-GEP |
| scFoundation | 2024 | 인간 scRNA-seq 세포 50.0M | 100M(비대칭 `xTrimoGene`) | 연속 스칼라 투영 + `T`/`S` 깊이 토큰, 19,264 유전자 | 단일모달 read depth 추정, 전유전자 임베딩 |
| UCE | 2026 | 세포 36.0M(8종) | >650M(33L) | ESM-2 15B 임베딩, 염색체별 표본추출 유전자 1,024개 | 제로샷 다종 세포 매핑(코딩 유전자) |
| TranscriptFormer | 2026 | 세포 112.0M(12종, 1.53B년) | 활성 302M | ESM-2 유전자 토큰 + 결합 유전자 / ZT-Poisson 헤드 | 원거리 종 간 전이(310 Myr 조류-포유류) |
| Nicheformer | 2025 | 110.9M(해리 57.1M + 공간 53.8M) | 49.3M | 1,500 순위 토큰 + `<ASSAY><MODALITY><ORGANISM>` | spatial niche 예측, 공간-scRNA 전이 |
| scPRINT | 2025 | 세포 54.1M(인간, 생쥐; v2: 350M) | 경량(단일 A40, 48시간) | ESM-2 + 유전체 위치 + MLP 발현 | 세포 유형 GRN 추론, 단일 GPU 사전학습 |
| CellFM | 2025 | 인간 세포 102.3M | 800M(ERetNet) | 선형 어텐션 전규모 유전자 발현 | 대규모 인간 표현 학습 |

**그림19-1**은 이 다섯 가지 토큰화 경로를 대비하고(**그림19-1a**) 인간 해리, 종 간, 공간 아틀라스 전반에서 검증된 사전학습 코퍼스 규모를 요약합니다(**그림19-1b**).

![단일세포 파운데이션 모델의 토큰화 패러다임과 사전학습 코퍼스 규모](../assets/figures/ch19_fig01_scfm_tokenization_scale.png)

**그림 19-1. 단일세포 파운데이션 모델의 토큰화 설계와 사전학습 코퍼스 규모.** (a) 하나의 희소 세포 카운트 벡터를 트랜스포머 표현으로 변환하는 다섯 가지 아키텍처 경로입니다. scBERT는 고정 16,000개 초과 유전자를 200차원 `gene2vec`과 구간화 발현 임베딩으로 매핑해 6층 Performer에 통과시킵니다. Geneformer v1(문맥 2,048, 평균 풀링)과 v2(문맥 4,096, `<CLS>`/`<EOS>`, 4-bit QLoRA 및 8-bit 양자화 적용 최대 316M 매개변수)는 코퍼스 중앙값 순위 인코딩을 적용합니다. scGPT는 상한 1,200개 유전자의 동일 빈도 구간화(equal-mass binning)를 적용한 0이 아닌 카운트를 `<cls>` 및 조건 토큰과 함께 생성적 GEP/GEPC 프롬프트로 학습된 12층 FlashAttention 트랜스포머에 입력합니다. scFoundation은 연속 스칼라 값 투영과 `T`/`S` read depth 토큰을 19,264개 유전자 전체를 다루는 비대칭 `xTrimoGene` 인코더-디코더(100M 매개변수)에 공급합니다. 종 간 및 공간 모델(UCE >650M, TranscriptFormer 302M, Nicheformer 49.3M)은 ESM-2 15B 단백질 임베딩 기반 유전자 표현(비코딩 RNA 사각지대 동반)이나 `<ASSAY><MODALITY><ORGANISM>` 맥락 토큰을 도입합니다. (b) 인간 해리, 종 간, 해리+공간 아틀라스 범위별로 묶은 검증된 사전학습 코퍼스 규모(백만 세포 단위)입니다. scBERT 1.13M, Geneformer v1 29.9M, scGPT 33.0M, UCE 36.0M(8종), scFoundation 50.0M, scPRINT 54.1M(2종), CellFM 102.3M(800M 매개변수), Geneformer v2 103.9M(316M 매개변수), Nicheformer 110.9M(해리 57.1M + 공간 53.8M), TranscriptFormer 112.0M(15억 3,000만 년에 걸친 12종) 순입니다.

> **[선택 심화: 수학]**
>
> *유전자 토큰에 대한 스케일링된 내적 셀프 어텐션*
>
> 행렬 `X`(크기 `N × d`)가 단일세포 안 *N*개 유전자의 *d*차원 토큰 임베딩을 저장한다고 합시다. 학습된 투영 행렬 `W_Q`, `W_K`, `W_V`는 `X`를 쿼리(query), 키(key), 값(value)으로 사상합니다.
>
> `Q = X × W_Q`, `K = X × W_K`, `V = X × W_V`
>
> 스케일링된 내적 어텐션(scaled dot-product attention)은 모든 유전자 쌍 `(i, j)`에 걸친 유전자 토큰 쌍 간 적합도를 동시에 계산합니다.
>
> `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`
>
> 단일 유전자 *i*가 유전자 *j*에 부여하는 정규화 가중치는 `α_ij = exp((Q_i · K_j) / √d_k) / Σ_m exp((Q_i · K_m) / √d_k)`이며 갱신된 맥락 반영 상태는 `Output_i = Σ_j α_ij × V_j`입니다. `√d_k`로 나누면 임베딩 차원이 커질 때 내적 크기가 과도하게 증가해 소프트맥스 기울기(gradient)가 포화되는 현상을 방지합니다.
>
> *복잡도 절충: FlashAttention 대 Performer*
>
> 정확한 어텐션은 `N × N` 쌍별 상호작용을 메모리에 명시적으로 생성합니다(`O(N²)` 연산). *N*이 약 1,200에서 4,096개 발현 유전자로 제한될 때(scGPT, Geneformer v1/v2) FlashAttention은 빠른 온칩 SRAM 타일 안에서 정확한 `softmax((Q × Kᵀ) / √d_k) × V`를 계산함으로써 GPU HBM에 전체 `N × N` 행렬을 저장하지 않습니다. *N*이 16,000개 유전자를 넘을 때(scBERT, scFoundation 디코더) Performer는 양의 무작위 특성(positive random features) `φ(·)`로 지수 커널(exponential kernel)을 근사해 `(φ(Q) × (φ(K)ᵀ × V))`를 선형 `O(N)` 시간과 메모리로 실행합니다. *CD3D*와 *CD3E* 사이 또는 *FOXP3*와 *IL2RA* 사이의 높은 어텐션은 사전학습 세포 전반에서 학습된 통계적 co-expression을 반영하며 perturbation 검증 전까지는 상관 신호로 남아 있습니다.

---

## 핵심 실증 벤치마크와 모델 작동 영역

### 제로샷 군집화, 공여자 비중복 주석 및 선형 기준 모델

사전학습 코퍼스가 백만 개에서 1억 개 이상의 세포로 확장되면서 독립 벤치마크들은 표준 종 내 과제에서 사전학습 단일세포 트랜스포머가 단순한 고전 및 정형 데이터 기반 방법을 넘어서지 못하는 경우가 흔하다는 사실을 밝혀냈습니다. 12,000개에서 483,000개 세포 규모의 인간 조직 데이터셋 5개에서 평균 실루엣 너비(average silhouette width, ASW)를 비교한 결과 동결(frozen) Geneformer(0.38–0.52)와 동결 scGPT(중앙값 0.53)는 생물학적 보존(AvgBIO)과 배치 통합(batch integration) 모두에서 단순 highly variable gene 선택, Harmony, scVI(중앙값 0.54)에 뒤처졌습니다([Kedzierska et al. 2025, Genome Biology](https://doi.org/10.1186/s13059-025-03574-x)). 동결 scGPT가 고전 기준 모델을 앞선 벤치마크는 다섯 개 중 하나(PBMC 12k, AvgBIO 0.77)뿐이었고 Geneformer는 임베딩 안에 원시 카운트보다 더 큰 배치 분산이 남아 배치 혼합(batch mixing) 최하위를 기록했습니다. 같은 제로샷 평가에서 더 큰 3,300만(33M) 세포 scGPT-human 모델은 조직이 일치하는 1,030만(10.3M) 세포 scGPT-blood 체크포인트보다 오히려 약간 낮은 성능을 보였습니다. 5,052명 공여자와 164개 세부 세포 유형에 걸친 2,220만 개 세포에 대해 학습 및 평가 데이터 간 공여자가 중복되지 않는 분할(donor-disjoint split)로 지도 주석을 확장한 연구에서는 인간 아틀라스에 직접 지도 학습된 특성별 어텐션을 사용하는 정형 데이터 신경망인 **scTab**이 온톨로지 보정 macro-F1(ontology-corrected macro-F1)에서 뚜렷한 순위를 제시했습니다([Fischer et al. 2024, Nature Communications](https://doi.org/10.1038/s41467-024-51059-5); **그림19-2a**). 지도 정형 데이터 및 선형 모델이 벤치마크를 선도하여 scTab(0.830), XGBoost(0.813), 다층 퍼셉트론(multilayer perceptron, 0.797), 최적화 선형 로지스틱 회귀(0.785)가 모두 파인튜닝 scGPT(0.749), CellTypist(0.730), 제로샷 scGPT(0.730)를 앞섰습니다. 더 작은 참조 데이터셋의 통제 ablation 실험도 같은 양상을 확인했습니다. L1 로지스틱 회귀는 Zheng68K PBMC에서 scBERT를 앞섰고(정확도 0.811 대 0.766, F1 0.707 대 0.675, 사전학습 생략 시 0.758, *p* = 0.34) Tumor Myeloid(정확도 0.683 대 0.627)에서도 scGPT를 앞섰으며 Pancreas 데이터셋에서도 정확도는 L1 로지스틱 회귀가 더 높았으나(0.973 대 0.965) F1에서는 scGPT가 더 높은 값을 보였습니다(0.748 대 0.718; Boiarsky et al. 2023). 따라서 주석이 잘 갖춰진 종 내 단일세포 데이터셋에서는 정칙화 선형 모델, 주성분 분석(principal component analysis, PCA), 그래디언트 부스팅 트리(gradient-boosted tree), scVI가 필수 기준 모델(baseline) 비교 대상으로 남습니다.

### 가산 기준 모델과 평균 기준 모델 대비 perturbation 예측의 한계

유전적 perturbation 예측에 대한 독립적인 검증은 아키텍처 복잡도와 실증 정확도 사이의 격차가 훨씬 더 크다는 점을 드러냈습니다. Norman 이중 perturbation과 Adamson 및 Replogle 단일 유전자 CRISPRi 스크리닝에서 7개 딥러닝(deep learning) perturbation 및 파운데이션 아키텍처(scGPT, scFoundation, GEARS, CPA, Geneformer, scBERT, UCE) 중 학습 데이터에서 제외해 평가용으로 남겨 둔 이중 perturbation 조건(held-out double perturbations)에서는 7개 모델 중 어느 것도 단순 가산 기준 모델(additive baseline)을 능가하지 못했습니다(7개 중 0개; [Ahlmann-Eltze et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02772-6)). false discovery rate (FDR, 발견된 결과 중 거짓 발견이 차지하는 비율의 기댓값) 5% 기준으로 검정한 5,035개 유전자 쌍 중 완충 작용(buffering)은 2.3%, 상위성 시너지(epistatic synergy)는 0.6%에 불과했으며 유전적 상호작용에 따른 추가 효과가 없다고 가정하는 기준 모델(no-change interaction baseline)을 능가한 딥러닝 모델은 7개 중 0개였고 학습 과정에서 접하지 않은 단일 perturbation에서도 선형 또는 평균 기준 모델(mean baseline)을 일관되게 앞서지 못했습니다. 반대로 Replogle perturbation 프로파일로 직접 사전학습한 perturbation 임베딩을 입력받은 단순 선형 회귀 모델이 모든 심층 트랜스포머 디코더를 앞섰습니다. 이러한 선형 모델의 우위는 관측 아틀라스 규모를 넘어 perturbation 예측에 필요한 인과 신호가 실험적 개입 측정에서 비롯됨을 시사합니다. Adamson, Norman, Replogle K562, Replogle RPE1에 걸쳐 Pearson Δ 상관관계(Pearson Δ correlation)를 측정한 4개 데이터셋 Perturb-seq 벤치마크도 같은 한계를 확인했습니다([Csendes et al. 2025, BMC Genomics](https://doi.org/10.1186/s12864-025-11600-2); **그림19-2c**). 네 데이터셋 모두에서 단순 Train Mean 기준 모델(0.711, 0.557, 0.373, 0.628)이 scGPT(0.641, 0.554, 0.327, 0.596)와 scFoundation(0.552, 0.459, 0.269, 0.471)을 모두 앞섰습니다. Gene Ontology 특성을 입력으로 사용하는 Random Forest를 통해 생물학적 도메인 사전 지식을 반영하면(0.739, 0.586, 0.480, 0.648) 네 코호트 모두에서 Train Mean 기준 모델과 평가된 모든 단일세포 파운데이션 모델을 앞질렀습니다. 결국 관측 co-expression 사전학습은 perturbation을 가하지 않은 세포에서 함께 변하는 유전자를 트랜스포머에 가르칠 뿐 명시적 perturbation 코퍼스가 결합되지 않으면 방향성 있는 하위 연쇄 반응에는 맹목적입니다.

<iframe src="../assets/interactive/ch19-perturbation-explorer.html" title="in silico 유전자 토큰 삭제와 억제 인터랙티브 탐색기" loading="lazy" style="display:block;width:100%;height:684px;margin:1.5em 0 1em;border:0">

![Geneformer 토큰 삭제와 순위 조정이 순위 유전자 목록, 예측된 regulon 변화 및 임베딩 벡터에 미치는 영향을 보여 주는 인터랙티브 탐색기](../assets/interactive/ch19-perturbation-explorer.png)

</iframe>

핵심 조절인자(master regulator; *FOXP3*, *TP53*, *MYC*, *GATA1*, *PAX5*) 전반에서 해당 유전자 토큰을 완전히 삭제하는 것은 knockout을 모사하고 해당 유전자의 순위를 하위 25% 구간으로 낮추는 조작(lower-quartile rank demotion)은 부분 억제(partial inhibition)를 모사합니다. 두 연산 모두 perturbation을 이산 시퀀스 편집으로 부호화하며 그 결과 나타나는 코사인 임베딩 변화는 후보 regulon 가설의 우선순위를 매깁니다. 이러한 출력은 반드시 Perturb-seq 평균 기준 모델에 대비해 검증하고 실험적으로 확인해야 합니다.

### 파운데이션 모델의 이점이 검증된 작동 영역

세밀한 벤치마킹은 홍보성 주장과 사전학습 단일세포 모델이 선형 및 고전 파이프라인을 넘어 검증된 이점을 제공하는 구체적 생물학적 영역을 갈라냅니다. 첫째, 다발성 경화증(Multiple Sclerosis) 뇌 코호트처럼 강한 질병 분포 이동 아래에서는 파인튜닝 scGPT가 정확도 0.859(F1 0.720)를 기록해 L1 로지스틱 회귀의 정확도 0.812(F1 0.642)를 앞섰습니다. 따라서 병리 변화가 표준 마커 발현을 흔드는 상황에서는 광범위한 다조직 사전학습이 분류기 경계(classifier boundary)를 안정화할 수 있습니다(Boiarsky et al. 2023). 둘째, 종 간 전이는 대형 사전학습 세포 트랜스포머의 가장 분명한 실증적 성과입니다. 공개 데이터 정면 비교 검증([Cupaioli & Merelli 2026, bioRxiv](https://doi.org/10.64898/2026.11.03.763968))에서 종 내 Tabula Muris 폐 주석은 표준 PCA가 정확도 0.945(F1 0.844)로 평가된 모든 파운데이션 모델(0.839–0.902)을 앞섰지만 인간-생쥐 간 종 간 전이에서는 Nicheformer(0.980)와 Geneformer v2(0.914)가 CellTypist(0.684)를 압도했습니다(**그림19-2b**). 셋째, 단백질 임베딩 기반 종 간 모델은 유전자명 사전이 작동하지 않는 진화적으로 멀리 떨어진 종 간 분기까지 전이를 확장합니다. 학습 과정에서 접하지 않은 척추동물 및 무척추동물 종에서 TF-Metazoa(0.778)와 TF-Exemplar(0.770)가 UCE(0.701)를 앞섰고 닭에서 포유류로 이어지는 3억 1,000만 년(310 Myr) 분기 전이에서도 TF-Exemplar가 macro-F1 0.448을 기록해 UCE의 0.251을 크게 앞섰습니다(Pearce et al. 2026). 넷째, 모달리티에 맞춘 사전학습은 단순 규모 확장을 능가합니다. Nicheformer의 공간+해리 코퍼스는 공간 미세환경 레이블을 해리 scRNA-seq로 전이하고 scPRINT의 네트워크 특화 학습은 Omnipath와 ENCODE 조절 벤치마크에서 GENIE3와 scGPT를 모두 앞섭니다(Tejada-Lapuerta et al. 2025; Kalfon et al. 2025). 따라서 종 간 매핑, 질병 분포 변화, 공간 데이터와 해리 단일세포 데이터 간 정보 전이, 네트워크 추론처럼 모델의 귀납적 편향(inductive bias)을 실제 적용 환경과 분석 과제에 맞추는 전략이 PCA나 선형 분류기를 무작정 트랜스포머로 대체하는 것보다 일관되게 우수합니다(**그림19-2**).

![선형, 정형 데이터 및 perturbation 기준 모델 대비 단일세포 파운데이션 모델의 실증 벤치마크](../assets/figures/ch19_fig02_scfm_critical_benchmarks.png)

**그림 19-2. 선형, 정형 데이터 및 perturbation 기준 모델 대비 단일세포 파운데이션 모델의 실증 벤치마크.** (a) 왼쪽: 22.2M 세포 공여자 비중복 분할 scTab 다조직 아틀라스(164개 세부 세포 유형; Fischer et al. 2024)의 온톨로지 보정 macro-F1으로 지도 scTab(0.830), XGBoost(0.813), MLP(0.797), 최적화 선형 로지스틱 회귀(0.785)가 파인튜닝 scGPT(0.749), CellTypist(0.730), 제로샷 scGPT(0.730)를 앞섭니다. 오른쪽: L1 로지스틱 회귀와 파운데이션 모델의 테스트 정확도 비교(Boiarsky et al. 2023)로 Zheng68K PBMC(0.811 대 scBERT 0.766 및 비사전학습 0.758), Pancreas(0.973 대 scGPT 0.965), Tumor Myeloid(0.683 대 scGPT 0.627), 다발성 경화증 질병 분포 이동(0.812 대 scGPT 0.859)을 보여 줍니다. (b) 왼쪽: 학습 과정에서 접하지 않은 종 평균 macro-F1(TF-Metazoa 0.778, TF-Exemplar 0.770, UCE 0.701)과 3억 1,000만 년(310 Myr) 닭-포유류 전이(TF-Exemplar 0.448 대 UCE 0.251; Pearce et al. 2026)입니다. 오른쪽: 종 내 Tabula Muris 폐 정확도(PCA 0.945 대 scFM 0.839–0.902)와 인간-생쥐 전이 정확도(Nicheformer 0.980, Geneformer v2 0.914 대 CellTypist 0.684; Cupaioli & Merelli 2026)를 대비합니다. (c) Adamson, Norman, Replogle K562, Replogle RPE1에 대한 Perturb-seq Pearson Δ 상관관계(Csendes et al. 2025)로 Gene Ontology 특성을 입력으로 사용하는 Random Forest(0.739, 0.586, 0.480, 0.648)와 Train Mean 기준 모델(0.711, 0.557, 0.373, 0.628)이 scGPT(0.641, 0.554, 0.327, 0.596)와 scFoundation(0.552, 0.459, 0.269, 0.471)을 앞섭니다. 이는 Norman 이중 perturbation에서 가산 기준 모델을, 5% FDR 기준 5,035개 유전자 상호작용에서 무변화 상호작용 기준 모델을 앞선 딥러닝 모델이 0/7개였던 결과와 일치합니다(Ahlmann-Eltze et al. 2025).

---

## 파인튜닝, 세포 및 유전자 임베딩, 체계적인 하이퍼파라미터 최적화

### 전이 학습 파이프라인, 양자화 및 하이퍼파라미터 민감도

사전학습된 단일세포 파운데이션 모델을 연구실 데이터셋에 적응시킬 때는 체계적인 절차를 따라야 합니다. 입력 전처리(input preprocessing)를 체크포인트의 토큰화 규칙(Geneformer의 코퍼스 중앙값 순위 인코딩, scGPT의 동일 빈도 구간화, scFoundation의 총 UMI 토큰 결합 연속 카운트, UCE와 TranscriptFormer의 ESM-2 단백질 매핑)에 맞추고 공여자 비중복 검증 분할에서 제로샷 임베딩을 고전 기준 모델과 비교한 뒤 제로샷 표현이 부족할 때만 지도 파인튜닝을 수행합니다. 파인튜닝에 필요한 표본 크기는 세포 유형 세분화 수준과 프로토콜 차이 정도에 따라 수백 개에서 수백만 개 레이블 세포까지 폭넓게 달라집니다([Baek et al. 2025, Experimental & Molecular Medicine](https://doi.org/10.1038/s12276-025-01547-5)). 특히 Geneformer 프로토콜은 기본값이나 보편적 최적 하이퍼파라미터는 존재하지 않는다고 분명히 경고합니다. 모든 후속 응용에는 체계적인 하이퍼파라미터 조율(hyperparameter tuning)이 필수이며 Geneformer v2에 대한 일반 Hugging Face 기본 설정은 명시적으로 권장되지 않고 실행 시 경고를 출력합니다(Zhang et al. 2026). 독립 ablation 실험도 이 경고를 뒷받침해 scBERT 파인튜닝 중 배치 크기와 무작위 시드에 따라 정확도가 크게 요동친다는 점을 보고했습니다(Boiarsky et al. 2023). 파인튜닝 학습률(learning rate)은 과제 기울기가 광범위한 전사 구조를 지우지 않으면서 사전학습 표현을 조정하도록 통상 사전학습 학습률(10⁻³에서 10⁻⁴ 부근)보다 수십 배에서 수백 배 낮게(주로 10⁻⁵에서 10⁻⁶ 범위 탐색) 조율합니다. 소규모 코호트에서는 하위 트랜스포머 블록을 동결하거나 4-bit QLoRA 어댑터(adapter)를 붙여 학습 가능 매개변수를 제한하며 Geneformer v2의 8-bit 양자화 추론은 full precision 임베딩과의 상관계수를 *r* > 0.99로 유지하면서 메모리를 47%, 실행 시간을 67% 줄입니다(Chen et al. 2026). 계산 자원 규모도 분야 내에서 크게 다릅니다. 수십억 매개변수 perturbation 트랜스포머는 128-GPU 클러스터에서 학습되지만 중형 scPRINT는 단일 NVIDIA A40 GPU에서 48시간 만에 5,410만 개 세포를 학습했습니다(Kalfon et al. 2025). 하이퍼파라미터 조율, 공여자 비중복 분할, 자원 예산 배분을 핵심 실험 선택으로 다루어야 여러 연구실에서 재현 가능한 파인튜닝이 이루어집니다.

### 세포, 유전자 및 종 간 임베딩 기하학

세포 하나를 사전학습 트랜스포머에 통과시키면 그 전사 상태를 256에서 1,280차원으로 요약하는 고정 길이 벡터(Geneformer v1에서는 유전자 토큰 전체의 평균 풀링으로 추출하고 Geneformer v2, scGPT, UCE에서는 전용 `<CLS>` 또는 `<cls>` 토큰에서 읽음)가 산출됩니다. 세포 계통이나 활성화 상태를 공유하는 세포들은 이 임베딩 공간의 인접 영역에 모이므로 2차원 UMAP 투영과 최근접 이웃(nearest neighbor) 탐색으로 희귀 아집단이나 전이 상태를 찾아낼 수 있습니다. 그러나 UMAP 도표가 시각적으로 깔끔해 보인다는 사실만으로 생물학적 우월성이 입증되지는 않습니다. 독립적인 검증에서 동결 파운데이션 모델 임베딩이 Harmony나 scVI보다 더 강한 배치 분산을 유지하는 경우가 확인되었기 때문에 시각 도표에는 항상 정량적인 실루엣 점수와 배치 혼합 점수가 따라야 합니다(Kedzierska et al. 2025). 세포 벡터와 함께 트랜스포머 토큰 표와 맥락 반영 은닉 상태는 최근접 이웃끼리 공조절 경로, 세포주기 조절 기작, 세포 계통 전사인자를 묶는 유전자 임베딩을 제공합니다. 기능이 밝혀지지 않은 개방 해독틀(open reading frame, ORF)의 이웃을 조회하면 후보 경로 역할을 제안할 수 있지만 유전자 간 상호작용에서 AUC 0.82를 보인 GenePT 같은 문헌 기반 임베딩은 발현 사전학습이 큐레이션된 유전자 설명 이상의 정보를 실제로 더했는지 점검하는 냉정한 비교 기준 역할을 합니다(Chen & Zou 2024). 공유 ESM-2 단백질 표현(UCE 및 TranscriptFormer)이나 ortholog 어휘(Geneformer v2 및 Nicheformer)로 학습된 다종 모델에서 임베딩은 인간, 생쥐, 조류, 무척추동물에 걸쳐 상동 세포 유형(homologous cell type)을 매핑합니다. 종 간 임베딩 매핑은 단백질 코딩 어휘에 내재된 비코딩 RNA 사각지대를 감안하면서도 실험 모델 생물에서 발굴한 후보 바이오마커나 세포 상태를 인간 조직으로 전이할 수 있게 해 줍니다. 임베딩 기하학(embedding geometry)을 고전적 마커 검증과 결합하면 생물학적 해석이 실제 전사 프로그램을 충실히 따르도록 뒷받침할 수 있습니다.

---

## 적용 분석: 제2형 당뇨병에서의 스트레스성 췌장 베타세포 상태

환자 코호트마다 인슐린 분비 편차와 공여자 췌도별 고유한 세포 스트레스 표현형이 나타나는 제2형 당뇨병(type 2 diabetes)에서 췌장 베타세포 이질성을 탐구하는 다중 공여자 단일세포 분석을 떠올려 봅시다. 엄밀한 워크플로는 먼저 공여자를 학습 분할과 학습에서 제외한 검증 분할로 나누고 파운데이션 모델을 호출하기 전에 고전 기준 모델(highly variable gene PCA, Harmony 또는 scVI 배치 통합, L1 로지스틱 회귀)을 실행해 기준 군집 분리도와 공여자 수준 배치 혼합을 확립하는 데서 시작합니다. 다음으로 분석가는 주석이 달린 정상 기준 베타세포에 대해 공여자 층화(donor stratification) 하이퍼파라미터 조율을 거쳐 사전학습 체크포인트(scGPT 또는 Geneformer v2 등)를 적응시켜 스트레스를 받지 않은 내분비 상태의 기준 표현을 구축합니다. 환자 유래 베타세포가 정상 기준 다양체(manifold)로부터 잠재 공간(latent space)에서 얼마나 떨어져 있는지 점수화하면 후보 perturbation 세포가 부각되며 이 이탈을 같은 코호트에서 scVI가 식별한 군집과 직접 비교할 수 있습니다. 정상 기준 상태에서 크게 벗어난 세포들을 다시 군집화하고 differential gene expression(차등 유전자 발현) 분석을 통해 확인된 유전자들을 표준 마커와 대조하면 뚜렷한 생물학적 프로그램들이 구분됩니다. 즉 *ATF4*와 *DDIT3*의 발현으로 특징지어지는 소포체 스트레스(endoplasmic reticulum stress) signature, *IL1B*와 *TNF*의 발현으로 특징지어지는 염증 반응(inflammatory response), *INS* 발현 감소와 *FOS* 및 *JUN* 발현 증가를 동반하는 탈분화(dedifferentiation) 상태로의 변화, *CDKN2A*와 *CDKN1A*의 발현으로 특징지어지는 세포 노화 상태(cellular senescence)가 구분됩니다. 각 스트레스 하위 상태의 공여자별 비율을 집계하고 개별 세포가 아니라 공여자(세포 유형 및 상태별 집계)를 생물학적 반복 단위(biological replicate)로 취급하는 pseudobulk 기반 발현 차이 검정을 실행하면 탈분화나 소포체 스트레스가 개인 간 임상 혈당 지표(clinical glycemic measure)와 상관관계를 맺는지 판정할 수 있습니다. 파인튜닝 트랜스포머와 고전 기준 모델 양쪽에서 이러한 하위 상태를 비교하면 후보 상태가 배치 artifact나 모델 특이적 환각(hallucination)이 아니라 실제 공여자 생물학을 반영하는지 점검할 수 있습니다. 췌도 조직에서의 공간적 염색 분석, chromatin accessibility 분석, 사람의 일차 췌도에서 PERK 및 염증 신호 전달 경로를 표적으로 하는 perturbation 실험 등 독립적인 실험 방법을 통한 검증(orthogonal validation)을 거친 뒤에야 계산적으로 도출된 하위 상태가 치료 층화(therapeutic stratification) 가설의 근거가 될 수 있습니다.

---

## 생물학적 한계, 기술적 제약 및 활용 지침

### 근본적인 생물학적 및 해석 가능성 한계

코퍼스 규모와 무관하게 네 가지 구조적 한계가 현재 단일세포 파운데이션 모델을 제약합니다. 첫째, 관측 세포 아틀라스에 대한 자기지도 사전학습은 인과 방향을 식별하지 못한 채 통계적 co-expression 상관관계만 포착합니다. 수백만 개 세포에서 함께 증가하는 두 전사산물은 한쪽이 다른 쪽을 조절하지 않아도 공통 상위 조절자를 공유할 수 있으며 이는 제로샷 및 관측 전용 모델이 Perturb-seq 벤치마크에서 가산 또는 평균 기준 모델을 넘지 못하는 이유를 설명합니다(Ahlmann-Eltze et al. 2025; Csendes et al. 2025). 둘째, 코퍼스 불균형으로 모델 용량이 풍부한 조직과 표준 세포 계통에 집중되어 초희귀 세포 상태는 충분히 반영되지 못하며 단백질 임베딩 기반 종 간 아키텍처는 신경세포와 면역세포의 핵에서 조절 기능을 수행하는 비코딩 RNA를 배제합니다. 셋째, 표준 해리 scRNA-seq 행렬은 조직 해리 이후 특정 시점의 세포 상태만을 정적으로 포착하므로 물리적 미세환경 접촉, 세포 간 리간드-수용체 근접성(ligand–receptor proximity), 스플라이싱되지 않은 RNA 동역학, 빠른 신호 전이를 모두 버립니다. Nicheformer 같은 공간 하이브리드가 이웃 맥락을 복원하기 시작했고 20장에서 다루는 시간 경과에 따른 perturbation 반응 모델과 기전 기반 모델(mechanistic model)이 상태 전이를 직접 겨냥합니다. 넷째, 깊은 멀티헤드 트랜스포머 내부의 어텐션 가중치는 잔차 층(residual layer)을 거치며 특성을 뒤섞고 진정한 전사인자 모듈과 함께 시퀀싱 깊이, 공여자 배치, housekeeping gene도 추적할 수 있으므로 기전적 해석 가능성(mechanistic interpretability)은 여전히 부분적입니다. 어텐션 히트맵과 잠재 공간에서의 perturbation 변화를 생화학적 증명이 아니라 CRISPR, 화학 perturbation, 독립적인 실험 방법을 통한 검증(orthogonal validation)을 거쳐야 하는 반증 가능 가설(falsifiable hypothesis)로 대우해야 상관관계 출력을 과대 해석하는 오류를 막을 수 있습니다.

### 모델 선택 지침과 형평성 고려 사항

2023년부터 2026년까지 축적된 실증 근거는 단일세포 파운데이션 모델에 대해 명확한 기준 모델 우선(baseline-first) 선택 워크플로를 뒷받침합니다. 특성이 잘 알려진 인간이나 생쥐 조직에서의 일상적인 종 내 세포 유형 주석, 군집화, 배치 통합에서는 빠르고 투명한 고전 및 정형 데이터 기준 모델(PCA, Harmony, scVI, L1 로지스틱 회귀, XGBoost 또는 scTab)로 출발해야 합니다. 이러한 고전 및 정형 데이터 모델은 공여자 비중복 벤치마크에서 제로샷 및 파인튜닝 트랜스포머와 동등하거나 더 높은 성능을 훨씬 적은 계산 비용으로 달성합니다(Kedzierska et al. 2025; Fischer et al. 2024; Boiarsky et al. 2023). 사전학습 단일세포 파운데이션 모델은 실증적 이점이 검증된 영역에 선별적으로 도입하는 것이 타당합니다. 즉 포유류 간 또는 먼 척추동물 간의 종 간 주석 전이(Nicheformer, Geneformer v2, UCE, TranscriptFormer), 파인튜닝 트랜스포머가 경계를 안정화하는 심한 질병 또는 프로토콜 분포 이동(scGPT), spatial niche 주석의 해리 scRNA-seq 전이(Nicheformer), 세포 유형 특이적 조절 네트워크 추론(scPRINT)이 그 대상입니다. perturbation 반응 모델링에서는 항상 딥러닝 모델을 Train Mean, 가산 조합, 유전자 특성 Random Forest 기준 모델과 비교 평가하고 대응되는 실험적 개입 스크리닝으로 학습된 모델을 우선해야 합니다. 잡음이 섞인 참조 온톨로지는 지도 파인튜닝을 통해 그대로 전파되므로 데이터 큐레이션과 레이블 품질 관리는 모든 단계를 제약합니다. 윤리적인 모델 활용에서는 genetic ancestry(유전적 조상 배경) 편향(ancestry bias)도 직면해야 합니다. 공개 인간 단일세포 코퍼스는 유럽계 ancestry 공여자에 크게 치우쳐 있어 질병 상태 임베딩과 바이오마커 분류기가 전 세계 인구에 불균등하게 일반화(generalization)될 위험이 문서화되어 있습니다. 단일세포 파운데이션 모델은 현재 연구 가설 및 후보 발굴 도구로 기능하며 임상 진단 활용에 앞서 다양한 ancestry 집단을 포함한 외부 검증, 전향적 임상 평가(prospective clinical evaluation), 공식 규제 심사가 필수적입니다.

scBERT의 고정 전체 전사체 Performer 시퀀스와 Geneformer v1/v2의 코퍼스 중앙값 순위에서 scGPT의 구간화 생성 프롬프트, scFoundation의 연속 read depth 인식 오토인코딩, UCE, TranscriptFormer, Nicheformer의 단백질 임베딩 기반 및 공간 토큰에 이르기까지 어떤 토큰화 패러다임에서도 코퍼스 규모만으로 원칙적인 기준 모델이나 인과 데이터를 대신할 수 없습니다. 고전적인 선형, 정형 데이터, perturbation 평균 비교 기준은 여전히 종 내 주석과 Perturb-seq 예측의 기준축을 이루는 반면 사전학습 세포 트랜스포머는 과제별 하이퍼파라미터 조율과 공여자 비중복 검증이 뒷받침될 때 종 간 전이, 질병 분포 이동, spatial niche 정보 전이, 네트워크 복원에서 검증된 이점을 제공합니다. 정적인 단일세포 스냅샷을 넘어 유전적 및 화학적 개입 아래에서의 인과적이고 다층적인 세포 동역학을 예측하는 과제는 20장의 전세포 모델(whole-cell model)과 AI 가상세포(AI virtual cell)로 이어집니다.
