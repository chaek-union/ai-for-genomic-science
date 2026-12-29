# 17장. 생성형 유전체 모델, 벤치마크와 평가 신뢰성

2024년과 2026년 사이에 유전체 파운데이션 모델링은 빠르게 확장되었습니다. 14장의 인코더와 진화 정렬 모델, 15장의 U-Net 하이브리드, 16장의 Mb 규모 상태 공간 모델 및 멀티 하이브리드 백본에 이어 새로운 디코더 전용 생성형 모델과 인간 pangenome 아키텍처가 잇따라 등장하며 겹치는 벤치마크에서 최고 점수를 내세우고 있습니다. 희귀 비코딩 변이(non-coding variant)를 우선순위화하거나 염색질 효과를 예측하거나 인핸서를 설계하려는 생물학자가 어떤 도구를 신뢰할지 고를 때 경쟁적인 최고 기록 뒤에는 세 가지 근본 질문이 가려져 있습니다. 첫째, 자연 DNA의 특성을 재현하는 진핵생물 DNA를 생성하는 일은 자연 서열 구간을 분류하는 것보다 훨씬 어렵습니다. 자기회귀 샘플링 과정에서 서열이 균질화되지 않도록 하면서 kb 규모에 걸쳐 반복 서열, non-B DNA 구조 및 motif 군집을 모두 보존해야 하기 때문입니다. 둘째, 패러다임 간 비교 평가는 모든 분석 과제를 석권하는 단일 아키텍처가 없음을 보여 줍니다. 진화적 정렬 모델, 생성형 언어 모델, 사후 학습된 U-Net 하이브리드, 소형 특화 모델이 서로 상보적인 영역을 차지합니다. 셋째, 신뢰성 검증 연구는 발표된 점수 향상이 진정한 생물학적 일반화가 아니라 분할 경계를 넘는 상동 복제 서열, 인위적으로 생성한 negative sample, genome 위치 기반 shortcut(목표 생물학적 규칙 대신 예측에 이용하는 손쉬운 대리 정보), pooling이나 dataloader 설정에서 비롯된 artifact(인위적 왜곡), 분포 이동 하의 미보정 확률에서 비롯될 수 있음을 밝혔습니다. 4부를 마무리하는 이 장에서는 생성형 및 pangenome 모델을 조망하고 제약 없는 생성의 한계와 유도 설계를 살피며 패러다임 간 벤치마크를 대조하고 네 가지 평가 신뢰성 위협을 해부한 뒤 정적 DNA 모델링에서 5부의 단일세포 생물학으로 넘어가는 선택 및 검증 지침을 제시합니다.

---

## 적용 영역과 생성형 유전체 언어 모델

개별 생성형 모델을 비교하기 전에 4부 모델 생태계를 생물학적 적용 영역별로 정리해 두면 전체 구조가 한눈에 들어옵니다(**그림17-1**). SNV(single-nucleotide variant), 삽입 및 결실(indel), 스플라이스 접합부(splice junction), chromatin accessibility, 3차원 접촉, *de novo* 인핸서 설계에 걸친 벤치마크는 현대 모델을 3단계 작업 흐름 속 네 가지 영역으로 나눕니다(**표17-2**). 진화적 multiple sequence alignment(MSA) 및 검색 기반(retrieval) 모델(14장의 GPN-MSA, GPN-Star, RAGenome)은 정화 선택(purifying selection)을 포착해 멘델 유전 질환의 비코딩 SNV 우선순위화를 뒷받침합니다. 비지도 causal 및 생성형 유전체 언어 모델(genomic language model, gLM)은 고정 마스크 없이 가변 길이 allele의 전체 서열 우도를 평가하므로 indel 점수화와 유도 서열 설계에 강점을 보입니다. 다중 해상도 U-Net과 지도학습 기반 서열-기능 예측(sequence-to-function) 하이브리드(10장과 15장의 Enformer, Borzoi, AlphaGenome, NTv3-post)는 세포 유형 특이적 후성유전체와 전사 및 3차원 접촉 트랙을 예측합니다. 반면 국소 영역에 대한 고밀도 지도학습 데이터가 확보된 과제에서는 소형 특화 모델(ChromBPNet, SpliceAI, Pangolin, Puffin-D, Akita)이 여전히 독보적인 정확도를 유지합니다(**그림17-1**).

![작은 과제 그림 여섯 개 아래에 모델 무리 네 개의 크고 작은 점을 놓은 격자](../assets/figures/ch17_fig01_which_model_for_which_task.png)

**그림 17-1. 모든 과제에서 가장 좋을 수는 없는 모델 무리.** 가로줄은 모델의 무리이고 위에서부터 종 사이의 정렬, 생성형 언어 모델, 여러 실험 자료로 학습한 U-Net, 한 가지 실험 자료에 특화한 모델입니다. 세로줄은 과제이고 왼쪽부터 염기 하나의 변화, indel, 스플라이스 부위, 열린 염색질, 3차원 접촉, 새 인핸서입니다. 큰 점은 이 장에서 인용한 연구에서 가장 좋은 결과입니다. 작은 점은 과제를 해내지만 다른 무리에 뒤지는 경우입니다. 아주 작은 점은 이 장에서 인용한 결과가 없다는 뜻입니다. 자료: [Benegas et al. 2025c](https://doi.org/10.1101/2025.02.11.637758), [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5), [Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4), [Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427).

최신 생성형 DNA 모델은 왼쪽에서 오른쪽으로 다음 토큰을 예측하는 **causal language modeling**(CLM)을 사용하지만 토큰화, 문맥 압축, 학습 코퍼스 구성에서 크게 갈립니다(**표17-1**). **Omni-DNA**([Li et al. 2025b](https://doi.org/10.48550/arxiv.2502.03499))는 4,096개 토큰 어휘(vocabulary)를 사용하는 바이트 쌍 인코딩(byte-pair encoding, BPE)과 RoPE를 적용한 OLMo 계열 디코더를 매개변수 20M에서 1B까지 확장해 중복을 제거한 약 300억 염기 기반의 다종 3,000억 뉴클레오타이드로 사전학습했습니다. 분류 과제와 이산화된 실험 트랙(discretized track) 및 기능 설명 문장을 통합 프롬프트 토큰 서열로 변환함으로써 Omni-DNA(1B)는 18개 과제로 이루어진 Nucleotide Transformer(NT) 벤치마크에서 평균 0.767(116M은 0.755)을 기록했고 다중 과제 히스톤 변형 정확도를 단일 과제 미세 조정의 0.694에서 0.739로 끌어올렸습니다([Li et al. 2025b](https://doi.org/10.48550/arxiv.2502.03499)).

2026년에 공개된 동료 심사 전 논문 두 편은 한 토큰에 염기를 여러 개 담으면서도 염기별 정보를 학습하는 방법을 제시했습니다. **GENERator-v2**([Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015))는 두 가지 기법을 결합해 비중첩 6-mer 기반의 1B 및 3B causal 트랜스포머를 최대 98 kb(16,384 토큰)까지 학습합니다. **분해형 염기 수준 지도학습**(factorized nucleotide-level supervision, FNS)은 4,096가지 6-mer의 확률을 각 위치의 염기별로 합산하여 주변확률(marginal probability)을 계산함으로써(**그림17-2a**) 6배 토큰 압축을 유지하면서도 단일 염기 해상도를 되찾으며 **유전자 중심 압축**(gene-centric compression, GCP)은 주석이 달린 RefSeq 유전자와 조절 구간을 유전자 순서를 유지한 채 진핵생물 기준 약 1:5 비율로 압축 연결합니다. 제로샷 ClinVar 변이 평가에서 GENERator-v2-3B는 AUPRC 0.942에 도달해 매개변수가 두 배가 넘는 단일 염기 모델 Evo 2-7B(0.942)와 동등한 성능을 냈고 30,000개 서열의 50 bp 생성을 Evo 2-7B의 27.12시간 대비 0.62시간에 마쳤습니다. 또한 동일한 FNS 주변화(marginalization)를 기존 6-mer 인코더 NT-multi-2.5B에 적용하는 것만으로 가중치를 바꾸지 않고 ClinVar AUPRC를 0.535에서 0.630으로 높였습니다(**그림17-2b**; [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015)). Llama 3 백본(RMSNorm, SwiGLU, grouped-query attention, RoPE) 위에 구축된 **CARBON**([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), preprint)은 3B와 8B 6-mer 모델에 단계적 `CE → FNS` 학습을 적용해 먼저 표준 6-mer 교차 엔트로피(cross-entropy, CE)로 토큰 내부 염기 의존성을 익힌 뒤 FNS로 개별 염기 수준의 학습 신호를 추가합니다. 얼마나 긴 서열을 입력할 수 있을까요? 그 서열에서 필요한 정보를 얼마나 잘 찾을까요? CARBON-8B는 추론할 때 최대 131,072토큰(786,432 bp)을 입력으로 받습니다. 이 길이에서 Genomic-NIAH로 검색 성능을 평가한 결과 CARBON-8B는 0.65점, Evo 2-7B는 0.53점을 받았습니다([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), 사전 공개 논문).

![확률을 적은 여섯 염기 토큰 다섯 개, 염기의 비율을 쌓은 기둥 여섯 개, 그리고 0.535와 0.630의 막대](../assets/figures/ch17_fig02_credit_for_each_base.png)

**그림 17-2. 염기마다 더할 수 있는 토큰의 확률.** (a) 왼쪽은 가능한 토큰 4,096개 가운데 다섯 개의 다음 토큰 확률입니다. 오른쪽은 같은 확률을 자리마다 염기별로 더한 것입니다. 염기 하나가 틀린 토큰도 나머지 다섯 염기는 맞힌 것으로 인정받습니다. 값은 예시입니다. (b) NT-multi-2.5B가 같은 가중치로 토큰 전체에 점수를 매길 때(왼쪽)와 염기마다 점수를 매길 때(오른쪽)의 ClinVar 변이 AUPRC입니다. 자료: [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015) (preprint).

다종 생성 모델이 계통학적 다양성을 넓히는 반면 **Genos**([Lin et al. 2025](https://doi.org/10.1093/gigascience/giaf132))는 단일 뉴클레오타이드 토큰마다 8개의 SwiGLU 전문가 중 2개만 선택적으로 활성화하는 **전문가 혼합**(mixture of experts, MoE) 희소 라우팅(sparse routing) 구조로 인간 haplotype 다양성을 포착합니다(**그림17-3a**). Genos는 HPRC 2차 배포판(231개 조립본), HGSVC(65개), CEPH(21개 유전체), GRCh38과 T2T-CHM13을 아우르는 haplotype별로 구분하여 조립된(haplotype-resolved) 636개 인간 유전체로 1.25B(활성 0.33B)와 10.27B(활성 2.87B) 모델(**그림17-3b**)을 최대 1 Mb 문맥까지 학습해 모델의 전체 표현 용량과 염기당 연산량을 분리하고 단일 참조 유전체에 없는 structural variation과 다른 haplotype을 학습합니다. 경량화 및 멀티모달 생성 모델도 이 스펙트럼을 보완합니다. **OmniReg-GPT**([Wang et al. 2025a](https://doi.org/10.1038/s41467-025-65066-7))는 12개 국소 창 어텐션과 2개 전역 FlashAttention 블록(매개변수 270M, 32,000 BPE, 20 kb 창, 소비자용 GPU 4장으로 T2T-CHM13에서 60시간 학습)을 결합했으며 **OmniNA**([Shen et al. 2026](https://doi.org/10.1093/nar/gkag083))는 9,170만 개 NCBI 서열과 1.97억 개 주석 단어를 1.7B 디코더에 정렬해 17개 멀티모달 과제를 수행합니다(**표17-1**).

![토큰 두 개에서 라우터를 거쳐 여덟 원 가운데 두 개씩으로 이어지는 선과, 활성 부분을 표시한 10.27B와 1.25B의 정사각형](../assets/figures/ch17_fig03_two_of_eight_experts.png)

**그림 17-3. 토큰마다 전문가 여덟 가운데 둘만 쓰는 Genos.** (a) 라우터가 토큰마다 전문가 둘을 고르므로 두 토큰이 서로 다른 전문가를 쓸 수 있습니다(남색과 산호색). 고른 결과는 예시입니다. (b) 두 모델의 가중치 수이며 넓이는 수에 비례합니다. 토큰 하나에 쓰이는 부분은 진한 남색입니다. 자료: [Lin et al. 2025](https://doi.org/10.1093/gigascience/giaf132).

**표 17-1. 대표적인 생성형 및 인간 pangenome 기반 유전체 언어 모델의 아키텍처 사양.**

| 모델 | 아키텍처 | 토큰화 | 최대 context 길이 | 매개변수 수(전체 / 활성) | 사전학습 코퍼스와 핵심 특징 |
|---|---|---|---|---|---|
| Omni-DNA | OLMo causal 트랜스포머 | 4,096 BPE | 250 토큰(약 1 kb) | 20M–1B (dense) | 다종 300B nt, 통합 프롬프트 미세 조정(1B 기준 NT 평균 0.767) |
| GENERator-v2 | Causal 트랜스포머 | 비중첩 6-mer | 98 kb (16,384 토큰) | 1B / 3B (dense) | RefSeq(+ GTDB), FNS + 1:5 GCP(3B 기준 ClinVar AUPRC 0.942) |
| CARBON | Llama 3 causal 트랜스포머(GQA, RoPE) | 비중첩 6-mer | 추론 시 393,216 bp(3B), 786,432 bp(8B) | 3B / 8B (dense) | 유전자 중심 + OpenGenome2 mRNA/스플라이스, 단계적 `CE → FNS`(8B에서 NIAH 786 kb) |
| Genos | 희소 MoE (8개 중 2개 전문가) | 단일 뉴클레오타이드 | 1 Mb | 1.25B / 0.33B, 10.27B / 2.87B | 636개 HPRC/HGSVC/CEPH 인간 haplotype + GRCh38/T2T-CHM13 |
| OmniReg-GPT | 국소 창 어텐션 12층 + 전역 FlashAttention 2층 | 32,000 BPE | 20 kb | 138M / 270M (dense) | 인간 T2T-CHM13(약 5B 토큰), 소비자용 GPU 4장 60시간 학습 |
| OmniNA | LLaMA causal 트랜스포머 | 32,001 SentencePiece BPE | 601 토큰(≤ 3 kb) | 1.7B (dense) | 9,170만 NCBI 서열 + 1.97억 주석 단어, 17개 멀티모달 과제 |

---

## 제약 없는 생성의 생물학적 한계와 유도 서열 설계

다음 염기 예측의 perplexity가 낮다고 해서 생성형 gLM이 제약 없이 샘플링할 때 자연 DNA의 특성을 재현하는 서열을 합성한다는 보장은 없습니다. 자기회귀 디코딩은 매 단계의 작은 국소 오차를 누적하므로 제약 없는 생성은 모델이 다중 척도 유전체 구조를 진정으로 보존하는지 가르는 엄격한 시험대가 됩니다. [Tzanakakis et al. 2026](https://doi.org/10.1016/j.patter.2026.101682)은 원핵생물, 바이러스, 20개 진핵생물 유전체에서 Evo 2의 제약 없는 생성 서열을 체계적으로 검증해 자연 DNA와의 체계적 괴리를 드러냈습니다. 자연 사지동물 유전체는 이봉형 분포(bimodal distribution)의 k-mer 스펙트럼을 보이는 반면 제약 없이 생성된 진핵생물 출력은 희귀 k-mer가 사라지고 중간 빈도 motif가 불어난 단봉형 분포로 무너졌으며 평가된 25개 분류군 모두에서 생성 서열의 frequency chaos game representation(FCGR) 패턴은 자연 서열에서 관찰되는 L1 거리의 변동 범위를 넘어섰습니다.

반복 서열 구조와 non-B DNA motif의 소실은 20개 진핵생물 유전체 전체에서 더욱 심각하게 나타났습니다([Tzanakakis et al. 2026](https://doi.org/10.1016/j.patter.2026.101682)). 자연 DNA와 비교했을 때 제약 없는 Evo 2 생성 서열에서는 direct repeat가 중앙값 기준 10.0배(자연 DNA의 1/10 수준), Z-DNA motif가 5.63배, short tandem repeat가 5.04배 감소(depletion)했으며 mirror repeat(2.64배), G-quadruplex(G가 풍부한 서열의 4가닥 핵산 구조, 2.62배), inverted repeat(1.77배)도 함께 줄었습니다(**그림17-4**). 조절 서열의 공간 조직도 함께 약화되었습니다. 합성 인간 서열 구간에 개별 전사인자 결합 부위(transcription factor binding site, TFBS) 일치는 풍부했지만 TFBS 공간 밀도의 Fano factor와 Gini 계수가 모두 자연 인간 DNA 대조군보다 유의하게 낮아 협력적 조절 핫스팟이 사라졌음을 보여 주었습니다. Enformer로 *in silico* 평가한 결과 제약 없이 생성한 합성 구간은 40개 쌍 중 34개에서 예측 DNase 접근성이 낮았고(중앙값 log₂ 합성/자연 −0.63) 40개 중 27개에서 예측 CAGE 활성이 낮았습니다(중앙값 log₂ −0.78; **그림17-5b**). 이러한 표류는 초기 seed 서열(seed prompt)에서 멀어질수록 커집니다. 자연 DNA와 합성 진핵생물 DNA를 구별하는 convolutional neural network(CNN) 분류기의 AUROC는 0에서 2 kb 구간에서는 무작위 수준(약 0.50)에 머물다가 3 kb에서 0.68, 10 kb에서 0.76으로 상승했고 150 kb를 넘어서면 0.90을 돌파해 175 kb에서 0.93에 달했습니다(**그림17-5a**). 샘플링 온도를 낮추거나 nucleus 샘플링 또는 단순 homopolymer(동일 염기 반복 서열) 길이 제약을 추가해도 이 구조적 격차는 해소되지 않았고 오히려 저복잡도 서열 artifact가 악화되기도 했습니다([Tzanakakis et al. 2026](https://doi.org/10.1016/j.patter.2026.101682)).

![반복 서열과 특수 구조 여섯 가지의 그림과 그 옆의 10.0에서 1.77에 이르는 막대](../assets/figures/ch17_fig04_what_free_sampling_loses.png)

**그림 17-4. 반복 서열과 특수 구조가 모자라는 자유롭게 생성한 DNA.** 막대는 유도 없이 Evo 2로 생성한 DNA보다 자연 DNA에 각 구조가 몇 배 많은지를 진핵생물 유전체 20개의 중앙값으로 나타냅니다. 위에서부터 direct repeat, Z-DNA motif, short tandem repeat, mirror repeat, G-quadruplex, inverted repeat입니다. 점선에서는 둘의 수가 같습니다. 구조 그림은 모식도입니다. 자료: [Tzanakakis et al. 2026](https://doi.org/10.1016/j.patter.2026.101682).

![거리에 따라 0.50에서 0.93으로 올라가는 AUROC 선과, 34칸과 27칸을 채운 40칸짜리 판 두 개](../assets/figures/ch17_fig05_drift_from_the_prompt.png)

**그림 17-5. 프롬프트에서 멀어질수록 자연 DNA와 달라지는 생성 DNA.** (a) 생성한 DNA와 자연 진핵생물 DNA를 구별하는 신경망의 AUROC입니다. 값이 높을수록 차이를 알아보기 쉽습니다. 150 kb 너머(옅은 산호색)에서는 0.90을 넘습니다. 끊긴 선 구간의 값은 보고되지 않았습니다. (b) 칸 하나가 구간 쌍 40개 가운데 하나입니다. 산호색은 Enformer가 생성한 구간의 활성을 더 낮게 예측한 쌍이고 위는 열린 염색질, 아래는 CAGE입니다. 자료: [Tzanakakis et al. 2026](https://doi.org/10.1016/j.patter.2026.101682).

따라서 실용적인 *de novo* 조절 서열 설계는 생성 모델의 사전 분포(generative prior)에 명시적 기능 조건이나 진화적 조건을 결합하는 세 가지 전략을 사용합니다. 첫째, 추론 시 oracle(생성된 후보 서열의 기능적 적합도를 평가하는 외부 예측 모델)을 이용한 oracle guidance는 외부 지도학습 예측기로 causal 생성기를 조향합니다. [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)은 Evo 2에 Enformer와 Borzoi를 결합한 beam search로 표적 세포 계통에서 높은 chromatin accessibility를 보이는 후보에 보상을 주고 비표적 계통에서 높은 접근성을 보이는 후보에 페널티를 부여함으로써 세포 유형 특이적 chromatin accessibility AUROC 0.92–0.95를 달성했습니다. 둘째, 마스크드 이산 확산 언어 모델(masked discrete diffusion language model, MDLM)은 외부 oracle 없이 조건화를 모델 내부에 통합합니다. NTv3([Boshar et al. 2025](https://doi.org/10.64898/2025.12.22.695963))에서는 1 bp 해상도 U-Net이 **분류기 없는 유도**(classifier-free guidance)를 적용해 마스킹된 토큰에 대한 반복적 잡음 제거(iterative masked denoising)를 수행하며 각 단계에서 조건부 예측과 비조건부 예측을 보간해 표적 조절 특징을 증폭합니다(**그림17-6a**). 초파리(*Drosophila*) S2 세포 STARR-seq 인핸서 설계에서 NTv3는 학습 DNA와 BLAST 일치가 없는 신규 인핸서를 생성했고 세포 내(*in cellulo*) 활성이 다섯 개의 목표 활성 5분위 구간(target quintile)으로 뚜렷하게 층화되어 동일 연산 예산의 oracle 선별 무작위 탐색을 앞서며 평균 프로모터 특이도 2.14배(DSCP)와 4.37배(RpS12; **그림17-6b**)를 기록했습니다([Boshar et al. 2025](https://doi.org/10.64898/2025.12.22.695963)).

![G의 비율이 0.25에서 0.75로 커지는 막대 네 개짜리 묶음 세 개와, 초파리 아래의 2.14와 4.37 막대](../assets/figures/ch17_fig06_guidance_in_each_step.png)

**그림 17-6. 조건이 더한 것을 더 강하게 만드는 유도.** (a) 가려진 위치 하나에서 네 염기의 비율이며 왼쪽부터 조건이 없을 때, 원하는 활성을 조건으로 줄 때, 유도할 때입니다. 조건을 주면 G의 비율이 커집니다. 유도는 비율을 같은 방향으로 더 밀어냅니다. 값은 예시입니다. (b) NTv3가 두 프로모터 가운데 하나에 맞추어 설계한 인핸서의 평균 특이도이며 초파리 세포에서 측정했습니다. 자료: [Boshar et al. 2025](https://doi.org/10.64898/2025.12.22.695963) (preprint).

셋째, 진화적 prompting은 세포 유형 라벨이나 활성 측정치 없이 상동 서열 비교 문맥만으로 세포 유형 특이성을 유도합니다. [Duncan et al. 2026](https://doi.org/10.64898/2026.04.13.718170)은 구분 토큰으로 연결된 포유류 orthologous 인핸서 집합에 대해 자기회귀 모델 **EnhancAR**를 학습했습니다. 학습에서 제외한 다종 상동군을 프롬프트로 주면 EnhancAR는 프롬프트 계열의 motif 분포를 충실히 따르는 신규 인핸서를 생성했습니다(일치 프롬프트 Pearson *r* = 0.9376 대 불일치 프롬프트 0.2167; **그림17-7a**, **b**). 학습 과정에서 세포 유형 라벨을 한 번도 보지 않았음에도 계통 제한 인핸서 상동군을 프롬프트로 제시하면 HepG2 간세포 유래 세포주의 HNF4A, K562 적혈계 세포주의 GATA1::TAL1, WTC11 만능줄기세포의 POU5F1::SOX2 등 해당 핵심 전사인자 motif의 enrichment가 선택적으로 나타났으며 타 계통 활성 유출은 극히 적었습니다. 나아가 프롬프트 서열을 길이가 긴 순서에서 짧은 순서로 정렬한 **EnhancAR-sorted**는 인핸서 서열 길이 최소화(enhancer minimization)를 구현해 200 bp 인간 인핸서 표적 대비 활성 설계 길이를 평균 약 20% 단축했고 한 K562 인핸서는 GATA1::TAL1 결합과 높은 예측 활성을 유지한 채 200 bp에서 약 53 bp로 압축했습니다(**그림17-7c**; [Duncan et al. 2026](https://doi.org/10.64898/2026.04.13.718170)).

![사람, 침팬지, 원숭이, 생쥐의 인핸서에서 이어지는 새 인핸서, 0.9376과 0.2167의 막대, 그리고 200 bp와 53 bp의 인핸서](../assets/figures/ch17_fig07_enhancers_from_relatives.png)

**그림 17-7. 관련된 종의 인핸서로 새 인핸서를 쓰는 EnhancAR.** (a) 모델은 여러 포유류에서 같은 인핸서를 읽고 motif(남색과 청록색)를 간직한 새 서열을 이어 씁니다. 모식도입니다. (b) 새 인핸서와 프롬프트로 준 근연종 인핸서 사이의 motif 구성 상관이며 왼쪽은 자기 프롬프트, 오른쪽은 다른 프롬프트입니다. (c) K562 세포의 인핸서와 더 짧은 설계를 실제 비율로 그리고 오른쪽에 예측 활성(log2)을 적었습니다. motif의 위치는 모식도입니다. 자료: [Duncan et al. 2026](https://doi.org/10.64898/2026.04.13.718170) (preprint).

<iframe src="../assets/animations/guided-dna-generation.html?v=2" title="제약 없는 DNA 샘플링과 oracle 및 진화적 prompting 유도 HepG2 인핸서 설계 비교" loading="lazy" style="display:block;width:100%;height:526px;margin:1.5em 0 1em;border:0">

![제약 없는 DNA 샘플링에서는 반복과 motif 군집이 약화되는 반면 유도 생성은 K562 대비 HepG2 HNF4A 인핸서를 형성하는 장면](../assets/animations/guided-dna-generation.png)

</iframe>

동일한 시작 시드에서 출발해도 유도 없는 샘플링은 반복 서열의 빈도를 크게 낮추고(depletion) 결합 motif를 흩어 놓는 평균 k-mer 전이로 표류하는 반면 Enformer 또는 Borzoi oracle beam search, NTv3의 분류기 없는 확산 유도, EnhancAR의 진화적 prompting은 HepG2의 HNF4A 같은 협력적 표적 motif를 응집시키고 비표적 K562의 GATA1::TAL1 signature를 억제하여 실험실 MPRA(massively parallel reporter assay)나 STARR-seq 검증에 적합한 후보 라이브러리를 만듭니다.

---

## 패러다임 간 벤치마크와 상보성

아키텍처의 발전이 실제 생물학적 예측 정확도로 이어지는지 검증하려면 표준화된 벤치마크 과제 모음에서 비지도 gLM을 지도학습 서열-기능 예측(sequence-to-function) 모델 및 정렬 모델과 직접 맞붙여야 합니다. 12장(**그림12-8**)에서는 접근성 QTL(accessibility QTL)과 국소 조절 과제에서 지도학습 염색질 모델과 동일 구조의 무작위 초기화 모델이 비지도 DNA 언어 모델과 대등하거나 이를 앞서는 현상을 이미 살펴보았습니다. 비교 범위를 100 kb에서 1 Mb 구간, few-shot 프로브, 임상 SNV 카탈로그로 확장하면 지도학습과 비지도학습 패러다임이 서로 상보적인 체계로 작동함이 분명해집니다(**그림17-8**~**그림17-10**).

`O(L²)` 메모리 천장을 돌파하면 HyenaDNA와 Caduceus가 131 kb에서 1 Mb 길이의 DNA를 읽을 수 있지만 긴 입력 창만으로 장거리 유전자 조절이 해결되지는 않습니다. **DNALONGBENCH**([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4); **그림17-8**)는 100 kb에서 1 Mb에 이르는 5개 과제에서 미세 조정된 HyenaDNA, Caduceus-Ph, Caduceus-PS 및 동일 규모 CNN을 과제 특화 지도학습 모델과 비교했으며 지도학습 모델이 5개 과제 모두에서 승리했습니다. 세부 결과는 인핸서-표적 유전자 예측(enhancer-target gene prediction, ETGP; 450 kb AUROC: ABC 0.926 대 HyenaDNA 0.828, Caduceus-Ph 0.826, Caduceus-PS 0.821, CNN 0.797), 조절 서열 활성 예측(regulatory sequence activity prediction, RSAP; 197 kb PCC: Enformer 0.574 [인간 0.669] 대 CNN 0.431, Caduceus-Ph 0.349, HyenaDNA 0.347), 9개 조직 eQTL 예측(eQTL prediction, eQTLP; 450 kb AUROC: Enformer 0.681 대 Caduceus-Ph 0.565, Caduceus-PS 0.537, CNN 0.528, HyenaDNA 0.514), 1 bp 해상도 전사 개시 위치 예측(transcription initiation site prediction, TISP; 100 kb PCC: Puffin-D 0.733 대 HyenaDNA 0.132, Caduceus-Ph 0.109, Caduceus-PS 0.108, CNN 0.042), 1 Mb 3차원 염색질 접촉 지도 예측(contact map prediction, CMP; 층별 보정 상관계수(stratum-adjusted correlation coefficient, SCC): Akita 0.230 대 Caduceus-Ph 0.133, Caduceus-PS 0.127, HyenaDNA 0.115, CNN 0.015)였습니다([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4)). DNA 서열을 염색질 상태나 loop extrusion에 연결하는 실험적 지도학습 없이는 비지도 사전학습만으로 조직 특이적 조절 연결 관계를 복원할 수 없습니다.

![모든 줄에서 특화 모델이 언어 모델과 작은 CNN의 오른쪽에 있는 점 다섯 줄](../assets/figures/ch17_fig08_five_long_tasks.png)

**그림 17-8. 긴 입력을 쓰는 다섯 과제를 모두 이긴 특화 모델.** 특화 모델(청록색)은 과제에 맞는 실험 자료로 학습했거나 그런 자료에 바탕을 둔 규칙을 씁니다. 위에서부터 인핸서와 표적 유전자, 아홉 조직의 eQTL, 조절 활성, 전사 시작, 접촉 지도입니다. 언어 모델은 HyenaDNA, Caduceus-Ph, Caduceus-PS입니다. HyenaDNA와 Caduceus-Ph의 점수는 다섯 줄에 모두 있고 Caduceus-PS의 점수는 네 줄에 있습니다. 접촉 지도의 점수는 거리의 영향을 보정한 값입니다. 위와 아래의 축은 서로 다릅니다. 자료: [Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4).

Few-shot 선형 프로브로 두 패러다임을 나란히 평가한 **GUANinE v1.1**([Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427); **그림17-9**)은 거울 대칭에 가까운 강점 분화를 드러냈습니다. Chromatin propensity(DNA 서열이 특정 염색질 상태나 조절 특성을 나타낼 가능성) 과제(`dnase-prop`과 `ccre-prop`)에서는 지도학습 및 사후 학습 모델인 Borzoi, NTv3-post, Sei가 비지도 gLM을 일관되게 앞섰으며 4 kb 문맥의 Sei가 Enformer(196 kb)와 Borzoi(524 kb)에 거의 맞먹는 점수를 냈습니다. 반면 진화적 보존(`cons30`과 `cons100`)과 유해성 예측(`cadd-snv`, 변이 104만 개)에서는 비지도 다종 gLM이 선두를 차지해 NT-v2-500M이 Enformer, Borzoi, Sei를 모두 앞질렀습니다. 또한 `clinvar-snv`(변이 12,000개)에서는 10 kb 문맥의 Pangolin + Sei-Aggr 조합이 1 Mb AlphaGenome을 상회해 입력 context 길이보다 목표 과제에 적합한 실험 측정 유형(assay modality)을 학습한 모델을 선택하는 일이 더 중요할 수 있음을 입증했습니다([Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427)).

![봉우리가 있는 트랙 네 줄과 그 옆 네 동물의 정렬된 서열, 그 아래 한 구간의 열린 염색질 봉우리와 보존 막대](../assets/figures/ch17_fig09_two_kinds_of_knowledge.png)

**그림 17-9. 서로 다른 것을 가르치는 측정 트랙과 여러 종의 유전체.** (a) 지도학습 모델은 측정한 트랙(청록색)에서 배웁니다. 언어 모델은 여러 종의 유전체에서 배웁니다. (b) GUANinE에서 지도학습 모델은 열린 염색질을, 언어 모델은 보존(남색)을 더 잘 예측합니다. 두 줄은 어떤 곳에서는 맞고 다른 곳에서는 다릅니다. 구간은 자료가 아니라 예시입니다. 근거: [Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427).

대규모 다모델 비교 역시 매개변수 수만으로 전반적 우위를 확보할 수 없음을 보여 줍니다. **Genomic Touchstone**([Wang et al. 2025b](https://doi.org/10.1101/2025.06.25.661622))은 DNA, RNA, 단백질 암호화 과제를 아우르는 36개 과제와 88개 인간 중심 데이터셋(53.4억 염기쌍)에서 34개 gLM을 평가했습니다. 모든 과제를 지배하는 단일 승자는 없었습니다. 최고 모델의 평균 순위도 7.3위에 그쳤으며 다만 상위 15개 모델 중 14개가 트랜스포머 기반이었습니다. NT-v2 계열 내부에서는(**그림17-10a**) 50M(0.599), 100M(0.604), 250M(0.639), 500M(0.660)으로 매개변수가 커질수록 평균 점수가 단조 상승해 NT-v2-500M이 다섯 배 큰 NT-2.5B(다종 0.645, 1000 Genomes 0.630)를 앞섰습니다. ClinVar에서 GENERator-v2-3B가 Evo 2-7B와 동점(AUPRC 0.942 대 0.942)을 기록하고 FNS가 NT-multi-2.5B를 0.535에서 0.630으로 끌어올린 결과(**그림17-2b**, **그림17-10b**; [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015))와 더불어 토큰화 정밀도, 학습 목적 함수와 평가 과제의 정합성(objective alignment), 코퍼스 정제가 단순 규모 확장에 맞먹는 핵심 요인임을 확인해 줍니다.

![0.599에서 0.660으로 올라가는 NT-v2의 점 네 개와 더 큰 모델의 점 두 개, 그리고 가중치, AUPRC, 시간의 막대 쌍](../assets/figures/ch17_fig10_size_is_not_everything.png)

**그림 17-10. 같은 계열 안에서만 도움이 되는 더 많은 가중치.** (a) Genomic Touchstone의 평균 점수입니다. 가중치가 2,500M개인 첫 NT 모델은 여러 종으로 학습한 것(0.645)과 인간 유전체로 학습한 것(0.630) 모두 500M개인 NT-v2보다 낮습니다. 축은 0.58에서 시작합니다. (b) ClinVar 변이에서 점수가 같은 두 모델이며 위에서부터 가중치 수, AUPRC, 50염기 서열 30,000개를 쓰는 시간입니다. 자료: [Wang et al. 2025b](https://doi.org/10.1101/2025.06.25.661622), [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015) (preprint).

제로샷 점수 추출 방식도 변이 순위를 크게 바꿉니다. 여덟 개의 variant consequence 범주에 속한 germline ClinVar SNV 약 320,000개를 평가한 [Alfisi et al. 2026](https://doi.org/10.1186/s13059-026-04238-0)은 단일 토큰 발산 점수(single-token divergence)를 변이 토큰과 그 상류 및 하류에 각각 위치한 *N*개 토큰의 임베딩 또는 확률 변화를 대칭 합산하는 **중심 문맥 점수 집계**(centered contextual score aggregation, CCS-N)와 대조했습니다. 양방향 마스크드 모델(다종 NT)은 변이 심각도에 비례해 인접 토큰 양쪽으로 교란 신호를 퍼뜨린 반면 causal 모델(HyenaDNA와 Evo 2)은 하류 토큰으로만 변화를 전파해(**그림17-11**) 중앙 토큰 임베딩만으로는 Evo 2의 기능 범주 구별력이 무작위 수준에 머물렀습니다. CCS-N으로 집계 범위를 넓히자(인접 3–4 토큰에서 안정화) 모든 모델 계열의 범주 분리가 개선되었고 특히 임베딩 공간에서 Evo 2의 성능이 크게 높아졌습니다. 이는 16장에서 살펴본 Evo 2 27번째 층 지도 공분산 프로빙 결과와 서로 맞물리는 표현 추출 교훈입니다.

![바뀐 토큰의 양쪽으로 낮아지는 기둥과 그 아래 오른쪽에만 나타나는 기둥](../assets/figures/ch17_fig11_where_a_change_spreads.png)

**그림 17-11. 마스크드 모델에서는 양쪽으로, causal 모델에서는 앞으로만 퍼지는 변화.** 높이는 염기 하나를 바꾸었을 때(산호색 토큰) 토큰의 벡터가 달라진 정도입니다. 위는 마스크드 모델이고 아래는 causal 모델입니다. causal 모델에서는 변이 바로 뒤의 변화가 가장 큽니다. CCS-3은 변이와 양쪽 3개 토큰의 변화를 더합니다(괄호). 높이는 모식도입니다. 근거: [Alfisi et al. 2026](https://doi.org/10.1186/s13059-026-04238-0).

---

## 벤치마크 누출, 교란과 확률 보정

2026년에 공개된 동료 심사 전 논문([Civale et al. 2026](https://doi.org/10.48550/arxiv.2610.15711))에서는 6-mer 빈도만 쓴 random forest와 여기에 가중치를 고정한 NTv3의 임베딩을 추가한 random forest를 같은 조건에서 비교했습니다. 분류 데이터셋 57개 중 46개에서 임베딩을 추가했을 때 매튜스 상관계수(MCC)가 높아졌습니다. 이 비교는 임베딩이 서열 조성 외에 예측에 도움이 되는 정보를 담고 있는지 알아보는 실험으로 미세 조정 후의 성능은 따로 평가해야 합니다. 학습용과 평가용 데이터를 어떻게 나눴는지, 모델에서 예측값을 어떻게 얻었는지, 확률을 어떻게 보정했는지에 따라서도 비교 결과가 달라집니다(**그림17-12**~**그림17-17**).

첫 번째 함정은 학습과 테스트 분할을 가로지르는 동일 복제본, 겹친 창, paralog(유전자 중복에서 유래한 상동 유전자)가 일으키는 **서열 상동성에 의한 데이터 누출**(homology leakage)과 인위적으로 생성한 negative sample 집합 구성입니다. 2024–2026년 발표된 최신 DNA 및 RNA 벤치마크 11종과 공공 데이터셋 92개(790개 과제)를 체계적으로 검증한 [Tomar 2026a](https://doi.org/10.5281/zenodo.23605849)은 검증 대상 벤치마크 11종 중 8종과 공공 데이터셋 92개 중 58개(63.0%, 134개 과제 불합격; **그림17-12a**)에서 학습 복제본이나 근연 서열을 발견했습니다. GUE 효모 히스톤 표지 4과제에 대한 사전 등록(pre-registration) 미세 조정 실험에서(**그림17-12b**) 학습 근연 서열은 모델 테스트 MCC를 패널 평균 +0.016(95% 신뢰구간 [+0.011, +0.022]), DNABERT-2 단독 기준 +0.052([+0.041, +0.063])만큼 부풀렸습니다. 복제본을 주입한 positive control에서는 Caduceus가 +0.078([+0.044, +0.113])의 점수 부풀림을 보였고 negative control은 0 부근(−0.0073 [−0.0192, +0.0038])에 머물렀습니다. GUE 과제 11개 중 7개에서는 발표된 1위 격차가 측정된 누출로 인한 점수 부풀림 추정치보다 작았습니다. 또 다른 오차의 원인은 실제 유전체 DNA 대신 dinucleotide shuffling(디뉴클레오타이드 빈도 보존 무작위화)이나 구간 치환으로 만든 **인위적으로 생성한 negative sample**(constructed negative)로 학습하는 관행입니다. 평가된 6개 모델 모두 인위적으로 생성한 negative sample로 학습한 GUE 분류기를 실제 유전체에서 뽑은 negative sample로 시험하자 성능이 낮아졌습니다(**그림17-13**). 두 염기 조합의 빈도를 보존하며 섞은 경우 AUROC의 변화는 −0.151(95% 신뢰구간 [−0.165, −0.136]), 구간을 치환한 경우에는 −0.408([−0.422, −0.395])로 나타났습니다. 분류기가 negative sample을 만드는 과정에서 생긴 단서에도 의존했을 가능성이 있습니다([Tomar 2026a](https://doi.org/10.5281/zenodo.23605849)).

![58칸을 채운 92칸짜리 판과 8칸을 채운 11칸, 그리고 −0.0073에서 +0.078에 이르는 구간이 있는 점 네 개](../assets/figures/ch17_fig12_relatives_in_the_test_set.png)

**그림 17-12. 평가용 자료에 흔하고 점수를 높이는 학습 서열의 근연 서열.** (a) 칸 하나가 데이터셋이나 벤치마크 하나입니다. 산호색은 평가용 자료에 학습 서열의 복제본이나 근연 서열이 있다는 뜻입니다. (b) 학습에 근연 서열을 허용했을 때 MCC의 변화와 95% 구간입니다. 첫 줄은 효모 히스톤 표지 네 과제에서 여러 모델의 평균이고 둘째 줄은 DNABERT-2만의 값입니다. 견주어 볼 수 있게 일부러 복제본을 넣은 경우(산호색)와 이득이 없어야 하는 대조 실험(회색)도 함께 나타냈습니다. 자료: [Tomar 2026a](https://doi.org/10.5281/zenodo.23605849) (preprint).

![서열 하나를 섞은 것과 일부를 바꾼 것, 그리고 −0.151과 −0.408의 막대](../assets/figures/ch17_fig13_built_negatives.png)

**그림 17-13. 만든 negative로 학습하면 실제 negative에서 실패하는 모델.** (a) positive 서열에서 negative를 만드는 두 가지 방법입니다. 위는 이웃한 두 염기 조합의 수를 유지하며 섞은 것입니다. 아래는 일부 구간을 바꾼 것(산호색)입니다. 서열은 예시입니다. (b) 실제 유전체 DNA를 negative로 써서 평가했을 때 AUROC의 변화와 95% 구간입니다. 여섯 모델 모두 정확도가 떨어졌습니다. 자료: [Tomar 2026a](https://doi.org/10.5281/zenodo.23605849) (preprint).

두 번째 함정은 **유전자 위치 교란**(gene-position confounding)입니다. 유전체 좌표, 기준 지점(landmark)까지의 거리, 서열 길이, 패딩 토큰(padding token) 수만으로 정답을 짐작할 수 있으면 이런 문제가 생깁니다. 예를 들어 인핸서(enhancer)로 분류된 서열이 전사 시작점(transcription start site) 근처에 몰려 있다면 모델은 거리만으로 높은 점수를 줄 수 있습니다. 마찬가지로 질환 변이가 스플라이스 부위 가까이에 몰려 있으면 거리만으로 골라낼 수 있습니다(**그림17-14a**). 이런 모델은 조절 서열(regulatory sequence)을 학습하지 않고 그 단서만으로 예측할 수 있습니다. DNA 벤치마크 86개 과제를 체계적으로 검증한 [Tomar 2026b](https://doi.org/10.5281/zenodo.23605240)은 86개 중 24개 과제(GUE 30개 중 11개, GUE+ 인핸서-프로모터 6개 전원)에서 모델 없는 단순 규칙이나 lookup이 수집된 모든 발표 모델 점수를 넘어섬을 보였습니다. BacBench 롱리드 오페론(operon) 라벨에서는 유전자 위치만으로 AUROC 0.833에 도달해 최고 발표 모델의 0.776을 앞섰고(**그림17-14b**) BEND 질환 변이 과제에서는 가장 가까운 GENCODE 엑손-인트론 스플라이스 접합부까지의 거리만으로 서열 모델링 없이 AUROC 0.981(95% 신뢰구간 [0.980, 0.983])을 기록해 원문 BEND 언어 모델 최고치(최대 0.77)를 크게 상회했습니다. 나중에 평가된 PhyloGPN과 GPN-MSA는 여러 종의 정렬에서 배운 모델이며 AUROC가 0.98로 이 거리 규칙보다 높지 않았습니다([Albors et al. 2025](https://doi.org/10.1007/978-3-031-90252-9_7)). DNALONGBENCH에서도 선형 거리만으로 ETGP AUROC 0.821(N 패딩 수와 거리의 Spearman 상관계수 −0.9996)과 9개 조직 eQTLP 평균 AUROC 0.750에 도달해 9개 조직 모두에서 모든 DNA 언어 모델을 앞섰습니다([Tomar 2026b](https://doi.org/10.5281/zenodo.23605240)). 따라서 높은 AUROC를 *cis* 조절 논리 학습의 증거로 해석하기 전에 좌표, 거리, 길이, lookup 기준선을 반드시 함께 보고해야 합니다.

![스플라이스 부위 가까이에 질환 변이가 있는 유전자와 그 아래 0.565에서 0.981에 이르는 점 세 줄](../assets/figures/ch17_fig14_rules_without_a_model_v2.png)

**그림 17-14. 위치만 쓰고도 언어 모델을 이길 수 있는 규칙.** (a) 자료에서 질환 변이가 스플라이스 부위 가까이에 모여 있으면 거리만으로 해롭지 않은 변이와 구별됩니다. 화살표는 스플라이스 부위에서 가장 가까운 해롭지 않은 변이까지의 거리입니다. 상자(청록색)는 엑손입니다. 유전자는 예시입니다. (b) 간단한 규칙(호박색)과 각 벤치마크에서 가장 좋은 언어 모델(남색)의 AUROC입니다. 위에서부터 질환 변이와 스플라이스 부위까지의 거리, 한 오페론의 유전자와 그 위치, 아홉 조직의 eQTL과 유전자까지의 거리(아홉 조직의 평균)입니다. 질환 변이에서 0.77은 이 벤치마크를 처음 소개한 논문의 최고 점수입니다. 나중에 평가된 모델의 점수는 0.98로 규칙과 같은 수준입니다. 축은 0.5에서 시작합니다. 자료: [Tomar 2026b](https://doi.org/10.5281/zenodo.23605240), [Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4), [Albors et al. 2025](https://doi.org/10.1007/978-3-031-90252-9_7).

<iframe src="../assets/animations/benchmark-leakage-confounding.html?v=2" title="상동성 누출과 인위적 negative sample이 있는 무작위 분할 대 상동 군집 기반 유전체 분할 비교" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![상동 군집 염색체 분할이 최근접 lookup 누출을 제거하고 실제 genome negative sample이 인위적 negative sample의 심각한 shortcut을 드러내는 장면](../assets/animations/benchmark-leakage-confounding.png)

</iframe>

간단한 예측 방법은 훈련 서열 중 가장 비슷한 서열의 레이블을 그대로 쓰는 것입니다. 처음 나눈 데이터에서 이 방법의 점수가 우연 수준보다 0.1 넘게 높았던 과제는 46개였습니다. 연구진은 유사한 서열이 같은 쪽에 속하도록 훈련 집합과 평가 집합을 다시 나눴습니다. 각 과제에서 점수가 우연 수준을 웃돈 폭이 얼마나 줄었는지 비율로 구하니 감소율의 중앙값은 91.1%였고 신경망 성능은 별도로 측정했습니다([Tomar 2026a](https://doi.org/10.5281/zenodo.23605849)). 우연 수준이 0.50이고 가장 가까운 예시의 답을 복사하는 규칙의 점수가 분할을 바꾸기 전에는 0.80이고 바꾼 뒤에는 0.53이라고 합시다. 초과분은 0.30에서 0.03으로 줄어 90% 감소합니다. 신경망은 여러 예시의 공통된 패턴을 학습할 수 있으므로 점수가 같은 비율로 떨어진다고 볼 수 없습니다.

세 번째 함정은 가중치를 전혀 바꾸지 않고도 모델 순위를 뒤집는 모델 표현의 추출 방식(readout)과 dataloader 설정입니다. 이진 데이터셋 52개를 분석한 [Feng et al. 2025](https://doi.org/10.1038/s41467-025-65823-8)(**그림17-15**)은 가중치가 고정된(frozen) 임베딩의 mean-token pooling(토큰 평균 pooling)이 summary-token pooling(`[CLS]` 또는 마지막 토큰)을 모델당 52개 중 35–42개 데이터셋에서 유의하게 앞섬을 보였습니다. 평균 AUC 향상폭은 GROVER +1.4%(41/52), DNABERT-2 +4.0%(41/52), Caduceus-Ph +5.9%(37/52), NT-v2 +6.8%(42/52), HyenaDNA +8.7%(35/52)로 모델 간 평균 AUC 범위가 0.708–0.799에서 0.795–0.822로 좁혀졌습니다. 마찬가지로 [Greco & Rawlik 2025](https://doi.org/10.48550/arxiv.2510.12617)(**그림17-16**)은 BEND 순위 역전의 원인이 dataloader shuffling에 있음을 밝혔습니다. 연속 CpG 메틸화 창의 37.34%가 서로 겹치므로(중앙 겹침 462 bp, 창 길이의 90.3%) 기본 스트리밍 버퍼는 미니배치 내부의 염색체 내 위치에 따른 자기상관(autocorrelation)을 남깁니다. 임베딩 전에 데이터를 사전 shuffling하기만 해도 BEND CpG AUROC가 HyenaDNA-tiny-1k는 0.868에서 0.900으로, DNABERT-2는 0.893에서 0.910으로, ResNet-LM은 0.890에서 0.919로 올라 가중치 변경 없이 DNABERT-2와 ResNet-LM의 발표 순위가 역전되었습니다([Greco & Rawlik 2025](https://doi.org/10.48550/arxiv.2510.12617)).

![토큰 벡터의 판을 마지막 토큰이나 모든 토큰에서 기둥 하나로 줄인 그림과, 8.7%에서 1.4%에 이르는 막대 다섯 개](../assets/figures/ch17_fig15_one_vector_from_many.png)

**그림 17-15. 토큰 하나보다 나은 요약인 모든 토큰의 평균.** (a) 모델은 토큰마다 벡터 하나(세로줄)를 내놓습니다. 분류기에는 서열 전체의 벡터 하나가 필요하며 위는 요약 토큰 하나에서, 아래는 평균에서 얻습니다. 요약 토큰이 맨 앞에 있는 모델도 있습니다. 색은 예시입니다. (b) 요약 토큰 대신 평균을 쓸 때 AUC의 평균 이득과 이득이 뚜렷한 데이터셋 수입니다. 자료: [Feng et al. 2025](https://doi.org/10.1038/s41467-025-65823-8).

![겹치는 구간 두 개, 한 가지 색의 배치 네 개와 색이 섞인 배치 네 개, 그리고 0.868에서 0.919 사이에서 올라가는 선 세 개](../assets/figures/ch17_fig16_neighbors_in_a_batch.png)

**그림 17-16. 학습 자료의 순서에 따라 달라지는 순위.** (a) 이웃한 구간은 염기 대부분을 함께 가집니다. 염색체 순서대로 묶으면 배치 하나에 한곳의 구간(한 가지 색)만 들어갑니다. 먼저 섞으면 배치마다 여러 곳의 구간이 들어갑니다. 길이는 대표적인 값입니다. (b) 섞기 전과 섞은 뒤의 BEND CpG 메틸화 점수입니다. ResNet-LM이 DNABERT-2를 앞지릅니다. HyenaDNA는 가장 작은 모델입니다. 축은 0.86에서 시작합니다. 자료: [Greco & Rawlik 2025](https://doi.org/10.48550/arxiv.2510.12617).

모델이 100곳에서 각각 활성이 나타날 확률을 0.8로 예측했고 이 집단에서 그 확률이 잘 보정되었다면 약 80곳에서 활성이 나타납니다. AUROC는 모델이 비활성 위치보다 활성 위치에 더 높은 점수를 주는 경향을 나타냅니다. 확률을 얼마나 잘 보정했는지 평가하려면 예측 신뢰도에 따라 구간을 나눕니다. **기대 보정 오차**(expected calibration error, ECE)는 구간마다 평균 신뢰도와 관측 정확도의 차이에 절댓값을 취한 뒤 관측 수에 따라 가중평균한 값입니다(**그림17-17a**). [Hearne et al. 2026](https://doi.org/10.64898/2026.03.19.712858)(**그림17-17b**)은 조절 서열 분포 이동(프로모터에서 인핸서로)과 학습에서 접하지 않은 분류군(taxonomic novelty, PBsim) 아래 네 백본(NT-v2 500M, DNABERT-2 117M, HyenaDNA 32k, CARMANIA 160k)을 체계적으로 평가했습니다. 기본 소프트맥스 확률은 분포 내 조절 과제에서는 비교적 잘 보정되었으나(ECE ≤ 8%) temperature scaling은 PBsim 분포 내 과제 16개 중 12개와 분포 외 과제 12개 중 9개에서 ECE를 오히려 악화시켰습니다(최대 각각 16.5% 및 16.8% 증가). 반면 학습되는 예측기와 randomized prior network를 결합해 epistemic uncertainty(모델의 지식 부족에서 비롯되는 불확실성)를 추정하는 소형 예측 헤드인 **epinet**을 부착하자 분포 이동 하에서 네 백본 모두의 ECE가 일관되게 감소했고 HyenaDNA의 프로모터-인핸서 이동 ECE는 16.3%에서 8.1%로 절반 가까이 줄었습니다([Hearne et al. 2026](https://doi.org/10.64898/2026.03.19.712858)).

![80칸과 60칸을 채운 100칸짜리 판 두 개와 16.3%와 8.1%의 막대](../assets/figures/ch17_fig17_honest_probabilities.png)

**그림 17-17. 사건이 일어나는 빈도와 맞을 때 믿을 수 있는 확률.** (a) 모델이 확률 0.8을 준 자리입니다. 보정이 잘 되어 있으면 100개 가운데 80개가 활성입니다(왼쪽). 60개만 활성이면 모델이 지나치게 확신한 것입니다(오른쪽). 판은 예시입니다. (b) 프로모터로 학습하고 인핸서로 평가한 HyenaDNA의 보정 오차이며 왼쪽은 epinet이 없을 때, 오른쪽은 있을 때입니다. 낮을수록 좋습니다. 자료: [Hearne et al. 2026](https://doi.org/10.64898/2026.03.19.712858) (preprint).

---

## 실무 모델 선택, 남은 과제와 단일세포 생물학으로의 전환

평가할 때 모델이 처음 접할 대상이 무엇인지부터 정합니다. 새로운 유전체 구간을 예측할 때와 새로운 종이나 세포 유형을 예측할 때는 학습용과 평가용 데이터를 나누는 기준이 달라집니다(**표17-2**).

**표 17-2. 4경로 유전체 모델 선택 지침과 4항목 평가 신뢰성 점검표.**

| 경로 또는 점검 단계 | 대상 과제 또는 실패 양상 | 권장 모델 또는 검증 대조 | 주요 근거 |
|---|---|---|---|
| 경로 1: evolutionary constraint | 멘델 유전 질환 관련 비코딩 SNV | MSA 또는 retrieval 모델(GPN-MSA, GPN-Star, RAGenome 및 Borzoi와 CADD 앙상블) | 14, 17장([Benegas et al. 2025c](https://doi.org/10.1101/2025.02.11.637758), [Ye et al. 2026](https://doi.org/10.1038/s41586-026-11005-5)) |
| 경로 2: 가변 길이 allele과 설계 | 코딩/비코딩 indel 및 유도 인핸서 설계 | Causal 하이브리드, 6-mer + FNS 생성기, MDLM/prompting 설계기(Evo 2, GENERator-v2, CARBON, NTv3 MDLM, EnhancAR)와 oracle 또는 실험실 검증 | 16, 17장([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5), [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015), [Duncan et al. 2026](https://doi.org/10.64898/2026.04.13.718170)) |
| 경로 3: 세포 유형 조절과 3차원 접힘 | 염색질, RNA 발현, eQTL, 3차원 접촉 | 다중 해상도 U-Net과 지도 또는 사후 학습 하이브리드(AlphaGenome, Borzoi, Enformer, NTv3-post, Orca) | 10, 15, 17장([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4), [Boshar et al. 2025](https://doi.org/10.64898/2025.12.22.695963), [Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427)) |
| 경로 4: 국소 영역의 고밀도 지도학습 | 스플라이스 부위, 국소 QTL, 라벨이 확보된 풍부한 실험 데이터 | 소형 과제 특화 모델(ChromBPNet, SpliceAI, Pangolin + Sei-Aggr, Puffin-D, Akita, 소형 CNN) | 9, 10, 17장([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4), [Robson & Ioannidis 2026](https://doi.org/10.1093/bioinformatics/btag427)) |
| 점검 1: 데이터 분할과 negative sample의 적절성 | 상동성 누출과 인위적 negative sample에 따른 shortcut | 서열을 상동성에 따라 군집화하고 특정 염색체 전체를 학습에서 제외(hold out), shuffling 및 구간 치환 negative sample을 GC 함량을 일치시킨 실제 genome negative sample로 교체 | [Tomar 2026a](https://doi.org/10.5281/zenodo.23605849) |
| 점검 2: shortcut 및 null baseline | 유전자 위치 교란과 사전학습 과대평가 | 좌표/거리 규칙, 최근접 lookup, 길이/GC 기준선, 동일 구조의 무작위 초기화 모델 병기 | 12장; [Tomar 2026b](https://doi.org/10.5281/zenodo.23605240) |
| 점검 3: 표현 추출 및 dataloader 조건의 동일성 | Pooling 편향과 배치 자기상관 | Mean-token pooling(SNV는 CCS-N) 표준화, 창 겹침 해소를 위한 학습 샤드 사전 shuffling, 여러 random seed에 따른 성능 변동 폭 보고 | [Feng et al. 2025](https://doi.org/10.1038/s41467-025-65823-8), [Greco & Rawlik 2025](https://doi.org/10.48550/arxiv.2510.12617), [Alfisi et al. 2026](https://doi.org/10.1186/s13059-026-04238-0) |
| 점검 4: 분포 이동 인지 보정 | 분포 이동 상황에서 과도하게 확신하는 예측 확률 | 현실적 조절 또는 분류군 이동에서 ECE 측정, 맹목적 temperature scaling 대신 epistemic uncertainty 헤드(epinet) 채택 | [Hearne et al. 2026](https://doi.org/10.64898/2026.03.19.712858) |

네 가지 열린 과제가 다음 단계의 DNA 모델링 방향을 규정합니다. 첫째, 선형 `O(L)` 및 quasi-linear `O(L log L)` 연산자를 사용하더라도 모델 간 연산 자원 요구량의 격차(compute asymmetry)는 여전히 뚜렷합니다. Evo 2가 9조 뉴클레오타이드에 H100 GPU 2,000장 이상을 수개월 투입한 반면 NTv3는 8M–650M 매개변수로 높은 정확도를 달성했고 GENERator-v2-3B는 FNS와 1:5 GCP로 Evo 2-7B의 ClinVar AUPRC에 맞먹었으며 OmniReg-GPT는 소비자용 GPU 4장으로 60시간, GPN-MSA(14장)는 A100 GPU 4장으로 3.5시간 만에 학습했습니다. 따라서 폭넓은 학계 활용은 매개변수 효율적 적응, 희소 MoE 라우팅(Genos), 생물안전을 고려한 투명한 데이터 선별과 관리, 소형 사후 학습 하이브리드에 달려 있습니다. 둘째, 해석 가능성과 실험적 검증은 여전히 필수입니다. 합성곱 커널, 상태 공간 점화식, MoE 라우터는 어텐션 지도보다 직관적 판독이 어려우므로 희소 오토인코더(16장), *in silico* mutagenesis(15장), 문맥 교란 지도([Alfisi et al. 2026](https://doi.org/10.1186/s13059-026-04238-0))를 특히 *de novo* 인핸서에서 MPRA, STARR-seq, CRISPRi 실험실 검증과 함께 결합해야 합니다. 셋째, 1 Mb 창조차 3.2 Gb(32억 bp) 인간 유전체의 약 0.03%에 불과하며 대다수 벤치마크는 여전히 이배체 haplotype이 아닌 단일 선형 참조 서열만 평가합니다. 염색체 규모 모델링(50–250 Mb)과 Genos 같은 pangenome 모델은 국소 서열 조성 대리지표가 아니라 실제 물리적 염색질 루프와 *cis*-haplotype epistasis를 포착하는지 데이터 누출 여부를 점검하고 거리 효과를 통제한 독립 평가(held-out test)로 검증해야 합니다.

같은 DNA 구간도 세포 유형에 따라 chromatin accessibility가 다를 수 있습니다. Corgi([Aksu & Vingron 2026](https://doi.org/10.1038/s41467-026-75527-2))는 DNA 서열과 함께 유전자 발현을 조절하는 인자들의 발현량을 입력받아 학습에서 제외한 세포 유형의 chromatin accessibility를 예측했습니다. 처음 보는 세포 유형에서도 Corgi에는 그 세포의 조절 인자 발현량이 필요합니다.

제로샷 전이(zero-shot transfer)에는 어떤 자료가 필요할까요? 한 사전 공개 논문에서 연구진은 생쥐 배아줄기세포의 Micro-C 접촉 지도로 XChroma를 학습시켰습니다([Yan et al. 2026](https://doi.org/10.64898/2026.12.04.771483)). 이 모델은 사람 세포의 접촉 지도를 학습에 쓰지 않고도 사람 세포에서 염색질의 어느 구간끼리 접촉하는지 예측했습니다. 다만 사람의 DNA 서열과 각 세포 유형에서 ATAC-seq으로 측정한 chromatin accessibility는 입력해야 했습니다.

조직에서 한 유전자의 평균 발현량이 늘었다면 세포 하나하나가 RNA를 더 많이 만든 것일까요? 원래 그 유전자를 많이 발현하던 세포의 비율이 커졌을 수도 있습니다. 개별 세포 유형에 대한 주장을 평가하려면 독립된 평가 시료에서 발현과 세포 유형 비율을 각각 측정해야 합니다.
