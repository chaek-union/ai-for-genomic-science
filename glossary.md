# Glossary

This alphabetical glossary consolidates the key computational, statistical, and genomic terms introduced in **bold** across Chapters 1–25 of *AI for Genomic Science*. Each entry notes the chapter or chapters where the term is introduced or developed.

---

## A

- **AbSplice**: Tissue-specific aberrant splicing predictor combining SpliceAI, MMSplice, SpliceMap, and optionally accessible-tissue RNA-seq (lifting GTEx precision at 20% recall from 12% to ~60%) (Chapter 10).
- **Activation function**: Nonlinear map applied to a neuron's weighted sum (ReLU, sigmoid, tanh) (Chapter 3).
- **Active learning**: Closed-loop experimental strategy in which models select the most informative next wet-lab assays (Chapter 1).
- **Activity cliff**: Pair of structurally similar molecules (for example, MACCS Tanimoto similarity ≥ 0.6 within the same pharmacological class) that exhibit opposite biological potency or clinical toxicity, such as enzalutamide (No-DILI) versus nilutamide (Most-DILI, Tanimoto 0.63) (Chapter 23).
- **Adaptive LayerNorm-Zero (AdaLN-Zero)**: Conditioning layer that predicts per-channel LayerNorm scale, shift, and a zero-initialized residual gate from a perturbation or time vector, preserving an exact identity mapping at initialization before nonlinear dynamics grow ([Peebles & Xie 2023](https://doi.org/10.1109/iccv51070.2023.00387)) (Chapter 23).
- **Agent-based modeling**: Spatial simulation modeling individual cells as autonomous agents with internal molecular states, diffusion-coupled environments, and division or death rules that generate emergent tissue zones (Chapter 25).
- **AI Virtual Cell (AIVC)**: Community roadmap pairing multi-scale Universal Representations (URs) with Decoder and Manipulator Virtual Instruments (VIs) to simulate cellular states and perturbation transitions *in silico* ([Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015)) (Chapters 1, 25).
- **Akita / Orca / C.Origami**: Sequence-to-3D neural architectures predicting Hi-C/Micro-C chromatin contact maps from 1 Mb to 256 Mb and forecasting structural-variant TAD rewiring (Chapters 9, 14).
- **Aleatoric uncertainty**: Irreducible uncertainty stemming from biological stochasticity or experimental measurement noise (Chapter 2).
- **ALiBi (Attention with Linear Biases)**: Positional encoding mechanism adding a distance-proportional linear penalty to attention scores, enabling length extrapolation beyond training windows in models such as DNABERT-2 (Chapters 11, 13).
- **Allele frequency**: Proportion of chromosomes in a population carrying a specific allele; purifying selection enriches deleterious alleles at low frequencies (Chapter 5).
- **AlphaCell**: Perturbation virtual-cell architecture pairing a Bi-Mamba and Transformer MoE encoder with a 1.2B-parameter MoE decoder and OT-CFM flow across 19,253 HGNC genes; transfers across unseen cell types but uses discrete perturbation ID lookups and cannot predict unseen perturbations ([Chuai et al. 2026](https://doi.org/10.64898/2026.03.02.709176), preprint) (Chapter 24).
- **AlphaGenome / AlphaGenome 2**: Unified 1-Mb U-Net + sequence-parallel Transformer models predicting 11 regulatory modalities at up to 1-bp resolution, extended in AlphaGenome 2 with FiLM single-cell expression conditioning (Chapter 10).
- **AlphaGenome Atlas (AVI)**: Genome-wide *in silico* mutagenesis catalog scoring ~9 billion human SNVs and >100 million indels alongside the 18-feature AlphaGenome Variant Impact (AVI) composite score (Chapter 15).
- **Ambient RNA**: Cell-free cytoplasmic mRNA released from lysed cells into suspension and co-encapsulated across droplets, estimated and subtracted by tools such as SoupX and CellBender (Chapter 18).
- **Analytic Pearson residuals**: Closed-form variance-stabilized residuals derived under a negative binomial sampling null that prevent depth-confounded false discoveries without SCTransform's iterative slope overspecification (Chapter 18).
- **AnnFlux**: Object-conditioned neural stochastic differential equation model that encodes genes (STRING Node2Vec or ESM2) and drugs (LINCS-L1000 or Morgan fallback) as typed slots feeding a 3-block AdaLN-Zero drift over a 32-dimensional DRVI negative-binomial cell space for chemical perturbation and continuous-time cellular dynamics (Cook A549 EMT 1-day hold-out MMD 0.085; [Choi et al. 2026b](https://doi.org/10.64898/2026.09.01.748703), preprint) (Chapters 23, 24).
- **ARTEMIS**: Stochastic trajectory model incorporating cellular proliferation and death rates alongside transcriptional drift along Schrödinger-bridge paths (Chapter 21).
- **Artificial intelligence (AI)**: Computational methods designed to perform tasks associated with reasoning, perception, or decision-making (Chapter 1).
- **Artificial neuron**: Computational unit computing a weighted sum plus bias followed by a nonlinear activation (generalizing the step-function perceptron) (Chapter 3).
- **ATAC-seq (Assay for Transposase-Accessible Chromatin using sequencing)**: Genome-wide assay using Tn5 transposase insertion to map open chromatin in bulk populations or single nuclei (Chapters 5, 8).
- **Attention mechanism**: Differentiable routing operation weighting every token's Value vector by softmax-normalized Query–Key compatibility (`softmax(QKᵀ / √d_k)V`) (Chapter 11).
- **Attention weight**: Softmax-normalized score (0 to 1) quantifying how strongly a query genomic bin aggregates features from a key bin; hypothesis-generating without establishing physical looping on its own (Chapter 10).
- **AuditCell**: Forensic auditing protocol testing virtual cell foundation models for SMILES serialization fragility, inert-control hallucination, token-truncation distortion, and low-bit quantization fidelity ([Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint) (Chapter 23).
- **AUROC / AUPRC**: Area under the receiver operating characteristic curve and area under the precision–recall curve; AUPRC is critical under the 2–8% positive-class imbalance of genomic chromatin benchmarks (Chapter 8).
- **Auto-discretization**: Continuous scalar expression encoder used in scFoundation (xTrimoGene) that projects each non-zero expression value through a learned soft-binning MLP rather than hard discrete bins (Chapter 19).

---

## B

- **Backpropagation**: Chain-rule algorithm computing exact loss gradients for all network weights in one backward sweep (Chapter 3).
- **Baseline Discrimination Score (BDS)**: Evaluation metric in the SBB protocol measuring how reliably a perturbation metric separates an informative model from strong learned and uninformative baselines (Chapter 22).
- **Basenji / Basenji2**: Quantitative dilated-CNN track models reading 131,072-bp windows to predict 128-bp binned CAGE, DNase, and ChIP tracks (Basenji: 4,229 human tracks; Basenji2: 5,313 human + 1,643 mouse tracks) (Chapter 9).
- **Basset**: Three-convolutional-layer CNN trained on 600-bp windows across 164 DNase-seq cell types (mean AUROC 0.895, AUPRC 0.561) with rapid transfer learning and SAD variant scoring (Chapter 9).
- **Batch effect**: Systematic technical variation introduced by processing samples across different donors, chemistries, days, or laboratories that can exceed biological variation without integration (Chapter 18).
- **Bayesian inference**: Updating probability distributions over hypotheses given observed data via Bayes' theorem (Chapter 2).
- **Bemis–Murcko scaffold split**: Chemical-space cross-validation partition grouping molecules by their core ring systems and linkers so training and test folds share no identical chemical scaffolds ([Bemis & Murcko 1996](https://doi.org/10.1021/jm9602928)) (Chapter 23).
- **BEND**: Seven-task human DNA language model benchmark (512 bp–100 kb) evaluating frozen embeddings with a 2-layer CNN head against supervised baselines ([Marin et al. 2024](https://doi.org/10.48550/arxiv.2311.12570)) (Chapter 12).
- **Bias**: Learned scalar offset shifting a neuron's activation threshold (Chapter 3).
- **Bidirectional LSTM**: Paired forward and backward recurrent layers combining upstream and downstream sequence context (Chapter 4).
- **BiMamba**: Bidirectional Mamba block processing a DNA sequence in forward and reverse directions with shared projection weights at O(L) complexity (Chapter 16).
- **Binary cross-entropy**: Natural-log negative log-likelihood loss for binary classification (Chapter 3).
- **BioBERT**: Biomedical encoder initialized from general BERT-Base and continually pretrained on PubMed abstracts (4.5B words) and PMC full texts (13.5B words) (Chapter 11).
- **Biological versus observational context split (C_bio / C_obs)**: Formal VCWM separation routing variables that govern cellular dynamics (cell type, donor genetics, developmental stage, spatial niche; C_bio) into the transition operator T_Δt while confining measurement variables (platform, batch, optics; C_obs) strictly to the observation decoder ([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (Chapter 24).
- **biolord**: Latent-disentanglement perturbation model replacing adversarial discriminators with direct latent optimization under completeness and minimality constraints, lifting sci-Plex 3 unseen-drug r² to 0.76 (Chapters 21, 23, 25).
- **BioMod**: Biological-module single-cell transformer pooling 12,895 genes into 660 curated pathway and module tokens to achieve ~200× faster inference than full-transcriptome gene-token encoders (Chapter 19).
- **Borzoi**: 524-kb CNN–Transformer–U-Net model predicting 32-bp RNA-seq coverage and epigenomic tracks (7,611 human tracks), unifying expression, splicing, and polyadenylation (Chapter 10).
- **BPNet / ChromBPNet**: Base-pair-resolution dilated residual CNNs without pooling predicting 1-bp ChIP-nexus or bias-factorized ATAC/DNase profiles via dual shape and log-count heads (Chapter 9).
- **BuDDI**: Domain-invariant variational autoencoder for bulk-to-single-cell deconvolution that passed independent mouse liver snRNA-seq external validation (Tier 3) in the CMH evidence audit (Chapters 21, 22).
- **Byte-pair encoding (BPE) / WordPiece**: Data-driven subword tokenization algorithms merging frequent character or nucleotide pairs into a compact variable-length vocabulary (for example, 4,096 tokens in DNABERT-2, 601 in GROVER, and 32,000 in GENA-LM) that handles rare biomedical terms without out-of-vocabulary failure (Chapters 11, 13).

---

## C

- **CADD (Combined Annotation Dependent Depletion)**: Genome-wide deleteriousness predictor contrasting fixed/nearly fixed human-derived alleles (DAF ≥95%) against simulated *de novo* mutations via L2 logistic regression (v1.1–v1.7) (Chapter 7).
- **Caduceus-Ph / Caduceus-PS**: Bidirectional, reverse-complement-equivariant DNA SSMs (470K–7.7M parameters, up to 131 kb) using post-hoc RC conjoining (Ph) or channel-split parameter-sharing MambaDNA blocks (PS) (Chapter 16).
- **CAGE (Cap Analysis of Gene Expression)**: Assay capturing 5′-capped mRNA ends to quantify transcription start site locations and expression levels (distinct from full-length exon-level RNA-seq coverage) (Chapter 9).
- **Calibrated uncertainty (abstention)**: Alignment between predicted uncertainty and empirical out-of-distribution error that allows a model to abstain on unsupported inputs—reported by 0 of 368 single-cell AI models in the CMH audit (Chapters 21, 22).
- **Calibration**: Agreement between a model's stated confidence probabilities and empirical accuracy rates (Chapter 2).
- **Candidate cis-regulatory element (cCRE)**: Biochemically annotated non-coding DNA element (promoter, enhancer, silencer, or insulator) defined by chromatin accessibility, histone marks, and CTCF binding (Chapter 5).
- **Capability ladder (L_dyn, L_int, L_scale)**: Three-axis maturity grading vector scoring every virtual cell independently from L0 to L3 across Dynamics, Intervention, and Cross-Scale Coupling rather than collapsing heterogeneous architectures under a single world-model label ([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (Chapter 24).
- **CARBON**: A family of autoregressive DNA models based on Llama 3 that read non-overlapping 6-mers. At inference, CARBON-3B accepts up to 393,216 bases and CARBON-8B up to 786,432. The input limit alone does not tell us how accurately the model can retrieve information across the sequence ([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), preprint). (Chapter 17)
- **Carry-forward offset baseline (Copy Effect)**: Dynamical control baseline that adds an early perturbation delta directly onto later wild-type control cells to distinguish a fixed starting-state offset (such as zebrafish tbx16+msgn1) from a lesion that actively interacts with later development (such as cdx4+cdx1a) ([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (Chapter 24).
- **Causal inference**: Frameworks and experimental designs for distinguishing cause-and-effect from observational association (Chapter 1).
- **CausCell**: Causal diffusion model embedding structural causal graph priors into single-cell synthesis to constrain counterfactual perturbation generation (Chapter 21).
- **Cell barcoding**: Molecular tagging attaching a cell-specific DNA barcode and per-molecule UMI to transcripts prior to pooling, enabling demultiplexing and PCR deduplication (Chapter 18).
- **Cell embedding**: A fixed-length dense vector representing a cell's transcriptional state, extracted by mean pooling over gene tokens (Geneformer v1) or a dedicated `<CLS>`/`<cls>` token (Geneformer v2, scGPT, UCE) (Chapter 19).
- **Cell-state manifold**: Low-dimensional geometric subspace capturing valid transcriptional states and continuous transitions occupied by living cells within high-dimensional gene-expression space (Chapter 21).
- **Cell2fate**: Dynamical RNA-velocity model decomposing splicing kinetics into transcriptional modules with time-varying activation rates, applied to mammalian liver regeneration (Chapter 21).
- **Cell2Sentence (C2S) / C2S-Scale**: Framework serializing each cell's top-expressed gene names into a natural-language rank sentence for large language models scaling from 410M to 27B parameters (Chapter 20).
- **CellFlow**: Optimal-transport conditional flow-matching model for single-cell perturbation responses that reaches DEG R² = 0.76 when a cytokine is seen in at least one donor while hitting a zero-donor ceiling on wholly unseen cytokines and collapsing under multi-step developmental rollouts ([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (Chapters 21, 24).
- **CellFM**: Large-scale single-cell foundation model (80M and 800M parameters; 102.3M human cells) replacing quadratic self-attention with linear-complexity ERetNet retention layers (Chapter 19).
- **CellOS**: 12B-parameter sparse Mixture-of-Experts single-cell foundation model pretrained on 390.5M cells with an Expression-to-Perception JEPA objective for cross-cell-line state transfer, remaining a non-temporal `(L0, L0, L0)` static representation substrate (Chapters 21, 24).
- **CellOT**: Dual input-convex neural network solving unpaired optimal transport between control and perturbed single-cell distributions to preserve variance and higher-order moments (Chapters 21, 25).
- **CellPLM**: Cell-as-token transformer that treats individual cells rather than genes as sequence tokens and incorporates Gaussian-mixture spatial priors, processing 48,082 cells in 0.85 seconds (Chapter 19).
- **CellRank 2**: Multiview fate-mapping framework combining Markov transition kernels from RNA velocity, pseudotime, real developmental time, and optimal transport to estimate lineage probabilities (Chapter 21).
- **CellTRIP**: Multi-agent reinforcement learning (PPO) framework modeling interacting single cells as autonomous agents in a 32-dimensional continuous environment with neighbor self-attention for spatial and perturbation dynamics ([Kalafut et al. 2025](https://doi.org/10.1101/2025.11.21.689815), preprint) (Chapter 24).
- **CellVS-Net**: Context-conditioned Gaussian graphical model over 50 PCA metagenes trained across chemical, shRNA, ORF, and ligand perturbations to predict perturbed gene-dependency networks and match compounds to genetic targets on DTR-Bench ([Ellington et al. 2026](https://doi.org/10.64898/2026.05.11.724149), preprint) (Chapter 23).
- **CellWhisperer**: Multimodal CLIP-aligned transcriptome-and-text model trained on 1.08M cell–caption pairs supporting natural-language cell retrieval (AUROC 0.927) and zero-shot annotation across 177 cell types (Chapter 20).
- **chemCPA**: Compositional Perturbation Autoencoder extension replacing discrete drug lookup tables with frozen molecular encoders (such as RDKit-2D descriptors) and chemistry-conditioned dose scalers to predict single-cell responses to unseen drugs ([Hetzel et al. 2022](https://doi.org/10.52202/068431-1937)) (Chapter 23).
- **ChIP-seq (Chromatin Immunoprecipitation Sequencing)**: Genome-wide assay mapping transcription factor binding sites or histone modifications across DNA in a given biosample (Chapters 5, 8).
- **Chreode**: Single-step Waddington-DiT cellular world model pretrained on 2.48M mouse embryonic cells over frozen scVI-128 latents that decomposes arbitrary-interval jumps into potential gradient, antisymmetric rotational curl, and stochastic spread in one 64.8 ms forward pass ([Qiu et al. 2026](https://doi.org/10.48550/arxiv.2605.28111), preprint) (Chapter 24).
- **Chromatin accessibility**: Physical openness of DNA to transcription factors and nucleases, measured genome-wide by DNase-seq or ATAC-seq (Chapter 8).
- **CINEMA-OT**: Causal optimal-transport method combining independent component analysis with Chatterjee dependence separation to remove confounders and estimate individual treatment effects (Chapter 21).
- **CITE-seq / WNN**: Multimodal assay pairing scRNA-seq with DNA-barcoded surface antibodies, integrated via Weighted Nearest Neighbors (WNN) that weight RNA and protein modalities per cell (Chapter 18).
- **Claim-matched hold-out ladder**: Five-rung evaluation hierarchy matching validation splits to deployment claims, from random cell splits up through donor, etiology/species, unseen-intervention, and joint context-plus-intervention hold-outs (Chapter 22).
- **Classifier-free guidance**: Generative sampling technique steering masked diffusion or autoregressive sequence models (such as NTv3 MDLM) toward target cell-type activity without a separate classifier head (Chapter 17).
- **ClinGen PP3/BP4 calibration**: Probabilistic mapping of continuous computational predictor scores to ACMG/AMP Supporting, Moderate, or Strong pathogenic/benign evidence using local positive likelihood ratios (Chapter 7).
- **CLM-X**: Multiway RNA and chromatin-accessibility foundation model pretrained on 36M scRNA-seq and 2.8M scATAC-seq profiles, achieving BMMC integration ARI 0.718 versus 0.540 for MultiVI (Chapter 20).
- **CMonge**: Single global conditional Monge-gap optimal-transport solver generalizing to unseen chemical perturbations with ~10× lower MMD than chemCPA while preserving multimodal cell subpopulations (Chapters 21, 23, 25).
- **Co-evolving world model**: Closed-loop architecture pairing a continually retrained state-transition model with an active perturbation planner (such as UCB Bayesian optimization); can cut in-distribution error by more than 95% while inflating out-of-distribution error nearly fourfold under myopic querying ([Lewis & Zueco 2026](https://openreview.net/forum?id=64iwpu7HO0), preprint) (Chapter 24).
- **Composition effect**: Apparent fold change in bulk gene expression caused by shifting cell-type proportions when intracellular expression per lineage stays constant (Chapter 18).
- **Compositional Perturbation Autoencoder (CPA)**: Autoencoder separating basal cell state from additive perturbation, covariate, and continuous dose–time embeddings via adversarial discriminators (Chapters 21, 23, 25).
- **Compounding rollout error**: Superlinear divergence that accumulates across horizon H when a transition model repeatedly feeds its own slightly biased predictions back as inputs, driving unclosed single-cell predictors off the biological manifold (Chapter 24).
- **Confounding**: Spurious association produced when an unmeasured third variable influences both predictor and outcome (Chapter 1).
- **Contextualized embedding**: Context-dependent token vector conditioned on all surrounding tokens in a passage, separating distinct senses of polysemous words such as `expression` or `CAT` (Chapter 11).
- **Contiguous span masking**: Masking *k* consecutive overlapping k-mer tokens simultaneously in DNABERT so neighboring overlapping tokens do not leak the hidden sequence (Chapter 13).
- **Contribution weight matrix (CWM)**: Base-level attribution motif representation introduced in BPNet that scales motif letters by their actual model contribution scores (Chapter 9).
- **Convolutional filter**: Learnable weight matrix sliding across one-hot DNA sequence to detect degenerate sequence motifs or higher-order motif combinations (Chapter 9).
- **Convolutional neural network (CNN)**: Architecture sliding shared local weight filters across sequences or images to detect position-independent patterns (Chapter 4).
- **Copy-number variant (CNV)**: Unbalanced structural variant (deletion or duplication, >50 bp) that alters DNA copy number and gene dosage; a subset of SVs (Chapter 5).
- **Count-aware variational autoencoder**: Probabilistic generative model (exemplified by scVI) pairing neural encoders with negative binomial count likelihoods while explicitly modeling library size and batch covariates (Chapter 21).
- **Credible interval**: Parameter range containing a specified fraction (such as 95%) of posterior probability mass (Chapter 2).
- **CREOLA**: Clinician-annotated evaluation framework quantifying hallucination (1.47%) and omission (3.45%) rates in LLM-generated clinical notes ([Asgari et al. 2025](https://doi.org/10.1038/s41746-025-01670-7)) (Chapter 11).
- **CRISPR knockout / knockdown**: Targeted genome or transcriptional perturbation used to test causal gene function (Chapter 1).
- **CrispyDrug**: Causal alignment framework embedding genetic (ESM2) and chemical (MoLFormer plus log-dose) perturbations into a shared K562 ZINB latent space regularized by Sinkhorn Wasserstein balancing (preprint) (Chapter 23).
- **Critical temporal measurement interval (Δ)**: Theoretical sampling-gap threshold above which recovering latent population couplings between destructive single-cell snapshots becomes NP-hard even for linear dynamics, reflected empirically by MMD² tripling between 12 h and 36 h intervals ([Jafari et al. 2026](https://proceedings.mlr.press/v306/jafari26a.html)) (Chapter 24).
- **Cryptic splice site**: Latent GT/AG-like sequence normally ignored by the spliceosome that can be activated by variants to induce aberrant splicing or pseudoexon inclusion (Chapter 10).

---

## D

- **DART-Eval**: Five-task regulatory DNA language model benchmark over 2.3M ENCODE cCREs and 1,443 HOCOMOCO motifs exposing counterfactual QTL gaps relative to ChromBPNet ([Patel et al. 2024](https://doi.org/10.52202/079017-1981)) (Chapter 12).
- **De novo variant**: Germline mutation present in an offspring but absent from both biological parents (~70 per human genome) (Chapter 5).
- **Decoder-only transformer**: Autoregressive architecture using a lower-triangular causal mask for next-token prediction and sequence design (Chapter 11).
- **Deep learning (DL)**: Subset of ML using multi-layered neural networks to learn hierarchical feature representations (Chapter 1).
- **Deep mutational scanning (DMS) / MAVE**: High-throughput experimental assay measuring functional consequences of thousands to millions of variants directly in cells, providing circularity-free benchmarks (Chapter 7).
- **Deep neural network**: Neural network composed of multiple sequential hidden layers (Chapter 3).
- **DeepLiver**: Deep-learning enhancer-grammar model decoding hepatocyte spatial zonation regulatory sequences across the liver lobule (Chapter 20).
- **DeepSEA**: Deep learning–based SEQuence Analyzer; 3-conv-layer multitask CNN predicting 919 chromatin features (690 TF, 125 DHS, 104 histone) on central 200-bp bins inside 1,000-bp windows (Chapter 9).
- **Devo**: Spatiotemporal cellular world model combining a detached autoencoder (d_z = 200), a 4-token causally masked Transformer (160.9M parameters), conditional flow matching, and population moment matching across 18-step vertebrate embryogenesis rollouts, plus a 2-token Spatial Devo variant (58.7M parameters) for MERFISH brain aging and Visium lung progression ([He et al. 2026b](https://doi.org/10.64898/2026.12.13.773672), preprint) (Chapter 24).
- **Differentiable hybrid ODE model**: Mechanistic ordinary differential equation network (exemplified by CellBox) whose kinetic interaction weights are trained end-to-end by automatic differentiation against perturbation data (Chapter 25).
- **Dilated convolution**: Convolutional layer inserting regular gaps between filter taps so the receptive field expands exponentially with depth without increasing parameter count (Chapters 4, 9).
- **DILImap**: Primary human hepatocyte chemical perturbation resource profiling 300 compounds across 4 doses for drug-induced liver injury prediction (ToxPredictor sensitivity 88%, specificity 100%) (Chapters 22, 23).
- **DILIrank 2.0 / DILIst**: Reference clinical hepatotoxicity benchmarks curated from FDA drug labeling and literature; DILIrank 2.0 classifies 1,336 FDA-approved drugs across four risk tiers ([Olubamiwa et al. 2025](https://doi.org/10.1016/j.drudis.2025.104485)), and DILIst provides binary human hepatotoxicity labels for 1,279 drugs ([Thakkar et al. 2020](https://doi.org/10.1016/j.drudis.2019.09.022)) (Chapter 23).
- **Directed acyclic graph (DAG)**: Formal causal pathway diagram whose directed arrows represent causal links without circular loops (Chapter 1).
- **Distributional hypothesis**: Linguistic principle that words occurring in similar surrounding contexts share related semantic properties (Chapter 11).
- **DNABERT / DNABERT-2**: First-generation human overlapping-k-mer DNA encoder (~89M) and second-generation 135-species BPE + ALiBi + FlashAttention encoder (117M) (Chapter 14).
- **DNAChunker**: Learnable DNA tokenizer (172M parameters) combining BiMamba boundary routing `p_t = 0.5(1 − cos(q_t, k_{t−1}))`, mask protection, and bidirectional SCAN reconstruction (Chapter 13).
- **DNAGrinder**: Lightweight 63.6M ME-BPE DNA encoder achieving 73.01 mean score across 30 GUE and enhancer tasks at 1.0× relative FLOPs (Chapter 14).
- **DNALONGBENCH**: Five-task long-range genomic benchmark (100 kb–1 Mb) demonstrating that supervised experts (ABC, Enformer, Puffin-D, Akita) outperform unsupervised HyenaDNA and Caduceus on all five tasks (Chapter 17).
- **DNase-seq (DNase I hypersensitive sites sequencing)**: Genome-wide assay identifying accessible chromatin via enzymatic DNase I cleavage (Chapter 8).
- **Domain shift**: Systematic distributional mismatch between pretraining data and target evaluation sequences (e.g., ancestry differences, somatic cancer genomes, or unseen species) (Chapter 12).
- **Doublet (heterotypic / homotypic)**: Droplet encapsulating two cells on one bead; transcriptome callers detect heterotypic pairs across distinct lineages but require genetic demultiplexing for same-type homotypic pairs (Chapter 18).
- **Dropout**: Stochastic regularization randomly zeroing hidden activations during training (Chapter 3).
- **Drug inhibition**: Small-molecule blockade of protein function to evaluate causal phenotypic effects (Chapter 1).
- **Drug-induced liver injury (DILI)**: Acute or chronic hepatic toxicity triggered by therapeutic or investigational compounds, accounting for over 50% of US acute liver failure cases and 18% of post-marketing drug withdrawals, spanning hepatocyte-intrinsic stress and HLA-restricted idiosyncratic immune injury (Chapter 23).
- **Dynamic Range Fraction (DRF)**: Calibration metric quantifying how much of a perturbation dataset's variance reflects reproducible biological signal versus technical noise across differentially expressed genes (Chapter 22).
- **Dynamo**: Continuous vector-field reconstruction framework learning analytical transcriptomic velocity functions from metabolic labeling and splicing kinetics to simulate *in silico* perturbations (Chapter 21).

---

## E

- **Eigen**: Unsupervised spectral meta-predictor that learns annotation weights from unlabeled covariance structure without clinical training labels (Chapter 7).
- **ENCODE (Encyclopedia of DNA Elements)**: Consortium cataloging human regulatory elements (>926,000 cCREs in Phase 3; >2.37 million in Phase 4) via standardized epigenomic and transcriptomic assays (Chapter 8).
- **Encoder-only transformer**: Bidirectional architecture using full unmasked self-attention and masked language modeling for representation learning, NER, and classification (Chapter 11).
- **Enformer**: Hybrid CNN–Transformer (196,608 bp; 7 conv blocks + 11 × 8-head transformer blocks; 896 central 128-bp bins) predicting 5,313 human and 1,643 mouse CAGE and chromatin tracks (Chapter 10).
- **Enhancer**: Distal *cis*-regulatory DNA element that increases target-gene transcription in a cell-type- and stage-dependent manner via transcription factor recruitment (marked by H3K4me1 and H3K27ac when active) (Chapters 5, 8).
- **Ensemble learning**: Machine-learning approach combining multiple features or constituent models to reduce variance and systematic single-tool bias (Chapter 7).
- **EpiAgent**: Single-cell epigenomics foundation model pretrained directly on scATAC-seq peak accessibility tokens across large human chromatin atlases (Chapter 20).
- **Epigenome**: Chemical modifications to DNA and histones plus chromatin accessibility states that regulate gene expression without altering DNA sequence (Chapter 8).
- **Epistasis**: Non-additive interaction in which the phenotypic impact of one variant depends on alleles at other loci (Chapter 5).
- **Epistemic uncertainty**: Uncertainty arising from limited data or model disagreement, reducible with more observations (Chapter 2).
- **Epoch**: One full pass over the training dataset (Chapter 3).
- **Equal-mass binning**: Per-cell quantile discretization used in scGPT that assigns expressed genes into discrete bins containing approximately equal numbers of non-zero genes per cell (Chapter 19).
- **ESM-2 / ESM3**: Self-supervised protein language models (8M–15B UniRef50 in ESM-2; 1.4B–98B multimodal sequence–structure–function in ESM3) illustrating dense evolutionary scaling (Chapter 12).
- **ESM-2 protein-anchored embedding**: Representing each protein-coding gene across arbitrary species by its frozen ESM-2 (15B) protein language model embedding (used in SATURN, UCE, TranscriptFormer, and scPRINT), avoiding ortholog tables at the cost of excluding non-coding RNAs (Chapter 20).
- **Evo 1 / Evo 2**: Multi-hybrid StripedHyena / StripedHyena 2 causal single-nucleotide genome models (Evo 1: 7B parameters, 131 kb, 300B nt; Evo 2: 7B/40B parameters, 1 Mb, 9T nt OpenGenome2) (Chapter 16).
- **Evolutionary conservation**: Preservation of a DNA or amino acid sequence across species due to purifying selection against deleterious mutations (Chapter 6).
- **Exonic splicing enhancer (ESE) / Intronic splicing silencer (ISS)**: *Cis*-acting RNA sequence elements promoting exon inclusion or suppressing cryptic splice sites via RNA-binding proteins (Chapter 10).
- **Expected calibration error (ECE)**: Metric quantifying the gap between a model's predicted confidence probabilities and empirical accuracy, audited under taxonomic shift alongside epinet recalibration (Chapter 17).
- **Extended-connectivity fingerprint (ECFP / Morgan fingerprint)**: Circular molecular fingerprint encoding local atom neighborhoods up to a fixed bond radius (commonly 2,048 bits at radius 2, ECFP4) into a fixed-length binary substructure vector ([Rogers & Hahn 2010](https://doi.org/10.1021/ci100050t)) (Chapter 23).

---

## F

- **Factorized nucleotide-level supervision (FNS)**: Decoding and training objective that marginalizes a 6-mer probability distribution `P(b_j) = ∑_{v: v_j=b} p(v)` to recover single-nucleotide variant resolution without sacrificing 6-fold token compression (Chapter 13).
- **Fast Fourier transform (FFT)**: Algorithm evaluating length-L convolutions via frequency-domain multiplication in O(L log L) time (Chapter 16).
- **Feature map**: Output vector recording filter activation scores across sequence positions (Chapter 4).
- **Feature-wise Linear Modulation (FiLM)**: Conditioning operation applying a context-predicted per-feature multiplicative scale and additive shift (`h'_g = γ_g ⊙ h_g + β_g`) to hidden activations, where multiplicative gain `γ_g` carries the majority of predictive capacity ([Perez et al. 2018](https://doi.org/10.1609/aaai.v32i1.11671)) (Chapter 23).
- **Few-shot learning**: Adapting a pretrained model to a new genomic task using only 5–100 labeled examples via regularized tuning, embedding similarity, or prompting (Chapter 12).
- **Filter / kernel**: Small matrix of learnable weights scanned across an input sequence (Chapter 4).
- **Five-tier domain evidence hierarchy**: CMH clinical-readiness framework grading models from Tier 0 (no domain evidence, 348/368) through Tier 1 (data included), Tier 2 (domain evaluated), Tier 3 (independent external validation, 1/368), to Tier 4 (prospective functional validation, 0/368) (Chapter 22).
- **FlashAttention**: Hardware-aware exact self-attention algorithm tiling `Q × Kᵀ` matrix blocks inside GPU SRAM to eliminate materializing the full `L × L` attention matrix in main memory (Chapters 11, 16).
- **Flow matching**: Simulation-free continuous generative objective training a neural velocity field `dx/dt = v_θ(x, t, c)` to transport samples along probability paths between source and target cell distributions (Chapter 21).
- **Flow-JEPA**: Joint-Embedding Predictive Architecture that replaces deterministic one-step autoregressive latent regression with trajectory-level conditional flow matching and SIGReg regularization, raising clean planning success from 86% to 92% and noisy planning success from 67% to 86% ([Huo et al. 2026](https://doi.org/10.48550/arxiv.2608.29029), preprint) (Chapter 24).
- **Flux balance analysis (FBA)**: Constraint-based linear programming method maximizing a cellular objective (b = cᵀ · v) subject to stoichiometric steady-state mass conservation (S · v = 0) and capacity bounds (v_min ≤ v ≤ v_max) (Chapter 25).
- **Forward propagation**: Layer-by-layer computation transforming inputs into output predictions (Chapter 3).
- **Foundation model**: Large-scale model pretrained via self-supervision on broad unlabeled biological or text corpora and adapted across diverse downstream tasks (Chapters 1, 12, 19).
- **Frameshift indel**: Coding insertion or deletion whose length is not a multiple of 3 bp, shifting all downstream codons (Chapter 5).
- **Frozen probing**: Evaluating or deploying a pretrained backbone with all weights locked, training only a lightweight linear, MLP, or shallow CNN readout head (Chapter 12).

---

## G

- **GEARS**: Perturbation-prediction architecture combining dual graph neural networks over gene co-expression and Gene Ontology graphs to forecast unseen single-gene and two-gene CRISPR knockouts (Chapters 21, 25).
- **GENA-LM / ModernGENA**: Long-window BPE DNA encoders (4.5–36 kb BigBird/RMT on T2T-CHM13 in GENA-LM; ModernBERT across 443 vertebrate assemblies in ModernGENA) (Chapter 14).
- **Gene-identity confounding (Type 2 circularity)**: Benchmark artifact in which predictors achieve high global AUROC by memorizing gene-level pathogenic/benign label ratios while failing to separate variants within a gene (Chapter 7).
- **GeneBayes (s_het)**: Empirical Bayes estimate of heterozygous fitness cost per gene that overcomes LOEUF's statistical power loss in short genes (Chapter 6).
- **GeneCompass**: Knowledge-informed foundation model pretrained on 101.8M human and mouse cells incorporating four biological priors: PECA2 regulatory networks, promoter sequences, HGNC gene families, and co-expression (Chapter 20).
- **Geneformer v1 / v2**: Corpus-median rank-value-encoded single-cell transformers scaling from v1 (10M params, 2,048 context, 29.9M total / 27.4M filtered cells, mean pool) to v2 (103.9M cells, 4,096 context, `<CLS>`/`<EOS>`, up to 316M params, 4-bit QLoRA and 8-bit quantization) (Chapter 19).
- **GenePT**: Text-based baseline embedding NCBI gene summaries via a general language model, reaching 0.82 AUC on gene–gene interactions with logistic regression (Chapters 20, 22).
- **GENERator-v2**: 1B–3B autoregressive 6-mer DNA foundation model (98 kb) pairing FNS marginalization with gene-centric packing (GCP) to match Evo 2-7B at 0.942 ClinVar AUPRC (Chapter 17).
- **GenoJEPA**: 52M non-generative joint-embedding predictive architecture (16-bp patches + ModernBERT + SIGReg) outperforming 494M NT-v2 across 55 genomic tasks without token reconstruction (Chapter 14).
- **Genos**: Human pangenome 1-Mb mixture-of-experts (MoE) DNA model (1.25B/10.27B total, 0.33B/2.87B active parameters) trained on 636 complete human haplotypes from HPRC, HGSVC, and CEPH (Chapter 17).
- **GERP++ (Genomic Evolutionary Rate Profiling)**: Rejected-substitution score (`RS = n(1 − r)`) bounded above by the neutral branch length of the species alignment (Chapter 6).
- **GET**: General Expression Transformer coupling DNA sequence motif grammar with chromatin accessibility to predict transcription in held-out cell types and prioritize distal non-coding variants (Chapter 20).
- **Gnocchi**: Whole-genome 1 kb human mutational constraint score computed from 76,156 gnomAD genomes for coding and non-coding prioritization (Chapter 6).
- **GPN / GPN-MSA / GPN-Star**: Single-nucleotide DNA language models advancing from Brassicales plants (GPN) to 100-vertebrate whole-genome MSA conditioning (GPN-MSA, 86M) and phylogeny-aware clade attention (GPN-Star, 200M) (Chapter 14).
- **Gradient**: Vector of partial derivatives pointing in the direction of steepest loss increase (Chapter 3).
- **Gradient attribution**: Differentiating predictions with respect to inputs (such as one-hot DNA) to score nucleotide importance (Chapter 3).
- **GRouNdGAN**: Causal generative adversarial network incorporating gene regulatory network structure into its generator so simulated single-cell profiles obey known transcription-factor-to-target dependencies (Chapter 21).
- **GROVER**: Human sequence-only 12-layer BERT encoder using a frequency-balanced 601-token BPE vocabulary (~2.1 kb window, 2.2% masking) (Chapter 14).
- **GUANinE v1.1**: Multi-task benchmark revealing complementarity between supervised sequence-to-function models (leading chromatin propensity) and unsupervised genomic language models (leading evolutionary conservation) (Chapter 17).
- **GUE (Genome Understanding Evaluation)**: Standardized 28-dataset, 7-task genomic benchmark (70–1,000 bp; GUE+ to 10 kb) for comparing DNA foundation models ([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)) (Chapter 12).

---

## H

- **Haploinsufficiency**: Genetic mechanism in which loss of one functional gene copy is insufficient for normal physiology, causing dominant disease (Chapter 6).
- **HEIMDALL tokenizer taxonomy**: Modular framework decomposing every single-cell transcriptomic tokenizer into gene identity (`F_G`), expression encoding (`F_E`), and cell sequence construction (`F_C`) for controlled comparisons (Chapter 19).
- **Hepa-RAFT**: Retrieval-augmented virtual-hepatocyte framework combining frozen 768-dimensional MoLFormer embeddings, a per-gene `attn_film` 5,000-gene decoder pretrained on 1,284 hepatocyte profiles, and two parameter-free retrieval heads over a 165-drug reference memory for expression correction (`P_Δ`) and DILI liability voting (`M + P_raw + A + T`) ([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop) (Chapter 23).
- **Heteroscedastic Gaussian loss**: Negative log-likelihood training objective that predicts both a per-gene mean and a per-gene log-variance, automatically down-weighting noisy genes during regression in small-sample, high-dimensional transcriptomic modeling (Chapter 23).
- **Hi-C**: Genome-wide chromosome conformation capture mapping pairwise 3D nuclear contacts, TADs, compartments, and enhancer-promoter loops (Chapter 5).
- **Hidden layer**: Intermediate layer of neurons between inputs and outputs that learns feature representations (Chapter 3).
- **HoloCell**: 860M-parameter multimodal single-cell foundation model pretrained on HMOC-468M spanning RNA, chromatin, and protein assays, reaching PBMC Multiome ARI 0.752 (Chapter 20).
- **Homology leakage**: Benchmark evaluation bias arising when paralogs, shifted copies, or closely related sequences appear in both training and test splits, inflating apparent model generalization (Chapter 17).
- **Human Cell Atlas (HCA)**: International consortium organized into 18 Biological Networks mapping cell types across ~37.2 trillion human cells using single-cell and spatial omics (Chapter 25).
- **HybriDNA**: Hybrid DNA model combining Mamba2 and Transformer layers in a 7:1 ratio (300M–7B parameters, 131 kb, 845 species) (Chapter 16).
- **HyenaDNA**: Causal (decoder-only) single-nucleotide DNA model using implicit MLP-parameterized FFT long convolutions and sequential gating up to 1 Mb (Chapter 16).
- **Hyperparameter**: Architectural or training configuration selected before weight fitting (Chapter 3).

---

## I

- **IA³**: Parameter-efficient adaptation scaling internal attention and feedforward activations (~0.1% parameters, 1,000× smaller checkpoint storage across 18 NT tasks) (Chapter 12).
- **In silico mutagenesis (ISM)**: Systematic computational substitution of every nucleotide in a sequence window to quantify each base's contribution to predicted regulatory activity (Chapter 8).
- **In-context learning**: Conditioning a transformer on a prompt of matched control and perturbed cell sets (as in Stack) to adapt predictions to a new biological context at inference time without weight updates (Chapter 21).
- **InChIKey**: Fixed 27-character hashed identifier derived from the International Chemical Identifier whose first 14 characters encode molecular connectivity, used to deduplicate canonical chemical structures and audit stereoisomer or pretraining overlap across drug datasets (Chapter 23).
- **Indel**: Small DNA insertion or deletion, conventionally 1–50 bp in length (Chapter 5).
- **Individual treatment effect (ITE)**: Cell-specific counterfactual response comparing a single cell's perturbed state against its matched unperturbed baseline after removing confounding variation (Chapter 21).

---

## J

- **JanusDNA**: Bidirectional sub-quadratic DNA model combining independent forward and reverse Mamba + 16-expert MoE stacks via FlexAttention fusion to compute loss on 100% of tokens (Chapter 16).
- **Joint-Embedding Predictive Architecture (JEPA)**: Self-supervised framework predicting masked target representations in latent space rather than raw noisy counts, applied to spatial niches in TERRA, static transcriptome views in CellOS, and temporal latent world models such as LeWorldModel and Flow-JEPA (Chapters 20, 21, 24).

---

## L

- **Lab-in-the-loop active learning**: Iterative cycle pairing virtual-cell uncertainty estimates and multimodal acquisition (such as IterPert or DiscoBAX) with targeted wet-lab Perturb-seq screens to falsify and update models (Chapter 25).
- **LangCell**: Contrastive cell-and-language encoder aligning Geneformer embeddings with OBO Cell Ontology text descriptions for zero-shot cell-type annotation (PBMC10K F1 89.6%) (Chapter 20).
- **Latent disentanglement**: Factorizing a cell's learned latent representation into separate basal-state, perturbation, dose, and covariate subspaces to enable compositional generalization (Chapters 21, 25).
- **Latent Mechanism Unit (LMU / VCLMU)**: Object-centric sparse pathway slot routed dynamically during perturbation transitions in VCLMU, capturing enriched functional modules for 86.6% of held-out CRISPR perturbations with near-disjoint slot overlap (median Jaccard 0.0079) ([Miao et al. 2026](https://doi.org/10.48550/arxiv.2610.04475), preprint) (Chapter 24).
- **Learning rate**: Hyperparameter controlling parameter step size during gradient descent (Chapter 3).
- **Leiden clustering**: Graph community detection algorithm over k-nearest-neighbor cell graphs that guarantees well-connected clusters, preferred over Louvain (Chapter 18).
- **lentiMPRA**: Lentiviral massively parallel reporter assay integrating hundreds of thousands of barcoded candidate regulatory elements into chromosomal DNA (Chapter 8).
- **LeWorldModel (LeWM)**: Compact 15M-parameter end-to-end JEPA world model trained with a two-term prediction plus SIGReg objective, matching or beating heavier world models while planning 48× faster than DINO-WM ([Maes et al. 2026](https://doi.org/10.48550/arxiv.2603.19312), preprint) (Chapter 24).
- **Likelihood P(D | H)**: Probability of observing the data assuming a specific hypothesis (Chapter 2).
- **Lingshu-Cell**: Whole-transcriptome masked discrete diffusion model operating over 18,080 genes discretized into 281 UMI bins with classifier-free guidance and external prior injection ([Zhang et al. 2026c](https://doi.org/10.48550/arxiv.2603.25240), preprint) (Chapter 24).
- **Liver-Chip**: Microfluidic multicellular human organ-on-chip platform modeling hepatic physiology and drug toxicity as a Tier-4 prospective functional validation anchor (Chapter 22).
- **LOEUF (Loss-of-Function Observed/Expected Upper Bound Fraction)**: Upper 90% confidence bound on a gene's observed/expected pLoF ratio in gnomAD; lower values denote stronger heterozygous constraint (Chapter 6).
- **Log-likelihood ratio (LLR)**: Zero-shot variant score `log P(alt | context) − log P(ref | context)` quantifying how strongly an alternate allele deviates from learned sequence statistics (Chapter 14).
- **Long short-term memory (LSTM)**: Gated recurrent architecture using forget, input, and output gates to preserve long-range cell-state memory (Chapter 4).
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning adding trainable low-rank matrices `B × A` alongside frozen weights `W₀` with zero added inference latency ([Hu et al. 2022](https://doi.org/10.48550/arxiv.2106.09685)) (Chapter 12).
- **Loss function**: Mathematical objective quantifying prediction error relative to observed targets and minimized during training (Chapters 1, 3).

---

## M

- **Machine learning (ML)**: Subset of AI in which algorithms learn predictive parameters directly from labeled or unlabeled data (Chapter 1).
- **Macrogene**: Differentiable weighted cluster of protein-coding genes anchored by frozen ESM-2 protein embeddings in SATURN, enabling cross-species alignment without 1:1 ortholog tables (Chapter 20).
- **Mamba**: Selective state-space model with input-independent diagonal A and input-dependent B(t), C(t), and Δ(t) achieving O(L) scaling and 4–5× generation throughput (Chapter 16).
- **MAP-KG**: Multimodal drug–gene biomedical knowledge graph integrating 187,089 drugs, 22,924 genes, and 694,246 edges across 14 resources to align MoleculeSTM, ESM-2, and BioBERT representations for unprofiled-drug single-cell perturbation prediction ([Feng et al. 2026](https://doi.org/10.1038/s42256-026-01286-w)) (Chapter 23).
- **Masked gene prediction**: Self-supervised pretraining objective hiding a random fraction of gene expression bins (scBERT, scGPT) or ranked gene identities (Geneformer) and training the transformer to reconstruct them from cellular context (Chapter 19).
- **Masked language modeling (MLM)**: Self-supervised objective minimizing cross-entropy loss on randomly hidden tokens predicted from bidirectional sequence context (Chapter 12).
- **Max pooling**: Local downsampling retaining the strongest activation within each window (Chapter 4).
- **Maximum a posteriori (MAP)**: Single parameter point maximizing the posterior density (Chapter 2).
- **Measurement-noise scaling law**: Empirical relationship across 2,328 models (R² = 0.967 ± 0.004) showing how transcriptomic representation fidelity scales with UMI capture depth and exposing a robustness–capacity trade-off between rank transformers and scVI (Chapter 19).
- **Mechanism Fidelity Score (MFS)**: Benchmark score from `scDrugPerturb-Bench` measuring whether predicted perturbation profiles preserve curated directional pathway and target-gene polarity rather than matching global expression correlation via generic stress shortcuts ([Li et al. 2026g](https://doi.org/10.64898/2026.08.19.745729), preprint) (Chapter 23).
- **MergeDNA**: Context-aware dynamic tokenization model (380M parameters) using local-window (16 bp) ToMe soft-merging and a binary source matrix S to adapt token lengths to functional elements (Chapter 13).
- **Meta-PDS**: Aggregate perturbation-discrimination metric summarizing how accurately predicted transcriptional shifts distinguish each target perturbation from competing perturbations across benchmarks (Chapter 22).
- **Meta-predictor**: Second-layer model (such as MetaLR, MetaSVM, or REVEL) combining scores output by existing individual variant predictors (Chapter 7).
- **MichiGAN**: Hybrid generative architecture combining variational autoencoder latent disentanglement with adversarial GAN refinement to synthesize realistic single-cell profiles along interpretable latent axes (Chapter 21).
- **Missense variant**: Coding SNV substituting one amino acid for another in the translated protein (Chapter 5).
- **Mode collapse**: Generative failure in which a model reproduces only dominant cell populations while omitting rare pathological or transitional subpopulations such as scar-associated macrophages (Chapter 21).
- **MoLFormer**: Chemical language model (12-layer rotary-attention transformer, 768-dimensional embeddings) pretrained with masked language modeling on ~1.1 billion PubChem and ZINC SMILES strings to embed arbitrary small molecules zero-shot ([Ross et al. 2022](https://doi.org/10.1038/s42256-022-00580-7)) (Chapter 23).
- **Monge gap**: Differentiable regularization penalty measuring how far a learned neural transport map deviates from an optimal Wasserstein-2 transport plan, used in CMonge to train a single conditional perturbation map (Chapters 21, 25).
- **moscot**: Low-rank Sinkhorn optimal-transport framework scaling linearly in memory to map temporal, spatial, and lineage-traced single-cell trajectories across hundreds of thousands of cells per time point (Chapter 21).
- **MPRA**: Massively Parallel Reporter Assay; quantifies regulatory effects of thousands of synthesized alleles simultaneously via RNA/DNA barcode ratios (Chapter 5).
- **Multi-head self-attention**: Parallel attention projections allowing separate attention heads to capture distinct biological or long-range sequence relationships simultaneously (Chapters 4, 10).
- **Multi-task learning**: Training a shared neural trunk to predict hundreds or thousands of related chromatin and expression assays simultaneously (Chapter 9).
- **Multiple sequence alignment (MSA)**: Homologous column-by-column comparison of DNA or protein sequences across species used to infer substitution rates and conserved columns (Chapter 6).
- **MultiVI**: Probabilistic deep generative model jointly aligning paired and unpaired scRNA-seq, scATAC-seq, and surface-protein profiles into a shared latent space (Chapters 20, 21).
- **MVCBench**: Multi-context perturbation benchmark demonstrating that strong in-domain virtual-cell performance collapses under leave-plate-out and cross-dataset LINCS-to-Tahoe shifts (Chapter 22).

---

## N

- **Named entity recognition (NER)**: Sequence-labeling task identifying and typing biomedical spans such as genes, proteins, variants, disorders, and chemicals in text (Chapter 11).
- **NC1–NC5 verification criteria**: Five necessary falsifiable requirements for candidate Virtual Cell World Model status: explicit maintained state (NC1), callable iterable transition (NC2), intervention-conditioned transition (NC3), matched-start alternative-future evaluation (NC4), and calibrated uncertainty or abstention bounds (NC5) ([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (Chapter 24).
- **NCEM (Node-Centric Expression Modeling)**: Explicit spatial graph neural framework modeling how a cell's gene expression depends on cell-type composition and ligand–receptor signaling in its physical tissue niche (Chapter 20).
- **Negative log-likelihood**: Loss function −ln P(D | θ) minimized to match predictions to observations (Chapter 2).
- **Negative-synergy ceiling**: Empirical failure regime in which multimodal fusion degrades accuracy below the strongest single modality (negative SIS), observed when auxiliary modalities add noise rather than complementary spatial context (Chapter 20).
- **Neural optimal transport**: Machine-learning transport map (exemplified by CellOT input-convex neural networks, CMonge conditional maps, and State set-transformers) mapping unpaired control and perturbed single-cell distributions beyond population means (Chapters 21, 25).
- **Niche**: Local multicellular tissue microenvironment (typically spanning ~20–60 μm) whose neighboring cells, extracellular matrix, and paracrine signals regulate a cell's functional state (Chapter 20).
- **NicheCompass**: Graph-variational spatial model learning interpretable gene-program activities from prior ligand–receptor and metabolic communication networks across intact tissue slices (Chapter 20).
- **Nicheformer**: A 49.3M-parameter transformer pretrained jointly on 110.9M cells (57.1M dissociated plus 53.8M image-based spatial cells) using `<ASSAY>`, `<MODALITY>`, and `<ORGANISM>` contextual tokens (Chapter 20).
- **Nonsense variant**: Coding SNV introducing a premature termination codon, often triggering nonsense-mediated decay (Chapter 5).
- **Novae**: Lightweight (128 MB) spatial graph foundation model combining Delaunay local subgraphs with SwAV optimal-transport prototypes to cluster millions of spatial cells in seconds (Chapter 20).
- **NTv3**: 1-Mb U-Net + Transformer hybrid (8M–650M parameters) pretrained on ~9T nt and post-trained on 15,889 functional tracks across 24 species (Chapter 15).
- **Nucleotide Transformer (NT-v1 / NT-v2)**: Multi-species non-overlapping 6-mer transformer family scaling from 50M to 2.5B parameters (6 kb in v1; RoPE, SwiGLU, and 12 kb in v2) (Chapter 14).

---

## O

- **One-hot encoding**: Representation of categorical nucleotides (A, C, G, T) as orthogonal binary vectors forming a `4 × L` matrix (`A = [1, 0, 0, 0]`, `C = [0, 1, 0, 0]`, `G = [0, 0, 1, 0]`, `T = [0, 0, 0, 1]`) with equal geometric distance between all bases (Chapters 3, 8).
- **Optimal transport (Waddington-OT)**: Mathematical framework computing minimum-cost probabilistic couplings between unpaired cell distributions across developmental time points, accounting for cell growth and death via unbalanced marginals (Chapter 21).
- **Orca**: Multiscale supervised CNN ([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4)) predicting 3D chromatin contact matrices from 1 Mb to 256 Mb (r = 0.73–0.85 against Hi-C) (Chapters 9, 14).
- **Ortholog**: Homologous gene in different species descended from a single gene in their last common ancestor (Chapters 6, 20).
- **Out-of-distribution (OOD) shift**: Mismatch between training data and new test populations, tissues, or experimental conditions (Chapter 2).
- **Overexpression**: Experimental elevation of gene expression to test sufficiency for a phenotype (Chapter 1).
- **Overfitting**: Memorizing training-set noise or idiosyncrasies at the expense of generalization accuracy on unseen data (Chapters 1, 3).

---

## P

- **PAGA (Partition-based Graph Abstraction)**: Graph trajectory method summarizing cluster-level connectivity and manifold topology to bridge discrete clustering with continuous differentiation paths (Chapter 21).
- **Palantir**: Diffusion-map trajectory algorithm modeling cell differentiation as a Markov chain to infer continuous pseudotime and branch fate probabilities (Chapter 21).
- **Pangenome graph**: Variation-graph reference combining multiple phased diploid assemblies across ancestries to reduce linear reference bias (Chapter 5).
- **Pangolin**: Mammalian 4-tissue dilated CNN predicting both splice-site probability and quantitative splice usage (MFASS AUPRC 0.56 vs SpliceAI 0.47) (Chapter 10).
- **Paralog**: Homologous gene created by gene duplication within a genome that may diverge in function or expression across species, often breaking strict 1:1 ortholog mappings (Chapter 20).
- **Parameters**: Numerical weights and biases adjusted during model training to fit patterns in data (Chapter 1).
- **Partially observable Markov decision process (POMDP)**: Mathematical formalism `M = (S, A, O, P*, Ω, R, γ)` in which hidden physical states S evolve under actions A and emit partial noisy observations O, grounding world-model belief states, simulators, and planners (Chapter 24).
- **PaSCient**: Patient-level single-cell foundation architecture aggregating variable numbers of cells per donor to classify clinical cohorts, outperforming pseudobulk baselines on COVID-19 stratification (Chapter 20).
- **Pasteur versus Warburg effect**: Metabolic distinction between hypoxic anaerobic glycolysis triggered by oxygen deprivation (Pasteur effect) and aerobic glycolysis with lactate secretion despite abundant oxygen in fast-dividing tumors (Warburg effect) (Chapter 25).
- **PCLS (Precision-cut liver slices)**: Intact *ex vivo* human tissue-slice preparation preserving native multicellular architecture and zonation for functional perturbation and toxicity validation (Chapter 22).
- **Performer linear attention**: Kernelized approximation of softmax self-attention scaling as O(N) in sequence length, enabling scBERT (>16,000 genes) and the scFoundation decoder (19,264 genes) to span the full transcriptome (Chapter 19).
- **Perturb-GEP**: scGPT's supervised fine-tuning objective pairing control expression profiles with explicit perturbation condition tokens on Perturb-seq training sets to predict post-perturbation gene expression (Chapter 19).
- **Perturb-Multimodal**: *In vivo* pooled genetic perturbation platform pairing CRISPR screens with multimodal spatial and single-cell readouts in intact mammalian liver tissue (Chapter 22).
- **Perturb-seq**: Pooled CRISPR interference or activation screen paired with scRNA-seq that reads both the perturbation guide and the downstream transcriptome inside each cell (Chapter 18).
- **Perturbation variance decomposition**: ANOVA partition of multi-line CRISPRi perturbation responses separating shared cell-line stress template (27.8%), conserved target effects (29.4%), cell-line-by-perturbation interaction (23.5%, 0% zero-shot model recovery), and sampling noise (19.3%) ([Molina & Zhang 2026](https://doi.org/10.64898/2026.07.24.740459), preprint) (Chapter 24).
- **Perturbed centroid**: Average post-perturbation transcriptome across all interventions in a screen, used by Systema to center evaluation metrics and isolate gene-specific effects from shared cellular stress (Chapters 22, 25).
- **PerturBench**: Six-dataset perturbation benchmark exposing ablation reversals in which removing adversarial or sparsity penalties improves covariate transfer over full models (Chapters 22, 25).
- **PerturbNet**: Modular conditional normalizing-flow model translating chemical or genetic intervention encodings into scVI latent distributions, while revealing stereoisomer data leakage in LINCS splits (Chapters 21, 23).
- **PERTURBQA / SUMMER**: Binary differential-expression perturbation benchmark showing GEARS and scGPT near random chance alongside the retrieval-augmented reasoning model SUMMER (Chapter 22).
- **PFPTok**: Prefix-Free Parsing rolling-hash DNA tokenizer compressing 450-kb inputs to ~46.3 tokens and 4.5-Mb bacterial genomes to ~1,149 tokens for fast transformer fine-tuning (Chapter 13).
- **Phase oscillation**: Periodic 24-nt probability fluctuation (7.9%–31.0% on *APOE* introns) in SegmentNT caused by the interaction of 6-mer tokenization with two stride-2 U-Net downsampling stages (Chapter 15).
- **PhastCons**: Two-state phylogenetic HMM assigning each base a posterior probability (0–1) of belonging to a conserved element (Chapter 6).
- **Phred-scaled C-score**: Logarithmic rank rescaling (`−10 log₁₀(rank / N)`) where `10` = top 10%, `20` = top 1%, and `30` = top 0.1% genome-wide (Chapter 7).
- **PhyloP**: Signed −log₁₀ p-value score testing whether an individual nucleotide evolves slower (positive) or faster (negative) than neutral expectation (Chapter 6).
- **pLI (Probability of Loss-of-Function Intolerance)**: Posterior probability (0–1) that a gene belongs to the haploinsufficient LoF-intolerant class (`> 0.9` intolerant) (Chapter 6).
- **PolyPhen-2**: Naïve Bayes missense predictor combining 8 sequence and 3 structural features in HumDiv and HumVar models (Chapter 6).
- **Population bias**: Systematic error arising when training databases under-represent target genetic ancestries (Chapter 1).
- **Post-hoc calibration**: Recalibrating a trained model's confidence outputs or abstention thresholds on held-out validation data to curb out-of-distribution hallucinations without retraining the backbone (Chapter 22).
- **Posterior P(H | D)**: Updated probability distribution over hypotheses after incorporating data (Chapter 2).
- **PRESCIENT**: Generative neural stochastic differential equation model learning an underlying Waddington potential energy landscape weighted by clonal proliferation rates (Chapter 21).
- **Pretraining contamination**: Presence of benchmark test cells inside a foundation model's pretraining corpus (such as 80.4% of PBMC 3k cells), artificially inflating zero-shot evaluation metrics (Chapter 22).
- **Prior P(H)**: Probability assigned to a hypothesis before incorporating new observations (Chapter 2).
- **Promoter**: Regulatory region immediately upstream of a transcription start site directing RNA polymerase assembly (Chapter 5).
- **ProteinTalks**: Operational perturbation-proteomics virtual cell pairing time-series DIA-MS proteomics (0–48 h) with a real physical-time RK4 Neural ODE solver (`(L2, L2, L1)`) to achieve high unseen-drug accuracy (AUPRC 0.94) at ~1,000× smaller scale than transcriptomic foundation models (Chapters 21, 24).
- **Pseudobulk differential expression**: Condition-level statistical testing that sums single-cell counts per biological donor or replicate before running bulk count models (DESeq2, edgeR, limma) to avoid cell-level pseudoreplication (Chapter 18).
- **Pseudotime**: Data-driven ordering of cells along inferred transcriptional progression that reflects relative biological state rather than physical elapsed clock time (Chapter 21).
- **PubMedBERT**: Biomedical encoder pretrained from scratch on 14M PubMed abstracts with a PubMed-derived WordPiece vocabulary (BLURB 81.16) (Chapter 11).
- **PubMind**: Literature-scale LLM variant-mining resource extracting ~1.3M unique variants from 41.68M PubMed abstracts and 5.43M PMC full texts ([Wang & Wang 2026](https://doi.org/10.1038/s41467-026-76834-4)) (Chapter 11).

---

## Q

- **QLoRA and 8-bit quantization**: Low-precision adaptation and inference techniques allowing 316M-parameter Geneformer v2 models to run with 47% less GPU memory and 67% less runtime while preserving r > 0.99 embedding correlation (Chapter 19).
- **Query–Key–Value (QKV)**: Learned linear projections computing pairwise compatibility (`QKᵀ / √d_k`) and weighted feature aggregation in self-attention (Chapter 10).

---

## R

- **RAGenome**: Retrieval-augmented evolutionary DNA language model (168M parameters, 13,312 nt) stripping 73% WGA gap tokens while retaining RoPE alignment coordinates for intra-species sliding and cross-species attention (Chapter 14).
- **Random forest**: Ensemble of bootstrap-sampled decision trees grown over random feature subsets whose averaged vote reduces overfitting (1,000 trees in REVEL) (Chapter 7).
- **Rank-PMI**: Pointwise mutual information of gene co-occurrence within rank-ordered single-cell sequences, shown to correlate weakly (ρ = 0.11) with true regulatory co-variation while driving much of rank-transformer attention (Chapter 19).
- **Rank-value encoding**: Ordering a cell's detected genes by expression divided by each gene's non-zero pretraining-corpus median, down-weighting constitutive housekeeping genes and raising specific transcription factors (Chapter 19).
- **RDKit-2D descriptors**: Deterministic two-dimensional physicochemical and topological molecular features (~194–200 scalars computed from chemical graphs without 3D conformers) widely used in chemCPA, biolord, and CMonge (Chapter 23).
- **Read-depth-aware (RDA) pretraining**: Unimodal scFoundation objective conditioning masked continuous-value reconstruction on source (S) and target (T) total-count tokens to enable zero-shot read-depth recovery (Chapter 19).
- **Receptive field**: Span of input sequence coordinates or nucleotides capable of influencing a model prediction at a target position or spatial bin (Chapters 4, 9).
- **Recurrent neural network (RNN)**: Sequential network carrying an evolving hidden state across ordered steps (Chapter 4).
- **RegFormer**: Selective state-space (Mamba) single-cell foundation model ordering expressed genes along a CisTarget gene-regulatory DAG rather than arbitrary rank order (Chapter 19).
- **Regional missense constraint (MCR / MPC)**: Sub-genic measure identifying specific coding domains depleted of missense variation relative to local mutation expectations (Chapter 6).
- **Regularization (L1 / L2)**: Complexity penalty corresponding to Laplace (L1) or Gaussian (L2) priors on network weights (Chapter 2).
- **RegVelo**: Multimodal GRN-guided RNA-velocity dynamics model validated experimentally against transcription-factor perturbation outcomes (Chapters 21, 22).
- **Relationship extraction**: Classification task linking recognized biomedical entities into typed interactions such as gene–disorder causality or drug inhibition (Chapter 11).
- **Relative positional encoding**: Distance-aware encoding (Transformer-XL exponential, central-mask, and gamma basis functions in Enformer) preserving relative genomic offset independent of absolute coordinate index (Chapter 10).
- **ReLU (Rectified Linear Unit)**: max(0, z), the standard hidden-layer activation in modern networks (Chapter 3).
- **Representation uncertainty**: Posterior variance of a generative model's latent cell embedding (as in scVI), distinct from calibrated predictive uncertainty over unseen downstream interventions (Chapter 21).
- **Residual connection**: Skip connection adding a block's input directly to its output (`y = F(x) + x`) to preserve gradient flow in deep networks (Chapter 9).
- **Retrieval-augmented virtual cell**: Hybrid architecture pairing a learned perturbation decoder with a non-parametric memory of observed reference compounds so predictions are corrected or voted over nearest neighbors without retraining model weights (Chapter 23).
- **Reverse complement**: Complementary DNA strand read in the 5′-to-3′ direction, used for training augmentation and strand-averaged test prediction (Chapter 8).
- **Reverse-complement equivariance**: Mathematical property guaranteeing that reversing and complementing input DNA produces a deterministic, symmetric mapping of model representations and predictions (Chapter 16).
- **RNA velocity**: Kinetic inference of short-term transcriptional direction from spliced and unspliced (intronic) mRNA ratios, sensitive to multi-regime kinetics and time-varying splicing or degradation rates (Chapters 18, 21).
- **Robustness–capacity trade-off**: Empirical tension under the measurement-noise scaling law in which rank-value transformers resist shallow-depth noise better than PCA while count-aware VAEs such as scVI retain higher asymptotic biological information capacity (Chapter 19).
- **RoPE (Rotary Position Embedding)**: Relative positional encoding rotating query and key vectors in phase space according to token offset (Chapter 11).

---

## S

- **SATURN**: Cross-species single-cell integration model mapping species-specific genes onto shared ESM-2 protein-anchored macrogenes to transfer annotations across distant vertebrates (Chapter 20).
- **scATAC-seq**: Single-cell transposase-accessible chromatin sequencing mapping open promoters and distal enhancers as near-digital diploid insertion counts across individual nuclei (Chapter 18).
- **scBERT**: Full-transcriptome single-cell encoder (~7M parameters, 1.13M human cells) pairing 200-d `gene2vec` embeddings and 7-bin expression tokens with O(N) Performer linear attention across >16,000 genes (Chapter 19).
- **scDEED**: Permutation-based statistical diagnostic identifying dubious cells in 2D UMAP or t-SNE embeddings by testing neighborhood distance correlations (Chapter 18).
- **scDFM**: Distributional flow-matching perturbation model pairing dynamic maximum mean discrepancy (MMD) regularization with a PAD-Transformer to predict combinatorial perturbation distributions (Chapter 21).
- **scDifformer**: 24-layer pretrained single-cell transformer augmented with discrete diffusion post-training, illustrating modest accuracy gains (+0.0045) with tissue-dependent heterogeneity (Chapter 21).
- **scDiffusion**: Conditional latent diffusion model operating in SCimilarity's 128-d embedding space with multi-classifier guidance to synthesize targeted cell states and developmental intermediates (Chapter 21).
- **scEval**: Eight-task single-cell foundation model benchmark reporting no significant correlation (P > 0.05) between pretraining scale and downstream performance and sharp gaps in pathway recovery relative to scWGCNA (Chapter 22).
- **scFoundation**: A 100M-parameter unimodal scRNA-seq foundation model (50.0M cells, 19,264 genes) combining continuous scalar value projections, T/S depth tokens, and an asymmetric xTrimoGene encoder–decoder (Chapter 19).
- **scGAN / cscGAN**: Implicit adversarial generative models synthesizing single-cell expression profiles (and cell-type-conditioned profiles in cscGAN) without an explicit parametric count likelihood (Chapter 21).
- **scGen**: Variational autoencoder applying linear perturbation difference vectors (δ) in latent space to transfer drug and cytokine responses across cell types (Chapters 21, 25).
- **scGPT**: A 12-layer FlashAttention transformer pretrained on 33.0M non-disease human cells using binned non-zero counts (cap 1,200), `<cls>`, and generative GEP/GEPC masked expression prompts (Chapter 19).
- **scGPT-spatial**: Spatially adapted extension of scGPT pretrained on SpatialHuman30M with a Mixture-of-Experts decoder spanning multiple spatial transcriptomics platforms (Chapter 20).
- **Schrödinger bridge**: Entropy-regularized stochastic optimal-transport formulation finding the most likely continuous diffusion trajectory connecting observed source and target single-cell distributions (Chapter 21).
- **SciBERT**: Scientific encoder pretrained from scratch on 1.14M Semantic Scholar papers (82% biomedical) with a domain vocabulary sharing 42% overlap with general BERT (Chapter 11).
- **SCimilarity**: Metric-learning MLP autoencoder trained via triplet loss for rapid whole-atlas cell-state retrieval (ρ = 0.77), explicitly flagging out-of-distribution query cells (Chapter 19).
- **scLong**: 1B-parameter hierarchical Performer single-cell foundation model (48M cells) combining top expressed genes, low-expression gene pools, and Gene Ontology graph-convolutional priors (Chapter 19).
- **SCMBench**: Cross-species and multimodal single-cell benchmark demonstrating that lightweight `scVI` adapters on frozen foundation models boost mouse multi-omic integration by >65% (Chapters 20, 22).
- **scPRINT / scPRINT-2**: ESM-2-anchored single-cell foundation models achieving strong gene-regulatory-network recovery on modest compute (single A40 GPU in scPRINT) and scaling to 350M cells across 16 species in scPRINT-2 (Chapter 20).
- **scTab**: Feature-attention tabular neural network supervised on 22.2M donor-disjoint human cells (164 fine cell types) reaching 0.830 ontology-corrected macro-F1, ahead of XGBoost (0.813) and fine-tuned scGPT (0.749) (Chapters 19, 22).
- **scTour**: Latent neural ordinary differential equation model inferring continuous developmental pseudotime and transcriptomic vector fields directly from scRNA-seq snapshots (Chapter 21).
- **scTranslator**: 117M-parameter FAVOR+ cross-modal transformer trained on 2.41M CITE-seq pairs translating single-cell mRNA profiles into surface-protein abundances (Chapter 20).
- **scVelo**: Dynamical RNA-velocity framework solving gene-specific transcription, splicing, and degradation kinetics via expectation–maximization without assuming steady state (Chapter 21).
- **scVI / scANVI / scArches**: Family of count-aware negative-binomial variational autoencoders for unsupervised batch integration (scVI), semi-supervised annotation (scANVI), and architectural-surgery reference mapping (scArches), complemented by multimodal totalVI, PeakVI, and spatial DestVI (Chapters 18, 21).
- **scVI adapter**: Lightweight count-aware variational autoencoder module grafted onto frozen foundation-model embeddings (as in UCE-scVI) to correct batch and species shifts without full retraining (Chapters 20, 22).
- **scVIDR**: Variational autoencoder model that learns cell-type perturbation vectors via latent ordinary least squares regression and log-linear dose interpolation across multi-dose chemical screens such as mouse liver TCDD snRNA-seq ([Kana et al. 2023](https://doi.org/10.1016/j.patter.2023.100817)) (Chapter 23).
- **SegmentNT**: Nucleotide Transformer encoder coupled to a 1D U-Net decoder predicting 14 functional element classes at 1-bp resolution across up to 50 kb (Chapter 15).
- **Sei**: Non-transformer dual-path residual dilated CNN + 256 × 16 B-spline model predicting 21,907 chromatin profiles (9,471 TF, 10,064 histone, 2,372 accessibility) mapped to 40 sequence classes (Chapter 10).
- **Selective state-space model (SSM)**: Input-gated linear-time sequence architecture (such as Mamba and Caduceus) avoiding quadratic attention cost (Chapter 4).
- **Self-attention**: Mechanism computing normalized pairwise relevance weights (softmax(QKᵀ / √d)) across all sequence positions simultaneously (Chapter 4).
- **Sequence-to-function model**: Neural network predicting biochemical chromatin states, transcription factor binding, or reporter activity directly from raw DNA sequence (Chapter 8).
- **SIFT (Sorting Intolerant From Tolerant)**: Ortholog-based missense predictor scoring amino acid substitutions from 0 to 1 (`< 0.05` deleterious) (Chapter 6).
- **Signal dilution**: When few genes respond to a perturbation, averaging errors over thousands of genes can obscure the response. In Replogle K562, an average of 3.25 genes per perturbation showed differential expression. See Technical duplicate (Chapter 22).
- **Signal, Bounds, and Baselines (SBB)**: Perturbation evaluation protocol incorporating strong learned baselines (multi-output linear regression, global epistasis, target scaling) alongside calibrated weighted metrics (Chapter 22).
- **Sketched-Isotropic-Gaussian Regularizer (SIGReg)**: SIGReg discourages hidden representations from collapsing to a constant. It projects a batch of vectors onto randomly chosen directions and penalizes deviation from a standard normal distribution along those directions. A finite set of projections does not certify a joint Gaussian distribution ([Maes et al. 2026](https://doi.org/10.48550/arxiv.2603.19312), preprint). (Chapter 24)
- **SMILES (Simplified Molecular-Input Line-Entry System)**: Linear ASCII text notation encoding a molecule's atoms, bonds, rings, aromaticity, and stereochemistry; multiple distinct valid strings (canonical, Kekulé, or atom-renumbered) can represent the exact same compound (Chapter 23).
- **SMILES serialization fragility**: Failure mode in token-based virtual cell models where chemically identical molecules encoded as Kekulé or randomized valid SMILES strings yield collapsed response correlations (`r = 0.291–0.331`) and up to 73.3% predicted gene sign flips ([Choi 2026](https://doi.org/10.26434/chemrxiv.15013466/v1), preprint) (Chapter 23).
- **Sparse autoencoder (SAE)**: Dictionary-learning interpretability tool decomposing dense hidden states into monosemantic features for ORFs, introns, exon boundaries, and frameshifts in DNA models (Evo 2) and pathway programs in single-cell transformers (Chapters 16, 22).
- **Sparse autoencoder (SAE) feature**: Dictionary-learned latent unit extracted from single-cell foundation models (such as Geneformer v2 and scGPT); despite 31–52% biological-ontology alignment, only 6.2% (3/48) of TRRUST transcription factors trigger target-specific SAE responses under CRISPR perturbation (Chapter 22).
- **SpeciesLM**: Species-conditioned fungal DNA masked language model (1,500 genomes / 806 species) recovering regulatory motifs where sequence homology breaks down (Chapter 14).
- **Splice site**: Exon-intron boundary sequence (`GT` donor, `AG` acceptor, branch point) guiding pre-mRNA splicing (Chapter 5).
- **SpliceAI / SpliceAI2**: SpliceAI-10k: 32-layer (16-residual-block) dilated CNN predicting acceptor, donor, or neither over ±5,000 nt; SpliceAI2: 196-kb MetaFormer predicting junction matrices and Viterbi transcripts (Chapter 10).
- **SpliceTransformer (SpTransformer)**: CNN + 8-layer Sinkhorn Transformer over 9,000-nt inputs predicting tissue-specific splice class and usage across 15 GTEx tissues (Chapter 10).
- **Squidiff**: Conditional diffusion model synthesizing single-cell expression profiles across continuous differentiation trajectories and combinatorial environmental or chemical perturbations (Chapter 21).
- **Stack**: In-context single-cell foundation model attending across multi-cell prompts (256–512 cells across 100 modules) to adapt to unseen perturbation contexts without gradient updates (Chapter 21).
- **State (SE / ST)**: Arc Institute two-module set-level transformer pairing a State Embedding (SE) encoder with a State Transition (ST) attention solver operating over matched cell populations across Tahoe-100M, Parse-PBMC, and Replogle-Nadig, while losing roughly 1/3 of 1-step accuracy across 18-step embryonic rollouts in Devo (Chapters 21, 24, 25).
- **State-space model (SSM)**: Recurrent sequence model evolving a fixed-size hidden state h(t) across positions in O(L) time (Chapter 16).
- **StateXDiff**: Cell-state-contextualized 85M-parameter AdaLN-Zero diffusion transformer combining Uni-Mol, L1000, and HeteroSAGE drug representations with a quality-gated pseudo-protein view for single-cell perturbation prediction ([Shi et al. 2026a](https://doi.org/10.48550/arxiv.2605.16104), preprint) (Chapter 23).
- **Static-to-predictive gap**: Fundamental distinction between reconstructing static observational cell-state distributions P(X) and accurately predicting temporal transitions or counterfactual interventions P(X' | X, do(a)) (Chapter 21).
- **STORIES**: Spatial-temporal optimal-transport model combining expression Wasserstein distance with rotation-invariant spatial Gromov–Wasserstein geometry to learn continuous Waddington potentials (Chapter 21).
- **Structural variant (SV)**: Genomic alteration >50 bp, including unbalanced CNVs (deletions, duplications), insertions, repeat expansions, inversions, and translocations (Chapter 5).
- **Subcellular spatial transcriptomics**: Intact-tissue profiling at submicron to few-micron resolution via sequencing-based arrays (sST: Stereo-seq, Visium HD) or cyclic fluorescence imaging (iST: Xenium, CosMx) (Chapter 18).
- **SUCCEED**: Multi-resolution U-Net + Transformer sequence model pretrained across 6,389 ENCODE tracks and transferred across sequence scales from 131 kb to 2 Mb and 3D Hi-C contacts (Chapter 15).
- **Synergistic Information Score (SIS)**: Information-theoretic benchmark score quantifying whether multimodal fusion provides genuine predictive gain over the best individual modality (positive at 20–60 μm spatial niche scales, negative in lung cell-composition regression) (Chapter 20).
- **Synonymous variant**: Coding SNV altering a codon without changing the encoded amino acid (Chapter 5).
- **Systema**: Perturbation benchmark framework centering evaluation around the perturbed centroid to separate gene-specific transcriptional effects from shared stress and cell-cycle shifts (Chapters 22, 25).
- **Systematic perturbation variation**: Shared, non-specific transcriptional shift across perturbations—such as G1 cell-cycle arrest in Replogle RPE1 (46% versus 25% controls)—that inflates naive control-referenced metrics unless centered via Systema (Chapters 22, 25).

---

## T

- **Tahoe-100M**: Gigascale chemical perturbation atlas profiling 100.6M minimally filtered (95.6M fully filtered) single cells across 47 cancer cell lines, 379 drugs, and 52,886 line–drug–dose conditions (Chapters 21, 23, 25).
- **Tahoe-x1**: 3B-parameter perturbation-trained single-cell foundation model built atop 266M profiles with Morgan-fingerprint `<drug>` tokens and fused Triton kernels achieving Model FLOPs Utilization (MFU) near 0.43 (Chapters 19, 23, 25).
- **Tanimoto similarity**: Jaccard overlap coefficient `|A ∩ B| / |A ∪ B|` computed between binary molecular fingerprints (such as Morgan or MACCS) to quantify structural similarity between two chemical compounds on a 0 to 1 scale (Chapter 23).
- **Task complexity asymmetry**: Empirical retrieval principle demonstrated in Hepa-RAFT whereby a concentrated molecular objective (transcriptional residual correction) peaks under a single matched similarity channel (`P_Δ`), whereas a composite clinical phenotype (DILI liability) improves monotonically by aggregating complementary multi-channel evidence (`M + P_raw + A + T`) ([Choi & An 2026](https://openreview.net/forum?id=adMExMpBnp), ICML 2026 GenBio Workshop) (Chapter 23).
- **Technical duplicate**: In perturbation prediction, a technical duplicate is a baseline that splits cells exposed to the same perturbation in one experiment into two halves and uses one half to predict the other. Miller and colleagues used it as a positive control to test whether metrics detect the response shared by the two halves ([Miller et al. 2026](https://doi.org/10.1038/s41587-026-03307-w)). (Chapter 22)
- **TERRA**: Spatial Joint-Embedding Predictive Architecture (JEPA) pretrained on HST-Corpus-112M that predicts masked spatial niche representations in latent space rather than raw gene counts (Chapter 20).
- **TF-MoDISco**: Global attribution clustering algorithm that aggregates per-base importance seqlets into non-redundant consensus motifs (Chapter 8).
- **TissueFormer**: Multicellular transformer aggregating sets of cells (N = 1 to 64) to classify brain regions and tissue states, demonstrating that context aggregation can rival pretraining at large sample sizes (Chapter 20).
- **Tn5 / DNase-I bias factorization**: Explicit modeling and subtraction of intrinsic enzymatic sequence cleavage bias in ChromBPNet to isolate true transcription factor footprints (Chapter 9).
- **Topologically associating domain (TAD)**: Megabase-scale (0.5–2 Mb) 3D chromatin interaction domain typically bounded by convergent CTCF sites (Chapter 16).
- **Training data**: Labeled or unlabeled biological examples used to fit model parameters (Chapter 1).
- **TraitGym**: Benchmark of 113 Mendelian and 83 complex human non-coding traits evaluating zero-shot variant effect prediction against conservation baselines (Chapter 14).
- **Trajectory identifiability (timing shift, redirection, off-trajectory state)**: Problem of distinguishing from destructive single-cell data whether a developmental perturbation slows a normal clock, reroutes progenitors onto another valid wild-type lineage, or creates a sustained abnormal state outside the wild-type manifold, requiring carry-forward baselines, clonal barcoding, functional readouts, or stage-shifted controls (Chapter 24).
- **TranscriptFormer**: Generative autoregressive cross-species foundation model (302M active params, up to 112.0M cells across 12 species / 1.53 billion years) pairing ESM-2 gene tokens with coupled gene and zero-truncated Poisson count heads (Chapter 20).
- **Transition closure**: For the same starting cell state, a model predicts the effects of changing two genes in sequence and of changing both at once. The distance between the predictions measures how far the two routes diverge. Each prediction is assessed against the measured double perturbation separately ([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint). (Chapters 24, 25)
- **Type 1 circularity**: Benchmark leakage in which identical variants appear in both training data (directly or via constituent tools) and test evaluation (Chapter 7).

---

## U

- **U-Net hybrid**: Encoder-decoder architecture with skip connections combining wide global context with fine spatial resolution (Chapter 4).
- **UMI (Unique Molecular Identifier)**: Random oligonucleotide tag incorporated into each cDNA molecule via barcoded primers before amplification so PCR duplicates collapse to a single molecule count (Chapter 18).
- **UniCure**: Multimodal drug-response model pairing UCE LoRA adaptation with chemical embeddings to achieve strong few-shot patient-tumor prediction (r ≈ 0.84–0.98 from 5% patient data) and survival stratification in lung and breast cancers (Chapter 22).
- **UniPert-G2CP**: Contrastive compound–protein representation model (ECFP aligned with ESM2 and Smith–Waterman GNN over 53,963 interactions) paired with Genetic-to-Chemical Pretraining (G2CP) that transfers CRISPR perturbation knowledge into low-data chemical response prediction ([Li et al. 2026f](https://doi.org/10.1016/j.cell.2026.06.005)) (Chapter 23).
- **Universal Cell Embedding (UCE)**: 33-layer (>650M parameter) cross-species transformer pretrained on 36M cells across 8 species by projecting expression-weighted genes in chromosomal order through frozen ESM-2 protein embeddings (Chapter 20).

---

## V

- **Vanishing gradient**: Exponential decay of backpropagated gradients through saturating activations across deep layers (Chapter 3).
- **Variant of uncertain significance (VUS)**: ACMG/AMP classification for a variant lacking sufficient evidence to be called pathogenic or benign (Chapter 5).
- **VCBench**: Five-dimension virtual-cell evaluation suite auditing 5 foundation models against classical baselines, finding 0 models reaching Level 3 (beating baselines on ≥3 dimensions) (Chapter 22).
- **VCWorld**: White-box biological perturbation reasoning system combining an open-world biomedical knowledge graph, outcome-stratified analogue retrieval, and stepwise LLM reasoning classification over GeneTAK drug–gene triplets ([Wei et al. 2025b](https://doi.org/10.48550/arxiv.2512.00306), preprint) (Chapter 24).
- **veloVI**: Variational-inference formulation of RNA velocity providing posterior uncertainty estimates over gene-specific kinetic rates and per-cell velocity vectors (Chapter 21).
- **Virtual Cell World Model (VCWM)**: World-model framework formalized by the 6-tuple `(O, S, C_bio/C_obs, A, G_t, T_Δt)` and `NC1–NC5` verification criteria, framing virtual cells as latent dynamical systems jointly learning state representations, callable transition operators, and intervention policies ([Yu et al. 2026b](https://doi.org/10.21203/rs.3.rs-10404367/v1), preprint) (Chapters 21, 24).
- **VirTues**: Spatial-proteomics vision transformer combining ESM-2 marker-protein embeddings with sparse attention across >5,100 patients and 32 cohorts (IMC, CODEX, Orion, MIBI) (Chapter 20).

---

## W

- **Weight**: Learned parameter controlling the strength and sign of an input connection (Chapter 3).
- **Weight sharing**: Reusing identical filter parameters at every coordinate to preserve translation invariance and cut parameter count (Chapter 4).
- **Whole-cell model**: Multi-algorithmic simulation integrating DNA replication, transcription, translation, metabolism, and cell division into one coupled state updated over time (first achieved for 525-gene *Mycoplasma genitalium* and extended in 4D to *JCVI-syn3A*) (Chapter 25).
- **Whole-exome sequencing (WES)**: Targeted sequencing of protein-coding exons (~1.5% of the genome) (Chapter 5).
- **Whole-genome sequencing (WGS)**: Sequencing across coding and non-coding DNA genome-wide (Chapter 5).

---

## X

- **XPert**: Dual-branch transformer pairing baseline cell self-attention with cell-query to drug-atom, biological-graph, dose, and time cross-attention for warm, cold-drug, and cold-cell bulk L1000 perturbation prediction ([Guo et al. 2026b](https://doi.org/10.1038/s42256-025-01165-w)) (Chapter 23).

---

## Z

- **Zero-donor ceiling**: Empirical generalization boundary observed in CellFlow where perturbation predictions match experimental responses when a cytokine is seen in ≥1 donor but fail to beat baselines for completely unseen cytokines (Chapter 21).
- **Zero-order hold discretization**: Exact transformation `Ā_t = exp(Δ_t A)` converting continuous state-space dynamics into discrete recurrence steps controlled by Mamba's input-dependent step size `Δ(t)` (Chapter 16).
- **Zero-shot learning**: Scoring variants or sequences directly from pretrained likelihood ratios or embeddings without task-specific labeled fine-tuning (Chapter 12).
- **Zonation**: Spatially organized gradient of gene expression and metabolic specialization across an anatomical unit, such as portal-to-central hepatocyte programs in the liver lobule (Chapters 20, 25).
