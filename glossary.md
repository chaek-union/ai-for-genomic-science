# Glossary

This alphabetical glossary consolidates the key computational, statistical, and genomic terms introduced in **bold** across Chapters 1–17 of *AI for Genomic Science*. Each entry notes the chapter or chapters where the term is introduced or developed.

---

## A

- **AbSplice**: Tissue-specific aberrant splicing predictor combining SpliceAI, MMSplice, SpliceMap, and optionally accessible-tissue RNA-seq (lifting GTEx precision at 20% recall from 12% to ~60%) (Chapter 10).
- **Activation function**: Nonlinear map applied to a neuron's weighted sum (ReLU, sigmoid, tanh) (Chapter 3).
- **Active learning**: Closed-loop experimental strategy in which models select the most informative next wet-lab assays (Chapter 1).
- **Agent-based modeling**: Spatial simulation modeling individual cells as autonomous agents with internal molecular states, diffusion-coupled environments, and division or death rules that generate emergent tissue zones (Chapter 20).
- **AI Virtual Cell (AIVC)**: Community roadmap pairing multi-scale Universal Representations (URs) with Decoder and Manipulator Virtual Instruments (VIs) to simulate cellular states and perturbation transitions *in silico* (Bunne et al. 2024) (Chapters 1, 17).
- **Akita / Orca / C.Origami**: Sequence-to-3D neural architectures predicting Hi-C/Micro-C chromatin contact maps from 1 Mb to 256 Mb and forecasting structural-variant TAD rewiring (Chapters 9, 14).
- **Aleatoric uncertainty**: Irreducible uncertainty stemming from biological stochasticity or experimental measurement noise (Chapter 2).
- **ALiBi (Attention with Linear Biases)**: Positional encoding mechanism adding a distance-proportional linear penalty to attention scores, enabling length extrapolation beyond training windows in models such as DNABERT-2 (Chapters 11, 13).
- **Allele frequency**: Proportion of chromosomes in a population carrying a specific allele; purifying selection enriches deleterious alleles at low frequencies (Chapter 5).
- **AlphaGenome / AlphaGenome 2**: Unified 1-Mb U-Net + sequence-parallel Transformer models predicting 11 regulatory modalities at up to 1-bp resolution, extended in AlphaGenome 2 with FiLM single-cell expression conditioning (Chapter 10).
- **AlphaGenome Atlas (AVI)**: Genome-wide *in silico* mutagenesis catalog scoring ~9 billion human SNVs and >100 million indels alongside the 18-feature AlphaGenome Variant Impact (AVI) composite score (Chapter 15).
- **Ambient RNA**: Cell-free cytoplasmic mRNA released from lysed cells into suspension and co-encapsulated across droplets, estimated and subtracted by tools such as SoupX and CellBender (Chapter 18).
- **Analytic Pearson residuals**: Closed-form variance-stabilized residuals derived under a negative binomial sampling null that prevent depth-confounded false discoveries without SCTransform's iterative slope overspecification (Chapter 18).
- **Artificial intelligence (AI)**: Computational methods designed to perform tasks associated with reasoning, perception, or decision-making (Chapter 1).
- **Artificial neuron**: Computational unit computing a weighted sum plus bias followed by a nonlinear activation (generalizing the step-function perceptron) (Chapter 3).
- **ATAC-seq (Assay for Transposase-Accessible Chromatin using sequencing)**: Genome-wide assay using Tn5 transposase insertion to map open chromatin in bulk populations or single nuclei (Chapters 5, 8).
- **Attention mechanism**: Differentiable routing operation weighting every token's Value vector by softmax-normalized Query–Key compatibility (`softmax(QKᵀ / √d_k)V`) (Chapter 11).
- **Attention weight**: Softmax-normalized score (0 to 1) quantifying how strongly a query genomic bin aggregates features from a key bin; hypothesis-generating without establishing physical looping on its own (Chapter 10).
- **AUROC / AUPRC**: Area under the receiver operating characteristic curve and area under the precision–recall curve; AUPRC is critical under the 2–8% positive-class imbalance of genomic chromatin benchmarks (Chapter 8).

---

## B

- **Backpropagation**: Chain-rule algorithm computing exact loss gradients for all network weights in one backward sweep (Chapter 3).
- **Basenji / Basenji2**: Quantitative dilated-CNN track models reading 131,072-bp windows to predict 128-bp binned CAGE, DNase, and ChIP tracks (Basenji: 4,229 human tracks; Basenji2: 5,313 human + 1,643 mouse tracks) (Chapter 9).
- **Basset**: Three-convolutional-layer CNN trained on 600-bp windows across 164 DNase-seq cell types (mean AUROC 0.895, AUPRC 0.561) with rapid transfer learning and SAD variant scoring (Chapter 9).
- **Batch effect**: Systematic technical variation introduced by processing samples across different donors, chemistries, days, or laboratories that can exceed biological variation without integration (Chapter 18).
- **Bayesian inference**: Updating probability distributions over hypotheses given observed data via Bayes' theorem (Chapter 2).
- **BEND**: Seven-task human DNA language model benchmark (512 bp–100 kb) evaluating frozen embeddings with a 2-layer CNN head against supervised baselines (Marin et al. 2024) (Chapter 12).
- **Bias**: Learned scalar offset shifting a neuron's activation threshold (Chapter 3).
- **Bidirectional LSTM**: Paired forward and backward recurrent layers combining upstream and downstream sequence context (Chapter 4).
- **BiMamba**: Bidirectional Mamba block processing a DNA sequence in forward and reverse directions with shared projection weights at O(L) complexity (Chapter 16).
- **Binary cross-entropy**: Natural-log negative log-likelihood loss for binary classification (Chapter 3).
- **BioBERT**: Biomedical encoder initialized from general BERT-Base and continually pretrained on PubMed abstracts (4.5B words) and PMC full texts (13.5B words) (Chapter 11).
- **Borzoi**: 524-kb CNN–Transformer–U-Net model predicting 32-bp RNA-seq coverage and epigenomic tracks (7,611 human tracks), unifying expression, splicing, and polyadenylation (Chapter 10).
- **BPNet / ChromBPNet**: Base-pair-resolution dilated residual CNNs without pooling predicting 1-bp ChIP-nexus or bias-factorized ATAC/DNase profiles via dual shape and log-count heads (Chapter 9).
- **Byte-pair encoding (BPE) / WordPiece**: Data-driven subword tokenization algorithms merging frequent character or nucleotide pairs into a compact variable-length vocabulary (for example, 4,096 tokens in DNABERT-2, 601 in GROVER, and 32,000 in GENA-LM) that handles rare biomedical terms without out-of-vocabulary failure (Chapters 11, 13).

---

## C

- **CADD (Combined Annotation Dependent Depletion)**: Genome-wide deleteriousness predictor contrasting fixed/nearly fixed human-derived alleles (DAF ≥95%) against simulated *de novo* mutations via L2 logistic regression (v1.1–v1.7) (Chapter 7).
- **Caduceus-Ph / Caduceus-PS**: Bidirectional, reverse-complement-equivariant DNA SSMs (470K–7.7M parameters, up to 131 kb) using post-hoc RC conjoining (Ph) or channel-split parameter-sharing MambaDNA blocks (PS) (Chapter 16).
- **CAGE (Cap Analysis of Gene Expression)**: Assay capturing 5′-capped mRNA ends to quantify transcription start site locations and expression levels (distinct from full-length exon-level RNA-seq coverage) (Chapter 9).
- **Calibration**: Agreement between a model's stated confidence probabilities and empirical accuracy rates (Chapter 2).
- **Candidate cis-regulatory element (cCRE)**: Biochemically annotated non-coding DNA element (promoter, enhancer, silencer, or insulator) defined by chromatin accessibility, histone marks, and CTCF binding (Chapter 5).
- **CARBON**: Llama 3-based 3B and 8B autoregressive 6-mer DNA language model using staged cross-entropy to FNS training and reaching up to 786 kb on Genomic-NIAH (Chapter 17).
- **Causal inference**: Frameworks and experimental designs for distinguishing cause-and-effect from observational association (Chapter 1).
- **Cell barcoding**: Molecular tagging attaching a cell-specific DNA barcode and per-molecule UMI to transcripts prior to pooling, enabling demultiplexing and PCR deduplication (Chapter 18).
- **Cell embedding**: A fixed-length dense vector representing a cell's transcriptional state, extracted by mean pooling over gene tokens (Geneformer v1) or a dedicated `<CLS>`/`<cls>` token (Geneformer v2, scGPT, UCE) (Chapter 19).
- **ChIP-seq (Chromatin Immunoprecipitation Sequencing)**: Genome-wide assay mapping transcription factor binding sites or histone modifications across DNA in a given biosample (Chapters 5, 8).
- **Chromatin accessibility**: Physical openness of DNA to transcription factors and nucleases, measured genome-wide by DNase-seq or ATAC-seq (Chapter 8).
- **CITE-seq / WNN**: Multimodal assay pairing scRNA-seq with DNA-barcoded surface antibodies, integrated via Weighted Nearest Neighbors (WNN) that weight RNA and protein modalities per cell (Chapter 18).
- **Classifier-free guidance**: Generative sampling technique steering masked diffusion or autoregressive sequence models (such as NTv3 MDLM) toward target cell-type activity without a separate classifier head (Chapter 17).
- **ClinGen PP3/BP4 calibration**: Probabilistic mapping of continuous computational predictor scores to ACMG/AMP Supporting, Moderate, or Strong pathogenic/benign evidence using local positive likelihood ratios (Chapter 7).
- **Composition effect**: Apparent fold change in bulk gene expression caused by shifting cell-type proportions when intracellular expression per lineage stays constant (Chapter 18).
- **Confounding**: Spurious association produced when an unmeasured third variable influences both predictor and outcome (Chapter 1).
- **Contextualized embedding**: Context-dependent token vector conditioned on all surrounding tokens in a passage, separating distinct senses of polysemous words such as `expression` or `CAT` (Chapter 11).
- **Contiguous span masking**: Masking *k* consecutive overlapping k-mer tokens simultaneously in DNABERT so neighboring overlapping tokens do not leak the hidden sequence (Chapter 13).
- **Contribution weight matrix (CWM)**: Base-level attribution motif representation introduced in BPNet that scales motif letters by their actual model contribution scores (Chapter 9).
- **Convolutional filter**: Learnable weight matrix sliding across one-hot DNA sequence to detect degenerate sequence motifs or higher-order motif combinations (Chapter 9).
- **Convolutional neural network (CNN)**: Architecture sliding shared local weight filters across sequences or images to detect position-independent patterns (Chapter 4).
- **Copy-number variant (CNV)**: Unbalanced structural variant (deletion or duplication, >50 bp) that alters DNA copy number and gene dosage; a subset of SVs (Chapter 5).
- **Credible interval**: Parameter range containing a specified fraction (such as 95%) of posterior probability mass (Chapter 2).
- **CREOLA**: Clinician-annotated evaluation framework quantifying hallucination (1.47%) and omission (3.45%) rates in LLM-generated clinical notes (Asgari et al. 2025) (Chapter 11).
- **CRISPR knockout / knockdown**: Targeted genome or transcriptional perturbation used to test causal gene function (Chapter 1).
- **Cryptic splice site**: Latent GT/AG-like sequence normally ignored by the spliceosome that can be activated by variants to induce aberrant splicing or pseudoexon inclusion (Chapter 10).

---

## D

- **DART-Eval**: Five-task regulatory DNA language model benchmark over 2.3M ENCODE cCREs and 1,443 HOCOMOCO motifs exposing counterfactual QTL gaps relative to ChromBPNet (Patel et al. 2024) (Chapter 12).
- **De novo variant**: Germline mutation present in an offspring but absent from both biological parents (~70 per human genome) (Chapter 5).
- **Decoder-only transformer**: Autoregressive architecture using a lower-triangular causal mask for next-token prediction and sequence design (Chapter 11).
- **Deep learning (DL)**: Subset of ML using multi-layered neural networks to learn hierarchical feature representations (Chapter 1).
- **Deep mutational scanning (DMS) / MAVE**: High-throughput experimental assay measuring functional consequences of thousands to millions of variants directly in cells, providing circularity-free benchmarks (Chapter 7).
- **Deep neural network**: Neural network composed of multiple sequential hidden layers (Chapter 3).
- **DeepSEA**: Deep learning–based SEQuence Analyzer; 3-conv-layer multitask CNN predicting 919 chromatin features (690 TF, 125 DHS, 104 histone) on central 200-bp bins inside 1,000-bp windows (Chapter 9).
- **Differentiable hybrid ODE model**: Mechanistic ordinary differential equation network (exemplified by CellBox) whose kinetic interaction weights are trained end-to-end by automatic differentiation against perturbation data (Chapter 20).
- **Dilated convolution**: Convolutional layer inserting regular gaps between filter taps so the receptive field expands exponentially with depth without increasing parameter count (Chapters 4, 9).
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

---

## E

- **Eigen**: Unsupervised spectral meta-predictor that learns annotation weights from unlabeled covariance structure without clinical training labels (Chapter 7).
- **ENCODE (Encyclopedia of DNA Elements)**: Consortium cataloging human regulatory elements (>926,000 cCREs in Phase 3; >2.37 million in Phase 4) via standardized epigenomic and transcriptomic assays (Chapter 8).
- **Encoder-only transformer**: Bidirectional architecture using full unmasked self-attention and masked language modeling for representation learning, NER, and classification (Chapter 11).
- **Enformer**: Hybrid CNN–Transformer (196,608 bp; 7 conv blocks + 11 × 8-head transformer blocks; 896 central 128-bp bins) predicting 5,313 human and 1,643 mouse CAGE and chromatin tracks (Chapter 10).
- **Enhancer**: Distal *cis*-regulatory DNA element that increases target-gene transcription in a cell-type- and stage-dependent manner via transcription factor recruitment (marked by H3K4me1 and H3K27ac when active) (Chapters 5, 8).
- **Ensemble learning**: Machine-learning approach combining multiple features or constituent models to reduce variance and systematic single-tool bias (Chapter 7).
- **Epigenome**: Chemical modifications to DNA and histones plus chromatin accessibility states that regulate gene expression without altering DNA sequence (Chapter 8).
- **Epistasis**: Non-additive interaction in which the phenotypic impact of one variant depends on alleles at other loci (Chapter 5).
- **Epistemic uncertainty**: Uncertainty arising from limited data or model disagreement, reducible with more observations (Chapter 2).
- **Epoch**: One full pass over the training dataset (Chapter 3).
- **ESM-2 / ESM3**: Self-supervised protein language models (8M–15B UniRef50 in ESM-2; 1.4B–98B multimodal sequence–structure–function in ESM3) illustrating dense evolutionary scaling (Chapter 12).
- **ESM-2 protein-anchored embedding**: Representing each protein-coding gene across arbitrary species by its frozen ESM-2 (15B) protein language model embedding (used in UCE, TranscriptFormer, and scPRINT), avoiding ortholog tables at the cost of excluding non-coding RNAs (Chapter 19).
- **Evo 1 / Evo 2**: Multi-hybrid StripedHyena / StripedHyena 2 causal single-nucleotide genome models (Evo 1: 7B parameters, 131 kb, 300B nt; Evo 2: 7B/40B parameters, 1 Mb, 9T nt OpenGenome2) (Chapter 16).
- **Evolutionary conservation**: Preservation of a DNA or amino acid sequence across species due to purifying selection against deleterious mutations (Chapter 6).
- **Exonic splicing enhancer (ESE) / Intronic splicing silencer (ISS)**: *Cis*-acting RNA sequence elements promoting exon inclusion or suppressing cryptic splice sites via RNA-binding proteins (Chapter 10).
- **Expected calibration error (ECE)**: Metric quantifying the gap between a model's predicted confidence probabilities and empirical accuracy, audited under taxonomic shift alongside epinet recalibration (Chapter 17).

---

## F
- **Factorized nucleotide-level supervision (FNS)**: Decoding and training objective that marginalizes a 6-mer probability distribution `P(b_j) = ∑_{v: v_j=b} p(v)` to recover single-nucleotide variant resolution without sacrificing 6-fold token compression (Chapter 13).

- **Fast Fourier transform (FFT)**: Algorithm evaluating length-L convolutions via frequency-domain multiplication in O(L log L) time (Chapter 16).
- **Feature map**: Output vector recording filter activation scores across sequence positions (Chapter 4).
- **Few-shot learning**: Adapting a pretrained model to a new genomic task using only 5–100 labeled examples via regularized tuning, embedding similarity, or prompting (Chapter 12).
- **Filter / kernel**: Small matrix of learnable weights scanned across an input sequence (Chapter 4).
- **FlashAttention**: Hardware-aware exact self-attention algorithm tiling `Q × Kᵀ` matrix blocks inside GPU SRAM to eliminate materializing the full `L × L` attention matrix in main memory (Chapters 11, 16).
- **Flux balance analysis (FBA)**: Constraint-based linear programming method maximizing a cellular objective (b = cᵀ · v) subject to stoichiometric steady-state mass conservation (S · v = 0) and capacity bounds (v_min ≤ v ≤ v_max) (Chapter 20).
- **Forward propagation**: Layer-by-layer computation transforming inputs into output predictions (Chapter 3).
- **Foundation model**: Large-scale model pretrained via self-supervision on broad unlabeled biological or text corpora and adapted across diverse downstream tasks (Chapters 1, 12).
- **Frameshift indel**: Coding insertion or deletion whose length is not a multiple of 3 bp, shifting all downstream codons (Chapter 5).
- **Frozen probing**: Evaluating or deploying a pretrained backbone with all weights locked, training only a lightweight linear, MLP, or shallow CNN readout head (Chapter 12).

---

## G

- **GENA-LM / ModernGENA**: Long-window BPE DNA encoders (4.5–36 kb BigBird/RMT on T2T-CHM13 in GENA-LM; ModernBERT across 443 vertebrate assemblies in ModernGENA) (Chapter 14).
- **Gene-identity confounding (Type 2 circularity)**: Benchmark artifact in which predictors achieve high global AUROC by memorizing gene-level pathogenic/benign label ratios while failing to separate variants within a gene (Chapter 7).
- **GeneBayes (s_het)**: Empirical Bayes estimate of heterozygous fitness cost per gene that overcomes LOEUF's statistical power loss in short genes (Chapter 6).
- **Geneformer v1 / v2**: Corpus-median rank-value-encoded single-cell transformers scaling from v1 (10M params, 2,048 context, 29.9M total / 27.4M filtered cells, mean pool) to v2 (103.9M cells, 4,096 context, `<CLS>`/`<EOS>`, up to 316M params, 4-bit QLoRA and 8-bit quantization) (Chapter 19).
- **GenePT**: Text-based baseline embedding NCBI gene summaries via a general language model, reaching 0.82 AUC on gene–gene interactions with logistic regression (Chapter 19).
- **GENERator-v2**: 1B–3B autoregressive 6-mer DNA foundation model (98 kb) pairing FNS marginalization with gene-centric packing (GCP) to match Evo 2-7B at 0.942 ClinVar AUPRC (Chapter 17).
- **GenoJEPA**: 52M non-generative joint-embedding predictive architecture (16-bp patches + ModernBERT + SIGReg) outperforming 494M NT-v2 across 55 genomic tasks without token reconstruction (Chapter 14).
- **Genos**: Human pangenome 1-Mb mixture-of-experts (MoE) DNA model (1.25B/10.27B total, 0.33B/2.87B active parameters) trained on 636 complete human haplotypes from HPRC, HGSVC, and CEPH (Chapter 17).
- **GERP++ (Genomic Evolutionary Rate Profiling)**: Rejected-substitution score (`RS = n(1 − r)`) bounded above by the neutral branch length of the species alignment (Chapter 6).
- **Gnocchi**: Whole-genome 1 kb human mutational constraint score computed from 76,156 gnomAD genomes for coding and non-coding prioritization (Chapter 6).
- **GPN / GPN-MSA / GPN-Star**: Single-nucleotide DNA language models advancing from Brassicales plants (GPN) to 100-vertebrate whole-genome MSA conditioning (GPN-MSA, 86M) and phylogeny-aware clade attention (GPN-Star, 200M) (Chapter 14).
- **Gradient**: Vector of partial derivatives pointing in the direction of steepest loss increase (Chapter 3).
- **Gradient attribution**: Differentiating predictions with respect to inputs (such as one-hot DNA) to score nucleotide importance (Chapter 3).
- **GROVER**: Human sequence-only 12-layer BERT encoder using a frequency-balanced 601-token BPE vocabulary (~2.1 kb window, 2.2% masking) (Chapter 14).
- **GUANinE v1.1**: Multi-task benchmark revealing complementarity between supervised sequence-to-function models (leading chromatin propensity) and unsupervised genomic language models (leading evolutionary conservation) (Chapter 17).
- **GUE (Genome Understanding Evaluation)**: Standardized 28-dataset, 7-task genomic benchmark (70–1,000 bp; GUE+ to 10 kb) for comparing DNA foundation models (Zhou et al. 2024) (Chapter 12).

---

## H

- **Haploinsufficiency**: Genetic mechanism in which loss of one functional gene copy is insufficient for normal physiology, causing dominant disease (Chapter 6).
- **Hi-C**: Genome-wide chromosome conformation capture mapping pairwise 3D nuclear contacts, TADs, compartments, and enhancer-promoter loops (Chapter 5).
- **Hidden layer**: Intermediate layer of neurons between inputs and outputs that learns feature representations (Chapter 3).
- **Homology leakage**: Benchmark evaluation bias arising when paralogs, shifted copies, or closely related sequences appear in both training and test splits, inflating apparent model generalization (Chapter 17).
- **Human Cell Atlas (HCA)**: International consortium organized into 18 Biological Networks mapping cell types across ~37.2 trillion human cells using single-cell and spatial omics (Chapter 20).
- **HybriDNA**: Hybrid DNA model combining Mamba2 and Transformer layers in a 7:1 ratio (300M–7B parameters, 131 kb, 845 species) (Chapter 16).
- **HyenaDNA**: Causal (decoder-only) single-nucleotide DNA model using implicit MLP-parameterized FFT long convolutions and sequential gating up to 1 Mb (Chapter 16).
- **Hyperparameter**: Architectural or training configuration selected before weight fitting (Chapter 3).

---

## I

- **IA³**: Parameter-efficient adaptation scaling internal attention and feedforward activations (~0.1% parameters, 1,000× smaller checkpoint storage across 18 NT tasks) (Chapter 12).
- **In silico mutagenesis (ISM)**: Systematic computational substitution of every nucleotide in a sequence window to quantify each base's contribution to predicted regulatory activity (Chapter 8).
- **Indel**: Small DNA insertion or deletion, conventionally 1–50 bp in length (Chapter 5).

---

## J

- **JanusDNA**: Bidirectional sub-quadratic DNA model combining independent forward and reverse Mamba + 16-expert MoE stacks via FlexAttention fusion to compute loss on 100% of tokens (Chapter 16).

## L

- **Lab-in-the-loop active learning**: Iterative cycle pairing virtual-cell uncertainty estimates and multimodal acquisition (such as IterPert or DiscoBAX) with targeted wet-lab Perturb-seq screens to falsify and update models (Chapter 20).
- **Learning rate**: Hyperparameter controlling parameter step size during gradient descent (Chapter 3).
- **Leiden clustering**: Graph community detection algorithm over k-nearest-neighbor cell graphs that guarantees well-connected clusters, preferred over Louvain (Chapter 18).
- **lentiMPRA**: Lentiviral massively parallel reporter assay integrating hundreds of thousands of barcoded candidate regulatory elements into chromosomal DNA (Chapter 8).
- **Likelihood P(D | H)**: Probability of observing the data assuming a specific hypothesis (Chapter 2).
- **LOEUF (Loss-of-Function Observed/Expected Upper Bound Fraction)**: Upper 90% confidence bound on a gene's observed/expected pLoF ratio in gnomAD; lower values denote stronger heterozygous constraint (Chapter 6).
- **Log-likelihood ratio (LLR)**: Zero-shot variant score `log P(alt | context) − log P(ref | context)` quantifying how strongly an alternate allele deviates from learned sequence statistics (Chapter 14).
- **Long short-term memory (LSTM)**: Gated recurrent architecture using forget, input, and output gates to preserve long-range cell-state memory (Chapter 4).
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning adding trainable low-rank matrices `B × A` alongside frozen weights `W₀` with zero added inference latency (Hu et al. 2022) (Chapter 12).
- **Loss function**: Mathematical objective quantifying prediction error relative to observed targets and minimized during training (Chapters 1, 3).

---

## M

- **Machine learning (ML)**: Subset of AI in which algorithms learn predictive parameters directly from labeled or unlabeled data (Chapter 1).
- **Mamba**: Selective state-space model with input-independent diagonal A and input-dependent B(t), C(t), and Δ(t) achieving O(L) scaling and 4–5× generation throughput (Chapter 16).
- **Masked gene prediction**: Self-supervised pretraining objective hiding a random fraction of gene expression bins (scBERT, scGPT) or ranked gene identities (Geneformer) and training the transformer to reconstruct them from cellular context (Chapter 19).
- **Masked language modeling (MLM)**: Self-supervised objective minimizing cross-entropy loss on randomly hidden tokens predicted from bidirectional sequence context (Chapter 12).
- **Max pooling**: Local downsampling retaining the strongest activation within each window (Chapter 4).
- **Maximum a posteriori (MAP)**: Single parameter point maximizing the posterior density (Chapter 2).
- **MergeDNA**: Context-aware dynamic tokenization model (380M parameters) using local-window (16 bp) ToMe soft-merging and a binary source matrix S to adapt token lengths to functional elements (Chapter 13).
- **Meta-predictor**: Second-layer model (such as MetaLR, MetaSVM, or REVEL) combining scores output by existing individual variant predictors (Chapter 7).
- **Missense variant**: Coding SNV substituting one amino acid for another in the translated protein (Chapter 5).
- **MPRA**: Massively Parallel Reporter Assay; quantifies regulatory effects of thousands of synthesized alleles simultaneously via RNA/DNA barcode ratios (Chapter 5).
- **Multi-head self-attention**: Parallel attention projections allowing separate attention heads to capture distinct biological or long-range sequence relationships simultaneously (Chapters 4, 10).
- **Multi-task learning**: Training a shared neural trunk to predict hundreds or thousands of related chromatin and expression assays simultaneously (Chapter 9).
- **Multiple sequence alignment (MSA)**: Homologous column-by-column comparison of DNA or protein sequences across species used to infer substitution rates and conserved columns (Chapter 6).

---

## N

- **Named entity recognition (NER)**: Sequence-labeling task identifying and typing biomedical spans such as genes, proteins, variants, disorders, and chemicals in text (Chapter 11).
- **Negative log-likelihood**: Loss function −ln P(D | θ) minimized to match predictions to observations (Chapter 2).
- **Neural optimal transport**: Machine-learning transport map (exemplified by CellOT input-convex neural networks and State set-transformers) mapping unpaired control and perturbed single-cell distributions beyond population means (Chapter 20).
- **Nicheformer**: A 49.3M-parameter transformer pretrained jointly on 110.9M cells (57.1M dissociated plus 53.8M image-based spatial cells) using `<ASSAY>`, `<MODALITY>`, and `<ORGANISM>` contextual tokens (Chapter 19).
- **Nonsense variant**: Coding SNV introducing a premature termination codon, often triggering nonsense-mediated decay (Chapter 5).
- **NTv3**: 1-Mb U-Net + Transformer hybrid (8M–650M parameters) pretrained on ~9T nt and post-trained on 15,889 functional tracks across 24 species (Chapter 15).
- **Nucleotide Transformer (NT-v1 / NT-v2)**: Multi-species non-overlapping 6-mer transformer family scaling from 50M to 2.5B parameters (6 kb in v1; RoPE, SwiGLU, and 12 kb in v2) (Chapter 14).

---

## O

- **One-hot encoding**: Representation of categorical nucleotides (A, C, G, T) as orthogonal binary vectors forming a `4 × L` matrix (`A = [1, 0, 0, 0]`, `C = [0, 1, 0, 0]`, `G = [0, 0, 1, 0]`, `T = [0, 0, 0, 1]`) with equal geometric distance between all bases (Chapters 3, 8).
- **Orca**: Multiscale supervised CNN (Nature Genetics, 2022) predicting 3D chromatin contact matrices from 1 Mb to 256 Mb (r = 0.73–0.85 against Hi-C) (Chapters 9, 14).
- **Ortholog**: Homologous gene in different species descended from a single gene in their last common ancestor (Chapter 6).
- **Out-of-distribution (OOD) shift**: Mismatch between training data and new test populations, tissues, or experimental conditions (Chapter 2).
- **Overexpression**: Experimental elevation of gene expression to test sufficiency for a phenotype (Chapter 1).
- **Overfitting**: Memorizing training-set noise or idiosyncrasies at the expense of generalization accuracy on unseen data (Chapters 1, 3).

---

## P

- **Pangenome graph**: Variation-graph reference combining multiple phased diploid assemblies across ancestries to reduce linear reference bias (Chapter 5).
- **Pangolin**: Mammalian 4-tissue dilated CNN predicting both splice-site probability and quantitative splice usage (MFASS AUPRC 0.56 vs SpliceAI 0.47) (Chapter 10).
- **Parameters**: Numerical weights and biases adjusted during model training to fit patterns in data (Chapter 1).
- **Pasteur versus Warburg effect**: Metabolic distinction between hypoxic anaerobic glycolysis triggered by oxygen deprivation (Pasteur effect) and aerobic glycolysis with lactate secretion despite abundant oxygen in fast-dividing tumors (Warburg effect) (Chapter 20).
- **Performer linear attention**: Kernelized approximation of softmax self-attention scaling as O(N) in sequence length, enabling scBERT (>16,000 genes) and the scFoundation decoder (19,264 genes) to span the full transcriptome (Chapter 19).
- **Perturb-GEP**: scGPT's supervised fine-tuning objective pairing control expression profiles with explicit perturbation condition tokens on Perturb-seq training sets to predict post-perturbation gene expression (Chapter 19).
- **Perturb-seq**: Pooled CRISPR interference or activation screen paired with scRNA-seq that reads both the perturbation guide and the downstream transcriptome inside each cell (Chapter 18).
- **PFPTok**: Prefix-Free Parsing rolling-hash DNA tokenizer compressing 450-kb inputs to ~46.3 tokens and 4.5-Mb bacterial genomes to ~1,149 tokens for fast transformer fine-tuning (Chapter 13).
- **Phase oscillation**: Periodic 24-nt probability fluctuation (7.9%–31.0% on *APOE* introns) in SegmentNT caused by the interaction of 6-mer tokenization with two stride-2 U-Net downsampling stages (Chapter 15).
- **PhastCons**: Two-state phylogenetic HMM assigning each base a posterior probability (0–1) of belonging to a conserved element (Chapter 6).
- **Phred-scaled C-score**: Logarithmic rank rescaling (`−10 log₁₀(rank / N)`) where `10` = top 10%, `20` = top 1%, and `30` = top 0.1% genome-wide (Chapter 7).
- **PhyloP**: Signed −log₁₀ p-value score testing whether an individual nucleotide evolves slower (positive) or faster (negative) than neutral expectation (Chapter 6).
- **pLI (Probability of Loss-of-Function Intolerance)**: Posterior probability (0–1) that a gene belongs to the haploinsufficient LoF-intolerant class (`> 0.9` intolerant) (Chapter 6).
- **PolyPhen-2**: Naïve Bayes missense predictor combining 8 sequence and 3 structural features in HumDiv and HumVar models (Chapter 6).
- **Population bias**: Systematic error arising when training databases under-represent target genetic ancestries (Chapter 1).
- **Posterior P(H | D)**: Updated probability distribution over hypotheses after incorporating data (Chapter 2).
- **Prior P(H)**: Probability assigned to a hypothesis before incorporating new observations (Chapter 2).
- **Promoter**: Regulatory region immediately upstream of a transcription start site directing RNA polymerase assembly (Chapter 5).
- **Pseudobulk differential expression**: Condition-level statistical testing that sums single-cell counts per biological donor or replicate before running bulk count models (DESeq2, edgeR, limma) to avoid cell-level pseudoreplication (Chapter 18).
- **PubMedBERT**: Biomedical encoder pretrained from scratch on 14M PubMed abstracts with a PubMed-derived WordPiece vocabulary (BLURB 81.16) (Chapter 11).
- **PubMind**: Literature-scale LLM variant-mining resource extracting ~1.3M unique variants from 41.68M PubMed abstracts and 5.43M PMC full texts (Wang et al. 2026) (Chapter 11).

---

## Q

- **QLoRA and 8-bit quantization**: Low-precision adaptation and inference techniques allowing 316M-parameter Geneformer v2 models to run with 47% less GPU memory and 67% less runtime while preserving r > 0.99 embedding correlation (Chapter 19).
- **Query–Key–Value (QKV)**: Learned linear projections computing pairwise compatibility (`QKᵀ / √d_k`) and weighted feature aggregation in self-attention (Chapter 10).

---

## R
- **RAGenome**: Retrieval-augmented evolutionary DNA language model (168M parameters, 13,312 nt) stripping 73% WGA gap tokens while retaining RoPE alignment coordinates for intra-species sliding and cross-species attention (Chapter 14).

- **Random forest**: Ensemble of bootstrap-sampled decision trees grown over random feature subsets whose averaged vote reduces overfitting (1,000 trees in REVEL) (Chapter 7).
- **Rank-value encoding**: Ordering a cell's detected genes by expression divided by each gene's non-zero pretraining-corpus median, down-weighting constitutive housekeeping genes and raising specific transcription factors (Chapter 19).
- **Read-depth-aware (RDA) pretraining**: Unimodal scFoundation objective conditioning masked continuous-value reconstruction on source (S) and target (T) total-count tokens to enable zero-shot read-depth recovery (Chapter 19).
- **Receptive field**: Span of input sequence coordinates or nucleotides capable of influencing a model prediction at a target position or spatial bin (Chapters 4, 9).
- **Recurrent neural network (RNN)**: Sequential network carrying an evolving hidden state across ordered steps (Chapter 4).
- **Regional missense constraint (MCR / MPC)**: Sub-genic measure identifying specific coding domains depleted of missense variation relative to local mutation expectations (Chapter 6).
- **Regularization (L1 / L2)**: Complexity penalty corresponding to Laplace (L1) or Gaussian (L2) priors on network weights (Chapter 2).
- **Relationship extraction**: Classification task linking recognized biomedical entities into typed interactions such as gene–disorder causality or drug inhibition (Chapter 11).
- **Relative positional encoding**: Distance-aware encoding (Transformer-XL exponential, central-mask, and gamma basis functions in Enformer) preserving relative genomic offset independent of absolute coordinate index (Chapter 10).
- **ReLU (Rectified Linear Unit)**: max(0, z), the standard hidden-layer activation in modern networks (Chapter 3).
- **Residual connection**: Skip connection adding a block's input directly to its output (`y = F(x) + x`) to preserve gradient flow in deep networks (Chapter 9).
- **Reverse complement**: Complementary DNA strand read in the 5′-to-3′ direction, used for training augmentation and strand-averaged test prediction (Chapter 8).
- **Reverse-complement equivariance**: Mathematical property guaranteeing that reversing and complementing input DNA produces a deterministic, symmetric mapping of model representations and predictions (Chapter 16).
- **RNA velocity**: Kinetic inference of short-term transcriptional direction from spliced and unspliced (intronic) mRNA ratios, sensitive to multi-regime kinetics and time-varying splicing or degradation rates (Chapter 18).
- **RoPE (Rotary Position Embedding)**: Relative positional encoding rotating query and key vectors in phase space according to token offset (Chapter 11).

---

## S

- **scATAC-seq**: Single-cell transposase-accessible chromatin sequencing mapping open promoters and distal enhancers as near-digital diploid insertion counts across individual nuclei (Chapter 18).
- **scDEED**: Permutation-based statistical diagnostic identifying dubious cells in 2D UMAP or t-SNE embeddings by testing neighborhood distance correlations (Chapter 18).
- **scFoundation**: A 100M-parameter unimodal scRNA-seq foundation model (50.0M cells, 19,264 genes) combining continuous scalar value projections, T/S depth tokens, and an asymmetric xTrimoGene encoder–decoder (Chapter 19).
- **scGPT**: A 12-layer FlashAttention transformer pretrained on 33.0M non-disease human cells using binned non-zero counts (cap 1,200), `<cls>`, and generative GEP/GEPC masked expression prompts (Chapter 19).
- **SciBERT**: Scientific encoder pretrained from scratch on 1.14M Semantic Scholar papers (82% biomedical) with a domain vocabulary sharing 42% overlap with general BERT (Chapter 11).
- **scTab**: Feature-attention tabular neural network supervised on 22.2M donor-disjoint human cells (164 fine cell types) reaching 0.830 ontology-corrected macro-F1, ahead of XGBoost (0.813) and fine-tuned scGPT (0.749) (Chapter 19).
- **SegmentNT**: Nucleotide Transformer encoder coupled to a 1D U-Net decoder predicting 14 functional element classes at 1-bp resolution across up to 50 kb (Chapter 15).
- **Sei**: Non-transformer dual-path residual dilated CNN + 256 × 16 B-spline model predicting 21,907 chromatin profiles (9,471 TF, 10,064 histone, 2,372 accessibility) mapped to 40 sequence classes (Chapter 10).
- **Selective state-space model (SSM)**: Input-gated linear-time sequence architecture (such as Mamba and Caduceus) avoiding quadratic attention cost (Chapter 4).
- **Self-attention**: Mechanism computing normalized pairwise relevance weights (softmax(QKᵀ / √d)) across all sequence positions simultaneously (Chapter 4).
- **Sequence-to-function model**: Neural network predicting biochemical chromatin states, transcription factor binding, or reporter activity directly from raw DNA sequence (Chapter 8).
- **SIFT (Sorting Intolerant From Tolerant)**: Ortholog-based missense predictor scoring amino acid substitutions from 0 to 1 (`< 0.05` deleterious) (Chapter 6).
- **Sparse autoencoder (SAE)**: Dictionary-learning interpretability tool decomposing dense Evo 2 hidden states into monosemantic features for ORFs, introns, exon boundaries, and frameshifts (Chapter 16).
- **SpeciesLM**: Species-conditioned fungal DNA masked language model (1,500 genomes / 806 species) recovering regulatory motifs where sequence homology breaks down (Chapter 14).
- **Splice site**: Exon-intron boundary sequence (`GT` donor, `AG` acceptor, branch point) guiding pre-mRNA splicing (Chapter 5).
- **SpliceAI / SpliceAI2**: SpliceAI-10k: 32-layer (16-residual-block) dilated CNN predicting acceptor, donor, or neither over ±5,000 nt; SpliceAI2: 196-kb MetaFormer predicting junction matrices and Viterbi transcripts (Chapter 10).
- **SpliceTransformer (SpTransformer)**: CNN + 8-layer Sinkhorn Transformer over 9,000-nt inputs predicting tissue-specific splice class and usage across 15 GTEx tissues (Chapter 10).
- **State-space model (SSM)**: Recurrent sequence model evolving a fixed-size hidden state h(t) across positions in O(L) time (Chapter 16).
- **Structural variant (SV)**: Genomic alteration >50 bp, including unbalanced CNVs (deletions, duplications), insertions, repeat expansions, inversions, and translocations (Chapter 5).
- **Subcellular spatial transcriptomics**: Intact-tissue profiling at submicron to few-micron resolution via sequencing-based arrays (sST: Stereo-seq, Visium HD) or cyclic fluorescence imaging (iST: Xenium, CosMx) (Chapter 18).
- **SUCCEED**: Multi-resolution U-Net + Transformer sequence model pretrained across 6,389 ENCODE tracks and transferred across sequence scales from 131 kb to 2 Mb and 3D Hi-C contacts (Chapter 15).
- **Synonymous variant**: Coding SNV altering a codon without changing the encoded amino acid (Chapter 5).
- **Systematic perturbation variation**: Shared, non-specific transcriptional shift across perturbations—such as G1 cell-cycle arrest in Replogle RPE1 (46% versus 25% controls)—that inflates naive control-referenced metrics unless centered via Systema (Chapter 20).

---

## T

- **TF-MoDISco**: Global attribution clustering algorithm that aggregates per-base importance seqlets into non-redundant consensus motifs (Chapter 8).
- **Tn5 / DNase-I bias factorization**: Explicit modeling and subtraction of intrinsic enzymatic sequence cleavage bias in ChromBPNet to isolate true transcription factor footprints (Chapter 9).
- **Topologically associating domain (TAD)**: Megabase-scale (0.5–2 Mb) 3D chromatin interaction domain typically bounded by convergent CTCF sites (Chapter 16).
- **Training data**: Labeled or unlabeled biological examples used to fit model parameters (Chapter 1).
- **TraitGym**: Benchmark of 113 Mendelian and 83 complex human non-coding traits evaluating zero-shot variant effect prediction against conservation baselines (Chapter 14).
- **TranscriptFormer**: Generative autoregressive cross-species foundation model (302M active params, up to 112.0M cells across 12 species / 1.53 billion years) pairing ESM-2 gene tokens with coupled gene and zero-truncated Poisson count heads (Chapter 19).
- **Transition closure**: Property of a self-consistent dynamical simulator whereby sequentially applying two single-gene transitions matches the direct two-gene perturbation outcome without compounding error (Chapter 20).
- **Type 1 circularity**: Benchmark leakage in which identical variants appear in both training data (directly or via constituent tools) and test evaluation (Chapter 7).

---

## U

- **U-Net hybrid**: Encoder-decoder architecture with skip connections combining wide global context with fine spatial resolution (Chapter 4).
- **UMI (Unique Molecular Identifier)**: Random oligonucleotide tag ligated to each individual RNA molecule before amplification so PCR duplicates collapse to a single molecule count (Chapter 18).

---

## V

- **Vanishing gradient**: Exponential decay of backpropagated gradients through saturating activations across deep layers (Chapter 3).
- **Variant of uncertain significance (VUS)**: ACMG/AMP classification for a variant lacking sufficient evidence to be called pathogenic or benign (Chapter 5).

---

## W

- **Weight**: Learned parameter controlling the strength and sign of an input connection (Chapter 3).
- **Weight sharing**: Reusing identical filter parameters at every coordinate to preserve translation invariance and cut parameter count (Chapter 4).
- **Whole-cell model**: Multi-algorithmic simulation integrating DNA replication, transcription, translation, metabolism, and cell division into one coupled state updated over time (first achieved for 525-gene *Mycoplasma genitalium*) (Chapter 20).
- **Whole-exome sequencing (WES)**: Targeted sequencing of protein-coding exons (~1.5% of the genome) (Chapter 5).
- **Whole-genome sequencing (WGS)**: Sequencing across coding and non-coding DNA genome-wide (Chapter 5).

---

## Z
- **Zero-order hold discretization**: Exact transformation `Ā_t = exp(Δ_t A)` converting continuous state-space dynamics into discrete recurrence steps controlled by Mamba's input-dependent step size `Δ(t)` (Chapter 16).

- **Zero-shot learning**: Scoring variants or sequences directly from pretrained likelihood ratios or embeddings without task-specific labeled fine-tuning (Chapter 12).
