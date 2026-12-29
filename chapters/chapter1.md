# Chapter 1: Why AI for Genomic Science?

Suppose Dr. Sarah An receives whole-genome sequencing (WGS) results for a 7-year-old child with skeletal abnormalities and developmental delay. Neither parent has symptoms. Recessive inheritance and a *de novo* variant are both possible explanations. To look for *de novo* variants, Dr. An compares the child’s sequence with those of both parents. If a variant appears only in the child, did enough reads cover that site in each parent to detect it? After checking coverage, she retains 3 coding variants and 7 non-coding variants seen only in the child (**Figure 1-1**). She can use PolyPhen-2 to predict the effects of missense substitutions and CADD to prioritize variants in both groups. Suppose a non-coding variant lies in an enhancer active in developing bone. Dr. An predicts how the variant might change the enhancer’s activity. Even if the variant changes enhancer activity in cells, she needs independent genetic and functional evidence to establish that it caused the child’s symptoms.

![Reads of a child and two parents, the ten variants kept, and the evidence still missing](../assets/figures/ch01_fig01_child_and_parents.png)

**Figure 1-1. From a child’s genome to a candidate variant.** (a) Reads of the child and both parents at two sites. The long bar under each pile is the reference sequence. Red marks the variant. At the left site, enough reads cover both parents to show that neither carries the variant. At the right site, one read covers the father, so the variant could be inherited. (b) The 3 coding and 7 non-coding variants seen only in the child. Green marks coding sequence. One non-coding variant lies in an enhancer (yellow) active in developing bone. (c) An experiment in cells can show that the variant changes enhancer activity. The dashed arrow is the step that still needs independent genetic and functional evidence.

A December 2026 preprint took a gene-by-gene approach. For each gene, the researchers used GenePy to rank participants by the predicted burden of damaging variants ([Cheng et al. 2026b](https://doi.org/10.64898/2026.12.02.26369472)). After reviewing symptoms and variants, they reported possible molecular diagnoses for 288 families. Each finding still needed clinical evaluation.

---

## The Biological Challenge

Modern genomics produces data and candidate hypotheses far faster than wet laboratories can test them. Whole-genome sequencing routinely reads a human genome of approximately 3 billion nucleotides, where each individual carries 4.1 to 5.0 million variant sites relative to the reference assembly ([The 1000 Genomes Project Consortium 2015](https://doi.org/10.1038/nature15393); **Figure 1-2a**). Single-cell RNA sequencing profiles millions of cells in a single study, epigenome assays map chromatin accessibility across millions of candidate *cis*-regulatory regions, and mass-spectrometry proteomics acquires millions of spectra identifying thousands to tens of thousands of peptides and proteins depending on the platform and study design. Every large-scale dataset multiplies the number of testable biological hypotheses: genome-wide association studies (GWAS) flag hundreds of loci per complex trait, most of them in non-coding regions without an obvious target gene; rare-disease cohorts yield dozens of candidate variants per patient; tumor sequencing uncovers hundreds of somatic mutations where a small subset of drivers sits among neutral passengers; and single-cell and spatial transcriptomic atlases imply thousands of cell-type-specific regulatory programs and cell-cell signaling interactions. Beyond raw volume, biological systems are deeply context-dependent and combinatorial. Genes act inside interacting networks where a variant that is benign in one genetic background, cell type, developmental stage, or environment can become pathogenic in another (**Figure 1-2b**). Pairs of individually harmless variants can interact epistatically, causing the space of combinations to grow exponentially (500 loci already form 124,750 pairs; **Figure 1-2c**), while pleiotropy links single genes to multiple phenotypes and multiple genes to each trait. Because testing 500 GWAS loci one by one would take decades, computational models are needed to rank which hypotheses merit experimental validation first.

![Variant sites in a genome, one variant in two cell types, and pairs of loci](../assets/figures/ch01_fig02_hypotheses_and_tests.png)

**Figure 1-2. Why hypotheses outnumber experiments.** (a) A genome of 3 billion bases with 4.1 to 5.0 million variant sites has, on average, one site in every 600 to 730 bases, or about 15 in 10,000 bases. The positions are simulated. (b) The same variant in two cell types. Where the enhancer is open, the variant changes the activity of the gene. Where the DNA is packed around nucleosomes, the gene is off and the variant has no effect. (c) Each area shows a number of tests at the same scale: 500 loci tested one at a time, and the 124,750 pairs they form. The small square inside the large one is the 500 loci again.

---

## Hierarchy of Artificial Intelligence

**Artificial intelligence (AI)** covers computational techniques built to perform tasks associated with human reasoning, perception, or decision-making, ranging from rule-driven diagnostic systems to protein structure prediction and cell-type classification. Outside AI altogether sit classical bioinformatics algorithms such as BLAST, which search databases using explicit seed-and-extend scoring heuristics programmed by humans. Within AI, symbolic or rule-based systems encode domain criteria into structured decision rules, **machine learning (ML)** infers statistical patterns directly from data, and **deep learning (DL)** is a specialized branch of ML built on multi-layered neural networks that learn hierarchical feature representations (**Figure 1-3a**).

![Fields of artificial intelligence as nested circles, and the input and output of four genomic tools](../assets/figures/ch01_fig03_fields_of_ai.png)

**Figure 1-3. Fields of AI and what their tools read and return.** (a) Classical algorithms lie outside AI. Rule-based AI and machine learning are separate parts of AI, and deep learning is a part of machine learning. ACMG/AMP: American College of Medical Genetics and Genomics and Association for Molecular Pathology. SVM: support vector machine. (b) One tool from each field. BLAST returns sequences similar to a query; pale tiles differ from the query. InterVar checks a variant against fixed criteria and returns one of five classes, from benign to pathogenic. A Random Forest assigns a class to each row of a table of features. AlphaFold turns a protein sequence into a structure.

### Machine Learning

Machine learning infers predictive rules directly from labeled or unlabeled **training data**—biological examples used to fit the model. An experienced chef tastes thousands of dishes and recognizes an imbalance without consulting a written recipe; in the same way, a machine-learning classifier trained on thousands of known promoters and background sequences discovers informative sequence patterns automatically without requiring hand-coded thresholds such as a TATA box at position −25 and GC content above 60% (**Figure 1-4a**). Consider a supervised classifier predicting whether a genetic variant has a functional impact from three numerical inputs: evolutionary conservation, population allele frequency, and predicted structural change. Training follows an iterative feedback cycle: the model begins with random internal **parameters** (numerical weights and biases adjusted during training to fit data patterns), compares its predictions against known labeled variants, measures prediction error with a **loss function**, nudges the parameters to reduce that error, and repeats the loop thousands of times until predictions stabilize (**Figure 1-4b**).

> *Optional: The Math*
>
> For a simple linear model, training discovers numerical weights for each feature automatically from labeled examples:
>
> `Score = (Conservation × w₁) + (Frequency × w₂) + (StructuralChange × w₃) + bias`
>
> A positive `w₁` indicates that evolutionary conservation pushes predictions toward pathogenicity, whereas a negative `w₂` indicates that common population variants tend to be benign. None of these coefficients are hand-assigned; all are fitted from data.

### Deep Learning

Deep learning stacks many layers of artificial neurons so that each layer transforms the representations computed by the previous layer. On regulatory DNA, early layers learn short local sequence motifs such as TATA or CAAT boxes, middle layers assemble those motifs into multi-motif regulatory modules, deeper layers capture context-dependent grammar, and final layers predict cell-type-specific enhancer activity. Because the network learns these hierarchical representations directly from raw sequence or molecular inputs without manual feature engineering (**Figure 1-4c**), deep learning scales well to high-dimensional genomic data.

![Rules set by hand, weights learned from labeled variants, and layers of a neural network on DNA](../assets/figures/ch01_fig04_rules_weights_layers.png)

**Figure 1-4. Rules, learned weights and learned layers.** (a) Two rules that a person sets by hand: a TATA box at position −25, and GC content above 60%. (b) Weights of three features before and after training, and the scores of labeled variants computed from them. Before training the weights are random and the two groups mix. The variants and weights are simulated. (c) A neural network reads the DNA sequence at the bottom. Early layers respond to short motifs, later layers combine them over longer stretches of DNA, and the last layer predicts enhancer activity in each cell type. Filled circles respond to this sequence. The activities are examples.

### Classification of Genomic Tools

Comparing how representative genomic tools map raw biological inputs to predictions clarifies where classical algorithms, symbolic rules, tabular machine learning, and end-to-end deep learning sit in practice (**Figure 1-3b**; **Table 1-1**).

**Table 1-1. Classification of representative genomic computational tools.**

| Tool | Category | Basis of classification |
|------|----------|-------------------------|
| BLAST | Classical algorithm (outside AI/ML) | Explicit seed-and-extend scoring heuristics programmed by humans |
| ACMG/AMP rule interpreter (for example, InterVar) | Rule-based AI (not ML) | Structured symbolic decision rules encoding clinical guidelines |
| Random Forest classifier | ML (not DL) | Learns decision trees from labeled training data without neural layers |
| AlphaFold | DL | Multi-layered neural networks learning structural representations directly |

---

## Correlation and Causation in AI Inference

AI models learn statistical associations from observational data; separating genuine cause-and-effect from correlation—the central task of **causal inference**—requires explicit structural assumptions and experimental design. Suppose RNA sequencing reveals that Gene X expression correlates tightly with Disease Y severity (*r* = 0.85, *p* < 0.001). From observational correlation alone, the valid conclusion is that Gene X expression and Disease Y are statistically associated. Concluding that Gene X causes Disease Y or that inhibiting Gene X will cure the disease goes beyond what the data support, because four distinct causal structures—including **confounding**, in which an unmeasured upstream factor drives both predictor and outcome—generate the exact same statistical correlation while demanding completely different interventions (**Figure 1-5a**; **Table 1-2**).

**Table 1-2. Four causal structures generating identical observational correlation between Gene X and Disease Y.**

| Causal structure | Underlying biology | Appropriate intervention |
|------------------|--------------------|--------------------------|
| Gene X → Disease Y | Gene X directly drives pathology | Target Gene X therapeutically |
| Disease Y → Gene X | Disease pathology induces Gene X expression | Treat the underlying disease mechanism |
| Inflammation → Gene X and Disease Y | A shared upstream confounder drives both | Target inflammation |
| Environmental exposure → Gene X and Disease Y | A shared external factor drives both | Modify the environmental exposure |

All four causal diagrams produce identical scatter plots in observational data, so no purely observational predictor can separate them. As Richard McElreath summarizes in *Statistical Rethinking*, *"The causes of the data cannot be extracted from the data alone."*

![One correlation, four causal structures, and the result of a CRISPR cut under two of them](../assets/figures/ch01_fig05_same_correlation.png)

**Figure 1-5. One correlation, several causes.** (a) Gene X expression and Disease Y severity in 28 simulated patients, and the four causal structures of Table 1-2 that can produce this correlation. (b) CRISPR cuts Gene X. Left: Gene X causes the disease, so most damaged cells (red) disappear. Right: inflammation causes both. The cut removes only the arrow from inflammation to Gene X, and the damage remains.

<iframe src="../assets/animations/same-correlation.html?v=2" title="Three causes give the same correlation, but only one responds when Gene X is knocked out" loading="lazy" style="display:block;width:100%;height:562px;margin:1.5em 0 1em;border:0">

![Three causes give the same correlation, but only one responds when Gene X is knocked out](../assets/animations/same-correlation.png)

</iframe>

The animation counts Gene X mRNA and damaged cells in tissue from 28 simulated patients. It then replays three of the scenarios in **Table 1-2**: Gene X damages the cells, damaged cells switch on Gene X, or inflammation does both. All three end in the same tissue and the same scatter plot, so the plot cannot tell them apart. They separate only when CRISPR cuts Gene X, because the damage falls only where Gene X was the cause (**Figure 1-5b**).

### Molecular Experiments for Establishing Causation

One way to test a proposed mechanism is to use a controlled perturbation experiment to see whether changing a protein’s activity alters the cellular response. First, investigators intervene directly on the candidate factor—through **CRISPR knockout or knockdown** (targeted genome or transcriptional perturbation to delete or suppress gene function), small-molecule **drug inhibition** (blocking protein activity directly), or **overexpression** (elevating gene expression to test sufficiency for a phenotype)—and measure whether the phenotype shifts in the predicted direction within the relevant cell type, developmental stage, and environment. Second, biochemical assays, imaging, and sequencing confirm the molecular intermediates, testing whether the perturbed gene actually binds the predicted targets or activates the expected signaling cascade. Large-scale perturbation resources now bridge computational ranking and causal testing directly: a genome-scale CRISPRi Perturb-seq atlas in KOLF2.1J human induced pluripotent stem cells targeted 11,692 genes across more than 2.5 million filtered single cells (median >5,000 unique molecular identifiers [UMIs] per cell), pairing transcriptional remodeling with cellular fitness screens ([Nourreddine et al. 2026](https://doi.org/10.1038/s41587-026-03199-w)). For the same gene, an AI model predicts how cells might respond, and the difference in response between the experimental and control groups measures the effect in the cell system tested.

---

## Causal Models as Pathway Diagrams

Biologists routinely build causal models under the names of pathway diagrams and signaling cascades, tracing directed molecular steps from transcription factor activity through enhancer activation, gene expression, and protein abundance to organismal phenotype. Each directed arrow encodes a causal step: transcription factor activity correlates with protein level, yet the transcription factor affects protein abundance indirectly through enhancer activation and transcription. Testing whether a node drives the downstream phenotype therefore requires perturbing that factor directly—for instance via CRISPR editing or a dominant-negative construct—since observational correlation in bulk RNA-seq cannot isolate direct effects. In statistics and computer science, pathway diagrams whose directed arrows represent causal links without feedback cycles are formalized as **directed acyclic graphs (DAGs)**. A targeted experimental perturbation (`do`-intervention) severs incoming arrows into the intervened node so effects propagate strictly downstream, distinguishing a five-stage transcription factor cascade from the confounded Gene X–Inflammation system.

<iframe src="../assets/interactive/ch01-causal-cascade.html" title="Interactive causal pathway cascade and confounder intervention simulator" loading="lazy" style="display:block;width:100%;height:527px;margin:1.5em 0 1em;border:0">

![Interactive causal pathway cascade showing upstream stability and downstream drop after enhancer perturbation](../assets/interactive/ch01-causal-cascade.png)

</iframe>

Applying a `do`-intervention at any node in the transcription factor cascade breaks the incoming regulatory edge into that node, leaving upstream regulators unchanged while downstream intermediates drop. In the confounded inflammation system, knocking out Gene X severs only the arrow from inflammation into Gene X and leaves Disease Y unchanged because upstream inflammation still drives pathology directly.

Sketching the hypothesized DAG before interpreting a model's output clarifies which confounding paths exist and which perturbation cleanly tests the mechanism, linking computational variant triage (**Figure 1-1**) directly to causal validation under confounding (**Figure 1-5b**).

---

## Mechanistic Hypotheses and Statistical Significance

Introductory statistics courses often center on null-hypothesis significance testing—obtaining *p* < 0.05 to establish that an effect differs from zero. Genomic discovery usually asks a sharper question: which biological mechanism explains a phenotype? Consider a Type 2 diabetes GWAS identifying 200 associated variants. Rejecting the null hypothesis establishes statistical association at each locus, yet determining whether a specific variant disrupts a transcription factor binding site, weakens an enhancer, alters splicing, or destabilizes a coding domain requires evaluating competing mechanistic hypotheses (**Figure 1-6**). Just as a mechanic troubleshooting a car that refuses to start compares concrete failure hypotheses—dead battery, starter motor, or fuel pump—genomic researchers use AI predictions to formulate and rank candidate molecular mechanisms. When a sequence model assigns a 95% pathogenicity score to a variant, the informative follow-up is examining which molecular feature drove that score (such as loss of a motif, altered splice probability, or structural destabilization) and designing targeted assays that discriminate among the competing hypotheses.

![A GWAS signal over one gene and four mechanisms by which a variant could act](../assets/figures/ch01_fig06_one_signal_four_mechanisms.png)

**Figure 1-6. One association signal, four mechanisms.** (a) A simulated GWAS signal over one gene. Each circle is a variant, and the dashed horizontal line is the significance threshold. Four variants (red) have similar statistical support but lie at different places in and near the gene. (b) A variant in a binding site keeps the transcription factor off the DNA. (c) A variant in an enhancer (yellow) lowers the activity of its gene. (d) A variant just before an exon makes splicing skip that exon. (e) A variant in a coding exon destabilizes a protein domain. Each mechanism calls for a different experiment.

---

## Landmark Applications in Genomics

### Protein Structure Prediction

AlphaFold 2 reached near-experimental accuracy on 3D protein structure prediction in hours, achieving a CASP14 median backbone r.m.s.d.₉₅ of 0.96 Å compared with 2.8 Å for the next-best method ([Jumper et al. 2021](https://doi.org/10.1038/s41586-021-03819-2); **Figure 1-7a**). AlphaFold 3 later replaced the Evoformer and structure module with a 48-block Pairformer and an atom-level diffusion architecture that jointly models proteins, DNA, RNA, small-molecule ligands, ions, modified residues, and glycans, outperforming AutoDock Vina (*p* = 2.27 × 10⁻¹³) and RoseTTAFold All-Atom (*p* = 4.45 × 10⁻²⁵) on the 428-target PoseBusters v.1 benchmark ([Abramson et al. 2024](https://doi.org/10.1038/s41586-024-07487-w)). Through the AlphaFold Protein Structure Database, more than 214 million predicted structures are now freely accessible to researchers worldwide ([Váradi et al. 2024](https://doi.org/10.1093/nar/gkad1011)).

### Variant Calling and Interpretation

DeepVariant reformulated variant calling as image classification over sequencing read pileups and cut total per-genome calling errors by more than half on the PrecisionFDA Truth Challenge NA24385 benchmark (4,652 errors compared with 9,531 for the next-best caller; SNP F1 = 99.95%, indel F1 = 98.98%; [Poplin et al. 2018](https://doi.org/10.1038/nbt.4235); **Figure 1-7b**). For coding missense variants, AlphaMissense combined AlphaFold structural pretraining with multiple-sequence-alignment language modeling without training on ClinVar pathogenicity labels, reducing one source of clinical label circularity while reaching a variant-level ClinVar area under the receiver operating characteristic curve (AUROC) of 0.940 across 18,924 variants and a per-gene AUROC of 0.950 across 612 genes ([Cheng et al. 2023](https://doi.org/10.1126/science.adg7492)). For non-coding DNA, convolutional models such as DeepSEA ([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)) and Basenji ([Kelley et al. 2018](https://doi.org/10.1101/gr.227819.117)), followed by the Transformer-based Enformer ([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x)), predict chromatin accessibility, histone marks, and gene expression directly from sequence—with Enformer ingesting 196,608 bp inputs and integrating regulatory interactions up to roughly 100 kb from a transcription start site (**Figure 1-7c**).

![Errors of AlphaFold 2 and DeepVariant next to the next-best methods, and the input length of Enformer](../assets/figures/ch01_fig07_landmark_models.png)

**Figure 1-7. Three landmark models.** (a) Median backbone error in CASP14 (r.m.s.d.₉₅), drawn to scale as the distance between an experimental and a predicted backbone. A real prediction deviates by different amounts along the chain. (b) DeepVariant reads a pileup of sequencing reads as an image. One square stands for 100 errors on the PrecisionFDA NA24385 benchmark: DeepVariant above, the next-best caller below. (c) Enformer reads 196,608 bases at once, so it can use enhancers up to about 100 kb on either side of a transcription start site. The enhancer positions are examples.

### Single-Cell Foundation Models

Single-cell **foundation models**—large neural models pretrained via self-supervision on broad biological corpora so their learned representations transfer across downstream tasks—capture cell states and gene regulatory programs across tens of millions of cells. Geneformer was pretrained on Genecorpus-30M (29.9 million single cells spanning 561 datasets) to support transfer learning in chromatin and network biology ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)), while scGPT was pretrained on more than 33 million human cells from CELLxGENE and fine-tuned across cell-type annotation, multi-batch integration, and genetic perturbation prediction ([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)).

### Drug Discovery and Virtual Screening

A model trained to predict which compounds inhibit bacterial growth singled out halicin in the Drug Repurposing Hub, a library of existing compounds. Separate screening of ZINC15 returned other antibacterial candidates. Laboratory testing establishes activity under the conditions tested ([Stokes et al. 2020](https://doi.org/10.1016/j.cell.2020.01.021)). Drug development also examines the risk of liver injury. Human-cell systems and computational predictions can complement other safety evidence ([Wu et al. 2026](https://doi.org/10.1126/science.aeb0045)). In 2024 the FDA accepted a letter of intent to evaluate a liver chip for comparing the risk of drug-induced liver injury ([FDA liver chip letter of intent](https://www.fda.gov/drugs/drug-alerts-and-statements/fdas-istand-pilot-program-accepts-submission-first-organ-chip-technology-designed-predict-human-drug)). A letter starts a multistage review. Qualification requires further evidence for a specified use ([FDA ISTAND qualification process](https://www.fda.gov/drugs/innovative-science-and-technology-approaches-new-drugs-istand-program/innovative-science-and-technology-approaches-new-drugs-istand-program-submission-process)).

Across these domains, successful AI applications share recurring properties: massive training corpora, well-defined quantitative objectives, experimental costs high enough that exhaustive testing is impossible, complex nonlinear patterns that defy manual rules, and rigorous wet-lab validation of top predictions.

---

## Iterative Discovery Loops and Virtual Cells

### Linear Testing and Iterative Discovery Loops

Classical hypothesis-driven biology typically follows a serial cycle—observation, single hypothesis, experiment, evaluation—that tests a small number of suspected mechanisms over months or years. In an AI-guided **active learning** loop—a closed-loop experimental strategy in which models select the most informative next wet-lab assays—a model scores thousands of hypotheses in parallel, scientists apply domain constraints to choose the highest-priority subset for perturbation, and both positive hits and negative misses return to retrain the model for the next cycle.

<iframe src="../assets/interactive/ch01-discovery-workflow.html" title="Interactive comparison of linear testing and AI-guided active learning loops" loading="lazy" style="display:block;width:100%;height:539px;margin:1.5em 0 1em;border:0">

![Interactive comparison of traditional linear hypothesis testing versus AI-guided active learning loops across rounds](../assets/interactive/ch01-discovery-workflow.png)

</iframe>

Contrasting traditional serial testing with a scientist-in-the-loop active-learning cycle shows how closed-loop retraining accumulates predictive gain across successive perturbation batches rather than evaluating each experiment in isolation.

<iframe src="../assets/animations/discovery-loop.html?v=2" title="A model scores 900 variants, eight are tested in cells each round, and the results retrain the model" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![A model scores 900 variants, eight are tested in cells each round, and the results retrain the model](../assets/animations/discovery-loop.png)

</iframe>

The animation runs three turns of this loop on simulated data. A model scores 900 candidate variants with the weighted sum introduced in the linear scoring model above, and only the eight highest scores are tested in cells. Hits and misses both join the training data, the weights are fitted again, and all 900 scores change before the next eight are chosen. In this run, the number of variants that change the cells rises from three to six to seven of eight.

### The AI Virtual Cell Roadmap

A recent community Perspective proposed the concept of **AI Virtual Cells (AIVCs)**: a conceptual roadmap for multi-scale computational systems simulating molecular, cellular, and tissue responses *in silico* across species and experimental modalities ([Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015); **Figure 1-8**). As a community roadmap—not yet an operational universal simulator—the AIVC concept highlights both the ambition of simulating perturbations with calibrated uncertainty before selecting bench assays and major unsolved scientific gaps, especially predicting perturbation responses in unseen cell types and contexts. Large-scale perturbation datasets such as X-Atlas/Orion, which profiled roughly 8 million dual-sgRNA cells at over 16,000 median UMIs per cell across HCT116 and HEK293T lines ([Huang et al. 2025](https://doi.org/10.1101/2025.06.11.659105)), are now being built to supply the training scale required for dose-dependent virtual cell models.

![Roadmap for the AI Virtual Cell integrating universal representations across modalities and species](../assets/figures/Bunne2024-Cell-Figure1.jpg)

**Figure 1-8. Roadmap for the AI Virtual Cell (AIVC).** Universal representations (UR) integrate cell states across modalities and species (A) to support predictive modeling and *in silico* perturbation (B), contingent on open benchmarks, interpretability, privacy safeguards, and community collaboration (C). Source: [Bunne et al. 2024](https://doi.org/10.1016/j.cell.2024.11.015). License: CC BY 4.0.

**Table 1-3** gives an order-of-magnitude scale comparison showing why early-stage virtual triage attracts investment in pharmaceutical discovery; actual costs, timelines, and hit rates vary widely by therapeutic target and assay design.

**Table 1-3. Representative scale comparison between physical high-throughput screening and virtual pre-screening.**

| Approach (illustrative scale comparison) | Compounds screened | Illustrative cost | Illustrative timeline | Typical hit yield |
|------------------------------------------|--------------------|-------------------|-----------------------|-------------------|
| Physical high-throughput screening alone | 10,000 physical | ~USD 50 million | ~2 years | 5–10 hits |
| Virtual pre-screening + focused bench assay | 100 million virtual → 1,000 physical | ~USD 5 million | ~6 months | 20–30 hits |

### Active Learning with Scientists in the Loop

Recent experimental benchmarks quantify how closed-loop active learning—connecting biological question, model simulation, scientist review with domain constraints, targeted perturbation, and retraining—accelerates biological discovery when computational predictions are paired with human experimental design. In a closed-loop benchmark targeting >18,000 genes measured by CRISPRi/a flow cytometry, fine-tuning Geneformer-30M-12L on just 10 to 20 experimental perturbation examples tripled positive predictive value (from 3% to 9%) and raised AUROC from 0.63 to 0.86 ([Pershad et al. 2025](https://doi.org/10.1101/2025.07.08.663754)). Similarly, Bayesian experimental design with DiscoBAX improved aggregated GeneDisco Top-K recall from 29.3% under random selection to 44.1%, reaching 58.0% on the IL-2 assay and 56.5% on IFN-γ ([Lyle et al. 2023](https://doi.org/10.48550/arxiv.2312.04064)). Combinatorial CRISPR active-learning systems such as NAIAD likewise show that iterative selection outperforms one-shot screening while illustrating an important modeling boundary: when fewer than 10% of training data (~20 observations per gene in the Norman perturbation benchmark) are available, simple linear models outperform multilayer perceptrons ([Qin et al. 2024](https://doi.org/10.48550/arxiv.2411.12010)). Across all of these loops, biological domain expertise remains indispensable for formulating questions, spotting experimental artifacts, and validating mechanisms.

---

## Practical AI Literacy for Biologists

### Skill Tiers for Biological Researchers

Effective engagement with genomic AI spans three practical competency tiers, from critically evaluating published predictions to building new architectures (**Table 1-4**).

**Table 1-4. Practical AI competency tiers for biological researchers.**

| Tier | Typical audience | Core capabilities | Typical investment |
|------|------------------|-------------------|--------------------|
| Consumer | All biologists | Use published tools (AlphaFold, CADD, DeepVariant); evaluate predictions critically; spot dataset biases and know when to validate | Hours of focused training |
| User | Data-oriented biologists | Run pretrained models on custom datasets; manage preprocessing, visualization, and analysis workflows | Weeks of practice |
| Developer | Computational biologists | Fine-tune or train new models; design architectures; collaborate closely with ML researchers | Months to years |

Most experimental biologists operate across the Consumer and User tiers, combining critical evaluation of model predictions with hands-on application of pretrained models to custom datasets.

### Criteria for Applying AI

Deciding between deep learning, compact statistical models, and direct wet-lab experiments depends on dataset size, pattern complexity, screening scale, and clinical stakes (**Table 1-5**).

**Table 1-5. Decision criteria for applying AI models versus classical statistics or direct experimentation.**

| Favorable conditions for AI | Conditions favoring classical statistics or direct experiments |
|-----------------------------|---------------------------------------------------------------|
| Large training datasets (1,000+ examples) | Very small datasets (<100 examples) |
| High-dimensional nonlinear patterns | Direct mechanistic hypothesis testing |
| Expensive or slow physical assays | High-stakes clinical decisions lacking independent validation |
| Massive screening scale (millions of candidates) | Simple problems solved cleanly by standard statistical tests |
| Related pretrained models available (transfer learning) | Target population or assay mismatched with training data |

Three structural questions—candidate volume, labeled dataset scale, and pattern nonlinearity—separate genomic tasks across statistical tests, classical machine learning, deep learning, and transfer learning.

<iframe src="../assets/interactive/ch01-when-to-use-ai.html" title="Interactive decision guide and quadrant map for choosing statistics, machine learning, or deep learning" loading="lazy" style="display:block;width:100%;height:503px;margin:1.5em 0 1em;border:0">

![Interactive decision tree paired with dataset size versus pattern complexity quadrant map of genomic tasks](../assets/interactive/ch01-when-to-use-ai.png)

</iframe>

Mapping twelve representative genomic tasks by dataset size and pattern complexity places Hardy-Weinberg tests and GWAS linear models in the classical statistical regime, AlphaFold and Enformer in the large-scale deep-learning regime, and data-limited rare-disease cohorts in the regime where transfer learning or direct experimentation beats training deep models from scratch.

### Common Failure Modes and Empirical Lessons

Empirical breakdowns in clinical and genomic machine learning repeatedly stem from four pitfalls—most notably **overfitting** (memorizing training-set noise or workflow artifacts at the expense of accuracy on unseen cohorts), excessive model complexity in sparse regimes, **population bias** (systematic error when training databases under-represent target genetic ancestries; **Figure 1-9**), and observational confounding (**Table 1-6**).

**Table 1-6. Recurring failure modes in genomic and clinical machine learning.**

| Failure mode | Example | Root cause | Practical lesson |
|--------------|---------|------------|------------------|
| Overfitting and shortcut learning | Illustrative hospital EHR sepsis predictor: ~80% training accuracy collapsing near random chance at external sites | Model exploited clinical workflow artifacts (such as nurse vital-sign check timing) instead of underlying physiology | Validate on truly independent cohorts from distinct sites and instruments |
| Unnecessary model complexity | Illustrative low-data task where linear models (~87%) beat deep networks (~85%); confirmed empirically in NAIAD (<10% of Norman perturbation data; [Qin et al. 2024](https://doi.org/10.48550/arxiv.2411.12010)) | Complex models overfit sparse regimes where signal is nearly linear | Benchmark simple baselines first and add complexity only when justified |
| Population and ascertainment bias | Across 55 missense variant effect predictors (VEPs) and 14 ancestries, clinical-trained predictors show up to 30–34 percentage-point ancestry spreads correlating with lower ClinVar representation (*r* = −0.92 to −0.93), whereas population-free models (ESM-1b, CPT-1, GEMME) show 5.7–6.9 percentage-point spreads ([Pathak et al. 2026](https://doi.org/10.1038/s41588-026-02873-8)); in *All of Us*, known P/LP detection across 73 actionable genes is 2.13% in European vs 1.52% in African ancestry (*p* < 0.00001; [Venner et al. 2024](https://doi.org/10.1038/s42003-023-05708-y)) | Historical genomic databases heavily over-represented European ancestry (~81% of GWAS Catalog in 2016; [Popejoy & Fullerton 2016](https://doi.org/10.1038/538161a)), causing clinical models to conflate ancestry-specific rarity with pathogenicity | Inspect training ancestry composition, prefer population-free or multi-ancestry models, and report stratified performance |
| Confounding | Observational model flags Gene X as driving Disease Y | Shared upstream Inflammation drives both Gene X and Disease Y | Sketch the causal DAG and confirm candidates with controlled perturbation |

![Ancestry of GWAS participants, differences between ancestries in variant predictors, and known variants found in two ancestries](../assets/figures/ch01_fig09_whose_genomes.png)

**Figure 1-9. Whose genomes the data represent.** (a) About 81 of every 100 participants in the GWAS Catalog in 2016 had European ancestry. (b) Difference between 14 ancestries in the share of variants predicted to be damaging, for two groups of predictors. The darker end of each bar spans the range across predictors. (c) People with a known pathogenic or likely pathogenic variant in 73 actionable genes in *All of Us*: 2.13% of those with European ancestry and 1.52% of those with African ancestry. Each square holds 10,000 people, and each red mark is one person with such a variant.

Three classic diagnostic traps recur across genomic modeling: confounding in bulk RNA-seq, linkage disequilibrium around a GWAS lead SNP, and workflow or train-test split leakage in clinical predictors.

<iframe src="../assets/interactive/ch01-causation-quiz.html" title="Interactive concept check on correlation, causation, GWAS LD, and data leakage" loading="lazy" style="display:block;width:100%;height:423px;margin:1.5em 0 1em;border:0">

![Three-question concept check on correlation, causation, linkage disequilibrium, and validation leakage](../assets/interactive/ch01-causation-quiz.png)

</iframe>

Recognizing these inference traps—confounding in bulk RNA-seq, linkage disequilibrium tagging non-causal neighbors around a GWAS lead SNP, and workflow or split leakage in clinical cohorts—anchors responsible use of AI in genomics. Because modern sequencing and single-cell assays generate variants and regulatory hypotheses orders of magnitude faster than wet laboratories can validate them, computational prioritization across classical heuristics, rule-based interpreters, machine learning, and deep neural networks is indispensable for focusing experimental budgets (**Figure 1-3**; **Table 1-1**). Yet observational predictors capture statistical correlation rather than biological mechanism; establishing causation depends on explicit causal DAGs paired with controlled perturbations such as CRISPR knockout or pharmacological blockade (**Figure 1-5**; **Table 1-2**). Landmark systems spanning protein structure (AlphaFold 2 and 3), variant interpretation (DeepVariant, AlphaMissense, Enformer), single-cell foundation models (Geneformer, scGPT), and virtual screening show how iterative, scientist-guided active-learning loops accelerate discovery when researchers benchmark simple baselines first, audit for workflow shortcuts and ancestry bias across diverse populations, and confirm top computational leads experimentally (**Figure 1-7**; **Figure 1-8**; **Table 1-6**).
