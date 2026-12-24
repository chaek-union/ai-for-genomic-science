# Chapter 1: Why AI for Genomic Science?

[Interactive: Chapter 1](https://chaek-union.github.io/ai-for-genomic-science/interactive/chapter1.html) — Explore the variant hunting problem and see how AI narrows the search.

Dr. Sarah An stares at whole-genome sequencing (WGS) data from a 7-year-old patient with severe skeletal abnormalities, neurodevelopmental delays, and metabolic dysfunction. Both parents are unaffected, which points toward a *de novo* mutation that arose spontaneously in the child. Compared against the human reference genome, the patient's WGS carries 4.5 million genetic variants, and trio filtering leaves roughly 70 *de novo* candidates absent from both parents. Standard pathogenicity scores such as CADD and PolyPhen-2 narrow that set to 3 coding variants in poorly characterized genes and 7 noncoding variants in putative regulatory regions. Validating a single candidate experimentally requires roughly 2 to 3 months and $8,000–15,000, so testing all 10 would demand more than two years and over $100,000, with the noncoding candidates requiring cell-type-specific enhancer assays and CRISPR editing in patient-derived cells. Three days later, Sarah ranks the 10 candidates with an AI variant-prioritization model trained on millions of variants and functional genomics profiles, focusing on 2 high-confidence leads: a coding variant in a skeletal development gene and a noncoding variant in an enhancer predicted to disrupt transcription factor binding in developing bone and neural tissue. Within two months, functional experiments confirm the noncoding enhancer variant as causative, showing how computational prioritization narrows an otherwise intractable search space so laboratory experiments target the strongest mechanistic hypotheses.

---

## Learning objectives

By the end of this chapter, you will be able to:

- Describe the data and hypothesis-validation bottleneck in modern genomics.
- Distinguish classical sequence algorithms, rule-based AI, machine learning, and deep learning using genomic examples.
- Separate statistical association from biological causation and explain why perturbation experiments are required to establish causation.
- Summarize landmark AI applications across protein structure, variant interpretation, single-cell genomics, and drug discovery.
- Judge when a genomic problem benefits from AI models and when classical statistics or direct experimentation is more appropriate.

---

## The biological challenge

Modern genomics produces data and candidate hypotheses far faster than wet laboratories can test them. Whole-genome sequencing routinely reads a human genome of approximately 3 billion nucleotides, where each individual carries 3 to 5 million variants relative to the reference assembly ([1000 Genomes Project Consortium, 2015](https://doi.org/10.1038/nature15393)). Single-cell RNA sequencing profiles millions of cells in a single study, epigenome assays map chromatin accessibility across millions of candidate cis-regulatory regions, and mass-spectrometry proteomics acquires millions of spectra identifying thousands to tens of thousands of peptides and proteins depending on the platform and study design. Every large-scale dataset multiplies the number of testable biological hypotheses: genome-wide association studies (GWAS) flag hundreds of loci per complex trait, most of them in noncoding regions without an obvious target gene; rare-disease cohorts yield dozens of candidate variants per patient; tumor sequencing uncovers hundreds of somatic mutations where a small subset of drivers sits among neutral passengers; and single-cell and spatial transcriptomic atlases imply thousands of cell-type-specific regulatory programs and cell-cell signaling interactions. Beyond raw volume, biological systems are deeply context-dependent and combinatorial. Genes act inside interacting networks where a variant that is benign in one genetic background, cell type, developmental stage, or environment can become pathogenic in another. Pairs of individually harmless variants can interact epistatically, causing the space of combinations to grow exponentially, while pleiotropy links single genes to multiple phenotypes and multiple genes to each trait. Because testing 500 GWAS loci one by one would take decades, computational models are needed to rank which hypotheses merit experimental validation first.

---

## Hierarchy of artificial intelligence

Artificial intelligence (AI) covers computational techniques built to perform tasks associated with human reasoning, perception, or decision-making, ranging from rule-driven diagnostic systems to protein structure prediction and cell-type classification. Outside AI altogether sit classical bioinformatics algorithms such as BLAST, which search databases using explicit seed-and-extend scoring heuristics programmed by humans. Within AI, symbolic or rule-based systems encode domain criteria into structured decision rules, machine learning (ML) infers statistical patterns directly from data, and deep learning (DL) is a specialized branch of ML built on multi-layered neural networks.

### Machine learning

Machine learning infers predictive rules directly from labeled examples. An experienced chef tastes thousands of dishes and recognizes an imbalance without consulting a written recipe; in the same way, a machine learning classifier trained on thousands of known promoters and background sequences discovers informative sequence patterns automatically without requiring hand-coded thresholds such as a TATA box at position -25 and GC content above 60%. Consider a supervised classifier predicting whether a genetic variant has a functional impact from three numerical inputs: evolutionary conservation, population allele frequency, and predicted structural change. Training follows an iterative feedback cycle: the model begins with random internal parameters, compares its predictions against known labeled variants, measures its error with a loss function, nudges the parameters to reduce that error, and repeats the loop thousands of times until predictions stabilize.

> *Optional: The Math*
>
> For a simple linear model, training discovers numerical weights for each feature automatically from labeled examples:
>
> `Score = (Conservation × w₁) + (Frequency × w₂) + (StructuralChange × w₃) + bias`
>
> A positive `w₁` indicates that evolutionary conservation pushes predictions toward pathogenicity, whereas a negative `w₂` indicates that common population variants tend to be benign. None of these coefficients are hand-assigned; all are fitted from data.

### Deep learning

Deep learning stacks many layers of artificial neurons so that each layer transforms the representations computed by the previous layer. On regulatory DNA, early layers learn short local sequence motifs such as TATA or CAAT boxes, middle layers assemble those motifs into multi-motif regulatory modules, deeper layers capture context-dependent grammar, and final layers predict cell-type-specific enhancer activity. Because the network learns these hierarchical representations directly from raw sequence or molecular inputs without manual feature engineering, deep learning scales well to high-dimensional genomic data.

### Classification of genomic tools

![The AI Hierarchy](../assets/figures/chapter1_ai_hierarchy_v2.png)

*Figure 1.1. Conceptual hierarchy and input-to-output abstraction across computational paradigms. (a) Set relationships placing classical algorithms (BLAST, BWA, dynamic programming) outside artificial intelligence, separating rule-based AI (InterVar, ACMG/AMP rules) and machine learning (Random Forest, SVM, CADD) as siblings inside AI, and nesting deep learning (DeepVariant, Enformer, Borzoi, AlphaFold, Evo 2) within machine learning. (b) Parallel input-to-output workflows contrasting hand-coded rules, engineered tabular features, and direct neural representations learned from raw DNA or protein sequences.*

| Tool | Category | Basis of classification |
|------|----------|-------------------------|
| BLAST | Classical algorithm (outside AI/ML) | Explicit seed-and-extend scoring heuristics programmed by humans |
| ACMG/AMP rule interpreter (e.g., InterVar) | Rule-based AI (not ML) | Structured symbolic decision rules encoding clinical guidelines |
| Random Forest classifier | ML (not DL) | Learns decision trees from labeled training data without neural layers |
| AlphaFold | DL | Multi-layered neural networks learning structural representations directly |

---

## Correlation and causation in AI inference

AI models learn statistical associations from observational data; they cannot establish causation on their own. Suppose RNA sequencing reveals that Gene X expression correlates tightly with Disease Y severity ($r = 0.85$, $p < 0.001$). From observational correlation alone, the valid conclusion is that Gene X expression and Disease Y are statistically associated. Concluding that Gene X causes Disease Y or that inhibiting Gene X will cure the disease goes beyond what the data support, because four distinct causal structures generate the exact same statistical correlation while demanding completely different interventions.

| Causal structure | Underlying biology | Appropriate intervention |
|------------------|--------------------|--------------------------|
| Gene X → Disease Y | Gene X directly drives pathology | Target Gene X therapeutically |
| Disease Y → Gene X | Disease pathology induces Gene X expression | Treat the underlying disease mechanism |
| Inflammation → Gene X and Disease Y | A shared upstream confounder drives both | Target inflammation |
| Environmental exposure → Gene X and Disease Y | A shared external factor drives both | Modify the environmental exposure |

All four causal diagrams produce identical scatter plots in observational data, so no purely observational predictor can separate them. As Richard McElreath summarizes in *Statistical Rethinking*, *"The causes of the data cannot be extracted from the data alone."*

<iframe src="../assets/animations/same-correlation.html" title="Three causes give the same correlation, but only one responds when Gene X is knocked out" loading="lazy" style="display:block;width:100%;height:570px;margin:1.5em 0 1em;border:0">

![Three causes give the same correlation, but only one responds when Gene X is knocked out](../assets/animations/same-correlation.png)

</iframe>

The animation counts Gene X mRNA and damaged cells in tissue from 28 simulated patients. It then replays three of the scenarios in the table: Gene X damages the cells, damaged cells switch on Gene X, or inflammation does both. All three end in the same tissue and the same scatter plot, so the plot cannot tell them apart. They separate only when CRISPR cuts Gene X, because the damage falls only where Gene X was the cause.

### Molecular experiments for establishing causation

Establishing causation requires controlled experimental perturbation paired with mechanistic verification. First, investigators intervene directly on the candidate factor—through CRISPR knockout or knockdown to delete or suppress transcription, small-molecule inhibition to block protein activity, or overexpression vectors to increase abundance—and measure whether the phenotype shifts in the predicted direction within the relevant cell type, developmental stage, and environment. Second, biochemical assays, imaging, and sequencing confirm the molecular intermediates, testing whether the perturbed gene actually binds the predicted targets or activates the expected signaling cascade. Large-scale perturbation resources now bridge computational ranking and causal testing directly: a genome-scale CRISPRi Perturb-seq atlas in KOLF2.1J human induced pluripotent stem cells targeted 11,692 genes across more than 2.5 million filtered single cells (median >5,000 UMIs per cell), pairing transcriptional remodeling with cellular fitness screens ([Nourreddine et al., 2026, Nature Biotechnology](https://doi.org/10.1038/s41587-026-03199-w)). In this division of labor, AI models prioritize which subset of 1,000 candidate genes to perturb first, while molecular perturbation establishes causal effects.

---

## Causal models as pathway diagrams

Biologists routinely build causal models under the names of pathway diagrams and signaling cascades:

```
Transcription Factor (TF)
           ↓
    Enhancer Activity
           ↓
    Gene Expression
           ↓
      Protein Level
           ↓
        Phenotype
```

In this diagram, each directed arrow indicates a causal step. Transcription factor activity correlates with protein level, yet the transcription factor affects protein abundance indirectly through enhancer activation and gene transcription. Testing whether transcription factor activity drives the phenotype therefore requires perturbing the factor itself—for instance via CRISPR editing or a dominant-negative construct—since TF-phenotype correlation in bulk RNA-seq cannot isolate direct effects. In statistics and computer science, pathway diagrams without feedback cycles are formalized as Directed Acyclic Graphs (DAGs). Sketching the hypothesized DAG before interpreting a model's output clarifies which confounding paths exist and which perturbation cleanly tests the mechanism.

![Rare-disease variant triage funnel and causal intervention DAG](../assets/figures/chapter1_figure3_discovery_causal_dag.png)

*Figure 1.3. Linking AI-assisted variant triage to causal validation under confounding. (a) Five-stage rare-disease trio WGS narrowing funnel from 4.5 million genome-wide variants through ~70 de novo candidates and 10 filtered variants (3 coding, 7 noncoding) to 2 AI-prioritized leads (1 coding, 1 noncoding enhancer) and 1 CRISPR-validated causal enhancer variant. (b) Observational correlation (r = 0.85) cannot distinguish direct causation (Gene X to Disease Y) from a shared upstream confounder (Inflammation driving both Gene X and Disease Y); experimental CRISPR intervention, do(Gene X), severs only the incoming confounding edge into Gene X while leaving the downstream causal pathway open to direct test.*

---

## Mechanistic hypotheses and statistical significance

Introductory statistics courses often center on null-hypothesis significance testing—obtaining $p < 0.05$ to establish that an effect differs from zero. Genomic discovery usually asks a sharper question: which biological mechanism explains a phenotype? Consider a Type 2 diabetes GWAS identifying 200 associated variants. Rejecting the null hypothesis establishes statistical association at each locus, yet determining whether a specific variant disrupts a transcription factor binding site, weakens an enhancer, alters splicing, or destabilizes a coding domain requires evaluating competing mechanistic hypotheses. Just as a mechanic troubleshooting a car that refuses to start compares concrete failure hypotheses—dead battery, starter motor, or fuel pump—genomic researchers use AI predictions to formulate and rank candidate molecular mechanisms. When a sequence model assigns a 95% pathogenicity score to a variant, the informative follow-up is examining which molecular feature drove that score (such as loss of a motif, altered splice probability, or structural destabilization) and designing targeted assays that discriminate among the competing hypotheses.

---

## Landmark applications in genomics

### Protein structure prediction

AlphaFold 2 reached near-experimental accuracy on 3D protein structure prediction in hours, achieving a CASP14 median backbone $\text{r.m.s.d.}_{95}$ of 0.96 Å compared with 2.8 Å for the next-best method ([Jumper et al., 2021, Nature](https://doi.org/10.1038/s41586-021-03819-2)). AlphaFold 3 later replaced the Evoformer and structure module with a 48-block Pairformer and an atom-level diffusion architecture that jointly models proteins, DNA, RNA, small-molecule ligands, ions, modified residues, and glycans, outperforming AutoDock Vina ($P = 2.27 \times 10^{-13}$) and RoseTTAFold All-Atom ($P = 4.45 \times 10^{-25}$) on the 428-target PoseBusters v.1 benchmark ([Abramson et al., 2024, Nature](https://doi.org/10.1038/s41586-024-07487-w)). Through the AlphaFold Protein Structure Database, more than 214 million predicted structures are now freely accessible to researchers worldwide ([Váradi et al., 2024, Nucleic Acids Research](https://doi.org/10.1093/nar/gkad1011)).

### Variant calling and interpretation

DeepVariant reformulated variant calling as image classification over sequencing read pileups and cut total per-genome calling errors by more than half on the PrecisionFDA Truth Challenge NA24385 benchmark (4,652 errors compared with 9,531 for the next-best caller; SNP F1 = 99.95%, indel F1 = 98.98%; [Poplin et al., 2018, Nature Biotechnology](https://doi.org/10.1038/nbt.4235)). For coding missense variants, AlphaMissense combined AlphaFold structural pretraining with multiple-sequence-alignment language modeling without training on ClinVar pathogenicity labels, avoiding clinical label circularity while reaching a variant-level ClinVar auROC of 0.940 across 18,924 variants and a per-gene auROC of 0.950 across 612 genes ([Cheng et al., 2023, Science](https://doi.org/10.1126/science.adg7492)). For noncoding DNA, convolutional models such as DeepSEA ([Zhou & Troyanskaya, 2015, Nature Methods](https://doi.org/10.1038/nmeth.3547)) and Basenji ([Kelley et al., 2018, Genome Research](https://doi.org/10.1101/gr.227819.117)), followed by the Transformer-based Enformer ([Avsec et al., 2021, Nature Methods](https://doi.org/10.1038/s41592-021-01252-x)), predict chromatin accessibility, histone marks, and gene expression directly from sequence—with Enformer ingesting 196,608 bp inputs and integrating regulatory interactions up to roughly 100 kb from a transcription start site.

### Single-cell foundation models

Single-cell foundation models adapt self-supervised pretraining to gene expression profiles, learning transferable representations of cell states and gene regulatory programs across tens of millions of cells. Geneformer was pretrained on Genecorpus-30M (29.9 million single cells spanning 561 datasets) to support transfer learning in chromatin and network biology ([Theodoris et al., 2023, Nature](https://doi.org/10.1038/s41586-023-06139-9)), while scGPT was pretrained on more than 33 million human cells from CELLxGENE and fine-tuned across cell-type annotation, multi-batch integration, and genetic perturbation prediction ([Cui et al., 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02201-0)).

### Drug discovery and virtual screening

Deep learning models routinely score more than 100 million virtual compounds in days, prioritizing chemically novel candidates for bench validation; this workflow identified halicin, a structurally distinct antibiotic active against drug-resistant bacteria ([Stokes et al., 2020, Cell](https://doi.org/10.1016/j.cell.2020.01.021)), and generative AI workflows have advanced novel targets such as a TNIK inhibitor to human clinical testing within 18 months ([Wu et al., 2026, Science](https://doi.org/10.1126/science.aeb0045)). Because more than 90% of compounds that show promise in preclinical animal studies fail in human clinical trials, regulatory frameworks have begun incorporating computational models and human-derived New Approach Methodologies. The FDA Modernization Act 2.0 (December 2022) and 3.0 (December 2025), together with the FDA ISTAND pilot program—which in 2024 accepted human Liver-Chip and AI-based neuroscience qualification submissions—provide formal pathways for these methods to supplement and reduce animal testing alongside traditional preclinical evaluation ([Wu et al., 2026, Science](https://doi.org/10.1126/science.aeb0045)).

Across these domains, successful AI applications share recurring properties: massive training corpora, well-defined quantitative objectives, experimental costs high enough that exhaustive testing is impossible, complex nonlinear patterns that defy manual rules, and rigorous wet-lab validation of top predictions.

---

## Iterative discovery loops and virtual cells

### Linear testing and iterative discovery loops

Classical hypothesis-driven biology typically follows a serial cycle—observation, single hypothesis, experiment, evaluation—that tests a small number of suspected mechanisms over months or years.

```
Traditional workflow:
Observe → Hypothesis → Experiment → Data → Accept/Reject → New Hypothesis

AI-guided discovery loop:
Large-scale data → Model training → Thousands of ranked predictions
         ↑                                          ↓
    New data ← Selective lab validation ← Prioritize by confidence and uncertainty
```

In an iterative discovery loop, a model scores thousands of hypotheses in parallel, experimentalists test the highest-priority or most informative subset, and both positive hits and negative misses return to retrain the model for the next cycle.

<iframe src="../assets/animations/discovery-loop.html" title="A model scores 900 variants, eight are tested in cells each round, and the results retrain the model" loading="lazy" style="display:block;width:100%;height:560px;margin:1.5em 0 1em;border:0">

![A model scores 900 variants, eight are tested in cells each round, and the results retrain the model](../assets/animations/discovery-loop.png)

</iframe>

The animation runs three turns of this loop on simulated data. A model scores 900 candidate variants with the weighted sum introduced earlier in this chapter, and only the eight highest scores are tested in cells. Hits and misses both join the training data, the weights are fitted again, and all 900 scores change before the next eight are chosen. In this run, the number of variants that change the cells rises from three to six to seven of eight.

### The AI Virtual Cell roadmap

A recent community Perspective proposed the concept of AI Virtual Cells (AIVCs): multi-scale computational systems intended to simulate molecular, cellular, and tissue behavior across species and experimental modalities ([Bunne et al., 2024, Cell](https://doi.org/10.1016/j.cell.2024.11.015)). As a community roadmap—not yet an operational universal simulator—the AIVC framework highlights both the ambition of *in silico* experimentation (simulating perturbations with calibrated uncertainty before selecting bench assays) and major unsolved scientific gaps, especially predicting perturbation responses in unseen cell types and contexts. Large-scale perturbation datasets such as X-Atlas/Orion, which profiled roughly 8 million dual-sgRNA cells at over 16,000 median UMIs per cell across HCT116 and HEK293T lines ([Huang et al., 2025, bioRxiv preprint](https://doi.org/10.1101/2025.06.11.659105)), are now being built to supply the training scale required for dose-dependent virtual cell models.

![Bunne et al. 2024, Cell - Figure 1](../assets/figures/Bunne2024-Cell-Figure1.jpg)

*Figure 1.2. Roadmap for the AI Virtual Cell (AIVC). Universal representations (UR) integrate cell states across modalities and species (A) to support predictive modeling and in silico perturbation (B), contingent on open benchmarks, interpretability, privacy safeguards, and community collaboration (C). Source: [Bunne et al., 2024, Cell](https://doi.org/10.1016/j.cell.2024.11.015), CC-BY 4.0.*

The table below gives an illustrative scale comparison showing why early-stage virtual triage attracts investment in pharmaceutical discovery; actual costs, timelines, and hit rates vary widely by therapeutic target and assay design.

| Approach (illustrative scale comparison) | Compounds screened | Illustrative cost | Illustrative timeline | Typical hit yield |
|------------------------------------------|--------------------|-------------------|-----------------------|-------------------|
| Physical high-throughput screening alone | 10,000 physical | ~$50M | ~2 years | 5–10 hits |
| Virtual pre-screening + focused bench assay | 100M virtual → 1,000 physical | ~$5M | ~6 months | 20–30 hits |

### Active learning with scientists in the loop

Recent experimental benchmarks quantify how closed-loop active learning accelerates biological discovery when computational predictions are paired with human experimental design:

```
Biological question → Model simulation →
  Scientist review and domain constraints →
    Targeted lab perturbation → Model retraining → (Next round)
```

In a closed-loop benchmark targeting >18,000 genes measured by CRISPRi/a flow cytometry, fine-tuning Geneformer-30M-12L on just 10 to 20 experimental perturbation examples tripled positive predictive value (from 3% to 9%) and raised AUROC from 0.63 to 0.86 ([Pershad et al., 2025, bioRxiv preprint](https://doi.org/10.1101/2025.07.08.663754)). Similarly, Bayesian experimental design with DiscoBAX improved aggregated GeneDisco Top-K recall from 29.3% under random selection to 44.1%, reaching 58.0% on the IL-2 assay and 56.5% on IFN-γ ([Lyle et al., 2023, ICML](https://doi.org/10.48550/arxiv.2312.04064)). Combinatorial CRISPR active-learning frameworks such as NAIAD likewise show that iterative selection outperforms one-shot screening while illustrating an important modeling boundary: when fewer than 10% of training data (~20 observations per gene in the Norman perturbation benchmark) are available, simple linear models outperform multilayer perceptrons ([Qin et al., 2024, arXiv preprint](https://arxiv.org/abs/2411.12010)). Across all of these loops, biological domain expertise remains indispensable for formulating questions, spotting experimental artifacts, and validating mechanisms.

---

## Practical AI literacy for biologists

### Skill tiers for biological researchers

| Tier | Typical audience | Core capabilities | Typical investment |
|------|------------------|-------------------|--------------------|
| Consumer | All biologists | Use published tools (AlphaFold, CADD, DeepVariant); evaluate predictions critically; spot dataset biases and know when to validate | Hours (this course) |
| User | Data-oriented biologists | Run pretrained models on custom datasets; manage preprocessing, visualization, and analysis pipelines | Weeks of practice |
| Developer | Computational biologists | Fine-tune or train new models; design architectures; collaborate closely with ML researchers | Months to years |

This textbook is designed to bring readers solidly through the Consumer and User tiers.

### Criteria for applying AI

| Favorable conditions for AI | Conditions favoring classical statistics or direct experiments |
|-----------------------------|---------------------------------------------------------------|
| Large training datasets (1,000+ examples) | Very small datasets (<100 examples) |
| High-dimensional nonlinear patterns | Direct mechanistic hypothesis testing |
| Expensive or slow physical assays | High-stakes clinical decisions lacking independent validation |
| Massive screening scale (millions of candidates) | Simple problems solved cleanly by standard statistical tests |
| Related pretrained models available (transfer learning) | Target population or assay mismatched with training data |

```
Need to prioritize or predict across many candidates?
  NO  → Direct experimental testing
  YES → At least ~1,000 labeled training examples?
    NO  → Classical statistics or compact ML models
    YES → Pattern too complex for linear or tree rules?
      NO  → Start with linear models or random forests
      YES → Train or fine-tune deep learning models
            ↓
      Validate top predictions experimentally
```

### Common failure modes and empirical lessons

| Failure mode | Example | Root cause | Practical lesson |
|--------------|---------|------------|------------------|
| Overfitting and shortcut learning | Illustrative hospital EHR sepsis predictor: ~80% training accuracy collapsing near random chance at external sites | Model exploited clinical workflow artifacts (such as nurse vital-sign check timing) instead of underlying physiology | Validate on truly independent cohorts from distinct sites and instruments |
| Unnecessary model complexity | Illustrative low-data task where linear models (~87%) beat deep networks (~85%); confirmed empirically in NAIAD (<10% of Norman perturbation data; [Qin et al., 2024](https://arxiv.org/abs/2411.12010)) | Complex models overfit sparse regimes where signal is nearly linear | Benchmark simple baselines first and add complexity only when justified |
| Population and ascertainment bias | Across 55 missense VEPs and 14 ancestries, clinical-trained predictors show up to 30–34 percentage-point ancestry spreads correlating with lower ClinVar representation ($r = -0.92$ to $-0.93$), whereas population-free models (ESM-1b, CPT-1, GEMME) show 5.7–6.9 percentage-point spreads ([Pathak et al., 2026](https://doi.org/10.1038/s41588-026-02873-8)); in *All of Us*, known P/LP detection across 73 actionable genes is 2.13% in European vs. 1.52% in African ancestry ($p < 0.00001$; [Venner et al., 2024](https://doi.org/10.1038/s42003-023-05708-y)) | Historical genomic databases heavily over-represented European ancestry (~81% of GWAS Catalog in 2016; [Popejoy & Fullerton, 2016](https://doi.org/10.1038/538161a)), causing clinical models to conflate ancestry-specific rarity with pathogenicity | Inspect training ancestry composition, prefer population-free or multi-ancestry models, and report stratified performance |
| Confounding | Observational model flags Gene X as driving Disease Y | Shared upstream Inflammation drives both Gene X and Disease Y | Sketch the causal DAG and confirm candidates with controlled perturbation |

---

## Core takeaways

Modern genomics generates variants, cells, and molecular profiles orders of magnitude faster than wet-lab assays can validate them, making computational prioritization necessary for managing experimental search spaces. Within computational biology, classical heuristic algorithms such as BLAST sit outside AI, symbolic clinical rule engines encode explicit guidelines, machine learning infers parameters from labeled examples, and deep learning constructs multi-layered representations directly from raw sequences or structures. Because predictive models capture statistical correlation rather than causation, establishing biological mechanisms still requires framing explicit causal pathway diagrams (DAGs) and running controlled molecular perturbations such as CRISPR editing or pharmacological inhibition. Landmark systems across protein structure (AlphaFold 2 and 3), variant interpretation (DeepVariant, AlphaMissense, Enformer), single-cell biology (Geneformer, scGPT), and virtual drug screening illustrate how iterative active-learning loops amplify experimental productivity when paired with transparent benchmarking, simple baselines, and vigilance against shortcut learning and ancestry bias.

---

<details>
<summary>Key terms</summary>

| Term | Definition |
|------|-----------|
| Artificial Intelligence (AI) | Computational methods designed to perform tasks associated with reasoning, perception, or decision-making |
| Machine Learning (ML) | Subset of AI in which algorithms learn predictive parameters directly from labeled or unlabeled data |
| Deep Learning (DL) | Subset of ML using multi-layered neural networks to learn hierarchical feature representations |
| Causal Inference | Frameworks and experimental designs for distinguishing cause-and-effect from observational association |
| DAG (Directed Acyclic Graph) | Formal causal pathway diagram whose directed arrows represent causal links without circular loops |
| Parameters | Numerical weights and biases adjusted during model training to fit patterns in data |
| Training Data | Labeled or unlabeled biological examples used to fit model parameters |
| Loss Function | Mathematical measure of prediction error minimized during training |
| Overfitting | Memorizing training-set noise or artifacts at the expense of accuracy on unseen data |
| Population Bias | Systematic error arising when training databases under-represent target genetic ancestries |
| Confounding | Spurious association produced when an unmeasured third variable influences both predictor and outcome |
| Foundation Model | Large model pretrained on broad biological corpora that transfers across downstream tasks |
| AI Virtual Cell (AIVC) | Conceptual roadmap for multi-scale computational models simulating cellular responses *in silico* |
| Active Learning | Closed-loop experimental strategy in which models select the most informative next wet-lab assays |
| CRISPR knockout/knockdown | Targeted genome or transcriptional perturbation used to test causal gene function |
| Drug inhibition | Small-molecule blockade of protein function to evaluate causal phenotypic effects |
| Overexpression | Experimental elevation of gene expression to test sufficiency for a phenotype |

</details>

---

## Review questions

<details>
<summary>1. Distinction among classical algorithms, rule-based AI, machine learning, and deep learning</summary>

Classical bioinformatics algorithms such as BLAST use explicit human-programmed heuristics (seed-and-extend sequence matching and scoring matrices) and sit outside AI and ML. Rule-based AI systems, such as symbolic ACMG/AMP clinical interpreters (for example, InterVar), encode structured domain criteria as logical decision rules without learning parameters from data. Machine learning algorithms, such as a Random Forest variant classifier, learn numerical decision rules from labeled training examples without multi-layered neural networks. Deep learning is a subset of ML that stacks many neural layers to learn hierarchical features directly from raw inputs, as in AlphaFold, DeepSEA, and Enformer.

</details>

<details>
<summary>2. Limits of observational AI for establishing disease causation</summary>

Observational AI models learn statistical associations, which cannot separate competing causal structures. A strong correlation between Gene X expression and Disease Y can arise because Gene X causes Disease Y, because Disease Y alters Gene X expression, or because a third factor such as inflammation or an environmental exposure drives both simultaneously. Separating these hypotheses requires controlled molecular perturbation—such as CRISPR knockout, drug inhibition, or overexpression—paired with mechanistic assays confirming that altering Gene X shifts the phenotype through the expected pathway.

</details>

<details>
<summary>3. Criteria for choosing AI models versus classical statistics or direct experiments</summary>

AI models are well suited when datasets contain thousands of examples, biological relationships involve nonlinear interactions across many variables, exhaustive laboratory testing is prohibitively slow or expensive, and the task requires prioritizing large candidate spaces (such as millions of noncoding variants or virtual compounds). Classical statistics, compact models, or direct experiments are preferable when fewer than ~100 samples are available, when a specific mechanistic hypothesis is already defined, when simple statistical comparisons suffice, or when high-stakes clinical decisions lack independent experimental validation.

</details>

---

## Further reading

- Abramson et al. (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* 630, 493–500. [DOI: 10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w)
- Bunne et al. (2024). How to build the virtual cell with artificial intelligence: Priorities and opportunities. *Cell* 187, 7045–7063. [DOI: 10.1016/j.cell.2024.11.015](https://doi.org/10.1016/j.cell.2024.11.015)
- Cheng et al. (2023). Accurate proteome-wide missense variant effect prediction with AlphaMissense. *Science* 381, eadg7492. [DOI: 10.1126/science.adg7492](https://doi.org/10.1126/science.adg7492)
- Cui et al. (2024). scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* 21, 1470–1480. [DOI: 10.1038/s41592-024-02201-0](https://doi.org/10.1038/s41592-024-02201-0)
- Jumper et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589. [DOI: 10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2)
- Lyle et al. (2023). DiscoBAX: Discovery of optimal intervention sets in genomic experiment design. *ICML 2023*. [DOI: 10.48550/arxiv.2312.04064](https://doi.org/10.48550/arxiv.2312.04064)
- Nourreddine et al. (2026). A genome-scale CRISPRi perturbation atlas in human pluripotent stem cells. *Nature Biotechnology*. [DOI: 10.1038/s41587-026-03199-w](https://doi.org/10.1038/s41587-026-03199-w)
- Pathak et al. (2026). Ancestry bias in variant effect predictors. *Nature Genetics*. [DOI: 10.1038/s41588-026-02873-8](https://doi.org/10.1038/s41588-026-02873-8)
- Pershad et al. (2025). Closing the loop on single-cell foundation models with experimental perturbations. *bioRxiv* (preprint). [DOI: 10.1101/2025.07.08.663754](https://doi.org/10.1101/2025.07.08.663754)
- Poplin et al. (2018). A universal SNP and small-indel variant caller using deep neural networks. *Nature Biotechnology* 36, 983–987. [DOI: 10.1038/nbt.4235](https://doi.org/10.1038/nbt.4235)
- Theodoris et al. (2023). Transfer learning enables predictions in network biology. *Nature* 618, 616–624. [DOI: 10.1038/s41586-023-06139-9](https://doi.org/10.1038/s41586-023-06139-9)
- Váradi et al. (2024). AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences. *Nucleic Acids Research* 52, D368–D375. [DOI: 10.1093/nar/gkad1011](https://doi.org/10.1093/nar/gkad1011)
- Venner et al. (2024). The frequency of pathogenic variation in the *All of Us* cohort reveals ancestry-driven disparities. *Communications Biology* 7, 174. [DOI: 10.1038/s42003-023-05708-y](https://doi.org/10.1038/s42003-023-05708-y)
- Wu et al. (2026). Reimagining human-centric drug development with AI and New Approach Methodologies. *Science*. [DOI: 10.1126/science.aeb0045](https://doi.org/10.1126/science.aeb0045)
