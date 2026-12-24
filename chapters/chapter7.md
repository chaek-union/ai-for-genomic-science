# Chapter 7: Machine Learning Ensemble Methods for Variant Interpretation

At 2 PM on a Tuesday, Dr. Sarah An's clinical genomics lab is reviewing a rare missense variant in *SCN1A*—a voltage-gated sodium channel gene linked to severe pediatric epilepsy—identified in a child with developmental delay and refractory seizures. The substitution is `ENST00000674923.1:c.434T>C` (`p.Met145Thr`, GRCh38 `chr2:166,056,450 A>G`), replacing a hydrophobic methionine with a polar threonine inside the first transmembrane helix of repeat I (segment S1, residues 129–146). When the fellow projects the single-tool annotations on the screen, the scores pull the group in conflicting directions. Nucleotide conservation is extreme (`phyloP100way = 9.12`, `phastCons100way = 1.00`), and the allele is completely absent from 1,456,296 exome chromosomes in gnomAD v4. SIFT scores the substitution at `0.00` (deleterious) but attaches a low-confidence alignment diversity warning. PolyPhen-2 lands at `0.702` ("possibly damaging"), squarely inside its gray zone below the high-confidence `0.909` HumVar threshold. Because each single-axis tool captures only one slice of biology and carries its own calibration quirks, manual eyeballing leaves clinicians uncertain how much weight to assign each score. Combining complementary signals through machine-learning ensembles—and later through self-supervised and weakly supervised deep models—gives the lab a quantitative score (`CADD = 27.2`, `REVEL = 0.956`) grounded in statistical training.

---

## The Biological Challenge of Multi-Signal Variant Integration

No single evolutionary or structural feature separates pathogenic from benign variants across the entire genome. Cross-species conservation detects purifying selection in ancient enzymes and ion channels yet misses recent primate regulatory elements and rapidly evolving domains. Structural predictors locate catalytic-pocket clashes yet lose resolution inside intrinsically disordered regions lacking experimental coordinates. Population allele frequency eliminates common neutral polymorphisms yet cannot by itself distinguish a novel pathogenic mutation from the tens of thousands of ultra-rare benign mutations carried by every healthy person. Meanwhile, single-axis tools exhibit predictable statistical trade-offs: SIFT yields conservative alignments that miss subtle structural perturbations, whereas PolyPhen-2 HumDiv trades higher false-positive rates for greater sensitivity. Across 4.5 to 5.0 million variants in a whole genome—or 20,000 to 30,000 exonic variants in a clinical exome—reconciling dozens of overlapping annotations by hand is infeasible and irreproducible. Machine-learning ensemble methods formalize that integration by learning feature weights, nonlinear interactions, and calibrated scores across thousands to millions of labeled or evolutionarily simulated variants. The sections below examine three generations of variant effect prediction (Figure 7-1): feature-integration models (CADD v1.0 through v1.7 and DANN), supervised and unsupervised meta-predictors (MetaLR, MetaSVM, Eigen, and REVEL), and modern deep evolutionary and structural models (EVE, ESM1b, PrimateAI-3D, AlphaMissense, CPT-1, and popEVE), alongside the benchmark circularity pitfalls and ClinGen clinical calibration frameworks governing their real-world use.

---

## Ensemble Learning and Error Reduction

### Complementary Signals and Variance Reduction

Combining independent estimators reduces prediction error whenever individual models make partially uncorrelated mistakes, a statistical property familiar from aggregating multiple expert measurements of an unknown physical quantity. Suppose predictor A captures 70% of truly damaging variants at a 20% false-positive rate because it emphasizes deep sequence conservation, while predictor B captures 65% at a 10% false-positive rate because it emphasizes protein core packing. Relying solely on predictor A discards structural context. Learning a joint decision boundary over both outputs separates concordant damaging calls, concordant benign calls, and discordant edge cases where one signal is informative and the other is noisy. In genomic variant interpretation, historical ensemble methods fall into two main architectural families before the arrival of end-to-end protein and genomic foundation models (Figure 7-1(a–b)). Feature-integration ensembles such as CADD (linear SVM in v1.0, L2-regularized logistic regression in v1.1–v1.7) and DANN (deep neural network) ingest raw nucleotide, conservation, transcript, and epigenomic annotations directly and learn feature weights from evolutionary training proxies. Meta-predictors such as MetaLR, MetaSVM, Eigen, and REVEL treat existing variant predictors as input features and combine their scores via logistic regression, support vector machines, spectral decomposition, or random forests. Comparing both families reveals how training-label selection—evolutionary proxies, curated clinical databases, or unsupervised statistics—shapes downstream generalization and circularity risk far more strongly than model complexity alone.

---

## CADD: Combined Annotation Dependent Depletion

### Proxy-Neutral Evolutionary Training and Avoided Frequency Circularity

Combined Annotation Dependent Depletion (CADD; Kircher et al. 2014; Rentzsch et al. 2019; Schubach et al. 2024) solved a central problem in genomic machine learning: curated clinical databases like ClinVar and HGMD are tiny, heavily biased toward well-studied coding genes, and nearly empty in non-coding DNA. CADD therefore avoids clinical pathogenicity labels during training and constructs two massive genome-wide training classes directly from evolutionary divergence (Figure 7-1(a)). The proxy-neutral ("observed") class consists of approximately 14.7 to 15 million human-lineage-derived alleles that became fixed or nearly fixed in modern humans (derived allele frequency ≥95% in human populations, with fewer than 5% still polymorphic in 1000 Genomes) relative to the inferred human–chimpanzee/ape ancestral sequence reconstructed from Ensembl EPO MSAs. Because these substitutions arose on the human branch and swept to fixation across the species, purifying selection filtered out strongly deleterious changes before they could fix. The contrast ("simulated") class consists of an equal number of *de novo* variants simulated under an empirical mutation model that accounts for CpG hypermutability, local sequence context, and regional mutation rate variations without any selective filter. Training a classifier to distinguish simulated unfiltered mutations from fixed human-derived alleles lets CADD score every one of the ~9 billion possible single-nucleotide substitutions and tens of millions of indels across coding and non-coding DNA alike. Crucially, CADD excludes variant-level human population allele frequency from its input features. That exclusion enables scoring novel mutations unseen in population catalogs without double-counting allele-frequency rules during clinical interpretation (Kircher et al. 2014; Schubach et al. 2024).

<iframe src="../assets/animations/cadd-training.html" title="How CADD learns from common and simulated variants" loading="lazy" style="display:block;width:100%;height:538px;margin:1.5em 0 1em;border:0">

![How CADD learns from common and simulated variants](../assets/animations/cadd-training.png)

</iframe>

**Animation: Schematic illustration of CADD's selection-contrast logic on a simplified two-feature population simulation.** In actual CADD training, the selection-filtered class consists of ~14.7–15 million human-lineage-derived alleles fixed or nearly fixed in humans (derived allele frequency ≥95%) relative to the human–ape ancestor, contrasted against context-matched simulated *de novo* mutations across hundreds of expanded genomic features.

### Annotations, Model Evolution from Version 1.0 to 1.7, and Phred Scaling

In its original release (CADD v1.0; Kircher et al. 2014), the feature matrix combined 63 distinct genomic annotations spanning phylogenetic conservation (phyloP, phastCons, GERP++ across primate, mammalian, and vertebrate trees), Variant Effect Predictor (VEP) transcript consequences, protein-level scores (SIFT, PolyPhen-2, Grantham), ENCODE chromatin and transcription factor tracks, splice-site proximity, and regional sequence-context statistics. Those 63 annotations were expanded via one-hot encoding, missingness indicators, and pairwise interaction terms into 949 numeric model features averaged across 10 linear Support Vector Machines (SVMs). Beginning with CADD v1.1 and continuing through v1.7 (Rentzsch et al. 2019; Schubach et al. 2024), the model architecture moved from linear SVMs to L2-regularized logistic regression over consequence-crossed interaction features, which runs faster, calibrates probabilities cleanly, and preserves per-feature interpretability. CADD v1.7 (Schubach et al. 2024) substantially modernized the feature set to more than 100 annotations by integrating deep-learning outputs directly as features. New inputs include zero-shot ESM-1v protein language model scores (covering missense variants, in-frame indels, and stop-gains), RegSeq regulatory convolutional neural network predictions (matching Enformer accuracy on MPRA benchmarks at a fraction of the computational cost), Zoonomia 241-mammal phyloP conservation, APARENT2 3′ UTR polyadenylation scores (raising 3′ UTR average precision from `0.105` to `0.381`), and Roulette local mutability estimates. Those additions lifted ProteinGym deep mutational scanning Spearman correlation from `0.217` to `0.250` and ClinVar AUROC to `0.982` (Schubach et al. 2024). Applied to Dr. Sarah An's verified *SCN1A* variant (`ENST00000674923.1:c.434T>C`, `p.Met145Thr`, GRCh38 `chr2:166,056,450 A>G`, domain I S1 transmembrane helix), CADD assigns a Phred score of `27.2`, placing it in the top ~0.19% of all possible human single-nucleotide substitutions. Positive feature contributions come from extreme vertebrate and mammalian conservation (`phyloP100way = 9.12`, `phastCons100way = 1.00`), deleterious amino acid consequence in a transmembrane helix (`SIFT = 0.00`, `PolyPhen-2 = 0.702`), and canonical transcript context—with zero contribution from gnomAD allele frequency, because CADD deliberately omits variant population frequency from its feature matrix. Even at `CADD = 27.2`, Phred ranks remain continuous indices on a genome-wide scale: roughly 74% of all possible missense substitutions score below `20`, while roughly 76% of substitutions scoring `≥ 20` are non-coding (Kircher et al. 2014), so clinical interpretation combines CADD with gene-level constraint, segregation, and ClinGen-calibrated thresholds.

> *Optional: The Math*
>
> CADD v1.0 trained a linear Support Vector Machine over its expanded feature vector `x` (949 features derived from 63 annotations, including interaction terms), computing a raw decision value `z = wᵀx + b`. From CADD v1.1 through v1.7, the model uses L2-regularized logistic regression over expanded annotations and consequence-crossed interaction features, estimating the posterior probability that a variant belongs to the simulated unfiltered class:
>
> `P(simulated | x) = 1 / (1 + exp(−(wᵀx + b)))`
>
> Raw scores *z* for all ~9 billion possible GRCh38 SNVs are then ranked and transformed onto a Phred-like logarithmic scale:
>
> `CADD_Phred = −10 × log₁₀(rank / N_total)`
>
> A Phred score of `10` corresponds to the top 10% most deleterious substitutions genome-wide, `20` to the top 1%, `30` to the top 0.1%, and `40` to the top 0.01%.

---

## DANN: Nonlinear Feature Integration

Linear and logistic models capture feature interactions only when researchers explicitly engineer pairwise cross-terms. Deep Annotation of geNetic variatioN (DANN; Quang et al. 2015) tested whether a multilayer neural network could learn nonlinear feature interactions automatically from the exact same 949 expanded input features and fixed-versus-simulated training labels constructed for CADD v1.0. DANN used a feedforward architecture containing three hidden layers of 1,000 hyperbolic tangent (`tanh`) units each with `0.1` dropout regularization, initialized via stacked denoising autoencoders before supervised fine-tuning. On CADD's own held-out test set separating simulated *de novo* variants from fixed human-lineage-derived alleles, classification accuracy rose from `58.2%` for the linear SVM and `59.8%` for logistic regression to `66.1%` for DANN—roughly a 19% relative reduction in classification error and a 14% relative gain in AUROC (Quang et al. 2015). That jump confirmed that nonlinear cross-annotation interactions carry real evolutionary signal in tabular genomic data. Subsequent independent clinical benchmarking told a more cautionary story, however: on held-out ClinVar missense variants in Ioannidis et al. (2016), DANN scored AUROC `0.833`, trailing CADD (`0.902`), Eigen (`0.910`), MetaLR (`0.917`), MetaSVM (`0.933`), and REVEL (`0.957`; Figure 7-2(a)). Its dense hidden layers also reduced per-feature interpretability, and the original 2015 weights were never updated to absorb newer genomic annotations. DANN therefore remains a useful historical milestone illustrating nonlinear tabular modeling, while contemporary clinical workflows use CADD v1.7, calibrated missense predictors, and the modern deep models covered later in this chapter.

---

## Meta-Predictors: MetaLR, MetaSVM, and Eigen

### Supervised Meta-Predictors: MetaLR and MetaSVM

Meta-predictors treat outputs from established single-axis tools as input features and train a second-layer model to combine them. MetaLR (logistic regression) and MetaSVM (radial-kernel support vector machine) were developed across 87.3 million precomputed human exomic nonsynonymous SNVs (nsSNVs) in dbNSFP (Dong et al. 2015). Both methods apply exclusively to missense substitutions—never to non-coding, intronic, or structural variants. Both classifiers were trained on curated UniProt variants (14,191 Mendelian disease-associated versus 22,001 neutral missense substitutions), avoiding ClinVar during training. Both classifiers ingest exactly ten features: nine component deleteriousness and conservation scores from dbNSFP (`SIFT`, `PolyPhen-2` [HumDiv/HumVar], `GERP++`, `MutationTaster`, `MutationAssessor`, `FATHMM`, `LRT`, `SiPhy`, and `phyloP`) plus the maximum minor allele frequency (`MMAF`) across 1000 Genomes populations. Neither PROVEAN, VEST, nor CADD is among the inputs to MetaLR or MetaSVM (Dong et al. 2015). Output scales also differ between the two sister methods: MetaLR outputs a calibrated probability from `0` to `1` with a default decision threshold of `0.5`, whereas MetaSVM outputs an unbounded raw SVM decision margin centered at `0` (`> 0` deleterious; only its dbNSFP rankscore rescales onto `0–1`). Embedding 1000 Genomes allele frequency directly inside MetaLR and MetaSVM boosted historical benchmark separation over common polymorphisms, yet created a serious clinical liability: because ACMG/AMP classification already evaluates population frequency under dedicated criteria (`BA1`, `BS1`, `PM2`), ClinGen explicitly excludes allele-frequency-incorporating meta-predictors like MetaLR and MetaSVM from `PP3`/`BP4` computational evidence calibration to prevent double-counting population frequency (Bergquist et al. 2025; Figure 7-1(b)).

### Unsupervised Spectral Ensembling: Eigen

Supervised meta-predictors inherit any selection biases or circularity present in their clinical training databases. Eigen (Ionita-Laza et al. 2016) broke that dependence by introducing an unsupervised spectral meta-predictor trained with zero disease or benign labels. Eigen models a variant's vector of conservation and functional scores as a two-component latent mixture (functional versus non-functional) whose component scores are conditionally independent given true functional status. Under that factor structure, cross-block covariances between independent annotation categories reflect each annotation's accuracy directly. Computing the leading eigenvector of the block-covariance matrix recovers optimal unsupervised feature weights directly from unlabeled genomic data. Using this spectral procedure, Eigen generated precomputed scores across 76.7 million coding and 419,000 non-coding variants (Ionita-Laza et al. 2016). Because Eigen never sees ClinVar, HGMD, or UniProt labels during training, it eliminates supervised label leakage while outperforming CADD v1.0 and GWAVA across ClinVar coding variants (`AUROC = 0.910` in Ioannidis et al. 2016), GWAS fine-mapping loci, and eQTL benchmarks. Eigen thus previewed the label-free philosophy that later powered unsupervised deep evolutionary models such as EVE and ESM1b.

---

## REVEL: Rare Missense Variant Ensembling

### Rare-Variant Training Design and Random Forest Architecture

In clinical exome diagnostics, common polymorphisms (`MAF > 1%`) are removed automatically during initial frequency filtering. The genuinely hard classification problem is distinguishing pathogenic missense mutations from rare neutral missense polymorphisms (`MAF < 1%`) that share low allele counts. Rare Exome Variant Ensemble Learner (REVEL; Ioannidis et al. 2016) was engineered expressly for that rare missense regime. REVEL restricts scope strictly to missense substitutions and excludes population allele frequency from its feature matrix so scores remain orthogonal to gnomAD filtering (Figure 7-1(b)). Its training set paired 6,182 HGMD v2015.2 disease-associated missense mutations (added after August 2012 to prevent overlap with constituent tools' training sets) against 123,706 rare neutral exome sequencing variants with allele frequencies between `0.1%` and `1%` drawn from ESP, ARIC, and 1000 Genomes. ClinVar was held completely out as an independent evaluation cohort (Test Set 2). REVEL integrates 18 individual scores generated by 13 complementary tools: MutPred, FATHMM v2.3, VEST 3.0, PolyPhen-2, SIFT, PROVEAN, MutationAssessor, MutationTaster, LRT, GERP++, SiPhy, phyloP, and phastCons. To combine those 18 correlated scores nonlinearly without overfitting, REVEL trains a random forest of 1,000 binary classification trees, each grown on a bootstrap sample of variants using a random subset of input scores at every split; the final REVEL score (`0` to `1`) is the proportion of the 1,000 trees voting pathogenic. Trace how a single decision tree makes brittle threshold flips compared with a 1,000-tree random forest in the interactive tree explorer below.

<iframe src="../assets/interactive/ch07-revel-tree.html" title="Interactive single decision tree versus 1,000-tree random forest explorer" loading="lazy" style="display:block;width:100%;height:624px;margin:1.5em 0 1em;border:0">

![Interactive binary decision tree contrasting brittle single-tree splits on VEST 3.0, PolyPhen-2, and phyloP against a smoothed 1,000-tree random forest](../assets/interactive/ch07-revel-tree.png)

</iframe>

Compare toggling `VEST 3.0` across `0.69` versus `0.71` or inspecting *SCN1A* `p.Met145Thr` (`PolyPhen-2 = 0.702`, `phyloP100way = 9.12`): one individual tree can misclassify a gray-zone score with a binary `0/1` flip, while averaging 1,000 bootstrap trees yields a smooth, variance-reduced ensemble score.

<iframe src="../assets/animations/random-forest-vote.html" title="How the trees of a random forest reach one score" loading="lazy" style="display:block;width:100%;height:583px;margin:1.5em 0 1em;border:0">

![How the trees of a random forest reach one score](../assets/animations/random-forest-vote.png)

</iframe>

**Animation: Vote stabilization across a simulated 500-tree random forest drawn over 13 predictor columns.** Each tree resamples variants and features, so individual trees disagree on a new variant while the aggregate vote fraction converges smoothly; the published REVEL model grows 1,000 trees over 18 scores from those 13 tools (Ioannidis et al. 2016).

### Scope, Operating Points, and Clinical Role of REVEL

On independent rare missense variants in ClinVar Test Set 2, REVEL achieved an overall AUROC of `0.957` (and `0.908` across all HGMD Test Set 1 variants), outperforming every individual constituent tool and earlier ensemble (`p < 10⁻¹²`; Ioannidis et al. 2016). Published operating points illustrate the sensitivity–specificity trade-off across its continuous `0–1` score. At a threshold of `0.50`, REVEL achieves `75.4%` sensitivity and `89.1%` specificity. Raising the threshold to `0.75` lowers sensitivity to `52.1%` while raising specificity to `96.7%`. On Dr. Sarah An's *SCN1A* `p.Met145Thr` variant (`chr2:166,056,450 A>G`), REVEL assigns a score of `0.956`. That score places the variant well inside the ClinGen `PP3_Strong` pathogenic evidence band (`≥ 0.932`; [Pejaver et al. 2022, American Journal of Human Genetics](https://doi.org/10.1016/j.ajhg.2022.10.013)) and resolves the ambiguity left by PolyPhen-2 (`0.702`). REVEL's specialization also defines its strict boundaries: it scores only rare coding missense variants and cannot be applied to nonsense or frameshift truncations, small indels, or non-coding variants. Splice-region substitutions require dedicated splicing models such as SpliceAI (Chapter 10), while non-coding regulatory variants require sequence-to-function deep models such as DeepSEA, BPNet, Enformer, Borzoi, and AlphaGenome (Chapters 8–10).

---

## Method Comparison, Circularity Pitfalls, and MAVE Benchmarks

Comparing traditional ensemble architectures side by side clarifies how variant scope, training labels, and feature sources determine published performance (Figure 7-1), while exposing why global clinical benchmarks can mislead (Figure 7-2(a)). On the independent rare-missense ClinVar Test Set 2 benchmark of Ioannidis et al. (2016)—where ClinVar variants were excluded from REVEL's HGMD training set—ranking order ran REVEL (`0.957`) > MetaSVM (`0.933`) > MetaLR (`0.917`) > Eigen (`0.910`) > CADD v1.3 (`0.902`) > DANN (`0.833`). Subsequent updates to CADD v1.7 (incorporating ESM-1v and RegSeq) raised its genome-wide ClinVar AUROC to `0.982` (Schubach et al. 2024). High headline AUROCs above `0.93–0.98` on global ClinVar benchmarks nevertheless create a dangerous illusion of solved variant prediction because of Type 1 and Type 2 circularity (Grimm et al. 2015). Type 1 circularity occurs when identical variants (or closely correlated database entries) appear in both training data—directly or inside a constituent tool—and test evaluation. Type 2 circularity occurs when nearly all labeled variants inside a given protein share the same clinical label, allowing a model to score high simply by memorizing gene-level pathogenicity priors while failing to distinguish causal from benign substitutions within the same protein (Grimm et al. 2015). Quantifying this distortion across 197,904 ClinVar missense variants revealed that a completely variant-blind gene-identity null model—assigning every substitution in a gene the same score based purely on gene identity—reaches a global AUROC of `0.921`, leaving only `+0.036` to `+0.044` of real headroom on pooled ClinVar benchmarks ([Harrizi et al. 2026, bioRxiv](https://doi.org/10.64898/2026.08.21.746180); Figure 7-2(a)). When predictors are evaluated within each gene—matching the actual clinical task of interpreting a VUS in a known disease gene—predictor rankings reverse, with AlphaMissense moving from third place globally to first place within genes and matching rankings measured across 47 human deep mutational scanning (DMS) assays ([Harrizi et al. 2026, bioRxiv](https://doi.org/10.64898/2026.08.21.746180)). Multiplexed assays of variant effect (MAVEs) and DMS benchmarks such as ProteinGym (>250 experimental assays spanning >2.7 million variants; Notin et al. 2023) therefore supply an essential circularity-free testbed. Across 12 clinical genes, MAVEs (>10 million variants assayed to date) have already enabled reclassification of 55% (937 of 1,711) of variants of uncertain significance (McEwen et al. 2025). Yet MAVE–predictor comparisons also reveal systematic biological blind spots: variant effect predictors correlate tightly with one another (mean Spearman `ρ = 0.84`) while correlating much more modestly with experimental MAVE measurements (mean `ρ = 0.43`), because computational models disproportionately capture buried, conserved core stability effects whereas experimental assays capture surface protein-protein interactions, intrinsically disordered domains, and splicing perturbations (Livesey & Marsh 2026).

| Method | Model family | Training labels | Input features | Variant scope | Published ClinVar AUROC |
|---|---|---|---|---|---|
| CADD v1.0 / v1.7 | Linear SVM (v1.0) → L2 logistic regression (v1.1–v1.7) | ~15M fixed human-derived (DAF ≥95%) vs simulated *de novo* | 63 annotations → 949 features (v1.0); >100 incl. ESM-1v, RegSeq, Zoonomia (v1.7); no AF | All SNVs & indels | `0.902` (v1.3, Ioannidis 2016); `0.982` (v1.7, Schubach 2024) |
| DANN | 3×1,000 `tanh` MLP | Same evolutionary proxy sets as CADD v1.0 | 949 expanded CADD v1.0 features | All SNVs | `0.833` (Ioannidis 2016) |
| MetaLR / MetaSVM | Logistic regression / RBF SVM | UniProt (14,191 disease vs 22,001 neutral) | 9 dbNSFP scores + 1000G MMAF (no CADD, PROVEAN, VEST) | Missense nsSNVs only | `0.917` (MetaLR) / `0.933` (MetaSVM; Ioannidis 2016) |
| Eigen | Unsupervised spectral factor model | None (unsupervised) | Coding & non-coding conservation and functional tracks | Coding & non-coding SNVs | `0.910` (Ioannidis 2016) |
| REVEL | Random forest (1,000 trees) | 6,182 HGMD disease vs 123,706 rare neutral (AF 0.1–1%) | 18 scores from 13 tools; no AF | Rare missense only | `0.957` (Ioannidis 2016) |

![Three architectural paradigms for computational variant effect prediction across proxy-neutral, meta-predictor, and deep self-supervised models](../assets/figures/chapter7_figure1_vep_three_paradigms.png)

**Figure 7-1. Three architectural paradigms for computational variant effect prediction.** (a) Proxy-neutral genome-wide feature integration (CADD v1.7) contrasting fixed human-derived alleles against simulated *de novo* mutations without clinical labels. (b) Supervised meta-predictors split by circularity risk: MetaSVM and MetaLR embed population allele frequency (creating double-counting that excludes them from ClinGen `PP3`/`BP4`), whereas REVEL excludes allele frequency and trains on rare missense variants. (c) Self- and weakly supervised deep models (detailed in the final section of this chapter) separated by input modality—deep MSAs (EVE), MSA-free protein language models (ESM1b), 3D structures with primate benign alleles (PrimateAI-3D, raising NDD *de novo* enrichment from `1.36×` to `2.0×`) or weak population tuning (AlphaMissense, covering 71M missense variants and reaching ClinGen `PP3_Strong`), and cross-gene population calibration (popEVE).

---

## Clinical Score Selection and ACMG/AMP Calibration

### Variant-Class Routing and ClinGen PP3/BP4 Local Likelihood Calibration

Translating continuous computational scores into clinical diagnoses requires matching both the biological variant class and formal ACMG/AMP evidence weights. Routing starts by variant consequence: rare missense substitutions use a single calibrated missense predictor (such as REVEL, AlphaMissense, or ESM1b); protein-truncating nonsense and frameshift variants are evaluated primarily through gene constraint (`LOEUF`, `s_het`), transcript expression, and nonsense-mediated decay rules (`PVS1`); splice-region and deep-intronic candidates require dedicated splicing models such as SpliceAI or AbSplice (Chapter 10); and distal non-coding regulatory candidates require sequence-to-function deep-learning models such as DeepSEA, BPNet, Enformer, Borzoi, or AlphaGenome (Chapters 8–10). Select each variant consequence class in the interactive clinical router below to trace its recommended predictor stack, ACMG/AMP evidence rubric, and common misuse pitfalls.

<iframe src="../assets/interactive/ch07-variant-routing.html" title="Interactive clinical variant consequence routing guide" loading="lazy" style="display:block;width:100%;height:601px;margin:1.5em 0 1em;border:0">

![Interactive variant consequence routing diagram matching five variant classes to recommended predictors and ACMG/AMP rules](../assets/interactive/ch07-variant-routing.png)

</iframe>

Clicking across rare missense, truncating LoF, splice/intronic, non-coding regulatory, and structural/repeat classes highlights why no single predictor applies genome-wide and why allele-frequency-embedding meta-predictors are excluded from ClinGen `PP3`/`BP4`.

Historically, laboratories applied rigid binary cutoffs (`REVEL > 0.5`, `CADD > 20`) or counted how many predictors agreed by majority vote, awarding at most Supporting ACMG/AMP evidence (`PP3` or `BP4`). The ClinGen Sequence Variant Interpretation Working Group replaced arbitrary cutoffs with a quantitative local positive likelihood ratio (`lr+`) calibration framework assuming a prior pathogenicity probability of `4.41%` ([Pejaver et al. 2022, American Journal of Human Genetics](https://doi.org/10.1016/j.ajhg.2022.10.013); Bergquist et al. 2025; Figure 7-2(b)). Under this probabilistic calibration, continuous score intervals map directly to Supporting (`lr+ ≥ 2.41`), Moderate (`lr+ ≥ 5.79`), or Strong (`lr+ ≥ 33.53`) pathogenic (`PP3`) or benign (`BP4`, `lr+ ≤ 0.416`, `≤ 0.173`, `≤ 0.030`) evidence strengths. REVEL, MutPred2, BayesDel, VEST4, AlphaMissense, ESM1b, and VARITY_R all reach `PP3_Strong` at their highest calibrated intervals (for example, `REVEL ≥ 0.932` reaches `PP3_Strong`, `0.773–0.931` reaches `PP3_Moderate`, `0.644–0.772` reaches `PP3_Supporting`, and `≤ 0.290` supports `BP4`). Formal calibration also demonstrated that legacy developer cutoffs fail to meet even Supporting pathogenicity evidence—including `SIFT ≤ 0.050` (`lr+ = 0.048`, 95% bounds `0.025–0.075`), `CADD ≥ 20.0` (`lr+ = 0.157`, `0.107–0.215`, falling inside `BP4_Moderate`), and `PolyPhen-2 ≥ 0.902` (`lr+ = 1.993`, `1.560–2.492`; [Pejaver et al. 2022, American Journal of Human Genetics](https://doi.org/10.1016/j.ajhg.2022.10.013)), as well as newer defaults such as `AlphaMissense ≥ 0.564` and `ESM1b ≤ −7.5` (Bergquist et al. 2025; Figure 7-2(b)). ClinGen therefore recommends selecting one pre-specified, calibrated predictor genome-wide and avoiding ad hoc consensus voting across correlated tools, while excluding allele-frequency-embedding meta-predictors (MetaLR, MetaSVM) from `PP3`/`BP4` scoring.

<iframe src="../assets/interactive/ch07-vep-calibration.html" title="Interactive ClinVar ROC circularity and ClinGen score calibration lab" loading="lazy" style="display:block;width:100%;height:651px;margin:1.5em 0 1em;border:0">

![Interactive ClinGen REVEL and CADD calibration strip paired with ClinVar ROC curves and the variant-blind gene-identity null](../assets/interactive/ch07-vep-calibration.png)

</iframe>

Slide the score marker along REVEL (`0–1`, pre-set to *SCN1A* `p.Met145Thr = 0.956`) or CADD Phred (`0–40`, showing exact top-percentile rank `10` raised to `−CADD/10`), then switch to the `ClinVar ROC & Circularity` tab to compare ensemble curves directly against the `0.921` variant-blind gene-identity null.

![Circularity-controlled ClinVar AUROC benchmarks and ClinGen local likelihood ratio calibration](../assets/figures/chapter7_figure2_circularity_calibration.png)

**Figure 7-2. Benchmark circularity and ClinGen ACMG/AMP local likelihood calibration.** (a) Vertical ClinVar AUROC benchmark separating Ioannidis et al. (2016) rare-missense Test Set 2 (`DANN 0.833` to `REVEL 0.957`) from the Harrizi et al. (2026) pooled ClinVar gene-identity null (`0.921`, `n = 197,904`), where top predictors add only `+0.036` to `+0.044` headroom above gene identity alone. (b) Top: continuous ClinGen REVEL `[0–1]` calibration strip (`≤ 0.290` BP4, `0.291–0.643` Indeterminate containing legacy cutoff `0.50`, `0.644–0.772` `PP3_Supp`, `0.773–0.931` `PP3_Mod`, and `≥ 0.932` `PP3_Strong` containing *SCN1A* `p.Met145Thr = 0.956`). Bottom: Pejaver et al. (2022) empirical local `lr+` values and 95% bounds for legacy developer defaults (`SIFT ≤ 0.05`: `0.048 [0.025–0.075]`; `CADD ≥ 20.0`: `0.157 [0.107–0.215]`; `PolyPhen-2 ≥ 0.902`: `1.993 [1.560–2.492]`) against ClinGen thresholds (`BP4_Mod 0.173`, `BP4_Supp 0.416`, `PP3_Supp 2.41`, `PP3_Mod 5.79`, `PP3_Strong 33.53`). Because ClinGen requires the conservative lower 95% bound to clear `2.41`, all three legacy defaults fail pathogenic support (and Bergquist et al. 2025 showed similar indeterminacy for default `AlphaMissense ≥ 0.564` and `ESM1b ≤ −7.5` thresholds).

### Resolution of Conflicting Computational Evidence

When clinical curators inspect raw features behind a borderline or unexpected score—for instance, high `CADD = 32` paired with low `REVEL = 0.22`—systematic diagnosis resolves most conflicts. First, check variant consequence and splicing proximity. A missense substitution near an exon boundary can disrupt a splice donor or exonic splicing enhancer (`CADD` and `SpliceAI` high) while changing a poorly conserved amino acid (`REVEL` low). Second, inspect population allele counts in gnomAD v4.1 across all genetic ancestries, because allele presence incompatible with Mendelian prevalence overrides any computational score regardless of magnitude. Third, verify domain-level regional missense constraint (`MCR`/`MPC`) and structural disorder. Three-dimensional structure-driven predictors lose sensitivity inside disordered tails, whereas MSA-driven models lose sensitivity in young or primate-specific proteins. Fourth, prioritize primary functional evidence—published electrophysiology, enzyme kinetics, MAVE functional scores, or family co-segregation—above all *in silico* predictions. Treating computational scores strictly as one calibrated pillar inside the full ACMG/AMP framework prevents over-reliance on any single algorithm.

---

## Beyond Traditional Ensembles: Self-Supervised and Weakly Supervised Models (2021–2026)

Between 2021 and 2026, missense variant prediction underwent a decisive architectural shift away from supervised meta-predictors trained on curated clinical databases toward self-supervised evolutionary models, protein language models, and weakly supervised structural networks that never train on ClinVar or HGMD (Figure 7-1(c)). EVE (Evolutionary model of Variant Effect; Frazer et al. 2021) trained a Bayesian variational autoencoder directly on deep MSAs across more than 140,000 organisms with zero clinical labels, scoring 36 million variants across 3,219 disease genes (average ClinVar AUROC `0.91`, reaching ~90% accuracy when excluding the 25% most uncertain predictions) and matching or surpassing high-throughput DMS assays on *BRCA1*, *TP53*, *PTEN*, *MSH2*, and *SCN5A*. ESM1b (Brandes et al. 2023) removed even the MSA bottleneck by computing zero-shot log-likelihood ratios from a 650-million-parameter protein language model across all ~450 million human missense variants spanning 42,336 protein isoforms; it reached global ClinVar AUROC `0.905` (versus `0.885` for EVE), outperformed 45 predictors including REVEL (`0.419`) on DMS benchmarks (Spearman `0.426`), and flagged ~1.8 million isoform-sensitive variants whose predicted effect changes across alternative transcripts. PrimateAI-3D (Gao et al. 2023) combined voxelized 3D protein structures and MSAs in a semisupervised 3D convolutional network trained solely on 4.5 million common primate benign variants, ranking first across six clinical benchmarks and raising neurodevelopmental *de novo* enrichment from `1.36×` to `2.0×` across 290 intellectual disability genes. AlphaMissense ([Cheng et al. 2023, Science](https://doi.org/10.1126/science.adg7492)) adapted the AlphaFold structural trunk with MSA masked language modeling and weak fine-tuning on human and primate allele-frequency labels (again with zero ClinVar supervision) to score all 71 million human missense variants (216 million substitutions), reaching ClinVar AUROC `0.940` (versus `0.911` for EVE), resolving `92.9%` of ClinVar test variants at 90% precision (versus `67.1%` for EVE), and attaining ProteinGym Spearman `0.514` across 72 proteins. CPT-1 (Jagota et al. 2023) demonstrated that cross-protein transfer learning from DMS assays of just five human proteins (integrating EVE, ESM-1v, MSAs, and AlphaFold 2) lifts unseen-gene ClinVar specificity at 95% sensitivity to `68%` (compared with `55%` for EVE and `27%` for ESM-1v). Finally, popEVE (Orenbuch et al. 2025) addressed a subtle limitation shared by single-protein models: raw evolutionary scores are not comparable *across* genes because genes differ in baseline haploinsufficiency and dosage sensitivity. By coupling EVE and ESM-1v with UK Biobank and gnomAD population variation inside a latent Gaussian process, popEVE calibrates missense severity proteome-wide—discovering 123 novel neurodevelopmental disorder genes across 31,058 trios (>15× *de novo* enrichment), distinguishing childhood from adult mortality (*p* < 0.001), ranking the causal *de novo* variant first in `98%` of proband-only exomes, and eliminating the European ancestry bias present in AlphaMissense and REVEL (Orenbuch et al. 2025).

| Modern model (2021–2026) | Core architecture & supervision | Clinical labels in training? | Signature advance & verified performance |
|---|---|---|---|
| EVE (Frazer et al. 2021) | Bayesian VAE on deep MSAs (>140k organisms) | None | 36M variants across 3,219 genes; ClinVar AUROC `0.91`; matches DMS on *BRCA1*/*TP53*/*PTEN* |
| ESM1b (Brandes et al. 2023) | 650M-parameter protein language model (zero-shot LLR) | None | MSA-free, isoform-aware across 42,336 isoforms (~1.8M isoform-sensitive); ClinVar `0.905`, DMS `ρ = 0.426` |
| PrimateAI-3D (Gao et al. 2023) | Semisupervised 3D-CNN on structures + 4.5M primate benign variants | None | Raises NDD *de novo* enrichment `1.36× → 2.0×` across 290 intellectual disability genes |
| AlphaMissense (Cheng et al. 2023) | AlphaFold-derived trunk + MSA MLM + weak AF fine-tuning | None | All 71M human missense variants; ClinVar `0.940` (`92.9%` at 90% precision); ProteinGym `ρ = 0.514` |
| CPT-1 (Jagota et al. 2023) | Cross-protein transfer from 5 human DMS assays | None (DMS only) | `68%` specificity at `95%` sensitivity across 24,155 unseen-gene ClinVar variants |
| popEVE (Orenbuch et al. 2025) | EVE + ESM-1v + UKB/gnomAD latent Gaussian process | None | Proteome-wide cross-gene calibration; 123 novel NDD genes; ranks causal DNV #1 in `98%` of exomes; ancestry-unbiased |

---

## Key Takeaways

- CADD established genome-wide feature integration without clinical labels by contrasting ~14.7–15 million fixed or nearly fixed human-derived alleles (DAF ≥95%) against context-matched simulated *de novo* mutations while excluding variant allele frequency; CADD v1.7 uses L2 logistic regression over >100 annotations including ESM-1v, RegSeq, Zoonomia, and APARENT2 (ClinVar AUROC `0.982`; Figure 7-1(a)).
- Meta-predictors diverge sharply by supervision and allele-frequency handling: MetaLR and MetaSVM embed 1000 Genomes MMAF (excluding them from ClinGen `PP3`/`BP4`), Eigen demonstrates label-free spectral ensembling (`0.910`), and REVEL averages 1,000 random-forest trees over 18 scores from 13 tools without allele frequency (`0.957` on rare missense variants; Figure 7-1(b)).
- Pooled ClinVar AUROCs suffer severely from Type 1 and Type 2 circularity—a variant-blind gene-identity null alone reaches `0.921`—making within-gene evaluation and circularity-free MAVE/DMS benchmarks (ProteinGym) indispensable (Figure 7-2(a)).
- ClinGen local positive likelihood ratio calibration (`4.41%` prior) replaces legacy cutoffs (`SIFT ≤ 0.05`, `CADD ≥ 20`, `REVEL > 0.50`, `AlphaMissense ≥ 0.564`) and ad hoc consensus voting with a single pre-selected calibrated predictor capable of reaching `PP3_Strong` (Figure 7-2(b)).
- Self-supervised and weakly supervised deep models (EVE, ESM1b, PrimateAI-3D, AlphaMissense, CPT-1, popEVE) bypass clinical label circularity for coding proteins (Figure 7-1(c)), motivating direct sequence-to-function deep learning for non-coding chromatin, splicing, and expression in Part 3.

---

## Key Terms

| Term | Definition |
|---|---|
| CADD (Combined Annotation Dependent Depletion) | Genome-wide deleteriousness predictor contrasting fixed/nearly fixed human-derived alleles (DAF ≥95%) against simulated *de novo* mutations via L2 logistic regression (v1.1–v1.7) |
| ClinGen PP3/BP4 Calibration | Probabilistic mapping of continuous computational predictor scores to ACMG/AMP Supporting, Moderate, or Strong pathogenic/benign evidence using local positive likelihood ratios |
| Deep Mutational Scanning (DMS) / MAVE | High-throughput experimental assay measuring functional consequences of thousands to millions of variants directly in cells, providing circularity-free benchmarks |
| Eigen | Unsupervised spectral meta-predictor that learns annotation weights from unlabeled covariance structure without clinical training labels |
| Ensemble Learning | Machine-learning approach combining multiple features or constituent models to reduce variance and systematic single-tool bias |
| Gene-Identity Confounding (Type 2 Circularity) | Benchmark artifact in which predictors achieve high global AUROC by memorizing gene-level pathogenic/benign label ratios while failing to separate variants within a gene |
| Meta-Predictor | Second-layer model (such as MetaLR, MetaSVM, or REVEL) combining scores output by existing individual variant predictors |
| Phred-Scaled C-Score | Logarithmic rank rescaling (`−10 log₁₀(rank / N)`) where `10` = top 10%, `20` = top 1%, and `30` = top 0.1% genome-wide |
| Random Forest | Ensemble of bootstrap-sampled decision trees grown over random feature subsets whose averaged vote reduces overfitting (1,000 trees in REVEL) |
| Type 1 Circularity | Benchmark leakage in which identical variants appear in both training data (directly or via constituent tools) and test evaluation |

---

## Discussion Questions

1. Explain why combining multiple complementary predictors reduces variance and systematic bias compared with choosing a single conservation or structural tool, and contrast that statistical benefit with ClinGen's clinical recommendation to apply one pre-selected calibrated predictor for `PP3`/`BP4`.

2. CADD trains on ~14.7–15 million fixed or nearly fixed human-lineage-derived alleles (DAF ≥95%) contrasted against context-matched simulated *de novo* mutations, while omitting variant allele frequency from its feature matrix. Why does this proxy design avoid clinical label bias and enable non-coding scoring, and under what biological conditions (such as recessive or late-onset alleles) can selection proxies fail?

3. DANN lifted accuracy on CADD's held-out evolutionary test set from `58.2%` (SVM) to `66.1%`, yet achieved lower AUROC (`0.833`) than CADD (`0.902`) on independent ClinVar missense variants. Explain why improved performance on a proxy training objective does not automatically translate to clinical pathogenicity ranking.

4. Contrast MetaSVM (Dong et al. 2015), Eigen (Ionita-Laza et al. 2016), and REVEL (Ioannidis et al. 2016) across training data, allele-frequency usage, model family, and ClinGen `PP3`/`BP4` eligibility.

5. A coding missense variant near an exon-intron boundary receives `CADD v1.7 = 32`, `SpliceAI = 0.88`, and `REVEL = 0.22`. What biological mechanism best explains those conflicting scores, and which tool governs clinical interpretation here?

6. Why can a variant-blind gene-identity null model achieve AUROC `0.921` across global ClinVar missense variants (Harrizi et al. 2026), and how do within-gene evaluation and ProteinGym MAVE/DMS assays eliminate Type 1 and Type 2 circularity?

7. Explain why raw developer cutoffs (`AlphaMissense ≥ 0.564`, `ESM1b ≤ −7.5`) fail to qualify even as Supporting ACMG/AMP evidence under ClinGen calibration (Bergquist et al. 2025), and describe how local positive likelihood ratios convert continuous scores into graded clinical evidence.

8. Compare how EVE, ESM1b, AlphaMissense, and popEVE solve different bottlenecks left by traditional ensembles—including MSA dependence, isoform specificity, structural context, and cross-gene severity calibration.

---

## Further Reading

### Feature-Integration Ensembles and Meta-Predictors

- Kircher, M. et al. (2014). A general framework for estimating the relative pathogenicity of human genetic variants. *Nature Genetics*, 46, 310–315.
- Quang, D., Chen, Y. & Xie, X. (2015). DANN: A deep learning approach for annotating the pathogenicity of genetic variants. *Bioinformatics*, 31, 761–763.
- Dong, C. et al. (2015). Comparison and integration of deleteriousness prediction methods for nonsynonymous SNVs in whole exome sequencing studies. *Human Molecular Genetics*, 24, 2125–2137.
- Ionita-Laza, I., McCallum, K., Xu, B. & Buxbaum, J. D. (2016). A spectral approach integrating functional genomic annotations for coding and noncoding variants. *Nature Genetics*, 48, 214–220.
- Ioannidis, N. M. et al. (2016). REVEL: An ensemble method for predicting the pathogenicity of rare missense variants. *American Journal of Human Genetics*, 99, 877–885.
- Rentzsch, P., Witten, D., Cooper, G. M., Shendure, J. & Kircher, M. (2019). CADD: Predicting the deleteriousness of variants throughout the human genome. *Nucleic Acids Research*, 47, D886–D894.
- Schubach, M., Maass, T., Nazaretyan, L., Röner, S. & Kircher, M. (2024). CADD v1.7: Using protein language models, regulatory CNNs and other nucleotide-level scores to improve genome-wide variant predictions. *Nucleic Acids Research*, 52, D1143–D1154.

### Circularity, Benchmarking, MAVEs, and Clinical Calibration

- Grimm, D. G. et al. (2015). The evaluation of tools used to predict the impact of missense variants is hindered by two types of circularity. *Human Mutation*, 36, 513–523.
- Pejaver, V. et al. (2022). Calibration of computational tools for missense variant pathogenicity classification and ClinGen recommendations for PP3/BP4 criteria. *American Journal of Human Genetics*, 109, 2163–2177. [DOI: 10.1016/j.ajhg.2022.10.013](https://doi.org/10.1016/j.ajhg.2022.10.013)
- Notin, P. et al. (2023). ProteinGym: Large-scale benchmarks for protein fitness prediction and design. *Advances in Neural Information Processing Systems (NeurIPS)*, 36.
- Bergquist, T. et al. (2025). Calibration of additional computational tools expands ClinGen recommendation options for variant classification with PP3/BP4 criteria. *Genetics in Medicine*, 27, 101402.
- McEwen, A. E. et al. (2025). Multiplexed assays of variant effect for clinical variant interpretation. *Nature Reviews Genetics*, 26, 709–726.
- Livesey, B. J. & Marsh, J. A. (2026). Why variant effect predictors and multiplexed assays of variant effect disagree. *Nature Communications*, 17.
- Harrizi, I. et al. (2026). Gene identity, not variant effect, drives global ClinVar variant-effect predictor benchmarks. *bioRxiv* (preprint). [DOI: 10.64898/2026.08.21.746180](https://doi.org/10.64898/2026.08.21.746180)

### Self-Supervised and Weakly Supervised Variant Effect Models

- Frazer, J. et al. (2021). Disease variant prediction with deep generative models of evolutionary data. *Nature*, 599, 91–95.
- Brandes, N., Goldman, G., Wang, C. H., Ye, C. J. & Ntranos, V. (2023). Genome-wide prediction of disease variant effects with a deep protein language model. *Nature Genetics*, 55, 1512–1522.
- Cheng, J. et al. (2023). Accurate proteome-wide missense variant effect prediction with AlphaMissense. *Science*, 381, eadg7492. [DOI: 10.1126/science.adg7492](https://doi.org/10.1126/science.adg7492)
- Gao, H. et al. (2023). The landscape of tolerated genetic variation in humans and primates. *Science*, 380, eabn8197.
- Jagota, M. et al. (2023). Cross-protein transfer learning substantially improves disease variant prediction. *Genome Biology*, 24, 182.
- Orenbuch, R. et al. (2025). Proteome-wide model for human disease genetics using dual resolution. *Nature Genetics*, 57, 2909–2919.
