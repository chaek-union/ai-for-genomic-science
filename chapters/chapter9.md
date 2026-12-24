# Chapter 9: CNN-Based Regulatory Sequence Analysis

**[Interactive: Chapter 9](https://chaek-union.github.io/ai-for-genomic-science/interactive/chapter9.html)**

Imagine unrolling a 1,000-nucleotide DNA segment across a desk and sliding an 8-nucleotide magnifying glass along it from left to right. At position 14, the lens frames a GATA binding motif flanked by an A-rich stretch. At position 83, a GC-rich cluster with regular spacing comes into view. Recording the match strength at every position along the strand builds a spatial profile called a feature map. That sliding fixed-width dot product is a one-dimensional convolution. A convolutional neural network (CNN) applies hundreds of learnable filters simultaneously across an encoded DNA sequence, producing parallel feature maps that summarize every local sequence pattern present along the locus. Through gradient-based training on millions of experimentally profiled genomic windows, the filters tune themselves automatically to sequence features that predict chromatin accessibility, transcription factor occupancy, histone modifications, or transcription initiation. Stacking convolutional layers turns local nucleotide matches into higher-order motif combinations and cell-type-specific cis-regulatory logic. Across the decade following 2015, CNNs evolved from short-window binary classifiers such as DeepSEA and Basset into long-range quantitative track predictors (Basenji and Basenji2), base-pair-resolution syntax models (BPNet, ChromBPNet, and ProCapNet), and three-dimensional genome-folding predictors (Akita, Orca, and C.Origami).

## Biological challenge of the noncoding regulatory code

Roughly 98% of the human genome lies outside protein-coding exons and houses the regulatory architecture controlling transcription across tissues and developmental states. This noncoding regulatory system includes approximately 20,000–30,000 gene promoters, 400,000–1,000,000 or more candidate enhancers (with ENCODE Phase 3 cataloging 926,535 human cCREs and Phase 4 surpassing 2.37 million), 50,000–100,000 silencers, and 10,000–50,000 insulators. Identical regulatory DNA can drive high transcription in one lineage while remaining silent in another depending on cell type (such as neurons, hepatocytes, or cardiomyocytes), developmental stage, extracellular signaling, and chromatin context. Experimental assays probe distinct pieces of this regulatory code: massively parallel reporter assays (MPRAs) test thousands of cloned constructs in parallel, ChIP-seq maps protein occupancy using factor-specific antibodies, ATAC-seq and DNase-seq mark open chromatin, and Hi-C captures three-dimensional chromatin contacts. Even with high-throughput protocols, direct experimental exhaustion of variant effects remains unattainable. Testing all three alternative single-nucleotide alleles at every position across 1 million 400-bp candidate elements in 1,000 cell types requires 1.2 trillion variant-by-cell-type experiments (400 billion position-by-cell-type tests before accounting for all three alternate nucleotides). Individual human genomes carry 4–5 million variants relative to the reference assembly, and profiling new cell types or patient cohorts costs millions of dollars and months to years of bench work. Predictive CNNs compress existing epigenomic compendia into sequence models that score candidate variants in seconds, nominating the specific binding sites and regulatory mechanisms most deserving of targeted experimental validation.

## Learning objectives

After completing this chapter, you will be able to:

- Explain how one-dimensional convolutional filters learn transcription factor motifs, motif pairs, and cell-type-specific cis-regulatory logic from one-hot encoded DNA.
- Describe the training targets, exact architectures, AUROC/AUPRC evaluation, and variant scoring methods of DeepSEA and Basset.
- Distinguish the architectures, track types (CAGE versus RNA-seq), genomic windows, and single- versus cross-species training of Basenji (2018) and Basenji2 (2020).
- Calculate and interpret allele-specific variant effect scores using both absolute probability changes and relative log-odds shifts.
- Explain how dilated convolutions, residual blocks, and bias-factorized base-resolution architectures (BPNet, ChromBPNet, ProCapNet) resolve nucleotide-level cis-regulatory syntax.
- Describe how sequence-to-3D CNNs (Akita, Orca, and C.Origami) predict chromatin folding and structural-variant rewiring directly from DNA sequence.
- Assess the remaining biological and statistical boundaries of sequence-only CNNs when prioritizing clinical or GWAS noncoding variants.

## 9.1 Suitability of CNNs for DNA sequences

### 9.1.1 Transcription factor motif recognition and hierarchical filtering

Gene regulation begins with sequence-specific recognition of DNA by transcription factors, proteins that bind degenerate 6–20 bp motifs with position-specific nucleotide preferences. For instance, the architectural insulator protein CTCF recognizes a 14-bp core consensus approximately matching `CCGCGNGGNGGCAG`, where `N` tolerates multiple nucleotides and flanking positions fine-tune binding affinity. A first-layer CNN filter mirrors transcription factor motif recognition directly: as a weight matrix of width 8–20 bp slides across a 4 × L one-hot encoded DNA sequence, positions matching high-weight nucleotides produce strong positive activations while mismatches suppress output, capturing binding-site degeneracy continuously across every position on the strand. Because transcription factor binding depends on both motif identity and local cis-regulatory grammar, regulatory output reflects which activating or repressing motifs occur in the window, whether cooperative partners sit within productive spacing limits, and whether flanking bases promote accessible chromatin. Pooling layers—typically max pooling across small 2–4 bp windows—summarize local activations so downstream layers tolerate minor positional jitter in motif placement while lowering sequence length and parameter count. Second-layer filters scan the pooled first-layer feature maps and learn combinatorial rules including cooperative transcription factor pairs, productive inter-motif spacing, and activating versus repressive combinations. Deeper layers integrate patterns across broader stretches of sequence to distinguish enhancers active in distinct cell lineages, using thousands of shared filter parameters where k-mer support vector machines require millions of explicit substring features. Unlike position weight matrix scanners such as FIMO, which evaluate motifs independently against static databases like JASPAR, multi-layer CNNs integrate weak binding sites, variable spacing (such as two motifs separated by 50–200 bp), and combinatorial interactions in one unified forward pass. Visualizing learned convolutional filters confirms this biological hierarchy directly: first-layer weights closely resemble position weight matrices derived from ChIP-seq experiments, while deeper activations respond selectively to multi-factor cis-regulatory modules.

<iframe src="../assets/animations/motif-pairs.html" title="Animation of a second convolutional layer recognizing a pair of motifs" loading="lazy" style="display:block;width:100%;height:573px;margin:1.5em 0 1em;border:0">

![Two first-layer filters, max pooling and one second-layer filter reading a DNA sequence](../assets/animations/motif-pairs.png)

</iframe>

*Two layer 1 filters scan the DNA for AP-1 and GATA motifs, max pooling keeps the largest value from every four positions, and one layer 2 filter reads both results at once. It responds only when AP-1 and GATA lie close together, and the response holds when the spacing shifts by a base or two. The scores are calculated from the sequence shown, with filter weights chosen for illustration.*

## 9.2 DeepSEA and Basset: chromatin feature prediction

### 9.2.1 DeepSEA training data, architecture, and evaluation

DeepSEA (Deep learning–based SEQuence Analyzer), introduced in 2015, demonstrated that a multitask convolutional network can predict chromatin profiles directly from primary human DNA sequence at single-nucleotide variant resolution (Zhou & Troyanskaya, 2015). Trained on uniformly processed ENCODE and Roadmap Epigenomics profiles, DeepSEA jointly models 919 binary chromatin features: 690 transcription factor ChIP-seq profiles spanning 160 distinct transcription factors, 125 DNase-seq chromatin accessibility (DHS) profiles, and 104 histone modification ChIP-seq profiles across diverse human cell lines and tissues. Each training example consists of a 1,000-bp DNA input window whose binary labels indicate whether each of the 919 experimental peaks overlaps the central 200-bp bin, surrounded by 400 bp of flanking context on both sides. Training focused on the 521.6 Mbp (~17%) of the human genome overlapping at least one transcription factor binding peak. The architecture stacks three convolutional layers with filter width 8 and increasing channel capacity (320, 480, and 960 filters), regularized by dropout after every convolutional stage (0.2 after pool 1, 0.2 after pool 2, and 0.5 after conv 3) alongside L1, L2, and max-norm weight constraints, feeding a 925-unit fully connected layer and 919 sigmoid outputs. Predicting all 919 assays simultaneously enforces shared motif discovery across related cell types and factors, reducing overfitting on sparser ChIP-seq tracks. On held-out test chromosomes 8 and 9, DeepSEA achieved median AUROCs of 0.958 for transcription factor binding (its highest-scoring category), 0.923 for DNase hypersensitivity, and 0.856 for histone modifications, outperforming gkm-SVM (0.896) across most targets (Zhou & Troyanskaya, 2015). That ranking reflects direct sequence determinism: transcription factor binding peaks center tightly on defined DNA motifs, open chromatin integrates multiple motif classes and GC composition, and broader histone domains depend more heavily on distal or cell-state context. As emphasized in the follow-up DanQ benchmark over the same 919 targets, positive bins represent only ~2% of windows, so high ROC-AUCs coexist with much stricter precision–recall performance in which most per-track AUPRCs fall below 0.70 (Quang & Xie, 2016).

```
Input: 1,000 bp DNA sequence (4 × 1,000 one-hot matrix; labels on central 200-bp bin)
    ↓
Conv Layer 1: 320 filters, width 8 → ReLU → Max pooling (width 4) → Dropout (0.2)
    ↓
Conv Layer 2: 480 filters, width 8 → ReLU → Max pooling (width 4) → Dropout (0.2)
    ↓
Conv Layer 3: 960 filters, width 8 → ReLU → Dropout (0.5)
    ↓
Fully Connected Layer: 925 units → ReLU
    ↓
Output Layer: 919 units → Sigmoid activation (multi-label probabilities)
```

### 9.2.2 DeepSEA variant effect scoring

DeepSEA scores noncoding single-nucleotide variants via in silico mutagenesis by passing both the reference 1,000-bp sequence and the alternate-allele sequence centered on the variant through the trained network and comparing the resulting 919 predicted probabilities. Because raw probability differences depend strongly on baseline peak probability, DeepSEA evaluates two complementary quantities for every feature: the absolute probability difference $|P_{\text{alt}} - P_{\text{ref}}|$ and the relative $\log_2$ fold change of odds, $\log_2\!\left[\frac{P_{\text{alt}}/(1-P_{\text{alt}})}{P_{\text{ref}}/(1-P_{\text{ref}})}\right]$. For instance, a hepatocyte enhancer substitution dropping predicted H3K27ac probability from 0.85 to 0.12 produces a large raw shift ($\Delta = -0.73$) and a steep drop in odds. By contrast, a rare transcription factor track moving from 0.01 to 0.12 yields a modest absolute change ($+0.11$) that is a more than thirteenfold increase in predicted odds. Combining chromatin shift features with four evolutionary conservation scores, DeepSEA computes empirical functional significance E-values calibrated against 1,000 Genomes background variants (Zhou & Troyanskaya, 2015). Dismissing variants below a rigid raw cutoff such as $|\Delta P| < 0.2$ discards true regulatory alleles on low-baseline tracks. On 6,726 allelically imbalanced DNase-hypersensitive SNPs, variants with $|\Delta P| > 0.1$ already achieved over 95% directional accuracy (Zhou & Troyanskaya, 2015). Examining which cell types and transcription factors exhibit the largest relative and absolute shifts turns a raw genomic coordinate into a cell-type-specific mechanistic hypothesis.

### 9.2.3 Basset and transfer learning across accessible chromatin

Basset (Kelley, Snoek & Rinn, 2016) extended convolutional chromatin modeling to a unified pan-cell-type catalog of chromatin accessibility, training on 2.07 million DNase-seq peaks across 164 human cell types and tissues (125 from ENCODE and 39 from Roadmap Epigenomics). Taking 600-bp DNA windows as input, Basset stacks three convolutional layers (300 first-layer filters of width 19, followed by two deeper convolutional layers with batch normalization and max pooling) and two fully connected layers feeding 164 sigmoid outputs. Batch normalization stabilized training across wide accessibility signal ranges and accelerated convergence relative to earlier unnormalized CNNs. On held-out genomic sequences, Basset reached a mean AUROC of 0.895 and a mean AUPRC of 0.561 across all 164 cell types, substantially exceeding gkm-SVM (mean AUROC 0.780, mean AUPRC 0.322). Inspection of Basset's 300 first-layer filters showed that 45% matched known transcription factor motifs in the CIS-BP database, while additional filters captured uncataloged composite motifs and flanking preferences. Basset also demonstrated practical transfer learning for regulatory genomics: freezing or fine-tuning pre-trained weights adapted the network to a newly profiled DNase-seq cell type in roughly 18 minutes on a single GPU while matching full from-scratch training. Through its SNP Accessibility Difference (SAD) score—the predicted accessibility shift between alternate and reference alleles—Basset prioritized causal GWAS variants directly from sequence. As examined in Chapter 8, Basset correctly predicted that the vitiligo and rheumatoid arthritis risk variant `rs4409785` (T>C) creates a de novo CTCF binding site raising H1-hESC accessibility from 0.8% to 73.24%, validated in 11 of 11 ENCODE CTCF ChIP-seq datasets (Kelley et al., 2016).

## 9.3 Basenji and Basenji2: quantitative track prediction

### 9.3.1 Genomic window scale, tracks, and architectural evolution

Binary chromatin peak classifiers operating on 600–1,000 bp windows reveal whether a variant perturbs local accessibility or binding, yet they cannot link a distal enhancer tens of kilobases away to its target promoter or predict quantitative transcription levels. Basenji addressed both limits by expanding input windows to 131,072 bp (~131 kb) and using quantitative Poisson regression across genome-wide signal tracks (Kelley et al., 2018). Given that the ~3.1 Gb human genome contains roughly 20,000 protein-coding genes (~155 kb per gene on average), a 131-kb window contains roughly one protein-coding gene on average (typically zero to two genes) together with its local promoter and proximal-to-mid-range enhancers. Original Basenji (2018) trained exclusively on human experimental profiles—4,229 tracks in total, comprising 593 ENCODE DNase-seq, 1,704 ENCODE histone ChIP-seq, 356 Roadmap DNase-seq, 603 Roadmap histone ChIP-seq, and 973 FANTOM5 Cap Analysis of Gene Expression (CAGE) tracks. CAGE quantifies 5′-cap transcription start site counts (predicting full exon-level RNA-seq coverage from sequence arrived later with Borzoi in Chapter 10). Original Basenji passed the 131,072-bp one-hot sequence through four standard convolutional layers paired with max-pooling strides of 2, 4, 4, and 4—reducing sequence length 128-fold into 1,024 bins of 128 bp each—followed by seven densely connected dilated convolutional layers whose doubling dilation rates expanded the receptive field to approximately 32 kb, and a width-1 convolutional Poisson regression head outputting 4,229 quantitative human tracks (Kelley et al., 2018). Basenji2 (Kelley, 2020) overhauled both depth and training data using seven convolutional blocks (filter width 15 in layer 1 and width 5 thereafter, each with batch normalization, GELU activation, and width-2 max pooling for 128× downsampling), eleven dilated residual blocks (width-3 convolutions with dilation multiplied by 1.5 per block and residual skip additions), and a width-1 convolutional projection of 1,536 filters—with no squeeze-and-excitation blocks. To remove boundary edge effects, Basenji2 crops predictions to the central 896 of 1,024 bins (114,688 bp at 128-bp resolution) and trains jointly on human and mouse genomes via species-specific softplus output heads covering 5,313 human tracks and 1,643 mouse tracks (6,956 tracks total). Multi-genome training doubled regulatory sequence diversity during training, boosting human gene-expression and eQTL generalization without extra human assays.

```
Original Basenji (2018):
Input: 131,072 bp human DNA sequence
    ↓
4 standard convolutional blocks (max pooling strides 2, 4, 4, 4 → 128× downsampling)
    ↓
7 densely connected dilated convolutional layers (~32 kb receptive field)
    ↓
Width-1 convolutional Poisson regression head
    ↓
Output: 4,229 human tracks × 1,024 bins (128 bp per bin)

Basenji2 (2020):
Input: 131,072 bp human or mouse DNA sequence
    ↓
7 convolutional blocks (width 15 in L1, width 5 in L2–L7; BN, GELU, max pool 2)
    ↓
11 dilated residual blocks (width 3, dilation ×1.5 per block, residual addition)
    ↓
Width-1 conv (1,536 filters) → center crop to 896 of 1,024 bins (114,688 bp)
    ↓
Species-specific softplus heads: 5,313 human tracks | 1,643 mouse tracks
```

### 9.3.2 Spatially resolved track prediction and variant scoring

Because Basenji and Basenji2 output a full 128-bp binned profile across the 131-kb locus, comparing reference and alternate predictions identifies which transcription start site shifts and estimates both the direction and relative fold change of that shift. On held-out human test chromosomes, original Basenji achieved a mean Pearson correlation of r = 0.85 across all genes (median 0.86) and r = 0.77 across nonzero-expressed genes (median 0.78) for CAGE expression prediction (Kelley et al., 2018). Peaks in predicted CAGE signal pinpoint active transcription start sites, and summing predicted signal differences across TSS bins estimates cell-type-specific expression effects directly from DNA sequence. Real fine-mapped regulatory variants confirmed this capability across distinct disease lineages. Original Basenji accurately predicted that the multiple-sclerosis–associated variant `rs78461372` (C>G) creates or strengthens an ETS transcription factor motif and increases *GPR65* transcription in immune cells (Kelley et al., 2018). Cross-species Basenji2 prioritized `rs12740374` (G>T) at the chromosome 1p13 cholesterol locus, where the minor T allele creates a hepatocyte C/EBP (CEBPA) binding site that raises hepatic *SORT1* expression and lowers plasma LDL cholesterol (Musunuru et al., 2010; Kelley, 2020). Because the receptive field of both models remains bounded around 32–40 kb, variants acting across longer distances still escape prediction, motivating the transformer architectures in Chapter 10. Low-expression genes also carry higher Poisson sampling noise, reducing correlation accuracy near the expression floor.

<iframe src="../assets/animations/window-to-track.html" title="Animation comparing one value per 1 kb window with a track across 131 kb" loading="lazy" style="display:block;width:100%;height:575px;margin:1.5em 0 1em;border:0">

![A 1 kb DeepSEA window and a 131 kb Basenji window with predicted expression tracks](../assets/animations/window-to-track.png)

</iframe>

*DeepSEA combines everything in its 1,000 bp window into one value per feature. Basenji reads 131,072 bp and predicts a value for each of 1,024 bins, so its output shows where along the DNA the signal lies. The two windows are drawn to scale. The genes and predicted values are simulated.*

## 9.4 Comparison of DeepSEA, Basset, and Basenji2

Selecting among early regulatory CNNs depends on whether a study requires fast local motif scoring, transfer learning to a newly profiled accessible chromatin assay, or quantitative transcription-start-site shifts across tens of kilobases. DeepSEA's 1,000-bp window and 919 multi-assay outputs make it fast for screening millions of SNVs for specific transcription factor disruptions. Basset's 600-bp architecture specializes in pan-tissue chromatin accessibility across 164 DNase cell types and rapid 18-minute GPU transfer learning to new cell types. Basenji and Basenji2 trade higher GPU memory and compute cost for 131-kb windows and 128-bp spatially resolved tracks that connect enhancers to nearby CAGE promoters. In practice, complementary models are frequently chained together in variant-prioritization pipelines. Fast local classifiers screen hundreds of thousands of noncoding variants to nominate alleles disrupting specific transcription factor motifs or DNase accessibility. Long-window track models such as Basenji2 (or the transformer architectures in Chapter 10) then test whether those local chromatin disruptions propagate to measurable CAGE expression shifts at nearby gene promoters. Cross-checking models trained on different assays and genomic contexts also exposes brittle predictions where window boundaries or training-set coverage cause scores to diverge.

| Property | DeepSEA (2015) | Basset (2016) | Basenji (2018) | Basenji2 (2020) |
|---|---|---|---|---|
| Input sequence length | 1,000 bp | 600 bp | 131,072 bp | 131,072 bp |
| Core architecture | 3 conv + 1 FC | 3 conv + 2 FC | 4 conv + 7 densely connected dilated conv | 7 conv + 11 dilated residual blocks |
| Output resolution | 1 binary probability per track (central 200 bp) | 1 binary probability per cell type | 1,024 bins × 128 bp (quantitative Poisson) | 896 center bins × 128 bp (quantitative Poisson) |
| Training species & tracks | Human: 919 (690 TF, 125 DHS, 104 histone) | Human: 164 DNase cell types | Human: 4,229 (DNase, histone, CAGE) | Human (5,313) + mouse (1,643) |
| Target-gene linking | Local chromatin only | Local accessibility only | Within ~32 kb effective receptive field | Within ~32–40 kb effective receptive field |
| Compute footprint | Fast screening of millions of SNVs | Fast screening; 18-min GPU transfer learning | GPU-intensive long-window tracks | GPU-intensive cross-species tracks |

> **[Optional: The Math]**
>
> *Variant effect score*
>
> For a binary chromatin feature $f$, the raw probability shift between the alternate and reference alleles is:
>
> $$\Delta S_f = S_f(\text{alt}) - S_f(\text{ref})$$
>
> Because small absolute changes can correspond to large fold shifts when baseline probabilities are near 0 or 1, DeepSEA pairs $\Delta S_f$ with the relative $\log_2$ fold change of odds:
>
> $$\Delta \text{log-odds}_f = \log_2\!\left(\frac{S_f(\text{alt})}{1 - S_f(\text{alt})}\right) - \log_2\!\left(\frac{S_f(\text{ref})}{1 - S_f(\text{ref})}\right)$$
>
> Consider an illustrative liver enhancer variant with reference allele G and alternate allele A:
> - H3K27ac in hepatocytes: $0.82 \to 0.23$ ($\Delta S = -0.59$, $\Delta\text{log-odds} = -3.93$)
> - H3K4me1 in hepatocytes: $0.91 \to 0.85$ ($\Delta S = -0.06$, $\Delta\text{log-odds} = -0.84$)
> - DNase in hepatocytes: $0.88 \to 0.31$ ($\Delta S = -0.57$, $\Delta\text{log-odds} = -4.03$)
>
> Here H3K27ac and DNase drop steeply while H3K4me1 changes little. That pattern points to loss of active enhancer output while primed enhancer identity remains partially intact. For summary ranking across relevant tracks, weighted aggregations such as $\sum_{f} |\Delta S_f| \cdot w_f$ or empirical E-values calibrated against background polymorphisms combine signals across assays.

## 9.5 Architectural advances: dilated, base-resolution, and 3D folding CNNs

### 9.5.1 Dilated convolutions, residual blocks, and multi-scale design

Scaling convolutional architectures to longer contexts and finer nucleotide precision relied on three core architectural mechanisms. Standard convolutions expand their receptive field only linearly with depth, so stacking width-3 kernels grows from 3 bp to 5 bp to 7 bp and requires tens of thousands of layers to bridge enhancers and promoters. Dilated (atrous) convolutions insert uniform gaps between filter taps—sampling positions $[i, i+1, i+2]$ at dilation 1, $[i, i+2, i+4]$ at dilation 2, and $[i, i+4, i+8]$ at dilation 4. That spacing expands the receptive field exponentially with depth without increasing parameter counts or discarding base-level resolution through aggressive pooling. Residual skip connections add a layer's input directly to its transformed output ($y = F(x) + x$). Direct skip pathways preserve gradient flow across dozens of layers so deeper networks learn progressive refinements cleanly during training. Multi-scale parallel branches apply narrow (4–8 bp) and wide (16–20 bp) filters simultaneously to capture both short core motifs and extended composite binding sites within the same stage. Pairing these building blocks enabled CNNs to move simultaneously in two opposite directions: zooming inward to exact 1-bp resolution and zooming outward to megabase-scale three-dimensional chromatin structure.

<iframe src="../assets/animations/dilated-convolution.html" title="Animation of dilated convolutions widening the receptive field" loading="lazy" style="display:block;width:100%;height:546px;margin:1.5em 0 1em;border:0">

![Receptive fields of four standard and four dilated convolutional layers on the same DNA](../assets/animations/dilated-convolution.png)

</iframe>

*Both networks stack four layers of width-3 filters on the same DNA. With no gaps, the last cell sees 9 bp. When the dilation doubles from 1 to 2, 4 and 8, the same number of weights covers 31 bp, enough to include both motifs. Yellow marks the connections added at each layer.*

### 9.5.2 Base-resolution cis-regulatory syntax: BPNet, ChromBPNet, and ProCapNet

While DeepSEA and Basenji aggregate signals over 128–200 bp bins, protein–DNA cross-linking and enzymatic cleavage occur at single-nucleotide precision. BPNet (Avsec et al., 2021) eliminated spatial pooling altogether, stacking nine dilated residual convolutional layers over 1,000-bp DNA inputs to predict strand-specific, base-pair-resolution ChIP-nexus binding profiles of four pluripotency factors (Oct4, Sox2, Nanog, and Klf4) in mouse embryonic stem cells. Separating predictions into two distinct output heads—a multinomial profile-shape head capturing exact base-by-base footprint geometry and a scalar log-count head capturing total read depth—prevented high-count loci from dominating motif shape learning. Applying DeepLIFT/SHAP and TF-MoDISco to BPNet introduced Contribution Weight Matrices (CWMs), which uncovered soft cis-regulatory syntax: directional cooperativity in which Sox2 motifs boost neighboring Nanog binding asymmetrically, plus ~10.5-bp helical periodicity in Nanog–Nanog spacing matched to one turn of the B-DNA double helix and validated directly by CRISPR motif-spacing mutagenesis (Avsec et al., 2021). Extending this base-resolution design to chromatin accessibility exposed a major experimental confounder: Tn5 transposase (ATAC-seq) and DNase I (DNase-seq) exhibit strong intrinsic DNA sequence cut biases that naive models mistake for transcription factor motifs. ChromBPNet (Pampari et al., 2024, preprint) solved this confounder with a bias-factorized dilated CNN (2,114-bp input predicting 1,000-bp profiles across 512 filters and 8 dilated layers) that freezes a background enzymatic-bias submodel trained on closed-chromatin cuts and subtracts its log-profile from observed accessibility. Factoring out Tn5 and DNase-I bias lifted cross-assay concordance between ATAC-seq and DNase-seq profiles dramatically (Jensen–Shannon distance dropping from 0.58 to 0.26) and enabled accurate imputation of single-cell ATAC-seq pseudobulks down to 5–25 million reads. ChromBPNet also matched or surpassed Enformer on chromatin accessibility and binding QTLs (dsQTLs, caQTLs, and SPI1 bQTLs) and pinpointed a de novo neurodevelopmental disorder variant creating an ectopic NR2F1 repressor site validated in transgenic mouse embryos (Pampari et al., 2024). Applying the same base-resolution design to PRO-cap transcription initiation, ProCapNet (Cochran et al., 2024, preprint) predicted initiation coverage (r = 0.72) and profile shape (JSD = 0.69), uncovering cryptic initiator submotifs embedded inside ETS, YY1, NRF1, and AP-1 sites, a shared sequence lexicon across promoters and transcribed enhancers, and epistatic TSS redistribution at loci such as *MYC*.

![BPNet and ChromBPNet base-resolution architecture, bias factorization, and helical periodicity](../assets/figures/chapter9_figure1_bpnet_chrombpnet.png)

*Figure 9.1. Base-resolution cis-regulatory modeling with BPNet and ChromBPNet. (a) Separated architectures: BPNet (top) maps `1,000-bp` DNA through 9 unpooled dilated residual layers and multinomial profile plus scalar count heads directly to 1-bp ChIP-nexus footprints; ChromBPNet (bottom) processes `2,114-bp` DNA through 8 dilated layers and subtracts a frozen closed-chromatin Tn5/DNase cleavage bias submodel to recover debiased chromatin footprints. (b) Enzyme bias factorization removes Tn5 sequence artifacts inside protected TF motifs and reduces ATAC–DNase profile Jensen–Shannon distance from `0.58` to `0.26`. (c) Cooperative Nanog–Nanog binding shows damped `~10.5-bp` B-DNA helical-turn periodicity across motif spacing.*

### 9.5.3 Sequence-to-3D genome folding CNNs: Akita, Orca, and C.Origami

Early 1D chromatin CNNs could not predict three-dimensional genome organization, topologically associating domains (TADs), or structural-variant chromatin rewiring. Three specialized architectures solved this problem by coupling 1D sequence encoders to 2D contact-map decoders. Akita (Fudenberg, Kelley & Pollard, 2020) paired a Basenji-like 1D dilated convolutional trunk over ~1 Mb of DNA with a 2D dilated convolutional head predicting Hi-C and Micro-C contact frequency maps at 2,048-bp bins, reaching Pearson R = 0.61 and Spearman 0.56 on held-out loci. In silico mutagenesis in Akita demonstrated that convergent CTCF motifs dominate folding grammar, exerting more than threefold stronger impact on predicted contact maps than any non-CTCF motif. Akita also reproduced chromatin domain rearrangements caused by engineered structural variants, including a 25-kb deletion at *Lmo2* and a 622-kb inversion at *Eph4A*. Orca (Zhou, 2022) scaled sequence-to-3D folding hierarchically across nine nested spatial resolutions ranging from 4-kb bins over 1 Mb up to 512-kb bins spanning 256 Mb, capturing both intra- and inter-chromosomal architecture. Across held-out regions, Orca achieved Pearson r = 0.78–0.85 in H1 embryonic stem cells and 0.73–0.79 in human foreskin fibroblasts while accurately predicting structural variants spanning 300 bp to 80–90 Mb—including a 40.5-Mb acute myeloid leukemia inversion, *PAX3*/*WNT6*/*IHH* limb-malformation rearrangements, and *SOX9* duplications. Because DNA sequence alone cannot predict cell-type-specific loops that change without sequence alterations, C.Origami (Tan et al., 2023) combined a CNN–Transformer multimodal encoder taking DNA sequence alongside cell-type-specific CTCF ChIP-seq and ATAC-seq tracks to predict 2-Mb Hi-C matrices de novo (insulation score r = 0.94, top-5,000 loop AUROC 0.92), generalizing accurately to unseen cell types and predicting neo-TAD formation across a T-cell leukemia `t(7;9)` translocation in CUTLL1 cells.

## 9.6 Case study: noncoding enhancer mutations at the TAL1 and SORT1 loci

Two thoroughly validated loci—one somatic oncogenic insertion and one germline metabolic variant—demonstrate how noncoding motif creation rewires gene expression and how sequence-to-function models interpret both regimes. In pediatric T-cell acute lymphoblastic leukemia (T-ALL), recurrent heterozygous somatic insertions of 2–18 bp occur 7.5 kb upstream of the hematopoietic transcription factor oncogene *TAL1* (the "MuTE" locus) in 5.5% (8 of 146) of primary T-ALL cases (Mansour et al., 2014). These short noncoding insertions leave the *TAL1* coding exons untouched and instead create de novo binding motifs for the master transcription factor MYB. Recruitment of MYB triggers assembly of CBP acetyltransferase and core T-ALL transcriptional regulators (including GATA3, RUNX1, and TAL1 itself), converting a silent intergenic site into an aberrant >20-kb H3K27ac super-enhancer that drives massive monoallelic activation of *TAL1* and blocks normal T-cell differentiation (Mansour et al., 2014). Modern multimodal sequence predictors capture this exact mechanism from DNA alone: AlphaGenome reproduces the gain of chromatin accessibility, H3K27ac super-enhancer deposition, RNA transcription, and altered local contacts caused by the somatic *TAL1* −7.5 kb insertion (`chr1:47,239,296:C>ACG` in hg38) in a single forward pass (Avsec et al., 2026). In germline complex-trait genetics, Basenji and Basenji2 demonstrated parallel utility on fine-mapped GWAS enhancer variants discovered without prior somatic tumor cohorts. At the chromosome 1p13 locus strongly linked to plasma low-density lipoprotein (LDL) cholesterol and myocardial infarction risk, experimental fine-mapping identified `rs12740374` (G>T) as the causal noncoding variant: the minor T allele generates a de novo C/EBP (CEBPA) transcription factor binding site in hepatocytes that activates an enhancer regulating hepatic *SORT1*, lowering VLDL secretion and reducing cardiovascular risk (Musunuru et al., 2010). Cross-species Basenji2 scored `rs12740374` directly from 131-kb reference and alternate sequences, predicting a hepatocyte-specific gain in enhancer chromatin marks and *SORT1* transcription matching the experimental mechanism in seconds (Kelley, 2020). Similarly, original Basenji prioritized `rs78461372` (C>G) within a multiple-sclerosis GWAS credible set, predicting creation of an ETS binding motif that selectively upregulates *GPR65* CAGE expression in immune cells (Kelley et al., 2018). Across both somatic super-enhancer creation at *TAL1* and germline GWAS fine-mapping at *SORT1* and *GPR65*, convolutional models narrow large variant lists to specific transcription factors, cell lineages, and candidate target genes while confirming that functional validation remains essential whenever models and assays disagree.

![3D genome folding prediction with Akita/Orca and TAL1 -7.5 kb MuTE super-enhancer creation](../assets/figures/chapter9_figure2_3d_genome_tal1.png)

*Figure 9.2. Sequence-to-3D chromatin folding and de novo oncogenic enhancer creation. (a) Akita (`2,048-bp` resolution) and Orca (`4–512 kb`) transform `1-Mb` DNA through 1D dilated convolutions and 1D-to-2D contact heads to predict Hi-C/Micro-C maps, capturing domain rewiring when convergent CTCF boundaries are deleted (such as the `25-kb` *Lmo2* boundary deletion). (b) Verified *TAL1* `-7.5 kb` MuTE mechanism in `5.5%` of T-ALL cases: a `2–18 bp` somatic insertion (`chr1:47,239,296:C>ACG`) creates a de novo MYB binding motif recruiting CBP and the core GATA3/RUNX1/TAL1 complex to nucleate a `>20-kb` H3K27ac super-enhancer driving monoallelic *TAL1* transcription.*

## 9.7 Remaining limitations of convolutional regulatory models

Even after extending CNNs to 131-kb quantitative tracks (Basenji2), 1-bp enzyme-debiased footprints (ChromBPNet), and sequence-based 3D folding (Akita and Orca), sequence-only networks face clear biological boundaries and high-risk interpretation regimes. First, linear DNA sequence does not encode trans-acting cellular state: a model cannot observe whether a given transcription factor is expressed in a patient's tissue, phosphorylated by an active signaling cascade, or sequestered in the cytoplasm in response to hormones, stress, or inflammatory stimuli. Second, although Akita and Orca model sequence-encoded TAD structure and CTCF loop anchors, 1D chromatin and CAGE CNNs with 32–40 kb effective receptive fields still miss distal enhancers acting across hundreds of kilobases or megabases without long-range attention layers (Chapter 10). Third, most sequence-to-chromatin CNNs omit inherited epigenetic memory such as allele-specific genomic imprinting, age-associated CpG island methylation drift, and lineage-history chromatin marks propagated across cell divisions. Fourth, public ENCODE and Roadmap training corpora remain heavily skewed toward immortalized cancer cell lines (such as K562, HepG2, and GM12878) and gene-rich euchromatin, lowering reliability in unrepresented primary cell states, rapid developmental transitions, and constitutive heterochromatin or repetitive transposable elements (Alu and LINE families). Predictions therefore carry heightened uncertainty when a variant lies inside poorly mapped repetitive elements, falls in a genomic neighborhood lacking training-assay signal, or targets a primary cell type absent from the training compendium. Reliability also drops whenever multiple sequence models trained on overlapping assays (such as DeepSEA, Basset, ChromBPNet, and Basenji2) disagree on variant direction. On low-baseline tracks, raw probability differences can appear small despite large relative log-odds shifts, making both empirical E-values and relative fold changes necessary whenever screening variants. For clinical diagnosis or therapeutic design, CNN scores act as prioritization inputs that require orthogonal confirmation through eQTL colocalization, lentiMPRA, CRISPR perturbation, or patient RNA-seq.

## Synthesis of Chapter 9

- One-dimensional convolutional neural networks match cis-regulatory biology directly by scanning one-hot encoded DNA for degenerate transcription factor motifs in early layers and assembling spacing-tolerant motif combinations and lineage-specific logic in deeper layers.
- DeepSEA (Deep learning–based SEQuence Analyzer) predicts 919 binary chromatin features (690 TF profiles across 160 TFs, 125 DHS profiles, 104 histone profiles) on central 200-bp bins inside 1,000-bp windows, achieving median AUROCs of 0.958 (TF), 0.923 (DHS), and 0.856 (histone) and scoring variants via both absolute probability shifts and relative log-odds E-values.
- Basset models 164 DNase-seq cell types from 600-bp sequences (mean AUROC 0.895, mean AUPRC 0.561), rediscovering CIS-BP motifs in 45% of first-layer filters and enabling 18-minute GPU transfer learning to new cell types.
- Basenji (2018; human-only, 4 conv + 7 densely connected dilated layers, 4,229 tracks across 1,024 128-bp bins) and Basenji2 (2020; human + mouse, 7 conv + 11 dilated residual blocks, 5,313 human + 1,643 mouse tracks over 896 center bins) predict quantitative CAGE and chromatin tracks across 131-kb windows (~1 protein-coding gene on average; CAGE r = 0.85 overall, 0.77 nonzero).
- Base-resolution dilated CNNs without pooling (BPNet, ChromBPNet, and ProCapNet) resolve 1-bp cleavage profiles, separate Tn5/DNase-I enzymatic bias from genuine TF footprints (ATAC/DNase JSD 0.58 → 0.26), and uncover ~10.5-bp helical motif syntax.
- Sequence-to-3D CNNs (Akita, Orca, and C.Origami) extend convolutional modeling to megabase-scale Hi-C contact maps and structural-variant TAD rewiring driven by convergent CTCF grammar.
- Real regulatory lesions—including the somatic *TAL1* −7.5 kb MYB super-enhancer insertion in T-ALL and germline enhancers at *SORT1* (`rs12740374`) and *GPR65* (`rs78461372`)—confirm how CNN models nominate causal transcription factors and tissues while leaving trans-acting signaling and ultra-long-range interactions for transformer architectures in Chapter 10.

<details>
<summary><strong>📖 Key Terms</strong></summary>

| Term | Definition |
|---|---|
| Akita / Orca / C.Origami | Sequence-to-3D neural architectures predicting Hi-C/Micro-C chromatin contact maps from 1 Mb to 256 Mb and forecasting structural-variant TAD rewiring. |
| Basenji / Basenji2 | Quantitative dilated-CNN track models reading 131,072-bp windows to predict 128-bp binned CAGE, DNase, and ChIP tracks (Basenji: 4,229 human tracks; Basenji2: 5,313 human + 1,643 mouse tracks). |
| Basset | Three-convolutional-layer CNN trained on 600-bp windows across 164 DNase-seq cell types (mean AUROC 0.895, AUPRC 0.561) with rapid transfer learning and SAD variant scoring. |
| BPNet / ChromBPNet | Base-pair-resolution dilated residual CNNs without pooling predicting 1-bp ChIP-nexus or bias-factorized ATAC/DNase profiles via dual shape and log-count heads. |
| CAGE (Cap Analysis of Gene Expression) | Assay capturing 5′-capped mRNA ends to quantify transcription start site locations and expression levels (distinct from full-length exon-level RNA-seq coverage). |
| Contribution Weight Matrix (CWM) | Base-level attribution motif representation introduced in BPNet that scales motif letters by their actual model contribution scores. |
| Convolutional filter | Learnable weight matrix sliding across one-hot DNA sequence to detect degenerate sequence motifs or higher-order motif combinations. |
| DeepSEA | Deep learning–based SEQuence Analyzer; 3-conv-layer multitask CNN predicting 919 chromatin features (690 TF, 125 DHS, 104 histone) on central 200-bp bins inside 1,000-bp windows. |
| Dilated convolution | Convolutional layer inserting regular gaps between filter taps so the receptive field expands exponentially with depth without extra parameters. |
| Multi-task learning | Training a shared neural trunk to predict hundreds or thousands of related chromatin and expression assays simultaneously. |
| Receptive field | Span of input nucleotides capable of influencing a single output prediction or spatial bin. |
| Residual connection | Skip connection adding a block's input directly to its output ($y = F(x) + x$) to preserve gradient flow in deep networks. |
| Tn5 / DNase-I bias factorization | Explicit modeling and subtraction of intrinsic enzymatic sequence cleavage bias in ChromBPNet to isolate true transcription factor footprints. |

</details>

## Test your understanding

1. Explain how the architectural inductive biases of a 1D convolutional neural network—weight sharing, local kernels, pooling, and hierarchical depth—match transcription factor motif recognition and multi-factor cis-regulatory modules better than a dense fully connected network.

2. DeepSEA jointly trains on 919 chromatin features (690 TF profiles across 160 TFs, 125 DHS profiles, and 104 histone profiles). Explain why multitask learning improves predictions on rarer transcription factors and why DeepSEA's median AUROC is higher for TF binding (0.958) than for histone marks (0.856).

3. A noncoding variant produces a raw DeepSEA probability shift of $\Delta P = +0.11$ (from 0.01 to 0.12) for a transcription factor track in a target tissue. Explain why rejecting this variant using a blanket $|\Delta P| < 0.2$ rule can be misleading, and calculate the corresponding $\log_2$ fold change in odds.

4. Compare the architectural and training differences between Basset (2016), Basenji (2018), and Basenji2 (2020) across input window size, pooling/dilation design, predicted assays, and cross-species training data. Why does a 131-kb window contain roughly one protein-coding gene on average?

5. Explain how BPNet and ChromBPNet achieve 1-bp resolution without pooling, why factoring out Tn5/DNase-I cleavage bias reduces ATAC-versus-DNase Jensen–Shannon distance from 0.58 to 0.26, and what structural feature of B-DNA explains Nanog's ~10.5-bp motif periodicity.

6. A GWAS variant produces a strong local ChromBPNet/DeepSEA chromatin shift ($\Delta = -0.65$) in hepatocytes, yet Basenji2 predicts almost no change in nearby CAGE promoter output. Propose three biological or architectural explanations for this discrepancy.

7. How do sequence-to-3D architectures such as Akita, Orca, and C.Origami resolve the 3D genome folding limitation of earlier 1D CNNs, and why does C.Origami incorporate CTCF ChIP-seq and ATAC-seq alongside DNA sequence when predicting cell-type-specific loops?

8. Explain how you would validate that a first-layer convolutional filter learned by Basset or a CWM discovered by BPNet is a biologically meaningful transcription factor motif and not an assay artifact or enzymatic cut bias.

## Further reading

- Avsec, Ž., Weilert, M., Shrikumar, A., Krueger, S., Alexandari, A., Dalal, K., Fropf, R., McAnany, C., Gagneur, J., Kundaje, A., & Zeitlinger, J. (2021). Base-resolution models of transcription-factor binding reveal soft motif syntax. *Nature Genetics*, 53(3), 354–366. https://doi.org/10.1038/s41588-021-00782-6
- Avsec, Ž., et al. (2026). Advancing regulatory variant effect prediction with AlphaGenome. *Nature*. https://doi.org/10.1038/s41586-025-10014-0
- Cochran, K., et al. (2024). Dissecting the cis-regulatory syntax of transcription initiation with deep learning (ProCapNet). *bioRxiv*. https://doi.org/10.1101/2024.05.28.596138
- Fudenberg, G., Kelley, D. R., & Pollard, K. S. (2020). Predicting 3D genome folding from DNA sequence with Akita. *Nature Methods*, 17(11), 1111–1117. https://doi.org/10.1038/s41592-020-0958-x
- Kelley, D. R., Snoek, J., & Rinn, J. L. (2016). Basset: learning the regulatory code of the accessible genome with deep convolutional neural networks. *Genome Research*, 26(7), 990–999. https://doi.org/10.1101/gr.200535.115
- Kelley, D. R., Reshef, Y. A., Bileschi, M., Belanger, D., McLean, C. Y., & Snoek, J. (2018). Sequential regulatory activity prediction across chromosomes with convolutional neural networks. *Genome Research*, 28(5), 739–750. https://doi.org/10.1101/gr.227819.117
- Kelley, D. R. (2020). Cross-species regulatory sequence activity prediction. *PLOS Computational Biology*, 16(7), e1008050. https://doi.org/10.1371/journal.pcbi.1008050
- Mansour, M. R., Abraham, B. J., Anders, L., Berezovskaya, A., Gutierrez, A., Durbin, A. D., Etchin, J., Lawton, L., Sallan, S. E., Silverman, L. B., Loh, M. L., Hunger, S. P., Sanda, T., Young, R. A., & Look, A. T. (2014). An oncogenic super-enhancer formed through somatic mutation of a noncoding intergenic element. *Science*, 346(6215), 1373–1377. https://doi.org/10.1126/science.1259037
- Musunuru, K., et al. (2010). From noncoding variant to phenotype via *SORT1* at the 1p13 cholesterol locus. *Nature*, 466(7307), 714–719. https://doi.org/10.1038/nature09266
- Pampari, A., Shcherbina, A., Kvon, E. Z., Kosicki, M., Nair, S., Kundu, S., Kathiria, A. S., Risca, V. I., Kuningas, K., Alasoo, K., Greenleaf, W. J., Pennacchio, L. A., & Kundaje, A. (2024). ChromBPNet: bias factorized, base-resolution deep learning models of chromatin accessibility reveal cis-regulatory sequence syntax, transcription factor footprints and regulatory variants. *bioRxiv*. https://doi.org/10.1101/2024.12.25.630221
- Quang, D., & Xie, X. (2016). DanQ: a hybrid convolutional and recurrent deep neural network for quantifying the function of DNA sequences. *Nucleic Acids Research*, 44(11), e107. https://doi.org/10.1093/nar/gkw226
- Tan, J., Shenker-Tauris, N., Rodriguez-Hernaez, J., Wang, E., Sakellaropoulos, T., Boccalatte, F., Thandapani, P., Skok, J., Aifantis, I., Fenyö, D., Knowles, D. A., & Tsirigos, A. (2023). Cell-type-specific prediction of 3D chromatin organization enables high-throughput in silico genetic screening. *Nature Biotechnology*, 41(8), 1140–1150. https://doi.org/10.1038/s41587-022-01612-8
- Zhou, J., & Troyanskaya, O. G. (2015). Predicting effects of noncoding variants with deep learning–based sequence model. *Nature Methods*, 12(10), 931–934. https://doi.org/10.1038/nmeth.3547
- Zhou, J. (2022). Sequence-based modeling of three-dimensional genome architecture from kilobase to chromosome scale. *Nature Genetics*, 54(5), 725–734. https://doi.org/10.1038/s41588-022-01065-4
