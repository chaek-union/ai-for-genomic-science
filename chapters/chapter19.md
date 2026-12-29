# Chapter 19: Single-Cell Transcriptomic Foundation Models

Public single-cell repositories now span hundreds of millions of transcriptomes across organs, developmental stages, and patient cohorts, with [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/) hosting 169.3 million profiles (93.6 million unique cells) and scBaseCount surpassing 502 million cells across 27 organisms ([Ma et al. 2026](https://doi.org/10.1093/bib/bbag562)). Measuring 20,000 to 30,000 genes per cell pushes aggregated atlases into trillions of sparse entries, straining the single-study clustering and batch integration pipelines of Chapter 18 across hundreds of laboratories and sequencing chemistries ([Lähnemann et al. 2020](https://doi.org/10.1186/s13059-020-1926-6)). Single-cell transcriptomic foundation models apply self-supervised pretraining on unlabeled human expression corpora to learn reusable gene and cell representations for zero-shot probing, parameter-efficient fine-tuning, and *in silico* token edits. Comparing fixed-vocabulary Performer encoders, corpus-median rank transformers, binned generative models, read-depth-conditioned asymmetric autoencoders, and linear-complexity or biological-module backbones shows how tokenization, computational complexity, corpus saturation, and measurement noise decide when pretrained representations actually surpass classical baselines.

---

## The Biological Challenge of Unordered Sparse Transcriptomes

Even after removing ambient RNA, doublets, library-size scaling, and batch offsets across nuisance layers L0 through L4 (Chapter 18), integrating scRNA-seq corpora such as the [Human Cell Atlas](https://data.humancellatlas.org/) and CELLxGENE leaves four structural bottlenecks ([Lähnemann et al. 2020](https://doi.org/10.1186/s13059-020-1926-6)). First, cell-type nomenclature diverges across laboratories, labeling identical pancreatic beta cells variously as beta cells, islet endocrine cells, or *INS*-positive cells. Second, technical batch shifts across droplet devices, plate protocols, dissociation kinetics, and donors distort absolute unique molecular identifier (UMI) scales so cells frequently separate by sequencing chemistry ahead of lineage. Third, single-study supervised classifiers degrade on diseased biopsies, altered capture depths, or unseen cohorts. Fourth, shallow capture causes low-abundance transcription factors governing cell-fate transitions to fall frequently to zero counts through technical dropout.

Unlike sentences or genomic loci that possess an intrinsic left-to-right coordinate order, a dissociated single-cell transcriptome enters as an unordered, overdispersed count vector in which 85–95% of entries equal zero and absolute magnitudes vary with library depth (**Figure 19-1**). Every transcriptomic foundation model therefore starts by choosing how to tokenize an unordered sparse vector into inputs that capture biological co-regulation without memorizing study depth or batch artifacts.

![A strand of DNA with letters in one order, and a cell whose genes and counts are listed in two different orders](../assets/figures/ch19_fig01_a_cell_has_no_first_word.png)

**Figure 19-1. DNA has an order, and the RNA of a cell does not.** The bases of a genome follow each other from left to right. The RNA molecules of a cell have no such order. Seven genes with their counts describe the same cell in either list. Three genes are not detected (white), and in a real cell 85–95% of the entries are zero. A model needs a rule that turns this set of counts into an input.

---

## Self-Supervised Pretraining and Tokenizer Design

A **foundation model** is a neural architecture pretrained once on broad unlabeled data so its representations transfer across downstream tasks with limited supervision. Transcriptomes share recurring statistical structure—co-regulated modules, context-dependent markers (*CD4* in helper T cells versus myeloid macrophages), and conserved metabolic or cell-cycle programs—yet lack native sequence order, making tokenizer design decisive.

### Masked Gene Prediction and Expression Grammar

Most transcriptomic foundation models adapt masked language modeling into **masked gene prediction**, hiding a random subset of gene tokens (commonly 15%) inside each cell and training the encoder to reconstruct them from the remaining visible transcripts. Minimizing masked error across millions of cells encodes marker combinations, metabolic baselines, and co-regulated modules without human labels. Two masking schemes predominate. Value-masking models (scBERT, scGPT) keep gene identity visible while hiding discretized abundance, predicting expression magnitude from surrounding transcripts (**Figure 19-2a**). Rank-masking models (Geneformer) hide which gene occupies a masked slot inside a cell's sorted expression list, predicting gene identity from relative rank context (**Figure 19-2b**). Because both objectives evaluate observational snapshots, accurate reconstruction confirms statistical co-expression rather than causal regulatory direction, which still requires interventional assays.

![Bars of six genes with one amount hidden, and a list of six ranks with one name hidden](../assets/figures/ch19_fig02_hide_the_amount_or_the_name.png)

**Figure 19-2. Two ways to hide a part of a cell.** (a) scBERT and scGPT keep the name of each gene and hide some amounts. The model predicts how much RNA the gene has. (b) Geneformer sorts the genes and hides the name at some ranks. The model predicts which gene belongs there. The amounts are an example.

<iframe src="../assets/animations/masked-gene-prediction.html" title="Animation: a model guesses a hidden gene from the other genes in the same cell and gradually learns which genes are expressed together" loading="lazy" style="display:block;width:100%;height:548px;margin:1.5em 0 1em;border:0">

![One cell with a hidden gene and the model's guess, next to a gene-by-gene weight matrix with three blocks: T cell, B cell and monocyte genes](../assets/animations/masked-gene-prediction.png)

</iframe>

Masked gene prediction with nine genes. The model shown is a small linear model trained on simulated cells, not one of the published models, but the exercise is the same: hide a value, guess it from the other genes, correct the weights. The same hidden gene, *CD3D*, gets a high guess in one cell and a low guess in another because the surrounding genes differ. scBERT is trained to recover hidden expression values in this way, whereas Geneformer predicts which gene belongs at a hidden rank.

### Modular Tokenizer Decomposition and scBERT

Separating tokenization from backbone size and training data clarifies what drives accuracy. The **HEIMDALL tokenizer taxonomy** ([Haber et al. 2026](https://doi.org/10.1101/2025.11.09.687403), preprint) decomposes every tokenizer into gene identity (`F_G`), expression encoding (`F_E`), and cell sequence construction (`F_C`). Under one matched backbone, five published tokenizers scored MCC 0.36–0.40 on cross-tissue scTab transfer (at or below a 0.40 linear baseline, with pretraining adding ≤0.03), whereas under distribution shift on a 35-gene ovarian spatial panel scBERT-style tokenization reached MCC 0.55 versus 0.46 for UCE-style tokenization and 0.40 for linear models, and 0.39 versus 0.17 on reverse perturbation (**Figure 19-3**).

![Vectors for gene and amount that are added and placed in order, and pairs of scores in three tests](../assets/figures/ch19_fig03_one_backbone_many_tokenizers.png)

**Figure 19-3. The choice of tokenizer matters most when the data change.** (a) A tokenizer makes three choices: a vector for each gene (navy), a vector for its amount (teal), and the order of the genes. (b) Scores of one backbone with the tokenizer of UCE (white) or of scBERT (navy). The black lines mark a linear model, which was not reported for the third test. All five tested tokenizers scored 0.36–0.40 on other tissues. Data from [Haber et al. 2026](https://doi.org/10.1101/2025.11.09.687403), preprint.

Retaining >16,000 genes without highly variable gene (HVG) filtering, **scBERT** used 6-layer, 10-head **Performer linear attention** scaling as `O(N)` (~7M parameters; [Yang et al. 2022](https://doi.org/10.1038/s42256-022-00534-z)). Each fixed gene slot sums a 200-d `gene2vec` vector (`F_G`) with a 7-bin expression embedding (`F_E`), pretrained via non-zero masked reconstruction on 1,126,580 human PanglaoDB cells (1.13M across 209 datasets, 74 tissues). On Zheng68K PBMCs, scBERT reported macro-F1 0.691, accuracy 0.759, and CD8+ F1 0.788 (*P* = 9.025 × 10⁻⁵), with 0.992 pancreas accuracy and 0.329 novel-type liver accuracy. Controlled ablations exposed clear limits of this fixed-length full-transcriptome design ([Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint): L1 logistic regression reached 0.811 accuracy (F1 0.707) versus 0.766 (F1 0.675) for reproduced scBERT; skipping pretraining yielded 0.758 (*P* = 0.34), whereas removing `gene2vec` dropped accuracy to 0.701 (*P* = 3.67 × 10⁻³; **Figure 19-4**), and 95% of PanglaoDB values fell in `[0, 1)`, giving a majority-bin heuristic 78–84% masked accuracy.

![Bars of accuracy for logistic regression, scBERT, and scBERT without pretraining or without gene vectors](../assets/figures/ch19_fig04_what_scbert_needs.png)

**Figure 19-4. scBERT gained little from pretraining on this test.** Accuracy on Zheng68K blood cells. scBERT was trained again by other authors. Without pretraining, the accuracy did not differ significantly (*P* = 0.34). Without the gene2vec vectors, it fell. Logistic regression, a simple model, scored highest. Data from [Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint.

---

## Corpus-Median Rank Encoding and Quantized Scaling in Geneformer

Discrete value binning still leaves cells sensitive to library-size and chemistry scale shifts. Geneformer replaced binned expression magnitudes with a ranked gene list normalized against corpus-wide abundance medians, evolving from the compact v1 encoder to the scaled, quantized v2 checkpoint.

### Rank-Value Encoding and Dropout Sensitivity

Geneformer introduced **rank-value encoding**, dividing each detected gene's normalized count by its non-zero median across the pretraining corpus and sorting expressed genes from highest to lowest ratio ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). Abundant housekeeping genes such as ribosomal subunits and *ACTB* carry large corpus medians and move down the list, whereas lineage-defining transcription factors such as *FOXP3* in regulatory T cells carry tiny corpus medians and jump near rank 1. Uniform multiplicative rescaling of sequencing depth leaves rank order invariant, dampening multiplicative batch shifts across droplet libraries. Low sequencing depth, however, is not purely monotonic: stochastic transcript dropout removes low-copy transcription factors from the detected set and shifts remaining gene ranks upward, while rank compression discards quantitative fold changes whenever two cells share identical order (**Figure 19-5**).

![Three cells with different bars that lead to the same ranked list of five genes](../assets/figures/ch19_fig05_same_order_other_amounts.png)

**Figure 19-5. Different cells can give the same ranked list.** Bars show the ratio of each gene to its corpus median. With half the sequencing depth, all ratios are halved and the order stays. This makes ranks robust. In cell 2, the genes differ much less from each other, but the order is again the same. The list does not keep this difference. The values are an example.

<iframe src="../assets/animations/geneformer-rank-encoding.html" title="Animation: the genes of one regulatory T cell are divided by their typical level in a reference corpus, sorted again, and passed to Geneformer as a ranked list" loading="lazy" style="display:block;width:100%;height:522px;margin:1.5em 0 1em;border:0">

![Eight genes of one regulatory T cell sorted by expression relative to the corpus median, with FOXP3 first, and the ranked list that enters the model](../assets/animations/geneformer-rank-encoding.png)

</iframe>

How Geneformer turns one cell into its input. Each gene is first divided by its median level in the pretraining corpus, counting only cells where it was detected, and the genes are then ranked by the result. This is why a transcription factor such as *FOXP3* can outrank a housekeeping gene with far more RNA. The expression values are simplified example counts. This input belongs to Geneformer: scBERT does not rank genes and instead gives each gene an embedding of its binned expression value.

<iframe src="../assets/interactive/ch19-rank-token-pipeline.html" title="Interactive corpus-median rank encoding and self-attention pipeline" loading="lazy" style="display:block;width:100%;height:827px;margin:1.5em 0 1em;border:0">

![Interactive single-cell foundation model pipeline showing corpus-median rank normalization, ordered gene tokens, self-attention heatmap, and pooled cell embedding](../assets/interactive/ch19-rank-token-pipeline.png)

</iframe>

Contrasting corpus-median normalization against raw count ranking shows how abundant housekeeping transcripts (*ACTB*, *B2M*) lead raw rankings, whereas corpus-median division elevates *FOXP3* to rank 1 and reshapes both self-attention weights and the pooled cell embedding.

### Geneformer v1 and *In Silico* Token Deletion

**Geneformer v1** stacked 6 bidirectional layers (4 heads, 256-d, 10M parameters, 25,424-gene vocabulary, 2,048-token context) pretrained by 15% masked rank prediction on Genecorpus-30M: 29.9M raw human profiles filtered to 27.4M non-malignant, non-immortalized cells across 561 datasets ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). Without a `<CLS>` token, v1 computed each **cell embedding** by mean pooling token states. Fine-tuning reached AUC 0.91 ± 0.02 for transcription-factor gene dosage sensitivity (versus 0.75 SVM and 0.41 non-pretrained; **Figure 19-6**), 0.93 and 0.88 on bivalent chromatin, and 0.81 ± 0.06 on *NOTCH1* centrality. In a separate test of gene dosage sensitivity, loss of *TEAD4* reduced contractile stress in engineered cardiac microtissues. A token deletion in a model changes the input list. The biological effect must be measured separately.

![Cells with both copies or one copy of a tolerant and of a sensitive gene, and bars of 0.91, 0.75 and 0.41](../assets/figures/ch19_fig06_one_copy_is_not_enough.png)

**Figure 19-6. Pretraining helped to find genes that need both copies.** (a) Losing one copy lowers the amount of RNA. A cell tolerates this for some genes and not for others, which are sensitive to dosage. The numbers of molecules are an example. (b) AUC for finding dosage-sensitive transcription factors. The dashed line marks chance. Data from [Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9).

<iframe src="../assets/animations/in-silico-gene-deletion.html" title="Animation: genes are deleted one at a time from the ranked list of a diseased heart muscle cell, and the shift of the cell embedding is recorded for each deletion" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![The ranked genes of one cardiomyocyte from a heart with dilated cardiomyopathy and the shift of its embedding after each deletion. Deleting PLN or GSN points toward cells from non-failing hearts](../assets/animations/in-silico-gene-deletion.png)

</iframe>

An *in silico* deletion screen on one cardiomyocyte. Removing a gene changes the ranked list, and the model places the changed cell somewhere else in embedding space. Genes whose deletion moves the cell toward non-failing hearts become candidates. Positions and shifts are simulated. *PLN* and *GSN* are two candidates predicted for dilated cardiomyopathy ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)). In engineered cardiac microtissues carrying a *TTN* variant, knocking out either target increased contractile stress.

<iframe src="../assets/interactive/ch19-perturbation-explorer.html" title="Interactive in silico gene token deletion and inhibition explorer" loading="lazy" style="display:block;width:100%;height:684px;margin:1.5em 0 1em;border:0">

![Interactive explorer showing Geneformer token deletion and rank demotion effects on ranked gene lists, predicted regulon shifts, and embedding vectors](../assets/interactive/ch19-perturbation-explorer.png)

</iframe>

In this simulation, choose one of the genes *FOXP3*, *TP53*, *MYC*, *GATA1*, and *PAX5* and remove it from the ranked list or move it down. Check where the chosen gene appears before and after the edit, then see how the model’s representation of the cell changes. Moving a gene down one rank interval specifies neither the change in expression nor the dose needed to suppress it. Measuring the effect of an actual gene knockout requires a separate experiment.

### Scaled Capacity and Low-Precision Adaptation in Geneformer v2

The scaled **Geneformer v2** release expanded corpus volume, context width, pooling tokens, and memory efficiency together ([Chen et al. 2026a](https://doi.org/10.1038/s43588-026-00972-4), [Zhang et al. 2026b](https://doi.org/10.1038/s41596-026-01364-8)). Pretraining grew over threefold to Genecorpus-104M (103.9M human profiles across 2,903 datasets, ~150B tokens, 20,271 coding genes, adding disease cohorts), context doubled from 2,048 to 4,096 tokens (covering 93% of cells), explicit `<CLS>` and `<EOS>` tokens joined mean pooling, and capacity scaled from 38M (8 layers) to 316M parameters (**Figure 19-7a**; GF-316M, 18 layers, 1,152-d, 18 heads), letting zero-shot GF-316M surpass fine-tuned classical baselines on gene-level tasks (*P* = 0.049).

For academic GPUs, Geneformer v2 paired **4-bit QLoRA** (NF4) fine-tuning with **8-bit quantization** at inference: QLoRA matched full-precision accuracy in 15% of runtime and 34% of memory, while 8-bit inference cut memory 47% and runtime 67% at *r* > 0.99 (**Figure 19-7b**) ([Chen et al. 2026a](https://doi.org/10.1038/s43588-026-00972-4)). Fine-tuning sample needs span hundreds to millions of cells ([Baek et al. 2025](https://doi.org/10.1038/s12276-025-01547-5)), and no universal default hyperparameters exist—generic Hugging Face defaults emit warnings—requiring per-task tuning (learning rates typically 10⁻⁵–10⁻⁶ versus pretraining 10⁻³–10⁻⁴) on donor-disjoint splits ([Zhang et al. 2026b](https://doi.org/10.1038/s41596-026-01364-8)).

![Small squares inside large squares for cells, input tokens and parameters, and bars of 15, 34, 33 and 53 percent](../assets/figures/ch19_fig07_geneformer_grows.png)

**Figure 19-7. Geneformer grew, and fewer bits kept it affordable.** (a) Areas are in proportion to the numbers for version 1 and the largest model of version 2. (b) Time and memory that remain compared with full precision (dashed line). Tuning was measured with 4-bit weights (QLoRA), and use of the trained model with 8-bit numbers. Data from [Chen et al. 2026a](https://doi.org/10.1038/s43588-026-00972-4).

---

## Generative Binning and Continuous Read-Depth Conditioning

Rank ordering dampens platform scale shifts at the cost of collapsing quantitative fold changes whenever order stays unchanged. Both scGPT and scFoundation retain expression magnitudes directly—through per-cell quantile binning with generative prompting in scGPT, and continuous auto-discretization with explicit read-depth tokens in scFoundation.

### Equal-Mass Binning and Generative Prompting in scGPT

Pretrained on 33.0M non-disease human CELLxGENE cells (51 organs, 441 studies), **scGPT** pairs a 12-layer, 512-d, 8-head transformer (~51M parameters) with **FlashAttention**, tiling exact attention in GPU SRAM without materializing `N × N` matrices ([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)). Each cell samples ≤1,200 non-zero genes, maps counts into per-cell **equal-mass binning** quantiles (**Figure 19-8**), sums gene, bin, and condition embeddings, and prepends `<cls>`. Pretraining masks 25%, 50%, or 75% of tokens under two generative objectives: gene-prompt prediction (`GEP`) from visible genes and cell-prompt prediction (`GEPC`) from the cell embedding.

![Sixty genes sorted by amount above two strips of six bins with equal steps or equal numbers of genes](../assets/figures/ch19_fig08_bins_with_equal_numbers.png)

**Figure 19-8. Equal steps crowd the genes, and equal numbers spread them.** Genes of one cell in order of their amount, as an example. With equal steps of the amount, most genes fall into bin 1. In the data of scBERT, 95% of the values lay between 0 and 1. scGPT puts equal numbers of genes into each bin instead, separately for each cell.

In a test on the Norman dataset, scGPT had to solve an inverse problem by using the observed cellular response to identify which genes researchers had perturbed together. If the true pair is A+B and the first prediction is A+C, the model identifies one gene but misses the pair. Across 7 test cases, the prediction ranked 1st included at least one true gene 91.4% of the time on average, while the exact pair appeared among the top 8 predictions 65.7% of the time ([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)). The first percentage measures whether the model found at least one gene, and the second measures whether it found the whole pair (**Figure 19-9**). For forward prediction, **perturb-GEP** uses the perturbation label during supervised training. Elastic Cell Similarity (`ECS`) is an optional objective during fine-tuning.

![A cell with two perturbed genes, the change of each gene and a list of eight guessed pairs, and bars of 91.4 and 65.7 percent](../assets/figures/ch19_fig09_which_genes_were_perturbed.png)

**Figure 19-9. Finding one gene is easier than finding the pair.** (a) Two genes, A and B, are perturbed. The model sees only which genes rise (coral) or fall (navy) in the cell and lists pairs that could explain it. In this example, guess 1 has one true gene, and the exact pair (thick rings) is guess 3. (b) Results for scGPT on seven test cases. The two bars answer different questions. Data from [Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0).

### Asymmetric Autoencoding and Read-Depth Awareness in scFoundation

Avoiding rank truncation and binning loss, `xTrimoGene` ([Gong et al. 2023](https://doi.org/10.52202/075280-3039)) paired learnable **auto-discretization** (100 soft basis bins) with an asymmetric encoder–decoder across all 19,264 genes: full attention encodes only the ~10% unmasked non-zero genes, while a Performer decoder merges zero and masked tokens (**Figure 19-10**). On ~5M human GEO cells, `xTrimoGene` used 10% of vanilla transformer FLOPs, ran 3× faster than Performer, and kept masked Pearson >0.8 at 96% sparsity. Scaling to 100M parameters on >50.0M healthy, diseased, and cancer cells yielded the unimodal **scFoundation** model ([Hao et al. 2024](https://doi.org/10.1038/s41592-024-02305-7)). Its **Read-Depth-Aware (`RDA`) pretraining** appends source (`S`) and target (`T`) total-count tokens to hierarchically downsampled profiles so `T > S` at inference halves MAE/MRE on 1–20% downsampled cells, raising DeepCDR correlation from 0.07 to 0.73 (PHA-793887) and 0.49 to 0.64 (zobotentan; **Figure 19-11**) and SCAD AUC by >0.2, while trailing SAVER at `T = S` without batch removal.

![A board of 100 squares with 10 dark ones that enter a fully connected ring, and all squares that pass through a sparse decoder](../assets/figures/ch19_fig10_a_heavy_reader_for_few_genes.png)

**Figure 19-10. The costly step reads only the genes that carry a value.** One hundred squares stand for 19,264 genes. About 10% are above zero and visible (navy), and some values are hidden (coral). The encoder compares every pair of the visible genes. The decoder handles all genes and predicts the hidden values. It uses linear attention, drawn here as a few shared points, and does not compare every pair.

![A full profile, a thinned profile and a recovered profile with a low and a high depth token, and two rising pairs of points](../assets/figures/ch19_fig11_a_shallow_cell_and_its_target.png)

**Figure 19-11. The model learns to recover a deep cell from a shallow one.** (a) Reads of a cell are thinned. The token S gives the depth of the input, and T gives the depth to aim for. The model predicts the profile at depth T. The red lines mark the true values. The profiles are an example. (b) Correlation with the measured drug response for DeepCDR alone (white) and with the cell representation of scFoundation (navy). Drug 1 is PHA-793887, and drug 2 is zobotentan. Data from [Hao et al. 2024](https://doi.org/10.1038/s41592-024-02305-7).

> **[Optional: The Math]**
>
> *Scaled dot-product self-attention over gene tokens*
>
> For `X` (`N × d`), learned projections `Q = X × W_Q`, `K = X × W_K`, and `V = X × W_V` yield `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`. Gene *i* assigns weight `α_ij = exp((Q_i · K_j) / √d_k) / Σ_m exp((Q_i · K_m) / √d_k)` to gene *j*, producing `Output_i = Σ_j α_ij × V_j`, while `√d_k` prevents softmax saturation.
>
> *Complexity trade-offs and attention limits*
>
> Exact attention scales as `O(N²)`—tiled in SRAM by FlashAttention for `N = 1,200–4,096` (scGPT, Geneformer)—whereas Performer uses positive random features `φ(·)` so `(φ(Q) × (φ(K)ᵀ × V))` runs in `O(N)` over 16,000–19,264 genes (scBERT, scFoundation). High attention `α_ij` does not prove statistical co-expression beyond raw abundance or causal regulation: across 559,720 gene pairs, adding transformer attention edges to gene-level expression variance yielded `ΔAUROC = −0.0004` ([Kendiukhov 2026a](https://doi.org/10.1186/s12864-026-12965-8)).

---

## Sub-Quadratic Backbones and Alternative Token Units

As corpora exceed 100 million profiles, quadratic `O(N²)` attention caps gene context unless approximated (**Figure 19-12**), and treating every gene as an isolated word ignores pathway modules and tissue populations. Alternative designs either adopt linear-complexity sequence backbones or replace single-gene tokens with biological modules, whole cells, or metric-learning encoders (**Figure 19-13**).

![Nested squares that share one corner, from 660 modules to 19,264 genes on a side](../assets/figures/ch19_fig12_every_gene_with_every_gene.png)

**Figure 19-12. The cost of exact attention grows with the square of the input.** Each square holds all pairs of tokens, drawn to scale. scGPT uses up to 1,200 genes, and the two versions of Geneformer use 2,048 and 4,096. Comparing all pairs of 19,264 genes would take about 22 times more than 4,096 genes. Models with inputs this long use linear attention, whose cost grows only with the side of the square. BioMod groups the genes into 660 modules.

### Linear Retention and Full-Transcriptome Scaling in CellFM and scLong

**CellFM** replaced softmax attention with 40 gated-retention ERetNet layers scaling as `O(L · d² / h)` (`d = 1,536`, 48 heads, 800M and 80M variants) on 102.3M human cells (24,079 genes, `L = 2,048`) with 20% masked MSE and `<CLS>` inner-product loss ([Zeng et al. 2025](https://doi.org/10.1038/s41467-025-59926-5)). Capacity split by regime: CellFM-80M drove zero-shot results (92.91% intra-dataset accuracy, +2.02% over scFoundation; 81.8% top-10 reverse perturbation), whereas CellFM-800M underperformed zero-shot yet beat scGPT (+12.8%) and Geneformer (+15.92%) inter-dataset after LoRA fine-tuning.

Preserving low-abundance transcripts at 1B parameters, **scLong** combined a 42-layer Performer (top 4,096 genes), a 2-layer mini Performer (23,778 low-expression genes, LEGs), a 2-layer full Performer (27,874 genes), and a GO-graph GCN over `gene2vec` on 48.0M human cells ([Bai et al. 2026](https://doi.org/10.1038/s41467-026-69102-y)). It reached Norman Pearson 0.625 (one-unseen) and 0.170 MSE (two-unseen), GRN AUPR ratio 1.35 (1.11 without LEGs, 1.12 without GO), and 0.96 zero-shot pancreas batch ASW, at steep memory and latency cost.

### State-Space, Module-Token, Cell-Token, and Metric-Learning Models

Five designs rethink the sequence operator or token unit directly. **RegFormer** ([Hu et al. 2026](https://doi.org/10.1038/s41467-026-72198-x)) trains a ~50M Mamba selective state-space model (SSM) on 25M human cells (`L = 1,200` and `10,000`), ordering genes along a CisTarget GRN directed acyclic graph (13.4% transcription factors, 86.6% targets, >92% edges kept with feedback cycles pruned) under `MVP`, `GEPC`, and `TOPO` losses to beat random order and transformer controls on 1M blood cells. **BioMod** ([Meng et al. 2026](https://doi.org/10.64898/2026.10.12.758490), preprint) pools 12,895 genes into 660 overlapping pathway and co-expression module tokens (Hallmark, Reactome, Hotspot, hdWGCNA) inside a ~50M TSSA encoder on 73.0M scBaseCount cells, reaching 1,761 cells/s (~200× scLong) and Zheng68K accuracy 0.839 (macro-F1 0.752; module shuffling cuts mean F1 0.812 to 0.726).

![A cell with single RNA molecules, the same cell with the molecules in five colors, and a field of cells](../assets/figures/ch19_fig13_what_counts_as_one_token.png)

**Figure 19-13. One token can be a gene, a set of genes or a whole cell.** Many models read a cell as a list of genes. BioMod joins genes that share a pathway or are expressed together into 660 modules. Molecules of one color belong to one module, wherever they are in the cell. Real modules overlap. CellPLM uses each cell as one token and can add its position in the tissue. Colors of cells stand for cell types.

Inverting tokens to cells, **CellPLM** ([Wen et al. 2023](https://doi.org/10.1101/2023.10.03.560734), preprint) feeds >9M scRNA-seq and 2M CosMx spatial cells into a >80M Flowformer with 2D spatial coordinates and a Gaussian mixture prior, embedding 48,082 cells in 0.85 s (>100× faster than scGPT at 129.19 s and Geneformer at 428.24 s) with zero-shot ARI 0.867 (NMI 0.823) and MS F1 0.766, while trailing SpaGE on zero-shot spatial imputation (0.119 versus 0.227). Skipping transformers, **SCimilarity** ([Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y)) trains a metric-learning MLP autoencoder (28,231 genes to a 128-d hypersphere) on 7.89M annotated human cells (23.38M cataloged) with 50M Cell Ontology triplets, reaching query `ρ = 0.77` (versus 0.59 scGPT, 0.54 scFoundation; **Figure 19-14**), kidney accuracy 86.5%, and flagging 43.8% of *in vitro* profiles as out-of-distribution (OOD) while excluding cancer and iPSCs. At 3B scale, **Tahoe-x1** ([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759), preprint) trains fused Triton transformers (70M, 1.3B, 3B; MFU ~0.43) across 266M human profiles (67,000 Ensembl coding and non-coding genes plus a `<drug>` Morgan-fingerprint token at 3B), matching or exceeding linear baselines on DepMap essentiality while confounding 3B scale with `<drug>` and corpus additions.

![A sphere with three groups of cells, an anchor cell, a cell of the same type pulled to it and another type pushed away, and three bars](../assets/figures/ch19_fig14_cells_on_a_sphere.png)

**Figure 19-14. SCimilarity trains distances, not hidden values.** (a) Each training example has three cells. The model pulls a cell of the same type toward the anchor (teal arrow) and pushes a cell of another type away (coral arrow). The real sphere has 128 dimensions. (b) Agreement of the cell representations with a query for similar cells. Data from [Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y).

**Table 19-1** contrasts twelve versioned checkpoints across eleven transcriptomic foundation model families (separating Geneformer v1 and v2 explicitly as distinct versions).

**Table 19-1. Tokenization designs, backbones, pretraining corpora, and empirical operating boundaries of single-cell transcriptomic foundation models.**

| Model | Tokenization & Context (`F_G`, `F_E`, `F_C`) | Backbone & Parameters | Pretraining Corpus & Objective | Verified Strengths & Empirical Limits |
|---|---|---|---|---|
| scBERT | >16,000 fixed genes; 200-d `gene2vec` + 7 bins | 6L Performer `O(N)`; ~7M | 1.13M PanglaoDB; non-zero masked MSE | Zheng68K F1 0.691 / Acc 0.759; no-pretraining NS (*P* = 0.34); 95% in `[0, 1)` ([Yang et al. 2022](https://doi.org/10.1038/s42256-022-00534-z)) |
| Geneformer v1 | 25,424 vocab; corpus-median rank, `L = 2,048`, mean pool | 6L BERT (256-d); 10M | 29.9M raw / 27.4M QC human; 15% masked rank | Dosage AUC 0.91 ± 0.02; DCM *PLN*/*GSN* deletion; drops counts, weak batch mixing ([Theodoris et al. 2023](https://doi.org/10.1038/s41586-023-06139-9)) |
| Geneformer v2 | 20,271 coding; corpus-median rank, `L = 4,096`, `<CLS>`/`<EOS>` | 8L–18L; 38M–316M (4-bit QLoRA / 8-bit) | Genecorpus-104M (103.9M, ~150B tokens); masked rank | Zero-shot 316M > fine-tuned baselines (*P* = 0.049); QLoRA 15% time / 34% RAM; no defaults ([Chen et al. 2026a](https://doi.org/10.1038/s43588-026-00972-4)) |
| scGPT | ≤1,200 non-zero genes; equal-mass bins + `<cls>` | 12L FlashAttention (512-d); ~51M | 33.0M non-disease human; generative `GEP`/`GEPC` | PBMC AvgBIO 0.821; MS Acc 0.859; weak zero-shot batching and <50-cell types ([Cui et al. 2024](https://doi.org/10.1038/s41592-024-02201-0)) |
| scFoundation (`xTrimoGene`) | 19,264 genes; auto-discretization + `S`/`T` depth tokens | Asymmetric encoder + Performer; 100M | >50.0M human; unimodal `RDA` downsampling | Halves 1–20% depth MAE/MRE; DeepCDR 0.07 → 0.73; trails SAVER at `T = S` ([Hao et al. 2024](https://doi.org/10.1038/s41592-024-02305-7)) |
| CellFM | 24,079 genes, `L = 2,048`; continuous + `<CLS>` | 40L ERetNet; 80M / 800M | 102.3M human; 20% masked MSE + CLS | 80M zero-shot Acc 92.91%; 800M fine-tuned +12.8% vs scGPT; 800M weak zero-shot ([Zeng et al. 2025](https://doi.org/10.1038/s41467-025-59926-5)) |
| scLong | 27,874 genes (4,096 top + 23,778 LEGs) + GO-GCN | Hierarchical Performer; 1B | 48.0M human; 15% non-zero masked MSE | Norman 0/1 *r* = 0.625, GRN AUPR ratio 1.35; heavy latency and batch-256 OOM ([Bai et al. 2026](https://doi.org/10.1038/s41467-026-69102-y)) |
| RegFormer | CisTarget GRN DAG order; `L = 1,200` / `10,000` | Mamba selective SSM; ~50M | 25M human; `MVP`, `GEPC`, `TOPO` | Beats random order and Transformer on 1M blood cells; prunes feedback cycles ([Hu et al. 2026](https://doi.org/10.1038/s41467-026-72198-x)) |
| BioMod (preprint) | 660 pathway and co-expression modules (12,895 genes) | Linear TSSA encoder; ~50M | 73.0M scBaseCount; masked modules | 1,761 cells/s (~200× scLong); Zheng68K Acc 0.839 / F1 0.752; shuffle drops F1 ([Meng et al. 2026](https://doi.org/10.64898/2026.10.12.758490)) |
| CellPLM (preprint) | Cell-as-token + 2D spatial coords + GMM prior | Linear Flowformer; >80M | >9M scRNA + 2M CosMx; masked cells | 48,082 cells in 0.85 s; ARI 0.867; zero-shot spatial 0.119 < SpaGE ([Wen et al. 2023](https://doi.org/10.1101/2023.10.03.560734)) |
| SCimilarity | 28,231 genes directly to 128-d hypersphere | Metric-learning MLP AE | 7.89M annotated (23.38M cataloged); 50M triplets | Query `ρ = 0.77` vs scGPT 0.59; flags 43.8% OOD; excludes cancer and iPSCs ([Heimberg et al. 2024](https://doi.org/10.1038/s41586-024-08411-y)) |
| Tahoe-x1 (preprint) | 67,000 coding + non-coding; quantile bins + `<drug>` (3B) | Fused Triton Transformer; 70M / 1.3B / 3B | 266M human profiles; masked expression | Matches/beats linear on DepMap; MFU ~0.43; 3B scale confounded with `<drug>` ([Gandhi et al. 2025](https://doi.org/10.1101/2025.10.23.683759)) |

The corpora and the models in this table each differ more than 200-fold in size (**Figure 19-15a**).

---

## Scaling Saturation, Measurement Noise, and Sequence-Metaphor Limits

Natural-language models gained steady capability from scaling data and parameters, motivating single-cell pretraining beyond 100 million profiles. Controlled audits from 2024 through 2026 expose three distinct empirical limits: early corpus saturation, objective-dependent compute scaling with non-LLM hyperparameters, and a measurement-noise ceiling paired with rank-sequence boundaries.

### Corpus Saturation Versus Compute Scaling Recipes

Controlled scaling sweeps tested subsets from 1% (~200,000 cells, <1 GB) to 100% (22M scTab cells, ~77 GB) via random, cell-type-reweighted, and geometric-sketching downsampling across PCA, scVI, self-supervised learning, Geneformer, and SCimilarity ([DenAdel et al. 2026](https://doi.org/10.1038/s41592-026-03120-y)). Downstream classification saturated at 1%–10% across all five families (**Figure 19-15b**), zero-shot batch integration plateaued at 1%–50%, and fine-tuned perturbation saturated at 1% (where no-change beat all models except on dinaciclib). Neither diversity reweighting nor perturbation spike-ins moved the plateau.

![Points of twelve models by corpus and number of parameters, and three bars that end at 10, 50 and 1 percent of a corpus](../assets/figures/ch19_fig15_more_cells_stop_helping.png)

**Figure 19-15. Corpora grew far beyond the point where gains stopped.** (a) Pretraining corpora and sizes of the models in Table 19-1. CellFM has two sizes. SCimilarity is not drawn because its size is not listed. (b) Gains stopped within the dark part of a corpus of 22 million cells: at 1–10% for cell types, 1–50% for mixing of batches, and 1% for perturbation. Both scales are logarithmic. Data from [DenAdel et al. 2026](https://doi.org/10.1038/s41592-026-03120-y).

Compute sweeps across `3 × 10¹⁵`–`10¹⁸` FLOPs exposed stark objective divergence ([Borra et al. 2026](https://doi.org/10.64898/2026.08.31.747783), preprint; **Figure 19-16**). Ranked gene-identity cross-entropy obeyed power-law scaling growing from `k = 0.022` (`L = 128`) to `0.092` (`L = 2,048`, `R² = 0.985`), whereas binned expression MSE stalled (`k = −0.007`–`0.016`, `R² = 0.876`, ~15% non-convex surfaces). Text-LLM recipes also failed: optimal learning rates decayed steeper with parameters (`|α_N| = 0.26–0.57` versus ~0.14) and rose with depth (`α_D = +0.08`–`+0.33`), opposite to text transformers.

![Bars of 81 and 98 percent of the error, and two lines of exponents, one rising and one flat](../assets/figures/ch19_fig16_two_objectives_two_slopes.png)

**Figure 19-16. More compute helps one objective and hardly the other.** (a) Error that remains after ten times more compute, calculated from the exponents at 2,048 genes. (b) Exponents at five input lengths. Predicting which gene is at a rank (navy) gains more from compute with longer inputs. Predicting binned amounts (coral) stays near zero. Data from [Borra et al. 2026](https://doi.org/10.64898/2026.08.31.747783), preprint.

### Measurement-Noise Capacity Ceiling and Rank-PMI Audit

Fitting 2,328 models across 233 noise curves spanning scRNA-seq, microscopy, and proteomics established a universal **measurement-noise scaling law** (`R² = 0.967 ± 0.004`; [Gowri et al. 2026](https://doi.org/10.1038/s42256-026-01332-7); **Figure 19-17**). It exposes a fundamental **robustness–capacity trade-off**: Geneformer is 2.5–12.8× less noise-sensitive (`η`) than PCA and reaches within 0.5 bits of its asymptotic ceiling below 1,000 UMIs per cell, yet count-based scVI preserves +0.4–1.4 bits higher asymptotic biological information capacity, with its `UMI90` exceeding typical single-cell depths for spatial (>1,000 UMIs), protein, and clonal tasks. Transcriptomic representation learning is therefore bounded tightly by per-cell molecular sampling noise rather than cell volume alone.

![Bars of sensitivity to noise for Geneformer and PCA, and two curves of information that level off](../assets/figures/ch19_fig17_few_molecules_set_the_limit.png)

**Figure 19-17. A robust model can hold less information.** (a) Sensitivity to measurement noise. That of PCA is 2.5–12.8 times that of Geneformer, depending on the task. (b) Information about the cell against the number of molecules counted. Geneformer comes close to its ceiling below 1,000 UMIs. scVI, which uses the counts, needs more molecules and reaches 0.4–1.4 bits more. The curves are schematic. Data from [Gowri et al. 2026](https://doi.org/10.1038/s42256-026-01332-7).

Testing whether cells behave like ranked sentences revealed why rank-only pretraining misses regulatory logic ([Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint; **Figure 19-18**). Across simulated 100,000-cell GRNs, scTab, Genecorpus-30M, and 4,770 CD4+ T-cell CRISPRi screens, marginal rank co-occurrence (**Rank-PMI**) correlated weakly with regulatory co-variation (Spearman `ρ = 0.11`). Rank-only transformers tracked Rank-PMI (hidden 0.31, attention 0.53) even after permuting counts across cells (0.32 and 0.48), remained flat on simulated GRN AUROC (0.51–0.54 versus value-aware 0.58–0.60, PCA 0.67, Pearson 0.69, and VAE 0.66–0.71), and matched scTab PCA (0.60) and Rank-PMI `K = 2,048` (0.59, *P* ≥ 0.49) on ChIP-seq.

![Points and ranges of AUROC for five methods on simulated networks and four on ChIP-seq](../assets/figures/ch19_fig18_ranks_miss_regulation.png)

**Figure 19-18. Ranks alone find few regulatory links.** AUROC for finding which genes regulate which, where 0.5 is chance (dashed line). In simulated networks, models that see only ranks (coral) stay near chance. Models that see amounts (navy) do better, and simple methods (teal) do best. Against binding sites from ChIP-seq, scGPT, Geneformer and PCA do not differ from a plain count of how often two genes share a list (gray). Data from [Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint.

<iframe src="../assets/animations/rank-pmi-vs-regulation.html" title="Animation: permuting gene counts across cells collapses regulatory correlation while leaving rank co-occurrence intact" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![A twelve-cell expression matrix of T and B cells beside a TBX21-IFNG scatter plot and Rank-PMI bar showing correlation dropping from 0.91 to −0.04 after permutation while Rank-PMI stays 0.69, paired with Xue et al. 2026 AUROC comparisons](../assets/animations/rank-pmi-vs-regulation.png)

</iframe>

Shuffling gene counts across cells within the same cell type separates marginal co-occurrence from cell-by-cell regulatory co-variation. In the simulated twelve-cell matrix, permuting *IFNG* across T cells destroys its quantitative correlation with *TBX21* (*r* = 0.91 to −0.04), whereas the continued presence of both transcripts inside T-cell rank lists leaves Rank-PMI fixed at 0.69. Across controlled benchmarks, rank-only transformers align closely with Rank-PMI both before (0.53) and after (0.48) permutation while attaining 0.51–0.54 AUROC on simulated regulatory networks compared with 0.67 for PCA and 0.71 for a variational autoencoder ([Xue et al. 2026](https://doi.org/10.64898/2026.12.16.774671), preprint).

### Within-Species Linear and Tabular Baselines

Across donor-disjoint human atlases, classical and tabular models remain strong baselines. On the 22.2M-cell human CELLxGENE census (5,052 donors, 56 tissues, 164 cell types), supervised **scTab** led ontology-corrected macro-F1 at 0.830 (0.8295), ahead of XGBoost (0.813), MLP (0.797), linear logistic regression (0.785), CIForm (0.766), fine-tuned scGPT (0.749), CellTypist (0.730), and zero-shot scGPT (0.730; **Figure 19-19a**), though cross-assay transfer dropped near 0.4 ([Fischer et al. 2024](https://doi.org/10.1038/s41467-024-51059-5)). Across five human cohorts (12,000–483,000 cells), frozen Geneformer (ASW 0.38–0.52) and scGPT (median 0.53) trailed 2,000 HVGs, Harmony, and scVI (median 0.54), with Geneformer holding higher batch variance than raw counts and 33M scGPT-human trailing tissue-matched 10.3M scGPT-blood ([Kedzierska et al. 2025](https://doi.org/10.1186/s13059-025-03574-x)). On smaller cohorts, L1 logistic regression beat scBERT on Zheng68K (0.811 versus 0.766) and scGPT on Tumor Myeloid (0.683 versus 0.627); on Pancreas, accuracy favored L1 logistic regression (0.973 versus 0.965) whereas F1 favored scGPT (0.748 versus 0.718); under Multiple Sclerosis disease shift, fine-tuned scGPT led both accuracy (0.859 versus 0.812) and F1 (0.720 versus 0.642; **Figure 19-19b**; [Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint).

![Eight bars of F1 from 0.830 to 0.730, and pairs of bars for logistic regression and scGPT in two data sets](../assets/figures/ch19_fig19_simple_models_still_lead.png)

**Figure 19-19. Simpler models are still hard to beat.** (a) Macro-F1 for cell types of new donors, after training on a census of 22.2 million cells. Methods without this kind of pretraining are teal, and scGPT is navy (paler when used as is, without tuning). Data from [Fischer et al. 2024](https://doi.org/10.1038/s41467-024-51059-5). (b) The better method depends on the data and the measure. In the pancreas, logistic regression has the higher accuracy (Acc.) and scGPT the higher F1. In multiple sclerosis (MS), where the test cells come from patients, scGPT leads on both. Data from [Boiarsky et al. 2023](https://doi.org/10.1101/2023.10.19.563100), preprint.

Responsible deployment therefore starts with donor-disjoint PCA, Harmony, scVI, L1 logistic regression, XGBoost, and scTab evaluated by quantitative silhouette and batch-mixing scores rather than UMAP visuals alone. Observational masked-prediction metrics never replace interventional evidence (Chapters 21 and 22). Canonical marker checks serve as necessary screens rather than guarantees of biological validity, cross-model agreement on candidate sub-states can reflect shared batch confounding until confirmed by orthogonal assays, and European genetic ancestry skew in public corpora requires multi-ancestry external validation before clinical translation.

---

## Worked Tokenization Comparison and Bridge to Biological Context

Consider a simulated regulatory T cell with 10,000 UMIs across all genes. Raw counts then equal counts per 10,000 (`CP10k`). Focus on six genes and use illustrative corpus medians. The counts and medians are *ACTB* (240 UMIs, corpus median 200.0 `CP10k`), *B2M* (162, median 180.0), *CD3D* (36, median 12.0), *IL2RA* (18, median 4.0), *STAT5B* (10, median 5.0), and *FOXP3* (3, median 0.5). Raw ranking puts housekeeping genes first: `ACTB (240) > B2M (162) > CD3D (36) > IL2RA (18) > STAT5B (10) > FOXP3 (3)`. Corpus-median rank encoding (Geneformer) divides by each median to yield `6.00` (*FOXP3*), `4.50` (*IL2RA*), `3.00` (*CD3D*), `2.00` (*STAT5B*), `1.20` (*ACTB*), and `0.90` (*B2M*), inverting order to `FOXP3 > IL2RA > CD3D > STAT5B > ACTB > B2M`. For a simplified example of 7-level equal-mass binning restricted to these genes (bin 0 for undetected plus 6 non-zero quantile bins 1–6), ascending magnitude gives `FOXP3 = 1`, `STAT5B = 2`, `IL2RA = 3`, `CD3D = 4`, `B2M = 5`, and `ACTB = 6`, relying on `F_G` identity embeddings rather than rank inversion.

Now keep each UMI independently with probability `p = 0.5`. We expect to retain 50% of the UMIs, or 5,000 on average. All three *FOXP3* molecules are missed with probability `(0.5)³ = 0.125` (12.5%). Consider one draw that retains exactly 5,000 UMIs. If *FOXP3* drops to 0 while abundant genes sample near half—*ACTB* = 118 (`236 CP10k`), *B2M* = 83 (`166`), *CD3D* = 17 (`34`), *IL2RA* = 9 (`18`), *STAT5B* = 5 (`10`)—Geneformer drops *FOXP3* and reorders the five remaining genes to `IL2RA (4.50) > CD3D (2.83) > STAT5B (2.00) > ACTB (1.18) > B2M (0.92)` (**Figure 19-20**), equal-mass binning drops *FOXP3* to bin 0, and scFoundation's `RDA` tags `S = 5,000` with `T = 10,000` so its decoder estimates *FOXP3* from co-expressed *IL2RA*, *CD3D*, and *STAT5B* within observational noise limits.

![Three lists of genes joined by bands; FOXP3 rises from last to first and is then lost](../assets/figures/ch19_fig20_six_genes_after_halving.png)

**Figure 19-20. The top gene of the list can be the first one lost.** Six genes of the example cell. Division by the corpus median moves *FOXP3* from the last rank to the first. The cell has only three molecules of it. When half of all molecules are lost, all three are missed with a probability of 12.5%. Then *FOXP3* leaves the list, and every other gene moves up by one.

Single-species dissociated mRNA still omits homologous proteins outside human vocabularies, *cis*-regulatory DNA sequence and open chromatin, 20–60 μm physical tissue neighborhoods, and paired protein or histology measurements. Chapter 20 examines how protein-anchored cross-species embeddings, biological priors, spatial graphs, and multimodal fusion cross those boundaries and where fusion delivers genuine synergy.
