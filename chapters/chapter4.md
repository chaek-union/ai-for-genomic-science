# Chapter 4: Neural Network Architectures

Three photographers stand before the same mountain valley at golden hour. The first uses a macro lens, pressed close to a wildflower in the foreground to resolve every vein on a petal, the texture of a stamen, and the arc of a dew drop. The second raises a telephoto lens toward the ridge, tracking a flock of geese flying south across the horizon while leaving the foreground flower out of frame. The third mounts a fisheye lens, pulling back until mountain, meadow, birds, flower, and sky compress into one wide field of view. Standing in the same spot, each photographer comes back with a distinct image because each lens matches a different spatial scale and question. Genomic data imposes the same choice. An 8-nucleotide transcription factor binding motif inside a 200-base-pair regulatory sequence calls for a local detector; a gene expression time course across T-cell activation calls for sequential memory tracking how each time point depends on prior states; and enhancer-promoter contacts spanning half a megabase call for a global view capable of connecting distant loci directly. Selecting a neural network architecture means matching the inductive bias of the model—convolutional, recurrent, attention-based, or state-space—to the physical structure of the biological sequence or signal.

---

## Learning Objectives

By the end of this chapter, you will be able to:

- Explain why spatial motifs, time-series trajectories, and megabase-scale regulatory interactions demand specialized neural architectures.
- Trace how convolutional filters, weight sharing, and max pooling detect position-independent motifs in DNA sequences.
- Describe how recurrent hidden states process sequential trajectories and how LSTM gates prevent vanishing gradients across hundreds of bases.
- Explain query-key-value self-attention and how Transformers integrate long-range enhancer-promoter dependencies.
- Compare modern 2023–2026 U-Net hybrids (Borzoi, AlphaGenome), linear-time state-space and long-convolution models (Mamba, HyenaDNA, Caduceus, Evo 2), and multimodal genomic transformers to select an appropriate architecture for a biological problem.

---

## The Biological Challenge

Biological measurements exhibit three structural regimes that break naive fully-connected layers. First, regulatory DNA, RNA, and proteins contain local spatial patterns—transcription factor binding sites, splice motifs, and structural domains—whose biological meaning stays invariant when shifted along a sequence, whereas a fully-connected layer assigns separate weights to every coordinate and loses spatial locality. Second, longitudinal gene expression, intracellular signaling pathways, and differentiation trajectories depend on temporal ordering, where expression at time `t` depends on events at `t − 1`, `t − 2`, and earlier. Third, gene regulation operates over long genomic distances: distal enhancers activate promoters tens to hundreds of kilobases away, alternative splicing integrates *cis*-elements separated by long introns, and 3D chromatin loops bring distant loci into physical proximity. Feeding a one-hot encoded 1,000-bp DNA window (`4,000` values) directly into a dense hidden layer explodes parameter counts into the millions, ignores positional adjacency and sequence order, and encourages memorizing fixed training coordinates while failing to learn reusable biological features. Specialized architectures bake sequence geometry directly into the model.

---

## Convolutional Neural Networks (CNNs) for Local Patterns

> *Biological analogy:* A convolutional layer scans DNA the way a pathologist scans a histology slide field by field—carrying the same pattern detector across the entire sample regardless of where a feature sits.

### Weight Sharing and Reusable Motif Detectors

A binding motif such as `GATAAG` can function whether it occurs at position 10, position 150, or position 800 of a regulatory element. A convolutional neural network (CNN) learns a compact matrix of weights—a *filter* or *kernel*—and slides that identical filter across every position in the sequence (Figure 4-1(a)). This *weight sharing* cuts parameter count by orders of magnitude while letting a motif learned at one locus be recognized anywhere else in the genome.

### Convolution Mechanics

For one-hot encoded DNA, an 8-bp convolutional filter holds an `8 × 4` table of learnable weights (one weight for each base `A`, `C`, `G`, `T` at each of the eight columns) plus a scalar bias `b`. At position 1 of the sequence `ATCGATAAGCCGTAGATAAGTCAC`, the filter sits over `ATCGATAA`, sums the eight weights picked by those bases, adds the bias (`−2.0`), and passes the result through ReLU (`max(0, score)`). Sliding one base at a time to position 2 (`TCGATAAG`), position 3 (`CGATAAGC`), position 4 (`GATAAGCC`), position 5 (`ATAAGCCG`), and onward produces a 1D *feature map* recording one activation score per starting coordinate:

| Filter start position | 8-bp DNA window | Activated feature-map score |
|-----------------------|-----------------|-----------------------------|
| 1 | `ATCGATAA` | `0.0` |
| 2 | `TCGATAAG` | `0.0` |
| 3 | `CGATAAGC` | `0.0` |
| 4 | `GATAAGCC` | `8.5` |
| 5 | `ATAAGCCG` | `0.0` |
| 6 | `TAAGCCGT` | `0.0` |

Because shifting the 8-bp filter by even one base from position 4 (`GATAAGCC`) to position 5 (`ATAAGCCG`) misaligns the core motif across the filter columns, the score drops straight from `8.5` at position 4 to `0.0` at position 5 after ReLU. When the same filter reaches a second copy of `GATAAG` at position 15 (`GATAAGTC`), the score jumps again to `8.6` using the exact same weights.

<iframe src="../assets/animations/motif-filter.html" title="One filter scans DNA and finds GATAAG" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![One filter scans DNA and finds GATAAG](../assets/animations/motif-filter.png)

</iframe>

One filter with 8 columns moves along 24 bases, and the first 14 are the sequence above. In each column, the DNA base picks one weight. The eight weights are added, the bias (`−2.0`) is added, and ReLU turns a negative result into 0. The score rises only when the filter starts at positions 4 and 15, where `GATAAG` begins. The same weights find both copies. The weights are an example, and the scores are computed from them.

### GATA Motif Detection Example

Indexing the first 12 bases explicitly shows the exact coordinates of the 6-nucleotide motif (`GATAAG` spans positions 4–9):

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|----------|---|---|---|---|---|---|---|---|---|----|----|----|
| Base | `A` | `T` | `C` | `G` | `A` | `T` | `A` | `A` | `G` | `C` | `C` | `G` |
| Motif | — | — | — | `G` | `A` | `T` | `A` | `A` | `G` | — | — | — |

When the 8-bp filter begins at position 4 (covering `GATAAGCC`), its six motif columns all select positive weights and sum to `10.5`; adding the bias `−2.0` yields an activated score of `8.5`, whereas surrounding non-matching alignments fall below zero and clip to `0.0` under ReLU. During training on labeled ChIP-seq or ATAC-seq data, backpropagation learns these filter matrices automatically from sequence without requiring known position weight matrices beforehand.

### Multiple Filters, Max Pooling, and Hierarchical Layers

Practical genomic CNNs run dozens or hundreds of filters in parallel within a single convolutional layer—allowing separate filters to specialize in `GATA`, `TATA`, `CCAAT`, `CTCF`, or CpG-rich patterns and generating one feature map per filter. Immediately after convolution and ReLU, *max pooling* summarizes local windows by retaining only the maximum activation within each bin, shortening the sequence representation and adding tolerance to small positional shifts: pooling `[0.0, 0.0, 0.0, 8.5, 0.0, 0.0]` with window size `2` yields `[0.0, 8.5, 0.0]`. Stacking multiple convolutional and pooling layers composes local motifs into higher-order syntax: Layer 1 filters match individual motifs, Layer 2 filters combine nearby motifs and spacing constraints (such as `GATA` paired with `CCAAT`), and deeper layers summarize full *cis*-regulatory modules while widening the effective sequence window seen by each neuron.

### Standard Genomic CNN Blueprint

A typical two-layer 1D genomic CNN transforms a `1,000 × 4` one-hot DNA window through two convolution-plus-pooling blocks into a flattened feature vector feeding a dense prediction head. In Layer 1 with 128 filters of kernel width `8`, each filter uses `8 × 4 = 32` weights plus 1 bias, totaling `8 × 4 × 128 = 4,096` weights and 128 biases (`4,224` parameters) reused across all 1,000 positions—a tiny fraction of the `512,128` parameters a naive dense layer of 128 units over 4,000 inputs would demand. Inspect how changing filter count, kernel width, and pooling window reshapes every tensor and receptive field in the interactive architecture explorer below.

<iframe src="../assets/interactive/ch04-cnn-pipeline.html" title="Interactive 1,000-bp genomic 1D CNN architecture explorer" loading="lazy" style="display:block;width:100%;height:501px;margin:1.5em 0 1em;border:0">

![Interactive 1D CNN layer pipeline showing tensor shapes, Conv1 shared parameter count, and receptive field growth](../assets/interactive/ch04-cnn-pipeline.png)

</iframe>

Click any block from `One-Hot DNA` to `Pool(2) → FC` and adjust filters, kernel width, or pooling window to see how weight sharing cuts Layer 1 parameters by more than 100-fold while progressively widening the receptive field.

> *Optional: The Math*
>
> At sequence coordinate `i`, a 1D convolution with kernel width `K` computes:
>
> `y(i) = ReLU( Σⱼ₌₀..ₖ₋₁ w(j) · x(i + j) + b )`
>
> where `w(j)` is the learned four-element base-weight vector at filter column `j`, `x(i + j)` is the one-hot nucleotide vector at position `i + j`, and `b` is the shared bias term.

### DeepSEA as a Genomic CNN

DeepSEA demonstrated that a multi-layer CNN can predict chromatin features directly from 1,000-bp DNA windows (scoring the central 200-bp bin) and score the regulatory impact of non-coding variants *in silico* ([Zhou & Troyanskaya 2015, Nature Methods](https://doi.org/10.1038/nmeth.3547)). Trained on public functional-genomics consortia, DeepSEA predicts 919 chromatin profiles simultaneously: 690 transcription factor binding profiles (covering 160 transcription factors), 125 DNase I hypersensitive site (DHS) profiles, and 104 histone modification profiles.

> *Major public epigenome consortia powering genomic sequence models*
>
> ENCODE (Encyclopedia of DNA Elements) catalogs functional elements across human cell lines and tissues with >10,000 ChIP-seq, DNase-seq, ATAC-seq, and RNA-seq assays. Roadmap Epigenomics mapped 111 reference human epigenomes focusing on DNA methylation, histone marks, and tissue-specific chromatin states ([Roadmap Epigenomics Consortium 2015, Nature](https://doi.org/10.1038/nature14248)). FANTOM mapped genome-wide transcription start sites and enhancers via Cap Analysis of Gene Expression (CAGE) across 975 human and 399 mouse samples ([FANTOM Consortium 2014, Nature](https://doi.org/10.1038/nature13182)).

### Suitability and Limitations of CNNs

CNNs excel on DNA, RNA, and protein motif detection, ChIP-seq peak prediction, splicing classification, and cellular microscopy images whenever local spatial structure dominates. Standard fixed-kernel CNNs struggle with variable-length time series where global temporal history governs output, with long-range regulatory interactions spanning tens of kilobases (unless extended with dilated convolutions or attention), and with very small training datasets prone to overfitting.

---

## Recurrent Neural Networks (RNNs) for Sequential Data

> *Biological analogy:* An RNN reads a molecular sequence or time course one step at a time, updating an internal summary as each new observation arrives.

### Temporal Dependencies in Sequential Data

Suppose you want to predict a gene's expression at hour 24 from measurements collected at hours 0, 6, 12, and 18 (`[2.3, 4.1, 7.8, 6.2]`, true target `5.5`). Hour 24 depends on the full trajectory—whether expression climbed steadily and then peaked and declined—not solely on hour 18. Standard fixed-window CNNs inspect static slices without maintaining an evolving state across arbitrary horizons.

### Hidden State and Recurrent State Updates

A recurrent neural network (RNN) carries an internal *hidden state* vector `h(t)` forward across time steps, combining the current input `x(t)` with the previous state `h(t − 1)` using the same shared weight matrices at every step. Walking through `[2.3, 4.1, 7.8, 6.2]`, the hidden state absorbs `2.3` at hour 0, records an upward trend at hour 6 (`2.3 → 4.1`), registers continued ascent at hour 12 (`2.3 → 4.1 → 7.8`), and notes the peak-and-decline turn at hour 18 (`7.8 → 6.2`), producing a forecast near `5.5` for hour 24. Conceptually, updating `h(t)` with each incoming measurement mirrors sequential Bayesian updating from Chapter 2. Step through this unrolled four-point trajectory below and compare memory retention in a vanilla RNN versus an LSTM cell.

<iframe src="../assets/interactive/ch04-rnn-unrolling.html" title="Interactive RNN hidden-state unrolling and long-range memory decay explorer" loading="lazy" style="display:block;width:100%;height:565px;margin:1.5em 0 1em;border:0">

![Interactive unrolled RNN tracking gene expression at 0, 6, 12, and 18 hours with RNN versus LSTM memory decay metrics](../assets/interactive/ch04-rnn-unrolling.png)

</iframe>

Move the time-step slider from `t = 1` through `t = 4` to watch shared weights update `h(t)` across the rise-peak-decline curve, then toggle between `Vanilla RNN` and `LSTM Cell` to see why per-step decay (`0.8²⁰ = 1.2%`) erases long-range sequence memory unless gated.

> *Optional: The Math*
>
> At each step `t`, a vanilla RNN updates its hidden state and output via:
>
> `h(t) = tanh( W_x · x(t) + W_h · h(t − 1) + b )`
> `output(t) = W_o · h(t)`
>
> where `W_x`, `W_h`, and `W_o` are shared across all time steps.

### Vanishing Gradients Across Sequence Steps

Repeated multiplication by the same recurrent weight matrix and `tanh` derivatives causes gradients propagated backward through time to decay exponentially—the *vanishing gradient problem*. In practice, basic RNNs retain usable signal over only roughly 10 to 20 steps, making them unable to link splice sites hundreds of nucleotides apart or multi-stage cell differentiation cues across long trajectories.

---

## Long Short-Term Memory (LSTM) Networks

> *Biological analogy:* An LSTM acts like immunological memory, retaining critical early antigen cues across many rounds of division while ignoring irrelevant background noise.

### Gated Memory Control in LSTMs

Long short-term memory (LSTM) networks resolve short-range forgetting by separating fast-changing active output (*hidden state* `h`) from a protected long-term memory track (*cell state* `C`) regulated by three learned sigmoid gates between `0` and `1` (Figure 4-1(b)):

- The *forget gate* `f(t)` decides how much of the existing cell state to retain (`1` keeps memory intact; `0` erases it).
- The *input gate* `i(t)` controls whether the current base or time point writes new information into the cell state (`0` blocks irrelevant inputs; `1` stores important events).
- The *output gate* `o(t)` selects which stored cell-state signals feed into the active hidden state at step `t`.

> *Optional: The Math*
>
> Given previous hidden state `h(t − 1)` and input `x(t)`, the three gates and cell state update via:
>
> ```
> f(t) = σ( W_f · [h(t − 1), x(t)] + b_f )
> i(t) = σ( W_i · [h(t − 1), x(t)] + b_i )
> o(t) = σ( W_o · [h(t − 1), x(t)] + b_o )
> C(t) = f(t) ⊙ C(t − 1) + i(t) ⊙ tanh( W_c · [h(t − 1), x(t)] + b_c )
> ```
>
> where `σ` is the sigmoid function and `⊙` denotes element-wise multiplication.

### Intron-Spanning Splice Donor Memory

Consider scanning a pre-mRNA transcript to pair a 5′ splice donor (`GT`) at position 100 with a 3′ splice acceptor (`AG`) at position 530 across a 430-nucleotide intron:

- Positions 1–99 (exon): cell state records exonic context; output predicts non-splice.
- Position 100 (`GT` donor): input gate opens (`input ≈ 1.0`) to write the `GT` donor signature into the cell state; output predicts a donor site.
- Positions 101–529 (intron): input gate closes (`input ≈ 0`) so uninformative intronic nucleotides do not overwrite memory, while the forget gate stays near 1 (`forget ≈ 0.999`). Across 430 bases, retaining `0.999` per step preserves `0.999⁴³⁰ ≈ 65%` of the stored `GT` signal (by contrast, a vanilla RNN decaying by `0.8` per base retains `0.8²⁰ ≈ 1.2%` after just 20 bases and effectively zero across 430 bases).
- Position 530 (`AG` acceptor): cell state still holds ~65% of the `GT` donor cue from 430 nucleotides upstream; opening the input and output gates pairs `AG` with the remembered `GT` to call a functional splice acceptor.

### Gradient Flow Through the Cell State

Because the cell state updates additively (`f(t) ⊙ C(t − 1) + ...`), when `f(t)` stays close to 1, backpropagated error signals travel backward from position 530 to position 100 along a nearly unimpeded path without shrinking to zero.

<iframe src="../assets/animations/memory-gates.html" title="An RNN forgets the GT donor and an LSTM keeps it" loading="lazy" style="display:block;width:100%;height:599px;margin:1.5em 0 1em;border:0">

![An RNN forgets the GT donor and an LSTM keeps it](../assets/animations/memory-gates.png)

</iframe>

Both networks read the same gene, from the GT donor at position 100 to the AG acceptor at position 530. The height of a letter shows how much of that base is left in memory. The RNN multiplies its whole memory by 0.8 at every base, so GT is gone after about 20 bases. The LSTM closes its input gate through the intron and keeps its forget gate at 0.999, so 65% of GT remains when AG arrives. During training, the error signal shrinks by the same factors on its way back from AG. It reaches GT only in the LSTM. The sequence is simulated, and the values are examples.

### Dilated Convolutional Alternative: SpliceAI

Long-range splicing prediction does not require recurrence alone. SpliceAI ([Jaganathan et al. 2019, Cell](https://doi.org/10.1016/j.cell.2018.12.015)) predicts single-nucleotide (1 bp) splice donor and acceptor probabilities using 32 deep residual convolutional layers with progressively dilated kernels that expand its receptive field to 10,000 nucleotides (10 kb) of flanking sequence. By capturing distant exonic and intronic splicing enhancers in parallel across 10 kb, SpliceAI identifies cryptic splicing mutations lying far outside the canonical `GT–AG` dinucleotides.

### Bidirectional LSTMs and Architectural Trade-Offs

Many molecular sequences depend on both upstream and downstream context—for instance, predicting an amino acid's secondary structure depends on residues on both sides. A bidirectional LSTM runs one recurrent pass left-to-right and a second pass right-to-left, concatenating both hidden states at every position. RNNs and LSTMs fit sequential time series, variable-length trajectories, and medium-range sequences up to several hundred steps, yet their strictly serial step-by-step computation limits GPU parallelization and still degrades over multi-kilobase spans.

---

## Transformers and Self-Attention

> *Biological analogy:* Self-attention behaves like a regulatory complex surveying all accessible chromatin regions simultaneously, connecting a distal enhancer 50 kb away as directly as a neighboring motif 500 bp away.

### Limitations of Serial Recurrence

Even gated LSTMs encounter three structural constraints on genome-scale inputs: processing 1,000 positions demands 1,000 serial steps that leave parallel GPU hardware under-used; memory still dilutes across thousands of nucleotides; and recurrent hidden states mix past signals into a single vector without explicit pairwise relevance weights between distant loci. Transformers remove recurrence altogether through *self-attention* (Figure 4-1(c)).

### Query-Key-Value Attention Computation

Self-attention lets every position attend to all other positions simultaneously and compute normalized relevance weights summing to `1.0`. Consider a promoter at position 800, an active enhancer with a `GATA` site at position 500, and a coding exon at position 300. Each position emits a *Key* advertising its features ("enhancer with GATA motif" at position 500; "coding sequence" at position 300), a *Query* stating what regulatory context it seeks ("active enhancers" at position 800), and a *Value* carrying its content vector. Comparing position 800's query against every key via scaled dot products and applying `softmax` produces normalized attention weights—for example, `0.70` (70%) on position 500, `0.05` (5%) on position 300, and `0.25` (25%) distributed across remaining coordinates—so position 800 aggregates `0.70` of its updated representation directly from the distal enhancer at position 500 without traversing positions 501–799 sequentially.

> *Optional: The Math*
>
> Given Query (`Q`), Key (`K`), and Value (`V`) matrices with per-head dimension `d`:
>
> ```
> score(Q, K) = Q Kᵀ / √d
> α           = softmax(score)     (weights across all keys sum to 1.0)
> output      = α V
> ```
>
> Dividing by `√d` keeps dot products well scaled so `softmax` gradients do not saturate.

Compare how a 1D CNN, a dilated CNN, an RNN, an LSTM, a Transformer, and a selective state-space model each attend across this exact 1,000-bp locus in the interactive receptive-field explorer below.

<iframe src="../assets/interactive/ch04-receptive-field.html" title="Interactive receptive field and self-attention span explorer across genomic architectures" loading="lazy" style="display:block;width:100%;height:592px;margin:1.5em 0 1em;border:0">

![Interactive genomic locus comparing receptive field and attention span across CNN, Dilated CNN, RNN, LSTM, Transformer, and Selective SSM](../assets/interactive/ch04-receptive-field.png)

</iframe>

With the query parked at the 800-bp promoter, switch across all six architecture families to contrast local CNN windows, sparse dilated spans, decaying serial recurrence, normalized `0.70 / 0.05 / 0.25` Transformer self-attention, and linear-time selective state-space retention.

### Attention Visualization and Multi-Head Attention

Inspecting learned attention weights reveals which distal coordinates contribute most strongly to a locus—such as observing a `0.70` weight from the promoter at position 800 onto the enhancer at position 500 (with all weights across the window summing to `1.0`). Because regulatory DNA encodes multiple simultaneous relationships—enhancer-promoter pairing, transcription factor co-binding, splice-site pairing, and chromatin loop anchors—Transformers deploy *multi-head attention*, running several independent query-key-value heads in parallel so each head can specialize in a distinct genomic dependency while training fully in parallel on GPUs.

### Enformer as a Genomic Transformer

Enformer paired convolutional downsampling with Transformer self-attention to predict regulatory activity across long genomic spans ([Avsec et al. 2021, Nature Methods](https://doi.org/10.1038/s41592-021-01252-x)). Taking 196,608 bp (~197 kb) of DNA sequence, Enformer compresses the sequence via convolutional blocks, propagates long-range interactions through Transformer layers (achieving a receptive field up to roughly 100 kb from a transcription start site), and predicts 896 bins at 128-bp resolution spanning the central 114,688 bp across 5,313 human and 1,643 mouse functional genomic tracks—covering CAGE gene expression, DNase/ATAC chromatin accessibility, transcription factor binding, and histone modifications. By attending to distal enhancers tens of kilobases away, Enformer improved enhancer-gene prioritization in agreement with CRISPRi and chromatin contact benchmarks, though attention weights remain computational hypotheses that still require direct physical 3D contact validation.

Subsequent evaluations exposed an important boundary for sequence-to-expression Transformers. Although Enformer accurately ranks expression differences across distinct genes (Spearman `0.57` on reference sequences and `0.55` on personalized genomes), its correlation across different human individuals for the same gene centers near zero and frequently predicts the wrong direction of effect ([Huang et al. 2023, Nature Genetics](https://doi.org/10.1038/s41588-023-01574-w)). Training primarily on single reference genomes with limited variation per locus leaves models strong at cross-gene regulatory grammar yet weak on subtle personal-genome expression quantitative trait locus (eQTL) effects.

### Suitability and Limitations of Transformers

Transformers excel on long genomic windows with distal dependencies (kilobases to hundreds of kilobases) when large training corpora and substantial GPU compute are available. Because standard all-pairs self-attention grows quadratically (`O(L²)`) in memory and runtime with sequence length `L`, pure token-level Transformers become prohibitive at single-nucleotide resolution over megabase windows and are overly data-hungry on small datasets (<10,000 examples) or short local motif tasks where CNNs suffice.

---

## Multi-Resolution Hybrids and Sub-Quadratic Architectures (2023–2026)

Since 2021, genomic deep learning has moved beyond Enformer along three complementary architectural directions—summarized schematically in Figure 4-1(d) and examined in depth in Parts 3 and 4.

### U-Net and Transformer Multi-Resolution Hybrids

Enformer's 128-bp output bins blur base-resolution events such as splice junctions and narrow transcription factor footprints. Borzoi addressed this limit by combining Enformer-style convolutional downsampling and 8 Transformer attention blocks with a U-Net upsampling decoder and skip connections, expanding input context to 524 kb at 32-bp resolution to predict cell-type-specific RNA-seq coverage directly from DNA (held-out gene-level Pearson `R = 0.87`; [Linder et al. 2025, Nature Genetics](https://doi.org/10.1038/s41588-024-02053-6)). AlphaGenome pushed this U-Net-plus-Transformer design to single-base resolution across 1 Mb (capturing 99%, or 465 of 471, validated enhancer-gene pairs): a convolutional U-Net encoder feeds a 128-bp Transformer tower paired with 2D chromatin-contact representations, and a U-Net decoder restores 1-bp predictions across 5,930 human and 1,128 mouse tracks spanning 11 functional modalities, achieving top accuracy on 22 of 24 track tasks and 25 of 26 variant-effect benchmarks (+14.7% over Borzoi on cell-type-specific expression log fold-change and +25.5% on eQTL sign accuracy; [Avsec et al. 2026, Nature](https://doi.org/10.1038/s41586-025-10014-0)).

### Sub-Quadratic Long-Context Models: State Spaces and Long Convolutions

To read 1 million single-nucleotide tokens directly without the quadratic `O(L²)` cost of dense self-attention, newer sequence backbones replace or interleave attention with linear-time or sub-quadratic operators. Mamba introduced selective state-space models (SSMs) whose input-dependent parameters (`Δ, B, C`) generalize recurrent gating while scaling linearly (`O(L)`) to 1-million-token DNA contexts ([Gu & Dao 2023, arXiv](https://doi.org/10.48550/arxiv.2312.00752)). HyenaDNA used implicit long convolutions to reach 1 million single-nucleotide tokens, running 160× faster than a Transformer at that context length ([Nguyen et al. 2023, NeurIPS](https://doi.org/10.52202/075280-1872)). Caduceus extended Mamba into bidirectional selective state-space layers (BiMamba / MambaDNA, scaling up to 131 kb single-nucleotide context) built with explicit reverse-complement equivariance so double-stranded DNA symmetry is guaranteed by the architecture itself ([Schiff et al. 2024, ICML](https://arxiv.org/abs/2403.03234)). Combining local convolutional hybrids with sparse attention at genome scale, Evo (7B StripedHyena, 131 kb single-nucleotide context; [Nguyen et al. 2024, Science](https://doi.org/10.1126/science.ado9336)) and Evo 2 (7B and 40B StripedHyena 2 models pretrained on 9 trillion base pairs across all domains of life with 1-million-token context, running up to 3× faster than optimized Transformers at 40B/1M scale; [Brixi et al. 2026, Nature](https://doi.org/10.1038/s41586-026-10176-5)) demonstrated whole-genome sequence modeling and generative design.

### Multimodal Genomic Foundation Models

A third wave fuses DNA sequence with transcriptomics, epigenomics, histology imaging, and biomedical text. A recent survey cataloged 91 genomic transformers—41 unimodal and 50 multimodal spanning extended-unimodal, joint multi-omics, and omics-plus-imaging or text tiers ([Khan et al. 2025, Nature Methods](https://doi.org/10.1038/s41592-025-02918-6))—while community frameworks position multimodal foundation models inside iterative lab-in-the-loop discovery cycles connecting sequence, cellular state, and perturbation outcomes ([Cui et al. 2025, Nature](https://doi.org/10.1038/s41586-025-08710-y)).

![Structural blueprints comparing CNN, bidirectional LSTM, Transformer, and multi-resolution hybrid genomic architectures](../assets/figures/chapter4_figure1_architecture_blueprints.png)

**Figure 4-1. Structural comparison of four genomic deep-learning architectures.** (a) 1D convolutional neural network scanning an 8-bp shared kernel (`GATAAGCC`) across DNA (`ATCGATAAGCCG`) followed by max pooling to produce local motif feature maps (`O(L·k)`). (b) Bidirectional LSTM linking 5′ donor and 3′ acceptor signals across an intron through forward/reverse hidden states and a gated cell-state highway (`O(L)` serial). (c) Transformer self-attention computing normalized pairwise weights (`0.70` enhancer–promoter, `0.05` coding–promoter, `0.25` background; exact sum `1.00`) across distal regulatory elements (`O(L²)`). (d) Modern 131 kb–1 Mb multi-resolution U-Net + Transformer hybrids (Borzoi, AlphaGenome) and sub-quadratic Selective SSM (Mamba, Caduceus) and long-convolution Hyena (HyenaDNA, Evo, Evo 2) backbones.

---

## Architecture Selection for Biological Tasks

### Decision Criteria

Matching an architecture to a biological problem depends on four properties: data geometry (local sequence motifs favor CNNs, temporal ordering favors RNNs/LSTMs, distal pairwise dependencies favor Transformers, megabase single-base context favors U-Net hybrids or SSM/long-convolution models, and unstructured tabular features favor fully-connected layers or tree ensembles), interaction range (<50 bp vs 50–500 steps vs 10 kb–1 Mb; Figure 4-2), training sample size (compact CNNs or LSTMs generalize better below ~10,000 examples, whereas Transformers demand large corpora), and interpretability needs (motif filters and simplex-corrected saliency for CNNs; attention maps and perturbation probes for Transformers).

| Genomic task | Recommended architecture | Primary rationale |
|--------------|--------------------------|-------------------|
| Transcription factor motif discovery (<1 kb) | 1D CNN | Local translation-invariant motif filters with shared weights |
| Splice-site prediction (10 kb span) | Dilated residual CNN (SpliceAI) or Bidirectional LSTM | Captures upstream and downstream splicing enhancers across introns |
| Cell-type classification from expression tables | Fully-connected MLP or tree ensemble | Tabular gene counts lack 1D spatial order |
| Gene expression time-course forecasting | LSTM | Sequential memory across ordered time points |
| Distal enhancer-promoter regulation (100 kb–1 Mb) | CNN + Transformer / U-Net hybrid (Enformer, Borzoi, AlphaGenome) | Compresses local motifs via CNNs, links distal elements via attention, restores high resolution via skip connections |
| Single-nucleotide whole-genome modeling (1 Mb) | Selective SSM / Hyena hybrid (Mamba, Caduceus, Evo 2) | Sub-quadratic scaling with optional reverse-complement equivariance |
| Cellular microscopy segmentation | 2D CNN (U-Net) | Multi-scale spatial image hierarchies |
| Protein residue contact and macromolecular modeling | Attention / Pairformer + Diffusion (AlphaFold 2/3) | All-pairs long-range 3D geometric interactions |

![Input context length versus output resolution across ten genomic sequence models from 2015 to 2026](../assets/figures/chapter4_figure2_context_resolution.png)

**Figure 4-2. Quantitative landscape of input context length versus output resolution across ten genomic sequence models (2015–2026).** Models are plotted at exact log-scale coordinates without jitter (co-located models at `131 kb, 1 bp` and `1 Mb, 1 bp` are distinguished by concentric architecture-family markers and direct leader lines) against regulatory regimes spanning `<1 kb` local motifs, `10 kb` intronic splice flanks, and `100 kb–1 Mb` enhancer–promoter spans (where 99%, or 465/471, of experimentally validated enhancer–promoter pairs reside).

### Hybrid Architectures and Parsimony

Hybrid designs dominate modern genomics because each module solves a distinct scale bottleneck: convolutional stems extract local motifs and downsample sequence length so quadratic attention becomes tractable across 197 kb to 1 Mb, while U-Net skip connections or selective state-space layers recover single-nucleotide precision (Figure 4-2). In practice, starting with a compact baseline CNN or LSTM before scaling to a Transformer or hybrid model avoids overfitting and unnecessary compute cost whenever local context suffices.

---

## Key Takeaways

- Architectural choice encodes inductive bias about biological structure, matching model receptive fields to local motifs, sequential trajectories, or megabase regulatory spans (Figure 4-1).
- Convolutional layers share compact filter weights across coordinates to detect motifs efficiently (DeepSEA: 919 chromatin profiles across 690 TF, 125 DHS, and 104 histone tracks), while dilated residual CNNs (SpliceAI: 32 layers across 10 kb) and gated LSTMs (`forget ≈ 0.999` across a 430-nt intron) bridge medium-range spans where vanilla RNNs suffer vanishing gradients.
- Transformers replace serial processing with parallel query-key-value self-attention summing to `1.0`, enabling Enformer (196,608 bp, 5,313 human and 1,643 mouse tracks) to link distal enhancers across ~100 kb—though cross-individual personal-genome variation remains challenging.
- Modern 2023–2026 designs combine convolutional encoders, attention, and skip connections (Borzoi at 524 kb / 32 bp; AlphaGenome at 1 Mb / 1 bp) or deploy linear-time selective state-space and long-convolution operators (Mamba, HyenaDNA, Caduceus, Evo, Evo 2) to scale to 1 Mb at single-nucleotide resolution (Figure 4-2).

---

## Key Terms

| Term | Definition |
|------|------------|
| Convolutional neural network (CNN) | Architecture sliding shared local weight filters across sequences or images to detect position-independent patterns |
| Filter / Kernel | Small matrix of learnable weights scanned across an input sequence |
| Weight Sharing | Reusing identical filter parameters at every coordinate to preserve translation invariance and cut parameter count |
| Feature Map | Output vector recording filter activation scores across sequence positions |
| Max Pooling | Local downsampling retaining the strongest activation within each window |
| Dilated Convolution | Convolution spacing filter weights across gaps to expand receptive field without increasing parameters |
| Recurrent Neural Network (RNN) | Sequential network carrying an evolving hidden state across ordered steps |
| Long Short-Term Memory (LSTM) | Gated recurrent architecture using forget, input, and output gates to preserve long-range cell-state memory |
| Bidirectional LSTM | Paired forward and backward recurrent layers combining upstream and downstream sequence context |
| Self-Attention | Mechanism computing normalized pairwise relevance weights (`softmax(QKᵀ / √d)`) across all sequence positions simultaneously |
| Multi-Head Attention | Parallel attention heads learning distinct biological relationships simultaneously |
| U-Net Hybrid | Encoder-decoder architecture with skip connections combining wide global context with fine spatial resolution |
| Selective State-Space Model (SSM) | Input-gated linear-time sequence architecture (such as Mamba and Caduceus) avoiding quadratic attention cost |
| Receptive Field | Span of input sequence coordinates influencing a model's prediction at a target position |

---

## Discussion Questions

1. Which neural architecture best fits 500-bp enhancer classification driven by 8–15 bp motifs within 100-bp windows?

**Answer**: A 1D CNN is the best primary choice. The discriminative signals are short local motifs (8–15 bp) combined within 100-bp modules, which match the inductive bias of stacked convolutional layers and pooling directly. Weight sharing lets the CNN learn reusable motif filters with far fewer parameters and less training data than a Transformer while avoiding the serial training overhead of an LSTM.

2. Why is weight sharing essential for motif detection compared with learning separate position-specific filters?

**Answer**: Weight sharing applies the exact same motif filter at every sequence coordinate, guaranteeing translation invariance (a `GATAAG` site at position 4 or position 15 triggers the same detector) and slashing parameter count. If every coordinate learned its own independent filter, a 1,000-bp window would require 1,000× as many filter parameters, could not recognize a motif at a coordinate unseen during training, and would overfit training positions rapidly.

3. Give two biological examples that require long-term gated sequence memory.

**Answer**: Two concrete examples are pre-mRNA splicing—where pairing a 5′ donor (`GT`) with a 3′ acceptor (`AG`) requires retaining donor identity across introns hundreds of nucleotides long—and longitudinal cellular differentiation or immune activation time courses, where an early cytokine pulse or transcription factor induction shapes downstream gene expression hours or days later across many intermediate time points.

4. A genomic Transformer assigns strong attention between a promoter at position 1,000 and a locus at position 50,000. How should you interpret and validate that signal biologically?

**Answer**: Strong attention linking a promoter at position 1,000 to a locus 49 kb away suggests a candidate distal enhancer-promoter regulatory relationship (or a chromatin loop anchor mediating regulatory contact). Because attention weights are computational hypotheses that cannot by themselves prove physical contact or causation, validating the link requires perturbation and physical-contact assays—such as CRISPRi silencing or CRISPR deletion of the candidate enhancer at position 50,000 followed by RNA-seq or qRT-PCR of the target gene, alongside Hi-C, Micro-C, or Capture-C to test physical proximity.

5. Compare three candidate models—Model A (CNN: 95%, 2 hr), Model B (LSTM: 96%, 12 hr), and Model C (Transformer: 97%, 5 hr, 10× training data)—under limited data, limited compute, or peak-accuracy constraints.

**Answer**: (a) With limited training data, select Model A (CNN) or Model B (LSTM), because the Transformer requires 10× more data and would overfit severely; CNN is safest if samples are very scarce. (b) With limited compute time, select Model A (CNN, 2 hours, fastest turnaround and only 1–2 percentage points behind). (c) When abundant data and compute are available and peak accuracy is the top priority, select Model C (Transformer, 97% accuracy in 5 hours).

6. Why does Enformer place a convolutional encoder stem before its Transformer layers?

**Answer**: Pure nucleotide-level self-attention over 196,608 bp would construct an `L × L` attention matrix with nearly 40 billion entries per head, exceeding practical GPU memory. Enformer's convolutional encoder first extracts local motif features and downsamples sequence length 128-fold into ~1,536 bins of 128 bp, reducing attention cost by more than 16,000× while preserving rich local sequence representations for global Transformer integration.

7. In what biological situations is bidirectional sequence context required?

**Answer**: Bidirectional context is needed whenever functional elements depend on sequence on both sides of a coordinate instead of strictly past history. Examples include protein secondary-structure prediction (where alpha-helix or beta-sheet propensity at residue `i` depends on both N-terminal and C-terminal neighbors) and splice-site or polyadenylation recognition (which integrates both upstream exonic enhancers and downstream intronic elements).

8. Compare CNN versus LSTM for 24-hour gene expression forecasting from four time points (0, 6, 12, and 18 hours).

**Answer**: A CNN over just four irregularly or coarsely spaced time points treats local pairs with rigid translation-invariant kernels and cannot easily generalize across variable-length time series or track cumulative state trajectories from hour 0 through hour 18. An LSTM naturally processes ordered sequential measurements one step at a time while accumulating trajectory direction (rise, peak, decline) in its state, though with only four time points a very compact recurrent layer—or even a simple classical regression model—is needed to avoid overfitting.

---

## Further Reading

### Foundational and Modern Papers

- Zhou, J. & Troyanskaya, O. G. (2015). Predicting effects of noncoding variants with deep learning-based sequence model. *Nature Methods* 12, 931–934. [DOI: 10.1038/nmeth.3547](https://doi.org/10.1038/nmeth.3547)
- Vaswani et al. (2017). Attention is all you need. *NeurIPS 2017*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Jaganathan et al. (2019). Predicting splicing from primary sequence with deep learning. *Cell* 176, 535–548. [DOI: 10.1016/j.cell.2018.12.015](https://doi.org/10.1016/j.cell.2018.12.015)
- Avsec et al. (2021). Effective gene expression prediction from sequence by integrating long-range interactions. *Nature Methods* 18, 1196–1203. [DOI: 10.1038/s41592-021-01252-x](https://doi.org/10.1038/s41592-021-01252-x)
- Gu, A. & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv* (preprint). [DOI: 10.48550/arxiv.2312.00752](https://doi.org/10.48550/arxiv.2312.00752)
- Huang et al. (2023). Personal transcriptome variation is poorly explained by current genomic deep learning models. *Nature Genetics* 55, 2056–2059. [DOI: 10.1038/s41588-023-01574-w](https://doi.org/10.1038/s41588-023-01574-w)
- Nguyen et al. (2023). HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution. *NeurIPS 2023*. [DOI: 10.52202/075280-1872](https://doi.org/10.52202/075280-1872)
- Nguyen et al. (2024). Sequence modeling and design from molecular to genome scale with Evo. *Science* 386, eado9336. [DOI: 10.1126/science.ado9336](https://doi.org/10.1126/science.ado9336)
- Schiff et al. (2024). Caduceus: Bi-directional equivariant long-range DNA sequence modeling. *ICML 2024*. [arXiv:2403.03234](https://arxiv.org/abs/2403.03234)
- Linder, J., Srivastava, D., Yuan, H., Agarwal, V. & Kelley, D. R. (2025). Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation. *Nature Genetics* 57, 949–961. [DOI: 10.1038/s41588-024-02053-6](https://doi.org/10.1038/s41588-024-02053-6)
- Avsec et al. (2026). Advancing regulatory variant effect prediction with AlphaGenome. *Nature*. [DOI: 10.1038/s41586-025-10014-0](https://doi.org/10.1038/s41586-025-10014-0)
- Brixi et al. (2026). Genome modeling and design across all domains of life with Evo 2. *Nature*. [DOI: 10.1038/s41586-026-10176-5](https://doi.org/10.1038/s41586-026-10176-5)

### Reviews and Surveys

- Eraslan et al. (2019). Deep learning: new computational modeling techniques for genomics. *Nature Reviews Genetics* 20, 389–403. [DOI: 10.1038/s41576-019-0122-6](https://doi.org/10.1038/s41576-019-0122-6)
- Zou et al. (2019). A primer on deep learning in genomics. *Nature Genetics* 51, 12–18. [DOI: 10.1038/s41588-018-0295-5](https://doi.org/10.1038/s41588-018-0295-5)
- Cui et al. (2025). Multimodal foundation models for molecular and cellular biology. *Nature*. [DOI: 10.1038/s41586-025-08710-y](https://doi.org/10.1038/s41586-025-08710-y)
- Khan et al. (2025). Multimodal foundation transformer models for genomics. *Nature Methods*. [DOI: 10.1038/s41592-025-02918-6](https://doi.org/10.1038/s41592-025-02918-6)

### Online Tutorials

- The Illustrated Transformer by Jay Alammar: [http://jalammar.github.io/illustrated-transformer/](http://jalammar.github.io/illustrated-transformer/)
- Distill.pub: Attention and Augmented RNNs: [https://distill.pub/2016/augmented-rnns/](https://distill.pub/2016/augmented-rnns/)
