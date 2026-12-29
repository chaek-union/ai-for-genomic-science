# Chapter 4: Neural Network Architectures

Three photographers stand before the same mountain valley at golden hour. The first uses a macro lens, pressed close to a wildflower in the foreground to resolve every vein on a petal, the texture of a stamen, and the arc of a dew drop. The second raises a telephoto lens toward the ridge, tracking a flock of geese flying south across the horizon while leaving the foreground flower out of frame. The third mounts a fisheye lens, pulling back until mountain, meadow, birds, flower, and sky compress into one wide field of view. Standing in the same spot, each photographer comes back with a distinct image because each lens matches a different spatial scale and question (**Figure 4-1**). Genomic data imposes the same choice. An 8-nucleotide transcription factor binding motif inside a 200-base-pair regulatory sequence calls for a local detector; a gene expression time course across T-cell activation calls for sequential memory tracking how each time point depends on prior states; and enhancer-promoter contacts spanning half a megabase call for a global view capable of connecting distant loci directly. Selecting a neural network architecture means matching the inductive bias of the model—convolutional, recurrent, attention-based, or state-space—to the physical structure of the biological sequence or signal.

![A valley with the fields of view of three lenses, and a DNA motif, an expression time course and a distant enhancer below](../assets/figures/ch04_fig01_three_lenses.png)

**Figure 4-1. Three lenses, three scales of biological data.** The colored frames show what each photographer captures of the same valley. Below each lens is a biological question of a similar kind: an 8-nucleotide motif in a short stretch of DNA, the expression of a gene over time, and an enhancer that contacts a promoter 500 kb away. The pairing is an analogy.

---

## The Biological Challenge

Biological measurements exhibit three structural regimes that break naive fully-connected layers. First, regulatory DNA, RNA, and proteins contain local spatial patterns—transcription factor binding sites, splice motifs, and structural domains—whose biological meaning stays invariant when shifted along a sequence, whereas a fully-connected layer assigns separate weights to every coordinate and loses spatial locality. Second, longitudinal gene expression, intracellular signaling pathways, and differentiation trajectories depend on temporal ordering, where expression at time `t` depends on events at `t − 1`, `t − 2`, and earlier. Third, gene regulation operates over long genomic distances: distal enhancers activate promoters tens to hundreds of kilobases away, alternative splicing integrates *cis*-elements separated by long introns, and 3D chromatin loops bring distant loci into physical proximity. Feeding a one-hot encoded 1,000-bp DNA window (`4,000` values) directly into a dense hidden layer explodes parameter counts into the millions, ignores positional adjacency and sequence order, and encourages memorizing fixed training coordinates while failing to learn reusable biological features. Specialized architectures bake sequence geometry directly into the model ([Eraslan et al. 2019](https://doi.org/10.1038/s41576-019-0122-6), [Zou et al. 2019](https://doi.org/10.1038/s41588-018-0295-5)).

---

## Convolutional Neural Networks (CNNs) for Local Patterns

> *Biological analogy:* A convolutional layer scans DNA the way a pathologist scans a histology slide field by field—carrying the same pattern detector across the entire sample regardless of where a feature sits.

### Weight Sharing and Reusable Motif Detectors

A binding motif such as `GATAAG` can function whether it occurs at position 10, position 150, or position 800 of a regulatory element. A **convolutional neural network (CNN)** learns a compact matrix of learnable weights—a **filter** or **kernel**—and slides that identical detector across every coordinate in the sequence (**Figure 4-2a**). This **weight sharing** preserves translation invariance and cuts parameter count by orders of magnitude: without it, a 1,000-bp window would require 1,000× as many position-specific filters, rapidly overfitting training coordinates and failing to recognize a motif at an unseen position.

![One filter at two places of a DNA sequence with its scores, max pooling of the scores, and two areas for parameter counts](../assets/figures/ch04_fig02_filter_and_pooling.png)

**Figure 4-2. One filter, reused along the sequence.** (a) The height of each letter is the weight that the filter gives to that base. The same filter scores every start position. The score rises only at positions 4 and 15, where `GATAAG` begins. The last two of its eight columns have weights near zero. The weights are examples. (b) Max pooling keeps the largest of every two scores. (c) Parameters of a first layer with 128 filters and of a dense layer with 128 units on the same input. The areas are proportional to the numbers.

### Convolution Mechanics

For one-hot encoded DNA, an 8-bp convolutional filter holds an `8 × 4` table of learnable weights (one weight for each base `A`, `C`, `G`, `T` at each of the eight columns) plus a scalar bias `b`. At position 1 of the sequence `ATCGATAAGCCGTAGATAAGTCAC`, the filter sits over `ATCGATAA`, sums the eight weights picked by those bases, adds the bias (`−2.0`), and passes the result through ReLU (`max(0, score)`). Sliding one base at a time to position 2 (`TCGATAAG`), position 3 (`CGATAAGC`), position 4 (`GATAAGCC`), position 5 (`ATAAGCCG`), and onward produces a 1D **feature map** recording one activation score per starting coordinate (**Table 4-1**).

**Table 4-1. One-dimensional feature-map activations produced by sliding an 8-bp GATA filter along a DNA sequence.**

| Filter start position | 8-bp DNA window | Activated feature-map score |
|-----------------------|-----------------|-----------------------------|
| 1 | `ATCGATAA` | `0.0` |
| 2 | `TCGATAAG` | `0.0` |
| 3 | `CGATAAGC` | `0.0` |
| 4 | `GATAAGCC` | `8.5` |
| 5 | `ATAAGCCG` | `0.0` |
| 6 | `TAAGCCGT` | `0.0` |

Because shifting the 8-bp filter by even one base from position 4 (`GATAAGCC`) to position 5 (`ATAAGCCG`) misaligns the core motif across the filter columns, the score drops straight from `8.5` at position 4 to `0.0` at position 5 after ReLU. When the same filter reaches a second copy of `GATAAG` at position 15 (`GATAAGTC`), the score jumps again to `8.6` using the exact same weights.

<iframe src="../assets/animations/motif-filter.html?v=2" title="One filter scans DNA and finds GATAAG" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![One filter scans DNA and finds GATAAG](../assets/animations/motif-filter.png)

</iframe>

One filter with 8 columns moves along 24 bases, and the first 14 are the sequence above. In each column, the DNA base picks one weight. The eight weights are added, the bias (`−2.0`) is added, and ReLU turns a negative result into 0. The score rises only when the filter starts at positions 4 and 15, where `GATAAG` begins. The same weights find both copies. The weights are an example, and the scores are computed from them.

### GATA Motif Detection Example

Indexing the first 12 bases explicitly shows the exact coordinates of the 6-nucleotide motif (`GATAAG` spans positions 4–9; **Table 4-2**).

**Table 4-2. Nucleotide coordinates of the 6-bp GATAAG motif within the 12-bp example sequence.**

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|----------|---|---|---|---|---|---|---|---|---|----|----|----|
| Base | `A` | `T` | `C` | `G` | `A` | `T` | `A` | `A` | `G` | `C` | `C` | `G` |
| Motif | — | — | — | `G` | `A` | `T` | `A` | `A` | `G` | — | — | — |

When the 8-bp filter begins at position 4 (covering `GATAAGCC`), its six motif columns all select positive weights and sum to `10.5`; adding the bias `−2.0` yields an activated score of `8.5`, whereas surrounding non-matching alignments fall below zero and clip to `0.0` under ReLU. During training on labeled ChIP-seq or ATAC-seq data, backpropagation learns these filter matrices automatically from sequence without requiring known position weight matrices beforehand.

### Multiple Filters, Max Pooling, and Hierarchical Layers

Practical genomic CNNs run dozens or hundreds of filters in parallel within a single convolutional layer—allowing separate filters to specialize in `GATA`, `TATA`, `CCAAT`, `CTCF`, or CpG-rich patterns and generating one feature map per filter. Immediately after convolution and ReLU, **max pooling** summarizes local windows by retaining only the maximum activation within each bin, shortening the sequence representation and adding tolerance to small positional shifts: pooling `[0.0, 0.0, 0.0, 8.5, 0.0, 0.0]` with window size `2` yields `[0.0, 8.5, 0.0]` (**Figure 4-2b**). Stacking multiple convolutional and pooling layers composes local motifs into higher-order syntax: Layer 1 filters match individual motifs, Layer 2 filters combine nearby motifs and spacing constraints (such as `GATA` paired with `CCAAT`), and deeper layers summarize full *cis*-regulatory modules while widening the effective sequence window seen by each neuron.

### Standard Genomic CNN Blueprint

A typical two-layer 1D genomic CNN transforms a `1,000 × 4` one-hot DNA window through two convolution-plus-pooling blocks into a flattened feature vector feeding a dense prediction head. In Layer 1 with 128 filters of kernel width `8`, each filter uses `8 × 4 = 32` weights plus 1 bias, totaling `8 × 4 × 128 = 4,096` weights and 128 biases (`4,224` parameters) reused across all 1,000 positions—a tiny fraction of the `512,128` parameters a naive dense layer of 128 units over 4,000 inputs would demand (**Figure 4-2c**). Together, filter count, kernel width, and pooling window govern intermediate tensor dimensions, shared parameter counts, and the **receptive field**—the span of input sequence coordinates influencing a neuron's prediction.

<iframe src="../assets/interactive/ch04-cnn-pipeline.html" title="Interactive 1,000-bp genomic 1D CNN architecture explorer" loading="lazy" style="display:block;width:100%;height:501px;margin:1.5em 0 1em;border:0">

![Interactive 1D CNN layer pipeline showing tensor shapes, Conv1 shared parameter count, and receptive field growth](../assets/interactive/ch04-cnn-pipeline.png)

</iframe>

Tracing tensor shapes from `One-Hot DNA` through successive convolution and pooling stages (`Pool(2) → FC`) illustrates how weight sharing reduces Layer 1 parameter count by more than 100-fold relative to a dense layer while progressively widening the receptive field.

> *Optional: The Math*
>
> At sequence coordinate `i`, a 1D convolution with kernel width `K` computes:
>
> `y(i) = ReLU( Σⱼ₌₀..ₖ₋₁ w(j) · x(i + j) + b )`
>
> where `w(j)` is the learned four-element base-weight vector at filter column `j`, `x(i + j)` is the one-hot nucleotide vector at position `i + j`, and `b` is the shared bias term.

### DeepSEA as a Genomic CNN

DeepSEA demonstrated that a multi-layer CNN can predict chromatin features directly from 1,000-bp DNA windows (scoring the central 200-bp bin) and score the regulatory impact of non-coding variants *in silico* ([Zhou & Troyanskaya 2015](https://doi.org/10.1038/nmeth.3547)). Trained on public functional-genomics consortia, DeepSEA predicts 919 chromatin profiles simultaneously: 690 transcription factor binding profiles (covering 160 transcription factors), 125 DNase I hypersensitive site (DHS) profiles, and 104 histone modification profiles.

> *Major public epigenome consortia powering genomic sequence models*
>
> ENCODE (Encyclopedia of DNA Elements) catalogs functional elements across human cell lines and tissues with >10,000 ChIP-seq, DNase-seq, ATAC-seq, and RNA-seq assays. Roadmap Epigenomics mapped 111 reference human epigenomes focusing on DNA methylation, histone marks, and tissue-specific chromatin states ([Roadmap Epigenomics Consortium 2015](https://doi.org/10.1038/nature14248)). FANTOM mapped genome-wide transcription start sites and enhancers via Cap Analysis of Gene Expression (CAGE) across 975 human and 399 mouse samples ([FANTOM Consortium 2014](https://doi.org/10.1038/nature13182)).

### Suitability and Limitations of CNNs

CNNs excel on DNA, RNA, and protein motif detection, ChIP-seq peak prediction, splicing classification, and cellular microscopy images whenever local spatial structure dominates. Standard fixed-kernel CNNs struggle with variable-length time series where global temporal history governs output, with long-range regulatory interactions spanning tens of kilobases (unless extended with dilated convolutions or attention), and with very small training datasets prone to overfitting.

---

## Recurrent Neural Networks (RNNs) for Sequential Data

> *Biological analogy:* An RNN reads a molecular sequence or time course one step at a time, updating an internal summary as each new observation arrives.

### Temporal Dependencies in Sequential Data

Suppose you want to predict a gene's expression at hour 24 from measurements collected at hours 0, 6, 12, and 18 (`[2.3, 4.1, 7.8, 6.2]`, true target `5.5`). Hour 24 depends on the full trajectory—whether expression climbed steadily and then peaked and declined—not solely on hour 18. Standard fixed-window CNNs inspect static slices without maintaining an evolving state across arbitrary horizons, though on very short four-point trajectories a compact recurrent layer or classical regression model is still necessary to prevent overfitting.

### Hidden State and Recurrent State Updates

A **recurrent neural network (RNN)** carries an evolving internal *hidden state* vector `h(t)` forward across ordered time steps, combining the current input `x(t)` with the previous state `h(t − 1)` using the same shared weight matrices at every step. Walking through `[2.3, 4.1, 7.8, 6.2]`, the hidden state absorbs `2.3` at hour 0, records an upward trend at hour 6 (`2.3 → 4.1`), registers continued ascent at hour 12 (`2.3 → 4.1 → 7.8`), and notes the peak-and-decline turn at hour 18 (`7.8 → 6.2`), producing a forecast near `5.5` for hour 24. Conceptually, updating `h(t)` with each incoming measurement mirrors sequential Bayesian updating from Chapter 2. Unrolling this four-point trajectory across time highlights how shared weights accumulate sequential context and where memory begins to decay in a vanilla RNN compared with an LSTM cell.

<iframe src="../assets/interactive/ch04-rnn-unrolling.html" title="Interactive RNN hidden-state unrolling and long-range memory decay explorer" loading="lazy" style="display:block;width:100%;height:565px;margin:1.5em 0 1em;border:0">

![Interactive unrolled RNN tracking gene expression at 0, 6, 12, and 18 hours with RNN versus LSTM memory decay metrics](../assets/interactive/ch04-rnn-unrolling.png)

</iframe>

Across steps `t = 1` through `t = 4`, shared weights update `h(t)` along the rise-peak-decline trajectory; over longer sequences, however, repeated multiplicative per-step decay (`0.8²⁰ = 1.2%`) rapidly erases early signal in a vanilla RNN unless protected by gated memory in an LSTM cell.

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

**Long short-term memory (LSTM)** networks resolve short-range forgetting by separating fast-changing active output (*hidden state* `h`) from a protected long-term memory track (*cell state* `C`) regulated by three learned sigmoid gates between `0` and `1` (**Figure 4-3a**):

- The *forget gate* `f(t)` decides how much of the existing cell state to retain (`1` keeps memory intact; `0` erases it).
- The *input gate* `i(t)` controls whether the current base or time point writes new information into the cell state (`0` blocks irrelevant inputs; `1` stores important events).
- The *output gate* `o(t)` selects which stored cell-state signals feed into the active hidden state at step `t`.

![Pipes with three valves at a splice donor, in an intron and at an acceptor, and the donor signal left in an LSTM and an RNN](../assets/figures/ch04_fig03_gated_memory.png)

**Figure 4-3. Three gates protect a memory across an intron.** (a) The horizontal pipe is the cell state, and each valve is a gate. Green bars mark open gates and red bars mark closed ones. The forget gate stays open throughout. The input and output gates open at the donor (`GT`), close in the intron and open again at the acceptor (`AG`). (b) Share of the donor signal left in memory. The LSTM keeps 0.999 of it at every base, and the RNN keeps 0.8. The values are examples.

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
- Position 530 (`AG` acceptor): cell state still holds ~65% of the `GT` donor cue from 430 nucleotides upstream; opening the input and output gates pairs `AG` with the remembered `GT` to call a functional splice acceptor (**Figure 4-3b**).

Analogous gated retention applies to longitudinal differentiation and immune-activation time courses, where an early cytokine pulse or transcription factor induction shapes downstream gene expression hours or days later across many intermediate time points.

### Gradient Flow Through the Cell State

Because the cell state updates additively (`f(t) ⊙ C(t − 1) + ...`), when `f(t)` stays close to 1, backpropagated error signals travel backward from position 530 to position 100 along a nearly unimpeded path without shrinking to zero.

<iframe src="../assets/animations/memory-gates.html?v=2" title="An RNN forgets the GT donor and an LSTM keeps it" loading="lazy" style="display:block;width:100%;height:599px;margin:1.5em 0 1em;border:0">

![An RNN forgets the GT donor and an LSTM keeps it](../assets/animations/memory-gates.png)

</iframe>

Both networks read the same gene, from the GT donor at position 100 to the AG acceptor at position 530. The height of a letter shows how much of that base is left in memory. The RNN multiplies its whole memory by 0.8 at every base, so GT is gone after about 20 bases. The LSTM closes its input gate through the intron and keeps its forget gate at 0.999, so 65% of GT remains when AG arrives. During training, the error signal shrinks by the same factors on its way back from AG. It reaches GT only in the LSTM. The sequence is simulated, and the values are examples.

### Dilated Convolutional Alternative: SpliceAI

Long-range splicing prediction does not require recurrence alone. SpliceAI ([Jaganathan et al. 2019](https://doi.org/10.1016/j.cell.2018.12.015)) predicts single-nucleotide (1 bp) splice donor and acceptor probabilities using 32 deep residual layers built with progressively **dilated convolutions**—spacing filter weights across fixed gaps to expand the receptive field without increasing parameter count (**Figure 4-4**)—across 10,000 nucleotides (10 kb) of flanking sequence. By capturing distant exonic and intronic splicing enhancers in parallel across 10 kb, SpliceAI identifies cryptic splicing mutations lying far outside the canonical `GT–AG` dinucleotides.

![Two trees of connected positions through four convolution layers, spanning 9 and 31 input positions](../assets/figures/ch04_fig04_dilated_filters.png)

**Figure 4-4. Gaps between filter weights widen the view.** Four layers of filters with three weights each. The bottom row is the DNA, and orange circles are the positions that reach the unit at the top. (a) With weights on neighboring positions, four layers cover 9 positions. (b) With weights spaced 1, 2, 4 and 8 positions apart, the same number of weights covers 31. SpliceAI uses wider filters, larger gaps and more layers.

### Bidirectional LSTMs and Architectural Trade-Offs

Many molecular sequences depend on both upstream and downstream context: predicting an amino acid's alpha-helix or beta-sheet propensity depends on both N-terminal and C-terminal neighbors, and splice-site or polyadenylation recognition integrates upstream exonic signals with downstream intronic elements. A **bidirectional LSTM** runs one recurrent pass left-to-right and a second pass right-to-left, concatenating both hidden states at every position to combine upstream and downstream sequence context. RNNs and LSTMs fit sequential time series, variable-length trajectories, and medium-range sequences up to several hundred steps, yet their strictly serial step-by-step computation limits GPU parallelization and still degrades over multi-kilobase spans.

---

## Transformers and Self-Attention

> *Biological analogy:* Self-attention behaves like a regulatory complex surveying all accessible chromatin regions simultaneously, connecting a distal enhancer 50 kb away as directly as a neighboring motif 500 bp away.

### Limitations of Serial Recurrence

Even gated LSTMs encounter three structural constraints on genome-scale inputs: processing 1,000 positions demands 1,000 serial steps that leave parallel GPU hardware under-used; memory still dilutes across thousands of nucleotides; and recurrent hidden states mix past signals into a single vector without explicit pairwise relevance weights between distant loci. Transformers ([Vaswani et al. 2017](https://doi.org/10.48550/arxiv.1706.03762)) remove recurrence altogether through **self-attention**—a mechanism computing normalized pairwise relevance weights (`softmax(QKᵀ / √d)`) across all sequence positions simultaneously.

### Query-Key-Value Attention Computation

Consider an unmasked self-attention example. The query at promoter position 800 is compared with the keys of every position by scaled dot products, and a softmax turns the scores into weights. Suppose the illustrative attention weights are `0.70` for a GATA motif at enhancer position 500, `0.05` for exon position 300, and `0.25` in total for all other positions, which sum to `1.0` (**Figure 4-5a**). The head then forms a weighted sum of value vectors (**Figure 4-5b**). The value vector at position 500 is the quantity multiplied by 0.70.

![Arcs from a promoter to other positions of a locus with widths equal to attention weights, and the weighted sum of value vectors](../assets/figures/ch04_fig05_attention_weights.png)

**Figure 4-5. Attention weights mix value vectors.** (a) Weights of one attention head for the query at the promoter. The width of each arc is the weight. Gray arcs stand for all other positions. (b) Each value vector, shown as five shaded cells, is multiplied by its weight, and the products are added. A weight is not a share of predicted expression. The numbers are examples.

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
> Dividing by `√d` limits the growth of dot products with the key dimension and reduces the risk of softmax saturation.

Across this 1,000-bp locus, six major architecture families—1D CNN, dilated CNN, vanilla RNN, LSTM, Transformer, and selective state-space model—exhibit distinct receptive fields and information-routing patterns.

<iframe src="../assets/interactive/ch04-receptive-field.html" title="Interactive receptive field and self-attention span explorer across genomic architectures" loading="lazy" style="display:block;width:100%;height:592px;margin:1.5em 0 1em;border:0">

![Interactive genomic locus comparing receptive field and attention span across CNN, Dilated CNN, RNN, LSTM, Transformer, and Selective SSM](../assets/interactive/ch04-receptive-field.png)

</iframe>

Anchored at the 800-bp promoter query, these six architecture families contrast local CNN windows, sparse dilated spans, decaying serial recurrence, normalized `0.70 / 0.05 / 0.25` Transformer self-attention, and linear-time selective state-space retention across the identical sequence.

### Attention Visualization and Multi-Head Attention

Consider a value vector close to zero at position 500. Its weighted term may be small even with a weight of `0.70`. Different heads combine different mixtures, and a residual connection adds the incoming representation. To examine the model, change sequence bases and compare predictions. Establishing enhancer activity in a cell needs independent experiments. An attention weight describes how a head mixes value vectors and does not equal a fraction of predicted expression ([Kobayashi et al. 2020](https://doi.org/10.18653/v1/2020.emnlp-main.574)).

### Enformer as a Genomic Transformer

Enformer paired convolutional downsampling with Transformer self-attention to predict regulatory activity across long genomic spans ([Avsec et al. 2021a](https://doi.org/10.1038/s41592-021-01252-x)). Taking 196,608 bp (~197 kb) of DNA sequence, pure nucleotide-level self-attention would build an `L × L` matrix of nearly 40 billion entries per head, exceeding practical GPU memory. Enformer's convolutional encoder stem first extracts local motif features and downsamples sequence length 128-fold into ~1,536 bins of 128 bp (**Figure 4-6a**)—cutting attention cost by more than 16,000× (**Figure 4-6b**)—before propagating long-range interactions through Transformer layers (achieving a receptive field up to roughly 100 kb from a transcription start site) and predicting 896 bins at 128-bp resolution spanning the central 114,688 bp across 5,313 human and 1,643 mouse functional genomic tracks covering CAGE gene expression, DNase/ATAC chromatin accessibility, transcription factor binding, and histone modifications. By attending to distal enhancers tens of kilobases away, Enformer improved enhancer-gene prioritization in agreement with CRISPRi and chromatin contact benchmarks. Even so, strong attention linking a promoter to a distal locus (such as a candidate enhancer 49 kb away) remains a computational hypothesis requiring direct experimental validation through CRISPRi silencing or CRISPR deletion followed by RNA-seq or qRT-PCR, paired with Hi-C, Micro-C, or Capture-C to test physical 3D chromatin proximity.

![Input DNA, bins and output tracks of Enformer on one scale, and two attention matrices drawn to scale](../assets/figures/ch04_fig06_enformer_bins.png)

**Figure 4-6. How Enformer makes attention affordable.** (a) Convolutions turn every 128 bp into one bin. Attention (orange) links bins across the whole input. Predictions cover the 896 central bins. The two tracks are examples. (b) Entries of one attention matrix at single-nucleotide resolution and with 1,536 bins. The areas are to scale, and the circle marks the small matrix, which is only a dot.

Subsequent evaluations exposed an important boundary for sequence-to-expression Transformers. Although Enformer accurately ranks expression differences across distinct genes (Spearman `0.57` on reference sequences and `0.55` on personalized genomes), its correlation across different human individuals for the same gene centers near zero and frequently predicts the wrong direction of effect ([Huang et al. 2023](https://doi.org/10.1038/s41588-023-01574-w)). Training primarily on single reference genomes with limited variation per locus leaves models strong at cross-gene regulatory grammar yet weak on subtle personal-genome expression quantitative trait locus (eQTL) effects.

### Suitability and Limitations of Transformers

Transformers excel on long genomic windows with distal dependencies (kilobases to hundreds of kilobases) when large training corpora and substantial GPU compute are available. Because standard all-pairs self-attention grows quadratically (`O(L²)`) in memory and runtime with sequence length `L`, pure token-level Transformers become prohibitive at single-nucleotide resolution over megabase windows and are overly data-hungry on small datasets (<10,000 examples) or short local motif tasks where CNNs suffice.

---

## Multi-Resolution Hybrids and Sub-Quadratic Architectures (2023–2026)

Since 2021, genomic deep learning has moved beyond Enformer along three complementary architectural directions, two of which appear in **Figure 4-7**. All three are examined in depth in Parts 3 and 4.

![A U-shaped network with skip connections, states carried along DNA in both directions, and cost against input length](../assets/figures/ch04_fig07_long_context.png)

**Figure 4-7. Ways to read long DNA.** (a) A U-Net hybrid shortens the sequence step by step, applies attention to the short version, and restores the length. Skip connections (dashed) return fine detail. (b) A state-space model carries a state from base to base. Caduceus reads in both directions. (c) Cost relative to an input of 1 kb. Attention over all pairs grows with the square of the length, a state-space model in proportion to it.

### U-Net and Transformer Multi-Resolution Hybrids

Enformer's 128-bp output bins blur base-resolution events such as splice junctions and narrow transcription factor footprints. Borzoi addressed this limit with a **U-Net hybrid**—an encoder-decoder architecture using skip connections to combine wide global context with fine spatial resolution (**Figure 4-7a**)—pairing Enformer-style convolutional downsampling and 8 Transformer attention blocks with a U-Net upsampling decoder, expanding input context to 524 kb at 32-bp resolution to predict cell-type-specific RNA-seq coverage directly from DNA (held-out gene-level Pearson `R = 0.87`; [Linder et al. 2025](https://doi.org/10.1038/s41588-024-02053-6)). AlphaGenome pushed this U-Net-plus-Transformer design to single-base resolution across 1 Mb (capturing 99%, or 465 of 471, validated enhancer-gene pairs): a convolutional U-Net encoder feeds a 128-bp Transformer tower paired with 2D chromatin-contact representations, and a U-Net decoder restores 1-bp predictions across 5,930 human and 1,128 mouse tracks spanning 11 functional modalities, achieving top accuracy on 22 of 24 track tasks and 25 of 26 variant-effect benchmarks (+14.7% over Borzoi on cell-type-specific expression log fold-change and +25.5% on eQTL sign accuracy; [Avsec et al. 2026](https://doi.org/10.1038/s41586-025-10014-0)).

### Sub-Quadratic Long-Context Models: State Spaces and Long Convolutions

To read 1 million single-nucleotide tokens directly without the quadratic `O(L²)` cost of dense self-attention, newer sequence backbones replace or interleave attention with linear-time or sub-quadratic operators (**Figures 4-7b and 4-7c**). Mamba introduced **selective state-space models (SSMs)**—input-gated linear-time sequence architectures whose input-dependent parameters (`Δ, B, C`) generalize recurrent gating while scaling linearly (`O(L)`) to 1-million-token DNA contexts ([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752)). HyenaDNA used implicit long convolutions to reach 1 million single-nucleotide tokens, running 160× faster than a Transformer at that context length ([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)). Caduceus extended Mamba into bidirectional selective state-space layers (BiMamba / MambaDNA, scaling up to 131 kb single-nucleotide context) built with explicit reverse-complement equivariance so double-stranded DNA symmetry is guaranteed by the architecture itself ([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)). Combining local convolutional hybrids with sparse attention at genome scale, Evo (7B StripedHyena, 131 kb single-nucleotide context; [Nguyen et al. 2024](https://doi.org/10.1126/science.ado9336)) and Evo 2 (7B and 40B StripedHyena 2 models pretrained on 9 trillion base pairs across all domains of life with 1-million-token context, running up to 3× faster than optimized Transformers at 40B/1M scale; [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)) demonstrated whole-genome sequence modeling and generative design.

### Multimodal Genomic Foundation Models

A third wave fuses DNA sequence with transcriptomics, epigenomics, histology imaging, and biomedical text. A recent survey cataloged 91 genomic transformers—41 unimodal and 50 multimodal spanning extended-unimodal, joint multi-omics, and omics-plus-imaging or text tiers ([Khan et al. 2025](https://doi.org/10.1038/s41592-025-02918-6))—while community roadmaps position multimodal foundation models inside iterative lab-in-the-loop discovery cycles connecting sequence, cellular state, and perturbation outcomes ([Cui et al. 2025](https://doi.org/10.1038/s41586-025-08710-y)).

---

## Architecture Selection for Biological Tasks

### Decision Criteria

Matching an architecture to a biological problem depends on four properties: data geometry (local sequence motifs favor CNNs, temporal ordering favors RNNs/LSTMs, distal pairwise dependencies favor Transformers, megabase single-base context favors U-Net hybrids or SSM/long-convolution models, and unstructured tabular features favor fully-connected layers or tree ensembles), interaction range (<50 bp vs 50–500 steps vs 10 kb–1 Mb, against the input lengths in **Figure 4-8**), training sample size (compact CNNs or LSTMs generalize better below ~10,000 examples, whereas Transformers demand large corpora), and interpretability needs (motif filters and simplex-corrected saliency for CNNs; attention maps and perturbation probes for Transformers), mapping common genomic problems to well-matched architectural families (**Table 4-3**).

**Table 4-3. Recommended neural network architectures matched to representative genomic tasks.**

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

![Input length and output resolution of ten sequence models on one logarithmic axis](../assets/figures/ch04_fig08_context_and_resolution.png)

**Figure 4-8. Input length and resolution of ten sequence models.** Each circle is the length of DNA that a model reads at once, and each black tick is its output resolution. Light blue: convolutional networks. Dark blue: convolution with attention. Green: state-space models. Light green: long convolutions, which Evo and Evo 2 combine with attention.

### Hybrid Architectures and Parsimony

Hybrid designs dominate modern genomics because each module solves a distinct scale bottleneck: convolutional stems extract local motifs with shared weights (as in DeepSEA across 919 chromatin profiles) and downsample sequence length so quadratic self-attention becomes tractable across 197 kb to 1 Mb, dilated residual blocks (SpliceAI across 10 kb) and gated LSTMs bridge medium-range intronic and temporal spans where vanilla RNNs lose gradient signal, and U-Net skip connections (Borzoi at 524 kb / 32 bp; AlphaGenome at 1 Mb / 1 bp) or linear-time selective state-space and long-convolution operators (Mamba, HyenaDNA, Caduceus, Evo, Evo 2) restore single-nucleotide precision across megabase contexts (**Figures 4-2–4-8**). Because every architecture encodes a specific inductive bias about biological structure—and because larger models remain vulnerable to overfitting on scarce datasets and to personal-genome eQTL limits—starting with a compact baseline CNN or LSTM before scaling to a Transformer or hybrid model balances accuracy, compute budget, and biological interpretability (**Table 4-3**).
