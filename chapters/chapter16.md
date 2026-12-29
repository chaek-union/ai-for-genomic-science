# Chapter 16: State-Space Models, Long Convolutions, and Sub-Quadratic Hybrids

Suppose a model reads 1,000,000 bases as one token per base. Comparing each position with every position, including itself, gives 1,000,000,000,000 ordered pairs. How can the model carry information from a distant enhancer as it reads one base at a time without computing every pairwise comparison?

Dense self-attention compares all `L²` ordered pairs of positions per head and layer. Some regulatory interactions span almost the entire length of a megabase input. The *SHH* limb enhancer (ZRS) inside intron 5 of *LMBR1* regulates *SHH* across ~1 Mb in humans and ~848 kb in mice ([Lettice et al. 2003](https://doi.org/10.1093/hmg/ddg180), [Bower et al. 2025](https://doi.org/10.1038/s41586-025-09221-6)), while distal regulatory domains controlling *MYC* and *SOX9* span 0.2 to 1.8 Mb ([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4)). Careful locus biology also guards against overstating enhancer distances: the *IRF6* cleft-lip enhancer MCS9.7 lies 9.7 to 22 kb upstream of *IRF6*, with validated causal variants `rs11119348` at −10 kb and `rs661849` at −22 kb ([Kumari et al. 2025](https://doi.org/10.1038/s41467-025-61734-w)). Structural variants (kilobase-to-megabase deletions, duplications, and inversions), phased haplotypes, and long introns likewise require unbroken sequence continuity. Earlier transformer workarounds—sparse attention (Longformer and BigBird), sliding windows, or coarse bin pooling—either introduce arbitrary boundaries or blur base-level syntax before global mixing. Breaking the `O(L²)` wall at single-base resolution required **sub-quadratic sequence operators** scaling as `O(L log L)` or `O(L)`.

<iframe src="../assets/animations/attention-cost.html?v=2" title="Comparisons for every pair of bases beside state updates in one pass" loading="lazy" style="display:block;width:100%;height:540px;margin:1.5em 0 1em;border:0">

![Comparisons for every pair of bases beside state updates in one pass](../assets/animations/attention-cost.png)

</iframe>

The animation counts the work directly. On the left, each square is one comparison between two bases, so a sequence of *n* bases fills an *n* × *n* square. On the right, a model that carries a state reads the sequence once and makes *n* updates. Each time the sequence doubles, the square needs four times as many comparisons and the single pass only twice as many updates. Counts of steps are compared here; the cost of one step differs between models.

<iframe src="../assets/interactive/ch16-receptive-field.html" title="Interactive genomic context window and dense attention memory explorer from 1 kb to 1 Mb" loading="lazy" style="display:block;width:100%;height:734px;margin:1.5em 0 1em;border:0">

![Interactive genomic context window explorer across a 1-Mb locus displaying exact single-head float32 dense attention memory and conceptual distance reach](../assets/interactive/ch16-receptive-field.png)

</iframe>

Consider a single attention head. Storing every score in a square float32 array, with 4 bytes per entry, costs 4 MB at 1,000 tokens, 40 GB at 100,000 tokens, and 4 TB at 1,000,000 tokens, in decimal units. FlashAttention computes exact dense attention in blocks so that it can avoid storing that entire array. The number of pairwise interactions still grows quadratically ([Dao et al. 2022](https://doi.org/10.48550/arxiv.2205.14135)).

---

## Sub-Quadratic Sequence Operators and Hybrid Architectures

Four architectural families read long single-nucleotide DNA sequences without spatial downsampling (**Figure 16-1** to **Figure 16-4**), replacing most or all dense `O(L²)` attention layers while trading off memory capacity, directionality, strand symmetry, and associative recall.

First, **implicit long convolutions** (HyenaDNA; **Figure 16-1**) generate global filters from relative positions via a small MLP and evaluate them with the **Fast Fourier Transform (FFT)** in `O(L log L)` time alongside element-wise gating. Second, **state-space models (SSMs)** advance a fixed-size hidden state `h_t` in `O(L)` time and `O(1)` autoregressive memory per step; **Mamba** upgrades fixed S4 recurrences into a **selective state-space model** by conditioning `B(t)`, `C(t)`, and step size `Δ(t)` on nucleotide `x(t)` while keeping diagonal `A` fixed (**Figure 16-2**; **Table 16-1**). Third, **bidirectional and reverse-complement-equivariant SSMs** respect double-stranded DNA: **BiMamba** fuses forward and reversed `O(L)` scans, **Caduceus-PS** embeds **reverse-complement (RC) equivariance** inside channel-split MambaDNA blocks (**Figure 16-3c**), and reverse-complement consistency regularization (RCCR) enforces strand agreement through fine-tuning loss. Fourth, **multi-hybrid architectures** interleave sub-quadratic blocks with sparse attention layers (**Figure 16-4**)—Evo 1 and Evo 2 pair multi-scale Hyena convolutions with rotary attention up to 1 Mb, HybriDNA alternates Mamba2 and Transformer blocks 7:1, and JanusDNA pairs dual Mamba plus 16-expert mixture-of-experts stacks with masked FlexAttention fusion.

![A filter of five weights and a filter of thirty weights over the same sequence, beside a large square and a dot](../assets/figures/ch16_fig01_a_filter_as_long_as_the_input.png)

**Figure 16-1. A filter can be as long as the sequence.** (a) A filter multiplies the current base and each earlier base by a weight (amber) to compute the value at the current base (navy). A short filter uses only near bases (pale navy). In HyenaDNA, a small network gives the weight for every distance, so the filter reaches the start of the sequence without a stored weight for each position. The weights are an example. (b) Operations for 1 million bases, with area in proportion: 1 trillion for attention and 20 million for the long filter. The Fourier transform makes a long filter this cheap (tiny dot at the arrow; the broken ring only marks its place).

![A falling curve of the kept share with points at 0.90 and 0.22, and bars of a state before and after two kinds of input](../assets/figures/ch16_fig02_one_step_of_a_state.png)

**Figure 16-2. The input decides how much of the memory is replaced.** (a) A state-space model keeps a share of its state at each base, and the share falls as the step grows. In Mamba, the input sets the step. (b) With a small step at a repeat, almost all of the state (navy) stays and little new content (amber) enters. With a large step at a motif, less than a quarter stays. The steps are examples with a decay of −1, not values of a trained model.

![Two arrows that meet at one base, two passes with an average, and two inputs whose output channels are exchanged](../assets/figures/ch16_fig03_both_strands.png)

**Figure 16-3. Three ways to use both directions and both strands.** (a) BiMamba scans the sequence from both ends and adds the two states at each base, for example at a variant (coral). Both scans read the same strand. (b) Caduceus-Ph reads the sequence and its reverse complement in two passes and averages the predictions. (c) Caduceus-PS needs one pass. When the input is the reverse complement, the two channels change places and run in the opposite direction, so nothing else changes. The tracks are examples.

![Five stacks of thin plates in amber, cyan and navy](../assets/figures/ch16_fig04_stacks_of_layers.png)

**Figure 16-4. A few layers of attention join many cheaper layers.** Each plate is one layer. Evo 1 has 29 long convolutions and 3 layers of attention. Evo 2 repeats a unit of short, medium and long convolutions with attention, and one unit is drawn. HybriDNA places one layer of attention after seven state-space layers. JanusDNA has one stack for each direction and joins them with attention, and its expert layers are not drawn. The order of the layers in Evo 1 and Evo 2 and the number in HyenaDNA are schematic. The longest input in pretraining stands below each name.

**Table 16-1. State-space parameters and genomic filtering roles in Mamba.**

| State-Space Parameter | Mathematical Definition | Input Dependence | Genomic Filtering Role |
|---|---|---|---|
| `A` | Diagonal matrix initialized with `A_n = −(n + 1)` | Learned, shared across positions | Sets baseline exponential memory decay timescales before discretization |
| `B(t)` | `Linear_B(x(t))` | Input-dependent | Controls how strongly the current base writes into hidden state `h_t` |
| `C(t)` | `Linear_C(x(t))` | Input-dependent | Selects which state features are read into output `y_t` |
| `Δ(t)` | `Softplus(Linear_Δ(x(t)))` | Input-dependent | Modulates step size (`Ā_t = exp(Δ_t A)`) to retain motifs or skip repeats |

The diagonal entries of `A` in **Table 16-1** set the rates at which different state components decay. The model learns these entries and uses the same values along the sequence. The input at each position affects `B(t)`, `C(t)`, and `Δ(t)`, so two positions can differ in how much of the preceding state they retain.

---

## HyenaDNA, Continuous State-Space Models, and Selective Mamba

**HyenaDNA**—a causal (decoder-only) single-nucleotide DNA model using implicit MLP-parameterized long convolutions and sequential gating—first extended single-base pretraining to 1 Mb (1,048,576 bp), adapting the Hyena operator ([Poli et al. 2023](https://doi.org/10.48550/arxiv.2302.10866)) to human hg38 DNA ([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872); **Figure 16-1**). Pretrained with next-nucleotide causal language modeling (CLM) from 0.4M to 6.6M parameters, HyenaDNA remained strictly unidirectional after ablations showed a bidirectional variant degraded accuracy on 7 of 8 datasets ([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)). Each block projects input *X* into data-dependent streams mixed via the order-2 recurrence `v * Conv(x_k * Conv(x_q))`, where `*` is element-wise gating and each causal filter `γ_θ(t)` is parameterized implicitly by a small positional MLP. Evaluating length-*L* convolutions via the **Fast Fourier Transform (FFT)** costs `O(L log₂ L)` per convolution (`O(L log L)` fixed order; `O(L log² L)` multi-order), training up to 160× faster than a 2-layer dense Transformer at 1 Mb without an `L × L` attention matrix while preserving exact single-nucleotide variant (SNV) boundaries across species classification, chromatin benchmarks, and megabase LINE, SINE, and tandem-repeat organization ([Nguyen et al. 2023](https://doi.org/10.52202/075280-1872)).

> **[Optional: The Math]**
>
> *Fast Fourier Transform and the Convolution Theorem*
>
> Directly sliding a length-*K* convolutional filter *H* across a DNA sequence *X* of length *L* requires `O(L × K)` multiply-add operations, reverting to `O(L²)` whenever `K ≈ L`. The Convolution Theorem equates linear convolution in the sequence domain to element-wise multiplication `*` in the frequency domain:
>
> `Conv(X, H) = IFFT(FFT(X) * FFT(H))`
>
> Forward FFT costs `O(L log₂ L)`, frequency multiplication costs `O(L)`, and inverse IFFT costs `O(L log₂ L)`. At *L* = 1,000,000 bp, `L × log₂(L)` is roughly 2 × 10⁷ operations versus 10¹² pairwise attention comparisons, yielding megabase receptive fields without an `L × L` matrix.

Whereas HyenaDNA relies on static frequency-domain kernels, **state-space models (SSMs)** originate in continuous-time linear systems mapping a 1D input `x(t)` through latent state `h(t)` via `h′(t) = A h(t) + B x(t)` and `y(t) = C h(t)`. One way to apply this equation at discrete positions is **zero-order hold (ZOH) discretization** with step size `Δ_t`, which holds the input constant over each step. If `Δ_t A` is invertible, integration gives `Ā_t = exp(Δ_t A)` and `B̄_t = (Δ_t A)⁻¹(exp(Δ_t A) − I) Δ_t B_t` (approximated as `B̄_t ≈ Δ_t B_t` in first-order diagonal layers), giving the discrete recurrence `h_t = Ā_t h_{t−1} + B̄_t x_t` and `y_t = C_t h_t`. The **Structured State Space (S4)** model uses HiPPO to initialize its state matrix to summarize a long input history, and training can modify the matrix. A linear time-invariant layer uses the same update rule at every position, but the new state depends on the input and the previous state ([Gu et al. 2021b](https://doi.org/10.48550/arxiv.2111.00396)).

**Mamba** broke linear time-invariance by making `B(t)`, `C(t)`, and `Δ(t)` direct input-dependent projections of `x(t)` while keeping structured diagonal `A` (`A_n = −(n + 1)` under S4D-Real initialization) shared across positions ([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752); **Table 16-1**). Because `A_n < 0`, a small step size `Δ_t → 0` drives `Ā_t = exp(Δ_t A) → 1` and `B̄_t → 0`, freezing prior state `h_{t−1}` in this limit. With a larger `Δ_t`, less of that state survives. Which patterns the model retains depends on training. Because time-varying parameters break static FFT convolution, Mamba uses a hardware-aware **parallel associative scan** fused inside GPU SRAM, running in `O(L)` work and `O(log L)` parallel depth during training and keeping a recurrent state of size `O(1)` in sequence length during autoregressive generation. On 1-Mb (`2²⁰ bp`) 5-great-ape species classification (**Figure 16-5**), selective state scaling outperformed HyenaDNA cleanly: against a 20.0% random baseline, Mamba-7M reached 81.31% and Mamba-1.4M reached 71.67%, versus 54.87% for HyenaDNA-1.4M ([Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752)).

![Heads of a human, a chimpanzee, a bonobo and a gorilla beside bars of 54.87, 71.67 and 81.31 percent](../assets/figures/ch16_fig05_five_great_apes.png)

**Figure 16-5. A selective state helps to tell five great apes apart.** Accuracy of the choice of the species from about 1 million bases of DNA, with the number of weights below each model. The dashed line marks a random choice among five species, 20.0%. The fifth species, the orangutan, is not drawn. Data from [Gu & Dao 2023](https://doi.org/10.48550/arxiv.2312.00752).

<iframe src="../assets/animations/selective-state.html?v=2" title="What a fixed-size state keeps while reading a motif, a repeat and a TATA box" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![What a fixed-size state keeps while reading a motif, a repeat and a TATA box](../assets/animations/selective-state.png)

</iframe>

The width of each letter in the animation is the share of the state that the base still holds, calculated from the state update equation. With the same write strength at every base, the repeat pushes the early `GATAAG` motif out of the state. When the write strength depends on the input, the repeat is barely written and the motif is still there when the model reaches the TATA box. The write strengths shown here are fixed example values, not weights from a trained model.

---

## Bidirectional BiMamba, Caduceus, and Reverse-Complement Symmetry

Unidirectional models scan DNA strictly 5′→3′ on one strand, omitting two features of chromosomal biology: regulatory syntax depends on both upstream and downstream flanking motifs, and transcription factor sites, enhancers, and accessible chromatin act equivalently on either complementary strand.

To capture bidirectional context in `O(L)` time, **BiMamba** runs selective Mamba scans forward (5′→3′) and reversed (3′→5′) with shared projections, summing both hidden states (`h_bi = h_fwd + h_bwd`) at every base ([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234); **Figure 16-3a**) so upstream enhancers and downstream promoters meet directly at an intervening variant.

<iframe src="../assets/animations/ssm-discretization-bimamba.html?v=2" title="Selective state-space discretization and bidirectional BiMamba state fusion across flanking motifs" loading="lazy" style="display:block;width:100%;height:585px;margin:1.5em 0 1em;border:0">

![Selective state-space step size controlling memory retention and forward-plus-reverse BiMamba state fusion at a central variant](../assets/animations/ssm-discretization-bimamba.png)

</iframe>

In the illustrative state cell with fixed decay `A = −1.0`, step size `Δ(t)` sets both retention `Ā_t = exp(Δ_t A)` and write weight `B̄_t`: large steps (`Δ(t) = 0.85`, `Ā_t = 0.43`) write informative motifs (`GATAAG` and `TATAAA`), whereas tiny steps (`Δ(t) = 0.05`, `Ā_t = 0.95`) carry stored motifs unchanged across intervening repeats. Fusing forward and reverse selective scans yields `h_bi = h_fwd + h_bwd` in `O(L)` time using fixed example parameters rather than trained model weights.

**Caduceus** separated bidirectionality from **reverse-complement (RC) equivariance**—the guarantee that reversing and complementing input DNA produces a deterministic, symmetric transformation of hidden representations and predictions—in a single-nucleotide hg38 masked language model spanning 470K to 7.7M parameters up to a verified maximum context of 131 kb (131,072 bp; [Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)). That 131-kb ceiling differs from 1-Mb architectures, so structural variants such as a 500-kb deletion cannot be processed in one pass without window splitting. Caduceus provides two strand-symmetric variants (**Figure 16-3b** and **c**): **Caduceus-Ph** (post-hoc conjoining) trains BiMamba with RC augmentation and averages forward and reverse-complement predictions at inference, whereas **Caduceus-PS** (parameter sharing) embeds intrinsic RC equivariance inside channel-split MambaDNA blocks, embeddings, and language-model heads so reverse-complementing the input deterministically permutes hidden channels without test-time doubling ([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)). On 5-fold cross-validation across Genomic Benchmarks (**Figure 16-6**), Caduceus outperformed matched CNNs, HyenaDNA, and unidirectional Mamba: Human Enhancers Ensembl rose from 74.4% (CNN-264K) to 84.9% (HyenaDNA-436K), 86.2% (Mamba-468K), 89.3% (Caduceus-Ph-470K), and 90.0% (Caduceus-PS-470K); Human Open Chromatin Regions (OCR) improved from 69.8% to 78.3%, 81.5%, 82.8%, and 81.8%; and Coding versus Intergenic classification reached 89.2%, 90.4%, 90.4%, 91.5%, and 91.0% across the same five models ([Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234)).

![Dots of accuracy for open chromatin, enhancers and coding sequence in five rows, one row for each model](../assets/figures/ch16_fig06_five_small_models.png)

**Figure 16-6. Longer reach and both strands help most with regulatory DNA.** Accuracy of five small models, each with 0.26 to 0.47 million weights, on three tasks of the Genomic Benchmarks. The models also differ in their pretraining. The axis starts at 65%. Data from [Schiff et al. 2024](https://doi.org/10.48550/arxiv.2403.03234).

<iframe src="../assets/animations/both-strands.html?v=2" title="One DNA molecule read on one strand and on both strands" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![One DNA molecule read on one strand and on both strands](../assets/animations/both-strands.png)

</iframe>

The motif in the animation lies on the lower strand. A model that has learned `GATAAG` and reads only the upper strand passes over it as `CTTATC`, yet it responds when the same molecule is turned around. Reading both strands in opposite directions and adding the results gives a signal at the motif whichever way the DNA is presented. The signal is a simple match score against `GATAAG`, used here in place of a trained model's output.

Built-in equivariance requires specialized pretraining, whereas widely used backbones such as NT-v2, DNABERT-2, and HyenaDNA still flip predictions under reverse complementation even after RC data augmentation. **Reverse-complement consistency regularization (RCCR)** resolves this gap during fine-tuning without modifying architecture or doubling inference latency ([Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)). RCCR adds a task-aware penalty `λ × D(ϕ(f_θ(x)), ϕ(Π f_θ(RC(x))))` to the supervised loss, aligning position bins and strand channels via `Π` under symmetric KL divergence or aligned squared error. On NT-v2 splice-site classification (**Figure 16-7**), RCCR cut the strand-flip rate (SFR) nearly in half from 0.043 (RC augmentation) to 0.024 while raising forward-to-RC correlation (RC-Corr) from 0.965 to 0.978 and MCC from 0.933 to 0.957 ([Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)). Crucially, on a GENCODE v49 strand-classification negative control (1,024-bp TSS windows where strand orientation is the label), imposing RCCR (`λ = 0.5`) lowered NT-v2 AUPRC from 0.9054 to 0.8930 (**Figure 16-7b**), demonstrating that RC symmetry must be enforced on strand-invariant elements (enhancers, chromatin peaks) but disabled on intrinsically strand-directed outputs (transcription direction, sense-strand splicing; [Ma 2025](https://doi.org/10.48550/arxiv.2509.18529)).

![Two boards of 1,000 squares with 43 and 24 marked, and one score that rises beside one that falls](../assets/figures/ch16_fig07_agreement_of_the_strands.png)

**Figure 16-7. Agreement between strands helps only when the strand does not matter.** (a) Predictions of NT-v2 on splice sites that change when the same DNA is given as its reverse complement (coral), per 1,000. Left, training on both strands. Right, training with a penalty for disagreement (RCCR). The places are arbitrary. (b) Scores before (gray) and after the penalty. The score for splice sites rises. When the task is to name the strand, the penalty does harm. The axes do not start at zero. Data from [Ma 2025](https://doi.org/10.48550/arxiv.2509.18529).

---

## Multi-Hybrid Megabase Models: Evo 1, Evo 2, HybriDNA, and JanusDNA

Pure convolutions and fixed-size state-space recurrences deliver linear memory and high throughput, yet compressing hundreds of kilobases into a fixed-dimensional hidden vector gradually dilutes pinpoint key–value associative recall across long intervening stretches. Between 2024 and 2026, long-context DNA foundation models converged on **multi-hybrid architectures** that handle bulk megabase propagation with Hyena or Mamba layers while interleaving sparse attention layers for exact long-range lookup (**Figure 16-4**).

<iframe src="../assets/animations/striped-hybrid-routing.html?v=2" title="Pure state-space memory decay beside periodic rotary attention lookup in a multi-hybrid backbone" loading="lazy" style="display:block;width:100%;height:599px;margin:1.5em 0 1em;border:0">

![Pure fixed-size state-space recall decay across intervening blocks compared with direct long-range lookup through a periodic attention layer in a multi-hybrid stack](../assets/animations/striped-hybrid-routing.png)

</iframe>

Across this illustrative 40-block track, a pure fixed-size SSM compresses 31 intervening background blocks into one vector, diluting illustrative recall of an upstream key–value pair to 0.38 at the 3′ query. Interleaving one periodic rotary attention layer alongside seven Hyena or Mamba2 layers lets the query retrieve position 4 directly, raising illustrative recall to 0.94 while keeping megabase computation predominantly linear; these scores illustrate routing behavior rather than checkpoint benchmarks.

**Evo 1** introduced the StripedHyena causal single-nucleotide hybrid—29 Hyena layers and 3 rotary self-attention layers across 32 blocks (hidden dimension 4,096, 7B parameters, UTF-8 single-base tokens)—pretrained on OpenGenome (300 billion prokaryotic nucleotides; ~340 billion tokens at 2 × 10²² FLOPs) and extended to 131 kb via RoPE interpolation ([Nguyen et al. 2024](https://doi.org/10.1126/science.ado9336)). Zero-shot Evo 1 likelihoods tracked prokaryotic protein and non-coding RNA mutational scans (*r* = 0.64 on 5S rRNA), promoter–ribosome-binding-site expression (*r* = 0.41), and gene essentiality across 43 of 58 microbial genomes (AUROC 0.86 and 0.81), while failing on human scans because OpenGenome excluded eukaryotes. **Evo 2** scaled this design across bacteria, archaea, and eukaryotes via **StripedHyena 2** (**Figure 16-4**), interleaving short explicit (SE), medium regularized (MR), and long implicit (LI) Hyena blocks with rotary attention at 7B and 40B parameters ([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). Pretrained on OpenGenome2 (9 trillion nucleotides with biosafety pathogen exclusion) and extended from 8 kb to 1 Mb via midtraining, Evo 2 runs up to 3× faster than dense Transformers at 1 Mb while passing megabase needle-in-a-haystack retrieval.

**HybriDNA** ([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807)) interleaves Mamba2 State-Space Duality (SSD) and Transformer blocks 7:1 (without explicit positional encodings, at single-base resolution) across 300M, 3B, and 7B checkpoints pretrained on 845 species up to 131 kb (**Figure 16-4**). At 49,000 tokens on A100 GPUs, HybriDNA delivers 3.4× higher training throughput than FlashAttention-2 Transformers, which exhaust memory near 65,000 tokens ([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807)). On Genomics Long-Range Benchmark (LRB) fine-tuned causal eQTL prediction (**Figure 16-8**), extending context from 8 kb to 32 kb and 131 kb lifts AUROC from 0.71 to 0.72 and 0.74 (while zero-shot eQTL AUROC remains near 0.51), and echo embeddings boost 7B GUE accuracy across five of seven task groups ([Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807)).

![Three windows of 8, 32 and 131 kb with AUROC of 0.71, 0.72 and 0.74, and bars of 1 and 3.4](../assets/figures/ch16_fig08_a_longer_window.png)

**Figure 16-8. A window sixteen times longer adds a little accuracy.** (a) Windows around a variant, to scale, and AUROC of HybriDNA for causal eQTLs after fine-tuning on this task. Without fine-tuning the AUROC is about 0.51, close to a random choice (0.5). (b) Training speed at 49,000 tokens relative to a model with attention only (FlashAttention-2). Data from [Ma et al. 2025](https://doi.org/10.48550/arxiv.2502.10807).

**JanusDNA** ([Duan et al. 2025](https://doi.org/10.52202/085713-2314)) eliminates the ~15% token-loss ceiling of masked language models. Two independent 8-layer unidirectional Mamba stacks encode single-nucleotide hg38 DNA strictly forward and backward, alternating Mamba layers with 16-expert **mixture of experts (MoE)** feed-forward layers across half the blocks (**Figure 16-4**). A masked **FlexAttention** fusion layer then combines left and right flanking states so every base is predicted from its full bidirectional context, yielding **100% token loss** per pass versus ~15% in standard MLM (**Figure 16-9**; [Duan et al. 2025](https://doi.org/10.52202/085713-2314)). Pretrained to 131 kb (scaling to 1 Mb on one 80-GB GPU), JanusDNA trains nearly twice as fast (~27 min per 1,000 steps) as masked baselines, leads 12 of 18 Nucleotide Transformer tasks and 8 of 9 DNALONGBENCH eQTL datasets over Caduceus-Ph, and applies post-hoc RC averaging at inference—helping most tasks except strand-specific splice sites ([Duan et al. 2025](https://doi.org/10.52202/085713-2314)). Together with Chapter 15's U-Net hybrid NTv3 and multi-window Phenformer (512 frozen 196-kb Enformer windows across ~88 Mb; [Träuble et al. 2025](https://doi.org/10.48550/arxiv.2501.07737)), these models span the sub-quadratic landscape (**Table 16-2**).

![A row of 40 bases with 6 filled above a row with all 40 filled, and two arrows that meet at a hidden base](../assets/figures/ch16_fig09_every_base_counts.png)

**Figure 16-9. JanusDNA learns from every base in each pass.** (a) Bases that count in training (teal). A masked model learns only from about 15% that are hidden. (b) To predict one base, one stack reads all bases on its left and the other stack reads all bases on its right. The base itself is seen by neither, so nothing has to be masked. The sequence is an example. Follows [Duan et al. 2025](https://doi.org/10.52202/085713-2314).

<iframe src="../assets/interactive/ch16-arch-scaling.html" title="Interactive CNN, Transformer, Mamba SSM, and HyenaDNA information flow and log-log scaling explorer" loading="lazy" style="display:block;width:100%;height:778px;margin:1.5em 0 1em;border:0">

![Interactive comparison of dilated CNN, dense Transformer, and Mamba/HyenaDNA/Evo 2 information flow over GATAAG and TATAA motifs with normalized log-log compute scaling from 1 kb to 1 Mb](../assets/interactive/ch16-arch-scaling.png)

</iframe>

Contrasting dilated CNNs, dense Transformers, and sub-quadratic state-space or Hyena operators highlights how each routes information between `GATAAG` and `TATAA` motifs alongside exact normalized asymptotic compute from 1 kb (1.0×) to 1 Mb: linear `O(L)` CNN and Mamba scans grow 1,000× and `O(L log₂ L)` HyenaDNA FFT convolutions grow 2,000×, whereas dense `O(L²)` Transformer attention jumps 10⁶-fold.

**Table 16-2. Architectural specifications and operating envelopes of sub-quadratic and multi-hybrid DNA models.**

| Model | Core Operator | Complexity | Directionality & Strand Handling | Verified Max Context | Parameters | Pretraining Corpus & Objective |
|---|---|---|---|---|---|---|
| HyenaDNA | Implicit MLP + FFT long conv | `O(L log L)` | Unidirectional / causal (decoder-only) | 1 Mb | 0.4M–6.6M | Human hg38 next-nt CLM |
| Mamba | Selective SSM (shared `A`; input `B, C, Δ`) | `O(L)` | Unidirectional / causal | 1 Mb+ | 1.4M–7M (DNA eval) | Human DNA next-nt CLM |
| Caduceus-Ph / PS | BiMamba + RC conjoining or MambaDNA | `O(L)` | Bidirectional + RC-equivariant | 131 kb | 470K–7.7M | Human hg38 single-nt MLM |
| Evo 1 | StripedHyena (29 Hyena + 3 Attention) | Sub-quadratic hybrid | Unidirectional / causal | 131 kb | 7B | OpenGenome (300B prokaryotic nt) CLM |
| Evo 2 | StripedHyena 2 (SE/MR/LI + Attention) | Sub-quadratic hybrid | Unidirectional / causal | 1 Mb | 7B / 40B | OpenGenome2 (9T multi-domain nt) CLM |
| HybriDNA | 7:1 Mamba2 SSD + Transformer | Sub-quadratic hybrid | Causal (echo embeddings for FT) | 131 kb | 300M–7B | 845 species DNA next-nt CLM |
| JanusDNA | Dual fwd/bwd Mamba + 16-expert MoE + FlexAttention | Sub-quadratic hybrid | Bidirectional (100% loss + post-hoc RC) | 131 kb (1 Mb inference) | Compact matched scales | Human hg38 bidirectional full-token loss |

---

## Mechanistic Interpretability, Embedding Probes, and Megabase Loci

Because long convolutions and state-space recurrences lack intuitive all-pairs attention maps, verifying what multi-billion-parameter sub-quadratic hybrids actually learn requires representation-level interpretability. On Evo 2 40B, [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5) trained **sparse autoencoders (SAEs)**—dictionary-learning tools decomposing dense hidden activations into sparse, monosemantic genomic features. Mapped onto reference chromosomes (**Figure 16-10a**), eukaryotic SAE directions fired selectively on coding open reading frames (`f/15680`), introns (`f/28339`), exon start boundaries (`f/1050`), exon end boundaries (`f/25666`), and frameshifts or premature stop codons (`f/24278`), while prokaryotic features localized integrated prophages and CRISPR spacers (`f/19746`). Against human promoter motifs in HOCOMOCO v12, Evo 2's SAE recovered 70% of known motifs versus 35% for classical motif enrichment with HOMER (**Figure 16-10b**; [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). On variant pathogenicity, zero-shot Evo 2 likelihood shifts led all tested models on ClinVar coding non-SNVs (*n* = 1,236), non-coding non-SNVs (*n* = 3,894), and *BRCA1* non-coding SNVs (*n* = 1,125), while a lightweight ridge classifier on Evo 2 40B embeddings reached *BRCA1* AUROC 0.95 and AUPRC 0.88 (*n* = 789), with `f/24278`, `f/1050`, and `f/25666` firing selectively when pathogenic indels disrupt reading frames or splice junctions.

![Five rows of activity over a gene with two exons, one row over bacterial DNA, and bars of 35 and 70 percent](../assets/figures/ch16_fig10_features_on_a_gene.png)

**Figure 16-10. Features inside Evo 2 match parts of genes.** (a) Activity of six features that a sparse autoencoder found in Evo 2, in rows: coding sequence, intron, start of an exon, end of an exon, and early stop codon or frameshift in a human gene, and DNA of viral origin in bacteria. The coral line marks a mutation that stops the reading frame. The heights and places are schematic. (b) Share of known binding motifs in human promoters that were found by a standard search (HOMER) and by the features of Evo 2. Data from [Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5).

Intermediate hidden states encode richer pathogenicity signal than next-base likelihood shifts alone reveal. **EVEE** ([Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844)) harvests frozen layer-27 (of 32) sense and antisense embeddings from Evo 2 7B across 65-kb variant windows (49 kb upstream, 16 kb downstream, keeping the top 256 most divergent positions) and projects the reference-minus-alternate matrix `X` into a compressed ~500K-parameter covariance (Gram) probe `E = (XL)⊤(XR)` trained with 80/20 gene-disjoint ClinVar splits. Across 833,970 gene-disjoint ClinVar SNVs (**Figure 16-11**), this probe reached 0.997 AUROC (intronic 0.984, missense 0.971, synonymous 0.961), surpassing mean-pooled probes, Evo 2 loss, CADD, AlphaMissense, GPN-MSA, NTv3, and AlphaGenome across consequence classes. Trained solely on SNVs, EVEE transferred zero-shot to 73,961 ClinVar indels at 0.986 AUROC (**Figure 16-11b**; 1 bp 0.989, 2–5 bp 0.991, 6–20 bp 0.984, >20 bp 0.916; vs CADD v1.7 indel 0.980 and NTv3 0.828). On a 158,616-variant consequence-balanced benchmark where consequence priors alone fall from 96% to 73% accuracy, EVEE reached 0.971 AUROC (matching AlphaMissense at 0.972 on missense and ahead of Evo 2 loss at 0.932 and GPN-MSA at 0.952). Parallel layer-27 probes across 371 biological annotations (median binary AUC 0.919) isolate variant mechanisms—flagging intron–exon boundary loss (1.00 → 0.00), branchpoint loss (0.99 → 0.07), and polypyrimidine-tract loss (0.98 → 0.12) for the splice-disrupting *BRCA1* variant `c.4987-3C>G` (**Figure 16-12**) ([Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844)).

![Two sequences that enter a stack of 32 layers and leave as a grid of differences and one score, above seven points from 0.916 to 0.991](../assets/figures/ch16_fig11_reading_the_middle_layer.png)

**Figure 16-11. Inner layers of Evo 2 separate harmful from harmless variants.** (a) EVEE reads 49 kb before and 16 kb after the variant. It takes layer 27 for the reference and for the variant and turns the difference at the 256 positions that change most into a score. The colors of the grid are an example. (b) AUROC on ClinVar variants in genes outside the training set, for substitutions above and for indels below. EVEE learned from substitutions (navy) only and still works on indels (coral), except that it is weaker for long ones. The axis starts at 0.90. Data from [Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844) (preprint).

![The end of an intron with C changed to G, above three pairs of bars that fall from near 1 to near 0](../assets/figures/ch16_fig12_what_one_variant_breaks.png)

**Figure 16-12. One substitution lowers three predicted signals of a splice site.** The variant c.4987-3C>G of *BRCA1* lies three bases before an exon. Below, the probability that probes of layer 27 give to three parts of the splice site, with C (pale navy) and with G (coral). The distances are not to scale. Data from [Pearce et al. 2026a](https://doi.org/10.64898/2026.04.10.717844) (preprint).

Applying megabase models in human genetics targets four locus problems: structural variants (100 kb–1 Mb deletions, duplications, and inversions removing CTCF insulators and fusing TADs, where 131-kb windows split the event), distal enhancer–promoter wiring, phased 100–500 kb haplotypes (distinguishing *cis* pharmacogenomic combinations from *trans* compound-heterozygous alleles), and fine-mapping across linkage-disequilibrium blocks. At *BCL11A* (fetal hemoglobin silencing in sickle cell disorder and β-thalassemia), a 12-kb composite erythroid enhancer inside intron 2 carries DNase hypersensitive peaks at +55, +58, and +62 kb downstream of the TSS, with human activity centered on h+58 kb (GATA1 motif) and h+55 kb (ATF4 motif) versus mouse m+62 kb ([Canver et al. 2015](https://doi.org/10.1038/nature15521), [Fontana et al. 2025](https://doi.org/10.1016/j.xcrm.2025.102376)). At the obesity-associated *FTO* locus, 3D conformation, eQTL, and CRISPR assays showed intronic *FTO* risk variants regulate distant homeobox genes *IRX3* (~500 kb) and *IRX5* (~1.2 Mb; **Figure 16-13**), illustrating why megabase context is essential.

![An enhancer joined by arcs to genes 500 kb and 1.2 Mb away, and a deletion of 500 kb, above windows of 131 kb and 1 Mb](../assets/figures/ch16_fig13_beyond_the_window.png)

**Figure 16-13. Some events are longer than the window of a model.** Both parts have the same scale. (a) An enhancer in an intron of *FTO* and the genes that it controls. Even a window of 1 Mb that starts at the enhancer does not reach *IRX5*. (b) A window of 131 kb lies wholly inside a deletion of 500 kb. A window of 1 Mb also holds the DNA on both sides. The place of the deletion is an example.

Contrasting 3D genome folding against indel scoring defines the boundary between unsupervised scaling and supervision. **Orca**—a multiscale supervised hierarchical CNN trained on 1-Mb to 256-Mb Micro-C and Hi-C matrices ([Zhou 2022](https://doi.org/10.1038/s41588-022-01065-4))—reached held-out chromosome contact correlations of 0.78–0.85 in H1-ESC stem cells and 0.73–0.79 in HFF fibroblasts, predicting ectopic enhancer–promoter contacts from structural deletions. Fine-tuning unsupervised 1-Mb HyenaDNA or 131-kb Caduceus on 1-Mb Hi-C reaches only 0.115–0.133 stratum-adjusted correlation versus 0.230 for supervised Akita ([Cheng et al. 2025](https://doi.org/10.1038/s41467-025-65077-4)). Conversely, causal hybrids excel on non-SNV indels, embedding probes, and guided synthesis—Evo 2 with Enformer and Borzoi beam search yielded synthetic regulatory sequences experimentally validated for cell-type-specific chromatin accessibility at AUROC 0.92–0.95 ([Brixi et al. 2026](https://doi.org/10.1038/s41586-026-10176-5)). For complex neurodevelopmental loci such as *SHANK3*—whose rare coding and structural mutation spectrum in autism spectrum disorder was established across clinical cohorts ([Leblond et al. 2014](https://doi.org/10.1371/journal.pgen.1004580))—clinical interpretation combines causal megabase indel priors and embedding probes with supervised epigenomic tracks, segregation, and functional assays.

Sub-quadratic sequence operators—HyenaDNA's `O(L log L)` FFT convolutions, Mamba's `O(L)` selective state-space recurrences, Caduceus's bidirectional RC-equivariant blocks, and multi-hybrid stacks spanning Evo 1, Evo 2, HybriDNA, and JanusDNA—dismantled the quadratic memory wall at single-base resolution while sparse autoencoders and EVEE probes opened their internal representations. Yet context reach and scale alone cannot show where unconstrained DNA generation fails, which paradigm leads each task, or how homology leakage and confounding distort leaderboards—the focus of Chapter 17.
