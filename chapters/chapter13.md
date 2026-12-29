# Chapter 13: DNA Tokenization: Single-Nucleotide, k-Mer, BPE, and Learnable Representations

Replacing C with T in the DNA sequence `AACGT` gives `AATGT`. How can a single-nucleotide variant (SNV) change several input symbols that a model reads? **DNA tokenization** determines the units in which the model reads a sequence ([Testagrose & Boucher 2025](https://doi.org/10.1016/j.csbj.2025.07.038), [Veiner & Supek 2026](https://doi.org/10.1038/s44320-025-00184-4)).

With one token per base, the substitution changes just 1 input token (**Figure 13-1**). If the model reads 3 bases at a time and moves one base at each step, `AAC`, `ACG`, and `CGT` become `AAT`, `ATG`, and `TGT`, so all 3 tokens change. The same 5 bp can yield different numbers of tokens, so the unit matters when interpreting a model’s input limit ([Simon et al. 2024](https://doi.org/10.1038/s41592-024-02354-y), [Consens et al. 2025](https://doi.org/10.1038/s42256-025-01007-9)).

![The sequences AACGT and AATGT as five single-base tokens with one changed, and as three overlapping 3-mers that all change](../assets/figures/ch13_fig01_one_change_many_tokens.png)

**Figure 13-1. One substitution can change one token or all of them.** C changes to T at the third base (coral). (a) With one token for each base, one of five tokens changes. (b) With overlapping 3-mers, all three tokens contain this base, so all three change.

---

## A Taxonomy of DNA Tokenization Strategies

Genomic DNA encodes overlapping regulatory signals across nested spatial scales: 2-bp canonical splice dinucleotides (`GT`–`AG`), 3-bp coding triplets, 6–20-bp transcription factor binding motifs, core promoter boxes (`TATAAA`), polyadenylation signals (`AATAAA`), and kilobase-scale interspersed repeats. Five primary design families partition raw nucleotide strings into discrete tokens (**Figure 13-2**).

![One sequence of 24 bases across an exon and an intron with five rows of tokens, 24, 19, 4, 6 and 6 in number](../assets/figures/ch13_fig02_five_ways_to_cut.png)

**Figure 13-2. Five ways to cut the same 24 bases.** Each box is one token, and the number of tokens stands on the right. The dashed line marks the junction of the exon and the intron. The six rows of overlapping 6-mers belong to one tokenizer. The dark BPE token crosses the junction. Learned chunks are short near the junction and long elsewhere. The cuts of BPE and of the learned tokenizer are examples.

1. **Single-nucleotide tokenization** (*k* = 1) maps each base to its own token (4 bases plus ambiguity and control symbols), preserving exact 1-bp coordinates at maximum length.
2. **Overlapping k-mer tokenization** slides a width-*k* window by stride 1 (`ACGTAA`, `CGTAAC`, `GTAACG`, …), capturing local hexamers without phase splits while repeating interior bases *k* times and expanding vocabulary as 4ᵏ (**Table 13-1**).
3. **Non-overlapping k-mer tokenization** steps by stride *k* (typically *k* = 6), compressing length *k*-fold and cutting quadratic self-attention prefill cost up to *k*²-fold (36× for 6-mers) at the cost of indel frame shifts and within-token probability mixing—now reconciled by **factorized nucleotide-level supervision** (FNS).
4. **Byte-pair encoding** (BPE) iteratively merges frequent adjacent pairs across a corpus into variable-length subwords (~4–9 bp on average), removing overlap redundancy without fixed *k*-base grids.
5. **Learnable, motif-guided, and compression-based tokenizers** replace static tables with curated regulatory motifs (DNAMotifTokenizer), differentiable boundary routing (DNAChunker), local token merging (MergeDNA), fixed 16-bp vector patches (GenoJEPA), or rolling-hash whole-genome parsing (PFPTok).

Plotting all five paradigms reveals a sharp compression–granularity frontier (**Figure 13-3a**): compression spans 1 bp/token to ~9,700 bp/token in Prefix-Free Parsing on 450 kb inputs. Raising fixed *k* from 1 to 12 inflates vocabulary size from 4 to 16,777,216 (**Table 13-1**; **Figure 13-3b**), leaving few training examples for each long oligomer, whereas aggressive subword or hash compression can bridge exon–intron junctions or emit out-of-vocabulary tokens on diverged haplotypes.

![Bases per token from 1 to about 9,700 for eight tokenizers, and two crossing lines for the number of k-mers and the copies of each](../assets/figures/ch13_fig03_compression_and_vocabulary.png)

**Figure 13-3. Longer tokens shorten the input but make each token rare.** (a) Mean number of bases in one token. Navy marks fixed cuts, amber marks BPE, and teal marks prefix-free parsing of whole bacterial genomes and of human windows of 450,000 bases. (b) The number of different k-mers (navy) grows 4-fold with each added base. The mean number of copies of each in the human genome (gray) falls at the same rate. It is 3.1 billion bases divided by the number of k-mers. All axes are logarithmic except the number of bases in (b). Data in (a) from [Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0), [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006), [Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310), [Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255) and [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

**Table 13-1. Scaling of DNA k-mer vocabulary size, sequence granularity, and computational footprint.**

| Tokenization Unit (*k*-mer Width) | Vocabulary Size (4ᵏ) | Sequence Granularity | Computational Footprint |
|---|---:|---|---|
| Single nucleotide (*k* = 1) | 4 | Exact 1-bp resolution; zero boundary shift | Longest token sequence |
| 3-mer (*k* = 3) | 64 | Codon-scale; too short for most TF motifs | Low |
| 6-mer (*k* = 6) | 4,096 | Captures core hexamer motifs | Moderate |
| 9-mer (*k* = 9) | 262,144 | Sparse coverage of rare oligomers | High |
| 12-mer (*k* = 12) | 16,777,216 | Few examples of each 12-mer | Prohibitive |

---

## Single-Nucleotide Tokenization and Base-Pair Precision

Single-nucleotide tokenization (`k = 1`) encodes DNA over the four canonical bases (`A`, `C`, `G`, `T`) plus an ambiguity symbol (`N`) and a few control tokens (`[PAD]`, `[MASK]`, `[CLS]`, `[SEP]`). With roughly ten vocabulary entries, its embedding table eliminates token sparsity and represents any rare haplotype, somatic rearrangement, or microbial genome with zero `[UNK]` failures. Although early transformers avoided character-level inputs because of sequence-length overhead, many frontier genomic models returned to 1-bp tokenization, including GPN and GPN-MSA (Chapter 14), the multi-resolution U-Net model NTv3 (Chapter 15), the long-convolution and state-space models HyenaDNA, Caduceus, Evo 1, and Evo 2 (Chapter 16), and the human pangenome model Genos (Chapter 17).

When each base is one token, a single-base substitution changes one input token. The contextual representations of neighboring tokens can still change. Inserting 1 bp shifts all later indices, so sequences must be aligned before positions are compared. Each letter in a splice signal such as `GT` or `AG` has its own position. Reversing the string and exchanging A with T and C with G gives the reverse complement, so `AACGT` becomes `ACGTT`. The model needs an additional symmetry constraint to guarantee equivariance.

The cost is sequence length. Under quadratic `O(L²)` self-attention, a 50 kb locus yields 50,000 tokens and 2.5 × 10⁹ pairwise scores per head—36× more pairs than non-overlapping 6-mers (**Figure 13-4**). Even inside a multi-resolution U-Net, single-base inputs require heavy activation memory: fine-tuning NTv3-100M on 450 kb human enhancer–target gene inputs materializes 450,048 padded tokens and consumes 65.0 GB peak VRAM at batch size 1, roughly 63 GB of which is activations ([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)). Because isolated bases carry at most 2 bits of information, early layers also spend depth assembling motifs before modeling long-range regulation. Single-nucleotide streams therefore pair best with convolutional U-Net downsampling (Chapter 15) or linear and sub-quadratic operators (Chapter 16).

![A large square of 2.5 billion pairs beside a small one of 69 million pairs, and a column of 65 GB that is almost all activations](../assets/figures/ch13_fig04_cost_of_single_bases.png)

**Figure 13-4. Single bases cost many pairs and much memory.** (a) Pairs of tokens that full attention compares in a sequence of 50,000 bases. Areas are in proportion, and the square for 6-mers is 36 times smaller. (b) Peak GPU memory of NTv3-100M during fine-tuning on one window of 450,000 bases. About 63 GB hold activations. Data in (b) from [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

---

## Fixed k-Mer Tokenization and Factorized Nucleotide-Level Supervision

Fixed k-mer tokenization groups consecutive bases into uniform oligomers, dividing into overlapping and non-overlapping strategies with opposite computational and biological bottlenecks.

Overlapping k-mer tokenization slides a width-*k* window by stride 1, generating *L* − *k* + 1 tokens so every interior base recurs in *k* adjacent tokens. **DNABERT** used overlapping k-mers (*k* = 3, 4, 5, or 6; vocabulary 4ᵏ + 5, or 4,101 for 6-mers) on human DNA sequences ([Ji et al. 2021](https://doi.org/10.1093/bioinformatics/btab083)). With **contiguous span masking**, DNABERT hides a run of overlapping tokens together. A 512-bp sequence yields 507 overlapping 6-mers, so the token count stays close to the number of bases.

<iframe src="../assets/interactive/ch13-span-masking.html" title="Interactive DNABERT contiguous 6-token span masking versus single-token overlap leakage explorer" loading="lazy" style="display:block;width:100%;height:484px;margin:1.5em 0 1em;border:0">

![Interactive comparison of single-token overlapping 6-mer masking leaking all six bases from neighbors versus DNABERT contiguous 6-token span masking hiding the central nucleotide](../assets/interactive/ch13-span-masking.png)

</iframe>

For overlapping 3-mers, in `AAC [MASK] CGT` the last two letters of the first token (`AC`) overlap the first two letters of the last token (`CG`). Together they reveal the missing token, `ACG`. For 6-mers, hiding all 6 consecutive tokens that span one interior base removes every direct copy of that base.

Non-overlapping k-mer tokenization eliminates overlap by stepping at stride *k*. Used by **Nucleotide Transformer** v1 and v2 (stride 6, vocabulary 4,104; 1,000 tokens = 6 kb in NT-v1 and 2,048 tokens = 12 kb in NT-v2; [Dalla-Torre et al. 2025](https://doi.org/10.1038/s41592-024-02523-z)) and autoregressive **GENERator** ([Wu et al. 2025a](https://doi.org/10.48550/arxiv.2502.07272)), non-overlapping 6-mers shorten sequences 6× and cut quadratic attention prefill up to 36×. Two weaknesses follow: **frame-shift sensitivity**, where a 1-bp indel shifts every downstream 6-mer boundary and token ID (**Figure 13-5**), and **base-level probability entanglement**, where 4,096-way cross-entropy penalizes `ATAAGT` for `GTAAGT` as harshly as six wrong bases and couples a pathogenic `G>A` substitution at slot 1 with five neighboring bases inside one probability.

![A sequence before and after one inserted base, with one new single-base token and with four changed 6-mer tokens](../assets/figures/ch13_fig05_one_inserted_base.png)

**Figure 13-5. One inserted base changes every later 6-mer.** The inserted A is dark coral, and changed tokens are pale coral. (a) With single bases, one new token appears. The other tokens keep their letters and move by one position. (b) With 6-mers that do not overlap, the token with the insertion and all later tokens change, and one base is left over at the end.

<iframe src="../assets/interactive/ch13-tokenization-explorer.html" title="Interactive four-way DNA tokenization strategy explorer with 1-bp indel frame-shift toggle" loading="lazy" style="display:block;width:100%;height:750px;margin:1.5em 0 1em;border:0">

![Interactive DNA tokenization explorer comparing single-nucleotide, non-overlapping 6-mer, overlapping 6-mer, and BPE tokens with a 1-bp insertion boundary-shift toggle](../assets/interactive/ch13-tokenization-explorer.png)

</iframe>

Comparing promoter and splice-donor sequences across all four schemes highlights the boundary-shift trade-off: introducing a 1-bp insertion shifts every downstream token boundary under non-overlapping 6-mers, whereas single-nucleotide tokenization preserves exact single-base alignment.

In 2026, **GENERator-v2** ([Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015)) and **CARBON** ([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119)) assigned credit to individual bases in a 6-mer with **factorized nucleotide-level supervision** (FNS; **Figure 13-6**). Retaining the 4,096-way 6-mer head, FNS marginalizes hexamer probabilities over all 1,024 tokens carrying base `b` at slot `j`, supplying per-base cross-entropy gradients and partial credit. GENERator-v2 paired FNS with exhaustive *k*-offset phase-shift augmentation and ~1:5 **gene-centric compression** (GCP; retaining annotated RefSeq genes and regulatory windows across a 98 kb context). For example, suppose a model assigns a probability of 0.4 to `ACGTAA` and 0.3 to `ACGTAT`. The two tokens alone contribute 0.7 to the probability of `A` at the first position. Applying this rule to the outputs of NT-multi-2.5B increased its AUPRC on a ClinVar benchmark from 0.535 to 0.630 without retraining the model ([Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015)). CARBON used cross-entropy on whole 6-mers for the first 100 billion tokens and then switched to FNS. With six bases per token, the maximum input at inference was 65,536 tokens (393,216 bp) for CARBON-3B and 131,072 tokens (786,432 bp) for CARBON-8B ([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119), preprint).

![The 6-mers GTAAGT and ATAAGT compared as one wrong token and as five right bases with one wrong, and AUPRC of 0.535 and 0.630](../assets/figures/ch13_fig06_credit_for_each_base.png)

**Figure 13-6. Scoring each base gives credit for a nearly correct token.** (a) The predicted token differs from the true one at the first base. Scored as a whole token, it is simply wrong (coral). Scored base by base, five of six are right (teal). (b) AUPRC of NT-multi-2.5B on ClinVar variants with the two ways to read the same outputs. The model was not trained again. Data in (b) from [Li et al. 2026a](https://doi.org/10.64898/2026.01.27.702015) (preprint).

> **[Optional: The Math]**
>
> *Factorized nucleotide-level supervision (FNS) and marginal variant decoding*
>
> For a non-overlapping *k*-mer vocabulary `V = {A, C, G, T}^k` (`|V| = 4,096` for `k = 6`), the model outputs logits `z ∈ R^|V|` and probabilities `p(v) = softmax(z)_v`. For within-token slot `j ∈ {1, …, k}` and base `b ∈ {A, C, G, T}`, FNS sums over all `4^(k−1)` tokens (`1,024` hexamers for `k = 6`) carrying `b` at position `j`:
>
> `P(b_j) = ∑_{v: v_j = b} p(v)`
>
> Given ground-truth *k*-mer `y = (y_1, …, y_k)`, training minimizes the sum of per-base negative log-likelihoods `L_FNS = −∑_{j=1}^k log P(y_j)`. At inference, scoring a substitution `ref → alt` at slot `j` uses the same marginals to isolate the single-base effect from its *k* − 1 neighbors: `LLR_j = log P(alt_j) − log P(ref_j)`.

<iframe src="../assets/animations/fns-marginal-decoding.html?v=2" title="Factorized nucleotide-level supervision marginalizing 6-mer probabilities back to single-base resolution" loading="lazy" style="display:block;width:100%;height:473px;margin:1.5em 0 1em;border:0">

![Factorized nucleotide-level supervision marginalizing non-overlapping 6-mer probabilities over a splice-donor hexamer back into single-base probabilities and log-likelihood ratios](../assets/animations/fns-marginal-decoding.png)

</iframe>

In this 18-bp illustrative exon–intron sequence, single-nucleotide tokenization isolates splice-donor `G` at position 13, whereas non-overlapping 6-mers pack it into slot `j = 1` of `GTAAGT`. A standard 6-mer softmax mixes a `G>A` substitution at slot 1 with five adjacent intron bases inside one logit. Summing a toy 6-mer distribution over all hexamers carrying each base at `j = 1` recovers a four-base marginal distribution and single-base log-likelihood ratio while preserving 6× compression.

---

## Byte-Pair Encoding and Subword DNA Vocabularies

To avoid both overlapping k-mer redundancy and rigid stride-*k* grids, second-generation encoders adopted **byte-pair encoding** (BPE; Chapter 11). Starting from single nucleotides (`A`, `C`, `G`, `T`, `N`), BPE counts adjacent token-pair frequencies across a genomic corpus, merges the most frequent pair into a new vocabulary entry, and repeats until reaching a target vocabulary size. Recurring oligomers and repeat substrings collapse into single multi-base tokens—typically compressing DNA 4× to 6× (~5 bp per token)—while rare sequences decompose into shorter subwords without `[UNK]` errors.

<iframe src="../assets/animations/dna-tokens.html?v=2" title="The same DNA sequence cut into 19 overlapping 6-mers and into 10 BPE tokens" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![The same DNA sequence cut into 19 overlapping 6-mers and into 10 BPE tokens](../assets/animations/dna-tokens.png)

</iframe>

The animation cuts one 24-base sequence in both ways. A 6-mer window gives one token at every position, so most bases are repeated in six tokens. BPE starts from single bases, counts which neighboring tokens occur together most often in 12 simulated sequences, merges that pair, and counts again. `ACGTAA`, which was placed in these sequences many times, becomes one token, and the 24 bases need 10 tokens instead of 19.

Four encoder families tested how BPE vocabulary size and balance shape genomic models. **DNABERT-2** replaced overlapping 6-mers with a 4,096-token BPE vocabulary across 135 species (32.49 billion bases), cutting compute 3–4× ([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)). To curb frequency skew, **GROVER** tuned a balanced 601-token human BPE vocabulary (hg19, ~4.1 bp/token, ~2.1 kb per 510-token window; [Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0)) while establishing a vital control: a simple TF-IDF bag-of-tokens classifier over GROVER tokens already scores 87% MCC on Nucleotide Transformer promoters, proving that token-frequency composition drives much benchmark accuracy unless regulatory syntax is audited directly. Scaling upward, **GENA-LM** built a 32,000-token BPE vocabulary on T2T-CHM13, 1000 Genomes variants, and multi-species genomes (~9 bp/token, 4.5–36 kb windows; [Fishman et al. 2025](https://doi.org/10.1093/nar/gkae1310)), and **DNAGrinder** added memory-efficient ME-BPE (4,096 tokens, ~5 bp/token) over repeat-filtered 12 kb variant-augmented windows ([Zhao et al. 2024a](https://doi.org/10.48550/arxiv.2409.15697); Chapter 14).

Audits between 2024 and 2026 exposed three intrinsic flaws of static corpus-frequency BPE for DNA (**Figure 13-7**). First, statistical merges rarely match biological motifs: only 1.54% of DNABERT-2's 4,096 BPE tokens correspond to annotated vertebrate binding sites in JASPAR 2024 CORE ([Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456)). Second, larger BPE vocabularies yield diminishing returns: across 1,024-, 2,048-, and 4,096-token sweeps, vocabularies nest while newly added tokens carry significantly higher Shannon entropy (Wilcoxon test) and fail to outperform compact 1,024-token models downstream ([Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). Third, context-blind global merging fuses bases across canonical `CAG|GT` splice junctions into cross-boundary tokens, fragments unpredictably after 1-bp substitutions or indels, and collapses tandem tracts such as `(CAG)₁₀` into anomalous mega-tokens ([Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119)).

![A field of 4,096 squares with 63 marked, a token that crosses from an exon into an intron, and a repeat of 30 bases in two tokens](../assets/figures/ch13_fig07_bpe_and_biology.png)

**Figure 13-7. BPE follows frequency rather than biology.** (a) Each square is one token of the DNABERT-2 vocabulary. Only 1.54% match a binding motif of vertebrates in JASPAR. The places are arbitrary. (b) A token (dark) that joins the end of an exon to the start of an intron. (c) Ten CAG repeats, with one color for each base, become only two tokens. The cuts in (b) and (c) are schematic. Data from [Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456) and [Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119) (preprint).

---

## Learnable, Motif-Guided, and Compression-Based Tokenizers

Information density varies sharply along every chromosome: roughly 2% of human DNA codes for proteins and ~3.3% shows strong evolutionary constraint, whereas ~50% consists of repeats. Static k-mers and corpus-frequency BPE spend identical granularity on conserved splice junctions and low-complexity repeats. Five 2025–2026 tokenization strategies broke that constraint using motif dictionaries, differentiable chunking, local token merging, continuous vector patches, or deterministic whole-genome compression (**Figure 13-8**; **Figure 13-9**).

**DNAMotifTokenizer** replaces statistical merges with curated motifs, binarizing 879 non-redundant JASPAR 2024 CORE vertebrate PWMs (≤12 bp, plus reverse complements) into 901 tokens (827 motifs, 64 3-mers, 5 single bases, 5 special tokens; [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). Greedy left-to-right scanning (4–12-bp windows, 0–2-bp offset allowance) emits intact motifs wherever present and falls back to 3-mers elsewhere. In FLOPs-matched 12-layer BERT tests across five suites (GUE, NT-18, DART-Eval, Genomic Benchmarks, and SCREEN), it matched or beat BPE and generalized cross-species (0.4662 MCC yeast, 0.5509 MCC mouse GUE), though unannotated motifs still rely on 3-mer fallbacks.

**DNAChunker** ([Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019)) removes static vocabularies by learning segmentation end to end inside a 172M-parameter bidirectional masked language model trained on 8,192-bp human windows. Two hierarchical encoding stages run bidirectional Mamba layers over bases and score boundary probability between positions `t − 1` and `t` via cosine dissimilarity of projected query and key vectors: `p_t = 0.5(1 − cos(q_t, k_{t−1}))`. A ratio loss guides average compression while **mask protection** forces hard boundaries around every `[MASK]` position to prevent leakage. Eight central transformer blocks with mean-chunk RoPE process the compressed segments, and a two-stage decoder restores 1-bp representations through probability-gated forward and backward recurrences (`SCAN→`, `SCAN←`). Without annotation labels, DNAChunker assigns short chunks to conserved exons, promoters, and high-phyloP loci (such as *H3C13*) and long chunks to SINE repeats, preserves stronger segmentation stability under indels than BPE, and leads 10 of 18 Nucleotide Transformer datasets—including a +14.2% average gain on histone marks—at 13% of the parameter count of 1.2B-parameter GENERator ([Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019)).

**MergeDNA** ([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)) builds dynamic tokenization bottom up in a 380M-parameter autoencoder. A linear-time **Local Encoder** (4 layers, 16-bp local attention windows with differentiable **Token Merging**, or ToMe, soft-merging similar adjacent pairs) outputs compressed tokens `Z_L` and a binary **source matrix** `S ∈ {0, 1}^{L×N}` recording every base-to-token merge. A 20-layer full-attention **Latent Encoder** models global context, and a symmetric **Local Decoder** unmerges tokens via `Z̃_N = Sᵀ Ẑ_L`. Pretrained with Merged Token Reconstruction (MTR), latent MTR (`λ = 0.25`), and Adaptive Masked Token Modeling (AMTM, mapping token masks back to bases via `S`), MergeDNA learns region-specific lengths peaking at `k = 4` bp at splice sites, `k = 7` bp in promoters, and `k = 9` bp in enhancers (versus a flat ~6-bp peak for BPE), reaching 69.8 mean AUROC on SpliceAI splicing prediction versus 63.2 for classic SpliceAI ([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)).

![Strips of bases cut into tokens of 6, 4, 7 and 9 bases, and a strip of 901 tokens of which 827 are motifs](../assets/figures/ch13_fig08_token_length_by_region.png)

**Figure 13-8. Learned tokens change length with the region, and motif tokens come from a list.** (a) Most frequent token length, drawn as if all tokens had it. BPE gives about 6 bases everywhere (amber). MergeDNA gives different lengths in three kinds of region (teal). The base colors are examples. (b) The vocabulary of DNAMotifTokenizer. Most of its 901 tokens are known binding motifs. Data from [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032) and [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126) (preprint).

<iframe src="../assets/animations/bpe-vs-learnable-chunking.html?v=2" title="Static BPE merging across a splice boundary compared with learnable adaptive chunking" loading="lazy" style="display:block;width:100%;height:544px;margin:1.5em 0 1em;border:0">

![Comparison of static corpus-frequency BPE fusing bases across a splice junction against context-aware learnable chunking placing short tokens on conserved motifs and long chunks across repeats](../assets/animations/bpe-vs-learnable-chunking.png)

</iframe>

This illustrative 36-bp locus places a splice junction and `TATAAA` promoter beside a repeat, reflecting chromosome-wide trends in [Kim et al. 2026](https://doi.org/10.48550/arxiv.2601.03019) and [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032). Static BPE merges frequent pairs without context, fusing across `CAG|GT` while splitting the repeat into medium tokens. DNAChunker raises boundary probability `p_t = 0.5(1 − cos(q_t, k_{t−1}))` on conserved motifs for short tokens and lowers it across repeats for long chunks, while MergeDNA adapts local granularity via windowed ToMe merging and source matrix `S`.

Two further designs discard token dictionaries altogether. **GenoJEPA** ([Wang et al. 2026a](https://doi.org/10.64898/2026.04.02.716255)) embeds each base into 16 dimensions, slices non-overlapping **16-bp patches**, and linearly projects each flattened patch into a transformer input (`D_hidden = 512`), cutting sequence length 16× with zero vocabulary sparsity while preserving within-patch base order (Chapter 14). At chromosome scale, **PFPTok** ([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)) adapts **Prefix-Free Parsing** (PFP) via a width-*w* Karp–Rabin rolling hash modulo *p*, splitting sequences at trigger strings into overlapping variable-length phrases indexed in a lexicographically sorted dictionary. On 4.5-Mb *Mycobacterium tuberculosis* (MTB) genomes, PFPTok (`w = 2,000, p = 4,096`) averaged 1,149.30 training and 1,141.88 test tokens per genome—versus 623,092 tokens from a single >4-hour BPE run that exhausted 64 GB RAM when adding genomes—fitting entire bacterial genomes into a 12-layer BERT classifier. On 450 kb human DNALongBench ETGP windows (`w = 100, p = 4,096`), PFPTok+BERT reached 0.9496 AUROC versus HyenaDNA (0.9338) and Caduceus (0.9044), though `[UNK]` rates rose from 2.14% on ETGP to 10.62%–20.15% across polymorphic eQTL tissues where rare alleles broke exact phrase matches ([Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w)).

![A genome cut at marked strings into four overlapping words, a dictionary of three words, four tokens, and bars of 1,149 and 623,092 tokens](../assets/figures/ch13_fig09_prefix_free_parsing.png)

**Figure 13-9. Prefix-free parsing turns long words into single tokens.** (a) A part of a genome is cut at trigger strings (coral), and neighboring words share the trigger. Each different word enters a sorted dictionary once. The genome is then the list of the numbers of its words. The first and third words are the same, so they get the same number. (b) Tokens for a genome of *Mycobacterium tuberculosis*. The value for prefix-free parsing is a mean over genomes, and the value for BPE comes from a single run. Data in (b) from [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w).

---

## Controlled Tokenization Ablations and Practical Selection

Early genomic language model comparisons confounded tokenizer choice with model size, architecture, and pretraining data. Controlled ablations between 2024 and 2026 isolated tokenization directly and showed that no single scheme wins across every biological regime (**Figure 13-10** to **Figure 13-12**).

Matched-seed ablations across 44 tasks on identical Mamba backbones revealed a sharp task-dependent reversal ([Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456); **Figure 13-10**). Single-nucleotide tokenization beat BPE by +0.2235 MCC on splice-site detection (*p* < 10⁻⁴) and +0.0289 MCC on promoter prediction (*p* < 10⁻⁴), edged ahead on epigenetic and taxonomic tasks, and tied on coding, enhancer, and transcription factor tasks; BPE won only on SARS-CoV-2 viral lineage classification (+0.0726 MCC, *p* < 2 × 10⁻⁴, or −0.0726 for single-nucleotide minus BPE). On splice sites across published encoders, fixed-resolution DNABERT (0.931 MCC) and Nucleotide Transformer (0.941 MCC) likewise led while BPE-based DNABERT-2 dropped by 0.096 MCC.

![Bars of +0.2235 for splice sites, +0.0289 for promoters and -0.0726 for virus lineages around zero](../assets/figures/ch13_fig10_single_bases_or_bpe.png)

**Figure 13-10. Single bases win at splice sites, and BPE wins for virus lineages.** MCC with single-base tokens minus MCC with BPE in Mamba models that are otherwise the same. Bars to the right favor single bases (navy), and the bar to the left favors BPE (amber). Other groups among the 44 tasks showed small or no differences. Data from [Lindsey et al. 2025](https://doi.org/10.1093/bioinformatics/btaf456).

Controlled transformer sweeps show that optimal tokenization hinges on spatial precision and pretraining objective (**Figure 13-11**). On 28-dataset GUE, swapping overlapping 6-mers for 4,096-token BPE in DNABERT-2 lifted mean score from 60.92 to 65.33, winning 21 of 28 tasks at 3–4× lower compute ([Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006)), while GROVER's 601-token human BPE raised next-6-mer accuracy to 2.0% versus 0.6% for DNABERT-2 and ≤0.4% for fixed k-mers ([Sanabria et al. 2024](https://doi.org/10.1038/s42256-024-00872-0)). Yet in FLOPs-matched 12-layer BERT sweeps across five suites, although BPE beat k-mers on four of five suites and above 500 bp, overlapping 3-mers crushed BPE on Nucleotide Transformer splice-donor prediction (0.9776 vs 0.6612 MCC; [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126)). At 3B generative scale (50B tokens on identical Llama 3 decoders over OpenGenome2 eukaryote windows), CARBON found non-overlapping 6-mers outscoring BPE-32k and BPE-50k on Sequence Recovery (43.25% vs 21.68% and 23.48%) and *BRCA2* AUROC (75.04% vs 63.40% and 66.51%; [Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119)); BPE's sole edge on triplet-expansion discrimination arose from collapsing `(CAG)₁₀` into two anomalous tokens.

![Points for k-mers and BPE on four tests, with k-mers ahead on three and BPE ahead on GUE](../assets/figures/ch13_fig11_no_best_tokenizer.png)

**Figure 13-11. No tokenizer is best on every test.** Scores of k-mers (navy) and BPE (amber) on four tests. The two upper rows compare 6-mers with two sizes of BPE vocabulary in the CARBON decoder. Sequence recovery is a percentage, and the score for *BRCA2* variants is AUROC as a percentage. The third row compares overlapping 3-mers with BPE in an encoder and gives MCC × 100. The fourth row compares overlapping 6-mers with BPE and gives the mean score on GUE. Compare points only within a row. Data from [Ben Allal et al. 2026](https://doi.org/10.64898/2026.05.22.727119) (preprint), [Zhou et al. 2025](https://doi.org/10.48550/arxiv.2512.17126) (preprint) and [Zhou et al. 2024](https://doi.org/10.48550/arxiv.2306.15006).

Efficiency and component ablations separate the gains of compression and learnable chunking (**Figure 13-12**). On 450,000-bp DNALongBench ETGP inputs at batch size 1, PFPTok+BERT compressed each window to 46.3 tokens versus 450,048 single-base tokens in NTv3-100M, cutting epoch time 12.7× (39.1 vs 495.1 s/epoch) and peak memory 36× (1.8 vs 65.0 GB VRAM; [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w))—a human 450 kb comparison kept distinct from the 4.5-Mb MTB whole-genome setting (1,149.30 vs 623,092 BPE tokens). On the 8-task Genomic Benchmarks suite, MergeDNA's equal-parameter ablation attributed +0.39 accuracy to the Local Encoder, +1.03 after adding MTR, and +1.57 after adding Adaptive MTM, reaching 90.87% top-1 accuracy ([Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032)).

![Pairs of bars for tokens, time and memory with prefix-free parsing far shorter, and accuracy that rises in three steps to 90.87 percent](../assets/figures/ch13_fig12_cost_and_gain.png)

**Figure 13-12. Compression lowers the cost, and learned merging raises the accuracy.** (a) Tokens in one human window of 450,000 bases, time for one epoch and peak GPU memory for PFPTok with BERT (teal) and for NTv3-100M (pale navy). Each pair is drawn as a share of its larger value. The two models also differ in design, so tokens alone do not explain the gap. (b) Mean accuracy on eight tasks as parts are added to MergeDNA. The numbers are gains over the baseline, and the last model reaches 90.87%. The axis starts at 89%. Data from [Testagrose et al. 2026](https://doi.org/10.1186/s13059-026-04363-w) and [Li et al. 2026b](https://doi.org/10.1609/aaai.v40i1.37032).

Tokenization also interacts with backbone architecture. Combining variable-length BPE with multi-resolution U-Nets breaks spatial alignment across pooling layers and triggers a severe splice-site collapse ([Karpinsky et al. 2026](https://doi.org/10.48550/arxiv.2606.30140)), while pairing fixed 6-mer tokens with 4× U-Net pooling causes a 24-nt periodic probability oscillation across sliding windows ([Ebbert et al. 2026](https://doi.org/10.1093/nar/gkag704))—interactions detailed in Chapter 15. **Table 13-2** matches each tokenizer to its target biological task and backbone.

**Table 13-2. Practical DNA tokenizer selection guide matched to biological task and neural backbone.**

| Target Biological Task or Regime | Recommended Tokenizer | Typical Compression | Key Trade-Off or Failure Mode | Representative Models |
|---|---|---|---|---|
| Clinical SNVs, indels, splice junctions, reverse-complement equivariance | Single-nucleotide (*k* = 1) | 1 bp/token | Longest sequence length; high quadratic attention and activation VRAM | GPN-MSA, HyenaDNA, Caduceus, Evo 2, NTv3 |
| Long-context generative modeling and scalable zero-shot VEP | Non-overlapping 6-mer + FNS | 6 bp/token | Indel frame shifts; requires FNS marginalization and phase-shift augmentation | GENERator-v2, CARBON, NT-v2 |
| Short-to-kilobase global classification (GUE, viral lineages, BERT encoders) | Frequency-balanced BPE (601–4,096 tokens) | ~4–6 bp/token | Cross-boundary splice fusion; 1.54% JASPAR overlap; incompatible with U-Net pooling | DNABERT-2, GROVER, GENA-LM, DNAGrinder |
| Heterogeneous loci mixing conserved motifs and abundant repeats | Learnable adaptive chunking or local token merging | ~4–9 bp/token (adaptive) | Extra routing or merging overhead; fewer multi-species checkpoints | DNAChunker, MergeDNA |
| Whole-genome bacterial AMR or 450 kb+ classification on modest GPUs | Prefix-Free Parsing (PFPTok) | ~900–9,700 bp/token | Elevated `[UNK]` rates (10.62%–20.15%) on polymorphic human haplotypes | PFPTok+BERT |
| Vocabulary-free encoder pretraining on multi-species windows | Fixed non-overlapping base patches | 16 bp/token | Fixed patch boundaries; designed for latent-space rather than 1-bp autoregressive decoding | GenoJEPA |

DNA tokenization is not neutral preprocessing; it is the first inductive bias in every genomic foundation model. Single-nucleotide streams protect base coordinates and strand symmetry, non-overlapping 6-mers with FNS pair 6× compression with 1-bp variant scoring, static BPE speeds global classification while blurring splice junctions, and learnable or prefix-free schemes adapt resolution to heterogeneous chromosomes. With tokenization established, Chapter 14 maps all six genomic language model families, traces transformer encoders from DNABERT through variant-aware and JEPA models, and shows how alignment conditioning reshapes non-coding variant interpretation.
