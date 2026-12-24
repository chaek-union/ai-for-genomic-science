# Chapter 13: DNA Language Models

Each human genome spans roughly 3.2 billion base pairs—about 98% non-coding—and harbors 4 to 5 million genetic variants per individual across millions of candidate regulatory elements active in more than 200 cell types. Interpreting which single-nucleotide variants (SNVs) alter transcriptional regulation requires reading each base inside its surrounding sequence neighborhood: the identical trinucleotide `CAG` can anchor a transcription factor binding motif inside a promoter, recruit cofactors inside a distal enhancer 50 kb away, or sit neutrally inside an intergenic repeat. Large genome-wide association studies routinely nominate thousands of correlated non-coding variants in linkage disequilibrium; even after conservation filtering narrows 15,000 candidates to 3,000, testing those variants experimentally at roughly USD 500 per variant would cost USD 1.5 million and still miss cell-type-specific or developmental effects. DNA language models apply the transformer machinery introduced in Chapter 11 and the self-supervised pretraining framework of Chapter 12 directly to genomic sequences across single and multiple species. These models learn contextual sequence statistics straight from billions of unlabeled nucleotides without hand-coded position weight matrices. Benchmarking between 2023 and 2026 proved that tokenization choices, pretraining corpus diversity, and multi-species MSA conditioning determine whether a DNA language model genuinely surpasses classical conservation scores. Comparing encoder-only architectures across standardized suites also reveals where subword compression helps and where single-base granularity remains indispensable. This chapter examines the first and second generations of encoder-based DNA language models—from DNABERT and DNABERT-2 to Nucleotide Transformer v1/v2, SegmentNT, GROVER, GENA-LM, SpeciesLM, and the MSA-conditioned GPN-MSA and GPN-Star families.

---

## Learning Objectives

After completing this chapter, you will be able to:

- Evaluate the empirical trade-offs across single-nucleotide, overlapping k-mer, non-overlapping k-mer, and byte-pair encoding (BPE) DNA tokenization strategies.
- Explain DNABERT's bidirectional transformer architecture, contiguous k-mer span masking, and unsupervised clustering of regulatory elements.
- Compare DNABERT-2, Nucleotide Transformer v1/v2, SegmentNT, GROVER, GENA-LM, ModernGENA, and SpeciesLM across parameter count, tokenization, context span, and pretraining corpora.
- Distinguish unaligned DNA language models from MSA-conditioned models (GPN, GPN-MSA, and GPN-Star) and interpret their performance on the TraitGym non-coding benchmark.
- Implement reproducible HuggingFace embedding and classification workflows for pretrained DNA language models while accounting for custom-module requirements.
- Critically interpret empirical case studies in non-coding variant prioritization and cross-species regulatory discovery while recognizing limits on context length, cell-type specificity, and structural variants.

---

## Tokenization Trade-Offs in DNA Sequences

Genomic DNA combines four nucleotides (`A`, `C`, `G`, `T`) into transcription factor binding sites (typically 6–20 bp), canonical dinucleotide splice signals (`GT`–`AG`), core promoter elements (`TATAAA`), and polyadenylation signals (`AATAAA`) without whitespace delimiters between functional units. Converting raw nucleotide strings into discrete input tokens for a transformer involves four distinct design strategies, each balancing sequence length, vocabulary sparsity, and single-base resolution. Single-nucleotide tokenization represents each base as its own token (vocabulary size 4 plus special tokens), preserving exact single-base coordinates for variant scoring and splice junctions at the cost of longer token sequences—an approach adopted by GPN, GPN-MSA, HyenaDNA, Caduceus, Evo 1/2, AIDO.DNA, and NTv3. Overlapping k-mer tokenization slides a width-*k* window by stride 1 (`ACGTAA`, `CGTAAC`, `GTAACG`, …), grouping local motif fragments while repeating every interior base across *k* neighboring tokens and expanding vocabulary exponentially as 4ᵏ. Non-overlapping k-mer tokenization steps by stride *k* (used in Nucleotide Transformer), shortening sequences *k*-fold at the risk of shifting every downstream token boundary when a single base is inserted or deleted. Data-driven byte-pair encoding (BPE) starts from single nucleotides and iteratively merges frequent adjacent pairs across a genomic corpus into variable-length subword tokens, compressing common motifs into single tokens while splitting rare sequences into smaller pieces. Controlled benchmarking across 2024 and 2025 disproved the early assumption that k-mer or subword tokenization is universally superior to single-nucleotide inputs (Figure 13-1(a)). On the 28-dataset GUE benchmark, replacing 4,101-token overlapping 6-mers with a 4,096-token BPE vocabulary lifted average score from 60.92 to 65.33, winning 21 of 28 datasets while cutting computational cost 3–4× because BPE removes overlapping token redundancy (Zhou et al. 2024). Tuning BPE vocabulary balance on the human genome (601 tokens in GROVER) similarly improved next-6-mer prediction to 2.0% compared with 0.6% for DNABERT-2's 4,096-token BPE and ≤0.4% for fixed k-mer schemes (Sanabria et al. 2024). Yet matched-seed ablations across 44 genomic tasks using identical Mamba backbones revealed a sharp task-dependent reversal (Figure 13-1(a)): single-nucleotide tokenization outperformed BPE on splice-site prediction by +0.2235 MCC (*p* < 10⁻⁴) and on promoter prediction by +0.0289 MCC (*p* < 10⁻⁴), whereas BPE gained an advantage only on viral lineage classification (+0.0726 MCC, *p* < 2 × 10⁻⁴, corresponding to −0.0726 for single-nucleotide minus BPE; Lindsey et al. 2025). Independent tokenization sweeps confirmed the same pinpoint-boundary effect on NT splice-donor classification, where 3-mer tokenization reached 0.9776 compared with 0.6612 for BPE (Zhou et al. 2025). Subword merges speed up global sequence-classification tasks by shortening context windows, whereas single-base tokenization prevents merged tokens from straddling exact exon–intron junctions or fragmenting unpredictably under single-base substitutions.

| Tokenization Unit (*k*-mer Width) | Vocabulary Size (4ᵏ) | Sequence Granularity | Computational Footprint |
|---|---:|---|---|
| Single nucleotide (*k* = 1) | 4 | Exact 1-bp resolution; zero boundary shift | Longest token sequence |
| 3-mer (*k* = 3) | 64 | Codon-scale; too short for most TF motifs | Low |
| 6-mer (*k* = 6) | 4,096 | Captures core hexamer motifs | Moderate |
| 9-mer (*k* = 9) | 262,144 | Sparse coverage of rare oligomers | High |
| 12-mer (*k* = 12) | 16,777,216 | Most 12-mers unobserved | Prohibitive |

<iframe src="../assets/interactive/ch13-tokenization-explorer.html" title="Interactive four-way DNA tokenization strategy explorer with 1-bp indel frame-shift toggle" loading="lazy" style="display:block;width:100%;height:750px;margin:1.5em 0 1em;border:0">

![Interactive DNA tokenization explorer comparing single-nucleotide, non-overlapping 6-mer, overlapping 6-mer, and BPE tokens with a 1-bp insertion boundary-shift toggle](../assets/interactive/ch13-tokenization-explorer.png)

</iframe>

Type any short DNA string or choose a promoter or splice-donor preset above to compare token counts across all four tokenization strategies. Toggle the 1-bp insertion button to watch non-overlapping 6-mers shift every downstream token boundary while single-nucleotide tokenization preserves exact single-base alignment.

---

## DNABERT and Bidirectional Masked Language Modeling

DNABERT was the first widely adopted genomic adaptation of the bidirectional BERT encoder introduced in Chapter 11 (Ji et al. 2021). Its architecture mirrors BERT-Base—12 transformer encoder layers, 768 hidden dimensions, 12 attention heads, and roughly 89 million parameters—processing up to 512 overlapping k-mer tokens (*k* = 3, 4, 5, or 6, yielding a vocabulary of 4ᵏ + 5, or 4,101 tokens for 6-mers) pretrained across 2.75 billion non-ambiguous bases of the human reference genome (GRCh38/hg38). Applying standard single-token masking to overlapping 6-mers would cause immediate information leakage: if only the middle token `CGTAAC` between `ACGTAA` and `GTAACG` were hidden, the overlapping five bases on each side would determine the missing 6-mer trivially without learning biological grammar. DNABERT prevented this shortcut by masking contiguous *k*-length spans of *k*-mers—masking roughly 15% of tokens during the first 100,000 training steps and increasing the masking rate to 20% during the final 20,000 steps—so the encoder must reconstruct the hidden span solely from flanking bidirectional context (Ji et al. 2021). Minimizing cross-entropy loss over billions of masked spans compelled DNABERT to learn local motif co-occurrence, nucleotide position preferences, coding periodicity, and regulatory boundaries without experimental labels. Inspecting pretrained DNABERT activations demonstrated that unsupervised masked reconstruction organizes genomic sequences along functional axes before any labeled fine-tuning occurs: in two-dimensional projections, promoters, canonical splice sites, repetitive elements, and conserved motifs separate into distinct clusters while attention heads highlight known transcription factor binding sites such as CTCF motifs (Ji et al. 2021). Fine-tuning DNABERT with lightweight classification heads delivered strong accuracy on proximal promoter detection, ChIP-seq transcription factor binding, and splice-site recognition with modest labeled data, and variant scoring highlighted functional regulatory mutations such as a 4-bp deletion disrupting a CTCF site near *MYO7A* and a single-nucleotide substitution altering a YY1 motif near *SUMF1* (Ji et al. 2021). Despite those milestones, DNABERT's 512-token ceiling, overlapping-k-mer compute overhead, and single-species human training set motivated a rapid second wave of encoder architectures.

<iframe src="../assets/interactive/ch13-span-masking.html" title="Interactive DNABERT contiguous 6-token span masking versus single-token overlap leakage explorer" loading="lazy" style="display:block;width:100%;height:484px;margin:1.5em 0 1em;border:0">

![Interactive comparison of single-token overlapping 6-mer masking leaking all six bases from neighbors versus DNABERT contiguous 6-token span masking hiding the central nucleotide](../assets/interactive/ch13-span-masking.png)

</iframe>

Switch between single-token masking and contiguous 6-token span masking above, or click any 6-mer position to shift the masked window. Notice how masking only one overlapping 6-mer leaves all six of its bases exposed by immediate flanking tokens, whereas masking six contiguous overlapping tokens completely hides the central target base.

<iframe src="../assets/animations/masked-dna.html" title="Two new DNA sequences whose six hidden bases are predicted from the neighbours on both sides" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![Two new DNA sequences whose six hidden bases are predicted from the neighbours on both sides](../assets/animations/masked-dna.png)

</iframe>

The animation trains a small one-layer model on simulated sequences, so every probability on the screen is computed. Six neighboring bases are hidden, which is the length of one 6-mer. The model guesses them from the bases on both sides, checks the hidden answer, and adjusts its weights. After 1,000 sequences it fills in `TATAAA` or `AATAAA` depending on the neighbors, although nobody labeled either motif. DNABERT learns from the same kind of exercise, with a Transformer and the human genome.

> **[Optional: The Math]**
>
> *Self-attention and multi-head routing in DNA encoders*
>
> Given a sequence of token embeddings `e_1, e_2, …, e_L` (dimension `d = 768` in BERT-Base encoders), each attention head projects tokens into Query, Key, and Value representations (`Q_i = W_Q × e_i`, `K_j = W_K × e_j`, `V_j = W_V × e_j`) and computes scaled compatibility scores between every pair of genomic positions:
>
> `score_ij = (Q_i ⋅ K_j) / √d_k`,   `attention_ij = exp(score_ij) / ∑_m exp(score_im)`
>
> Multiplying each position's Value vector by its normalized weight produces the context-integrated output `output_i = ∑_j attention_ij × V_j`. Running *h* parallel heads (12 in DNABERT) allows distinct projection subspaces to track motifs, GC composition, splice boundaries, and local repeats concurrently before combining them via `MultiHead(Q, K, V) = Concat(head_1, …, head_h) × W_O`. High attention between an exon–intron `GT` donor dinucleotide and flanking exonic enhancers generates testable hypotheses about sequence dependencies, yet attention weights alone do not prove physical protein binding or three-dimensional chromatin looping (Chapter 11).

<iframe src="../assets/interactive/ch13-ctcf-attention.html" title="Interactive CTCF motif self-attention heatmap under single-nucleotide mutations" loading="lazy" style="display:block;width:100%;height:788px;margin:1.5em 0 1em;border:0">

![Interactive 20x20 self-attention heatmap over a 20-bp DNA window showing concentrated attention across the intact CTCF core motif and dispersion under core mutations](../assets/interactive/ch13-ctcf-attention.png)

</iframe>

Click individual nucleotides along the 20-bp sequence above—or use the core and flanking mutation presets—to compare how disrupting the conserved CTCF motif (positions 5–12) scatters illustrative self-attention weights relative to a neutral flanking substitution.

---

## Second-Generation BERT-Family DNA Language Models

### DNABERT-2 and Nucleotide Transformer v1, v2, and SegmentNT

Second-generation encoder models attacked the compute, context-length, and species-diversity ceilings of original DNABERT through two complementary scaling strategies (Figure 13-1(b–c)). DNABERT-2 retained a compact 117M-parameter encoder while replacing overlapping 6-mers with a 4,096-token BPE vocabulary covering several kilobases per input without sixfold token redundancy (Zhou et al. 2024). Architecturally, DNABERT-2 swapped fixed 512-position embeddings for Attention with Linear Biases (ALiBi) to extrapolate past training lengths, integrated FlashAttention, and adopted GEGLU gated feedforward layers, pretraining across 135 species spanning major taxonomic lineages (32.49 billion bases, totaling 262 billion training tokens). On the 28-dataset GUE benchmark (Figure 13-1(b)), DNABERT-2 reached an average score of 66.80, matching the 2.5-billion-parameter Nucleotide Transformer multispecies checkpoint (66.93) with 21× fewer parameters (117M versus 2,537M) and roughly 92× less pretraining GPU time, while running 3.25× more compute-efficiently than DNABERT-6 (60.51) and winning 23 of 28 datasets by ~6 points (relative FLOPs: 1.00× DNABERT-2, 3.25× DNABERT-6, and 19.44× NT-2.5B-multi; Zhou et al. 2024). In parallel, the Nucleotide Transformer family systematically varied parameter scale, human population diversity, and phylogenetic breadth (Dalla-Torre et al. 2025). First-generation NT-v1 models tokenized DNA into non-overlapping 6-mers (stride 6, vocabulary 4,104, 1,000 tokens = 6 kb) across four checkpoints: `500M-human-ref` (480M actual parameters, 3.2B nt), `500M-1000G` (480M actual parameters) and `2.5B-1000G` (2,537M parameters; 3,202 human genomes from the 1000 Genomes Project, 20.5 trillion nt), and `2.5B-multispecies` (2,537M parameters; 850 species, 174B nt). Controlled GUE comparisons showed that phylogenetic breadth outweighed raw human population volume or parameter count: `NT-500M-human` averaged 55.43, `NT-500M-1000G` averaged 58.23, `NT-2.5B-1000G` averaged 61.41, and `NT-2.5B-multispecies` rose to 66.93 (Zhou et al. 2024; Dalla-Torre et al. 2025). Second-generation NT-v2 checkpoints (50M, 100M, 250M, and 500M multispecies) introduced RoPE, bias-free SwiGLU blocks, and 2,048-token (12 kb) windows; at 10× fewer parameters than NT-2.5B, NT-v2-250M reached the highest NT-18 average MCC (0.769 versus 0.665 for BPNet; Figure 13-1(b); Dalla-Torre et al. 2025). Pairing a Nucleotide Transformer encoder with a 1D U-Net decoder, SegmentNT extended annotation to 14 genomic element classes (exons, introns, splice sites, promoters, enhancers, and UTRs) at single-nucleotide resolution up to 50 kb (700,000 simultaneous predictions) and generalized across 20 unseen animal and plant species (Almeida et al. 2025).

<iframe src="../assets/animations/dna-tokens.html" title="The same DNA sequence cut into 19 overlapping 6-mers and into 10 BPE tokens" loading="lazy" style="display:block;width:100%;height:534px;margin:1.5em 0 1em;border:0">

![The same DNA sequence cut into 19 overlapping 6-mers and into 10 BPE tokens](../assets/animations/dna-tokens.png)

</iframe>

The animation cuts one 24-base sequence in both ways. A 6-mer window gives one token at every position, so most bases are repeated in six tokens. BPE starts from single bases, counts which neighboring tokens occur together most often in 12 simulated sequences, merges that pair, and counts again. `ACGTAA`, which was placed in these sequences many times, becomes one token, and the 24 bases need 10 tokens instead of 19.

### GROVER, GENA-LM, ModernGENA, and SpeciesLM

Four complementary encoder designs refined vocabulary construction, context span, and taxonomic conditioning beyond DNABERT-2 and Nucleotide Transformer. GROVER (Genome Rules Obtained Via Extracted Representations) trained a 12-layer BERT encoder exclusively on human genome sequence (hg19) using a frequency-balanced 601-token BPE vocabulary, 510-token input windows averaging roughly 2.1 kb, and a 2.2% masking rate (Sanabria et al. 2024). GROVER reached 99.6% MCC on the Prom300 promoter benchmark and 60% MCC on CTCF binding, while transparently documenting a vital control: a simple TF-IDF bag-of-tokens baseline already achieves 87% MCC on NT-promoter classification. Compositional k-mer frequencies therefore drive a large fraction of benchmark accuracy unless baselines test for sequence syntax explicitly. Because GROVER pretrains strictly on one-dimensional DNA sequence without Hi-C contact matrices, any three-dimensional enhancer–promoter analysis requires pairing GROVER representations with external chromatin-contact or perturbation data. GENA-LM (110M and 336M BERT and BigBird sparse-attention models) used a 32,000-token BPE vocabulary pretrained on the telomere-to-telomere T2T-CHM13 assembly enriched with 1000 Genomes SNPs and multispecies corpora (480B to 1,072B bp), expanding single-pass context from 4.5 kb to 36 kb and extending further via Recurrent Memory Transformers (Fishman et al. 2024). Its successor ModernGENA adopted a ModernBERT architecture (135M and 377M parameters with RoPE and FlashAttention) pretrained across 443 vertebrate RefSeq assemblies (353.6B bp), confirming steep pretraining gains on NT-18 where MCC rose from 0.420 randomly initialized to 0.671 pretrained (Aspidova et al. 2026). To prevent species-specific codon and motif rules from blurring across distant taxa, SpeciesLM prepended explicit species tokens during masked language modeling across 1,500 fungal genomes (806 species), recovering conserved 3′ UTR regulatory motifs in held-out species where sequence alignments break down (Karollus et al. 2024; Figure 13-1(c)). Parallel clade-focused models extended these architectures to crop and plant genomes, including AgroNT (reaching maize expression R² = 0.54 in Boshar et al. 2025) and PlantCaduceus (Benegas et al. 2025).

![DNA tokenization ablations, BERT-family efficiency frontier, and pretraining corpus diversity](../assets/figures/chapter13_figure1_dna_lm_landscape_tokenization.png)

**Figure 13-1. DNA tokenization ablations, BERT-family efficiency frontier, and pretraining corpus diversity.** (a) Matched-seed Mamba tokenization ablations across 44 tasks (single-nucleotide minus BPE MCC; Lindsey et al. 2025), showing single-nucleotide advantages on splice sites (+0.2235, *p* < 10⁻⁴) and promoters (+0.0289, *p* < 10⁻⁴) versus a BPE advantage on viral classification (−0.0726), paired with DNABERT-2 matched GUE BPE versus 6-mer scores (65.33 vs 60.92, winning 21/28 datasets at 3–4× lower compute; Zhou et al. 2024) and GROVER next-6-mer accuracy (2.0% vs 0.6% DNABERT-2 and ≤0.4% k-mer; Sanabria et al. 2024). (b) Parameter–compute–accuracy frontier on GUE across BERT-family models (DNABERT-6 89M / 60.51 / 3.25× FLOPs, NT-500M-human 480M / 55.43, NT-500M-1000G 480M / 58.23, NT-2.5B-1000G 2,537M / 61.41, NT-2.5B-multi 2,537M / 66.93 / 19.44× FLOPs, and DNABERT-2 117M / 66.80 / 1.00× FLOPs, 21× fewer parameters than NT-2.5B-multi), with a dedicated NT-18 side panel comparing NT-v2-250M (0.769 MCC) against BPNet (0.665; Dalla-Torre et al. 2025). (c) Four-tier pretraining corpus ladder from single reference genomes to population WGS, multi-species unaligned corpora, and whole-genome MSAs.

---

## MSA-Conditioned DNA Language Models: GPN, GPN-MSA, and GPN-Star

Training unaligned multi-species encoders forces the network to rediscover orthology implicitly from ~3.3% constrained bases buried inside ~50% repetitive DNA (Chapter 12). The Genomic Pretrained Network (GPN) family took a direct comparative-genomics route (Figure 13-2(a)). Original GPN trained a 25-block dilated convolutional single-nucleotide MLM across *Arabidopsis thaliana* and 7 Brassicales plant genomes; its lowest 0.1% zero-shot log-likelihood ratios were enriched 5.5-fold among rare population variants, and combining its lowest 1% scores with linkage disequilibrium achieved 10.3-fold enrichment for AraGWAS trait hits (Benegas et al. 2023). Extending this principle to human clinical genetics, GPN-MSA conditioned an 86M-parameter 12-layer RoFormer directly on a 128-bp human window paired column-wise with 89 non-human vertebrates from a 100-way whole-genome MSA (WGA), intentionally excluding the 10 closest primate species so the model cannot copy nearly identical human bases trivially (Benegas et al. 2025). Masking only the human target column, GPN-MSA trained in roughly 3.5 hours on 4 A100 GPUs and computed strand-averaged zero-shot log-likelihood ratios (`LLR = log P(alt) − log P(ref)`) across all ~9 billion possible human SNVs, outperforming NT-2.5B and HyenaDNA across ClinVar, OMIM, and gnomAD while accurately scoring canonical non-coding pathogenic alleles such as the *SHH* limb-enhancer variant `rs606231231` and the *F7* regulatory variant `rs1367115848` (Benegas et al. 2025). Expanding comparative depth further, GPN-Star introduced a 200M-parameter phylogeny-aware transformer applying clade-pooled cross-attention over vertebrate (V), mammal (M), and primate (P) whole-genome MSAs alongside neutral-site calibrated scores (`cLLR`), matching the protein model ESM-1b on ClinVar missense variants, leading OMIM, HGMD, and GWAS non-coding benchmarks, and expanding UK Biobank DeepRVAT rare-variant gene discoveries from 383 to 402 genes (Ye et al. 2026). Systematic evaluation on TraitGym (113 Mendelian non-coding traits and 83 complex traits; random baseline 0.10 AUPRC) settled a widespread misconception about whether DNA language models outperform classical conservation scores (Figure 13-2(b); Benegas et al. 2025). Unaligned DNA language models scored modestly zero-shot on Mendelian non-coding SNVs—NT-2.5B-multi 0.188, AIDO.DNA-7B 0.173, HyenaDNA-160k 0.165, and Caduceus 0.135 (with region-focused SpeciesLM reaching 0.327 and GPN-Promoter 0.422)—falling substantially behind traditional conservation scores such as CADD and phyloP. That pattern mirrors Dalla-Torre et al. (2025), where GERP (0.717) edged out zero-shot NT (0.708) on meQTLs and CADD (0.997) exceeded NT (0.975) on ClinVar. By contrast, MSA-conditioned GPN-MSA achieved 0.694 AUPRC on TraitGym Mendelian traits and 0.212 on complex traits (versus 0.136 for NT-2.5B-multi, 0.135 for SpeciesLM, 0.118 for HyenaDNA-160k, 0.117 for Caduceus, 0.112 for GPN-Promoter, and 0.109 for AIDO.DNA-7B), confirming that coupling whole-genome MSAs with local sequence grammar surpasses both single-column conservation scores and much larger unaligned encoders on human non-coding SNVs (Benegas et al. 2025).

![MSA-conditioned GPN-MSA and GPN-Star architecture and TraitGym zero-shot non-coding benchmarks](../assets/figures/chapter13_figure2_gpn_msa_alignment_vs_unaligned.png)

**Figure 13-2. MSA-conditioned DNA language models and TraitGym zero-shot non-coding benchmarks.** (a) Architecture of GPN-MSA (86M 12-layer RoFormer, 128-bp window across 89 non-human vertebrates from a 100-way WGA excluding the 10 closest primates, trained in ~3.5 h on 4 A100 GPUs to score all ~9B human SNVs via strand-averaged `LLR = log P(alt) − log P(ref)`; Benegas et al. 2025) and phylogeny-aware extension GPN-Star (200M parameters across vertebrate, mammal, and primate MSAs with neutral-calibrated `cLLR`, lifting UK Biobank DeepRVAT discoveries from 383 to 402 genes; Ye et al. 2026). (b) TraitGym zero-shot non-coding variant-effect AUPRC across 113 Mendelian traits and 83 complex traits (baseline 0.10; Benegas et al. 2025), contrasting MSA-conditioned GPN-MSA (0.694 / 0.212) against region-focused GPN-Promoter (0.422 / 0.112) and SpeciesLM (0.327 / 0.135) and unaligned genome-wide models NT-2.5B-multi (0.188 / 0.136), AIDO.DNA-7B (0.173 / 0.109), HyenaDNA-160k (0.165 / 0.118), and Caduceus (0.135 / 0.117).

<iframe src="../assets/interactive/ch13-variant-scoring.html" title="Interactive DNA language model variant scoring pipeline comparing SNVs and indels" loading="lazy" style="display:block;width:100%;height:652px;margin:1.5em 0 1em;border:0">

![Interactive DNA language model variant scoring pipeline contrasting causal full-sequence likelihood scoring for BRCA1 c.5266dupC frameshift indels against single-mask MLM LLR scoring for SNVs](../assets/interactive/ch13-variant-scoring.png)

</iframe>

Compare the three variant regimes above to trace why single-nucleotide substitutions can be scored in one bidirectional `[MASK]` pass (as in GPN-MSA), whereas length-changing frameshift indels such as *BRCA1* `c.5266dupC` require two full-sequence likelihood passes in an autoregressive causal model (as in Evo 2, Chapter 14).

---

## Model Comparison and Practical Workflows

Selecting an encoder-based DNA language model requires matching tokenization, context window, and evolutionary training data to the target biological task. No single checkpoint dominates every benchmark: multi-species subword encoders lead fine-tuned classification suites (GUE and NT-18), MSA-conditioned encoders lead zero-shot human SNV prioritization (TraitGym and ClinVar), and U-Net decoders (SegmentNT) support base-resolution annotation across 50 kb. In practical Python workflows, pretrained checkpoints are loaded through the HuggingFace `transformers` library for embedding extraction or supervised fine-tuning on chromosome-held-out datasets. Practitioners should account for custom-module flags and software dependencies when loading checkpoints. Models built on standard HuggingFace architectures such as Nucleotide Transformer v2 or ModernGENA load smoothly across current PyTorch versions. Models shipping custom attention code—such as `zhihan1996/DNABERT-2-117M`—require setting `trust_remote_code=True`, return tuple outputs `(hidden_states, ...)` in custom configs, and can hit pinned Triton or FlashAttention compatibility constraints (Aspidova et al. 2026). For variant scoring, reference and alternate allele sequences should be centered on the variant inside identical flanking coordinates, scored across both forward and reverse-complement strands, and validated on chromosome-disjoint test splits so paralogs or repetitive elements do not leak across folds. Embedding-based exploratory analysis pairs sequence-level pooled vectors with cosine similarity or UMAP visualization, while fine-tuned classifiers output calibrated probabilities or reference-versus-alternate deltas for downstream prioritization.

| Model | Year | Parameters | Tokenization | Pretraining Corpus | Context Span | Core Strength |
|---|---|---|---|---|---|---|
| DNABERT | 2021 | ~89M | Overlapping 3–6-mer (4,101) | Human hg38 (2.75B bp) | 512 tokens (~517 bp) | Pioneer DNA BERT encoder; motif attention |
| DNABERT-2 | 2024 | 117M | BPE (4,096) | 135 species (32.49B bp) | Variable (ALiBi extrapolation) | High GUE efficiency (66.80 at 1× FLOPs) |
| NT-v1 | 2025 | 500M–2.5B | Non-overlapping 6-mer (4,104) | Human / 3,202 1000G / 850 species | 1,000 tokens (6 kb) | Large-scale multi-species scaling study |
| NT-v2 | 2025 | 50M–500M | Non-overlapping 6-mer (4,104) | 850 species (174B nt) | 2,048 tokens (12 kb) | RoPE + SwiGLU; NT-v2-250M 0.769 NT-18 MCC |
| SegmentNT | 2025 | NT + 1D U-Net | Non-overlapping 6-mer → 1 bp | Multi-species + 14 annotations | Up to 50 kb | Base-resolution annotation across 20 unseen species |
| GROVER | 2024 | ~86M (12L) | Frequency-balanced BPE (601) | Human hg19 | 510 tokens (~2.1 kb) | Optimal human BPE vocabulary; TF-IDF baseline check |
| GENA-LM | 2024 | 110M–336M | BPE (32,000) | T2T-CHM13 + 1000G + multispecies | 4.5–36 kb (BigBird/RMT) | Long-window encoder with sparse/memory attention |
| ModernGENA | 2026 | 135M–377M | BPE | 443 vertebrate RefSeq (353.6B bp) | ModernBERT + RoPE/Flash | Clean HuggingFace compatibility; strong NT-18 gain |
| SpeciesLM | 2024 | Encoder MLM | Species-conditioned k-mer | 1,500 fungal genomes (806 spp) | Proximal regulatory | Unaligned motif recovery in held-out species |
| GPN-MSA | 2025 | 86M | Single-nucleotide | 100-vertebrate WGA (89 non-human) | 128 bp MSA | Zero-shot human SNV leader (TraitGym 0.694) |
| GPN-Star | 2026 | 200M | Single-nucleotide | V/M/P phylogenetic WGAs | Clade-pooled MSA | Phylogeny-aware cLLR; DeepRVAT 383 → 402 genes |

```python
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

model_name = "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

sequence = "ACGTAACGGTACGTATATAAAAGGCCTAGCTAG"
inputs = tokenizer(sequence, return_tensors="pt", truncation=True)

with torch.no_grad():
    outputs = model(**inputs)
    # Extract token embeddings; custom modules such as DNABERT-2 may return outputs[0]
    embeddings = outputs.last_hidden_state
    pooled = embeddings.mean(dim=1)  # Sequence-level representation

# For supervised fine-tuning on labeled regulatory sequences:
classifier = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    trust_remote_code=True,
)
```

---

## Empirical Case Studies: Non-Coding Variant Prioritization and Cross-Species Motif Discovery

### Case Study 1: Mendelian and Complex-Trait Non-Coding Variant Prioritization

Interpreting rare and common non-coding variants in complex neurodevelopmental and Mendelian disorders requires distinguishing carefully between coding exome discoveries and non-coding GWAS loci. In autism spectrum disorder, whole-exome sequencing of 35,584 individuals identified 102 risk genes driven primarily by rare protein-altering mutations (Satterstrom et al. 2020), whereas genome-wide association testing across 18,381 cases and 27,969 controls identified 5 genome-wide significant non-coding loci plus 7 additional loci through multi-trait analysis (Grove et al. 2019). Pinpointing causal regulatory alleles inside non-coding linkage blocks or patient whole genomes is where DNA language models enter clinical and statistical genetics workflows. In fine-tuned promoter and regulatory evaluations, DNABERT prioritized functional non-coding mutations disrupting transcription factor binding, including a 4-bp deletion abolishing a CTCF motif near *MYO7A* and a single-nucleotide substitution disrupting a YY1 motif near *SUMF1* (Ji et al. 2021). Scaling to genome-wide zero-shot prioritization across 113 Mendelian non-coding traits in TraitGym (Figure 13-2(b)), MSA-conditioned GPN-MSA achieved 0.694 AUPRC—more than triple the accuracy of unaligned NT-2.5B-multi (0.188) or HyenaDNA-160k (0.165)—and sharply pinpointed canonical non-coding disease alleles such as the *SHH* ZRS enhancer mutation `rs606231231` (preaxial polydactyly) and the coagulation factor VII regulatory variant `rs1367115848` (Benegas et al. 2025). On complex non-disease traits in TraitGym, zero-shot performance remains far more modest (0.212 AUPRC for GPN-MSA and 0.11–0.14 for unaligned models), confirming that computational scores nominate candidate regulatory variants that still require genetic colocalization, segregation analysis, and experimental validation via MPRA or CRISPR perturbation before establishing causality. Extending evolutionary modeling across primate, mammalian, and vertebrate clades in GPN-Star further demonstrated how improved non-coding scores translate into cohort-level gene discovery by lifting UK Biobank DeepRVAT hits from 383 to 402 genes (Ye et al. 2026). Even with these advances, sequence-derived priors must always be integrated with allele frequencies, family segregation, and tissue-matched epigenomic evidence in clinical reporting.

### Case Study 2: Cross-Species Regulatory Discovery Without Epigenomic Maps

Most non-model organisms lack ENCODE-scale ChIP-seq, ATAC-seq, or CAGE atlases, testing whether multi-species DNA language models can map regulatory syntax across evolutionary divergence. Three published studies demonstrate both the reach and decay limits of cross-species transfer. Across 1,500 fungal genomes spanning 806 species, SpeciesLM conditioned masked language modeling on species identity and accurately reconstructed the Puf3 RNA-binding regulatory motif inside 3′ untranslated regions (UTRs) of held-out *Saccharomyces cerevisiae*, even though sequence homology across those 3′ UTRs disappears beyond the *Saccharomyces* genus (Karollus et al. 2024). Across metazoans, fine-tuning GENA-LM promoter classifiers exclusively on human sequences yielded cross-species F1 scores near 0.95 on macaque, mouse, rat, and dog, 0.85 on chicken and zebrafish, and 0.70 on fruit fly and worm (Fishman et al. 2024). At single-nucleotide resolution, SegmentNT extended 14-class genome annotation across 20 unseen animal and plant species without species-specific retraining (Almeida et al. 2025). Across evolutionary scales, these empirical benchmarks show that multi-species pretraining captures conserved promoter, splice, and untranslated-region grammar transferable to sparsely profiled species, while accuracy declines predictably as lineage-specific *cis*-regulatory wiring diverges. For species distant from vertebrates, combining multi-species embeddings with even small target-species RNA-seq or ATAC-seq fine-tuning sets remains essential to calibrate species-specific enhancers and promoters.

---

## Limitations and Trajectory of BERT-Style DNA Language Models

Five structural limitations constrain encoder-only BERT-family DNA language models and motivate the next-generation architectures of Chapter 14. First, quadratic `O(L²)` self-attention restricts most bidirectional encoders to windows between 512 bp and 36 kb (or 128 bp in GPN-MSA), leaving megabase-scale topologically associating domains (TADs) and distal enhancer–promoter loops outside a single attention pass. Second, models trained purely on DNA sequence remain blind to cellular state: an identical sequence window is an active enhancer in neural progenitors and stays epigenetically silenced in hepatocytes, so cell-type-specific prediction requires coupling DNA representations to chromatin accessibility, histone tracks, or single-cell states. Third, masked single-position log-likelihood ratios handle single-nucleotide substitutions cleanly yet break down on insertions, deletions, inversions, and large structural variants that shift k-mer or BPE token boundaries across the sequence. Fourth, interpretability remains partial: attention heatmaps and GROVER's 87% TF-IDF promoter baseline demonstrate that sequence models can exploit coarse GC composition alongside genuine transcription factor motifs unless audited through perturbation or sparse autoencoders. Fifth, unaligned whole-genome models inherit reference-assembly bias and spend most pretraining capacity modeling repetitive DNA unless guided by whole-genome MSAs (GPN-MSA/GPN-Star), sparse-attention compression, or sub-quadratic megabase architectures capable of reading full regulatory domains at single-nucleotide resolution. Overcoming the quadratic length ceiling while preserving single-base sensitivity for indels and distal loops defines the architectural transition explored in Chapter 14.

---

## Key Takeaways

- DNA tokenization involves an empirical trade-off (Figure 13-1(a)): BPE boosts GUE accuracy (65.33 vs 60.92, winning 21/28 datasets at 3–4× lower compute; Zhou et al. 2024), whereas matched-seed single-nucleotide models outperform BPE on splice sites (+0.2235 MCC) and promoters (+0.0289 MCC; Lindsey et al. 2025).
- DNABERT (~89M params, 4,101 overlapping 6-mers, 512 tokens) introduced contiguous *k*-length span masking (15% → 20%) to prevent overlapping-token leakage and showed unsupervised clustering of promoters, splice sites, and motifs (Ji et al. 2021).
- DNABERT-2 (117M, 4,096 BPE, ALiBi, FlashAttention, GEGLU, 135 species / 32.49B bp) matched NT-2.5B-multi on GUE (66.80 vs 66.93) with 21× fewer parameters and ~92× less pretraining GPU time (Zhou et al. 2024; Figure 13-1(b)).
- Nucleotide Transformer v2 (250M, RoPE, SwiGLU, 12 kb) reached 0.769 NT-18 MCC at 10× fewer parameters than NT-2.5B, while SegmentNT added a 1D U-Net decoder for 14-class base-level annotation up to 50 kb across 20 unseen species (Dalla-Torre et al. 2025; Almeida et al. 2025).
- GROVER (601 BPE tokens, hg19, ~2.1 kb) revealed that TF-IDF token counts alone reach 87% MCC on NT-promoter, while GENA-LM (up to 36 kb), ModernGENA (443 vertebrates), and SpeciesLM (806 fungi) expanded context length and species conditioning (Sanabria et al. 2024; Fishman et al. 2024; Karollus et al. 2024; Aspidova et al. 2026).
- Unaligned DNA language models trail classical conservation tools (CADD, phyloP, GERP) on human non-coding SNVs (TraitGym Mendelian zero-shot NT-2.5B 0.188, HyenaDNA 0.165, Caduceus 0.135), whereas MSA-conditioned GPN-MSA (0.694) and phylogeny-aware GPN-Star (200M, DeepRVAT 383 → 402 genes) combine evolutionary constraint with local sequence syntax to lead non-coding SNV prioritization (Benegas et al. 2025; Ye et al. 2026; Figure 13-2).

---

## Key Terms

| Term | Definition |
|---|---|
| ALiBi (Attention with Linear Biases) | Distance-dependent linear penalty on attention scores used in DNABERT-2 to handle variable-length DNA sequences beyond training length. |
| Byte-Pair Encoding (BPE) | Data-driven subword tokenizer merging frequent nucleotide pairs into variable-length tokens (4,096 in DNABERT-2; 601 in GROVER; 32,000 in GENA-LM). |
| Contiguous span masking | Masking *k* consecutive overlapping k-mer tokens simultaneously in DNABERT so neighboring overlapping tokens do not leak the hidden sequence. |
| DNABERT / DNABERT-2 | First-generation human overlapping-k-mer DNA encoder (~89M) and second-generation 135-species BPE + ALiBi + FlashAttention encoder (117M). |
| GENA-LM / ModernGENA | Long-window BPE DNA encoders (4.5–36 kb BigBird/RMT on T2T-CHM13 in GENA-LM; ModernBERT across 443 vertebrate assemblies in ModernGENA). |
| GPN / GPN-MSA / GPN-Star | Single-nucleotide DNA language models advancing from Brassicales plants (GPN) to 100-vertebrate whole-genome MSA conditioning (GPN-MSA, 86M) and phylogeny-aware clade attention (GPN-Star, 200M). |
| GROVER | Human sequence-only 12-layer BERT encoder using a frequency-balanced 601-token BPE vocabulary (~2.1 kb window, 2.2% masking). |
| Log-likelihood ratio (LLR) | Zero-shot variant score `log P(alt | context) − log P(ref | context)` quantifying how strongly an alternate allele deviates from learned sequence statistics. |
| Nucleotide Transformer (NT-v1 / NT-v2) | Multi-species non-overlapping 6-mer transformer family scaling from 50M to 2.5B parameters (6 kb in v1; RoPE, SwiGLU, and 12 kb in v2). |
| SegmentNT | Nucleotide Transformer encoder coupled to a 1D U-Net decoder predicting 14 functional element classes at 1-bp resolution across up to 50 kb. |
| SpeciesLM | Species-conditioned fungal DNA masked language model (1,500 genomes / 806 species) recovering regulatory motifs where sequence homology breaks down. |
| TraitGym | Benchmark of 113 Mendelian and 83 complex human non-coding traits evaluating zero-shot variant effect prediction against conservation baselines. |

---

## Discussion Questions

### Conceptual Questions

1. Contrast single-nucleotide, overlapping k-mer, non-overlapping k-mer, and BPE DNA tokenization using empirical findings from Zhou et al. (2024) and Lindsey et al. (2025). Why does BPE accelerate global classification on GUE while underperforming single-nucleotide tokens by 0.2235 MCC on splice sites?

2. Explain why masking a single isolated 6-mer token in DNABERT creates trivial information leakage, and show how contiguous *k*-length span masking forces the encoder to learn flanking regulatory context.

3. DNABERT-2 (117M parameters, 135 species) matches NT-2.5B-multi (2,537M parameters, 850 species) on GUE (66.80 versus 66.93) using 21× fewer parameters and ~92× less GPU time, while NT-v2-250M achieves 0.769 MCC on NT-18 at 10× fewer parameters than NT-2.5B. Identify the architectural, tokenization, and training-corpus choices responsible for these efficiency gains.

4. A researcher plans to score a candidate variant inside a distal enhancer located 500 kb from its target gene. Evaluate why every encoder-only BERT-family model in this chapter (DNABERT, DNABERT-2, NT-v2, GROVER, GENA-LM, and GPN-MSA) faces a fundamental limitation for linking that variant directly to its target promoter.

5. On TraitGym Mendelian non-coding SNVs, zero-shot NT-2.5B-multi (0.188), HyenaDNA-160k (0.165), and Caduceus (0.135) trail traditional conservation scores (CADD and phyloP), whereas GPN-MSA reaches 0.694 AUPRC. Explain why unaligned eukaryotic DNA language models underperform conservation scores on human non-coding SNVs and how whole-genome MSA conditioning reverses that gap.

6. GROVER reported that simple TF-IDF token frequencies already reach 87% MCC on NT-promoter classification (Sanabria et al. 2024). Explain what this baseline reveals about sequence-classification benchmarks and how researchers should design controls to separate compositional cues from regulatory syntax.

7. Why did GPN-MSA intentionally exclude the 10 closest primate species from its 100-vertebrate whole-genome MSA when training to reconstruct masked human nucleotides, and how does GPN-Star extend evolutionary modeling across vertebrate, mammal, and primate trees?

8. If you fine-tune DNABERT-2 or NT-v2 on liver H3K27ac enhancers, explain why the resulting model will struggle to distinguish brain-specific enhancers from liver-specific enhancers, and specify what additional modalities are required.

### Discussion Questions

1. Clinical geneticists reviewing a rare-disease patient encounter a non-coding variant with a strongly deleterious GPN-MSA score and high conservation, yet no prior ClinVar entry or functional assay. Outline what evidence beyond a DNA language model score is required before reporting the variant clinically.

2. Comparing autism spectrum disorder exome studies (102 coding risk genes; Satterstrom et al. 2020) with ASD GWAS (5 genome-wide significant loci; Grove et al. 2019) illustrates the difference between high-penetrance coding mutations and polygenic non-coding effects. Discuss why zero-shot DNA language models currently perform far better on Mendelian non-coding traits (0.694 AUPRC) than on complex non-coding traits (0.212 AUPRC) in TraitGym.

3. Training NT-2.5B required 28 days on 128 A100 GPUs, whereas GPN-MSA trained in ~3.5 hours on 4 A100 GPUs by conditioning on existing whole-genome MSAs. Debate the trade-offs between MSA-conditioned models (high compute efficiency, dependence on WGA coverage and reference regions) and unaligned models (generalizable to unalignable or lineage-specific elements like fungal 3′ UTRs in SpeciesLM).

4. Reference genomes and 100-vertebrate MSAs underrepresent human pangenomic diversity and structural haplotypes across global populations. Discuss how pangenome references and T2T-CHM13 variation (as explored in GENA-LM) can reduce population bias in DNA language models.

5. Single-position masked log-likelihood ratios work cleanly for SNVs but break down on insertions, deletions, and structural variants. Discuss whether the field should maintain specialized architectures per variant class or move toward unified single-nucleotide causal and hybrid models (introduced in Chapter 14).

---

## Further Reading

- Almeida, B. P. de et al. (2025). SegmentNT: annotating the genome at single-nucleotide resolution with DNA foundation models. *Nature Methods* ([DOI](https://doi.org/10.1038/s41592-025-02700-8)).
- Aspidova, A. et al. (2026). ModernGENA: modernizing encoder-only genomic language models across vertebrate genomes. *Preprint*.
- Benegas, G., Batra, S. S., & Song, Y. S. (2023). DNA language models are powerful predictors of genome-wide variant effects. *PNAS*, 120(44), e2311219120 ([DOI](https://doi.org/10.1073/pnas.2311219120)).
- Benegas, G., Albors, C., Aw, A. J., Ye, C., & Song, Y. S. (2025). A DNA language model based on multispecies alignment predicts the effects of genome-wide variants. *Nature Biotechnology*, 43, 1962–1968 ([DOI](https://doi.org/10.1038/s41587-024-02511-w)).
- Benegas, G., Ye, C., Albors, C., Li, J. C., & Song, Y. S. (2025). Genomic language models: opportunities and challenges. *Trends in Genetics*, 41(4), 286–302 ([DOI](https://doi.org/10.1016/j.tig.2024.11.013)).
- Benegas, G. et al. (2025). Benchmarking DNA language models for human non-coding variant effect prediction with TraitGym. *Preprint*.
- Boshar, S. et al. (2025). Nucleotide Transformer v3: unified megabase pretraining and functional post-training. *Preprint*.
- Dalla-Torre, H., Gonzalez, L., Mendoza-Revilla, J., Lopez Carranza, N., Grzywaczewski, A. H., Oteri, F., Dallago, C., Trop, E., de Almeida, B. P., Sirelkhatim, H., Richard, G., Skwark, M., Beguir, K., Lopez, M., & Pierrot, T. (2025). Nucleotide Transformer: building and evaluating robust foundation models for human genomics. *Nature Methods*, 22, 287–297 ([DOI](https://doi.org/10.1038/s41592-024-02523-z)).
- Fishman, V., Kuratov, Y., Petrov, M., Shmelev, A., Shepelin, D., Chekanov, N., Kardymon, O., & Burtsev, M. (2024). GENA-LM: a family of open-source foundational DNA language models for long sequences. *Nucleic Acids Research*, 53(2), gkae1310 ([DOI](https://doi.org/10.1093/nar/gkae1310)).
- Grove, J. et al. (2019). Identification of common genetic risk variants for autism spectrum disorder. *Nature Genetics*, 51(3), 431–444 ([DOI](https://doi.org/10.1038/s41588-019-0344-8)).
- Ji, Y., Zhou, Z., Liu, H., & Davuluri, R. V. (2021). DNABERT: pretrained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics*, 37(15), 2112–2120 ([DOI](https://doi.org/10.1093/bioinformatics/btab083)).
- Karollus, A., Hingerl, J., Gankin, D., Grosshauser, M., Klemon, K., & Gagneur, J. (2024). Species-aware DNA language models capture regulatory elements and their evolution. *Genome Biology*, 25, 83 ([DOI](https://doi.org/10.1186/s13059-024-03221-x)).
- Lindsey, L. et al. (2025). Systematic evaluation of DNA tokenization in state-space genomic language models. *Bioinformatics*.
- Sanabria, M., Hirsch, J., Joubert, P. M., & Poetsch, A. R. (2024). DNA language model GROVER learns sequence context in the human genome. *Nature Machine Intelligence*, 6, 911–923 ([DOI](https://doi.org/10.1038/s42256-024-00872-0)).
- Satterstrom, F. K. et al. (2020). Large-scale exome sequencing study implicates both developmental and functional changes in the neurobiology of autism. *Cell*, 180(3), 568–584.e23 ([DOI](https://doi.org/10.1016/j.cell.2019.12.036)).
- Simon, E., Swanson, K., & Zou, J. (2024). Language models for biological research: a primer. *Nature Methods*, 21, 1422–1429 ([DOI](https://doi.org/10.1038/s41592-024-02354-y)).
- Ye, C. et al. (2026). Phylogeny-aware genomic language modeling with GPN-Star. *Nature*.
- Zhou, Z., Ji, Y., Li, W., Dutta, P., Davuluri, R., & Liu, H. (2024). DNABERT-2: efficient foundation model and benchmark for multi-species genome. *International Conference on Learning Representations (ICLR)* ([arXiv](https://arxiv.org/abs/2306.15006)).
- Zhou, Z. et al. (2025). Tokenization granularity and splice-site sensitivity in genomic language models. *Preprint*.
