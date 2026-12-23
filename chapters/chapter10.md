# Chapter 10: Transformer-Based Models for Genomics

**[Interactive: Chapter 10](https://chaek-union.github.io/ai-for-genomic-science/interactive/chapter10.html)**

Something puzzling is happening in the β-globin locus. Regulatory sequences such as the locus control region can sit tens of kilobases from the globin genes they control. A variant in one of these noncoding elements may alter gene expression even though no protein-coding exon is changed. The variant is whispering instructions across a long genomic distance, and the gene on the other end is listening.

How? The convolutional networks we've studied so far struggle with that question. Their effective receptive field — the genomic window they can use for one prediction — can be much smaller than the distances over which enhancers, silencers, and insulators act. CNN-based tools like DeepSEA faithfully report the local chromatin state at the variant site, but they have limited ability to connect that site to a distant target gene.

Many enhancer-promoter interactions span tens to hundreds of kilobases, and some stretch beyond 1 million bases. These long-range interactions are not edge cases — they are fundamental to how gene regulation works, especially in development and tissue-specific contexts. A model that cannot see across these distances will always be missing part of the story.

The answer involves an architectural idea borrowed from machine translation: a mechanism called *attention* that lets a model look at every position in a sequence simultaneously and learn which distant positions talk to each other. This is exactly the problem transformers were designed to solve — not in genomics initially, but in natural language processing. Welcome to transformers.

---

## The Biological Challenge: Beyond Local Context

### Why Long-Range Interactions Matter

The genome isn't a simple linear instruction manual where each gene operates independently. Instead, it's a complex three-dimensional structure where regulatory elements communicate across vast genomic distances:

**Chromatin Looping in Gene Regulation:**
- Enhancers routinely regulate genes 100,000-1,000,000 bases away
- ENCODE data shows the median enhancer-promoter distance is ~120 kb
- Some regulatory interactions span megabases (multiple genes apart)
- Cell-type-specific gene expression depends on these long-range interactions

Think of it this way: a transcription factor doesn't just check its immediate neighborhood—it scans the entire accessible genome to find its binding partners, wherever they are. Enhancers can "reach across" vast genomic distances to activate a promoter, much like two people can have a conversation across a large room.

**The Splicing Challenge:**
- Human genes average 27,000 bases, but some exceed 2 million bases
- The *dystrophin* gene (DMD) spans 2.2 million bases with 79 exons
- Splicing decisions depend on regulatory elements scattered throughout introns
- Cryptic splice sites can be activated by variants thousands of bases away
- More than 60% of disorder-causing variants in some genes affect splicing

---

## Learning Objectives

By the end of this chapter, you will be able to:

- [ ] Explain why CNNs struggle with long-range genomic interactions and what limits their receptive field
- [ ] Describe how the attention mechanism works and why it enables modeling arbitrary distances
- [ ] Understand the transformer architecture and its key components (self-attention, positional encoding, feedforward layers)
- [ ] Compare transformer-based genomic models such as Enformer with related sequence-to-chromatin models such as Sei
- [ ] Explain how SpliceAI uses dilated convolutions to achieve long-range predictions for splicing
- [ ] Interpret attention weights to understand which genomic positions influence predictions
- [ ] Apply transformer-based models to predict variant effects on gene expression and splicing
- [ ] Recognize when long-range sequence context matters for a biological question

---

## 10.1 The Limits of Convolutional Neural Networks

Before we introduce transformers, let's understand exactly why CNNs face challenges with long-range interactions—and what that means biologically.

### 10.1.1 Receptive Fields in CNNs

Recall from Chapter 9 that CNNs use filters (kernels) that slide across sequences, detecting local patterns. Each convolutional layer has a **receptive field**—the span of input sequence that can influence a single output position.

**How receptive fields grow:**
- Layer 1 with kernel size 3: receptive field = 3 bp
- Layer 2 (stacking on Layer 1): receptive field = 5 bp
- Layer 3: receptive field = 7 bp
- Each additional layer adds (kernel_size - 1) to the receptive field

To reach a receptive field of 100,000 bp with kernel size 3:
- You'd need ~50,000 convolutional layers
- Computationally infeasible (gradient vanishing, memory explosion)

**DeepSEA's approach:**
- Input: 1,000 bp
- Receptive field: entire input (through pooling and multiple layers)
- Can't see beyond its 1,000 bp window

**Basenji's approach (Chapter 9):**
- Input: 131,072 bp (~131 kb)
- Multiple convolutional and pooling layers
- Effective receptive field: ~20,000-40,000 bp
- Better, but still limited for megabase-scale interactions

### 10.1.2 Biological Consequences of Limited Receptive Fields

**Example 1: Enhancer-Promoter Interactions**

The *β-globin* locus control region (LCR) contains enhancers 50-60 kb upstream of the *HBB* gene. Variants in the LCR cause β-thalassemia by reducing *HBB* expression.

- **CNN with 20 kb receptive field**: If analyzing the promoter region, it cannot "see" LCR enhancers
- **Consequence**: Misses critical regulatory variants
- **Experimental validation**: 15-20% of disorder-causing variants affect long-range regulation

**Example 2: Splicing Across Large Genes**

The *DMD* gene (dystrophin) spans 2.2 million bases:
- 79 exons scattered across 2.2 Mb
- Intronic variants can affect splicing of distant exons
- Splicing enhancers and silencers located throughout introns

A variant in intron 20 might affect exon 25 inclusion 50 kb away, but standard CNNs can't integrate this information.

### 10.1.3 Attempts to Extend CNN Receptive Fields

Researchers tried several approaches:

**1. Dilated Convolutions (Atrous Convolutions)**
- Introduce gaps in the filter to cover more distance
- Can exponentially increase receptive field: 3 → 9 → 27 → 81 bp
- Used successfully in SpliceAI (discussed in Section 10.5)
- Trade-off: May miss intermediate positions

**2. Extremely Deep Networks**
- Stack many convolutional layers
- Problems: vanishing gradients, overfitting, computational cost

**3. Larger Input Windows**
- Basenji uses 131 kb inputs
- Memory scales with input length
- Still can't handle megabase-scale interactions

**None of these fully solve the long-range interaction problem.** We need a fundamentally different architecture—one that can relate any position to any other position regardless of distance.

Enter transformers.

---

## 10.2 Transformers: From Language to DNA

### 10.2.1 Transformers in Natural Language Processing

Transformers were introduced in the 2017 paper "Attention Is All You Need" by Vaswani et al. for machine translation. The key point: replace sequential processing with parallel processing based on attention mechanisms.

**Why transformers work for language:**
- Words far apart in a sentence can be deeply related
  - "The cat, which I saw at the shelter last week, was adorable."
  - "cat" and "was" are 10 words apart but directly related (subject-verb)
- Traditional RNNs process sequentially, struggling with long-range dependencies
- Transformers use **self-attention** to relate every word to every other word directly

**Biological analogy:**
- Genomic regulatory elements work like words in a sentence
- An enhancer 500 kb away is like a word 10 positions back
- Both require understanding relationships across distance
- Both benefit from attention mechanisms

### 10.2.2 The Self-Attention Mechanism

Self-attention is the core idea. Here's how it works:

**The Basic Idea:**
For each position in a sequence, attention computes how much to "attend to" every other position. Positions that are relevant get high attention scores; irrelevant positions get low scores.

**Three Components (the QKV framework):**

For each sequence position, we create three vectors:
1. **Query (Q)**: "What am I looking for?"
2. **Key (K)**: "What do I represent?"
3. **Value (V)**: "What information do I carry?"

**How it works step-by-step:**

Imagine analyzing a genomic sequence with three positions (simplified):

```
Position 1: TATA box (promoter element)
Position 2: random intronic sequence  
Position 3: GATA motif (enhancer element)
```

**Step 1: Create Q, K, V vectors**
Each position gets Query, Key, and Value vectors (learned during training):
- Position 1 (TATA): Q₁, K₁, V₁
- Position 2 (random): Q₂, K₂, V₂  
- Position 3 (GATA): Q₃, K₃, V₃

**Step 2: Compute attention scores**
For Position 1, we want to know: "Which other positions are relevant to me?"

Calculate: Q₁ · K₁, Q₁ · K₂, Q₁ · K₃ (dot products)

The dot product measures similarity—high values mean "these positions should interact."

**Step 3: Normalize with softmax**
Convert scores to probabilities that sum to 1:
- Attention(1→1) = 0.2 (some self-attention)
- Attention(1→2) = 0.1 (low—random sequence not relevant)
- Attention(1→3) = 0.7 (high—enhancer-promoter interaction!)

**Step 4: Weighted sum of values**
Output for Position 1 = 0.2 × V₁ + 0.1 × V₂ + 0.7 × V₃

Position 1's representation now incorporates strong information from Position 3 (the enhancer), weak information from Position 2.

**The key point:** This happens in parallel for ALL positions, and they can all attend to each other regardless of distance.

The animation below runs both approaches on the β-globin locus. The locus control region (LCR) lies about 54 kb from the *HBB* promoter. In the convolution layers, each position reads only its neighbors, so the signal from the LCR spreads sideways a little per layer and never reaches the promoter. In the attention layer, the promoter's query is compared with the key at every position, the LCR gets the largest weights, and its values arrive in a single step. Scrambling the LCR then changes only the attention-based prediction. The features and weights are simulated. Being able to reach an enhancer does not guarantee that a trained model uses it, so each prediction still has to be tested.

<iframe src="../assets/animations/enhancer-attention.html" title="Convolution layers and an attention layer reading the β-globin locus" loading="lazy" style="display:block;width:100%;height:611px;margin:1.5em 0 1em;border:0">

![Convolution layers and an attention layer reading the β-globin locus: only attention links the HBB promoter to the LCR 54 kb away](../assets/animations/enhancer-attention.png)

</iframe>

> **[Optional: The Math]**
>
> **Attention function:**
>
> $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
>
> Where:
> - $Q$: Query matrix (sequence_length × d_k)
> - $K$: Key matrix (sequence_length × d_k)  
> - $V$: Value matrix (sequence_length × d_v)
> - $d_k$: dimension of key vectors (scaling factor prevents tiny gradients)
> - $QK^T$: produces attention scores for all position pairs
> - softmax: normalizes to probabilities
> - Result: weighted sum of values based on attention
>
> **Multi-head attention:**
>
> Instead of one attention mechanism, use multiple "heads" in parallel:
> $$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$
> where each head$_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$
>
> Different heads can specialize: Head 1 might learn promoter-enhancer interactions; Head 2 might learn exon-exon interactions; Head 3 might learn CTCF-CTCF (chromatin loop) interactions.
>
> **Positional Encoding:**
> Transformers process all positions in parallel, losing sequence order information. To preserve order, positional encodings are added to input embeddings:
> $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

---

## 10.3 Enformer: Transformers for Gene Expression Prediction

### 10.3.1 From Basenji to Enformer

**Basenji (Chapter 9 recap):**
- CNN-based architecture
- Input: 131,072 bp (~131 kb)
- Predicts gene expression and chromatin marks
- Limitation: ~20-40 kb effective receptive field

**Enformer (Avsec et al., 2021):**
- Transformer-based architecture  
- Input: 196,608 bp (~197 kb)
- **Key change**: Attention mechanism for long-range interactions
- **Result**: higher prediction accuracy than Basenji2, especially for CAGE-based gene expression, with a larger effective receptive field for distal regulatory elements

### 10.3.2 Enformer Architecture

Enformer combines both approaches: CNNs for local patterns, transformers for long-range interactions.

**Architecture overview:**

```
Input: 196,608 bp DNA sequence
   ↓
[Convolutional Stem]
- 7 convolutional blocks
- Reduces sequence length (downsampling)
- Extracts local features
- Output: 1,536 positions × 1,536 features
   ↓
[Transformer Layers]  
- 11 transformer blocks
- Multi-head self-attention
- Each position can attend to all others
- Learns long-range dependencies
   ↓
[Prediction Heads]
- Predicts 5,313 experimental tracks:
  * CAGE (gene expression)
  * DNase-seq (accessibility)
  * H3K4me3, H3K27ac, etc. (histone marks)
- Outputs: bin-level predictions across sequence
```

**Why this hybrid approach?**
- **CNNs excel at**: Local motifs (TATA boxes, TF binding sites)
- **Transformers excel at**: Long-range interactions (enhancer-promoter)
- **Together**: Best of both—recognize motifs AND their long-distance relationships

### 10.3.3 Enformer for Variant Effect Prediction

**How to predict variant effects:**

1. **Reference prediction:** Input 197 kb sequence centered on gene/variant → get predictions for all 5,313 tracks

2. **Variant prediction:** Input same sequence with variant substituted → get predictions for all tracks

3. **Calculate difference:**
   - Δ expression = prediction(variant) - prediction(reference)
   - Positive Δ: variant increases expression
   - Negative Δ: variant decreases expression

**Example: Enhancer variant analysis**

Hypothetical example: a variant 85 kb upstream of *FOXP2* lies in a brain-active enhancer. Enformer can compare reference and alternate sequences across a ~200 kb window and predict whether the alternate allele changes CAGE or chromatin-track outputs near *FOXP2*. Such a prediction would prioritize the variant for follow-up, but it would still need eQTL, reporter, CRISPRi, or other functional evidence.

### 10.3.4 Enformer Performance

Performance metrics (Avsec et al., 2021) depend on the assay and evaluation split. For CAGE gene-expression prediction at human protein-coding genes, the reported mean correlation increased from 0.81 for Basenji2 to 0.85 for Enformer. Across genome-wide tracks, Enformer also improved prediction of CAGE, histone marks, transcription factor binding, and DNA accessibility on held-out genomic regions.

By visualizing attention weights and contribution scores, researchers found evidence that Enformer uses biologically meaningful sequence context:

1. **Promoter-enhancer grammar:** contribution scores highlight distal enhancer-like sequences, often agreeing with H3K27ac and CRISPRi enhancer data

2. **CTCF-associated boundaries:** attention and contribution patterns can reflect CTCF/TAD-boundary sequence features

3. **Splicing regulatory elements:** sequence models can highlight exons and intronic elements that may influence splice-site choice

**This is remarkable, but subtle:** Enformer learned sequence features associated with distal regulation and TAD boundaries from linear DNA sequence alone. This is not the same as measuring 3D chromatin contacts directly.

---

## 10.4 Sei: Sequence-to-Chromatin State Prediction

### 10.4.1 The Chromatin State Segmentation Challenge

Chromatin states represent distinct functional categories of genomic regions:
- **Active promoter:** H3K4me3+, H3K27ac+, DNase+
- **Strong enhancer:** H3K4me1+, H3K27ac+, DNase+
- **Poised enhancer:** H3K4me1+, H3K27me3+
- **Heterochromatin:** H3K9me3+, repressed
- **Transcribed region:** H3K36me3+

**The Sei approach:**
- Predicts chromatin states directly from sequence
- Learns from large collections of experimental chromatin and TF-binding profiles
- Provides sequence-class scores that can be compared between reference and alternate alleles
- Is best viewed as a related sequence-to-function model rather than a full transformer model

### 10.4.2 Sei Architecture

**Sei (Chen et al., 2022)** uses a deep sequence model to predict regulatory profiles and summarize them into sequence classes:

```
Input: 4,096 bp DNA sequence
   ↓
[CNN Encoder] — extracts local sequence features
   ↓
[Sequence representation layers] — integrate information across the 4 kb window
   ↓
[Prediction Heads]
- Predicts 21,907 TF binding profiles
- Predicts chromatin accessibility
- Predicts histone modification patterns
   ↓
[Chromatin State Classification]
- Maps predictions to 40 distinct chromatin states
- Tissue-specific state predictions
```

### 10.4.3 Sei for Noncoding Variant Interpretation

**Sei's approach:**

1. **Sequence class scoring:** Each sequence gets a "class score" for chromatin states

2. **Variant effect as class shift:**
   - Reference: "active enhancer" score = 0.92
   - Variant: "active enhancer" score = 0.23
   - Δ = -0.69: variant disrupts enhancer function

**Example application:**

Variant rs7903146 near *TCF7L2* (type 2 diabetes GWAS hit):

```
Reference sequence:
- Active enhancer (pancreatic islet): 0.88
- Weak enhancer (liver): 0.34
- Quiescent (brain): 0.02

Variant sequence:
- Active enhancer (pancreatic islet): 0.12  ← decreased!
- Weak enhancer (liver): 0.31  ← minimal change
- Quiescent (brain): 0.03  ← no change

Interpretation: Variant disrupts enhancer specifically in 
pancreatic islet cells, where TCF7L2 regulates insulin 
secretion. This matches the tissue specificity of type 2 
diabetes.
```

### 10.4.4 Interpretability Through Attention

One advantage of attention mechanisms: **interpretability**.

For a sequence predicted as "strong enhancer":
- High attention to position 500-510 (AP-1 motif)
- High attention to position 1200-1210 (ETS motif)
- Low attention to other regions
- **Interpretation:** AP-1 and ETS binding drive enhancer activity

---

## 10.5 SpliceAI: Predicting Splicing from Sequence

### 10.5.1 The Splicing Prediction Challenge

**Pre-mRNA splicing:**
- Removes introns, joins exons
- Critical for gene expression
- Highly regulated, tissue-specific
- Errors cause ~15% of genetic disorders

**Splicing signals:**
- **Splice sites:** GT-AG consensus at exon-intron boundaries
- **Exonic splicing enhancers (ESEs):** Promote exon inclusion
- **Intronic splicing silencers (ISSs):** Suppress cryptic sites

**The challenge:** Splicing signals can be >1,000 bp from splice sites. Deep intronic variants can activate cryptic sites. The *DMD* gene spans 2.2 million base pairs, with variants deep in introns capable of causing Duchenne muscular dystrophy.

### 10.5.2 SpliceAI Architecture

**SpliceAI (Jaganathan et al., 2019)** uses dilated convolutions to achieve long-range predictions without a full transformer architecture.

```
Input: Up to 10,000 bp sequence (centered on potential splice site)
   ↓
[Residual Blocks with Dilated Convolutions]
Block 1: dilation = 1 (local context)
Block 2: dilation = 2
Block 3: dilation = 4  
Block 4: dilation = 8
...
Block 8: dilation = 128
   ↓
[Output Predictions at Each Position]
- Acceptor splice site probability
- Donor splice site probability  
- Probability position is in exon
```

**Why this works:**
- Early layers (dilation=1,2): detect local motifs (GT-AG, ESEs)
- Later layers (dilation=16,32): integrate distant regulatory elements
- Residual connections: prevent vanishing gradients in deep network
- Total receptive field: ~10,000 bp

### 10.5.3 SpliceAI Predictions and Scores

**SpliceAI score for variants:**

- 0.0-0.2: Low impact
- 0.2-0.5: Moderate impact  
- 0.5-0.8: High impact
- 0.8-1.0: Very high impact (likely disrupts splicing)

**Types of splicing effects detected:**

1. **Splice site disruption:** Variant at GT or AG → loss of canonical splice site → score ~0.9-1.0
2. **Cryptic splice site activation:** Variant creates new GT-AG or strengthens weak cryptic site → score 0.5-0.9
3. **Exon skipping:** Variant in ESE weakens exon definition → exon skipped in mature mRNA → score 0.3-0.7
4. **Intron retention:** Variant weakens splice sites → intron retained in mRNA → score 0.3-0.6

The animation below follows the second type, cryptic splice site activation. SpliceAI scores every position of a pre-mRNA from the 5,000 nt on each side. Deep in the intron, a single C>T change turns GC into GT, and that position now scores as a donor site. An AG that was already present 47 nt before it scores as an acceptor site as well. If the cell uses both sites, the 47 nt between them stay in the mRNA as a pseudoexon. Because 47 is not a multiple of 3, the reading frame of the next exon shifts and soon reaches a stop codon. The sequence and scores are simulated.

<iframe src="../assets/animations/cryptic-splice-site.html" title="A deep intronic variant creates a donor site and adds a pseudoexon" loading="lazy" style="display:block;width:100%;height:569px;margin:1.5em 0 1em;border:0">

![A C>T variant deep in an intron creates a donor site, adds a 47 nt pseudoexon to the mRNA and shifts the reading frame to an early stop codon](../assets/animations/cryptic-splice-site.png)

</iframe>

### 10.5.4 SpliceAI in Clinical Genetics

**Performance on known splicing variants:**

Jaganathan et al. (2019) tested SpliceAI on:
- 27,733 variants with experimental splicing data
- Area under ROC curve: 0.98
- Sensitivity: 95% at 95% specificity
- **Far better than previous tools (MaxEntScan, etc.)**

**Example: Synonymous variant with splicing impact**

Patient with cystic fibrosis:
- Known *CFTR* variant: c.1584G>A
- Amino acid change: None (synonymous, L→L)
- Previously classified: likely neutral
- SpliceAI score: 0.87 (disrupts ESE)
- Functional studies: confirmed exon 11 skipping
- **Reclassified as having functional impact**

Precomputed SpliceAI annotations are commonly used through tools such as VEP plugins, dbNSFP-style annotation resources, and clinical analysis pipelines. ClinVar itself should not be described as containing SpliceAI scores for all variants.

---

## 10.6 Attention Mechanisms: What Transformers Learn

### 10.6.1 Visualizing Genomic Attention

One of the most useful aspects of transformer models is that we can visualize what they learn by examining attention weights.

**What are attention weights?**
- Quantify how much each position "attends to" every other position
- Ranges from 0 (no attention) to 1 (maximum attention)
- Can be visualized as heatmaps

**Example: Enformer attention for β-globin locus**

```
Analyzing HBB gene promoter region:
     Promoter  LCR      Intergenic  Downstream
Pos:  [0]    [50kb]     [75kb]      [100kb]

Attention weights from promoter position:
- Self (promoter): 0.15
- LCR (50 kb away): 0.78  ← Strong attention!
- Intergenic: 0.02
- Downstream: 0.05

Interpretation: Model assigns high relevance to a distal regulatory region.
This is a hypothesis about enhancer-promoter regulation, not proof of a
physical loop by itself.
```

**Comparing with chromatin data:**
- Enformer contribution scores can prioritize distal enhancers validated by CRISPRi
- Attention around TAD boundaries shows patterns consistent with reduced cross-boundary information flow
- High attention is not the same as a measured Hi-C contact

### 10.6.2 Attention Patterns Reveal Regulatory Grammar

**Discovered patterns:**

1. **Promoter-Enhancer Syntax:** distal regulatory sequences can contribute to promoter predictions; CTCF/TAD-boundary patterns can shape how information flows across the input window

2. **Splice Site Recognition:** Attention between donor and acceptor sites; strong attention within exons (exon definition); attention to regulatory elements (ESEs, ISSs)

3. **Motif Co-occurrence:** AP-1 and ETS motifs attend to each other, suggesting cooperative TF binding—this matches known TF partnerships

### 10.6.3 Limitations of Attention Interpretability

**Attention is not causation:**
- High attention doesn't prove a functional relationship
- May reflect correlation, not mechanism
- Need experimental validation

**Good practice:**
- Use attention as hypothesis-generating tool
- Combine with other evidence (conservation, functional data)
- Validate computationally-driven hypotheses experimentally

---

## Case Study 1: Enformer Prioritizes Enhancer-Promoter Links

### Background

Avsec et al. (2021) tested whether Enformer contribution scores could prioritize candidate enhancer-gene links without requiring new cell-type-specific Hi-C data for every prediction.

**Experimental setup:**
- Compared Enformer-derived scores against large CRISPRi enhancer perturbation datasets
- Evaluated whether candidate enhancers that affect gene expression receive higher model-derived scores
- Compared sequence-only predictions with methods that use biochemical annotations such as H3K27ac and contact-frequency information

### Results

**Enhancer prioritization:** Enformer contribution scores ranked validated enhancer-gene pairs above many nonvalidated candidates across CRISPRi datasets. The model was competitive with some annotation-based enhancer prioritization approaches, even though its input was DNA sequence.

**TAD-boundary signal:** Attention analyses showed patterns around TAD boundaries that were consistent with reduced information flow across boundaries. This supports the idea that the model learned sequence features associated with genome organization, but it should not be read as a direct Hi-C substitute.

### Biological Insights

**Discovered regulatory grammar:**
1. **Distal context matters:** enhancer-like sequences beyond the reach of older CNN receptive fields can influence promoter-level predictions
2. **Boundary features matter:** CTCF-associated boundary sequence can affect how information is integrated across a locus
3. **Promoter competition:** Enhancers between two promoters split attention, matching models of enhancer sharing

---

## Case Study 2: SpliceAI Identifies Causative Variant in Undiagnosed Patient

### Clinical Scenario

**Patient presentation:**
- 8-year-old with progressive muscle weakness
- Family history: negative
- Symptoms: difficulty walking, elevated creatine kinase
- Suspected: muscular dystrophy

**Genetic testing:**
- Duchenne/Becker muscular dystrophy panel: negative
- Whole-exome sequencing: negative (no coding variants in known genes)
- Next step: genome sequencing

### Genome Analysis

**Initial findings:**
- 4.3 million variants total
- After filtering: 127 rare variants in genes related to muscle function
- Manual review: no obvious candidates in coding regions

**SpliceAI analysis:**
- Ran SpliceAI on all 127 variants
- One variant flagged: c.663+784C>T in *DYSF* (dysferlin gene)
- Location: 784 bp into intron 7 (deep intronic)
- SpliceAI score: 0.91 (very high)

**Prediction details:**
```
Reference sequence:
- No cryptic splice sites predicted
- Normal exon 7 - exon 8 splicing

Variant sequence:  
- Creates cryptic donor site (GT) at +784
- Predicts pseudoexon inclusion
- 47 bp insertion in mRNA
- Frameshift → premature stop codon
```

### Experimental Validation

**RT-PCR from patient muscle biopsy:**
- Results: aberrant transcript with 47 bp insertion confirmed
- Sequencing: exactly as predicted

**Protein analysis:**
- Western blot: reduced dysferlin protein
- Diagnosis: **dysferlinopathy** (limb-girdle muscular dystrophy type 2B)

### Impact

**For this patient:**
- Ended diagnostic odyssey (4 years of uncertainty)
- Enabled family planning (genetic counseling)
- Informed prognosis and management

**Broader implications:**
- ~5-10% of unsolved cases may harbor splicing variants
- Many clinical labs now run SpliceAI routinely
- Integrated into variant interpretation pipelines

---

## Summary: Main Points

### Model Architectures

- **CNNs struggle with long-range interactions** due to limited receptive fields, typically <40 kb even in deep networks
- **Transformers use self-attention** to relate any position to any other position, regardless of distance
- **Hybrid architectures** (CNN + transformer) combine local pattern recognition with long-range integration
- **Dilated convolutions** offer an alternative approach to extend receptive fields without full transformer complexity

### Model Applications

- **Enformer** predicts gene expression and chromatin states from ~200 kb sequences, improving over CNN-based Basenji2 especially for distal regulatory effects
- **Sei** classifies chromatin states from 4 kb sequences, enabling noncoding variant interpretation
- **SpliceAI** predicts splicing effects with 98% accuracy using dilated convolutions and 10 kb context
- **Attention weights** provide interpretability, revealing learned regulatory grammar

### Biological Insights

- **Long-range regulation is pervasive**: enhancers regulate genes 50-500 kb away, critical for tissue-specific expression
- **Splicing depends on distant elements**: regulatory sequences >1 kb from splice sites commonly affect splicing
- **Models learn regulatory grammar**: contribution and attention patterns can highlight enhancers, CTCF boundaries, and TF motif combinations, but they require biological validation

### Limitations to Remember

- **Computational cost**: transformers require more memory and compute than CNNs
- **Context limits**: even transformers have maximum sequence lengths (197 kb for Enformer)
- **Validation essential**: computational predictions must be experimentally validated for clinical use

---

<details>
<summary><strong>📖 Key Terms</strong></summary>

| Term | Definition |
|------|-----------|
| **Attention mechanism** | Method for computing relevance of different positions in a sequence to each other, enabling long-range dependency modeling regardless of distance. |
| **Attention weight** | Numerical score (0 to 1) quantifying how much one position "attends to" another position; high values indicate strong predicted interactions. |
| **Chromatin loop** | Physical interaction between distant genomic regions mediated by protein complexes; often brings enhancers and promoters into proximity. |
| **Cryptic splice site** | Sequence resembling a splice site (GT-AG) that is normally not used but can be activated by variants or regulatory changes. |
| **Dilated convolution** | Convolutional operation with gaps between kernel positions, enabling larger receptive fields without increasing parameters. |
| **Enformer** | Transformer-based model predicting gene expression and chromatin features from ~200 kb DNA sequences; improves over CNN-based Basenji2 by better using distal regulatory sequence. |
| **Exonic splicing enhancer (ESE)** | Sequence element in exons that promotes exon inclusion through binding of SR proteins. |
| **Intronic splicing silencer (ISS)** | Sequence element in introns that suppresses splice site recognition, preventing cryptic splicing. |
| **Multi-head attention** | Parallel attention mechanisms (heads) that can learn different types of relationships; outputs are combined for final representation. |
| **Positional encoding** | Mathematical representation of sequence position added to input embeddings, preserving order information in transformers. |
| **Query-Key-Value (QKV)** | Framework for attention computation where queries search for relevant keys to retrieve corresponding values. |
| **Receptive field** | Span of input sequence that can influence a single output position; larger receptive fields capture longer-range dependencies. |
| **Sei** | Sequence-based chromatin profile model that uses deep learning to assign sequence classes and support noncoding variant interpretation. |
| **Self-attention** | Attention mechanism where a sequence attends to itself, computing relationships between all position pairs within the same sequence. |
| **SpliceAI** | Deep learning model predicting splicing effects using dilated convolutions; achieves 10 kb receptive field for splice site prediction. |
| **Transformer** | Neural network architecture based on self-attention mechanisms, originally developed for natural language processing, now applied to genomics. |

</details>

---

## Test Your Understanding

1. **Receptive field limitations**: Explain why a CNN with 20 convolutional layers (kernel size 3) still cannot effectively model interactions between an enhancer 100 kb upstream and its target promoter. What specifically limits the flow of information?

2. **Attention vs convolution**: A researcher argues that "attention is just a fancy way of doing convolution across the entire sequence." Explain why this is incorrect and what fundamentally distinguishes the attention mechanism from convolution.

3. **Biological relevance of long-range modeling**: The dystrophin gene (*DMD*) spans 2.2 million bases. Would Enformer (197 kb input) be sufficient to analyze all potential regulatory interactions for this gene? Why or why not? What biological features might be missed?

4. **Attention interpretability**: When Enformer shows high attention between two genomic positions 80 kb apart, what can we confidently conclude, and what remains uncertain? How would you validate that this attention reflects a functional regulatory interaction?

5. **Tissue-specific predictions**: SpliceAI achieves 98% accuracy predicting splicing but doesn't explicitly model tissue types. How can it predict splicing so accurately given that splicing is often tissue-specific? What information in the sequence might enable tissue-agnostic prediction?

6. **Dilated convolutions vs transformers**: SpliceAI uses dilated convolutions while Enformer uses transformers, both achieving long-range predictions. Compare these approaches: What are the computational trade-offs? When might you prefer one over the other?

7. **Variant effect prediction**: A noncoding variant 150 kb upstream of a gene shows a large predicted effect in Enformer but is absent from GWAS studies of any trait. What might explain this discrepancy? What additional evidence would you seek?

8. **Multi-head attention specialization**: Enformer uses 8 attention heads per layer. What biological advantage might there be to having multiple parallel attention mechanisms rather than a single, larger attention mechanism?
