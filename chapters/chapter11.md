# Chapter 11: Introduction to Language Models

PubMed indexed 41,682,357 biomedical abstracts and PubMed Central (PMC) held 5,425,084 Open Access full-text articles by February 2025, expanding every day faster than any specialist can read (Wang et al. 2026). Parallel repositories store functional descriptions for more than 200 million protein sequences in UniProt—exceeding 250 million sequences in training corpora for protein language models—alongside millions of unstructured clinical notes recording patient symptoms, imaging findings, and treatment outcomes (Simon et al. 2024). Connecting a disease-associated genetic variant to its cellular mechanism requires synthesizing evidence scattered across variant registries, clinical case reports, and mechanistic papers written in synonym-rich natural language. Exact keyword matching breaks down at every step of that chain because a single gene or allele takes many textual forms: *APOE* ε4, `rs429358`, and `Cys130Arg` denote the same variant, while *BRCA1*, breast cancer 1, and RING finger protein 53 denote the same locus. Simple string queries also miss paraphrase relations such as "upregulated" versus "increased expression" or "T cell activation" versus "lymphocyte stimulation," leaving curated databases incomplete relative to the published literature. Language models address this bottleneck by learning statistical structure directly from large text corpora, encoding synonymy, entity boundaries, and relational context into numerical vectors. Modern encoders read entire abstracts and clinical records in parallel, linking mentions of genes, variants, drugs, and phenotypes even when surface wording varies across journals. Understanding how embeddings, subword tokenizers, self-attention, and domain pretraining operate on biomedical text establishes the sequence-modeling foundation extended directly to DNA sequences across Chapters 12 through 14.

---

## Learning Objectives

After completing this chapter, you will be able to:

- Explain why biomedical literature mining requires contextual semantic representations beyond exact keyword search.
- Describe how static word embeddings, subword tokenizers (WordPiece and byte-pair encoding), and contextualized vectors map biological terms into continuous numerical spaces.
- Compute cosine similarity and scaled dot-product self-attention, and explain why attention weights provide hypothesis-generating diagnostics without constituting causal explanations.
- Compare encoder-only, decoder-only, and encoder–decoder transformer architectures alongside modern design upgrades (RoPE, ALiBi, FlashAttention, Pre-Norm SwiGLU/GeGLU) and empirical compute-optimal scaling laws.
- Contrast continual domain pretraining (BioBERT) against from-scratch biomedical pretraining with domain vocabularies (SciBERT and PubMedBERT) on biomedical NLP benchmarks.
- Evaluate named entity recognition, relationship extraction, literature-scale variant mining (PubMind), and clinical note processing alongside empirical hallucination and omission audits (CREOLA).
- Trace the structural parallels and divergences between natural-language sequence modeling and DNA sequence modeling in Chapters 12 through 14.

---

## Numerical Representation of Biomedical Text

### Limits of Integer Encoding and Subword Tokenization

Digital computers store character strings as arbitrary code points that carry no semantic geometry: the character encoding of `g` bears no mathematical relation to `e`, and the word `gene` shares no numerical proximity with `genetic` or `genomic`. Assigning each vocabulary word a discrete integer identifier—such as `gene = 1`, `protein = 2`, and `umbrella = 5000`—or expanding words into sparse one-hot vectors leaves every pair of distinct terms equidistant, erasing the biological proximity between `gene` and `protein`. Fixed whole-word vocabularies also fail on open-ended biomedical nomenclature whenever a newly coined symbol, drug name, or mutation identifier such as `CRISPR` or `rs429358` falls outside the predefined lookup table. Modern language models overcome out-of-vocabulary failure through subword tokenization algorithms—chiefly byte-pair encoding (BPE) and WordPiece—that segment rare strings into recurring subword units while retaining frequent words intact. In the original transformer machine-translation experiments, shared subword vocabularies of 37,000 BPE merge tokens for English–German and 32,000 WordPiece tokens for English–French balanced vocabulary compactness against sequence length (Vaswani et al. 2017). Matching that subword vocabulary to the target domain matters acutely in biomedicine because general-domain English tokenizers shatter technical terms into meaningless fragments. As summarized in Figure 11-1(a), general BERT's WordPiece vocabulary splits `naloxone` into 4 pieces and `acetyltransferase` into 7 pieces, inflating tokenized sequence length and diluting contextual signal across unrelated morphemes (Gu et al. 2021). Constructing a domain-specific WordPiece vocabulary directly on PubMed text keeps both `naloxone` and `acetyltransferase` as single whole tokens and compresses mean sequence length across biomedical benchmarks (Figure 11-2(a)), reducing BC5-chem inputs from 35.9 to 28.0 pieces, ChemProt from 75.4 to 55.5 pieces, DDI from 106.0 to 75.9 pieces, and BioASQ passages from 702.4 to 541.4 pieces (Gu et al. 2021). The same trade-off between fixed units and data-driven subword compression reappears directly when tokenizing DNA into single bases, k-mers, or BPE tokens in Chapter 13.

### Word Embeddings and the Distributional Hypothesis

Continuous word embeddings resolve the geometry failure of discrete encodings by operationalizing the distributional hypothesis: words that appear in similar textual contexts tend to share related meanings. In biomedical prose, sentences such as "We measured *insulin* levels in blood samples," "We measured *glucose* levels in blood samples," and "We measured *glucagon* levels in blood samples" place all three metabolic molecules in virtually identical grammatical slots. Training a neural model over millions of such sentences maps every word to a dense vector—typically 100 to 300 real numbers in static embedding models—so that tokens sharing contextual distributions converge to nearby coordinates in vector space. Vectors for `insulin` and `glucose` therefore sit close together with a small angular distance, whereas an unrelated noun such as `umbrella` lands in a distant region of the space.

| Word | Illustrative 300-Dimensional Embedding Vector (Selected Coordinates) | Semantic Neighborhood |
|---|---|---|
| `insulin` | `[0.2, −0.5, 0.8, 0.1, …, 0.3]` | Metabolic signaling (close to `glucose`) |
| `glucose` | `[0.3, −0.4, 0.7, 0.2, …, 0.4]` | Metabolic signaling (close to `insulin`) |
| `umbrella` | `[−0.8, 0.9, −0.2, 0.6, …, −0.5]` | Everyday object (distant in vector space) |

Dense embedding spaces also encode linear relational offsets across recurring domain analogies. Beyond the classic general-language relation `king − man + woman ≈ queen`, biomedical corpora induce parallel domain regularities such as `BRCA1 − breast + ovary ≈ BRCA2` and `insulin − pancreas + liver ≈ glucose` because papers discussing hereditary ovarian cancer or hepatic glucose metabolism mirror the syntactic contexts of breast cancer and pancreatic studies. Static embeddings thus compress corpus-wide co-occurrence patterns into reusable numerical features without manual ontology engineering. At the same time, assigning each vocabulary string a single fixed coordinate creates an immediate ceiling whenever one term carries multiple distinct meanings across disciplines.

<iframe src="../assets/animations/word-vectors.html" title="Animation of words finding their places in vector space as sentences are read" loading="lazy" style="display:block;width:100%;height:528px;margin:1.5em 0 1em;border:0">

![Insulin, glucose and glucagon close together in vector space, far from umbrella](../assets/animations/word-vectors.png)

</iframe>

Nine words learn their vectors from nine sentences. Each time a sentence is read, one word moves toward the words around it, and words that fit the same sentences end up close together. The positions come from actually training a small two-dimensional embedding on these sentences; real embeddings use hundreds of dimensions and millions of sentences. Yellow marks the part being read.

> **[Optional: The Math]**
>
> *Cosine similarity between word vectors*
>
> Geometric proximity between two embedding vectors *a* and *b* is commonly measured by cosine similarity, which computes the normalized inner product independent of vector magnitude:
>
> `cosine_similarity(a, b) = (a ⋅ b) / (‖a‖ × ‖b‖)`
>
> Here `a ⋅ b` is the element-wise dot product summed across coordinates, `‖a‖ = √(∑ a_i²)` is the Euclidean norm of vector *a*, and the score spans `−1` (opposite direction) to `+1` (identical direction). For two illustrative three-dimensional vectors `insulin = [0.8, 0.3, 0.1]` and `glucose = [0.7, 0.4, 0.2]`, the dot product equals `0.8 × 0.7 + 0.3 × 0.4 + 0.1 × 0.2 = 0.70`, the norms equal `√(0.64 + 0.09 + 0.01) = 0.860` and `√(0.49 + 0.16 + 0.04) = 0.831`, and the resulting cosine similarity is `0.70 / (0.860 × 0.831) = 0.980`, confirming close geometric proximity in embedding space.

<iframe src="../assets/interactive/ch11-embedding-space.html" title="Interactive 3D biological term embedding space and cosine similarity calculator" loading="lazy" style="display:block;width:100%;height:752px;margin:1.5em 0 1em;border:0">

![Interactive 3D conceptual embedding space of 20 biological terms grouped into gene regulation, cell cycle, and immune clusters with live cosine similarity calculator](../assets/interactive/ch11-embedding-space.png)

</iframe>

Rotate the conceptual three-dimensional embedding space above or filter by biological domain to inspect how terms cluster by co-occurrence context. Select any two terms—such as `promoter` versus `enhancer` inside the gene-regulation cluster, or `promoter` versus `antibody` across clusters—to compute their exact dot product, vector angle, and cosine similarity.

---

## Contextualized Representations and Self-Attention

Static embedding tables collapse distinct senses of polysemous words into a single vector, creating severe ambiguity in biological text. The noun "expression" refers to transcriptional activity in "We measured gene *expression* using RNA-seq" and to affective behavior in "Her facial *expression* suggested confusion." Similarly, the symbol `CAT` can denote the human catalase gene (*CAT*), the domestic cat (*Felis catus*), computed axial tomography, or chloramphenicol acetyltransferase. Contextualized language models resolve polysemy by generating a context-dependent token vector conditioned on every surrounding word in the sentence. Self-attention supplies the computational routing mechanism for that contextual integration by comparing each token against all other tokens in the input sequence and forming a weighted combination of their representations. Consider the sentence "The *TP53* gene encodes a protein that regulates cell cycle progression." When constructing the contextual vector for `protein`, attention assigns heavy weight to `TP53` (for example, 0.45 to identify the specific gene product), `regulates` (0.30 to encode molecular activity), and `cell cycle` (0.15 to anchor the biological pathway), while allocating minimal weight to grammatical words such as `The`, `a`, and `that` (around 0.02 combined). Because those weights depend on the tokens present in the current passage, the identical surface word `expression` moves toward transcription and RNA-seq neighbors in a genomics paper and toward affect and psychology neighbors in a clinical note. Computing pairwise compatibility across all tokens in parallel allows every position to gather context from both short-range modifiers and distant clauses within a single layer. Because each layer updates token vectors from the entire sentence at once, contextual models separate biological and non-biological senses reliably without manual sense dictionaries.

<iframe src="../assets/animations/context-vectors.html" title="Animation of attention moving the vector of the word expression in two different sentences" loading="lazy" style="display:block;width:100%;height:493px;margin:1.5em 0 1em;border:0">

![The word expression at two places in vector space, one for each sentence](../assets/animations/context-vectors.png)

</iframe>

Attention gives the word "expression" a different vector in each sentence. The bars and line widths show the weights, and the word moves to the weighted average of the vectors in its sentence. The starting positions are a simplified two-dimensional example, and the weights are computed from them with the dot product and softmax described below. A real model first turns each vector into its learned Query, Key, and Value.

> **[Optional: The Math]**
>
> *Scaled dot-product self-attention*
>
> Each token embedding is projected by learned weight matrices into Query (*Q*), Key (*K*), and Value (*V*) vectors of dimension `d_k` and `d_v`. Pairwise compatibility across all sequence positions is computed simultaneously:
>
> `Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`
>
> For a query token *i* such as `protein` and a key token *j* such as `TP53`, dividing the dot product `Q_i ⋅ K_j` by `√d_k` (for example, `√64 = 8`) stabilizes variance so softmax probabilities do not saturate into vanishing gradients. Applying softmax across every key position *j* yields nonnegative weights summing to 1, and multiplying by `V` produces an updated representation combining `0.45 × V_TP53`, `0.30 × V_regulates`, and the remaining weighted token values in parallel across the full sentence.

---

## Transformer Architecture and Modern Language Model Design

### Core Components, Multi-Head Attention, and Layer Families

Introduced for machine translation, the transformer replaced sequential recurrent processing with parallel self-attention across entire input sequences (Vaswani et al. 2017). Six core building blocks compose each transformer stack: subword input embeddings, positional encodings supplying token order, multi-head self-attention layers, position-wise feedforward networks, layer normalization to stabilize activations, and residual skip connections that preserve gradient flow across deep stacks. Running multiple attention heads in parallel lets separate projection subspaces specialize simultaneously on distinct linguistic relations within the same sentence. On "*TP53* mutations increase cancer risk," one head can link biological entities (*TP53* and cancer), a second can track causal predicates (mutations and increase), a third can bind modifier phrases to head nouns, and a fourth can attend to broader clinical context before concatenating all head outputs through a shared output projection. Stacking 12, 24, or up to 96 transformer layers builds a hierarchical representation in which early layers encode lexical identity and local syntax, middle layers organize syntactic dependencies and semantic arguments, and deeper layers integrate abstract domain relations across clauses—a progressive hierarchy paralleling convolutional networks applied to DNA sequences in Chapters 4, 8, and 9 while replacing fixed local receptive fields with global pairwise routing. Across NLP and biology, transformers divide into three structural families defined by their attention masks and training objectives (Figure 11-1(a)). Encoder-only models—exemplified by BERT, BioBERT, SciBERT, and PubMedBERT—apply an unmasked full bidirectional attention matrix trained with masked language modeling (MLM) so every token draws on left and right surroundings for named entity recognition, relationship extraction, and variant-sentence triage. Decoder-only models—exemplified by the GPT family and autoregressive genomic models such as Evo—apply a lower-triangular causal mask predicting each next token left to right for text generation, clinical summarization, and sequence design. Encoder–decoder models—including the original translation transformer (Vaswani et al. 2017) and T5—pair a bidirectional encoder with a causal decoder via cross-attention for sequence translation and structured text conversion.

### Modern Transformer Upgrades and Compute-Optimal Scaling

Between 2021 and 2026, four engineering and theoretical advances reshaped transformer architectures across both natural language and biological sequence modeling (Figure 11-1(b)). First, fixed sinusoidal and absolute learned positional embeddings (Vaswani et al. 2017) gave way to relative schemes suited for long biological contexts: Rotary Position Embeddings (RoPE) inject relative offset directly by rotating query and key vectors in phase space—adopted across Nucleotide Transformer v2 (Dalla-Torre et al. 2025), GPN-MSA (Benegas et al. 2025), ModernGENA (Aspidova et al. 2026), Evo (Nguyen et al. 2024), and NTv3 (Boshar et al. 2025)—while Attention with Linear Biases (ALiBi) subtracts a head-specific distance penalty from attention scores to support length extrapolation in DNABERT-2 (Zhou et al. 2023). Second, FlashAttention reorganized exact scaled dot-product attention into hardware-aware tiled blocks inside fast on-chip SRAM, avoiding materializing the `L × L` attention matrix in main GPU memory and accelerating training across modern biomedical and DNA transformers (Zhou et al. 2023; Aspidova et al. 2026). Third, Pre-LayerNorm residual placement paired with gated feedforward activations (SwiGLU and GeGLU) stabilized deep training and improved parameter efficiency (Zhou et al. 2023; Dalla-Torre et al. 2025). Fourth, empirical compute-optimal scaling laws established how model parameters *N* and training tokens *D* should grow together for a fixed compute budget *C*. IsoFLOPs scaling experiments across roughly 260 biological language models spanning 3.5 million to 10.7 billion parameters (10¹⁸ to 10²¹ FLOPs) demonstrated a sharp objective-dependent split (Figure 11-1(b)): per 10-fold compute increase, causal language models (CLMs) scale parameters as `N ~ C^0.578` (~4×) and tokens as `D ~ C^0.422` (~3×), whereas masked language models scale parameters more steeply as `N ~ C^0.776` (~6×) and tokens more slowly as `D ~ C^0.230` (~1.7×; Cheng et al. 2024). Consistent with those scaling curves, large biological pretraining runs target at least ~20 billion tokens per billion parameters, with Evo 7B locating its compute-optimal frontier near 250 billion tokens (Nguyen et al. 2024; Veiner et al. 2026). Even with FlashAttention reducing memory traffic, exact self-attention retains `O(L²)` computational time in sequence length *L*, motivating the sub-quadratic long-convolution and selective state-space models (Hyena and Mamba; Gu & Dao 2023; Consens et al. 2025) developed for megabase DNA in Chapter 14.

![Transformer architectural families, biomedical subword tokenization, and compute-optimal scaling](../assets/figures/chapter11_figure1_transformer_modern_llm_anatomy.png)

**Figure 11-1. Transformer architectural families, biomedical subword tokenization, and compute-optimal scaling.** (a) Comparison of attention masks across encoder-only (full bidirectional mask for MLM), decoder-only (lower-triangular causal mask for next-token prediction), and encoder–decoder (bidirectional encoder with cross-attention and causal decoder) architectures, paired with biomedical WordPiece tokenization showing general BERT splitting `acetyltransferase` into 7 pieces and `naloxone` into 4 pieces versus 1 whole token each in PubMedBERT (Gu et al. 2021). (b) Modern transformer upgrades (sinusoidal embeddings to RoPE and ALiBi, FlashAttention SRAM tiling, and Pre-Norm SwiGLU/GeGLU blocks) alongside empirical IsoFLOPs scaling exponents across ~260 biological language models (10¹⁸–10²¹ FLOPs; Cheng et al. 2024), where a 10× compute increase scales CLMs as `N ~ C^0.578` (~4×) and `D ~ C^0.422` (~3×) versus MLMs as `N ~ C^0.776` (~6×) and `D ~ C^0.230` (~1.7×).

---

## Pretraining, Domain Specialization, and Transfer Learning

Training a deep transformer from random weights requires billions of tokens, making task-by-task training from scratch impractical for specialized biomedical datasets containing only a few hundred or thousand annotated abstracts. Pretraining and transfer learning decouple broad linguistic representation learning from narrow task specialization, extending the neural representation principles introduced in Chapters 3 and 4 to large-scale sequence corpora. During Stage 1 (pretraining), an encoder or decoder learns grammar, entity co-occurrence, and factual associations from unlabeled text via masked token reconstruction or next-token prediction; general BERT-Base, for instance, trained across 2.5 billion words of English Wikipedia and 0.8 billion words of BooksCorpus (3.3 billion words, or 16 GB of plain text; Gu et al. 2021). During Stage 2 (fine-tuning), attaching a lightweight classification or token-labeling head adapts that pretrained checkpoint to a specific biomedical task over hours on a single GPU using a few hundred labeled examples. Three landmark biomedical encoders quantified how pretraining corpus and vocabulary design govern downstream biological accuracy. BioBERT initialized its weights from general-domain BERT-Base (retaining BERT's general English WordPiece vocabulary) and performed continual pretraining on 4.5 billion words of PubMed abstracts and 13.5 billion words of PMC full-text articles, outperforming prior task-specific neural models by +0.62 F1 across 9 NER benchmarks, +2.80 F1 across 3 relation-extraction benchmarks (GAD 5,330 pairs, EU-ADR 355 pairs, and CHEMPROT 10,031 pairs), and +12.24 mean reciprocal rank (MRR) across 3 BioASQ question-answering benchmarks (Lee et al. 2020). SciBERT trained entirely from scratch on 1.14 million Semantic Scholar full-text papers (82% biomedical and 18% computer science, 3.17 billion tokens) with a newly constructed scientific vocabulary (`SCIVOCAB`) sharing only 42% token overlap with general BERT's `BASEVOCAB`, gaining +2.11 F1 over fine-tuned BERT-Base across scientific evaluations (Beltagy et al. 2019). PubMedBERT tested continual adaptation directly against from-scratch pretraining on the Biomedical Language Understanding and Reasoning Benchmark (BLURB), training from scratch on 14 million PubMed abstracts (3.1–3.2 billion words, 21 GB) with a PubMed-derived WordPiece vocabulary (Gu et al. 2021). Controlled ablations proved that retaining a general vocabulary creates a lasting bottleneck (Figure 11-2(a)): BLURB scores progressed from 79.16 (Wikipedia + Books WordPiece) and 79.62 (PubMed vocabulary baseline) through 79.96 (Wikipedia + Books whole-word masking) and continual Wikipedia + Books to PubMed adaptation (80.03 with PubMed vocabulary; 80.34 with Wikipedia + Books vocabulary) to 81.16 for full-compute from-scratch PubMedBERT, with even half-compute from-scratch PubMedBERT reaching 80.23 (Gu et al. 2021). Comparative evaluations of long clinical notes similarly showed that domain-adapted clinical encoders handle abbreviation-heavy electronic health record text more accurately than general-domain transformers (Li et al. 2022).

<iframe src="../assets/interactive/ch11-masked-lm.html" title="Interactive biomedical masked language modeling predictor and WordPiece tokenizer comparison" loading="lazy" style="display:block;width:100%;height:672px;margin:1.5em 0 1em;border:0">

![Interactive biomedical masked token predictor showing top-5 illustrative softmax probabilities, cross-entropy loss, and general BERT versus PubMedBERT WordPiece splits](../assets/interactive/ch11-masked-lm.png)

</iframe>

Switch among the four biomedical sentences above to inspect how bidirectional surrounding context concentrates illustrative probability mass onto domain-appropriate tokens while leaving residual mass distributed across the remaining ~30,000-token vocabulary. Notice also how PubMedBERT's domain-specific WordPiece vocabulary preserves technical terms (`acetyltransferase` and `naloxone`) as single tokens instead of shattering them into 4–7 fragments.

---

## Biomedical Applications of Language Models

Biomedical language models convert unstructured narrative text into structured biological evidence across entity extraction, literature-scale variant mining, and clinical record parsing. Named entity recognition (NER) classifies token spans into genes (*TP53*, *BRCA1*, *APOE*), proteins (p53, insulin receptor), disorders (cystic fibrosis, type 2 diabetes, autism spectrum disorder), chemicals (glucose, ATP, doxorubicin), and cell types (T cells, hepatocytes), resolving surface synonyms such as *TP53*, `p53`, and `tumor protein p53` through contextual vectors. Relationship extraction links recognized entities into typed interactions—protein–protein binding ("p53 binds MDM2"), transcriptional control ("FOXP3 activates *IL10* transcription"), pharmacological inhibition ("metformin inhibits mitochondrial complex I"), or disease causality ("mutations in *CFTR* cause cystic fibrosis")—as benchmarked on GAD, EU-ADR, CHEMPROT, and BLURB (Lee et al. 2020; Gu et al. 2021). Literature-based discovery chains extracted relations across separate publications to nominate testable hypotheses, such as linking studies where omega-3 supplementation lowers inflammatory cytokines with independent studies linking higher inflammation to Alzheimer disease progression. At full literature scale, clinical variant curation illustrates why automated reading matters to diagnostic specialists like Dr. Sarah An (Chapter 1), whose manual PubMed searches routinely miss functional assays buried under legacy HGVS coordinates, protein-level nomenclature, or supplementary case descriptions. As shown in Figure 11-2(b), the PubMind system applied LLM-driven variant extraction across all 41,682,357 PubMed abstracts and 5,425,084 PMC Open Access full-text articles, cataloging roughly 1.3 million unique genetic variants—comprising 579,844 single-nucleotide variants (SNVs), 85,966 gene fusions, 69,993 structural variants (SVs), and 29,457 copy-number variants (CNVs; Wang et al. 2026). Only 10.6% (97,214 of 916,538 extracted genomic variants) overlapped ClinVar entries, quantifying how much functional variant evidence remains locked in narrative prose. On a curated functional evaluation of nine *IRF6* variants, PubMind achieved 9/9 functional concordance with published experimental evidence, whereas the sequence-based predictor AlphaMissense matched only 1 of 8 benign calls on that subset, showing why literature mining and sequence modeling supply complementary evidence streams (Wang et al. 2026). Parallel clinical NLP pipelines extract structured fields—demographics, symptom duration, family history, genotype, imaging, and diagnosis—from unstructured electronic health records such as the *APOE* ε4/ε4 clinical note below, enabling cohort-level genotype–phenotype studies (Li et al. 2022).

> **Unstructured clinical note**: "62 yo F presents with progressive memory difficulties over 18 months. Family hx significant for mother with early-onset dementia. Genetic testing: *APOE* ε4/ε4 homozygous. MRI shows bilateral hippocampal atrophy. Impression: consistent with Alzheimer disorder."

| Extracted Field | Structured Value |
|---|---|
| Demographics | 62-year-old female |
| Symptoms | Progressive memory difficulties (18-month duration) |
| Family history | Mother with early-onset dementia |
| Genotype | *APOE* ε4/ε4 homozygous |
| Imaging | Bilateral hippocampal atrophy |
| Diagnosis | Alzheimer disorder |

---

## Limitations, Hallucination, and Interpretability Caveats

Deploying language models in biomedical research and clinical genomics requires accounting for four systematic failure modes. First, training corpora inherit scientific publication bias (positive associations appear far more frequently than null results), historical terminology drift (older clinical labels shifting toward current diagnostic standards), and severe symbol ambiguity such as the four-way clash of `CAT` across gene, species, imaging, and enzyme contexts. Second, generative language models produce plausible yet fabricated statements—hallucinations—such as inventing a non-existent *BRCA3* susceptibility gene or inverting causal direction. A clinician-annotated audit of GPT-4 clinical notes under the CREOLA framework quantified these failure modes across 12,999 sentences (Figure 11-2(c)), recording a 1.47% hallucination rate (191 sentences, 44% of which clinicians rated as major errors: 43% fabricated, 30% negation errors, 17% contextual errors, and 10% causality errors) alongside a 3.45% omission rate (1,712 missed clinical facts out of 49,590; Asgari et al. 2025). Structured prompt engineering reduced errors markedly—dropping major hallucinations from 4 to 1 and major omissions from 24 to 10 in one iterative series (Experiments 3 to 8), and cutting major omissions from 61 to 0 in another (Experiments 6 to 11)—yet nonzero error rates persist whenever generative text is left unverified against primary clinical sources (Asgari et al. 2025). Third, attention weights do not furnish guaranteed causal explanations of a model's output. Adversarial probing experiments proved that transformer classifiers can be trained to suppress attention mass on decisive input tokens from 96.2% down to less than 10⁻³% with negligible accuracy loss, confirming that attention heatmaps are hypothesis-generating diagnostics that must be paired with perturbation tests or primary-source verification (Pruthi et al. 2020). Fourth, pretraining large foundation models demands heavy GPU compute and careful energy budgeting, concentrating frontier pretraining in well-resourced centers while most biomedical laboratories rely on shared open checkpoints and targeted fine-tuning.

![Biomedical language model benchmarks, PubMind literature-scale variant mining, and clinical hallucination audit](../assets/figures/chapter11_figure2_biomedical_nlp_benchmarks_hallucination.png)

**Figure 11-2. Empirical biomedical NLP benchmarks, literature-scale variant mining, and clinical hallucination auditing.** (a) BLURB benchmark ablation (Gu et al. 2021) comparing general WordPiece pretraining (79.16), PubMed vocabulary (79.62), whole-word masking (79.96), continual PubMed adaptation (80.03 with PubMed vocabulary; 80.34 with Wikipedia + Books vocabulary), and from-scratch PubMedBERT (80.23 at half compute; 81.16 at full compute), paired with a four-task mean token-length subplot (BC5-chem 35.9 → 28.0, ChemProt 75.4 → 55.5, DDI 106.0 → 75.9, BioASQ 702.4 → 541.4). (b) PubMind variant mining across 41.68M PubMed abstracts and 5.43M PMC full texts (Wang et al. 2026), extracting ~1.3M unique variants (579,844 SNVs, 85,966 gene fusions, 69,993 SVs, 29,457 CNVs) with only 10.6% (97,214 / 916,538) ClinVar overlap and 9/9 functional concordance on evaluated *IRF6* variants (versus 1/8 benign calls by AlphaMissense). (c) CREOLA clinician audit of GPT-4 clinical notes (Asgari et al. 2025), quantifying 1.47% hallucinations across 12,999 note sentences (191 sentences, 44% major: 43% fabricated, 30% negation, 17% contextual, 10% causality), 3.45% omissions across 49,590 transcript sentences (1,712 omitted facts), and prompt-refinement reductions (Exp 3 → 8 major hallucinations 4 → 1, major omissions 24 → 10; Exp 6 → 11 major omissions 61 → 0).

---

## Practical Standards and Parallels with Genomic Sequences

Reliable biomedical NLP workflows pair domain-matched pretrained encoders, curated evaluation data, and human expert verification. Selecting a backbone trained from scratch on domain text—such as PubMedBERT for biomedical abstracts, SciBERT for multidisciplinary scientific prose, or specialized clinical encoders for hospital notes—consistently reduces tokenization fragmentation and improves downstream F1 over general-domain BERT (Beltagy et al. 2019; Gu et al. 2021; Li et al. 2022). During fine-tuning, label precision outweighs raw sample count: 500 dual-annotated examples spanning multiple journals, publication eras, and balanced entity classes yield cleaner decision boundaries than 5,000 noisy automated labels. Evaluation requires reporting precision, recall, and F1 score—alongside error breakdowns for negation and omission on clinical summaries—on test documents drawn from independent journals or health systems outside the training split, keeping clinical experts in the loop to audit high-confidence findings and review ambiguous predictions. These same sequence-modeling components transfer directly to genomic DNA because both human text and chromosomes consist of ordered discrete symbols whose meaning depends on surrounding context. In English prose, roughly 30,000 to 50,000 subword tokens follow syntactic structure so `bank` shifts meaning between `river bank` and `savings bank` and distant clauses connect across a sentence. In genomic DNA, a four-letter alphabet (`A`, `C`, `G`, `T`) organizes into transcription factor binding motifs, splice junctions, exons, and enhancers where `ATG` initiates translation in a 5′ coding context and stays silent inside an intergenic repeat, while an enhancer modulates a promoter up to 1 Mb away. At the same time, four biological differences separate DNA from human prose and define the central challenges of Chapters 12 through 14: DNA lacks whitespace boundaries between functional units, encodes biological activity on both forward and reverse-complement strands, contains roughly 50% repetitive sequence with sparse evolutionary constraint across eukaryotic genomes, and operates across regulatory distances spanning hundreds of kilobases to megabases.

| Modeling Component | Natural-Language Processing | Genomic Sequence Modeling |
|---|---|---|
| Base alphabet | Characters and ~30,000–50,000 subwords | 4 nucleotides (`A`, `C`, `G`, `T`) |
| Tokenization units | Words, WordPiece, BPE | Single bases, overlapping/non-overlapping k-mers, BPE |
| Input representations | Subword embeddings | Nucleotide, k-mer, or DNA BPE embeddings |
| Positional geometry | Sinusoidal, RoPE, ALiBi | Absolute, relative, RoPE, ALiBi, RC-equivariant encodings |
| Sequence interaction | Multi-head self-attention, causal/bidirectional masks | Self-attention, dilated convolutions, FFT long convolutions, selective SSMs |
| Pretraining corpora | Wikipedia, Books, PubMed, PMC full text | Single reference genomes, population WGS, multi-species corpora, WGAs |
| Downstream adaptation | NER, relation extraction, QA, clinical summarization | Enhancer/promoter prediction, splicing, variant scoring, sequence design |

---

## Key Takeaways

- Biomedical literature spans 41,682,357 PubMed abstracts and 5,425,084 PMC Open Access full-text articles (Wang et al. 2026) alongside >200 million UniProt entries, outstripping exact keyword search due to gene synonyms, variant aliases, and contextual paraphrase.
- Dense word embeddings capture distributional similarity via cosine geometry, while domain-specific WordPiece and BPE tokenizers prevent general-domain vocabulary fragmentation (`acetyltransferase` 7 pieces → 1; BioASQ mean length 702.4 → 541.4; Gu et al. 2021).
- Contextualized models apply scaled dot-product multi-head self-attention (`Attention(Q, K, V) = softmax((Q × Kᵀ) / √d_k) × V`) across encoder-only (bidirectional MLM), decoder-only (causal CLM), and encoder–decoder families (Vaswani et al. 2017; Figure 11-1(a)).
- Modern transformers combine RoPE or ALiBi positional encodings, FlashAttention SRAM tiling, and Pre-Norm SwiGLU/GeGLU blocks; IsoFLOPs biological scaling laws across ~260 models show CLMs scale as `N ~ C^0.578, D ~ C^0.422` versus MLMs `N ~ C^0.776, D ~ C^0.230` (Cheng et al. 2024; Figure 11-1(b)).
- From-scratch biomedical pretraining with a domain vocabulary (PubMedBERT BLURB 81.16) outperforms continual pretraining on a general vocabulary (BioBERT 80.34; Gu et al. 2021; Figure 11-2(a)), while SciBERT (+2.11 F1 with 42% vocabulary overlap) confirms the same principle across scientific full text (Beltagy et al. 2019).
- LLM literature mining scales to full PubMed/PMC archives—PubMind extracted ~1.3 million unique variants with only 10.6% ClinVar overlap and 9/9 *IRF6* functional concordance (Wang et al. 2026; Figure 11-2(b))—yet requires verification because GPT-4 clinical notes still exhibit 1.47% hallucinations and 3.45% omissions (CREOLA; Asgari et al. 2025; Figure 11-2(c)) and attention weights can be manipulated below 10⁻³% without reducing accuracy (Pruthi et al. 2020).

---

## Key Terms

| Term | Definition |
|---|---|
| ALiBi (Attention with Linear Biases) | Positional mechanism adding a distance-proportional linear penalty to attention scores, enabling length extrapolation beyond training windows. |
| Attention mechanism | Differentiable routing operation weighting every token's Value vector by softmax-normalized Query–Key compatibility (`softmax(QKᵀ / √d_k)V`). |
| BioBERT | Biomedical encoder initialized from general BERT-Base and continually pretrained on PubMed abstracts (4.5B words) and PMC full texts (13.5B words). |
| Byte-Pair Encoding (BPE) / WordPiece | Subword tokenization algorithms merging frequent character sequences into a compact vocabulary that handles rare biomedical terms without out-of-vocabulary failure. |
| Contextualized embedding | Context-dependent token vector conditioned on all surrounding tokens in a passage, separating distinct senses of polysemous words such as `expression` or `CAT`. |
| CREOLA | Clinician-annotated evaluation framework quantifying hallucination (1.47%) and omission (3.45%) rates in LLM-generated clinical notes (Asgari et al. 2025). |
| Decoder-only transformer | Autoregressive architecture using a lower-triangular causal mask for next-token prediction and sequence design. |
| Distributional hypothesis | Linguistic principle that words occurring in similar surrounding contexts share related semantic properties. |
| Encoder-only transformer | Bidirectional architecture using full unmasked self-attention and masked language modeling for representation learning, NER, and classification. |
| FlashAttention | Hardware-aware exact attention algorithm tiling matrix blocks in GPU SRAM to eliminate `L × L` attention materialization in main memory. |
| Named entity recognition (NER) | Sequence-labeling task identifying and typing biomedical spans such as genes, proteins, variants, disorders, and chemicals in text. |
| PubMedBERT | Biomedical encoder pretrained from scratch on 14M PubMed abstracts with a PubMed-derived WordPiece vocabulary (BLURB 81.16). |
| PubMind | Literature-scale LLM variant-mining resource extracting ~1.3M unique variants from 41.68M PubMed abstracts and 5.43M PMC full texts (Wang et al. 2026). |
| Relationship extraction | Classification task linking recognized biomedical entities into typed interactions such as gene–disorder causality or drug inhibition. |
| RoPE (Rotary Position Embedding) | Relative positional encoding rotating query and key vectors in phase space according to token offset. |
| SciBERT | Scientific encoder pretrained from scratch on 1.14M Semantic Scholar papers (82% biomedical) with a domain vocabulary sharing 42% overlap with general BERT. |

---

## Discussion Questions

### Conceptual Questions

1. Explain why discrete integer encoding and one-hot word vectors fail to represent biomedical synonymy, and show how domain-specific subword tokenization (WordPiece or BPE) solves both vocabulary fragmentation (`acetyltransferase` in 7 pieces versus 1) and unseen terms.

2. Contrast static word embeddings with contextualized self-attention representations using an ambiguous biomedical token such as `expression` or `CAT`. Explain how Query, Key, and Value projections allow the same token to occupy different regions of vector space across two sentences.

3. Compare encoder-only, decoder-only, and encoder–decoder transformers across their attention masks and training objectives. For each of the following biomedical tasks—extracting variant–disease spans from abstracts, generating a patient-facing summary of a genetic report, and translating structured clinical notes into standardized ontologies—specify which family fits best and justify your choice.

4. PubMedBERT (from-scratch pretraining on 14 million PubMed abstracts with a PubMed WordPiece vocabulary) reaches 81.16 on BLURB, outperforming continual PubMed adaptation initialized from general BERT (80.34). Explain the two mechanisms—vocabulary granularity and domain representation fit—that account for this gap.

5. In empirical biological scaling experiments (Cheng et al. 2024), a 10-fold increase in training compute scales parameters roughly 4× and tokens 3× for causal language models (`N ~ C^0.578, D ~ C^0.422`), versus roughly 6× parameters and 1.7× tokens for masked language models (`N ~ C^0.776, D ~ C^0.230`). Explain what this divergence implies for allocating compute budgets when training encoder versus generative models.

### Discussion Questions

1. PubMind extracted ~1.3 million unique genetic variants from PubMed and PMC with only 10.6% overlap with ClinVar (Wang et al. 2026), while CREOLA measured a 1.47% hallucination rate (44% clinically major) and a 3.45% omission rate in GPT-4 clinical notes (Asgari et al. 2025). Design a clinical curation protocol for a diagnostic genomics laboratory that captures literature variants absent from ClinVar without allowing hallucinated associations into patient reports.

2. Pruthi et al. (2020) showed that attention weights on decisive tokens can be reduced from 96.2% to below 10⁻³% with negligible accuracy loss. Given that result, evaluate what role attention visualization should play in biomedical NLP audits and what complementary evidence is needed before deploying a text-mining system in clinical decision support.

3. A biomedical NER pipeline extracts 1,000 gene–disorder associations from literature, of which 800 are accurate, out of 1,200 true associations present in the corpus. Compute the precision, recall, and F1 score, and discuss how publication bias toward well-studied genes could distort downstream hypothesis generation even when precision and recall appear high.

---

## Further Reading

- Asgari, E., Montaña-Brown, N., Dubois, M., Khalil, S., Balloch, J., Yeung, J. A., & Pimenta, D. (2025). A framework to assess clinical safety and hallucination rates of LLMs for medical text summarisation. *npj Digital Medicine*, 8, 274 ([DOI](https://doi.org/10.1038/s41746-025-01670-7)).
- Beltagy, I., Lo, K., & Cohan, A. (2019). SciBERT: A pretrained language model for scientific text. *Proceedings of EMNLP-IJCNLP*, 3615–3620 ([DOI](https://doi.org/10.18653/v1/D19-1371)).
- Cheng, X., Chen, B., Li, P., Gong, J., Tang, J., & Song, L. (2024). Training compute-optimal protein language models. *Advances in Neural Information Processing Systems*, 37 ([DOI](https://doi.org/10.1101/2024.06.06.597716)).
- Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare*, 3(1), 1–23 ([DOI](https://doi.org/10.1145/3458754)).
- Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: a pretrained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240 ([DOI](https://doi.org/10.1093/bioinformatics/btz682)).
- Li, Y., Wehbe, R. M., Ahmad, F. S., Wang, H., & Luo, Y. (2022). A comparative study of pretrained language models for long clinical text. *Journal of the American Medical Informatics Association*, 30(2), 340–347 ([DOI](https://doi.org/10.1093/jamia/ocac225)).
- Pruthi, D., Gupta, M., Dhingra, B., Neubig, G., & Lipton, Z. C. (2020). Learning to deceive with attention-based explanations. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4782–4793 ([DOI](https://doi.org/10.18653/v1/2020.acl-main.432)).
- Simon, E., Swanson, K., & Zou, J. (2024). Language models for biological research: a primer. *Nature Methods*, 21, 1422–1429 ([DOI](https://doi.org/10.1038/s41592-024-02354-y)).
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
- Wang, Y. et al. (2026). PubMind: literature-based genetic variant interpretation at scale. *Nature Communications* ([DOI](https://doi.org/10.1038/s41467-026-68352-2)).
