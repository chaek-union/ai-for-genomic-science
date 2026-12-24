# Chapter 5: Genetic Variation and Genomic Technologies

Roughly 4.1 to 5.0 million positions in a human genome differ from the GRCh38 reference assembly, and a similar number of differences separate any two unrelated people ([1000 Genomes Project Consortium 2015, Nature](https://doi.org/10.1038/nature15393); Byrska-Bishop et al. 2022). Printed at fifty variants per page, those differences fill roughly 82,000 pages—a stack taller than a person. Hidden somewhere inside that stack may sit a single-nucleotide change explaining early-onset heart disease, an adverse drug reaction, or bitter-taste sensitivity. Many traits and conditions arise from combinations of variants across multiple loci. Two alleles can remain harmless alone yet disrupt a pathway together, and a common allele can produce clinical effects only under a specific environmental exposure. For most of human history, this molecular catalog remained unreadable even while pedigrees and twin studies demonstrated heritability. High-throughput sequencing opened the entire genome to direct inspection in days at steadily falling cost. That shift turned the central challenge of human genetics from reading DNA into searching and interpreting millions of candidate differences.

---

## The Genomic Interpretation Challenge

Interpreting human genetic variation at genome scale confronts four compounding bottlenecks: variant volume, non-coding prevalence, biological context, and limited experimental throughput. High-coverage whole-genome sequencing (WGS) at 30× depth detects roughly 4.7 to 5.0 million small variants per person, combining approximately 4.2 million single-nucleotide variants (SNVs) and 500,000–700,000 small insertions and deletions (indels of 1–50 bp), alongside thousands to tens of thousands of structural variants (SVs) longer than 50 bp (Byrska-Bishop et al. 2022; Gustafson et al. 2024). Reviewing four million variants at one variant per minute, continuously without rest, would require more than seven years for a single patient. Clinical and biobank programs now sequence hundreds of thousands of genomes per year, making manual genome-wide review impossible. Protein-coding sequences (CDS) occupy only about 1.5% of the human genome—roughly 1.1–1.2% strict coding sequence and 2.5–3% total exons when 5′ and 3′ untranslated regions (UTRs) are included. The remaining ~98.5% consists of non-coding DNA populated by promoters, distal enhancers, silencers, insulators, and splice signals that regulate gene output across tissues. The same regulatory nucleotide can remain active in embryonic neurons while staying compacted and silent in adult liver cells, and its phenotypic effect can depend on developmental timing, physiological signals, or epistatic interactions with variants elsewhere in the genome. Gold-standard functional testing through CRISPR editing, cellular phenotyping, or animal modeling demands weeks to months and costs thousands to tens of thousands of dollars per variant, while higher-throughput multiplexed assays reduce per-variant cost only within restricted cell lines and engineered constructs. Computational prioritization therefore bridges the gap between millions of observed sequence differences and the small handful of variants a laboratory or clinic can test directly. The sections below establish the physical classes of genetic variation, compare sequencing platforms and modern reference assemblies (T2T-CHM13v2.0 and the Human Pangenome Reference Consortium graph), survey non-coding regulatory assays, and trace clinical American College of Medical Genetics and Genomics / Association for Molecular Pathology (ACMG/AMP) variant classification.

---

## Classes of Human Genetic Variation

### Single-Nucleotide Variants

Single-nucleotide variants (SNVs) replace one DNA base with another relative to a reference genome (for example, `...ATCG[A]GTCC...` → `...ATCG[G]GTCC...`, an `A>G` substitution) and make up roughly 85% of all human sequence variants, totaling approximately 3.5 to 4.3 million sites per individual genome depending on ancestry and sequencing coverage ([1000 Genomes Project Consortium 2015, Nature](https://doi.org/10.1038/nature15393); Byrska-Bishop et al. 2022). Most SNVs are inherited through the germline from parents, whereas a small fraction arise as *de novo* mutations in parental germ cells or early embryogenesis. Across a typical genome sequenced at 30× WGS coverage, roughly 22,700 to 25,000 variants fall inside protein-coding exons—about 10,625 missense, 11,956 synonymous, and 76 stop-gain SNVs in the expanded 1000 Genomes cohort (Byrska-Bishop et al. 2022), and roughly 13,507 synonymous, 11,289 missense, and 204 predicted loss-of-function variants per exome in gnomAD v4 (Guez et al. 2026, medRxiv preprint). Higher counts around 40,000–50,000 reported for whole-exome sequencing (WES) reflect total captured calls, including flanking intronic bases, UTRs, and small indels alongside coding-exon SNVs. Inside coding sequence, synonymous substitutions alter a codon without changing the encoded amino acid because of genetic code redundancy (for example, `GAA` → `GAG` both encode glutamate), so they are usually neutral unless they disrupt splicing motifs, codon usage, or mRNA stability. Missense substitutions change one amino acid to another (such as `GAA` encoding glutamate to `AAA` encoding lysine), producing consequences that range from benign to severe depending on chemical differences, protein domain position, and evolutionary conservation. Nonsense substitutions convert an amino acid codon into a premature termination codon (such as `TGG` for tryptophan to `TGA` stop), frequently triggering nonsense-mediated mRNA decay or yielding a truncated, nonfunctional protein. Outside coding exons, SNVs can alter transcription factor binding motifs, canonical or cryptic splice junctions, RNA secondary structure, or long-range enhancer activity.

### Small Insertions and Deletions

Insertions and deletions of 1 to 50 bp—referred to as indels (for example, a 2-bp deletion `...ATCGAA[GT]CCTA...` → `...ATCGAA[--]CCTA...`)—account for roughly 12–15% of small human variants, contributing approximately 500,000 to 700,000 calls per high-coverage genome (Byrska-Bishop et al. 2022). Indels arise frequently through replication slippage inside homopolymers and short tandem repeats. High-coverage 30× WGS recovers nearly 1.5-fold more indels than earlier low-coverage sequencing (Byrska-Bishop et al. 2022). Within protein-coding regions, indel length determines reading-frame integrity. Frameshift indels have lengths that are not multiples of three nucleotides, shifting every downstream codon into an altered reading frame that almost always introduces a premature stop codon and induces loss of function. In-frame indels have lengths divisible by three, inserting or removing one or more amino acids without shifting downstream codons; their clinical impact varies from neutral polymorphisms to severe loss of function depending on structural context. Inside non-coding regulatory regions, small indels can create or abolish transcription factor binding motifs, change helical spacing between cooperative binding sites, or perturb local DNA shape and nucleosome positioning. Because repeat-rich loci generate sequencing and mapping ambiguities, indels historically suffered higher error rates than SNVs in short-read pipelines.

### Structural Variants and Copy-Number Variants

Structural variants (SVs) encompass genomic alterations longer than 50 bp, extending from tens of bases to multi-megabase chromosomal rearrangements (Figure 5-1(a)). Although SVs represent less than 1% of variant events by count, a single human genome carries roughly 18 to 20 Mb of sequence altered by SVs—four to five times more affected base pairs than all ~4.2 million SNVs combined (Sudmant et al. 2015; Figure 5-1(b)). Observed per-genome SV counts depend heavily on sequencing technology: low-coverage 1000 Genomes Phase 3 short-read data detected roughly 2,100–2,500 SVs per person (Sudmant et al. 2015), high-coverage 30× short-read WGS raised recovery to roughly 9,679 SVs in 1000 Genomes (Byrska-Bishop et al. 2022) and 13,102 SVs across 490,640 UK Biobank genomes (Carss et al. 2025), and long-read WGS resolves an average of 24,543 SVs per genome (range 20,068–28,734; Gustafson et al. 2024; Figure 5-1(c)). Copy-number variants (CNVs)—unbalanced deletions and duplications that alter DNA dosage—constitute a major subset of SVs. Deletions remove genomic segments and can eliminate entire genes or regulatory landscapes, exemplified by the recurrent 2.5–3 Mb 22q11.2 deletion (LCR22A–D) underlying DiGeorge syndrome, which spans approximately 45 protein-coding genes (and roughly 90 total genes when non-coding RNAs and pseudogenes are counted). Duplications increase gene dosage, as seen in *PMP22* duplication causing Charcot-Marie-Tooth neuropathy type 1A. The remaining non-CNV SVs comprise mobile-element and novel sequence insertions, tandem repeat expansions (which account for roughly half of long-read SV calls alongside deletions and duplications), and balanced rearrangements—inversions that flip segment orientation and translocations that exchange material between chromosomes, such as the t(9;22) *BCR-ABL* fusion in chronic myeloid leukemia. Even when balanced rearrangements leave gene copy number unchanged, breakpoints can truncate coding sequences or separate intact genes from their enhancers across topological domain boundaries.

| Variant class | Typical length | Per-genome count (30× WGS) | Per-genome base-pair footprint | Primary molecular mechanisms |
|---|---|---|---|---|
| SNVs | 1 bp | ~3.5–4.3M (~22.7k–25k coding) | ~4 Mb | Synonymous, missense, nonsense, splice, regulatory motif changes |
| Indels | 1–50 bp | ~500k–700k | ~1–2 Mb | Frameshift or in-frame coding changes; motif spacing disruption |
| SVs — CNVs (deletions, duplications) | >50 bp to >10 Mb | Subset of SVs (~12k in long-read WGS) | Major share of ~18–20 Mb | Gene dosage loss or gain; whole-gene or enhancer deletion |
| SVs — Insertions & tandem repeats | >50 bp to >100 kb | Subset of SVs (~12k in long-read WGS) | Remainder of ~18–20 Mb | Mobile-element insertion; repeat expansion (*HTT*, *FMR1*, *RFC1*) |
| SVs — Balanced (inversions, translocations) | >50 bp to whole arms | Hundreds per genome (long-read) | Rearranged without net loss | Breakpoint gene disruption; enhancer hijacking or disconnection |

![Variant size scale, event count versus base-pair footprint, and SV platform recovery across cohorts](../assets/figures/chapter5_figure1_variant_scale_footprint.png)

**Figure 5-1. Human genetic variation across genomic length scales and sequencing platforms.** (a) Log₁₀-proportional variant-size ruler spanning `1 bp` to `10 Mb`, separating small variants (`1–50 bp`: SNVs and indels; `~4.7–5.0M` per genome, `~22.7k–25k` coding in a genome that is `~98.5%` non-coding) from structural variants (`>50 bp`, with copy-number variants as an unbalanced subset alongside insertions/repeats and balanced rearrangements). (b) Per-genome event counts versus altered base-pair footprint, showing why `~24.5k` long-read SVs remodel `18–20 Mb`—exceeding `~4.2M` SNVs (`~4 Mb`) and `~0.6M` indels (`1–2 Mb`). (c) Per-genome SV discovery across cohorts, rising from `2.1–2.5k` (1KGP low-coverage short-read) and `9,679–13,102` (30× short-read) to `24,543` with 1KGP ONT long-read sequencing.

### Allele Frequency and Purifying Selection

Population allele frequency provides one of the strongest statistical indicators of functional constraint. Variants that impair survival or reproductive fitness are purged by purifying selection over generations, restricting deleterious alleles to low frequencies in the general population, whereas neutral or mildly beneficial alleles can drift to high frequencies. Common variants (minor allele frequency >1%) appear in millions of people and are predominantly benign, though notable exceptions exist—such as the *APOE* ε4 allele (~15% global frequency, increasing late-onset Alzheimer disease risk) and the sickle cell allele (*HBB* p.Glu6Val, maintained by balancing selection against severe malaria). Low-frequency variants (0.1–1%) contain a mixture of neutral polymorphisms and modest-effect risk alleles, while rare (<0.1%) and ultra-rare (<0.01%) variants show strong enrichment for Mendelian pathogenic alleles. *De novo* mutations—present in a child but absent from both parents—occur at roughly 70 events per newborn genome (~65 SNVs and ~5 indels; [Karczewski et al. 2020, Nature](https://doi.org/10.1038/s41586-020-2308-7)) and bypass prior generations of purifying selection, making them prime candidates in severe early-onset developmental disorders. Frequency filtering nevertheless carries two essential caveats. First, most rare variants are still benign because recent population growth continually introduces new neutral mutations. Second, population databases must represent global genetic diversity. Sequencing 245,388 clinical-grade genomes in the *All of Us* Research Program (51.1% non-European genetic ancestry) uncovered more than 1 billion variants, including over 275 million previously unreported alleles (272.1 million non-coding and 3.9 million coding; Bick et al. 2024). European-skewed references therefore inflate false-positive rare-variant calls in patients from underrepresented ancestries.

Explore how purifying selection packs most human genetic variation into rare bins and how minor allele frequency (MAF) cutoffs behave across African, European, and East Asian diversity profiles in the interactive spectrum explorer below.

<iframe src="../assets/interactive/ch05-allele-frequency.html" title="Interactive population allele frequency spectrum and MAF cutoff filter explorer" loading="lazy" style="display:block;width:100%;height:618px;margin:1.5em 0 1em;border:0">

![Interactive log-scale minor allele frequency spectrum across AFR, EUR, and EAS populations with adjustable MAF filter cutoff](../assets/interactive/ch05-allele-frequency.png)

</iframe>

Toggle population overlays and drag the MAF cutoff slider from `5.0%` down to `0.01%` to inspect how common-polymorphism filtering narrows candidate lists while African genomes retain deeper rare-variant diversity (~4.9 million variants per genome versus ~4.1 million in European and East Asian cohorts).

---

## Genome Sequencing Technologies and Reference Assemblies

### Microarrays, Exomes, Whole Genomes, and Pangenome References

Genomic assay choice balances genomic breadth, variant-class sensitivity, data volume, and cost. DNA microarrays hybridize genomic DNA to probes targeting 500,000 to 5 million pre-selected single-nucleotide polymorphisms (SNPs) at USD 50–100 per sample, enabling rapid genome-wide association studies (GWAS) and ancestry genotyping while remaining blind to novel SNVs, rare mutations, and most indels or SVs. Whole-exome sequencing (WES) captures and sequences the ~180,000 protein-coding exons across ~20,000 genes at high depth (80–100×) for roughly USD 300–500 per sample, making it a long-standing clinical diagnostic workhorse for Mendelian conditions. However, a direct head-to-head comparison of WES and WGS across 460,552 UK Biobank participants showed that WES misses approximately 5.7% of coding variants (94.28% present in WES versus 99.40% in WGS) and 61–75% of 5′ and 3′ UTR variants due to capture inefficiency and GC bias, while omitting non-coding regulatory elements and most structural breakpoints entirely (Carss et al. 2025). Whole-genome sequencing eliminates hybrid-capture bias, recovers SNVs, indels, and SVs across coding and non-coding sequence, and has fallen toward USD 200–600 per genome on modern high-throughput instruments, producing roughly 15–25 GB per sample in compressed CRAM format (or ~80–120 GB as uncompressed BAM/FASTQ). Interpreting WGS reads also depends critically on the reference genome itself (Figure 5-2(a)). The widely used linear assembly GRCh38 spans ~3.09 Gb but still contains ~151 Mb of unresolved N-gaps (~4.9% of the assembly), with roughly 8% of bases lying in unresolved or potential-issue assembly regions concentrated in centromeric satellite arrays, acrocentric short arms, and segmental duplications. In 2022, combining 30× PacBio HiFi reads with 120× Oxford Nanopore ultra-long reads produced the first gapless human reference, T2T-CHM13v2.0, spanning 3.055 Gb across all 22 autosomes and chromosome X (~3.117 Gb including chromosome Y; Nurk et al. 2022). That gapless assembly added or corrected 238 Mb of sequence—182 Mb completely absent from GRCh38, containing 1,956 predicted genes including 99 protein-coding genes—and reduced potential-issue bases from 8% in GRCh38 to 0.3% (Nurk et al. 2022). Even a gapless haploid assembly remains a single linear path, introducing reference bias wherever an individual carries haplotypes absent from the reference. The Human Pangenome Reference Consortium (HPRC) addressed linear reference bias by assembling 47 phased diploid genomes (94 haplotypes) from globally diverse ancestries into a variation graph, adding 119 Mb of polymorphic euchromatic sequence and 1,115 gene duplications (Liao et al. 2023). Mapping short-read WGS data to the HPRC pangenome graph cuts small-variant calling errors by 34% and raises structural variant discovery per haplotype by 104%, while reducing mapping bias across DNA, RNA, and chromatin assays (Liao et al. 2023; Taylor et al. 2024; Figure 5-2(a)).

| Assay platform | Target scope | Typical cost | Primary strengths | Key blind spots |
|---|---|---|---|---|
| DNA microarray | 0.5–5M pre-selected SNPs | USD 50–100 | Very low cost; high throughput for GWAS | Cannot discover novel or rare variants; misses SVs |
| Whole-exome sequencing (WES) | ~20,000 genes (~1.5% CDS, 80–100×) | USD 300–500 | High coding depth; compact data size | Misses ~5.7% of coding variants, 61–75% of UTRs, all distal non-coding DNA, most SVs |
| Short-read WGS (30×) | Accessible ~92% of GRCh38 | USD 200–600 | Uniform coverage; detects coding + non-coding SNVs, indels, ~10k–13k SVs | Struggles in tandem repeats, segmental duplications, and complex SVs |
| Long-read WGS (HiFi / ONT) | Full gapless genome + 5mC methylation | USD 500–1,000+ | Resolves ~24.5k SVs, large repeat expansions, direct phasing, native 5mCpG | Higher per-genome reagent cost; larger compute footprint for assembly |

### Short-Read and Long-Read Sequencing Platforms

Short-read sequencing by synthesis (dominated by Illumina, joined by platforms such as Element AVITI and Ultima) generates billions of 150–300 bp reads with >99.9% per-base accuracy at the lowest per-base cost. Its primary limitation is read length: whenever a repetitive sequence, segmental duplication, or structural insertion exceeds 300 bp, short reads fail to anchor uniquely on both flanks, impairing SV calling, repeat-expansion sizing, and variant phasing across maternal and paternal haplotypes. Long-read single-molecule platforms directly overcome that length barrier and have closed the historic accuracy gap since 2019. PacBio High-Fidelity (HiFi) circular consensus sequencing reads 10–25 kb DNA fragments multiple times to reach ~99.8–99.9% accuracy (mean Q27, median Q30; Wenger et al. 2019), with remaining errors concentrated in homopolymers. Crucially, PacBio HiFi also detects native 5-methylcytosine (5mCpG) epigenetic modifications directly from polymerase kinetic signatures (interpulse duration and pulse width), reaching 0.97 AUROC and phased allele-specific methylation even inside repeats inaccessible to bisulfite conversion (Ni et al. 2023). Oxford Nanopore Technologies (ONT) reads native DNA molecules through protein nanopores by measuring ionic current shifts, enabling portable real-time sequencing and ultra-long reads exceeding 4 Mb (with typical N50 values of 50–100 kb). With R10.4.1 pore chemistry, ONT Simplex accuracy now exceeds 99% (>Q20), while ONT Duplex reads—reading both complementary strands of a molecule—reach median Q30 (~99.9%), matching PacBio HiFi and enabling ONT-only diploid human assemblies above Q50 (>99.999% consensus accuracy; Koren et al. 2024). Both long-read technologies directly call 5mC methylation alongside sequence, double structural variant recovery relative to short-read WGS (~24,543 SVs per genome; Gustafson et al. 2024), and enable genome-wide tandem repeat genotyping: tools such as LongTR genotype 937,122 short tandem repeats and VNTRs at 98.5% length concordance, capturing large pathogenic expansions in *HTT*, *FMR1*, *RFC1*, and *ATXN10* that short reads routinely underestimate or miss (Ziaei Jam et al. 2024; Gustafson et al. 2024).

<iframe src="../assets/interactive/ch05-sequencing-tradeoffs.html" title="Interactive sequencing platform trade-offs explorer comparing short-read and long-read instruments" loading="lazy" style="display:block;width:100%;height:627px;margin:1.5em 0 1em;border:0">

![Interactive read length versus per-base accuracy bubble chart across Illumina, Element, PacBio HiFi, and Oxford Nanopore platforms](../assets/interactive/ch05-sequencing-tradeoffs.png)

</iframe>

Filter by study objective—large-cohort SNV discovery, ~24.5k structural variants, native 5mCpG methylation, or gapless T2T assembly—or click individual platform bubbles to compare read length, accuracy, throughput, and per-genome cost.

<iframe src="../assets/animations/repeat-reads.html" title="Short reads and long reads crossing a repeat" loading="lazy" style="display:block;width:100%;height:585px;margin:1.5em 0 1em;border:0">

![Short reads and long reads crossing a repeat](../assets/animations/repeat-reads.png)

</iframe>

**Animation: Why read length governs repeat and insertion resolution.** One genome carries five copies of a 1,500 bp tandem repeat while the reference carries three; short reads originating inside the array map ambiguously to every repeat unit, whereas a long read anchors in unique flanking sequence on both sides and resolves the two extra copies directly.

### Sequencing Depth and Coverage Uniformity

Sequencing depth—the average number of independent reads covering each base—controls sensitivity to heterozygous alleles and resistance to random base-calling errors. At 10× average depth, binomial sampling frequently draws reads from only one parental chromosome at a heterozygous site, with the chance of missing the alternate allele exceeding 10% whenever local depth dips to 3–4×. Low depth also makes genuine rare alleles difficult to separate from random sequencing errors. Clinical WGS therefore targets 30–40× mean depth so that both alleles receive strong independent support while scattered base errors stay isolated. Major population biobank cohorts have adopted the same ~30× standard, superseding earlier 10–15× designs. UK Biobank sequenced 490,640 genomes at 32.5× mean coverage, identifying ~1.5 billion variants (Carss et al. 2025). *All of Us* sequenced 245,388 genomes at ≥30× (Bick et al. 2024), and the expanded 1000 Genomes cohort reached 34× (Byrska-Bishop et al. 2022). Specialized designs occupy either end of the depth spectrum: low-pass WGS for statistical genotype imputation operates at 0.5–4×, targeted clinical WES runs at 80–100× to compensate for uneven hybrid-capture efficiency, somatic cancer and mosaicism studies push to 100× or higher to detect low-allele-fraction clones, and single-cell DNA sequencing remains sparse at 0.01–1× per cell. Average depth alone never guarantees uniform sensitivity, because GC-rich first exons, low-complexity repeats, and paralogous intervals can drop to 5× even inside a 30× genome and require local coverage quality control before a variant is declared absent.

<iframe src="../assets/animations/read-pileup.html" title="How sequencing depth reveals a heterozygous variant" loading="lazy" style="display:block;width:100%;height:591px;margin:1.5em 0 1em;border:0">

![How sequencing depth reveals a heterozygous variant](../assets/animations/read-pileup.png)

</iframe>

**Animation: Tracking one heterozygous position as reads accumulate.** With four reads, random sampling can draw exclusively from one chromosome copy and miss the variant; by 30× depth, roughly half of reads support the alternate base while scattered sequencing errors remain isolated singletons.

---

## Non-Coding Regulatory Architecture and Chromatin States

### *Cis*-Regulatory Elements and Splicing Signals

Approximately 98.5% of the human genome lies outside protein-coding sequence. Within that non-coding fraction, ENCODE Phase IV maps 2,373,014 candidate *cis*-regulatory elements (cCREs) across 1,679 human biosamples, covering 21% of the genome—up from 926,535 cCREs across 503 cell and tissue types in ENCODE Phase III (Abascal et al. 2020; Moore et al. 2025). Promoters sit immediately upstream of transcription start sites (typically spanning 100–1,000 bp), assemble RNA polymerase II and basal transcription factors around core motifs such as TATA boxes, initiator elements, and CpG islands, and control baseline transcriptional initiation. Enhancers span roughly 50–1,500 bp, harbor clustered transcription factor binding sites (TFBSs), operate in highly cell-type-specific combinations, and physically loop across tens of kilobases—sometimes more than a megabase—to boost target promoter output. Long-range enhancer perturbation produces striking human phenotypes without touching the coding sequence. Point variants in a conserved craniofacial enhancer roughly 1.1–1.45 Mb upstream of *SOX9* selectively disrupt mandibular *SOX9* expression and cause isolated Pierre Robin sequence (micrognathia, glossoptosis, and cleft palate; Benko et al. 2009). By contrast, coding *SOX9* mutations or closer upstream translocations and deletions (~50–930 kb) cause generalized campomelic dysplasia with widespread skeletal malformation. Silencers recruit repressive complexes to suppress transcription, with 9,972 candidate silencers directly annotated in ENCODE Phase IV (Moore et al. 2025), while insulators bound by CTCF establish boundaries between regulatory domains so enhancers cannot inappropriately activate neighboring genes. Finally, canonical U2-intron splice sites define exon-intron boundaries via the 5′ donor dinucleotide (`GT`), the 3′ acceptor dinucleotide (`AG`), and an intronic branch-point adenosine ~20–50 bp upstream of the acceptor. Variants disturbing these motifs or nearby exonic splicing enhancers induce exon skipping, intron retention, or cryptic splice-site activation, forming a major source of pathogenic loss-of-function alleles in clinical genes such as *BRCA1*.

### Chromatin States and Histone Modifications

Nuclear DNA wraps around histone octamers to form nucleosomes and higher-order chromatin, so identical sequence can adopt accessible or silenced biochemical states across tissues. Post-translational chemical tags on histone tails distinguish functional regulatory states across the genome. Tri-methylation of histone H3 lysine 4 (`H3K4me3`) forms sharp peaks at active promoters near transcription start sites. Mono-methylation at the same residue (`H3K4me1`) marks broader enhancer regions. Acetylation of histone H3 lysine 27 (`H3K27ac`) distinguishes active promoters and active enhancers from inactive or primed elements and strongly tracks local transcriptional output. Conversely, tri-methylation of lysine 27 (`H3K27me3`) marks Polycomb-repressed developmental loci, and tri-methylation of lysine 9 (`H3K9me3`) marks constitutive heterochromatin across repetitive elements and centromeres. Alongside histone marks, physical chromatin accessibility separates open, nucleosome-depleted DNA accessible to transcription factors from tightly wrapped, silent chromatin. In variant interpretation, non-coding substitutions falling inside open, H3K27ac-marked regulatory elements active in a disease-relevant cell type carry far higher prior probability of perturbing gene expression than variants buried in tissue-silent heterochromatin.

| Epigenetic mark or state | Primary genomic association | Functional interpretation for variants |
|---|---|---|
| H3K4me3 | Active promoters (sharp peaks at TSS) | Disrupts transcription initiation or core promoter TF binding |
| H3K4me1 | Primed and active enhancers | Marks candidate enhancer span; strongest when paired with H3K27ac |
| H3K27ac | Active promoters and active enhancers | High prior probability of cell-type-specific regulatory effect |
| H3K27me3 | Polycomb-repressed developmental loci | Silent in assayed tissue; may activate in another developmental stage |
| H3K9me3 | Constitutive heterochromatin and repeats | Permanently compacted; low baseline regulatory prior |
| Open chromatin (DNase / ATAC) | Nucleosome-depleted regulatory DNA | Accessible to TF binding; high cell-type specificity |

---

## Functional Genomics Assays as AI Training Data

### ChIP-seq and Chromatin Accessibility Assays

Computational models that predict variant impact from DNA sequence depend on genome-wide experimental measurements linking sequence to biochemical activity. Chromatin immunoprecipitation sequencing (ChIP-seq) maps where individual transcription factors or modified histones associate with DNA by crosslinking proteins to chromatin with formaldehyde, fragmenting the DNA, immunoprecipitating the target protein with a specific antibody, sequencing captured fragments, and mapping reads to call binding peaks at ~100–300 bp resolution. Large consortium catalogs built on ChIP-seq span hundreds of transcription factors and histone marks across 503 cell and tissue types in ENCODE Phase III and 1,679 biosamples across 42 human organs in ENCODE Phase IV (Abascal et al. 2020; Moore et al. 2025). Those multi-tissue binding and histone profiles supply the primary multi-task training labels for sequence-to-function deep-learning models in Part 3. Chromatin accessibility assays complement protein-specific ChIP-seq by capturing all open regulatory elements simultaneously at ~50–200 bp resolution. DNase-seq cleaves accessible DNA with DNase I endonuclease and resolves fine transcription factor footprints, though it requires larger cell numbers and more laborious library preparation. ATAC-seq (assay for transposase-accessible chromatin using sequencing) uses hyperactive Tn5 transposase to cut open chromatin and insert sequencing adapters in a single step, operating cleanly on 50,000 nuclei or at single-nucleus resolution. Single-nucleus ATAC-seq (snATAC-seq) and joint snRNA+snATAC multiomics now map cell-type-specific chromatin accessibility across dozens of brain and organ cell subclasses directly from heterogeneous tissue without bulk averaging (Adameyko et al. 2024; Han et al. 2025).

<iframe src="../assets/animations/atac-peak.html" title="How open chromatin becomes an ATAC-seq peak" loading="lazy" style="display:block;width:100%;height:593px;margin:1.5em 0 1em;border:0">

![How open chromatin becomes an ATAC-seq peak](../assets/animations/atac-peak.png)

</iframe>

**Animation: How open chromatin produces an ATAC-seq peak.** Tn5 cuts exposed regulatory DNA in neurons so sequenced fragments accumulate into a sharp peak, whereas nucleosomes shield the identical DNA sequence in liver cells, placing the same genetic variant in accessible DNA in one lineage and compacted chromatin in another.

### Three-Dimensional Chromatin Conformation and Massively Parallel Reporter Assays

Identifying an active enhancer leaves two critical questions: which target gene does it regulate, and does a specific nucleotide change alter transcriptional output? Chromosome conformation capture assays address target-gene linkage by crosslinking spatially adjacent DNA segments inside the nucleus, digesting and ligating nearby ends, and sequencing hybrid fragments to quantify physical 3D contact frequencies. Genome-wide Hi-C resolves chromatin organization from 1 kb to 1 Mb resolution, revealing active A versus inactive B compartments, self-interacting topologically associating domains (TADs) bounded by CTCF, and distal enhancer-promoter loops. Micro-C pushes contact mapping down to nucleosome (~200 bp) resolution, while Promoter-Capture Hi-C enriches sequencing depth around promoter-anchored contacts. Massively parallel reporter assays (MPRAs) and self-transcribing active regulatory region sequencing (STARR-seq) directly measure causal regulatory activity across thousands to hundreds of thousands of synthesized reference and alternate alleles in parallel. In an MPRA, each candidate sequence is paired with a unique DNA barcode upstream of a reporter gene, transfected or virally integrated into target cells, and scored by RNA-to-DNA barcode sequencing ratios comparing variant against reference activity. At consortium scale, ENCODE Phase IV functionally assayed 97% of all 2.37 million human cCREs across STARR-seq, MPRA, CRISPR interference, and transgenic mouse platforms (Moore et al. 2025). Episomal reporter assays nevertheless test short sequences outside native chromatin neighborhoods and miss long-range looping or developmental-stage specificity. Combining 3D contact maps, native epigenomic tracks, and reporter perturbations therefore produces the richest supervision for predictive models (Figure 5-2(b)).

![Reference genome evolution from GRCh38 to HPRC pangenome and aligned cis-regulatory functional genomics tracks](../assets/figures/chapter5_figure2_pangenome_regulatory.png)

**Figure 5-2. Reference genome evolution and multi-modal *cis*-regulatory assay alignment.** (a) Progression from linear GRCh38 (`~3.09 Gb`, `~151 Mb` N-gaps [`~4.9%`], `~8%` potential-issue bases) through gapless T2T-CHM13v2.0 (`3.055 Gb` autosomes + X; `~3.117 Gb` with Y; `+182 Mb` new sequence; `0.3%` issue bases) to the HPRC pangenome graph (94 phased diverse haplotypes reducing small-variant errors by 34% and increasing SV discovery by 104% per haplotype). (b) Chromatin looping between a distal enhancer (`H3K27ac`/`H3K4me1`) and promoter (`H3K4me3`/Pol II) insulated by convergent CTCF boundaries from a Polycomb-silenced (`H3K27me3`) nucleosome-packed locus, vertically aligned to ChIP-seq, ATAC-seq, Hi-C/Micro-C (`E–P` solid contact arc inside dashed CTCF TAD loop), and MPRA/STARR-seq (ENCODE4 2.37M cCREs, 97% functionally assayed).

---

## Clinical Variant Interpretation and the Role of AI

### Clinical Diagnostic Workflow and ACMG/AMP Classification

Translating raw sequencing reads into a clinical report follows a multi-stage filtering and evidence-synthesis workflow. Variant calling first maps sequencing reads to a reference assembly (GRCh38, T2T-CHM13v2.0, or a pangenome graph), identifies positions differing from reference, and removes low-quality technical artifacts. That calling stage yields roughly 4.5–5.0 million variants from WGS or ~40,000–50,000 calls from WES. Genomic annotation then assigns each variant its transcript consequence, splice proximity, or regulatory element overlap alongside population allele frequencies from reference catalogs such as gnomAD v4.1 (807,162 individuals) and prior clinical assertions from ClinVar and OMIM. Computational prioritization filters out common polymorphisms (>1% allele frequency for rare Mendelian phenotypes), applies family inheritance filters, and ranks remaining rare variants by predicted functional disruption. Expert clinical curators next synthesize computational scores with patient phenotype fit, family segregation, gene-disease validity, and published functional studies. Laboratories classify each clinically evaluated variant into one of the five standardized ACMG/AMP categories (Richards et al. 2015): pathogenic, likely pathogenic, variant of uncertain significance (VUS), likely benign, or benign. Because manual evidence curation demands roughly four to eight hours of specialist time per complex case, clinical interpretation cannot scale linearly with rapidly expanding patient sequencing volumes.

| Clinical workflow stage | Core operations | Typical WGS variant volume |
|---|---|---|
| Variant calling and QC | Read mapping, variant calling, base/mapping quality filtering | Raw reads → ~4.5–5.0M calls |
| Genomic and database annotation | Transcript consequence, gnomAD v4.1 AF, ClinVar/OMIM lookup | ~4.5–5.0M annotated calls |
| Computational filtering and ranking | Rare-AF filter, inheritance filter, conservation and AI prioritization | ~50k rare → tens to hundreds |
| Clinical evidence curation | Phenotype match, segregation, literature, functional assays | Tens → 1–5 candidates |
| ACMG/AMP reporting | Five-tier classification (pathogenic to benign) and clinical sign-off | 1–3 reported variants |

### Interpretation Challenges of Non-Coding Variants and Computational Objectives

Protein-coding variants obey a well-defined triplet genetic code in which premature stop codons, frameshift indels, and disruptive substitutions inside conserved catalytic cores have clear mechanistic hypotheses. Non-coding regulatory variants lack any comparable lookup table. Enhancer grammar depends on cooperative transcription factor binding affinities, motif spacing, strand orientation, local chromatin state, and tissue-specific cofactor availability. Regulatory alleles also frequently exert quantitative, partial effects—for example, reducing target gene expression by 25–30% only in developing cortical neurons or embryonic pancreatic beta cells during a narrow gestational window. Such developmental and cell-type constraints are difficult to recapitulate even in stem-cell-derived organoids. Artificial intelligence models address these gaps by learning sequence-to-function relationships directly from massive functional genomics compendia (ENCODE, Roadmap Epigenomics, single-cell atlases, and MPRAs). Once trained, these models integrate DNA sequence with chromatin accessibility, 3D conformation, and evolutionary constraint to score every possible single-nucleotide or structural change *in silico* within minutes. Clinical and scientific adoption nevertheless requires more than high ranking accuracy: genomic AI systems must also deliver calibrated uncertainty estimates, mechanistic interpretability identifying which motifs or chromatin tracks drive each score, and reliable generalization across cell types and ancestries.

---

## Key Takeaways

- A typical human genome carries 4.1 to 5.0 million small variants (~85% SNVs and ~12–15% indels, including ~22,700–25,000 coding variants) plus ~9,700–13,100 short-read or ~24,500 long-read structural variants; copy-number variants form an unbalanced subset of SVs that together alter ~18–20 Mb per genome (Figure 5-1).
- Protein-coding exons occupy only ~1.5% of the human genome (~2.5–3% including UTRs), leaving ~98.5% non-coding DNA in which ENCODE Phase IV annotates 2.37 million candidate *cis*-regulatory elements covering 21% of the genome.
- Reference assemblies progressed from linear GRCh38 (~151 Mb N-gaps) to gapless T2T-CHM13v2.0 (0.3% issue bases) and the 94-haplotype HPRC pangenome graph (−34% small-variant errors, +104% SV recall; Figure 5-2(a)).
- Modern ~30× population WGS cohorts (UK Biobank 490,640 genomes; *All of Us* 245,388 genomes, 51.1% non-European ancestry) expose WES capture blind spots (~5.7% coding and 61–75% UTR variants missed) and ancestry gaps, while Q30 PacBio HiFi and ONT Duplex long-read platforms jointly resolve complex SVs, pathogenic repeats, and native 5mCpG methylation.
- Multi-modal functional genomics assays (ChIP-seq, DNase-seq, ATAC-seq, single-nucleus multiomics, Hi-C/Micro-C, and MPRAs) supply the experimental supervision connecting DNA sequence to clinical ACMG/AMP variant interpretation (Figure 5-2(b)).

---

## Key Terms

| Term | Definition |
|---|---|
| Allele Frequency | Proportion of chromosomes in a population carrying a specific allele; purifying selection enriches deleterious alleles at low frequencies |
| ATAC-seq | Assay for Transposase-Accessible Chromatin using sequencing; uses Tn5 transposase to map open chromatin genome-wide in bulk or single nuclei |
| Candidate *Cis*-Regulatory Element (cCRE) | Biochemically annotated non-coding DNA element (promoter, enhancer, silencer, or insulator) defined by chromatin accessibility, histone marks, and CTCF binding |
| ChIP-seq | Chromatin immunoprecipitation sequencing; maps genome-wide binding sites of transcription factors or histone modifications |
| Copy-Number Variant (CNV) | Unbalanced structural variant (deletion or duplication, >50 bp) that alters DNA copy number and gene dosage; a subset of SVs |
| *De Novo* Variant | Germline mutation present in an offspring but absent from both biological parents (~70 per human genome) |
| Enhancer | Distal *cis*-regulatory DNA element that increases target gene transcription in a cell-type- and stage-dependent manner |
| Epistasis | Non-additive interaction in which the phenotypic impact of one variant depends on alleles at other loci |
| Frameshift Indel | Coding insertion or deletion whose length is not a multiple of 3 bp, shifting all downstream codons |
| Hi-C | Genome-wide chromosome conformation capture mapping pairwise 3D nuclear contacts, TADs, compartments, and enhancer-promoter loops |
| Indel | Small DNA insertion or deletion, conventionally 1–50 bp in length |
| Missense Variant | Coding SNV substituting one amino acid for another in the translated protein |
| MPRA | Massively Parallel Reporter Assay; quantifies regulatory effects of thousands of synthesized alleles simultaneously via RNA/DNA barcode ratios |
| Nonsense Variant | Coding SNV introducing a premature termination codon, often triggering nonsense-mediated decay |
| Pangenome Graph | Variation-graph reference combining multiple phased diploid assemblies across ancestries to reduce linear reference bias |
| Promoter | Regulatory region immediately upstream of a transcription start site directing RNA polymerase assembly |
| Splice Site | Exon-intron boundary sequence (`GT` donor, `AG` acceptor, branch point) guiding pre-mRNA splicing |
| Structural Variant (SV) | Genomic alteration >50 bp, including unbalanced CNVs (deletions, duplications), insertions, repeat expansions, inversions, and translocations |
| Synonymous Variant | Coding SNV altering a codon without changing the encoded amino acid |
| Variant of Uncertain Significance (VUS) | ACMG/AMP classification for a variant lacking sufficient evidence to be called pathogenic or benign |
| Whole-Exome Sequencing (WES) | Targeted sequencing of protein-coding exons (~1.5% of the genome) |
| Whole-Genome Sequencing (WGS) | Sequencing across coding and non-coding DNA genome-wide |

---

## Discussion Questions

1. A missense variant in a cancer predisposition gene appears at 0.01% allele frequency in one population database and 2% frequency in another. How do those frequencies alter clinical interpretation, and what demographic or technical factors (such as ancestry representation in *All of Us* versus European-skewed cohorts) could explain the discrepancy?

2. A research group studying structural variants in neurodevelopmental disorders has budget for either 1,000 short-read WGS genomes at 30× coverage or 200 long-read WGS genomes at 30× coverage. Which variant classes (CNVs, novel insertions, tandem repeat expansions, balanced inversions) would each design recover or miss, and how does statistical power trade off against per-genome SV completeness?

3. A heterozygous non-coding variant in a distal enhancer 800 kb upstream of a neurodevelopmental gene lowers enhancer output by 25% exclusively in developing cortical neurons. Why is this variant difficult to validate experimentally, and why might carriers display variable clinical penetrance?

4. Fifty rare regulatory variants sit near congenital heart disease genes, and an MPRA budget covers five candidates. How would you rank those fifty variants using sequence motifs, tissue-matched H3K27ac/ATAC-seq tracks, evolutionary conservation, and Promoter-Capture Hi-C loops?

5. Two variants have no measurable effect individually yet cause a developmental syndrome when co-inherited. Why do standard single-variant clinical filters miss epistatic pairs, and what data or modeling hurdles limit machine-learning detection of epistasis?

6. Trio WES of a child with a severe developmental disorder identifies only two *de novo* coding missense variants, both in genes without known disease associations and at poorly conserved residues. How would you evaluate those candidates, and why might reanalysis with long-read WGS or non-coding regulatory annotation uncover the true causal allele?

7. A neonatal diabetes patient carries a candidate variant in an enhancer active only in embryonic pancreatic beta cells during gestational weeks 8–12. Why can patient-derived peripheral blood or fibroblasts not validate this variant directly, and how can models trained on developmental single-nucleus chromatin data help?

8. Clinical WGS commonly targets 30× depth while somatic tumor sequencing targets 100× or higher. Explain quantitatively why a 30× genome can still miss heterozygous variants in GC-rich or repetitive intervals, and discuss when a cohort study benefits more from broader sample size at 30× versus higher depth in fewer participants.

---

## Further Reading

### Human Variation, Reference Genomes, and Biobank WGS

- Auton, A. et al. (2015). A global reference for human genetic variation. *Nature*, 526, 68–74.
- Byrska-Bishop, M. et al. (2022). High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell*, 185, 3426–3440.
- Nurk, S. et al. (2022). The complete sequence of a human genome. *Science*, 376, 44–53.
- Liao, W.-W. et al. (2023). A draft human pangenome reference. *Nature*, 617, 312–324.
- Taylor, D. J. et al. (2024). Beyond the Human Genome Project: The age of complete human genome sequences and pangenome references. *Annual Review of Genomics and Human Genetics*, 25, 77–104.
- All of Us Research Program Genomics Investigators / Bick, A. G. et al. (2024). Genomic data in the All of Us Research Program. *Nature*, 627, 340–346.
- Carss, K. J. et al. / UK Biobank Whole-Genome Sequencing Consortium (2025). Whole-genome sequencing of 490,640 UK Biobank participants. *Nature*, 645, 392–401.
- Karczewski, K. J. et al. (2020). The mutational constraint spectrum quantified from variation in 141,456 humans. *Nature*, 581, 434–443. [DOI: 10.1038/s41586-020-2308-7](https://doi.org/10.1038/s41586-020-2308-7)

### Long-Read Sequencing, Structural Variants, and Tandem Repeats

- Sudmant, P. H. et al. (2015). An integrated map of structural variation in 2,504 human genomes. *Nature*, 526, 75–81.
- Sedlazeck, F. J. et al. (2018). Accurate detection of complex structural variations using single-molecule sequencing. *Nature Methods*, 15, 461–468.
- Wenger, A. M. et al. (2019). Accurate circular consensus long-read sequencing improves variant detection and assembly of a human genome. *Nature Biotechnology*, 37, 1155–1162.
- Ni, P. et al. (2023). DNA 5-methylcytosine detection and methylation phasing using PacBio circular consensus sequencing. *Nature Communications*, 14, 4054.
- Gustafson, J. A. et al. (2024). High-coverage nanopore sequencing of samples from the 1000 Genomes Project to build a comprehensive catalog of human genetic variation. *Genome Research*, 34, 2061–2073.
- Koren, S. et al. (2024). Gapless assembly of complete human and plant chromosomes using only nanopore sequencing. *Genome Research*, 34, 1919–1930.
- Ziaei Jam, H. et al. (2024). LongTR: Genome-wide profiling of genetic variation at tandem repeats from long reads. *Genome Biology*, 25, 176.

### Non-Coding Regulation and Functional Genomics

- Benko, S. et al. (2009). Highly conserved non-coding elements on either side of *SOX9* associated with Pierre Robin sequence. *Nature Genetics*, 41, 359–364.
- ENCODE Project Consortium (2012). An integrated encyclopedia of DNA elements in the human genome. *Nature*, 489, 57–74.
- Maurano, M. T. et al. (2012). Systematic localization of common disease-associated variation in regulatory DNA. *Science*, 337, 1190–1195.
- Shendure, J. & Akey, J. M. (2015). The origins, determinants, and consequences of human mutations. *Science*, 349, 1478–1483.
- Deplancke, B., Alpern, D. & Gardeux, V. (2016). The genetics of transcription factor DNA binding variation. *Cell*, 166, 538–554.
- Abascal, F. et al. / ENCODE Project Consortium (2020). Expanded encyclopaedias of DNA elements in the human and mouse genomes. *Nature*, 583, 699–710.
- Adameyko, I. et al. (2024). Applying single-cell and single-nucleus genomics to studies of cellular heterogeneity and cell fate transitions in the nervous system. *Nature Neuroscience*, 27, 2278–2291.
- Moore, J. E. et al. / ENCODE Project Consortium (2025). An expanded registry of candidate cis-regulatory elements. *Nature*, 649, 388–398.

### Clinical Variant Interpretation and Online Resources

- Richards, S. et al. (2015). Standards and guidelines for the interpretation of sequence variants. *Genetics in Medicine*, 17, 405–424.
- Rehm, H. L. et al. (2015). ClinGen—the Clinical Genome Resource. *New England Journal of Medicine*, 372, 2235–2242.
- gnomAD Browser (`gnomad.broadinstitute.org`) — Allele frequencies and constraint metrics across 807,162 individuals in gnomAD v4.1 (730,947 exomes and 76,215 genomes)
- ENCODE Portal (`encodeproject.org`) — Functional genomics datasets and the ENCODE Phase IV cCRE registry
- UCSC Genome Browser (`genome.ucsc.edu`) — Genome visualization across GRCh38, T2T-CHM13v2.0, and HPRC pangenome tracks
- ClinVar (`ncbi.nlm.nih.gov/clinvar`) — Public archive of clinical variant assertions and ACMG/AMP interpretations
