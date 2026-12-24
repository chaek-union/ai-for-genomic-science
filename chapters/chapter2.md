# Chapter 2: From Biological Intuition to Deep Learning

Between problem sets, you pick up a foam stress ball printed like Earth, toss it into the air, catch it with your eyes closed, and check whether your right index finger lands on water (W) or land (L). After nine tosses you record `W L W W W L W L W`—six waters and three lands, suggesting that roughly 67% of Earth's surface is water. Because nine tosses is a small sample, a true proportion of 60% or 70% could easily produce six waters by chance, so you keep tossing until you reach 100 observations: 71 waters and 29 lands. Your estimate tightens around 71%, and your confidence grows with the extra evidence. Without writing down a single equation, you just performed Bayesian inference: starting from uncertainty, weighing incoming data against prior expectations, and continuously updating your beliefs. Biologists execute this same logic whenever they troubleshoot a failed PCR, evaluate a borderline RNA-seq fold change, inspect read support behind a called variant, or gauge whether a professor's promise of an "easy exam" is trustworthy. Tracing how everyday intuition connects to probability distributions in biology and then to maximum a posteriori (MAP) estimation demystifies neural network training at genomic scale.

---

## Learning Objectives

By the end of this chapter, you will be able to:

- Define prior probability, likelihood, and posterior probability and apply them to everyday and experimental genomic decisions.
- Explain why single-cell gene expression, protein conformations, evolutionary selection, and immune memory follow probability distributions.
- Compute exact discrete and continuous Bayesian updates for the globe-tossing experiment using consistent four-marble bags and binomial likelihoods.
- Connect deep-learning loss functions, L1/L2 regularization, and gradient descent to negative log-likelihood, priors, and MAP estimation.
- Distinguish epistemic from aleatoric uncertainty and evaluate model calibration, ClinGen likelihood ratios, and out-of-distribution failure modes.

---

## Everyday Bayesian Inference

### Intuitive Belief Updating

Human judgment continuously blends background expectations with new observations. Four everyday and laboratory scenarios show the same mathematical rule operating underneath very different contexts.

#### Example 1: First-Semester College Weight at Korea University

Before matriculating, your mother reassures you that busy campus walks and independent living mean you will probably lose weight in college, setting your prior belief near a 65% probability of losing weight. During your first semester at Korea University, new evidence accumulates rapidly: makgeolli gatherings at Central Plaza twice a week, three continuous days of Daedongje festival food and drinks, Goyeonjeon celebrations, post-exam late-night chimaek, and 1 AM convenience-store ramyeon during finals. By the end of the term you have gained 7 kg. Because that social-dining record strongly contradicts the weight-loss hypothesis, your posterior belief shifts sharply—down to roughly 5% for losing weight, up to 85% for gaining weight (leaving 10% for staying stable). Strong evidence overwhelmed an optimistic prior without any conscious probability calculation.

#### Example 2: Reliability of an Easy Exam Announcement

Two weeks before midterms, a professor whose last three exams averaged 68%, 71%, and 65% announces that the upcoming exam will be easy. Drawing on past semesters—when "easy" still meant difficult roughly four times out of five—your prior of 70% confidence that the exam will be hard shifts only modestly downward to a posterior of 55%. When the exam actually averages 87%, that outcome becomes strong new evidence; the updated posterior turns into your next prior, dropping your expectation of a brutal exam to roughly 45% the next time the same professor makes that promise.

#### Example 3: Differential Gene Expression Evidence

In an RNA-seq experiment with `n = 3` biological replicates per condition, Gene X averages 45.3 TPM in controls and 52.1 TPM after treatment (`p = 0.048`). Weighing every piece of evidence together gives a much clearer picture than `p < 0.05` alone: the fold-change is modest (`52.1 / 45.3 = 1.15`, an absolute shift of 6.8 TPM), the p-value sits right on the threshold, and `n = 3` carries wide sampling uncertainty, yet Gene X sits in a pathway previously known to respond to the drug. Combining that pathway prior with weak statistical likelihood leads to a calibrated posterior judgment—roughly 65% confidence that the change is genuine, meriting qRT-PCR validation before building a mechanism around it.

#### Example 4: Variant Call Verification

Inspecting whole-genome sequencing reads at `chr7:55,242,466` (reference `A`, called alternate `G`), you see 8 `G` reads and 2 `A` reads at 10× total depth, mostly Q30+ base quality, inside a moderately repetitive locus. Most positions in a human genome match the reference (~99.9% prior), and low coverage in a repetitive track raises error risk, yet observing 8 high-quality `G` reads is far more plausible under a true heterozygous `A/G` genotype (sampling variation around 50/50) than under a ~2% per-read sequencing error rate, lifting your posterior confidence to roughly 70%. Checking gnomAD adds decisive external evidence: this exact substitution appears in 15 of 280,000 alleles (~140,000 diploid individuals; allele frequency ~0.00005; [Karczewski et al. 2020, Nature](https://doi.org/10.1038/s41586-020-2308-7)) across multiple populations with no artifact flags, pushing your posterior to roughly 95%. Deep neural callers such as DeepVariant ([Poplin et al. 2018, Nature Biotechnology](https://doi.org/10.1038/nbt.4235)) automate this exact inference across billions of genomic sites.

### Formal Structure of Bayes' Rule

All four judgments share one proportional relationship:

```
Posterior ∝ Likelihood × Prior

P(Hypothesis | Data) ∝ P(Data | Hypothesis) × P(Hypothesis)
```

In words, updated belief after observing data is proportional to how well the hypothesis explains the observation multiplied by prior plausibility before seeing the data.

| Scenario | Prior | Likelihood evidence | Posterior |
|----------|-------|---------------------|-----------|
| First-semester weight | Lose weight (65%) | Central Plaza makgeolli, Daedongje, Goyeonjeon, late-night chimaek | Gain weight (85%) |
| Professor's "easy exam" | Hard exam (70%) | Announcement historically reliable ~20% of the time | Still likely hard (55%) |
| RNA-seq Gene X | Pathway responsive (~60%) | Fold-change 1.15, `p = 0.048`, `n = 3` | Moderate confidence (~65%) |
| WGS variant `chr7:55,242,466` | Reference match (~99.9%) | 8/10 Q30+ reads plus 15/280,000 gnomAD alleles | High confidence (~95%) |

Strong observations (an entire semester of late-night snacks or independent population sightings in gnomAD) override an initial prior, whereas noisy or low-reliability cues budge beliefs only slightly.

---

## Probabilistic Structure of Biological Systems

Biological systems operate as probability distributions across cells, conformations, populations, and time. Reporting a single mean summary compresses away biological variability that directly shapes cellular function and model interpretation.

### Example 1: Single-Cell Gene Expression Distributions

Single-cell RNA sequencing of genetically identical T cells drawn from the same donor, tissue, and time point reveals wide cell-to-cell dispersion in *IL2* (interleukin-2) transcript counts (Figure 2-1).

![Single-cell IL2 mRNA molecule counts across ten genetically identical T cells](../assets/figures/chapter2_il2_molecule_counts_v2.png)

**Figure 2-1. Single-cell *IL2* mRNA molecule counts across 10 genetically identical T cells.** Observed counts (`[0, 3, 15, 7, 0, 11, 2, 19, 5, 9]`) span 0 to 19 molecules per cell (two cells carry zero detectable transcripts), with an exact mean of 7.1 molecules per cell, sample standard deviation of 6.42, and sample coefficient of variation of 90.4% (~90%).

This dispersion reflects physical molecular stochasticity: transcription factors bind and dissociate randomly at the promoter, RNA polymerase initiates in discrete bursts, mRNA transcripts decay at random lifetimes, and cells occupy distinct cell-cycle phases and local microenvironments.

<iframe src="../assets/animations/il2-in-every-cell.html" title="Animation: random transcription in forty T cells adds up to a distribution of IL2 mRNA counts" loading="lazy" style="display:block;width:100%;height:538px;margin:1.5em 0 1em;border:0">

![Animation: random transcription in forty T cells adds up to a distribution of IL2 mRNA counts](../assets/animations/il2-in-every-cell.png)

</iframe>

**Animation: From random events in one cell to a distribution across cells.** A simulation, not measured data. In a single T cell, the *IL2* gene is on only while a transcription factor sits on its promoter, and each mRNA breaks down at its own random time, so the count rises and falls. Forty cells do the same thing out of step with one another. Lined up by mRNA count, the cells themselves form the distribution. Individual cells keep changing columns, but the broad spread remains.

Measuring hundreds or thousands of cells from that same population exposes a smooth, right-skewed probability distribution with substantial zero-inflation (Figure 2-2).

![Population-level distribution of IL2 mRNA expression across 1,000 T cells](../assets/figures/chapter2_il2_distribution_v2.png)

**Figure 2-2. Population-level *IL2* mRNA distribution across 1,000 T cells.** Across *n* = 1,000 cells, 12% carry 0 molecules, 31% carry 1–5, 28% carry 6–10, 19% carry 11–15, and 10% carry more than 15. Unlike the discrete 10-cell sample in Figure 2-1, a large cell population resolves the full skewed shape of transcriptional bursting.

Stating that "*IL2* is expressed at 7.1 molecules per cell" reports only the center of a broad distribution (and note that absolute single-cell molecule counts are distinct from relative bulk units such as TPM, transcripts per million). Capturing the biological state requires characterizing dispersion and shape alongside the mean.

### Example 2: Protein Conformational Ensembles

In solution, a protein samples a thermodynamic ensemble of conformations governed by temperature, pH, post-translational modifications, and binding partners (Figure 2-3).

![Illustrative conformational occupancy across four structural states of a folded protein](../assets/figures/chapter2_protein_conformations.png)

**Figure 2-3. Illustrative conformational occupancy of a folded protein.** In solution, molecules populate the lowest-energy native state (75%) alongside alternative conformations (20%), partially unfolded states (4%), and unfolded states (1%).

AlphaFold 2 outputs a single high-probability static structure—analogous pedagogically to a MAP point estimate—paired with a per-residue confidence score (pLDDT), without returning a full conformational posterior. Quantitatively, pLDDT correlates closely with experimental local accuracy (lDDT-Cα, *r* = 0.76 across 10,795 protein chains; [Jumper et al. 2021, Nature](https://doi.org/10.1038/s41586-021-03819-2)), corresponding to median Cα coordinate errors of 0.6 Å for pLDDT > 90, 1.1 Å for 80–90, 1.5 Å for 70–80, and 3.5 Å below 70 ([Terwilliger et al. 2023, Nature Methods](https://doi.org/10.1038/s41592-023-02087-4)). Low pLDDT (<50) often marks intrinsically disordered or flexible segments, yet static confidence scores carry clear limits: mutation-induced shifts in pLDDT (ΔpLDDT) do not predict thermodynamic stability changes ΔΔG (*r* = −0.17; [Pak et al. 2023, PLOS ONE](https://doi.org/10.1371/journal.pone.0282689)), and static single-structure predictions can miss alternative fold-switching states.

### Example 3: Evolutionary Selection as Distribution Updating

Natural selection shifts trait frequencies across generations through a mathematical structure closely analogous to Bayesian updating. Under an idealized clonal-selection (replicator-equation) model—setting aside diploid recombination and incomplete heritability, which attenuate selection response in sexually reproducing populations—suppose an ancestral giraffe population begins with 80% short necks (<2 m), 15% medium necks, and 5% long necks (Figure 2-4).

![Ancestral prior distribution of giraffe neck lengths before environmental shift](../assets/figures/chapter2_giraffe_before.png)

**Figure 2-4. Ancestral prior distribution of neck lengths before an environmental shift.** Before tall-canopy selection begins, the population comprises 80% short, 15% medium, and 5% long necks.

When climate shifts favor tall canopy trees, suppose survival-to-reproduction probabilities (the fitness likelihoods) equal 8% for short necks, 35% for medium necks, and 72% for long necks. Multiplying prior frequencies by fitness likelihoods (`0.80 × 0.08 = 0.064`, `0.15 × 0.35 = 0.0525`, `0.05 × 0.72 = 0.036`; total `0.1525`) and normalizing yields the exact Generation 1 distribution: 42.0% short, 34.4% medium, and 23.6% long. Applying the same selection likelihood a second generation (`0.420 × 0.08 = 0.0336`, `0.344 × 0.35 = 0.1205`, `0.236 × 0.72 = 0.1700`; total `0.3240`) shifts the population to 10.4% short, 37.2% medium, and 52.5% long (Figure 2-5).

![Giraffe neck length frequency shift across two generations of selection](../assets/figures/chapter2_giraffe_after_v2.png)

**Figure 2-5. Trait-frequency shift under repeated selection.** Under exact discrete Bayesian or replicator updating from `[80%, 15%, 5%]` with survival-to-reproduction likelihoods `[8%, 35%, 72%]`, frequencies shift to `[42.0%, 34.4%, 23.6%]` after Generation 1 and `[10.4%, 37.2%, 52.5%]` after Generation 2 (Generation 2 displayed values sum to 100.1% due to one-decimal rounding).

Each generation multiplies the prior frequency distribution by fitness likelihood and normalizes, updating population traits in proportion to reproductive evidence:

```
P(trait | survival) ∝ P(survival | trait) × P(trait)
```

### Example 4: Adaptive Immune Repertoire Updating

The adaptive immune system executes sequential updating within a single organism. Before encountering a novel virus, naive B cells express millions of diverse receptors of which roughly 0.01% bind the pathogen effectively (a broad, diffuse prior). During infection, B cells whose receptors fail to bind undergo apoptosis while binding clones divide, expand, and undergo affinity maturation (likelihood selection). After clearance, memory B cells form an enriched posterior repertoire in which roughly 80% of antigen-specific memory clones bind effectively—an 8,000-fold enrichment—becoming an informed prior that enables rapid secondary responses upon re-exposure or vaccination.

| Biological phenomenon | Single-number caricature | Full probabilistic view |
|-----------------------|--------------------------|-------------------------|
| Gene expression | "*IL2* = 7.1 molecules/cell" | `P(mRNA count | cell type, state, time)` |
| Protein structure | "Protein X adopts fold S" | `P(conformation | sequence, environment)` |
| Evolution | "Population has long necks" | `P(trait | selection regime, generation)` |
| Immune memory | "Antibody Y neutralizes virus Z" | `P(binding efficacy | antigen, exposure history)` |
| Genetic penetrance | "Variant causes disease" | `P(phenotype | genotype, background, environment)` |

Because biological measurements arise from distributions, genomic AI systems gain reliability when they report calibrated uncertainty alongside point predictions.

---

## Formal Bayesian Updating in the Globe-Tossing Experiment

To make these ideas mathematically exact, return to Richard McElreath's globe-tossing experiment from *Statistical Rethinking*. From nine tosses (`W L W W W L W L W`, giving 6 water and 3 land), the sample fraction `6 / 9 = 0.67` provides a point estimate, while Bayesian inference assigns plausibility across every candidate water proportion `p`.

### Uniform Prior Over Discrete Hypotheses

Begin with five discrete candidate proportions: `p = 0.00` (all land), `0.25`, `0.50`, `0.75`, and `1.00` (all ocean). With no prior preference among them, each candidate receives an equal uniform prior of 20% (`0.20`; Figure 2-6).

![Uniform prior assigning equal 20% probability across five water-proportion hypotheses](../assets/figures/chapter2_prior_uniform.png)

**Figure 2-6. Uniform prior across five discrete water proportions.** Before observing any globe tosses, each candidate hypothesis (`p = 0.00, 0.25, 0.50, 0.75, 1.00`) receives an equal 20% probability.

### Likelihood Through the Garden of Forking Paths

Represent every hypothesis as a bag containing exactly *four marbles* (blue = water, white = land) so that every bag spans the identical sample space of 4⁹ = 262,144 possible nine-draw sequences with replacement:

- `p = 0.00` (0 blue, 4 white): cannot produce water, so 0⁶ × 4³ = 0 matching paths.
- `p = 0.25` (1 blue, 3 white): 1 choice per `W` and 3 choices per `L`, yielding 1⁶ × 3³ = 27 matching paths.
- `p = 0.50` (2 blue, 2 white): 2 choices per `W` and 2 choices per `L`, yielding 2⁶ × 2³ = 64 × 8 = 512 matching paths.
- `p = 0.75` (3 blue, 1 white): 3 choices per `W` and 1 choice per `L`, yielding 3⁶ × 1³ = 729 matching paths.
- `p = 1.00` (4 blue, 0 white): cannot produce land, so 4⁶ × 0³ = 0 matching paths.

Keeping bag size fixed at four marbles across every hypothesis is essential; shrinking the `p = 0.50` bag to two marbles would compare 2⁹ = 512 sequences against 4⁹ = 262,144 sequences and falsely collapse `p = 0.50` to a single path. Across all five four-marble bags, `0 + 27 + 512 + 729 + 0 = 1,268` paths match the observed sequence `W L W W W L W L W`.

<iframe src="../assets/animations/counting-paths.html" title="Animation: nine globe tosses and the matching paths through three bags of marbles" loading="lazy" style="display:block;width:100%;height:567px;margin:1.5em 0 1em;border:0">

![Animation: nine globe tosses and the matching paths through three bags of marbles](../assets/animations/counting-paths.png)

</iframe>

**Animation: Counting the paths toss by toss.** Three of the bags are shown, each holding four marbles. At every toss, each surviving path splits into four, and only the branches whose marble matches the result go on. The all-water bag (`p = 1.00`) has the most paths after the first W, but the first L ends all of them. After nine tosses, 729 paths remain for `p = 0.75` and 27 for `p = 0.25`. The spacing between paths is the same for every bag, so the height of each fan shows its likelihood.

### Posterior Probabilities After Normalization

Multiplying each hypothesis's path count by its equal uniform prior (`0.20`) and dividing by the total `1,268` surviving paths yields the exact discrete posterior distribution (Figure 2-7):

- `p = 0.00`: `0 / 1,268 = 0.0%`
- `p = 0.25`: `27 / 1,268 = 2.1%` (2.13%)
- `p = 0.50`: `512 / 1,268 = 40.4%` (40.38%)
- `p = 0.75`: `729 / 1,268 = 57.5%` (57.49%)
- `p = 1.00`: `0 / 1,268 = 0.0%`

![Exact discrete path counts and normalized posterior probabilities across four-marble hypotheses](../assets/figures/chapter2_posterior_calculation_v2.png)

**Figure 2-7. Exact discrete Bayesian normalization after 6 waters and 3 lands across four-marble hypotheses.** (a) Consistent path counts (`0, 27, 512, 729, 0`; total `1,268`). (b) Dividing by `1,268` yields the normalized posterior probabilities: `p = 0.75` carries 57.5%, `p = 0.50` retains 40.4%, `p = 0.25` drops to 2.1%, and extreme hypotheses (`0.00` and `1.00`) drop to 0.0%.

After only nine tosses, `p = 0.75` leads at 57.5%, yet `p = 0.50` still holds 40.4% probability (Figure 2-7(b)), showing genuine small-sample uncertainty that leaves 50% water clearly plausible.

### Continuous Sequential Updating and Sample-Size Sharpening

Extending the hypothesis grid from five discrete points to every continuous proportion `p ∈ [0, 1]` yields a smooth Beta posterior curve (`Beta(W + 1, L + 1)` under a uniform `Beta(1, 1)` prior) that shifts and narrows with every additional toss (Figure 2-8).

![Sequential continuous Beta posterior updating from uniform prior through nine globe tosses](../assets/figures/chapter2_bayesian_updating.png)

**Figure 2-8. Sequential continuous updating from a flat uniform prior.** Curves progress from `Beta(1, 1)` through one water (`Beta(2, 1)`), one water and one land (`Beta(2, 2)`), and nine tosses with 6W and 3L (`Beta(7, 4)`, peaking at `p = 0.67`).

Continuing to 100 tosses (71 water, 29 land) produces the much sharper `Beta(72, 30)` posterior (Figure 2-9).

![Posterior distribution sharpening from 9 tosses to 100 tosses](../assets/figures/chapter2_map_100tosses.png)

**Figure 2-9. Posterior sharpening with sample size.** With 9 tosses (`Beta(7, 4)`), the 95% equal-tailed credible interval spans `0.35–0.88` (95% highest posterior density interval `0.37–0.89`). After 100 tosses (`Beta(72, 30)`), the MAP estimate moves to `0.71` and the 95% credible interval tightens to `0.62–0.79`.

Test how individual water or land observations reshape the exact `Beta(W + 1, L + 1)` posterior and its 95% credible interval in real time using the interactive globe-tossing widget below.

<iframe src="../assets/interactive/ch02-globe-posterior.html" title="Interactive globe-tossing Bayesian posterior updater" loading="lazy" style="display:block;width:100%;height:617px;margin:1.5em 0 1em;border:0">

![Interactive Beta posterior density curve showing MAP estimate and 95% credible interval for globe tosses](../assets/interactive/ch02-globe-posterior.png)

</iframe>

Move the toss-count slider from 1 to 100 or click `+ Water (W)` and `+ Land (L)` to watch the mode converge toward `p = 0.71` as the shaded 95% credible interval shrinks. Next, vary the starting prior itself—comparing uniform, informative, and strongly misleading priors—to see how accumulating data overcomes initial bias.

<iframe src="../assets/interactive/ch02-prior-likelihood.html" title="Interactive Prior times Likelihood equals Posterior sensitivity explorer" loading="lazy" style="display:block;width:100%;height:533px;margin:1.5em 0 1em;border:0">

![Three-panel interactive Prior, Likelihood, and Posterior Beta distributions illustrating how data overcomes a misleading prior](../assets/interactive/ch02-prior-likelihood.png)

</iframe>

Starting from a misleading prior centered at `0.30` (`Beta(6, 14)`), pushing the observation slider toward `N = 200` pulls the posterior mean steadily toward the true water fraction (`0.71`)—mirroring how large genomic training sets overcome suboptimal initialization or moderate regularization priors.

### Binomial Likelihood Formulation

The exact path ratios from the four-marble bags match the binomial probability mass function identically, because dividing each path count by 4⁹ recovers `p⁶(1 − p)³`.

> *Optional: The Math*
>
> For `k` waters in `n` independent tosses with true water fraction `p`, the binomial likelihood is:
>
> ```
> L(p | k, n) = C(n, k) × pᵏ × (1 − p)ⁿ⁻ᵏ,   where C(n, k) = n! / [k! (n − k)!]
> ```
>
> For 6 waters in 9 tosses (`C(9, 6) = 84`):
>
> ```
> L(p = 0.75) = 84 × 0.75⁶ × 0.25³ = 84 × 0.1780 × 0.0156 = 0.234
> L(p = 0.67) = 84 × 0.67⁶ × 0.33³ = 84 × 0.0905 × 0.0359 = 0.273  (peak at p = 6/9)
> L(p = 0.50) = 84 × 0.50⁶ × 0.50³ = 84 × 0.0156 × 0.1250 = 0.164
> L(p = 0.25) = 84 × 0.25⁶ × 0.75³ = 84 × 0.000244 × 0.4219 = 0.00865
> ```
>
> Normalizing `[0, 0.00865, 0.164, 0.234, 0]` gives `2.1%`, `40.4%`, and `57.5%`, agreeing exactly with the four-marble path counts.

---

## From Bayesian Inference to Deep Learning

### Computational Trade-Offs and MAP Estimation

Exact Bayesian inference computes and stores `Posterior(H | D)` over the entire parameter space. For a 300-amino-acid protein containing roughly 5,000 atoms and an astronomical ~10³⁰⁰ possible 3D conformations—or a neural network with millions of continuous weights—integrating over the entire posterior is computationally intractable. Standard deep learning adopts a tractable compromise called maximum a posteriori (MAP) estimation: gradient descent locates a single high-posterior mode quickly without storing the entire distribution (Figure 2-10).

![Continuous Beta posterior density highlighting single MAP peak versus full 95% credible interval](../assets/figures/chapter2_map_9tosses.png)

**Figure 2-10. Continuous `Beta(7, 4)` posterior density after 9 tosses (6W, 3L).** Full Bayesian inference retains the entire density curve—whose 95% equal-tailed credible interval spans `0.35–0.88` (95% HPDI `0.37–0.89`)—whereas MAP estimation reports only the single peak at `p = 0.67` (67% water).

For a single parameter `p` on the globe, storing the entire `Beta(7, 4)` curve is trivial, showing both its peak (`MAP = 0.67`) and its wide 95% credible interval (`0.35–0.88`; Figure 2-10). For protein structures or deep sequence models with millions of parameters, finding a single MAP estimate runs orders of magnitude faster while sacrificing automatic uncertainty intervals.

### Loss Functions and Negative Log-Likelihood

In the discrete globe example, the four-marble path counts rank the candidate hypotheses directly: `p = 0.25` yields 27 paths, `p = 0.50` yields 512 paths, and `p = 0.75` yields 729 paths. Deep learning turns maximizing likelihood into minimizing a loss function—the negative natural logarithm (`−ln`) of the probability the model assigns to the observed truth:

```
Loss = −ln(probability assigned to the true label)
```

For a true genetic variant (`y = 1`) evaluated by a variant caller predicting `ŷ`:

- High confidence and correct (`ŷ = 0.95`): `−ln(0.95) = 0.051` (tiny penalty).
- Complete uncertainty (`ŷ = 0.50`): `−ln(0.50) = 0.693` (moderate penalty).
- Confidently wrong (`ŷ = 0.10`): `−ln(0.10) = 2.303` (steep penalty).

Using the natural logarithm turns products of independent probabilities into sums of per-example losses, preventing numerical underflow and letting gradient descent minimize total error cleanly.

> *Optional: The Math*
>
> Minimizing negative natural-log likelihood is algebraically identical to maximizing likelihood:
>
> ```
> Loss(θ) = −ln P(data | θ) = −Σᵢ ln P(yᵢ | xᵢ, θ)
> ```
>
> Across three variant-calling examples:
> - Variant 1 (True = real, predicted `0.9` real): `Loss₁ = −ln(0.9) = 0.105`
> - Variant 2 (True = error, predicted `0.2` real → `0.8` error): `Loss₂ = −ln(0.8) = 0.223`
> - Variant 3 (True = real, predicted `0.7` real): `Loss₃ = −ln(0.7) = 0.357`
> - Total loss = `0.105 + 0.223 + 0.357 = 0.685`
>
> Different likelihood families correspond directly to standard deep-learning losses: Bernoulli/binomial negative log-likelihood yields binary cross-entropy, while Gaussian negative log-likelihood with constant variance yields mean squared error (MSE).

### Neural Network Training as Posterior Maximization

Training starts from random initial weights (high loss, low posterior density) and iteratively nudges parameters downhill along the negative gradient of the loss—equivalently climbing uphill on the log-posterior curve—until successive updates no longer reduce error and the weights settle near the MAP peak (Figure 2-11).

![Dual view of neural network optimization ascending posterior density and descending negative log-posterior loss](../assets/figures/chapter2_training_climb_v2.png)

**Figure 2-11. Dual view of iterative neural network optimization toward the `Beta(7, 4)` MAP estimate (`θ = 0.67`).** (a) Ascending posterior density across five parameter updates (`θ = 0.15, 0.35, 0.52, 0.62, 0.67`). (b) Equivalent gradient descent down the negative log-posterior loss landscape to the global minimum at the same parameter value.

### Regularization as an Explicit Prior

Suppose two models fit a training set nearly equally well: Model A uses compact weights `[0.3, −0.2, 0.1]` (loss `0.50`), whereas Model B uses extreme weights `[25.7, −31.4, 18.9]` (loss `0.45`). In Bayesian terms, an informative prior centered at zero encodes Occam's razor—preferring smoother, simpler parameter values unless data strongly demand large weights. Adding a regularization penalty to the loss implements this exact prior inside deep learning:

- L1 regularization penalizes the sum of absolute weights (`λ Σ |wᵢ|`), corresponding mathematically to a Laplace prior that drives weak weights to zero and promotes sparsity.
- L2 regularization (weight decay) penalizes the sum of squared weights (`λ Σ wᵢ²`), corresponding mathematically to a Gaussian prior that shrinks large weights smoothly.

> *Optional: The Math*
>
> Under L1 regularization (`Total Loss = Data Loss + λ Σ |wᵢ|`) with `λ = 0.01`:
>
> ```
> Model A: 0.50 + 0.01 × (0.3 + 0.2 + 0.1)    = 0.50 + 0.006 = 0.506
> Model B: 0.45 + 0.01 × (25.7 + 31.4 + 18.9) = 0.45 + 0.760 = 1.210
> ```
>
> Despite Model B's slightly lower raw training loss (`0.45` vs `0.50`), the Laplace prior penalty selects the simpler Model A (`0.506 < 1.210`).

### Correspondence Between Bayesian Inference and Deep Learning

| Bayesian inference | Deep-learning counterpart | Practical role |
|--------------------|---------------------------|----------------|
| Likelihood `P(D | θ)` | Negative log-likelihood loss (cross-entropy, MSE, Poisson) | Scores how well parameters explain training labels |
| Prior `P(θ)` | Regularization penalty (L1 = Laplace, L2 = Gaussian) | Constrains parameter complexity toward simpler solutions |
| Posterior `P(θ | D)` | Trained parameter distribution | Integrates data evidence with prior constraints |
| Point summary (MAP) | Standard trained network weights | Fast single-mode solution tractable across millions of parameters |
| Sequential updating | Gradient descent / fine-tuning | Iteratively moves parameters toward higher posterior probability |

### Epistemic Uncertainty, Aleatoric Uncertainty, and Practical Approximations

Because MAP training discards the width of the posterior, modern genomic machine learning deploys lightweight approximations—including deep ensembles, Monte Carlo dropout, variational inference, and conformal prediction—to recover uncertainty at practical cost. Crucially, uncertainty divides into two distinct sources: *epistemic uncertainty* reflects limited training data or model disagreement and shrinks as new measurements arrive, whereas *aleatoric uncertainty* reflects irreducible biological stochasticity or assay replicate noise that persists even with infinite data. In regulatory genomics, DEGU distills an ensemble's mean and spread into a single student model with separate epistemic and aleatoric heads; distilling DeepSTARR on just 25% of STARR-seq training sequences matches standard full-data training accuracy while preserving calibrated uncertainty ([Zhou et al. 2026, npj Artificial Intelligence](https://doi.org/10.1038/s44387-025-00053-3)). For single-cell spatial transcriptomics, TISSUE provides model-agnostic conformal prediction intervals whose 67% interval widths correlate with actual absolute prediction error at Spearman `0.67` across datasets, flagging uncertain spatial imputations before downstream statistical testing ([Sun et al. 2024, Nature Methods](https://doi.org/10.1038/s41592-024-02184-y)).

---

## Practical Implications for Genomic AI

### Confidence Calibration and Clinical Likelihood Ratios

A model output such as "94% pathogenic" is a posterior probability conditioned on the training dataset's label distribution and feature coverage, not an absolute guarantee. Clinical genetics formalizes how computational scores enter Bayesian variant classification: the ClinGen Sequence Variant Interpretation working group calibrated 13 missense variant predictors into ACMG/AMP PP3 (pathogenic) and BP4 (benign) evidence tiers using a 4.41% gnomAD prior probability of pathogenicity and local positive likelihood ratios (`LR+ = 2.41` for supporting, `5.79` for moderate, `33.53` for strong, and `1,124` for very strong evidence; [Pejaver et al. 2022, American Journal of Human Genetics](https://doi.org/10.1016/j.ajhg.2022.10.013)). Treating model outputs as calibrated likelihood ratios that combine with clinical phenotype, segregation, and functional assays prevents over-interpreting raw softmax probabilities.

### Data Scaling and Posterior Uncertainty

Just as expanding globe observations from 9 tosses to 100 shrinks the 95% credible interval from `0.35–0.88` to `0.62–0.79` (Figure 2-9), expanding genomic training sets from thousands to millions of variants or cells narrows parameter uncertainty and stabilizes generalization. Conversely, rare genetic syndromes, under-sampled cell states, and newly discovered regulatory classes sit in wide-posterior regimes where point predictions fluctuate sharply across training runs.

### Out-of-Distribution Failure Modes

Standard neural networks are notoriously overconfident when test inputs depart from their training distribution. Benchmark evaluations under dataset shift—including genomic out-of-distribution tests—show that vanilla neural networks and post-hoc temperature scaling become confidently wrong as shift grows, whereas deep ensembles remain substantially better calibrated ([Ovadia et al. 2019, NeurIPS](https://doi.org/10.48550/arxiv.1906.02530)). Recent evaluation of genomic language models confirms the same pattern: in-distribution calibration is strong (<8% expected calibration error, ECE), yet calibration degrades sharply under regulatory shift from promoters to enhancers; adding a lightweight epistemic network (epinet) halves HyenaDNA's promoter-to-enhancer ECE from 16.3% to 8.1% ([Hearne et al. 2026, bioRxiv](https://doi.org/10.64898/2026.03.19.712858)). Whenever a model trained predominantly on European cohorts or reference cell lines is applied to an underrepresented ancestry or novel tissue, true uncertainty rises even if the reported point score stays high.

### Bayesian Experimental Design

Bayesian updating also structures multi-step experimental search. Diagnostic pipelines begin where prior probability is highest (coding exons in known disease genes), update downward when exome sequencing returns negative, and expand to whole-genome regulatory, structural, and epigenetic hypotheses. When laboratory capacity permits testing only 10 of 100 candidate variants, ranking candidates by combining computational evidence, biological prior plausibility, and expected value of information—as in active-learning loops from Chapter 1—extracts far more insight per experiment than testing raw top-score predictions blindly.

---

## Math Box: Bayes' Theorem and Components

*This optional section writes out the formal equations behind the globe-tossing examples above.*

### Complete Bayes' Theorem

```
P(H | D) = [P(D | H) × P(H)] / P(D)
```

where `P(H | D)` is the posterior, `P(D | H)` is the likelihood, `P(H)` is the prior, and `P(D) = Σᵢ P(D | Hᵢ) P(Hᵢ)` is the normalizing evidence ensuring posterior probabilities sum to 1.

### Normalization for the Four-Marble Globe Example

Using four-marble path counts (`0, 27, 512, 729, 0`) and equal uniform priors (`0.20` each):

```
Evidence = (0 × 0.2) + (27 × 0.2) + (512 × 0.2) + (729 × 0.2) + (0 × 0.2)
         = 0 + 5.4 + 102.4 + 145.8 + 0
         = 253.6

P(p = 0.75 | 6W, 3L) = 145.8 / 253.6 = 57.5%  (57.49%)
P(p = 0.50 | 6W, 3L) = 102.4 / 253.6 = 40.4%  (40.38%)
P(p = 0.25 | 6W, 3L) =   5.4 / 253.6 =  2.1%  (2.13%)
```

### Binomial Likelihood and Sequential Updating

For `k` successes in `n` binary trials, `L(p | k, n) = C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ`, with `C(9, 6) = 84` giving `L(p = 0.75) = 0.234`, `L(p = 0.67) = 0.273`, and `L(p = 0.50) = 0.164`. Updating sequentially produces the identical final posterior because the posterior after observation 1 serves directly as the prior for observation 2:

```
P(p | W, L) ∝ P(L | p) × P(p | W)
```

---

## Key Takeaways

- Biological quantities—including single-cell *IL2* transcript counts, protein conformational ensembles, trait frequencies under natural selection, and adaptive immune repertoires—operate as probability distributions rather than fixed point values (Figures 2-1–2-5).
- Formal Bayesian updating via `Posterior ∝ Likelihood × Prior` preserves exact sample spaces (such as consistent four-marble bags yielding `57.5%` for `p = 0.75`, `40.4%` for `p = 0.50`, and `2.1%` for `p = 0.25` after 6W and 3L) and quantifies sample-size uncertainty via credible intervals (`0.35–0.88` at `n = 9` tightening to `0.62–0.79` at `n = 100`; Figures 2-6–2-9).
- Standard neural network training performs tractable MAP estimation: minimizing negative natural-log likelihood loss plus L1 (Laplace) or L2 (Gaussian) regularization climbs directly to a high-posterior mode (Figures 2-10 and 2-11).
- Separating epistemic (reducible data/model) from aleatoric (irreducible biological/assay) uncertainty and calibrating outputs through ClinGen likelihood ratios, ensembles, distillation (DEGU), or conformal intervals (TISSUE) guards against out-of-distribution overconfidence.
- As George Box observed, *"All models are wrong, but some are useful."*

---

## Key Terms

| Term | Definition |
|------|------------|
| Bayesian Inference | Updating probability distributions over hypotheses given observed data via Bayes' theorem |
| Prior `P(H)` | Probability assigned to a hypothesis before incorporating new observations |
| Likelihood `P(D \| H)` | Probability of observing the data assuming a specific hypothesis |
| Posterior `P(H \| D)` | Updated probability distribution over hypotheses after incorporating data |
| Maximum a Posteriori (MAP) | Single parameter point maximizing the posterior density |
| Credible Interval | Parameter range containing a specified fraction (such as 95%) of posterior probability mass |
| Negative Log-Likelihood | Loss function `−ln P(D | θ)` minimized to match predictions to observations |
| Regularization (L1 / L2) | Complexity penalty corresponding to Laplace (L1) or Gaussian (L2) priors on network weights |
| Epistemic Uncertainty | Uncertainty arising from limited data or model disagreement, reducible with more observations |
| Aleatoric Uncertainty | Irreducible uncertainty stemming from biological stochasticity or experimental measurement noise |
| Calibration | Agreement between a model's stated confidence probabilities and empirical accuracy rates |
| Out-of-Distribution (OOD) Shift | Mismatch between training data and new test populations, tissues, or experimental conditions |

---

## Discussion Questions

1. How should you evaluate a "95% confidence" rare autism spectrum disorder variant call (`chr15:28,197,037 A>G`) produced by a deep neural caller?

**Answer**: Modern variant callers such as DeepVariant ([Poplin et al. 2018, Nature Biotechnology](https://doi.org/10.1038/nbt.4235)) output posterior genotype probabilities rather than raw likelihoods, yet those posteriors reflect the implicit prior and error distribution of the caller's training benchmarks. At an ultra-rare candidate *de novo* locus in a single patient, true variants are far rarer than common benchmark variants (~0.1% per base overall, and ~70 *de novo* single-nucleotide variants across 3 billion bases), while local repetitive sequence, low read depth (10× vs 100×), or mapping artifacts can raise the local error rate well above the training average. Because of this prior mismatch and local miscalibration, a nominal 95% score should trigger targeted checks—inspecting read pileups and repeat annotations, checking gnomAD allele frequencies, verifying parental sequencing and family segregation, and confirming with orthogonal sequencing before claiming a causal finding.

2. How should you interpret a borderline RNA-seq p-value (`50 ± 5` vs `55 ± 8` TPM, `n = 3`, `p = 0.04`) from a Bayesian perspective?

**Answer**: A p-value is the tail probability of observing data at least as extreme as the sample assuming the null hypothesis of zero difference holds—`P(data as extreme or more extreme | H₀)`—not the point likelihood and not the posterior probability that the gene is truly differentially expressed. With `n = 3` replicates per group, a 1.1-fold mean shift (`55 / 50`), and wide standard deviations (`±5` and `±8` TPM), the control and cancer expression distributions overlap heavily. A Bayesian assessment combines the noisy observed difference with prior pathway plausibility and asks for the posterior probability that the true fold-change exceeds a biologically meaningful threshold (such as 1.5-fold), then updates that belief with external validation such as qRT-PCR or an independent cohort like TCGA.

3. Why can an AlphaFold prediction with high confidence (`pLDDT > 90`) still disagree with an experimental crystal structure?

**Answer**: AlphaFold outputs a single static MAP-like structure conditioned on structural priors learned from the Protein Data Bank—roughly 140,000 experimental structures available at AlphaFold 2's April 2018 training cutoff (and more than 200,000 entries today), heavily enriched for stable, crystallizable domains from well-studied organisms. Although pLDDT correlates closely with experimental accuracy in distribution (*r* = 0.76, median Cα error 0.6 Å above 90; [Jumper et al. 2021, Nature](https://doi.org/10.1038/s41586-021-03819-2); [Terwilliger et al. 2023, Nature Methods](https://doi.org/10.1038/s41592-023-02087-4)), high confidence remains conditional on the target resembling training folds and does not capture out-of-distribution contexts such as missing ligands or binding partners, post-translational modifications, fold-switching alternative conformations, crystal-packing shifts, or mutational destabilization (ΔpLDDT correlates poorly with ΔΔG, *r* = −0.17; [Pak et al. 2023, PLOS ONE](https://doi.org/10.1371/journal.pone.0282689)). Whenever a biological target lies outside the training distribution or depends on cellular context, experimental verification remains essential.

---

## Further Reading

- Hearne et al. (2026). Improving genomic language model reliability under distribution shift. *bioRxiv* (preprint). [DOI: 10.64898/2026.03.19.712858](https://doi.org/10.64898/2026.03.19.712858)
- Jumper et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589. [DOI: 10.1038/s41586-021-03819-2](https://doi.org/10.1038/s41586-021-03819-2)
- Karczewski et al. (2020). The mutational constraint spectrum quantified from variation in 141,456 humans. *Nature* 581, 434–443. [DOI: 10.1038/s41586-020-2308-7](https://doi.org/10.1038/s41586-020-2308-7)
- McElreath, R. (2020). *Statistical Rethinking: A Bayesian Course with Examples in R and Stan* (2nd ed.). Chapman and Hall/CRC.
- Ovadia et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS 2019*. [DOI: 10.48550/arxiv.1906.02530](https://doi.org/10.48550/arxiv.1906.02530)
- Pak et al. (2023). Using AlphaFold to predict the impact of single mutations on protein stability and function. *PLOS ONE* 18, e0282689. [DOI: 10.1371/journal.pone.0282689](https://doi.org/10.1371/journal.pone.0282689)
- Pejaver et al. (2022). Calibration of computational tools for missense variant pathogenicity classification and ClinGen recommendations for PP3/BP4 criteria. *American Journal of Human Genetics* 109, 2163–2177. [DOI: 10.1016/j.ajhg.2022.10.013](https://doi.org/10.1016/j.ajhg.2022.10.013)
- Sun, E. D., Ma, R., Navarro Negredo, P., Brunet, A. & Zou, J. (2024). TISSUE: uncertainty-calibrated prediction of single-cell spatial transcriptomics improves downstream analyses. *Nature Methods* 21, 444–454. [DOI: 10.1038/s41592-024-02184-y](https://doi.org/10.1038/s41592-024-02184-y)
- Terwilliger et al. (2023). AlphaFold predictions are valuable hypotheses and accelerate but do not replace experimental structure determination. *Nature Methods* 21, 110–116. [DOI: 10.1038/s41592-023-02087-4](https://doi.org/10.1038/s41592-023-02087-4)
- Zhou, Z., Rizzo, K., Christensen, R., Tang, Z. & Koo, P. K. (2026). Uncertainty-aware genomic deep learning with knowledge distillation. *npj Artificial Intelligence*. [DOI: 10.1038/s44387-025-00053-3](https://doi.org/10.1038/s44387-025-00053-3)
