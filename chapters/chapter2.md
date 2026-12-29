# Chapter 2: From Biological Intuition to Deep Learning

Between problem sets, you pick up a foam stress ball printed like Earth, toss it into the air, catch it with your eyes closed, and check whether your right index finger lands on water (W) or land (L). After nine tosses you record `W L W W W L W L W`—six waters and three lands, suggesting that roughly 67% of Earth's surface is water. Because nine tosses is a small sample, a true proportion of 60% or 70% could easily produce six waters by chance, so you keep tossing until you reach 100 observations: 71 waters and 29 lands. Your estimate tightens around 71%, and your confidence grows with the extra evidence. Without writing down a single equation, you just performed **Bayesian inference**—updating probability distributions over hypotheses by weighing incoming data against prior expectations. Biologists execute this same logic whenever they troubleshoot a failed PCR, evaluate a borderline RNA-seq fold change, inspect read support behind a called variant, or gauge whether a professor's promise of an "easy exam" is trustworthy. Tracing how everyday intuition connects to probability distributions in biology and then to maximum a posteriori (MAP) estimation demystifies neural network training at genomic scale.

---

## Everyday Bayesian Inference

### Intuitive Belief Updating

Human judgment continuously blends background expectations with new observations. Four everyday and laboratory scenarios show the same mathematical rule operating underneath very different contexts.

#### First-Semester College Weight at Korea University

Before you start at Korea University, suppose you expect to lose weight from walking between classrooms. That expectation is your prior belief. Once classes begin, you enjoy late nights over fried chicken and beer after exams. During finals, you often have instant noodles as a midnight snack. What you have observed so far is how you eat. Even before you step on the scale, you are less sure that you have lost weight. That is your updated belief. The number you see when you finally step on the scale is your measured weight.

#### Reliability of an Easy Exam Announcement

Suppose your professor announces that the exam will be easy. How often did the professor say that in past semesters when the exam turned out to be hard? How often did the professor say it when the exam turned out to be easy? If the announcement was more common before easy exams, hearing it makes a hard exam less likely in your judgment. If the professor made the announcement equally often in both cases, the probability you assign to a hard exam stays the same.

#### Differential Gene Expression Evidence

Consider hypothetical RNA-seq data for Gene X with three biological replicates per group, written as `n = 3`. Mean expression is 45.3 TPM in controls and 52.1 TPM in treated samples, so the ratio is `52.1 / 45.3 ≈ 1.15`. Suppose an appropriate test of no change gives p = 0.048. What is the probability that the true fold change exceeds 1.5? A p-value is a tail probability under the null hypothesis. A posterior probability for that threshold needs a prior on effect sizes and a likelihood that includes variability among replicates. A known pathway response may inform that prior, but these summary statistics alone cannot give the posterior.

#### Variant Call Verification

Imagine that 8 of 10 reads show G and 2 show the reference A at a repetitive site. Compare the genotypes A/A, A/G and G/G. If the reads are independent and equally likely to carry A or G under A/G, the probability of exactly 8 G reads is `45 / 1,024 ≈ 4.4%`, because 45 of the 1,024 equally likely read patterns have 8 G reads (**Figure 2-1**). This is the probability of the data given a genotype. Posterior probabilities require likelihoods and priors for all candidate genotypes. Reads that are misaligned together can violate independence. Population data such as gnomAD inform allele frequencies ([Karczewski et al. 2020](https://doi.org/10.1038/s41586-020-2308-7)). DeepVariant learns to classify genotypes from read evidence ([Poplin et al. 2018](https://doi.org/10.1038/nbt.4235)).

![Ten reads over one site and the probability of each number of G reads under the genotype A/G](../assets/figures/ch02_fig01_reads_and_genotype.png)

**Figure 2-1. Eight G reads under one genotype.** (a) Ten reads cover a site where the reference has A. Eight carry G and two carry A. (b) If the genotype is A/G, each number of G reads has the probability shown. Exactly eight G reads have a probability of 45/1,024, or 4.4%. This is the probability of the data under A/G, not the probability that the genotype is A/G.

### Formal Structure of Bayes' Rule

All four judgments share one proportional relationship:

```
Posterior ∝ Likelihood × Prior

P(Hypothesis | Data) ∝ P(Data | Hypothesis) × P(Hypothesis)
```

In words, the **posterior** (`P(H | D)`, the updated probability distribution over hypotheses after incorporating data) is proportional to the **likelihood** (`P(D | H)`, the probability of observing the data assuming a specific hypothesis) multiplied by the **prior** (`P(H)`, the probability assigned to a hypothesis before incorporating new observations; **Table 2-1**).

**Table 2-1. How evidence changes a prior belief.** Numerical posteriors need a probability model for the observations under each hypothesis.

| Situation | Prior belief | Observed evidence | Updated judgment |
|----------|-------|---------------------|-----------|
| Weight after starting university | You expect to lose weight by walking between classrooms. | You have fried chicken and beer after exams and often eat instant noodles late at night during finals. | Even before you weigh yourself, you are less sure you have lost weight. |
| Exam difficulty | You have an initial estimate of the probability of a hard exam. | The professor announces that the exam will be easy. | If the professor made this announcement equally often before hard and easy exams, your estimate stays the same. |
| Expression of gene X in an RNA-seq experiment | Gene X belongs to a pathway that responds to the drug, so you expect its expression may change. | With 3 biological replicates per group, expression in the treated group is 1.15 times that in the control group (p = 0.048). | To estimate the probability that the true expression ratio exceeds 1.5, you need a prior distribution for the effect size and a likelihood model that accounts for variation among replicates. |
| Genotype at a site in a repetitive region | You assign prior probabilities to A/A, A/G, and G/G. | Of 10 reads, 8 show G. | To update the genotype probabilities, compare the likelihood of this observation under each genotype and account for possible alignment errors. |

Strong observations (an entire semester of late-night snacks or independent population sightings in gnomAD) override an initial prior, whereas noisy or low-reliability cues budge beliefs only slightly.

---

## Probabilistic Structure of Biological Systems

Biological systems operate as probability distributions across cells, conformations, populations, and time. Reporting a single mean summary compresses away biological variability that directly shapes cellular function and model interpretation.

### Single-Cell Gene Expression Distributions

Single-cell RNA sequencing of genetically identical T cells drawn from the same donor, tissue, and time point reveals wide cell-to-cell dispersion in *IL2* (interleukin-2) transcript counts (**Figure 2-2a**).

![IL2 mRNA molecules in ten T cells and the distribution of molecule counts in 1,000 T cells](../assets/figures/ch02_fig02_il2_in_t_cells.png)

**Figure 2-2. *IL2* mRNA in genetically identical T cells.** (a) Ten cells. Each red dot is one *IL2* mRNA molecule, and the number below each cell is its count. The mean is 7.1 molecules, the sample standard deviation 6.42 and the coefficient of variation 90.4%. (b) The same measurement in 1,000 cells. Each small cell stands for 10 cells.

This dispersion reflects physical molecular stochasticity: transcription factors bind and dissociate randomly at the promoter, RNA polymerase initiates in discrete bursts, mRNA transcripts decay at random lifetimes, and cells occupy distinct cell-cycle phases and local microenvironments.

<iframe src="../assets/animations/il2-in-every-cell.html?v=2" title="Animation: random transcription in forty T cells adds up to a distribution of IL2 mRNA counts" loading="lazy" style="display:block;width:100%;height:542px;margin:1.5em 0 1em;border:0">

![Animation: random transcription in forty T cells adds up to a distribution of IL2 mRNA counts](../assets/animations/il2-in-every-cell.png)

</iframe>

In a stochastic simulation of a single T cell, the *IL2* gene is active only while a transcription factor sits on its promoter, and each mRNA breaks down at its own random time, so the molecule count rises and falls continuously. Forty cells undergo the same random bursting out of phase with one another; lined up by mRNA count, the cells themselves form a broad distribution whose shape remains steady even as individual cells move between columns.

Measuring hundreds or thousands of cells from that same population exposes a smooth, right-skewed probability distribution with substantial zero-inflation (**Figure 2-2b**).

Stating that "*IL2* is expressed at 7.1 molecules per cell" reports only the center of a broad distribution (and note that absolute single-cell molecule counts are distinct from relative bulk units such as TPM, transcripts per million). Capturing the biological state requires characterizing dispersion and shape alongside the mean.

### Protein Conformational Ensembles

In solution, a protein samples a thermodynamic ensemble of conformations governed by temperature, pH, post-translational modifications, and binding partners (**Figure 2-3**).

![Four shapes of one protein above an energy curve whose wells hold 75, 20, 4 and 1 of 100 molecules](../assets/figures/ch02_fig03_protein_shapes.png)

**Figure 2-3. Four shapes of one protein.** Each green ball in a well is one of 100 molecules. Most take the native shape, which has the lowest free energy. The depths of the wells follow from the percentages, which are examples. The heights of the barriers between the wells are drawn by hand.

AlphaFold 2 outputs a single high-probability static structure—analogous pedagogically to a MAP point estimate—paired with a per-residue confidence score (pLDDT), without returning a full conformational posterior. Quantitatively, pLDDT correlates closely with experimental local accuracy (lDDT-Cα, *r* = 0.76 across 10,795 protein chains; [Jumper et al. 2021](https://doi.org/10.1038/s41586-021-03819-2)), corresponding to median Cα coordinate errors of 0.6 Å for pLDDT > 90, 1.1 Å for 80–90, 1.5 Å for 70–80, and 3.5 Å below 70 ([Terwilliger et al. 2023](https://doi.org/10.1038/s41592-023-02087-4)). Low pLDDT (<50) often marks intrinsically disordered or flexible segments, yet high static confidence (`pLDDT > 90`) still reflects structural priors learned from the Protein Data Bank—roughly 140,000 experimental structures at AlphaFold 2's April 2018 training cutoff and more than 200,000 entries today, heavily enriched for stable crystallizable domains. Predictions can therefore diverge from experimental crystal or cryo-EM structures whenever missing ligands, binding partners, post-translational modifications, crystal-packing shifts, or fold-switching conformations alter the native state, and mutation-induced shifts in pLDDT (ΔpLDDT) fail to predict thermodynamic stability changes ΔΔG (*r* = −0.17; [Pak et al. 2023](https://doi.org/10.1371/journal.pone.0282689)).

### Evolutionary Selection as Distribution Updating

Natural selection shifts trait frequencies across generations through a mathematical structure closely analogous to Bayesian updating. Under an idealized clonal-selection (replicator-equation) model—setting aside diploid recombination and incomplete heritability, which attenuate selection response in sexually reproducing populations—suppose an ancestral giraffe population begins with 80% short necks (<2 m), 15% medium necks, and 5% long necks (**Figure 2-4**).

![Animals with short, medium and long necks beside a tall tree, and their shares over two generations](../assets/figures/ch02_fig04_neck_length_selection.png)

**Figure 2-4. Selection for longer necks.** (a) Share of animals with each neck length that survive to reproduce when only tall trees remain. The percentages are examples. (b) Shares of short (gray), medium (light orange) and long (orange) necks before selection and after one and two generations. The rounded shares of generation 2 add up to 100.1%.

When climate shifts favor tall canopy trees, suppose survival-to-reproduction probabilities (the fitness likelihoods) equal 8% for short necks, 35% for medium necks, and 72% for long necks (**Figure 2-4a**). Multiplying prior frequencies by fitness likelihoods (`0.80 × 0.08 = 0.064`, `0.15 × 0.35 = 0.0525`, `0.05 × 0.72 = 0.036`; total `0.1525`) and normalizing yields the exact Generation 1 distribution: 42.0% short, 34.4% medium, and 23.6% long. Applying the same selection likelihood a second generation (`0.420 × 0.08 = 0.0336`, `0.344 × 0.35 = 0.1205`, `0.236 × 0.72 = 0.1700`; total `0.3240`) shifts the population to 10.4% short, 37.2% medium, and 52.5% long (**Figure 2-4b**).

Each generation multiplies the prior frequency distribution by fitness likelihood and normalizes, updating population traits in proportion to reproductive evidence:

```
P(trait | survival) ∝ P(survival | trait) × P(trait)
```

### Adaptive Immune Repertoire Updating

The adaptive immune system executes sequential updating within a single organism. Before encountering a novel virus, naive B cells express millions of diverse receptors of which roughly 0.01% bind the pathogen effectively (a broad, diffuse prior). During infection, B cells whose receptors fail to bind undergo apoptosis while binding clones divide, expand, and undergo affinity maturation (likelihood selection). After clearance, memory B cells form an enriched posterior repertoire in which roughly 80% of antigen-specific memory clones bind effectively—an 8,000-fold enrichment (**Figure 2-5**)—becoming an informed prior that enables rapid secondary responses upon re-exposure or vaccination. Across scales from single-cell transcription to genetic penetrance, point summaries compress away distributional information that full conditional probabilities preserve (**Table 2-2**).

![One binding B cell among 10,000, its division during infection, and a memory population in which 80% bind](../assets/figures/ch02_fig05_b_cell_repertoire.png)

**Figure 2-5. B cells before, during and after an infection.** Before infection, about 1 in 10,000 naive B cells binds the virus (green). During infection, binding cells divide and their receptors mutate, so a few daughter cells no longer bind. Some of the cells that do not bind (gray) die, crossed out here, and others stay. Among the memory cells, about 80% bind the virus.

**Table 2-2. Point summaries versus probabilistic distributions across biological phenomena.**

| Biological phenomenon | Single-number caricature | Full probabilistic view |
|-----------------------|--------------------------|-------------------------|
| Gene expression | "*IL2* = 7.1 molecules/cell" | `P(mRNA count ∣ cell type, state, time)` |
| Protein structure | "Protein X adopts fold S" | `P(conformation ∣ sequence, environment)` |
| Evolution | "Population has long necks" | `P(trait ∣ selection regime, generation)` |
| Immune memory | "Antibody Y neutralizes virus Z" | `P(binding efficacy ∣ antigen, exposure history)` |
| Genetic penetrance | "Variant causes disease" | `P(phenotype ∣ genotype, background, environment)` |

Because biological measurements arise from distributions, genomic AI systems gain reliability when they report calibrated uncertainty alongside point predictions.

---

## Formal Bayesian Updating in the Globe-Tossing Experiment

To make these ideas mathematically exact, return to Richard McElreath's globe-tossing experiment from *Statistical Rethinking* ([McElreath 2020](https://doi.org/10.1201/9780429029608)). From nine tosses (`W L W W W L W L W`, giving 6 water and 3 land), the sample fraction `6 / 9 = 0.67` provides a point estimate, while Bayesian inference assigns plausibility across every candidate water proportion `p`.

### Uniform Prior Over Discrete Hypotheses

Begin with five discrete candidate proportions: `p = 0.00` (all land), `0.25`, `0.50`, `0.75`, and `1.00` (all ocean). With no prior preference among them, each candidate receives an equal uniform prior of 20% (`0.20`).

### Likelihood Through the Garden of Forking Paths

Represent every hypothesis as a bag containing exactly *four marbles* (blue = water, white = land) so that every bag spans the identical sample space of 4⁹ = 262,144 possible nine-draw sequences with replacement:

- `p = 0.00` (0 blue, 4 white): cannot produce water, so 0⁶ × 4³ = 0 matching paths.
- `p = 0.25` (1 blue, 3 white): 1 choice per `W` and 3 choices per `L`, yielding 1⁶ × 3³ = 27 matching paths.
- `p = 0.50` (2 blue, 2 white): 2 choices per `W` and 2 choices per `L`, yielding 2⁶ × 2³ = 64 × 8 = 512 matching paths.
- `p = 0.75` (3 blue, 1 white): 3 choices per `W` and 1 choice per `L`, yielding 3⁶ × 1³ = 729 matching paths.
- `p = 1.00` (4 blue, 0 white): cannot produce land, so 4⁶ × 0³ = 0 matching paths.

Keeping bag size fixed at four marbles across every hypothesis is essential; shrinking the `p = 0.50` bag to two marbles would compare 2⁹ = 512 sequences against 4⁹ = 262,144 sequences and falsely collapse `p = 0.50` to a single path. Across all five four-marble bags, `0 + 27 + 512 + 729 + 0 = 1,268` paths match the observed sequence `W L W W W L W L W`.

<iframe src="../assets/animations/counting-paths.html?v=2" title="Animation: nine globe tosses and the matching paths through three bags of marbles" loading="lazy" style="display:block;width:100%;height:567px;margin:1.5em 0 1em;border:0">

![Animation: nine globe tosses and the matching paths through three bags of marbles](../assets/animations/counting-paths.png)

</iframe>

Three of the four-marble bags are traced toss by toss. At every toss, each surviving path splits into four, and only the branches whose marble matches the observed result continue. The all-water bag (`p = 1.00`) produces the most paths after the first `W`, but the first `L` eliminates all of them. After nine tosses, 729 paths remain for `p = 0.75` and 27 for `p = 0.25`; because vertical path spacing is identical across bags, the height of each fan directly reflects its likelihood.

### Posterior Probabilities After Normalization

Five bags with four marbles each represent five possible fractions of water on a globe, with blue marbles for water, white marbles for land (**Figure 2-6a**), and a prior probability of `0.20` for each bag (**Figure 2-6b**). After six waters and three lands, the numbers of compatible paths in order are `0, 27, 512, 729, 0` (**Figure 2-6c**). To get posterior probabilities, multiply each count by its prior and divide by the sum of these weighted counts. Because the prior is common to every hypothesis, it cancels from the numerator and the denominator. Dividing each count by `1,268` therefore yields the posterior probabilities (**Figure 2-6d**).

- `p = 0.00`: `0 / 1,268 = 0.0%`
- `p = 0.25`: `27 / 1,268 = 2.1%` (2.13%)
- `p = 0.50`: `512 / 1,268 = 40.4%` (40.38%)
- `p = 0.75`: `729 / 1,268 = 57.5%` (57.49%)
- `p = 1.00`: `0 / 1,268 = 0.0%`

![Five bags of four marbles with their prior, the number of matching paths and the posterior](../assets/figures/ch02_fig06_marbles_and_paths.png)

**Figure 2-6. From marbles to posterior probabilities.** Each column is one hypothesis. (a) Bags with 0 to 4 blue marbles (water) among four. (b) Every bag has the same prior probability. (c) Number of paths that give six waters and three lands in the observed order. The area of each square shows this number. (d) Dividing each number by the total of 1,268 gives the posterior.

After only nine tosses, `p = 0.75` leads at 57.5%, yet `p = 0.50` still holds 40.4% probability (**Figure 2-6d**), showing genuine small-sample uncertainty that leaves 50% water clearly plausible.

### Continuous Sequential Updating and Sample-Size Sharpening

Extending the hypothesis grid from five discrete points to every continuous proportion `p ∈ [0, 1]` yields a smooth Beta posterior curve (`Beta(W + 1, L + 1)` under a uniform `Beta(1, 1)` prior) that shifts and narrows with every additional toss (**Figure 2-7**).

![Posterior curve before any toss and after each of nine globe tosses](../assets/figures/ch02_fig07_nine_tosses.png)

**Figure 2-7. The posterior after each of nine tosses.** W is water and L is land. The solid curve is the posterior after the toss, and the dashed curve is the posterior before it. The first plot shows the uniform prior, `Beta(1, 1)`. After nine tosses the posterior is `Beta(7, 4)`, with its peak at 0.67.

Continuing to 100 tosses (71 water, 29 land) produces the much sharper `Beta(72, 30)` posterior (**Figure 2-8**). The parameter span containing a specified fraction (such as 95%) of posterior probability mass—the **credible interval**—narrows sharply as observations accumulate.

![Posterior curves after 9 and 100 tosses with their peaks and 95% intervals](../assets/figures/ch02_fig08_more_tosses.png)

**Figure 2-8. Nine tosses and 100 tosses.** Posteriors after 9 tosses, `Beta(7, 4)`, and after 100 tosses, `Beta(72, 30)`. Open circles mark the peaks. The bars below show the 95% equal-tailed credible intervals, and the line in each bar marks the peak. The 95% highest posterior density interval after 9 tosses is 0.37–0.89.

Sequential water and land observations continuously reshape the `Beta(W + 1, L + 1)` density and tighten its 95% credible interval as sample size grows.

<iframe src="../assets/interactive/ch02-globe-posterior.html" title="Interactive globe-tossing Bayesian posterior updater" loading="lazy" style="display:block;width:100%;height:617px;margin:1.5em 0 1em;border:0">

![Interactive Beta posterior density curve showing MAP estimate and 95% credible interval for globe tosses](../assets/interactive/ch02-globe-posterior.png)

</iframe>

As toss count grows from 1 to 100, the posterior mode converges toward `p = 0.71` while the shaded 95% credible interval shrinks steadily. Comparing uniform, informative, and strongly misleading starting priors shows how accumulating evidence overrides initial bias.

<iframe src="../assets/interactive/ch02-prior-likelihood.html" title="Interactive Prior times Likelihood equals Posterior sensitivity explorer" loading="lazy" style="display:block;width:100%;height:533px;margin:1.5em 0 1em;border:0">

![Three-panel interactive Prior, Likelihood, and Posterior Beta distributions illustrating how data overcomes a misleading prior](../assets/interactive/ch02-prior-likelihood.png)

</iframe>

Even from a strongly misleading prior centered at `0.30` (`Beta(6, 14)`), accumulating up to `N = 200` observations pulls the posterior mean steadily toward the true water fraction (`0.71`), mirroring how large genomic training sets overcome suboptimal initialization or moderate regularization priors.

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

Exact Bayesian inference computes and stores `Posterior(H | D)` over the entire parameter space. For a 300-amino-acid protein containing roughly 5,000 atoms and an astronomical ~10³⁰⁰ possible 3D conformations—or a neural network with millions of continuous weights—integrating over the entire posterior is computationally intractable. Standard deep learning adopts a tractable compromise called **maximum a posteriori (MAP)** estimation: gradient descent locates a single parameter point maximizing the posterior density without storing the entire distribution (**Figure 2-8**).

For a single parameter `p` on the globe, storing the entire `Beta(7, 4)` curve is trivial, showing both its peak (`MAP = 0.67`) and its wide 95% credible interval (`0.35–0.88`; **Figure 2-8**). For protein structures or deep sequence models with millions of parameters, finding a single MAP estimate runs orders of magnitude faster while sacrificing automatic uncertainty intervals.

### Loss Functions and Negative Log-Likelihood

In the discrete globe example, the four-marble path counts rank the candidate hypotheses directly: `p = 0.25` yields 27 paths, `p = 0.50` yields 512 paths, and `p = 0.75` yields 729 paths. Deep learning turns maximizing likelihood into minimizing a loss function—the **negative log-likelihood** (`−ln P(D | θ)`), defined as the negative natural logarithm of the probability the model assigns to the observed truth:

```
Loss = −ln(probability assigned to the true label)
```

For a true genetic variant (`y = 1`) evaluated by a variant caller predicting `ŷ` (**Figure 2-9**):

- High confidence and correct (`ŷ = 0.95`): `−ln(0.95) = 0.051` (tiny penalty).
- Complete uncertainty (`ŷ = 0.50`): `−ln(0.50) = 0.693` (moderate penalty).
- Confidently wrong (`ŷ = 0.10`): `−ln(0.10) = 2.303` (steep penalty).

![Probability given to a true variant in three calls and the loss of each call](../assets/figures/ch02_fig09_loss_of_a_call.png)

**Figure 2-9. Loss of three calls for a true variant.** Left: probability that the caller gives to the variant. Right: loss, the negative natural logarithm of that probability. Falling from 0.95 to 0.50 adds 0.642 to the loss, and falling from 0.50 to 0.10 adds 1.609.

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

### Maximum Likelihood and Posterior Modes

Suppose the parameter is the water fraction on a globe. Under a uniform prior the likelihood and the posterior peak at the same value. Moving uphill on the posterior or downhill on its negative logarithm targets the same mode (**Figure 2-10**). A neural network trained by minimizing negative log likelihood aims for maximum likelihood. Adding the negative log prior gives a maximum a posteriori (MAP) objective. A finite run of gradient descent need not find its global optimum.

![Five successive parameter values on the posterior density and on its negative logarithm](../assets/figures/ch02_fig10_up_and_down.png)

**Figure 2-10. One peak, seen as a maximum and as a minimum.** Circles 1 to 5 are five successive values of the water fraction: 0.15, 0.35, 0.52, 0.62 and 0.67. (a) On the posterior density, `Beta(7, 4)`, the steps go up to the peak. (b) On the negative logarithm of the same density, they go down to the minimum. Both are at 0.67.

### Regularization as an Explicit Prior

Suppose two models fit a training set nearly equally well: Model A uses compact weights `[0.3, −0.2, 0.1]` (loss `0.50`), whereas Model B uses extreme weights `[25.7, −31.4, 18.9]` (loss `0.45`; **Figure 2-11a**). In Bayesian terms, an informative prior centered at zero encodes Occam's razor—preferring smoother, simpler parameter values unless data strongly demand large weights. Adding a **regularization** penalty to the loss implements this exact prior inside deep learning:

- **L1 regularization** penalizes the sum of absolute weights (`λ Σ |wᵢ|`), corresponding mathematically to a Laplace prior that drives weak weights to zero and promotes sparsity.
- **L2 regularization** (weight decay) penalizes the sum of squared weights (`λ Σ wᵢ²`), corresponding mathematically to a Gaussian prior that shrinks large weights smoothly (**Figure 2-11b**).

![Weights of two models, Laplace and Gaussian priors, and the total loss of the two models](../assets/figures/ch02_fig11_penalty_as_prior.png)

**Figure 2-11. A penalty on large weights.** (a) The three weights of each model. (b) Priors that correspond to L1 and L2 regularization, drawn with the same variance. (c) Total loss with an L1 penalty (λ = 0.01). Blue is the data loss and red is the penalty. Model A has a penalty of only 0.006.

> *Optional: The Math*
>
> Under L1 regularization (`Total Loss = Data Loss + λ Σ |wᵢ|`) with `λ = 0.01`:
>
> ```
> Model A: 0.50 + 0.01 × (0.3 + 0.2 + 0.1)    = 0.50 + 0.006 = 0.506
> Model B: 0.45 + 0.01 × (25.7 + 31.4 + 18.9) = 0.45 + 0.760 = 1.210
> ```
>
> Despite Model B's slightly lower raw training loss (`0.45` vs `0.50`), the Laplace prior penalty selects the simpler Model A (`0.506 < 1.210`; **Figure 2-11c**).

### Correspondence Between Bayesian Inference and Deep Learning

Once we specify a likelihood and a prior distribution, we can interpret some learning objectives in terms of Bayesian inference (**Table 2-3**).

**Table 2-3. Correspondence between Bayesian inference concepts and deep-learning training components.**

| Bayesian inference | Deep-learning counterpart | Practical role |
|--------------------|---------------------------|----------------|
| Likelihood `P(D ∣ θ)` | Negative log-likelihood loss (cross-entropy, MSE, Poisson) | Scores how well parameters explain training labels |
| Prior `P(θ)` | Regularization penalty (L1 = Laplace, L2 = Gaussian) | Constrains parameter complexity toward simpler solutions |
| Posterior distribution | The distribution of network weights after you observe the data | A single set of weights cannot tell you how wide this distribution is. |
| Maximum a posteriori (MAP) estimation | Minimize the sum of the negative log likelihood and the negative log prior density. | The resulting estimate is a parameter value at which the posterior density is highest. |
| Sequential Bayesian updating | When new data arrive, use the previous posterior distribution as the prior distribution. | Repeating a gradient descent step on the same sample gives you no new observation. |

### Epistemic Uncertainty, Aleatoric Uncertainty, and Practical Approximations

Because MAP training discards the width of the posterior, modern genomic machine learning deploys lightweight approximations—including deep ensembles, Monte Carlo dropout, variational inference, and conformal prediction—to recover uncertainty at practical cost. Crucially, uncertainty divides into two distinct sources: **epistemic uncertainty** reflects limited training data or model disagreement and shrinks as new measurements arrive, whereas **aleatoric uncertainty** reflects irreducible biological stochasticity or assay replicate noise that persists even with infinite data (**Figures 2-12a and 2-12b**). In regulatory genomics, DEGU distills an ensemble's mean and spread into a single student model with separate epistemic and aleatoric heads; distilling DeepSTARR on just 25% of STARR-seq training sequences matches standard full-data training accuracy while preserving calibrated uncertainty ([Zhou et al. 2026a](https://doi.org/10.1038/s44387-025-00053-3)). For single-cell spatial transcriptomics, TISSUE provides model-agnostic conformal prediction intervals whose 67% interval widths correlate with actual absolute prediction error at Spearman `0.67` across datasets, flagging uncertain spatial imputations before downstream statistical testing ([Sun et al. 2024](https://doi.org/10.1038/s41592-024-02184-y)).

![Five models trained on few and on many examples, and expression in cells of one donor and of ten donors](../assets/figures/ch02_fig12_two_uncertainties.png)

**Figure 2-12. What more data can and cannot reduce.** All data are simulated. (a, b) Predictions of five models (lines) trained on 7 or 90 examples (gray circles). The shaded area is the range of the training inputs. With more examples the models agree inside this range, but the scatter of the examples remains, and outside the range the models still differ. (c) Expression of one gene in 200 cells of one donor and in 200 cells of ten donors. Only the ten donors show how much people differ.

---

## Practical Implications for Genomic AI

### Confidence Calibration and Clinical Likelihood Ratios

A model can assign a variant a score of 0.94. A calibrated probability requires observing how often similar variants with that score are pathogenic in the population of interest. A model such as DeepVariant predicts genotypes from reads ([Poplin et al. 2018](https://doi.org/10.1038/nbt.4235)). Calling a genotype and judging whether it explains a disease are two different questions. For missense variants the ClinGen framework estimates how strongly particular score ranges favor pathogenic or benign variants ([Pejaver et al. 2022](https://doi.org/10.1016/j.ajhg.2022.10.013)). A likelihood ratio multiplies prior odds. It should only be combined with other evidence after checking independence.

### Data Scaling and Posterior Uncertainty

As independent tosses accumulate, the interval for the unknown water fraction narrows (**Figure 2-8**). A larger single-cell data set may add thousands of cells from the same donor. Such cells can clarify that donor's cell-state distribution while leaving variation between donors poorly estimated (**Figure 2-12c**). Include new donors to evaluate predictions for new people.

### Out-of-Distribution Failure Modes

Standard neural networks are notoriously overconfident under **out-of-distribution (OOD) shift**—mismatch between training data and new test populations, tissues, or experimental conditions. Benchmark evaluations under dataset shift—including genomic out-of-distribution tests—show that vanilla neural networks and post-hoc temperature scaling become confidently wrong as shift grows, whereas deep ensembles remain substantially better calibrated ([Ovadia et al. 2019](https://doi.org/10.48550/arxiv.1906.02530)). Recent evaluation of genomic language models confirms the same pattern: in-distribution calibration is strong (<8% expected calibration error, ECE), yet calibration degrades sharply under regulatory shift from promoters to enhancers; adding a lightweight epistemic network (epinet) halves HyenaDNA's promoter-to-enhancer ECE from 16.3% to 8.1% ([Hearne et al. 2026](https://doi.org/10.64898/2026.03.19.712858)). Whenever a model trained predominantly on European cohorts or reference cell lines is applied to an underrepresented ancestry or novel tissue, true uncertainty rises even if the reported point score stays high.

### Bayesian Experimental Design

Bayesian updating also structures multi-step experimental search. Diagnostic pipelines begin where prior probability is highest (coding exons in known disease genes), update downward when exome sequencing returns negative, and expand to whole-genome regulatory, structural, and epigenetic hypotheses. When laboratory capacity permits testing only 10 of 100 candidate variants, ranking candidates by combining computational evidence, biological prior plausibility, and expected value of information—as in active-learning loops from Chapter 1—extracts far more insight per experiment than testing raw top-score predictions blindly.

When we ask how much the expression of a gene varies from cell to cell, we study the distribution of the measured values themselves (**Figures 2-2–2-5**, **Table 2-2**). In the globe example, the fraction of the surface covered by water stays fixed, but each observation updates the distribution that describes our uncertainty about that fraction (**Figures 2-6–2-8**). The point of highest posterior density alone tells us nothing about the width of the posterior distribution (**Figures 2-8 and 2-10**, **Table 2-3**). In a population absent from the training data, we must check calibration again by comparing predicted probabilities with observed frequencies.

---

## Math Box: Bayes' Theorem and Components

The formal equations below summarize the discrete and continuous Bayesian updates introduced in the globe-tossing examples.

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
