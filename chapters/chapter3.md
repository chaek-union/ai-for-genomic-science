# Chapter 3: Neural Networks — How Machines Learn Patterns

Imagine a second-year biology student inspecting 200 DNA sequences, each 20 nucleotides long, centered on an exon-intron boundary (exon at positions 1–10, intron at positions 11–20). Half are functional human 5′ splice donor sites where pre-mRNA cleavage occurs, and half are decoy sequences that share superficial similarities without driving splicing. Nearly every real donor contains the canonical `GT` dinucleotide at intron positions +1 and +2 (positions 11–12 of the 20-nucleotide window), yet most decoys carry `GT` there too. Closer inspection reveals the canonical human 9-mer donor consensus `MAG|GTRAGT` spanning positions −3 to +6 across the exon-intron junction: a strong `G` preference at position −1 (position 10, present in roughly 80% of human donors), `A` at −2 and `C` or `A` at −3, `A` or `G` at +3 (position 13), `A` at +4 (position 14), `G` at +5 (position 15, also near 80%), and `T` at +6 (position 16), accompanied by flanking exonic splicing enhancers—distinct from the polypyrimidine tract located upstream of the 3′ splice acceptor `AG`. Combining those nucleotide preferences into a hand-crafted 12-rule decision tree after an hour of work yields roughly 75% accuracy, whereas a compact neural network reaches roughly 95% accuracy within seconds by learning subtle multi-position dependencies directly from data. Chapter 2 linked deep learning to maximum a posteriori (MAP) estimation via loss minimization; the mechanics behind that learning rest on artificial neurons, nonlinear activation functions, layered forward propagation, and backpropagation.

---

## Learning Objectives

By the end of this chapter, you will be able to:

- Describe how an artificial neuron computes a weighted sum, adds a bias, and applies an activation function.
- Explain why nonlinear activation functions (ReLU, sigmoid, tanh) are required to learn complex decision boundaries.
- Trace forward propagation and one-hot DNA encoding through a multi-layer network.
- Connect binary cross-entropy and modern genomic loss functions to backpropagation and gradient descent.
- Diagnose overfitting and vanishing gradients, and interpret learned sequence patterns using gradient attribution methods.

---

## Biological and Artificial Neurons

### Signal Integration in Biological Neurons

A biological neuron integrates incoming chemical signals across four core operations: dendrites receive inputs from thousands of presynaptic neurons, the cell body sums excitatory and inhibitory currents, the axon hillock triggers an action potential once net depolarization crosses a firing threshold, and the axon transmits that spike downstream (`Dendrites [inputs] → Cell body [integration + threshold] → Axon [output]`; Figure 3-1(a)). Synaptic connections carry distinct strengths that adapt with experience, strengthening through long-term potentiation and weakening through long-term depression, while the firing response itself is nonlinear.

### Mathematical Structure of an Artificial Neuron

An artificial neuron abstracts those four steps into a simple differentiable function (generalizing Rosenblatt's original step-function perceptron to smooth activations; Figure 3-1(b)):

```
Inputs:      x₁, x₂, x₃, ..., xₙ     (numerical features)
Weights:     w₁, w₂, w₃, ..., wₙ     (learned connection strengths)
Bias:        b                        (threshold offset)
Summation:   z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
Activation:  a = f(z)
Output:      a
```

Consider a single neuron evaluating whether a coding variant is pathogenic from three normalized features between 0 and 1: evolutionary conservation (`x₁`), population allele frequency (`x₂`), and predicted structural impact (`x₃`):

```
z = (0.8 × conservation) + (−0.6 × frequency) + (0.5 × structural_impact) + (−0.1)
```

Here `w₁ = 0.8` pushes strongly conserved variants toward pathogenicity, `w₂ = −0.6` pushes common population variants toward benign, `w₃ = 0.5` rewards predicted structural disruption, and `b = −0.1` sets a slight baseline preference toward benign. Together, the weights and bias store the relationship the neuron has learned between features and outcome.

| Biological neuron | Artificial neuron | Role |
|-------------------|-------------------|------|
| Dendrites | Inputs (`x₁, x₂, ...`) | Receive incoming values |
| Synaptic strength | Weights (`w₁, w₂, ...`) | Scale each input's influence |
| Resting threshold | Bias (`b`) | Shift activation threshold |
| Cell-body summation | `z = Σ wᵢxᵢ + b` | Combine weighted inputs |
| Firing threshold | Activation function `f(z)` | Apply nonlinear response |
| Axon spike | Output `a = f(z)` | Pass signal to the next layer |
| Long-term potentiation | Increasing weight magnitude | Reinforce predictive features |
| Long-term depression | Decreasing weight magnitude | Suppress uninformative features |

This parallel offers conceptual intuition without attempting a biophysical simulation; real cortical neurons compute through temporal spike codes, diverse neurotransmitters, and nonlinear dendritic branches far richer than a weighted sum.

---

## Activation Functions and Nonlinearity

### Limits of Linear Combinations

Without a nonlinear activation function, a neuron computes only `z = w₁x₁ + w₂x₂ + b`, and stacking arbitrarily many linear layers collapses mathematically into a single linear equation capable of drawing only straight lines or flat hyperplanes. Real biological classification boundaries rarely behave linearly. In variant interpretation, a substitution with moderate conservation and moderate structural change can be pathogenic, whereas high structural change in a poorly conserved variable loop or high conservation at a synonymous codon with zero structural impact can remain benign. Separating these combinations requires nonlinear activation functions.

### Sigmoid, Tanh, and ReLU Activations

The sigmoid function, `σ(z) = 1 / (1 + e⁻ᶻ)`, maps any real number smoothly into `(0, 1)`, mirroring a pharmacological dose-response curve that saturates at extreme doses. That bounded range makes sigmoid standard for binary classification output layers where predictions represent probabilities (for example, a 0.73 probability of pathogenicity). Its weakness appears inside deep hidden layers: when `|z|` grows large, the curve flattens and its slope approaches zero, stalling learning via vanishing gradients (Figure 3-2(a)).

The hyperbolic tangent, `tanh(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)`, maps inputs into `(−1, 1)` much like zero-centered gene expression log fold-changes, where positive values indicate upregulation and negative values indicate downregulation. Centering outputs near zero improves weight training compared with sigmoid, yet `tanh` still saturates and shrinks gradients at large positive or negative inputs.

The Rectified Linear Unit, `ReLU(z) = max(0, z)`, outputs zero for all negative inputs and passes positive inputs unchanged, resembling a gene that stays transcriptionally silent below an activation threshold and scales linearly once activated. Because its derivative equals 1 everywhere for `z > 0`, ReLU avoids saturation-induced vanishing gradients and produces sparse activations that compute rapidly. Its main failure mode occurs when a unit's weights push `z < 0` across every training example, yielding zero output and zero gradient permanently ("dead neurons"); variants such as Leaky ReLU assign a small positive slope (for example, `0.01`) to negative inputs so gradients can still recover.

| Activation | Output range | Primary use | Main limitation |
|------------|--------------|-------------|-----------------|
| Sigmoid | 0 to 1 | Binary classification output layer | Vanishing gradients in deep stacks |
| Tanh | −1 to 1 | Legacy hidden layers and recurrent gates | Vanishing gradients at extremes |
| ReLU | 0 to ∞ | Default hidden-layer activation | Dead neurons when `z < 0` persistently |

Standard modern networks place ReLU (or smooth variants such as GELU) in hidden layers, sigmoid on binary outputs, and softmax (the multi-class generalization of sigmoid) on mutually exclusive multi-class outputs. Move the input probe `z` in the interactive lab below to compare function outputs, analytical slopes `f′(z)`, and five-layer backpropagated gradients side by side.

<iframe src="../assets/interactive/ch03-activation-explorer.html" title="Interactive activation function, derivative, and five-layer gradient explorer" loading="lazy" style="display:block;width:100%;height:584px;margin:1.5em 0 1em;border:0">

![Interactive comparison of Sigmoid, Tanh, ReLU, and Leaky ReLU outputs and five-layer gradient magnitudes](../assets/interactive/ch03-activation-explorer.png)

</iframe>

Sliding `z` to negative values exposes ReLU's inactive zero-gradient regime alongside Leaky ReLU's `0.01` slope, while leaving `z = 0` shows why five stacked sigmoid layers shrink even the peak slope `σ′(0) = 0.25` down to `0.25⁵ = 0.00098`.

---

## Single-Neuron Classification and Nonlinear Boundaries

### Linear Decision Boundary in Variant Space

A single neuron taking evolutionary conservation and structural impact computes `z = w₁ × conservation + w₂ × structural_impact + b` followed by `output = σ(z)`. Predicting pathogenic whenever `output > 0.5` places the decision boundary at `z = 0`, which defines a straight line in two dimensions (or a flat hyperplane in higher dimensions) dividing feature space into two half-spaces.

### Nonlinear Decision Boundaries

When pathogenic variants occupy an interior diagonal band flanked by benign variants on both sides, no single straight line can separate them cleanly. Test this geometric limitation directly in the interactive single-neuron boundary playground below by adjusting `w₁`, `w₂`, and `b` across both linearly separable and diagonal-band variant datasets.

<iframe src="../assets/interactive/ch03-neuron-boundary.html" title="Interactive single-neuron linear decision boundary playground" loading="lazy" style="display:block;width:100%;height:699px;margin:1.5em 0 1em;border:0">

![Interactive 2D variant scatter plot showing single-neuron linear boundary struggling on a nonlinear diagonal band](../assets/interactive/ch03-neuron-boundary.png)

</iframe>

In the linearly separable tab, tuning `w₁`, `w₂`, and `b` aligns a single straight boundary with high accuracy. Switching to the diagonal-band tab demonstrates why a single linear hyperplane leaves dozens of variants misclassified no matter how its slope or intercept shifts—motivating multi-layer networks.

---

## Layered Network Architecture

### Composition of Multiple Linear Boundaries

When a first hidden layer places three neurons along distinct linear boundaries—testing conservation, structural impact, and their joint sum—a downstream output neuron can combine their ReLU activations to enclose a polygonal or curved decision region.

<iframe src="../assets/animations/bending-boundary.html" title="A single line fails to separate the pathogenic variants; three hidden neurons bend the boundary around them" loading="lazy" style="display:block;width:100%;height:518px;margin:1.5em 0 1em;border:0">

![A single line fails to separate the pathogenic variants; three hidden neurons bend the boundary around them](../assets/animations/bending-boundary.png)

</iframe>

The animation uses the diagonal band of pathogenic variants from the previous section. The best straight line still puts 15 of 60 simulated variants on the wrong side. A small network with three hidden ReLU neurons, trained on the same variants, separates all of them. Each hidden neuron outputs 0 on one side of its line and a growing value on the other. The output neuron weights these values and adds them up, so the boundary bends where it crosses a hidden neuron's line.

### Layer Structure and Parameter Counts

In a 3-3-1 feedforward network mapping three variant features (`x₁` conservation, `x₂` population allele frequency, `x₃` structural impact) through three ReLU hidden neurons (`h₁, h₂, h₃`) to a single sigmoid pathogenicity output, every connection carries an adjustable weight and every hidden or output neuron carries a bias. The input-to-hidden connections contribute `3 × 3 = 9` weights plus 3 biases (12 parameters), and the hidden-to-output connections contribute `3 × 1 = 3` weights plus 1 bias (4 parameters), totaling 16 learnable parameters. Adjust the three input features in the interactive 3-3-1 network below to watch hidden ReLU activations—including inactive units clipped to zero—combine into the output probability.

<iframe src="../assets/interactive/ch03-mlp-forward.html" title="Interactive 3-3-1 neural network forward propagation explorer" loading="lazy" style="display:block;width:100%;height:654px;margin:1.5em 0 1em;border:0">

![Interactive 3-3-1 feedforward network tracing variant features through three ReLU hidden units to sigmoid output](../assets/interactive/ch03-mlp-forward.png)

</iframe>

Try switching between a rare conserved variant and a common benign polymorphism, or sliding allele frequency upward to watch hidden unit `h₂` switch on while pathogenic-feature units clip to zero. Production genomic models such as DeepVariant ([Poplin et al. 2018, Nature Biotechnology](https://doi.org/10.1038/nbt.4235)) and AlphaFold scale this exact mechanism to millions of parameters across dozens of layers.

### Hierarchical Representations in Deep Networks

Stacking multiple hidden layers enables progressive abstraction across biological scales. On regulatory DNA, the earliest layer captures short base-level motifs such as TATA boxes or GC-rich stretches; the second layer pairs motifs into core promoter or CpG-island modules; the third layer captures spacing and repressor-activator logic across hundreds of base pairs; and the final layer outputs cell-type-specific enhancer or promoter activity. Because intermediate features emerge directly from training data, multi-layer networks uncover subtle *cis*-regulatory patterns that manual motif searches miss.

---

## Forward Propagation

### Layer-by-Layer Prediction on Splice Sequences

Forward propagation passes an input vector sequentially from the input layer through each hidden layer to the final prediction. Suppose a network classifies 20-nucleotide candidate splice donor windows represented by 80 binary inputs (`20 positions × 4 nucleotides`):

```
Hidden layer 1 (10 ReLU units):
  For j = 1..10:  zⱼ = Σᵢ₌₁..₈₀ wᵢⱼ xᵢ + bⱼ,   hⱼ = ReLU(zⱼ)

Hidden layer 2 (5 ReLU units):
  For k = 1..5:   zₖ = Σⱼ₌₁..₁₀ wⱼₖ hⱼ + bₖ,   hₖ = ReLU(zₖ)

Output layer (1 sigmoid unit):
  z_out = Σₖ₌₁..₅ wₖ hₖ + b_out,   ŷ = σ(z_out)
```

If `ŷ = 0.87`, the model assigns an 87% probability that the sequence is a functional splice donor. Every forward pass reduces to repeated matrix-vector multiplications followed by element-wise nonlinear activations.

### One-Hot Encoding of DNA Sequences

Because neural networks operate on numerical arrays, categorical nucleotides (`A`, `C`, `G`, `T`) are converted into four-element binary vectors via one-hot encoding, as illustrated below for the 5-base prefix `ATGCA`:

| Channel | Pos 1 (`A`) | Pos 2 (`T`) | Pos 3 (`G`) | Pos 4 (`C`) | Pos 5 (`A`) |
|---------|-------------|-------------|-------------|-------------|-------------|
| A | 1 | 0 | 0 | 0 | 1 |
| C | 0 | 0 | 0 | 1 | 0 |
| G | 0 | 0 | 1 | 0 | 0 |
| T | 0 | 1 | 0 | 0 | 0 |

Encoding bases as `A = 1, C = 2, G = 3, T = 4` would impose false numerical ordering (implying `T > G` or `C` lies halfway between `A` and `G`). One-hot encoding treats all four nucleotides symmetrically as orthogonal categories, transforming a 20-nucleotide splice donor window into an unambiguous `4 × 20` matrix flattened into 80 numerical inputs (Figure 3-1(c)).

![Biological neuron, artificial perceptron, and 4 by 20 DNA one-hot encoding](../assets/figures/chapter3_figure1_neuron_onehot.png)

**Figure 3-1. From biological signal integration to genomic feedforward inputs.** (a) Multipolar biological neuron showing dendrites (inputs), soma (summation), soma–axon junction, myelinated axon, and axon terminals. (b) Artificial perceptron computing weighted linear combination `z = w·x + b`, nonlinear activation `f(z)`, and scalar output `y`. (c) Exact `4 × 20` binary one-hot encoding of a 20-nt canonical 5′ splice-donor window (`CTTCGTTCAG|GTAAGTCTGA`; consensus `CAG|GTAAGT`) flattened into an 80-feature input vector feeding an `80 → 10 → 5 → 1` splice-donor classifier.

---

## Loss Functions

### Binary Cross-Entropy

As established in Chapter 2, minimizing a negative log-likelihood loss corresponds to maximizing how well model parameters explain observed labels. For binary classification with true label `y ∈ {0, 1}` and predicted probability `ŷ ∈ (0, 1)`, binary cross-entropy uses the natural logarithm (`ln`):

```
Loss = −[y · ln(ŷ) + (1 − y) · ln(1 − ŷ)]
```

Evaluating three predictions illustrates how the natural logarithm penalizes confident mistakes far more heavily than minor uncertainty:

- Accurate prediction (`y = 1`, `ŷ = 0.92`): `Loss = −ln(0.92) = 0.083`.
- Poor prediction (`y = 1`, `ŷ = 0.15`): `Loss = −ln(0.15) = 1.897`.
- Confidently wrong prediction (`y = 0`, `ŷ = 0.98`): `Loss = −ln(1 − 0.98) = −ln(0.02) = 3.912`.

### Dataset-Level Loss and Modern Genomic Loss Functions

Across a training dataset of `N` examples, total loss is the mean per-example loss `(1 / N) Σ Lossᵢ`, and training seeks parameter values minimizing that average error. While binary cross-entropy handles peak-versus-background classification, quantitative functional genomics assays demand loss functions tailored to continuous and count-based measurements.

| Loss function | Target data type | Genomic models and purpose |
|---------------|------------------|----------------------------|
| Binary cross-entropy (`ln`) | Binary labels (0/1) | Variant pathogenicity, splice-site or ChIP-seq peak classification (DeepSEA) |
| Mean squared error (MSE) | Continuous real values | Massively parallel reporter assay (MPRA) activity regression |
| Poisson negative log-likelihood | Binned sequencing read counts | Quantitative chromatin and expression track prediction (Basenji, Enformer, Borzoi) |
| Multinomial profile + log-count MSE | Base-resolution strand read profiles and total counts | Decoupling base-pair binding shape from overall occupancy magnitude in BPNet ([Avsec et al. 2021, Nature Genetics](https://doi.org/10.1038/s41588-021-00782-6)) and enzyme-bias-factorized ChromBPNet ([Pampari et al. 2024, bioRxiv](https://doi.org/10.1101/2024.12.25.630221)) |

Separating profile shape (multinomial negative log-likelihood) from total signal magnitude (MSE on log read counts) allows base-resolution regulatory models like BPNet to learn nucleotide-level transcription factor binding syntax without being overwhelmed by sequencing depth variation.

---

## Backpropagation and Gradient Computation

### Credit Assignment Across Layers

Once a forward pass produces a prediction and a loss value, training must determine how much each weight across every layer contributed to the error. Backpropagation solves this credit-assignment problem by tracing sensitivity backward from the output loss to the earliest layer, much like tracing a manufacturing defect backward from final inspection through upstream assembly stations to measure each station's exact contribution.

### Chain Rule for Weight Gradients

Backpropagation applies the chain rule of calculus repeatedly from output to input. If a quantity `y` depends on `u`, and `u` depends on `x`, then `dy/dx = (dy/du) × (du/dx)`. For an early weight `w₁` inside a multi-layer network, the partial derivative of the loss with respect to `w₁` factors into local derivatives at each layer:

```
∂Loss / ∂w₁ = (∂Loss / ∂Output) × (∂Output / ∂Hidden) × (∂Hidden / ∂w₁)
```

Each local factor is cheap to compute from values cached during the forward pass, and multiplying them backward through the network yields exact gradients for every weight in a single backward sweep.

### Iterative Training Loop

Training repeats four operations over mini-batches of examples across many passes (epochs) through the dataset:

```
For each epoch and mini-batch:
  Forward pass:    Compute predictions layer by layer from inputs
  Loss evaluation: Measure prediction error against true labels
  Backward pass:   Propagate gradients ∂Loss/∂w backward via the chain rule
  Weight update:   w_new = w_old − learning_rate × (∂Loss / ∂w)
```

<iframe src="../assets/animations/forward-backward.html" title="A variant passes forward through a 3-3-1 network, and the error passes backward to its weights" loading="lazy" style="display:block;width:100%;height:550px;margin:1.5em 0 1em;border:0">

![A variant passes forward through a 3-3-1 network, and the error passes backward to its weights](../assets/animations/forward-backward.png)

</iframe>

The animation runs this loop on the network with 16 parameters described earlier. One pathogenic variant goes forward, and the network predicts 0.29 instead of 1. The error then travels backward, and each weight receives its share, which is its gradient. The share depends on the input that the weight received, so the weights on population frequency (0.1) barely change. The middle hidden neuron outputs 0 for this variant. Its ReLU passes no gradient back, and its weights do not change at all. After nine rounds of the loop, the prediction is 0.96.

The learning rate governs step size during gradient descent: overly large rates overshoot minima and cause loss oscillation or divergence, whereas overly small rates crawl slowly or stall on shallow plateaus. In the probabilistic view of Chapter 2, backpropagation computes the exact direction down the negative log-posterior surface so gradient descent converges toward a MAP parameter solution.

---

## Worked Genomics Example: Pathogenic Variant Classification

Consider training a compact multi-layer perceptron on 10,000 ClinVar coding variants labeled pathogenic (`1`) or benign (`0`), each described by five features: evolutionary conservation, population allele frequency, predicted structural impact, distance to the protein active site, and gene constraint (pLI score). Wiring those inputs through two ReLU hidden layers of 16 and 8 neurons into a single sigmoid output (`5 → 16 → 8 → 1`) gives `(5 × 16 + 16) + (16 × 8 + 8) + (8 × 1 + 1) = 96 + 136 + 9 = 241` total learnable parameters. At Epoch 1 with random weights, average binary cross-entropy sits near `0.693 = ln(2)`, matching an uninformed 50/50 guess. By Epoch 10 (loss ~0.42), first-order gradients separate highly conserved sites from unconstrained residues. By Epoch 50 (loss ~0.18), hidden units combine rarity, conservation, and structural disruption. By Epoch 100 (loss ~0.12), the network captures nonlinear interactions—flagging rare conserved variants near active sites as pathogenic while overriding high conservation when a variant is common in healthy populations—discovered purely by adjusting 241 parameters to minimize loss.

---

## Model Attribution and Sequence Interpretability

Computing gradients backward does more than update weights during training: differentiating a trained model's output with respect to its one-hot DNA input matrix reveals which specific nucleotides drove a prediction. Raw input gradients on one-hot DNA suffer from off-simplex noise because arbitrary perturbations move outside the four-nucleotide simplex (in synthetic CNN benchmarks, 20% to 40% of sequence positions exhibit gradient angles exceeding 30° off the simplex); subtracting the position-wise mean gradient across the four bases projects attributions back onto the simplex and sharply clarifies motif maps ([Majdandzic, Rajesh & Koo 2023, Genome Biology](https://doi.org/10.1186/s13059-023-02956-3)). To move from single-locus saliency tracks to global regulatory syntax, BPNet combines base-resolution DeepLIFT contribution scores with TF-MoDISco ([Shrikumar et al. 2018, arXiv](https://doi.org/10.48550/arxiv.1811.00416)), clustering recurring high-importance sequence windows ("seqlets") using actual and hypothetical importance scores into consolidated Contribution Weight Matrices (CWMs; [Avsec et al. 2021, Nature Genetics](https://doi.org/10.1038/s41588-021-00782-6)).

Interpretability also uncovers hidden experimental shortcuts and nonlinear *cis*-regulatory grammar. In ATAC-seq profile models trained without bias control, the top sequence motifs learned by the network often reflect Tn5 transposase insertion preferences (accounting for 38%, 10%, and 8% of top discovered profile motifs) rather than transcription factor binding; ChromBPNet eliminates this artifact by training a dedicated bias model and factoring enzyme sequence preferences out of the biological chromatin-accessibility head ([Pampari et al. 2024, bioRxiv](https://doi.org/10.1101/2024.12.25.630221)). Where raw gradient attributions fluctuate under noisy or mildly overfitted weights, local domain-specific surrogate models combining global epistasis with MAVE-NN (SQUID) reduce motif attribution variance relative to *in silico* mutagenesis, Saliency, DeepLIFT, and DeepSHAP ([Seitz, McCandlish, Kinney & Koo 2024, Nature Machine Intelligence](https://doi.org/10.1038/s42256-024-00851-5)). At larger genomic scales, systematic *in silico* perturbation frameworks such as CREME probe necessity, sufficiency, and context swaps directly in regulatory networks, showing for instance that swapping active enhancer contexts reduces predicted transcription start site activity by roughly 50% on average in Enformer ([Toneyan & Koo 2024, Nature Genetics](https://doi.org/10.1038/s41588-024-01923-3)).

---

## Training Pitfalls and Regularization

### Overfitting

A network with excessive capacity relative to training sample size can memorize individual training variants and label noise while failing on unseen data, yielding near-perfect training accuracy (for example, 99.5%) alongside weak held-out test accuracy (62.3%). An overfitted model memorizes specific locus quirks while missing generalizable biological criteria such as rarity and evolutionary constraint.

<iframe src="../assets/animations/overfitting-boundary.html" title="The boundary memorizes the training variants while the loss on new variants rises" loading="lazy" style="display:block;width:100%;height:567px;margin:1.5em 0 1em;border:0">

![The boundary memorizes the training variants while the loss on new variants rises](../assets/animations/overfitting-boundary.png)

</iframe>

The animation shows memorization as it happens. A network with 337 parameters trains on 40 simulated variants, a few of which do not follow the general rule. On the left are the training variants, and on the right the same boundary is drawn over 40 new variants. Early in training the boundary is smooth and works for both sets. Later it wraps around the exceptions one by one. The training loss falls to almost zero, while the loss on the new variants rises. Early stopping keeps the network from the moment when the loss on unseen variants was lowest.

Explore how hidden-layer width shifts a network from underfitting (2–4 neurons) through optimal generalization (8–16 neurons) into overfitting (32–64 neurons), and test how L2 weight decay plus dropout stabilizes high-capacity models in the interactive loss-curve lab below.

<iframe src="../assets/interactive/ch03-bias-variance.html" title="Interactive model capacity, overfitting, and regularization loss curve explorer" loading="lazy" style="display:block;width:100%;height:607px;margin:1.5em 0 1em;border:0">

![Interactive training versus validation loss curves illustrating underfitting, early stopping, and regularization across hidden layer widths](../assets/interactive/ch03-bias-variance.png)

</iframe>

Watch the dashed early-stopping marker shift left as neuron count rises to 64, then toggle `L2 + Dropout` on to see the validation-loss rebound flatten.

| Regularization strategy | Mechanism | Practical effect |
|-------------------------|-----------|------------------|
| Additional training data | Expands sample diversity relative to parameter count | Prevents memorization of rare quirks |
| Dropout | Randomly zeroes a fraction of hidden units during each training step | Forces redundant, generalizable feature combinations |
| Weight regularization (L1/L2) | Adds a complexity penalty (Laplace or Gaussian prior from Chapter 2) to the loss | Keeps weights compact and decision boundaries smooth |
| Early stopping | Halts training once held-out validation loss stops improving | Preserves parameters before memorization begins |
| Reverse-complement augmentation | Trains on both DNA strands for strand-symmetric tasks | Doubles effective sequence data and enforces double-strand symmetry |

### Vanishing Gradients

In deep networks built with sigmoid activations, the sigmoid derivative reaches its maximum value of `σ′(0) = 0.25` at `z = 0` and falls sharply toward zero elsewhere (Figure 3-2(a)). Multiplying derivatives across five consecutive sigmoid layers shrinks an error signal by at least `0.25⁵ = 0.00098` before it reaches Layer 1 (Figure 3-2(b)):

```
Layer 5 gradient: 0.25
Layer 4 gradient: 0.25² = 0.0625
Layer 3 gradient: 0.25³ = 0.0156
Layer 2 gradient: 0.25⁴ = 0.0039
Layer 1 gradient: 0.25⁵ = 0.00098
```

Three architectural innovations mitigate vanishing gradients in deep genomic models: ReLU-family activations (whose slope equals 1 for positive inputs), residual skip connections that route gradients directly across blocks (as in ResNet, SpliceAI, and Transformers), and normalization layers (such as batch normalization or layer normalization) that keep intermediate activations well scaled.

![Activation functions, analytical derivatives, and multi-layer vanishing-gradient decay](../assets/figures/chapter3_figure2_activations_gradient.png)

**Figure 3-2. Activation functions, derivative saturation regimes, and multi-layer gradient attenuation.** (a) Sigmoid, tanh, and ReLU functions (top) alongside their exact analytical derivatives (bottom); shaded zones mark saturation regions where sigmoid and tanh derivatives collapse toward zero and where standard ReLU enters the inactive `z < 0` regime (dashed amber reference shows a small leaky slope). (b) Maximum backpropagated gradient magnitude across five network layers: repeated sigmoid multiplication decays exponentially as `0.25ᵏ` (falling from `0.25` at Layer 5 to `0.00098` at Layer 1), whereas active ReLU units (`z > 0`) preserve unit slope.

### Hyperparameter Selection

Unlike weights and biases learned via gradient descent, hyperparameters are chosen by the practitioner before training begins.

| Hyperparameter | Typical starting range | Practical heuristic |
|----------------|------------------------|---------------------|
| Learning rate | `0.001`, `0.01`, `0.1` | Start near `0.001` with the Adam optimizer |
| Network depth | 1–5 layers for tabular tasks | Begin compact and add depth only if underfitting |
| Layer width | 16, 32, 64, 128 units | Scale width with dataset size and input dimensionality |
| Batch size | 32, 64, 128 | Start at 32 and scale up with GPU memory |
| Epochs | 10–1,000 | Monitor held-out validation loss with early stopping |

Starting with a compact baseline architecture before increasing capacity guards against silent overfitting on small biological datasets.

---

## Math Box: Forward and Backward Pass

*This section contains optional matrix calculus; the conceptual material above stands on its own.*

### Forward Pass in Matrix Form

For a two-layer network with hidden activation `f` (such as ReLU) and binary sigmoid output `σ`:

```
Hidden layer:
  z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾
  h    = f(z⁽¹⁾)

Output layer:
  z⁽²⁾ = W⁽²⁾h + b⁽²⁾
  ŷ    = σ(z⁽²⁾)
```

Here `W⁽¹⁾` maps inputs to hidden units and `W⁽²⁾` maps hidden units to the scalar output logit `z⁽²⁾`.

### Backward Pass and Partial Derivatives

Starting from binary cross-entropy loss `L = −[y ln(ŷ) + (1 − y) ln(1 − ŷ)]`, differentiating backward with respect to logits and weights yields:

```
Output logit gradient:
  ∂L / ∂z⁽²⁾ = ŷ − y

Output weight and bias gradients:
  ∂L / ∂W⁽²⁾ = (ŷ − y) hᵀ
  ∂L / ∂b⁽²⁾ = ŷ − y

Hidden activation gradient:
  ∂L / ∂h    = W⁽²⁾ᵀ (ŷ − y)

Hidden pre-activation gradient (⊙ = element-wise product):
  ∂L / ∂z⁽¹⁾ = (∂L / ∂h) ⊙ f′(z⁽¹⁾)
  where ReLU′(z) = 1 if z > 0, else 0

Hidden weight and bias gradients:
  ∂L / ∂W⁽¹⁾ = (∂L / ∂z⁽¹⁾) xᵀ
  ∂L / ∂b⁽¹⁾ = ∂L / ∂z⁽¹⁾
```

### Gradient Descent Parameter Updates

With learning rate `α`, each parameter tensor updates opposite its gradient:

```
W⁽¹⁾ ← W⁽¹⁾ − α (∂L / ∂W⁽¹⁾)
b⁽¹⁾ ← b⁽¹⁾ − α (∂L / ∂b⁽¹⁾)
W⁽²⁾ ← W⁽²⁾ − α (∂L / ∂W⁽²⁾)
b⁽²⁾ ← b⁽²⁾ − α (∂L / ∂b⁽²⁾)
```

Because every intermediate term reuses matrices already computed in the adjacent layer, backpropagation evaluates gradients for millions of parameters in one backward pass whose runtime stays proportional to a single forward pass.

---

## Key Takeaways

- Artificial neurons compute weighted sums shifted by a bias and passed through nonlinear activation functions (ReLU, sigmoid, tanh), enabling multi-layer networks to bend decision boundaries and learn hierarchical features from one-hot DNA sequences or tabular variant annotations (Figure 3-1).
- Minimizing task-matched negative log-likelihood objectives—binary cross-entropy (`ln`) for classification, MSE for MPRA regression, Poisson loss for binned tracks, and multinomial profile plus log-count loss for BPNet and ChromBPNet—links backpropagation directly to Bayesian MAP optimization.
- Preventing memorization and gradient collapse requires tracking held-out validation loss with early stopping, dropout, L1/L2 regularization, reverse-complement augmentation, and ReLU or residual connections that overcome sigmoid's `0.25ᵏ` gradient decay (Figure 3-2).
- Simplex-corrected input gradients, motif clustering (TF-MoDISco), enzyme-bias factorization (ChromBPNet), surrogate modeling (SQUID), and *in silico* perturbation assays (CREME) turn trained sequence networks into interpretable biological hypotheses.

---

## Key Terms

| Term | Definition |
|------|------------|
| Artificial Neuron | Computational unit computing a weighted sum plus bias followed by a nonlinear activation (generalizing the step-function perceptron) |
| Weight | Learned parameter controlling the strength and sign of an input connection |
| Bias | Learned scalar offset shifting a neuron's activation threshold |
| Activation Function | Nonlinear map applied to a neuron's weighted sum (ReLU, sigmoid, tanh) |
| ReLU (Rectified Linear Unit) | `max(0, z)`, the standard hidden-layer activation in modern networks |
| Hidden Layer | Intermediate layer of neurons between inputs and outputs that learns feature representations |
| Deep Neural Network | Neural network composed of multiple sequential hidden layers |
| Forward Propagation | Layer-by-layer computation transforming inputs into output predictions |
| One-Hot Encoding | Representation of categorical nucleotides (`A`, `C`, `G`, `T`) as orthogonal binary vectors |
| Loss Function | Objective quantifying prediction error relative to observed targets |
| Binary Cross-Entropy | Natural-log negative log-likelihood loss for binary classification |
| Backpropagation | Chain-rule algorithm computing exact loss gradients for all network weights in one backward sweep |
| Gradient | Vector of partial derivatives pointing in the direction of steepest loss increase |
| Learning Rate | Hyperparameter controlling parameter step size during gradient descent |
| Epoch | One full pass over the training dataset |
| Overfitting | Memorizing training-set idiosyncrasies while degrading held-out generalization |
| Dropout | Stochastic regularization randomly zeroing hidden activations during training |
| Vanishing Gradient | Exponential decay of backpropagated gradients through saturating activations across deep layers |
| Gradient Attribution | Differentiating predictions with respect to inputs (such as one-hot DNA) to score nucleotide importance |
| Hyperparameter | Architectural or training configuration selected before weight fitting |

---

## Discussion Questions

1. Why does a single artificial neuron fail on XOR patterns, and how does this connect to biological epistasis?

**Answer**: The exclusive-OR (XOR) function outputs 1 when exactly one of two binary inputs is active and 0 when both are inactive or both are active:

| Input A | Input B | Output |
|---------|---------|--------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Because a single neuron draws only one straight line in 2D input space, it cannot place `(0, 1)` and `(1, 0)` on one side while placing `(0, 0)` and `(1, 1)` on the opposite side. Biological systems exhibit analogous nonlinear epistasis: a mutation in Gene A alone or Gene B alone can disrupt a protein complex, while carrying both mutations together restores binding through compensatory interaction; likewise, activating either Pathway X or Pathway Y alone can elicit a therapeutic response, while simultaneous activation triggers toxicity. Capturing such interactions requires at least one nonlinear hidden layer between inputs and outputs.

2. A variant-pathogenicity neural network trained on European cohorts achieves 94% test accuracy in European-ancestry genomes but 71% in African-ancestry genomes. What caused this gap, and how should it be addressed?

**Answer**: Achieving 94% test accuracy on European-ancestry variants alongside 71% accuracy on African-ancestry variants reflects distribution-shift overfitting and population ascertainment bias. During training, the network fitted its weights to European allele-frequency distributions and ClinVar-studied genes. Because human genomes of African ancestry carry greater genetic diversity—at the upper end of the 4.1 to 5.0 million variant sites per genome documented by the 1000 Genomes Project ([1000 Genomes Project Consortium 2015, Nature](https://doi.org/10.1038/nature15393))—many benign variants common in African populations appear rare or absent in European reference cohorts and are misclassified as pathogenic ([Pathak et al. 2026, Nature Genetics](https://doi.org/10.1038/s41588-026-02873-8)). Addressing this bias requires multi-ancestry training corpora, ancestry-stratified validation benchmarks, population-matched allele-frequency annotations, and population-free sequence or structural predictors.

3. A regulatory enhancer network reaches a training loss of 0.08 alongside a validation loss of 0.95. What does this gap diagnose, and which interventions fix it?

**Answer**: A training loss of 0.08 paired with a validation loss of 0.95 (a gap of 0.87) diagnoses severe overfitting: the network memorized training enhancers without generalizing to unseen regulatory sequences. Effective interventions include expanding training dataset size, applying L2 weight decay (for example, `λ = 0.01`) and dropout (`p = 0.3–0.5`), reducing network depth and width to match sample size, stopping training at the validation-loss minimum (early stopping), and adding reverse-complement DNA sequence augmentation for strand-symmetric *cis*-regulatory tasks. In the Bayesian terms of Chapter 2, sparse training data yields a wide posterior distribution, so regularization imposes an informative prior constraining parameters away from fragile training-set peaks.

---

## Further Reading

- Avsec et al. (2021). Base-resolution models of transcription-factor binding reveal soft motif syntax. *Nature Genetics* 53, 354–366. [DOI: 10.1038/s41588-021-00782-6](https://doi.org/10.1038/s41588-021-00782-6)
- Majdandzic, A., Rajesh, C. & Koo, P. K. (2023). Correcting gradient-based interpretations of deep neural networks for genomics. *Genome Biology* 24, 109. [DOI: 10.1186/s13059-023-02956-3](https://doi.org/10.1186/s13059-023-02956-3)
- Pampari et al. (2024). ChromBPNet: bias factorized, base-resolution deep learning models of chromatin accessibility reveal cis-regulatory sequence syntax, transcription factor footprints and regulatory variants. *bioRxiv* (preprint). [DOI: 10.1101/2024.12.25.630221](https://doi.org/10.1101/2024.12.25.630221)
- Poplin et al. (2018). A universal SNP and small-indel variant caller using deep neural networks. *Nature Biotechnology* 36, 983–987. [DOI: 10.1038/nbt.4235](https://doi.org/10.1038/nbt.4235)
- Seitz, E. E., McCandlish, D. M., Kinney, J. B. & Koo, P. K. (2024). Interpreting cis-regulatory mechanisms from genomic deep neural networks using surrogate models. *Nature Machine Intelligence* 6, 701–713. [DOI: 10.1038/s42256-024-00851-5](https://doi.org/10.1038/s42256-024-00851-5)
- Shrikumar et al. (2018). Technical note on transcription factor motif discovery from importance scores (TF-MoDISco). *arXiv* (preprint). [DOI: 10.48550/arxiv.1811.00416](https://doi.org/10.48550/arxiv.1811.00416)
- Toneyan, S. & Koo, P. K. (2024). Interpreting cis-regulatory interactions from large-scale deep neural networks. *Nature Genetics* 56, 2517–2527. [DOI: 10.1038/s41588-024-01923-3](https://doi.org/10.1038/s41588-024-01923-3)
