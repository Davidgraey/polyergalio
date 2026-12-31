# PolyerGalio

![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![NumPy](https://img.shields.io/badge/numpy-%3E%3D1.20-blue)
![SciPy](https://img.shields.io/badge/scipy-%3E%3D1.7-blue)
![License](https://img.shields.io/github/license/davidgraey/ml-tools)
![Last Commit](https://img.shields.io/github/last-commit/davidgraey/ml-tools)
![Repo Size](https://img.shields.io/github/repo-size/davidgraey/ml-tools)
![Stars](https://img.shields.io/github/stars/davidgraey/ml-tools?style=social)

---

## Overview

**PolyerGalio** (Greek for "multiple tools") is a collection of implemented machine learning methods ranging from  
data encoding and processing pipelines to supervised learning and clustering.

The focus of this repository is:

- **Classic and alternative ML algorithms implemented with a unified
  interface**
- **Core implementations leveraging Numpy and Scipy -- no 10GB dependency install**
- **Configurable and transparent ML neural network layers and operators that can be serialized, optimized and easily
  trained**

- **Numerical stability**

- **Novel extensions and original research contributions**

All algorithms are implemented in **NumPy** and **SciPy**, with minimal external dependencies.

---

## Installation

```bash
pip install polyergalio
```

For local development:

```bash
pip install -e ".[test]"
```

---

## A note on Generative LLM usage

- Generative LLMs were sometimes used in creating tests, examples and streamlit applications.
- No autonomous agents were used, and all processes and modules were human-reviewed
- Finally, the usage of LLMs is called out in `CHANGES.md`, via the  ** AI usage ** line item with specific areas and
  usages identified.

---

## Layout / Inheritance

- |--> Serializable
- |-------> Composite Base Class
- |--------------> Network
- |--------------> Feature Pipeline
- |--------------> CompositeNode (NOT SUBCLASSES)
- |-------> BasalEstimator
- |--------------> Layer
- |------------------> Block (group of Layers)
- |--------------> Processor (feature processing)
- |--------------> FittedModel
- |-------------->
- |-->

### Encoders

Raw data into features - a processing pipeline is constructable and serializable - so that feature eng, imputation,
tokenization, etc can be done consistently, fitted to a dataset, and applied to new unseen data. Serializable

### Generators

Randomized / pseudo random data generators with engineered patterns to detect

### Models

Trainable or algorithmic estimators - from simple to complex.
Cateogrically grouped with shared methods and functions.

#### Fitted models

Fitted models use the FittedModel basal class. Serializable

- Clustering: unsupervised mechanisms for underlying data shape identification
- Supervised: Regression, Logistic Regression, and Tree models

#### Network and Layer Models

Neural Networks and adjacent processes that support gradient calculations and chains.

- Optimizers - Training optimizers for graident-descent weight updates
- Network - a container object for tracking graph connections (nodes and edges) - holds our gradient flows. Serializable
- Node - a container object for tracking an estimator/Layer and its connections within the network graph. Serializable.
- Layer - an estimator that tracks forward / backward and necessary cached data for gradient descent. Serializable.
    - Layer Subtypes
        - Attention Mechanisms (Both Causal (encoding) and non-causal (decoding))
        - Diffusion processes and flow
        - Embedding positional, time, text embeddings
        - Mixture - Mixture Of Experts, Pooling
        - Prediciton / Model Heads (outputs)
        - Noise - Conditioned Noise injection
        - Clustering - Adaptations of our Clustering models into iterative layers
        - Decomposition - Adaptations of decomposition processes into iterative layers
        - Operators - arithmetic operations, projection, compression, shifts - All processes are tracked through
          gradients
- Block - a grouping of layers

##### Naming: Layers and Blocks

- **Layer** - a limited operation, such as `FullyConnectedLayer` or `VotingLayer`
- **Block** - a grouping of layers. A `Layer` subclass that holds 5 or more other `Layer` instances is named `Block`,
  such as `MOEBlock` or `VAEBlock`
    - Count the layers it holds directly, at its default settings
    - A class that holds as many as it is given, such as one per expert, is a `Block`
- **Config** - each layer or block has a config dataclass: `VotingLayer` -> `VotingConfig`, `MOEBlock` ->
  `MOEBlockConfig`. Import them from `polyergalio.models.configs`

## Transforms

Data transforms (like post-hoc logit adjustments), or component analysis (PCA / MCA)

Post hoc Probability Calibrations

- PAVA (Pooled Adjacent Violators Algorithm) step function powers our methods
- Platt Scaling - Least sum of weighted squares / Newtonian grid search with label smoothing
- Isotonic Regression - PAVA fits a non-decreasing step function.
- Spline - Fit a monotonic, Cubic Hermite Spline
    - Apply PAVA to get monotone (score, probability) pairs
    - Deduplicate tied scores
    - calc derivatives at each knot that guarantees monotonic state

## Visuals

Visual helpers (some for specific models, others for generalized approaches)


---

## Implemented Methods

### 🔹 Encoding and Embedding Creation

`src/polyergalio/encoders/*`

- Categorical variable pipeline
- Chronological variable (cyclical and absolute) pipeline
- Numeric (normalized and raw) pipeline
- Trainable Fourier Embedding pipeline
- Trainable Text embedding pipeline
- tokenization with sentencepiece

### 🔹 Toy Dataset Generation

`src/polyergalio/generators/*`

### 🔹 Supervised Learning

`src/polyergalio/models/supervised/*`

#### Scaled Conjugate Gradient (SCG)

- SCG for gradient descent applied to regression and logistic regression
  *(Møller); (Anderson)*
- SCG regression with **Elastic Net regularization** *(novel)*
- SCG classification:
    - Binary
    - Multinomial
    - Multilabel

#### Relative Weights (RW)

- Johnson’s Relative Weights regression *(Johnson)*
- Relative Weights applied to logistic regression  
  *(Solís & Pasquier); (Tonidandel & LeBreton)*

#### Tree Algorithms (EBM / EBTM)

- Tree algorithms - Explainable Boosted-Tree Model (EBM)

### 🔹 Unsupervised Learning & Clustering

`src/polyergalio/models/clustering/*`

#### Self-Organizing Maps

- Self Organizing Maps, Parameterless Self-Organizing Maps - PLSOM  
  *(Kohonen); (Berglund & Sitte)*
    - Clustering and dimensionality reduction without hyperparameter adjustment
- Growing Self Organizing Maps, Parameterless (grid)
- Grid-free Growing Parameterless Self Organizing Maps
    - FreeSOM - grows and shrinks under conditional updates
    - *(novel)* fusion of Neural Gas and PLSOM
- Self Organizing Latent Space (SOLS)(novel[?])
    - SIMILAR to a recent publication "SOM-OLP" - Ubukata, Notsu, Honda (IJCNN 2026)
    - SOLS uses a latent space down-projection before PLSOM mechanisms

#### Centroid Neural Networks (CENTNN)

- **Centroid Neural Network** for fast clustering and optimization  
  *(Park, Dong-Chul)*
- CENTNN with **N-dimensional density modeling** (novel)

---

## Status

**Active research / experimental**  
APIs may change as methods are refined and extended.

---

## Authors and Contributors

- "David Graey", "graeyband@gmail.com"
- "Dr Charles Anderson", "Chuck.Anderson@colostate.edu"

---

## References

Primary academic references are cited inline.  
Full bibliographic references may be added in `/docs` in the future.

https://packaging.python.org/en/latest/tutorials/packaging-projects/

https://packaging.python.org/en/latest/tutorials/creating-documentation/

# Visuals & Diagrams

https://mermaid.js.org/config/Tutorials.html

```mermaid
flowchart LR
;
    A --> B;
    A --> C;
```
