# Generators

Synthetic data for testing and demonstrating models. Every dataset has a known answer planted in it, so you can check
whether a model found it.

## Quick start

```python
from polyergalio.generators import RandomDatasetGenerator

data = RandomDatasetGenerator(random_seed=0)
X, y, meta = data.generate("clustering", num_samples=300, num_features=2, num_clusters=4)
```

Every task works the same way:

- **`X`** is what the model sees.
- **`y`** is what it should predict.
- **`meta`** is what was planted (true weights, centroids, masks, class names, ...).

The same seed and the same calls give the same data. Successive calls on one generator give new data. Pass
`verbose=False` to silence the one-line summary.

## Tasks

| `generate(...)` | What you get | `X` | `y` |
|---|---|---|---|
| `"regression"` | a noisy linear target, or a sum of curves | features | value |
| `"binary"`, `"multiclass"`, `"multilabel"` | classes from a linear model | features | class or labels |
| `"factor"` | correlated, drifting or low-rank features | features | `None`, half, or factors |
| `"clustering"` | point clouds of many shapes, or a pinwheel | points | cluster, -1 for outliers |
| `"signal"` | waveforms, orbits, sines to filter | signals | class or clean signal |
| `"image"` | one shape per greyscale image | images | shape |
| `"sequence"` | token and feature tasks for transformers | sequences | sequence or label |
| `"text"` | English text, plain or as training batches | texts or token ids | theme or token labels |
| `"decision"` | yes/no, pick-one and how-many questions | token ids | index of the right option |
| `"world"` | vehicles driving in an arena | frames | the driver's actions |

Some tasks have variants, chosen by one argument. Pass the enum member or its string value; `generator_constants.py`
lists them all.

| Task | Argument | Variants |
|---|---|---|
| regression | `regression_task` | `linear`, `additive` |
| factor | `factor_task` | `correlated`, `drift`, `low_rank` |
| clustering | `cluster_layout` | `centroids`, `pinwheel` |
| clustering | `cluster_shape` | `gaussian`, `elongated`, `disc`, `rect`, `cross`, `ring`, `moon` |
| signal | `signal_task` | `waveform`, `orbit`, `phase_mix`, `cued_frequency` |
| sequence | `sequence_task` | see below |
| text | `text_task`, `corpus` | see below |
| decision | `decision_format` | `tokens`, `text` |

Every other argument is a field of the task's config in `generator_configs.py`, with its default and meaning. An
argument the task does not know raises an error.

## Regression and classification

By default every feature is independent and carries weight. Two arguments make the data harder to explain, which is what
the importance and regularization examples need:

- `correlation`: how strongly neighbouring features move together, 0 to below 1.
- `num_informative`: how many features matter. The rest get a weight of exactly 0.

`regression_task="additive"` plants curves instead of weights: `sine`, `step`, `valley` and `ramp` in turn, plus an
interaction between two features when `interaction_scale` is above 0.

```python
X, y, meta = data.generate("regression", regression_task="additive", num_samples=500, num_features=6, interaction_scale=1.5)
meta["shapes"], meta["effects"], meta["interaction_pair"]   # curve names, each feature's part of y, the planted pair
```

## Sequence

| Kind | `sequence_task` | The model has to |
|---|---|---|
| Token to token | `copy`, `reverse`, `sort`, `cipher`, `add` | rewrite one sequence as another |
| Token prediction | `keyed_cipher`, `chain`, `keyed_chain`, `words` | learn the rule behind the next or matching token |
| Features | `shift`, `smooth`, `mean`, `similar` | mix positions of continuous vectors; `causal=True` for decoders |
| Label | `marker` | say which half a marked position is in |

Only some positions of the token prediction tasks have an answer: score where `meta["scored"]` is True.
`meta["padding_mask"]` marks real positions, and `meta["num_tokens"]` is the embedding size for token tasks.

A hidden rule (cipher, permutation or dictionary) is drawn on each call. To train and test on the same one, pass it back:

```python
settings = dict(sequence_task="chain", min_seq_length=16, max_seq_length=16)
X_train, y_train, meta = data.generate("sequence", num_samples=1000, **settings)
X_test, y_test, _ = data.generate("sequence", num_samples=200, rule=meta["rule"], **settings)
```

## Text

`corpus` picks what the text looks like:

- `sentences`: "the old sailor ties that rope on the pier at dawn."
- `stories`: one subject carrying out an eight-step routine, one sentence per step.
- `passages`: "the list today is: hay, net, bread."

`text_task` picks what to do with it: `corpus` returns the strings; `reconstruction`, `next_token`, `cloze`,
`next_sentence`, `span_boundary`, `replaced_token`, `token_deletion` and `text_infilling` return token ids and labels.

Make the texts once, fit one tokenizer, then draw a fresh batch each step:

```python
from polyergalio.generators.text_tasks import build_text_processor

texts, themes, meta = data.generate("text", corpus="sentences", num_samples=2000, num_held_out=200)
processor = build_text_processor(texts, vocab_size=2000, max_seq_length=48)

for step in range(3):
    ids, labels, batch = data.generate("text", text_task="cloze", texts=texts, processor=processor, num_samples=32)
    # forward(ids, mask=batch["attention_mask"], target_mask=batch["target_mask"])
    # score against labels[batch["target_mask"]]
```

`meta["held_out"]` holds texts that never appear in `texts`.

The words live in `lexicon.py`: 14 themes with their own agents, verbs, objects, places and routines, plus shared
adjectives, adverbs and so on. For an easier problem use fewer: `num_themes=4, words_per_class=8`. To add words, append
to a tuple; to add a theme, add an entry to `themes`.

## Decision

Each row is one question with its options and the facts to answer it from. `decision_format="tokens"` uses made-up
ids; `"text"` writes English:

```python
X, y, meta = data.generate("decision", decision_format="text", num_samples=100)
meta["questions"][0]   # type, instructions, options, state, answer
```

## World

One controlled vehicle and some that drift at random. `X` holds frames of `x, y, cos, sin, speed` per vehicle and `y`
the action taken after each frame. Change the defaults in `WorldConfig` and every world model example follows.

```python
frames, actions, meta = data.generate("world", num_samples=100, episode_length=64, num_vehicles=3)
```

`toy_world.drive` moves the controlled vehicle by the true rules, so a model's dream can be compared with what the same
actions would really have done.

## Files

| File | Holds |
|---|---|
| `data_generators.py` | `RandomDatasetGenerator`, the entry point; run it to see every task |
| `generator_configs.py` | the arguments of every task |
| `generator_constants.py` | enums of the supported names |
| `*_tasks.py`, `toy_world.py` | one task category each |
| `lexicon.py` | words for the text and decision tasks |
| `base_generator.py` | random draws the categories share |
| `generator_utilities.py` | one-hot helpers, `token_accuracy`, `sequence_exact_match` |

## Adding a task

- **A variant of an existing category:** add its name to the enum in `generator_constants.py`, any new arguments to the
  config, and a method to the category's generator that returns `X, y, meta`.
- **A new category:** write a config in `generator_configs.py` and a `TaskGenerator` subclass in its own module, add a
  `GeneratorTask` member, and register the pair in `RandomDatasetGenerator`.

Draw only from `self.rng`, so results stay reproducible.
