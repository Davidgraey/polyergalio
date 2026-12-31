"""
Text distortion example.

Applies every distortion of the generators' "text" task -- CLOZE,
REPLACED_TOKEN, SPAN_BOUNDARY, TOKEN_DELETION, TEXT_INFILLING,
NEXT_SENTENCE -- to the same sentences, printing the original once and
each distortion's output beneath it. The sentences are the reference text's
first lines, then generated ones; one tokenizer covers both.

Figure: the same sentence under every distortion, with what the model has to find or fill highlighted.

Run: python text_distortions_example.py
"""

from pathlib import Path

from matplotlib.figure import Figure

from example_utilities import show_figures
from polyergalio.encoders.text_encoders import TextProcessor
from polyergalio.generators import RandomDatasetGenerator
from polyergalio.generators.generator_constants import TextTask
from polyergalio.generators.text_tasks import build_text_processor
from polyergalio.visuals.explanation_visuals import plot_token_scores

VOCAB_SIZE = 2000
MAX_LENGTH = 32
RANDOM_SEED = 0
NUM_SHOWN = 3
NUM_GENERATED_TEXTS = 200

CORPUS = Path(__file__).with_name("text_reference.txt").read_text().splitlines()

DETECTION_TASKS = (TextTask.REPLACED_TOKEN, TextTask.TOKEN_DELETION)
QUESTIONS = {
    TextTask.CLOZE: "which token was masked?",
    TextTask.REPLACED_TOKEN: "which tokens were swapped for others?",
    TextTask.SPAN_BOUNDARY: "what stood in the masked span, judging from its edges?",
    TextTask.TOKEN_DELETION: "where is a token missing?",
    TextTask.TEXT_INFILLING: "how many tokens, and which, does each mask stand for?",
    TextTask.NEXT_SENTENCE: "does the second part follow the first?",
}
TASKS = (
    TextTask.CLOZE,
    TextTask.REPLACED_TOKEN,
    TextTask.SPAN_BOUNDARY,
    TextTask.TOKEN_DELETION,
    TextTask.TEXT_INFILLING,
    TextTask.NEXT_SENTENCE,
)


def text_rows(data: RandomDatasetGenerator, processor: TextProcessor, task: TextTask,
              texts: list[str]) -> list[list[tuple[str, bool]]]:
    """
    Every text under one task as (piece, is_target) pairs, padding dropped. is_target marks what the model has to find
    or fill: a [MASK], a replaced token, the token a deletion was next to, or NEXT_SENTENCE's [CLS].
    """
    ids, labels, meta = data.generate("text", text_task=task, texts=texts, processor=processor, verbose=False)
    targets = meta["target_mask"].astype(bool)
    if task in DETECTION_TASKS:
        targets = targets & (labels == 1)
    rows = []
    for row, real, scored in zip(ids, meta["attention_mask"].astype(bool), targets):
        pieces = [processor.tokenizer.id_to_piece(int(token_id)) for token_id in row[real]]
        rows.append(list(zip(pieces, scored[real].tolist())))
    return rows


def original_lines(data: RandomDatasetGenerator, processor: TextProcessor, texts: list[str]) -> list[str]:
    """The undistorted [CLS] text [SEP] sequences, one readable line each."""
    return [row_line(row) for row in text_rows(data, processor, TextTask.RECONSTRUCTION, texts)]


def row_line(row: list[tuple[str, bool]]) -> str:
    return " ".join(piece for piece, _ in row)


def plot_distortions(original: str, by_task: dict[TextTask, list[tuple[str, bool]]]) -> Figure:
    """One sentence under each task, with what the model has to find or fill highlighted."""
    rows = [original.split(" ")] + [[piece for piece, _ in row] for row in by_task.values()]
    scores = [[0.0] * len(rows[0])] + [[float(target) for _, target in row] for row in by_task.values()]
    titles = ["original"] + [f"{task.value}: {QUESTIONS[task]}" for task in by_task]
    return plot_token_scores(rows, scores, titles, "Highlighted: what the model has to find or fill", limit=1.0, score_label="target")


def main():
    data = RandomDatasetGenerator(random_seed=RANDOM_SEED)
    generated, _, _ = data.generate("text", num_samples=NUM_GENERATED_TEXTS)
    corpus = CORPUS + generated
    processor = build_text_processor(corpus, VOCAB_SIZE, MAX_LENGTH, random_seed=RANDOM_SEED)

    for label, texts in (("reference text", CORPUS[:NUM_SHOWN]), ("generated sentences", generated[:NUM_SHOWN])):
        print(f"\n=== {label} ===\noriginal")
        for i, line in enumerate(original_lines(data, processor, texts), start=1):
            print(f"  {i}. {line}")
        for task in TASKS:
            print(f"\n{task.value}")
            for i, row in enumerate(text_rows(data, processor, task, texts), start=1):
                print(f"  {i}. {row_line(row)}")

    texts = generated[:NUM_SHOWN]
    show_figures("text_distortions", {
        "tasks": plot_distortions(original_lines(data, processor, texts)[0],
                                  {task: text_rows(data, processor, task, texts)[0] for task in TASKS}),
    })


if __name__ == "__main__":
    main()
