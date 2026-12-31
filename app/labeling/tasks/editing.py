"""Creating and changing task definitions. Every problem is raised as a ValueError worded for the annotator."""

import re
from dataclasses import replace

from tasks.definitions import OUTSIDE_TAG, Task, TaskType

RESERVED_COLUMNS = {"id", "sample_id", "text"}
BUILT_IN_DEFINITIONS = {
    OUTSIDE_TAG: "Not part of any labeled item.",
    "similar": "Describes the same underlying issue or topic as the anchor.",
    "dissimilar": "Describes a different issue or topic from the anchor.",
}


def slugify(name: str, default: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or default


def parse_labels(text: str) -> list[str]:
    """Unique labels from a comma separated list, in order."""
    return list(dict.fromkeys(label.strip() for label in text.split(",") if label.strip()))


def parse_definitions(text: str) -> dict[str, str]:
    """``label: definition`` lines as a dict; a later line for the same label wins."""
    pairs = (line.partition(":") for line in text.splitlines())
    return {label.strip(): meaning.strip() for label, _, meaning in pairs if label.strip() and meaning.strip()}


def check_task(task: Task, others: list[Task]) -> Task:
    """Return the task if it can sit beside the others, else raise ValueError."""
    if not task.name:
        raise ValueError("Task name is required.")
    if task.name in {other.name for other in others}:
        raise ValueError(f"Another task is already named {task.name}.")
    needed = {TaskType.SPAN: 1, TaskType.PREFERENCE: 0}.get(task.type, 2)
    if len(task.labels) < needed:
        raise ValueError(f"Provide at least {needed} label(s).")
    undefined = [label for label in task.labels if not task.label_definitions.get(label)]
    if undefined:
        raise ValueError(f"Add a `label: definition` line for: {', '.join(undefined)}")
    column = task.labels_column.lower()
    if column in RESERVED_COLUMNS | {other.labels_column.lower() for other in others}:
        raise ValueError(f"Column {column} is reserved or used by another task.")
    return task


def create_task(
    tasks: list[Task], name: str, type: TaskType, labels: str, definitions: str, multi_label: bool = False,
    n_candidates: int = 4, question: str = "", rubric: str = "", label_col: str = "",
) -> Task:
    """Build a task from the text of the new-task form."""
    names = parse_labels(labels)
    if type == TaskType.TOKEN:
        names = list(dict.fromkeys([OUTSIDE_TAG, *names]))
    elif type == TaskType.SPAN:
        names = [label for label in names if label != OUTSIDE_TAG]
    elif type == TaskType.CONTRASTIVE:
        names = names or ["similar", "dissimilar"]
    elif type == TaskType.PREFERENCE:
        names = []
    slug = slugify(name, "task")
    taken, identifier, count = {task.id for task in tasks}, slug, 1
    while identifier in taken:
        count += 1
        identifier = f"{slug}_{count}"
    given = {**BUILT_IN_DEFINITIONS, **parse_definitions(definitions)}
    task = Task(
        identifier, name.strip(), type, names, multi_label=multi_label and type == TaskType.CLASSIFICATION,
        n_candidates=int(n_candidates), question=question.strip(), rubric=rubric.strip(), label_col=label_col.strip(),
        label_definitions={label: given.get(label, "") for label in names},
    )
    return check_task(task, tasks)


def check_label_lines(task: Task, added: list[str], definitions: str) -> None:
    """Raise ValueError when the definition lines drop a label or name one the task does not have."""
    lines = [line.partition(":")[0].strip() for line in definitions.splitlines() if line.strip()]
    missing = [label for label in task.labels if label not in lines]
    unknown = [label for label in lines if label not in [*task.labels, *added]]
    problems = []
    if missing:
        problems.append("Labels cannot be renamed or removed, because saved labels refer to them. Put back the line "
                        f"for: {', '.join(missing)}. To use different labels, archive this task and add a new one.")
    if unknown:
        problems.append(f"Not a label of this task: {', '.join(unknown)}. Enter new labels under Add labels too.")
    if problems:
        raise ValueError(f"Nothing was saved. {' '.join(problems)}")


def edit_task(
    task: Task, tasks: list[Task], name: str, new_labels: str, definitions: str, question: str, rubric: str,
    label_col: str, n_candidates: int, label_colors: dict[str, str],
) -> Task:
    """Updated copy of a task. Labels can be added but not renamed or removed, since saved labels refer to them."""
    added = [label for label in parse_labels(new_labels) if label not in task.labels]
    if task.type == TaskType.SPAN and OUTSIDE_TAG in added:
        raise ValueError(f"{OUTSIDE_TAG} is reserved for token tasks.")
    check_label_lines(task, added, definitions)
    labels, given = [*task.labels, *added], parse_definitions(definitions)
    updated = replace(
        task, name=name.strip(), labels=labels, question=question.strip(), rubric=rubric.strip(),
        label_col=label_col.strip(), n_candidates=int(n_candidates), label_colors=label_colors,
        label_definitions={label: given.get(label, "") for label in labels},
    )
    return check_task(updated, [other for other in tasks if other.id != task.id])
