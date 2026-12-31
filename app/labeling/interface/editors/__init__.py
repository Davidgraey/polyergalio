"""One editor per task type. Each takes a TaskDraft and writes changes through ``draft.edit``."""

from interface.editors.classification import classification_editor
from interface.editors.contrastive import contrastive_editor
from interface.editors.preference import preference_editor
from interface.editors.spans import span_editor
from interface.editors.tokens import token_editor
from tasks.definitions import TaskType

EDITORS = {
    TaskType.CLASSIFICATION: classification_editor,
    TaskType.TOKEN: token_editor,
    TaskType.SPAN: span_editor,
    TaskType.CONTRASTIVE: contrastive_editor,
    TaskType.PREFERENCE: preference_editor,
}
