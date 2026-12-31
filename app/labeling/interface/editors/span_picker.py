"""
Drag-to-select over the tokens of a text (Streamlit custom component, inline JavaScript).

The browser reports a range of token indices, so spans always line up with the tokenizer. Text is inserted with
textContent only, never as HTML.
"""

from typing import Callable, Optional

import streamlit as st

COLOR_CODES = {"blue": "#1c83e1", "green": "#21a34a", "orange": "#e07600", "violet": "#803df5",
               "red": "#ff4b4b", "yellow": "#e8b900", "gray": "#808495"}

CSS = """
.hp-root { line-height: 2; font-size: 1rem; padding: 0.25rem 0.1rem; user-select: none;
  -webkit-user-select: none; touch-action: none; cursor: text; }
.tok { border-radius: 3px; padding: 1px 0; }
.tok:hover { background: rgba(184, 63, 36, 0.14); }
.tok.has { background: color-mix(in srgb, var(--c) 20%, transparent); }
.tok.sel, .tok.sel.has { background: #b83f24; color: #fff; }
.hint { font-size: 0.85rem; opacity: 0.8; margin-top: 0.2rem; }
"""

JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const old = parentElement.querySelector('.hp-wrap');
  if (old) old.remove();
  const wrap = document.createElement('div');
  wrap.className = 'hp-wrap';
  const root = document.createElement('div');
  root.className = 'hp-root';
  wrap.appendChild(root);
  const hint = document.createElement('div');
  hint.className = 'hint';
  hint.textContent = 'Drag over the text to select a span. Shift-click extends the selection.';
  wrap.appendChild(hint);
  parentElement.appendChild(wrap);

  const text = data.text, toks = data.tokens, els = [];
  let cur = 0;
  toks.forEach((tk, i) => {
    if (tk.s > cur) root.appendChild(document.createTextNode(text.slice(cur, tk.s)));
    const el = document.createElement('span');
    el.className = 'tok';
    el.textContent = text.slice(tk.s, tk.e);
    const own = data.owner[i];
    if (own && own.length) {
      el.classList.add('has');
      el.style.setProperty('--c', own[0].color);
      el.style.boxShadow = own.map((o, k) => `0 ${2 + 3 * k}px 0 0 ${o.color}`).join(', ');
      el.style.marginBottom = `${3 * (own.length - 1)}px`;
      el.title = own.map((o) => o.label).join(' + ');
    }
    root.appendChild(el);
    els.push(el);
    cur = tk.e;
  });
  if (cur < text.length) root.appendChild(document.createTextNode(text.slice(cur)));

  let sel = data.range;
  let anchor = 0, dragging = false, cand = sel;
  const paint = (lo, hi) => els.forEach((el, i) => el.classList.toggle('sel', i >= lo && i <= hi));
  if (sel) paint(sel[0], sel[1]);

  const indexAt = (x, y) => {
    const hit = root.getRootNode().elementFromPoint(x, y);
    const el = hit && hit.closest ? hit.closest('.tok') : null;
    return el && root.contains(el) ? els.indexOf(el) : -1;
  };
  const extend = (i) => {
    cand = [Math.min(anchor, i), Math.max(anchor, i)];
    paint(cand[0], cand[1]);
  };

  root.addEventListener('pointerdown', (e) => {
    const i = indexAt(e.clientX, e.clientY);
    if (i < 0) return;
    anchor = e.shiftKey && sel ? sel[0] : i;
    dragging = true;
    extend(i);
    e.preventDefault();
  });
  root.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const i = indexAt(e.clientX, e.clientY);
    if (i >= 0) extend(i);
  });
  const finish = () => {
    if (!dragging) return;
    dragging = false;
    sel = cand;
    setTriggerValue('picked', sel);
  };
  root.addEventListener('pointerup', finish);
  root.addEventListener('pointercancel', finish);
  document.addEventListener('pointerup', finish);
  return () => document.removeEventListener('pointerup', finish);
}
"""

component = st.components.v2.component("labeling_span_picker", css=CSS, js=JS)


def span_picker(key: str, text: str, tokens: list[tuple], spans: list[dict], color_of: Callable[[str], str],
                selected: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """
    Draw the text and return the (first, last) token just selected, or None.

    Keep ``key`` the same across edits: a new key remounts the component and drops the selection.
    """
    owners = [
        [{"color": COLOR_CODES[color_of(span["label"])], "label": span["label"]}
         for span in spans if span["start"] <= start and end <= span["end"]]
        for _, start, end in tokens
    ]
    data = {"text": text, "tokens": [{"s": start, "e": end} for _, start, end in tokens], "owner": owners,
            "range": selected and list(selected)}
    picked = component(data=data, key=key, on_picked_change=lambda: None).picked
    return tuple(picked) if picked else None
