"""
code_filter.py: the "no code in retrieval" rule.

RECEIVES  chunk text, or [(node, score), ...] from repositories/chunks.py
RETURNS
  strip_code(text)      the text with every code line removed
  without_code(pairs)   [(node, score), ...] in the same order; code lines are cut out of each
                      node's text and nodes left with < MIN_PROSE_CHARS of prose are dropped
The stored chunks are not changed; only what retrieval hands on.
"""

import re

# Lines count as code when they look like Python/JS/C/SQL statements; normal policy sentences
# don't match these patterns.
CODE_LINE = re.compile(r"""
      ^\s*(def\s+\w+\s*\(|class\s+\w+\s*[(:]|from\s+[\w.]+\s+import\s
          |import\s+[\w.]+(\s*,\s*[\w.]+)*(\s+as\s+\w+)?\s*$
          |(if|elif|while|with|for)\s.+:\s*$|else\s*:\s*$|try\s*:\s*$|except\b.*:\s*$
          |(const|let|var)\s+\w+\s*=|function\s*\w*\s*\(|\#include|>>>|print\s*\()
    | ^\s*[\w.\[\]]+\s*=\s*\S                      # assignment:  z1 = X @ W1 + b1
    | ^\s*\#\s*[=\-*]{3,}                          # comment banner: # ===== forward =====
    | ^\s*```                                      # Markdown code fence
    | [{}]\s*$ | \);\s*$                          # ends like C / JS / CSS
    | \w\s*(\+=|-=|\*=|/=|==|!=|=>|\*\*)\s*\w      # code operators
    | \b(np|torch|tf|pd|plt|self|os|sys)\.\w+      # library / attribute calls
    | \bSELECT\b.+\bFROM\b | \bINSERT\s+INTO\b | \bCREATE\s+TABLE\b
""", re.X)
MIN_PROSE_CHARS = 80   # a chunk with less non-code text than this is dropped


def strip_code(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not CODE_LINE.search(line)).strip()


def without_code(pairs: list) -> list:
    out = []
    for node, score in pairs:
        prose = strip_code(node.get_content())
        if len(prose) >= MIN_PROSE_CHARS:
            node.set_content(prose)
            out.append((node, score))
    return out
