#!/usr/bin/env python3
"""
Build 16 standalone, publication-grade supplementary proof PDFs — one per Lean 4
module — from `proofs/PROOFS_COMPANION.md` using Tectonic (XeTeX).

Usage:
    python proofs/build_proof_pdfs.py

Outputs:
    proofs/pdfs/01_PixelSpaceObstruction.pdf ... 16_OptimalConfiguration.pdf
    proofs/pdfs/README.md
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

PROOFS_DIR = Path(__file__).resolve().parent
COMPANION_MD = PROOFS_DIR / "PROOFS_COMPANION.md"
LEAN_DIR = PROOFS_DIR / "DRiPPIProofs"
OUT_PDF_DIR = PROOFS_DIR / "pdfs"

# Comprehensive Unicode-to-LaTeX maps (used in both math and text modes so no
# missing-glyph boxes can ever occur).
UNICODE_MATH_MAP: dict[str, str] = {
    "ℝ": r"\mathbb{R}",
    "ℕ": r"\mathbb{N}",
    "ℤ": r"\mathbb{Z}",
    "ℚ": r"\mathbb{Q}",
    "ℂ": r"\mathbb{C}",
    "∈": r"\in",
    "∉": r"\notin",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "≡": r"\equiv",
    "∼": r"\sim",
    "×": r"\times",
    "·": r"\cdot",
    "±": r"\pm",
    "∓": r"\mp",
    "−": r"-",
    "→": r"\to",
    "↦": r"\mapsto",
    "⇒": r"\implies",
    "⇔": r"\iff",
    "∞": r"\infty",
    "√": r"\sqrt",
    "∂": r"\partial",
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∀": r"\forall",
    "∃": r"\exists",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "∪": r"\cup",
    "∩": r"\cap",
    "∧": r"\land",
    "∨": r"\lor",
    "¬": r"\neg",
    "ℓ": r"\ell",
    "□": r"\square",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "ι": r"\iota",
    "κ": r"\kappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "υ": r"\upsilon",
    "φ": r"\varphi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Ξ": r"\Xi",
    "Π": r"\Pi",
    "Σ": r"\Sigma",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
    "⁰": r"^{0}",
    "¹": r"^{1}",
    "²": r"^{2}",
    "³": r"^{3}",
    "⁴": r"^{4}",
    "⁵": r"^{5}",
    "⁶": r"^{6}",
    "⁷": r"^{7}",
    "⁸": r"^{8}",
    "⁹": r"^{9}",
    "⁻": r"^{-}",
}

UNICODE_TEXT_MAP: dict[str, str] = {
    "–": "--",
    "—": "---",
    "“": "``",
    "”": "''",
    "‘": "`",
    "’": "'",
    "…": r"\ldots{}",
    " ": "~",
}


@dataclass
class TheoremEntry:
    global_num: int
    full_name: str
    short_name: str
    kind: str  # "Theorem" or "Lemma"
    source_file: str
    intuition_md: str
    statement_md: str
    proof_md: str
    is_conditional: bool = False


@dataclass
class ModuleSpec:
    index: int
    group_num: str
    group_title: str
    section_code: str
    name: str
    expected_count: int
    source_file: str
    paper_connection_md: str
    overview_md: str
    notes_md: list[str] = field(default_factory=list)
    entries: list[TheoremEntry] = field(default_factory=list)

    @property
    def pdf_filename(self) -> str:
        return f"{self.index:02d}_{self.name}.pdf"


def load_lean_decl_kinds(lean_dir: Path) -> dict[tuple[str, str], str]:
    """Read exact `theorem` vs `lemma` keywords from Lean 4 sources."""
    kinds: dict[tuple[str, str], str] = {}
    if not lean_dir.is_dir():
        return kinds
    decl_re = re.compile(r"(?m)^(?:private\s+)?(theorem|lemma)\s+([A-Za-z0-9_]+)")
    for lean_file in sorted(lean_dir.glob("*.lean")):
        content = lean_file.read_text(encoding="utf-8")
        for m in decl_re.finditer(content):
            kinds[(lean_file.stem, m.group(2))] = (
                "Lemma" if m.group(1) == "lemma" else "Theorem"
            )
    return kinds


def parse_companion(md_path: Path, lean_kinds: dict[tuple[str, str], str]) -> list[ModuleSpec]:
    """Parse PROOFS_COMPANION.md into 16 ModuleSpec objects in exact Table 5 order."""
    text = md_path.read_text(encoding="utf-8")
    start_idx = text.index("# Group I")
    body = text[start_idx:]

    # Track current group title while splitting into modules
    group_re = re.compile(r"(?m)^# (Group [IVX]+)\s+[—-]+\s+(.+?)\s*$")
    mod_re = re.compile(r"(?m)^## ([IVX]+\.\d+)\s+`([^`]+)`\s+\((\d+)\)\s*$")

    groups = [(m.start(), m.group(1).strip(), m.group(2).strip()) for m in group_re.finditer(body)]
    mod_matches = list(mod_re.finditer(body))

    modules: list[ModuleSpec] = []
    for idx, m in enumerate(mod_matches, start=1):
        sec_code = m.group(1).strip()
        mod_name = m.group(2).strip()
        expected_cnt = int(m.group(3))

        # Active group
        g_num, g_title = "", ""
        for g_pos, gn, gt in groups:
            if g_pos < m.start():
                g_num, g_title = gn, gt
            else:
                break

        chunk_start = m.end()
        chunk_end = mod_matches[idx].start() if idx < len(mod_matches) else len(body)
        chunk = body[chunk_start:chunk_end]
        # Remove any trailing `# Group ...` heading belonging to the next group
        chunk = re.sub(r"(?m)^# Group [IVX]+.*$", "", chunk).strip()

        # Split header vs theorem entries
        entry_matches = list(re.finditer(r"(?m)^### (\d+)\.\s+`([^`]+)`\s*$", chunk))
        header_md = chunk[: entry_matches[0].start()].strip() if entry_matches else chunk

        # Parse module metadata from header_md
        src_m = re.search(r"\*\*Source:\*\*\s*\[([^\]]+)\]\(([^)]+)\)", header_md)
        src_file = src_m.group(1) if src_m else f"{mod_name}.lean"

        conn_m = re.search(r"\*\*Paper Connection:\*\*\s*(.+?)(?:\n|$)", header_md)
        paper_conn = conn_m.group(1).strip() if conn_m else ""

        ov_m = re.search(
            r"\*\*Overview:\*\*\s*(.+?)(?=\n\n|\n>|\n---|\Z)", header_md, flags=re.S
        )
        overview = ov_m.group(1).strip() if ov_m else ""

        notes: list[str] = []
        for nm in re.finditer(r"(?m)^>\s*(.+)$", header_md):
            notes.append(nm.group(1).strip())

        entries: list[TheoremEntry] = []
        for e_idx, em in enumerate(entry_matches):
            gnum = int(em.group(1))
            full_name = em.group(2).strip()
            short_name = full_name.split(".")[-1]
            e_start = em.end()
            e_end = entry_matches[e_idx + 1].start() if e_idx + 1 < len(entry_matches) else len(chunk)
            e_body = chunk[e_start:e_end].strip()
            e_body = re.sub(r"(?m)^---\s*$", "", e_body).strip()

            e_src_m = re.search(r"\*\*Source:\*\*\s*\[([^\]]+)\]\(([^)]+)\)", e_body)
            e_src = e_src_m.group(1) if e_src_m else src_file

            int_m = re.search(
                r"\*\*Intuition:\*\*\s*(.+?)(?=\n\s*\*\*Statement\.\*\*)", e_body, flags=re.S
            )
            stmt_m = re.search(
                r"\*\*Statement\.\*\*\s*(.+?)(?=\n\s*\*\*Proof\.\*\*)", e_body, flags=re.S
            )
            prf_m = re.search(r"\*\*Proof\.\*\*\s*(.+)$", e_body, flags=re.S)

            if not (int_m and stmt_m and prf_m):
                raise ValueError(f"Failed to parse entry {gnum} ({full_name}) in {mod_name}")

            intuition_md = int_m.group(1).strip()
            statement_md = stmt_m.group(1).strip()
            proof_md = prf_m.group(1).strip()
            is_cond = "*(Conditional" in statement_md
            kind = lean_kinds.get((mod_name, short_name), "Theorem")

            entries.append(
                TheoremEntry(
                    global_num=gnum,
                    full_name=full_name,
                    short_name=short_name,
                    kind=kind,
                    source_file=e_src,
                    intuition_md=intuition_md,
                    statement_md=statement_md,
                    proof_md=proof_md,
                    is_conditional=is_cond,
                )
            )

        if len(entries) != expected_cnt:
            raise ValueError(
                f"Module {mod_name}: expected {expected_cnt} entries, found {len(entries)}"
            )

        modules.append(
            ModuleSpec(
                index=idx,
                group_num=g_num,
                group_title=g_title,
                section_code=sec_code,
                name=mod_name,
                expected_count=expected_cnt,
                source_file=src_file,
                paper_connection_md=paper_conn,
                overview_md=overview,
                notes_md=notes,
                entries=entries,
            )
        )

    if len(modules) != 16:
        raise ValueError(f"Expected 16 modules, parsed {len(modules)}")
    total = sum(len(m.entries) for m in modules)
    if total != 108:
        raise ValueError(f"Expected 108 total declarations, parsed {total}")
    return modules


def escape_code_identifier(code: str) -> str:
    """Format a backtick identifier cleanly with break points to prevent Overfull hboxes."""
    out: list[str] = []
    for ch in code:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "_":
            out.append(r"\_\allowbreak ")
        elif ch == ".":
            out.append(r".\allowbreak ")
        elif ch == "/":
            out.append(r"/\allowbreak ")
        elif ch in "#$%&{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(ch)
    return r"\codeid{" + "".join(out) + "}"


def convert_unicode_in_math(math_str: str) -> str:
    for u, tex in UNICODE_MATH_MAP.items():
        if u in math_str:
            math_str = math_str.replace(u, tex + " ")
    for u, tex in UNICODE_TEXT_MAP.items():
        if u in math_str:
            math_str = math_str.replace(u, tex)
    return math_str


def escape_plain_text(text: str) -> str:
    """Escape LaTeX special characters and Unicode symbols in non-math prose."""
    out: list[str] = []
    for ch in text:
        if ch in UNICODE_TEXT_MAP:
            out.append(UNICODE_TEXT_MAP[ch])
        elif ch in UNICODE_MATH_MAP:
            out.append(f"${UNICODE_MATH_MAP[ch]}$")
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(ch)
    return "".join(out)


def md_inline_to_latex(text: str) -> str:
    """Convert inline Markdown (math, code, links, bold, italic, Unicode) to LaTeX."""
    # Protect inline math ($...$) and inline code (`...`) with placeholders first
    tokens: list[str] = []

    def stash(latex_frag: str) -> str:
        key = f"\x00TOK{len(tokens)}\x00"
        tokens.append(latex_frag)
        return key

    # 1. Markdown links [label](url)
    def repl_link(m: re.Match[str]) -> str:
        label = m.group(1)
        if label.endswith(".lean"):
            return stash(escape_code_identifier(label))
        return md_inline_to_latex(label)

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 2. Inline math $...$ (non-greedy, respecting escaped \$)
    def repl_math(m: re.Match[str]) -> str:
        inner = convert_unicode_in_math(m.group(1))
        return stash(f"${inner}$")

    text = re.sub(r"(?<!\$)\$(?!\$)((?:[^$\\]|\\.)+?)\$(?!\$)", repl_math, text)

    # 3. Inline code `...`
    def repl_code(m: re.Match[str]) -> str:
        return stash(escape_code_identifier(m.group(1)))

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 4. Bold **...** and italic *...*
    # Convert recursively on the inner text so nested tokens/escapes work cleanly
    parts: list[str] = []
    pos = 0
    fmt_re = re.compile(r"\*\*(.+?)\*\*|\*([^*\n]+?)\*")
    for m in fmt_re.finditer(text):
        if m.start() > pos:
            parts.append(escape_plain_text(text[pos : m.start()]))
        if m.group(1) is not None:
            inner_b = m.group(1)
            # Support italic nested inside bold if ever present
            inner_b_conv = re.sub(
                r"\*([^*\n]+?)\*",
                lambda im: r"\emph{" + escape_plain_text(im.group(1)) + "}",
                inner_b,
            )
            # Escape anything outside \emph{...}
            if r"\emph{" not in inner_b_conv:
                inner_b_conv = escape_plain_text(inner_b)
            parts.append(r"\textbf{" + inner_b_conv + "}")
        else:
            parts.append(r"\emph{" + escape_plain_text(m.group(2)) + "}")
        pos = m.end()
    if pos < len(text):
        parts.append(escape_plain_text(text[pos:]))

    res = "".join(parts)

    # Restore tokens in reverse order (in case of nesting)
    for idx in range(len(tokens) - 1, -1, -1):
        res = res.replace(f"\x00TOK{idx}\x00", tokens[idx])

    return res


def format_display_math(expr: str, add_qedhere: bool = False) -> str:
    """Format a display math expression cleanly, splitting overly wide equations."""
    expr = convert_unicode_in_math(expr.strip())
    # Strip trailing \square if present (we handle QED via amsthm proof env)
    had_sq = False
    sq_re = re.compile(r"(?:\s*(?:\\qquad|\\quad|\\,|\\;|\\:|\s)*\\square)\s*$")
    if sq_re.search(expr):
        expr = sq_re.sub("", expr).strip()
        had_sq = True

    # Strip trailing period inside display math only when keeping punctuation clean
    qed_suffix = r" \qedhere" if (add_qedhere or had_sq) else ""

    # Check if this is a multi-clause equation separated by \qquad that is wide
    if len(expr) > 155 and r"\qquad" in expr:
        # Split on top-level \qquad
        clauses = [c.strip() for c in expr.split(r"\qquad") if c.strip()]
        if len(clauses) >= 2:
            # Remove trailing commas on intermediate clauses? Keep them cleanly!
            lines = [c for c in clauses]
            lines[-1] = lines[-1] + qed_suffix
            inner = " \\\\\n".join(lines)
            return "\\begin{gather*}\n" + inner + "\n\\end{gather*}"

    # If a single equation is still genuinely wide visually (strip verbose macro
    # names before estimating visual width), split cleanly at a top-level relation.
    vis_est = re.sub(r"\\(?:operatorname|mathrm|mathbf|boldsymbol|text|left|right|bigl|bigr|Bigl|Bigr)", "", expr)
    if len(vis_est) > 175 and r"\begin{" not in expr:
        split_idx = find_top_level_relation_split(expr)
        if split_idx is not None:
            lhs = expr[:split_idx].rstrip()
            rhs = expr[split_idx:].lstrip()
            return (
                "\\begin{multline*}\n"
                + lhs
                + " \\\\\n"
                + rhs
                + qed_suffix
                + "\n\\end{multline*}"
            )

    return "\\[\n" + expr + qed_suffix + "\n\\]"


def find_top_level_relation_split(expr: str) -> int | None:
    """Find a top-level relational operator (=, \\le, \\ge, +) near the middle of expr."""
    depth_brace = 0
    depth_lr = 0
    candidates: list[int] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr.startswith(r"\left", i):
            depth_lr += 1
            i += 5
            continue
        if expr.startswith(r"\right", i):
            depth_lr = max(0, depth_lr - 1)
            i += 6
            continue
        ch = expr[i]
        if ch == "{":
            depth_brace += 1
            i += 1
            continue
        if ch == "}":
            depth_brace = max(0, depth_brace - 1)
            i += 1
            continue
        if depth_brace == 0 and depth_lr == 0:
            for op in (r"\le ", r"\ge ", r"=", r" + "):
                if expr.startswith(op, i):
                    # Avoid splitting inside :=
                    if op == "=" and i > 0 and expr[i - 1] == ":":
                        continue
                    candidates.append(i)
                    break
        i += 1
    if not candidates:
        return None
    mid = n * 0.52
    # Prefer relations (=, \le, \ge) over '+'
    rel_cands = [c for c in candidates if not expr.startswith(" + ", c)]
    pool = rel_cands if rel_cands else candidates
    best = min(pool, key=lambda c: abs(c - mid))
    if best < n * 0.22 or best > n * 0.85:
        return None
    return best


def strip_trailing_qed_text(md_text: str) -> tuple[str, bool]:
    """Strip a trailing `$\\square$` from prose/list lines."""
    pat = re.compile(r"\s*\$\s*\\square\s*\$\s*$")
    if pat.search(md_text):
        return pat.sub("", md_text).rstrip(), True
    return md_text, False


def md_blocks_to_latex(md_text: str, is_proof: bool = False) -> str:
    """Convert multi-line Statement or Proof Markdown into structured LaTeX."""
    raw_lines = [l.rstrip() for l in md_text.strip().splitlines()]
    # Remove trailing empty lines
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()

    # Determine if the final non-empty line is a display math block or list item
    # (for placing \qedhere cleanly inside amsthm's proof environment).
    blocks: list[tuple[str, object]] = []
    i = 0
    n = len(raw_lines)

    bullet_re = re.compile(r"^\s*-\s+(.*)$")
    enum_re = re.compile(r"^\s*\d+\.\s+(.*)$")
    disp_re = re.compile(r"^\$\$(.*)\$\$\s*$")

    while i < n:
        line = raw_lines[i].strip()
        if not line:
            i += 1
            continue

        # Display math block
        dm = disp_re.match(line)
        if dm:
            blocks.append(("display", dm.group(1)))
            i += 1
            continue

        # Bullet list
        if bullet_re.match(raw_lines[i]):
            items: list[list[tuple[str, str]]] = []
            while i < n and bullet_re.match(raw_lines[i]):
                item_parts: list[tuple[str, str]] = [
                    ("text", bullet_re.match(raw_lines[i]).group(1).strip())
                ]
                i += 1
                # Absorb continuation display math or prose belonging to this item
                while i < n and raw_lines[i].strip() and not bullet_re.match(raw_lines[i]) and not enum_re.match(raw_lines[i]):
                    sub_line = raw_lines[i].strip()
                    sub_dm = disp_re.match(sub_line)
                    if sub_dm:
                        item_parts.append(("display", sub_dm.group(1)))
                    else:
                        item_parts.append(("text", sub_line))
                    i += 1
                items.append(item_parts)
            blocks.append(("itemize", items))
            continue

        # Numbered list
        if enum_re.match(raw_lines[i]):
            items = []
            while i < n and enum_re.match(raw_lines[i]):
                item_parts = [("text", enum_re.match(raw_lines[i]).group(1).strip())]
                i += 1
                while i < n and raw_lines[i].strip() and not enum_re.match(raw_lines[i]) and not bullet_re.match(raw_lines[i]):
                    sub_line = raw_lines[i].strip()
                    sub_dm = disp_re.match(sub_line)
                    if sub_dm:
                        item_parts.append(("display", sub_dm.group(1)))
                    else:
                        item_parts.append(("text", sub_line))
                    i += 1
                items.append(item_parts)
            blocks.append(("enumerate", items))
            continue

        # Regular paragraph (accumulate consecutive plain lines)
        para_lines = [line]
        i += 1
        while (
            i < n
            and raw_lines[i].strip()
            and not disp_re.match(raw_lines[i].strip())
            and not bullet_re.match(raw_lines[i])
            and not enum_re.match(raw_lines[i])
        ):
            para_lines.append(raw_lines[i].strip())
            i += 1
        blocks.append(("para", " ".join(para_lines)))

    # Render blocks to LaTeX
    out: list[str] = []
    for b_idx, (btype, payload) in enumerate(blocks):
        is_last = b_idx == len(blocks) - 1
        if btype == "para":
            txt = str(payload)
            if is_proof and is_last:
                txt, _ = strip_trailing_qed_text(txt)
            out.append(md_inline_to_latex(txt))
        elif btype == "display":
            out.append(format_display_math(str(payload), add_qedhere=(is_proof and is_last)))
        elif btype in ("itemize", "enumerate"):
            items_list = payload  # type: ignore[assignment]
            env_opts = (
                "[leftmargin=1.6em,topsep=3pt,itemsep=2pt,parsep=1pt]"
                if btype == "itemize"
                else "[label=\\arabic*.,leftmargin=1.8em,topsep=3pt,itemsep=2pt,parsep=1pt]"
            )
            lines_out = [f"\\begin{{{btype}}}{env_opts}"]
            for it_idx, item_parts in enumerate(items_list):
                is_last_item = is_last and (it_idx == len(items_list) - 1)
                rendered_parts: list[str] = []
                for p_idx, (ptype, pval) in enumerate(item_parts):
                    is_last_part = is_last_item and (p_idx == len(item_parts) - 1)
                    if ptype == "text":
                        tval = pval
                        if is_proof and is_last_item:
                            tval, _ = strip_trailing_qed_text(tval)
                        conv = md_inline_to_latex(tval)
                        if is_proof and is_last_part:
                            conv += r" \qedhere"
                        rendered_parts.append(conv)
                    else:
                        rendered_parts.append(
                            format_display_math(pval, add_qedhere=(is_proof and is_last_part))
                        )
                lines_out.append("  \\item " + "\n  ".join(rendered_parts))
            lines_out.append(f"\\end{{{btype}}}")
            out.append("\n".join(lines_out))

    return "\n\n".join(out)


def build_module_tex(mod: ModuleSpec) -> str:
    """Generate complete standalone LaTeX source for one Lean 4 module."""
    num_lemmas = sum(1 for e in mod.entries if e.kind == "Lemma")
    num_thms = len(mod.entries) - num_lemmas
    if num_lemmas > 0:
        count_label = f"{len(mod.entries)} Machine-Checked Theorems \\& Lemmas ({num_thms} Theorems, {num_lemmas} Lemmas)"
    else:
        count_label = f"{len(mod.entries)} Machine-Checked Theorems \\& Lemmas"

    short_subtitle = f"Module {mod.index:02d}: {escape_plain_text(mod.name)} ({len(mod.entries)} Machine-Checked Theorems \\& Lemmas)"
    pdf_title = f"DRiPPI Caustics — Formal Proof Companion — Module {mod.index:02d}: {mod.name}"

    # Build summary table rows
    table_rows: list[str] = []
    for e in mod.entries:
        layer_str = (
            r"\textcolor{muted}{Layer 2 (Cond.)}"
            if e.is_conditional
            else r"Layer 1"
        )
        link = f"\\hyperlink{{thm:{e.global_num}}}{{{escape_code_identifier(e.full_name)}}}"
        table_rows.append(
            f"    {e.global_num} & {e.kind} & {link} & {layer_str} \\\\"
        )
    table_body = "\n".join(table_rows)

    # Notes callout boxes (if present in module header)
    notes_tex = ""
    for note in mod.notes_md:
        notes_tex += (
            "\n\\begin{notebox}\n"
            + md_inline_to_latex(note)
            + "\n\\end{notebox}\n"
        )

    # Theorem / Lemma sections
    entries_tex_list: list[str] = []
    for e in mod.entries:
        badge = (
            r"\hfill{\footnotesize\sffamily\textcolor{condcolor}{[Layer 2 $\cdot$ Conditional]}}"
            if e.is_conditional
            else r"\hfill{\footnotesize\sffamily\textcolor{verifiedcolor}{[Layer 1 $\cdot$ Exact Real/Measure]}}"
        )
        header_line = (
            f"\\hypertarget{{thm:{e.global_num}}}{{}}"
            f"{{\\bfseries\\color{{accent}}{e.kind} {e.global_num}.}} "
            f"{escape_code_identifier(e.full_name)}{badge}"
        )
        stmt_tex = md_blocks_to_latex(e.statement_md, is_proof=False)
        intuition_tex = md_inline_to_latex(e.intuition_md)
        proof_tex = md_blocks_to_latex(e.proof_md, is_proof=True)

        block = f"""
\\begin{{thmcard}}
{header_line}

\\vspace{{4pt}}
{stmt_tex}
\\end{{thmcard}}

\\noindent{{\\small\\textbf{{\\color{{muted}}Intuition.}} {intuition_tex}}}

\\begin{{proof}}
{proof_tex}
\\end{{proof}}
\\vspace{{6pt}}
"""
        entries_tex_list.append(block.strip())

    entries_tex = "\n\n".join(entries_tex_list)

    tex = f"""\\documentclass[10pt,letterpaper]{{article}}
\\usepackage[margin=1in,headheight=14pt,footskip=24pt]{{geometry}}
\\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\\usepackage{{newpxtext,newpxmath}}
\\usepackage[scaled=0.86]{{zi4}}
\\usepackage{{microtype}}
\\usepackage{{booktabs,array,tabularx}}
\\usepackage{{enumitem}}
\\usepackage{{xcolor}}
\\usepackage[most]{{tcolorbox}}
\\usepackage{{fancyhdr}}
\\usepackage{{lastpage}}
\\usepackage[
  colorlinks=true,
  linkcolor=accent,
  urlcolor=accent,
  citecolor=accent,
  pdftitle={{{pdf_title}}},
  pdfauthor={{Daniel Turchiano}},
  pdfsubject={{Lean 4 Formal Proof Companion for DRiPPI Caustics}},
  pdfcreator={{LaTeX / Tectonic}}
]{{hyperref}}

% Dignified academic color palette
\\definecolor{{accent}}{{HTML}}{{1E3A5F}}
\\definecolor{{tintbg}}{{HTML}}{{F6F8FA}}
\\definecolor{{notebg}}{{HTML}}{{FBF8F1}}
\\definecolor{{notebar}}{{HTML}}{{B07D2B}}
\\definecolor{{rulegray}}{{HTML}}{{D0D7DE}}
\\definecolor{{muted}}{{HTML}}{{57606A}}
\\definecolor{{verifiedcolor}}{{HTML}}{{1A6B41}}
\\definecolor{{condcolor}}{{HTML}}{{8A4B08}}

% Typography tuning
\\emergencystretch=1.8em
\\setlength{{\\parskip}}{{4pt}}
\\setlength{{\\parindent}}{{0pt}}
\\renewcommand{{\\qedsymbol}}{{$\\square$}}

% Breakable monospace identifier command (prevents Overfull \\hbox on long Lean names)
\\newcommand{{\\codeid}}[1]{{\\leavevmode\\textcolor{{accent!85!black}}{{\\ttfamily\\small #1}}}}

% Running header and footer
\\pagestyle{{fancy}}
\\fancyhf{{}}
\\fancyhead[L]{{\\footnotesize\\color{{muted}}DRiPPI Caustics --- Formal Proof Companion}}
\\fancyhead[R]{{\\footnotesize\\color{{muted}}Module {mod.index:02d}: {escape_plain_text(mod.name)}}}
\\fancyfoot[C]{{\\footnotesize\\color{{muted}}Page \\thepage\\ of \\pageref{{LastPage}}}}
\\renewcommand{{\\headrulewidth}}{{0.4pt}}
\\renewcommand{{\\headrule}}{{\\hbox to\\headwidth{{\\color{{rulegray}}\\leaders\\hrule height \\headrulewidth\\hfill}}}}
\\renewcommand{{\\footrulewidth}}{{0pt}}

\\fancypagestyle{{firstpage}}{{
  \\fancyhf{{}}
  \\fancyfoot[C]{{\\footnotesize\\color{{muted}}Page \\thepage\\ of \\pageref{{LastPage}}}}
  \\renewcommand{{\\headrulewidth}}{{0pt}}
  \\renewcommand{{\\footrulewidth}}{{0pt}}
}}

% Theorem / Lemma card with subtle left accent bar (kept intact on one page)
\\newtcolorbox{{thmcard}}{{
  enhanced,
  colback=tintbg,
  colframe=accent,
  boxrule=0pt,
  leftrule=2.5pt,
  arc=1pt,
  left=9pt,
  right=9pt,
  top=7pt,
  bottom=7pt,
  before skip=8pt,
  after skip=4pt
}}

% Overview / Note callout box
\\newtcolorbox{{notebox}}{{
  breakable,
  enhanced,
  colback=notebg,
  colframe=notebar,
  boxrule=0pt,
  leftrule=2.2pt,
  arc=1pt,
  left=8pt,
  right=8pt,
  top=6pt,
  bottom=6pt,
  before skip=6pt,
  after skip=8pt,
  fontupper=\\small
}}

% Proof environment spacing
\\makeatletter
\\renewenvironment{{proof}}[1][\\proofname]{{\\par
  \\pushQED{{\\qed}}%
  \\normalfont \\topsep4pt\\@plus2pt\\relax
  \\trivlist
  \\item[\\hskip\\labelsep\\itshape\\bfseries #1\\@addpunct{{.}}]\\ignorespaces
}}{{%
  \\popQED\\endtrivlist\\@endpefalse
}}
\\makeatother

\\begin{{document}}
\\thispagestyle{{firstpage}}

% --- Title Banner ---
{{\\color{{accent}}\\rule{{\\linewidth}}{{1.6pt}}}}
\\vspace{{6pt}}

\\begin{{raggedright}}
{{\\Large\\bfseries\\color{{accent}}DRiPPI Caustics --- Formal Proof Companion}} \\\\[3pt]
{{\\large\\bfseries {short_subtitle}}} \\\\[3pt]
{{\\small\\color{{muted}}{escape_plain_text(mod.group_num)} --- {escape_plain_text(mod.group_title)} \\quad$\\cdot$\\quad Section {escape_plain_text(mod.section_code)}}}
\\end{{raggedright}}

\\vspace{{6pt}}
\\begin{{tabularx}}{{\\linewidth}}{{@{{}}l >{{\\raggedright\\arraybackslash}}X@{{}}}}
  {{\\small\\bfseries\\color{{muted}}Author:}} & {{\\small Daniel Turchiano (\\texttt{{turchiad@gmail.com}})}} \\\\
  {{\\small\\bfseries\\color{{muted}}Companion to:}} & {{\\small\\emph{{DRiPPI Caustics: Finite-Variance Unbiased SDS Rendering via Parabolic Pre-Image Unfolding}}}} \\\\
  {{\\small\\bfseries\\color{{muted}}Lean 4 Source:}} & {{\\small {escape_code_identifier(f"proofs/DRiPPIProofs/{mod.name}.lean")} \\;({count_label})}} \\\\
  {{\\small\\bfseries\\color{{muted}}Verification:}} & {{\\small Lean 4 (\\texttt{{v4.36.0}}) + Mathlib (\\texttt{{v4.36.0}}) --- zero \\texttt{{sorry}}, zero custom axioms}}
\\end{{tabularx}}

\\vspace{{4pt}}
{{\\color{{rulegray}}\\rule{{\\linewidth}}{{0.6pt}}}}

% --- Module Overview ---
\\section*{{Module Overview}}
\\textbf{{Paper Connection:}} {md_inline_to_latex(mod.paper_connection_md)}

\\textbf{{Summary:}} {md_inline_to_latex(mod.overview_md)}
{notes_tex}

% --- Table of Declarations ---
\\section*{{Index of Verified Declarations}}
\\begin{{center}}
\\small
\\begin{{tabularx}}{{\\linewidth}}{{@{{}}r l >{{\\raggedright\\arraybackslash}}X l@{{}}}}
  \\toprule
  \\textbf{{\\#}} & \\textbf{{Kind}} & \\textbf{{Lean 4 Declaration}} & \\textbf{{Verification Layer}} \\\\
  \\midrule
{table_body}
  \\bottomrule
\\end{{tabularx}}
\\end{{center}}

\\vspace{{4pt}}
\\section*{{Formal Statements and Proofs}}

{entries_tex}

\\end{{document}}
"""
    return tex


def find_tectonic() -> Path:
    found = shutil.which("tectonic")
    if found:
        return Path(found)
    candidate = Path.home() / ".local" / "bin" / ("tectonic.exe" if os.name == "nt" else "tectonic")
    if candidate.is_file():
        return candidate
    raise FileNotFoundError("Could not locate `tectonic` binary on PATH or in ~/.local/bin/")


def analyze_tex_log(log_text: str) -> dict[str, list[str]]:
    """Inspect XeTeX/Tectonic log for Overfull hboxes, missing chars, and errors."""
    issues: dict[str, list[str]] = {
        "errors": [],
        "missing_chars": [],
        "overfull_hbox": [],
        "latex_warnings": [],
    }
    for line in log_text.splitlines():
        if line.startswith("! ") or "Undefined control sequence" in line:
            issues["errors"].append(line.strip())
        elif "Missing character:" in line:
            issues["missing_chars"].append(line.strip())
        elif "Overfull \\hbox" in line:
            issues["overfull_hbox"].append(line.strip())
        elif "LaTeX Warning:" in line and "Rerun" not in line and "Label(s) may have changed" not in line:
            issues["latex_warnings"].append(line.strip())
    return issues


def write_pdfs_readme(modules: list[ModuleSpec], page_counts: dict[str, int]) -> None:
    """Write a spotless index README.md inside proofs/pdfs/."""
    lines = [
        "# DRiPPI Caustics — Standalone Module Proof PDFs",
        "",
        "Individual, publication-grade supplementary proof PDFs — one standalone PDF per Lean 4 module — generated directly from [PROOFS_COMPANION.md](../PROOFS_COMPANION.md) in exact Appendix C (Table 5) order.",
        "",
        "All **108 theorems and supporting lemmas** across all 16 modules are machine-checked in Lean 4 (`v4.36.0`) + Mathlib (`v4.36.0`) with zero `sorry` and zero custom axioms.",
        "",
        "| # | PDF | Group | Lean 4 Source | Declarations | Pages |",
        "| :---: | :--- | :---: | :--- | :---: | :---: |",
    ]
    total_decls = 0
    total_pages = 0
    for mod in modules:
        p = page_counts.get(mod.pdf_filename, 0)
        total_decls += len(mod.entries)
        total_pages += p
        grp = mod.group_num.replace("Group ", "")
        lines.append(
            f"| {mod.index:02d} | [{mod.pdf_filename}]({mod.pdf_filename}) | **{grp}** | "
            f"[`{mod.name}.lean`](../DRiPPIProofs/{mod.name}.lean) | {len(mod.entries)} | {p} |"
        )
    lines.append(
        f"| **Total** | **16 standalone PDFs** | **I–III** | [`DRiPPIProofs.lean`](../DRiPPIProofs.lean) | **{total_decls}** | **{total_pages}** |"
    )
    lines.extend(
        [
            "",
            "## Rebuilding",
            "",
            "```bash",
            "python proofs/build_proof_pdfs.py",
            "```",
            "",
            "Requires `tectonic` (XeTeX) on `PATH` or in `~/.local/bin/`.",
            "",
        ]
    )
    (OUT_PDF_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile 16 standalone DRiPPI proof PDFs.")
    parser.add_argument(
        "--only",
        nargs="*",
        type=int,
        help="Optional 1-based module indices to compile (default: all 16).",
    )
    args = parser.parse_args()

    tectonic = find_tectonic()
    lean_kinds = load_lean_decl_kinds(LEAN_DIR)
    modules = parse_companion(COMPANION_MD, lean_kinds)
    OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)

    selected = [m for m in modules if (not args.only or m.index in args.only)]
    any_issue = False
    page_counts: dict[str, int] = {}

    try:
        import pymupdf  # type: ignore
    except ImportError:
        pymupdf = None

    with tempfile.TemporaryDirectory(prefix="drippi_proof_pdfs_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for mod in selected:
            stem = mod.pdf_filename[:-4]
            tex_path = tmp_dir / f"{stem}.tex"
            tex_src = build_module_tex(mod)
            tex_path.write_text(tex_src, encoding="utf-8")

            cmd = [
                str(tectonic),
                "--keep-logs",
                "--outdir",
                str(tmp_dir),
                str(tex_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                print(f"[FAIL] {mod.pdf_filename} (exit {proc.returncode})", file=sys.stderr)
                print(proc.stdout[-2000:], file=sys.stderr)
                print(proc.stderr[-2000:], file=sys.stderr)
                any_issue = True
                continue

            log_path = tmp_dir / f"{stem}.log"
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            issues = analyze_tex_log(log_text)

            built_pdf = tmp_dir / mod.pdf_filename
            dest_pdf = OUT_PDF_DIR / mod.pdf_filename
            shutil.copy2(built_pdf, dest_pdf)

            pages = 0
            if pymupdf is not None:
                with pymupdf.open(dest_pdf) as doc:
                    pages = len(doc)
            page_counts[mod.pdf_filename] = pages

            status = "OK"
            if any(issues.values()):
                status = "WARN"
                any_issue = True
            print(
                f"[{status}] {mod.pdf_filename:<34} decls={len(mod.entries):2d}  "
                f"pages={pages:2d}  size={dest_pdf.stat().st_size // 1024:3d} KiB  "
                f"err={len(issues['errors'])} miss={len(issues['missing_chars'])} "
                f"ovf={len(issues['overfull_hbox'])} warn={len(issues['latex_warnings'])}"
            )
            for k, vals in issues.items():
                for v in vals:
                    print(f"       {k}: {v}")

    # Only regenerate README when all 16 were built
    if not args.only:
        write_pdfs_readme(modules, page_counts)
        print(f"\nWrote index: {OUT_PDF_DIR / 'README.md'}")

    return 1 if any_issue else 0


if __name__ == "__main__":
    raise SystemExit(main())
