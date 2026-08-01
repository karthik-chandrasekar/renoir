"""Repo -> token serialization with block-span bookkeeping.

Key design points (pre-declared in the README):
  * Deterministic spans: every segment is tokenized separately and
    concatenated, so canvas spans are exact by construction (no BPE merges
    across segment boundaries).
  * Canvas + pad slack: each target block occupies a canvas of
    len(block_tokens) + slack positions; the model learns to emit <|pad|>
    after content, which is how variable-length repairs are expressible in a
    fixed-canvas masked-diffusion decode. Pads are stripped at splice time.
  * Two layouts: "diffusion" (canvases in place, bidirectional attention)
    and "ar" (holes in context, block contents regenerated at the tail in
    topological order — PSM-style infilling, the honest AR baseline).
  * Truncation ladder: full files -> signature view for non-target files ->
    drop distant non-target files (config + files of targets + covering
    tests are always kept).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..synrepo.graph import CONTRACT_EDGES, RepoGraph

FILE_ORDER = ["config.py", "helpers.py", "util.py", "models.py",
              "service.py", "serializer.py"]


# --------------------------------------------------------------- tokenizers

class SimpleByteTokenizer:
    """Offline byte-level tokenizer (256 bytes + specials). For unit tests and
    ultra-cheap smoke runs; real runs use the SmolLM2 BPE via HFTokenizer."""

    def __init__(self):
        self.mask_id = 256
        self.pad_id = 257
        self.bos_id = 258
        self.vocab_size = 259

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: list[int]) -> str:
        bs = bytes(i for i in ids if 0 <= i < 256)
        return bs.decode("utf-8", errors="replace")

    @property
    def name(self) -> str:
        return "byte"


class HFTokenizer:
    """Wraps a HuggingFace tokenizer; adds <|mask|>/<|pad|> specials."""

    def __init__(self, name_or_path: str = "HuggingFaceTB/SmolLM2-135M"):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        added = self.tok.add_special_tokens(
            {"additional_special_tokens": ["<|mask|>", "<|renoirpad|>"]})
        self.mask_id = self.tok.convert_tokens_to_ids("<|mask|>")
        self.pad_id = self.tok.convert_tokens_to_ids("<|renoirpad|>")
        self.bos_id = self.tok.bos_token_id or self.tok.eos_token_id
        self.vocab_size = len(self.tok)
        self.n_added = added

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    @property
    def name(self) -> str:
        return "smollm2"


def get_tokenizer(kind: str):
    if kind == "byte":
        return SimpleByteTokenizer()
    return HFTokenizer(kind if "/" in kind else "HuggingFaceTB/SmolLM2-135M")


# ------------------------------------------------------------------- config

@dataclass
class SerializeConfig:
    max_len: int = 1536
    canvas_slack_frac: float = 0.25
    canvas_slack_min: int = 8
    canvas_slack_max: int = 64
    include_tests: bool = True
    include_failure_text: bool = False   # arms act through masks only (default)
    gate_distance: int = 1               # graph-gate radius for B-sem attention


@dataclass
class TaskEncoding:
    input_ids: list[int]
    block_spans: dict[str, tuple[int, int]]     # node_id -> [start, end) canvas
    content_lens: dict[str, int]                # tokens of real content per block
    target_ids: list[str]
    context_files: list[str]
    layout: str                                  # diffusion | ar
    ar_prompt_len: int = 0                       # layout == "ar": suffix start
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------ serialization

def _sig_view(graph: RepoGraph, path: str) -> str:
    """Signature-only rendering of a file (def lines + const lines)."""
    lines = []
    for n in sorted((n for n in graph.nodes.values() if n.file == path),
                    key=lambda n: n.lineno):
        if n.kind == "const":
            lines.append(n.source.splitlines()[0])
        elif n.kind in ("function", "method", "test"):
            first = n.source.splitlines()[0]
            indent = "    " if n.kind == "method" else ""
            lines.append(f"{indent}{first} ...")
        elif n.kind == "class":
            lines.append(f"class {n.name}: ...")
    return "\n".join(lines) + "\n"


def _ordered_files(graph: RepoGraph) -> list[str]:
    known = [f for f in FILE_ORDER if f in graph.files]
    tests = sorted(f for f in graph.files if f.startswith("tests/"))
    other = sorted(f for f in graph.files
                   if f not in known and not f.startswith("tests/"))
    return known + other + tests


def _canvas_len(n_content: int, cfg: SerializeConfig, slack: int | None = None) -> int:
    if slack is None:
        slack = min(cfg.canvas_slack_max,
                    max(cfg.canvas_slack_min, int(cfg.canvas_slack_frac * n_content)))
    return n_content + slack


def topo_order(graph: RepoGraph, node_ids: list[str]) -> list[str]:
    """Callee-first order among the given nodes (CALLS edges), stable."""
    ids = set(node_ids)
    deps = {i: {b for a, b, t in graph.edges
                if a == i and t == "CALLS" and b in ids} for i in ids}
    out, done = [], set()

    def visit(i):
        if i in done:
            return
        done.add(i)
        for d in sorted(deps[i]):
            visit(d)
        out.append(i)
    for i in sorted(ids):
        visit(i)
    return out


def serialize_task(graph: RepoGraph, files: dict[str, str], target_ids: list[str],
                   tokenizer, cfg: SerializeConfig, layout: str = "diffusion",
                   slack_override: dict[str, int] | None = None,
                   failure_text: str | None = None) -> TaskEncoding | None:
    """Build the token sequence + canvas spans. Returns None if it cannot fit."""
    targets = set(target_ids)
    target_files = {graph.nodes[t].file for t in targets}
    covering_tests = set()
    for t in targets:
        for tf in graph.tests_covering(t):
            covering_tests.add(graph.nodes[tf].file)

    def build(mode: str) -> tuple[list[tuple[str, str | None]], list[str]] | None:
        """mode: full | sig | drop  -> list of (text, block_id|None) chunks."""
        chunks: list[tuple[str, str | None]] = []
        used_files: list[str] = []
        header = "# <task: repair>\n" if failure_text is not None \
            else "# <task: reconstruct>\n"
        chunks.append((header, None))
        if failure_text and cfg.include_failure_text:
            chunks.append((f"# <failure>\n{failure_text}\n", None))
        for path in _ordered_files(graph):
            is_test = path.startswith("tests/")
            if is_test and not cfg.include_tests:
                continue
            relevant = (path in target_files or path == "config.py"
                        or path in covering_tests)
            if mode == "drop" and not relevant:
                continue
            chunks.append((f"# <file: {path}>\n", None))
            used_files.append(path)
            if mode in ("sig", "drop") and path not in target_files:
                chunks.append((_sig_view(graph, path), None))
                continue
            for seg in graph.file_segments(path):
                if seg.kind == "block" and seg.node_id in targets:
                    chunks.append((f"# <block: {seg.node_id}>\n", None))
                    chunks.append((seg.text + "\n", seg.node_id))
                else:
                    chunks.append((seg.text + "\n", None))
        return chunks, used_files

    for mode in ("full", "sig", "drop"):
        chunks, used_files = build(mode)
        ids: list[int] = [tokenizer.bos_id]
        spans: dict[str, tuple[int, int]] = {}
        content_lens: dict[str, int] = {}
        blocks_tokens: dict[str, list[int]] = {}
        ok = True
        if layout == "ar":
            # context with holes, then tail canvases in topo order
            for text, bid in chunks:
                if bid is None:
                    ids.extend(tokenizer.encode(text))
                else:
                    ids.extend(tokenizer.encode("# <to-implement>\n"))
                    blocks_tokens[bid] = tokenizer.encode(text)
            prompt_len_probe = len(ids)
            order = topo_order(graph, list(targets))
            for bid in order:
                ids.extend(tokenizer.encode(f"# <regenerate: {bid}>\n"))
                toks = blocks_tokens[bid]
                start = len(ids)
                slack = (slack_override or {}).get(bid)
                C = _canvas_len(len(toks), cfg, slack)
                ids.extend(toks + [tokenizer.pad_id] * (C - len(toks)))
                spans[bid] = (start, start + C)
                content_lens[bid] = len(toks)
            ar_prompt_len = prompt_len_probe
        else:
            ar_prompt_len = 0
            for text, bid in chunks:
                toks = tokenizer.encode(text)
                if bid is None:
                    ids.extend(toks)
                else:
                    start = len(ids)
                    slack = (slack_override or {}).get(bid)
                    C = _canvas_len(len(toks), cfg, slack)
                    ids.extend(toks + [tokenizer.pad_id] * (C - len(toks)))
                    spans[bid] = (start, start + C)
                    content_lens[bid] = len(toks)
        if len(ids) <= cfg.max_len and all(t in spans for t in targets):
            # graph-gated neighbor sets among target blocks (for B-sem
            # attention), frozen into the encoding so batches are graph-free
            nbrs = {}
            tlist = sorted(targets)
            for a in tlist:
                allowed = [a]
                for b in tlist:
                    if b != a and graph.distance(
                            a, b, CONTRACT_EDGES,
                            max_d=cfg.gate_distance + 1) <= cfg.gate_distance:
                        allowed.append(b)
                nbrs[a] = sorted(allowed)
            return TaskEncoding(input_ids=ids, block_spans=spans,
                                content_lens=content_lens,
                                target_ids=sorted(targets),
                                context_files=used_files, layout=layout,
                                ar_prompt_len=ar_prompt_len,
                                meta={"trunc_mode": mode, "nbrs": nbrs})
        ok = False
    return None


def fixed_windows(spans: dict[str, tuple[int, int]], window: int = 128,
                  ) -> dict[str, tuple[int, int]]:
    """B-fix: re-tile the union of canvas spans into fixed-size windows."""
    out: dict[str, tuple[int, int]] = {}
    w = 0
    for bid in sorted(spans, key=lambda b: spans[b][0]):
        s, e = spans[bid]
        cur = s
        while cur < e:
            out[f"win{w}"] = (cur, min(cur + window, e))
            cur += window
            w += 1
    return out


def splice_block(graph: RepoGraph, files: dict[str, str], node_id: str,
                 decoded_text: str) -> dict[str, str]:
    """Write decoded block text back into the repo at the node's line span."""
    text = decoded_text.rstrip("\n")
    if not text.strip():
        text = "pass"
    return graph.replace_node_source(files, node_id, text)


def decode_canvas(tokenizer, ids: list[int]) -> str:
    """Strip pads/masks and decode canvas tokens to text."""
    keep = [i for i in ids if i not in (tokenizer.pad_id, tokenizer.mask_id,
                                        tokenizer.bos_id)]
    return tokenizer.decode(keep)
