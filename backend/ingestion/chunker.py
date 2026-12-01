"""Structure-aware chunking: keep whole sections when they fit, else split along their own hierarchy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from backend.ingestion.models import Block, Chunk, Section, SplitLevel
from backend.settings import get_ingestion_settings, use_hf_token

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")


@lru_cache(maxsize=4)
def get_tokenizer(name: str) -> Tokenizer:
    """Load the tokenizer of Hugging Face repo `name`, cached in HF_CACHE_DIR."""
    settings = get_ingestion_settings()
    use_hf_token(settings)
    path = hf_hub_download(repo_id=name, filename="tokenizer.json", cache_dir=settings.hf_cache_dir)
    tok = Tokenizer.from_file(path)
    # Truncation would cap counts and hide exactly the oversized chunks we look for.
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str, name: str) -> int:
    """Number of tokens model `name` will see for `text`, special tokens included."""
    return len(get_tokenizer(name).encode(text, add_special_tokens=True).ids)


@dataclass
class _Atom:
    """A piece the packer never cuts."""

    body: str
    pages: list[int]
    section: Section | None = None  # set when the atom is a whole subsection


def _render(s: Section, with_title: bool) -> str:
    parts = [s.title] if with_title else []
    parts += [b.text for b in s.blocks]
    parts += [_render(c, with_title=True) for c in s.children]
    return "\n\n".join(parts)


def _pages(s: Section) -> list[int]:
    return [b.page for sec in s.walk() for b in sec.blocks] or [s.page]


class Chunker:
    """Sizes are re-ranker tokens (the budget); every chunk must also fit the embedding model."""

    def __init__(
        self, max_tokens: int, min_tokens: int, overlap_tokens: int,
        budget_tokenizer: str, embed_tokenizer: str, embed_max_tokens: int,
    ) -> None:
        self.max, self.min, self.overlap = max_tokens, min_tokens, overlap_tokens
        self.budget_tok, self.embed_tok, self.embed_max = budget_tokenizer, embed_tokenizer, embed_max_tokens

    def chunk(self, root: Section) -> list[Chunk]:
        chunks = [c for chapter in root.children for c in self._section(chapter)]
        too_big = [c for c in chunks if count_tokens(c.text, self.embed_tok) > self.embed_max]
        if too_big:
            raise ValueError(f"{len(too_big)} chunks exceed the embedding limit")
        return chunks

    # --- sizing ------------------------------------------------------------------

    @staticmethod
    def _text(path: tuple[str, ...], body: str) -> str:
        return f"{' > '.join(path)}\n\n{body}"

    def _tokens(self, path: tuple[str, ...], body: str) -> int:
        return count_tokens(self._text(path, body), self.budget_tok)

    def _fits(self, path: tuple[str, ...], body: str, limit: int | None = None) -> bool:
        text = self._text(path, body)
        return (count_tokens(text, self.budget_tok) <= (limit or self.max)
                and count_tokens(text, self.embed_tok) <= self.embed_max)

    def _make(self, path, body, pages, level: SplitLevel, origin) -> Chunk:
        text = self._text(path, body)
        return Chunk(text, path, min(pages), max(pages), level, count_tokens(text, self.budget_tok), origin)

    # --- hierarchy -----------------------------------------------------------------

    def _section(self, s: Section) -> list[Chunk]:
        body = _render(s, with_title=False)
        if self._fits(s.path, body):
            return [self._make(s.path, body, _pages(s), "section", s.path)]
        return self._split_section(s)

    def _split_section(self, s: Section) -> list[Chunk]:
        """Too big as a whole: split at subheadings; own text first."""
        chunks: list[Chunk] = []
        atoms: list[_Atom] = []

        def flush() -> None:
            chunks.extend(self._pack(atoms, s.path, "subheading", s.path, sep="\n\n"))
            atoms.clear()

        if s.blocks:
            own = "\n\n".join(b.text for b in s.blocks)
            if self._fits(s.path, own):
                atoms.append(_Atom(own, [b.page for b in s.blocks]))
            else:
                chunks.extend(self._split_blocks(s))
        for child in s.children:
            body = _render(child, with_title=True)
            if self._fits(s.path, body):
                atoms.append(_Atom(body, _pages(child), child))
            else:
                flush()
                chunks.extend(self._section(child))
        flush()
        return chunks

    def _split_blocks(self, s: Section) -> list[Chunk]:
        """Own text too big: split between blocks; a block that alone is too big goes finer."""
        chunks: list[Chunk] = []
        atoms: list[_Atom] = []
        for b in s.blocks:
            if self._fits(s.path, b.text):
                atoms.append(_Atom(b.text, [b.page]))
                continue
            chunks.extend(self._pack(atoms, s.path, "block", s.path, sep="\n\n"))
            atoms = []
            chunks.extend(self._split_block(s, b))
        chunks.extend(self._pack(atoms, s.path, "block", s.path, sep="\n\n"))
        return chunks

    def _split_block(self, s: Section, b: Block) -> list[Chunk]:
        """Lists and tables split between items (header repeated); prose between sentences."""
        if len(b.parts) > 1:
            items = [f"- {p}" if b.kind == "list" else p for p in b.parts]
            prefix = f"{b.header}\n" if b.header else ""
            if all(self._fits(s.path, prefix + i) for i in items):
                atoms = [_Atom(i, [b.page]) for i in items]
                return self._pack(atoms, s.path, "item", s.path, sep="\n", prefix=prefix)
        return self._split_text(s.path, b.text, b.page)

    def _split_text(self, path, text: str, page: int) -> list[Chunk]:
        sentences = [x for x in _SENTENCE_END.split(text) if x.strip()]
        if all(self._fits(path, x) for x in sentences):
            atoms = [_Atom(x, [page]) for x in sentences]
            return self._pack(atoms, path, "sentence", path, sep=" ", overlap=True)
        return self._window(path, text, page)

    def _window(self, path, text: str, page: int) -> list[Chunk]:
        """Last resort: fixed token windows with overlap."""
        enc = get_tokenizer(self.budget_tok).encode(text, add_special_tokens=False)
        budget = self.max - self._tokens(path, "") - 2
        step = max(1, budget - self.overlap)
        chunks = []
        for start in range(0, len(enc.ids), step):
            span = enc.offsets[start : start + budget]
            chunks.append(self._make(path, text[span[0][0] : span[-1][1]], [page], "window", path))
            if start + budget >= len(enc.ids):
                break
        return chunks

    # --- packing -------------------------------------------------------------------

    def _pack(self, atoms, path, level: SplitLevel, origin, sep: str, prefix: str = "", overlap: bool = False):
        """Join consecutive atoms into evenly sized groups under the limit, then merge undersized ones."""
        if not atoms:
            return []

        def body(group: list[_Atom]) -> str:
            return prefix + sep.join(a.body for a in group)

        def greedy(limit: int) -> list[list[_Atom]]:
            groups = [[atoms[0]]]
            for atom in atoms[1:]:
                if self._fits(path, body(groups[-1] + [atom]), limit):
                    groups[-1].append(atom)
                    continue
                carry = groups[-1][-1]
                if overlap and count_tokens(carry.body, self.budget_tok) <= self.overlap and self._fits(path, body([carry, atom])):
                    groups.append([carry, atom])
                else:
                    groups.append([atom])
            return groups

        groups = greedy(self.max)
        if len(groups) > 1:
            # Greedy fills early groups and leaves a small tail; aim for equal sizes instead.
            target = min(self.max, int(self._tokens(path, body(atoms)) / len(groups) * 1.15))
            balanced = greedy(target)
            if len(balanced) == len(groups):
                groups = balanced

        if not overlap:
            merged: list[list[_Atom]] = []
            for g in groups:
                small = merged and min(self._tokens(path, body(merged[-1])), self._tokens(path, body(g))) < self.min
                if small and self._fits(path, body(merged[-1] + g)):
                    merged[-1] = merged[-1] + g
                else:
                    merged.append(g)
            groups = merged

        chunks = []
        for g in groups:
            if len(g) == 1 and g[0].section is not None:  # one whole subsection: use its own path
                sec = g[0].section
                chunks.append(self._make(sec.path, _render(sec, False), g[0].pages, "section", sec.path))
            else:
                pages = [p for a in g for p in a.pages]
                chunks.append(self._make(path, body(g), pages, level, origin))
        return chunks


def chunk_document(root: Section) -> list[Chunk]:
    s = get_ingestion_settings()
    return Chunker(
        s.max_chunk_tokens, s.min_chunk_tokens, s.overlap_tokens,
        budget_tokenizer=s.rerank_model, embed_tokenizer=s.embedding_model, embed_max_tokens=s.embedding_max_tokens,
    ).chunk(root)
