"""Citation and lineage metadata for each chunk, as stored in the vector store."""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import asdict, dataclass

from backend.ingestion.models import Chunk

# Fixed namespace so the same source + location always yields the same UUID.
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "iphone-guide-rag.ingestion")


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str  # Qdrant point id
    text: str
    source: str
    page_start: int
    page_end: int
    section: str
    section_path: str
    heading_level: int
    chunk_index: int
    split_level: str
    part: int
    total_parts: int
    parent_id: str
    token_count: int

    def metadata(self) -> dict:
        """Payload fields stored next to the vector (everything except id and text)."""
        data = asdict(self)
        del data["chunk_id"], data["text"]
        return data


def _uuid(*parts: object) -> str:
    return str(uuid.uuid5(NAMESPACE, "|".join(map(str, parts))))


def build_records(chunks: list[Chunk], source: str) -> list[ChunkRecord]:
    """Number the pieces of each split section and derive deterministic ids."""
    totals = Counter(c.origin_path for c in chunks)
    seen: Counter = Counter()
    records = []
    for index, c in enumerate(chunks):
        seen[c.origin_path] += 1
        origin = " > ".join(c.origin_path)
        records.append(
            ChunkRecord(
                # Location-based, not content-based: re-ingesting overwrites the same points.
                chunk_id=_uuid(source, origin, seen[c.origin_path]),
                text=c.text,
                source=source,
                page_start=c.page_start,
                page_end=c.page_end,
                section=c.section_path[-1],
                section_path=" > ".join(c.section_path),
                heading_level=len(c.section_path),
                chunk_index=index,
                split_level=c.split_level,
                part=seen[c.origin_path],
                total_parts=totals[c.origin_path],
                parent_id=_uuid(source, origin),
                token_count=c.token_count,
            )
        )
    if len({r.chunk_id for r in records}) != len(records):
        raise ValueError("duplicate chunk ids: two sections share the same path")
    return records
