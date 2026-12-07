"""Schema-first structured data extraction for documents."""

from __future__ import annotations

from extractfold.canonical import canonical_extract
from extractfold.chunking import (
    TextChunk,
    chunk_budget,
    chunk_document,
    chunk_json_array,
    chunk_rows,
    chunk_sections,
    chunk_text,
)
from extractfold.codegen import extract_tables_with_code
from extractfold.discovery import classify_document, propose_schema, shared_context
from extractfold.engines.base import (
    BatchExtractionResult,
    ExtractionCapabilities,
    ExtractionEngine,
    ExtractionResult,
    ExtractionRouter,
    SchemaValidationResult,
    load_schema,
    validate_data,
)
from extractfold.entities import extract_entities
from extractfold.gaps import reread_gaps
from extractfold.parsing import parse_llm_json
from extractfold.prescan import PreScan, prescan
from extractfold.provenance import align_provenance, build_source_catalog
from extractfold.quality import check_rows
from extractfold.rules import check_rules, suggest_rules
from extractfold.schema import SchemaConversionResult, infer_schema, template_to_schema
from extractfold.tables import extract_tables, tables_schema
from extractfold.text import extract_rows_chunked

__version__ = "0.6.0"

__all__ = [
    "BatchExtractionResult",
    "ExtractionCapabilities",
    "ExtractionEngine",
    "ExtractionResult",
    "ExtractionRouter",
    "PreScan",
    "SchemaConversionResult",
    "SchemaValidationResult",
    "TextChunk",
    "__version__",
    "align_provenance",
    "build_source_catalog",
    "canonical_extract",
    "check_rows",
    "check_rules",
    "chunk_budget",
    "chunk_document",
    "chunk_json_array",
    "chunk_rows",
    "chunk_sections",
    "chunk_text",
    "classify_document",
    "extract_entities",
    "extract_rows_chunked",
    "extract_tables",
    "extract_tables_with_code",
    "infer_schema",
    "load_schema",
    "parse_llm_json",
    "prescan",
    "propose_schema",
    "reread_gaps",
    "shared_context",
    "suggest_rules",
    "tables_schema",
    "template_to_schema",
    "validate_data",
]
