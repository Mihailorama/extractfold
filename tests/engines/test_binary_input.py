"""GitHub #46: binary inputs must not be decoded as text before the LLM call."""

from __future__ import annotations

import socket
import zlib
from pathlib import Path

import pytest

from extractfold.engines import LLMStructuredEngine, _common
from extractfold.engines._common import read_document_text
from tests.engines.helpers import INVOICE_SCHEMA

INV, TOTAL = "INV-7Q4K-9318", "8472.63"


def _pdf(compress: bool) -> bytes:
    stream = f"BT /F1 14 Tf 72 720 Td (Invoice ID: {INV}) Tj 0 -24 Td (Total: {TOTAL}) Tj ET"
    data, extra = stream.encode(), b""
    if compress:
        data, extra = zlib.compress(data), b" /Filter /FlateDecode"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d%s >>\nstream\n" % (len(data), extra) + data + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    return bytes(out)


def test_read_document_text_refuses_binary(tmp_path: Path) -> None:
    path = tmp_path / "invoice.pdf"
    path.write_bytes(_pdf(compress=True))
    with pytest.raises(ValueError, match="not a text file"):
        read_document_text(str(path))


@pytest.fixture
def offline_local_only(monkeypatch):
    """No outbound connection, and docfold's all-engines router must not be touched."""

    real_connect = socket.socket.connect

    def refuse(sock, address):
        # asyncio on Windows connects a loopback socketpair; anything else is outbound.
        host = address[0] if isinstance(address, tuple) else address
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError(f"outbound connection attempted: {address!r}")
        return real_connect(sock, address)

    def no_discovery():
        raise AssertionError("default path must not use docfold's all-engines router")

    import docfold.cli

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(docfold.cli, "_build_router", no_discovery)
    # docfold's own env override must not reach a remote engine either.
    monkeypatch.setenv("ENGINE_DEFAULT", "mistral_ocr")


@pytest.mark.asyncio
@pytest.mark.parametrize("compress", [False, True])
async def test_pdf_is_parsed_locally_before_the_llm(
    tmp_path: Path, compress: bool, offline_local_only
) -> None:
    pytest.importorskip("fitz")
    path = tmp_path / "invoice.pdf"
    path.write_bytes(_pdf(compress))
    sent: list[str] = []

    def provider_call(**kwargs):
        sent.append(kwargs["text"])
        return {"invoice_id": INV, "total": float(TOTAL)}

    engine = LLMStructuredEngine(model="m", provider_call=provider_call)
    await engine.extract(str(path), INVOICE_SCHEMA)

    assert INV in sent[0] and TOTAL in sent[0]
    assert "%PDF" not in sent[0]


@pytest.mark.asyncio
async def test_unsupported_binary_fails_clearly(tmp_path: Path, offline_local_only) -> None:
    path = tmp_path / "scan.xyz"
    path.write_bytes(b"\x00\x01binary")
    with pytest.raises(ValueError, match="No local parser for .xyz"):
        await _common.read_document(str(path))


@pytest.mark.asyncio
async def test_missing_local_parser_fails_clearly(
    tmp_path: Path, monkeypatch, offline_local_only
) -> None:
    path = tmp_path / "invoice.pdf"
    path.write_bytes(_pdf(compress=True))

    def missing():
        raise ImportError("No module named 'fitz'")

    monkeypatch.setitem(_common._LOCAL_PARSERS, "pdf", (missing, "PyMuPDFEngine", "pymupdf"))
    with pytest.raises(ImportError, match=r'pip install "docfold\[pymupdf\]"'):
        await _common.read_document(str(path))


def test_local_parser_map_is_fixed() -> None:
    engines = {cls for _, cls, _ in _common._LOCAL_PARSERS.values()}
    assert engines == {"PyMuPDFEngine", "MarkItDownEngine", "TesseractEngine"}
