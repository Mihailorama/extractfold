"""GitHub #46: binary inputs must not be decoded as text before the LLM call."""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest

from extractfold.engines import LLMStructuredEngine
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


@pytest.mark.asyncio
@pytest.mark.parametrize("compress", [False, True])
async def test_pdf_is_parsed_locally_before_the_llm(tmp_path: Path, compress: bool) -> None:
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
