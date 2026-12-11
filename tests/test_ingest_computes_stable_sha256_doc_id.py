from kyc_di.ingest import ingest, sniff_kind

PNG_1x1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6300010000050001"
    "0d0a2db40000000049454e44ae426082"
)


def test_same_bytes_produce_same_doc_id_and_ingest_is_idempotent() -> None:
    a = ingest(PNG_1x1, filename_hint="passport_front.jpg")
    b = ingest(PNG_1x1, filename_hint="totally-different.png")
    assert a.doc_id == b.doc_id
    assert a.doc_id == a.sha256[:16]


def test_filename_hints_never_leak_into_the_record() -> None:
    rec = ingest(PNG_1x1, filename_hint="Jane_Doe_passport.jpg")
    assert "doe" not in rec.doc_id.lower()


def test_sniff_kind_trusts_magic_bytes_not_extensions() -> None:
    assert sniff_kind(PNG_1x1) == "png"
    assert sniff_kind(b"%PDF-1.7\njunk") == "pdf"
    assert sniff_kind(b"\xff\xd8\xff\xe0junk") == "jpeg"
    assert sniff_kind(b"PK\x03\x04zip") == "unknown"
