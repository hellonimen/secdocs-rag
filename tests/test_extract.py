import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from secrag.extract import (
    RawFinding,
    SecurityFinding,
    extract_file,
    extract_text,
    normalise_cwe,
    normalise_severity,
    offline_extract,
    postprocess,
    validate,
)
from secrag.ingest import load_docs, read_pdf_pages

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "extraction"
GOOD = dict(
    title="Reflected XSS", severity="high", cwe_id="CWE-79", affected_component="Search page",
    summary="The q parameter is echoed without escaping.", remediation="Escape output by context.",
)


# --- schema ----------------------------------------------------------------------------

def test_schema_accepts_valid_finding():
    assert SecurityFinding(**GOOD).severity.value == "high"


@pytest.mark.parametrize("field,value", [("severity", "extreme"), ("cwe_id", "CWE-XSS"), ("cwe_id", "79")])
def test_schema_rejects_bad_values(field, value):
    with pytest.raises(ValidationError):
        SecurityFinding(**{**GOOD, field: value})


def test_schema_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        SecurityFinding(**GOOD, cvss_vector="AV:N")


# --- post-processing and validation errors ---------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [("High", "high"), ("Moderate", "medium"), ("Important", "high"), ("Informational", "low"),
     ("CVSS v3.1 base score: 9.1", "critical"), ("7.5", "high"), ("4.0", "medium"), (None, None)],
)
def test_severity_normalisation(raw, expected):
    assert normalise_severity(raw) == expected


def test_unknown_severity_word_is_kept_so_validation_flags_it():
    assert normalise_severity("Spicy") == "Spicy"


@pytest.mark.parametrize(
    "raw,expected",
    [("CWE-79", "CWE-79"), ("CWE 1427", "CWE-1427"), ("cwe_89 (SQL Injection)", "CWE-89"), ("CWE-XSS", "CWE-XSS")],
)
def test_cwe_normalisation(raw, expected):
    assert normalise_cwe(raw) == expected


def test_invalid_field_is_nulled_and_reported():
    valid, fields, errors = validate(postprocess({**GOOD, "cwe_id": "CWE-XSS"}))
    assert not valid and fields["cwe_id"] is None
    assert len(errors) == 1 and errors[0].startswith("cwe_id") and "CWE-XSS" in errors[0]
    assert fields["title"] == "Reflected XSS"  # the good fields are kept


def test_missing_required_field_is_reported():
    valid, fields, errors = validate(postprocess({**GOOD, "severity": None}))
    assert not valid and errors == ["severity: missing (the document does not state it)"]


def test_title_advisory_prefix_removed():
    assert postprocess({**GOOD, "title": "Advisory: Reflected XSS"})["title"] == "Reflected XSS"


# --- offline extractor on the samples --------------------------------------------------

@pytest.mark.parametrize("expected_path", sorted(SAMPLES.glob("*.expected.json")), ids=lambda p: p.name)
def test_offline_extractor_validity_matches_expected(expected_path):
    exp = json.loads(expected_path.read_text(encoding="utf-8"))
    result = extract_file(SAMPLES / exp["source"], structured_llm=None)
    assert result.mode == "offline"
    assert result.valid == exp["expected_valid"]
    assert sorted(e.split(":")[0] for e in result.errors) == sorted(exp["expected_error_fields"])
    for field in ("severity", "cwe_id"):
        assert result.fields[field] == exp["fields"][field]


def test_offline_extractor_reads_labels_and_sections():
    raw = offline_extract("# Bug\nSeverity: Critical\nCWE: CWE-89\nComponent: Login API\n"
                          "## Summary\nInput is concatenated into SQL.\n## Fix\nUse parameterised queries.")
    assert raw.severity == "Critical" and raw.cwe_id == "CWE-89" and raw.affected_component == "Login API"
    assert raw.summary == "Input is concatenated into SQL." and raw.remediation == "Use parameterised queries."


# --- LLM path (stubbed, no API key) ---------------------------------------------------

class StubStructuredLLM:
    """Stands in for llm.with_structured_output(RawFinding)."""

    def __init__(self, result):
        self.result, self.messages = result, None

    def invoke(self, messages):
        self.messages = messages
        return self.result


def test_llm_path_output_is_postprocessed_and_validated():
    stub = StubStructuredLLM(RawFinding(title="SSRF in webhooks", severity="Important", cwe_id="cwe 918",
                                        affected_component="Webhook tester",
                                        summary="Fetches any URL including metadata.",
                                        remediation="Block private address ranges."))
    result = extract_text("doc text", structured_llm=stub)
    assert result.mode == "llm" and result.valid
    assert result.fields["severity"] == "high" and result.fields["cwe_id"] == "CWE-918"
    assert "untrusted data" in stub.messages[0][1]  # the document is fenced as data


def test_llm_hallucinated_severity_word_is_flagged():
    stub = StubStructuredLLM(RawFinding(**{**GOOD, "severity": "Catastrophic"}))
    result = extract_text("doc", structured_llm=stub)
    assert not result.valid and result.errors[0].startswith("severity")


# --- PDF loader ------------------------------------------------------------------------

def test_pdf_text_is_extracted():
    pages = read_pdf_pages(SAMPLES / "07-csrf-settings.pdf")
    assert len(pages) == 1 and "CWE-352" in pages[0] and "SameSite=Lax" in pages[0]


def test_load_docs_includes_pdf_chunks(tmp_path):
    (tmp_path / "a.md").write_text("# A\n## S\nMarkdown note.\n")
    (tmp_path / "b.pdf").write_bytes((SAMPLES / "07-csrf-settings.pdf").read_bytes())
    chunks = load_docs(tmp_path)
    assert {c.source for c in chunks} == {"a.md", "b.pdf"}
    assert any("CSRF token" in c.text and c.heading == "b - page 1" for c in chunks if c.source == "b.pdf")


# --- /extract endpoint -----------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    from secrag.api import app

    return TestClient(app)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_extract_endpoint_with_text(client):
    text = (SAMPLES / "01-reflected-xss.md").read_text(encoding="utf-8")
    r = client.post("/extract", data={"text": text})
    body = r.json()
    assert r.status_code == 200 and body["valid"] and body["fields"]["cwe_id"] == "CWE-79"


def test_extract_endpoint_with_pdf_upload(client):
    with open(SAMPLES / "07-csrf-settings.pdf", "rb") as f:
        r = client.post("/extract", files={"file": ("advisory.pdf", f, "application/pdf")})
    body = r.json()
    assert r.status_code == 200 and body["source"] == "advisory.pdf"
    assert body["fields"]["severity"] == "medium" and body["fields"]["cwe_id"] == "CWE-352"


def test_extract_endpoint_returns_validation_errors(client):
    text = (SAMPLES / "06-bad-cwe-edge.md").read_text(encoding="utf-8")
    body = client.post("/extract", data={"text": text}).json()
    assert body["valid"] is False and body["errors"][0].startswith("cwe_id")


def test_extract_endpoint_rejects_empty_and_bad_types(client):
    assert client.post("/extract", data={"text": "  "}).status_code == 422
    r = client.post("/extract", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
