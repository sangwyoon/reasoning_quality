import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Runner directories on sys.path for every test file, so each file passes when run alone.
for _path in (ROOT, ROOT / "additional_experiments" / "benchmarks",
              ROOT / "additional_experiments" / "semantic_and_structural"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


import re as _re

import pytest as _pytest

# Test stand-in for a model tokenizer: tokens are up to four non-space characters with their
# leading whitespace (like "Ġword" pieces), so token masking differs visibly from word masking.
FAKE_TOKEN_PATTERN = _re.compile(r"\s*\S{1,4}|\s+")


def fake_trace_tokenizer(name="fake-chunk4"):
    import trace_masking

    def encode(text):
        spans = [m.span() for m in FAKE_TOKEN_PATTERN.finditer(text)]
        return list(range(len(spans))), spans
    return trace_masking.TraceTokenizer(kind="fake", name=name, sha256="0" * 64, encode=encode)


@_pytest.fixture(autouse=True)
def _fake_mask_tokenizer(request, monkeypatch):
    """Runners default to --mask_unit token; without a served model the tokenizer is the fake
    above. Tests that call a runner's or the protocol's measurement functions without main()
    (which builds the masking spec) mask with that fake token spec. Tests marked
    ``real_mask_tokenizer`` get neither substitute."""
    if request.node.get_closest_marker("real_mask_tokenizer"):
        return
    import trace_masking
    monkeypatch.setattr(trace_masking, "load_trace_tokenizer",
                        lambda model, provider, source=None, server_check=True: fake_trace_tokenizer())
    default = trace_masking.MaskSpec("token", fake_trace_tokenizer())
    require = trace_masking.require_spec
    monkeypatch.setattr(trace_masking, "require_spec", lambda spec: require(default if spec is None else spec))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_mask_tokenizer: use the real masking tokenizer loaders")
