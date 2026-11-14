"""Fetching real sources: web articles and research papers.

Nothing in the offline core imports this package. It uses only the standard
library; two optional extras improve it when installed:

- ``trafilatura`` (``pip install lineage[web]``): better article text.
- ``pypdf`` (``pip install lineage[pdf]``): full text of open-access PDFs.

``WebCorpus`` fills the same structure as the local ``Corpus`` on demand, so
the tracer, judges and drift checks work unchanged on fetched sources.
"""

from .cache import Cache
from .corpus import WebCorpus
from .http import FetchError, HttpClient, Response

__all__ = ["Cache", "FetchError", "HttpClient", "Response", "WebCorpus"]
