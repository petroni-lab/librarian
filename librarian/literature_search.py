"""Europe PMC literature search.

``search_scientific_literature_structured`` runs one Europe PMC REST query and
returns a list of paper dicts (title, abstract, authors, ids, full-text
availability, ...). It is a single plain ``requests`` call with a small retry
loop.

``LiteratureSource`` is the port ``LibrarianAgent`` searches and fetches full
texts through; ``EuropePmcSource`` is the default implementation built on the
plain functions in this module. An embedding application can pass its own
source (with a cache, a worker pool, ...) as
``LibrarianAgent(literature_source=...)``.

Full text: ``fetch_fulltext`` reads the article from the PMC Open Access bucket
on AWS first (public, no rate limit): its JATS, or, when that has no usable body
(an old scanned issue), its PDF converted to JATS by ``pdf_jats``. Europe PMC's
``fullTextXML`` serves the papers the bucket has no usable copy of.

An opt-in full-text cache that wraps any source lives in ``fulltext_cache``.

Supplementary material: ``fetch_supplementary_many`` downloads each paper's
supplementary document files (``SUPPLEMENTARY_EXTENSIONS``) from the PMC Open
Access bucket on AWS, which lists every file with its size, so figures, videos
and data files are never downloaded. Papers missing from the bucket (outside
PMC's open-access subset, preprints) fall back to Europe PMC's
supplementary-files ZIP, which is much slower and often fails. The agent asks
for it only when ``supplementary_stage`` is on, and only for the papers the
judge kept whose JATS declares supplementary material (``declares_supplementary``).
``fulltext_cache.CachedSource`` caches these outcomes too.
"""

import io
import logging
import threading
import time
import zipfile
import zlib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple
from urllib.parse import quote

import requests

from librarian.jats import _MIN_BODY_PARAGRAPHS, extract_fulltext_records
from librarian.pdf_jats import pdf_to_jats
from librarian.supplementary import extract_supplementary_records

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
# Europe PMC full-text fetch endpoint (PMC id -> JATS XML).
_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
# Europe PMC supplementary-files endpoint (PMC id -> ZIP of every supplementary
# file, plus the article's own figure images).
_SUPPLEMENTARY_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
)
# PMC Open Access subset on AWS (public, no credentials): one folder per article
# version, PMC123.1/, holding the JATS, PMC's own PDF/text renditions and every
# supplementary and figure file. https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/
_PMC_AWS_URL = "https://pmc-oa-opendata.s3.amazonaws.com/"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
# BioStudies mirrors Europe PMC's supplementary files, one study per PMC id
# (S-EPMC123), listed with their sizes and served one by one. It holds the
# supplements of NIH author manuscripts, whose PMC-bucket folder has only the
# article, and answers in well under a second where the ZIP takes a minute.
_BIOSTUDIES_STUDY_URL = "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC{number}"
_BIOSTUDIES_FILE_URL = "https://www.ebi.ac.uk/biostudies/files/S-EPMC{number}/{path}"
# Supplementary files kept: documents whose text can be extracted.
SUPPLEMENTARY_EXTENSIONS = (
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
)
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Statuses a retry will never fix: the document is absent or the id is malformed.
_PERMANENT_FULLTEXT_STATUSES = frozenset({400, 403, 404, 410})
# Europe PMC intermittently 404s documents that exist (a whole batch was seen
# doing it, every id serving 200 again minutes later), so a permanent status is
# confirmed by a second request before it is trusted. Paid once per absent paper.
_PERMANENT_CONFIRM_DELAY_S = 0.5
# Full-text fetches only wait on the network, so a fixed count independent of
# cores. One module-level pool shared by every sub-query thread: this is the
# total number of concurrent full-text requests Europe PMC sees, not a per-caller
# limit.
# This is the supported override (ablation and load-test scripts set it): assign
# librarian.literature_search._FULLTEXT_WORKERS before the first fetch, because
# the pool is built once, on first use, and keeps that size for the process.
_FULLTEXT_WORKERS = 8
_fulltext_pool: "ThreadPoolExecutor | None" = None
_fulltext_pool_lock = threading.Lock()
# Concurrent supplementary downloads, shared like the full-text pool. Smaller,
# because each paper can bring up to max_supplementary_bytes, not one XML.
_SUPPLEMENTARY_WORKERS = 4
# Wall-clock limit on one fallback ZIP download (requests' timeout is per read):
# Europe PMC streams these slowly enough to hold a worker for minutes.
_SUPPLEMENTARY_ZIP_DEADLINE_S = 60
# Bucket PDFs above this are not converted: download and pypdf time grow with size,
# and every search hit can need one.
_MAX_AWS_PDF_BYTES = 50 * 1024 * 1024
_supplementary_pool: "ThreadPoolExecutor | None" = None
_supplementary_pool_lock = threading.Lock()


def _parse_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one Europe PMC ``result`` record into the agent's paper dict."""
    epmc_id = result.get("id", "")
    epmc_source = result.get("source", "")

    # Full author names and per-author affiliations from the core authorList.
    author_full_names: List[str] = []
    authors_with_affiliations: List[Dict[str, str]] = []
    for author in result.get("authorList", {}).get("author", []):
        first = author.get("firstName", "").strip()
        last = author.get("lastName", "").strip()
        if first and last:
            full_name = f"{first} {last}"
        elif last:
            full_name = last
        else:
            full_name = author.get("fullName", "").strip()
        author_full_names.append(full_name)

        affil_list = author.get("authorAffiliationDetailsList", {}).get(
            "authorAffiliation", []
        )
        affiliation = affil_list[0].get("affiliation", "") if affil_list else ""
        authors_with_affiliations.append(
            {"name": full_name, "affiliation": affiliation}
        )

    # Full-text availability: Europe PMC exposes it via id/url lists, not a scalar.
    full_text_ids = result.get("fullTextIdList", {}).get("fullTextId", [])
    if isinstance(full_text_ids, str):
        full_text_ids = [full_text_ids]
    if not isinstance(full_text_ids, list):
        full_text_ids = []

    full_text_urls = result.get("fullTextUrlList", {}).get("fullTextUrl", [])
    if isinstance(full_text_urls, dict):
        full_text_urls = [full_text_urls]
    if not isinstance(full_text_urls, list):
        full_text_urls = []

    has_fulltext = bool(full_text_ids) or any(
        str(u.get("availabilityCode", "")).upper() == "OA"
        for u in full_text_urls
        if isinstance(u, dict)
    )

    url = ""
    if epmc_source and epmc_id:
        url = (
            "https://europepmc.org/article/"
            f"{quote(epmc_source, safe='')}/{quote(epmc_id, safe='')}"
        )

    return {
        "title": result.get("title", "No title"),
        "authors": result.get("authorString", "Unknown authors"),
        "authorFullNames": author_full_names,
        "authorsWithAffiliations": authors_with_affiliations,
        "epmcId": epmc_id,
        "epmcSource": epmc_source,
        "sourceCode": epmc_source,
        "pmid": result.get("pmid", ""),
        "pmcid": result.get("pmcid", ""),
        "doi": result.get("doi", ""),
        "source": "Europe PMC",
        "url": url,
        "abstract": result.get("abstractText", ""),
        "journal": result.get("journalInfo", {}).get("journal", {}).get("title", ""),
        "year": result.get("pubYear", ""),
        "isOpenAccess": result.get("isOpenAccess", "N") == "Y",
        "hasPDF": result.get("hasPDF", "N") == "Y",
        "inEPMC": result.get("inEPMC", "N") == "Y",
        "hasFreeFullText": has_fulltext,
        "fullTextIds": full_text_ids,
        "fullTextUrls": full_text_urls,
    }


class LiteratureSearchError(RuntimeError):
    """Europe PMC could not complete a search (network, HTTP or malformed response).

    Raised instead of returning ``[]`` so a caller can tell "the search broke"
    from "no literature found".
    """


def search_scientific_literature_structured(
    query: str, page_size: int = 100, synonym: bool = False
) -> List[Dict[str, Any]]:
    """Search Europe PMC and return up to ``page_size`` structured paper dicts.

    :param query: Europe PMC query string.
    :type query: str
    :param page_size: Maximum number of papers to return.
    :type page_size: int
    :param synonym: Ask Europe PMC to expand MeSH/UniProt synonyms (e.g.
        leukolysin and MMP25). Broadens recall; Europe PMC's default is off.
    :type synonym: bool
    :return: One paper dict per result; a missing abstract is ``""``.
    :rtype: List[Dict[str, Any]]
    :raises LiteratureSearchError: The request failed after retries, or the
        response could not be parsed.
    """
    params = {
        "query": query,
        "format": "json",
        "pageSize": page_size,
        "resultType": "core",
    }
    if synonym:
        # Europe PMC expects a lowercase string literal here.
        params["synonym"] = "true"

    max_attempts = 4
    for attempt in range(max_attempts):
        try:
            response = requests.get(_SEARCH_URL, params=params, timeout=60)
            response.raise_for_status()
            break
        except requests.exceptions.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status in _RETRYABLE_STATUS or isinstance(
                exc, requests.exceptions.ConnectionError
            )
            if attempt < max_attempts - 1 and retryable:
                logger.warning(
                    "Europe PMC search retry %d/%d for %r: %s",
                    attempt + 1,
                    max_attempts - 1,
                    query,
                    exc,
                )
                time.sleep(2**attempt)
                continue
            raise LiteratureSearchError(f"Europe PMC request failed: {exc}") from exc

    try:
        results = response.json().get("resultList", {}).get("result", [])
        return [_parse_result(r) for r in results]
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        # A malformed response is an upstream failure, not an empty result set.
        raise LiteratureSearchError(
            f"Europe PMC response could not be parsed: {exc}"
        ) from exc


@dataclass
class Fulltext:
    """One full-text fetch outcome: the JATS XML, or why it is missing."""

    pmcid: str
    xml: str = ""
    error: str = ""
    # Last, so a positional Fulltext(pmcid, xml, error) still lands in error.
    status: "int | None" = None
    # True when a ``CachedSource`` served this outcome instead of a request.
    from_cache: bool = False
    # True when ``xml`` was built from the article's PDF (``librarian.pdf_jats``)
    # by a source that converts PDFs, rather than served as JATS.
    from_pdf: bool = False

    @property
    def ok(self) -> bool:
        """True when the XML was retrieved (it may still be empty or unparseable)."""
        return not self.error

    @property
    def permanent(self) -> bool:
        """True when re-requesting this pmcid cannot change the outcome."""
        return self.status in _PERMANENT_FULLTEXT_STATUSES


def normalize_pmcid(pmcid: str) -> str:
    """Upper-case a PMC id and prefix bare digits, so one paper keys one way.

    :param pmcid: A PMC id in any of the forms Europe PMC hands out
        (``PMC123``, ``pmc123``, ``123``).
    :return: The canonical ``PMC123`` form, used for both the dict key and the URL.
    :rtype: str
    """
    normalized = str(pmcid).strip().upper()
    return f"PMC{normalized}" if normalized.isdigit() else normalized


def _attempt_fulltext(pmcid: str) -> Fulltext:
    """One GET for *pmcid*, with no retry.

    Unlike search, 429/5xx are not retried: the paper just stays abstract-only.
    With ``_FULLTEXT_WORKERS`` requests in flight rate limits are likelier, so
    if "full-text unavailable" logs show them, reuse the search retry loop here.
    """
    try:
        response = requests.get(_FULLTEXT_URL.format(pmcid=pmcid), timeout=30)
        # Without this a 404 page would come back as if it were the XML.
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        # Never an empty error: ok is "no error", so a message-less exception
        # would otherwise read as a successful fetch.
        return Fulltext(
            pmcid=pmcid, status=status, error=f"{status or type(exc).__name__}: {exc}"
        )
    return Fulltext(pmcid=pmcid, xml=response.text, status=response.status_code)


def _has_body(xml: str) -> bool:
    # True when the JATS yields a full body, not a scan's lone caption.
    _, body_count = extract_fulltext_records(xml)
    return body_count >= _MIN_BODY_PARAGRAPHS


def _aws_fulltext(pmcid: str) -> "Fulltext | None":
    """The article's JATS from the PMC bucket, else its PDF converted to JATS.

    None when the bucket has no copy with a usable body or a request fails, so
    Europe PMC is asked instead.
    """
    # The PMC Open Access bucket only holds PMC articles (never preprints, PPR...).
    if not pmcid.startswith("PMC"):
        return None
    try:
        keys = _list_pmc_folder(pmcid)
        if not keys:
            return None
        # One folder per article version: read the latest.
        version = max(
            {key.split("/", 1)[0] for key in keys},
            key=lambda v: int(v.rsplit(".", 1)[1]),
        )
        xml_key = f"{version}/{version}.xml"
        if xml_key in keys:
            response = requests.get(_PMC_AWS_URL + xml_key, timeout=30)
            response.raise_for_status()
            # S3 serves it as binary/octet-stream, so requests cannot guess the charset.
            xml = response.content.decode("utf-8")
            if _has_body(xml):
                return Fulltext(pmcid=pmcid, xml=xml, status=response.status_code)
        pdf_key = f"{version}/{version}.pdf"
        if keys.get(pdf_key, _MAX_AWS_PDF_BYTES + 1) > _MAX_AWS_PDF_BYTES:
            return None
        response = requests.get(_PMC_AWS_URL + pdf_key, timeout=60)
        response.raise_for_status()
    except (requests.exceptions.RequestException, ValueError) as exc:
        logger.info("AWS full text unavailable pmcid=%s (%s)", pmcid, exc)
        return None
    try:
        jats = pdf_to_jats(response.content)
    except Exception as exc:  # pypdf can raise outside PyPdfError on broken PDFs
        logger.info("AWS PDF unreadable pmcid=%s (%s)", pmcid, exc)
        return None
    if jats is None or not _has_body(jats):
        return None
    return Fulltext(pmcid=pmcid, xml=jats, status=response.status_code, from_pdf=True)


def fetch_fulltext(pmcid: str) -> Fulltext:
    """Fetch the JATS full text for one PMC id: from the PMC bucket, else Europe PMC.

    The bucket's JATS is used when it has a usable body, else the bucket's PDF
    converted to JATS (``_aws_fulltext``); otherwise Europe PMC's
    ``fullTextXML``. A failed Europe PMC request is returned as a ``Fulltext``
    with ``error`` set rather than raised, so one missing full text only leaves
    its paper abstract-only. A permanent status (404, ...) is re-requested once
    before it is trusted, because Europe PMC sometimes 404s documents that exist.

    :param pmcid: A PMC id in any form (see ``normalize_pmcid``).
    :return: The XML, or the error that replaced it.
    :rtype: Fulltext
    """
    pmcid = normalize_pmcid(pmcid)
    from_aws = _aws_fulltext(pmcid)
    if from_aws is not None:
        return from_aws
    result = _attempt_fulltext(pmcid)
    if not result.ok and result.permanent:
        time.sleep(_PERMANENT_CONFIRM_DELAY_S)
        result = _attempt_fulltext(pmcid)
    return result


def _get_fulltext_pool() -> ThreadPoolExecutor:
    """The shared full-text fetch pool, created on first use."""
    global _fulltext_pool
    if _fulltext_pool is None:
        with _fulltext_pool_lock:
            if _fulltext_pool is None:
                _fulltext_pool = ThreadPoolExecutor(
                    max_workers=_FULLTEXT_WORKERS, thread_name_prefix="epmc-ft"
                )
    return _fulltext_pool


def fetch_fulltext_many(pmcids: Iterable[str]) -> Dict[str, Fulltext]:
    """Fetch several full texts concurrently, keyed by normalised PMC id.

    Blank ids are dropped and repeats are fetched once. All callers share
    ``_FULLTEXT_WORKERS`` slots, so the sub-query fan-out cannot multiply into a
    burst against Europe PMC.

    :param pmcids: PMC ids in any form; blanks are dropped.
    :type pmcids: Iterable[str]
    :return: One ``Fulltext`` per distinct id, successes and failures alike.
    :rtype: Dict[str, Fulltext]
    """
    unique = list(
        dict.fromkeys(normalize_pmcid(p) for p in pmcids if str(p or "").strip())
    )
    return {r.pmcid: r for r in _get_fulltext_pool().map(fetch_fulltext, unique)}


def declares_supplementary(xml: str) -> bool:
    """True when a JATS document lists any supplementary material.

    A cheap text check, used to skip the ZIP request for the (many) papers
    that have nothing to download.
    """
    return "<supplementary-material" in xml or "<inline-supplementary-material" in xml


class SupplementaryTooLarge(ValueError):
    """A supplementary ZIP over the size cap: re-downloading cannot change that."""


def fetch_supplementary(
    pmcid: str, max_bytes: int, failed: Optional[List[str]] = None
) -> Dict[str, bytes]:
    """Download one paper's supplementary document files.

    Only files ending in ``SUPPLEMENTARY_EXTENSIONS`` are kept, keyed by their
    base filename, and only while their combined size stays within
    ``max_bytes``. Served from the PMC Open Access bucket on AWS; when the
    bucket has no supplementary document, from BioStudies; and from Europe
    PMC's supplementary-files ZIP only when neither the bucket (no folder) nor
    BioStudies has a copy.

    :param pmcid: A PMC id in any form (see ``normalize_pmcid``).
    :param max_bytes: Size cap for the files kept (and for the fallback ZIP).
    :param failed: If given, receives the names of listed files whose own
        download failed; the others are still returned.
    :return: Document files by filename (empty when there are none).
    :rtype: Dict[str, bytes]
    :raises requests.exceptions.RequestException: on a failed request.
    :raises SupplementaryTooLarge: when the fallback ZIP exceeds ``max_bytes``.
    :raises ValueError: when a listing or the fallback ZIP is unreadable.
    """
    pmcid = normalize_pmcid(pmcid)
    failed = failed if failed is not None else []
    aws_listed = _list_supplementary_aws(pmcid)
    aws_failed: List[str] = []
    files = _download_listed(aws_listed or [], max_bytes, aws_failed)
    # A bucket folder without documents (an author manuscript's) is not an answer;
    # one whose documents failed to download is, and is retried, not cached.
    if files or aws_failed:
        failed.extend(aws_failed)
        return files
    biostudies_listed = _list_supplementary_biostudies(pmcid)
    if biostudies_listed is not None:
        return _download_listed(biostudies_listed, max_bytes, failed)
    # A folder with only figures or archives is already complete on AWS; skip the slow ZIP.
    return {} if aws_listed is not None else _fetch_supplementary_zip(pmcid, max_bytes)


def list_supplementary(pmcid: str) -> List[Tuple[str, str, int]]:
    """Every supplementary file of one paper, of any type, without downloading it.

    The same sources as ``fetch_supplementary``, in the same order: the PMC
    Open Access bucket on AWS (its latest article version, without PMC's own
    renditions of the article), then BioStudies when the bucket has no
    supplementary document. Figures, videos, archives and data files are
    listed too, so a reader that handles them can download what it needs.

    :param pmcid: A PMC id in any form (see ``normalize_pmcid``).
    :return: ``(file name, download URL, size in bytes)`` per file; empty when
        neither source lists any.
    :rtype: List[Tuple[str, str, int]]
    :raises requests.exceptions.RequestException: on a failed request.
    :raises ValueError: when a listing is unreadable.
    """
    pmcid = normalize_pmcid(pmcid)
    aws_listed = _list_supplementary_aws(pmcid) or []
    if any(name.lower().endswith(SUPPLEMENTARY_EXTENSIONS) for name, _, _ in aws_listed):
        return aws_listed
    return _list_supplementary_biostudies(pmcid) or aws_listed


def _list_pmc_folder(pmcid: str) -> Dict[str, int]:
    """Every object key under *pmcid*'s folders in the PMC bucket, with its size.

    Follows ``NextContinuationToken`` until the listing is complete, so the
    latest version and every file are seen however many pages they span.
    """
    params = {"list-type": "2", "prefix": f"{pmcid}."}
    sizes: Dict[str, int] = {}
    while True:
        response = requests.get(_PMC_AWS_URL, params=params, timeout=30)
        response.raise_for_status()
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise ValueError(f"unreadable PMC bucket listing: {exc}") from exc
        for item in root.findall("s3:Contents", _S3_NS):
            key = item.findtext("s3:Key", namespaces=_S3_NS)
            sizes[key] = int(item.findtext("s3:Size", namespaces=_S3_NS))
        if root.findtext("s3:IsTruncated", namespaces=_S3_NS) != "true":
            return sizes
        token = root.findtext("s3:NextContinuationToken", namespaces=_S3_NS)
        if not token:
            raise ValueError(
                "PMC bucket listing truncated without a continuation token"
            )
        params = {**params, "continuation-token": token}


def _list_supplementary_aws(pmcid: str) -> "List[Tuple[str, str, int]] | None":
    """The PMC bucket's ``(name, url, size)`` files for *pmcid*, or None if it has no copy.

    Only the latest article version, and never PMC's own renditions of the
    article (``PMC123.1.pdf``, ``.xml``, ``.txt``). The sizes let a caller
    apply a byte budget before downloading anything.
    """
    sizes = _list_pmc_folder(pmcid)
    if not sizes:
        return None
    # One folder per article version: read the latest.
    version = max(
        {key.split("/", 1)[0] for key in sizes}, key=lambda v: int(v.rsplit(".", 1)[1])
    )
    listed = []
    for key, size in sorted(sizes.items()):
        folder, _, name = key.partition("/")
        if folder != version or name.startswith(f"{version}."):
            continue
        listed.append((name, _PMC_AWS_URL + quote(key), size))
    return listed


def _list_supplementary_biostudies(
    pmcid: str,
) -> "List[Tuple[str, str, int]] | None":
    """BioStudies' ``(name, url, size)`` files for *pmcid*, or None if it has no study."""
    number = pmcid.removeprefix("PMC")
    response = requests.get(_BIOSTUDIES_STUDY_URL.format(number=number), timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    try:
        entries = response.json()["section"].get("files") or []
        listed = [
            (
                entry["path"],
                _BIOSTUDIES_FILE_URL.format(number=number, path=quote(entry["path"])),
                int(entry["size"]),
            )
            for entry in entries
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"unreadable BioStudies study: {exc}") from exc
    return listed


def _download_listed(
    listed: List[Tuple[str, str, int]], max_bytes: int, failed: List[str]
) -> Dict[str, bytes]:
    """Download the listed ``(name, url, size)`` documents while within ``max_bytes``.

    Files that are not documents (figures, videos) are never fetched; a listed
    file whose own download fails (a 404 after the listing, a timeout) is added
    to *failed* and skipped: it says nothing about the paper's other files.
    """
    files: Dict[str, bytes] = {}
    kept = 0
    for name, url, size in listed:
        if (
            not name.lower().endswith(SUPPLEMENTARY_EXTENSIONS)
            or kept + size > max_bytes
        ):
            continue
        try:
            file_response = requests.get(url, timeout=120)
            file_response.raise_for_status()
        except requests.exceptions.RequestException:
            failed.append(name)
            continue
        files[name] = file_response.content
        kept += size
    return files


def _fetch_supplementary_zip(pmcid: str, max_bytes: int) -> Dict[str, bytes]:
    """Supplementary document files from Europe PMC's supplementary-files ZIP.

    A ZIP larger than ``max_bytes`` is abandoned mid-download, and entries are
    kept only while their combined uncompressed size stays within ``max_bytes``,
    so one huge supplement cannot stall or exhaust a run. A download still going
    after ``_SUPPLEMENTARY_ZIP_DEADLINE_S`` is abandoned as a transient failure.
    """
    deadline = time.monotonic() + _SUPPLEMENTARY_ZIP_DEADLINE_S
    with requests.get(
        _SUPPLEMENTARY_URL.format(pmcid=pmcid), timeout=120, stream=True
    ) as response:
        response.raise_for_status()
        declared = int(response.headers.get("Content-Length") or 0)
        if declared > max_bytes:
            raise SupplementaryTooLarge(
                f"supplementary ZIP is {declared} bytes (cap {max_bytes})"
            )
        buffer = io.BytesIO()
        for chunk in response.iter_content(chunk_size=1 << 16):
            buffer.write(chunk)
            if buffer.tell() > max_bytes:
                raise SupplementaryTooLarge(
                    f"supplementary ZIP exceeds cap of {max_bytes} bytes"
                )
            if time.monotonic() > deadline:
                raise requests.exceptions.Timeout(
                    f"supplementary ZIP took over {_SUPPLEMENTARY_ZIP_DEADLINE_S}s"
                )
    files: Dict[str, bytes] = {}
    # Uncompressed bytes kept so far: a tiny ZIP can expand far past max_bytes.
    kept = 0
    try:
        with zipfile.ZipFile(buffer) as archive:
            for info in archive.infolist():
                name = info.filename.rsplit("/", 1)[-1]
                if info.is_dir() or not name.lower().endswith(SUPPLEMENTARY_EXTENSIONS):
                    continue
                if kept + info.file_size > max_bytes:
                    continue
                files[name] = archive.read(info)
                kept += info.file_size
    # A corrupt or unsupported member (bad CRC, truncated, encrypted) fails only
    # this paper's supplement, never the run.
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        NotImplementedError,
        RuntimeError,
    ) as exc:
        raise ValueError(f"unreadable supplementary ZIP: {exc}") from exc
    return files


@dataclass(frozen=True)
class SupplementaryOptions:
    """Everything that decides which supplementary records a paper yields.

    It is also the validity of a cached outcome: ``fulltext_cache`` stores it
    beside the records, and an entry made under other options is a miss.
    """

    max_bytes: int
    max_records: int


@dataclass
class Supplementary:
    """One paper's supplementary outcome: its extracted records, or why they are missing.

    ``records`` are ``supplementary.extract_supplementary_records`` output,
    labelled by file name (the agent adds the JATS captions). ``ok`` with no
    records is a real answer: no readable document (only figures, videos, ...).
    ``failed`` names files that were listed but could not be downloaded or read
    (a parser error, a missing converter): the outcome is still usable, but
    incomplete, so it is not cached.
    """

    pmcid: str
    records: List[Dict[str, str]] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    error: str = ""
    status: "int | None" = None
    # The ZIP was over the size cap: permanent for that cap, whatever the status.
    too_large: bool = False
    # True when a ``CachedSource`` served this outcome instead of a request.
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        """True when the files were downloaded (they may hold no documents)."""
        return not self.error

    @property
    def permanent(self) -> bool:
        """True when re-requesting this pmcid cannot change the outcome."""
        return self.too_large or self.status in _PERMANENT_FULLTEXT_STATUSES


def _attempt_supplementary(pmcid: str, options: SupplementaryOptions) -> Supplementary:
    """One supplementary download and extraction for *pmcid*, no retry; never raises."""
    failed: List[str] = []
    try:
        files = fetch_supplementary(pmcid, options.max_bytes, failed)
    except SupplementaryTooLarge as exc:
        return Supplementary(pmcid=pmcid, error=str(exc), too_large=True)
    except (requests.exceptions.RequestException, ValueError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return Supplementary(
            pmcid=pmcid, status=status, error=f"{status or type(exc).__name__}: {exc}"
        )
    records = extract_supplementary_records(files, {}, options.max_records, failed)
    return Supplementary(pmcid=pmcid, records=records, failed=failed, status=200)


def fetch_supplementary_outcome(
    pmcid: str, options: SupplementaryOptions
) -> Supplementary:
    """Supplementary records for one PMC id, confirming a permanent failure.

    Like ``fetch_fulltext``: a failure comes back as a ``Supplementary`` with
    ``error`` set instead of raising, and a permanent HTTP status is
    re-requested once before it is trusted.

    :param pmcid: A PMC id in any form (see ``normalize_pmcid``).
    :param options: Size budget and record cap.
    :return: The extracted records, or the error that replaced them.
    :rtype: Supplementary
    """
    pmcid = normalize_pmcid(pmcid)
    result = _attempt_supplementary(pmcid, options)
    if not result.ok and result.status in _PERMANENT_FULLTEXT_STATUSES:
        time.sleep(_PERMANENT_CONFIRM_DELAY_S)
        result = _attempt_supplementary(pmcid, options)
    return result


def _get_supplementary_pool() -> ThreadPoolExecutor:
    """The shared supplementary download pool, created on first use."""
    global _supplementary_pool
    if _supplementary_pool is None:
        with _supplementary_pool_lock:
            if _supplementary_pool is None:
                _supplementary_pool = ThreadPoolExecutor(
                    max_workers=_SUPPLEMENTARY_WORKERS, thread_name_prefix="epmc-supp"
                )
    return _supplementary_pool


def fetch_supplementary_many(
    pmcids: Iterable[str], options: SupplementaryOptions
) -> Dict[str, Supplementary]:
    """Supplementary records for several papers, fetched concurrently, by PMC id.

    Blank ids are dropped and repeats are fetched once. All callers share
    ``_SUPPLEMENTARY_WORKERS`` slots.

    :param pmcids: PMC ids in any form; blanks are dropped.
    :type pmcids: Iterable[str]
    :param options: Size budget, record cap and PDF extractor.
    :type options: SupplementaryOptions
    :return: One ``Supplementary`` per distinct id, successes and failures alike.
    :rtype: Dict[str, Supplementary]
    """
    unique = list(
        dict.fromkeys(normalize_pmcid(p) for p in pmcids if str(p or "").strip())
    )
    pool = _get_supplementary_pool()
    return {
        r.pmcid: r
        for r in pool.map(lambda p: fetch_supplementary_outcome(p, options), unique)
    }


class LiteratureSource(Protocol):
    """What ``LibrarianAgent`` needs from a literature backend.

    ``search`` returns up to ``page_size`` paper dicts in the shape
    ``_parse_result`` builds. The agent reads ``inEPMC``, ``hasFreeFullText``,
    ``fullTextIds``, ``pmcid``, ``pmid``, ``epmcId``,
    ``epmcSource``/``sourceCode``, ``doi``, ``title``, ``authors``,
    ``journal``, ``year``, ``url``, ``abstract`` and
    ``authorsWithAffiliations``. It must raise on failure, never return ``[]``
    for an outage: the agent lets the exception fail the run, so a caller can
    tell "the search broke" from "no literature found"; raise
    ``LiteratureSearchError`` for that.

    ``fetch_fulltext_many`` is called once per sub-query with one id per paper,
    already normalised (``normalize_pmcid``), or ``""`` for a paper that is not
    open access. Drop the blanks and return one entry per distinct remaining
    id, keyed by that id. The agent only reads each value's ``ok``, ``xml``
    and ``error``, so any object with those attributes will do.

    ``fetch_supplementary_many(pmcids, options)`` returns one
    ``Supplementary`` per id, the same way. ``load_runtime_config()`` enables
    ``supplementary_stage`` by default, so a custom source that wants Stage
    3b/3c to read supplementary files should implement it; sources that omit
    it (directly or behind ``CachedSource``) are skipped without failing the
    run.
    """

    def search(self, query: str, page_size: int) -> List[Dict[str, Any]]:
        """Run one literature query; return its paper dicts."""
        ...

    def fetch_fulltext_many(self, pmcids: Iterable[str]) -> Dict[str, Fulltext]:
        """Fetch the full texts for a batch of PMC ids."""
        ...


class EuropePmcSource:
    """Default source: plain Europe PMC REST calls, no cache."""

    def search(self, query: str, page_size: int) -> List[Dict[str, Any]]:
        """Search Europe PMC (see ``search_scientific_literature_structured``)."""
        return search_scientific_literature_structured(query, page_size=page_size)

    def fetch_fulltext_many(self, pmcids: Iterable[str]) -> Dict[str, Fulltext]:
        """Fetch full texts concurrently (see ``fetch_fulltext_many``)."""
        return fetch_fulltext_many(pmcids)

    def fetch_supplementary_many(
        self, pmcids: Iterable[str], options: SupplementaryOptions
    ) -> Dict[str, Supplementary]:
        """Fetch supplementary records concurrently (see ``fetch_supplementary_many``)."""
        return fetch_supplementary_many(pmcids, options)


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "Telomere shortening in aging"
    print(f"Searching Europe PMC for: {q!r}")
    hits = search_scientific_literature_structured(q, page_size=5)
    print(f"Found {len(hits)} results:")
    for i, hit in enumerate(hits, 1):
        print(f"{i}. {hit['title']} ({hit['year']}) - PMID: {hit['pmid']}")
