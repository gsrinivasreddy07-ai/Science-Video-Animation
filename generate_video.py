import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
import requests

try:
    from scholarly import scholarly
    HAS_SCHOLARLY = True
except ImportError:
    HAS_SCHOLARLY = False


def _normalize_title(title: str) -> str:
    """Normalize titles for deduplication across PubMed and Google Scholar."""
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def fetch_pubmed_reviews(
    topic: str,
    max_results: int = 5,
    email: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Search PubMed for review articles via NCBI E-utilities and extract metadata/abstracts."""
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    search_params = {
        "db": "pubmed",
        "term": f'({topic}) AND "review"[Publication Type]',
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }
    if email:
        search_params["email"] = email
    if api_key:
        search_params["api_key"] = api_key

    search_resp = requests.get(f"{base_url}/esearch.fcgi", params=search_params, timeout=15)
    search_resp.raise_for_status()
    pmids: List[str] = search_resp.json().get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return []

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
    }
    if email:
        fetch_params["email"] = email
    if api_key:
        fetch_params["api_key"] = api_key

    fetch_resp = requests.get(f"{base_url}/efetch.fcgi", params=fetch_params, timeout=20)
    fetch_resp.raise_for_status()

    root = ET.fromstring(fetch_resp.content)
    articles: List[Dict[str, str]] = []

    for article_el in root.findall(".//PubmedArticle"):
        pmid = article_el.findtext(".//MedlineCitation/PMID", default="").strip()
        title_el = article_el.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else "Untitled"

        authors = []
        for author_el in article_el.findall(".//AuthorList/Author"):
            last = author_el.findtext("LastName", default="").strip()
            fore = author_el.findtext("ForeName", default="").strip()
            name = f"{fore} {last}".strip()
            if name:
                authors.append(name)

        journal = article_el.findtext(".//Journal/Title", default="Unknown Journal").strip()
        year = (
            article_el.findtext(".//Journal/JournalIssue/PubDate/Year")
            or article_el.findtext(".//Journal/JournalIssue/PubDate/MedlineDate")
            or "Unknown Year"
        ).strip()

        abstract_parts: List[str] = []
        for ab_el in article_el.findall(".//Abstract/AbstractText"):
            label = ab_el.attrib.get("Label")
            text = "".join(ab_el.itertext()).strip()
            if text:
                abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = "\n".join(abstract_parts) if abstract_parts else "No abstract available."

        articles.append({
            "source_db": "PubMed",
            "id": pmid,
            "title": title,
            "authors": ", ".join(authors) if authors else "Unknown Authors",
            "venue": journal,
            "year": year,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
            "abstract": abstract,
        })

    return articles


def fetch_scholar_reviews(
    topic: str,
    max_results: int = 5,
) -> List[Dict[str, str]]:
    """Search Google Scholar for review articles using the 'scholarly' package."""
    if not HAS_SCHOLARLY:
        return []

    query = f"{topic} review"
    articles: List[Dict[str, str]] = []

    try:
        search_iter = scholarly.search_pubs(query)
        for _ in range(max_results):
            pub = next(search_iter, None)
            if not pub:
                break
            bib = pub.get("bib", {})
            title = bib.get("title", "Untitled").strip()
            authors_raw = bib.get("author", [])
            authors = ", ".join(authors_raw) if isinstance(authors_raw, list) else str(authors_raw)
            venue = str(bib.get("venue", "Unknown Venue")).strip()
            year = str(bib.get("pub_year", "Unknown Year")).strip()
            abstract = str(bib.get("abstract", "No abstract available.")).strip()
            url = pub.get("pub_url") or pub.get("eprint_url") or ""

            articles.append({
                "source_db": "Google Scholar",
                "id": "",
                "title": title,
                "authors": authors or "Unknown Authors",
                "venue": venue,
                "year": year,
                "url": url,
                "abstract": abstract,
            })
    except Exception as exc:
        print(f"[Warning] Google Scholar lookup failed or was rate-limited: {exc}")

    return articles


def fetch_reviews_for_gemini(
    topic: str,
    pubmed_max: int = 5,
    scholar_max: int = 5,
    email: Optional[str] = None,
    ncbi_api_key: Optional[str] = None,
    target_duration_minutes: int = 5,
) -> Dict[str, object]:
    """Search both PubMed and Google Scholar, deduplicate, and build Gemini prompt."""
    pubmed_articles = fetch_pubmed_reviews(
        topic=topic,
        max_results=pubmed_max,
        email=email,
        api_key=ncbi_api_key,
    )
    scholar_articles = fetch_scholar_reviews(
        topic=topic,
        max_results=scholar_max,
    )

    seen_titles = set()
    combined: List[Dict[str, str]] = []
    for art in pubmed_articles + scholar_articles:
        key = _normalize_title(art["title"])
        if key and key in seen_titles:
            continue
        if key:
            seen_titles.add(key)
        combined.append(art)

    if not combined:
        return {
            "topic": topic,
            "pubmed_count": 0,
            "scholar_count": 0,
            "articles": [],
            "gemini_prompt": f"No review articles were found on PubMed or Google Scholar for: {topic}.",
        }

    sources_block: List[str] = []
    for idx, art in enumerate(combined, start=1):
        id_line = f"PMID: {art['id']} | " if art["id"] else ""
        sources_block.append(
            f"Source {idx} [{art['source_db']}]: {art['title']} ({art['venue']}, {art['year']})\n"
            f"Authors: {art['authors']}\n"
            f"{id_line}URL: {art['url'] or 'N/A'}\n"
            f"Abstract/Snippet:\n{art['abstract']}\n"
        )

    gemini_prompt = (
        f"You are an engaging science communicator. Using ONLY the review article "
        f"abstracts and snippets below from PubMed and Google Scholar, draft a "
        f"{target_duration_minutes}-minute video script about: {topic}.\n\n"
        f"Requirements:\n"
        f"- Start with a strong hook.\n"
        f"- Break the script into Hook, Key Findings, Practical Takeaways, and Outro.\n"
        f"- Include [VISUAL CUE] suggestions for B-roll or graphics.\n"
        f"- Cite source numbers accurately (e.g., Source 1) for factual claims.\n"
        f"- Do not invent findings not supported by the provided sources.\n\n"
        f"--- COMBINED REVIEW SOURCES ---\n"
        + "\n".join(sources_block)
    )

    return {
        "topic": topic,
        "pubmed_count": len(pubmed_articles),
        "scholar_count": len(scholar_articles),
        "articles": combined,
        "gemini_prompt": gemini_prompt,
    }


if __name__ == "__main__":
    result = fetch_reviews_for_gemini(
        topic="hair follicle biology",
        pubmed_max=3,
        scholar_max=3,
        target_duration_minutes=5,
    )
    print(f"PubMed: {result['pubmed_count']} | Scholar: {result['scholar_count']}")
    print(result["gemini_prompt"])
