from urllib.parse import urlsplit


def _source_url(item):
    if isinstance(item, str):
        value = item
    elif isinstance(item, dict):
        source = item.get("source")
        value = item.get("url") or (source.get("url") if isinstance(source, dict) else source)
    else:
        return None
    if not isinstance(value, str):
        return None
    try:
        parts = urlsplit(value.strip())
        return value.strip() if parts.scheme in {"http", "https"} and parts.hostname and not parts.username and not parts.password else None
    except ValueError:
        return None


def format_search_results(data):
    """
    Convert Search API response into clean evidence objects.
    """

    if not isinstance(data, dict):
        return []

    web_results = (
        data.get("results", {}).get("web", [])
    )

    if not isinstance(web_results, list):
        return []

    formatted = []

    for item in web_results:
        if not isinstance(item, dict):
            continue

        contents = item.get("contents") or {}

        if not isinstance(contents, dict):
            contents = {}

        formatted.append({
            "title": item.get("title"),
            "url": item.get("url"),
            "description": item.get("description"),
            "publication_date": item.get("page_age"),
            "highlights": contents.get("highlights") or [],
            "snippets": item.get("snippets") or []
        })

    return formatted


def format_answer(data):
    """
    Convert Answer API response into a common format.

    Preserve citations explicitly returned by You.com.
    Do not treat all web search results as Answer API citations.
    """

    if not isinstance(data, dict):
        return {
            "text": None,
            "citations": [],
            "web_results": [],
            "raw_citation_count": 0
        }

    raw_citations = data.get("citations") or []

    citations = []

    if isinstance(raw_citations, list):
        for index, item in enumerate(raw_citations, start=1):

            url = _source_url(item)
            if not url:
                continue
            item = item if isinstance(item, dict) else {}

            citations.append({
                "citation_number": index,
                "url": url,
                "excerpts": item.get("excerpts") or [],
                "citation_type": "answer_api",
            })

    web_results = (
        data.get("results", {}).get("web", [])
    )

    if not isinstance(web_results, list):
        web_results = []

    return {
        "text": data.get("answer"),
        "citations": citations,
        "web_results": web_results,
        "raw_citation_count": len(raw_citations)
            if isinstance(raw_citations, list) else 0
    }


def format_research(data):
    """
    Convert Research API response into a common format.
    """

    if not isinstance(data, dict):
        return None

    output = data.get("output") or {}

    if not isinstance(output, dict):
        output = {}

    raw_sources = output.get("sources") or []

    sources = []

    if isinstance(raw_sources, list):
        for index, item in enumerate(raw_sources, start=1):

            url = _source_url(item)
            if not url:
                continue
            item = item if isinstance(item, dict) else {}
            sources.append({
                "source_number": index,
                "title": item.get("title"),
                "url": url,
                "snippets": item.get("snippets") or item.get("excerpts") or [],
            })

    # Preserve original provider provenance and completion state. A source list
    # from Search must never be substituted for Research references.
    return {
        "content": output.get("content"),
        "content_type": output.get("content_type"),
        "sources": sources,
        "sources_origin": "research_api",
        "status": data.get("status") or (
            "completed" if output.get("content") else "incomplete"
        ),
        "error": data.get("error"),
        "warnings": data.get("warnings") or []
    }
