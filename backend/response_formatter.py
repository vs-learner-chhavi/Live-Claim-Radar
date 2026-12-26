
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

            if not isinstance(item, dict):
                continue

            citations.append({
                "citation_number": index,
                "url": item.get("source"),
                "excerpts": item.get("excerpts") or []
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

            if not isinstance(item, dict):
                continue

            sources.append({
                "source_number": index,
                "title": item.get("title"),
                "url": item.get("url"),
                "snippets": item.get("snippets") or []
            })

    return {
        "content": output.get("content"),
        "content_type": output.get("content_type"),
        "sources": sources,
        "warnings": data.get("warnings") or []
    }
