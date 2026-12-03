
import os
import re
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ingestion.ingest_documents import parse_company_year
from llm.gemini_client import get_gemini_client, get_model_name
from rag.kpi_extractor_rag import find_markdown_file
from utils.cloudinary_storage import list_pdfs
from utils.file_analysis import get_cached_analysis

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    company: str | None = None
    year: int | None = None


def get_stored_metrics(company: str, year: int | None = None):
    """Fetch analyzed metrics for the requested company and year from file cache."""
    return get_cached_analysis(company=company, year=year)


def identify_company(question: str, known_companies: list[str]):
    """Identify a company mentioned in the question."""
    matches = []

    for company in known_companies:
        pattern = rf"(?<!\w){re.escape(company)}(?!\w)"
        if re.search(pattern, question, re.IGNORECASE):
            matches.append(company)

    # Avoid silently choosing between multiple mentioned companies.
    return matches[0] if len(matches) == 1 else None


def identify_year(question: str):
    match = re.search(r"\b(19\d{2}|20\d{2})\b", question)
    return int(match.group(1)) if match else None


@router.post("/chat")
async def chat(request: ChatRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        # Resolve known companies from Cloudinary-stored report files.
        known_companies_set: dict[str, str] = {}
        for file_info in list_pdfs():
            c_name, _ = parse_company_year(Path(file_info["name"]))
            if c_name:
                known_companies_set.setdefault(c_name.lower(), c_name)
        known_companies = sorted(known_companies_set.values())

        company = request.company.strip() if request.company else None
        year = request.year

        if not company:
            company = identify_company(question, known_companies)

        if year is None:
            year = identify_year(question)

        if not company:
            return {
                "answer": (
                    "Please specify one company in your question or in the "
                    "'company' field. For example, ask about Tesla and set "
                    "'company' to 'Tesla'."
                )
            }

        # Retrieve the exact stored figures from PostgreSQL.
        metrics = get_stored_metrics(company, year)

        # Retrieve report evidence from local ChromaDB.
        from vectorstore.chroma_store import ChromaVectorStore
        vector_store = ChromaVectorStore()
        retriever = vector_store.get_retriever()

        docs = retriever.invoke(
            query=question,
            company=company,
            year=str(year) if year is not None else None,
            top_k=5
        )

        report_context = "\n\n".join(
            doc.page_content for doc in docs
        )

        # Fallback to local converted Markdown file if ChromaDB has no chunks yet
        if not report_context.strip():
            md_path = find_markdown_file(company=company, year=year)
            if md_path and md_path.is_file():
                md_text = md_path.read_text(encoding="utf-8", errors="ignore")
                report_context = md_text[:8000]
        # print("\n" + "=" * 70)
        # print("DEBUG: CHROMADB EVIDENCE RETRIEVED FOR CHAT")
        # print("=" * 70)
        # print(report_context)
        # print("=" * 70 + "\n")

        if metrics is None and not report_context.strip():
            return {
                "answer": (
                    f"No stored metrics or relevant report passages were "
                    f"found for {company}"
                    f"{' in ' + str(year) if year is not None else ''}. "
                    "Check the company and year, or ingest the relevant "
                    "annual report."
                )
            }

        # Explicitly separate structured figures from retrieved passages.
        if metrics:
            metric_context = "\n".join(
                f"{key}: {value}"
                for key, value in metrics.items()
                if value is not None and str(value).strip()
            )
        else:
            metric_context = (
                "No cached KPI summary was found for this company and year; "
                "rely on the report file evidence below."
            )

        if not report_context.strip():
            report_context = (
                "No matching report passages were retrieved from ChromaDB."
            )

        prompt = f"""
You are an investor intelligence assistant.

The requested company is {company}.
The requested year is {year if year is not None else "not specified"}.

STRUCTURED FINANCIAL METRICS (FROM REPORT FILE):
{metric_context}

REPORT EVIDENCE PASSAGES:
{report_context}

USER QUESTION:
{question}

Instructions:
1. Answer only about the requested company and year.
2. Use the structured financial metrics above as the authoritative source for reported numbers.
3. Preserve stored figures, units, and metric definitions exactly.
4. Use report evidence passages only for claims they actually support.
5. Never invent, estimate, infer, or supplement financial figures, growth rates, deployment numbers, dates, or risk disclosures.
6. If the evidence mentions a growth driver without providing its numerical growth, describe it qualitatively. Do not add numbers from memory.
7. Distinguish operating cash flow from investing cash flow, financing cash flow, and total net change in cash.
8. If the requested detail is absent from the supplied data and passages, explicitly say that it was not found in the available evidence.
9. Identify the reporting year for every financial figure.
10. Keep the answer concise and clearly organized using short bullet points (avoid wide markdown tables).

"""

        client = get_gemini_client()
        response = client.chat.completions.create(
            model=get_model_name(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer financial questions accurately. "
                        "Use the supplied structured data and evidence "
                        "without fabricating facts."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )

        answer = response.choices[0].message.content

        return {
            "answer": answer or "The model returned an empty response.",
            "company": company,
            "year": year,
            "metrics_found": metrics is not None,
            "report_passages_found": len(docs)
        }

    
    
    # except Exception as exc:
    #     raise HTTPException(
    #         status_code=500,
    #         detail=f"Chat request failed: {exc}"
    #     ) from exc

    
    except Exception as exc:
        from openai import RateLimitError, InternalServerError, NotFoundError

        if isinstance(exc, RateLimitError):
            raise HTTPException(
                status_code=503,
                detail=(
                    "The chat model is temporarily unavailable "
                    "because its provider rate limit was reached. "
                    "Please try again after the quota resets."
                ),
            ) from exc

        # Gemini returns InternalServerError (503) when the model is overloaded.
        if isinstance(exc, InternalServerError):
            raise HTTPException(
                status_code=503,
                detail=(
                    "The Gemini model is temporarily overloaded or unavailable. "
                    "Please try again in a few seconds."
                ),
            ) from exc

        # Model name is wrong or deprecated.
        if isinstance(exc, NotFoundError):
            model_name = get_model_name()
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{model_name}' was not found or is no longer available. "
                    "Update OPENROUTER_MODEL (or GEMINI_MODEL) in your .env file to a valid model name "
                    "and restart the server."
                ),
            ) from exc

        # Keep implementation details in the server logs, not API responses.
        logging.getLogger(__name__).exception(
            "Chat request failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Chat request failed due to an internal server error.",
        ) from exc
