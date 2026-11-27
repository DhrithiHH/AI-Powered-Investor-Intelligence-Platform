
import os
import re
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from database.postgres_sql import get_engine
from llm.gemini_client import get_gemini_client

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    company: str | None = None
    year: int | None = None


def get_stored_metrics(company: str, year: int | None = None):
    """Fetch the latest stored metrics for the requested company and year."""
    query = """
        SELECT company, year, revenue, net_income, operating_income,
               cash_flow, total_assets, total_liabilities,
               risk_factors, growth_drivers
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
    """
    params = {"company": company}

    if year is not None:
        query += " AND year = :year"
        params["year"] = str(year)

    query += " ORDER BY created_at DESC LIMIT 1"

    with get_engine().connect() as connection:
        row = connection.execute(
            text(query), params
        ).mappings().first()

    return dict(row) if row else None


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
        # Resolve the company using the request or companies in PostgreSQL.
        with get_engine().connect() as connection:
            company_rows = connection.execute(
                text("""
                    SELECT DISTINCT company
                    FROM financial_metrics
                    WHERE company IS NOT NULL
                    ORDER BY company
                """)
            ).fetchall()

        known_companies = [row[0] for row in company_rows]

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
                "No structured financial metrics were found for this "
                "company and year in PostgreSQL."
            )

        if not report_context.strip():
            report_context = (
                "No matching report passages were retrieved from ChromaDB."
            )

        prompt = f"""
You are an investor intelligence assistant.

The requested company is {company}.
The requested year is {year if year is not None else "not specified"}.

POSTGRESQL STRUCTURED DATA:
{metric_context}

CHROMADB REPORT EVIDENCE:
{report_context}

USER QUESTION:
{question}

Instructions:
1. Answer only about the requested company and year.
2. Use PostgreSQL as the authoritative source for structured financial metrics.
3. Preserve stored figures, units, and metric definitions exactly.
4. Use ChromaDB passages only for claims they actually support.
5. Never invent, estimate, infer, or supplement financial figures, growth rates, deployment numbers, dates, or risk disclosures.
6. If the evidence mentions a growth driver without providing its numerical growth, describe it qualitatively. Do not add numbers from memory.
7. Distinguish operating cash flow from investing cash flow, financing cash flow, and total net change in cash.
8. If the requested detail is absent from the supplied data and passages, explicitly say that it was not found in the available evidence.
9. Identify the reporting year for every financial figure.
10. Keep the answer concise and clearly organized.

"""

        client = get_gemini_client()
        response = client.chat.completions.create(
            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-2.5-flash"
            ),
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
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{model_name}' was not found or is no longer available. "
                    "Update GEMINI_MODEL in your .env file to a valid model name "
                    "(e.g. gemini-3.8-flash) and restart the server."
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
