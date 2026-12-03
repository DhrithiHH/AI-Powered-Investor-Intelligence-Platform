import shutil
import tempfile
import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

router = APIRouter()


@router.get("/files")
def list_uploaded_files():
    """List all uploaded PDF files directly from Cloudinary."""
    from utils.cloudinary_storage import list_pdfs

    files = sorted(list_pdfs(), key=lambda f: f["name"].lower())
    return {"files": files}


@router.get("/files/{filename}")
def download_uploaded_file(filename: str):
    """Redirect to the Cloudinary URL for an uploaded PDF file."""
    from utils.cloudinary_storage import list_pdfs

    safe_name = Path(filename).name
    for file_info in list_pdfs():
        if file_info["name"] == safe_name:
            url = file_info.get("view_url") or file_info.get("cloud_url")
            if url:
                return RedirectResponse(url=url)
    raise HTTPException(status_code=404, detail="File not found in Cloudinary.")


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    safe_filename = Path(file.filename).name

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / safe_filename
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            print(f"\nStarting Cloudinary upload & ingestion: {safe_filename}")

            # 1. Upload directly to Cloudinary (no permanent local PDF storage)
            from utils.cloudinary_storage import upload_pdf
            cloudinary_url = upload_pdf(str(file_path), safe_filename)
            if not cloudinary_url:
                raise RuntimeError(
                    "Cloudinary upload failed or Cloudinary is not configured."
                )
            print(f"Uploaded to Cloudinary: {cloudinary_url}")

            # 2. Ingest document (PDF -> Markdown -> KPIs -> File Cache -> Vectorstore)
            from ingestion.ingest_documents import ingest_document
            from ingestion.semantic_chunker import get_embeddings
            from vectorstore.chroma_store import ChromaVectorStore

            embeddings = get_embeddings()
            vector_store = ChromaVectorStore()

            ingest_document(
                pdf_path=str(file_path),
                embeddings=embeddings,
                vector_store=vector_store,
            )

        print(f"Upload completed successfully: {safe_filename}")

        return {
            "message": "Document uploaded to Cloudinary and analyzed successfully.",
            "file_name": safe_filename,
            "cloud_url": cloudinary_url,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"\nUPLOAD FAILED: {safe_filename}")
        print(f"Exception type: {type(exc).__name__}")
        print(f"Exception message: {exc}")
        traceback.print_exc()

        # Return status 400 instead of 500 so Render/Cloudflare proxies never replace it with a generic 500 page
        raise HTTPException(
            status_code=400,
            detail=f"Ingestion error [{type(exc).__name__}]: {str(exc)}",
        ) from exc

    finally:
        await file.close()
