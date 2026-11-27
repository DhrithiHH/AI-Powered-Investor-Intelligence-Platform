import shutil
import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

router = APIRouter()

UPLOAD_DIR = Path("data/raw_pdfs")


@router.get("/files")
def list_uploaded_files():
    """List all uploaded PDF files currently stored on the server."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    files = []
    for file in UPLOAD_DIR.glob("*.pdf"):
        files.append({
            "name": file.name,
            "size_bytes": file.stat().st_size,
            "download_url": f"/api/files/{file.name}"
        })
    return {"files": files}


@router.get("/files/{filename}")
def download_uploaded_file(filename: str):
    """View or download an uploaded PDF file by name."""
    safe_name = Path(filename).name
    file_path = UPLOAD_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        filename=safe_name,
    )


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

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Prevent client-supplied directory components in the filename.
    safe_filename = Path(file.filename).name
    file_path = UPLOAD_DIR / safe_filename

    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail="A file with this name already exists.",
        )

    try:
        from ingestion.ingest_documents import ingest_document
        from ingestion.semantic_chunker import get_embeddings
        from vectorstore.chroma_store import ChromaVectorStore

        # Save the uploaded PDF locally.
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"\nStarting ingestion: {safe_filename}")

        # Initialize local Hugging Face embeddings.
        embeddings = get_embeddings()

        # Connect to the persistent local ChromaDB vector store.
        vector_store = ChromaVectorStore()

        # Parse, chunk, embed, store, extract KPIs, and save metrics.
        ingest_document(
            pdf_path=str(file_path),
            embeddings=embeddings,
            vector_store=vector_store,
        )

        # Upload copy to Cloudinary for permanent access and cloud CDN URL
        cloudinary_url = None
        try:
            from utils.cloudinary_storage import upload_pdf
            cloudinary_url = upload_pdf(str(file_path), safe_filename)
            if cloudinary_url:
                print(f"Uploaded to Cloudinary: {cloudinary_url}")
        except Exception as cloud_err:
            print(f"Cloudinary upload skipped or failed: {cloud_err}")

        print(f"Upload completed successfully: {safe_filename}")

        return {
            "message": "Document uploaded and ingested successfully.",
            "file_name": safe_filename,
            "cloud_url": cloudinary_url,
        }
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"\nUPLOAD FAILED: {safe_filename}")
        print(f"Exception type: {type(exc).__name__}")
        print(f"Exception message: {exc}")
        traceback.print_exc()

        # Remove the newly saved upload when ingestion fails.
        try:
            file_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            print(
                f"Failed to remove uploaded file {safe_filename}: "
                f"{cleanup_error}",
                flush=True,
            )

        raise HTTPException(
            status_code=500,
            detail=(
                "Document ingestion failed due to an internal server error."
            ),
        ) from exc

    finally:
        await file.close()
