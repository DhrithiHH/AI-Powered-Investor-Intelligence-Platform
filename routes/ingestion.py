import shutil
import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

router = APIRouter()

UPLOAD_DIR = Path("data/raw_pdfs")


@router.get("/files")
def list_uploaded_files():
    """List all uploaded PDF files from Cloudinary and local server storage."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    files_by_name: dict[str, dict] = {}

    for file in UPLOAD_DIR.glob("*.pdf"):
        local_url = f"/api/files/{file.name}"
        files_by_name[file.name] = {
            "name": file.name,
            "size_bytes": file.stat().st_size,
            "view_url": local_url,
            "download_url": local_url,
            "source": "local",
        }

    try:
        from utils.cloudinary_storage import list_pdfs
        for cloud_file in list_pdfs():
            name = cloud_file["name"]
            if name in files_by_name:
                # Keep local size if non-zero, but prefer Cloudinary URL for viewing
                files_by_name[name]["cloud_url"] = cloud_file["cloud_url"]
                files_by_name[name]["view_url"] = cloud_file["view_url"]
                files_by_name[name]["download_url"] = cloud_file["download_url"]
                files_by_name[name]["source"] = "cloudinary"
            else:
                files_by_name[name] = cloud_file
    except Exception as exc:
        print(f"Cloudinary file listing skipped: {exc}")

    files = sorted(files_by_name.values(), key=lambda f: f["name"].lower())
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
        content_disposition_type="inline",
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
        # Save the uploaded PDF locally first
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"\nStarting ingestion: {safe_filename}")

        # 1. Immediately upload a permanent copy to Cloudinary so file is never lost
        cloudinary_url = None
        try:
            from utils.cloudinary_storage import upload_pdf
            cloudinary_url = upload_pdf(str(file_path), safe_filename)
            if cloudinary_url:
                print(f"Uploaded to Cloudinary: {cloudinary_url}")
        except Exception as cloud_err:
            print(f"Cloudinary upload skipped or failed: {cloud_err}")

        # 2. Ingest document (PDF -> Markdown -> KPIs -> DB -> Vectorstore)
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
            "message": "Document uploaded and ingested successfully.",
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

        # Remove the newly saved upload when ingestion fails.
        try:
            file_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            print(
                f"Failed to remove uploaded file {safe_filename}: "
                f"{cleanup_error}",
                flush=True,
            )

        # Return status 400 instead of 500 so Render/Cloudflare proxies never replace it with a generic 500 page
        raise HTTPException(
            status_code=400,
            detail=f"Ingestion error [{type(exc).__name__}]: {str(exc)}",
        ) from exc

    finally:
        await file.close()
