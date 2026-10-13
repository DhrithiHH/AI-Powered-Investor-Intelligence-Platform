
import shutil
import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from ingestion.ingest_documents import ingest_document
from ingestion.semantic_chunker import get_embeddings
from vectorstore.chroma_store import ChromaVectorStore

router = APIRouter()

UPLOAD_DIR = Path("data/raw_pdfs")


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
    # safe_filename = Path(file.filename).name
    # file_path = UPLOAD_DIR / safe_filename
    
    safe_filename = Path(file.filename).name
    file_path = UPLOAD_DIR / safe_filename

    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail="A file with this name already exists.",
        )
    

    try:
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

        print(f"Upload completed successfully: {safe_filename}")

        return {
            "message": "Document uploaded and ingested successfully.",
            "file_name": safe_filename,
        }

    except HTTPException:
        raise

    
    except Exception as exc:
        print("\n" + "=" * 70)
        print(f"UPLOAD FAILED: {safe_filename}")
        print(f"Exception type: {type(exc).__name__}")
        print(f"Exception message: {exc}")
        print("Full traceback:")
        traceback.print_exc()
        print("=" * 70 + "\n")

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
                f"Document ingestion failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc

    finally:
        await file.close()
