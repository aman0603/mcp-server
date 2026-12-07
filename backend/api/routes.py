"""REST API route handlers for Enterprise Knowledge Server."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from backend.api import deps
from backend.api.schemas import (
    ClassificationResponse,
    ClassifyRequest,
    ClusteringResponse,
    ClusterRequest,
    DocumentOut,
    DuplicatePairOut,
    DuplicateResponse,
    EvalRequest,
    IngestResponse,
    RAGRequest,
    RAGResponseOut,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
    SimilarDocumentOut,
)
from backend.clustering.clusterer import cluster_documents
from backend.config import get_settings
from backend.db.models import ChunkRecord, DocumentRecord
from backend.db.session import get_db
from backend.evaluation.evaluators.retrieval_evaluator import (
    RetrievalCase,
    evaluate_retrieval_strategies,
)
from backend.evaluation.run_evaluation import run_full_evaluation
from backend.extraction.extractors import UnsupportedFileTypeError
from backend.ingestion.pipeline import PayloadTooLargeError
from backend.nlp.duplicates import detect_duplicates
from backend.nlp.similarity import find_similar_documents
from backend.retrieval.hybrid import SearchFilters
from backend.security.auth import request_tenant

router = APIRouter()


def _doc_to_out(doc: DocumentRecord) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        content_hash=doc.content_hash,
        title=doc.title,
        author=doc.author,
        category=doc.category,
        source=doc.source,
        char_count=doc.char_count,
        chunk_count=doc.chunk_count,
        status=doc.status,
        metadata_json=doc.metadata_json or {},
        created_at=doc.created_at,
    )


@router.get("/health", tags=["system"])
def health_check() -> dict:
    """Liveness check endpoint."""
    settings = get_settings()
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@router.post(
    "/api/v1/documents/upload",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    author: str | None = Form(default=None),
    category: str | None = Form(default=None),
    source: str | None = Form(default=None),
    title: str | None = Form(default=None),
    allow_duplicate: bool = Form(default=True),
    db: Session = Depends(get_db),
) -> IngestResponse:
    """Upload and index a PDF, DOCX, TXT, MD, or CSV document."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    tenant_id = request_tenant(request)
    pipeline = deps.get_ingestion_pipeline()
    try:
        result = pipeline.ingest_bytes(
            db=db,
            raw_bytes=raw_bytes,
            filename=file.filename or "untitled.txt",
            author=author,
            category=category,
            source=source,
            title=title,
            allow_duplicate=allow_duplicate,
            tenant_id=tenant_id,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PayloadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    return IngestResponse(
        document=_doc_to_out(result.document),
        is_exact_duplicate=result.is_exact_duplicate,
        duplicate_of_id=result.duplicate_of_id,
    )


@router.get("/api/v1/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(
    request: Request,
    author: str | None = Query(default=None),
    category: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    """List indexed documents with optional metadata filters."""
    tenant_id = request_tenant(request)
    stmt = db.query(DocumentRecord).filter(DocumentRecord.tenant_id == tenant_id)
    if author:
        stmt = stmt.filter(DocumentRecord.author == author)
    if category:
        stmt = stmt.filter(DocumentRecord.category == category)
    if source:
        stmt = stmt.filter(DocumentRecord.source == source)

    docs = (
        stmt.order_by(DocumentRecord.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [_doc_to_out(d) for d in docs]


@router.get("/api/v1/documents/{document_id}", response_model=DocumentOut, tags=["documents"])
def get_document(
    request: Request, document_id: str, db: Session = Depends(get_db)
) -> DocumentOut:
    """Retrieve metadata for a specific document."""
    tenant_id = request_tenant(request)
    doc = (
        db.query(DocumentRecord)
        .filter(DocumentRecord.id == document_id)
        .filter(DocumentRecord.tenant_id == tenant_id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return _doc_to_out(doc)


@router.delete("/api/v1/documents/{document_id}", tags=["documents"])
def delete_document(
    request: Request, document_id: str, db: Session = Depends(get_db)
) -> dict:
    """Delete a document and its vectors from the knowledge base."""
    tenant_id = request_tenant(request)
    doc = (
        db.query(DocumentRecord)
        .filter(DocumentRecord.id == document_id)
        .filter(DocumentRecord.tenant_id == tenant_id)
        .first()
    )
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    pipeline = deps.get_ingestion_pipeline()
    pipeline.delete_document(db=db, document_id=document_id)
    return {"deleted": True, "document_id": document_id}


@router.post("/api/v1/search", response_model=SearchResponse, tags=["retrieval"])
def search_documents(
    request: Request, req: SearchRequest, db: Session = Depends(get_db)
) -> SearchResponse:
    """Search enterprise documents using hybrid, semantic, or keyword retrieval."""
    tenant_id = request_tenant(request)
    retriever = deps.get_retriever()
    filters = SearchFilters(
        author=req.author,
        category=req.category,
        source=req.source,
        document_id=req.document_id,
        tenant_id=tenant_id,
    )
    hits = retriever.search(
        db=db, query=req.query, top_k=req.top_k, filters=filters, mode=req.mode
    )
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        total=len(hits),
        results=[SearchHitOut(**asdict(hit)) for hit in hits],
    )


@router.get(
    "/api/v1/documents/{document_id}/similar",
    response_model=list[SimilarDocumentOut],
    tags=["nlp"],
)
def similar_documents(
    request: Request,
    document_id: str,
    top_k: int = Query(default=5, ge=1, le=25),
    db: Session = Depends(get_db),
) -> list[SimilarDocumentOut]:
    """Find semantically similar documents to a target document."""
    tenant_id = request_tenant(request)
    try:
        results = find_similar_documents(
            db=db,
            vector_store=deps.get_vector_store(),
            document_id=document_id,
            top_k=top_k,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [SimilarDocumentOut(**asdict(r)) for r in results]


@router.post("/api/v1/nlp/duplicates", response_model=DuplicateResponse, tags=["nlp"])
def duplicates_endpoint(
    request: Request,
    threshold: float = Query(default=0.92, ge=0.5, le=1.0),
    db: Session = Depends(get_db),
) -> DuplicateResponse:
    """Detect exact and near-duplicate documents across the knowledge base."""
    tenant_id = request_tenant(request)
    group = detect_duplicates(
        db=db,
        vector_store=deps.get_vector_store(),
        similarity_threshold=threshold,
        tenant_id=tenant_id,
    )
    return DuplicateResponse(
        exact_duplicates=[DuplicatePairOut(**asdict(pair)) for pair in group.exact_duplicates],
        near_duplicates=[DuplicatePairOut(**asdict(pair)) for pair in group.near_duplicates],
    )


@router.post("/api/v1/nlp/cluster", response_model=ClusteringResponse, tags=["nlp"])
def cluster_endpoint(
    request: Request, req: ClusterRequest, db: Session = Depends(get_db)
) -> ClusteringResponse:
    """Group indexed documents into semantic clusters using HDBSCAN."""
    tenant_id = request_tenant(request)
    result = cluster_documents(
        db=db,
        vector_store=deps.get_vector_store(),
        min_cluster_size=req.min_cluster_size,
        tenant_id=tenant_id,
    )
    return ClusteringResponse(**asdict(result))


@router.post("/api/v1/nlp/classify", response_model=ClassificationResponse, tags=["nlp"])
def classify_endpoint(
    request: Request, req: ClassifyRequest, db: Session = Depends(get_db)
) -> ClassificationResponse:
    """Classify a stored document or raw text into enterprise categories."""
    tenant_id = request_tenant(request)
    text_to_classify = req.text
    doc: DocumentRecord | None = None

    if req.document_id:
        doc = (
            db.query(DocumentRecord)
            .filter(DocumentRecord.id == req.document_id)
            .filter(DocumentRecord.tenant_id == tenant_id)
            .first()
        )
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{req.document_id}' not found")
        chunks = (
            db.query(ChunkRecord.text)
            .filter(ChunkRecord.document_id == doc.id)
            .order_by(ChunkRecord.chunk_index)
            .limit(5)
            .all()
        )
        text_to_classify = " ".join(c[0] for c in chunks)

    if not text_to_classify or not text_to_classify.strip():
        raise HTTPException(
            status_code=400, detail="Provide either 'document_id' or non-empty 'text'"
        )

    classifier = deps.get_classifier()
    result = classifier.classify_text(
        text_to_classify, candidate_categories=req.candidate_categories
    )

    if doc is not None and req.update_document:
        doc.category = result.predicted_category
        db.commit()

    return ClassificationResponse(**asdict(result))


@router.post("/api/v1/rag/ask", response_model=RAGResponseOut, tags=["rag"])
def ask_knowledge_base(
    request: Request, req: RAGRequest, db: Session = Depends(get_db)
) -> RAGResponseOut:
    """Answer a question grounded in retrieved enterprise documents with citations."""
    tenant_id = request_tenant(request)
    rag = deps.get_rag_engine()
    filters = SearchFilters(
        author=req.author,
        category=req.category,
        source=req.source,
        tenant_id=tenant_id,
    )
    resp = rag.ask(db=db, query=req.query, top_k=req.top_k, filters=filters)
    return RAGResponseOut(**asdict(resp))


@router.post("/api/v1/evaluate/retrieval", tags=["evaluation"])
def evaluate_retrieval_endpoint(
    req: EvalRequest, db: Session = Depends(get_db)
) -> dict:
    """Evaluate retrieval Precision@K, Recall@K, F1@K, MRR, NDCG@K, Hit Rate@K."""
    cases = [
        RetrievalCase(query=c.query, expected_doc_ids=c.expected_doc_ids)
        for c in req.cases
    ]
    report = evaluate_retrieval_strategies(
        db=db,
        retriever=deps.get_retriever(),
        cases=cases,
        k=req.k,
        modes=(req.mode,),
    )
    return asdict(report)


@router.post("/api/v1/evaluate/run", tags=["evaluation"])
def run_benchmark_endpoint(top_k: int = Query(default=5, ge=1, le=20)) -> dict:
    """Run the full 4-level evaluation suite (Retrieval, NLP, RAG, System) and save report."""
    return run_full_evaluation(
        settings=get_settings(),
        embedder=deps.get_embedder(),
        top_k=top_k,
        save_report=True,
    )


@router.get("/api/v1/evaluate/dashboard", tags=["evaluation"])
def evaluation_dashboard_endpoint() -> dict:
    """Return the structured evaluation dashboard from the latest benchmark report."""
    from backend.evaluation.dashboard import build_dashboard_data

    data = build_dashboard_data()
    if not data.get("has_benchmark"):
        return {"status": "no_benchmark_run_yet", "tests": data.get("tests", {})}

    return data
