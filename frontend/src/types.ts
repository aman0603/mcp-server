export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  content_hash: string;
  title?: string | null;
  author?: string | null;
  category?: string | null;
  source?: string | null;
  char_count: number;
  chunk_count: number;
  status: string;
  metadata_json: Record<string, unknown>;
  created_at: string;
}

export interface SearchHit {
  chunk_id: string;
  document_id: string;
  filename: string;
  title?: string | null;
  author?: string | null;
  category?: string | null;
  source?: string | null;
  chunk_index: number;
  text: string;
  score: number;
  vector_score?: number | null;
  bm25_score?: number | null;
}

export interface SearchResponse {
  query: string;
  mode: string;
  total: number;
  results: SearchHit[];
}

export interface Citation {
  citation_id: number;
  document_id: string;
  filename: string;
  title?: string | null;
  chunk_index: number;
  excerpt: string;
  score: number;
}

export interface RAGResponse {
  query: string;
  answer: string;
  citations: Citation[];
  model_used: string;
}

export interface SimilarDocument {
  document_id: string;
  filename: string;
  title?: string | null;
  category?: string | null;
  author?: string | null;
  similarity: number;
}

export interface DuplicatePair {
  doc_a_id: string;
  doc_a_filename: string;
  doc_b_id: string;
  doc_b_filename: string;
  similarity: number;
  duplicate_type: string;
}

export interface DuplicateResponse {
  exact_duplicates: DuplicatePair[];
  near_duplicates: DuplicatePair[];
}

export interface ClusterInfo {
  cluster_id: number;
  label: string;
  keywords: string[];
  documents: {
    document_id: string;
    filename: string;
    title?: string | null;
    category?: string | null;
  }[];
}

export interface ClusteringResponse {
  total_documents: number;
  clusters: ClusterInfo[];
  noise_documents: {
    document_id: string;
    filename: string;
    title?: string | null;
    category?: string | null;
  }[];
}

export interface ClassificationResponse {
  predicted_category: string;
  confidence: number;
  scores: { category: string; score: number }[];
}
