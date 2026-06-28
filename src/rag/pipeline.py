"""
SeedSense RAG Pipeline
Retrieval-Augmented Generation using FAISS + HuggingFace Inference API
"""

import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import pickle

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
INDEX_PATH = "faiss_index"
HF_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

class SeedSenseRAG:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = InferenceClient(api_key=HF_TOKEN)
        self.index = None
        self.documents = []
        self.metadata = []

    def build_index(self, documents):
        """Build FAISS vector index from documents"""
        print(f"Building FAISS index from {len(documents)} documents...")

        texts = [doc["text"] for doc in documents]
        self.metadata = [doc["metadata"] for doc in documents]
        self.documents = texts

        # Generate embeddings
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings).astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Build flat index (exact search — better for small corpus)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine after normalization
        self.index.add(embeddings)

        # Save index and documents
        os.makedirs(INDEX_PATH, exist_ok=True)
        faiss.write_index(self.index, f"{INDEX_PATH}/index.faiss")
        with open(f"{INDEX_PATH}/documents.pkl", "wb") as f:
            pickle.dump({"documents": self.documents, "metadata": self.metadata}, f)

        print(f"Index built! {self.index.ntotal} vectors stored.")
        return self.index.ntotal

    def load_index(self):
        """Load existing FAISS index from disk"""
        index_file = f"{INDEX_PATH}/index.faiss"
        docs_file = f"{INDEX_PATH}/documents.pkl"

        if not os.path.exists(index_file):
            return False

        self.index = faiss.read_index(index_file)
        with open(docs_file, "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]

        print(f"Index loaded! {self.index.ntotal} vectors.")
        return True

    def retrieve(self, query, top_k=3):
        """Retrieve top-k relevant documents for a query"""
        query_embedding = self.embedder.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "score": float(score)
                })
        return results

    def generate_answer(self, query, context_docs):
    

        context = "\n\n---\n\n".join([doc["text"] for doc in context_docs])

        messages = [
        {
            "role": "system",
            "content": "You are SeedSense, an expert agricultural assistant for seed distributors in Andhra Pradesh, India. You help farmers and distributors with questions about NO.5 Seeds and Bejo Seeds varieties, planting seasons, crop management, and pricing. Be specific, practical, and helpful. Always mention specific months for seasonal timing."
        },
        {
            "role": "user",
            "content": f"Using this knowledge base:\n\n{context}\n\nAnswer this question: {query}"
        }
    ]

        try:
            response = self.client.chat_completion(
            messages=messages,
            model=LLM_MODEL,
            max_tokens=512,
            temperature=0.3,
        )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM ERROR: {e}")
            return self._fallback_answer(query, context_docs, str(e))

    def _fallback_answer(self, query, context_docs, error):
        """Simple fallback if LLM API fails"""
        if context_docs:
            top_doc = context_docs[0]
            return f"Based on our knowledge base:\n\n{top_doc['text'][:800]}...\n\n(Note: AI generation temporarily unavailable. Showing retrieved information.)"
        return "I couldn't find relevant information for your query. Please contact your distributor directly."

    def query(self, question, top_k=3):
        """Full RAG pipeline: retrieve + generate"""
        if self.index is None:
            raise ValueError("Index not loaded. Run build_index() or load_index() first.")

        # Step 1: Retrieve relevant documents
        retrieved_docs = self.retrieve(question, top_k=top_k)

        # Step 2: Generate answer
        answer = self.generate_answer(question, retrieved_docs)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "title": doc["metadata"]["title"],
                    "relevance_score": round(doc["score"], 3)
                }
                for doc in retrieved_docs
            ],
            "retrieved_chunks": len(retrieved_docs)
        }


# Singleton instance
_rag_instance = None

def get_rag():
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = SeedSenseRAG()
        if not _rag_instance.load_index():
            from knowledge_base import get_all_documents
            docs = get_all_documents()
            _rag_instance.build_index(docs)
    return _rag_instance


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src/rag")
    from knowledge_base import get_all_documents

    rag = SeedSenseRAG()

    # Build index
    docs = get_all_documents()
    rag.build_index(docs)

    # Test queries
    test_questions = [
        "When should I plant cabbage in Guntur?",
        "What is the price of NO.5 Chilli seeds?",
        "How much seed do I need per acre for tomato?",
        "Which crops grow well in Kharif season?",
    ]

    print("\n" + "="*60)
    print("SeedSense RAG — Test Queries")
    print("="*60)

    for q in test_questions:
        print(f"\nQ: {q}")
        result = rag.query(q)
        print(f"A: {result['answer'][:300]}...")
        print(f"Sources: {[s['title'] for s in result['sources']]}")
