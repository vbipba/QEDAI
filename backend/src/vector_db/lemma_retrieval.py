"""
Vector Database for Lemma Retrieval

Implements premise retrieval using ChromaDB and sentence transformers.
Retrieves relevant lemmas based on semantic similarity to subgoals.
"""

import os
import logging
from collections import Counter
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import numpy as np

import os
# Configure local huggingface cache directory under the project data folder to prevent permission/path issues in environments like AWS EC2
_project_root = str(Path(__file__).resolve().parents[3])
_hf_cache = os.environ.get("HF_HOME") or os.path.join(
    _project_root, "data", "huggingface"
)
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME", os.path.join(_hf_cache, "sentence_transformers")
)

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from chromadb.utils import embedding_functions

from ..utils.logger import ai_logger


@dataclass
class Lemma:
    """Mathematical lemma with metadata"""
    id: str
    statement: str
    proof: str
    tags: List[str]
    complexity: int
    source: str
    dependencies: List[str]
    embedding: Optional[np.ndarray] = None


@dataclass
class RetrievalResult:
    """Result of lemma retrieval"""
    lemmas: List[Lemma]
    scores: List[float]
    query_embedding: np.ndarray
    retrieval_time: float


def sample_lemmas_for_demo() -> List[Lemma]:
    """Natural-language demo lemmas.

    They are informal statements, not Lean declarations. The PGTM corpus
    builder (``scripts/build_lemma_index.py``) stores them under ``informal:``
    ids so DPPS never turns them into ``exact <id>`` tactics.
    """
    return [
        Lemma(
            id="group_identity",
            statement="In any group G, the identity element is unique",
            proof="Suppose e and e' are both identity elements. Then e = e * e' = e'",
            tags=["group_theory", "algebra", "uniqueness"],
            complexity=2,
            source="Abstract Algebra",
            dependencies=[]
        ),
        Lemma(
            id="subgroup_criterion",
            statement="A non-empty subset H of a group G is a subgroup iff for all a,b in H, ab^(-1) in H",
            proof="Standard subgroup criterion proof",
            tags=["group_theory", "subgroup", "criterion"],
            complexity=3,
            source="Abstract Algebra",
            dependencies=["group_identity"]
        ),
        Lemma(
            id="ring_distributive",
            statement="In any ring R, multiplication distributes over addition",
            proof="Follows from ring axioms",
            tags=["ring_theory", "algebra", "distributive"],
            complexity=2,
            source="Abstract Algebra",
            dependencies=[]
        ),
        Lemma(
            id="field_inverses",
            statement="In any field F, every non-zero element has a multiplicative inverse",
            proof="Follows from field axioms",
            tags=["field_theory", "algebra", "inverses"],
            complexity=3,
            source="Abstract Algebra",
            dependencies=["ring_distributive"]
        ),
        Lemma(
            id="continuity_epsilon_delta",
            statement="A function f is continuous at x if for every ε > 0, there exists δ > 0 such that |x - y| < δ implies |f(x) - f(y)| < ε",
            proof="Definition of continuity",
            tags=["analysis", "continuity", "epsilon_delta"],
            complexity=4,
            source="Real Analysis",
            dependencies=[]
        ),
        Lemma(
            id="limit_uniqueness",
            statement="Limits of sequences in metric spaces are unique",
            proof="Standard uniqueness proof using triangle inequality",
            tags=["analysis", "limits", "uniqueness"],
            complexity=3,
            source="Real Analysis",
            dependencies=["continuity_epsilon_delta"]
        ),
        Lemma(
            id="compact_heine_borel",
            statement="A subset of R^n is compact iff it is closed and bounded",
            proof="Heine-Borel theorem proof",
            tags=["topology", "compactness", "heine_borel"],
            complexity=5,
            source="Topology",
            dependencies=["limit_uniqueness"]
        ),
        Lemma(
            id="connected_components",
            statement="Connected components of a topological space are maximal connected subsets",
            proof="Standard connected components proof",
            tags=["topology", "connectedness", "components"],
            complexity=4,
            source="Topology",
            dependencies=["compact_heine_borel"]
        )
    ]


class LemmaRetriever:
    """Vector database for lemma retrieval"""
    
    def __init__(
        self,
        db_path: str = "./data/vector_db",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.7,
        premise_similarity_threshold: Optional[float] = None,
    ):
        self.db_path = db_path
        self.embedding_model_name = embedding_model_name
        self.similarity_threshold = similarity_threshold
        # batch_retrieve serves premise selection (PGTM, DPPS refresh), which
        # ranks and fuses candidates downstream; retrieve_lemmas alone keeps
        # the stricter threshold for autoformalization few-shot exemplars.
        self.premise_similarity_threshold = (
            similarity_threshold if premise_similarity_threshold is None else premise_similarity_threshold
        )
        self.embedding_model = None
        self.client = None
        self.logger = logging.getLogger(__name__)
        self._initialize()
    
    def _initialize(self):
        """Initialize the vector database and embedding model"""
        # Create database directory
        Path(self.db_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            cache_folder=os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=self.db_path)
        
        self.logger.info(f"Initializing ChromaDB client at {self.db_path} with collection 'mathematical_lemmas'")
        self.collection = self.client.get_or_create_collection(
            name="mathematical_lemmas",
            metadata={"description": "Mathematical lemmas for proof assistance"}
        )
        
        self.logger.info("Database and embedding model initialization complete")
        ai_logger.log_model_call(
            self.embedding_model_name,
            0,  # No tokens for embedding model
            0
        )
    
    def add_lemmas(self, lemmas: List[Lemma]):
        """Add lemmas to the vector database"""
        if not lemmas:
            return
        
        # Compute embeddings
        texts = [lemma.statement for lemma in lemmas]
        embeddings = self.embedding_model.encode(texts)
        
        # Prepare data for insertion
        ids = [lemma.id for lemma in lemmas]
        documents = [lemma.statement for lemma in lemmas]
        metadatas = []
        
        for lemma in lemmas:
            metadata = {
                "statement": lemma.statement,
                "tags": ",".join(lemma.tags),
                "complexity": str(lemma.complexity),
                "source": lemma.source,
                "dependencies": ",".join(lemma.dependencies)
            }
            metadatas.append(metadata)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        ai_logger.log_vector_search(
            f"Added {len(lemmas)} lemmas to database",
            ids,
            [1.0] * len(lemmas)
        )
    
    def retrieve_lemmas(
        self,
        query: str,
        top_k: int = 10,
        filter_tags: Optional[List[str]] = None,
        min_similarity: Optional[float] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant lemmas for a query
        
        Args:
            query: Query text (subgoal statement)
            top_k: Number of lemmas to retrieve
            filter_tags: Optional tags to filter lemmas
            min_similarity: Score floor for this call; defaults to
                ``similarity_threshold``. ``batch_retrieve`` passes
                ``premise_similarity_threshold``.
            
        Returns:
            RetrievalResult with lemmas and scores
        """
        import time
        
        start_time = time.time()
        threshold = self.similarity_threshold if min_similarity is None else min_similarity
        
        # Compute query embedding
        self.logger.info(f"Step 3.1: Computing query embedding for: {query[:50]}...")
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Build filter if tags provided
        self.logger.info("Step 3.2: Querying ChromaDB collection")
        where_filter = None
        if filter_tags:
            where_filter = {"tags": {"$contains": filter_tags[0]}}
            for tag in filter_tags[1:]:
                where_filter["tags"]["$contains"] = tag
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_filter
        )
        
        # Parse results
        lemmas = []
        scores = []
        
        if results["documents"]:
            for i, (doc_id, doc, metadata, distance) in enumerate(
                zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0]
                )
            ):
                # Convert distance to similarity score
                similarity = 1.0 / (1.0 + distance)
                
                if similarity >= threshold:
                    lemma = Lemma(
                        id=doc_id,
                        statement=doc,
                        proof=metadata.get("proof", ""),
                        tags=metadata.get("tags", "").split(","),
                        complexity=int(metadata.get("complexity", "3")),
                        source=metadata.get("source", ""),
                        dependencies=metadata.get("dependencies", "").split(",")
                    )
                    lemmas.append(lemma)
                    scores.append(similarity)
        
        retrieval_time = time.time() - start_time
        self.logger.info(f"Step 3.3: Retrieval complete ({len(lemmas)} lemmas found in {retrieval_time:.3f}s)")
        
        result = RetrievalResult(
            lemmas=lemmas,
            scores=scores,
            query_embedding=query_embedding,
            retrieval_time=retrieval_time
        )
        
        ai_logger.log_vector_search(
            query,
            [lemma.id for lemma in lemmas],
            scores
        )
        
        return result
    
    def batch_retrieve(
        self,
        queries: List[str],
        top_k: int = 10
    ) -> List[RetrievalResult]:
        """Retrieve lemmas for multiple queries"""
        results = []
        
        for query in queries:
            result = self.retrieve_lemmas(query, top_k, min_similarity=self.premise_similarity_threshold)
            results.append(result)
        
        return results
    
    def get_lemma_by_id(self, lemma_id: str) -> Optional[Lemma]:
        """Get a specific lemma by ID"""
        results = self.collection.get(ids=[lemma_id])
        
        if results["documents"]:
            metadata = results["metadatas"][0]
            return Lemma(
                id=lemma_id,
                statement=results["documents"][0],
                proof=metadata.get("proof", ""),
                tags=metadata.get("tags", "").split(","),
                complexity=int(metadata.get("complexity", "3")),
                source=metadata.get("source", ""),
                dependencies=metadata.get("dependencies", "").split(",")
            )
        
        return None
    
    def update_lemma(self, lemma: Lemma):
        """Update an existing lemma"""
        # Compute new embedding
        embedding = self.embedding_model.encode([lemma.statement])[0]
        
        # Update in collection
        self.collection.update(
            ids=[lemma.id],
            embeddings=[embedding.tolist()],
            documents=[lemma.statement],
            metadatas=[{
                "statement": lemma.statement,
                "tags": ",".join(lemma.tags),
                "complexity": str(lemma.complexity),
                "source": lemma.source,
                "dependencies": ",".join(lemma.dependencies)
            }]
        )
    
    def delete_lemma(self, lemma_id: str):
        """Delete a lemma from the database"""
        self.collection.delete(ids=[lemma_id])
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        count = self.collection.count()
        
        # Get metadata for analysis
        all_results = self.collection.get(include=["metadatas"])
        
        stats = {
            "total_lemmas": count,
            "embedding_model": self.embedding_model_name,
            "similarity_threshold": self.similarity_threshold,
            "premise_similarity_threshold": self.premise_similarity_threshold,
        }
        
        if all_results["metadatas"]:
            complexities = [int(m.get("complexity", "3")) for m in all_results["metadatas"]]
            tags = []
            for m in all_results["metadatas"]:
                tags.extend(m.get("tags", "").split(","))
            
            stats.update({
                "avg_complexity": np.mean(complexities) if complexities else 0,
                "unique_tags": len(set(tags)),
                "tag_distribution": dict(Counter(tags))
            })
        
        return stats
    
    def save_database(self):
        """Persist the database to disk (Handled automatically by PersistentClient)"""
        pass
    
    def load_sample_lemmas(self):
        """Load sample mathematical lemmas for demonstration"""
        sample_lemmas = sample_lemmas_for_demo()

        self.add_lemmas(sample_lemmas)
        ai_logger.log_vector_search(
            "Loaded sample lemmas",
            [lemma.id for lemma in sample_lemmas],
            [1.0] * len(sample_lemmas)
        )


class SmartLemmaRetriever:
    """Enhanced lemma retriever with query expansion and reranking"""
    
    def __init__(self, retriever: LemmaRetriever):
        self.retriever = retriever
        self.logger = logging.getLogger(__name__)
    
    def expand_query(self, query: str) -> List[str]:
        """Expand query with synonyms and related terms"""
        # Simple query expansion - in practice, this would use WordNet or similar
        expansions = [query]
        
        # Add mathematical synonyms
        synonym_map = {
            "prove": ["show", "demonstrate", "establish"],
            "group": ["algebraic structure", "set with operation"],
            "ring": ["algebraic ring", "set with two operations"],
            "field": ["algebraic field", "division ring"],
            "continuous": ["continuity", "smooth"],
            "limit": ["convergence", "approach"],
            "compact": ["bounded and closed", "finite subcover"],
            "connected": ["path-connected", "whole"]
        }
        
        words = query.lower().split()
        for word in words:
            if word in synonym_map:
                expansions.extend(synonym_map[word])
        
        return list(set(expansions))  # Remove duplicates
    
    def retrieve_with_expansion(
        self,
        query: str,
        top_k: int = 10,
        expansion_weight: float = 0.3
    ) -> RetrievalResult:
        """Retrieve lemmas using query expansion and reranking"""
        # Get expanded queries
        self.logger.info(f"Smart Retrieval: Expanding query '{query[:30]}...'")
        expanded_queries = self.expand_query(query)
        self.logger.info(f"Query expanded into {len(expanded_queries)} variations")
        
        # Retrieve for each expanded query
        all_results = []
        for expanded_query in expanded_queries:
            result = self.retriever.retrieve_lemmas(expanded_query, top_k)
            all_results.append(result)
        
        # Combine and rerank results
        combined_lemmas = {}
        
        for result in all_results:
            for lemma, score in zip(result.lemmas, result.scores):
                if lemma.id in combined_lemmas:
                    # Combine scores (original query gets higher weight)
                    if expanded_query == query:
                        combined_lemmas[lemma.id]["score"] += score * (1 + expansion_weight)
                    else:
                        combined_lemmas[lemma.id]["score"] += score * expansion_weight
                else:
                    combined_lemmas[lemma.id] = {
                        "lemma": lemma,
                        "score": score * (1 + expansion_weight) if expanded_query == query else score * expansion_weight
                    }
        
        # Sort by combined score
        sorted_items = sorted(
            combined_lemmas.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )
        
        # Extract top k
        final_lemmas = [item[1]["lemma"] for item in sorted_items[:top_k]]
        final_scores = [item[1]["score"] for item in sorted_items[:top_k]]
        
        return RetrievalResult(
            lemmas=final_lemmas,
            scores=final_scores,
            query_embedding=all_results[0].query_embedding,
            retrieval_time=sum(r.retrieval_time for r in all_results)
        )
