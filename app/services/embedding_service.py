from typing import List
from langchain_openai import OpenAIEmbeddings
from app.config.settings import settings


class EmbeddingService:
    def __init__(self, model_name: str = "text-embedding-3-small", dimension: int | None = None):
        self.dimension = dimension or settings.embedding_dimension
        
        # Initialize LangChain's OpenAI Embeddings engine
        self.embeddings_model = OpenAIEmbeddings(
            model=model_name,
            openai_api_key=settings.openai_api_key,
            # Native support to truncate embedding vectors to your exact configuration
            dimensions=self.dimension if "text-embedding-3" in model_name else None,
            # Production resilience parameters
            max_retries=3,
            request_timeout=30.0
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
            
        # LangChain chunks text internally to respect OpenAI's 2048-document batch limit
        embeddings = self.embeddings_model.embed_documents(texts)
        
        # Enforce dimensionality if using older models (like text-embedding-ada-002)
        if "text-embedding-3" not in self.embeddings_model.model:
            return [embedding[: self.dimension] for embedding in embeddings]
            
        return embeddings

    async def embed_async(self, texts: List[str]) -> List[List[float]]:
        """Asynchronous execution for high-throughput web frameworks like FastAPI."""
        if not texts:
            return []
        return await self.embeddings_model.aembed_documents(texts)




# from typing import List
# from langchain_community.embeddings import HuggingFaceEmbeddings
# # Alternative for cloud: from langchain_openai import OpenAIEmbeddings
# from app.config.settings import settings


# class EmbeddingService:
#     def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", dimension: int | None = None):
#         self.dimension = dimension or settings.embedding_dimension
        
#         # Initialize LangChain's managed embedding wrapper
#         # It automatically handles GPU/CPU targeting and mean pooling internally
#         self.embeddings_model = HuggingFaceEmbeddings(
#             model_name=model_name,
#             model_kwargs={'device': 'cuda'},  # Change to 'cpu' if no GPU is available
#             encode_kwargs={'normalize_embeddings': True} # Keeps vectors unit-length
#         )

#     def embed(self, texts: List[str]) -> List[List[float]]:
#         if not texts:
#             return []
            
#         # LangChain automatically handles internal batching for large arrays
#         embeddings = self.embeddings_model.embed_documents(texts)
        
#         # Enforce dimension limits if explicitly required by config
#         return [embedding[: self.dimension] for embedding in embeddings]
