from langchain_core.tools import tool
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
import os

vector_store = PGVector(
    collection_name="foods",
    connection=os.getenv("DATABASE_URL_SQLALCHEMY"),
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
)

@tool
def search_food(query: str) -> str:
    """Busca informações nutricionais de um alimento na base TBCA.
    Use quando o usuário mencionar um alimento e quiser saber calorias.
    O parâmetro query deve ser o nome do alimento em português.
    """

    results = vector_store.similarity_search(query, k=3)

    if not results:
        return "Alimento não encontrado na base."
    return "\n".join([doc.page_content for doc in results])