import json
import os
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

COLLECTION_NAME = "foods"
DATABASE_URL = os.getenv("DATABASE_URL_SQLALCHEMY")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = PGVector(
    collection_name=COLLECTION_NAME,
    connection=DATABASE_URL,
    embeddings=embeddings,
)

with open("tbca.json", "r") as f:
    data = json.load(f)

texts = []
for item in data:
    desc = item["descricao"]
    nutrients = {}
    for n in item.get("nutrientes", []):
        if n["Componente"] == "Energia" and n["Unidades"] == "kcal":
            nutrients["kcal"] = n["Valor por 100g"]
        elif n["Componente"] == "Proteína":
            nutrients["proteina"] = n["Valor por 100g"]
        elif n["Componente"] == "Lipídios":
            nutrients["gordura"] = n["Valor por 100g"]
        elif n["Componente"] == "Carboidrato total":
            nutrients["carboidrato"] = n["Valor por 100g"]

    text = (
        f"{desc} (100g): {nutrients.get('kcal', '?')} kcal, "
        f"{nutrients.get('proteina', '?')}g proteína, "
        f"{nutrients.get('gordura', '?')}g gordura, "
        f"{nutrients.get('carboidrato', '?')}g carboidrato"
    )
    texts.append(text)

BATCH_SIZE = 100
for i in range(0, len(texts), BATCH_SIZE):
    batch = texts[i:i + BATCH_SIZE]
    vector_store.add_texts(batch)
    print(f"Carregados {min(i + BATCH_SIZE, len(texts))}/{len(texts)}")

print(f"{len(texts)} alimentos carregados!")
