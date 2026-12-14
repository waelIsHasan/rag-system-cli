import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "company_policies"

# تحميل النموذج وقاعدة البيانات مرة واحدة عند تشغيل البرنامج
model = SentenceTransformer(MODEL_NAME , cache_folder="./models")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)


def retrieve(query: str, top_k: int = 3, min_similarity: float = 0.75) -> list[dict]:
    """
    البحث عن أقرب الفقرات للسؤال وتصفيتها حسب الحد الأدنى للتشابه.
    """
    # 1. تحويل السؤال إلى متجه باستخدام بادئة "query: "
    query_embedding = model.encode(
        f"query: {query}", normalize_embeddings=True
    ).tolist()

    # 2. الاستعلام من ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB تُرجع المسافة (distance)، ونحولها إلى نسبة تشابه (similarity)
        similarity = 1.0 - dist

        if similarity >= min_similarity:
            retrieved_chunks.append(
                {
                    "text": doc,
                    "similarity": round(similarity, 4),
                    "metadata": meta,
                }
            )

    return retrieved_chunks


if __name__ == "__main__":
    print("محرك البحث جاهز! اكتب سؤالك (أو اكتب 'خروج' للإنهاء):\n")
    while True:
        user_query = input("سؤالك: ").strip()
        if user_query.lower() in {"خروج", "exit", "quit"}:
            break
        if not user_query:
            continue

        matches = retrieve(user_query, top_k=3, min_similarity=0.75)

        if not matches:
            print("لم يتم العثور على فقرات ذات صلة كافية في الملف.\n")
            continue

        print(f"\nتم العثور على {len(matches)} نتائج:")
        for i, item in enumerate(matches, start=1):
            print(f"\n[{i}] التشابه: {item['similarity']} | المصدر: {item['metadata']['source']}")
            print(item["text"])
        print("\n" + "-" * 50 + "\n")