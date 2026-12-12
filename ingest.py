import hashlib
import chromadb
from sentence_transformers import SentenceTransformer
from chunker import load_text, chunk_text

MODEL_NAME = "intfloat/multilingual-e5-small"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "company_policies"


def generate_chunk_id(source: str, index: int, text: str) -> str:
    """توليد معرّف ثابت (Deterministic ID) لمنع تكرار نفس القطعة عند إعادة التشغيل."""
    raw = f"{source}:{index}:{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def ingest_document(file_path: str) -> None:
    print("1. قراءة وتقطيع الملف...")
    raw_text = load_text(file_path)
    chunks = chunk_text(raw_text, chunk_size=200, overlap=30)

    print(f"2. تحميل نموذج التضمين ({MODEL_NAME})...")
    # ملاحظة: سيتم تحميل النموذج مرة واحدة فقط ويُحفظ محلياً في الكاش
    model = SentenceTransformer(MODEL_NAME)

    # نماذج E5 تتطلب البادئة "passage: " للنصوص المخزنة لتحقيق أعلى دقة
    prefixed_chunks = [f"passage: {chunk}" for chunk in chunks]
    embeddings = model.encode(prefixed_chunks, normalize_embeddings=True).tolist()

    print("3. التخزين في ChromaDB...")
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # استخدام تشابه جيب التمام (Cosine Similarity)
    )

    ids = [generate_chunk_id(file_path, i, c) for i, c in enumerate(chunks)]
    metadatas = [
        {"source": file_path, "chunk_index": i, "char_count": len(c)}
        for i, c in enumerate(chunks)
    ]

    # استخدام upsert بدلاً من add لمنع الأخطاء أو التكرار عند إعادة تشغيل السكربت
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,  # نخزن النص الأصلي بدون بادئة "passage: "
        metadatas=metadatas,
    )

    print(f"تمت الفهرسة بنجاح! إجمالي القطع المخزنة في القاعدة: {collection.count()}")


if __name__ == "__main__":
    ingest_document("data/policy.txt")
