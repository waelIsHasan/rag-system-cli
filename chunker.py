from pathlib import Path


def load_text(file_path: str) -> str:
    """قراءة الملف النصي بترميز UTF-8 وتنظيف المسافات الزائدة."""
    text = Path(file_path).read_text(encoding="utf-8")
    # إزالة الأسطر الفارغة المتكررة والحفاظ على بنية الفقرات
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """
    تقطيع النص مع احترام حدود الأسطر أولاً لتجنب قص الجمل العربية من المنتصف.
    إذا تجاوز سطر واحد chunk_size يتم تقسيمه بنافذة منزلقة (Sliding Window).
    """
    paragraphs = text.split("\n")
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        # إذا كان السطر وحده أكبر من الحجم المطلوب، نقطعه مع تداخل
        if len(para) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end].strip())
                start += chunk_size - overlap
            continue

        # إذا أضفنا الفقرة للقطعة الحالية وبقيت ضمن الحد المسموح
        if len(current_chunk) + len(para) + 1 <= chunk_size:
            current_chunk = f"{current_chunk}\n{para}".strip()
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # أخذ جزء من نهاية القطعة السابقة كـ Overlap للحفاظ على السياق
            overlap_text = current_chunk[-overlap:] if overlap > 0 else ""
            current_chunk = f"{overlap_text}\n{para}".strip()

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


if __name__ == "__main__":
    raw_text = load_text("data/policy.txt")
    chunks = chunk_text(raw_text, chunk_size=200, overlap=30)

    print(f"عدد القطع الناتجة: {len(chunks)}\n")
    for idx, chunk in enumerate(chunks, start=1):
        print(f"--- Chunk {idx} (الطول: {len(chunk)} حرف) ---")
        print(chunk)
        print()
