import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def load_questions(file_path: str) -> list[str]:
    raw_text = Path(file_path).read_text(encoding="utf-8")
    parts = [q.strip() for q in raw_text.split("<questiont>") if q.strip()]
    return parts


def load_notes(file_path: str) -> dict[str, str]:
    path = Path(file_path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}


def build_index(questions: list[str], model: SentenceTransformer):
    embeddings = model.encode(questions, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def search_questions(
    query: str,
    questions: list[str],
    model: SentenceTransformer,
    embeddings,
    top_k: int = 3,
    min_score: float = 0.25,
):
    query_vec = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    scores = cosine_similarity(query_vec, embeddings).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append((int(idx) + 1, score, questions[idx]))
    return results


def main():
    questions = load_questions("data/questions_block1.txt")
    notes = load_notes("data/notes_block1.json")

    print(f"Загрузка модели эмбеддингов ({MODEL_NAME})...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = build_index(questions, model)

    print(
        f"Готово! Загружено вопросов: {len(questions)}, конспектов: {len(notes)}. "
        "Введите запрос (или 'exit' для выхода):\n"
    )
    while True:
        query = input("Вопрос / тема > ").strip()
        if not query or query.lower() == "exit":
            break
        results = search_questions(query, questions, model, embeddings, top_k=3)
        if not results:
            print(
                "\nПодходящих вопросов с заметным семантическим совпадением не найдено. "
                "Попробуй переформулировать запрос.\n"
            )
            continue

        print("\nНаиболее близкие вопросы:")
        for num, score, q_text in results:
            clean_q = " ".join(q_text.split())
            note = notes.get(str(num))
            print(f"  [{num}] (score: {score:.3f}) {clean_q}")
            if note:
                print(f"      Конспект: {note}")
            else:
                print("      Конспект: пока не добавлен")
        print()


if __name__ == "__main__":
    main()