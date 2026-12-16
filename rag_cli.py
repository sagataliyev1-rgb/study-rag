from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_questions(file_path: str) -> list[str]:
    raw_text = Path(file_path).read_text(encoding="utf-8")
    parts = [q.strip() for q in raw_text.split("<questiont>") if q.strip()]
    return parts


def build_index(questions: list[str]):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(questions)
    return vectorizer, matrix


def search_questions(
    query: str,
    questions: list[str],
    vectorizer,
    matrix,
    top_k: int = 3,
    min_score: float = 0.05,
):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append((int(idx) + 1, score, questions[idx]))
    return results


def main():
    questions = load_questions("data/questions_block1.txt")
    vectorizer, matrix = build_index(questions)

    print(f"Загружено вопросов: {len(questions)}. Введите запрос (или 'exit' для выхода):\n")
    while True:
        query = input("Вопрос / тема > ").strip()
        if not query or query.lower() == "exit":
            break
        results = search_questions(query, questions, vectorizer, matrix, top_k=3)
        if not results:
            print("\nПодходящих вопросов с заметным совпадением не найдено. Попробуй другие ключевые слова.\n")
            continue

        print("\nНаиболее близкие вопросы:")
        for num, score, q_text in results:
            clean_q = " ".join(q_text.split())
            print(f"  [{num}] (score: {score:.3f}) {clean_q}")
        print()


if __name__ == "__main__":
    main()