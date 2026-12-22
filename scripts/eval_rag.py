"""Compare keyword (BM25), meaning (FAISS) and hybrid search: python scripts/eval_rag.py

Recall@k: how often a passage that answers the question is in the first k results.
The questions were written before the first run and the search was not tuned on them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from db.database import ensure_seeded
from rag.hybrid import get_index, rrf

QUESTIONS = [
    ("Can I come to my room at 10 in the morning?", {"Early check-in", "Check-in time"}),
    ("My flight lands at midnight, will someone be there?", {"Late arrival", "Phone and email"}),
    ("I want to stay in the room until 1 PM on the last day", {"Late check-out"}),
    ("Is a PAN card accepted?", {"ID proof required"}),
    ("Do kids have their own place to swim?", {"Swimming pool"}),
    ("How much for a massage?", {"Spa and massage"}),
    ("Do you serve Jain meals?", {"Restaurant"}),
    ("Is the morning meal included in the price?", {"Breakfast"}),
    ("Can I order food to my room at night?", {"Room service"}),
    ("Will the internet handle my office video calls?", {"Wi-Fi and internet"}),
    ("Can you send a cab to the airport?", {"Airport pickup and taxi"}),
    ("Can I charge my electric car?", {"Parking"}),
    ("Where can I work out?", {"Gym and fitness"}),
    ("Can someone wash my clothes?", {"Laundry"}),
    ("My father uses a wheelchair", {"Accessibility"}),
    ("What happens if I don't show up?", {"Cancellation and refund policy"}),
    ("Do I have to pay in advance?", {"Payment methods"}),
    ("Do you have a cot for my baby?", {"Children"}),
    ("Can I smoke on the balcony?", {"Smoking and alcohol"}),
    ("Can my friend visit me in the evening?", {"Visitors"}),
    ("Me and my girlfriend are not married, is that a problem?", {"Unmarried couples"}),
    ("How far is Baga?", {"Beaches", "Markets and nightlife"}),
    ("Where can I rent a bike?", {"Scooter rental and tours"}),
    ("Which railway station is closest?", {"How to reach us"}),
]


def main() -> None:
    ensure_seeded(settings.db_path)
    index = get_index()
    names = ("BM25 only", "FAISS only", "Hybrid (RRF)")
    hits = {name: {1: 0, 3: 0} for name in names}
    for question, answers in QUESTIONS:
        assert answers <= {c.title for c in index.chunks}, answers
        dense, sparse, _ = index.rank(question)
        missed = []
        for name, order in zip(names, (sparse, dense, rrf([dense, sparse]))):
            titles = [index.chunks[i].title for i in order]
            for k in hits[name]:
                hits[name][k] += bool(answers & set(titles[:k]))
            if not answers & set(titles[:3]):
                missed.append(name)
        if missed:
            print(f"missed in top 3 by {', '.join(missed)}: {question}")

    total = len(QUESTIONS)
    print(f"\n| Search ({total} questions) | Recall@1 | Recall@3 |\n|---|---|---|")
    for name in names:
        print(f"| {name} | {hits[name][1] / total:.0%} ({hits[name][1]}/{total}) "
              f"| {hits[name][3] / total:.0%} ({hits[name][3]}/{total}) |")
    refused = [q for q, _ in QUESTIONS if not index.search(q)["found"]]
    print(f"\nWrongly answered 'not found': {len(refused)}/{total} {refused}")


if __name__ == "__main__":
    main()
