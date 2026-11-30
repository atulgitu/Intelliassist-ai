"""
Evaluation script.
Runs a fixed set of test questions on the sample documents and checks:
  - Retrieval: is the right chunk found? (Hit@1, Hit@k, MRR)
  - Answers (only if GOOGLE_API_KEY is set): does the answer contain the
    expected fact, and does it refuse questions that are not in the docs?

Usage:
    python evaluate.py               -> runs both TF-IDF and BERT
    python evaluate.py --mode tfidf  -> only TF-IDF
Results are saved in eval_results.csv
"""

import argparse
import csv
import time
from pathlib import Path

from rag.loader import load_file
from rag.vectorstore import make_store, split_into_chunks

# (question, expected file, a word/phrase that must be in the right chunk / answer)
TEST_SET = [
    ("What is the minimum attendance needed to sit in the exam?", "student_handbook.pdf", "75"),
    ("How many marks are internal assessment worth?", "student_handbook.pdf", "50"),
    ("What is the fee for re-evaluation?", "student_handbook.pdf", "500"),
    ("How many books can I borrow from the library?", "student_handbook.pdf", "4"),
    ("What time do hostel gates close?", "student_handbook.pdf", "10:30"),
    ("What CGPA do I need for a 50 percent fee waiver?", "student_handbook.pdf", "9.0"),
    ("Within how many hours must the committee act on a ragging complaint?", "student_handbook.pdf", "24"),
    ("When is the cultural fest held?", "student_handbook.pdf", "October"),
    ("How many paid leaves does an employee get in a year?", "company_hr_policy.docx", "18"),
    ("Can unused leaves be carried forward?", "company_hr_policy.docx", "10"),
    ("When do I need a doctor's certificate for sick leave?", "company_hr_policy.docx", "2 days"),
    ("How many days can I work from home in a week?", "company_hr_policy.docx", "2 days"),
    ("What is the notice period after confirmation?", "company_hr_policy.docx", "60"),
    ("How much internet bill is reimbursed?", "company_hr_policy.docx", "1,000"),
    ("What do customers complain about the most?", "customer_reviews.txt", "support"),
    ("How long does the battery last?", "customer_reviews.txt", "hours"),
    ("How fast is the charging?", "customer_reviews.txt", "10 minutes"),
    # paraphrased questions (words are different from the document)
    ("Am I allowed to keep an electric kettle in my room?", "student_handbook.pdf", "kettle"),
    ("What happens if I return a book late?", "student_handbook.pdf", "Rs. 5"),
    ("How much time off do new fathers get?", "company_hr_policy.docx", "paternity"),
]

# these are NOT in any document, the bot should say it could not find it
OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Who won the cricket world cup in 2011?",
    "What is the salary of a software engineer at NovaSoft?",
]


def load_samples(folder="sample_docs"):
    pages = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in (".pdf", ".txt", ".docx"):
            pages.extend(load_file(path.name, path.read_bytes()))
    return pages


def eval_retrieval(store, k=4):
    rows, hit1, hitk, rr = [], 0, 0, 0.0
    for q, src, key in TEST_SET:
        results = store.search(q, k=k)
        rank = None
        for i, r in enumerate(results, start=1):
            if r["source"] == src and key.lower() in r["text"].lower():
                rank = i
                break
        hit1 += rank == 1
        hitk += rank is not None
        rr += 1 / rank if rank else 0
        rows.append({"question": q, "expected_source": src, "rank_of_correct_chunk": rank or "-",
                     "top_score": results[0]["score"] if results else 0})
    n = len(TEST_SET)
    metrics = {"hit@1": round(hit1 / n, 2), f"hit@{k}": round(hitk / n, 2), "MRR": round(rr / n, 2)}
    return metrics, rows


def eval_answers(store, llm, k=4):
    from rag.chain import answer_question
    correct, refused, rows = 0, 0, []
    for q, _, key in TEST_SET:
        ans = answer_question(q, store, llm, k=k)["answer"]
        ok = key.lower() in ans.lower()
        correct += ok
        rows.append({"question": q, "answer": ans.replace("\n", " "), "correct": ok})
        time.sleep(1)  # free tier has a per-minute limit
    for q in OUT_OF_SCOPE:
        ans = answer_question(q, store, llm, k=k)["answer"]
        ok = "could not find" in ans.lower()
        refused += ok
        rows.append({"question": q, "answer": ans.replace("\n", " "), "correct": ok})
        time.sleep(1)
    return {"answer_accuracy": round(correct / len(TEST_SET), 2),
            "out_of_scope_refusal": f"{refused}/{len(OUT_OF_SCOPE)}"}, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tfidf", "bert", "both"], default="both")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    pages = load_samples()
    chunks = split_into_chunks(pages)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks\n")

    modes = ["tfidf", "bert"] if args.mode == "both" else [args.mode]
    all_rows = []
    for mode in modes:
        store = make_store(mode)
        t0 = time.time()
        store.build(chunks)
        build_time = time.time() - t0
        metrics, rows = eval_retrieval(store, k=args.k)
        print(f"== {store.name} ==  (index built in {build_time:.2f}s)")
        print("  ", metrics)
        for r in rows:
            r["method"] = store.name
        all_rows += rows

    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "question", "expected_source",
                                               "rank_of_correct_chunk", "top_score"])
        writer.writeheader()
        writer.writerows(all_rows)
    print("\nPer-question results saved to eval_results.csv")

    from rag.llm import get_llm
    llm = get_llm()
    if llm:
        print("\nChecking full answers with Gemini (BERT retrieval)...")
        metrics, rows = eval_answers(make_store_built("bert", chunks), llm, k=args.k)
        print("  ", metrics)
        with open("eval_answers.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["question", "answer", "correct"])
            writer.writeheader()
            writer.writerows(rows)
        print("Answers saved to eval_answers.csv")
    else:
        print("\n(No GOOGLE_API_KEY found, so answer check was skipped.)")


def make_store_built(mode, chunks):
    store = make_store(mode)
    store.build(chunks)
    return store


if __name__ == "__main__":
    main()
