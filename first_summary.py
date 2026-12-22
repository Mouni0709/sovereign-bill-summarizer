import time
from datasets import load_dataset
from rouge_score import rouge_scorer
import ollama

MODEL = "llama3.2:3b"
bills = load_dataset("FiscalNote/billsum", split="ca_test[:5]")
scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
r1, rl = [], []

for i, bill in enumerate(bills, 1):
    start = time.time()
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Summarize this bill in 5 sentences:\n\n" + bill["text"][:6000]}],
        options={"num_ctx": 8192},
    )
    seconds = time.time() - start
    s = scorer.score(bill["summary"], response["message"]["content"])
    r1.append(s["rouge1"].fmeasure)
    rl.append(s["rougeL"].fmeasure)
    print(f"Bill {i}: rouge1={r1[-1]:.2f} rougeL={rl[-1]:.2f} time={seconds:.0f}s")

print(f"\n{MODEL} average: rouge1={sum(r1)/len(r1):.2f} rougeL={sum(rl)/len(rl):.2f}")
