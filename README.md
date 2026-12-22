# Sovereign Bill Summarizer

Summarizes California bills (BillSum) with models running locally through Ollama,
so bill text is not sent to an outside AI service.

## Results (first 5 ca_test bills)

| Model | ROUGE-1 | ROUGE-L |
|---|---|---|
| llama3.2:3b | 0.37 | 0.19 |
| qwen2.5:3b | 0.40 | 0.19 |

## Limitations
- Only 5 bills, so the difference between models is not conclusive
- Only the first 6,000 characters of each bill are used
- ROUGE measures word overlap, not factual accuracy

## Run
    pip install ollama datasets rouge-score
    ollama pull llama3.2:3b
    python first_summary.py
