# Input Evaluasi RAGAS untuk LightRAG 2-Lapis (Tahap 4)

Letakkan file CSV keluaran batch query dari pipeline LightRAG 2-Lapis di folder ini dengan nama:

```text
hasil_query_lightrag_2lapis.csv
```

File tersebut dihasilkan dari repositori `lightrag_ragas` pada tahap `7_query_dan_evaluasi/hasil/hasil_query_lightrag_2lapis.csv` dengan kolom standar (`background_scenario`, `question`, `ground_truth`, `answer`, `context`).

Setelah file tersedia, jalankan evaluasi 5 model LLM judge (GPT-4o, Gemma 3:12B, Gemma 4:26B, Gemma 4:31B, Qwen 4) di HPC dari root repositori `ragas_eval`:

```bash
export OPENAI_API_KEY="sk-..."
sbatch --export=ALL 4_ragas_untuk_lightrag/proses/run_ragas_lightrag_5models.sbatch all
```
