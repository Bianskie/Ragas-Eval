#!/usr/bin/env python3
"""
run_ragas_eval.py
=================
Evaluator Metrik RAGAS + Ekstraksi Reasoning Lengkap untuk Scenario-Perikanan-QA
(Data Eksperimen M Arjun Dewana: Naive RAG & Federated/MiniRAG).

Mendukung 3 Model LLM Judge sesuai spesifikasi tugas:
  1. OpenAI GPT-4o           : --provider openai --model gpt-4o
  2. Ollama Gemma4:26B       : --provider ollama --model gemma4:26b (think: false)
  3. Ollama Gemma4:31B       : --provider ollama --model gemma4:31b (think: false)

Keluaran (Output) untuk setiap dataset & model judge:
  A. Tiga (3) file CSV terpisah per metrik mengikuti format `contoh_output/`
     beserta output reasoning RAGAS:
     1) faithfulness_perikanan_<system>_<judge>.csv
        Kolom:
        - ID_QA
        - question
        - answer
        - response_<sys_tag>
        - retrieved_contexts_<sys_tag>
        - contexts_<sys_tag>
        - Statements_<sys_tag>
        - Verdicts_Object_<sys_tag>  (list of dicts: [{'statement': ..., 'reason': ..., 'verdict': 1/0}])
        - Verdicts_Score_<sys_tag>   (list of floats: [1.0, 0.0, ...])
        - Faithfulness_Score_<sys_tag>
        - Faithfulness_Reasoning_<sys_tag>
     2) context_recall_perikanan_<system>_<judge>.csv
        Kolom:
        - ID_QA
        - question
        - ground_truth
        - Context_Recall_Score_<sys_tag>
        - Context_Recall_Reasoning_<sys_tag> ({'summary': 'k/N', 'classifications': [{'statement': ..., 'reason': ..., 'attributed': 1/0}]})
     3) answer_correctness_perikanan_<system>_<judge>.csv
        Kolom:
        - ID_QA
        - question
        - response
        - reference
        - Answer_Correctness_Score            (0.75 * f1 + 0.25 * similarity)
        - Answer_Correctness_f1_score
        - Answer_Correctness_similarity_score
        - is_exact_match
        - classification                      ({'TP': [...], 'FP': [...], 'FN': [...], 'reasoning': '...'})
        - f1_details                          ({'tp_count': ..., 'fp_count': ..., 'fn_count': ..., 'precision': ..., 'recall': ..., 'f1': ...})

  B. File CSV Gabungan + Summary mengikuti format `input/perikanan_*_eval_*judge.csv`:
     4) perikanan_<system>_eval_<judge>.csv
     5) perikanan_<system>_eval_<judge>_summary.csv
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm


# ==============================================================================
# 1. PROMPT RAGAS DENGAN REASONING EKSPLISIT (BAHASA INDONESIA)
# ==============================================================================

STATEMENT_GENERATOR_PROMPT = """Anda adalah evaluator RAGAS pada domain Hukum Perikanan Indonesia.
Pecahlah JAWABAN sistem berikut menjadi kalimat-kalimat pernyataan faktual tunggal (atomic statements) yang berdiri sendiri, jelas, dan tanpa kata ganti yang ambigu.

PERTANYAAN:
{question}

JAWABAN SISTEM:
{response}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "statements": [
    "pernyataan faktual 1",
    "pernyataan faktual 2"
  ]
}}"""

FAITHFULNESS_NLI_PROMPT = """Anda adalah evaluator RAGAS untuk metrik Faithfulness pada domain Hukum Perikanan Indonesia.
Tugas Anda adalah menilai apakah setiap pernyataan (statement) dari jawaban sistem didukung secara faktual oleh KONTEKS yang diberikan.
Untuk setiap pernyataan:
1. Tuliskan alasan penalaran (reason) secara jelas dengan merujuk pada isi konteks.
2. Berikan verdict: 1 jika pernyataan didukung oleh konteks, atau 0 jika tidak didukung / halusinasi.

KONTEKS:
{context}

DAFTAR PERNYATAAN (STATEMENTS):
{statements_json}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "verdicts": [
    {{
      "statement": "<isi pernyataan>",
      "reason": "<penjelasan mengapa pernyataan ini didukung atau tidak didukung oleh konteks>",
      "verdict": 1
    }}
  ]
}}"""

CONTEXT_RECALL_PROMPT = """Anda adalah evaluator RAGAS untuk metrik Context Recall pada domain Hukum Perikanan Indonesia.
Tugas Anda:
1. Pecahlah JAWABAN ACUAN (Ground Truth) menjadi kalimat-kalimat pernyataan/klaim kunci.
2. Untuk setiap pernyataan pada JAWABAN ACUAN, tentukan apakah informasi tersebut dapat ditemukan atau diatribusikan pada KONTEKS yang diambil sistem.
3. Berikan alasan penalaran (reason) yang jelas dan nilai attributed: 1 jika didukung oleh konteks, atau 0 jika tidak ditemukan di dalam konteks.

PERTANYAAN:
{question}

KONTEKS YANG DIAMBIL (RETRIEVED CONTEXT):
{context}

JAWABAN ACUAN (GROUND TRUTH):
{ground_truth}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "classifications": [
    {{
      "statement": "<kalimat/klaim dari jawaban acuan>",
      "reason": "<alasan mengapa klaim ini ditemukan atau tidak ditemukan di dalam konteks>",
      "attributed": 1
    }}
  ]
}}"""

ANSWER_CORRECTNESS_PROMPT = """Anda adalah evaluator RAGAS untuk metrik Answer Correctness pada domain Hukum Perikanan Indonesia.
Bandingkan pernyataan-pernyataan faktual dalam JAWABAN SISTEM (response) terhadap JAWABAN ACUAN (reference / ground truth) untuk PERTANYAAN berikut.

Klasifikasikan setiap pernyataan ke dalam tiga kategori:
- TP (True Positive): Pernyataan yang ada di JAWABAN SISTEM dan didukung/sesuai dengan JAWABAN ACUAN.
- FP (False Positive): Pernyataan yang ada di JAWABAN SISTEM tetapi TIDAK didukung atau bertentangan dengan JAWABAN ACUAN.
- FN (False Negative): Pernyataan penting dari JAWABAN ACUAN yang TIDAK disebutkan di dalam JAWABAN SISTEM.

Selain itu:
- Tuliskan ringkasan penalaran menyeluruh pada field "reasoning" dalam Bahasa Indonesia yang menjelaskan mengapa pernyataan-pernyataan tersebut masuk ke dalam TP, FP, dan FN.
- Berikan nilai "similarity_score" (skala 0.0 hingga 1.0) yang mengukur kemiripan semantik secara keseluruhan antara JAWABAN SISTEM dan JAWABAN ACUAN.

PERTANYAAN:
{question}

JAWABAN SISTEM (RESPONSE):
{response}

JAWABAN ACUAN (REFERENCE / GROUND TRUTH):
{reference}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "TP": [
    {{
      "statement": "<pernyataan TP>",
      "reason": "<alasan mengapa pernyataan ini sesuai dengan jawaban acuan>"
    }}
  ],
  "FP": [
    {{
      "statement": "<pernyataan FP>",
      "reason": "<alasan mengapa pernyataan ini tidak ada atau tidak sesuai dengan jawaban acuan>"
    }}
  ],
  "FN": [
    {{
      "statement": "<pernyataan FN dari jawaban acuan>",
      "reason": "<alasan mengapa klaim dari jawaban acuan ini tidak terjawab di jawaban sistem>"
    }}
  ],
  "reasoning": "<penjelasan lengkap dalam Bahasa Indonesia mengenai klasifikasi TP, FP, dan FN di atas>",
  "similarity_score": 0.85
}}"""


# ==============================================================================
# 2. UTILITAS PEMANGKASAN KONTEKS CERDAS & PEMBERSIH JSON
# ==============================================================================

def _safe_parse_json(text: str) -> Dict[str, Any]:
    """Membersihkan tag <think> atau markdown codefence dan mem-parsing JSON."""
    if not text:
        return {}
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        return json.loads(text)
    except Exception:
        # Coba perbaiki trailing comma sederhana jika ada
        cleaned = re.sub(r",\s*([\]}])", r"\1", text)
        try:
            return json.loads(cleaned)
        except Exception:
            return {}


def prepare_context_for_prompt(raw_context: str, max_chars: int) -> str:
    """
    Menyiapkan teks konteks agar muat di dalam context window LLM.
    Untuk konteks Federated/GraphRAG yang sangat panjang (~150.000 karakter),
    fungsi ini mempertahankan bagian Entities dan mengambil bagian Sources
    hingga batas `max_chars` tercapai.
    """
    if not raw_context or len(raw_context) <= max_chars:
        return raw_context
    half_head = int(max_chars * 0.7)
    half_tail = max_chars - half_head
    return (
        raw_context[:half_head]
        + "\n\n... [KONTEKS DIPADATKAN UNTUK EFISIENSI CONTEXT WINDOW] ...\n\n"
        + raw_context[-half_tail:]
    )


# ==============================================================================
# 3. CLIENT LLM JUDGE & EMBEDDING (OPENAI GPT-4O & OLLAMA GEMMA4 THINK:FALSE)
# ==============================================================================

def call_llm_json(
    prompt: str,
    provider: str = "ollama",
    model: str = "gemma4:26b",
    ollama_host: str = "http://127.0.0.1:11435",
    think: bool = False,
    num_ctx: int = 32768,
    num_predict: int = 2048,
    max_retries: int = 4,
) -> Dict[str, Any]:
    """
    Memanggil OpenAI Chat Completions API (gpt-4o) atau Ollama Chat API
    (gemma4:26b / gemma4:31b dengan parameter `"think": False`).
    Dilengkapi mekanisme retry & fallback `num_ctx` otomatis jika terjadi OOM/500.
    """
    if provider == "openai" or model.lower().startswith("gpt-"):
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY belum di-set! Jalankan:\n"
                "  export OPENAI_API_KEY='sk-...' (Linux/HPC)\n"
                "  $env:OPENAI_API_KEY='sk-...'   (Windows PowerShell)"
            )
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Anda adalah evaluator metrik RAGAS domain Hukum Perikanan Indonesia. "
                                    "Selalu keluarkan respons HANYA dalam format JSON valid."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.0,
                    },
                    timeout=180,
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = _safe_parse_json(content)
                if parsed:
                    return parsed
            except Exception as e:
                last_err = e
                wait_s = attempt * 4
                print(f"[RETRY OpenAI {attempt}/{max_retries}] Menunggu {wait_s}s ({e})", flush=True)
                time.sleep(wait_s)
        raise RuntimeError(f"Gagal memanggil OpenAI {model} setelah {max_retries} percobaan: {last_err}")

    # Provider: Ollama (/api/chat) dengan "think": False
    base_url = ollama_host.rstrip("/")
    if not base_url.startswith("http://") and not base_url.startswith("https://"):
        base_url = f"http://{base_url}"
    chat_url = f"{base_url}/api/chat"

    current_ctx = num_ctx
    current_prompt = prompt
    last_err = None

    for attempt in range(1, max_retries + 1):
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Anda adalah evaluator metrik RAGAS domain Hukum Perikanan Indonesia. "
                        "Selalu keluarkan respons HANYA dalam format JSON valid."
                    ),
                },
                {"role": "user", "content": current_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": bool(think),  # Wajib False untuk gemma4:26b & gemma4:31b think:false
            "options": {
                "temperature": 0.0,
                "num_ctx": current_ctx,
                "num_predict": num_predict,
            },
        }
        try:
            resp = requests.post(chat_url, json=payload, timeout=360)
            if resp.status_code == 404:
                raise RuntimeError(
                    f"HTTP 404 dari Ollama ({chat_url}): {resp.text.strip()}\n"
                    f"[SOLUSI] Pastikan model '{model}' sudah di-pull di server Ollama:\n"
                    f"  OLLAMA_HOST={base_url} ollama pull {model}"
                )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("message", {}).get("content", "") or data.get("response", "")
            parsed = _safe_parse_json(content)
            if parsed:
                return parsed
            raise ValueError(f"Output JSON kosong atau tidak valid: {content[:200]}")
        except Exception as e:
            last_err = e
            wait_s = attempt * 5
            print(
                f"[RETRY Ollama {model} {attempt}/{max_retries}] (num_ctx={current_ctx}) "
                f"Menunggu {wait_s}s setelah error: {e}",
                flush=True,
            )
            # Jika gagal karena ukuran konteks terlalu besar / HTTP 500, kurangi panjang prompt & num_ctx
            if len(current_prompt) > 45000:
                current_prompt = prepare_context_for_prompt(current_prompt, max(35000, len(current_prompt) // 2))
            if current_ctx > 16384:
                current_ctx = 16384
            time.sleep(wait_s)

    print(f"[WARNING] Gagal memperoleh JSON valid dari Ollama {model}: {last_err}", flush=True)
    return {}


def compute_embedding_similarity(
    text_a: str,
    text_b: str,
    provider: str = "ollama",
    ollama_host: str = "http://127.0.0.1:11435",
    ollama_embed_model: str = "bge-m3:latest",
    openai_embed_model: str = "text-embedding-3-small",
) -> Optional[float]:
    """
    Menghitung cosine similarity antara `response` dan `reference` menggunakan
    embedding (OpenAI `text-embedding-3-small` atau Ollama `bge-m3:latest`).
    Jika endpoint embedding tidak tersedia, mengembalikan None agar otomatis
    menggunakan `similarity_score` dari LLM Judge.
    """
    if not text_a.strip() or not text_b.strip():
        return 0.0

    # 1. Coba OpenAI Embedding jika provider == openai
    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": openai_embed_model,
                        "input": [text_a[:8000], text_b[:8000]],
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                vec_a = np.array(data[0]["embedding"], dtype=np.float64)
                vec_b = np.array(data[1]["embedding"], dtype=np.float64)
                denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
                if denom > 0:
                    return float(np.clip(np.dot(vec_a, vec_b) / denom, 0.0, 1.0))
            except Exception:
                pass

    # 2. Coba Ollama Embedding (bge-m3:latest)
    base_url = ollama_host.rstrip("/")
    if not base_url.startswith("http://") and not base_url.startswith("https://"):
        base_url = f"http://{base_url}"
    try:
        resp = requests.post(
            f"{base_url}/api/embed",
            json={"model": ollama_embed_model, "input": [text_a[:8000], text_b[:8000]]},
            timeout=60,
        )
        if resp.status_code == 200 and "embeddings" in resp.json():
            embs = resp.json()["embeddings"]
            vec_a = np.array(embs[0], dtype=np.float64)
            vec_b = np.array(embs[1], dtype=np.float64)
            denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
            if denom > 0:
                return float(np.clip(np.dot(vec_a, vec_b) / denom, 0.0, 1.0))
    except Exception:
        pass

    return None


# ==============================================================================
# 4. EVALUATOR 3 METRIK RAGAS PER BARIS (FAITHFULNESS, CONTEXT RECALL, ANSWER CORRECTNESS)
# ==============================================================================

def evaluate_single_row(
    row_idx: int,
    row: Dict[str, Any],
    sys_tag: str,
    provider: str,
    model: str,
    ollama_host: str,
    think: bool,
    num_ctx: int,
    max_context_chars: int,
    embed_model: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Mengevaluasi 1 baris data Scenario-Perikanan-QA dan mengembalikan 4 dictionary:
      1. faith_row   -> mengikuti contoh_output/faithfulness_pelayaran_indo (1).csv
      2. recall_row  -> mengikuti contoh_output/context_recall_pelayaran_indo.csv
      3. correct_row -> mengikuti contoh_output/answer_correctness_pelayaran.csv
      4. combined_row-> mengikuti input/perikanan_*_eval_*judge.csv
    """
    id_qa = int(row.get("ID_QA", row_idx))
    question = str(row.get("Question") or row.get("question") or "").strip()
    bg_scenario = str(row.get("Background_Scenario") or "").strip()
    ground_truth = str(row.get("Ground_Truth") or row.get("ground_truth") or row.get("reference") or "").strip()
    answer = str(row.get("Answer") or row.get("response") or "").strip()
    raw_context = str(row.get("Context") or row.get("contexts") or "").strip()

    prompt_context = prepare_context_for_prompt(raw_context, max_chars=max_context_chars)
    contexts_list_repr = str([raw_context])

    # --------------------------------------------------------------------------
    # METRIK 1: FAITHFULNESS
    # --------------------------------------------------------------------------
    stmt_json = call_llm_json(
        STATEMENT_GENERATOR_PROMPT.format(question=question, response=answer),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=min(num_ctx, 16384),
    )
    statements = stmt_json.get("statements", [])
    if not isinstance(statements, list) or not statements:
        statements = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    statements = [str(s).strip() for s in statements if str(s).strip()]

    nli_json = call_llm_json(
        FAITHFULNESS_NLI_PROMPT.format(
            context=prompt_context,
            statements_json=json.dumps(statements, ensure_ascii=False, indent=2),
        ),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=num_ctx,
    )
    verdicts_raw = nli_json.get("verdicts", [])
    if not isinstance(verdicts_raw, list):
        verdicts_raw = []

    verdicts_object: List[Dict[str, Any]] = []
    verdicts_score: List[float] = []
    faith_explanations: List[str] = []

    for idx_s, v_item in enumerate(verdicts_raw):
        if not isinstance(v_item, dict):
            continue
        stmt_str = str(v_item.get("statement") or (statements[idx_s] if idx_s < len(statements) else "")).strip()
        reason_str = str(v_item.get("reason", "")).strip()
        try:
            v_int = 1 if int(v_item.get("verdict", 0) or 0) >= 1 else 0
        except Exception:
            v_int = 0
        verdicts_object.append(
            {
                "statement": stmt_str,
                "verdict": v_int,
                "reason": reason_str,
            }
        )
        verdicts_score.append(float(v_int))
        tag_ok = "OK" if v_int == 1 else "FAIL"
        faith_explanations.append(f"[{tag_ok}] {stmt_str}: {reason_str}")

    faithfulness_score = float(sum(verdicts_score) / len(verdicts_score)) if verdicts_score else 0.0
    faith_explanation_str = " | ".join(faith_explanations)

    faith_row = {
        "ID_QA": id_qa,
        "question": question,
        "answer": ground_truth,
        f"response_{sys_tag}": answer,
        f"retrieved_contexts_{sys_tag}": contexts_list_repr,
        f"contexts_{sys_tag}": contexts_list_repr,
        f"Statements_{sys_tag}": str([v["statement"] for v in verdicts_object] or statements),
        f"Verdicts_Object_{sys_tag}": str(verdicts_object),
        f"Verdicts_Score_{sys_tag}": str(verdicts_score),
        f"Faithfulness_Score_{sys_tag}": faithfulness_score,
        f"Faithfulness_Reasoning_{sys_tag}": faith_explanation_str,
    }

    # --------------------------------------------------------------------------
    # METRIK 2: CONTEXT RECALL
    # --------------------------------------------------------------------------
    cr_json = call_llm_json(
        CONTEXT_RECALL_PROMPT.format(
            question=question,
            context=prompt_context,
            ground_truth=ground_truth,
        ),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=num_ctx,
    )
    cr_raw = cr_json.get("classifications", cr_json.get("verdicts", []))
    if not isinstance(cr_raw, list):
        cr_raw = []

    cr_classifications: List[Dict[str, Any]] = []
    cr_explanations: List[str] = []
    cr_attributed_count = 0

    for item in cr_raw:
        if not isinstance(item, dict):
            continue
        stmt_str = str(item.get("statement", "")).strip()
        reason_str = str(item.get("reason", "")).strip()
        raw_attr = item.get("attributed", item.get("verdict", 0))
        try:
            attr_int = 1 if int(raw_attr or 0) >= 1 else 0
        except Exception:
            attr_int = 0
        cr_attributed_count += attr_int
        cr_classifications.append(
            {
                "statement": stmt_str,
                "reason": reason_str,
                "attributed": attr_int,
            }
        )
        tag_ok = "OK" if attr_int == 1 else "FAIL"
        cr_explanations.append(f"[{tag_ok}] {stmt_str}: {reason_str}")

    total_cr = len(cr_classifications)
    context_recall_score = float(cr_attributed_count / total_cr) if total_cr > 0 else 0.0
    cr_reasoning_obj = {
        "summary": f"{cr_attributed_count}/{total_cr}",
        "classifications": cr_classifications,
    }
    cr_explanation_str = " | ".join(cr_explanations)

    recall_row = {
        "ID_QA": id_qa,
        "question": question,
        "ground_truth": ground_truth,
        f"Context_Recall_Score_{sys_tag}": context_recall_score,
        f"Context_Recall_Reasoning_{sys_tag}": str(cr_reasoning_obj),
    }

    # --------------------------------------------------------------------------
    # METRIK 3: ANSWER CORRECTNESS
    # --------------------------------------------------------------------------
    is_exact_match = answer.strip().lower() == ground_truth.strip().lower() and bool(answer.strip())

    ac_json = call_llm_json(
        ANSWER_CORRECTNESS_PROMPT.format(
            question=question,
            response=answer,
            reference=ground_truth,
        ),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=min(num_ctx, 16384),
    )

    def _normalize_ac_items(items: Any) -> Tuple[List[str], List[Dict[str, str]]]:
        stmts: List[str] = []
        details: List[Dict[str, str]] = []
        if not isinstance(items, list):
            return stmts, details
        for it in items:
            if isinstance(it, dict):
                s = str(it.get("statement", "")).strip()
                r = str(it.get("reason", "")).strip()
                if s:
                    stmts.append(s)
                    details.append({"statement": s, "reason": r})
            elif isinstance(it, str) and it.strip():
                s = it.strip()
                stmts.append(s)
                details.append({"statement": s, "reason": ""})
        return stmts, details

    tp_stmts, tp_details = _normalize_ac_items(ac_json.get("TP", []))
    fp_stmts, fp_details = _normalize_ac_items(ac_json.get("FP", []))
    fn_stmts, fn_details = _normalize_ac_items(ac_json.get("FN", []))
    ac_reasoning_summary = str(ac_json.get("reasoning", "")).strip()

    tp_count = len(tp_stmts)
    fp_count = len(fp_stmts)
    fn_count = len(fn_stmts)

    precision = float(tp_count / (tp_count + fp_count)) if (tp_count + fp_count) > 0 else 0.0
    recall = float(tp_count / (tp_count + fn_count)) if (tp_count + fn_count) > 0 else 0.0
    denom_f1 = tp_count + 0.5 * (fp_count + fn_count)
    f1_score = float(tp_count / denom_f1) if denom_f1 > 0 else (1.0 if is_exact_match else 0.0)

    # Hitung semantic similarity (embedding cosine similarity dengan fallback ke LLM similarity_score)
    llm_sim = ac_json.get("similarity_score", None)
    try:
        llm_sim_val = float(llm_sim) if llm_sim is not None else 0.0
    except Exception:
        llm_sim_val = 0.0

    emb_sim_val = compute_embedding_similarity(
        text_a=answer,
        text_b=ground_truth,
        provider=provider,
        ollama_host=ollama_host,
        ollama_embed_model=embed_model,
    )
    similarity_score = 1.0 if is_exact_match else (emb_sim_val if emb_sim_val is not None else llm_sim_val)
    answer_correctness_score = 1.0 if is_exact_match else float(0.75 * f1_score + 0.25 * similarity_score)

    ac_explanations: List[str] = []
    for d in tp_details:
        ac_explanations.append(f"[TP] {d['statement']}: {d['reason']}".rstrip(": "))
    for d in fp_details:
        ac_explanations.append(f"[FP] {d['statement']}: {d['reason']}".rstrip(": "))
    for d in fn_details:
        ac_explanations.append(f"[FN] {d['statement']}: {d['reason']}".rstrip(": "))
    if ac_reasoning_summary and not ac_explanations:
        ac_explanations.append(ac_reasoning_summary)
    ac_explanation_str = " | ".join(ac_explanations)

    if not ac_reasoning_summary:
        ac_reasoning_summary = ac_explanation_str

    classification_obj = {
        "TP": tp_stmts,
        "FP": fp_stmts,
        "FN": fn_stmts,
        "reasoning": ac_reasoning_summary,
    }
    f1_details_obj = {
        "tp_count": tp_count,
        "fp_count": fp_count,
        "fn_count": fn_count,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
    }
    ac_details_json_obj = {
        "TP": tp_details,
        "FP": fp_details,
        "FN": fn_details,
        "reasoning": ac_reasoning_summary,
    }

    correct_row = {
        "ID_QA": id_qa,
        "question": question,
        "response": answer,
        "reference": ground_truth,
        "Answer_Correctness_Score": answer_correctness_score,
        "Answer_Correctness_f1_score": f1_score,
        "Answer_Correctness_similarity_score": similarity_score,
        "is_exact_match": is_exact_match,
        "classification": str(classification_obj),
        "f1_details": str(f1_details_obj),
    }

    # --------------------------------------------------------------------------
    # GABUNGAN (Format input/perikanan_*_eval_*judge.csv)
    # --------------------------------------------------------------------------
    combined_row = {
        "Question": question,
        "Background_Scenario": bg_scenario,
        "Ground_Truth": ground_truth,
        "Answer": answer,
        "Context": raw_context,
        "Faithfulness_Score": faithfulness_score,
        "Faithfulness_Explanation": faith_explanation_str,
        "Faithfulness_Details_JSON": json.dumps(verdicts_object, ensure_ascii=False),
        "Context_Recall_Score": context_recall_score,
        "Context_Recall_Explanation": cr_explanation_str,
        "Context_Recall_Details_JSON": json.dumps(cr_classifications, ensure_ascii=False),
        "Answer_Correctness_Score": answer_correctness_score,
        "Answer_Correctness_F1": f1_score,
        "Answer_Correctness_Similarity": similarity_score,
        "Answer_Correctness_Explanation": ac_explanation_str,
        "Answer_Correctness_Details_JSON": json.dumps(ac_details_json_obj, ensure_ascii=False),
    }

    return faith_row, recall_row, correct_row, combined_row


# ==============================================================================
# 5. PIPELINE EKSEKUSI DATASET & PENYIMPANAN INCREMENTAL
# ==============================================================================

def run_evaluation_for_dataset(
    input_csv: str,
    system_name: str,
    provider: str,
    model: str,
    judge_tag: str,
    output_dir: str,
    ollama_host: str = "http://127.0.0.1:11435",
    think: bool = False,
    num_ctx: int = 32768,
    max_context_chars: int = 80000,
    embed_model: str = "bge-m3:latest",
    max_rows: Optional[int] = None,
    resume: bool = True,
) -> None:
    df_in = pd.read_csv(input_csv)
    if max_rows is not None and max_rows > 0:
        df_in = df_in.head(max_rows)

    sys_tag = f"{system_name}_{judge_tag}"
    target_dir = Path(output_dir) / f"{system_name}_{judge_tag}"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Path ke 3 file per-metrik (sesuai contoh_output/)
    faith_csv_path = target_dir / f"faithfulness_perikanan_{sys_tag}.csv"
    recall_csv_path = target_dir / f"context_recall_perikanan_{sys_tag}.csv"
    correct_csv_path = target_dir / f"answer_correctness_perikanan_{sys_tag}.csv"

    # Path ke 2 file gabungan + summary (sesuai input/perikanan_*_eval_*judge.csv)
    combined_csv_path = target_dir / f"perikanan_{system_name}_eval_{judge_tag}judge.csv"
    summary_csv_path = target_dir / f"perikanan_{system_name}_eval_{judge_tag}judge_summary.csv"

    faith_rows: List[Dict[str, Any]] = []
    recall_rows: List[Dict[str, Any]] = []
    correct_rows: List[Dict[str, Any]] = []
    combined_rows: List[Dict[str, Any]] = []
    start_idx = 0

    if (
        resume
        and faith_csv_path.exists()
        and recall_csv_path.exists()
        and correct_csv_path.exists()
        and combined_csv_path.exists()
    ):
        try:
            faith_rows = pd.read_csv(faith_csv_path).to_dict("records")
            recall_rows = pd.read_csv(recall_csv_path).to_dict("records")
            correct_rows = pd.read_csv(correct_csv_path).to_dict("records")
            combined_rows = pd.read_csv(combined_csv_path).to_dict("records")
            start_idx = min(len(faith_rows), len(recall_rows), len(correct_rows), len(combined_rows))
            faith_rows = faith_rows[:start_idx]
            recall_rows = recall_rows[:start_idx]
            correct_rows = correct_rows[:start_idx]
            combined_rows = combined_rows[:start_idx]
            if start_idx > 0:
                print(f"[RESUME] Melanjutkan dari baris ke-{start_idx}/{len(df_in)} pada {target_dir}")
        except Exception as e:
            print(f"[INFO] Memulai dari awal karena gagal membaca checkpoint: {e}")
            faith_rows, recall_rows, correct_rows, combined_rows = [], [], [], []
            start_idx = 0

    print("=" * 78)
    print(f"EVALUASI RAGAS SCENARIO-PERIKANAN-QA + REASONING")
    print(f"  Input CSV      : {input_csv} ({len(df_in)} baris)")
    print(f"  Sistem RAG     : {system_name}")
    print(f"  Judge LLM      : {provider} / {model} (think={think})")
    print(f"  Tag Kolom      : {sys_tag}")
    print(f"  Output Folder  : {target_dir}")
    print("=" * 78)

    for idx in tqdm(range(start_idx, len(df_in)), initial=start_idx, total=len(df_in), desc=f"RAGAS [{sys_tag}]"):
        row_dict = df_in.iloc[idx].to_dict()
        f_row, r_row, c_row, comb_row = evaluate_single_row(
            row_idx=idx,
            row=row_dict,
            sys_tag=sys_tag,
            provider=provider,
            model=model,
            ollama_host=ollama_host,
            think=think,
            num_ctx=num_ctx,
            max_context_chars=max_context_chars,
            embed_model=embed_model,
        )
        faith_rows.append(f_row)
        recall_rows.append(r_row)
        correct_rows.append(c_row)
        combined_rows.append(comb_row)

        # Simpan checkpoint setiap baris selesai
        pd.DataFrame(faith_rows).to_csv(faith_csv_path, index=False, encoding="utf-8")
        pd.DataFrame(recall_rows).to_csv(recall_csv_path, index=False, encoding="utf-8")
        pd.DataFrame(correct_rows).to_csv(correct_csv_path, index=False, encoding="utf-8")
        pd.DataFrame(combined_rows).to_csv(combined_csv_path, index=False, encoding="utf-8")

    # Hitung & simpan tabel ringkasan (_summary.csv)
    comb_df = pd.DataFrame(combined_rows)
    n_total = len(comb_df)
    summary_records = []
    for metric_label, score_col in [
        ("Faithfulness", "Faithfulness_Score"),
        ("Context_Recall", "Context_Recall_Score"),
        ("Answer_Correctness", "Answer_Correctness_Score"),
    ]:
        series = pd.to_numeric(comb_df[score_col], errors="coerce") if score_col in comb_df.columns else pd.Series(dtype=float)
        n_scored = int(series.notna().sum())
        mean_score = float(series.dropna().mean()) if n_scored > 0 else 0.0
        summary_records.append(
            {
                "Metric": metric_label,
                "Mean_Score": mean_score,
                "N_Rows": n_total,
                "N_Scored": n_scored,
                "N_Skipped": 0,
                "N_Error": n_total - n_scored,
            }
        )
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8")

    print("\n" + "-" * 78)
    print(f"RINGKASAN HASIL EVALUASI [{sys_tag}]:")
    for rec in summary_records:
        print(f"  - {rec['Metric']:<22}: {rec['Mean_Score']:.4f} (N={rec['N_Scored']}/{rec['N_Rows']})")
    print(f"File Keluaran:")
    print(f"  1. Faithfulness       : {faith_csv_path}")
    print(f"  2. Context Recall     : {recall_csv_path}")
    print(f"  3. Answer Correctness : {correct_csv_path}")
    print(f"  4. Combined Eval CSV  : {combined_csv_path}")
    print(f"  5. Summary CSV        : {summary_csv_path}")
    print("-" * 78 + "\n")


# ==============================================================================
# 6. CLI ENTRYPOINT
# ==============================================================================

MODEL_PRESETS = {
    "gpt-4o": {"provider": "openai", "model": "gpt-4o", "judge_tag": "gpt4o", "think": False, "max_chars": 160000},
    "gemma4:26b": {"provider": "ollama", "model": "gemma4:26b", "judge_tag": "gemma4_26b", "think": False, "max_chars": 80000},
    "gemma4:31b": {"provider": "ollama", "model": "gemma4:31b", "judge_tag": "gemma4_31b", "think": False, "max_chars": 80000},
}

DATASET_PRESETS = {
    "naive": "input/perikanan_naive_eval_gemma3judge.csv",
    "federated": "input/perikanan_federated_eval_gemma3judge.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluator Metrik RAGAS + Reasoning (GPT-4o, Gemma4:26B think:false, Gemma4:31B think:false)"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path spesifik ke file CSV input. Jika dikosongkan, gunakan --dataset (naive/federated/all).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["naive", "federated", "all"],
        help="Pilih dataset eksperimen M Arjun Dewana yang akan dievaluasi: 'naive', 'federated', atau 'all'.",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="all",
        choices=["gpt-4o", "gemma4:26b", "gemma4:31b", "all"],
        help="Pilih model LLM Judge: 'gpt-4o', 'gemma4:26b', 'gemma4:31b', atau 'all'.",
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435"),
        help="Endpoint server Ollama di HPC (default: http://127.0.0.1:11435).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="bge-m3:latest",
        help="Model embedding di Ollama untuk kemiripan semantik Answer Correctness (default: bge-m3:latest).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=32768,
        help="Ukuran context window Ollama (default: 32768).",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=None,
        help="Batas maksimum karakter konteks yang dikirim ke prompt LLM.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Batasi jumlah baris untuk uji coba cepat (misal: --max-rows 5). Kosongkan untuk semua 100 baris.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Direktori induk penyimpanan hasil evaluasi (default: output/).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Abaikan checkpoint sebelumnya dan ulangi evaluasi dari baris pertama.",
    )
    args = parser.parse_args()

    # Tentukan daftar dataset yang akan dievaluasi
    if args.csv:
        sys_name = "federated" if "federated" in args.csv.lower() else ("naive" if "naive" in args.csv.lower() else "custom")
        datasets_to_run = [(sys_name, args.csv)]
    elif args.dataset == "all":
        datasets_to_run = [("naive", DATASET_PRESETS["naive"]), ("federated", DATASET_PRESETS["federated"])]
    else:
        datasets_to_run = [(args.dataset, DATASET_PRESETS[args.dataset])]

    # Tentukan daftar model judge yang akan dijalankan
    if args.judge == "all":
        judges_to_run = ["gpt-4o", "gemma4:26b", "gemma4:31b"]
    else:
        judges_to_run = [args.judge]

    for j_key in judges_to_run:
        preset = MODEL_PRESETS[j_key]
        if preset["provider"] == "openai" and not os.environ.get("OPENAI_API_KEY", "").strip():
            print(
                f"[SKIP] Melewati model 'gpt-4o' karena environment variable OPENAI_API_KEY belum di-set."
            )
            continue

        max_chars = args.max_context_chars or preset["max_chars"]

        for sys_name, csv_path in datasets_to_run:
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"File input tidak ditemukan: {csv_path}")

            run_evaluation_for_dataset(
                input_csv=csv_path,
                system_name=sys_name,
                provider=preset["provider"],
                model=preset["model"],
                judge_tag=preset["judge_tag"],
                output_dir=args.output_dir,
                ollama_host=args.ollama_host,
                think=preset["think"],  # False untuk gemma4:26b & gemma4:31b think:false
                num_ctx=args.num_ctx,
                max_context_chars=max_chars,
                embed_model=args.embed_model,
                max_rows=args.max_rows,
                resume=not args.no_resume,
            )


if __name__ == "__main__":
    main()
