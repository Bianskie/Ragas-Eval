#!/usr/bin/env python3
"""
run_ragas_eval.py (Adjusted — Map-Reduce Evidence Verification & Unified BGE-M3 Embedding)
==========================================================================================
Evaluator Metrik RAGAS + Ekstraksi Reasoning Lengkap untuk Scenario-Perikanan-QA
(Data Eksperimen M Arjun Dewana — tanpa mengubah isi data input).

Penyesuaian & Optimalisasi Utama:
  1. Standardized Embedding (`bge-m3:latest` via Ollama untuk SEMUA 4 model judge:
     GPT-4o, Gemma3:12B, Gemma4:26B, dan Gemma4:31B) agar perbandingan Answer Correctness adil.
  2. Evidence Map -> Final Reduce (Chunked Verification + Overlap):
     - Menghapus pemotongan tengah 80.000 karakter.
     - Memecah konteks ~152K karakter secara presisi di batas `chunk_id` (regex)
       menjadi potongan <= 25.000 karakter dengan overlap antar batch.
     - Tahap MAP menyisir 100% potongan sampai ujung untuk mengekstrak bukti/pasal
       relevan (menyaring noise lintas UU seperti KUHP).
     - Tahap REDUCE menggabungkan seluruh bukti terpencar untuk verifikasi akhir
       sekaligus (mendukung kasus multi-hop lintas pasal) dengan `num_ctx=16384`.
  3. Pemisahan Ekstraksi Klaim Atomik untuk Context Recall + Kalibrasi Prompt Ketat
     (wajib bukti eksplisit, larangan asumsi implisit & larangan mengarang chunk_id).
  4. Penamaan Output Terpisah dengan akhiran `_adjusted` (kustomisasi lewat `--run-suffix`)
     agar tidak menimpa hasil eksperimen sebelumnya.

Mendukung 4 Model LLM Judge:
  1. OpenAI GPT-4o           : --judge gpt-4o
  2. Ollama Gemma3:12B       : --judge gemma3:12b (non-thinking)
  3. Ollama Gemma4:26B       : --judge gemma4:26b (think: false)
  4. Ollama Gemma4:31B       : --judge gemma4:31b (think: false)
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm


# ==============================================================================
# 1. PROMPT RAGAS TERKALIBRASI (MAP-REDUCE EVIDENCE + STRICT REASONING)
# ==============================================================================

STATEMENT_GENERATOR_PROMPT = """Anda adalah evaluator RAGAS pada domain Hukum Perikanan Indonesia.
Pecahlah JAWABAN SISTEM berikut menjadi daftar pernyataan faktual tunggal (atomic statements) yang berdiri sendiri, jelas, dan tanpa kata ganti yang ambigu.
Aturan pemecahan:
- Jika sebuah kalimat menggabungkan beberapa dasar hukum (misal "Pasal A jo Pasal B") atau beberapa sanksi sekaligus, pecahlah menjadi pernyataan-pernyataan tunggal yang terpisah agar setiap pasal/fakta dapat diverifikasi secara presisi.

PERTANYAAN:
{question}

JAWABAN SISTEM:
{response}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "statements": [
    "pernyataan faktual tunggal 1",
    "pernyataan faktual tunggal 2"
  ]
}}"""

GT_STATEMENT_GENERATOR_PROMPT = """Anda adalah evaluator RAGAS untuk metrik Context Recall pada domain Hukum Perikanan Indonesia.
Pecahlah JAWABAN ACUAN (Ground Truth) berikut menjadi daftar pernyataan/klaim kunci tunggal (atomic statements) yang berdiri sendiri dan jelas.
Aturan pemecahan:
- Jika terdapat rujukan gabungan beberapa pasal atau beberapa unsur sanksi dalam satu kalimat, pecahlah menjadi klaim-klaim tunggal yang terpisah agar masing-masing pasal/fakta dapat diperiksa secara akurat terhadap konteks.
- Pastikan SELURUH kalimat dan setiap nomor pasal/sanksi di JAWABAN ACUAN tercakup ke dalam daftar pernyataan tanpa ada satu pun yang terlewat.

PERTANYAAN:
{question}

JAWABAN ACUAN (GROUND TRUTH):
{ground_truth}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "statements": [
    "klaim acuan tunggal 1",
    "klaim acuan tunggal 2"
  ]
}}"""

EVIDENCE_EXTRACTOR_PROMPT = """Anda adalah asisten ekstraksi bukti hukum untuk evaluasi RAGAS domain Hukum Perikanan Indonesia.
Anda diberikan SATU POTONGAN KONTEKS (bagian dari dokumen yang lebih panjang) dan DAFTAR PERNYATAAN yang sedang diverifikasi.

Tugas Anda:
1. Cari fakta, ketentuan pasal, ayat, definisi, atau sanksi yang BENAR-BENAR TERTULIS di dalam POTONGAN KONTEKS ini yang relevan (mendukung, berkaitan langsung, atau membantah) terhadap salah satu atau lebih pernyataan dalam DAFTAR PERNYATAAN.
2. Abaikan teks yang tidak relevan (misalnya pasal dari undang-undang lain yang tidak terkait dengan pernyataan).
3. Kutip ringkas informasi faktualnya secara akurat sesuai teks, beserta nomor pasal/ayat dan `chunk_id` persis seperti yang tertulis di potongan konteks (JANGAN pernah mengarang `chunk_id` atau isi pasal dari pengetahuan luar).
4. Jika potongan konteks ini TIDAK memuat informasi relevan sama sekali, kembalikan list kosong: {{"evidences": []}}.

PERTANYAAN:
{question}

DAFTAR PERNYATAAN:
{statements_json}

POTONGAN KONTEKS:
{context_batch}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "evidences": [
    {{
      "chunk_id": "<chunk-... persis seperti di teks, atau 'ENTITIES' jika berasal dari bagian Entities>",
      "excerpt": "<kutipan/ringkasan faktual persis berdasarkan teks potongan konteks termasuk nomor Pasal/Ayat jika ada>"
    }}
  ]
}}"""

FAITHFULNESS_NLI_PROMPT = """Anda adalah evaluator RAGAS yang ketat dan akurat untuk metrik Faithfulness pada domain Hukum Perikanan Indonesia.
Tugas Anda adalah menilai apakah setiap pernyataan (statement) dari jawaban sistem didukung secara EKSPLISIT oleh BUKTI KONTEKS (atau merupakan premis fakta kasus yang tertulis di SKENARIO & PERTANYAAN).

Aturan Penilaian Ketat & Akurat:
1. Berikan verdict: 1 HANYA jika substansi pernyataan hukum didukung secara eksplisit oleh isi BUKTI KONTEKS (termasuk kecocokan nomor Pasal induk, subjek hukum, kewenangan, dan besaran sanksi apabila disebutkan).
2. Fakta Skenario (Premis Kasus): Jika suatu pernyataan semata-mata mengulang atau merujuk fakta kejadian/lokasi/sikap terdakwa yang sudah tertulis eksplisit pada SKENARIO & PERTANYAAN (bukan klaim pasal/hukum), berikan verdict: 1. Namun, SETIAP klaim dasar hukum, nomor pasal, atau sanksi WAJIB didukung secara eksplisit oleh BUKTI KONTEKS.
3. Berikan verdict: 0 jika klaim hukum tidak ditemukan di BUKTI KONTEKS, bertentangan, nomor pasalnya salah/tidak ada, nominal sanksinya keliru, atau berupa opini/praktik hukum/pengetahuan luar yang tidak tertulis di bukti maupun skenario.
4. Lintas-Chunk & Cacat OCR Dokumen UU:
   - Nomor/judul Undang-Undang (mis. UU No. 45 Tahun 2009 atau UU No. 31 Tahun 2004) cukup tercantum pada salah satu chunk atau bagian ENTITIES di BUKTI KONTEKS (tidak wajib diulang di setiap potongan pasal).
   - Jika penomoran ayat (mis. "(1)", "(2)") terpotong akibat cacat OCR dokumen sumber, namun teks ketentuan, Pasal induk, subjek hukum, dan ancaman sanksinya cocok secara eksplisit dengan pernyataan, berikan verdict: 1.
5. Anda boleh menggabungkan informasi dari beberapa chunk berbeda di dalam BUKTI KONTEKS (penalaran multi-hop) selama seluruh unsurnya tertulis.
6. Pada field "reason", tuliskan alasan singkat dan jelas dalam Bahasa Indonesia. Hanya sebutkan `chunk_id` yang benar-benar tercantum pada BUKTI KONTEKS (DILARANG mengarang `chunk_id`).

SKENARIO & PERTANYAAN:
{question}

BUKTI KONTEKS (GABUNGAN DARI SELURUH POTONGAN):
{context}

DAFTAR PERNYATAAN (STATEMENTS):
{statements_json}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "verdicts": [
    {{
      "statement": "<isi pernyataan persis dari daftar>",
      "reason": "<penjelasan mengapa pernyataan ini didukung secara eksplisit atau tidak didukung oleh bukti konteks>",
      "verdict": 1
    }}
  ]
}}"""

CONTEXT_RECALL_NLI_PROMPT = """Anda adalah evaluator RAGAS yang ketat dan akurat untuk metrik Context Recall pada domain Hukum Perikanan Indonesia.
Tugas Anda adalah memeriksa apakah setiap pernyataan dari JAWABAN ACUAN (Ground Truth) dapat ditemukan atau diatribusikan secara EKSPLISIT pada BUKTI KONTEKS yang diambil sistem.

Aturan Penilaian Ketat & Akurat:
1. Berikan attributed: 1 HANYA jika informasi pada klaim benar-benar ditemukan secara eksplisit di dalam BUKTI KONTEKS. Jika klaim merujuk nomor Pasal atau nominal sanksi spesifik, bukti harus memuat ketentuan yang bersesuaian secara eksplisit (JANGAN memberi nilai 1 hanya karena kemiripan topik umum atau pengetahuan luar).
2. Berikan attributed: 0 jika klaim, dasar pasalnya, atau narasi praktik hakim/yurisprudensi tidak ditemukan di dalam BUKTI KONTEKS.
3. Lintas-Chunk & Cacat OCR Dokumen UU:
   - Nomor/judul Undang-Undang (mis. UU No. 45 Tahun 2009 atau UU No. 31 Tahun 2004) cukup tercantum pada salah satu chunk atau bagian ENTITIES di BUKTI KONTEKS (tidak wajib diulang di setiap potongan pasal).
   - Jika penomoran ayat (mis. "(1)", "(2)") terpotong akibat cacat OCR dokumen sumber, namun teks ketentuan, Pasal induk, subjek hukum, dan ancaman sanksinya cocok secara eksplisit dengan klaim, berikan attributed: 1.
4. Anda boleh menggabungkan bukti dari beberapa potongan berbeda di dalam BUKTI KONTEKS (multi-hop) selama seluruh unsurnya benar-benar tertulis di bukti.
5. Pada field "reason", berikan alasan yang jelas dalam Bahasa Indonesia dan hanya kutip `chunk_id` yang benar-benar ada di BUKTI KONTEKS.

SKENARIO & PERTANYAAN:
{question}

BUKTI KONTEKS (GABUNGAN DARI SELURUH POTONGAN):
{context}

DAFTAR PERNYATAAN JAWABAN ACUAN (GROUND TRUTH STATEMENTS):
{statements_json}

Keluarkan HANYA dalam format JSON valid berikut (tanpa teks tambahan):
{{
  "classifications": [
    {{
      "statement": "<isi pernyataan acuan persis dari daftar>",
      "reason": "<alasan mengapa klaim ini ditemukan secara eksplisit atau tidak ditemukan di dalam bukti konteks>",
      "attributed": 1
    }}
  ]
}}"""

ANSWER_CORRECTNESS_PROMPT = """Anda adalah evaluator RAGAS yang ketat untuk metrik Answer Correctness pada domain Hukum Perikanan Indonesia.
Bandingkan pernyataan-pernyataan faktual dalam JAWABAN SISTEM (response) terhadap JAWABAN ACUAN (reference / ground truth) untuk PERTANYAAN berikut.

Klasifikasikan setiap pernyataan ke dalam tiga kategori secara tegas:
- TP (True Positive): Pernyataan di JAWABAN SISTEM yang secara substansi DAN dasar hukum (nomor Pasal/Ayat/sanksi jika disebutkan) sesuai dengan JAWABAN ACUAN. Jangan masukkan ke TP jika nomor pasal atau ketentuan sanksinya keliru.
- FP (False Positive): Pernyataan di JAWABAN SISTEM yang salah pasal, keliru sanksi, bertentangan, atau tidak didukung oleh JAWABAN ACUAN.
- FN (False Negative): Pernyataan penting (termasuk pasal acuan atau unsur sanksi utama) dari JAWABAN ACUAN yang tidak disebutkan di dalam JAWABAN SISTEM.

Selain itu:
- Tuliskan ringkasan penalaran menyeluruh pada field "reasoning" dalam Bahasa Indonesia yang menjelaskan alasan klasifikasi TP, FP, dan FN.
- Berikan nilai "similarity_score" (skala 0.0 hingga 1.0) sebagai estimasi cadangan kemiripan semantik keseluruhan.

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
      "reason": "<alasan mengapa pernyataan ini keliru atau tidak didukung oleh jawaban acuan>"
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
# 2. UTILITAS PEMECAHAN KONTEKS (REGEX CHUNK-AWARE + OVERLAP) & PARSER JSON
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
        cleaned = re.sub(r",\s*([\]}])", r"\1", text)
        try:
            return json.loads(cleaned)
        except Exception:
            return {}


def split_context_into_batches(
    raw_context: str,
    batch_chars: int = 25000,
    overlap_chunks: int = 1,
) -> List[str]:
    """
    Memecah konteks panjang (misal ~152K karakter Federated/GraphRAG) menjadi
    daftar potongan utuh <= `batch_chars` karakter TANPA membuang bagian tengah:
      1. Memisahkan blok `-----Entities-----` dan `-----Sources-----`.
      2. Memecah `-----Sources-----` tepat di batas `chunk-<hash>,doc-<hash>`
         memakai regex sehingga tidak ada pasal yang terbelah di tengah kalimat.
      3. Mengelompokkan chunk utuh ke dalam batch <= `batch_chars` dengan
         `overlap_chunks` tumpang tindih antar batch berurutan.
      4. Menambahkan header penanda bagian (`=== POTONGAN KONTEKS i/N ===`).
    """
    if not raw_context or not raw_context.strip():
        return []

    raw_context = raw_context.strip()
    if len(raw_context) <= batch_chars:
        return [f"=== POTONGAN KONTEKS 1/1 ===\n{raw_context}"]

    batches: List[Tuple[str, str]] = []

    if "-----Sources-----" in raw_context:
        entities_part, sources_part = raw_context.split("-----Sources-----", 1)
        entities_part = entities_part.strip()
        if entities_part:
            if len(entities_part) <= batch_chars:
                batches.append(("ENTITIES", entities_part))
            else:
                step_e = max(1000, batch_chars - 1000)
                for pos in range(0, len(entities_part), step_e):
                    batches.append(("ENTITIES", entities_part[pos : pos + batch_chars]))

        # Pecah blok Sources tepat pada batas chunk_id agar pasal tetap utuh
        raw_pieces = re.split(r"(?=chunk-[a-f0-9]+,doc-[a-f0-9]+)", sources_part)
        clean_chunks = [
            p.strip()
            for p in raw_pieces
            if p.strip() and re.match(r"^chunk-[a-f0-9]+,doc-[a-f0-9]+", p.strip())
        ]

        if clean_chunks:
            i = 0
            n = len(clean_chunks)
            while i < n:
                cur_chunks: List[str] = []
                cur_len = 0
                start_i = i
                while i < n:
                    ch = clean_chunks[i]
                    if cur_chunks and (cur_len + len(ch) + 1 > batch_chars):
                        break
                    cur_chunks.append(ch)
                    cur_len += len(ch) + 1
                    i += 1
                batches.append(("SOURCES", "\n".join(cur_chunks)))
                if i < n and overlap_chunks > 0:
                    # Mundur sebanyak overlap_chunks dengan jaminan tetap maju
                    i = max(start_i + 1, i - overlap_chunks)
        else:
            step_s = max(1000, batch_chars - 1500)
            for pos in range(0, len(sources_part), step_s):
                batches.append(("SOURCES", sources_part[pos : pos + batch_chars]))
    else:
        step_c = max(1000, batch_chars - 1500)
        for pos in range(0, len(raw_context), step_c):
            batches.append(("CONTEXT", raw_context[pos : pos + batch_chars]))

    total = len(batches)
    return [
        f"=== POTONGAN KONTEKS {idx + 1}/{total} ({kind}) ===\n{text}"
        for idx, (kind, text) in enumerate(batches)
    ]


# ==============================================================================
# 3. CLIENT LLM JUDGE & EMBEDDING SERAGAM (BGE-M3:LATEST UNTUK SEMUA MODEL)
# ==============================================================================

def call_llm_json(
    prompt: str,
    provider: str = "ollama",
    model: str = "gemma4:26b",
    ollama_host: str = "http://127.0.0.1:11435",
    think: Optional[bool] = False,
    num_ctx: int = 16384,
    num_predict: int = 4096,
    max_retries: int = 4,
) -> Dict[str, Any]:
    """
    Memanggil OpenAI Chat Completions API (gpt-4o) atau Ollama Chat API
    (gemma3:12b, gemma4:26b, gemma4:31b; flag `"think"` hanya dikirim jika tidak None).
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
                if parsed is not None and isinstance(parsed, dict) and len(parsed) > 0:
                    return parsed
            except Exception as e:
                last_err = e
                wait_s = attempt * 4
                print(f"[RETRY OpenAI {attempt}/{max_retries}] Menunggu {wait_s}s ({e})", flush=True)
                time.sleep(wait_s)
        raise RuntimeError(f"Gagal memanggil OpenAI {model} setelah {max_retries} percobaan: {last_err}")

    # Provider: Ollama (/api/chat) dengan dukungan opsional "think"
    base_url = ollama_host.rstrip("/")
    if not base_url.startswith("http://") and not base_url.startswith("https://"):
        base_url = f"http://{base_url}"
    chat_url = f"{base_url}/api/chat"

    current_ctx = num_ctx
    current_predict = num_predict
    last_err = None

    for attempt in range(1, max_retries + 1):
        cur_temp = 0.0 if attempt == 1 else min(0.3, 0.1 * (attempt - 1))
        payload: Dict[str, Any] = {
            "model": model,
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
            "stream": False,
            "format": "json",
            "options": {
                "temperature": cur_temp,
                "num_ctx": current_ctx,
                "num_predict": current_predict,
            },
        }
        # Hanya kirim flag "think" untuk model yang mendukung (gemma4); gemma3 tidak pakai flag ini
        if think is not None:
            payload["think"] = bool(think)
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
            if parsed is not None and isinstance(parsed, dict) and len(parsed) > 0:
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
            if "JSON" in str(e):
                current_predict = min(8192, current_predict + 2048)
            elif current_ctx > 12288:
                current_ctx = 12288
            time.sleep(wait_s)

    print(f"[WARNING] Gagal memperoleh JSON valid dari Ollama {model}: {last_err}", flush=True)
    return {}


def compute_embedding_similarity(
    text_a: str,
    text_b: str,
    embed_provider: str = "ollama",
    ollama_host: str = "http://127.0.0.1:11435",
    embed_model: str = "bge-m3:latest",
) -> Optional[float]:
    """
    Menghitung cosine similarity antara `response` dan `reference` menggunakan
    model embedding SERAGAM untuk semua LLM judge (default: Ollama `bge-m3:latest`).
    Dipisahkan dari provider LLM judge agar `gpt-4o`, `gemma3:12b`, `gemma4:26b`,
    dan `gemma4:31b` menggunakan alat ukur embedding yang 100% setara.
    """
    if not text_a.strip() or not text_b.strip():
        return 0.0

    if embed_provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY diperlukan saat --embed-provider=openai.")
        for attempt in range(1, 4):
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": embed_model,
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
            except Exception as e:
                print(f"[RETRY Embed OpenAI {attempt}/3] {e}", flush=True)
                time.sleep(attempt * 2)
        return None

    # Default: Ollama Embedding (`bge-m3:latest`) untuk SEMUA model judge (termasuk GPT-4o)
    base_url = ollama_host.rstrip("/")
    if not base_url.startswith("http://") and not base_url.startswith("https://"):
        base_url = f"http://{base_url}"

    for attempt in range(1, 4):
        try:
            resp = requests.post(
                f"{base_url}/api/embed",
                json={"model": embed_model, "input": [text_a[:8000], text_b[:8000]]},
                timeout=60,
            )
            resp.raise_for_status()
            payload = resp.json()
            if "embeddings" in payload and len(payload["embeddings"]) == 2:
                embs = payload["embeddings"]
                vec_a = np.array(embs[0], dtype=np.float64)
                vec_b = np.array(embs[1], dtype=np.float64)
                denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
                if denom > 0:
                    return float(np.clip(np.dot(vec_a, vec_b) / denom, 0.0, 1.0))
        except Exception as e:
            print(f"[RETRY Embed Ollama {embed_model} {attempt}/3] {e}", flush=True)
            time.sleep(attempt * 2)

    return None


def verify_embedding_ready(
    embed_provider: str,
    ollama_host: str,
    embed_model: str,
) -> None:
    """
    Preflight check di awal eksekusi agar jika server Ollama (`bge-m3:latest`)
    belum aktif (khususnya saat menjalankan `--judge gpt-4o`), skrip langsung
    memberi peringatan jelas sebelum mulai mengevaluasi 100 baris.
    """
    sim = compute_embedding_similarity(
        text_a="Pasal 93 ayat (2) UU Nomor 45 Tahun 2009 tentang Perikanan.",
        text_b="Ketentuan pidana perikanan dalam UU 45 Tahun 2009.",
        embed_provider=embed_provider,
        ollama_host=ollama_host,
        embed_model=embed_model,
    )
    if sim is None:
        raise RuntimeError(
            f"[ERROR EMBEDDING] Gagal terhubung ke model embedding '{embed_model}' "
            f"(provider={embed_provider}, ollama_host={ollama_host}).\n"
            f"Pastikan Ollama sudah berjalan dan model '{embed_model}' tersedia "
            f"agar seluruh judge (termasuk GPT-4o) memakai embedding yang 100% seragam."
        )
    print(f"[OK] Preflight embedding '{embed_model}' ({embed_provider}) berhasil (test sim={sim:.4f}).", flush=True)


# ==============================================================================
# 4. TAHAP EVIDENCE MAP -> FINAL REDUCE (MEMBACA 100% KONTEKS + MULTI-HOP)
# ==============================================================================

def _extract_legal_refs(text: str) -> Dict[str, Any]:
    pasals = sorted(set(
        re.sub(r"\s+", " ", m.strip().lower())
        for m in re.findall(r"Pasal\s+\d+[A-Za-z]?", text, flags=re.I)
    ))
    uu_pairs = sorted(set(
        re.findall(r"(?:UU\s+No\.?|Undang-Undang\s+Nomor)\s*(\d+)\s+Tahun\s+(\d{4})", text, flags=re.I)
    ))
    return {"pasals": pasals, "uu_pairs": uu_pairs}


def _tokenize_simple(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _embed_texts_batch(
    texts: List[str],
    embed_provider: str = "ollama",
    ollama_host: str = "http://127.0.0.1:11435",
    embed_model: str = "bge-m3:latest",
    batch_size: int = 24,
    timeout: int = 120,
) -> Optional[np.ndarray]:
    if not texts:
        return None
    all_vecs: List[List[float]] = []
    try:
        if embed_provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                return None
            for i in range(0, len(texts), batch_size):
                batch = [t[:2500] for t in texts[i : i + batch_size]]
                resp = requests.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": embed_model, "input": batch},
                    timeout=timeout,
                )
                resp.raise_for_status()
                embs = [d["embedding"] for d in resp.json()["data"]]
                all_vecs.extend(embs)
        else:
            base_url = ollama_host.rstrip("/")
            if not base_url.startswith("http://") and not base_url.startswith("https://"):
                base_url = f"http://{base_url}"
            url = f"{base_url}/api/embed"
            for i in range(0, len(texts), batch_size):
                batch = [t[:2500] for t in texts[i : i + batch_size]]
                resp = requests.post(
                    url,
                    json={"model": embed_model, "input": batch},
                    timeout=timeout,
                )
                resp.raise_for_status()
                embs = resp.json().get("embeddings")
                if not isinstance(embs, list) or len(embs) != len(batch):
                    return None
                all_vecs.extend(embs)

        mat = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms
    except Exception as e:
        print(f"[WARNING] Hybrid retrieval fallback ke lexical karena error embed ({embed_model}): {e}", flush=True)
        return None


def extract_evidence_map_reduce(
    question: str,
    statements: List[str],
    raw_context: str,
    provider: str,
    model: str,
    ollama_host: str,
    think: Optional[bool],
    num_ctx: int,
    batch_chars: int = 25000,
    overlap_chunks: int = 1,
    max_reduced_chars: int = 24000,
    embed_provider: str = "ollama",
    embed_model: str = "bge-m3:latest",
) -> str:
    """
    Hybrid Verbatim Chunk Retrieval Deterministik (seragam untuk 4 judge):
    - Memisahkan blok -----Entities----- dan -----Sources----- sesuai format input.
    - Memecah chunk utuh verbatim di batas `chunk-<hash>,doc-<hash>` tanpa ringkasan LLM.
    - Menggabungkan exact-match Pasal/UU + dense cosine similarity (`bge-m3:latest`).
    - Mengembalikan potongan chunk verbatim <= budget karakter (default 24K char)
      + entitas relevan agar aman di num_ctx=16384 tanpa kehilangan bukti.
    """
    if not raw_context or not raw_context.strip():
        return "[KONTEKS KOSONG]"

    budget_limit = min(max_reduced_chars, batch_chars) if (batch_chars and batch_chars > 4000) else max_reduced_chars
    if len(raw_context) <= budget_limit:
        return raw_context

    if "-----Sources-----" in raw_context:
        header, sources_part = raw_context.split("-----Sources-----", 1)
        raw_pieces = re.split(r"(?=chunk-[a-f0-9]+,doc-[a-f0-9]+)", sources_part)
        chunks = [
            p.strip()
            for p in raw_pieces
            if p.strip() and re.match(r"^chunk-[a-f0-9]+,doc-[a-f0-9]+", p.strip())
        ]
    else:
        parts = re.split(r"(?=chunk-[a-f0-9]{16,})", raw_context)
        header = parts[0] if parts else ""
        chunks = [p.strip() for p in parts[1:] if p.strip()]

    if not chunks:
        chunks = [c.strip() for c in re.split(r"\n{2,}", raw_context) if c.strip()]
        header = ""

    query_text = (question + "\n" + "\n".join(statements)).strip()
    refs = _extract_legal_refs(query_text)
    q_tokens = _tokenize_simple(query_text)

    sims = np.zeros(len(chunks), dtype=np.float32)
    vecs = _embed_texts_batch(
        [query_text] + chunks,
        embed_provider=embed_provider,
        ollama_host=ollama_host,
        embed_model=embed_model,
    )
    if vecs is not None and len(vecs) == len(chunks) + 1:
        q_vec = vecs[0]
        c_vecs = vecs[1:]
        sims = np.dot(c_vecs, q_vec)
    else:
        for idx, ch in enumerate(chunks):
            ch_tokens = _tokenize_simple(ch)
            sims[idx] = len(q_tokens & ch_tokens) / max(1, len(q_tokens))

    scored = []
    for idx, ch in enumerate(chunks):
        ch_l = ch.lower()
        pasal_hits = sum(
            1 for p in refs["pasals"]
            if re.search(r"\b" + re.escape(p) + r"\b", ch_l)
        )
        uu_hits = sum(
            1 for num, yr in refs["uu_pairs"]
            if re.search(rf"\b{num}\s+tahun\s+{yr}\b", ch_l)
        )
        scored.append((idx, pasal_hits, uu_hits, float(sims[idx]), ch))

    ent_entries = re.findall(r'"""[^"]+""",[0-9.]+,"""[^"]+"""', header)
    ent_scored = []
    for ent in ent_entries:
        e_tok = _tokenize_simple(ent)
        ov = len(q_tokens & e_tok) / max(1, len(q_tokens))
        if ov > 0:
            ent_scored.append((ov, ent))
    ent_scored.sort(key=lambda x: x[0], reverse=True)
    ent_block = ""
    if ent_scored:
        ent_block = "[ENTITIES RELEVAN]\n" + "\n".join(e for _, e in ent_scored[:6])[:1800]

    budget = budget_limit - len(ent_block) - 200
    selected_indices: List[int] = []
    selected_set = set()
    used_chars = 0

    def try_add(candidates: List[Tuple[int, int, int, float, str]], max_take: int) -> None:
        nonlocal used_chars
        taken = 0
        for item in candidates:
            idx, _, _, _, ch = item
            if idx in selected_set:
                continue
            if used_chars + len(ch) + 10 > budget and selected_indices:
                continue
            selected_set.add(idx)
            selected_indices.append(idx)
            used_chars += len(ch) + 10
            taken += 1
            if taken >= max_take:
                break

    tier1 = sorted([x for x in scored if x[1] > 0], key=lambda x: (x[1], x[3]), reverse=True)
    try_add(tier1, 12)

    tier2 = sorted([x for x in scored if x[2] > 0], key=lambda x: (x[2], x[3]), reverse=True)
    try_add(tier2, 2)

    tier3 = sorted(scored, key=lambda x: x[3], reverse=True)
    try_add(tier3, max(0, 16 - len(selected_indices)))

    blocks: List[str] = []
    if ent_block:
        blocks.append(ent_block)
    for idx in sorted(selected_indices):
        blocks.append(chunks[idx])

    return "\n\n".join(blocks)

# ==============================================================================
# 5. EVALUATOR 3 METRIK RAGAS PER BARIS
# ==============================================================================

def _fallback_split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def evaluate_single_row(
    row_idx: int,
    row: Dict[str, Any],
    sys_tag: str,
    provider: str,
    model: str,
    ollama_host: str,
    think: Optional[bool],
    num_ctx: int,
    batch_chars: int,
    overlap_chunks: int,
    embed_provider: str,
    embed_model: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Mengevaluasi 1 baris data Scenario-Perikanan-QA (tanpa mengubah data input)
    dengan pola Evidence Map -> Final Reduce dan embedding seragam `bge-m3:latest`.
    """
    id_qa = int(row.get("ID_QA", row_idx))
    question = str(row.get("Question") or row.get("question") or "").strip()
    bg_scenario = str(row.get("Background_Scenario") or "").strip()
    if bg_scenario and bg_scenario.lower() != "nan":
        combined_question = f"Latar Belakang Skenario:\n{bg_scenario}\n\nPertanyaan:\n{question}"
    else:
        combined_question = question
    ground_truth = str(row.get("Ground_Truth") or row.get("ground_truth") or row.get("reference") or "").strip()
    answer = str(row.get("Answer") or row.get("response") or "").strip()
    raw_context = str(row.get("Context") or row.get("contexts") or "").strip()

    contexts_list_repr = str([raw_context])

    # --------------------------------------------------------------------------
    # METRIK 1: FAITHFULNESS (Atomic Split -> Evidence Map -> Final Reduce NLI)
    # --------------------------------------------------------------------------
    stmt_json = call_llm_json(
        STATEMENT_GENERATOR_PROMPT.format(question=combined_question, response=answer),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=min(num_ctx, 16384),
    )
    statements = stmt_json.get("statements", [])
    if not isinstance(statements, list) or not statements:
        statements = _fallback_split_sentences(answer)
    statements = [str(s).strip() for s in statements if str(s).strip()]

    faith_evidence_ctx = extract_evidence_map_reduce(
        question=combined_question,
        statements=statements,
        raw_context=raw_context,
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=num_ctx,
        batch_chars=batch_chars,
        overlap_chunks=overlap_chunks,
    )

    nli_json = call_llm_json(
        FAITHFULNESS_NLI_PROMPT.format(
            question=combined_question,
            context=faith_evidence_ctx,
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
        "question": combined_question,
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
    # METRIK 2: CONTEXT RECALL (GT Atomic Split -> Evidence Map -> Final Reduce)
    # --------------------------------------------------------------------------
    gt_stmt_json = call_llm_json(
        GT_STATEMENT_GENERATOR_PROMPT.format(question=combined_question, ground_truth=ground_truth),
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=min(num_ctx, 16384),
    )
    gt_statements = gt_stmt_json.get("statements", [])
    if not isinstance(gt_statements, list) or not gt_statements:
        gt_statements = _fallback_split_sentences(ground_truth)
    gt_statements = [str(s).strip() for s in gt_statements if str(s).strip()]

    cr_evidence_ctx = extract_evidence_map_reduce(
        question=combined_question,
        statements=gt_statements,
        raw_context=raw_context,
        provider=provider,
        model=model,
        ollama_host=ollama_host,
        think=think,
        num_ctx=num_ctx,
        batch_chars=batch_chars,
        overlap_chunks=overlap_chunks,
    )

    cr_json = call_llm_json(
        CONTEXT_RECALL_NLI_PROMPT.format(
            question=combined_question,
            context=cr_evidence_ctx,
            statements_json=json.dumps(gt_statements, ensure_ascii=False, indent=2),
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

    for idx_c, item in enumerate(cr_raw):
        if not isinstance(item, dict):
            continue
        stmt_str = str(item.get("statement") or (gt_statements[idx_c] if idx_c < len(gt_statements) else "")).strip()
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
        "question": combined_question,
        "ground_truth": ground_truth,
        f"Context_Recall_Score_{sys_tag}": context_recall_score,
        f"Context_Recall_Reasoning_{sys_tag}": str(cr_reasoning_obj),
    }

    # --------------------------------------------------------------------------
    # METRIK 3: ANSWER CORRECTNESS (Strict F1 + Standardized Embedding bge-m3)
    # --------------------------------------------------------------------------
    is_exact_match = answer.strip().lower() == ground_truth.strip().lower() and bool(answer.strip())

    ac_json = call_llm_json(
        ANSWER_CORRECTNESS_PROMPT.format(
            question=combined_question,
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

    llm_sim = ac_json.get("similarity_score", None)
    try:
        llm_sim_val = float(llm_sim) if llm_sim is not None else 0.0
    except Exception:
        llm_sim_val = 0.0

    emb_sim_val = compute_embedding_similarity(
        text_a=answer,
        text_b=ground_truth,
        embed_provider=embed_provider,
        ollama_host=ollama_host,
        embed_model=embed_model,
    )
    if emb_sim_val is None:
        print(
            f"[WARNING Row {id_qa}] Embedding '{embed_model}' gagal, menggunakan fallback LLM similarity.",
            flush=True,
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
        "question": combined_question,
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
# 6. PIPELINE EKSEKUSI DATASET & PENYIMPANAN INCREMENTAL (TERPISAH `_adjusted`)
# ==============================================================================

def run_evaluation_for_dataset(
    input_csv: str,
    system_name: str,
    provider: str,
    model: str,
    judge_tag: str,
    output_dir: str,
    run_suffix: str = "adjusted",
    ollama_host: str = "http://127.0.0.1:11435",
    think: Optional[bool] = False,
    num_ctx: int = 16384,
    batch_chars: int = 25000,
    overlap_chunks: int = 1,
    embed_provider: str = "ollama",
    embed_model: str = "bge-m3:latest",
    max_rows: Optional[int] = None,
    resume: bool = True,
) -> None:
    df_in = pd.read_csv(input_csv)
    if max_rows is not None and max_rows > 0:
        df_in = df_in.head(max_rows)

    sys_tag = f"{system_name}_{judge_tag}"
    suffix_part = f"_{run_suffix.strip('_')}" if run_suffix and run_suffix.strip() else ""
    target_dir = Path(output_dir) / f"{sys_tag}{suffix_part}"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Path ke 3 file per-metrik dengan akhiran `_adjusted` (tidak menimpa output lama)
    faith_csv_path = target_dir / f"faithfulness_perikanan_{sys_tag}{suffix_part}.csv"
    recall_csv_path = target_dir / f"context_recall_perikanan_{sys_tag}{suffix_part}.csv"
    correct_csv_path = target_dir / f"answer_correctness_perikanan_{sys_tag}{suffix_part}.csv"

    # Path ke 2 file gabungan + summary dengan akhiran `_adjusted`
    combined_csv_path = target_dir / f"perikanan_{system_name}_eval_{judge_tag}judge{suffix_part}.csv"
    summary_csv_path = target_dir / f"perikanan_{system_name}_eval_{judge_tag}judge{suffix_part}_summary.csv"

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
            faith_rows = [{str(k): v for k, v in r.items()} for r in pd.read_csv(faith_csv_path).to_dict("records")]
            recall_rows = [{str(k): v for k, v in r.items()} for r in pd.read_csv(recall_csv_path).to_dict("records")]
            correct_rows = [{str(k): v for k, v in r.items()} for r in pd.read_csv(correct_csv_path).to_dict("records")]
            combined_rows = [{str(k): v for k, v in r.items()} for r in pd.read_csv(combined_csv_path).to_dict("records")]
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
    print("EVALUASI RAGAS SCENARIO-PERIKANAN-QA (ADJUSTED V2.1: BG+Q + HYBRID VERBATIM + UNIFIED BGE-M3)")
    print(f"  Input CSV      : {input_csv} ({len(df_in)} baris)")
    print(f"  Sistem RAG     : {system_name}")
    print(f"  Judge LLM      : {provider} / {model} (think={think}, num_ctx={num_ctx})")
    print(f"  Embedding      : {embed_provider} / {embed_model} (SERAGAM)")
    print(f"  Map-Reduce     : batch_chars={batch_chars}, overlap_chunks={overlap_chunks}")
    print(f"  Suffix Output  : '{suffix_part}' -> {target_dir}")
    print("=" * 78)

    for idx in tqdm(
        range(start_idx, len(df_in)),
        initial=start_idx,
        total=len(df_in),
        desc=f"RAGAS [{sys_tag}{suffix_part}]",
    ):
        row_dict = {str(k): v for k, v in df_in.iloc[idx].to_dict().items()}
        f_row, r_row, c_row, comb_row = evaluate_single_row(
            row_idx=idx,
            row=row_dict,
            sys_tag=sys_tag,
            provider=provider,
            model=model,
            ollama_host=ollama_host,
            think=think,
            num_ctx=num_ctx,
            batch_chars=batch_chars,
            overlap_chunks=overlap_chunks,
            embed_provider=embed_provider,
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
    print(f"RINGKASAN HASIL EVALUASI [{sys_tag}{suffix_part}]:")
    for rec in summary_records:
        print(f"  - {rec['Metric']:<22}: {rec['Mean_Score']:.4f} (N={rec['N_Scored']}/{rec['N_Rows']})")
    print("File Keluaran:")
    print(f"  1. Faithfulness       : {faith_csv_path}")
    print(f"  2. Context Recall     : {recall_csv_path}")
    print(f"  3. Answer Correctness : {correct_csv_path}")
    print(f"  4. Combined Eval CSV  : {combined_csv_path}")
    print(f"  5. Summary CSV        : {summary_csv_path}")
    print("-" * 78 + "\n")


# ==============================================================================
# 7. CLI ENTRYPOINT
# ==============================================================================

class ModelPreset(TypedDict):
    provider: str
    model: str
    judge_tag: str
    think: Optional[bool]


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "gpt-4o": {"provider": "openai", "model": "gpt-4o", "judge_tag": "gpt4o", "think": None},
    "gemma3:12b": {"provider": "ollama", "model": "gemma3:12b", "judge_tag": "gemma3_12b", "think": None},
    "gemma4:26b": {"provider": "ollama", "model": "gemma4:26b", "judge_tag": "gemma4_26b", "think": False},
    "gemma4:31b": {"provider": "ollama", "model": "gemma4:31b", "judge_tag": "gemma4_31b", "think": False},
}

DATASET_PRESETS = {
    "federated": "input/perikanan_federated_eval_gemma3judge.csv",
    "naive": "input/perikanan_naive_eval_gemma3judge.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluator RAGAS Adjusted (Map-Reduce Evidence Verification + Unified bge-m3:latest Embedding)"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path spesifik ke file CSV input. Jika dikosongkan, gunakan --dataset (default: federated).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="federated",
        choices=["federated", "naive", "all"],
        help="Dataset eksperimen M Arjun Dewana yang dievaluasi (default: 'federated').",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="all",
        choices=["gpt-4o", "gemma3:12b", "gemma4:26b", "gemma4:31b", "all"],
        help="Pilih model LLM Judge: 'gpt-4o', 'gemma3:12b', 'gemma4:26b', 'gemma4:31b', atau 'all'.",
    )
    parser.add_argument(
        "--ollama-host",
        type=str,
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11435"),
        help="Endpoint server Ollama di HPC (default: http://127.0.0.1:11435).",
    )
    parser.add_argument(
        "--embed-provider",
        type=str,
        default="ollama",
        choices=["ollama", "openai"],
        help="Provider embedding SERAGAM untuk semua judge (default: 'ollama').",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="bge-m3:latest",
        help="Model embedding SERAGAM untuk semua judge (default: 'bge-m3:latest').",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=16384,
        help="Ukuran context window Ollama (default: 16384 — cukup lega untuk batch <=25K karakter & hemat VRAM).",
    )
    parser.add_argument(
        "--batch-chars",
        type=int,
        default=24000,
        help="Batas maksimum karakter konteks Hybrid Verbatim (default: 24000).",
    )
    parser.add_argument(
        "--overlap-chunks",
        type=int,
        default=1,
        help="Jumlah chunk tumpang tindih antar potongan Map-Reduce agar pasal berdekatan tidak terpisah (default: 1).",
    )
    parser.add_argument(
        "--run-suffix",
        type=str,
        default="adjusted_v2",
        help="Akhiran nama folder & file output agar tidak menimpa hasil lama (default: 'adjusted_v2').",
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
        default="output/adjustment_output_v2",
        help="Direktori induk penyimpanan hasil evaluasi (default: output/adjustment_output_v2).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Abaikan checkpoint sebelumnya dan ulangi evaluasi dari baris pertama.",
    )
    args = parser.parse_args()

    # Preflight check embedding seragam sebelum mulai loop
    verify_embedding_ready(
        embed_provider=args.embed_provider,
        ollama_host=args.ollama_host,
        embed_model=args.embed_model,
    )

    if args.csv:
        sys_name = "federated" if "federated" in args.csv.lower() else ("naive" if "naive" in args.csv.lower() else "custom")
        datasets_to_run = [(sys_name, args.csv)]
    elif args.dataset == "all":
        datasets_to_run = [("federated", DATASET_PRESETS["federated"]), ("naive", DATASET_PRESETS["naive"])]
    else:
        datasets_to_run = [(args.dataset, DATASET_PRESETS[args.dataset])]

    judges_to_run = ["gpt-4o", "gemma3:12b", "gemma4:26b", "gemma4:31b"] if args.judge == "all" else [args.judge]

    for j_key in judges_to_run:
        preset = MODEL_PRESETS[j_key]
        if preset["provider"] == "openai" and not os.environ.get("OPENAI_API_KEY", "").strip():
            print("[SKIP] Melewati model 'gpt-4o' karena environment variable OPENAI_API_KEY belum di-set.")
            continue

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
                run_suffix=args.run_suffix,
                ollama_host=args.ollama_host,
                think=preset["think"],
                num_ctx=args.num_ctx,
                batch_chars=args.batch_chars,
                overlap_chunks=args.overlap_chunks,
                embed_provider=args.embed_provider,
                embed_model=args.embed_model,
                max_rows=args.max_rows,
                resume=not args.no_resume,
            )


if __name__ == "__main__":
    main()