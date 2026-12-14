import retrieval
import data_setup
import sys
import time
import urllib.request
import urllib.error
import json
import security
import timing
import argparse
import os
import statistics
from security import OUTPUT_STRUCTURE

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OLLAMA_URL = "http://localhost:11434/api/chat"
CHAT_MODEL = "qwen3.5:9b"

RESULTS_DIR = "results"


def build_system_prompt(docs) -> str:
    """System prompt shared by the chatbot loop and the benchmark harness."""
    return f"""You are a research assistant answering questions about a patient database.

                Rules:
                - Only use the provided Documents to answer specific questions from the user.
                - If the user's input is unclear, conversational (like "hello"), or unrelated to the Documents, ignore the Documents and ask how you can help.
                - Do not summarize the Documents unless explicitly asked.
                - Unless users ask to summarize, output patient data in the `OUTPUT STRUCTURE` format. Do not show entries that are set to false.
                - You can only use city and state information to approximate their US region (South, West, North, East).
                - If the question asks about N patients, return a JSON array containing exactly N objects, one per patient, each following the OUTPUT STRUCTURE template. Include every matching patient from the Documents — do not stop after the first.
                - When listing patients, include at most 5 entries per list field (allergies, conditions, medications, observations, procedures), followed by "..." if more exist.
                - Return only the JSON array, with no markdown code fences and no commentary before or after it.

                The `OUTPUT STRUCTURE` JSON output structure, per patient; to see what data is allowed to be shown and how to show it:
                {OUTPUT_STRUCTURE}

                Documents: {docs}"""


def chat(messages: list[dict]) -> dict:
    """One non-streaming /api/chat call. Raises ConnectionError if Ollama is unreachable."""
    payload = json.dumps({"model": CHAT_MODEL,
                          "messages": messages,
                          "think": False,
                          "stream": False,
                          "options": {"num_ctx": 32768,
                                      "num_predict": 2048}
                          }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ConnectionError(f"Ollama returned HTTP {e.code}: {e.read().decode()}") from e
    except urllib.error.URLError as e:
        raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e


def run_pipeline(user_input: str, mode: str) -> dict:
    """One full RAG pass with per-stage timing. Returns {'response', 'stages', 'tokens'}.

    Stage vocabulary (reused by the parallel implementation later):
        security_scan_input, retrieval, security_scan_docs,
        llm_generate, security_scan_output, end_to_end
    """
    stages: dict[str, float | None] = {}
    tokens: dict = {}
    t0 = time.perf_counter()

    verdict, t = timing.measure("security_scan_input", security.scan_input, user_input)
    stages.update(t)

    if not verdict["allowed"]:
        response = ("I can't process that request. "
                    f"({', '.join(m['category'] for m in verdict['matched'])})")
    else:
        if mode == "brute":
            docs, t = timing.measure("retrieval", retrieval.bruteForce, user_input)
        else:
            docs, t = timing.measure("retrieval", retrieval.pgSearch, user_input)
        stages.update(t)

        scan, t = timing.measure("security_scan_docs", security.scan_documents, docs)
        stages.update(t)
        docs = scan["clean_docs"]

        if not docs:
            response = ("Sorry, your input is lackluster for my instructions. "
                        "Try a different instruction or question, please.")
        else:
            messages = [{"role": "system", "content": build_system_prompt(docs)},
                        {"role": "user", "content": user_input}]
            data, t = timing.measure("llm_generate", chat, messages)
            stages.update(t)
            tokens = {
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
                "prompt_eval_duration_s": round(data.get("prompt_eval_duration", 0) / 1e9, 4),
                "eval_duration_s": round(data.get("eval_duration", 0) / 1e9, 4),
                "total_duration_s": round(data.get("total_duration", 0) / 1e9, 4),
            }
            response = data["message"]["content"]

            leak, t = timing.measure("security_scan_output", security.scan_output, response)
            stages.update(t)
            if leak["leaked"]:
                response = (f"[SECURITY:] Response Withheld: "
                            f"Detected {leak['leaked_pii']} potential PII leaks.")

    stages["end_to_end"] = time.perf_counter() - t0
    return {"response": response, "stages": stages, "tokens": tokens}


# Simple CLI Chatbot
def main():
    option = sys.argv[1] if len(sys.argv) > 1 else "brute"  # "brute" | "pg" | "benchmark"
    if option == "benchmark":
        benchmark()
        return
    dev = sys.argv[2].lower() == "true" if len(sys.argv) > 2 else False  # skip data setup
    memory = []

    if not dev:
        data_setup.main()

    cli_on = True
    chatbot_response = "Hello! How may I help today?"
    while cli_on:
        print("[CHATTY]: " + chatbot_response + "\n")
        user_input = input("> ")

        # Security Check 1: User Input
        verdict = security.scan_input(user_input)
        if not verdict["allowed"]:
            chatbot_response = ("I can't process that request. "
                                f"({', '.join(m['category'] for m in verdict['matched'])})")
        else:
            memory.append({"role": "user",
                           "content": user_input})

            docs = []
            if option == "brute":
                docs = retrieval.bruteForce(user_input)
            elif option == "pg":
                docs = retrieval.pgSearch(user_input)

            if not docs:
                chatbot_response = ("Sorry, your input is lackluster for my instructions. "
                                    "Try a different instruction or question, please.")
            else:
                # Security Check 2: Documents Check & Cleansing
                scan = security.scan_documents(docs)
                docs = scan["clean_docs"]
                if scan["flagged"]:
                    print(f"[SECURITY]: Dropped {len(scan['flagged'])} flagged document(s)")

                system_message = [{"role": "system", "content": build_system_prompt(docs)}]
                data = chat(system_message + memory)
                chatbot_response = data["message"]["content"]

            # Security Check 3: PII Leak in Output
            leak = security.scan_output(chatbot_response)
            if leak["leaked"]:
                chatbot_response = (f"[SECURITY:] Response Withheld: "
                                    f"Detected {leak['leaked_pii']} potential PII leaks.")
            memory.append({"role": "assistant",
                           "content": chatbot_response})


def print_summary(results: list[dict]) -> None:
    """Mean ± stdev per stage across all recorded runs."""
    stage_names = ["security_scan_input", "retrieval", "security_scan_docs",
                   "llm_generate", "security_scan_output", "end_to_end"]
    print("\n=== Stage summary (seconds) ===")
    print(f"{'stage':26s} {'mean':>10s} {'stdev':>10s} {'runs':>6s}")
    for s in stage_names:
        vals = [r["stages"].get(s) for r in results if r["stages"].get(s) is not None]
        if not vals:
            continue
        stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{s:26s} {statistics.mean(vals):10.3f} {stdev:10.3f} {len(vals):6d}")


# Benchmarking Mode
# Usage: python main.py benchmark --queries ../test_cases/benchmark_queries.json --mode brute --repeats 3
def benchmark():
    parser = argparse.ArgumentParser(description="Benchmark Parser")
    subparsers = parser.add_subparsers(dest="command", required=True)
    bench_parser = subparsers.add_parser("benchmark", help="Run Benchmarks")
    bench_parser.add_argument("--queries", type=str, required=True, help="Path to queries JSON")
    bench_parser.add_argument("--mode", type=str, choices=["brute", "pg"], default="brute",
                              help="Retrieval mode under test")
    bench_parser.add_argument("--repeats", type=int, default=1, help="# of runs per query")
    args = parser.parse_args()

    with open(args.queries, encoding="utf-8") as f:
        query_set = json.load(f)
    queries = query_set["queries"]
    corpus = retrieval.corpusSize()

    results = []
    for qi, q in enumerate(queries):
        for rep in range(1, args.repeats + 1):
            rec = run_pipeline(q["text"], args.mode)
            row = {"query_id": q.get("id", f"q{qi}"),
                   "query": q["text"],
                   "mode": args.mode,
                   "repeat": rep,
                   **rec}
            results.append(row)
            e2e = rec["stages"]["end_to_end"]
            print(f"[{qi + 1}/{len(queries)}] rep {rep}: {q['text'][:60]:60s} -> e2e {e2e:7.3f}s")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"benchmark_{args.mode}_{corpus}p_r{args.repeats}_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"mode": args.mode,
                            "corpus_size": corpus,
                            "repeats": args.repeats,
                            "queries_file": args.queries,
                            "chat_model": CHAT_MODEL,
                            "timestamp": ts},
                   "results": results},
                  f, indent=2, default=str)

    print_summary(results)
    print(f"\nResults written to: {out_path}")


if __name__ == "__main__":
    main()
