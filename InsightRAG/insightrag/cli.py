"""Command line interface.

    insightrag demo                 # generate + load the BrightCart retail demo pack
    insightrag ingest PATH [PATH]   # load your own CSV/Excel files and documents
    insightrag ask "question"       # ask the agent
    insightrag chat                 # interactive chat with follow-up questions
    insightrag eval                 # run the evaluation set
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _print_answer(ans, show_sql: bool) -> None:
    print("\n" + ans.answer + "\n")
    if show_sql:
        for q in ans.sql_queries:
            print("SQL:", q["sql"])
    if ans.sources:
        print("Sources:", ", ".join(sorted({s["source"] for s in ans.sources})))
    if ans.charts:
        print(f"Charts: {len(ans.charts)} (open the Streamlit app to see them)")
    print(f"[{ans.steps} steps, {ans.latency_s}s]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="insightrag", description="Agentic RAG data analyst")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Load the BrightCart retail demo pack (resets existing data)")

    p_ing = sub.add_parser("ingest", help="Load CSV/Excel files and documents (files or folders)")
    p_ing.add_argument("paths", nargs="+", type=Path)
    p_ing.add_argument("--reset", action="store_true", help="Delete existing data first")

    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--sql", action="store_true", help="Print the SQL the agent ran")
    p_ask.add_argument("--json", action="store_true", help="Print the full result as JSON")

    sub.add_parser("chat", help="Interactive chat (keeps context for follow-up questions)")

    p_eval = sub.add_parser("eval", help="Run the evaluation set")
    p_eval.add_argument("--questions", type=Path, default=ROOT / "eval" / "retail_questions.yaml")
    p_eval.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    p_eval.add_argument("--delay", type=float, default=0.0,
                        help="Seconds to wait between questions (helps with free-tier rate limits)")
    p_eval.add_argument("--only", nargs="*", help="Only run these question ids")
    p_eval.add_argument("--ragas", action="store_true", help="Also compute RAGAS faithfulness")

    args = parser.parse_args(argv)

    from .service import Analyst

    analyst = Analyst()

    if args.command == "demo":
        print("Generating and loading the BrightCart retail demo pack...")
        stats = analyst.load_demo()
        print(f"Done: {stats['tables']} tables, {stats['documents']} documents, {stats['chunks']} chunks.")
        return 0

    if args.command == "ingest":
        if args.reset:
            analyst.kb.reset()
        stats = analyst.ingest(args.paths)
        print(f"Done: {stats['tables']} tables, {stats['documents']} documents, {stats['chunks']} chunks.")
        return 0

    if not analyst.kb.table_names():
        print("No data loaded. Run `insightrag demo` or `insightrag ingest PATH` first.", file=sys.stderr)
        return 1

    if args.command == "ask":
        ans = analyst.ask(args.question)
        if args.json:
            print(json.dumps({k: v for k, v in ans.to_dict().items() if k != "charts"}, indent=2, default=str))
        else:
            _print_answer(ans, args.sql)
        return 0

    if args.command == "chat":
        thread = uuid.uuid4().hex
        print("InsightRAG chat. Ask a question, or type 'exit'.")
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                _print_answer(analyst.ask(q, thread_id=thread), show_sql=True)
        return 0

    if args.command == "eval":
        from .evaluation import run_eval

        out = run_eval(analyst, args.questions, args.out, delay_s=args.delay, only=args.only, use_ragas=args.ragas)
        s = out["summary"]
        print(f"\nAnswer accuracy: {s['answer_accuracy']}  |  Retrieval hit rate: {s['retrieval_hit_rate']}  |  "
              f"Avg latency: {s['avg_latency_s']}s")
        print("Report:", out["report"])
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
