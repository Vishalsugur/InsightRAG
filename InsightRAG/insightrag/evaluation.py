"""Evaluation runner: ask every question in the eval set and score the answers.

Metrics
- answer accuracy: share of questions whose answer passes all of its checks
- retrieval hit rate: share of questions (that expect a document) where search_docs
  retrieved at least one of the expected documents
- tool error rate, average steps and latency
- optional RAGAS faithfulness (is the answer supported by the retrieved context?)
"""
from __future__ import annotations

import calendar
import json
import re
import time
from datetime import datetime
from pathlib import Path

import yaml

from .service import Analyst, Answer

NUMBER = re.compile(r"(?<![\w.])\$?\s?(-?\d[\d,]*\.?\d*)\s*(k|thousand|m|mn|million|b|bn|billion)?\b", re.I)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}


def extract_numbers(text: str) -> list[float]:
    values = []
    for num, unit in NUMBER.findall(text.replace("\u202f", " ")):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        values.append(v * SCALE.get((unit or "").lower(), 1.0))
    return values


def number_matches(text: str, expected: float, tolerance: float) -> bool:
    for v in extract_numbers(text):
        if expected == 0:
            if v == 0:
                return True
        elif abs(v - expected) / abs(expected) <= max(tolerance, 1e-9):
            return True
    return False


def text_matches(answer: str, expected: str) -> bool:
    a = answer.lower()
    if expected.lower() in a:
        return True
    m = re.fullmatch(r"(\d{4})-(\d{2})", expected.strip())
    if m:
        month = int(m.group(2))
        return calendar.month_name[month].lower() in a or calendar.month_abbr[month].lower() in a
    return False


def contains_all(answer: str, items: list[str]) -> list[str]:
    a = answer.lower()
    return [item for item in items if not any(alt.lower() in a for alt in item.split("|"))]


def load_questions(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def score(analyst: Analyst, q: dict, ans: Answer) -> dict:
    checks, notes = [], []
    dialect = analyst.kb.dialect
    if "number_sql" in q:
        expected = float(analyst.kb.run_select(q.get(f"number_sql_{dialect}", q["number_sql"])).iloc[0, 0])
        ok = number_matches(ans.answer, expected, float(q.get("tolerance", 0.02)))
        checks.append(ok)
        if not ok:
            notes.append(f"expected number ~{expected:,.2f}")
    if "text_sql" in q:
        expected = str(analyst.kb.run_select(q.get(f"text_sql_{dialect}", q["text_sql"])).iloc[0, 0])
        ok = text_matches(ans.answer, expected)
        checks.append(ok)
        if not ok:
            notes.append(f"expected text '{expected}'")
    if "contains" in q:
        missing = contains_all(ans.answer, q["contains"])
        checks.append(not missing)
        if missing:
            notes.append(f"missing {missing}")
    retrieved = sorted({s["source"] for s in ans.sources})
    source_hit = None
    if q.get("sources"):
        source_hit = any(s in retrieved for s in q["sources"])
    return {
        "id": q["id"],
        "type": q.get("type", "other"),
        "question": q["question"],
        "correct": all(checks) if checks else None,
        "source_hit": source_hit,
        "notes": "; ".join(notes),
        "retrieved_sources": retrieved,
        "tool_calls": ans.tool_calls,
        "tool_errors": ans.tool_errors,
        "steps": ans.steps,
        "latency_s": ans.latency_s,
        "answer": ans.answer,
    }


def summarize(rows: list[dict]) -> dict:
    def rate(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    summary = {
        "questions": len(rows),
        "answer_accuracy": rate([r["correct"] for r in rows]),
        "retrieval_hit_rate": rate([r["source_hit"] for r in rows]),
        "tool_error_rate": rate([r["tool_errors"] > 0 for r in rows]),
        "avg_steps": round(sum(r["steps"] for r in rows) / max(1, len(rows)), 2),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(1, len(rows)), 2),
        "by_type": {},
    }
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        summary["by_type"][t] = {"n": len(sub), "answer_accuracy": rate([r["correct"] for r in sub])}
    return summary


def ragas_faithfulness(analyst: Analyst, questions: list[dict], answers: list[Answer]) -> float | None:
    """Optional: RAGAS faithfulness, using the same (free) LLM as the judge."""
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import faithfulness
    except ImportError:
        print("RAGAS is not installed: pip install -e '.[eval]'")
        return None
    samples = []
    for q, a in zip(questions, answers):
        contexts = [s["snippet"] for s in a.sources]
        contexts += [f"SQL result for: {x['sql']}\ncolumns={x['columns']} rows={x['rows'][:20]}" for x in a.sql_queries]
        if contexts:
            samples.append(SingleTurnSample(user_input=q["question"], response=a.answer, retrieved_contexts=contexts))
    if not samples:
        return None
    result = evaluate(EvaluationDataset(samples=samples), metrics=[faithfulness],
                      llm=LangchainLLMWrapper(analyst.llm), show_progress=True)
    scores = [s for s in result["faithfulness"] if s == s]  # drop NaN
    return round(sum(scores) / len(scores), 3) if scores else None


def run_eval(analyst: Analyst, questions_path: Path, out_dir: Path, delay_s: float = 0.0,
             only: list[str] | None = None, use_ragas: bool = False, log=print) -> dict:
    questions = load_questions(questions_path)
    if only:
        questions = [q for q in questions if q["id"] in only]
    rows, answers = [], []
    for i, q in enumerate(questions, 1):
        try:
            ans = analyst.ask(q["question"])
        except Exception as e:  # noqa: BLE001 - one failure shouldn't stop the whole run
            ans = Answer(question=q["question"], answer=f"ERROR: {type(e).__name__}: {e}", tool_errors=1)
        row = score(analyst, q, ans)
        rows.append(row)
        answers.append(ans)
        mark = {True: "PASS", False: "FAIL", None: "----"}[row["correct"]]
        log(f"[{i:>2}/{len(questions)}] {mark}  {q['id']:<28} {row['latency_s']:>5.1f}s  {row['notes']}")
        if delay_s and i < len(questions):
            time.sleep(delay_s)

    summary = summarize(rows)
    summary["model"] = f"{analyst.settings.llm_provider}:{analyst.settings.llm_model}"
    summary["database"] = analyst.kb.dialect
    summary["reranker"] = analyst.settings.reranker_model if analyst.settings.use_reranker else "none"
    if use_ragas:
        summary["ragas_faithfulness"] = ragas_faithfulness(analyst, questions, answers)

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"eval-{stamp}.json").write_text(json.dumps({"summary": summary, "results": rows}, indent=2))
    (out_dir / f"eval-{stamp}.md").write_text(report_markdown(summary, rows))
    return {"summary": summary, "results": rows, "report": str(out_dir / f"eval-{stamp}.md")}


def _pct(v):
    return "n/a" if v is None else f"{v:.0%}"


def report_markdown(summary: dict, rows: list[dict]) -> str:
    lines = [
        "# InsightRAG evaluation report", "",
        f"Model: `{summary['model']}` | Database: {summary['database']} | Reranker: {summary['reranker']}", "",
        "| Metric | Value |", "|---|---|",
        f"| Questions | {summary['questions']} |",
        f"| Answer accuracy | {_pct(summary['answer_accuracy'])} |",
        f"| Retrieval hit rate | {_pct(summary['retrieval_hit_rate'])} |",
        f"| Questions with a tool error (recovered or not) | {_pct(summary['tool_error_rate'])} |",
        f"| Avg agent steps | {summary['avg_steps']} |",
        f"| Avg latency | {summary['avg_latency_s']} s |",
    ]
    if "ragas_faithfulness" in summary:
        lines.append(f"| RAGAS faithfulness | {summary['ragas_faithfulness']} |")
    lines += ["", "| Question type | n | Accuracy |", "|---|---|---|"]
    for t, v in summary["by_type"].items():
        lines.append(f"| {t} | {v['n']} | {_pct(v['answer_accuracy'])} |")
    lines += ["", "## Per question", "", "| id | type | correct | doc hit | steps | notes |", "|---|---|---|---|---|---|"]
    for r in rows:
        hit = "" if r["source_hit"] is None else ("yes" if r["source_hit"] else "no")
        ok = {True: "yes", False: "no", None: ""}[r["correct"]]
        lines.append(f"| {r['id']} | {r['type']} | {ok} | {hit} | {r['steps']} | {r['notes']} |")
    return "\n".join(lines) + "\n"
