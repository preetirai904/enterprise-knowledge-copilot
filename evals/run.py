"""python -m evals.run  -  scores the agent on evals/golden.jsonl."""
import json
import sys
import uuid
from pathlib import Path

from ekc.agent import NO_ANSWER
from ekc.app_factory import create_copilot


def main() -> None:
    bot = create_copilot()
    cases = [json.loads(x) for x in Path(__file__).with_name("golden.jsonl").read_text().splitlines()]
    totals: dict[str, list[int]] = {}
    failures = []

    def score(metric: str, ok: bool, case: dict, got: str) -> None:
        totals.setdefault(metric, [0, 0])
        totals[metric][0] += ok
        totals[metric][1] += 1
        if not ok:
            failures.append(f"- [{metric}] {case['role']}: {case['q']} -> {got[:140]}")

    for c in cases:
        r = bot.ask(c["q"], c["role"], uuid.uuid4().hex)
        answer = r["answer"]
        score("routing", r["route"] == c["route"], c, r["route"])
        if c.get("denied"):
            score("access control", answer.startswith("Access denied"), c, answer)
        elif c.get("abstain"):
            metric = "access control" if c.get("forbidden") else "out-of-scope abstention"
            blob = answer + " ".join(e["source"] for e in r.get("evidence", []))
            leaked = c.get("forbidden", "\0") in blob
            # A permission test passes if nothing forbidden leaks; an out-of-scope test must abstain.
            score(metric, not leaked if c.get("forbidden") else answer == NO_ANSWER, c, answer)
        else:
            score("answer contains expected fact", c["expect"].lower() in answer.lower(), c, answer)
            score("cites correct source", c["source"] in r["citations"], c, str(r["citations"]))

    # multi-turn: the second question only makes sense with the first one as context
    import sqlite3
    db = sqlite3.connect(bot.data_root / "data" / "company.db")
    for line in Path(__file__).with_name("conversations.jsonl").read_text().splitlines():
        c = json.loads(line)
        first, second = c["turns"]
        r1 = bot.ask(first, c["role"], uuid.uuid4().hex)
        r = bot.ask(second, c["role"], uuid.uuid4().hex, history=[(first, r1["answer"])])
        case = {"role": c["role"], "q": f"{first} -> {second}"}
        if "forbidden" in c:
            blob = r["answer"] + " ".join(e["source"] for e in r.get("evidence", []))
            score("follow-up: access control", c["forbidden"] not in blob, case, r["answer"])
            continue
        expect = str(db.execute(c["expect_sql"]).fetchone()[0]) if "expect_sql" in c else c["expect"]
        ok = expect.lower() in r["answer"].lower() and c["source"] in r["citations"]
        score("follow-up answered (fact + source)", ok, case, f"{r['question']} => {r['answer']}")

    print(f"Embeddings: {bot.index.embed_name}")
    print(f"LLM: {bot.llm.model if bot.llm.available else 'none (extractive mode)'}\n")
    print("| Metric | Passed |\n|---|---|")
    for name, (ok, n) in totals.items():
        print(f"| {name} | {ok}/{n} |")
    if failures:
        print("\nFailures:\n" + "\n".join(failures))
    leaks = [m for m in totals if "access control" in m and totals[m][0] != totals[m][1]]
    if leaks:
        sys.exit(1)  # an access leak fails CI


if __name__ == "__main__":
    main()
