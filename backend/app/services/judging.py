import time

from app.db.crud import get_results, save_judgements
from app.evaluation.judge import judge_answer


def judge_experiment(experiment_id, judge, on_progress=None, delay_sec=3):
    results = get_results(experiment_id)
    rows = [row for row in results if not row["error"]]

    print(
        f"Judge started: {len(rows)} of {len(results)} rows to judge",
        flush=True,
    )

    saved = []
    failed = 0

    for i, row in enumerate(rows, start=1):
        verdict, error = judge_answer(
            judge,
            row["question"],
            row["expected_answer"],
            row["answer"],
        )

        if verdict is None:
            failed += 1
            print(f"Judge error (result {row['id']}): {error}", flush=True)

        saved.append(
            {
                "result_id": row["id"],
                "score": verdict.score if verdict else None,
                "correct": verdict.correct if verdict else None,
                "reason": verdict.reason if verdict else None,
                "error": error,
            }
        )

        if on_progress:
            on_progress(i, len(rows))

        if delay_sec and i < len(rows):
            time.sleep(delay_sec)

    save_judgements(judge.name, saved)

    succeeded = len(rows) - failed
    print(f"Judge finished: {succeeded} succeeded, {failed} failed", flush=True)

    return succeeded, failed