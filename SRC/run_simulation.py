"""Simulate BDI-II item responses with local language models through Ollama."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile
import time

import pandas as pd
import requests

from bdi_options import options as BDI_OPTIONS


BASE_DIR = Path(__file__).resolve().parents[1]
PROMPT_DIR = BASE_DIR / "prompts" / "bracis"
OLLAMA_URL = "http://localhost:11434"
TEMPERATURE = 0
MAX_NEW_TOKENS = 5
REQUEST_TIMEOUT = 300
PRIMING_PREFIX = "A resposta que o indivíduo provavelmente escolheria é "

PROMPT_FILES = {
    1: "expert_biodemographic.txt",
    2: "expert_instagram.txt",
    3: "text_analysis_instagram.txt",
    4: "subject_instagram.txt",
    5: "subject_biodemographic.txt",
}


def parse_human_response(value):
    """Parse a 0–3 response, including subcategories such as 1a and 1b."""
    match = re.match(r"^([0-3])(?:[ab])?(?=$|\s|\)|\.(?!\d))", str(value).strip())
    if not match:
        raise ValueError(f"Invalid human response: {value!r}")
    return int(match.group(1))


def load_participants(users_path, posts_path, limit, test):
    """Keep CSV order and the first 20 nonempty captions in JSON order."""
    users = pd.read_csv(users_path, dtype=str, keep_default_na=False)
    if "id_usuario" not in users:
        raise ValueError("The participant CSV must contain id_usuario.")
    if users["id_usuario"].str.strip().eq("").any() or users["id_usuario"].duplicated().any():
        raise ValueError("Participant identifiers must be nonempty and unique.")

    item_columns = []
    for number in range(1, 22):
        matches = [column for column in users if re.match(rf"^{number}\.\s", column)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one CSV column for item {number}.")
        item_columns.append(matches[0])

    template = (PROMPT_DIR / PROMPT_FILES[test]).read_text(encoding="utf-8")
    required_fields = set(re.findall(r"\{(\w+)\}", template)) - {
        "item",
        "opcoes",
        "posts_usuario",
    }
    if required_fields - set(users.columns):
        raise ValueError(
            f"Missing biodemographic columns: {sorted(required_fields - set(users.columns))}"
        )

    profiles = json.loads(posts_path.read_text(encoding="utf-8"))
    captions_by_user = {}
    for profile in profiles.values():
        participant_id = str(profile["profile"]["user_id"])
        if participant_id in captions_by_user:
            raise ValueError(f"Duplicate Instagram profile: {participant_id}")
        captions = []
        for post in profile["posts"]:
            caption = post.get("caption")
            if caption:
                if not isinstance(caption, str):
                    raise ValueError(f"Non-text caption for participant {participant_id}")
                captions.append(caption)
        captions_by_user[participant_id] = "\n".join(captions[:20])

    participants, exclusions = [], []
    for _, user in users.head(limit).iterrows():
        participant_id = user["id_usuario"]
        posts = captions_by_user.get(participant_id, "")
        # Use the same caption-based eligibility criterion in all conditions.
        if not posts.strip():
            exclusions.append({"participant_id": participant_id, "reason": "No captions"})
            continue
        try:
            human_responses = [parse_human_response(user[column]) for column in item_columns]
        except ValueError as error:
            raise ValueError(f"Participant {participant_id}: {error}") from error
        participants.append(
            {
                "participant_id": participant_id,
                "data": user.to_dict(),
                "posts": posts,
                "human_responses": human_responses,
            }
        )
    return participants, exclusions


def build_prompt(participant, item_number, template, item_names):
    """Fill an item template with participant data and response alternatives."""
    return template.format(
        **{
            key: value
            for key, value in participant["data"].items()
            if key not in {"item", "opcoes", "posts_usuario"}
        },
        item=item_names[item_number - 1],
        opcoes=BDI_OPTIONS[item_number - 1],
        posts_usuario=participant["posts"],
    )


def extract_response(text):
    """Extract a 0–3 answer, falling back to the last valid number in the text."""
    text = text.strip()
    text = re.sub(
        r"1\.\s*Examine cuidadosamente a correlação entre as publicações do indivíduo e o item avaliado.*",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    match = re.search(r"<\s*([0-3])[ab]?\s*>", text)
    if match:
        return int(match.group(1))
    match = re.match(r"^\s*[0-3]\.\s*([0-3])[ab]?\b", text)
    if match:
        return int(match.group(1))
    matches = re.findall(r"\b([0-3])[ab]?\b", text)
    return int(matches[-1]) if matches else None


def request_response(model, prompt, mode):
    """Request an item response, optionally using an assistant priming prefix."""
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_NEW_TOKENS},
    }
    if mode == "priming":
        route = "/api/chat"
        payload["messages"] = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": PRIMING_PREFIX},
        ]
    else:
        route = "/api/generate"
        payload.update(prompt=prompt, keep_alive=-1)
    with requests.post(OLLAMA_URL + route, json=payload, timeout=REQUEST_TIMEOUT) as response:
        response.raise_for_status()
        data = response.json()
    text = data["message"]["content"] if mode == "priming" else data["response"]
    if not isinstance(text, str):
        raise ValueError("Ollama returned a non-text response.")
    return text


def simulate_item(model, prompt):
    """Attempt generation, then priming, then a flagged random fallback."""
    attempts = []
    for mode in ("normal", "priming"):
        try:
            text = request_response(model, prompt, mode)
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            attempts.append({"mode": mode, "error": str(error)})
            # Request failures leave the item unanswered.
            return None, "error", attempts
        prediction = extract_response(text)
        attempts.append({"mode": mode, "text": text, "prediction": prediction})
        if prediction is not None:
            return prediction, mode, attempts
    return random.randint(0, 3), "random", attempts


def score_severity(score):
    if score is None:
        return None
    return (
        "minimal"
        if score <= 13
        else "mild" if score <= 19 else "moderate" if score <= 28 else "severe"
    )


def simulate_participant(participant, model, iteration, test, template, item_names):
    """Simulate all 21 items and calculate participant scores."""
    started = time.monotonic()
    item_rows = []
    predictions = []
    for number, human_response in enumerate(participant["human_responses"], 1):
        prompt = build_prompt(participant, number, template, item_names)
        prediction, source, attempts = simulate_item(model, prompt)
        predictions.append(prediction)
        item_rows.append(
            {
                "model": model,
                "iteration": iteration,
                "test": test,
                "participant_id": participant["participant_id"],
                "item": number,
                "human_response": human_response,
                "predicted_response": prediction,
                "source": source,
                "priming": any(attempt["mode"] == "priming" for attempt in attempts),
                "random": source == "random",
                "invalid_responses": sum(
                    "text" in attempt and attempt["prediction"] is None for attempt in attempts
                ),
                "attempts": json.dumps(attempts, ensure_ascii=False),
            }
        )
    complete = all(value is not None for value in predictions)
    human_score = sum(participant["human_responses"])
    predicted_score = sum(predictions) if complete else None
    result = {
        "model": model,
        "iteration": iteration,
        "test": test,
        "participant_id": participant["participant_id"],
        "complete": complete,
        "human_score": human_score,
        "predicted_score": predicted_score,
        "absolute_score_error": abs(human_score - predicted_score) if complete else None,
        "human_depression": human_score >= 20,
        "predicted_depression": predicted_score >= 20 if complete else None,
        "human_severity": score_severity(human_score),
        "predicted_severity": score_severity(predicted_score),
        "elapsed_seconds": time.monotonic() - started,
    }
    for number, (human, predicted) in enumerate(
        zip(participant["human_responses"], predictions), 1
    ):
        result[f"item_{number}_human"] = human
        result[f"item_{number}_predicted"] = predicted
    return result, item_rows


def calculate_metrics(participant_rows, item_rows):
    """Average accuracies across iterations; keep failed questionnaires out of totals."""
    results = pd.DataFrame(participant_rows)
    items = pd.DataFrame(item_rows)
    summaries = []
    for model, model_results in results.groupby("model", sort=False):
        valid = model_results[model_results["complete"]]
        model_items = items[items["model"] == model]
        answered = model_items.dropna(subset=["predicted_response"])
        summary = {
            "model": model,
            "questionnaires": len(model_results),
            "complete_questionnaires": len(valid),
            "failed_items": int(model_items["predicted_response"].isna().sum()),
            "invalid_responses": int(model_items["invalid_responses"].sum()),
            "priming_items": int(model_items["priming"].sum()),
            "random_items": int(model_items["source"].eq("random").sum()),
            "score_mae": valid["absolute_score_error"].mean(),
        }
        for label, human, predicted in (
            ("score_accuracy", "human_score", "predicted_score"),
            ("depression_accuracy", "human_depression", "predicted_depression"),
            ("severity_accuracy", "human_severity", "predicted_severity"),
        ):
            summary[label] = (
                valid[human].eq(valid[predicted]).groupby(valid["iteration"]).mean().mean()
            )
        for number in range(1, 22):
            group = answered[answered["item"] == number]
            summary[f"item_{number}_accuracy"] = (
                group["human_response"]
                .eq(group["predicted_response"])
                .groupby(group["iteration"])
                .mean()
                .mean()
            )
        for value in range(4):
            summary[f"response_{value}_percent"] = (
                answered["predicted_response"].eq(value).mean() * 100
            )

        # Use a strict majority vote among participants with complete repetitions.
        votes = valid.groupby("participant_id")["predicted_depression"].agg(["sum", "count"])
        expected_count = model_results.groupby("participant_id").size()
        votes = votes[votes["count"].eq(expected_count.reindex(votes.index))]
        predicted = votes["sum"] > votes["count"] / 2
        human = valid.groupby("participant_id")["human_depression"].first().reindex(votes.index)
        for label, mask in {
            "true_positive": human & predicted,
            "true_negative": ~human & ~predicted,
            "false_positive": ~human & predicted,
            "false_negative": human & ~predicted,
        }.items():
            summary[label] = int(mask.sum())
        repeated = answered.groupby(["participant_id", "item"])["predicted_response"].agg(
            ["count", "nunique"]
        )
        repeated = repeated[repeated["count"] > 1]
        summary["changed_items_percent"] = repeated["nunique"].gt(1).mean() * 100
        summaries.append(summary)
    return pd.DataFrame(summaries)


def save_table(rows, path):
    """Replace each CSV only after its temporary file has been written."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--users-csv", type=Path, default=BASE_DIR / "SRC/data/anonymized/instagram_anon.csv"
    )
    parser.add_argument(
        "--posts-json",
        type=Path,
        default=BASE_DIR / "SRC/data/anonymized/instagram_compiled_anon_wtags.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for this run (defaults to a timestamped directory).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Llama3", "Gemma3", "Mistral"],
        help="Exact local Ollama model names.",
    )
    parser.add_argument(
        "--test",
        type=int,
        choices=range(1, 6),
        default=4,
        help="Experimental condition, 1–5 (see documentation; default: 4).",
    )
    parser.add_argument(
        "--limit", type=int, default=221, help="Number of CSV rows to inspect before exclusions."
    )
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.limit, args.iterations, args.workers) < 1:
        parser.error("limit, iterations, and workers must be positive.")
    if len(set(args.models)) != len(args.models):
        parser.error("Model names must be unique.")

    participants, exclusions = load_participants(
        args.users_csv, args.posts_json, args.limit, args.test
    )
    if not participants:
        parser.error("No eligible participants.")
    template = (PROMPT_DIR / PROMPT_FILES[args.test]).read_text(encoding="utf-8")
    item_names = json.loads((PROMPT_DIR / "item_names.json").read_text(encoding="utf-8"))
    started = datetime.now(timezone.utc)
    output_dir = args.output_dir or BASE_DIR / "results/bracis" / started.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "started_utc": started.isoformat(),
        "test": args.test,
        "models": args.models,
        "iterations": args.iterations,
        "workers": args.workers,
        "limit": args.limit,
        "participants": len(participants),
        "max_posts": 20,
        "temperature": TEMPERATURE,
        "num_predict": MAX_NEW_TOKENS,
        "ollama_url": OLLAMA_URL,
        "timeout_seconds": REQUEST_TIMEOUT,
        "fallback_sequence": ["normal", "priming", "random"],
        "random_fallback_seed": None,
        "users_csv": str(args.users_csv.resolve()),
        "posts_json": str(args.posts_json.resolve()),
        "users_sha256": hashlib.sha256(args.users_csv.read_bytes()).hexdigest(),
        "posts_sha256": hashlib.sha256(args.posts_json.read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "exclusions": exclusions,
    }
    (output_dir / "run.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "prompt.txt").write_text(template, encoding="utf-8")
    participant_rows, item_rows = [], []
    for model in args.models:
        print(f"Running {model}: {len(participants)} participants, {args.iterations} iteration(s)")
        for iteration in range(1, args.iterations + 1):
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                tasks = [
                    executor.submit(
                        simulate_participant,
                        participant,
                        model,
                        iteration,
                        args.test,
                        template,
                        item_names,
                    )
                    for participant in participants
                ]
                for task in as_completed(tasks):
                    result, responses = task.result()
                    participant_rows.append(result)
                    item_rows.extend(responses)
                    save_table(participant_rows, output_dir / "participant_results.csv")
                    save_table(item_rows, output_dir / "item_responses.csv")
                    print(
                        f"  Iteration {iteration}, participant {result['participant_id']}: "
                        f"{'complete' if result['complete'] else 'incomplete'}"
                    )
    metrics = calculate_metrics(participant_rows, item_rows)
    save_table(metrics, output_dir / "summary.csv")
    print(
        metrics[["model", "complete_questionnaires", "score_mae", "depression_accuracy"]].to_string(
            index=False
        )
    )
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
