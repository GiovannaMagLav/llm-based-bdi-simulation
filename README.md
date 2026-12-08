# LLM-based BDI-II simulation

This repository contains an early study of how local language models simulate responses to the 21 items of the Beck Depression Inventory II (BDI-II). It compares models, prompt strategies, and biodemographic or Instagram context. 

## Repository contents

- `SRC/run_simulation.py` is the recommended entry point for running the experiments. It provides command-line settings, input validation, and participant-level saving.
- `prompts` contains the prompt templates and item names. Response alternatives are in `SRC/bdi_options.py`.
- `results/llm_bdi_simulation_overall_results.csv` contains aggregate results from the initial implementation across contexts and roles.
- `results/Data_Dictionary.md` describes those result columns and metrics.
docs/SIMULATION.md documents the experimental conditions, settings, and outputs of the recommended runner.
- `SRC/BDI_simulation.py` is the initial experimental implementation, retained for reference. Its current settings select the Instagram context, the subject role, and item-by-item responses. It uses Llama3, Gemma3, and Mistral as models.


# LLM-based BDI-II simulation

This repository contains an early study of how local language models simulate responses to the 21 items of the Beck Depression Inventory II (BDI-II). It compares models, prompt strategies, and biodemographic or Instagram context.

## Repository contents

- `SRC/run_simulation.py` is the recommended entry point for running the experiments. It provides command-line settings, input validation, and participant-level saving.
- `SRC/BDI_simulation.py` is the initial experimental implementation, retained for reference. It uses inline settings and global result structures.
- `SRC/bdi_options.py` contains the BDI-II response alternatives.
- `prompts/bracis/` contains the Portuguese prompt templates and item names.
- `results/llm_bdi_simulation_overall_results.csv` contains aggregate results from the initial implementation across contexts and roles.
- `results/Data_Dictionary.md` describes those result columns and metrics.
- `docs/SIMULATION.md` provides additional details about experimental settings, metrics, and outputs.

## Setup

The recommended runner requires a local Ollama server and the Python packages `pandas` and `requests`.

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Model names must match those installed in Ollama.

By default, the runner expects two input files under `SRC/data/anonymized/`:

- `instagram_anon.csv`
- `instagram_compiled_anon_wtags.json`

These files contain sensitive participant information and are not included in the repository. Other input paths can be supplied through `--users-csv` and `--posts-json`.

## Experimental conditions

The `--test` argument selects the prompt strategy and context for each execution:

| Argument | Strategy | Context |
| --- | --- | --- |
| `--test 1` | Act as a psychiatrist and predict the person's responses (LLM-as-expert)| Biodemographic data |
| `--test 2` | Act as a psychiatrist and predict the author's responses (LLM-as-expert) | Instagram posts |
| `--test 3` | Predict responses through neutral role | Instagram posts |
| `--test 4` | Answer as the author of the posts (LLM-as-subject) | Instagram posts |
| `--test 5` | Answer as the person described by the data (LLM-as-subject) | Biodemographic data |

Each execution runs **only the selected condition**. To compare conditions, run the script again with a different `--test` value.

To evaluate all five conditions, repeat the command with values 1 through 5. They do not run automatically. 

## Running the experiments

Run commands from the repository root.

For example, to evaluate the expert role using Instagram posts:

```bash
python SRC/run_simulation.py --models llama3:8b gemma3:4b mistral:7b --test 2
```
To evaluate the subject role using the same models and context:

```bash
python SRC/run_simulation.py --models llama3:8b gemma3:4b mistral:7b --test 4
```

Replace the model names with those installed locally.

For an initial run with two input rows and one worker:

```bash
python SRC/run_simulation.py --models llama3:8b --test 4 --limit 2 --workers 1
```

Available options include:

| Option | Purpose | Default |
| --- | --- | --- |
| `--test` | Select one experimental condition | `4` |
| `--models` | Select one or more local models | `Llama3 Gemma3 Mistral` |
| `--limit` | Number of input CSV rows considered before exclusions | `221` |
| `--iterations` | Number of repetitions per participant and model | `1` |
| `--workers` | Number of concurrent participant tasks | `4` |
| `--users-csv` | Path to the participant CSV | `SRC/data/anonymized/instagram_anon.csv` |
| `--posts-json` | Path to the Instagram JSON | `SRC/data/anonymized/instagram_compiled_anon_wtags.json` |
| `--output-dir` | New directory for the execution outputs | Timestamped directory under `results/bracis/` |

Run the following command for all command-line options:

```bash
python SRC/run_simulation.py --help
```

## Simulation settings

All five conditions answer the questionnaire item by item.

- Instagram context uses the first 20 most recent posts per participant
- Participants without posts with available captions are excluded from all conditions, including the biodemographic conditions.
- Requests use temperature 0 and a maximum of 5 generated tokens.

## Outputs

Each execution creates a new directory under `results/bracis/`.

| File | Contents |
| --- | --- |
| `run.json` | Settings, input and prompt hashes, participant count, and exclusions |
| `prompt.txt` | Prompt template used in the execution |
| `item_responses.csv` | Human and predicted item responses, fallback flags, raw responses, and errors |
| `participant_results.csv` | Item responses, total scores, severity categories, and completion status |
| `summary.csv` | Aggregate metrics and failure counts |

Participant and item results are saved after each completed participant.

## Reference implementation

`SRC/BDI_simulation.py` is kept unchanged as a record of the initial implementation. Its current settings select Instagram context, the subject role, item-by-item responses, and the Llama3, Gemma3, and Mistral models.

Use `SRC/run_simulation.py` for new runs.
