# LLM-based BDI-II simulation

This repository contains an early study of how local language models simulate responses to the 21 items of the Beck Depression Inventory II (BDI-II). It compares models, prompt strategies, and biodemographic or Instagram context. 

## Repository contents

- `SRC/BDI_simulation.py` contains an early experimental script. Its current settings select the Instagram context, the subject role, and item-by-item responses. It uses Llama3, Gemma3, and Mistral as models.
- `results/llm_bdi_simulation_overall_results.csv` contains aggregate results across contexts and roles. 
- `results/Data_Dictionary.md` describes the result columns and metrics.

## Running the script

The script requires a local Ollama server and the Python packages `pandas`, `requests`, and `ollama`. Model names in the script must match those installed in Ollama.

It expects two input files under `SRC/data/anonymized/`:

- `instagram_anon.csv`
- `instagram_compiled_anon_wtags.json`

These data files are sensitive and protected, thus, not included in the repository. After supplying compatible data and reviewing the model settings, run:

```bash
cd SRC
python BDI_simulation.py
```

The script starts the experiment immediately and writes CSV files with aggregate, participant, and item-level responses. 
