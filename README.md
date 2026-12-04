# temporal-knowledge-conflict

This repository contains the code for the Master's thesis

**Explaining Factual Knowledge Conflicts Through a Temporal Lens** <br>
*Yuxin Xue* <br>
Technische Universität Berlin, Quality & Usability Lab, 2026

It studies how language models answer time-dependent factual questions ("Who was the head of government of X in
2015?") when the answer changed over time, using Llama 3 8B, Ministral 3 8B and Qwen3.5 9B (Qwen3.5 4B for
replication).

```bibtex
@mastersthesis{xue2026temporal,
    title={Explaining Factual Knowledge Conflicts Through a Temporal Lens},
    author={Yuxin Xue},
    school={Technische Universit{\"a}t Berlin},
    year={2026}
}
```

## Getting started

1. Install the dependencies with Conda (or build the GPU image from the `Dockerfile`).

    ```
    conda env create -f environment.yaml
    conda activate temporal-knowledge-conflict
    ```

2. Llama 3 is gated on the Hugging Face Hub: export `HF_TOKEN`. Checkpoints are downloaded at the revisions pinned in
   `configs/model/*.yaml`.

3. Run `bash scripts/build_data.sh`: it downloads the thesis data from Hugging Face and builds the study inputs
   offline. See [DATA.md](DATA.md). `bash scripts/download_outputs.sh` downloads the
   [saved thesis outputs](https://huggingface.co/datasets/wepolyu/temporal-knowledge-conflict-outputs) (`ADAPTERS=1`
   adds the LoRA adapters); `python outputs/replay_outputs.py outputs <scratch-dir>` reruns the analyses on them.

4. Each study type has one script in `scripts/`, which runs its variants for the thesis models, including the upstream
   studies it reads. `MODELS` overrides the model list and `VARIANTS` selects variants, e.g.
   `MODELS=llama3_8b VARIANTS=interchange bash scripts/time_frame.sh`. `scripts/reanalysis.sh` runs the cross-study
   analyses on their outputs. `TKC_SIZE=one_unit` runs every stage on one unit as a quick check.

`python -m pytest` runs the CPU checks (about a minute).

The key entry point is `src/run.py`:

```
python -m src.run study=<type>/<name> model=<model> [key=value ...]
python -m src.run data=<step>
```

Study tables and a `manifest.json` (commit, resolved config, input hashes, seeds) go to `outputs/study/...`.
The scripts skip a run with the same resolved config; after editing a file a config points to, delete that run.
Any config value can be overridden on the command line.

| Study type | What it measures |
|---|---|
| `answers` | native answers to dated, undated, recall, recognition and cue questions |
| `context` | answers with reference notes or records placed in the context |
| `time_route` | where the asked time is read and carried: layers, heads, spans, templates |
| `time_frame` | the asked time as a learned subspace (Boundless DAS): interchange, transfer, removal |
| `time_write` | writing a time into the read positions: recovery, scans, edges, restoration |
| `time_read` | decoding the asked time from internal states without intervention |
| `learning` | controlled LoRA exposure schedules on fictional facts: count, recency, order, allocation |
| `notices` | correction and change notices in fictional registries, learned or in context |
| `injection` | LoRA exposure to real facts without and with tenure years |
| `reanalysis` | table-based analyses across the saved study outputs |

Terms are defined in [GLOSSARY.md](GLOSSARY.md); the variants of each type are the files in `configs/study/<type>/`.

The patching engine lives in `src/interventions/`. `src/methods/` contains
[activation patching](src/methods/patching.py), [steering](src/methods/steering.py), [DAS](src/methods/das.py),
[matched controls](src/methods/controls.py), [LoRA](src/methods/lora.py) and [probing](src/methods/probing.py).
Shared study orchestration, arms and site loading live in `src/study/`. Study implementations live in `src/studies/`.

## Maintainers

* Yuxin Xue
