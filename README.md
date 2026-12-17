# smarthomeXAI

An LLM-driven, explainable smart-home assistant. It turns free-form commands into structured device actions, checks them with a context-aware **intent firewall**, grounds them in learned user **habits** via RAG, and explains every decision.

Companion code for the paper *"An LLM-driven IoT-based Smart Home Automation Framework with Intent Firewall and Habit-Aware Reasoning"*.

## What it does

```
user command ──► LLM parser ──► intent firewall ──► device API ──► explanation
                    │                 ▲
        habit DB + RAG (context)      │
        vision context (YOLOv8n) ─────┘
```

| Component | File(s) | Description |
|---|---|---|
| Command parsing | `llm_interface.py` | Local LLM (Mistral via Ollama) converts a command to `{device, location, action}` JSON, with device-name normalization and multi-command parsing. |
| Intent firewall | `intent_firewall.py` | Rule-based safety engine: risk patterns (e.g. "unlock all doors"), per-device risk tiers (LOW / MEDIUM / HIGH), time-of-day context. Returns allow, confirm, or block, with a human-readable explanation. |
| Habit-aware RAG | `rag_engine.py`, `added_habit_db.json`, `knowledge.txt` | FAISS retrieval over a device/policy knowledge file (Ollama `nomic-embed-text`), plus a habit database for routine matching and deviation detection. |
| Chain-of-Reasoning | `cor_implementation.py` | Pipeline: perception output → temporal segmentation → structured context → retrieval → decision, with habit-deviation prompts. |
| Vision context | `vision_module.py`, `vision_intents.py`, `yolov8n.pt` | YOLOv8n object detection and spatial relations (e.g. person near stove) used as extra safety context. |
| Explanations | `smart_explainer.py`, `explanation_generator.py` | Natural-language explanations of predictions and decisions. |
| Device layer | `smart_home_api.py` | Simulated device control (lights, doors, thermostat, cameras, TV). |
| Data | `activities.csv`, `context_summary.json`, `preprocess_dataset.py`, `process_commands.py` | 643-record activity/command corpus and preprocessing (States2JSON, sliding windows). |
| Evaluation | `added_evaluation.py` | Evaluation harness (see *Status and limitations*). |

## Setup

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```bash
git clone https://github.com/aditii010/smarthomeXAI.git
cd smarthomeXAI

pip install pandas numpy scikit-learn matplotlib seaborn pytz opencv-python \
            ultralytics langchain langchain-community langchain-ollama faiss-cpu

ollama pull mistral
ollama pull nomic-embed-text
```

## Usage

```bash
python main.py            # interactive assistant
bash run_examples.sh      # demo of the full pipeline
```

Example commands:

```
turn on the bedroom lights
unlock all doors                 # blocked or confirmation required by the firewall
set thermostat to 24
why did you block that?          # explanation
```

Type `help` in the assistant for the list of commands and `test` to verify the setup.

## Dataset

`activities.csv` has 643 records across 16 household locations (start time, location, time of day, object, posture, duration, activity). Part of it is hand-authored to cover device-control commands (lighting, locks, climate, appliances) that passive sensors do not capture. It is not a raw sensor recording.

The sensor-level experiments in the paper use the public Örebro dataset (Chimamiwa et al., *Data in Brief*, 2021; [DOI 10.17632/t9n68ykfk3.1](https://data.mendeley.com/datasets/t9n68ykfk3/1)), which is not redistributed here.

## Status and limitations

This is research code and a work in progress.

- `added_evaluation.py` is a **synthetic evaluation harness**: it generates simulated windows and samples predictions from a confidence model. Its numbers and the confusion-matrix images in this repo are **not** benchmark results on real data.
- The firewall is **rule-based** (regex patterns, device risk tiers, time context). There is no learned or reinforcement-learning component in this repository.
- Activity recognition with a trained LSTM / XGBoost model, baseline comparisons (GPT-4, Claude, SAGE, Sasha, SmartHome-LLM) and latency measurements on edge hardware are **not** included in this repository.
- `main.py` optionally imports a `state_manager` module that is not included; it falls back to a stub.
- `tempCodeRunnerFile.py` and `smart_home.log` are leftovers and can be ignored.

Re-run evaluations with a chronological train/test split, multiple seeds and confidence intervals are planned.

## Related work

Builds on ideas from SAGE (Rivkin et al., *IEEE IoT Journal*, 2025) and related LLM smart-home agents; see the paper for the full discussion.

## Authors

Aashima Sharma, Arzoo Miglani, Simarjit Kaur, Aditi Sikarwar, Monia Digra.

## License

No license has been chosen yet. Add one (for example MIT) before reuse.


---

More of my GPU and LLM systems work: [github.com/aditii010](https://github.com/aditii010)
