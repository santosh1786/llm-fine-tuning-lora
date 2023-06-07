# Llm Fine Tuning Lora

LLM fine-tuning with LoRA and QLoRA on custom datasets

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- PEFT-based retrieval pipeline
- Document chunking with overlap
- Cosine similarity search
- RAG pattern for context-aware generation

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
