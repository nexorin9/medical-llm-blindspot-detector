# Medical LLM Blindspot Detector

A medical LLM knowledge blind spot detection and visualization system — modeling medical knowledge coverage test sets as enumerable knowledge domains, using semantic entropy + self-assessment + probing black-box testing to systematically detect capability boundaries of medical LLMs across various knowledge domains, outputting a "blind spot map" visualization to help clinical decision-makers understand the applicable boundaries of AI.

## Core Features

- **Knowledge Domain System Modeling**: Model medical knowledge as a hierarchical structure (department → disease → medication/procedure)
- **Semantic Entropy Measurement**: Detect uncertainty by measuring answer semantic consistency through multiple samplings
- **Self-Assessment Confidence**: Have LLMs perform metacognitive annotation on their own responses
- **Probing Black-Box Testing**: Systematically probe LLM capability boundaries across knowledge domains
- **Blind Spot Analysis Engine**: Calculate blind spot scores for each knowledge domain, classify error types
- **Visualization Dashboard**: Radar charts, heatmaps and other visualizations to display blind spot distribution

## Tech Stack

- **Python**: Core engine (knowledge domain modeling, probing engine, analysis engine)
- **TypeScript/Node.js**: CLI tools and Web visualization
- **FastAPI**: REST API service
- **D3.js**: Data visualization

## Project Structure

```
medical-llm-blindspot-detector/
├── src/
│   ├── knowledge_domain/    # Knowledge domain data model
│   ├── probe_engine/        # LLM probing engine
│   ├── analysis/           # Blind spot analysis engine
│   ├── storage/            # Result storage layer
│   ├── api/                # FastAPI server
│   ├── cli/                # TypeScript CLI
│   └── web/                # Web dashboard
├── data/                   # Data directory
├── tests/                  # Test files
└── package.json
```

## Quick Start

### Installation

```bash
# Python dependencies
pip install -r requirements.txt

# Node.js dependencies
npm install
```

### Using CLI

```bash
# List knowledge domains
npx blindspot domain list

# Run probing
npx blindspot probe run --domain <domain_id>

# Analyze blind spots
npx blindspot analyze run --probe-id <probe_id>

# Generate report
npx blindspot report generate --probe-id <probe_id>
```

### Start Web Dashboard

```bash
npx blindspot web start
```

## Supported LLM Providers

- OpenAI GPT
- Anthropic Claude
- Local simulation (Mock mode)

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
