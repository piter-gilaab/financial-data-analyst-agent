# Financial Data Analyst Agent

A portfolio and learning project that answers natural-language questions about a fictional financial dataset. A language model decides which analytical tool to call, Python and Pandas calculate the result, and the model explains that result in clear language.

The project intentionally uses the Hugging Face `InferenceClient` directly—without LangChain, LlamaIndex, or another agent framework—so the tool-calling loop remains visible and understandable.

## Objective

This project demonstrates a strict separation of responsibilities:

- **LLM:** interprets the question, selects tools, and explains tool results.
- **Python/Pandas:** filters, groups, sums, ranks, and calculates every financial value.

The LLM is never the source of financial numbers.

## Architecture

```text
User Question
     ↓
Financial Data Analyst Agent
     ↓
LLM decides which tool to call
     ↓
Python / Pandas Financial Tool
     ↓
data/financial_data.csv
     ↓
Calculated Result
     ↓
LLM explains the result
     ↓
User
```

The agent sends JSON schemas describing its tools to a function-calling-compatible model. When the model returns a `tool_call`, the application validates its name and arguments, executes a registered Python function, appends the serialized result to the conversation, and calls the model again for the final response. No `eval()` or generated Python code is used.

## Project structure

```text
financial-data-analyst-agent/
├── data/
│   └── financial_data.csv
├── notebooks/
│   ├── generate_dataset.ipynb
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── agents.py
│   ├── financial_tools.py
│   └── prompts.py
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
├── test_llm.py
└── README.md
```

## Dataset

`data/financial_data.csv` contains 750 reproducible fictional transactions across 2024 and 2025. It includes expenses and revenue, ten expense categories, six departments, varied suppliers, payment methods, and statuses. The generation notebook uses seed `42`.

The data is fictional, uses USD as its illustrative currency, and should not be used for real financial decisions.

## Technologies

- Python
- Pandas
- Jupyter Notebook
- `huggingface_hub` and `InferenceClient`
- `python-dotenv`
- Git/GitHub

## Installation

Python 3.10 or newer is recommended.

```bash
git clone <repository-url>
cd financial-data-analyst-agent
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Configuration

Create a local environment file from the example:

```bash
cp .env.example .env
```

Then replace the placeholder with a Hugging Face access token:

```dotenv
HF_TOKEN=your_huggingface_token_here
```

The `.env` file is ignored by Git. Never commit a real token.

## Usage

Run the interactive CLI:

```bash
python app.py
```

Ask as many questions as needed, then type `exit` or `quit`.

Example questions:

- What category had the highest expenses?
- How much did the Technology department spend?
- What are the five largest expenses?
- Which suppliers received the most money?
- How did monthly revenue evolve?
- What was the net result between 2025-01-01 and 2025-06-30?
- Compare total revenue and total expenses.

## Notebooks

Start Jupyter from the repository root:

```bash
jupyter notebook
```

- `generate_dataset.ipynb` explains and reproduces the CSV.
- `exploratory_analysis.ipynb` validates the data and explores totals, categories, departments, suppliers, trends, and largest transactions.

To regenerate the committed dataset non-interactively:

```bash
jupyter execute notebooks/generate_dataset.ipynb
```

## Integration smoke test

With a valid `HF_TOKEN` configured, run:

```bash
python test_llm.py
```

This focused test checks `.env` loading, token presence, `InferenceClient` connectivity, model response, and a deterministic function call. The application's financial logic remains in `src/`.

## Available financial tools

The initial tool set calculates:

- total expenses, total revenue, and net result;
- expenses grouped by category or department;
- expenses for a specific category or department;
- revenue grouped by category;
- largest individual expenses and top suppliers;
- monthly expenses and revenue;
- totals and net result for a date range.

All tools return simple JSON-serializable structures.

## Current limitations

- The agent analyzes one static local CSV and does not retain chat history between questions.
- Results use all statuses, including pending and cancelled records, as part of the fictional ledger.
- The default model and its availability depend on Hugging Face Inference Providers and account access.
- There is no chart-generation tool, database, web interface, or automated test suite yet.
- The dataset is fictional and the output is educational, not financial advice.

## Possible improvements

- Add status, payment-method, supplier, and flexible aggregation filters.
- Add deterministic tests for every Pandas tool and mocked tests for the agent loop.
- Make the model configurable through an environment variable.
- Add chart tools that return saved visualizations.
- Support conversation history and follow-up questions.
- Add data-quality reports and CSV schema validation.

## License

Add a license before redistributing or accepting external contributions.
