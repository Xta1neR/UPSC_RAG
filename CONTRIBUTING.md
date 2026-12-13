# Contributing to UPSC_RAG

Thank you for helping improve **UPSC_RAG** for UPSC CSE aspirants!

## How to Contribute

1. **Fork** the repository (`https://github.com/Xta1neR/UPSC_RAG`) and clone your fork.
2. **Create a feature branch**:
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. **Set up your local dev environment**:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```
4. **Make your changes** following the codebase conventions:
   - Keep backend logic modular across `config.py`, `retriever.py`, `study_engine.py`, `planner.py`, `state_manager.py`, and `server.py`.
   - Never commit `.env`, API keys, or copyrighted PDFs (`data/` is gitignored).
   - Add or update unit/integration tests in `tests/`.
5. **Run the full test suite** before opening a Pull Request:
   ```bash
   python -m unittest discover -s tests -v
   ```
6. **Open a Pull Request** against `main` with a clear description of the problem solved and test results.

## Reporting Bugs & Suggesting Features

- Check [existing issues](https://github.com/Xta1neR/UPSC_RAG/issues) first.
- Include steps to reproduce, environment details (OS, Python version, LLM provider), and any relevant error logs.
