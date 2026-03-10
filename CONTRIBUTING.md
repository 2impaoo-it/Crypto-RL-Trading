# Contributing to Crypto-RL-Trading-Portfolio

Thank you for considering contributing to this project! This document provides guidelines and instructions for contributing.

## Code of Conduct

Please be respectful and constructive in all interactions. We aim to maintain a welcoming environment for all contributors.

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in Issues
2. If not, create a new issue with:
   - Clear, descriptive title
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, etc.)

### Suggesting Features

1. Open an issue with the `enhancement` label
2. Describe the feature and its use case
3. Explain why it would be valuable

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Write/update tests
5. Run tests: `pytest tests/ -v`
6. Commit: `git commit -m "Add feature: description"`
7. Push: `git push origin feature/your-feature`
8. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/Crypto-RL-Trading-Portfolio.git
cd Crypto-RL-Trading-Portfolio

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Install dev dependencies
pip install pytest pytest-cov black isort flake8
```

## Code Style

- Follow PEP 8
- Use type hints
- Write docstrings for all public functions
- Maximum line length: 88 characters (Black default)

### Formatting

```bash
# Format code
black src/ tests/
isort src/ tests/

# Check linting
flake8 src/ tests/
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_env.py -v
```

## Project Structure

```
├── src/
│   ├── envs/           # Trading environments
│   ├── models/         # ML models (LSTM, PPO, PSO)
│   └── utils/          # Utilities and metrics
├── tests/              # Test files
├── scripts/            # Utility scripts
├── configs/            # Configuration files
├── data/               # Data directory
├── checkpoints/        # Model checkpoints
└── reports/            # Generated reports
```

## Commit Messages

Follow conventional commits:

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `test:` Adding/updating tests
- `refactor:` Code refactoring
- `style:` Code style changes

## Questions?

Open an issue with the `question` label or reach out to the maintainers.

Thank you for contributing!
