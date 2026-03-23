# virtual-column-pandas

Implementation of the task for adding a virtual column to a pandas
`DataFrame`.

## Structure

```text
.
├── solution.py
├── tests/
│   ├── test_virtual_column.py
│   └── test_virtual_column_custom.py
└── pyproject.toml
```

## Setup

Create a virtual environment and install the project with development
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run tests

```bash
python -m pytest
```
