# UV Setup for Local Development

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver, written in Rust. It's significantly faster than pip and provides better dependency resolution.

## Installation

### macOS/Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Dartmouth Lab Setup

For Dartmouth's Lab environment, install uv to a persistent location that survives between sessions:

```bash
# Create persistent directory
mkdir -p ~/workspace/.local/bin

# Install uv to persistent location
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=~/workspace/.local/bin sh

# Add to PATH (add this to your ~/.bashrc)
export PATH="$HOME/workspace/.local/bin:$PATH"

# Verify installation
~/workspace/.local/bin/uv --version
```

### Quick Setup (Using Provided .env File)
```bash
# After installing uv, source the environment file
source dartmouth_lab_uv.env

# Or use dot notation
. dartmouth_lab_uv.env

# For persistent setup, add to your shell profile
echo "source ~/workspace/ml-team-5-project/dartmouth_lab_uv.env" >> ~/.bashrc

# Verify environment is configured
echo $UV_CONFIG_DIR  # Should show: /home/coder/workspace/.uv
echo $UV_CACHE_DIR   # Should show: /home/coder/workspace/.uv/cache
```

### Automated Setup
```bash
# In scripts or automated workflows
if [ -f "dartmouth_lab_uv.env" ]; then
    source dartmouth_lab_uv.env
    echo "UV environment loaded"
else
    echo "dartmouth_lab_uv.env not found"
fi
```

### Persistent UV Configuration
```bash
# Create uv config directory in persistent location
mkdir -p ~/workspace/.uv

# Set UV_CONFIG_DIR environment variable
export UV_CONFIG_DIR="$HOME/workspace/.uv"

# Add cache directory to persistent location
export UV_CACHE_DIR="$HOME/workspace/.uv/cache"
```

## Verify Installation

## Project Setup with UV

### 1. Initialize Project (if not already done)
```bash
cd ml-team-5-project
```

### 2. Create Virtual Environment
```bash
# Create a virtual environment in .venv
uv venv .venv
```

### 3. Activate Virtual Environment
```bash
# On macOS/Linux
source .venv/bin/activate


### 4. Install Dependencies
```bash
# Primary method: Add dependencies to pyproject.toml
uv add -r requirements.txt
uv sync

# For existing projects with pyproject.toml
uv sync

# Add additional packages to project
uv add numpy pandas scikit-learn matplotlib opencv-python
```

## Development Workflow

### Adding Dependencies
```bash
# Add to project dependencies (updates pyproject.toml)
uv add numpy pandas scikit-learn

# Add development dependencies
uv add --dev pytest ruff

# Add optional dependencies
# uv add --optional torch torchvision
```

### Syncing Dependencies
```bash
# Install all dependencies from pyproject.toml
uv sync

# Sync with requirements.txt (after adding to pyproject.toml)
uv add -r requirements.txt
uv sync
```

### Running Scripts
```bash
# Run Python scripts
uv run python script.py

# Run Jupyter notebooks
uv run jupyter lab

# Run tests
uv run pytest
```
## Common Commands

### Package Information
```bash
# Show installed packages (with versions)
uv pip list

# Show installed packages in requirements format
uv pip freeze

# Show outdated packages
uv pip list --outdated

# Show detailed info for specific package
uv pip show package-name
```

### Package Management
```bash
# Add packages to project (updates pyproject.toml)
uv add package-name

# Upgrade packages in project
uv add --upgrade package-name

# Remove packages from project
uv remove package-name

# Reinstall packages
uv pip install --reinstall package-name

# Clean cache
uv cache clean
```

## Integration with IDEs

### VS Code
Add to `.vscode/settings.json`:
```json
{
    "python.defaultInterpreterPath": ".venv/bin/python",
    "python.terminal.activateEnvironment": true
}
```

## Troubleshooting

### Permission Errors
```bash
# If you get permission errors, try:
uv venv --python 3.12  # Specify Python version
```

### Cache Issues
```bash
# Clear cache and retry
uv cache clean
uv pip install --reinstall package-name
```

### Python Version Issues
```bash
# List available Python versions
uv python list

# Use specific Python version
uv venv --python 3.12
```

## Resources

- [Official Documentation](https://docs.astral.sh/uv/)
- [GitHub Repository](https://github.com/astral-sh/uv)
- [Getting Started Guide](https://docs.astral.sh/uv/getting-started/)