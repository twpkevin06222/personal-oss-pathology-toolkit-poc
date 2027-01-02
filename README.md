# personal-oss-pathology-toolkit-poc

Tutorials for two pathology packages: [pathotrain](https://pypi.org/project/pathotrain/)
trains models, and [pathoinfer](https://pypi.org/project/pathoinfer/) runs them on whole
slides.

## Setup

### Tested environment

| **Component** | **Specs** |
|:---|:---|
| **OS** | Ubuntu 24.04.3 LTS (x86_64) |
| **GPU** | NVIDIA GeForce RTX 5090, 32 GB |
| **CPU** | Intel Core Ultra 7 265K |
| **CUDA** | 13.0 |
| **NVIDIA driver** | 595.71.05 |

### Installation

**1. Install [uv](https://docs.astral.sh/uv/)**, if `uv --version` does not work:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Create the environment** in the repo's root folder. uv downloads Python 3.12 if needed:

```bash
uv venv --python 3.12
```

**3. Install the packages:**

```bash
uv pip install --torch-backend cu130 --no-deps -r requirements.txt
```

Keep both options. `--torch-backend cu130` gets PyTorch built for CUDA 13.0. `--no-deps`
installs exactly the versions listed; `requirements.txt` already includes every dependency.

**4. Check it:**

```bash
uv pip check
uv run python -c "import torch, openslide, pathotrain, pathoinfer; print(torch.cuda.is_available())"
```

The first should report that all packages are compatible, the second should print `True`.

## Data source

| Task | Data source | Used in |
|---|---|---|
| Segmentation | [TIGER challenge](https://tiger.grand-challenge.org/Home/) | `pathotrain_tutorial/segmentation_TIGER`, `pathoinfer_tutorial/pathoinfer_seg` |
| Tissue QC (inference only) | TIGER slides, model [JaumeLab/TissueQC](https://huggingface.co/JaumeLab/TissueQC) | `pathoinfer_tutorial/pathoinfer_tissue_qc` |

## Checks

Pull requests are scanned for secrets with Gitleaks and linted with Ruff and ShellCheck. To run
the same checks before every commit, set this up once per clone:

```bash
uvx pre-commit install
```

## Update a package

Change its version in `requirements.txt`, then repeat steps 3 and 4.
