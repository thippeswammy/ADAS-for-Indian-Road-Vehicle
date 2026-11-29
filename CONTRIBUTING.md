# Contributing to ADAS for Indian Road Vehicle

Thank you for your interest in contributing! This project aims to make drivable road segmentation and ADAS perception more reliable on unstructured Indian roads.

## Ways to Contribute

- **Bug Fixes & Refactoring**: Improving cross-platform path handling, CLI flags, or inference speed.
- **Model & Benchmark Results**: Reporting IoU/FPS benchmarks across new resolutions, edge hardware (Jetson, TensorRT, ONNX), or additional YOLO backbones.
- **Dataset Tooling**: Adding annotation converters (e.g., Cityscapes, BDD100K, Mapillary Vistas, IDD variants) or data quality checks.
- **Documentation**: Improving setup instructions, GitHub Wiki pages, or troubleshooting tips.

## Development Workflow

1. **Fork the repository** and clone your fork locally:
   ```bash
   git clone https://github.com/<your-username>/ADAS-for-Indian-Road-Vehicle.git
   cd ADAS-for-Indian-Road-Vehicle
   ```
2. **Create a dedicated branch**:
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. **Install dependencies** in an isolated virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Follow project conventions**:
   - Use `argparse` or YAML configs rather than hardcoded absolute paths (e.g., avoid `C:\...` or `D:\...`).
   - Do **not** commit large binary weights (`*.pt`, `*.onnx`), raw datasets, or video outputs.
   - Keep code formatted cleanly (PEP 8) and add docstrings to new functions and CLI scripts.
5. **Test your changes**:
   - Verify Python syntax (`python -m compileall .`) and run `--help` on modified CLI scripts.
6. **Open a Pull Request** describing what changed, why it helps, and how you tested it.

## Code of Conduct

Be respectful, constructive, and collaborative in issues, discussions, and pull requests.
