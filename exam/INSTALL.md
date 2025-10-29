# Installation Guide for PDF Generation

## Requirements

This script uses **Pandoc** with **XeLaTeX** to generate PDFs with proper LaTeX formula rendering.

## Installation

### Ubuntu/Debian

```bash
sudo apt-get update
sudo apt-get install -y pandoc texlive-xetex texlive-fonts-recommended texlive-fonts-extra
```

### Arch Linux

```bash
sudo pacman -S pandoc texlive-core texlive-fontsextra
```

### macOS

```bash
brew install pandoc
brew install --cask mactex
```

### Windows

1. Install Pandoc from: https://pandoc.org/installing.html
2. Install MiKTeX from: https://miktex.org/download

## Usage

After installation, simply run:

```bash
cd exam
python generate_pdfs.py
```

The script will create PDF files in `exam/pdfs/` directory with properly rendered LaTeX formulas.

## What Gets Installed

- **pandoc**: Universal document converter
- **XeLaTeX**: LaTeX engine with Unicode support
- **texlive-fonts**: Font packages for proper rendering of mathematical symbols

