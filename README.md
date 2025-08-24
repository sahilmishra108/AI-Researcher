# AI Researcher

An intelligent research assistant that can search arXiv papers, read PDFs, and generate new research papers using AI.

## Features

- **arXiv Paper Search**: Search for recent research papers on any topic
- **PDF Reading**: Extract and analyze content from PDF papers
- **Research Paper Generation**: Generate new research papers with mathematical equations
- **LaTeX PDF Rendering**: Convert generated papers to PDF format
- **Web Interface**: Streamlit-based frontend for easy interaction

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd ai-researcher
   ```

2. **Install dependencies**:
   ```bash
   pip install -e .
   ```

3. **Install Tectonic** (for LaTeX PDF rendering):
   - **Windows**: Download from [tectonic-typesetting.github.io](https://tectonic-typesetting.github.io/)
   - **macOS**: `brew install tectonic`
   - **Linux**: Follow instructions at [tectonic-typesetting.github.io](https://tectonic-typesetting.github.io/)

4. **Set up environment variables**:
   Copy `env_example.txt` to `.env` and add your Google API key:
   ```bash
   cp env_example.txt .env
   # Then edit .env and replace 'your_google_api_key_here' with your actual API key
   ```
   
   Get your Google API key from: https://makersuite.google.com/app/apikey

## Usage

### Testing the Installation
First, run the test suite to ensure everything is working:
```bash
python test_project.py
```

### Web Interface (Recommended)
```bash
streamlit run frontend.py
```

### Command Line Interface
```bash
python ai_researcher_2.py
```

### Using the Package
You can also use the package directly:
```bash
ai-researcher
```

## Project Structure

- `ai_researcher.py` - Basic agent implementation
- `ai_researcher_2.py` - Advanced agent with LangGraph workflow
- `arxiv_tool.py` - arXiv paper search functionality
- `read_pdf.py` - PDF text extraction
- `write_pdf.py` - LaTeX to PDF conversion
- `frontend.py` - Streamlit web interface

## Requirements

- Python 3.12+
- Google API Key for Gemini
- Tectonic (for LaTeX compilation)

## Troubleshooting

### Common Issues

1. **"tectonic not found"**: Install Tectonic for your platform:
   - Windows: Download from [tectonic-typesetting.github.io](https://tectonic-typesetting.github.io/)
   - macOS: `brew install tectonic`
   - Linux: Follow instructions at [tectonic-typesetting.github.io](https://tectonic-typesetting.github.io/)

2. **"No module named 'PyPDF2'"**: Install dependencies:
   ```bash
   pip install -e .
   ```

3. **"GOOGLE_API_KEY not found"**: Make sure you have a `.env` file with your API key:
   ```bash
   cp env_example.txt .env
   # Edit .env and add your actual API key
   ```

4. **PDF generation fails**: Check that your LaTeX content is valid and Tectonic is properly installed.

### Getting Help

If you encounter issues:
1. Run `python test_project.py` to check your setup
2. Check that all dependencies are installed
3. Verify your Google API key is valid
4. Ensure Tectonic is installed and accessible

## License

MIT License
