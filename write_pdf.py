# Step1: Install tectonic & Import deps
from langchain_core.tools import tool
from datetime import datetime
from pathlib import Path
import subprocess
import shutil

@tool
def render_latex_pdf(latex_content: str) -> str:
    """Render a LaTeX document to PDF.

    Args:
        latex_content: The LaTeX document content as a string

    Returns:
        Path to the generated PDF document
    """
    # Validate input
    if not latex_content or not latex_content.strip():
        raise ValueError("LaTeX content cannot be empty")
    
    # Try different LaTeX compilers
    tectonic_path = shutil.which("tectonic")
    pdflatex_path = shutil.which("pdflatex")
    xelatex_path = shutil.which("xelatex")
    
    if tectonic_path:
        compiler = "tectonic"
        compiler_path = tectonic_path
    elif pdflatex_path:
        compiler = "pdflatex"
        compiler_path = pdflatex_path
    elif xelatex_path:
        compiler = "xelatex"
        compiler_path = xelatex_path
    else:
        raise RuntimeError(
            "No LaTeX compiler found. Please install Tectonic, pdflatex, or xelatex.\n"
            "For Tectonic: https://tectonic-typesetting.github.io/\n"
            "For MiKTeX: https://miktex.org/\n"
            "For TeX Live: https://www.tug.org/texlive/"
        )

    try:
        # Step2: Create directory
        output_dir = Path("output").absolute()
        output_dir.mkdir(exist_ok=True)
        # Step3: Setup filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tex_filename = f"paper_{timestamp}.tex"
        pdf_filename = f"paper_{timestamp}.pdf"
        # Step4: Export as tex & pdf
        tex_file = output_dir / tex_filename
        tex_file.write_text(latex_content)

        if compiler == "tectonic":
            result = subprocess.run(
                [compiler_path, tex_filename, "--outdir", str(output_dir)],
                cwd=output_dir,
                capture_output=True,
                text=True,
            )
        else:
            # For pdflatex/xelatex, run multiple times for references
            for _ in range(2):
                result = subprocess.run(
                    [compiler_path, tex_filename],
                    cwd=output_dir,
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    break

        final_pdf = output_dir / pdf_filename
        if result.returncode != 0:
            print(f"Tectonic failed with code {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
            raise RuntimeError(f"Tectonic failed: {result.stderr}")
        if not final_pdf.exists():
            print(f"PDF file was not generated. Tectonic output:\n{result.stdout}\n{result.stderr}")
            raise FileNotFoundError("PDF file was not generated")

        print(f"Successfully generated PDF at {final_pdf}")
        return str(final_pdf)

    except Exception as e:
        print(f"Error rendering LaTeX: {str(e)}")
        raise