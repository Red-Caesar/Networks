import re
import os
import subprocess
import tempfile
from pathlib import Path


def parse_answers_file(filepath: str) -> list[tuple[str, str, str]]:
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    pattern = r'^## (\d+)\.\s+(.+?)$'
    matches = list(re.finditer(pattern, content, re.MULTILINE))
    
    questions = []
    for i, match in enumerate(matches):
        question_num = match.group(1)
        question_title = match.group(2)
        
        start_pos = match.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        
        question_content = content[start_pos:end_pos].strip()
        
        questions.append((question_num, question_title, question_content))
    
    return questions


def preprocess_math(text: str) -> str:
    text = re.sub(r'\\\(([^)]+?)\\\)', r'$\1$', text)
    text = re.sub(r'\\\[([^\]]+?)\\\]', r'$$\1$$', text, flags=re.DOTALL)
    
    text = re.sub(r'\\\(([^$)]+?)\$\)', r'$\1$', text)
    
    text = re.sub(r'\$\$\s*([^\$]+?)\s*\$\$', r'$$\1$$', text, flags=re.DOTALL)
    text = re.sub(r'(?<!\$)\$(?!\$)\s*([^\$]+?)\s*\$(?!\$)', r'$\1$', text)
    
    return text


def markdown_to_pdf_pandoc(markdown_text: str, output_path: str) -> None:
    markdown_text = preprocess_math(markdown_text)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False, encoding='utf-8') as tmp_md:
        tmp_md.write(markdown_text)
        tmp_md_path = tmp_md.name
    
    try:
        cmd = [
            'pandoc',
            tmp_md_path,
            '-f', 'markdown+tex_math_dollars',
            '-o', output_path,
            '--pdf-engine=xelatex',
            '-V', 'geometry:margin=2cm',
            '-V', 'mainfont=DejaVu Sans',
            '-V', 'monofont=DejaVu Sans Mono',
            '-V', 'fontsize=11pt',
            '-V', 'colorlinks=true',
            '--highlight-style=tango'
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
    finally:
        os.unlink(tmp_md_path)


def main() -> None:
    script_dir = Path(__file__).parent
    answers_file = script_dir.parent / 'info' / 'answers.md'
    output_dir = script_dir / 'pdfs'
    
    output_dir.mkdir(exist_ok=True)
    
    questions = parse_answers_file(str(answers_file))
    
    print(f"Found {len(questions)} questions")
    
    for question_num, question_title, content in questions:
        safe_title = re.sub(r'[^\w\s-]', '', question_title)
        safe_title = re.sub(r'[-\s]+', '_', safe_title)
        safe_title = safe_title[:50]
        
        output_filename = f"{question_num.zfill(2)}_{safe_title}.pdf"
        output_path = output_dir / output_filename
        
        try:
            markdown_to_pdf_pandoc(content, str(output_path))
            print(f"Created: {output_filename}")
        except subprocess.CalledProcessError as e:
            print(f"Error creating {output_filename}:")
            print(f"  Return code: {e.returncode}")
            if e.stderr:
                print(f"  Error output: {e.stderr}")
        except Exception as e:
            print(f"Error creating {output_filename}: {e}")


if __name__ == "__main__":
    main()
