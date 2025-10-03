from ..core import Attachment, loader, presenter
from . import processor
import json

def ipynb_match(att: Attachment):
    return att.path.lower().endswith(".ipynb")

@loader(match=ipynb_match)
def ipynb_loader(att: Attachment):
    with open(att.input_source, 'r', encoding='utf-8') as f:
        att._obj = json.load(f)
    return att

@presenter
def text(att: Attachment, notebook: dict) -> Attachment:
    """Presenter for Jupyter notebooks."""
    content = []
    for cell in notebook.get('cells', []):
        cell_type = cell.get('cell_type')
        source = "".join(cell.get('source', []))

        if cell_type == 'code':
            content.append(f"```python\n{source}\n```")
        elif cell_type == 'markdown':
            content.append(source)

    att.text = "\n\n".join(content)
    return att

@processor(
    match=ipynb_match,
    description="Primary Jupyter Notebook (.ipynb) processor"
)
def ipynb_to_llm(att: Attachment) -> Attachment:
    """
    Process Jupyter Notebook files for LLM consumption.
    """
    return att | ipynb_loader | text