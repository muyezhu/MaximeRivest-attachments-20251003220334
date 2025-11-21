from ..core import Attachment, loader, presenter
from . import processor
import base64
import json

def ipynb_match(att: Attachment):
    return att.path.lower().endswith(".ipynb")

@loader(match=ipynb_match)
def ipynb_loader(att: Attachment):
    with open(att.input_source, 'r', encoding='utf-8') as f:
        att._obj = json.load(f)
    return att

@presenter
def text(att: Attachment, notebook_data: dict) -> Attachment:
    """Presenter for Jupyter notebooks."""
    content = []
    for cell in notebook_data.get('cells', []):
        cell_type = cell.get('cell_type')
        source = "".join(cell.get('source', []))

        if cell_type == 'code':
            content.append(f"```python\n{source}\n```")
        elif cell_type == 'markdown':
            content.append(source)

    att.text = "\n\n".join(content)
    return att

@presenter
def images(att: Attachment, notebook_data: dict) -> Attachment:
    """Extract images from notebook outputs."""
    if not isinstance(att._obj, dict) or 'cells' not in att._obj:
        return att

    images_list = []
    for cell in notebook_data.get('cells', []):
        if cell.get('cell_type') != "code":
            continue

        for output in cell.get('outputs', []):
            # Check for display_data or execute_result with image data
            if output.get('output_type') in ['display_data', 'execute_result']:
                data = output.get('data', {})

                # Extract PNG images (most common in notebooks)
                if 'image/png' in data:
                    img_data = data['image/png']
                    # Notebook images are already base64 encoded
                    images_list.append(f"data:image/png;base64,{img_data}")

                # Extract JPEG images
                elif 'image/jpeg' in data:
                    img_data = data['image/jpeg']
                    images_list.append(f"data:image/jpeg;base64,{img_data}")

                # Extract SVG images
                elif 'image/svg+xml' in data:
                    for svg_data in data['image/svg+xml']:
                        # SVG might be plain text, encode it
                        if not svg_data.startswith('data:'):
                            svg_b64 = base64.b64encode(svg_data.encode()).decode()
                            images_list.append(f"data:image/svg+xml;base64,{svg_b64}")
                        else:
                            images_list.append(svg_data)

    if images_list:
        att.images = images_list

    return att

@processor(
    match=ipynb_match,
    description="Primary Jupyter Notebook (.ipynb) processor"
)
def ipynb_to_llm(att: Attachment) -> Attachment:
    """
    Process Jupyter Notebook files for LLM consumption.
    """
    return att | ipynb_loader | text | images
