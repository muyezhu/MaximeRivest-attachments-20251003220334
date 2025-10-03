"""
Pipeline Processor System
========================

Allows contributors to create complete file-to-LLM processors with automatic registration.
Supports both primary processors (for simple API) and named specialized processors.

Usage:
    @processor(match=lambda att: att.path.endswith('.pdf'))
    def pdf_to_llm(att):  # Primary processor - auto-registered
        return process_pdf(att)
    
    @processor(match=lambda att: att.path.endswith('.pdf'), name="academic_pdf")
    def academic_pdf_to_llm(att):  # Named processor - explicit access
        return process_academic_pdf(att)
"""

from typing import Callable, List, Optional, Dict, Any
import base64
import json
from dataclasses import dataclass
from ..core import Attachment
from ..config import verbose_log, indent, dedent

@dataclass
class ProcessorInfo:
    """Information about a registered processor."""
    match_fn: Callable[[Attachment], bool]
    process_fn: Callable[[Attachment], Attachment]
    original_fn: Callable[[Attachment], Attachment]
    name: Optional[str] = None
    is_primary: bool = False
    description: str = ""

class ProcessorRegistry:
    """Registry for pipeline processors."""
    
    def __init__(self):
        self._processors: List[ProcessorInfo] = []
        self._primary_processors: Dict[str, ProcessorInfo] = {}  # file_pattern -> processor
        self._named_processors: Dict[str, ProcessorInfo] = {}    # name -> processor
    
    def register(self, match_fn: Callable, process_fn: Callable, 
                name: Optional[str] = None, description: str = ""):
        """Register a pipeline processor."""
        
        # Determine if this is a primary processor (no name = primary)
        is_primary = name is None
        
        # Create a wrapper for logging
        def logging_wrapper(att: Attachment) -> Attachment:
            processor_name = name or process_fn.__name__
            verbose_log(f"Running {'primary' if is_primary else 'named'} processor '{processor_name}' for {att.path}")
            indent()
            try:
                result = process_fn(att)
            finally:
                dedent()
            return result
        
        proc_info = ProcessorInfo(
            match_fn=match_fn,
            process_fn=logging_wrapper,
            original_fn=process_fn,
            name=name or process_fn.__name__,
            is_primary=is_primary,
            description=description or process_fn.__doc__ or ""
        )
        
        self._processors.append(proc_info)
        
        if is_primary:
            # Store as primary processor for this file type
            # Use function name as key for now - could be smarter
            file_key = process_fn.__name__.replace('_to_llm', '')
            self._primary_processors[file_key] = proc_info
        else:
            # Store as named processor
            self._named_processors[name] = proc_info
    
    def find_primary_processor(self, att: Attachment) -> Optional[ProcessorInfo]:
        """Find the primary processor for an attachment."""
        # Try primary processors first
        for proc_info in self._primary_processors.values():
            if proc_info.match_fn(att):
                return proc_info
        return None
    
    def find_named_processor(self, name: str) -> Optional[ProcessorInfo]:
        """Find a named processor."""
        return self._named_processors.get(name)
    
    def list_processors_for_file(self, att: Attachment) -> List[ProcessorInfo]:
        """List all processors that can handle this file."""
        matching = []
        for proc_info in self._processors:
            if proc_info.match_fn(att):
                matching.append(proc_info)
        return matching
    
    def get_all_processors(self) -> Dict[str, List[ProcessorInfo]]:
        """Get all processors organized by type."""
        return {
            'primary': list(self._primary_processors.values()),
            'named': list(self._named_processors.values())
        }

# Global registry
_processor_registry = ProcessorRegistry()

def processor(match: Callable[[Attachment], bool], 
             name: Optional[str] = None,
             description: str = ""):
    """
    Decorator to register a processor function.
    
    Args:
        match: Function to test if this processor handles the attachment
        name: Optional name for specialized processors (None = primary)
        description: Description of what this processor does
        
    Usage:
        @processor(match=lambda att: att.path.endswith('.pdf'))
        def pdf_to_llm(att):  # Primary PDF processor
            return process_pdf(att)
            
        @processor(match=lambda att: att.path.endswith('.pdf'), name="academic_pdf")
        def academic_pdf_to_llm(att):  # Specialized processor
            return process_academic_pdf(att)
    """
    def decorator(func: Callable):
        _processor_registry.register(
            match_fn=match,
            process_fn=func,
            name=name,
            description=description
        )
        return func
    return decorator

def find_primary_processor(att: Attachment) -> Optional[Callable]:
    """Find the primary processor for an attachment."""
    proc_info = _processor_registry.find_primary_processor(att)
    return proc_info.process_fn if proc_info else None

def find_named_processor(name: str) -> Optional[Callable]:
    """Find a named processor by name."""
    proc_info = _processor_registry.find_named_processor(name)
    return proc_info.process_fn if proc_info else None

def list_available_processors() -> Dict[str, Any]:
    """List all available processors for introspection."""
    all_procs = _processor_registry.get_all_processors()
    
    result = {
        'primary_processors': {},
        'named_processors': {}
    }
    
    for proc in all_procs['primary']:
        result['primary_processors'][proc.name] = {
            'description': proc.description,
            'function': proc.process_fn.__name__
        }
    
    for proc in all_procs['named']:
        result['named_processors'][proc.name] = {
            'description': proc.description,
            'function': proc.process_fn.__name__
        }
    
    return result

# Create a namespace for easy access to processors
class ProcessorNamespace:
    """Namespace for accessing processors by name."""

    def __getattr__(self, name: str):
        """Get a processor by name."""
        # Try named processors first
        proc_fn = find_named_processor(name)
        if proc_fn:
            return proc_fn
        
        # Try primary processors by function name
        for proc_info in _processor_registry._primary_processors.values():
            if proc_info.original_fn.__name__ == name:
                return proc_info.process_fn
        
        raise AttributeError(f"No processor named '{name}' found")
    
    def __dir__(self):
        """List available processors for autocomplete."""
        names = []
        
        # Add named processors
        names.extend(_processor_registry._named_processors.keys())
        
        # Add primary processor function names
        for proc_info in _processor_registry._primary_processors.values():
            names.append(proc_info.original_fn.__name__)
        
        return sorted(names)

# Global processor namespace
processors = ProcessorNamespace()


def _notebook_match(att: Attachment) -> bool:
    """Match Jupyter notebook files using extension, metadata, or content."""

    path = att.path.lower()
    if path.endswith('.ipynb'):
        return True

    content_type = (
        att.metadata.get('response_content_type', '')
        or att.metadata.get('content_type', '')
    ).lower()
    if 'x-ipynb+json' in content_type or 'jupyter' in content_type:
        return True

    try:
        text_sample = att.get_text_sample(400)
    except Exception:
        text_sample = ''

    if text_sample:
        sample_lower = text_sample.lower()
        if '"nbformat"' in sample_lower and '"cells"' in sample_lower:
            return True

    return False


def _load_notebook_content(att: Attachment) -> Dict[str, Any]:
    """Load notebook JSON content from attachment."""

    # Try prepared text first (set by loader helpers)
    raw_text = getattr(att, '_prepared_text', None)
    if raw_text:
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

    # Next, try in-memory file content (from URL downloads)
    file_content = getattr(att, '_file_content', None)
    if file_content:
        try:
            file_content.seek(0)
            raw_bytes = file_content.read()
            file_content.seek(0)
            return json.loads(raw_bytes.decode('utf-8'))
        except json.JSONDecodeError:
            file_content.seek(0)
            raw_bytes = file_content.read()
            file_content.seek(0)
            return json.loads(raw_bytes.decode('latin-1'))

    # Finally, fall back to reading from disk
    if att.path:
        try:
            with open(att.path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except UnicodeDecodeError:
            with open(att.path, 'r', encoding='latin-1', errors='ignore') as f:
                return json.load(f)

    raise ValueError('Unable to load notebook content')


def _normalize_source(source) -> str:
    """Normalize a notebook cell source (list or string) to a string."""

    if isinstance(source, list):
        return ''.join(source)
    return source or ''


def _truncate(text: str, limit: Optional[int]) -> str:
    if limit is None or limit <= 0 or len(text) <= limit:
        return text
    return text[:limit].rstrip() + '… (truncated)'


@processor(
    match=_notebook_match,
    description="Primary Jupyter Notebook processor with markdown formatting and optional outputs",
)
def notebook_to_llm(att: Attachment) -> Attachment:
    """Process Jupyter notebooks (.ipynb) for LLM consumption.

    Supports DSL commands (Attachy syntax):
        [format:markdown|plain|json] - Choose text representation (default: markdown)
        [outputs:smart|all|none] - Include text outputs, rich outputs, or skip (default: smart)
        [max_output_chars:1200] - Limit text output length per cell (default: 1200)
    """

    from .. import load, modify

    # Support URLs through the morphing architecture
    att = att | load.url_to_response | modify.morph_to_detected_type

    try:
        notebook = _load_notebook_content(att)
    except Exception as exc:  # pragma: no cover - defensive fallback
        att.text += f"# Notebook: {att.path}\n\n*Error loading notebook:* {exc}\n"
        att.metadata['notebook_error'] = str(exc)
        return att

    att._obj = notebook

    cells = notebook.get('cells', [])
    metadata = notebook.get('metadata', {})
    language = (
        metadata.get('language_info', {}).get('name')
        or metadata.get('kernelspec', {}).get('language')
        or 'python'
    )

    att.metadata.update({
        'format': 'Jupyter Notebook',
        'notebook_total_cells': len(cells),
        'notebook_language': language,
        'notebook_kernelspec': metadata.get('kernelspec', {}).get('display_name')
        or metadata.get('kernelspec', {}).get('name'),
    })

    # Command handling
    format_cmd = att.commands.get('format', 'markdown').lower()
    format_aliases = {
        'md': 'markdown',
        'text': 'plain',
        'plain': 'plain',
        'json': 'json',
    }
    format_cmd = format_aliases.get(format_cmd, format_cmd)

    outputs_cmd = att.commands.get('outputs', 'smart').lower()
    outputs_aliases = {
        'true': 'all',
        'false': 'none',
        'yes': 'all',
        'no': 'none',
    }
    outputs_cmd = outputs_aliases.get(outputs_cmd, outputs_cmd)

    try:
        output_limit = att.commands.get('max_output_chars')
        output_limit = int(output_limit) if output_limit is not None else 1200
    except ValueError:
        output_limit = 1200

    include_text_outputs = outputs_cmd in {'all', 'smart'}
    include_rich_outputs = outputs_cmd == 'all'

    display_path = att.metadata.get('display_url', att.path)

    if format_cmd == 'json':
        att.text = json.dumps(notebook, indent=2, ensure_ascii=False)
        return att

    lines: List[str] = []

    heading = f"# Notebook: {display_path}" if display_path else "# Notebook"
    lines.append(heading)
    lines.append("")
    lines.append("## Notebook Overview")
    lines.append("")
    lines.append(f"- **Total Cells**: {len(cells)}")
    if language:
        lines.append(f"- **Language**: {language}")
    kernel_name = att.metadata.get('notebook_kernelspec')
    if kernel_name:
        lines.append(f"- **Kernel**: {kernel_name}")
    if metadata.get('authors'):
        lines.append(f"- **Authors**: {metadata.get('authors')}")
    if metadata.get('description'):
        lines.append(f"- **Description**: {metadata.get('description')}")
    lines.append("")

    for idx, cell in enumerate(cells, start=1):
        cell_type = cell.get('cell_type', 'unknown')
        execution_count = cell.get('execution_count')
        lines.append(f"### Cell {idx}: {cell_type.title()}")
        if execution_count is not None:
            lines.append(f"*Execution Count*: {execution_count}")

        source_text = _normalize_source(cell.get('source', ''))

        if format_cmd == 'plain':
            lines.append(source_text.rstrip())
        else:
            if cell_type == 'code':
                lines.append('```{}'.format(language.lower()))
                lines.append(source_text.rstrip())
                lines.append('```')
            elif cell_type == 'markdown':
                lines.append(source_text.rstrip())
            else:
                lines.append(source_text.rstrip())

        outputs = cell.get('outputs', []) if isinstance(cell.get('outputs'), list) else []
        if outputs and include_text_outputs:
            for out_idx, output in enumerate(outputs, start=1):
                lines.append("")
                lines.append(f"#### Output {out_idx}")

                # Text outputs
                text_chunks: List[str] = []
                if 'text' in output:
                    text_chunks.append(''.join(output.get('text', [])))
                data = output.get('data', {}) if isinstance(output.get('data'), dict) else {}
                if 'text/plain' in data:
                    text_chunks.append(''.join(data['text/plain']) if isinstance(data['text/plain'], list) else data['text/plain'])
                if 'text/markdown' in data:
                    text_chunks.append(''.join(data['text/markdown']) if isinstance(data['text/markdown'], list) else data['text/markdown'])

                combined_text = '\n'.join(chunk.strip() for chunk in text_chunks if chunk)
                if combined_text:
                    lines.append(_truncate(combined_text, output_limit))

                if include_rich_outputs:
                    # Handle image outputs (png/svg)
                    image_data = None
                    image_mime = None
                    if 'image/png' in data:
                        image_data = data['image/png']
                        image_mime = 'png'
                    elif 'image/jpeg' in data:
                        image_data = data['image/jpeg']
                        image_mime = 'jpeg'
                    elif 'image/svg+xml' in data:
                        image_data = data['image/svg+xml']
                        image_mime = 'svg+xml'

                    if image_data:
                        if isinstance(image_data, list):
                            image_data = ''.join(image_data)
                        if image_mime == 'svg+xml':
                            svg_bytes = image_data.encode('utf-8')
                            encoded_svg = base64.b64encode(svg_bytes).decode('utf-8')
                            att.images.append(f"data:image/svg+xml;base64,{encoded_svg}")
                        else:
                            att.images.append(f"data:image/{image_mime};base64,{image_data}")
                        lines.append(f"*Embedded {image_mime} output stored in attachment images.*")

                if not combined_text and not include_rich_outputs:
                    lines.append("*Output present but omitted (set [outputs:all] to include rich media).*")

        lines.append("")

    att.text = '\n'.join(lines).strip() + '\n'
    return att

# Import all processor modules to register them
from . import pdf_processor
from . import image_processor
from . import docx_processor
from . import pptx_processor
from . import excel_processor
from . import webpage_processor
from . import csv_processor
from . import vector_graphics_processor
from . import example_processors

__all__ = [
    'processor', 'processors', 'find_primary_processor', 'find_named_processor',
    'list_available_processors', 'ProcessorRegistry', 'ProcessorInfo'
] 