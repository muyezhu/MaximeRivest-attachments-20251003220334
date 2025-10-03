"""
Jupyter Notebook to LLM Pipeline Processor
==========================================

Complete pipeline for processing Jupyter notebook (.ipynb) files optimized for LLM consumption.
Supports clean DSL commands for the Attachments() simple API.

DSL Commands:
    [outputs:true|false] - Include cell outputs (default: true)
    [images:true|false] - Include output images (default: true)
    [format:plain|markdown|code] - Text formatting (default: markdown)
    [cells:1-5,10] - Specific cells (1-indexed)
    [cell_type:code|markdown|all] - Filter by cell type (default: all)
    [metadata:true|false] - Include notebook/cell metadata (default: false)
    [execution_count:true|false] - Show execution counts (default: false)
    [max_output_lines:N] - Limit output lines per cell (default: 50)

Usage:
    # Simple API (auto-detected)
    ctx = Attachments("notebook.ipynb")
    
    # With DSL commands
    ctx = Attachments("notebook.ipynb[outputs:false]")  # Code only, no outputs
    ctx = Attachments("notebook.ipynb[cell_type:code]")  # Code cells only
    ctx = Attachments("notebook.ipynb[cells:1-10]")  # First 10 cells
    ctx = Attachments("notebook.ipynb[format:plain][outputs:false]")  # Plain text, no outputs
    
    # Explicit processor access
    result = processors.notebook_to_llm(attach("notebook.ipynb"))
    
    # Like any pipeline and attachment it's ready with adapters
    claude_message_format = result.claude()
"""

import json
import base64
from typing import Dict, Any, List, Optional, Union
from ..core import Attachment, loader, presenter
from ..matchers import Attachment as AttachmentType
from . import processor

# ============================================================================
# MATCHER
# ============================================================================

def notebook_match(att: 'AttachmentType') -> bool:
    """Check if the attachment is a Jupyter notebook file."""
    # File extension check
    if att.path.lower().endswith('.ipynb'):
        return True
    
    # Content-Type check for URL responses
    if 'notebook' in att.content_type or 'ipynb' in att.content_type:
        return True
    
    # Magic check - notebooks are JSON files with specific structure
    if att.has_content:
        text_sample = att.get_text_sample(200)
        if text_sample and ('"cells"' in text_sample or '"nbformat"' in text_sample):
            return True
    
    return False

# ============================================================================
# LOADER
# ============================================================================

@loader(match=notebook_match)
def notebook_to_dict(att: Attachment) -> Attachment:
    """Load Jupyter notebook as a structured dictionary."""
    try:
        # Use input_source for flexible loading (handles files and URLs)
        input_source = att.input_source
        
        # Load the notebook JSON
        if isinstance(input_source, str):
            # File path
            with open(input_source, 'r', encoding='utf-8') as f:
                notebook_data = json.load(f)
        else:
            # BytesIO or file-like object
            input_source.seek(0)
            content = input_source.read()
            if isinstance(content, bytes):
                content = content.decode('utf-8')
            notebook_data = json.loads(content)
        
        # Store the notebook data
        att._obj = notebook_data
        
        # Extract and store metadata
        att.metadata.update({
            'nbformat': notebook_data.get('nbformat', 0),
            'nbformat_minor': notebook_data.get('nbformat_minor', 0),
            'total_cells': len(notebook_data.get('cells', [])),
            'kernel_spec': notebook_data.get('metadata', {}).get('kernelspec', {}).get('display_name', 'Unknown'),
            'language': notebook_data.get('metadata', {}).get('language_info', {}).get('name', 'Unknown'),
        })
        
        # Count cell types
        cells = notebook_data.get('cells', [])
        code_cells = sum(1 for c in cells if c.get('cell_type') == 'code')
        markdown_cells = sum(1 for c in cells if c.get('cell_type') == 'markdown')
        raw_cells = sum(1 for c in cells if c.get('cell_type') == 'raw')
        
        att.metadata.update({
            'code_cells': code_cells,
            'markdown_cells': markdown_cells,
            'raw_cells': raw_cells,
        })
        
    except Exception as e:
        raise ValueError(f"Could not load notebook file: {e}")
    
    return att

# ============================================================================
# PRESENTERS
# ============================================================================

@presenter
def text(att: Attachment, notebook_data: dict) -> Attachment:
    """Present notebook as plain text."""
    if not isinstance(att._obj, dict) or 'cells' not in att._obj:
        return att
    
    text_parts = []
    cells = att._obj.get('cells', [])
    
    # Get DSL parameters
    include_outputs = att.commands.get('outputs', 'true').lower() == 'true'
    show_execution_count = att.commands.get('execution_count', 'false').lower() == 'true'
    max_output_lines = int(att.commands.get('max_output_lines', '50'))
    
    # Filter cells if specified
    cells = _filter_cells(cells, att.commands)
    
    for i, cell in enumerate(cells, 1):
        cell_type = cell.get('cell_type', 'unknown')
        
        # Add cell header
        text_parts.append(f"Cell {i} ({cell_type}):")
        
        if show_execution_count and cell_type == 'code':
            exec_count = cell.get('execution_count', '')
            if exec_count:
                text_parts.append(f"[{exec_count}]")
        
        # Add cell source
        source = _get_cell_source(cell)
        if source:
            text_parts.append(source)
        
        # Add outputs if requested
        if include_outputs and cell_type == 'code':
            outputs = cell.get('outputs', [])
            if outputs:
                text_parts.append("\nOutput:")
                output_text = _format_outputs_plain(outputs, max_output_lines)
                if output_text:
                    text_parts.append(output_text)
        
        text_parts.append("")  # Empty line between cells
    
    att.text = '\n'.join(text_parts)
    return att

@presenter
def markdown(att: Attachment, notebook_data: dict) -> Attachment:
    """Present notebook as markdown."""
    if not isinstance(att._obj, dict) or 'cells' not in att._obj:
        return att
    
    markdown_parts = []
    cells = att._obj.get('cells', [])
    
    # Get DSL parameters
    include_outputs = att.commands.get('outputs', 'true').lower() == 'true'
    show_execution_count = att.commands.get('execution_count', 'false').lower() == 'true'
    max_output_lines = int(att.commands.get('max_output_lines', '50'))
    include_metadata = att.commands.get('metadata', 'false').lower() == 'true'
    
    # Add notebook metadata if requested
    if include_metadata:
        markdown_parts.append("## Notebook Metadata")
        markdown_parts.append(f"- **Kernel**: {att.metadata.get('kernel_spec', 'Unknown')}")
        markdown_parts.append(f"- **Language**: {att.metadata.get('language', 'Unknown')}")
        markdown_parts.append(f"- **Total Cells**: {att.metadata.get('total_cells', 0)}")
        markdown_parts.append(f"- **Code Cells**: {att.metadata.get('code_cells', 0)}")
        markdown_parts.append(f"- **Markdown Cells**: {att.metadata.get('markdown_cells', 0)}")
        markdown_parts.append("")
    
    # Filter cells if specified
    cells = _filter_cells(cells, att.commands)
    
    markdown_parts.append("## Notebook Content")
    
    for i, cell in enumerate(cells, 1):
        cell_type = cell.get('cell_type', 'unknown')
        
        # Add cell header
        if cell_type == 'code':
            exec_str = f" [{cell.get('execution_count', '')}]" if show_execution_count and cell.get('execution_count') else ""
            markdown_parts.append(f"### Cell {i} - Code{exec_str}")
        elif cell_type == 'markdown':
            markdown_parts.append(f"### Cell {i} - Markdown")
        else:
            markdown_parts.append(f"### Cell {i} - {cell_type.title()}")
        
        # Add cell source
        source = _get_cell_source(cell)
        if source:
            if cell_type == 'code':
                # Get language from notebook metadata
                lang = att.metadata.get('language', 'python')
                markdown_parts.append(f"```{lang}")
                markdown_parts.append(source)
                markdown_parts.append("```")
            elif cell_type == 'markdown':
                # Markdown cells are already in markdown format
                markdown_parts.append(source)
            else:
                # Raw cells
                markdown_parts.append("```")
                markdown_parts.append(source)
                markdown_parts.append("```")
        
        # Add outputs if requested
        if include_outputs and cell_type == 'code':
            outputs = cell.get('outputs', [])
            if outputs:
                markdown_parts.append("\n**Output:**")
                output_text = _format_outputs_markdown(outputs, max_output_lines)
                if output_text:
                    markdown_parts.append(output_text)
        
        markdown_parts.append("")  # Empty line between cells
    
    att.text = '\n'.join(markdown_parts)
    return att

@presenter
def images(att: Attachment, notebook_data: dict) -> Attachment:
    """Extract images from notebook outputs."""
    if not isinstance(att._obj, dict) or 'cells' not in att._obj:
        return att
    
    # Only extract images if requested
    if att.commands.get('images', 'true').lower() != 'true':
        return att
    
    images_list = []
    cells = att._obj.get('cells', [])
    
    # Filter cells if specified
    cells = _filter_cells(cells, att.commands)
    
    for cell_idx, cell in enumerate(cells):
        if cell.get('cell_type') != 'code':
            continue
        
        outputs = cell.get('outputs', [])
        for output_idx, output in enumerate(outputs):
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
                    svg_data = data['image/svg+xml']
                    # SVG might be plain text, encode it
                    if not svg_data.startswith('data:'):
                        svg_b64 = base64.b64encode(svg_data.encode()).decode()
                        images_list.append(f"data:image/svg+xml;base64,{svg_b64}")
                    else:
                        images_list.append(svg_data)
    
    if images_list:
        att.images = images_list
        att.metadata['notebook_images_extracted'] = len(images_list)
    
    return att

@presenter
def code(att: Attachment, notebook_data: dict) -> Attachment:
    """Extract only code cells as a code block."""
    if not isinstance(att._obj, dict) or 'cells' not in att._obj:
        return att
    
    code_parts = []
    cells = att._obj.get('cells', [])
    
    # Filter cells if specified
    cells = _filter_cells(cells, att.commands)
    
    # Get language from notebook metadata
    lang = att.metadata.get('language', 'python')
    show_execution_count = att.commands.get('execution_count', 'false').lower() == 'true'
    
    for cell in cells:
        if cell.get('cell_type') == 'code':
            source = _get_cell_source(cell)
            if source:
                if show_execution_count and cell.get('execution_count'):
                    code_parts.append(f"# In[{cell['execution_count']}]:")
                code_parts.append(source)
                code_parts.append("")  # Empty line between cells
    
    if code_parts:
        # Format as a single code block
        att.text = f"```{lang}\n" + '\n'.join(code_parts) + "\n```"
    else:
        att.text = "# No code cells found"
    
    return att

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _get_cell_source(cell: Dict[str, Any]) -> str:
    """Extract source code from a cell."""
    source = cell.get('source', [])
    if isinstance(source, list):
        return ''.join(source)
    elif isinstance(source, str):
        return source
    return ""

def _filter_cells(cells: List[Dict], commands: Dict[str, str]) -> List[Dict]:
    """Filter cells based on DSL commands."""
    filtered = cells.copy()
    
    # Filter by cell type
    cell_type_filter = commands.get('cell_type', 'all').lower()
    if cell_type_filter != 'all':
        filtered = [c for c in filtered if c.get('cell_type') == cell_type_filter]
    
    # Filter by cell indices
    cells_spec = commands.get('cells', '')
    if cells_spec:
        indices = _parse_range_spec(cells_spec, len(cells))
        filtered = [cells[i-1] for i in indices if 0 < i <= len(cells)]
    
    return filtered

def _parse_range_spec(spec: str, total: int) -> List[int]:
    """Parse range specification like '1-5,10,15-20' into list of indices."""
    indices = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-')
            start = int(start.strip())
            end = int(end.strip())
            indices.extend(range(start, min(end + 1, total + 1)))
        else:
            idx = int(part.strip())
            if idx <= total:
                indices.append(idx)
    return sorted(set(indices))

def _format_outputs_plain(outputs: List[Dict], max_lines: int) -> str:
    """Format cell outputs as plain text."""
    output_parts = []
    
    for output in outputs:
        output_type = output.get('output_type', '')
        
        if output_type == 'stream':
            # Stream output (stdout, stderr)
            text = output.get('text', [])
            if isinstance(text, list):
                text = ''.join(text)
            lines = text.split('\n')[:max_lines]
            if len(text.split('\n')) > max_lines:
                lines.append(f"... ({len(text.split('\n')) - max_lines} more lines)")
            output_parts.append('\n'.join(lines))
        
        elif output_type == 'execute_result' or output_type == 'display_data':
            # Rich output
            data = output.get('data', {})
            
            # Prefer text/plain
            if 'text/plain' in data:
                text = data['text/plain']
                if isinstance(text, list):
                    text = ''.join(text)
                lines = text.split('\n')[:max_lines]
                if len(text.split('\n')) > max_lines:
                    lines.append(f"... ({len(text.split('\n')) - max_lines} more lines)")
                output_parts.append('\n'.join(lines))
            
            # Note if there are images
            if 'image/png' in data or 'image/jpeg' in data or 'image/svg+xml' in data:
                output_parts.append("[Image output]")
            
            # Note if there's HTML
            if 'text/html' in data:
                output_parts.append("[HTML output]")
        
        elif output_type == 'error':
            # Error output
            output_parts.append(f"Error: {output.get('ename', 'Unknown')}")
            output_parts.append(output.get('evalue', ''))
            traceback = output.get('traceback', [])
            if traceback:
                # Show limited traceback
                tb_lines = []
                for line in traceback[:5]:
                    # Remove ANSI color codes
                    clean_line = _remove_ansi_codes(line)
                    tb_lines.append(clean_line)
                if len(traceback) > 5:
                    tb_lines.append(f"... ({len(traceback) - 5} more traceback lines)")
                output_parts.append('\n'.join(tb_lines))
    
    return '\n'.join(output_parts)

def _format_outputs_markdown(outputs: List[Dict], max_lines: int) -> str:
    """Format cell outputs as markdown."""
    output_parts = []
    
    for output in outputs:
        output_type = output.get('output_type', '')
        
        if output_type == 'stream':
            # Stream output (stdout, stderr)
            text = output.get('text', [])
            if isinstance(text, list):
                text = ''.join(text)
            lines = text.split('\n')[:max_lines]
            if len(text.split('\n')) > max_lines:
                lines.append(f"... ({len(text.split('\n')) - max_lines} more lines)")
            output_parts.append("```")
            output_parts.append('\n'.join(lines))
            output_parts.append("```")
        
        elif output_type == 'execute_result' or output_type == 'display_data':
            # Rich output
            data = output.get('data', {})
            
            # Prefer text/plain
            if 'text/plain' in data:
                text = data['text/plain']
                if isinstance(text, list):
                    text = ''.join(text)
                lines = text.split('\n')[:max_lines]
                if len(text.split('\n')) > max_lines:
                    lines.append(f"... ({len(text.split('\n')) - max_lines} more lines)")
                output_parts.append("```")
                output_parts.append('\n'.join(lines))
                output_parts.append("```")
            
            # Note if there are images
            if 'image/png' in data or 'image/jpeg' in data or 'image/svg+xml' in data:
                output_parts.append("*[Image output available - use `images` presenter to extract]*")
            
            # Note if there's HTML
            if 'text/html' in data:
                output_parts.append("*[HTML output (e.g., DataFrame display)]*")
        
        elif output_type == 'error':
            # Error output
            output_parts.append("**Error:**")
            output_parts.append(f"- Type: `{output.get('ename', 'Unknown')}`")
            output_parts.append(f"- Message: {output.get('evalue', '')}")
            traceback = output.get('traceback', [])
            if traceback:
                output_parts.append("\n**Traceback:**")
                output_parts.append("```")
                # Show limited traceback
                for line in traceback[:5]:
                    # Remove ANSI color codes
                    clean_line = _remove_ansi_codes(line)
                    output_parts.append(clean_line)
                if len(traceback) > 5:
                    output_parts.append(f"... ({len(traceback) - 5} more traceback lines)")
                output_parts.append("```")
    
    return '\n'.join(output_parts)

def _remove_ansi_codes(text: str) -> str:
    """Remove ANSI color codes from text."""
    import re
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)

# ============================================================================
# MAIN PROCESSOR
# ============================================================================

@processor(
    match=notebook_match,
    description="Primary Jupyter notebook processor with comprehensive DSL support"
)
def notebook_to_llm(att: Attachment) -> Attachment:
    """
    Process Jupyter notebook files for LLM consumption.
    
    Supports DSL commands:
    - outputs: true, false (default: true) - Include cell outputs
    - images: true, false (default: true) - Include output images
    - format: plain, markdown, code (default: markdown)
    - cells: 1-5,10 - Specific cells to include
    - cell_type: code, markdown, all (default: all)
    - metadata: true, false (default: false) - Include notebook metadata
    - execution_count: true, false (default: false) - Show execution counts
    - max_output_lines: N (default: 50) - Limit output lines per cell
    
    Examples:
        # Code only, no outputs
        Attachments("notebook.ipynb[outputs:false]")
        
        # Extract only code cells as plain text
        Attachments("notebook.ipynb[cell_type:code][format:plain]")
        
        # First 10 cells with metadata
        Attachments("notebook.ipynb[cells:1-10][metadata:true]")
    """
    
    # Import namespaces properly to get VerbFunction wrappers
    from .. import load, modify, present, refine
    
    # Determine text format from DSL commands
    format_cmd = att.commands.get('format', 'markdown')
    
    # Handle format aliases
    format_aliases = {
        'text': 'plain',
        'txt': 'plain', 
        'md': 'markdown'
    }
    format_cmd = format_aliases.get(format_cmd, format_cmd)
    
    # Build the pipeline based on format
    if format_cmd == 'plain':
        text_presenter = present.text
    elif format_cmd == 'code':
        text_presenter = present.code
    else:
        # Default to markdown
        text_presenter = present.markdown
    
    # Determine if images should be extracted
    include_images = att.commands.get('images', 'true').lower() == 'true'
    
    # Build image pipeline if requested
    if include_images:
        image_pipeline = present.images
    else:
        # Empty pipeline that does nothing
        image_pipeline = lambda att: att
    
    # Build the complete pipeline
    return (att 
           | load.url_to_response      # Handle URLs if needed
           | modify.morph_to_detected_type  # Smart detection
           | load.notebook_to_dict     # Load as notebook dictionary
           | text_presenter + image_pipeline + present.metadata)  # Apply presenters

# ============================================================================
# SPECIALIZED PROCESSORS (Optional, for advanced use cases)
# ============================================================================

@processor(
    match=notebook_match,
    name="notebook_to_script",
    description="Convert notebook to executable script (code cells only)"
)
def notebook_to_script(att: Attachment) -> Attachment:
    """
    Convert notebook to an executable Python script.
    Extracts only code cells in order, removing all outputs and markdown.
    """
    
    from .. import load, modify, present
    
    # Force code-only extraction
    att.commands['cell_type'] = 'code'
    att.commands['outputs'] = 'false'
    att.commands['format'] = 'plain'
    
    return (att 
           | load.notebook_to_dict
           | present.code)

@processor(
    match=notebook_match,
    name="notebook_analysis",
    description="Analyze notebook structure and complexity"
)
def notebook_analysis(att: Attachment) -> Attachment:
    """
    Analyze notebook structure, providing statistics and complexity metrics.
    Useful for understanding notebook organization before processing.
    """
    
    from .. import load, present
    
    # Custom analysis presenter
    @presenter
    def notebook_stats(att: Attachment) -> Attachment:
        """Provide detailed notebook statistics."""
        if not isinstance(att._obj, dict) or 'cells' not in att._obj:
            return att
        
        cells = att._obj.get('cells', [])
        
        # Calculate statistics
        total_lines = 0
        total_code_lines = 0
        total_markdown_lines = 0
        cells_with_output = 0
        cells_with_errors = 0
        
        for cell in cells:
            source = _get_cell_source(cell)
            lines = source.count('\n') + 1 if source else 0
            total_lines += lines
            
            if cell.get('cell_type') == 'code':
                total_code_lines += lines
                if cell.get('outputs'):
                    cells_with_output += 1
                    # Check for errors
                    for output in cell.get('outputs', []):
                        if output.get('output_type') == 'error':
                            cells_with_errors += 1
                            break
            elif cell.get('cell_type') == 'markdown':
                total_markdown_lines += lines
        
        # Build analysis text
        analysis = [
            "# Notebook Analysis",
            "",
            "## Structure",
            f"- **Total Cells**: {len(cells)}",
            f"- **Code Cells**: {att.metadata.get('code_cells', 0)}",
            f"- **Markdown Cells**: {att.metadata.get('markdown_cells', 0)}",
            f"- **Raw Cells**: {att.metadata.get('raw_cells', 0)}",
            "",
            "## Metrics",
            f"- **Total Lines**: {total_lines}",
            f"- **Code Lines**: {total_code_lines}",
            f"- **Documentation Lines**: {total_markdown_lines}",
            f"- **Cells with Output**: {cells_with_output}",
            f"- **Cells with Errors**: {cells_with_errors}",
            "",
            "## Environment",
            f"- **Kernel**: {att.metadata.get('kernel_spec', 'Unknown')}",
            f"- **Language**: {att.metadata.get('language', 'Unknown')}",
            f"- **Format Version**: {att.metadata.get('nbformat', 0)}.{att.metadata.get('nbformat_minor', 0)}",
        ]
        
        att.text = '\n'.join(analysis)
        return att
    
    return (att 
           | load.notebook_to_dict
           | notebook_stats)