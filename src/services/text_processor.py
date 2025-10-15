"""
Text processing utilities for semantic document chunking.
"""

import logging
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from ..core.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class TextProcessor:
    """Handles semantic text splitting and processing."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize text processor."""
        text_config = config_manager.get('text_splitter', {})
        self.chunk_size = text_config.get('chunk_size', 1000)
        self.chunk_overlap = text_config.get('chunk_overlap', 200)
        self.separators = text_config.get('separators', ["\n\n", "\n", " ", ""])
        self.use_semantic_chunking = text_config.get('use_semantic_chunking', True)
        
        # Character splitter for non-semantic chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=self.separators
        )
        
        # Semantic section patterns for optimized matching
        self.major_patterns = [
            r'^[A-Z][A-Za-z\s&]+ - [A-Z][^:\n]*$',
            r'^Technology Infrastructure:',
            r'^Security and Compliance:',
            r'^Research and Development:',
            r'^Competitive Advantages:',
        ]
        
        self.subsection_patterns = [
            r'^Description:', r'^Key Features:', r'^Technical Specifications:',
            r'^Market Position:', r'^Customer Segments:', r'^Pricing:'
        ]
        
        logger.info(f"Text processor initialized with chunk_size={self.chunk_size}, semantic={self.use_semantic_chunking}")
    
    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks based on configuration."""
        if self.use_semantic_chunking:
            chunks = []
            for doc in documents:
                chunks.extend(self._semantic_split(doc.page_content, doc.metadata))
        else:
            chunks = self.text_splitter.split_documents(documents)
        
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
    
    def split_text(self, text: str) -> list[str]:
        """Split text into chunks based on configuration."""
        if self.use_semantic_chunking:
            chunks = self._semantic_split(text, {})
            return [chunk.page_content for chunk in chunks]
        else:
            return self.text_splitter.split_text(text)
    
    def _semantic_split(self, text: str, metadata: dict) -> list[Document]:
        """Split text based on semantic boundaries."""
        lines = text.split('\n')
        sections = []
        current_section = []
        current_header = ""
        
        for line in lines:
            line = line.strip()
            if not line:
                if current_section:
                    current_section.append('')
                continue
            
            # Check if line starts a major section using pre-compiled patterns
            is_major_header = any(re.match(pattern, line) for pattern in self.major_patterns)
            
            if is_major_header and current_section:
                section_text = '\n'.join(current_section).strip()
                if section_text:
                    sections.append((current_header, section_text))
                current_section = [line]
                current_header = line
            else:
                if not current_section and line:
                    current_header = line or "Introduction"
                current_section.append(line)
        
        # Add final section
        if current_section:
            section_text = '\n'.join(current_section).strip()
            if section_text:
                sections.append((current_header, section_text))
        
        # Convert sections to Document objects
        chunks = []
        for i, (header, content) in enumerate(sections):
            if len(content) > self.chunk_size * 2:
                subsections = self._split_subsections(content)
                for j, subsection in enumerate(subsections):
                    chunk_metadata = {**metadata, 'section_header': header, 'section_index': i, 
                                    'subsection_index': j, 'chunking_method': 'semantic_subsection'}
                    chunks.append(Document(page_content=subsection, metadata=chunk_metadata))
            else:
                chunk_metadata = {**metadata, 'section_header': header, 'section_index': i, 
                                'chunking_method': 'semantic'}
                chunks.append(Document(page_content=content, metadata=chunk_metadata))
        
        return chunks
    
    def _split_subsections(self, content: str) -> list[str]:
        """Split large sections into logical subsections."""
        lines = content.split('\n')
        subsections = []
        current_subsection = []
        
        for line in lines:
            line_stripped = line.strip()
            is_subsection_header = any(re.match(pattern, line_stripped) for pattern in self.subsection_patterns)
            
            if is_subsection_header and current_subsection:
                subsection_text = '\n'.join(current_subsection).strip()
                if subsection_text:
                    subsections.append(subsection_text)
                current_subsection = [line]
            else:
                current_subsection.append(line)
        
        # Add final subsection
        if current_subsection:
            subsection_text = '\n'.join(current_subsection).strip()
            if subsection_text:
                subsections.append(subsection_text)
        
        return subsections