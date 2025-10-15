"""
Document loader for handling various file formats.
"""

import logging
from pathlib import Path

from langchain.schema import Document
from ..core.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading documents from various sources."""
    
    def __init__(self, config_manager: ConfigManager) -> None:
        """Initialize document loader."""
        data_config = config_manager.get('data', {})
        self.supported_extensions = data_config.get('supported_extensions', ['.txt', '.md'])
    
    def load_from_file(self, file_path: Path) -> Document | None:
        """Load a single document from file."""
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_path.suffix not in self.supported_extensions:
            logger.warning(f"Unsupported file type: {file_path.suffix}")
            return None
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            metadata = {
                'source': str(file_path),
                'filename': file_path.name,
                'extension': file_path.suffix
            }
            
            logger.info(f"Loaded document: {file_path.name}")
            return Document(page_content=content, metadata=metadata)
            
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            raise
    
    def load_from_directory(self, directory: Path) -> list[Document]:
        """Load all supported documents from a directory."""
        if not directory.exists() or not directory.is_dir():
            logger.error(f"Directory not found: {directory}")
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        documents = []
        
        for file_path in directory.iterdir():
            if file_path.is_file():
                doc = self.load_from_file(file_path)
                if doc:
                    documents.append(doc)
        
        logger.info(f"Loaded {len(documents)} documents from {directory}")
        return documents
    
    def load_documents(self, paths: list[Path]) -> list[Document]:
        """Load documents from a list of file paths."""
        documents = []
        
        for path in paths:
            doc = self.load_from_file(path)
            if doc:
                documents.append(doc)
        
        return documents