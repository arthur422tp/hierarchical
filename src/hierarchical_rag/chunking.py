"""Package-facing chunking implementation."""

from langchain.text_splitter import RecursiveCharacterTextSplitter


class RagChunking:
    def __init__(self, text):
        self.text = text

    def text_chunking(self, chunk_size: int, chunk_overlap: int):
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return splitter.split_text(self.text)
