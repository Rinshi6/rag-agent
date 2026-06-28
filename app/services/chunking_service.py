from typing import List

class ChunkingService:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        """
        Production chunker based on character count and natural boundaries.
        Default sizes match standard embedding token alignments (~250-500 tokens).
        """
        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")
            
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        # Step 1: Split into natural paragraphs to preserve contextual units
        paragraphs = text.split("\n\n")
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_length = 0

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # If a single paragraph is too large, split it by sentences
            if len(paragraph) > self.chunk_size:
                sentences = paragraph.replace(". ", ".\n").split("\n")
                segments = [s.strip() for s in sentences if s.strip()]
            else:
                segments = [paragraph]

            for segment in segments:
                segment_len = len(segment)
                
                # If a single sentence is bigger than chunk_size, hard split it
                if segment_len > self.chunk_size:
                    chunks.extend(self._hard_split_text(segment))
                    continue

                # Check if adding this segment exceeds our target chunk size
                if current_length + segment_len + (1 if current_chunk else 0) > self.chunk_size:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                    
                    # Create overlap: retain last few segments that fit within overlap budget
                    current_chunk = self._build_overlap(current_chunk)
                    current_length = sum(len(s) for s in current_chunk) + len(current_chunk) - 1
                    if current_length < 0: 
                        current_length = 0

                current_chunk.append(segment)
                current_length += segment_len + (1 if len(current_chunk) > 1 else 0)

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _build_overlap(self, current_chunk: List[str]) -> List[str]:
        """Selects trailing segments from the previous chunk to form the overlap."""
        overlap_chunk: List[str] = []
        overlap_len = 0
        
        for segment in reversed(current_chunk):
            if overlap_len + len(segment) + (1 if overlap_chunk else 0) <= self.overlap:
                overlap_chunk.insert(0, segment)
                overlap_len += len(segment) + (1 if len(overlap_chunk) > 1 else 0)
            else:
                break
        return overlap_chunk

    def _hard_split_text(self, text: str) -> List[str]:
        """Fallback method to chop extremely long strings by character limit."""
        results = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            results.append(text[start:end])
            start += self.chunk_size - self.overlap
        return results
