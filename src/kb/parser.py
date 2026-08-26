import os
import re
from typing import List, Dict, Any, Optional
import yaml

class KBChunk:
    def __init__(
        self,
        chunk_id: str,
        filename: str,
        document_id: str,
        document_title: str,
        status: str,
        policy_authority: str,
        audience: str,
        effective_date: Optional[str],
        last_reviewed: Optional[str],
        supersedes: Optional[str],
        superseded_by: Optional[str],
        customer_answering: bool,
        heading: str,
        heading_level: int,
        content: str,
    ):
        self.chunk_id = chunk_id
        self.filename = filename
        self.document_id = document_id
        self.document_title = document_title
        self.status = status  # "active", "superseded", "draft", etc.
        self.policy_authority = policy_authority  # "official", "none", etc.
        self.audience = audience  # "customer", "internal"
        self.effective_date = effective_date
        self.last_reviewed = last_reviewed
        self.supersedes = supersedes
        self.superseded_by = superseded_by
        self.customer_answering = customer_answering
        self.heading = heading
        self.heading_level = heading_level
        self.content = content.strip()

    @property
    def full_searchable_text(self) -> str:
        parts = [
            f"Document: {self.document_title} ({self.filename})",
            f"Section: {self.heading}",
            f"{self.document_title} - {self.heading}",
            f"{self.heading}",
            self.content
        ]
        return "\n".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "status": self.status,
            "policy_authority": self.policy_authority,
            "audience": self.audience,
            "effective_date": self.effective_date,
            "last_reviewed": self.last_reviewed,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
            "customer_answering": self.customer_answering,
            "heading": self.heading,
            "heading_level": self.heading_level,
            "content": self.content,
        }


def parse_frontmatter_and_body(text: str) -> tuple[Dict[str, Any], str]:
    """Extract YAML frontmatter and body text from markdown."""
    frontmatter = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm_text = parts[1]
            body = parts[2]
            try:
                frontmatter = yaml.safe_load(fm_text) or {}
            except Exception:
                frontmatter = {}
    return frontmatter, body.strip()


def parse_markdown_file(file_path: str) -> List[KBChunk]:
    """Parse a single markdown file into section-based chunks with metadata."""
    filename = os.path.basename(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    frontmatter, body = parse_frontmatter_and_body(text)

    doc_id = str(frontmatter.get("document_id", filename))
    doc_title = str(frontmatter.get("title", filename))
    status = str(frontmatter.get("status", "active")).lower()
    policy_authority = str(frontmatter.get("policy_authority", "official")).lower()
    audience = str(frontmatter.get("audience", "customer")).lower()
    effective_date = frontmatter.get("effective_date")
    last_reviewed = frontmatter.get("last_reviewed")
    supersedes = frontmatter.get("supersedes")
    superseded_by = frontmatter.get("superseded_by")
    customer_answering = frontmatter.get("customer_answering", True)
    if isinstance(customer_answering, str):
        customer_answering = customer_answering.lower() != "false"

    # Split body by markdown headings (#, ##, ###)
    lines = body.split("\n")
    chunks: List[KBChunk] = []
    
    current_heading = doc_title
    current_level = 1
    current_lines: List[str] = []
    chunk_index = 0

    heading_regex = re.compile(r"^(#{1,6})\s+(.+)$")

    for line in lines:
        match = heading_regex.match(line.strip())
        if match:
            # If we had accumulated lines under previous heading, flush chunk
            if current_lines:
                chunk_content = "\n".join(current_lines).strip()
                if chunk_content:
                    chunks.append(
                        KBChunk(
                            chunk_id=f"{filename}#{chunk_index}",
                            filename=filename,
                            document_id=doc_id,
                            document_title=doc_title,
                            status=status,
                            policy_authority=policy_authority,
                            audience=audience,
                            effective_date=str(effective_date) if effective_date else None,
                            last_reviewed=str(last_reviewed) if last_reviewed else None,
                            supersedes=str(supersedes) if supersedes else None,
                            superseded_by=str(superseded_by) if superseded_by else None,
                            customer_answering=bool(customer_answering),
                            heading=current_heading,
                            heading_level=current_level,
                            content=chunk_content,
                        )
                    )
                    chunk_index += 1
                current_lines = []
            
            hashes = match.group(1)
            current_heading = match.group(2).strip()
            current_level = len(hashes)
        else:
            current_lines.append(line)

    # Flush final chunk
    if current_lines:
        chunk_content = "\n".join(current_lines).strip()
        if chunk_content:
            chunks.append(
                KBChunk(
                    chunk_id=f"{filename}#{chunk_index}",
                    filename=filename,
                    document_id=doc_id,
                    document_title=doc_title,
                    status=status,
                    policy_authority=policy_authority,
                    audience=audience,
                    effective_date=str(effective_date) if effective_date else None,
                    last_reviewed=str(last_reviewed) if last_reviewed else None,
                    supersedes=str(supersedes) if supersedes else None,
                    superseded_by=str(superseded_by) if superseded_by else None,
                    customer_answering=bool(customer_answering),
                    heading=current_heading,
                    heading_level=current_level,
                    content=chunk_content,
                )
            )

    return chunks


def load_knowledge_base(kb_dir: str) -> List[KBChunk]:
    """Load and chunk all markdown files from the knowledge-base directory."""
    all_chunks: List[KBChunk] = []
    if not os.path.exists(kb_dir):
        return all_chunks

    for filename in sorted(os.listdir(kb_dir)):
        if filename.endswith(".md"):
            file_path = os.path.join(kb_dir, filename)
            chunks = parse_markdown_file(file_path)
            all_chunks.extend(chunks)

    return all_chunks
