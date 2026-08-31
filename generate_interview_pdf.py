import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Adds page numbers and header/footer to all pages."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "RAG-Based Python Video Recommendation System — Technical Interview Guide")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Footer
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_text)
        self.drawString(54, 36, "Confidential • AI / ML Engineering Interview Prep")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()

def create_interview_guide_pdf(output_pdf_path: str = "RAG_Video_Recommender_Interview_Guide.pdf"):
    pdf_path = Path(output_pdf_path).resolve()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom Palette
    primary_color = colors.HexColor("#1E3A8A")     # Deep Blue
    secondary_color = colors.HexColor("#2563EB")   # Bright Blue
    accent_color = colors.HexColor("#0D9488")      # Teal
    dark_text = colors.HexColor("#0F172A")         # Dark Slate
    body_text = colors.HexColor("#334155")         # Slate Body
    box_bg = colors.HexColor("#F8FAFC")            # Off-white bg
    border_color = colors.HexColor("#E2E8F0")

    # Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=primary_color,
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=14
    )
    h1_style = ParagraphStyle(
        'Header1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=primary_color,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )
    h2_style = ParagraphStyle(
        'Header2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=secondary_color,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=body_text,
        spaceAfter=6
    )
    bullet_style = ParagraphStyle(
        'BulletText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=body_text,
        leftIndent=12,
        spaceAfter=4
    )
    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B")
    )
    code_style = ParagraphStyle(
        'CodeSnippet',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#0F766E")
    )
    qa_q_style = ParagraphStyle(
        'QA_Question',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=primary_color,
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )
    qa_a_style = ParagraphStyle(
        'QA_Answer',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=body_text,
        spaceAfter=8
    )

    story = []

    def make_callout(text, bg_color=box_bg, border=secondary_color):
        p = Paragraph(text, callout_style)
        t = Table([[p]], colWidths=[504])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), bg_color),
            ('BOX', (0, 0), (-1, -1), 1, border_color),
            ('LINELEFT', (0, 0), (0, -1), 3.5, border),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 12),
            ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ]))
        return t

    # 1. Header Section
    story.append(Paragraph("RAG-Based Video Recommendation System", title_style))
    story.append(Paragraph("<b>End-to-End Automated Pipeline & Technical Interview Preparation Guide</b>", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceBefore=0, spaceAfter=10))

    # 2. Elevator Pitch
    story.append(Paragraph("1. The 30-Second Elevator Pitch (For Interviewers)", h1_style))
    elevator_pitch = (
        "<b>\"I engineered an end-to-end automated RAG-based video recommendation and timestamp-pinpointing system. "
        "Given any conceptual topic query (e.g. 'how to slice strings' or 'python list methods'), the system performs "
        "dense semantic vector retrieval over speech transcripts to identify the single best lecture video and cues the video player "
        "directly to the exact second where that concept is explained. The entire pipeline—from raw video ingestion, 16kHz audio extraction, "
        "timestamped Whisper transcription, sliding-window chunking, ChromaDB vector indexing, to composite relevance ranking—is "
        "100% automated with zero manual annotation.\"</b>"
    )
    story.append(make_callout(elevator_pitch, bg_color=colors.HexColor("#EFF6FF"), border=secondary_color))
    story.append(Spacer(1, 10))

    # 3. System Architecture
    story.append(Paragraph("2. End-to-End Pipeline Architecture", h1_style))
    story.append(Paragraph("The system decomposes video data into searchable semantic units through 6 automated stages:", body_style))

    arch_data = [
        [Paragraph("<b>Stage</b>", body_style), Paragraph("<b>Technology</b>", body_style), Paragraph("<b>Core Mechanism & Rationale</b>", body_style)],
        [
            Paragraph("<b>1. Audio Preprocessing</b>", body_style),
            Paragraph("FFmpeg", code_style),
            Paragraph("Extracts audio and converts to 16kHz mono MP3. Matches Whisper's native acoustic feature extractor (Mel-Spectrogram converter).", body_style)
        ],
        [
            Paragraph("<b>2. Speech Recognition</b>", body_style),
            Paragraph("OpenAI Whisper / Groq Whisper API", code_style),
            Paragraph("Transcribes speech into timestamped segments (<code>{start, end, text}</code>). Supports multilingual & code-switched Hinglish/English.", body_style)
        ],
        [
            Paragraph("<b>3. Semantic Chunking</b>", body_style),
            Paragraph("Sliding Window (35s / 10s stride)", code_style),
            Paragraph("Groups contiguous segments into 35-second semantic chunks with 10s overlap while strictly preserving start/end millisecond cues.", body_style)
        ],
        [
            Paragraph("<b>4. Contextual Embeddings</b>", body_style),
            Paragraph("sentence-transformers (all-MiniLM-L6-v2)", code_style),
            Paragraph("Prepends cleaned lecture titles to chunk content. Encodes text into 384-dimensional dense vectors for semantic search.", body_style)
        ],
        [
            Paragraph("<b>5. Vector Database</b>", body_style),
            Paragraph("ChromaDB (Local)", code_style),
            Paragraph("On-disk persistent vector store utilizing HNSW graph indexing for sub-millisecond approximate nearest neighbor (ANN) retrieval.", body_style)
        ],
        [
            Paragraph("<b>6. Multi-Chunk Re-Ranking</b>", body_style),
            Paragraph("Composite Scoring Engine", code_style),
            Paragraph("Aggregates top-chunk similarity with topical density to rank lectures and pinpoint the exact peak timestamp.", body_style)
        ]
    ]

    arch_table = Table(arch_data, colWidths=[120, 110, 274])
    arch_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ('BOX', (0, 0), (-1, -1), 0.5, border_color),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, border_color),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 12))

    # 4. Deep Dive & Mathematical Formulations
    story.append(Paragraph("3. Core Mathematical & ML Formulations", h1_style))
    
    story.append(Paragraph("<b>A. Cosine Similarity in Vector Space</b>", h2_style))
    story.append(Paragraph(
        "ChromaDB computes the Cosine Distance <i>d</i> between the normalized query vector <b>u</b> and document vector <b>v</b>. "
        "We convert this into an intuitive similarity score <i>S</i> (0.0 to 1.0):",
        body_style
    ))
    story.append(make_callout("<b>Cosine Similarity:</b>   S(u, v) = 1 - d = (u · v) / (||u||₂ × ||v||₂)", bg_color=box_bg, border=accent_color))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>B. Hierarchical Composite Video Scoring Formula</b>", h2_style))
    story.append(Paragraph(
        "A single chunk might mention a keyword in passing. To avoid false positives and reward comprehensive lectures, "
        "we combine the peak chunk similarity (70% weight) with the average of the top-3 matching chunks in that lecture (30% weight):",
        body_style
    ))
    story.append(make_callout("<b>Composite Score:</b>   Score_video = 0.70 × Sim_peak + 0.30 × Avg(Sim_top3_chunks)", bg_color=box_bg, border=primary_color))
    story.append(Spacer(1, 10))

    # Page Break for Clean Interview Q&A Section
    story.append(PageBreak())

    # 5. Interview Questions & Answers
    story.append(Paragraph("4. Technical Interview Q&A Cheatsheet", h1_style))
    story.append(Paragraph("Be prepared to answer these exact technical questions during an interview:", subtitle_style))

    qas = [
        (
            "Q1: Why use a RAG pipeline for video recommendation instead of passing transcripts directly to an LLM like GPT-4?",
            "<b>Answer:</b> LLMs have fixed context window limitations and cost significantly more per token. Sending hundreds of hours of raw lecture transcripts to an LLM prompt for every query is slow, expensive, and non-scalable. Our RAG system decouples retrieval from generation: we vectorize speech transcripts once into ChromaDB using lightweight embeddings (all-MiniLM-L6-v2), allowing sub-millisecond semantic search for $0 per query with instantaneous timestamp cueing."
        ),
        (
            "Q2: How did you solve the problem of timestamp alignment during transcript chunking?",
            "<b>Answer:</b> Standard character or token splitters slice sentences arbitrarily and lose video time synchronization. We built a custom <b>Timestamp-Preserving Sliding Window Chunker</b>. It merges contiguous Whisper speech segments until the cumulative time reaches 35 seconds, preserves the exact start and end timestamps, and strides forward by 25 seconds (10s overlap). Every vector in ChromaDB carries metadata for exact start/end seconds and formatted strings (MM:SS)."
        ),
        (
            "Q3: How does your system handle code-switched or accented speech (e.g. Hindi/English Hinglish)?",
            "<b>Answer:</b> Whisper is pre-trained on 680,000+ hours of multilingual audio and handles Hindi/English code-switching natively. In technical tutorials, technical keywords ('list', 'slicing', 'append', 'dictionary') are recognized accurately. Additionally, we use <b>Contextual Retrieval</b>: prepending cleaned English lecture titles (e.g. 'Lecture: List Methods in Python') to every chunk before embedding ensures high semantic vector similarity even when spoken sentences are code-switched."
        ),
        (
            "Q4: Why did you choose ChromaDB and all-MiniLM-L6-v2 instead of alternatives?",
            "<b>Answer:</b> <code>all-MiniLM-L6-v2</code> offers an optimal balance: it produces 384-dimensional dense vectors with a tiny 80MB memory footprint and fast CPU inference. ChromaDB provides local, serverless on-disk persistence with HNSW graph indexing, eliminating cloud database costs while achieving sub-5ms retrieval times."
        ),
        (
            "Q5: How would you scale this system to 100,000+ hours of video across an entire university or enterprise?",
            "<b>Answer:</b> 1) <b>Distributed Ingestion:</b> Distribute video audio extraction & Whisper transcription across worker queues (Celery/RabbitMQ) with GPU acceleration. 2) <b>Vector Scaling:</b> Transition ChromaDB to a distributed vector cluster (such as Milvus, Qdrant, or Pinecone) with partitioned collections. 3) <b>Hybrid Search:</b> Combine dense vector search with sparse BM25 (using Reciprocal Rank Fusion) for exact keyword precision."
        )
    ]

    for q, a in qas:
        story.append(Paragraph(q, qa_q_style))
        story.append(Paragraph(a, qa_a_style))
        story.append(Spacer(1, 4))

    story.append(Spacer(1, 8))
    story.append(Paragraph("5. Tech Stack & Resume Highlights", h1_style))
    
    resume_points = [
        "<b>Architected End-to-End Multimodal RAG Pipeline:</b> Automated ingestion of raw lecture videos, 16kHz audio extraction via FFmpeg, and timestamped transcription via Whisper.",
        "<b>Dense Semantic Retrieval & Pinpointing:</b> Indexed speech chunks with <code>sentence-transformers</code> (all-MiniLM-L6-v2) in ChromaDB, enabling instantaneous topic search and exact timestamp jumping.",
        "<b>Custom Sliding Window & Re-Ranking:</b> Designed timestamp-preserving 35s sliding window chunker and multi-chunk composite scoring algorithm (0.70 Peak + 0.30 Topical Density).",
        "<b>Production Web Application:</b> Developed interactive Streamlit dashboard with embedded HTML5 video player, dynamic timestamp cueing (<code>#t=seconds</code>), and confidence metrics."
    ]

    for pt in resume_points:
        story.append(Paragraph(f"• {pt}", bullet_style))

    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] Interview Guide PDF successfully created at: {pdf_path}")
    return str(pdf_path)

if __name__ == "__main__":
    create_interview_guide_pdf()
