import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document

from ingestion import chunker, document_manager, pipeline


class DocumentUploadTests(unittest.TestCase):
    def create_docx(self) -> bytes:
        document = Document()
        document.add_paragraph("Subscription support policy")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Response time"
        table.cell(0, 1).text = "Within two business days"
        content = BytesIO()
        document.save(content)
        return content.getvalue()

    def test_docx_upload_is_saved_and_text_is_extracted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents_dir = root / "documents"
            registry_path = root / "upload_registry.csv"
            uploaded_file = SimpleNamespace(
                name="support-policy.DOCX",
                getvalue=self.create_docx,
            )

            with (
                patch.object(document_manager, "DOCUMENTS_DIR", documents_dir),
                patch.object(document_manager, "REGISTRY_PATH", registry_path),
                patch.object(chunker, "DOCUMENTS_DIR", documents_dir),
                patch.object(chunker, "CHUNKS_PATH", root / "chunks.csv"),
                patch.object(
                    pipeline,
                    "generate_embeddings_for_document",
                    return_value=[{"embedding": [0.1, 0.2]}],
                ) as generate_embeddings,
                patch.object(pipeline, "index_embeddings", return_value=1) as index_embeddings,
            ):
                summary = pipeline.process_uploaded_documents([uploaded_file])
                saved_chunks = chunker.get_saved_chunks("support-policy.DOCX")

            self.assertEqual(summary["documents_processed"], 1)
            self.assertEqual(summary["chunks_generated"], 1)
            self.assertEqual(summary["embeddings_generated"], 1)
            self.assertEqual(summary["indexed_records"], 1)
            self.assertEqual(summary["errors"], [])
            generate_embeddings.assert_called_once_with("support-policy.DOCX")
            index_embeddings.assert_called_once_with()
            self.assertIn(
                "Subscription support policy",
                saved_chunks.iloc[0]["chunk_text"],
            )
            self.assertIn(
                "Response time\tWithin two business days",
                saved_chunks.iloc[0]["chunk_text"],
            )


    def test_unsupported_upload_type_is_rejected(self):
        uploaded_file = SimpleNamespace(name="support-policy.rtf", getvalue=lambda: b"text")
        with self.assertRaisesRegex(ValueError, "PDF, DOCX, TXT"):
            document_manager.save_document(uploaded_file)


if __name__ == "__main__":
    unittest.main()
