"""
Ingestion Pipeline — такий самий як у hw5.
Запуск: python ingest.py
"""
import os
import pickle
from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import settings


def main():
    print("=" * 50)
    print("📚 Knowledge Base Ingestion")
    print("=" * 50)

    data_path = Path(settings.data_dir)
    if not data_path.exists():
        data_path.mkdir(parents=True)
        print(f"Created {settings.data_dir}/. Add .md, .txt or .pdf files and re-run.")
        return

    files = (list(data_path.glob("**/*.md")) +
             list(data_path.glob("**/*.txt")) +
             list(data_path.glob("**/*.pdf")))

    if not files:
        print(f"No files found in {settings.data_dir}/")
        return

    docs = []
    for f in files:
        print(f"📄 Loading: {f.name}")
        try:
            loader = PyPDFLoader(str(f)) if f.suffix == ".pdf" else TextLoader(str(f), encoding="utf-8")
            loaded = loader.load()
            for d in loaded:
                d.metadata["source_file"] = f.name
            docs.extend(loaded)
        except Exception as e:
            print(f"   ❌ {e}")

    print(f"\n✂️  Splitting {len(docs)} docs into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"   {len(chunks)} chunks created")

    print("\n🔄 Loading embeddings model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("💾 Building FAISS index...")
    os.makedirs(settings.index_dir, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(settings.index_dir)

    print(f"\n🎉 Done! Index saved to '{settings.index_dir}/'")
    print("Now run: python main.py")


if __name__ == "__main__":
    main()
