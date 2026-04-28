"""
index_repo.py — One-time script to index a GitHub repository into ChromaDB.

This gives the agent "memory" of your codebase conventions.

Usage:
  python scripts/index_repo.py --owner your-org --repo your-repo --ref main
  python scripts/index_repo.py --owner your-org --repo your-repo --ref main --reset
"""

import argparse
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level="INFO",
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def index_repository(owner: str, repo: str, ref: str = "main", reset: bool = False):
    """
    Crawl a GitHub repo and index all code files into ChromaDB.

    Steps:
      1. List all files using Git Trees API (one request, full tree)
      2. For each code file: fetch content + chunk + store embeddings
    """
    from app.db.chroma import reset_codebase_collection, get_codebase_collection
    from app.services.embeddings import index_file, should_index_file
    from app.services.github import list_repo_files, get_file_content

    if reset:
        logger.info("Resetting codebase collection...")
        reset_codebase_collection()

    logger.info(f"Listing files in {owner}/{repo}@{ref}...")
    all_files = await list_repo_files(owner, repo, ref=ref)

    # Filter to indexable files
    code_files = [f for f in all_files if should_index_file(f["path"])]
    logger.info(f"Found {len(all_files)} total files, {len(code_files)} code files to index")

    total_chunks = 0
    failed = 0
    batch_size = 10  # Fetch files in batches to avoid rate limits

    for i in range(0, len(code_files), batch_size):
        batch = code_files[i : i + batch_size]
        logger.info(f"Processing batch {i//batch_size + 1}/{(len(code_files)-1)//batch_size + 1} ({len(batch)} files)")

        tasks = [
            get_file_content(owner, repo, f["path"], ref)
            for f in batch
        ]
        contents = await asyncio.gather(*tasks, return_exceptions=True)

        for file_info, content in zip(batch, contents):
            if isinstance(content, Exception):
                logger.warning(f"Failed to fetch {file_info['path']}: {content}")
                failed += 1
                continue

            chunks = index_file(file_info["path"], content)
            total_chunks += chunks
            if chunks:
                logger.debug(f"  {file_info['path']} → {chunks} chunks")

        # Brief pause to be polite to GitHub API
        await asyncio.sleep(0.5)

    collection = get_codebase_collection()
    final_count = collection.count()
    logger.info(f"✅ Indexing complete!")
    logger.info(f"   Files processed: {len(code_files) - failed}/{len(code_files)}")
    logger.info(f"   Total chunks stored: {total_chunks}")
    logger.info(f"   Total in ChromaDB: {final_count}")
    logger.info(f"   Failed: {failed}")


def main():
    parser = argparse.ArgumentParser(description="Index a GitHub repo into ChromaDB")
    parser.add_argument("--owner", required=True, help="GitHub org or username")
    parser.add_argument("--repo", required=True, help="Repository name")
    parser.add_argument("--ref", default="main", help="Branch or commit SHA (default: main)")
    parser.add_argument("--reset", action="store_true", help="Reset index before indexing")
    args = parser.parse_args()

    asyncio.run(index_repository(args.owner, args.repo, args.ref, args.reset))


if __name__ == "__main__":
    main()