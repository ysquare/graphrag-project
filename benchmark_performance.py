#!/usr/bin/env python3
"""Benchmark GraphRAG performance - Local LLM + Local Embedding + GPU Milvus."""
import time
import requests
from pymilvus import connections, Collection
from pathlib import Path
import pandas as pd

# ==================== CONFIGURATION ====================
LMSTUDIO_URL = "http://localhost:1234/v1"
MILVUS_URL = "http://localhost:19530"
TEST_QUERIES = [
    "What are the names of the three spirits?",
    "Who is Tiny Tim and why is he important?",
    "What is the main message about redemption?",
]

# ==================== EMBEDDING BENCHMARK ====================
def benchmark_embedding_generation(num_runs=5):
    """Test embedding generation speed."""
    print("\n" + "=" * 80)
    print("EMBEDDING GENERATION BENCHMARK (bge-m3 via LMStudio)")
    print("=" * 80)

    times = []
    for i in range(num_runs):
        start = time.time()

        response = requests.post(
            f"{LMSTUDIO_URL}/embeddings",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer lm-studio"
            },
            json={
                "model": "text-embedding-bge-m3",
                "input": "This is a test sentence for benchmarking embedding generation speed."
            },
            timeout=30
        )

        elapsed = time.time() - start
        times.append(elapsed)

        embedding = response.json()["data"][0]["embedding"]
        dim = len(embedding)

        print(f"  Run {i+1}: {elapsed:.3f}s - Dimension: {dim}")

    avg_time = sum(times) / len(times)
    print(f"\n  Average: {avg_time:.3f}s per embedding")
    print(f"  Throughput: {1/avg_time:.2f} embeddings/second")

    return avg_time

# ==================== MILVUS SEARCH BENCHMARK ====================
def benchmark_milvus_search(num_runs=10):
    """Test Milvus GPU search speed."""
    print("\n" + "=" * 80)
    print("MILVUS GPU SEARCH BENCHMARK")
    print("=" * 80)

    # Connect to Milvus
    connections.connect("default", uri=MILVUS_URL)
    collection = Collection("default")
    collection.load()

    # Get collection info
    num_entities = collection.num_entities
    print(f"  Collection: {num_entities} entities")

    # Generate test embedding
    response = requests.post(
        f"{LMSTUDIO_URL}/embeddings",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer lm-studio"
        },
        json={
            "model": "text-embedding-bge-m3",
            "input": "test query"
        },
        timeout=30
    )
    test_vector = response.json()["data"][0]["embedding"]

    # Benchmark search
    times = []
    for i in range(num_runs):
        start = time.time()

        results = collection.search(
            data=[test_vector],
            anns_field="vector",
            param={"metric_type": "IP", "params": {}},
            limit=10,
            output_fields=["id"],
        )

        elapsed = time.time() - start
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.4f}s - Found {len(results[0])} results")

    avg_time = sum(times) / len(times)
    print(f"\n  Average: {avg_time:.4f}s per search")
    print(f"  Throughput: {1/avg_time:.0f} searches/second")

    return avg_time, num_entities

# ==================== END-TO-END QUERY BENCHMARK ====================
def benchmark_end_to_end():
    """Test complete query pipeline."""
    print("\n" + "=" * 80)
    print("END-TO-END QUERY BENCHMARK (Embedding + Search)")
    print("=" * 80)

    times = []
    breakdown = []

    for query in TEST_QUERIES:
        print(f"\n  Query: \"{query}\"")

        # Step 1: Embedding generation
        start_embed = time.time()
        response = requests.post(
            f"{LMSTUDIO_URL}/embeddings",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer lm-studio"
            },
            json={
                "model": "text-embedding-bge-m3",
                "input": query
            },
            timeout=30
        )
        embedding_time = time.time() - start_embed
        query_vector = response.json()["data"][0]["embedding"]

        # Step 2: Milvus search
        start_search = time.time()
        connections.connect("default", uri=MILVUS_URL)
        collection = Collection("default")
        collection.load()

        results = collection.search(
            data=[query_vector],
            anns_field="vector",
            param={"metric_type": "IP", "params": {}},
            limit=3,
            output_fields=["id"],
        )
        search_time = time.time() - start_search

        total_time = embedding_time + search_time
        times.append(total_time)
        breakdown.append({
            "query": query[:50] + "...",
            "embedding": embedding_time,
            "search": search_time,
            "total": total_time
        })

        print(f"    Embedding: {embedding_time:.3f}s")
        print(f"    Search:    {search_time:.4f}s")
        print(f"    Total:     {total_time:.3f}s")

    avg_total = sum(t["total"] for t in breakdown) / len(breakdown)
    avg_embed = sum(t["embedding"] for t in breakdown) / len(breakdown)
    avg_search = sum(t["search"] for t in breakdown) / len(breakdown)

    print(f"\n  Average Total Time: {avg_total:.3f}s")
    print(f"    - Embedding: {avg_embed:.3f}s ({avg_embed/avg_total*100:.1f}%)")
    print(f"    - Search:    {avg_search:.4f}s ({avg_search/avg_total*100:.1f}%)")

    return avg_total, avg_embed, avg_search

# ==================== INDEXING PERFORMANCE ANALYSIS ====================
def analyze_indexing_performance():
    """Analyze indexing performance from existing data."""
    print("\n" + "=" * 80)
    print("INDEXING PERFORMANCE ANALYSIS")
    print("=" * 80)

    root_dir = Path(__file__).parent
    output_dir = root_dir / "output"

    # Check what was indexed
    entities = pd.read_parquet(output_dir / "entities.parquet")
    reports = pd.read_parquet(output_dir / "community_reports.parquet")

    print(f"\n  Indexed Data:")
    print(f"    Entities:       {len(entities)}")
    print(f"    Communities:    {len(reports)}")

    # Estimate what indexing would have taken
    # Based on: LLM calls for entity extraction + community reports
    print(f"\n  Estimated Indexing Breakdown:")
    print(f"    (Note: These are estimates - actual timing requires re-running index)")

    # Rough estimates based on typical GraphRAG performance
    estimated_llm_calls = len(entities) + len(reports) * 2
    print(f"    Estimated LLM API calls: ~{estimated_llm_calls}")

    # If local LLM takes ~1-2 seconds per call vs cloud ~0.5-1s
    print(f"    Local LLM (1-2s/call): ~{estimated_llm_calls * 1.5:.0f}-{estimated_llm_calls * 2:.0f}s")
    print(f"    Cloud LLM (0.5-1s/call): ~{estimated_llm_calls * 0.5:.0f}-{estimated_llm_calls:.0f}s")

# ==================== MAIN BENCHMARK ====================
def main():
    """Run all benchmarks."""
    print("=" * 80)
    print("GraphRAG Performance Benchmark")
    print("Local LLM + Local Embedding + GPU Milvus")
    print("=" * 80)

    try:
        # 1. Embedding generation
        avg_embed_time = benchmark_embedding_generation(num_runs=5)

        # 2. Milvus search
        avg_search_time, num_entities = benchmark_milvus_search(num_runs=10)

        # 3. End-to-end query
        avg_total, avg_embed_e2e, avg_search_e2e = benchmark_end_to_end()

        # 4. Indexing analysis
        analyze_indexing_performance()

        # ==================== SUMMARY ====================
        print("\n" + "=" * 80)
        print("PERFORMANCE SUMMARY")
        print("=" * 80)

        print("\nQUERY PERFORMANCE:")
        print(f"  End-to-End Query Time: {avg_total:.3f}s")
        print(f"    - Embedding Generation: {avg_embed_e2e:.3f}s ({avg_embed_e2e/avg_total*100:.1f}%)")
        print(f"    - Milvus GPU Search:    {avg_search_e2e:.4f}s ({avg_search_e2e/avg_total*100:.1f}%)")

        print(f"\nMILVUS GPU PERFORMANCE:")
        print(f"  Search: {avg_search_time:.4f}s average")
        print(f"  Throughput: {1/avg_search_time:.0f} queries/second")
        print(f"  Collection Size: {num_entities} entities")

        print("\nBOTTLENECK ANALYSIS:")
        if avg_embed_e2e > avg_search_e2e * 10:
            print(f"  [SLOW] Embedding generation is the bottleneck ({avg_embed_e2e/avg_search_e2e:.1f}x slower than search)")
            print(f"         Consider: Batch embedding, GPU acceleration for embedding model")
        else:
            print(f"  [OK] Performance is balanced")

        print("\nCOMPARISON TO CLOUD:")
        print("  Cloud Embedding (OpenAI): ~0.1-0.3s per embedding")
        print(f"  Local Embedding (LMStudio): ~{avg_embed_e2e:.3f}s per embedding")
        print(f"  Ratio: {avg_embed_e2e / 0.2:.1f}x slower")

        print("\n  Cloud Vector Search (Pinecone): ~0.05-0.1s")
        print(f"  Local GPU Search (Milvus): ~{avg_search_e2e:.4f}s")
        print(f"  Ratio: {avg_search_e2e / 0.075:.1f}x {'faster' if avg_search_e2e < 0.075 else 'slower'}")

        print("\nCONCLUSIONS:")
        if avg_embed_e2e > 1.0:
            print("  [!] Embedding generation is SIGNIFICANTLY slower than cloud")
            print("      Recommendation: Use cloud embedding API or optimize local setup")
        else:
            print("  [OK] Local embedding performance is acceptable")

        if avg_search_e2e < 0.1:
            print("  [OK] GPU vector search is EXCELLENT - faster than most cloud services!")
        else:
            print("  [!] Vector search could be optimized")

        print("\n" + "=" * 80)

    except Exception as e:
        print(f"\n[ERROR] Benchmark failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
