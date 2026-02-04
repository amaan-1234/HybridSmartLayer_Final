"""
Training Data Augmentation.

Augments the training dataset by:
1. Paraphrasing existing examples
2. Combining simple queries into complex ones
3. Adding variations with different phrasings
"""

import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings


# Paraphrase templates for simple queries
SIMPLE_PREFIXES = [
    "What is ",
    "Tell me ",
    "Can you tell me ",
    "I want to know ",
    "Do you know ",
    "Please tell me ",
    "Quick question: ",
]

SIMPLE_SUFFIXES = [
    "",
    "?",
    " please?",
    " thanks",
]

# Templates to make queries complex
COMPLEX_TEMPLATES = [
    "Explain in detail {topic} and provide examples",
    "Compare and contrast {topic} with {topic2}",
    "Analyze the implications of {topic}",
    "What are the pros and cons of {topic}",
    "Discuss the history and evolution of {topic}",
    "How does {topic} work at a technical level",
]


def augment_simple(query: str) -> list[str]:
    """Generate variations of a simple query."""
    variations = []
    
    # Strip common prefixes to get core question
    core = query.lower()
    for prefix in ["what is ", "who is ", "where is ", "when was ", "how many "]:
        if core.startswith(prefix):
            core = core[len(prefix):]
            break
    core = core.rstrip("?")
    
    # Generate variations
    for prefix in random.sample(SIMPLE_PREFIXES, min(3, len(SIMPLE_PREFIXES))):
        for suffix in random.sample(SIMPLE_SUFFIXES, min(2, len(SIMPLE_SUFFIXES))):
            variation = prefix + core + suffix
            if variation.lower() != query.lower():
                variations.append(variation)
    
    return variations[:3]  # Return up to 3 variations


def make_complex(simple_queries: list[str]) -> list[tuple[str, int]]:
    """Combine simple queries into complex ones."""
    complex_queries = []
    
    # Extract topics from simple queries
    topics = []
    for q in simple_queries:
        q_lower = q.lower()
        for prefix in ["what is ", "who is ", "define ", "what are "]:
            if q_lower.startswith(prefix):
                topic = q[len(prefix):].rstrip("?").strip()
                topics.append(topic)
                break
    
    # Generate complex queries
    for template in COMPLEX_TEMPLATES:
        if "{topic2}" in template:
            if len(topics) >= 2:
                t1, t2 = random.sample(topics, 2)
                query = template.format(topic=t1, topic2=t2)
                complex_queries.append((query, 1))
        else:
            if topics:
                topic = random.choice(topics)
                query = template.format(topic=topic)
                complex_queries.append((query, 1))
    
    return complex_queries


def augment_training_data():
    """Augment the training dataset."""
    settings = get_settings()
    
    input_path = settings.data_dir / "processed" / "labeled_queries.parquet"
    output_path = settings.data_dir / "processed" / "augmented_queries.parquet"
    
    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        print("Run generate_training_data.py first")
        return
    
    print("=" * 60)
    print("TRAINING DATA AUGMENTATION")
    print("=" * 60)
    
    # Load original data
    df = pd.read_parquet(input_path)
    original_count = len(df)
    print(f"Original samples: {original_count}")
    
    # Separate simple and complex
    simple_df = df[df["is_complex"] == 0]
    complex_df = df[df["is_complex"] == 1]
    
    print(f"  Simple: {len(simple_df)}")
    print(f"  Complex: {len(complex_df)}")
    
    # Augment simple queries
    print("\nAugmenting simple queries...")
    new_samples = []
    
    for _, row in simple_df.iterrows():
        variations = augment_simple(row["query"])
        for var in variations:
            new_samples.append({
                "query": var,
                "is_complex": 0,
                "difficulty_score": row["difficulty_score"],
                "source": "augmented_simple",
            })
    
    print(f"  Generated {len(new_samples)} variations")
    
    # Create complex combinations
    print("\nCreating complex combinations...")
    simple_queries = simple_df["query"].tolist()
    complex_combos = make_complex(simple_queries)
    
    for query, label in complex_combos:
        new_samples.append({
            "query": query,
            "is_complex": label,
            "difficulty_score": 0.7 + random.random() * 0.2,
            "source": "augmented_complex",
        })
    
    print(f"  Generated {len(complex_combos)} complex queries")
    
    # Combine with original
    new_df = pd.DataFrame(new_samples)
    combined_df = pd.concat([df, new_df], ignore_index=True)
    
    # Remove duplicates
    combined_df = combined_df.drop_duplicates(subset=["query"])
    
    final_count = len(combined_df)
    print(f"\nFinal dataset: {final_count} samples ({final_count - original_count} new)")
    
    # Save
    combined_df.to_parquet(output_path, index=False)
    print(f"Saved to: {output_path}")
    
    # Stats
    print("\nFinal distribution:")
    print(f"  Simple: {len(combined_df[combined_df['is_complex'] == 0])}")
    print(f"  Complex: {len(combined_df[combined_df['is_complex'] == 1])}")
    
    return combined_df


if __name__ == "__main__":
    augment_training_data()
