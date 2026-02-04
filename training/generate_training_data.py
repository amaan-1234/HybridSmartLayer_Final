"""
Quick Training Dataset Generator.

Creates a balanced dataset of simple vs complex queries
for training the router classifier.
"""

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings


# =============================================================================
# TRAINING DATA - Hand-labeled examples
# =============================================================================

SIMPLE_QUERIES = [
    # Factual (single concept)
    "What is the capital of France?",
    "Who wrote Romeo and Juliet?",
    "What color is the sky?",
    "How many days are in a week?",
    "What is the largest planet?",
    "Who painted the Mona Lisa?",
    "What year did WW2 end?",
    "What is the chemical symbol for gold?",
    "How many continents are there?",
    "What is the speed of light?",
    "Who invented the telephone?",
    "What is water made of?",
    "How many legs does a spider have?",
    "What is the capital of Japan?",
    "Who was the first president of the USA?",
    "What is the largest mammal?",
    "What is the boiling point of water?",
    "Who discovered penicillin?",
    "What is the tallest mountain?",
    "How many planets in the solar system?",
    
    # Simple definitions
    "What is photosynthesis?",
    "What is gravity?",
    "What is a mammal?",
    "Define democracy",
    "What is an atom?",
    "What is DNA?",
    "Define ecosystem",
    "What is inflation?",
    "What is a virus?",
    "What is electricity?",
    
    # Simple math
    "What is 2+2?",
    "What is 10 times 5?",
    "What is 100 divided by 4?",
    "What is 15% of 200?",
    "What is 7 squared?",
    
    # Greetings/social
    "Hello!",
    "Hi there",
    "Thanks for your help",
    "Good morning",
    "How are you?",
    
    # Yes/No questions
    "Is the sun a star?",
    "Is water wet?",
    "Is Earth flat?",
    "Are whales mammals?",
    "Is Python a programming language?",
    
    # Simple instructions
    "Translate hello to Spanish",
    "What is the opposite of hot?",
    "Spell the word 'necessary'",
    "What rhymes with cat?",
    "What comes after Tuesday?",
]

COMPLEX_QUERIES = [
    # Multi-step reasoning
    "Explain the difference between correlation and causation with examples",
    "Compare and contrast TCP and UDP protocols",
    "Analyze the causes of the 2008 financial crisis",
    "What are the trade-offs between microservices and monolithic architectures?",
    "Explain how HTTPS provides security and what could compromise it",
    "Compare Keynesian and monetarist economic theories",
    "Analyze the ethical implications of autonomous vehicles",
    "Explain the Byzantine Generals Problem and its solutions",
    
    # Mathematical proofs/reasoning
    "Prove that the square root of 2 is irrational",
    "Explain why 0.999... equals 1",
    "Derive the quadratic formula from first principles",
    "Explain Godel's incompleteness theorems",
    "Prove there are infinitely many prime numbers",
    
    # Technical explanations
    "Explain how mRNA vaccines work at the molecular level",
    "Describe how garbage collection works in Java vs Python",
    "Explain the CAP theorem and its implications for distributed databases",
    "How does public key cryptography work?",
    "Explain how neural networks learn through backpropagation",
    "Describe how a compiler transforms source code to machine code",
    "Explain how consensus is achieved in blockchain networks",
    
    # Analysis and critique
    "Analyze the themes of existentialism in Kafka's 'The Metamorphosis'",
    "Compare the philosophical views of Kant and Nietzsche on morality",
    "Evaluate the effectiveness of quantitative easing as economic policy",
    "Discuss the arguments for and against universal basic income",
    "Analyze the geopolitical implications of climate change",
    
    # Complex problem solving
    "Design a system for real-time fraud detection at scale",
    "How would you architect a highly available global chat application?",
    "Propose a solution for reducing traffic congestion in major cities",
    "Design an algorithm to detect plagiarism in essays",
    
    # Multi-domain synthesis
    "How do behavioral economics and psychology intersect in addiction treatment?",
    "Explain the relationship between epigenetics and environmental factors",
    "Discuss how AI is changing the practice of law",
    "Analyze the impact of social media on democratic processes",
    
    # Long-form explanation requests
    "Write a detailed tutorial on implementing a neural network from scratch",
    "Create a comprehensive guide to unit testing best practices",
    "Explain the history and evolution of programming paradigms",
    "Describe the full lifecycle of a machine learning project",
    
    # Creative + technical
    "Write a short story that illustrates the concept of recursion",
    "Create an analogy to explain quantum entanglement to a child",
    "Design a gamification system for learning mathematics",
    
    # Open-ended research
    "What are the current challenges in nuclear fusion research?",
    "Discuss emerging trends in quantum computing applications",
    "What are the potential solutions to the P vs NP problem?",
    "Analyze current approaches to achieving artificial general intelligence",
]


def generate_training_dataset():
    """Generate a balanced training dataset."""
    settings = get_settings()
    
    # Ensure directories
    processed_dir = settings.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = processed_dir / "labeled_queries.parquet"
    
    print("=" * 60)
    print("GENERATING TRAINING DATASET")
    print("=" * 60)
    
    # Create labeled samples
    samples = []
    
    # Add simple queries (label = 0)
    for query in SIMPLE_QUERIES:
        samples.append({
            "query": query,
            "is_complex": 0,
            "difficulty_score": random.uniform(0.1, 0.4),
            "source": "manual_simple",
        })
    
    # Add complex queries (label = 1)
    for query in COMPLEX_QUERIES:
        samples.append({
            "query": query,
            "is_complex": 1,
            "difficulty_score": random.uniform(0.6, 0.95),
            "source": "manual_complex",
        })
    
    # Shuffle
    random.seed(42)
    random.shuffle(samples)
    
    # Create DataFrame
    df = pd.DataFrame(samples)
    
    # Stats
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(df)}")
    print(f"  Simple (0): {len(df[df['is_complex'] == 0])}")
    print(f"  Complex (1): {len(df[df['is_complex'] == 1])}")
    
    # Save
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to: {output_path}")
    
    # Also save as JSON for inspection
    json_path = processed_dir / "labeled_queries.json"
    df.to_json(json_path, orient="records", indent=2)
    print(f"JSON copy: {json_path}")
    
    return df


if __name__ == "__main__":
    generate_training_dataset()
