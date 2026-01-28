"""
Dataset Augmentation Script for Training Data Generation.

This script generates synthetic queries to expand the training dataset
by creating variations of existing patterns and generating new queries
from templates.

Features:
- GSM8K-style math word problem generation
- Dolly-style factual/creative query generation
- Paraphrasing existing queries
- Label preservation during augmentation

Usage:
    python -m training.augment_dataset
    
    # Custom output
    python -m training.augment_dataset --output ./data/augmented.json --count 500
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# ============================================================================
# Templates and Patterns
# ============================================================================

# Names for math problems
NAMES = [
    "Alice", "Bob", "Charlie", "Diana", "Emma", "Frank", "Grace", "Henry",
    "Isabella", "Jack", "Kate", "Liam", "Mia", "Noah", "Olivia", "Peter",
    "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier",
]

# Items for math problems
ITEMS = [
    "apples", "books", "cookies", "dollars", "eggs", "flowers", "games",
    "hours", "items", "jars", "keys", "lemons", "marbles", "notebooks",
    "oranges", "pencils", "questions", "ribbons", "stickers", "toys",
]

# Actions for math problems
ACTIONS = ["bought", "sold", "found", "lost", "gave away", "received", "collected"]

# Locations
LOCATIONS = ["store", "market", "school", "library", "park", "home", "office"]

# Simple math templates (complexity: simple)
SIMPLE_MATH_TEMPLATES = [
    "What is {n1} + {n2}?",
    "What is {n1} - {n2}?",
    "What is {n1} * {n2}?",
    "Calculate {n1} + {n2}.",
    "What is {n1} times {n2}?",
    "Compute {n1} minus {n2}.",
    "{n1} plus {n2} equals?",
    "How much is {n1} + {n2}?",
]

# Complex math templates (complexity: complex)
COMPLEX_MATH_TEMPLATES = [
    "{name} has {n1} {items}. {name2} has {n2} more {items} than {name}. "
    "They decide to share equally with {n3} friends. How many {items} does each person get?",
    
    "A {location} has {n1} {items}. They {action} {n2} {items} on Monday and "
    "{action2} {n3} {items} on Tuesday. If they then divide the remaining {items} "
    "into {n4} equal groups, how many are in each group?",
    
    "If {name} walks {n1} miles at {n2} mph and then runs {n3} miles at {n4} mph, "
    "what is the total time in hours?",
    
    "{name} saves ${n1} per week. After {n2} weeks, {name} spends ${n3} on a gift. "
    "If {name} continues saving for {n4} more weeks, how much money will {name} have?",
    
    "A train travels {n1} miles in {n2} hours. At the same speed, how many miles "
    "would it travel in {n3} hours and {n4} minutes?",
]

# Simple factual queries (complexity: simple)
SIMPLE_FACTUAL_QUERIES = [
    "What is the capital of {country}?",
    "Who wrote {book}?",
    "What year did {event} happen?",
    "What is {topic}?",
    "Define {term}.",
    "Who is {person}?",
    "What color is {thing}?",
    "How many {unit} are in a {container}?",
]

# Complex factual queries (complexity: complex)
COMPLEX_FACTUAL_QUERIES = [
    "Explain the causes and effects of {event} in detail.",
    "Compare and contrast {topic1} and {topic2}.",
    "Analyze the implications of {concept} on {field}.",
    "Describe the historical significance of {event} and its long-term impact.",
    "Discuss the relationship between {concept1} and {concept2} in {context}.",
    "Evaluate the pros and cons of {approach} in {domain}.",
    "Synthesize information about {topic} from multiple perspectives.",
    "Critically assess the validity of {theory} in light of {evidence}.",
    # Additional diverse complex patterns
    "Write a detailed analysis of {concept} and its impact on {field}.",
    "Explain how {concept} works and its practical applications in {field}.",
    "Provide a comprehensive overview of {topic} including key factors and outcomes.",
    "Discuss the advantages and disadvantages of {concept} in modern {field}.",
    "Explain the scientific principles behind {topic} and how they apply to real-world situations.",
    "What are the key differences between {topic1} and {topic2}, and when should each be used?",
    "Describe the process of {topic} step by step with examples.",
    "How does {concept} influence {field} and what are the long-term implications?",
    "Compare {topic1} approaches with {topic2} approaches for solving complex problems.",
    "What factors contribute to {topic} and how can we address the challenges?",
    "Prove that {topic} using logical reasoning and provide supporting evidence.",
    "Explain the theoretical foundations of {topic} and their practical implications.",
    "Analyze the trade-offs involved in {concept} within {field}.",
    "What are the ethical considerations surrounding {concept} in {field}?",
    "Describe the evolution of {topic} and predict future developments.",
]

# Complex reasoning queries (complexity: complex)
COMPLEX_REASONING_QUERIES = [
    "Explain in detail how neural networks learn to recognize patterns in data.",
    "Describe the process by which vaccines develop immunity in the human body.",
    "Analyze the economic factors that led to the 2008 financial crisis.",
    "Compare supervised learning, unsupervised learning, and reinforcement learning algorithms.",
    "Explain the greenhouse effect and its relationship to global warming.",
    "Discuss how blockchain technology ensures security and transparency.",
    "Describe the mechanisms of natural selection and genetic drift in evolution.",
    "Analyze the sociopolitical factors that influence income inequality.",
    "Explain how quantum computing differs from classical computing at a fundamental level.",
    "Discuss the psychological and neurological basis of human decision-making.",
    "Compare object-oriented programming with functional programming paradigms.",
    "Explain the relationship between inflation, interest rates, and economic growth.",
    "Describe how machine learning models can exhibit bias and how to mitigate it.",
    "Analyze the environmental impact of different energy sources.",
    "Explain the principles of cryptography and their applications in cybersecurity.",
    "Discuss the factors that determine a country's economic development.",
    "Compare different approaches to natural language processing.",
    "Explain how recommendation systems work in platforms like Netflix or Amazon.",
    "Analyze the challenges and opportunities of autonomous vehicles.",
    "Describe the relationship between supply and demand in market economics.",
    "Explain the concept of time complexity in algorithm analysis with examples.",
    "Discuss the social and economic implications of artificial general intelligence.",
    "Compare different database architectures: SQL vs NoSQL vs NewSQL.",
    "Explain the principles behind deep learning and convolutional neural networks.",
    "Analyze the factors contributing to climate change and potential solutions.",
]

# Fill-in values
COUNTRIES = ["France", "Japan", "Brazil", "Germany", "Australia", "Canada", "India"]
BOOKS = ["1984", "Pride and Prejudice", "The Great Gatsby", "Hamlet", "Moby Dick"]
EVENTS = ["World War II", "the French Revolution", "the Moon landing", "the Renaissance"]
TOPICS = ["machine learning", "photosynthesis", "democracy", "gravity", "inflation"]
TERMS = ["algorithm", "biodiversity", "capitalism", "entropy", "mitosis"]
PERSONS = ["Einstein", "Shakespeare", "Mozart", "Newton", "Darwin"]
THINGS = ["sky", "grass", "sun", "blood", "coal"]
UNITS = ["inches", "ounces", "seconds", "cents"]
CONTAINERS = ["foot", "pound", "minute", "dollar"]

TOPICS_PAIRS = [
    ("classical physics", "quantum mechanics"),
    ("democracy", "authoritarianism"),
    ("capitalism", "socialism"),
    ("nature", "nurture"),
]

CONCEPTS = [
    "artificial intelligence",
    "climate change",
    "globalization",
    "urbanization",
    "digitalization",
]

DOMAINS = [
    "healthcare", "education", "finance", "manufacturing", "agriculture"
]


# ============================================================================
# Augmentation Functions
# ============================================================================

def generate_simple_math_queries(count: int = 100) -> List[dict]:
    """Generate simple arithmetic queries."""
    queries = []
    
    for _ in range(count):
        template = random.choice(SIMPLE_MATH_TEMPLATES)
        n1 = random.randint(1, 100)
        n2 = random.randint(1, 100)
        
        query = template.format(n1=n1, n2=n2)
        queries.append({
            "query": query,
            "label": 0,  # Simple
            "source": "augmented_simple_math",
        })
    
    return queries


def generate_complex_math_queries(count: int = 100) -> List[dict]:
    """Generate complex multi-step math word problems."""
    queries = []
    
    for _ in range(count):
        template = random.choice(COMPLEX_MATH_TEMPLATES)
        
        # Generate random values
        names = random.sample(NAMES, 2)
        items = random.choice(ITEMS)
        location = random.choice(LOCATIONS)
        actions = random.sample(ACTIONS, 2)
        
        query = template.format(
            name=names[0],
            name2=names[1],
            items=items,
            location=location,
            action=actions[0],
            action2=actions[1],
            n1=random.randint(10, 50),
            n2=random.randint(5, 20),
            n3=random.randint(3, 10),
            n4=random.randint(2, 8),
        )
        
        queries.append({
            "query": query,
            "label": 1,  # Complex
            "source": "augmented_complex_math",
        })
    
    return queries


def generate_simple_factual_queries(count: int = 100) -> List[dict]:
    """Generate simple factual queries."""
    queries = []
    
    for _ in range(count):
        template = random.choice(SIMPLE_FACTUAL_QUERIES)
        
        # Fill in the template
        if "{country}" in template:
            query = template.format(country=random.choice(COUNTRIES))
        elif "{book}" in template:
            query = template.format(book=random.choice(BOOKS))
        elif "{event}" in template:
            query = template.format(event=random.choice(EVENTS))
        elif "{topic}" in template:
            query = template.format(topic=random.choice(TOPICS))
        elif "{term}" in template:
            query = template.format(term=random.choice(TERMS))
        elif "{person}" in template:
            query = template.format(person=random.choice(PERSONS))
        elif "{thing}" in template:
            query = template.format(thing=random.choice(THINGS))
        elif "{unit}" in template and "{container}" in template:
            idx = random.randint(0, len(UNITS) - 1)
            query = template.format(unit=UNITS[idx], container=CONTAINERS[idx])
        else:
            continue
        
        queries.append({
            "query": query,
            "label": 0,  # Simple
            "source": "augmented_simple_factual",
        })
    
    return queries


def generate_complex_factual_queries(count: int = 100) -> List[dict]:
    """Generate complex analytical queries."""
    queries = []
    
    for _ in range(count):
        template = random.choice(COMPLEX_FACTUAL_QUERIES)
        
        # Fill in the template
        if "{event}" in template:
            query = template.format(event=random.choice(EVENTS))
        elif "{topic1}" in template and "{topic2}" in template:
            pair = random.choice(TOPICS_PAIRS)
            query = template.format(topic1=pair[0], topic2=pair[1])
        elif "{concept}" in template and "{field}" in template:
            query = template.format(
                concept=random.choice(CONCEPTS),
                field=random.choice(DOMAINS),
            )
        elif "{concept1}" in template and "{concept2}" in template:
            concepts = random.sample(CONCEPTS, 2)
            query = template.format(
                concept1=concepts[0],
                concept2=concepts[1],
                context=random.choice(DOMAINS),
            )
        elif "{approach}" in template and "{domain}" in template:
            query = template.format(
                approach=random.choice(["traditional methods", "modern techniques", "innovative approaches"]),
                domain=random.choice(DOMAINS),
            )
        elif "{theory}" in template and "{evidence}" in template:
            query = template.format(
                theory=random.choice(["evolutionary theory", "economic theory", "scientific models"]),
                evidence=random.choice(["recent research", "historical data", "experimental results"]),
            )
        elif "{topic}" in template:
            query = template.format(topic=random.choice(TOPICS))
        else:
            continue
        
        queries.append({
            "query": query,
            "label": 1,  # Complex
            "source": "augmented_complex_factual",
        })
    
    return queries


def generate_complex_reasoning_queries(count: int = 100) -> List[dict]:
    """Generate complex reasoning queries that require detailed explanations."""
    queries = []
    
    for _ in range(count):
        query = random.choice(COMPLEX_REASONING_QUERIES)
        queries.append({
            "query": query,
            "label": 1,  # Complex
            "source": "augmented_complex_reasoning",
        })
    
    return queries


def generate_conversation_queries(count: int = 50) -> List[dict]:
    """Generate conversational/casual queries (simple)."""
    templates = [
        "Hi, how are you?",
        "Hello there!",
        "Good morning!",
        "Thanks for your help.",
        "That's interesting.",
        "Tell me a joke.",
        "What time is it?",
        "How's the weather?",
        "Nice to meet you.",
        "See you later!",
        "What's up?",
        "How's it going?",
        "Have a nice day!",
        "What should I have for lunch?",
        "Can you help me?",
        "I need some advice.",
        "What do you think?",
        "Is that right?",
        "Really?",
        "Interesting!",
    ]
    
    queries = []
    for _ in range(count):
        query = random.choice(templates)
        queries.append({
            "query": query,
            "label": 0,  # Simple
            "source": "augmented_conversation",
        })
    
    return queries


def augment_dataset(
    output_path: Optional[Path] = None,
    simple_count: int = 250,
    complex_count: int = 250,
) -> dict:
    """
    Generate augmented dataset with balanced simple/complex queries.
    
    Args:
        output_path: Path to save the augmented dataset
        simple_count: Number of simple queries to generate
        complex_count: Number of complex queries to generate
        
    Returns:
        Dictionary with generation statistics
    """
    output_path = output_path or Path("./data/augmented_dataset.json")
    
    all_queries = []
    
    # Generate simple queries
    logger.info(f"Generating {simple_count} simple queries...")
    simple_math = generate_simple_math_queries(simple_count // 3)
    simple_factual = generate_simple_factual_queries(simple_count // 3)
    conversation = generate_conversation_queries(simple_count // 3)
    
    all_queries.extend(simple_math)
    all_queries.extend(simple_factual)
    all_queries.extend(conversation)
    
    # Generate complex queries (diverse types)
    logger.info(f"Generating {complex_count} complex queries...")
    complex_math = generate_complex_math_queries(complex_count // 3)
    complex_factual = generate_complex_factual_queries(complex_count // 3)
    complex_reasoning = generate_complex_reasoning_queries(complex_count // 3)
    
    all_queries.extend(complex_math)
    all_queries.extend(complex_factual)
    all_queries.extend(complex_reasoning)
    
    # Shuffle
    random.shuffle(all_queries)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_queries, f, indent=2)
    
    # Calculate statistics
    simple_total = len([q for q in all_queries if q["label"] == 0])
    complex_total = len([q for q in all_queries if q["label"] == 1])
    
    stats = {
        "total_queries": len(all_queries),
        "simple_queries": simple_total,
        "complex_queries": complex_total,
        "output_path": str(output_path),
        "sources": {
            "simple_math": len(simple_math),
            "simple_factual": len(simple_factual),
            "conversation": len(conversation),
            "complex_math": len(complex_math),
            "complex_factual": len(complex_factual),
            "complex_reasoning": len(complex_reasoning),
        },
    }
    
    logger.info(f"Generated {len(all_queries)} queries ({simple_total} simple, {complex_total} complex)")
    logger.info(f"Saved to {output_path}")
    
    return stats


def main():
    """Main entry point for dataset augmentation."""
    parser = argparse.ArgumentParser(description="Generate augmented training data")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/augmented_dataset.json"),
        help="Output path for augmented dataset",
    )
    parser.add_argument(
        "--simple-count",
        type=int,
        default=300,
        help="Number of simple queries to generate",
    )
    parser.add_argument(
        "--complex-count",
        type=int,
        default=300,
        help="Number of complex queries to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    
    # Set seed
    random.seed(args.seed)
    
    # Run augmentation
    stats = augment_dataset(
        output_path=args.output,
        simple_count=args.simple_count,
        complex_count=args.complex_count,
    )
    
    print("\n" + "=" * 60)
    print("Dataset Augmentation Complete")
    print("=" * 60)
    print(f"Total queries: {stats['total_queries']}")
    print(f"Simple queries: {stats['simple_queries']}")
    print(f"Complex queries: {stats['complex_queries']}")
    print(f"Output: {stats['output_path']}")


if __name__ == "__main__":
    main()
