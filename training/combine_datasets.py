"""Combine augmented and original datasets for training."""
import json
import pandas as pd
from pathlib import Path

# Load augmented dataset
with open('data/augmented_dataset.json', 'r') as f:
    augmented = json.load(f)

# Convert augmented to DataFrame format
aug_df = pd.DataFrame(augmented)
aug_df['difficulty_score'] = aug_df['label'].apply(lambda x: 0.2 if x == 0 else 0.8)
aug_df['is_complex'] = aug_df['label']

# Use only augmented (to avoid conflicting labels from quick_dataset)
combined = aug_df[['query', 'difficulty_score', 'is_complex', 'source']].copy()
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

# Save
combined.to_parquet('data/processed/labeled_queries.parquet', index=False)
print('Dataset prepared:')
print(f'  Total: {len(combined)} samples')
print(f'  Simple: {len(combined[combined["is_complex"] == 0])}')
print(f'  Complex: {len(combined[combined["is_complex"] == 1])}')
print(f'Sources:')
for source, count in combined['source'].value_counts().items():
    print(f'  {source}: {count}')
