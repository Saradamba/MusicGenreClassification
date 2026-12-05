
import os
import pandas as pd
from feature_extraction import extract_features

DATASET_PATH = "genres_original"

data = []

genres = os.listdir(DATASET_PATH)

for genre in genres:
    genre_path = os.path.join(DATASET_PATH, genre)

    if not os.path.isdir(genre_path):
        continue

    print(f"Processing genre: {genre}")

    for file in os.listdir(genre_path):
        if file.endswith(".wav"):
            file_path = os.path.join(genre_path, file)

            try:
                features = extract_features(file_path)
                data.append(list(features) + [genre])
                print(f"Processed: {file}")

            except Exception as e:
                print(f"Skipped {file}: {e}")

# Convert to DataFrame
df = pd.DataFrame(data)

# Save dataset
df.to_csv("music_features.csv", index=False)

print("\nFeature extraction completed!")
print("Total audio files processed:", len(data))
print("Saved as music_features.csv")
