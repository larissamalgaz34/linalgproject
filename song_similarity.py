"""
Song Similarity Model Using Linear Algebra
===========================================
Maths Model and Computations

This script represents songs as vectors, normalizes their features,
and uses dot products and Euclidean distance to measure similarity.

Team: Avianna Hughes, Chianu Kikanwa Kachikwu, Larissa Malgaz
"""

import numpy as np

# =============================================================================
# SECTION 1: SONG DATA — REPRESENTING SONGS AS VECTORS
# =============================================================================
#
# Each song is represented as a vector with 4 features:
#   song_i = [tempo, loudness, duration, key]
#
# Where:
#   - Tempo: beats per minute (BPM)
#   - Loudness: average loudness in decibels (dB), typically negative
#   - Duration: length in seconds
#   - Key: musical key on a numerical scale (0 = C, 1 = C#, ..., 11 = B)
#
# -------------------------------------------------------
# Audio features sourced from Spotify API data via
# Musicstax, Tunebat, and SongBPM.
# Key mapping: 0=C, 1=C#, 2=D, 3=D#, 4=E, 5=F,
#              6=F#, 7=G, 8=G#, 9=A, 10=A#, 11=B
# -------------------------------------------------------

song_names = [
    # Pop
    "Dark Horse - Katy Perry",
    "Skyfall - Adele",
    "Don't Start Now - Dua Lipa",
    # Rap
    "One Dance - Drake",
    "Ransom - Lil Tecca",
    "Folded - Kehlani",
    # Rock
    "Paint It Black - The Rolling Stones",
    "Here Comes the Sun - The Beatles",
    "Hotel California - Eagles",
    # R&B
    "Say My Name - Destiny's Child",
    "1, 2 Step - Ciara ft. Missy Elliott",
    "Oui - Jeremih",
    # Country
    "4x4xU - Lainey Wilson",
    "Heaven - Kane Brown",
    "You Should Probably Leave - Chris Stapleton",
]

# Raw feature vectors: [tempo (BPM), loudness (dB), duration (s), key (0-11)]
raw_data = np.array([
    # Pop
    [132,  -6.1,  215,  6],   # Dark Horse (F#)
    [76,   -6.9,  286,  0],   # Skyfall (C)
    [124,  -4.5,  183, 11],   # Don't Start Now (B)
    # Rap
    [104,  -5.6,  173,  1],   # One Dance (C#)
    [180,  -6.3,  131,  7],   # Ransom (G)
    [132,  -6.0,  238,  1],   # Folded (C#)
    # Rock
    [159,  -9.3,  202,  1],   # Paint It Black (C#)
    [129, -10.5,  185,  9],   # Here Comes the Sun (A)
    [147,  -8.5,  391,  2],   # Hotel California (D)
    # R&B
    [67,   -3.5,  271,  5],   # Say My Name (F)
    [113, -11.0,  203,  5],   # 1, 2 Step (F)
    [79,   -6.8,  238,  5],   # Oui (F)
    # Country
    [142,  -5.5,  239,  7],   # 4x4xU (G)
    [80,   -5.5,  178,  9],   # Heaven (A)
    [184,  -6.2,  213,  9],   # You Should Probably Leave (A)
])

num_songs = len(song_names)
num_features = raw_data.shape[1]
feature_names = ["Tempo (BPM)", "Loudness (dB)", "Duration (s)", "Key"]

print("=" * 65)
print("SECTION 1: SONGS AS VECTORS AND MATRICES")
print("=" * 65)

# The full dataset forms a matrix where each ROW is a song vector.
# This is a 15 x 4 matrix (15 songs, 4 features each).
print(f"\nSong matrix dimensions: {raw_data.shape}")
print(f"  {num_songs} songs  x  {num_features} features\n")

print("Song vectors (raw data):")
print("-" * 65)
for i, name in enumerate(song_names):
    print(f"  {name:42s} → {raw_data[i]}")


# =============================================================================
# SECTION 2: NORMALIZATION (Min-Max Scaling)
# =============================================================================
#
# Problem: Features have very different scales.
#   - Tempo ranges ~68–171 BPM
#   - Loudness ranges ~-12.4 to -3.1 dB
#   - Duration ranges ~153–355 seconds
#   - Key ranges 0–11
#
# Without normalization, features with large magnitudes (like duration)
# would dominate the distance and dot product calculations.
#
# Min-Max Normalization scales every feature to the range [0, 1]:
#
#   x_normalized = (x - x_min) / (x_max - x_min)
#

print("\n\n" + "=" * 65)
print("SECTION 2: NORMALIZATION (Min-Max Scaling)")
print("=" * 65)

# Compute min and max for each feature (column)
feature_min = raw_data.min(axis=0)
feature_max = raw_data.max(axis=0)

print("\nFeature ranges before normalization:")
for i, name in enumerate(feature_names):
    print(f"  {name:16s}  min = {feature_min[i]:8.1f}   max = {feature_max[i]:8.1f}")

# Apply min-max normalization
normalized_data = (raw_data - feature_min) / (feature_max - feature_min)

print("\nNormalized song vectors (all values now between 0 and 1):")
print("-" * 65)
for i, name in enumerate(song_names):
    vec_str = "[" + ", ".join(f"{v:.3f}" for v in normalized_data[i]) + "]"
    print(f"  {name:42s} → {vec_str}")


# =============================================================================
# SECTION 3: EUCLIDEAN DISTANCE
# =============================================================================
#
# Euclidean distance measures how "far apart" two song vectors are
# in the feature space. Smaller distance = more similar.
#
#   d(x, y) = sqrt( sum_i (x_i - y_i)^2 )
#
# We compute a distance matrix: dist[i][j] = distance between song i and song j.
#

print("\n\n" + "=" * 65)
print("SECTION 3: EUCLIDEAN DISTANCE")
print("=" * 65)

# Build the full distance matrix
distance_matrix = np.zeros((num_songs, num_songs))

for i in range(num_songs):
    for j in range(num_songs):
        diff = normalized_data[i] - normalized_data[j]
        distance_matrix[i][j] = np.sqrt(np.sum(diff ** 2))

# Show a worked example for two specific songs
song_a, song_b = 0, 1  # Blinding Lights vs Shape of You
print(f"\nWorked example: distance between")
print(f"  Song A: {song_names[song_a]}")
print(f"  Song B: {song_names[song_b]}")
print(f"\n  Normalized vector A: {normalized_data[song_a].round(3)}")
print(f"  Normalized vector B: {normalized_data[song_b].round(3)}")
diff = normalized_data[song_a] - normalized_data[song_b]
print(f"  Difference (A - B):  {diff.round(3)}")
print(f"  Squared differences: {(diff**2).round(4)}")
print(f"  Sum of squares:      {np.sum(diff**2):.4f}")
print(f"  Euclidean distance:  {distance_matrix[song_a][song_b]:.4f}")


# =============================================================================
# SECTION 4: DOT PRODUCT (Cosine Similarity)
# =============================================================================
#
# The dot product of two vectors measures how "aligned" they are:
#
#   a · b = sum_i (a_i * b_i)
#
# To make this independent of vector magnitude, we use cosine similarity:
#
#   cos(θ) = (a · b) / (||a|| * ||b||)
#
# Values close to 1 mean very similar; close to 0 means very different.
#

print("\n\n" + "=" * 65)
print("SECTION 4: DOT PRODUCT AND COSINE SIMILARITY")
print("=" * 65)

# Build cosine similarity matrix
cosine_matrix = np.zeros((num_songs, num_songs))

for i in range(num_songs):
    for j in range(num_songs):
        dot_product = np.dot(normalized_data[i], normalized_data[j])
        magnitude_i = np.linalg.norm(normalized_data[i])
        magnitude_j = np.linalg.norm(normalized_data[j])
        if magnitude_i > 0 and magnitude_j > 0:
            cosine_matrix[i][j] = dot_product / (magnitude_i * magnitude_j)
        else:
            cosine_matrix[i][j] = 0.0

# Worked example
print(f"\nWorked example: dot product between")
print(f"  Song A: {song_names[song_a]}")
print(f"  Song B: {song_names[song_b]}")
a = normalized_data[song_a]
b = normalized_data[song_b]
print(f"\n  Normalized vector A: {a.round(3)}")
print(f"  Normalized vector B: {b.round(3)}")
print(f"  Element-wise products: {(a * b).round(4)}")
print(f"  Dot product (A · B):   {np.dot(a, b):.4f}")
print(f"  ||A|| = {np.linalg.norm(a):.4f}")
print(f"  ||B|| = {np.linalg.norm(b):.4f}")
print(f"  Cosine similarity:     {cosine_matrix[song_a][song_b]:.4f}")


# =============================================================================
# SECTION 5: SIMILARITY RESULTS — FINDING SIMILAR SONGS
# =============================================================================

print("\n\n" + "=" * 65)
print("SECTION 5: SONG SIMILARITY RESULTS")
print("=" * 65)

# For each song, find its most similar song (smallest distance, highest cosine)
print("\n--- Most Similar Pairs (by Euclidean Distance) ---\n")
for i in range(num_songs):
    # Set self-distance to infinity so we don't pick the same song
    distances = distance_matrix[i].copy()
    distances[i] = np.inf
    closest = np.argmin(distances)
    print(f"  {song_names[i]:42s}  ↔  {song_names[closest]:42s}  (dist = {distance_matrix[i][closest]:.4f})")

print("\n--- Most Similar Pairs (by Cosine Similarity) ---\n")
for i in range(num_songs):
    similarities = cosine_matrix[i].copy()
    similarities[i] = -1  # exclude self
    most_similar = np.argmax(similarities)
    print(f"  {song_names[i]:42s}  ↔  {song_names[most_similar]:42s}  (cosine = {cosine_matrix[i][most_similar]:.4f})")


# =============================================================================
# SECTION 6: TOP 5 MOST AND LEAST SIMILAR PAIRS
# =============================================================================

print("\n\n" + "=" * 65)
print("SECTION 6: OVERALL MOST AND LEAST SIMILAR PAIRS")
print("=" * 65)

# Collect all unique pairs
pairs = []
for i in range(num_songs):
    for j in range(i + 1, num_songs):
        pairs.append((i, j, distance_matrix[i][j], cosine_matrix[i][j]))

# Sort by Euclidean distance (ascending = most similar first)
pairs_by_distance = sorted(pairs, key=lambda x: x[2])

print("\nTop 5 MOST similar pairs (smallest Euclidean distance):")
for rank, (i, j, dist, cos) in enumerate(pairs_by_distance[:5], 1):
    print(f"  {rank}. {song_names[i]:30s}  &  {song_names[j]:30s}  dist={dist:.4f}  cos={cos:.4f}")

print("\nTop 5 LEAST similar pairs (largest Euclidean distance):")
for rank, (i, j, dist, cos) in enumerate(pairs_by_distance[-5:], 1):
    print(f"  {rank}. {song_names[i]:30s}  &  {song_names[j]:30s}  dist={dist:.4f}  cos={cos:.4f}")


# =============================================================================
# SECTION 7: SIMILARITY WITHIN vs. ACROSS GENRES
# =============================================================================

print("\n\n" + "=" * 65)
print("SECTION 7: WITHIN-GENRE vs. ACROSS-GENRE SIMILARITY")
print("=" * 65)

genres = ["Pop", "Rap", "Rock", "R&B", "Country"]
songs_per_genre = 3

within_genre_distances = []
across_genre_distances = []

for i in range(num_songs):
    for j in range(i + 1, num_songs):
        genre_i = i // songs_per_genre
        genre_j = j // songs_per_genre
        if genre_i == genre_j:
            within_genre_distances.append(distance_matrix[i][j])
        else:
            across_genre_distances.append(distance_matrix[i][j])

avg_within = np.mean(within_genre_distances)
avg_across = np.mean(across_genre_distances)

print(f"\n  Average distance WITHIN the same genre:  {avg_within:.4f}")
print(f"  Average distance ACROSS different genres: {avg_across:.4f}")

if avg_within < avg_across:
    print("\n  → Songs within the same genre are more similar on average.")
    print("    This supports the idea that our linear algebra model captures")
    print("    meaningful musical similarity.")
else:
    print("\n  → Interestingly, within-genre distance is not smaller.")
    print("    This suggests these 4 features alone may not fully capture genre.")

# Per-genre breakdown
print("\n  Per-genre average within-genre distances:")
for g in range(len(genres)):
    start = g * songs_per_genre
    dists = []
    for i in range(start, start + songs_per_genre):
        for j in range(i + 1, start + songs_per_genre):
            dists.append(distance_matrix[i][j])
    print(f"    {genres[g]:20s}  avg dist = {np.mean(dists):.4f}")


# =============================================================================
# SUMMARY
# =============================================================================

print("\n\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"""
We represented {num_songs} songs as {num_features}-dimensional vectors using the features:
  {', '.join(feature_names)}

After normalizing the data with min-max scaling, we computed:

  1. EUCLIDEAN DISTANCE — measures how far apart two songs are in feature
     space. Smaller distance = more similar structure.

  2. DOT PRODUCT / COSINE SIMILARITY — measures the angle between two song
     vectors. Values closer to 1 = more aligned = more similar.

Both methods allow us to quantify song similarity using linear algebra
and compare it against human perception of similarity.
""")
