import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def create_content_model():
    """Create and save the content-based recommendation model"""
    
    print("Loading movie data...")
    # Load the movies data
    movies = pd.read_csv('data/movies.csv')
    
    # Clean and prepare the data
    print("Cleaning data...")
    
    # Remove rows with missing genres
    movies = movies.dropna(subset=['genres'])
    
    # Fill missing descriptions with empty string
    movies['description'] = movies['description'].fillna('')
    
    # Create a combined text feature for content-based filtering
    # Using genres as the main feature for similarity
    movies['combined_features'] = movies['genres'].fillna('') + ' ' + movies['description'].fillna('')
    
    # Filter movies with sufficient votes for better recommendations
    # Use more aggressive filtering to reduce dataset size
    movies = movies[movies['numVotes'] >= 1000]  # At least 1000 votes for popular movies
    
    # Sort by number of votes and take top movies to further limit size
    movies = movies.sort_values('numVotes', ascending=False).head(10000)  # Top 10k movies
    
    # Reset index after filtering
    movies = movies.reset_index(drop=True)
    
    print(f"Training model with {len(movies)} movies...")
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        stop_words='english',
        lowercase=True,
        max_features=2000,  # Reduce features further
        ngram_range=(1, 1)  # Use only unigrams to reduce complexity
    )
    
    # Fit and transform the combined features
    tfidf_matrix = vectorizer.fit_transform(movies['combined_features'])
    
    print("Computing similarity matrix...")
    # Convert to dense matrix in chunks to manage memory better
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    
    # Compute cosine similarity matrix for the reduced dataset
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    # Create the model data dictionary
    model_data = {
        'movies': movies[['movieId', 'title', 'year', 'genres', 'rating', 'numVotes']],
        'similarity_matrix': similarity_matrix,
        'vectorizer': vectorizer
    }
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    print("Saving model...")
    # Save the model
    with open('models/content_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model created and saved successfully!")
    print(f"Model contains {len(movies)} movies")
    print(f"Similarity matrix shape: {similarity_matrix.shape}")

if __name__ == "__main__":
    create_content_model()