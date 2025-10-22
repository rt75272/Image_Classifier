import pandas as pd

# Load the datasets
basics = pd.read_csv('title.basics.tsv.gz', sep='\t', low_memory=False, na_values=['\\N'])
ratings = pd.read_csv('title.ratings.tsv.gz', sep='\t', low_memory=False, na_values=['\\N'])

# Merge the datasets on the 'tconst' column
movies = pd.merge(basics, ratings, on='tconst', how='inner')

# Filter for movies only (excluding TV shows, episodes, etc.)
movies = movies[movies['titleType'] == 'movie']

# Select relevant columns and rename them
movies = movies[['tconst', 'primaryTitle', 'startYear', 'genres', 'averageRating', 'numVotes']]
movies.columns = ['movieId', 'title', 'year', 'genres', 'rating', 'numVotes']

# Add a placeholder for descriptions (optional)
movies['description'] = 'Description not available.'

# Save to CSV
movies.to_csv('movies.csv', index=False)
