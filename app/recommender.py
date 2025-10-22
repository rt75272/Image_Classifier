import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class ContentRecommender:
    def __init__(self, model_path='models/content_model.pkl'):
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.movies = data['movies']
            self.similarity_matrix = data['similarity_matrix']
            self.vectorizer = data['vectorizer']

    def get_recommendations(self, movie_title, top_n=5):
        if movie_title not in self.movies['title'].values:
            return []
        idx = self.movies[self.movies['title'] == movie_title].index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_indices = [i[0] for i in sim_scores[1:top_n+1]]
        return self.movies.iloc[sim_indices].to_dict(orient='records')

    def search_movies(self, query, max_results=10):
        results = self.movies[self.movies['title'].str.contains(query, case=False, na=False)]
        return results.head(max_results).to_dict(orient='records')

    def get_multi_movie_recommendations(self, movie_titles, top_n=10):
        """
        Get recommendations based on multiple movies by averaging their similarity scores
        """
        if not movie_titles:
            return []
        
        # Get indices of all valid movies
        valid_indices = []
        valid_titles = []
        
        for title in movie_titles:
            if title in self.movies['title'].values:
                idx = self.movies[self.movies['title'] == title].index[0]
                valid_indices.append(idx)
                valid_titles.append(title)
        
        if not valid_indices:
            return []
        
        # Calculate average similarity scores across all selected movies
        avg_sim_scores = np.zeros(len(self.movies))
        
        for idx in valid_indices:
            avg_sim_scores += self.similarity_matrix[idx]
        
        # Average the scores
        avg_sim_scores = avg_sim_scores / len(valid_indices)
        
        # Get similarity scores with indices, excluding the selected movies
        sim_scores = []
        for i, score in enumerate(avg_sim_scores):
            if i not in valid_indices:  # Exclude selected movies from recommendations
                sim_scores.append((i, score))
        
        # Sort by similarity score and get top recommendations
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_indices = [i[0] for i in sim_scores[:top_n]]
        
        recommendations = self.movies.iloc[sim_indices].to_dict(orient='records')
        
        # Add the selected movies info for context
        return {
            'selected_movies': valid_titles,
            'recommendations': recommendations
        }

    def get_movie_suggestions(self, category='popular'):
        """
        Get curated movie suggestions by category
        """
        suggestions = {}
        
        # Define movie categories with specific titles to look for
        categories = {
            'action': [
                'Die Hard', 'Mad Max: Fury Road', 'John Wick', 'The Matrix', 
                'Terminator 2: Judgment Day', 'Heat', 'Mission: Impossible', 
                'Casino Royale', 'Speed', 'The Bourne Identity', 'Lethal Weapon',
                'Face/Off', 'Con Air', 'The Rock', 'Predator', 'Aliens',
                'Raiders of the Lost Ark', 'Top Gun', 'Point Break', 'Bad Boys',
                'Rush Hour', 'The Fast and the Furious', 'Kill Bill', 'Sin City',
                ' 300', 'Gladiator', 'Braveheart', 'The Raid', 'Taken'
            ],
            'drama': [
                'The Shawshank Redemption', 'The Godfather', 'Pulp Fiction', 
                'Forrest Gump', 'Goodfellas', 'American Beauty', 'The Departed', 
                'Fight Club', 'Schindler\'s List', 'One Flew Over the Cuckoo\'s Nest',
                'Taxi Driver', 'Apocalypse Now', 'Casablanca', 'Citizen Kane',
                'The Pianist', 'A Beautiful Mind', 'Rain Man', 'Good Will Hunting',
                'Dead Poets Society', 'The Green Mile', 'Million Dollar Baby',
                'There Will Be Blood', 'No Country for Old Men', 'Mystic River',
                'The Social Network', 'Manchester by the Sea', 'Moonlight'
            ],
            'comedy': [
                'The Grand Budapest Hotel', 'Groundhog Day', 'The Big Lebowski', 
                'Superbad', 'Anchorman: The Legend of Ron Burgundy', 'Dumb and Dumber', 
                'Wedding Crashers', 'Zoolander', 'Meet the Parents', 'Coming to America',
                'Airplane!', 'The Hangover', 'Bridesmaids', 'Ghostbusters', 'Borat',
                'Napoleon Dynamite', 'Office Space', 'Caddyshack', 'Blazing Saddles',
                'Young Frankenstein', 'This Is Spinal Tap', 'Austin Powers',
                'Dodgeball', 'Old School', 'Step Brothers', 'Talladega Nights',
                'Pineapple Express', 'Tropic Thunder', 'Knives Out'
            ],
            'sci-fi': [
                'Inception', 'Interstellar', 'Blade Runner 2049', 'The Matrix', 
                'Star Wars', 'Alien', 'Back to the Future', 'E.T. the Extra-Terrestrial', 
                'The Terminator', 'Arrival', 'Blade Runner', '2001: A Space Odyssey',
                'Close Encounters of the Third Kind', 'Minority Report', 'Total Recall',
                'The Fifth Element', 'Aliens', 'Jurassic Park', 'The Thing',
                'District 9', 'Ex Machina', 'Her', 'Moon', 'Gravity',
                'The Martian', 'Star Trek', 'Gattaca', 'The Day the Earth Stood Still',
                'War of the Worlds', 'Independence Day', 'Men in Black'
            ],
            'horror': [
                'The Shining', 'Halloween', 'A Nightmare on Elm Street', 
                'The Exorcist', 'Psycho', 'Scream', 'Get Out', 'Hereditary', 
                'The Conjuring', 'It', 'The Texas Chain Saw Massacre', 'Jaws',
                'Poltergeist', 'Rosemary\'s Baby', 'The Omen', 'Carrie',
                'Friday the 13th', 'Child\'s Play', 'The Ring', 'The Grudge',
                'Saw', 'Paranormal Activity', 'Insidious', 'Sinister',
                'The Babadook', 'A Quiet Place', 'Midsommar', 'Us',
                'The Witch', 'It Follows', 'Don\'t Breathe'
            ],
            'superhero': [
                'The Dark Knight', 'Avengers: Endgame', 'Iron Man', 
                'Spider-Man: Into the Spider-Verse', 'Wonder Woman', 'Black Panther', 
                'Captain America: The Winter Soldier', 'Thor: Ragnarok', 
                'Guardians of the Galaxy', 'The Avengers', 'Spider-Man',
                'Batman Begins', 'Superman', 'X-Men', 'Deadpool',
                'Doctor Strange', 'Captain Marvel', 'Ant-Man', 'The Incredible Hulk',
                'Thor', 'Captain America: The First Avenger', 'Iron Man 2',
                'Avengers: Infinity War', 'Spider-Man: Homecoming', 'Aquaman',
                'Justice League', 'Man of Steel', 'Shazam!', 'Joker'
            ],
            'animated': [
                'Toy Story', 'Finding Nemo', 'The Incredibles', 'Shrek', 
                'Spirited Away', 'WALL-E', 'Up', 'Inside Out', 'Coco', 'Frozen',
                'The Lion King', 'Beauty and the Beast', 'Aladdin', 'The Little Mermaid',
                'Monsters, Inc.', 'Ratatouille', 'Cars', 'Brave', 'Moana',
                'Zootopia', 'Big Hero 6', 'Wreck-It Ralph', 'Tangled',
                'Princess Mononoke', 'My Neighbor Totoro', 'Howl\'s Moving Castle',
                'The Iron Giant', 'How to Train Your Dragon', 'Kung Fu Panda',
                'Madagascar', 'Ice Age', 'Despicable Me'
            ],
            'thriller': [
                'Se7en', 'The Silence of the Lambs', 'North by Northwest',
                'Vertigo', 'Rear Window', 'Psycho', 'The Birds', 'Zodiac',
                'Gone Girl', 'The Girl with the Dragon Tattoo', 'Shutter Island',
                'Memento', 'The Prestige', 'Black Swan', 'Prisoners',
                'Nightcrawler', 'Drive', 'No Country for Old Men', 'Fargo',
                'The Usual Suspects', 'L.A. Confidential', 'Heat',
                'Collateral', 'Michael Clayton', 'The Fugitive', 'Cape Fear'
            ],
            'romance': [
                'The Princess Bride', 'Casablanca', 'Roman Holiday', 'Titanic',
                'The Notebook', 'When Harry Met Sally', 'Sleepless in Seattle',
                'You\'ve Got Mail', 'Pretty Woman', 'Ghost', 'Dirty Dancing',
                'The Holiday', 'Love Actually', 'Notting Hill', 'Four Weddings and a Funeral',
                'Eternal Sunshine of the Spotless Mind', 'Her', '500 Days of Summer',
                'Before Sunrise', 'The Time Traveler\'s Wife', 'The Fault in Our Stars',
                'A Star Is Born', 'La La Land', 'Pride and Prejudice'
            ],
            'western': [
                'The Good, the Bad and the Ugly', 'Unforgiven', 'Tombstone',
                'The Magnificent Seven', 'High Noon', 'Shane', 'Rio Bravo',
                'Butch Cassidy and the Sundance Kid', 'The Wild Bunch',
                'True Grit', 'Django Unchained', 'The Hateful Eight',
                '3:10 to Yuma', 'Blazing Saddles', 'Young Guns', 'Dances with Wolves',
                'The Man Who Shot Liberty Valance', 'Once Upon a Time in the West'
            ],
            'crime': [
                'The Godfather', 'Goodfellas', 'Scarface', 'The Departed',
                'Casino', 'Pulp Fiction', 'Reservoir Dogs', 'Heat',
                'L.A. Confidential', 'The Untouchables', 'Donnie Brasco',
                'Carlito\'s Way', 'Once Upon a Time in America', 'Miller\'s Crossing',
                'The Long Good Friday', 'Snatch', 'Lock, Stock and Two Smoking Barrels',
                'The French Connection', 'Serpico', 'Training Day', 'Collateral'
            ],
            'popular': [
                'The Dark Knight', 'The Shawshank Redemption', 'Inception', 
                'Pulp Fiction', 'The Godfather', 'Forrest Gump', 'The Matrix', 
                'Goodfellas', 'Fight Club', 'Interstellar', 'The Lord of the Rings',
                'Star Wars', 'Titanic', 'Avatar', 'Avengers: Endgame',
                'The Lion King', 'Jurassic Park', 'Jaws', 'E.T. the Extra-Terrestrial',
                'Back to the Future', 'Raiders of the Lost Ark', 'Casablanca',
                'Citizen Kane', 'The Wizard of Oz', 'Gone with the Wind'
            ]
        }
        
        # Get movies for the requested category
        if category not in categories:
            category = 'popular'
        
        target_titles = categories[category]
        found_movies = []
        
        # Search for each movie in the dataset
        for title in target_titles:
            # Try exact match first
            exact_matches = self.movies[self.movies['title'] == title]
            if not exact_matches.empty:
                found_movies.append(exact_matches.iloc[0].to_dict())
                continue
            
            # Try partial match (contains the title)
            partial_matches = self.movies[self.movies['title'].str.contains(title, case=False, na=False)]
            if not partial_matches.empty:
                # Get the one with highest rating
                best_match = partial_matches.loc[partial_matches['rating'].idxmax()]
                found_movies.append(best_match.to_dict())
        
        # Sort by rating and return top movies
        found_movies.sort(key=lambda x: x['rating'], reverse=True)
        return found_movies[:50]  # Return top 50 movies per category for maximum selection
