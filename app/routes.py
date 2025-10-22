from flask import Blueprint, render_template, request, jsonify, session
from app.recommender import ContentRecommender

main = Blueprint('main', __name__)

# Load content-based recommender
recommender = ContentRecommender(model_path='models/content_model.pkl')

@main.route('/')
def index():
    """Main page - multi-movie selector for immediate access"""
    # Clear selection automatically on page load (server-side, no flash)
    session.pop('selected_movies', None)
    return render_template("multi_select.html")

@main.route('/about')
def about():
    """About page with system information"""
    return render_template("index.html")

@main.route('/search', methods=['GET'])
def search():
    query = request.args.get('title', '')
    results = recommender.search_movies(query)
    return render_template("index.html", query=query, results=results)

@main.route('/recommend/<movie_id>')
def recommend(movie_id):
    movies_df = recommender.movies
    movie = movies_df[movies_df['movieId'] == movie_id]
    
    if movie.empty:
        return render_template("index.html", query="", results=[], error="Movie not found.")
    
    movie = movie.iloc[0]
    recommendations = recommender.get_recommendations(movie['title'], top_n=5)
    
    return render_template("movie.html", movie=movie, recommendations=recommendations)

@main.route('/multi-select')
def multi_select():
    """Legacy route - redirect to home"""
    return render_template("multi_select.html")

@main.route('/add-to-selection', methods=['POST'])
def add_to_selection():
    """Add a movie to the user's selection"""
    movie_id = request.json.get('movie_id')
    movie_title = request.json.get('movie_title')
    
    if 'selected_movies' not in session:
        session['selected_movies'] = []
    
    # Check if movie is already selected
    for movie in session['selected_movies']:
        if movie['id'] == movie_id:
            return jsonify({'success': True, 'already_selected': True, 'count': len(session['selected_movies'])})
    
    # Add movie to selection
    session['selected_movies'].append({
        'id': movie_id,
        'title': movie_title
    })
    session.modified = True
    
    return jsonify({'success': True, 'newly_added': True, 'count': len(session['selected_movies'])})

@main.route('/remove-from-selection', methods=['POST'])
def remove_from_selection():
    """Remove a movie from the user's selection"""
    movie_id = request.json.get('movie_id')
    
    if 'selected_movies' in session:
        session['selected_movies'] = [
            movie for movie in session['selected_movies'] 
            if movie['id'] != movie_id
        ]
        session.modified = True
    
    return jsonify({'success': True, 'count': len(session.get('selected_movies', []))})

@main.route('/get-multi-recommendations')
def get_multi_recommendations():
    """Get recommendations based on selected movies"""
    selected_movies = session.get('selected_movies', [])
    
    if not selected_movies:
        return render_template("multi_recommendations.html", 
                             error="Please select at least one movie to get recommendations.")
    
    # Extract movie titles
    movie_titles = [movie['title'] for movie in selected_movies]
    
    # Debug logging
    print(f"DEBUG: Selected movie titles: {movie_titles}")
    
    # Get recommendations
    result = recommender.get_multi_movie_recommendations(movie_titles, top_n=10)
    
    # Debug logging
    recommendations = result.get('recommendations', [])
    print(f"DEBUG: Recommended movies: {[r.get('title', 'Unknown') for r in recommendations]}")
    
    # Check for overlap
    selected_titles_lower = [title.lower() for title in movie_titles]
    recommended_titles_lower = [r.get('title', '').lower() for r in recommendations]
    overlap = [title for title in recommended_titles_lower if title in selected_titles_lower]
    if overlap:
        print(f"WARNING: Found overlap between selected and recommended: {overlap}")
    
    return render_template("multi_recommendations.html", 
                         selected_movies=selected_movies,
                         recommendations=recommendations)

@main.route('/api/recommendations', methods=['GET'])
def api_recommendations():
    """API endpoint to get recommendations as JSON"""
    selected_movies = session.get('selected_movies', [])
    
    if not selected_movies:
        return jsonify({'recommendations': []})
    
    # Extract movie titles
    movie_titles = [movie['title'] for movie in selected_movies]
    
    # Get recommendations
    result = recommender.get_multi_movie_recommendations(movie_titles, top_n=5)
    recommendations = result.get('recommendations', [])
    
    # Filter out selected movies from recommendations
    selected_titles_lower = [title.lower() for title in movie_titles]
    filtered_recommendations = [
        rec for rec in recommendations 
        if rec.get('title', '').lower() not in selected_titles_lower
    ]
    
    return jsonify({'recommendations': filtered_recommendations[:3]})

@main.route('/clear-selection', methods=['POST'])
def clear_selection():
    """Clear all selected movies"""
    session.pop('selected_movies', None)
    return jsonify({'success': True})

@main.route('/api/search', methods=['GET'])
def api_search():
    """API endpoint for movie search that returns JSON"""
    query = request.args.get('title', '')
    if not query:
        return jsonify({'results': []})
    
    results = recommender.search_movies(query, max_results=20)
    return jsonify({'results': results})

@main.route('/api/suggestions', methods=['GET'])
def get_suggestions():
    """Get curated movie suggestions by category"""
    category = request.args.get('category', 'popular')
    suggestions = recommender.get_movie_suggestions(category)
    return jsonify({'category': category, 'movies': suggestions})

@main.route('/api/selected-movies', methods=['GET'])
def get_selected_movies():
    """Get currently selected movies from session"""
    selected_movies = session.get('selected_movies', [])
    return jsonify({'selected_movies': selected_movies})
