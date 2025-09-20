from flask import Flask, render_template, request, jsonify, Response, redirect, url_for, flash
import os
import cv2
import json
import threading
import time
from datetime import datetime
import base64
import logging
import numpy as np
from pathlib import Path

# Import exercise classes
from src.exercises.web_squat import WebSquat
from src.exercises.web_pushup import WebPushup
from src.exercises.web_bicep_curl import WebBicepCurl
from src.exercises.web_pullup import WebPullup
from src.utils.db_handler import MongoLogger

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'integrated-fitness-app-secret-key'

# Global variables
current_exercise = None
current_user = None
db_logger = None

# Exercise mapping
EXERCISES = {
    'squat': WebSquat,
    'pushup': WebPushup,
    'bicep_curl': WebBicepCurl,
    'pullup': WebPullup
}

def initialize_database():
    """Initialize database connection"""
    global db_logger
    try:
        db_logger = MongoLogger()
        logger.info("Database connection initialized")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        return False

@app.route('/')
def index():
    """Main page - User login/selection"""
    return render_template('index.html')

@app.route('/login', methods=['POST'])
def login():
    """Handle user login with authentication"""
    global current_user, db_logger
    
    try:
        # Get form data (from FormData)
        user_id = request.form.get('user_id', '').strip()
        password = request.form.get('password', '').strip()
        
        if not user_id or not password:
            return jsonify({'success': False, 'message': 'User ID and password are required'})
        
        if not db_logger:
            initialize_database()
        
        # Authenticate user
        auth_result = db_logger.authenticate_user(user_id, password)
        
        if auth_result['success']:
            current_user = user_id
            
            # Check if user has face recognition data
            has_face_data = db_logger.user_has_face_data(user_id)
            
            if not has_face_data:
                return jsonify({
                    'success': True, 
                    'message': 'Login successful', 
                    'needsFaceData': True
                })
            else:
                return jsonify({
                    'success': True, 
                    'message': 'Login successful',
                    'needsFaceData': False
                })
        else:
            return jsonify({'success': False, 'message': auth_result['message']})
            
    except Exception as e:
        logger.error(f"Login error: {e}")
        return jsonify({'success': False, 'message': 'Login failed. Please try again.'})

@app.route('/dashboard')
def dashboard():
    """Exercise selection dashboard"""
    if not current_user:
        return redirect(url_for('index'))
    
    return render_template('dashboard.html', username=current_user)

@app.route('/register')
def register_page():
    """Registration page"""
    return render_template('register.html')

@app.route('/register', methods=['POST'])
def register():
    """Handle user registration"""
    global db_logger
    
    try:
        # Get form data
        name = request.form.get('name', '').strip()
        age = request.form.get('age', '').strip()
        user_id = request.form.get('user_id', '').strip()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()
        
        # Validate inputs
        if not all([name, age, user_id, password, confirm_password]):
            return jsonify({'success': False, 'message': 'All fields are required'})
        
        if password != confirm_password:
            return jsonify({'success': False, 'message': 'Passwords do not match'})
        
        if len(password) < 6:
            return jsonify({'success': False, 'message': 'Password must be at least 6 characters long'})
        
        try:
            age = int(age)
            if age < 12 or age > 100:
                return jsonify({'success': False, 'message': 'Age must be between 12 and 100'})
        except ValueError:
            return jsonify({'success': False, 'message': 'Invalid age'})
        
        if not db_logger:
            initialize_database()
        
        # Register user
        result = db_logger.register_user(user_id, password, name, age)
        
        if result['success']:
            return jsonify({'success': True, 'message': 'Registration successful'})
        else:
            return jsonify({'success': False, 'message': result['message']})
            
    except Exception as e:
        logger.error(f"Registration error: {e}")
        return jsonify({'success': False, 'message': 'Registration failed. Please try again.'})

@app.route('/face_setup')
def face_setup():
    """Face recognition setup page"""
    if not current_user:
        return redirect(url_for('index'))
    
    return render_template('face_setup.html')

@app.route('/start_dataset_collection', methods=['POST'])
def start_dataset_collection():
    """Start dataset collection for face recognition"""
    global current_exercise
    
    try:
        if not current_user:
            return jsonify({'success': False, 'message': 'No user logged in'})
        
        # Stop current exercise if running
        if current_exercise:
            current_exercise.stop_camera()
        
        # Import and create web dataset collector
        from src.face_recognition.web_dataset_collector import WebDatasetCollector
        current_exercise = WebDatasetCollector(current_user, db_logger)
        
        # Start camera
        if current_exercise.start_camera():
            # Start exercise processing in background thread
            threading.Thread(target=current_exercise.run_exercise_loop, daemon=True).start()
            
            # Start collection
            success, message = current_exercise.start_collection()
            return jsonify({'success': success, 'message': message})
        else:
            return jsonify({'success': False, 'message': 'Failed to start camera'})
            
    except Exception as e:
        logger.error(f"Error starting dataset collection: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/stop_dataset_collection', methods=['POST'])
def stop_dataset_collection():
    """Stop dataset collection"""
    global current_exercise
    
    try:
        if not current_exercise or not hasattr(current_exercise, 'stop_collection'):
            return jsonify({'success': False, 'message': 'Dataset collection not active'})
        
        success, message = current_exercise.stop_collection()
        return jsonify({'success': success, 'message': message})
        
    except Exception as e:
        logger.error(f"Error stopping dataset collection: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/get_dataset_status')
def get_dataset_status():
    """Get dataset collection status"""
    global current_exercise
    
    try:
        if not current_exercise or not hasattr(current_exercise, 'get_collection_status'):
            return jsonify({
                'success': True, 
                'status': {
                    'images_captured': 0,
                    'target_images': 25,
                    'progress_percentage': 0,
                    'status': 'ready',
                    'collecting': False
                }
            })
        
        status = current_exercise.get_collection_status()
        return jsonify({'success': True, 'status': status})
        
    except Exception as e:
        logger.error(f"Error getting dataset status: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/finish_dataset_collection', methods=['POST'])
def finish_dataset_collection():
    """Finish dataset collection and generate embeddings"""
    global current_exercise
    
    try:
        if not current_exercise or not hasattr(current_exercise, 'generate_embeddings'):
            return jsonify({'success': False, 'message': 'Dataset collection not active'})
        
        success, message = current_exercise.generate_embeddings()
        
        if success:
            # Update user's face data status
            if db_logger:
                db_logger.update_face_data_status(current_user, True)
            
            current_exercise.stop_camera()
            current_exercise = None
        
        return jsonify({'success': success, 'message': message})
        
    except Exception as e:
        logger.error(f"Error finishing dataset collection: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/exercise/<exercise_type>')
def exercise_page(exercise_type):
    """Exercise execution page"""
    if not current_user:
        return redirect(url_for('index'))
    
    if exercise_type not in EXERCISES:
        flash('Invalid exercise type', 'error')
        return redirect(url_for('dashboard'))
    
    return render_template('exercise.html', 
                         exercise_type=exercise_type, 
                         exercise_name=exercise_type.replace('_', ' ').title(),
                         username=current_user)

@app.route('/start_exercise', methods=['POST'])
def start_exercise():
    """Start an exercise session"""
    global current_exercise
    
    try:
        data = request.get_json()
        exercise_type = data.get('exercise_type')
        
        if not current_user:
            return jsonify({'success': False, 'message': 'No user logged in'})
        
        if exercise_type not in EXERCISES:
            return jsonify({'success': False, 'message': 'Invalid exercise type'})
        
        # Stop current exercise if running
        if current_exercise:
            current_exercise.stop_camera()
        
        # Create new exercise instance
        exercise_class = EXERCISES[exercise_type]
        current_exercise = exercise_class(current_user)
        
        # Start camera
        if current_exercise.start_camera():
            # Start exercise processing in background thread
            threading.Thread(target=current_exercise.run_exercise_loop, daemon=True).start()
            
            return jsonify({'success': True, 'message': 'Exercise started'})
        else:
            return jsonify({'success': False, 'message': 'Failed to start camera'})
            
    except Exception as e:
        logger.error(f"Error starting exercise: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/stop_exercise', methods=['POST'])
def stop_exercise():
    """Stop current exercise session"""
    global current_exercise
    
    try:
        if current_exercise:
            # Get final data
            exercise_data = current_exercise.get_exercise_data()
            
            # Save set data if there are reps
            if exercise_data['current_set_reps'] > 0:
                score = None
                if exercise_data['scores']:
                    score = sum(exercise_data['scores']) / len(exercise_data['scores'])
                
                current_exercise.save_set_data(exercise_data['current_set_reps'], score)
            
            # Stop exercise
            current_exercise.stop_camera()
            current_exercise = None
            
            return jsonify({'success': True, 'message': 'Exercise stopped and data saved'})
        else:
            return jsonify({'success': True, 'message': 'No exercise was running'})
            
    except Exception as e:
        logger.error(f"Error stopping exercise: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/start_countdown', methods=['POST'])
def start_countdown():
    """Start 5-second countdown"""
    global current_exercise
    
    try:
        if current_exercise:
            current_exercise.start_countdown()
            return jsonify({'success': True, 'message': 'Countdown started'})
        else:
            return jsonify({'success': False, 'message': 'No exercise running'})
            
    except Exception as e:
        logger.error(f"Error starting countdown: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/get_exercise_data')
def get_exercise_data():
    """Get current exercise data"""
    global current_exercise
    
    if current_exercise:
        data = current_exercise.get_exercise_data()
        return jsonify({'success': True, 'data': data})
    else:
        return jsonify({'success': False, 'message': 'No exercise running'})

@app.route('/save_set', methods=['POST'])
def save_set():
    """Save current set and start new one"""
    global current_exercise
    
    try:
        if current_exercise:
            exercise_data = current_exercise.get_exercise_data()
            
            if exercise_data['current_set_reps'] > 0:
                score = None
                if exercise_data['scores']:
                    score = sum(exercise_data['scores']) / len(exercise_data['scores'])
                
                current_exercise.save_set_data(exercise_data['current_set_reps'], score)
                
                return jsonify({'success': True, 'message': f'Set saved with {exercise_data["current_set_reps"]} reps'})
            else:
                return jsonify({'success': False, 'message': 'No reps to save'})
        else:
            return jsonify({'success': False, 'message': 'No exercise running'})
            
    except Exception as e:
        logger.error(f"Error saving set: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

def generate_video_feed():
    """Generate video feed for streaming"""
    global current_exercise
    
    while current_exercise and current_exercise.is_running:
        try:
            frame = current_exercise.get_current_frame()
            if frame is not None:
                # Encode frame as JPEG
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    print("Failed to encode frame")
            else:
                # Send a blank frame if no frame available
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                ret, buffer = cv2.imencode('.jpg', blank_frame)
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.033)  # ~30 FPS
            
        except Exception as e:
            logger.error(f"Error generating video feed: {e}")
            time.sleep(0.1)
            continue

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_video_feed(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/history')
def history():
    """View workout history"""
    if not current_user:
        return redirect(url_for('index'))
    
    try:
        if not db_logger:
            initialize_database()
        
        # Get user summary and history
        summary = db_logger.get_user_summary(current_user)
        history_data = {}
        
        for exercise_name in EXERCISES.keys():
            history_data[exercise_name] = db_logger.get_exercise_history(current_user, exercise_name, limit=10)
        
        return render_template('history.html', 
                             username=current_user,
                             summary=summary,
                             history=history_data)
        
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        flash(f'Error loading history: {str(e)}', 'error')
        return redirect(url_for('dashboard'))

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('data/images', exist_ok=True)
    os.makedirs('data/embeddings', exist_ok=True)
    
    # Initialize database
    initialize_database()
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
