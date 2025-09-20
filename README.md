# Integrated Fitness App

AI-Powered Exercise Recognition & Tracking System

## Overview

This integrated fitness application combines face recognition technology with advanced pose detection to provide real-time exercise tracking. The system can accurately count reps and assess exercise form for multiple workout types.

## Features

- **AI-Powered Exercise Recognition**: Real-time pose detection for squats, push-ups, bicep curls, and pull-ups
- **Form Assessment**: Provides feedback on exercise form and scores based on technique
- **User Management**: Individual user profiles with workout history tracking
- **Real-time Feedback**: Live video feed with exercise stats and form corrections
- **Progress Tracking**: Complete workout history with detailed analytics
- **Web Interface**: Modern, responsive web application

## Supported Exercises

1. **Squats** - Tracks knee and hip angles for proper depth assessment
2. **Push-ups** - Monitors body alignment and elbow angles
3. **Bicep Curls** - Independent tracking for both arms with smoothed angle detection
4. **Pull-ups** - Full range of motion tracking

## Requirements

- Python 3.8+
- Webcam
- MongoDB (for data persistence)
- See `requirements.txt` for complete dependency list

## Installation

1. Clone or download this repository
2. Run `setup.bat` to install dependencies
3. Ensure MongoDB is running (if using database features)
4. Run `start.bat` to launch the application
5. Open your browser to `http://localhost:5000`

## Usage

1. **Login/Registration**: Enter a username to create or access your profile
2. **Exercise Selection**: Choose from the available exercises on the dashboard
3. **Exercise Execution**:
   - Click "Start Camera" to begin video capture
   - Click "Start Countdown" for a 5-second preparation period
   - Perform your exercise - the AI will count reps and assess form
   - Click "Complete Set" to save your progress
   - Click "Stop Exercise" when finished
4. **View History**: Check your workout progress and statistics

## Technology Stack

- **Backend**: Flask (Python web framework)
- **AI/ML**: MediaPipe for pose detection, OpenCV for computer vision
- **Database**: MongoDB for user and workout data
- **Frontend**: HTML5, CSS3, JavaScript with responsive design
- **Real-time Communication**: WebSocket-like streaming for video feed

## Project Structure

```
integrated-fitness-app/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── setup.bat             # Setup script
├── start.bat             # Start script
├── src/
│   ├── detection/        # Pose detection modules
│   ├── exercises/        # Exercise-specific implementations
│   ├── utils/           # Database and utility functions
│   └── face_recognition/ # Face recognition components
├── templates/           # HTML templates
├── static/             # CSS, JS, and static assets
└── data/               # Data storage (images, embeddings)
```

## Key Features Explained

### Real-time Exercise Tracking
- Uses MediaPipe for accurate pose landmark detection
- Calculates joint angles for exercise-specific movement analysis
- Provides immediate feedback on form and rep counting

### Exercise-Specific Logic
- **Squats**: Monitors knee angle (target: 90°) and hip alignment
- **Push-ups**: Checks body planking and elbow angle progression
- **Bicep Curls**: Tracks elbow angles with smoothing for both arms
- **Pull-ups**: Monitors full range of motion from hang to chin-over-bar

### Data Persistence
- User profiles with unique identifiers
- Workout session storage with timestamps
- Exercise statistics and personal records
- Historical data for progress tracking

### Web Interface
- Modern, mobile-responsive design
- Real-time video streaming
- Live exercise statistics
- Interactive countdown and session controls

## Configuration

The application can be configured by modifying constants in `app.py`:

- Database name and connection settings
- Camera resolution and capture settings
- Exercise detection thresholds
- UI update intervals

## Troubleshooting

1. **Camera not working**: Ensure your webcam is connected and not being used by other applications
2. **Database connection issues**: Make sure MongoDB is running on the default port (27017)
3. **Poor exercise detection**: Ensure good lighting and that your full body is visible in the camera frame
4. **Performance issues**: Try lowering the camera resolution or closing other resource-intensive applications

## Future Enhancements

- Additional exercise types (deadlifts, bench press, etc.)
- Social features and challenges
- Mobile app companion
- Advanced analytics and AI coaching
- Integration with fitness wearables

## License

This project integrates components from the original face-detection and PoseFIT projects while maintaining high accuracy and efficient performance.
