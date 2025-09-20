from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from datetime import datetime
import secrets
import string
import bcrypt

class MongoLogger:
    def __init__(self, db_name="posefit"):
        try:
            self.client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
            self.client.admin.command('ping') 
            self.collection = self.client[db_name]["users"]
        except ConnectionFailure as e:
            raise ConnectionFailure(f"Could not connect to MongoDB: {e}")

    def _generate_unique_code(self, length=6):
        alphabet = string.ascii_uppercase + string.digits
        code = ''.join(secrets.choice(alphabet) for _ in range(length))
        return f"PFT-{code}"

    def find_user(self, identifier):
        user = self.collection.find_one({
            "$or": [{"username": identifier}, {"unique_code": identifier}]
        })
        return user

    def create_user(self, username):
        if self.collection.find_one({"username": username}):
            return {"error": "Username already exists."}

        user_document = {
            "unique_code": self._generate_unique_code(),
            "username": username,
            "created_at": datetime.now(),
            "performance_summary": {
                "total_reps_all_time": 0,
                "total_sets_all_time": 0,
                "total_workouts": 0,
                "last_workout_date": None
            },
            "exercises": {
                "bicep_curl": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "pushup": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "squat": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "pullup": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []}
            }
        }
        self.collection.insert_one(user_document)
        return user_document

    def log_workout_session(self, username, exercise_name, sets_data):
        session_reps = sum(s.get('reps', s.get('reps_left', 0)) for s in sets_data)
        session_sets = len(sets_data)
        
        session_document = {
            "session_date": datetime.now(),
            "sets": sets_data
        }
        
        max_reps_in_session = 0
        for s in sets_data:
            reps = s.get('reps', max(s.get('reps_left', 0), s.get('reps_right', 0)))
            if reps > max_reps_in_session:
                max_reps_in_session = reps
        
        self.collection.update_one(
            {"username": username},
            {
                "$push": {f"exercises.{exercise_name}.workout_sessions": session_document},
                "$inc": {
                    "performance_summary.total_reps_all_time": session_reps,
                    "performance_summary.total_sets_all_time": session_sets,
                    "performance_summary.total_workouts": 1,
                    f"exercises.{exercise_name}.total_reps": session_reps
                },
                "$set": {"performance_summary.last_workout_date": datetime.now()},
                "$max": {f"exercises.{exercise_name}.personal_best_reps_in_set": max_reps_in_session}
            }
        )

    def get_user_summary(self, username):
        user = self.find_user(username)
        if user:
            return user.get("performance_summary")
        return None

    def get_exercise_history(self, username, exercise_name, limit=5):
        """Retrieves the last few workout sessions for a specific exercise."""
        user = self.find_user(username)
        if user and exercise_name in user.get("exercises", {}):
            # Get the list of sessions, which are already in chronological order
            sessions = user["exercises"][exercise_name].get("workout_sessions", [])
            # Return the last 'limit' sessions
            return sessions[-limit:]
        return []

    def register_user(self, user_id, password, name, age):
        """Register a new user with authentication details"""
        # Check if user_id already exists
        if self.collection.find_one({"user_id": user_id}):
            return {"success": False, "message": "User ID already exists"}
        
        # Hash the password
        hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
        
        user_document = {
            "user_id": user_id,
            "password_hash": hashed_password,
            "name": name,
            "age": age,
            "unique_code": self._generate_unique_code(),
            "username": user_id,  # Keep for compatibility
            "created_at": datetime.now(),
            "has_face_data": False,
            "performance_summary": {
                "total_reps_all_time": 0,
                "total_sets_all_time": 0,
                "total_workouts": 0,
                "last_workout_date": None
            },
            "exercises": {
                "bicep_curl": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "pushup": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "squat": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []},
                "pullup": {"total_reps": 0, "personal_best_reps_in_set": 0, "workout_sessions": []}
            }
        }
        
        try:
            self.collection.insert_one(user_document)
            return {"success": True, "message": "User registered successfully"}
        except Exception as e:
            return {"success": False, "message": f"Registration failed: {str(e)}"}

    def authenticate_user(self, user_id, password):
        """Authenticate user with user_id and password"""
        user = self.collection.find_one({"user_id": user_id})
        if user:
            # Check password
            if bcrypt.checkpw(password.encode('utf-8'), user['password_hash']):
                return {"success": True, "user": user}
            else:
                return {"success": False, "message": "Invalid password"}
        return {"success": False, "message": "User not found"}

    def update_face_data_status(self, user_id, status=True):
        """Update user's face data status"""
        self.collection.update_one(
            {"user_id": user_id},
            {"$set": {"has_face_data": status}}
        )

    def user_has_face_data(self, user_id):
        """Check if user has face recognition data"""
        user = self.collection.find_one({"user_id": user_id})
        return user.get("has_face_data", False) if user else False