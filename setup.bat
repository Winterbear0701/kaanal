@echo off
echo ================================
echo  Integrated Fitness App Setup
echo ================================
echo.

echo Installing Python packages...
pip install -r requirements.txt

echo.
echo Setup complete!
echo.
echo To start the application:
echo 1. Make sure MongoDB is running (if using database features)
echo 2. Run: python app.py
echo 3. Open your browser to http://localhost:5000
echo.
pause
