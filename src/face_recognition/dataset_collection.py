import os
import json
import numpy as np
import cv2
from deepface import DeepFace
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatasetCollector:
    """
    Dataset collection module for face recognition system.
    Processes images from folders and generates embeddings stored in JSON format.
    """
    
    def __init__(self, model_name="Facenet512"):
        self.model_name = model_name
        self.embeddings_data = {}
        
    def preprocess_image(self, image_path):
        """
        Preprocess image before generating embeddings.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Preprocessed image or None if processing fails
        """
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"Could not read image: {image_path}")
                return None
            
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Optional: Resize image if too large (helps with processing speed)
            height, width = img_rgb.shape[:2]
            if width > 1024 or height > 1024:
                scale_factor = min(1024/width, 1024/height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                img_rgb = cv2.resize(img_rgb, (new_width, new_height))
            
            return img_rgb
            
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def generate_embedding(self, image_path):
        """
        Generate embedding for a given image using DeepFace.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Embedding vector or None if generation fails
        """
        try:
            # Preprocess image first
            processed_img = self.preprocess_image(image_path)
            if processed_img is None:
                return None
            
            # Generate embedding using DeepFace
            result = DeepFace.represent(
                img_path=image_path,
                model_name=self.model_name,
                enforce_detection=False
            )
            
            if result and len(result) > 0:
                embedding = np.array(result[0]['embedding'])
                return embedding
            else:
                logger.warning(f"No face detected in image: {image_path}")
                return None
                
        except Exception as e:
            logger.error(f"Error generating embedding for {image_path}: {e}")
            return None
    
    def process_person_folder(self, person_folder_path):
        """
        Process all images in a person's folder and generate average embedding.
        
        Args:
            person_folder_path (str): Path to folder containing person's images
            
        Returns:
            numpy.ndarray: Average embedding or None if no valid embeddings
        """
        person_name = os.path.basename(person_folder_path)
        embeddings = []
        
        logger.info(f"Processing images for person: {person_name}")
        
        # Supported image formats
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        image_files = [
            f for f in os.listdir(person_folder_path)
            if os.path.splitext(f.lower())[1] in supported_formats
        ]
        
        if not image_files:
            logger.warning(f"No supported image files found in {person_folder_path}")
            return None
        
        processed_count = 0
        for image_file in image_files:
            image_path = os.path.join(person_folder_path, image_file)
            embedding = self.generate_embedding(image_path)
            
            if embedding is not None:
                embeddings.append(embedding)
                processed_count += 1
                logger.info(f"Processed {image_file} for {person_name}")
            else:
                logger.warning(f"Failed to process {image_file} for {person_name}")
        
        if embeddings:
            # Calculate average embedding
            avg_embedding = np.mean(embeddings, axis=0)
            logger.info(f"Generated average embedding for {person_name} from {processed_count} images")
            return avg_embedding
        else:
            logger.error(f"No valid embeddings generated for {person_name}")
            return None
    
    def collect_dataset(self, dataset_folder_path, output_file_path):
        """
        Collect embeddings from dataset folder structure and save to JSON.
        
        Expected folder structure:
        dataset_folder/
        ├── person1/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        ├── person2/
        │   ├── image1.jpg
        │   └── ...
        └── ...
        
        Args:
            dataset_folder_path (str): Path to dataset folder
            output_file_path (str): Path to output JSON file
        """
        if not os.path.exists(dataset_folder_path):
            logger.error(f"Dataset folder does not exist: {dataset_folder_path}")
            return False
        
        logger.info(f"Starting dataset collection from: {dataset_folder_path}")
        
        person_folders = [
            f for f in os.listdir(dataset_folder_path)
            if os.path.isdir(os.path.join(dataset_folder_path, f))
        ]
        
        if not person_folders:
            logger.error("No person folders found in dataset directory")
            return False
        
        self.embeddings_data = {}
        
        for person_folder in person_folders:
            person_folder_path = os.path.join(dataset_folder_path, person_folder)
            embedding = self.process_person_folder(person_folder_path)
            
            if embedding is not None:
                # Convert numpy array to list for JSON serialization
                self.embeddings_data[person_folder] = embedding.tolist()
            else:
                logger.warning(f"Skipping {person_folder} - no valid embedding generated")
        
        # Save embeddings to JSON file
        try:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
            
            with open(output_file_path, 'w') as f:
                json.dump(self.embeddings_data, f, indent=2)
            
            logger.info(f"Successfully saved embeddings for {len(self.embeddings_data)} people to {output_file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving embeddings to file: {e}")
            return False
    
    def add_person_to_dataset(self, person_name, images_folder_path, output_file_path):
        """
        Add a new person to existing dataset.
        
        Args:
            person_name (str): Name of the person
            images_folder_path (str): Path to folder containing person's images
            output_file_path (str): Path to embeddings JSON file
        """
        # Load existing embeddings if file exists
        if os.path.exists(output_file_path):
            try:
                with open(output_file_path, 'r') as f:
                    self.embeddings_data = json.load(f)
            except Exception as e:
                logger.error(f"Error loading existing embeddings: {e}")
                self.embeddings_data = {}
        else:
            self.embeddings_data = {}
        
        # Generate embedding for new person
        embedding = self.process_person_folder(images_folder_path)
        
        if embedding is not None:
            self.embeddings_data[person_name] = embedding.tolist()
            
            # Save updated embeddings
            try:
                os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
                with open(output_file_path, 'w') as f:
                    json.dump(self.embeddings_data, f, indent=2)
                
                logger.info(f"Successfully added {person_name} to dataset")
                return True
                
            except Exception as e:
                logger.error(f"Error saving updated embeddings: {e}")
                return False
        else:
            logger.error(f"Failed to generate embedding for {person_name}")
            return False

def main():
    """Example usage of DatasetCollector."""
    collector = DatasetCollector()
    
    # Example: Collect dataset from images folder
    dataset_path = "data/images"
    output_path = "data/embeddings/face_embeddings.json"
    
    if collector.collect_dataset(dataset_path, output_path):
        print("Dataset collection completed successfully!")
    else:
        print("Dataset collection failed!")

if __name__ == "__main__":
    main()





# include <stdio.h>
int main()

{
    
}