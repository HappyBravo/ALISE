import os
from db_handler import DatabaseHandler
from image_handler import ImageHandler

class ALICE_Orchestrator:
    def __init__(self):
        self.db = DatabaseHandler()
        self.vision = ImageHandler()
        
    def process_directory(self, dir_path):
        self.db.cursor.execute("INSERT OR IGNORE INTO Directory (Dir_Path) VALUES (?)", (dir_path,))
        self.db.conn.commit()
        self.db.cursor.execute("SELECT Dir_ID FROM Directory WHERE Dir_Path = ?", (dir_path,))
        dir_id = self.db.cursor.fetchone()[0]

        for filename in os.listdir(dir_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(dir_path, filename)
                file_size = os.path.getsize(filepath)
                
                print(f"ALICE is processing {filename}...")
                
                # Global Embedding extraction
                global_vec, w, h, img_obj = self.vision.extract_global_vector(filepath)
                img_id = self.db.insert_image(dir_id, filename, w, h, file_size, global_vec)
                
                # Local crop and detailed embedding extraction
                detections = self.vision.detect_and_crop(img_obj)
                for det in detections:
                    self.db.insert_detection(img_id, det['category'], det['bbox'], det['confidence'], det['local_vector'])
                    
                print(f"Finished {filename} - Found {len(detections)} primary objects.")