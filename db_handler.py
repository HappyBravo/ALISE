import sqlite3
import json

class DatabaseHandler:
    def __init__(self, db_path="imagics.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        
    def setup_database(self):
        # Create Directory Table
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS Directory (
            Dir_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Dir_Path TEXT NOT NULL UNIQUE
        )''')
        
        # Create Image Table (Global Scope)
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS Image (
            Image_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Dir_ID INTEGER,
            File_Name TEXT NOT NULL,
            Width INTEGER NOT NULL,
            Height INTEGER NOT NULL,
            File_Size INTEGER NOT NULL,
            Date_Added DATETIME DEFAULT CURRENT_TIMESTAMP,
            Global_Vector TEXT NOT NULL,
            FOREIGN KEY(Dir_ID) REFERENCES Directory(Dir_ID) ON DELETE CASCADE
        )''')
        
        # Create Detection Table (Local Scope)
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS Detection (
            Detection_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Image_ID INTEGER,
            Category TEXT NOT NULL,
            BBox TEXT NOT NULL,
            Confidence REAL,
            Local_Vector TEXT NOT NULL,
            FOREIGN KEY(Image_ID) REFERENCES Image(Image_ID) ON DELETE CASCADE
        )''')
        self.conn.commit()

    def insert_image(self, dir_id, file_name, width, height, file_size, global_vector):
        vector_json = json.dumps(global_vector)
        self.cursor.execute('''INSERT INTO Image 
            (Dir_ID, File_Name, Width, Height, File_Size, Global_Vector) 
            VALUES (?, ?, ?, ?, ?, ?)''', 
            (dir_id, file_name, width, height, file_size, vector_json))
        self.conn.commit()
        return self.cursor.lastrowid
        
    def insert_detection(self, image_id, category, bbox, confidence, local_vector):
        vector_json = json.dumps(local_vector)
        bbox_json = json.dumps(bbox)
        self.cursor.execute('''INSERT INTO Detection 
            (Image_ID, Category, BBox, Confidence, Local_Vector) 
            VALUES (?, ?, ?, ?, ?)''', 
            (image_id, category, bbox_json, confidence, vector_json))
        self.conn.commit()