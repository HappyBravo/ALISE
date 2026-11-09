import sqlite3
import json
import torch
import torch.nn.functional as F
from nlp_handler import NLPHandler

class iMAGICSSearcher:
    def __init__(self, db_path="imagics.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.nlp = NLPHandler()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def search_by_text(self, text_query, top_k=5):
        text_vector = torch.tensor(self.nlp.vectorize_text(text_query)).to(self.device)
        
        self.cursor.execute("SELECT Image_ID, File_Name, Global_Vector FROM Image")
        rows = self.cursor.fetchall()
        
        results = []
        for row in rows:
            img_id, file_name, vec_str = row
            img_vector = torch.tensor(json.loads(vec_str)).to(self.device)
            
            # Utilizing PyTorch for fast cosine similarity calculation
            sim = F.cosine_similarity(text_vector, img_vector).item()
            results.append((sim, img_id, file_name))
            
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:top_k]