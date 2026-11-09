import os
from db_handler import DatabaseHandler
from main import ALICE_Orchestrator
from searcher import iMAGICSSearcher

def setup():
    # Setup Directory
    img_dir = "./.images/"
    os.makedirs(img_dir, exist_ok=True)
    
    # Initialize the Database
    db = DatabaseHandler()
    db.setup_database()
    print("Database iMAGICS created successfully.")
    
    if not os.listdir(img_dir):
        print(f"Directory {img_dir} is empty. Please place some images inside and run again.")
        return

    # Trigger ALICE Processing (Will download models to your local cache on first run)
    print("\nInitializing ALICE pipeline...")
    orchestrator = ALICE_Orchestrator()
    orchestrator.process_directory(img_dir)
    
    # Run iMAGICS similarity search test
    print("\nTesting iMAGICS Search System...")
    search_tool = iMAGICSSearcher()
    results = search_tool.search_by_text("A character standing in scenery")
    
    print("\nTop Matches:")
    for score, img_id, name in results:
        print(f"Match: {name} (Similarity: {score:.3f})")

if __name__ == "__main__":
    setup()