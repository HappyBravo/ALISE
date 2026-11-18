import os
import random
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

app = FastAPI()

# Mount the frontend directory so CSS and JS load correctly
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Serve the main HTML file at the root URL
@app.get("/")
async def read_index():
    return FileResponse("frontend/index.html")

@app.get("/api/random-bg")
async def get_random_bg():
    bg_dir = "frontend/backgrounds"
    try:
        # List all valid image files in the directory
        files = [f for f in os.listdir(bg_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        if not files:
            return JSONResponse({"url": ""})
        
        chosen = random.choice(files)
        return JSONResponse({"url": f"/static/backgrounds/{chosen}"})
    except Exception:
        return JSONResponse({"url": ""})
    
# (Later: We will add your @app.post("/api/search") endpoint here)

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)