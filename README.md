1. Open terminal and write this :
   ```bash
   nvidia-smi
   ``` 
   You should see the GPU information - driver version, CUDA version
2. CUDA version,
   note the CUDA version and your GPU driver compatiblity. [refer here](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
3. PyTorch vs Tensorflow
    - Tensorflow's GPU version stopped native support to Windows after version 2.10. Will need to use WSL - this use half of the available resources and ther is a huge performace gap. 
    - PyTorch is better for small scale tasks and academic researcher, student, or for building custom, cutting-edge AI architectures from scratch. 

   [Ref 1 : Tensorflow install#Windows-native](https://www.tensorflow.org/install/pip#windows-native),\
   [Ref 2 : Reddit post](https://www.reddit.com/r/MachineLearning/comments/16hqzxy/d_tensorflow_dropped_support_for_windows/)

4. Python, PyTorch, CUDA and GPU driver version compatiblity.
   Check if all the versions you have are compatible and are ready to start the developement or run the prgram.
   run the script given on [torch website](https://pytorch.org/get-started/locally/)
   it would be like this : 
   ```bash
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 
   ```
5. After installation, to ensure you have correct GPU installation run this python script : 
   ```python
   import torch
   print(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CUDA is not available. Using CPU"
   ```

6. .env file contains 
   - HF_CUSTOM_CACHE = "./local path of HuggingFace folder"
   - OCR_CUSTOM_CACHE = "./local path of OCR models"
   - IMAGES = "./local path to images"
   - ANNOTATED_IMAGES = "./local path of annotated image"
   - CROPPED_IMAGES = "./local path of cropped images"
