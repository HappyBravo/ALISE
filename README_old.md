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
6. Install CUDA toolkit version from [here](https://developer.nvidia.com/cuda-toolkit-archive).\
   Starting with CUDA 13.1 on Windows (and CUDA 13.4 on Linux), the NVIDIA GPU driver is no longer bundled with the CUDA Toolkit installer. 

7. Install llama-cpp-python with GPU enabled (CUDA version 13.2)
   ```bash
   python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu132
   ```

8. `.env` file contains 
   - HF_CUSTOM_CACHE = "./local path of HuggingFace folder"
   - OCR_CUSTOM_CACHE = "./local path of OCR models"
   - IMAGES = "./local path to images"
   - ANNOTATED_IMAGES = "./local path of annotated image"
   - CROPPED_IMAGES = "./local path of cropped images"

9.  `category_mappings` file contains the categories and their description 
---

For the model selection : 
- used The ensemble model (google/owlv2-base-patch16-ensemble) because it is noticeably better on diverse, out-of-distribution data than the purely fine-tuned one (google/owlv2-base-patch16-finetuned) - based on the findings in the [Scaling Open-Vocabulary Object Detection paper](https://arxiv.org/abs/2306.09683)

---

The database architecture diagam is :
![ALICE Database diagam](./ALICE_databases_architecture.png)

---