# SysML Book – Programming Assignments

Companion repository for the textbook **"Systems for Machine Learning"**.

📖 [**Textbook**](https://www.cse.iitb.ac.in/~mythili/sysml/)

Each assignment gives you hands-on practice with the concepts covered in the book. Work through them chapter by chapter alongside your reading. You can use free cloud GPUs on [kaggle.com](https://www.kaggle.com/) to solve these programming assignments. Instructions on how to use kaggle are in the first programming assignment below. You can also practice writing PyTorch and CUDA-based GPU code easily on [leetgpu.com](https://leetgpu.com/).

---

## How This Repo Is Organized

Each assignment lives in its own folder with these files:

| File | What it contains |
|------|-----------------|
| `README.md` | Problem statement, background, hints, and how to check your solution |
| `student.py` / `student.cu` / `student.cpp` | Starter code with `TODO` sections for you to fill in |
| `solution.py` / `solution.cu` / `solution.cpp` | Complete solution *(provided for selected assignments only)* |

---

## Getting Started

1. Clone the repo:
```bash
   git clone https://github.com/mythilivutukuru/SysMLBook
   cd SysMLBook
```
2. Open the folder for the assignment you want to work on.
3. Read that folder's `README.md` first — it explains the problem and gives hints.
4. Edit `student.py` (or `student.cu`/ `student.cpp`) and fill in the `TODO` sections.
5. Follow the evaluation instructions in the folder's `README.md` to test your work.

---

## Assignments

### Chapter 1: Introduction

| Assignment | Topic | Language |
|------------|-------|----------|
| [Kaggle_Setup_Guide](./kaggle_setup_guide) | Kaggle Setup Guide | English :) |
| [Pytorch_Fundamentals](./pytorch_fundamentals) | PyTorch Fundamentals | Python |

### Chapter 2: Overview of Deep Learning Concepts

| Assignment | Topic | Language |
|------------|-------|----------|
| [Multi_Layer_Perceptron](./multi_layer_perceptron/) | Multi-Layer Perceptron | Python |
| [Sliding_Window_Attention](./sliding_window_attention_python/) | Sliding Window Attention | Python |
| [KV_Caching_nanoGPT](./kv_caching_nanogpt/) | KV Caching in nanoGPT | Python |

### Chapter 3: Programming AI Hardware

| Assignment | Topic | Language |
|------------|-------|----------|
| [SIMD](./simd) | SIMD Matrix Multiplication | C++ |
| [Vector_Addition](./vector_addition/) | Vector Addition | CUDA |
| [CNN](./convolutional_neural_network/) | Convolutional Neural Network | CUDA |
| [Sliding_Window_Attention](./sliding_window_attention_cuda/) | Sliding Window Attention | CUDA |
| [Matrix_Multiplication](./matrix_multiplication/) | Matrix Multiplication | CUDA |
| [Matrix_Transpose](./matrix_transpose_shared_memory/) | Matrix Transpose Using Shared Memory | CUDA |
| [Standard_Attention](./standard_attention_shared_memory/) | Standard Attention Using Shared Memory | CUDA |
| [MLP_Forward_Pass](./mlp_forward_pass/) | MLP Forward Pass | CUDA |
| [MLP_Forward_Pass_Streams](./mlp_forward_pass_streams/) | MLP Forward Pass with Streams | CUDA |
| [Matrix_Multiplication_Tensor_Cores](./matrix_multiplication_tensor_cores/) | Matrix Multiplication Using Tensor Cores | CUDA |

### Chapter 4: Hardware-Aware Performance Optimizations

| Assignment | Topic | Language |
|------------|-------|----------|
| [One_Element_Per_Thread_Tiling_Matrix_Multiplication](./one_element_per_thread_tiling/) | One Element per Thread Tiling | CUDA |
| [Row_Wise_Tiling_Matrix_Multiplication](./row_wise_tiling/) | Row-wise Tiling in Matrix Multiplication | CUDA |
| [Column_Contiguous_Tiling_Matrix_Multiplication](./column_contiguous_tiling/) | Column-Contiguous Tiling in Matrix Multiplication | CUDA |
| [2D_Tiling_Matrix_Multiplication](./2d_tiling_matrix_multiplication) | 2D Tiling in Matrix Multiplication | CUDA |
| [Register_Tiling_Matrix_Multiplication](./register_tiling) | Register Tiling in Matrix Multiplication | CUDA |
| [Flash_Attention](./flash_attention) | Flash Attention | CUDA |

### Chapter 5: Machine Learning Programming Frameworks

| Assignment | Topic | Language |
|------------|-------|----------|
| [Gradient_Checkpointing](./gradient_checkpointing) | Gradient Checkpointing | CUDA |

### Chapter 6: Distributed Training

| Assignment | Topic | Language |
|------------|-------|----------|
| [Data_Parallelism](./data_parallelism) | Data Parallelism | Python |
| [Pipeline_Parallelism](./pipeline_parallelism) | Pipeline Parallelism | Python |
| [Tensor_Parallelism](./tensor_parallelism) | Tensor Parallelism | Python |

### Chapter 7: Networking Optimizations

| Assignment | Topic | Language |
|------------|-------|----------|
| [Ring_All_Reduce](./ring_allreduce/) | Ring AllReduce | Python |
| [Tree_All_Reduce](./tree_allreduce/) | Tree AllReduce | Python |

### Chapter 8: LLM Inference

| Assignment | Topic | Language |
|------------|-------|----------|
| [Prefix_Sharing_nanoGPT](./prefix_sharing_nanogpt/) | Prefix Sharing in nanoGPT | Python |
| [Radix_Tree_nanoGPT](./radix_tree_nanogpt/) | Radix Tree in nanoGPT | Python |
| [Decode_Prio_nanovLLM](./decode_prio_nanovllm/) | Decode-Priority Scheduling in Nano-vLLM | Python |

> More assignments will be added over time.

---

## Citation

If you use this material, please cite the textbook:

```bibtex
@book{vutukuru_sysml,
  title       = {Systems for Machine Learning},
  author      = {Mythili Vutukuru and Saksham Rathi},
  year        = {2026},
  url         = {https://www.cse.iitb.ac.in/~mythili/sysml/}
}
```

---
