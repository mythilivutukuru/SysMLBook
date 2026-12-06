# Gradient Checkpointing Assignment

In this assignment, you will implement parts of the backward pass of a 3-layer MLP in CUDA, using **gradient checkpointing** to reduce memory usage.

You are given a partially implemented file, `student.cu`. It includes:

- Forward pass implementation (with checkpointing)
- CPU reference implementation
- Matrix multiplication kernels (`matmul`, `matmul_T`, `matmul_AT`, `matmul_BT`)
- A testing framework for validation

You will verify your GPU implementation against the CPU reference.

---

## Background

### Why Gradient Checkpointing?

Training deep neural networks on GPUs is often limited by memory, since storing all intermediate activations for backpropagation can be expensive. **Gradient checkpointing** trades compute for memory: only a subset of activations is stored during the forward pass, and the rest are **recomputed** during the backward pass.

### Model Definition

We consider a fully-connected neural network with three layers:

$$Z_1 = X W_1 + b_1, \quad A_1 = \text{ReLU}(Z_1)$$

$$Z_2 = A_1 W_2 + b_2, \quad A_2 = \text{ReLU}(Z_2)$$

$$Z_3 = A_2 W_3 + b_3$$

### Tensor Shapes (Row-Major Layout)

| Tensor | Shape | Description |
|--------|-------|-------------|
| $X$ | $N \times IN$ | Input batch of $N$ samples, each of dimension $IN$ |
| $W_1$, $b_1$ | $IN \times H1$, $H1$ | Layer 1 weights and bias; output dimension $H1$ |
| $W_2$, $b_2$ | $H1 \times H2$, $H2$ | Layer 2 weights and bias; output dimension $H2$ |
| $W_3$, $b_3$ | $H2 \times OUT$, $OUT$ | Layer 3 weights and bias; output dimension $OUT$ |
| $Y$ | $N \times OUT$ | Target labels |

### Memory Layout

All tensors are stored as flattened 1D arrays in **row-major order**:

```c
A[i][j]  ->  A[i * cols + j]
```

### Loss Function

Mean Squared Error (MSE):

$$\mathcal{L} = \frac{1}{N \cdot OUT} \sum_{i,j} (Z_3[i,j] - Y[i,j])^2$$

### Checkpointing Strategy

| | Tensors |
|---|---|
| **Do not store** | $Z_1$, $A_1$, $Z_2$ |
| **Store only** | $A_2$, $Z_3$ |
| **Recompute during backward** | $Z_1$, $A_1$ from $X, W_1, b_1$; then $Z_2$ from $A_1, W_2, b_2$ |

---

## Task

Open `student.cu`. There are **three things to implement**: two CUDA kernels, and the first part of the backward pass that uses them.

### Task 1 — `relu_derivative` (CUDA kernel)

```c
__global__ void relu_derivative(const float* x, float* dx, int size);
```

**Parameters**

- `x`: input array (pre-activation $Z$)
- `dx`: gradient array (**modified in-place**)
- `size`: total number of elements

**Operation**

$$dx[i] = \begin{cases} dx[i] & \text{if } x[i] > 0 \\ 0 & \text{otherwise} \end{cases}$$

**Notes**

- Element-wise operation: one thread per element
- Must be in-place on `dx`
- Guard against out-of-bounds threads

### Task 2 — `bias_gradient` (CUDA kernel)

```c
__global__ void bias_gradient(const float* dZ,
                              float* db,
                              int N, int D);
```

**Operation** (sum over the batch dimension)

$$db[j] = \sum_{i=0}^{N-1} dZ[i \cdot D + j]$$

### Task 3 — `backward_pass`

```c
void backward_pass(...);
```

Fill in this function. **Steps 3 and 4 are already present** in the provided file; you need to complete Steps 1, 2 and 5 using the kernels above.

#### Step 1: Recompute Missing Activations

- Allocate memory for:
  - $Z_1 \in \mathbb{R}^{N \times H1}$
  - $A_1 \in \mathbb{R}^{N \times H1}$
  - $Z_2 \in \mathbb{R}^{N \times H2}$
- Recompute:

$$Z_1 = XW_1 + b_1, \quad A_1 = \text{ReLU}(Z_1)$$

$$Z_2 = A_1W_2 + b_2$$

#### Step 2: Layer 3 Backward

Using the stored $Z_3$ and $A_2$:

- Loss gradient:

$$dZ_3 = \frac{2}{N \cdot OUT}(Z_3 - Y)$$

- Weight gradient:

$$dW_3 = A_2^T \, dZ_3$$

- Bias gradient:

$$db_3 = \sum dZ_3$$

#### Step 3: Layer 2 Backward *(already provided)*

- Propagate gradient: $dZ_2 = dZ_3 W_3^T$
- Apply ReLU derivative: $dZ_2 \leftarrow dZ_2 \odot \text{ReLU}'(Z_2)$
- Compute gradients: $dW_2 = A_1^T dZ_2$, $\quad db_2 = \sum dZ_2$

#### Step 4: Layer 1 Backward *(already provided)*

- Propagate: $dZ_1 = dZ_2 W_2^T$
- Apply ReLU derivative: $dZ_1 \leftarrow dZ_1 \odot \text{ReLU}'(Z_1)$
- Gradients: $dW_1 = X^T dZ_1$, $\quad db_1 = \sum dZ_1$

#### Step 5: SGD Updates

For all parameters:

$$W \leftarrow W - \eta \, dW, \quad b \leftarrow b - \eta \, db$$

---

## Testing

### Build

From the `q3` directory:

```bash
nvcc -o student student.cu
./student
```

### Correctness Criterion

Your implementation is tested using the provided test cases in `main()`. It is correct if:

$$\max |x_{\text{GPU}} - x_{\text{CPU}}| \le 10^{-3}$$

---

## Notes and Tips

- You may use the provided kernels `matmul`, `matmul_T`, `matmul_AT`, `matmul_BT` for matrix multiplications in the forward and backward passes.
- You must implement the ReLU derivative and bias gradient kernels yourself, then call them from `backward_pass`.
- Ensure proper CUDA grid/block sizing, bounds checking, and synchronization (`cudaDeviceSynchronize`) where necessary.
- Many more hints are provided in comments inside `student.cu`.
- Remember to free any memory you allocate in Step 1 (`Z1`, `A1`, `Z2`, and any intermediate gradient buffers you create).
