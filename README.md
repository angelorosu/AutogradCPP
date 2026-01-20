# AutogradCPP

An automatic differentiation engine built from scratch in C++17.
> ⚠️ **Note:** This project is under active development. New features and optimizations are being added regularly. Contributions and feedback are welcome!

<p align="center">
  <img src="https://img.shields.io/badge/C++-17-blue.svg" alt="C++17">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT">
  <img src="https://img.shields.io/badge/Build-CMake-red.svg" alt="CMake">
</p>

## What is Autograd?

Autograd automatically computes gradients (derivatives) of your computations. This is the backbone of training neural networks via **backpropagation**.

```
Forward Pass:  x → [Layer] → [Activation] → [Loss] → loss_value
                                                         ↓
Backward Pass: ∂L/∂x ← [Layer] ← [Activation] ← [Loss] ← 1.0
```

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                      AutogradCPP                         │
├──────────────────────────────────────────────────────────┤
│                                                          │
│   ┌─────────┐     ┌─────────┐     ┌─────────┐           │
│   │ Tensor  │────▶│  Graph  │────▶│  Node   │           │
│   │         │     │         │     │  + Op   │           │
│   └─────────┘     └────┬────┘     └─────────┘           │
│                        │                                 │
│        ┌───────────────┼───────────────┐                │
│        ▼               ▼               ▼                │
│   ┌─────────┐    ┌──────────┐    ┌──────────┐          │
│   │ Layers  │    │ Autograd │    │Optimizer │          │
│   │ Linear  │    │ backward │    │ SGD/Adam │          │
│   └─────────┘    └──────────┘    └──────────┘          │
│        │                                                │
│        ▼                                                │
│   ┌─────────┐    ┌──────────┐                          │
│   │  Loss   │    │   Init   │                          │
│   │ MSE/CE  │    │Xavier/He │                          │
│   └─────────┘    └──────────┘                          │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

## Features

| Component | Description |
|-----------|-------------|
| **Tensor** | N-dimensional arrays with matmul, add, transpose |
| **Graph** | Computation graph that tracks operations |
| **Autograd** | Reverse-mode automatic differentiation |
| **Optimizers** | SGD, Adam with momentum & bias correction |
| **Layers** | Linear (fully connected) |
| **Activations** | ReLU, Tanh, Sigmoid, Softmax, LayerNorm |
| **Loss** | MSE, Cross-Entropy |
| **Init** | Xavier, He, Uniform, Normal |

## Quick Start

```cpp
#include "graph.hpp"
#include "layers.hpp"
#include "optimizer.hpp"
#include "loss.hpp"

int main() {
    // Create graph and model
    Graph g;
    Linear layer(g, 2, 1);
    Adam optimizer(0.01);

    // Training loop
    for (int epoch = 0; epoch < 1000; ++epoch) {
        NodeID x = g.value(input);
        NodeID target = g.value(label);
        
        // Forward
        NodeID pred = layer.forward(g, x);
        NodeID loss = Loss::mse(g, pred, target);
        
        // Backward
        g.zero_grads();
        g.backward(loss);
        
        // Update weights
        optimizer.step(g);
    }
}
```

## Build

```bash
git clone https://github.com/YOUR_USERNAME/AutogradCPP.git
cd AutogradCPP
mkdir build && cd build
cmake ..
make
```

## Run Examples

```bash
./xor_example      # Classic XOR problem
./main             # Linear regression
```

## Example: XOR Problem

The XOR problem is **not linearly separable** - it requires a hidden layer:

```
Input       Expected
─────────────────────
0 XOR 0  →  0
0 XOR 1  →  1
1 XOR 0  →  1
1 XOR 1  →  0
```

**Results:**
```
Epoch 0   | Loss: 0.342757
Epoch 500 | Loss: 0.000033
Epoch 900 | Loss: 0.0000085

0 XOR 0 = 0 (raw: 0.002) ✓
0 XOR 1 = 1 (raw: 0.997) ✓
1 XOR 0 = 1 (raw: 0.997) ✓
1 XOR 1 = 0 (raw: 0.002) ✓
```

## Project Structure

```
AutogradCPP/
├── include/
│   ├── tensor.hpp      # Tensor class
│   ├── node.hpp        # Node & Op enum
│   ├── graph.hpp       # Computation graph
│   ├── optimizer.hpp   # SGD, Adam
│   ├── layers.hpp      # Linear layer
│   ├── loss.hpp        # Loss functions
│   └── init.hpp        # Weight initialization
├── src/
│   ├── tensor.cpp
│   ├── graph.cpp
│   ├── optimizer.cpp
│   ├── layers.cpp
│   └── init.cpp
├── examples/
│   └── xor.cpp
├── CMakeLists.txt
├── README.md
└── LICENSE
```

## How Backpropagation Works

```
1. Forward Pass: Build computation graph
   x ──▶ MatMul ──▶ Add ──▶ ReLU ──▶ Loss
            ↑        ↑
            W        b

2. Backward Pass: Compute gradients via chain rule
   ∂L/∂x ◀── ∂L/∂MatMul ◀── ∂L/∂Add ◀── ∂L/∂ReLU ◀── 1.0
                  ↓              ↓
               ∂L/∂W          ∂L/∂b

3. Update: θ = θ - lr * ∂L/∂θ
```

## Supported Operations

| Category | Operations |
|----------|------------|
| **Math** | add, sub, mul, div, matmul, transpose |
| **Activations** | relu, tanh, sigmoid, softmax |
| **Normalization** | layernorm |
| **Reduction** | mean, sqrt, log |

## Inspired By

- [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy
- [PyTorch Autograd](https://pytorch.org/docs/stable/autograd.html)

## Roadmap

- [x] Core tensor operations
- [x] Reverse-mode autodiff
- [x] SGD & Adam optimizers
- [x] Linear layer
- [x] Activation functions
- [ ] Conv2D layer
- [ ] RNN/LSTM
- [ ] GPU support (CUDA)

## License

MIT License - see [LICENSE](LICENSE) for details.

## Author

**Angelo** - [GitHub](https://github.com/angelorosu)