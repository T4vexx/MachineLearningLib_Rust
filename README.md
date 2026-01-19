# 🦀 ML from Scratch in Rust

**This project is a full Rust adaptation of the MagicalBat machine learning library originally written in C. All logic was manually translated to Rust, line by line, without AI assistance or editor autocompletion.**

The main goal of this project is to **deeply understand Rust** while preserving the original low-level machine learning concepts:
manual memory management, computational graphs, and backpropagation — all implemented from scratch, without frameworks like PyTorch or TensorFlow.

The current example trains a simple neural network to recognize handwritten digits from the MNIST dataset.

## 🎯 Project Goals
- Understand how a machine learning engine works under the hood
- Explore how Rust models:
  - Ownership
  - Borrowing
  - Lifetimes
- Translate low-level C patterns (arenas, pointers, manual loops) into safe and idiomatic Rust
- Avoid external ML frameworks entirely
  
This is a learning-driven project, not a production-ready ML library.

## 🔗 Autograd / Computational Graph
The library builds a computation graph of operations such as:
- ReLU
- Softmax
- Cross Entropy
  
Backward propagation is implemented manually, following the same logic as the original C code — but expressed in Rust.

## 🔢 Matrix & Math Operations
All matrix operations are implemented **from scratch**, without external libraries. This makes every operation explicit and easy to reason about.

## 🧪 MNIST Training Example
The project includes code to load raw binary `.mat` files generated externally (e.g. via Python / NumPy) and train a small neural network on MNIST.

## How to Run
You will need:
- Rust (stable)
- The MNIST binary files (`train_images.mat`, `train_labels.mat`, `test_images.mat`, `test_labels.mat` etc.)

### Run the project 
```bash
  cargo run --release
```
**⚠️ Important:**
The MNIST `.mat` files must be in the working directory.
The loader reads raw `f32` data and assumes the correct shape.


## ⚠️ Notes
- This is not an optimized ML library
- Performance is secondary to clarity
- The goal is understanding, not abstraction
