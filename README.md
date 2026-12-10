# DeiT: Implementing Knowledge Distillation in Vision Transformers

A PyTorch implementation of a DeiT-inspired Vision Transformer, exploring transformer-based image classification and teacher-student knowledge distillation.

Inspired by the research paper:

**Training data-efficient image transformers & distillation through attention**

## Overview

Vision Transformers (ViTs) apply transformer architectures to image classification by representing images as sequences of patches.

Data-efficient Image Transformers (DeiT) introduce knowledge distillation as a way to improve the training of Vision Transformers using a teacher model.

This project implements a simplified DeiT-style architecture to explore patch embeddings, distillation tokens, transformer encoders, and knowledge transfer between teacher and student networks.

## Architecture

The student Vision Transformer consists of:

- Patch embedding using convolutional projections.
- Learnable Class Token (CLS).
- Learnable Distillation Token (DIST).
- Learnable positional embeddings.
- Transformer encoder layers.
- Separate classification heads for CLS and DIST tokens.

The model processes image patches as a sequence and uses self-attention to learn relationships between different image regions.

## Teacher-Student Knowledge Distillation

A pretrained ResNet50 serves as the teacher model, while the custom Vision Transformer acts as the student.

The implementation follows a two-stage training process:

**1. Teacher Training**
- Load ImageNet-pretrained ResNet50.
- Replace the final classification layer for 10 MNIST classes.
- Fine-tune the teacher on MNIST.

**2. Student Training**
- Train the DeiT-style student using ground-truth labels.
- Use the teacher's softened probability distributions as additional supervision.
- Apply KL divergence for soft knowledge distillation.

## Training Objective

The total loss combines supervised classification and distillation:

`Total Loss = (1 - α) × Classification Loss + α × Distillation Loss`

The implementation uses temperature scaling to soften the teacher's probability distribution.

The CLS head learns from ground-truth labels, while the DIST head learns from the teacher's predictions.

## Dataset

MNIST handwritten digit classification:

- 10 digit classes.
- 28 × 28 student input images.
- RGB-shaped student inputs.
- 224 × 224 teacher input images.

The official MNIST test split is reserved for final evaluation.

## Experiments and Evaluation

- Teacher model fine-tuning.
- Student Vision Transformer training.
- Classification and distillation loss monitoring.
- Validation of CLS and DIST classification heads.
- Combined prediction using averaged logits.
- Final test-set evaluation.
- Training history visualisation.
- Student model checkpoint saving.
- Student-only inference without requiring the teacher.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Scope and Limitations

This project is an educational DeiT-inspired implementation, not an exact reproduction of the original DeiT paper.

It implements soft knowledge distillation using KL divergence. The original paper also investigates hard-label distillation.

The experiments use MNIST and a ResNet50 teacher rather than the original paper's full experimental setup.

## Objective

To understand the implementation of Vision Transformers and investigate how knowledge distillation can transfer learned representations from a teacher network to a smaller student architecture.
