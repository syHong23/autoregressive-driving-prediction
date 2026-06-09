# Autoregressive Video Frame Prediction for Driving

Autoregressive model that predicts future driving frames from a sequence of past observations, demonstrating temporal modeling capabilities central to reactive world models.

## Motivation

Reactive world models must predict how a scene evolves over time in response to agent actions. This project implements a causal autoregressive architecture that learns driving scene dynamics, forming the temporal backbone of a world model.

## Architecture

```
Frames (B, T, 1, H, W)
    → ConvEncoder (per-frame)  → Latents (B, T, D)
    → Causal Transformer       → Predicted latents (B, T, D)
    → ConvDecoder (per-frame)  → Predicted frames (B, T, 1, H, W)
```

- **ConvEncoder/Decoder**: Efficient spatial compression and reconstruction
- **Causal Transformer**: Attends only to past frames (no future leakage), enabling autoregressive rollout
- **Autoregressive inference**: Iteratively appends predicted frames to context for long-horizon generation

## Key Properties

- **Causal masking**: strictly prevents attending to future frames
- **Long-horizon rollout**: context frames can be extended indefinitely
- **Temporal consistency**: shared encoder/decoder ensures consistent scene representation

## Usage

```bash
pip install torch torchvision matplotlib numpy
python ar_prediction.py
```

Outputs saved to `outputs/`:
- `ar_driving.pt` — trained model weights
- `ar_prediction.png` — context frames + autoregressive future predictions

## Extensions

- Condition on control inputs (steering, speed) for reactive generation (see Project 3)
- Replace MSE loss with perceptual loss for sharper predictions
- Scale encoder to multi-camera inputs for viewpoint-consistent generation

## References

- Yan et al., *VideoGPT: Video Generation using VQ-VAE and Transformers*, 2021
- Bruce et al., *Genie: Generative Interactive Environments*, 2024
- Hu et al., *GAIA-1: A Generative World Model for Autonomous Driving*, 2023
